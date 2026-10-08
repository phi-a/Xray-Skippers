"""Controlled 12/2 versus 9/3 sensitivity study (event/split, in sigma).

Original raw files and production caches are read only. Reconstructs all six
paper datasets, holding preprocessing, grade definitions, validation, flux and
spatial cuts, fit model, ROI, bin count, and epsilon=3.7 fixed. The 9/2 and 12/3
controls distinguish event-threshold and split-threshold effects. Outputs are
separate trial results, not replacements for the manuscript or its figures.
"""
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-root',type=Path,required=True)
    args=parser.parse_args()
    root=args.analysis_root.resolve()
    sys.path.insert(0,str(root))
    from lib.ArchiveLib import DatasetConfig, DATA_ROOT
    from src.pipeline import Pipeline
    from src.extract import detect_tracks, validate
    from lib.ExtractLib import apply_filter
    from lib.fe55fit import fit_fe55, dgauss
    here=Path(__file__).resolve().parent
    out=here.parents[1]/'output/threshold_sensitivity'
    out.mkdir(parents=True,exist_ok=True)
    specifications=[
        ('lotem01_r100A2','C2',100,2,[300000,380000]),
        ('I002_r100A2','B2',100,2,[250000,330000]),
        ('I002_r100A4','B4',100,4,[250000,340000]),
        ('lotem01_r1300A2','C2',1300,2,[290000,380000]),
        ('I002_r1300A2','B2',1300,2,[250000,330000]),
        ('I002_r1300A4','B4',1300,4,[240000,330000]),
    ]
    settings={'12_2':(12,2),'9_3':(9,3),'9_2':(9,2),'12_3':(12,3)}
    grades=['single','2-split','L-split','C-split','extended']
    filters={'flux_min':1e5,'flux_max':5e5,'x_min':8,'x_max':537,'y_min':0,'y_max':639,
             'grade_filter':grades}
    spectra_filters=filters|{'grade_filter':grades[:4]}
    results=[]
    spectra={}
    for name,label,rows,amp,roi in specifications:
        cache=DATA_ROOT/name.split('_')[0]/'processed'/(name+'_dataset.npz')
        cache_hash=sha(cache)
        with np.load(cache,allow_pickle=False) as archive:
            indices=archive['indices']
        cfg=DatasetConfig('threshold_sensitivity',data_root=DATA_ROOT,dataset_name=name.split('_')[0],
            aa=((8,537),(0,639)),os=((538,700),(0,650)),file_prefix=f'dark_20m_{rows}_rows_',
            amp=amp,nsamp=10,skip_first=True,threshold=12.,split_threshold=2.)
        raw_records=[]
        chunks={key:[] for key in settings}
        for pos,index in enumerate(indices):
            pipe=Pipeline(cfg)
            result=pipe.extract_file(int(index))
            chunks['12_2'].append(result['candidates'])
            for key,(event,split) in settings.items():
                if key=='12_2': continue
                obj,_,_=detect_tracks(result['images']['aa'],eventThresh=event*result['sigma'],
                                     splitThresh=split*result['sigma'],use_diagonal=False)
                chunks[key].append(validate(obj,shape_max=event,pix_min=cfg.min_pix,pix_max=cfg.max_pix))
            raw_records.append({'frame':int(index),'path':result['path'],'sha256':sha(Path(result['path'])),
                                'sigma_adu':result['sigma']})
            del pipe,result
            gc.collect()
            if (pos+1)%8==0: print(name,f'{pos+1}/{len(indices)} frames',flush=True)
        with (here/'baseline'/(name+'.csv')).open(encoding='utf-8',newline='') as f:
            base_rows=list(csv.reader(f))
        stop=next(i for i,r in enumerate(base_rows) if not r)
        base_hist=np.array(base_rows[1:stop],dtype=float)
        meta={r[0]:float(r[1]) for r in base_rows[stop:] if len(r)==2}
        cases={}
        selected_catalogs={}
        for key,(event,split) in settings.items():
            catalog=np.concatenate(chunks[key])
            morph=apply_filter(catalog,filters)
            selected=apply_filter(catalog,spectra_filters)
            selected_catalogs[key]=selected
            counts=[int((morph['label']==i).sum()) for i in range(5)]
            case={'event_sigma':event,'split_sigma':split,'candidate_count':len(catalog),
                  'morphology_counts':counts,'morphology_mean_per_image':[n/len(indices) for n in counts],
                  'table_rounded':[int(round(n/len(indices))) for n in counts],
                  'compact_mean_per_image':sum(counts[:3])/len(indices),
                  'spectral_events':len(selected)}
            fit=fit_fe55(selected['flux'],bins=500,roi=roi,peak_height=.1,prominence=150)
            opt,cov=fit['opt'],fit['cov']
            mu,sigma,_,mu2,_,_=opt
            fwhm=2.355*5895*sigma/mu
            grad=np.array([-2.355*5895*sigma/mu**2,2.355*5895/mu])
            fwhm_err=np.sqrt(abs(grad@cov[:2,:2]@grad))
            case['fit']={'gain_adu_per_e':float(mu*3.7/5895),'gain_error':float(np.sqrt(cov[0,0])*3.7/5895),
                         'fwhm_ev':float(fwhm),'fwhm_error_ev':float(fwhm_err),
                         'deltaE_ev':float((mu2/mu-1)*5895),
                         'chi2':float(fit['chi2']),'ndf':int(fit['ndf']),
                         'chi2_ndf':float(fit['chi2']/fit['ndf']),
                         'parameters':opt.tolist(),'covariance':cov.tolist()}
            histogram=np.column_stack((fit['ctr'][fit['msk']],fit['cnt'][fit['msk']],dgauss(fit['ctr'][fit['msk']],*opt)))
            if key=='12_2':
                case['baseline_verification']={
                    'roi_histogram_exact':bool(histogram.shape==base_hist.shape and np.array_equal(histogram[:,:2],base_hist[:,:2])),
                    'spectral_event_count_exact':len(selected)==int(meta['n_events_filtered']),
                    'fwhm_matches_ev_1e_minus4':bool(abs(fwhm-meta['fwhm_eV'])<1e-4),
                    'fwhm_difference_ev':float(fwhm-meta['fwhm_eV'])}
                if rows==100:
                    keys=['morph_single','morph_2split','morph_Lsplit','morph_Csplit','morph_extended']
                    case['baseline_verification']['table3_unrounded_counts_exact']=counts==[int(meta[k]) for k in keys]
            if key in ('12_2','9_3'):
                np.savetxt(out/(name+'_'+key+'_spectrum.csv'),histogram,delimiter=',',
                           header='bin_center_ADU,counts,fit_counts',comments='')
                spectra[(name,key)]=(histogram,case['fit'])
            if rows==1300 and label in ('B2','B4') and key in ('12_2','9_3'):
                segment_results=[]
                for lo in range(0,600,100):
                    segment=apply_filter(catalog,filters|{'y_min':lo,'y_max':lo+100})
                    sf=fit_fe55(segment['flux'],bins=500,roi=[200000,330000],peak_height=.1,prominence=180)
                    segment_results.append({'row_start':lo,'row_end_inclusive':lo+100,'events':len(segment),
                                            'gain_adu_per_e':float(sf['opt'][0]*3.7/5895)})
                case['row_segment_gains']=segment_results
            cases[key]=case
        def same_spectral_values(left,right):
            # IDs can differ when subthreshold/low-flux candidates are added.
            a,b=selected_catalogs[left],selected_catalogs[right]
            return len(a)==len(b) and all(np.array_equal(a[f],b[f]) for f in ('x','y','flux','peak','npix','label'))
        checks={'split2_lowering_seed_12_to9_same_selected_events':same_spectral_values('12_2','9_2'),
                'split3_lowering_seed_12_to9_same_selected_events':same_spectral_values('12_3','9_3'),
                'split2_lowering_seed_same_morphology_counts':cases['12_2']['morphology_counts']==cases['9_2']['morphology_counts'],
                'split3_lowering_seed_same_morphology_counts':cases['12_3']['morphology_counts']==cases['9_3']['morphology_counts']}
        record={'dataset':name,'sample':label,'rows':rows,'n_frames':len(indices),
                'cache_path':str(cache),'cache_sha256':cache_hash,'cache_unchanged':sha(cache)==cache_hash,
                'raw_files':raw_records,'roi':roi,'cases':cases,'controls':checks}
        results.append(record)
        print(name,'table',cases['12_2']['table_rounded'],'->',cases['9_3']['table_rounded'],
              'FWHM',round(cases['12_2']['fit']['fwhm_ev'],2),'->',round(cases['9_3']['fit']['fwhm_ev'],2),
              'baseline',cases['12_2']['baseline_verification'],flush=True)
        (out/'comparison.json').write_text(json.dumps({'scope':__doc__,'datasets':results},indent=2)+'\n',encoding='utf-8')

    efficiencies={}
    for key in ('12_2','9_3'):
        compact={r['sample']:r['cases'][key]['compact_mean_per_image'] for r in results if r['rows']==100}
        efficiencies[key]={'B2_over_C2':compact['B2']/compact['C2'],'B4_over_C2':compact['B4']/compact['C2'],
                           'B4_over_B2':compact['B4']/compact['B2']}
    with (here/'corrected/segment_gains.csv').open(newline='',encoding='utf-8') as f:
        published_segments=list(csv.DictReader(f))
    for record in results:
        if record['rows']!=1300 or record['sample'] not in ('B2','B4'): continue
        comparison=[]
        for trial in record['cases']['12_2']['row_segment_gains']:
            saved=next(r for r in published_segments if r['dataset']==record['dataset'] and
                       int(r['row_start'])==trial['row_start'])
            comparison.append({'row_start':trial['row_start'],
                               'frozen_input_events':int(saved['n_events']),
                               'fresh_raw_events':trial['events'],
                               'frozen_gain':float(saved['gain_new']),
                               'fresh_raw_gain':trial['gain_adu_per_e']})
        record['row_plot_provenance_check']={
            'matches_frozen_manuscript_inputs':all(v['frozen_input_events']==v['fresh_raw_events'] and
                abs(v['frozen_gain']-v['fresh_raw_gain'])<1e-4 for v in comparison),
            'comparison':comparison,
            'interpretation':'Row trials use fresh raw extraction under the same preprocessing as the verified spectral tables. '
                             'They do not reproduce the frozen row-figure input catalog. Historical row-cache preprocessing '
                             'requires reconciliation before replacing that figure. No production figure was changed.'}
    report={'scope':__doc__,'date':'2026-10-08','epsilon_ev':3.7,'grade_order':grades,
            'morphology_filters':filters,'spectral_filters':spectra_filters,
            'datasets':results,'compact_count_ratios':efficiencies,
            'source_hashes':{str(p.relative_to(root)):sha(p) for p in
                (root/'src/pipeline.py',root/'src/extract.py',root/'lib/ExtractLib.py',root/'lib/overscan.py',root/'lib/fe55fit.py')}}
    (out/'comparison.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    with (out/'table3_comparison.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['sample','event_sigma','split_sigma','frames']+grades)
        for r in results:
            if r['rows']==100:
                for key in ('12_2','9_3'):
                    c=r['cases'][key]
                    writer.writerow([r['sample'],c['event_sigma'],c['split_sigma'],r['n_frames']]+c['table_rounded'])
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for ax,r in zip(axes.flat,results[3:]+results[:3]):
        for key,color,style in (('12_2','#486bab','-'),('9_3','#bd512d','--')):
            hist,fit=spectra[(r['dataset'],key)]
            energy=hist[:,0]/fit['gain_adu_per_e']*3.7/1000
            ax.step(energy,hist[:,1],where='mid',color=color,alpha=.35,lw=.7)
            ax.plot(energy,hist[:,2],color=color,ls=style,lw=1.4,
                    label=f"{key.replace('_','/')} · {fit['fwhm_ev']:.1f} eV")
        ax.set_title(r['sample']+(' · full quadrant' if r['rows']==1300 else ' · 100 rows'))
        ax.set(xlabel='Calibrated energy [keV]',ylabel='Counts',xlim=(5.35,6.8))
        ax.legend(fontsize=9)
    fig.suptitle('Threshold sensitivity · event/split in σ · fixed selections and fit settings',fontsize=14)
    fig.savefig(out/'spectral_comparison.png',dpi=180)
    plt.close(fig)
    print('Compact-count ratios',json.dumps(efficiencies),flush=True)
    assert all(r['cache_unchanged'] for r in results)
    assert all(all(v for k,v in r['cases']['12_2']['baseline_verification'].items() if k!='fwhm_difference_ev') for r in results)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
