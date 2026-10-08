"""Find/render an illustrative real B2 tile at event=12 sigma, split=2 sigma.

Uses Xray-morphology/src/xmorphology.py on the verified Xray2 preprocessing.
Cosmic morphology is used only to avoid track-dominated illustrative tiles;
no cosmic mask, event editing, grade filter, or flux cut is applied to the
displayed segmentation. Checks every cluster against the spectral extractor.
All source data/caches are read only. Does not modify the manuscript itself.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def render(path,signal,seg,frame,x,y,sigma,contact=False):
    colors=['#000000','#ff1744','#35c9e2','#a96bea','#ffe34f','#b6e61c']
    cmap=ListedColormap(colors)
    norm=BoundaryNorm(np.arange(-.5,6,1),6)
    fig=plt.figure(figsize=(11.5,5.7))
    grid=fig.add_gridspec(1,3,width_ratios=[1,.043,1],left=.065,right=.985,
                         top=.85,bottom=.19,wspace=.24)
    a=fig.add_subplot(grid[0,0]);barax=fig.add_subplot(grid[0,1]);b=fig.add_subplot(grid[0,2])
    im=a.imshow(signal,origin='lower',cmap='gray',vmin=-3,vmax=14,interpolation='nearest')
    cb=fig.colorbar(im,cax=barax,ticks=[-3,0,2,6,9,12,14])
    cb.set_label(r'Signal [$\sigma_{\rm pix}$]',labelpad=6)
    cb.ax.axhline(2,color='#0876b9',lw=1.1)
    cb.ax.axhline(12,color='#aa2233',lw=1.1)
    b.imshow(seg,origin='lower',cmap=cmap,norm=norm,interpolation='nearest')
    a.set_title('(a) Corrected pixel signal',fontsize=12,pad=10)
    b.set_title('(b) Cluster morphology',fontsize=12,pad=10)
    for ax in (a,b):
        ax.set(xlabel='Tile x [pixels]',ylabel='Tile y [pixels]',xlim=(-.5,63.5),ylim=(-.5,63.5))
        ax.set_xticks([0,16,32,48,63]);ax.set_yticks([0,16,32,48,63])
        ax.tick_params(labelsize=10)
    fig.suptitle(f'B2 frame {frame}  |  event threshold 12σ, split threshold 2σ',fontsize=13,y=.975)
    labels=['Single','2-split','L-split','C-split','Extended']
    fig.legend([Patch(facecolor=c) for c in colors[1:]],labels,loc='lower center',
               bbox_to_anchor=(.54,.06),ncol=5,frameon=False,fontsize=11)
    fig.text(.54,.022,f'Active-image crop: x = {x}–{x+63}, y = {y}–{y+63} pixels; '
             +rf'$\sigma_{{\rm pix}}$ = {sigma:.2f} ADU',ha='center',fontsize=9)
    fig.savefig(path,dpi=140 if contact else 300,facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-root',type=Path,required=True)
    parser.add_argument('--morphology-root',type=Path,required=True)
    parser.add_argument('--frame',type=int)
    parser.add_argument('--x',type=int)
    parser.add_argument('--y',type=int)
    parser.add_argument('--refine',type=int,default=0,help='Search integer crop origins within this radius of --x/--y.')
    args=parser.parse_args()
    root=args.analysis_root.resolve();mroot=args.morphology_root.resolve()
    sys.path.insert(0,str(root))
    from lib.ArchiveLib import DatasetConfig,DATA_ROOT
    from src.pipeline import Pipeline
    xm=module(mroot/'src/xmorphology.py','figure2_xmorphology')
    cm=module(mroot/'src/cmorphology.py','figure2_cmorphology')
    paper=Path(__file__).resolve().parents[2]
    out=paper/'output/figure2_selection';out.mkdir(parents=True,exist_ok=True)
    cfg=DatasetConfig('figure2_illustration',data_root=DATA_ROOT,dataset_name='I002',
        aa=((8,537),(0,639)),os=((538,700),(0,650)),file_prefix='dark_20m_1300_rows_',
        amp=2,nsamp=10,skip_first=True,threshold=12.,split_threshold=2.,nsigma_os=6)
    candidates=[];states={};checks=[]
    searching=args.frame is None or args.refine>0
    for frame in ([args.frame] if args.frame is not None else [5,9,13,17,21]):
        pipe=Pipeline(cfg);r=pipe.extract_file(frame)
        aa=r['images']['aa'];sigma=r['sigma']
        tracks,clusters,_=xm.xmorph(aa,eventThresh=12*sigma,splitThresh=2*sigma,
                                  msk=None,use_diagonal=False,frame_id=frame)
        accepted=tracks[(tracks['npix']>=cfg.min_pix)&(tracks['npix']<=cfg.max_pix)]
        spectral=r['candidates']
        agreement={f:bool(np.array_equal(accepted[f]-(1 if f=='label' else 0),spectral[f]))
                   for f in accepted.dtype.names}
        assert all(agreement.values()),agreement
        cosmic,cosmic_tracks=cm.cmorph(aa/sigma)
        seg=np.zeros(aa.shape,dtype=np.uint8)
        for cluster in clusters['clusters'].values():
            for pixel in cluster['pixels']:seg[pixel['y'],pixel['x']]=cluster['grade_int']
        check={'frame':frame,'raw_path':r['path'],'raw_sha256':sha(Path(r['path'])),
               'sigma_adu':sigma,'all_spectral_cluster_fields_exact':all(agreement.values()),
               'compared_clusters':len(accepted)}
        checks.append(check)
        # Keep only small processed arrays in memory; never write raw-data copies.
        states[frame]=(aa.copy()/sigma,seg,tracks,sigma,check)
        if args.frame is not None:
            if args.x is None or args.y is None:raise ValueError('--frame requires --x and --y')
            points=[(x,y) for y in range(max(0,args.y-args.refine),min(aa.shape[0]-64,args.y+args.refine)+1)
                    for x in range(max(0,args.x-args.refine),min(aa.shape[1]-64,args.x+args.refine)+1)]
        else:
            points=[(x,y) for y in range(8,aa.shape[0]-64,8) for x in range(8,aa.shape[1]-64,8)]
        for x,y in points:
            if x is None or y is None:raise ValueError('--frame requires --x and --y')
            overlap=(tracks['xmin']<x+64)&(tracks['xmax']>=x)&(tracks['ymin']<y+64)&(tracks['ymax']>=y)
            inside=overlap&(tracks['xmin']>=x+3)&(tracks['xmax']<x+61)&(tracks['ymin']>=y+3)&(tracks['ymax']<y+61)
            qualifying=inside&(tracks['flux']>=1e5)&(tracks['flux']<=5e5)&(tracks['npix']<=25)
            counts=[int(np.sum(qualifying&(tracks['label']==i))) for i in range(1,6)]
            n_cosmic=int(cosmic[y:y+64,x:x+64].sum())
            edge=int((overlap&~inside).sum())
            clipped=int(np.sum(overlap&((tracks['xmin']<x)|(tracks['xmax']>=x+64)|
                                       (tracks['ymin']<y)|(tracks['ymax']>=y+64))))
            n=int(overlap.sum());max_size=int(tracks['npix'][overlap].max(initial=0))
            score=40*sum(v>0 for v in counts)+4*sum(min(v,2) for v in counts)-.8*abs(n-18)-4*edge-.8*n_cosmic
            score-=max(0,max_size-18)*.5
            item={'frame':frame,'x':x,'y':y,'size':64,'score':score,
                  'isolated_science_range_grade_counts':dict(zip(xm.GRADE_MAP,counts)),
                  'clusters_intersecting_tile':n,'edge_or_margin_clusters':edge,
                  'clipped_clusters':clipped,
                  'cosmic_mask_pixels':n_cosmic,'largest_overlapping_cluster_pixels':max_size}
            if not searching or (all(v>0 for v in counts) and n_cosmic==0 and max_size<=25 and clipped==0):
                candidates.append(item)
        print('Frame',frame,'spectral agreement',all(agreement.values()),'candidates so far',len(candidates),flush=True)
        del pipe,r,aa
    ranked=sorted(candidates,key=lambda c:c['score'],reverse=True)
    selected=[]
    for c in ranked:
        # Avoid a gallery of almost identical overlapping crops.
        if all(c['frame']!=b['frame'] or abs(c['x']-b['x'])>=48 or abs(c['y']-b['y'])>=48 for b in selected):
            selected.append(c)
        if len(selected)>=6:break
    if not selected:raise RuntimeError('No tile contains all five clear grade examples with the stated criteria.')
    for j,c in enumerate(selected):
        signal,seg,tracks,sigma,check=states[c['frame']]
        x,y=c['x'],c['y']
        dest=out/('figure2_12_2.png' if not searching else f'candidate_{j+1}.png')
        render(dest,signal[y:y+64,x:x+64],seg[y:y+64,x:x+64],c['frame'],x,y,sigma,
               contact=searching)
        c['image']=str(dest)
        if not searching:
            assert c['clipped_clusters']==0 and c['cosmic_mask_pixels']==0
            assert all(c['isolated_science_range_grade_counts'].values())
            assert c['largest_overlapping_cluster_pixels']<=25
            overlap=(tracks['xmin']<x+64)&(tracks['xmax']>=x)&(tracks['ymin']<y+64)&(tracks['ymax']>=y)
            c['displayed_clusters']=[{f:row[f].item() for f in tracks.dtype.names} for row in tracks[overlap]]
    report={'description':__doc__,'event_sigma':12,'split_sigma':2,'connectivity':4,
            'cosmic_mask_applied_to_segmentation':False,'spectral_max_pixels':25,
            'display_flux_cut':None,'display_grade_filter':None,
            'selection':'All five grades present among fully contained clusters in 100000-500000 ADU; no cosmic-mask pixels, clipped clusters, or cluster >25 pixels. Rank for grade diversity and distance from crop boundaries, not spectral results.',
            'frames_verified':checks,'number_of_eligible_windows':len(ranked),'selected':selected,
            'source_hashes':{str(p):sha(p) for p in (mroot/'src/xmorphology.py',mroot/'src/cmorphology.py',root/'src/pipeline.py',root/'src/extract.py',root/'lib/ExtractLib.py',root/'lib/overscan.py')}}
    dest=out/('selected_tile.json' if not searching else ('refined_search.json' if args.refine else 'tile_search.json'))
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps([{k:v for k,v in c.items() if k!='displayed_clusters'} for c in selected],indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
