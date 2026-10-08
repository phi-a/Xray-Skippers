"""Read-only provenance check of the manuscript's 100-row morphology Table 3.

Re-extract original raw frames in memory, compare every cached event field,
apply the original morphology cuts, and verify all rounded manuscript entries.
Writes only the audit JSON; does not replace any raw data or production cache.
"""
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root",type=Path,required=True)
    args=parser.parse_args()
    root=args.analysis_root.resolve()
    sys.path.insert(0,str(root))
    from lib.ArchiveLib import DatasetConfig, DATA_ROOT
    from src.pipeline import Pipeline
    from src.extract import detect_tracks, validate
    from lib.ExtractLib import apply_filter
    here=Path(__file__).resolve().parent
    keys=["morph_single","morph_2split","morph_Lsplit","morph_Csplit","morph_extended"]
    data_specs=[("lotem01_r100A2","C2",2,[29,58,68,16,140]),
                ("I002_r100A2","B2",2,[20,40,49,20,156]),
                ("I002_r100A4","B4",4,[1,11,29,3,193])]
    report=[]
    for name,label,amp,table in data_specs:
        cache=DATA_ROOT/name.split('_')[0]/"processed"/(name+"_dataset.npz")
        before=sha(cache)
        with np.load(cache,allow_pickle=False) as data:
            saved=data["candidates"]
            indices=data["indices"]
            sigmas=data["sigmas"]
        # Preserve the original notebooks' region preset, including its bounds.
        cfg=DatasetConfig("table3_audit",data_root=DATA_ROOT,dataset_name=name.split('_')[0],
                          aa=((8,537),(0,639)),os=((538,700),(0,650)),
                          file_prefix="dark_20m_100_rows_",amp=amp,nsamp=10,
                          threshold=12.,split_threshold=2.,skip_first=True)
        frames=[]
        raw_counts=np.zeros(5,dtype=int)
        raw_total=0
        filters={'flux_min':1e5,'flux_max':5e5,'x_min':8,'x_max':537,'y_min':0,'y_max':639,
                 'grade_filter':['single','2-split','L-split','C-split','extended']}
        for j,idx in enumerate(indices):
            pipe=Pipeline(cfg)
            result=pipe.extract_file(int(idx))
            actual=result['candidates']
            expected=saved[saved['file_idx']==idx]
            raw_total+=len(actual)
            raw_selected=apply_filter(actual,filters)
            raw_counts+=np.array([(raw_selected['label']==g).sum() for g in range(5)],dtype=int)
            exact=all(np.array_equal(actual[f],expected[f]) for f in actual.dtype.names)
            detail={}
            if not exact:
                # Detection IDs can shift when an extra low-energy seed exists.
                fields=[f for f in actual.dtype.names if f!='detection_id']
                signature=lambda row:tuple(row[f].item() for f in fields)
                actual_set={signature(row) for row in actual}
                saved_set={signature(row) for row in expected}
                extra=expected[[signature(row) not in actual_set for row in expected]]
                missing=actual[[signature(row) not in saved_set for row in actual]]
                control_objects,_,_=detect_tracks(result['images']['aa'],
                    eventThresh=9*result['sigma'],splitThresh=2*result['sigma'],use_diagonal=False)
                control=validate(control_objects,shape_max=9,pix_min=cfg.min_pix,pix_max=cfg.max_pix)
                detail={"cache_only_events_excluding_detection_id":len(extra),
                        "raw_only_events_excluding_detection_id":len(missing),
                        "extra_cache_events_passing_table_cuts":len(apply_filter(extra,filters)),
                        "extra_cache_events":[{"x":float(row['x']),"y":float(row['y']),
                                                "flux_adu":float(row['flux']),
                                                "peak_sigma":float(row['peak']/result['sigma'])} for row in extra],
                        "control_event9_split2_matches_cache_all_fields":all(np.array_equal(control[f],expected[f]) for f in control.dtype.names)}
            frames.append({"frame":int(idx),"events":len(expected),"raw_12_2_events":len(actual),
                           "all_fields_exact":exact,
                           "sigma_exact":bool(result['sigma']==sigmas[j]),
                           "raw_path":result['path'],"raw_sha256":sha(Path(result['path'])),
                           "mismatch_detail":detail})
            del pipe,result,actual
            gc.collect()
        selected=apply_filter(saved,filters)
        totals=[int((selected['label']==i).sum()) for i in range(5)]
        rounded=[int(round(n/len(indices))) for n in totals]
        baseline=here/"baseline"/(name+".csv")
        with baseline.open(encoding='utf-8',newline='') as stream:
            meta={r[0]:r[1] for r in csv.reader(stream) if len(r)==2}
        csv_totals=[int(meta[k]) for k in keys]
        nb_path=root/"archive/epsilon_3p65_20261008"/('analysis_'+name+'.ipynb')
        nb=json.loads(nb_path.read_text(encoding='utf-8'))
        output='\n'.join(''.join(o.get('text',[])) for c in nb['cells'] for o in c.get('outputs',[]))
        r={"dataset":name,"sample":label,"event_sigma":12,"split_sigma":2,
           "archived_notebook":str(nb_path),"notebook_sha256":sha(nb_path),
           "saved_output_reports_12_2":'Detection threshold: 12.0σ' in output and 'Split threshold: 2.0σ' in output,
           "cache_path":str(cache),"cache_sha256":before,"cache_unchanged":sha(cache)==before,
           "frames":frames,"n_frames":len(indices),"cached_events":len(saved),
           "all_raw_frames_exact":all(f['all_fields_exact'] and f['sigma_exact'] for f in frames),
           "raw_12_2_total_events":raw_total,
           "raw_12_2_counts_by_grade":dict(zip(keys,raw_counts.tolist())),
           "raw_12_2_counts_match_csv":raw_counts.tolist()==csv_totals,
           "raw_12_2_rounded_mean_per_image":[int(round(n/len(indices))) for n in raw_counts],
           "raw_12_2_table_matches":[int(round(n/len(indices))) for n in raw_counts]==table,
           "morphology_cuts":filters,"counts_by_grade":dict(zip(keys,totals)),
           "csv_counts_match":totals==csv_totals,"csv_frame_count_matches":int(meta['morph_n_files'])==len(indices),
           "mean_per_image":[n/len(indices) for n in totals],"rounded_mean_per_image":rounded,
           "manuscript_values":table,"table_matches":rounded==table}
        report.append(r)
        print(label,'frames',len(indices),'cached/raw events',len(saved),raw_total,'cache exact',r['all_raw_frames_exact'],
              'raw12/2 counts match CSV',r['raw_12_2_counts_match_csv'],'table',rounded,flush=True)
    dest=here/'table3_verification.json'
    dest.write_text(json.dumps({"description":__doc__,"date":"2026-10-08","datasets":report,
        "interpretation":"Every Table 3 count is reproduced directly from raw data with event=12 sigma, split=2 sigma. "
        "Any pre-selection cache differences are retained explicitly per frame; a matching lower-seed control "
        "establishes consistency with that configuration, not the unique historical cause of the cache difference."},indent=2)+'\n',encoding='utf-8')
    assert all(r['raw_12_2_table_matches'] and r['raw_12_2_counts_match_csv'] and r['table_matches'] and r['csv_counts_match'] and
               r['csv_frame_count_matches'] and r['cache_unchanged'] and r['saved_output_reports_12_2'] for r in report)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
