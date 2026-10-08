"""Read-only historical threshold check; requires Xray2 and its original raw data.

Run with Xray2's Python: python -B verify_thresholds.py --analysis-root PATH.
Only the audit JSON beside this script is written. Production caches, raw files,
spectra, fits, and figures are never saved or replaced by this check.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.analysis_root.resolve()
    sys.path.insert(0, str(root))
    from lib.ArchiveLib import DatasetConfig, DATA_ROOT
    from src.pipeline import Pipeline
    from src.extract import detect_tracks, validate

    archived = root / "archive" / "epsilon_3p65_20261008"
    notebook_evidence = []
    for name in (
        "analysis_I002_r1300A2.ipynb", "analysis_I002_r1300A4.ipynb",
        "analysis_lotem01_r100A2.ipynb", "analysis_I002_r100A2.ipynb",
        "analysis_I002_r100A4.ipynb", "analysis_lotem01_r1300A2.ipynb",
    ):
        path = archived / name
        nb = json.loads(path.read_text(encoding="utf-8"))
        evidence = {"path": str(path), "sha256": sha256(path), "cells": []}
        for index, cell in enumerate(nb["cells"]):
            source = "".join(cell.get("source", []))
            output = "\n".join(
                "".join(o.get("text", o.get("data", {}).get("text/plain", [])))
                for o in cell.get("outputs", [])
            )
            relevant = [line for line in output.splitlines() if any(
                token in line for token in (
                    "Detection threshold:", "Split threshold:", "Events:",
                    "Gain:", "FWHM:", "chi", "Chi", "χ", "Saved:",
                )
            )]
            config = [line for line in source.splitlines() if
                      "threshold=" in line or "split_threshold=" in line]
            if config or relevant:
                evidence["cells"].append({
                    "zero_based_cell": index,
                    "execution_count": cell.get("execution_count"),
                    "configuration_source": config,
                    "saved_output_excerpt": relevant,
                })
        notebook_evidence.append(evidence)

    cache = DATA_ROOT / "lotem01/processed/lotem01_r1300A2_dataset.npz"
    before_hash = sha256(cache)
    with np.load(cache, allow_pickle=False) as data:
        saved = data["candidates"]
        indices = data["indices"]
        sigmas = data["sigmas"]
    cfg = DatasetConfig(
        "C2_threshold_audit", data_root=DATA_ROOT, dataset_name="lotem01",
        aa=((8, 537), (0, 639)), os=((538, 700), (0, 650)),
        file_prefix="dark_20m_1300_rows_", amp=2, nsamp=10,
        threshold=12.0, split_threshold=2.0, skip_first=True,
    )
    records = []
    controls = []
    for position, idx in enumerate(indices):
        pipe = Pipeline(cfg)
        result = pipe.extract_file(int(idx))
        reproduced = result["candidates"]
        expected = saved[saved["file_idx"] == idx]
        same_fields = {field: bool(np.array_equal(reproduced[field], expected[field]))
                       for field in reproduced.dtype.names}
        record = {
            "frame": int(idx), "raw_path": result["path"],
            "raw_sha256": sha256(Path(result["path"])),
            "cached_count": len(expected), "reproduced_count": len(reproduced),
            "all_fields_exact": all(same_fields.values()), "fields": same_fields,
            "sigma_adu": result["sigma"],
            "sigma_matches_cache": bool(result["sigma"] == sigmas[position]),
        }
        records.append(record)
        if position == 0:
            for event, split in ((9.0, 3.0), (9.0, 2.0)):
                objects, _, _ = detect_tracks(
                    result["images"]["aa"], eventThresh=event * result["sigma"],
                    splitThresh=split * result["sigma"], use_diagonal=False,
                )
                comparison = validate(objects, shape_max=event,
                                      pix_min=cfg.min_pix, pix_max=cfg.max_pix)
                controls.append({
                    "frame": int(idx), "event_sigma": event, "split_sigma": split,
                    "count": len(comparison),
                    "all_fields_exact": all(np.array_equal(comparison[f], expected[f])
                                            for f in comparison.dtype.names),
                })
        print(f"Frame {int(idx)}: {len(reproduced)} events; "
              f"exact={record['all_fields_exact']}; sigma={record['sigma_matches_cache']}", flush=True)
        del pipe, result, reproduced
        gc.collect()
    after_hash = sha256(cache)
    report = {
        "date": "2026-10-08", "event_sigma": 12, "split_sigma": 2,
        "scope": "In-memory reproduction only; original cache and all production results retained.",
        "archived_notebooks": notebook_evidence,
        "C2_full_quadrant": {
            "cache_path": str(cache), "cache_sha256_before": before_hash,
            "cache_sha256_after": after_hash, "cache_unchanged": before_hash == after_hash,
            "frames": records, "total_events": len(saved),
            "all_frames_exact": all(r["all_fields_exact"] and r["sigma_matches_cache"] for r in records),
            "first_frame_controls": controls,
        },
        "source_hashes": {str(p.relative_to(root)): sha256(p) for p in (
            root / "src/pipeline.py", root / "src/extract.py", root / "lib/ExtractLib.py",
            root / "lib/overscan.py", root / "lib/ArchiveLib.py", root / "src/config/settings.py",
        )},
        "interpretation": (
            "Saved outputs in five original notebooks explicitly report 12/2. "
            "The sixth (C2 full quadrant) has configuration source but no saved execution outputs; "
            "its complete raw-to-cache comparison is reported here. Exact reproduction supports "
            "consistency with 12/2, not uniqueness of every threshold: the 9/2 control tests this "
            "distinction on the first frame. This is a provenance check, not threshold optimization."
        ),
    }
    output = Path(__file__).with_name("threshold_verification.json")
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["C2_full_quadrant"] | {"frames": "see audit JSON"}, indent=2))
    assert report["C2_full_quadrant"]["all_frames_exact"]
    assert report["C2_full_quadrant"]["cache_unchanged"]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
