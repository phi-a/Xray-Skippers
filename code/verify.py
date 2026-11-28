"""Check archived source, paper figures, and optionally local Drive data."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGURES = {
    "XRAY-radiation-configuration1.png": "4a6eaa0f78504dc114227e6d6062753bebaff8b1b19e09a8a683d273f9305dd1",
    "XRAY-morpholoy1.png": "5db7c423c89f7235a6ed4b2dbb36239a31eb974d532675e61329a2f9875b1ad1",
    "XRAY-histogram1.png": "8c49aa0502f3b98c42f2f148a36d84105cbd38eb1f2c95ab54047a9565faeab2",
    "XRAY-yTransfer-vs-PixelValue.png": "dc99e034d114f1baa52c786567a474c9ef57167f2a6c739ba689ef8bc1392fc9",
    "XRAY-GAIN-segmentation1.png": "0e01be49a9e23a14b3b4998afc7cc6a0be1d4cb22e3efe02cc95b12c79e723cc",
}
REBUILT = ("XRAY-histogram1.png", "XRAY-GAIN-segmentation1.png")


def check(path, sha256, size=None):
    try:
        if size is not None and path.stat().st_size != size:
            return f"wrong size: {path}"
        with path.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
    except OSError as exc:
        return str(exc)
    if actual != sha256:
        return f"SHA-256 mismatch: {path}"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="Local copy of DarkNESS/data")
    parser.add_argument("--generated-root", type=Path, help="Output directory from reconcile.py")
    args = parser.parse_args()
    targets = [(ROOT / "figures" / name, digest, None) for name, digest in FIGURES.items()]
    sources = json.loads((HERE / "source-manifest.json").read_text(encoding="utf-8"))
    targets.extend((HERE / e["path"], e["sha256"], None) for e in sources)
    calibration = ROOT / "analysis" / "epsilon_3p7"
    frozen = json.loads((calibration / "provenance.json").read_text(encoding="utf-8"))
    targets.extend((calibration / "baseline" / n, h, None)
                   for n, h in frozen["snapshot_sha256"].items())
    if args.generated_root:
        targets.extend((args.generated_root / "figures" / name, FIGURES[name], None)
                       for name in REBUILT)
        published = json.loads((calibration / "corrected" / "verification.json").read_text(encoding="utf-8"))
        targets.extend((args.generated_root / "corrected" / (row["dataset"] + ".csv"),
                        row["corrected_sha256"], None) for row in published["checks"])
    if args.data_root:
        with (HERE / "drive-inputs.csv").open(newline="", encoding="utf-8") as f:
            targets.extend((args.data_root / row["path_relative_to_darkness_data"],
                            row["expected_sha256_from_historical_audits"],
                            int(row["bytes_from_drive"]) if row["bytes_from_drive"] else None)
                           for row in csv.DictReader(f))
    failures = [err for path, digest, size in targets if (err := check(path, digest, size))]
    if failures:
        print("\n".join(failures), file=sys.stderr)
        print(f"{len(failures)} of {len(targets)} checks failed.", file=sys.stderr)
        return 1
    print(f"All {len(targets)} SHA-256 checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
