"""Regenerate the frozen spectra and row-segment figures without editing the paper."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


CODE = Path(__file__).resolve().parent
CALIBRATION = CODE.parent / "analysis" / "epsilon_3p7"
OUTPUT = CODE / "work" / "rebuilt"


def main():
    # The historical runner writes into its local paper tree. Give it a
    # temporary copy of just the inputs it needs, and keep the original intact.
    with tempfile.TemporaryDirectory(prefix="xray-skippers-") as tmp:
        paper = Path(tmp)
        calibration = paper / "analysis" / "epsilon_3p7"
        shutil.copytree(CALIBRATION / "baseline", calibration / "baseline")
        for name in ("reconcile.py", "provenance.json"):
            shutil.copy2(CALIBRATION / name, calibration / name)
        (paper / "figures").mkdir()
        subprocess.run([sys.executable, "-B", str(calibration / "reconcile.py")],
                       cwd=paper, check=True)
        for source in (paper / "figures", calibration / "corrected"):
            shutil.copytree(source, OUTPUT / source.name, dirs_exist_ok=True)
    print(f"Rebuilt outputs: {OUTPUT}")


if __name__ == "__main__":
    main()
