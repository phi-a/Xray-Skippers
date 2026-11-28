"""Pair-creation calibration for the 153 K X-ray analysis.

Historical CSVs retain their own inferred calibration; never apply the current
epsilon to an old electron-unit gain without recalibrating that record.
"""
import math
import os
from pathlib import Path

EPSILON_EV = 3.7
KA_EV = 5895.0
REFERENCE_CHARGE_E = KA_EV / EPSILON_EV


def energy_per_pair(meta):
    """Read explicit metadata, or infer epsilon from a legacy ADU centroid/gain."""
    energy = float(meta.get("ka_energy_eV", KA_EV))
    inferred = energy * float(meta["gain_ADU_per_e"]) / float(meta["ka_mean_ADU"])
    epsilon = float(meta.get("epsilon_eV", inferred))
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Invalid pair-creation energy in calibration record")
    if not math.isclose(epsilon, inferred, rel_tol=1e-6):
        raise ValueError("CSV epsilon is inconsistent with its ADU centroid and gain")
    return epsilon


def paper_result_path(name):
    """Use the audited paper snapshot, without falling back to evolving Drive CSVs."""
    default = (Path(__file__).resolve().parents[3] / "Latex" / "Xray-Skippers"
               / "analysis" / "epsilon_3p7" / "corrected")
    root = Path(os.getenv("XRAY_PAPER_RESULTS", str(default)))
    path = root / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing audited paper result: {path}. Run reconcile.py first.")
    return str(path)
