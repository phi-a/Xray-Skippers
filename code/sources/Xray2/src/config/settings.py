import numpy as np
from lib.calibration import EPSILON_EV, KA_EV, REFERENCE_CHARGE_E
# settings.py – Shared core configuration for all datasets

# ======================================
# 📁 Skipper Settings
# ======================================
amp = 10
nsamp = 1

# Overscan
nsigma_os = 6
# ======================================
# 🧪 X-ray Extraction Parameters
# ======================================
# ---
shape_thresh = 4
min_pix = 1
max_pix = 25
minarea = 1
# ---
filter_kernel = np.array([[1]], dtype=np.float32) # for SEP filtering
# ======================================
# 🔎 X-ray Filtering Parameters
# ======================================
filter = {
    "flux_min": 1e5,
    "flux_max": 5e5,
    "tnpix_min": None,
    "tnpix_max": None,
    "tnpix_eq": None,
    "x_min": None,
    "y_min": None,
    "y_max": None,
}

# ======================================
# Reference Parameters
# ======================================
F = 0.14
epsilon = EPSILON_EV  # eV per electron-hole pair at 153 K
reference_peak_energy_eV = KA_EV
secondary_peak_energy_ev = 6490
reference_peak_electrons = REFERENCE_CHARGE_E
