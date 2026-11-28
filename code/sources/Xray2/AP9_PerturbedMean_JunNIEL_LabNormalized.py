# ============================================================
# AP9_PerturbedMean_JunNIEL_LabNormalized.py
#
# Goal: Calculate LEO trapped-proton fluence and displacement damage (DDD)
#       using AP9 Perturbed Mean (configurable percentile).
#
# Outputs:
#   1. leo_degradation_table_JunNIEL_LabNormalized.tex
#   2. perturbed_sampling_scatter_JunNIEL_LabNormalized.png (Swarm Plot)
#   3. resolution_vs_time_JunNIEL_LabNormalized.png (Continuous Time Plot)
# ============================================================

import os, sys, math
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simpson
from pathlib import Path
from typing import Dict, Tuple

OUTPUT_DIR = Path(__file__).resolve().parent

# -----------------------
# USER CONTROLS
# -----------------------
TIME_STEP_SECONDS = 60.0    
EPOCH_YEAR = 2026
START_DAY = 182
DURATION_DAYS = 3.0         # 3 days simulation to establish rates

AP9_PERCENTILE = 95.0       # Percentile of the 40 perturbed-mean scenarios.
AP9_PCT_LABEL = f"{AP9_PERCENTILE:g}"

if not (0.0 <= AP9_PERCENTILE <= 100.0):
    raise ValueError("AP9_PERCENTILE must be between 0 and 100.")

MISSION_YEARS = [1, 3]   # Durations to analyze for Scatter/Table
PLOT_MAX_YEARS = 5.0        # Max duration for Time plot
EGRID = np.logspace(1, 2.5, 60) # 10–316 MeV

# -----------------------
# IRENE / MODEL SETUP
# -----------------------
IRENE_DIR = r"C:\Program Files (x86)\Irene"
IRENE_DB  = r"C:\Program Files (x86)\Irene\modelData"

sys.path.append(IRENE_DIR)
sys.path.append(os.path.join(IRENE_DIR, "win64", "bin"))

import irene_defs
import dateTime
from ephemModel import EphemModel
from ae9ap9Model import Ae9Ap9Model

os.environ["IRENE_DB"] = IRENE_DB

# -----------------------
# LAB ANCHOR (Measured Data)
# -----------------------
FWHM0_EV     = 169.0
FWHM_LAB_EV  = 352.0
DDD_LAB      = 1.6e8       # MeV g^-1 (Si)
PHI_LAB      = 8.4e10      # p cm^-2 at 217 MeV
TEST_ENERGY  = 217.0       # MeV

DELTA_FWHM_LAB = FWHM_LAB_EV - FWHM0_EV
K_LIN = DELTA_FWHM_LAB / DDD_LAB            
K_QUAD = math.sqrt(FWHM_LAB_EV**2 - FWHM0_EV**2) / DDD_LAB
NIEL_LAB = DDD_LAB / PHI_LAB                 

# Silicon proton NIEL (MeV cm^2/g), Jun et al., IEEE TNS 50, 1924 (2003),
# Table I, doi:10.1109/TNS.2003.820760. Includes Coulomb and nuclear terms.
JUN_ENERGIES_MEV = np.array([10, 20, 30, 50, 70, 100, 200, 300, 500], dtype=float)
JUN_NIEL_SI = np.array(
    [9.14e-3, 6.49e-3, 5.51e-3, 4.30e-3, 3.65e-3,
     2.97e-3, 1.88e-3, 1.62e-3, 1.43e-3], dtype=float
)

def niel_si(E_MeV: np.ndarray) -> np.ndarray:
    E = np.asarray(E_MeV, dtype=float)
    if np.any((E < JUN_ENERGIES_MEV[0]) | (E > JUN_ENERGIES_MEV[-1])):
        raise ValueError("Proton energy is outside the tabulated Jun et al. NIEL range")
    log_energy = np.log(JUN_ENERGIES_MEV)
    log_niel = np.log(JUN_NIEL_SI)
    curve = np.interp(np.log(E), log_energy, log_niel)
    lab_anchor = np.interp(np.log(TEST_ENERGY), log_energy, log_niel)
    return NIEL_LAB * np.exp(curve - lab_anchor)

# Updated labels for LaTeX compatibility
ORBIT_CASES = {
    r"ISS ($51.6^\circ$)": dict(inc=51.6, alt_km=410.0, raan_deg=0.0),
    r"SSO ($97.0^\circ$)": dict(inc=97.0, alt_km=550.0, ltan_hours=12.0),
}
SECYR = 3600 * 24 * 365.25

# -----------------------
# HELPERS
# -----------------------
def julian_day_from_ymd(y, m, d, ut=0.0):
    if m <= 2: y -= 1; m += 12
    A = y // 100; B = 2 - A + (A // 4)
    return int(365.25*(y+4716)) + int(30.6001*(m+1)) + d + B - 1524.5 + ut/24.0

def raan_from_ltan(ltan, jd):
    n = jd - 2451545.0
    L = (280.460 + 0.9856474 * n) % 360.0
    eps = np.radians(23.439 - 0.0000004 * n)
    g = np.radians((357.528 + 0.9856003 * n) % 360.0)
    lam = np.radians((L + 1.915 * np.sin(g) + 0.020 * np.sin(2*g)) % 360.0)
    alpha = np.degrees(np.arctan2(np.cos(eps)*np.sin(lam), np.cos(lam))) % 360.0
    return (alpha + (ltan - 12.0) * 15.0) % 360.0

def latex_sci(x, sig=2):
    """Formats float x as a LaTeX scientific notation string with 'sig' decimal places."""
    if x == 0:
        return "0"
    exponent = int(math.floor(math.log10(abs(x))))
    mantissa = x / (10**exponent)
    return f"{mantissa:.{sig}f}\\times 10^{{{exponent}}}"

def latex_years(x: float) -> str:
    """Human-friendly year formatting for LaTeX tables."""
    x = float(x)
    if not np.isfinite(x):
        return r"\text{--}"
    if x >= 1000:
        return latex_sci(x, 2)
    if x >= 100:
        return f"{x:.0f}"
    if x >= 10:
        return f"{x:.1f}"
    return f"{x:.2f}"


# -----------------------
# CORE CALCULATION
# -----------------------
def run_ap9_perturbed_raw(cfg: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        E (1D array): Energy grid
        scenario_fluxes (2D array): [Energies x 40 Scenarios]
    """
    print(f"[INFO] Initializing Ephemeris...")
    ephem = EphemModel()
    ephem.set_modelDBDir(IRENE_DB)
    ephem.set_inclination(cfg["inc"])
    ephem.set_altitudeOfPerigee(cfg["alt_km"])
    ephem.set_altitudeOfApogee(cfg["alt_km"])

    y, m, d = EPOCH_YEAR, 7, 1
    jd = julian_day_from_ymd(y, m, d, 0.0)

    if "ltan_hours" in cfg:
        raan = raan_from_ltan(float(cfg["ltan_hours"]), jd)
        ephem.set_rightAscension(raan)
    else:
        ephem.set_rightAscension(float(cfg.get("raan_deg", 0.0)))

    ephem.set_argOfPerigee(0.0)
    ephem.set_meanAnomaly(0.0)
    
    start = dateTime.get_modJulDate(y, START_DAY, 0.0)
    stop  = dateTime.get_modJulDate(y, START_DAY + int(DURATION_DAYS), 0.0)
    ephem.set_elementTime(start)
    
    # --- Propagator with J2 for SSO ---
    ephem.set_prop("Kepler")        # Kepler required to accept J2 flag
    ephem.set_keplerUseJ2(1)        # J2 enables correct nodal precession
    # ----------------------------------
    
    ephem.set_times(start, stop, TIME_STEP_SECONDS)
    nTimes, t, x, y, z = ephem.compute("GDZ", "km")

    print(f"[INFO] Running 40 Perturbed Scenarios...")
    ap = Ae9Ap9Model()
    ap.set_model("AP9")
    ap.set_modelDBDir(IRENE_DB)
    
    E = np.asarray(EGRID, dtype=float)
    E1 = 0.85 * E
    E2 = 1.15 * E
    
    ap.set_fluxEnvironOmni("Differential", E1, E2, t, "GDZ", "km", x, y, z)

    # Storage: [Energies, Scenarios]
    scenario_fluxes = np.zeros((len(E), 40))

    for k in range(1, 41):
        ierr, f_val = ap.computeFlyinPerturbedMean(k)
        if ierr == 0:
            f_val = np.atleast_2d(f_val)
            # Average over time path (axis 0) -> Flux Rate
            scenario_fluxes[:, k-1] = np.mean(f_val, axis=0).flatten()
        else:
            print(f"[WARN] Scenario {k} failed.")

    return E, scenario_fluxes

# ============================================================
# MAIN
# ============================================================
print(f"\n====================== AP9 Analysis (Perturbed) ======================")
print(f"[INFO] Using AP9 percentile = {AP9_PCT_LABEL}")

# -- Storage for Plotting --
# Scatter Plot Data
scatter_categories = []
scatter_data_points = []   
scatter_means = []
scatter_percentiles = []

# Time Plot Data
# We store the selected percentile RATE for each orbit to draw continuous lines
time_plot_rates = {}  # {orbit_name: {'phi_rate': float, 'ddd_rate': float}}

# Table Header
lines = [
    r"\begin{table}[t]", r"\centering",
    rf"\caption{{Predicted spectral degradation (AP9 perturbed mean, {AP9_PCT_LABEL}th percentile of 40 scenarios)}}",
    r"\label{tab:leo_degradation}",
    r"\begin{tabular}{lccccc}", r"\hline",
    f"Orbit & Duration & $\\Phi_{{{AP9_PCT_LABEL}}}$ [p~cm$^{{-2}}$] & "
    f"DDD$_{{{AP9_PCT_LABEL}}}$ [MeV~g$^{{-1}}$] & FWHM$_{{\\mathrm{{lin}}}}$ [eV] & "
    f"FWHM$_{{\\mathrm{{quad}}}}$ [eV] \\\\",
    r"\hline",
]

for orbit_name, cfg in ORBIT_CASES.items():
    print(f"\nRunning Model for {orbit_name}...")
    E, flux_scenarios_rate = run_ap9_perturbed_raw(cfg)  # Returns [Energies x 40]
    
    # 1. Integrate over Energy to get Total Flux Rate (40 values) [p/cm^2/s]
    total_flux_rate_scenarios = simpson(flux_scenarios_rate, x=E, axis=0) 

    # 2. Calculate DDD Rate (40 values) using NIEL weighting [MeV/g/s]
    ddd_rates_scenarios = np.zeros(40)
    for k in range(40):
        ddd_rates_scenarios[k] = simpson(flux_scenarios_rate[:, k] * niel_si(E), x=E)

    # 3. Calculate percentile RATES (for Time Plot & Table Scaling)
    phi_rate_pct = np.percentile(total_flux_rate_scenarios, AP9_PERCENTILE)
    ddd_rate_pct = np.percentile(ddd_rates_scenarios, AP9_PERCENTILE)

    time_plot_rates[orbit_name] = {
        'phi_rate': phi_rate_pct,
        'ddd_rate': ddd_rate_pct,
    }

    # 4. Loop over durations for Table & Scatter Plot
    for yrs in MISSION_YEARS:
        duration_sec = yrs * SECYR
        
        # --- SCATTER PLOT DATA (Distribution of 40 scenarios) ---
        fluence_40 = total_flux_rate_scenarios * duration_sec
        
        # Statistics
        phi_mean = np.mean(fluence_40)
        phi_pct = np.percentile(fluence_40, AP9_PERCENTILE)
        
        scatter_label = f"{orbit_name}\n{yrs}yr"
        scatter_categories.append(scatter_label)
        scatter_data_points.append(fluence_40)
        scatter_means.append(phi_mean)
        scatter_percentiles.append(phi_pct)
        
        # --- TABLE DATA (Only for 1 and 3 years as per request) ---
        if yrs in [1, 3]:
            # Scale percentile rates by duration
            phi_total = phi_rate_pct * duration_sec
            ddd_total = ddd_rate_pct * duration_sec
            
            f_lin  = FWHM0_EV + K_LIN * ddd_total
            f_quad = math.sqrt(FWHM0_EV**2 + (K_QUAD * ddd_total)**2)
            
            lines.append(
                f"{orbit_name} & {yrs} yr & "
                f"${latex_sci(phi_total, 2)}$ & "
                f"${latex_sci(ddd_total, 2)}$ & "
                f"{f_lin:.2f} & "
                f"{f_quad:.2f} \\\\"  # Rounded to nearest eV for cleanliness
            )
            print(f"  [{orbit_name} {yrs}yr] P{AP9_PCT_LABEL} -> FWHM (Lin/Quad): {f_lin:.1f} / {f_quad:.1f}")

# Finalize Table 1
lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
stats_table_tex = "\n".join(lines)

# ============================================================
# TABLE 2: LEO-EQUIVALENT DOSE (DDD-BASED, LAB-ANCHORED)
# ============================================================
equiv_lines = [
    r"\begin{table}[t]", r"\centering",
    r"\caption{Orbit-equivalent exposure time corresponding to the laboratory displacement-damage dose "
    r"DDD$_\mathrm{lab}=" + latex_sci(DDD_LAB, 2) + r"\,\mathrm{MeV\,g^{-1}}$ "
    r"from a $\Phi_\mathrm{lab}=" + latex_sci(PHI_LAB, 2) + r"\,\mathrm{p\,cm^{-2}}$ 217~MeV proton beam. "
    rf"AP9 Perturbed Mean {AP9_PCT_LABEL}\% trapped-proton rates are converted to dose using the same NIEL model anchored to the laboratory measurement.}}",
    r"\label{tab:orbit_equiv}",
    r"\begin{tabular}{lcc}", r"\hline",
    f"Orbit & DDD$_{{{AP9_PCT_LABEL},1\\,\\mathrm{{yr}}}}$ [MeV~g$^{{-1}}$] & $t_{{\\mathrm{{eq}}}}$ [yr] \\\\",
    r"\hline",
]

for orbit_name, rates in time_plot_rates.items():
    # Percentile broadband DDD accumulated in 1 year
    ddd_1yr_pct = rates['ddd_rate'] * SECYR

    # LEO-equivalent mission duration to match the lab dose
    t_eq = DDD_LAB / ddd_1yr_pct if ddd_1yr_pct > 0 else float('nan')

    equiv_lines.append(
        f"{orbit_name} & "
        f"${latex_sci(ddd_1yr_pct, 2)}$ & "
        f"{latex_years(t_eq)} \\\\"
    )

equiv_lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
equiv_table_tex = "\n".join(equiv_lines)

# Write output (single LaTeX file containing both tables)
(OUTPUT_DIR / "leo_degradation_table_JunNIEL_LabNormalized.tex").write_text(
    stats_table_tex + "\n\n" + equiv_table_tex,
    encoding="utf-8",
)
print("\n[SUCCESS] Wrote leo_degradation_table_JunNIEL_LabNormalized.tex")

# ============================================================
# PLOT 1: PERTURBED SAMPLING SCATTER (SWARM)
# ============================================================
plt.figure(figsize=(9, 6))
x_pos = np.arange(len(scatter_categories))
width = 0.1

for i, x in enumerate(x_pos):
    # Jitter cloud
    jitter = np.random.uniform(-width, width, size=len(scatter_data_points[i]))
    plt.scatter(
        x + jitter,
        scatter_data_points[i],
        s=15,
        color='gray',
        alpha=0.5,
        marker='o',
        label="Scenarios (40)" if i == 0 else ""
    )
    
    # Mean (Red Plus)
    plt.plot(
        x,
        scatter_means[i],
        marker='+',
        color='red',
        markersize=12,
        markeredgewidth=2,
        linestyle='None',
        label="Mean" if i == 0 else ""
    )
    
    # Percentile (Blue Dash)
    plt.plot(
        x,
        scatter_percentiles[i],
        marker='_',
        color='blue',
        markersize=20,
        markeredgewidth=3,
        linestyle='None',
        label=f"P{AP9_PCT_LABEL} Percentile" if i == 0 else ""
    )

plt.xticks(x_pos, scatter_categories)
plt.yscale('log')
plt.ylabel(r"Total Proton Fluence $\Phi$ ($\mathrm{cm}^{-2}$)")
plt.title(f"AP9 Perturbed Mean: Sampling Analysis (P{AP9_PCT_LABEL})\n(40 Scenarios per Case)")
plt.grid(True, which="both", alpha=0.3)
plt.legend(loc='upper left', frameon=True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "perturbed_sampling_scatter_JunNIEL_LabNormalized.png", dpi=300)
print("[SUCCESS] Saved perturbed_sampling_scatter_JunNIEL_LabNormalized.png")

# ============================================================
# PLOT 2: RESOLUTION VS TIME (CONTINUOUS)
# ============================================================
# Generate continuous time array
t_years = np.linspace(0, PLOT_MAX_YEARS, 301)
t_sec = t_years * SECYR

plt.figure(figsize=(8, 5))

for orbit_name, rates in time_plot_rates.items():
    # Calculate accumulated DDD over continuous time using percentile rate
    ddd_accum = rates['ddd_rate'] * t_sec
    
    # Calculate FWHM Quadrature (Continuous Line)
    fwhm_quad_t = np.sqrt(FWHM0_EV**2 + (K_QUAD * ddd_accum)**2)
    
    p = plt.plot(t_years, fwhm_quad_t, lw=2, label=f"{orbit_name} (Quad)")
    color = p[0].get_color()
    
    # Overlay Discrete Linear Points (1, 3, 5 years)
    for yrs in MISSION_YEARS:
        ddd_point = rates['ddd_rate'] * (yrs * SECYR)
        f_lin_point = FWHM0_EV + K_LIN * ddd_point
        
        lbl = f"{orbit_name} (Lin)" if yrs == 1 else ""
        plt.plot(
            yrs,
            f_lin_point,
            marker='x',
            markersize=8,
            markeredgewidth=2,
            color=color,
            linestyle='None',
            label=lbl
        )

plt.xlabel("Mission Duration (years)")
plt.ylabel("Energy Resolution FWHM (eV)")
plt.title(f"Degradation Forecast: Linear vs. Quadrature\n(Based on AP9 P{AP9_PCT_LABEL} Dose)")
plt.legend(loc="upper left")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "resolution_vs_time_JunNIEL_LabNormalized.png", dpi=300)
print("[SUCCESS] Saved resolution_vs_time_JunNIEL_LabNormalized.png")
plt.show()
