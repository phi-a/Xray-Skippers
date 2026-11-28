# %%
# X-ray Analysis v2 - Complete with Variable LaTeX Tables

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from lib.ArchiveLib import DatasetConfig, DATA_ROOT
from lib.calibration import energy_per_pair

# %% [markdown]
# ### Fractal Piece: Fe55 Characterization Tables and Normalized Plot ###

# %%
# === Configuration ===
c1 = "#2E4057"  # Deep blue-gray
c2 = "#D4896C"  # Warm terracotta
c3 = "#6B9080"  # Sage green
c4 = "#B4A5B0"  # Dusty mauve
c5 = "#E8B87E"  # Soft gold
c6 = "#5A7BA6"  # Muted steel blue
c7 = "#C17767"  # Clay rose
c8 = "#8B7E8A"  # Cool taupe
colors = [c2,c1,c3,c4,c5,c8]

# %%
# === Functions ===
def setup_datasets(*configs):
    """Setup datasets using DatasetConfig system."""
    dsets = []
    for cfg_name, label in configs:
        cfg = DatasetConfig(cfg_name)
        csv_path = cfg.processed_path(f"{cfg_name}.csv")
        dsets.append({
            'config': cfg,
            'path': csv_path,
            'label': label,
            'name': cfg_name
        })
    return dsets

def load_hist(path):
    """Load histogram section from CSV."""
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip(): break
            if line.startswith('#'): continue
            parts = line.strip().split(',')
            if len(parts) == 3:
                try: rows.append([float(x) for x in parts])
                except: continue
    return pd.DataFrame(rows, columns=['bin','cnt','fit'])

def load_meta(path):
    """Extract metadata from CSV."""
    m = {}
    with open(path) as f:
        for line in f:
            if line.startswith('#') or not line.strip(): continue
            parts = line.strip().split(',')
            if len(parts) == 2:
                k, v = parts[0], parts[1].strip()
                try: m[k] = float(v) if v not in ('','None','nan') else np.nan
                except: m[k] = v
    return m

def load_grades(path):
    """Load grade decomposition from CSV."""
    grades = []
    in_section = False
    
    with open(path) as f:
        for line in f:
            if '# Grade Decomposition' in line:
                in_section = True
                continue
            if in_section and ',' in line:
                parts = line.strip().split(',')
                if len(parts) >= 12:
                    try:
                        grades.append({
                            'grade': int(parts[0]),
                            'range': parts[1],
                            'n': int(parts[2]),
                            'npix': float(parts[3]),
                            'sig_obs': float(parts[5]),
                            'sig_exp': float(parts[10]),
                            'chi2': float(parts[11])
                        })
                    except: continue
    return grades

# === Processing ===
def process(dsets):
    """Process all datasets."""
    for d in dsets:
        d['df'] = load_hist(d['path'])
        d['meta'] = load_meta(d['path'])
        d['grades'] = load_grades(d['path'])
        
        m = d['meta']
        eps = energy_per_pair(m)
        g = m.get('gain_ADU_per_e', 1)
        
        d['df']['keV'] = d['df']['bin'] / g * eps / 1000
        d['df']['norm'] = d['df']['fit'] / d['df']['fit'].max()
        
        d['gain'] = g
        d['gain_err'] = m.get('gain_err_ADU_per_e', 0)
        d['fwhm'] = 2.355 * m.get('resolution_e', 0) * eps
        d['fwhm_err'] = 2.355 * m.get('resolution_err_e', 0) * eps
        ewindow_path = Path(d['config'].processed_path(f"{d['name']}_ewindow.csv"))
        if ewindow_path.exists():
            meta_ewindow = load_meta(ewindow_path)
            eps_ewindow = energy_per_pair(meta_ewindow)
            d['ka_fwhm'] = 2.355 * meta_ewindow.get('resolution_e', np.nan) * eps_ewindow
            d['ka_fwhm_err'] = 2.355 * meta_ewindow.get('resolution_err_e', np.nan) * eps_ewindow
        else:
            d['ka_fwhm'] = d['fwhm']
            d['ka_fwhm_err'] = d['fwhm_err']
        d['chi2'] = m.get('chisq', 0)
        d['ndf'] = m.get('ndf', 1)
        
        # Noise components
        d['sig_meas'] = m.get('resolution_e', 0)
        d['sig_fano'] = m.get('sigma_fano_e', 0)
        d['sig_read'] = m.get('sigma_readout_e', 0)
        d['sig_unex'] = m.get('sigma_unexplained_e', 0)
    
    return dsets

# === LaTeX Tables (Variable Datasets) ===
def latex_calibration(dsets):
    """Generate calibration table for N datasets."""
    tex = r"""\begin{table}[h]
\centering
\caption{Calibration and Resolution}
\label{tab:calibration}
\begin{tabular}{lccc}
\toprule
\textbf{Sample} & \textbf{Gain [ADU/e$^-$]} & \textbf{FWHM [eV]} & $\chi^2$/ndf \\
\midrule
"""
    for d in dsets:
        tex += f"{d['label']:<12} & "
        tex += f"${d['gain']:.2f} \\pm {d['gain_err']:.2f}$ & "
        tex += f"${d['fwhm']:.0f} \\pm {d['fwhm_err']:.0f}$ & "
        tex += f"{d['chi2']:.1f}/{d['ndf']:.0f} \\\\\n"
    
    tex += r"""\bottomrule
\end{tabular}
\end{table}"""
    return tex

def latex_noise(dsets):
    """Generate noise decomposition table for N datasets."""
    # Build header
    cols = 'l' + 'c' * len(dsets)
    headers = ' & '.join([f"\\textbf{{{d['label']}}}" for d in dsets])
    
    tex = rf"""\begin{{table}}[h]
\centering
\caption{{Noise decomposition [e$^-$]}}
\label{{tab:noise}}
\begin{{tabular}}{{{cols}}}
\toprule
\textbf{{Component}} & {headers} \\
\midrule
"""
    # Add rows
    components = [
        ('$\\sigma_{\\text{meas}}$', 'sig_meas'),
        ('$\\sigma_{\\text{fano}}$', 'sig_fano'),
        ('$\\sigma_{\\text{read}}$', 'sig_read'),
        ('$\\sigma_{\\text{inst}}$', 'sig_unex')
    ]
    
    for label, key in components:
        vals = ' & '.join([f"{d[key]:.2f}" for d in dsets])
        tex += f"{label} & {vals} \\\\\n"
    
    tex += r"""\bottomrule
\end{tabular}
\end{table}"""
    return tex

def latex_grades(dsets):
    """Generate grade table using only booktabs."""
    if not dsets or not dsets[0].get('grades'):
        return "% No grade data available"

    sample = dsets[0]['grades'][0]
    has_n = 'n' in sample
    sig_key = 'sig_meas' if 'sig_meas' in sample else 'sig_obs'

    tex = r"""\begin{table}[h]
\centering
\caption{Grade-wise Noise Decomposition}
\label{tab:grades}
\begin{tabular}{lccccccc}
\toprule
\textbf{Grade} & \textbf{Range} & \textbf{Sample} & $N$ & $\langle n_{\text{pix}} \rangle$ & $\sigma_{\text{meas}}$ [e$^-$] & $\sigma_{\text{exp}}$ [e$^-$] & $\chi^2$/dof \\
\midrule
"""

    n_grades = min(len(d['grades']) for d in dsets)

    for i in range(n_grades):
        for j, d in enumerate(dsets):
            gd = d['grades'][i]
            g = dsets[0]['grades'][i]

            grade_str = f"G{g['grade']}" if j == 0 else ""
            range_str = g['range'] if j == 0 else ""

            tex += f"{grade_str:<6} & {range_str:<10} & {d['label']:<10} & "
            tex += f"{gd['n'] if has_n else 0} & "
            tex += f"{gd['npix']:.1f} & "
            tex += f"{gd[sig_key]:.2f} & "
            tex += f"{gd['sig_exp']:.2f} & "
            tex += f"{gd['chi2']:.2f} \\\\\n"

        if i < n_grades - 1:
            tex += "\\midrule\n"

    tex += r"""\bottomrule
\end{tabular}
\end{table}"""
    return tex

def latex_kbeta(dsets, include_z=True):
    cols = "l" + "r" * (4 + int(include_z))
    
    head = (
        r"\begin{tabular}{" + cols + "}\n"
        r"\toprule" "\n"
        "Sample & $E_{K\\beta}$ [eV] & $\\Delta E_{\\beta-\\alpha}$ [eV] & "
        "Residual [eV] & $\\pm\\sigma$ [eV]"
        + (" & $z$" if include_z else "")
        + r" \\" "\n"
        r"\midrule" "\n"
    )
    
    rows = []
    for d in dsets:
        m = d["meta"]
        ekb = m.get("kb_energy_keV", 0.0) * 1000
        err = m.get("kb_energy_err_keV", 0.0) * 1000
        delta = m.get("deltaE_meas_eV", ekb - 5895)
        resid = m.get("kb_residual_eV", ekb - 6490)
        z = m.get("kb_residual_z", "")
        
        row = f"{d['label']} & {ekb:.1f} & {delta:.1f} & {resid:.1f} & {err:.1f}"
        if include_z:
            z_str = f"{float(z):.2f}" if z and str(z) != "nan" else ""
            row += f" & {z_str}"
        rows.append(row + r" \\" "\n")
    
    tail = r"\bottomrule" "\n" r"\end{tabular}"
    
    return head + "".join(rows) + tail

# === Visualization ===
def plot_spectra(dsets, xlim=(3,8), colors=None):
    """Overlay normalized spectra."""
    fig, ax = plt.subplots(figsize=(6,4), dpi=600)
    
    if colors is None:
        colors = plt.cm.tab10(np.linspace(0, 0.7, len(dsets)))
    
    for d, c in zip(dsets, colors):
        ax.plot(d['df']['keV'], d['df']['norm'], 
                label=f"{d['label']} ({d['fwhm']:.0f} eV)", 
                color=c, lw=1.0)
    
    widest = max(dsets, key=lambda d: d['fwhm'])
    x = widest['df']['keV'].to_numpy()
    y = widest['df']['norm'].to_numpy()
    peak_idx = int(np.argmax(y))
    half_max = 0.5
    left_idx = None
    right_idx = None
    
    for i in range(peak_idx - 1, -1, -1):
        if y[i] < half_max <= y[i + 1]:
            left_idx = i
            break
    
    for i in range(peak_idx, len(y) - 1):
        if y[i] >= half_max > y[i + 1]:
            right_idx = i
            break
    
    if left_idx is not None and right_idx is not None:
        x_left = np.interp(half_max, [y[left_idx], y[left_idx + 1]], [x[left_idx], x[left_idx + 1]])
        x_right = np.interp(half_max, [y[right_idx + 1], y[right_idx]], [x[right_idx + 1], x[right_idx]])
        ax.hlines(half_max, x_left, x_right, colors='black', linestyles='--', lw=1.2, zorder=3)
    
    ax.axvline(5.895, ls=':', c='gray', alpha=0.5, label='theo. peak')
    ax.axvline(6.490, ls=':', c='gray', alpha=0.5)
    ax.text(5.895, 0.2, 'Mn-Kα', ha='center', fontsize=8)
    ax.text(6.490, 0.2, 'Mn-Kβ', ha='center', fontsize=8)
    
    ax.set(xlabel='Energy (keV)', ylabel='Normalized Counts', 
           xlim=xlim, ylim=(0,1.05))
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    return fig

# === Main Pipeline ===
def analyze(*configs, colors=None, plot=True):
    """Complete analysis for variable datasets.
    
    Usage:
        results = analyze(
            ("RegOS_251006", "Pristine"),
            ("I002_r1300", "Irradiated"),
            ("lotem01_r1300", "Reference"),
            colors=["#C15A1F", "#3D2D76", "#4A4E69"]
        )
    """
    # Setup & process
    dsets = setup_datasets(*configs)
    dsets = process(dsets)
    
    # Generate outputs
    if plot:
        results = {
            'datasets': dsets,
            'plot': plot_spectra(dsets,xlim=(5,7) ,colors=colors),
            'table_calib': latex_calibration(dsets),
            'table_noise': latex_noise(dsets),
            'table_grades': latex_grades(dsets),
            'table_kbeta': latex_kbeta(dsets)
        }
    else:
        results = {
            'datasets': dsets,
            'table_calib': latex_calibration(dsets),
            'table_noise': latex_noise(dsets),
            'table_grades': latex_grades(dsets),
            'table_kbeta': latex_kbeta(dsets)
        }
    
    return results

# %%
# === ALL DATA r1300 ===
if __name__ == "__main__":
    results = analyze(
        ("lotem01_r1300A2", "NIA2"),
        ("lotem01_r1300A3", "NIA3"),
        ("I002_r1300A1", "IA1"),
        ("I002_r1300A2", "IA2"),
        ("I002_r1300A3", "IA3"),
        ("I002_r1300A4", "IA4"),     
        colors=colors,
        plot=False,
    )

    # Print all LaTeX tables
    print("\n" + "="*70)
    print("LaTeX Table 1: Calibration and Resolution")
    print("="*70)
    print(results['table_calib'])
    
    print("\n" + "="*70)
    print("LaTeX Table 2: Noise Decomposition")
    print("="*70)
    print(results['table_noise'])
    
    print("\n" + "="*70)
    print("LaTeX Table 3: Grade Decomposition")
    print("="*70)
    print(results['table_grades'])
    
    print("\n" + "="*70)
    print("LaTeX Table 4: K-beta Cross-check")
    print("="*70)
    print(results['table_kbeta'])
    
    print("\n✅ Copy tables to Overleaf")
    print("Requires: \\usepackage{booktabs}")
    
    # Show plot
    plt.show()

# %%
# === ALL DATA r100 ===
if __name__ == "__main__":
    results = analyze(
        ("lotem01_r100A2", "NIA2"),
        ("lotem01_r100A3", "NIA3"),
        ("I002_r100A1", "IA1"),
        ("I002_r100A2", "IA2"),
        ("I002_r100A3", "IA3"),
        ("I002_r100A4", "IA4"), 
        colors=colors,
        plot=False,
    )

    # Print all LaTeX tables
    print("\n" + "="*70)
    print("LaTeX Table 1: Calibration and Resolution")
    print("="*70)
    print(results['table_calib'])
    
    print("\n" + "="*70)
    print("LaTeX Table 2: Noise Decomposition")
    print("="*70)
    print(results['table_noise'])
    
    print("\n" + "="*70)
    print("LaTeX Table 3: Grade Decomposition")
    print("="*70)
    print(results['table_grades'])
    
    print("\n" + "="*70)
    print("LaTeX Table 4: K-beta Cross-check")
    print("="*70)
    print(results['table_kbeta'])
    
    print("\n✅ Copy tables to Overleaf")
    print("Requires: \\usepackage{booktabs}")
    
    # Show plot
    plt.show()

# %%
# === PLOT NIr1300 ===
if __name__ == "__main__":
    results = analyze(
        ("lotem01_r1300A2", "NIA2"),
        ("lotem01_r1300A3", "NIA3"),
        colors=colors,
        plot=True,
    )
    # Show plot
    plt.show()

# === PLOT Ir1300 ===
if __name__ == "__main__":
    results = analyze(
        ("I002_r1300A1", "IA1"),
        ("I002_r1300A2", "IA2"),
        ("I002_r1300A3", "IA3"), 
        ("I002_r1300A4", "IA4"),
        colors=colors,
        plot=True,
    )
    # Show plot
    plt.show()

# === PLOT NIr100 ===
if __name__ == "__main__":
    results = analyze(
        ("lotem01_r100A2", "NIA2"),
        ("lotem01_r100A3", "NIA3"),
        colors=colors,
        plot=True,
    )
    # Show plot
    plt.show()
    
# === PLOT Ir100 ===
if __name__ == "__main__":
    results = analyze(
        ("I002_r100A1", "IA1"),
        ("I002_r100A2", "IA2"),
        ("I002_r100A3", "IA3"), 
        ("I002_r100A4", "IA4"),
        colors=colors,
        plot=True,
    )
    # Show plot
    plt.show()

# %%
# === PLOT Ir1300 and Ir1300T ===
if __name__ == "__main__":
    results = analyze(
        ("I002_r1300A1", "IA1"),
        ("I002_r1300A2", "IA2"),
        ("I002_r1300A3", "IA3"), 
        ("I002_r1300A4", "IA4"),
        colors=colors,
        plot=True,
    )
    # Show plot
    plt.show()

# === PLOT Ir1300T ===
if __name__ == "__main__":
    results = analyze(
        ("I002_r1300A1T", "IA1T"),
        ("I002_r1300A2T", "IA2T"),
        ("I002_r1300A3T", "IA3T"),
        colors=colors,
        plot=True,
    )
    # Show plot
    plt.show()

# === PLOT Ir1300T Full vs Trimmed for A1 ===
if __name__ == "__main__":
    # Analyze 2+ datasets
    results = analyze(
        ("I002_r1300A1", "IA1"),
        ("I002_r1300A1T", "IA1T50"),
        ("I002_r1300A1T300", "IA1T300"),
        colors=colors,
        plot=True,
    )

    # Show plot
    plt.show()

# %%
# === BEST NIr100 vs BEST Ir100A4 ===
# colors = []
if __name__ == "__main__":
    results = analyze(
        ("lotem01_r100A2", "NIA2"),
        ("I002_r100A4", "IA4"),
        colors=colors,
        plot=True,
    )    
    # Show plot
    plt.show()
# === BEST NIr100A2 vs BEST Ir100A3 ===
if __name__ == "__main__":
    results = analyze(
        ("lotem01_r100A2", "NIA2"),
        ("I002_r100A3", "IA3"),
        colors=colors,
        plot=True,
    )    
    # Show plot
    plt.show()

# %% [markdown]
# ### Fractal Piece: Horizontal Charge Transfer Grouped Figure ###

# %%
def load_ytransfer(path):
    """Extract y-transfer ridge and fit params from CSV."""
    x, y = [], []
    slope, intercept = None, None
    in_section = False
    
    with open(path) as f:
        for line in f:
            if '# Y-Transfer Calibration' in line:
                in_section = True
                continue
            if in_section:
                parts = line.strip().split(',')
                if len(parts) == 2:
                    key, val = parts[0], parts[1]
                    if key == 'slope':
                        slope = float(val)
                    elif key == 'intercept':
                        intercept = float(val)
                    elif key != 'ridge_x_roi':
                        try:
                            x.append(float(parts[0]))
                            y.append(float(parts[1]))
                        except: continue
    
    return np.array(x), np.array(y), slope, intercept

def plot_ytransfer(*configs, colors=None):
    """Overlay y-transfer ridges with fit lines, m/b shown in legend."""
    fig, ax = plt.subplots(figsize=(6,4), dpi=100)
    
    if colors is None:
        colors = plt.cm.tab10(np.linspace(0, 0.7, len(configs)))
    
    for (cfg_name, label), c in zip(configs, colors):
        cfg = DatasetConfig(cfg_name)
        path = cfg.processed_path(f"{cfg.name}.csv")
        
        x, y, m, b = load_ytransfer(path)
        if len(x) == 0:
            continue
        
        ratio = m / b if (m is not None and b not in (None, 0)) else None
        label_text = f"{label} (m/b={ratio:.2e})" if ratio is not None else label
        
        # Ridge and fit line
        ax.plot(x, y, label=label_text, color=c, lw=1.5, alpha=0.5)
        if m is not None and b is not None:
            x_fit = np.array([x.min(), x.max()])
            y_fit = m * x_fit + b
            ax.plot(x_fit, y_fit, color=c, lw=2, ls='--', alpha=0.9)

    ax.set_title('Horizontal (y) Charge Transfer')
    ax.set_xlabel('Y Position [px]')
    ax.set_ylabel('Peak Flux [ADU]')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    return fig


# %%
# r650
if __name__ == "__main__":

    plot_ytransfer(
        ("lotem01_r1300A2", "NIA2"),
        ("lotem01_r1300A3", "NIA3"),
        ("I002_r1300A1", "IA1"),
        ("I002_r1300A2", "IA2"),
        ("I002_r1300A3", "IA3"),
        ("I002_r1300A4", "BA4"),          
        colors = colors 
    )
    
    plt.show()

# %%
# Horizontal (y) Charge Transfer Plots - ALL DATA r100
if __name__ == "__main__":

    plot_ytransfer(
        ("lotem01_r100A2", "NIA2"),
        ("lotem01_r100A3", "NIA3"),
        ("I002_r100A1", "IA1"),
        ("I002_r100A2", "IA2"),
        ("I002_r100A3", "IA3"),
        ("I002_r100A4", "IA4"),          
        colors = colors 
    )
    
    plt.show()

    # Horizontal (y) Charge Transfer Plots - ALL DATA r1300
if __name__ == "__main__":

    plot_ytransfer(
        ("lotem01_r1300A2", "NIA2"),
        ("lotem01_r1300A3", "NIA3"),
        ("I002_r1300A1", "IA1"),
        ("I002_r1300A2", "IA2"),
        ("I002_r1300A3", "IA3"),
        ("I002_r1300A4", "IA4"),          
        colors = colors 
    )
    
    plt.show()


