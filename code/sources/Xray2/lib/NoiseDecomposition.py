# lib/NoiseDecomposition.py
import numpy as np
from src.extract import GRADE_MAP
from lib.fe55fit import fit_fe55, estimate_roi_from_fit

def decompose(cfg, data, pipe, bins=2000, peak_height=0.10, 
              prominence=150):
    """
    Grade-wise noise decomposition.
    
    Parameters
    ----------
    cfg : DatasetConfig
    data : structured array, filtered X-ray events
    pipe : Pipeline instance
    bins : int, histogram bins
    peak_height : float, peak detection threshold
    prominence : float, peak prominence
    sigma_roi : float, number of sigma for auto-ROI bounds
    
    Returns
    -------
    results : list of grade decomposition results
    """
    sig_os = np.median(pipe.sigma())
    
    # Use ROI from cfg (must be set before calling this function)
    roi = cfg.roi
    if roi is None:
        raise ValueError("cfg.roi must be set before calling decompose()")
    
    print(f"Using ROI: [{roi[0]:.0f}, {roi[1]:.0f}] ADU for all grades\n")
    
    # grades: (grade_int, grade_name)
    grades = [
        (GRADE_MAP['single'], 'single'),
        (GRADE_MAP['2-split'], '2-split'),
        (GRADE_MAP['L-split'], 'L-split'),
        (GRADE_MAP['C-split'], 'C-split'),
        (GRADE_MAP['extended'], 'extended')
    ]
    
    results = []
    
    for grade_int, grade_name in grades:
        # Filter by grade using the 'label' field
        m = (data['label'] == grade_int)
        sub = data[m]
        
        if len(sub) < 50:
            continue
        
        # Fit with pre-determined ROI (no auto-detection per grade)
        fit = fit_fe55(sub['flux'], bins=bins, roi=roi, 
                       peak_height=peak_height, prominence=prominence)
        m1, s1 = fit['opt'][0], fit['opt'][1]
        
        gain = m1 / cfg.ref_e
        sig = s1 / gain
        
        sig_fano = np.sqrt(cfg.fano * cfg.ref_e)
        sig_read = sig_os / gain
        npix = sub['npix'].mean()
        sig_read_npx = np.sqrt(npix) * sig_read
        sig_exp = np.sqrt(sig_fano**2 + sig_read_npx**2)
        sig_read1 = np.sqrt(cfg.nsamp) * sig_read
        
        results.append({
            'grade': grade_int,
            'grade_name': grade_name,
            'n': len(sub),
            'npix': npix,
            'gain': gain,
            'sig_meas': sig,
            'sig_fano': sig_fano,
            'sig_read_npx': sig_read_npx,
            'sig_read': sig_read,
            'sig_read1': sig_read1,
            'sig_exp': sig_exp, 
            'chi2': fit['chi2']/fit['ndf']
        })
    
    return results

def report(res, mode: str = "table"):
    """
    Print grade-wise noise decomposition results.

    Parameters
    ----------
    res : list[dict]
        Output of decompose(...).
    mode : {"table","long"}
        "table" prints one wide row per grade with all columns.
        "long" prints a multi-line block per grade.
    """
    if not res:
        print("No results.")
        return

    # Helper to fmt numbers safely
    def fmt(val, nd=1):
        if val is None:
            return "—"
        try:
            return f"{val:.{nd}f}"
        except Exception:
            return str(val)

    if mode == "long":
        print("\n" + "=" * 72)
        print("Grade-wise noise decomposition (detailed)")
        print("=" * 72)
        for r in res:
            print(f"\n{r.get('grade_name','?')}  (G{r.get('grade','?')})  n={r.get('n','?')}")
            print(f"  <npix>        : {fmt(r.get('npix'), 2)}")
            print(f"  gain (ADU/e-) : {fmt(r.get('gain'), 4)}")
            print(f"  σ_meas (e-)   : {fmt(r.get('sig_meas'), 2)}")
            print(f"  σ_fano (e-)   : {fmt(r.get('sig_fano'), 2)}")
            print(f"  σ_read (e-)   : {fmt(r.get('sig_read'), 3)}  (per pixel)")
            print(f"  σ_read_npx (e-): {fmt(r.get('sig_read_npx'), 2)}  (cluster)")
            print(f"  σ_read1 (e-)  : {fmt(r.get('sig_read1'), 2)}")
            print(f"  σ_exp (e-)    : {fmt(r.get('sig_exp'), 2)}")
            print(f"  χ²/dof        : {fmt(r.get('chi2'), 2)}")
        print("\n" + "=" * 72)
        return

    # Default: table with all columns
    cols = [
        ("Grade",      lambda r: r.get('grade_name','?')),
        ("N",          lambda r: f"{r.get('n','?')}"),
        ("<npx>",      lambda r: fmt(r.get('npix'), 2)),
        ("gain",       lambda r: fmt(r.get('gain'), 4)),
        ("σ_meas",     lambda r: fmt(r.get('sig_meas'), 2)),
        ("σ_fano",     lambda r: fmt(r.get('sig_fano'), 2)),
        ("σ_read",     lambda r: fmt(r.get('sig_read'), 3)),
        ('σ_read1',    lambda r: fmt(r.get('sig_read1'), 2)),
        ("σ_read_npx", lambda r: fmt(r.get('sig_read_npx'), 2)),
        ("σ_exp",      lambda r: fmt(r.get('sig_exp'), 2)),
        ("χ²/dof",     lambda r: fmt(r.get('chi2'), 2)),
    ]

    # Compute column widths
    widths = []
    for header, accessor in cols:
        col_vals = [accessor(r) for r in res]
        w = max(len(header), max(len(str(v)) for v in col_vals))
        widths.append(w)

    # Print
    total_width = sum(widths) + 3 * (len(cols) - 1)
    print("\n" + "=" * total_width)
    # Header
    header_line = "   ".join(h.ljust(w) for (h, _), w in zip(cols, widths))
    print(header_line)
    print("-" * total_width)

    # Rows
    for r in res:
        row = "   ".join(accessor(r).ljust(w) for (__, accessor), w in zip(cols, widths))
        print(row)

    print("=" * total_width)