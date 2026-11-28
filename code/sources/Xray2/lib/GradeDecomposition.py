# lib/GradeDecomposition.py
"""
Grade-wise analysis: noise decomposition and morphology statistics.
"""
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

def noise_report(res, mode: str = "table"):
    """
    Print grade-wise noise decomposition results.
    """
    if not res:
        print("No results.")
        return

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

    # Default: table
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

    widths = []
    for header, accessor in cols:
        col_vals = [accessor(r) for r in res]
        w = max(len(header), max(len(str(v)) for v in col_vals))
        widths.append(w)

    total_width = sum(widths) + 3 * (len(cols) - 1)
    print("\n" + "=" * total_width)
    header_line = "   ".join(h.ljust(w) for (h, _), w in zip(cols, widths))
    print(header_line)
    print("-" * total_width)

    for r in res:
        row = "   ".join(accessor(r).ljust(w) for (__, accessor), w in zip(cols, widths))
        print(row)

    print("=" * total_width)


def compute_morphology(data, pipe):
    """Compute morphology (grade distribution) from X-ray data.
    
    Parameters
    ----------
    data : structured array
        Filtered X-ray events (from pipe.filtered)
    pipe : Pipeline
        Pipeline instance with _dataset containing all candidates
    
    Returns
    -------
    dict with grade counts and file info
    """
    # Count all grade events from input data
    n_single = int(np.sum(data['label'] == GRADE_MAP['single']))
    n_2split = int(np.sum(data['label'] == GRADE_MAP['2-split']))
    n_lsplit = int(np.sum(data['label'] == GRADE_MAP['L-split']))
    n_ntrail = int(np.sum(data['label'] == GRADE_MAP['C-split']))
    n_extended = int(np.sum(data['label'] == GRADE_MAP['extended']))
    
    # Total
    total = n_single + n_2split + n_lsplit + n_ntrail + n_extended
    
    # Get file count from pipeline
    n_files = 0
    if pipe._dataset is not None and 'indices' in pipe._dataset:
        n_files = len(pipe._dataset['indices'])
    
    return {
        'single': n_single,
        '2-split': n_2split,
        'L-split': n_lsplit,
        'C-split': n_ntrail,
        'extended': n_extended,
        'total': total,
        'n_files': n_files,
    }


def grade_report(pipe, cfg, filter_dict=None, show_plot=True):
    """
    Generate a comprehensive report of the detection pipeline.
    
    This explains where events come from and where they go at each stage.
    
    Parameters
    ----------
    pipe : Pipeline
        Pipeline instance with loaded dataset
    cfg : DatasetConfig
        Configuration object
    filter_dict : dict, optional
        Filter to apply (if None, uses cfg.filter)
    show_plot : bool
        Whether to show visualization
    
    Returns
    -------
    dict with all statistics
    """
    import matplotlib.pyplot as plt
    
    if pipe._dataset is None:
        raise ValueError("No dataset loaded. Call pipe.load() first.")
    
    # === STAGE 1: Raw Detection ===
    all_candidates = pipe._dataset['candidates']
    n_files = len(pipe._dataset['indices'])
    n_total = len(all_candidates)
    
    # Active area dimensions
    (xaa0, xaa1), (yaa0, yaa1) = cfg.aa
    area_pixels = (xaa1 - xaa0) * (yaa1 - yaa0)
    n_rows = yaa1 - yaa0
    
    print("=" * 70)
    print("X-RAY DETECTION PIPELINE REPORT")
    print("=" * 70)
    print(f"\nDataset: {cfg.name}")
    print(f"Files processed: {n_files}")
    print(f"Active area: {xaa1-xaa0} × {yaa1-yaa0} = {area_pixels:,} pixels")
    print(f"Active area: {xaa1-xaa0} × {yaa1-yaa0} = {area_pixels:,} pixels")
    
    print("\n" + "-" * 70)
    print("STAGE 1: CLUSTER DETECTION")
    print("-" * 70)
    print(f"Detection threshold: {cfg.threshold}σ above overscan noise")
    print(f"Split threshold: {getattr(cfg, 'split_threshold', cfg.threshold/2)}σ")
    print(f"Pixel range: {cfg.min_pix} - {cfg.max_pix} pixels per cluster")
    print(f"\n→ Total clusters detected: {n_total:,}")
    print(f"  Rate: {n_total/n_files:.1f} clusters/file")
    print(f"  Density: {n_total/n_files/area_pixels*1e6:.2f} clusters/Mpixel/file")
    
    # === STAGE 2: Grade Assignment ===
    print("\n" + "-" * 70)
    print("STAGE 2: GRADE CLASSIFICATION")
    print("-" * 70)
    
    grade_names = ['single', '2-split', 'L-split', 'C-split', 'extended']
    grade_counts = {}
    
    print(f"\n{'Grade':<12} {'Count':>8} {'Fraction':>10} {'Description'}")
    print("-" * 60)
    
    descriptions = {
        'single': '1 pixel above split threshold',
        '2-split': '2 adjacent pixels (horiz/vert)',
        'L-split': '3 pixels in L-shape or 4 pixel square',
        'C-split': '3+ pixels in column trail',
        'extended': '5+ pixels or complex shape (non-column trails)'
    }
    
    for gname in grade_names:
        gint = GRADE_MAP[gname]
        count = int(np.sum(all_candidates['label'] == gint))
        grade_counts[gname] = count
        frac = count / n_total * 100 if n_total > 0 else 0
        print(f"{gname:<12} {count:>8,} {frac:>9.1f}%  {descriptions[gname]}")
    
    total_graded = sum(grade_counts.values())
    ungraded = n_total - total_graded
    print("-" * 60)
    print(f"{'Total graded':<12} {total_graded:>8,} {total_graded/n_total*100:>9.1f}%")
    if ungraded > 0:
        print(f"{'Ungraded':<12} {ungraded:>8,} {ungraded/n_total*100:>9.1f}%  (grade=0 or unknown)")
    
    # === STAGE 3: Energy/Spatial Filtering ===
    print("\n" + "-" * 70)
    print("STAGE 3: ENERGY & SPATIAL FILTERING")
    print("-" * 70)
    
    filt = filter_dict if filter_dict else getattr(cfg, 'filter', {})
    
    print("\nActive filters:")
    for k, v in filt.items():
        if v is not None:
            print(f"  {k}: {v}")
    
    # Apply filter
    pipe.reset_filter()
    if filt:
        pipe.set_filter(filt)
    filtered = pipe.filtered
    n_filtered = len(filtered)
    
    print(f"\n→ After filtering: {n_filtered:,} events")
    print(f"  Pass rate: {n_filtered/n_total*100:.1f}% of all detected")
    print(f"  Rate: {n_filtered/n_files:.1f} events/file")
    
    # Grade breakdown after filtering
    print("\nGrade distribution after filtering:")
    print(f"{'Grade':<12} {'Before':>8} {'After':>8} {'Kept':>8}")
    print("-" * 40)
    
    filtered_grades = {}
    for gname in grade_names:
        gint = GRADE_MAP[gname]
        before = grade_counts[gname]
        after = int(np.sum(filtered['label'] == gint))
        filtered_grades[gname] = after
        if before > 0:
            kept = (after / before) * 100.0
        else:
            kept = 0.0
        print(f"{gname:<12} {before:>8,} {after:>8,} {kept:>7.1f}%")
    
    # === STAGE 4: What happened to the events? ===
    print("\n" + "-" * 70)
    print("EVENT ACCOUNTING: Where did they go?")
    print("-" * 70)
    
    # Compute losses at each stage
    flux_min = filt.get('flux_min', 0)
    flux_max = filt.get('flux_max', np.inf)
    grade_filter = filt.get('grade_filter', None)
    
    # Events outside energy window
    if flux_min or flux_max < np.inf:
        below_energy = np.sum(all_candidates['flux'] < flux_min) if flux_min else 0
        above_energy = np.sum(all_candidates['flux'] > flux_max) if flux_max < np.inf else 0
        in_energy = n_total - below_energy - above_energy
        print(f"\nEnergy window [{flux_min:.0e}, {flux_max:.0e}] ADU:")
        print(f"  Below window: {below_energy:,} ({below_energy/n_total*100:.1f}%)")
        print(f"  Above window: {above_energy:,} ({above_energy/n_total*100:.1f}%)")
        print(f"  In window: {in_energy:,} ({in_energy/n_total*100:.1f}%)")
    
    # Events filtered by grade
    if grade_filter:
        excluded_grades = [g for g in grade_names if g not in grade_filter]
        n_excluded_grade = sum(grade_counts[g] for g in excluded_grades)
        print(f"\nGrade filter {grade_filter}:")
        print(f"  Excluded grades {excluded_grades}: {n_excluded_grade:,} events")
    
    # === Summary Statistics ===
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    # Compute morphology for filtered data
    morphology = compute_morphology(filtered, pipe)
    
    # X-ray like events (good grades, reasonable energy)
    good_grades = ['single', '2-split', 'L-split', 'C-split']
    n_good_grade = sum(grade_counts[g] for g in good_grades)
    
    print(f"\nPhysics interpretation (all detected):")
    print(f"  'Good' grades (single→C-split): {n_good_grade:,} ({n_good_grade/n_total*100:.1f}%)")
    print(f"  Extended (total): {grade_counts['extended']:,} ({grade_counts['extended']/n_total*100:.1f}%)")
    
    # Final selected sample
    n_final_good = sum(filtered_grades[g] for g in good_grades)
    print(f"\n  Final selected (good grades + filters): {n_final_good:,}")
    if n_good_grade > 0:
        print(f"  Selection efficiency: {n_final_good/n_good_grade*100:.1f}% of good-grade events")
    
    # Simple rate: events per file
    rate_per_file = n_filtered / n_files if n_files > 0 else 0
    print(f"\n  Rate: {rate_per_file:.1f} filtered events/file")
    
    # Normalized rate per file per CCD row to compare across datasets
    norm_rate = n_filtered / (n_files * n_rows) if (n_files > 0 and n_rows > 0) else 0
    print(f"  Normalized rate: {norm_rate:.3f} events/file/row")
    
    # Build stats dict
    stats = {
        'n_files': n_files,
        'n_rows': n_rows,
        'area_pixels': area_pixels,
        'n_total': n_total,
        'grade_counts': grade_counts,
        'n_filtered': n_filtered,
        'filtered_grades': filtered_grades,
        'rate_per_file': rate_per_file,
        'rate_per_file_per_row': norm_rate,
        'morphology': morphology,
    }
    
    # === Visualization ===
    if show_plot:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        
        # Panel 1: Grade distribution (all candidates)
        ax = axes[0]
        colors_grade = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c', '#95a5a6']
        counts = [grade_counts[g] for g in grade_names]
        bars = ax.bar(grade_names, counts, color=colors_grade, edgecolor='black', linewidth=0.5)
        ax.set_ylabel('Count')
        ax.set_title(f'All Detected Clusters\n(n={n_total:,})')
        ax.tick_params(axis='x', rotation=45)
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + n_total*0.01,
                   f'{count/n_total*100:.0f}%', ha='center', va='bottom', fontsize=9)
        
        # Panel 2: Grade distribution after filter
        ax = axes[1]
        counts_filt = [filtered_grades[g] for g in grade_names]
        bars = ax.bar(grade_names, counts_filt, color=colors_grade, edgecolor='black', linewidth=0.5)
        ax.set_ylabel('Count')
        ax.set_title(f'After Filtering\n(n={n_filtered:,})')
        ax.tick_params(axis='x', rotation=45)
        for bar, count in zip(bars, counts_filt):
            if count > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + n_filtered*0.01,
                       f'{count/n_filtered*100:.0f}%', ha='center', va='bottom', fontsize=9)
        
        # Panel 3: Flux histogram showing what's kept
        ax = axes[2]
        flux_all = all_candidates['flux']
        ax.hist(flux_all, bins=500, alpha=0.5, label=f'All ({n_total:,})', color='gray')
        if n_filtered > 0:
            ax.hist(filtered['flux'], bins=100, alpha=0.7, label=f'Selected ({n_filtered:,})', color='#3498db')
        if flux_min:
            ax.axvline(flux_min, color='red', ls='--', lw=1.5, label=f'flux_min={flux_min:.0e}')
        if flux_max < np.inf:
            ax.axvline(flux_max, color='red', ls='--', lw=1.5, label=f'flux_max={flux_max:.0e}')
        ax.set_xlabel('Flux (ADU)')
        ax.set_ylabel('Count')
        ax.set_title('Energy Distribution')
        ax.legend(fontsize=8)
        ax.set_yscale('log')
        ax.set_xlim(0, 1e6)
        
        plt.tight_layout()
        plt.show()
        
        stats['figure'] = fig
    
    return stats



