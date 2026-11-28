# Add to your notebook
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

def plot_overscan_idx(pipe, idx, cfg):
    """
    Clear view: what pixels are masked and why.
    
    Layout: 2x2 grid
    - Top row: Pre-mask and post-mask histograms
    - Bottom row: Raw overscan with mask overlay, binary mask
    """
    # Extract
    if idx not in pipe._cache:
        pipe.extract_file(idx)
    
    res = pipe._cache[idx]
    os_raw = res['images']['os_raw']
    os_masked = res['images']['os_masked']
    stats = res['stats']
    sigma = res['sigma']
    
    # Get actual nsigma used
    nsig = stats.get('nsigma', getattr(cfg, 'overscan_nsigma', 5))
    
    # Compute mask
    mask = ~np.isnan(os_masked)
    hot = ~mask  # True where pixel is masked
    
    # Statistics
    n_total = os_raw.size
    n_hot = np.sum(hot)
    pct = n_hot / n_total * 100
    
    med = np.median(os_raw[mask]) if np.any(mask) else np.nan
    mad = stats['mad']
    
    # Figure - 1 row, 2 columns: Histograms side by side
    fig = plt.figure(figsize=(16, 5))
    
    # === LEFT: Pre-mask histogram ===
    ax1 = plt.subplot(1, 2, 1)
    
    bins = 100
    ax1.hist(os_raw.flatten(), bins=bins, alpha=0.4, color='gray', 
             label='All', density=True, zorder=1)
    
    if np.any(mask):
        ax1.hist(os_raw[mask].flatten(), bins=bins, alpha=0.7, 
                 color='steelblue', label='Kept', density=True, zorder=2)
    
    if np.any(hot):
        ax1.hist(os_raw[hot].flatten(), bins=bins, alpha=0.9, 
                 color='red', label='Masked', density=True, zorder=3)
    
    # Mark threshold lines
    if not np.isnan(med):
        thresh = nsig * mad * 1.4826
        ax1.axvline(med, color='black', ls='--', lw=2, label=f'Median={med:.1f}')
        ax1.axvline(med - thresh, color='red', ls=':', lw=2, alpha=0.5)
        ax1.axvline(med + thresh, color='red', ls=':', lw=2, alpha=0.5, 
                    label=f'±{nsig}σ ({thresh:.1f})')
    
    ax1.set_xlabel('ADU')
    ax1.set_ylabel('Density')
    ax1.set_title(f'Pre-Mask Distribution\n{nsig}σ threshold', fontsize=11, pad=8)
    ax1.legend(fontsize=9, loc='upper right')
    ax1.grid(alpha=0.3, which='both')
    
    # Use log scale for moderate masking (0.1% - 10%)
    # Too sparse (<0.1%): not informative, just 1-2 bars
    # Heavy (>10%): linear scale shows it well
    if 0.1 <= pct <= 10.0 and np.any(hot):
        ax1.set_yscale('log')
        ax1.set_xscale('log')
        ax1.set_ylabel('Density (log)')
        ax1.set_xlabel('ADU (log)')
        ax1.set_title(f'Pre-Mask Distribution (log-log)\n{nsig}σ threshold', fontsize=11, pad=8)
    
    # === RIGHT: Post-mask histogram ===
    ax2 = plt.subplot(1, 2, 2)
    
    if np.any(mask):
        clean = os_raw[mask]
        
        ax2.hist(clean.flatten(), bins=100, alpha=0.7, 
                 color='steelblue', label='Clean data', density=True)
        
        clean_med = np.median(clean)
        clean_std = np.std(clean)
        
        ax2.axvline(clean_med, color='black', ls='--', lw=2, 
                    label=f'Median={clean_med:.1f}')
        ax2.axvline(clean_med + clean_std, color='orange', ls=':', lw=1.5, alpha=0.7)
        ax2.axvline(clean_med - clean_std, color='orange', ls=':', lw=1.5, alpha=0.7,
                    label=f'±1σ={clean_std:.2f}')
        
        ax2.set_xlabel('ADU')
        ax2.set_ylabel('Density')
        ax2.set_title(f'Post-Mask Distribution\nσ_read = {sigma:.2f} ADU', 
                      fontsize=11, pad=8)
        ax2.legend(fontsize=9, loc='upper right')
        ax2.grid(alpha=0.3)
    else:
        ax2.text(0.5, 0.5, 'All pixels masked!\nNo clean data.', 
                 ha='center', va='center', transform=ax2.transAxes,
                 fontsize=12, color='red', weight='bold')
        ax2.set_title('Post-Mask Distribution', fontsize=11, pad=8)
    # Summary
    info = f"File {idx} | MAD={mad:.2f} | "
    info += f"Clean: {n_total - n_hot}/{n_total} ({100-pct:.3f}%)"
    
    fig.text(0.5, 0.96, info, ha='center', fontsize=12,
             bbox=dict(boxstyle='round', fc='white', alpha=0.9))
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()
    
    # === SEPARATE FIGURE: Overscan Images Side-by-Side ===
    fig2, (ax_img, ax_mask) = plt.subplots(1, 2, figsize=(12, 10))
    
    # Adjust spacing to minimize white space
    plt.subplots_adjust(wspace=0.05)
    
    # Left: Raw with mask overlay
    mu, sig = np.mean(os_raw), np.std(os_raw)
    vmin, vmax = mu - 3*sig, mu + 3*sig
    
    ax_img.imshow(os_raw, cmap='viridis', vmin=vmin, vmax=vmax, 
                  aspect='equal', origin='lower', interpolation='nearest')
    
    # Overlay masked pixels in yellow
    if np.any(hot):
        hot_overlay = np.zeros((*os_raw.shape, 4))
        hot_overlay[hot] = [1, 1, 0, 0.9]
        ax_img.imshow(hot_overlay, aspect='equal', origin='lower')
    
    ax_img.set_title(f'Overscan + Mask Overlay\n{n_hot}/{n_total} masked ({pct:.3f}%)', 
                     fontsize=13, pad=10)
    ax_img.set_xlabel('Column [px]', fontsize=11)
    ax_img.set_ylabel('Row [px]', fontsize=11)
    
    # Right: Binary mask
    mask_img = np.ones_like(os_raw)
    mask_img[hot] = 0
    
    cmap_mask = ListedColormap(['white', 'black'])
    
    im_mask = ax_mask.imshow(mask_img, cmap=cmap_mask, vmin=0, vmax=1, 
                             aspect='equal', origin='lower', interpolation='nearest')
    ax_mask.set_title('Mask\nWhite=Reject | Black=Keep', fontsize=13, pad=10)
    ax_mask.set_xlabel('Column [px]', fontsize=11)
    ax_mask.set_ylabel('Row [px]', fontsize=11)
    
    cbar = plt.colorbar(im_mask, ax=ax_mask, ticks=[0, 1])
    cbar.ax.set_yticklabels(['Masked', 'Kept'])
    
    fig2.suptitle(f'File {idx} Overscan Detail', fontsize=14, y=0.98)
    plt.tight_layout()
    plt.show()
    
    # Print diagnostics
    print(f"\n{'='*60}")
    print(f"Overscan Mask Diagnostics - File {idx}")
    print(f"{'='*60}")
    print(f"Shape:         {os_raw.shape} (H×W)")
    print(f"Total pixels:  {n_total}")
    print(f"Masked:        {n_hot} ({pct:.3f}%)")
    print(f"Kept:          {n_total - n_hot} ({100-pct:.3f}%)")
    print(f"\nMedian:        {med:.2f} ADU")
    print(f"MAD:           {mad:.2f} ADU")
    print(f"σ (1.4826*MAD): {mad*1.4826:.2f} ADU")
    print(f"{nsig}σ threshold:  ±{nsig*mad*1.4826:.2f} ADU")
    print(f"\nFinal σ_read:  {sigma:.2f} ADU")
    print(f"{'='*60}\n")
    
    # Warning if too much masked
    if pct > 50:
        print(f"⚠️  WARNING: {pct:.1f}% masked - threshold too aggressive!")
        print("   Consider increasing nsigma or checking overscan region.")
    elif pct > 20:
        print(f"⚠️  CAUTION: {pct:.1f}% masked - may be too aggressive.")
    
    return (fig, fig2), (ax1, ax2)

def plot_overscan_dataset(pipe, cfg, method="mad", adu_threshold=None, show=False):
    """
    Plot overscan noise (stddev) for each file in the dataset.
    
    Parameters
    ----------
    pipe : Pipeline object with loaded dataset
    cfg : DatasetConfig
    method : str, "mad" or "std"
    adu_threshold : float or None, absolute ADU threshold (excludes if |sigma| > threshold)
    show : bool, if True creates plot, if False skips plotting
    
    Returns
    -------
    file_nums : list
    sigmas : ndarray
    outliers : list of file indices to exclude
    """
    nsigma = cfg.nsigma_os

    if not pipe._dataset:
        raise ValueError("No dataset loaded. Run pipe.load() first.")
    
    indices = pipe._dataset['indices']
    
    file_nums = []
    sigmas = []
    
    for idx in indices:
        sigma = pipe._dataset['meta'].get(idx, {}).get('sigma')
        if sigma is not None:
            file_nums.append(idx)
            sigmas.append(sigma)
        else:
            print(f"Warning: No sigma for file {idx}")
    
    sigmas = np.array(sigmas)
    
    # Determine outliers
    if adu_threshold is not None:
        outlier_mask = np.abs(sigmas) > adu_threshold
    else:
        mean_sigma = np.mean(sigmas)
        std_sigma = np.std(sigmas)
        outlier_mask = np.abs(sigmas - mean_sigma) > nsigma * std_sigma
    
    outlier_indices = np.array(file_nums)[outlier_mask].tolist()
    
    # Plot only if requested
    if show:
        fig, ax = plt.subplots(figsize=(12, 5))
        
        ax.plot(file_nums, sigmas, 'o-', markersize=5, alpha=0.7, color='steelblue')
        
        if len(outlier_indices) > 0:
            outlier_sigmas = sigmas[outlier_mask]
            ax.plot(outlier_indices, outlier_sigmas, 'ro', markersize=8, 
                    label=f'Outliers (n={len(outlier_indices)})', zorder=5)
        
        median_sigma = np.median(sigmas)
        ax.axhline(median_sigma, color='g', linestyle='--', linewidth=2,
                   label=f'Median: {median_sigma:.2f} ADU')
        
        if adu_threshold is not None:
            ax.axhline(adu_threshold, color='r', linestyle=':', linewidth=2)
            ax.axhline(-adu_threshold, color='r', linestyle=':', linewidth=2)
            ax.fill_between(file_nums, 
                             -adu_threshold, 
                             adu_threshold,
                             alpha=0.2, color='red', label=f'±{adu_threshold:.2f} ADU threshold')
        else:
            mean_sigma = np.mean(sigmas)
            std_sigma = np.std(sigmas)
            ax.axhline(mean_sigma, color='r', linestyle='--', linewidth=2, 
                       label=f'Mean: {mean_sigma:.2f} ADU')
            ax.fill_between(file_nums, 
                             mean_sigma - std_sigma, 
                             mean_sigma + std_sigma,
                             alpha=0.2, color='red', label=f'±1σ: {std_sigma:.2f} ADU')
        
        ax.set_xlabel('File Index', fontsize=12)
        ax.set_ylabel('Overscan Noise (ADU)', fontsize=12)
        
        title = f'Overscan Noise per File (method: {method}'
        title += f', threshold: ±{adu_threshold} ADU)' if adu_threshold else ')'
        ax.set_title(title, fontsize=13)
        
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    # Statistics
    mean_sigma = np.mean(sigmas)
    median_sigma = np.median(sigmas)
    std_sigma = np.std(sigmas)
    
    print(f"\n{'='*60}")
    print(f"Overscan Noise Statistics (method: {method})")
    print(f"{'='*60}")
    print(f"Number of files:    {len(sigmas)}")
    print(f"Mean σ:             {mean_sigma:.2f} ADU")
    print(f"Median σ:           {median_sigma:.2f} ADU")
    print(f"Std dev:            {std_sigma:.2f} ADU")
    print(f"Min σ:              {np.min(sigmas):.2f} ADU (file {file_nums[np.argmin(sigmas)]})")
    print(f"Max σ:              {np.max(sigmas):.2f} ADU (file {file_nums[np.argmax(sigmas)]})")
    print(f"Range:              {np.max(sigmas) - np.min(sigmas):.2f} ADU")
    print(f"Coefficient of var: {std_sigma/mean_sigma*100:.1f}%")
    if adu_threshold is not None:
        print(f"ADU threshold:      ±{adu_threshold:.2f} (absolute)")
    print(f"{'='*60}\n")
    
    return file_nums, sigmas, outlier_indices

def overscan_noise(img, os_region, nsigma=3, return_mask=False):
    """
    Estimate read noise from overscan with hot pixel masking.
    
    Parameters
    ----------
    img : 2D array
        Image
    os_region : ((int,int),(int,int)) or ((int,int), None)
        Overscan as ((xos0, xos1), (yos0, yos1))
        If second element is None, uses full height
    nsigma : float
        Sigma threshold for hot pixel masking (default 3)
    return_mask : bool
        If True, return (noise, stats, os_raw, os_masked)
    
    Returns
    -------
    float or tuple
        noise : float
            MAD-based noise estimate
        stats : dict (if return_mask=True)
            {'mad': float, 'std': float, 'rms': float, 'n_masked': int, 'frac_masked': float}
        os_raw : 2D array (if return_mask=True)
            Original overscan region
        os_masked : 2D array (if return_mask=True)
            Overscan with hot pixels set to NaN
    """
    (xos0, xos1), yos = os_region
    
    # Handle y-range
    if yos is None:
        yos0, yos1 = None, None
    else:
        yos0, yos1 = yos
    
    # Extract overscan
    if yos0 is not None and yos1 is not None:
        ov = img[yos0:yos1, xos0:xos1].copy()
    else:
        ov = img[:, xos0:xos1].copy()
    
    if ov.size == 0:
        raise ValueError(f"Empty overscan region: {os_region}")
    
    os_raw = ov.copy() if return_mask else None
    
    # Compute initial MAD estimate
    med = np.median(ov)
    mad_val = np.median(np.abs(ov - med))
    sigma_est = 1.4826 * mad_val
    
    # Mask hot pixels using nsigma * sigma
    thresh = nsigma * sigma_est
    mask = np.abs(ov - med) < thresh
    
    os_masked = os_raw.copy() if return_mask else None
    if return_mask:
        os_masked[~mask] = np.nan
    
    ov_clean = ov[mask]
    
    if ov_clean.size == 0:
        raise ValueError("Hot pixel masking removed all data")
    
    # Recompute stats on clean data
    med = np.median(ov_clean)
    mad_val = np.median(np.abs(ov_clean - med))
    noise = 1.4826 * mad_val
    
    if return_mask:
        stats = {
            'mad': noise,
            'std': np.std(ov_clean),
            'rms': np.sqrt(np.mean(ov_clean**2)),
            'n_masked': int(np.sum(~mask)),
            'frac_masked': float(np.sum(~mask) / ov.size),
            'nsigma': nsigma,
        }
        return noise, stats, os_raw, os_masked
    
    return noise