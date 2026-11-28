# src/lib/ViewLib.py
"""
Utility functions for the Viewer class.
Keep these minimal and focused.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import os


def ensure_dir(filepath):
    """Ensure directory exists for a file path."""
    dirpath = os.path.dirname(filepath)
    if dirpath and not os.path.exists(dirpath):
        os.makedirs(dirpath)
    return filepath


def calculate_image_stats(img):
    """Calculate comprehensive image statistics."""
    stats = {
        'mean': np.mean(img),
        'std': np.std(img),
        'median': np.median(img),
        'min': np.min(img),
        'max': np.max(img),
        'q25': np.percentile(img, 25),
        'q75': np.percentile(img, 75)
    }
    stats['iqr'] = stats['q75'] - stats['q25']
    stats['mad'] = np.median(np.abs(img - stats['median']))  # Median absolute deviation
    return stats


def apply_stretch(img, method='linear', clip_percentile=None):
    """
    Apply various stretch methods for better visualization.
    
    Parameters
    ----------
    img : ndarray
        Input image
    method : str
        Stretch method: 'linear', 'sqrt', 'log', 'asinh', 'histogram'
    clip_percentile : tuple or None
        (low, high) percentiles for clipping before stretch
    """
    # Optional percentile clipping
    if clip_percentile is not None:
        low, high = clip_percentile
        vmin, vmax = np.percentile(img, [low, high])
        img = np.clip(img, vmin, vmax)
    
    # Apply stretch
    img_min = np.min(img)
    img = img - img_min  # Shift to positive
    
    if method == 'sqrt':
        stretched = np.sqrt(img)
    elif method == 'log':
        stretched = np.log1p(img)  # log(1 + x) to handle zeros
    elif method == 'asinh':
        stretched = np.arcsinh(img / np.std(img))  # Adaptive asinh stretch
    elif method == 'histogram':
        # Histogram equalization
        from scipy import stats
        stretched = stats.rankdata(img.flatten()).reshape(img.shape)
    else:  # linear
        stretched = img
    
    return stretched


def create_colormap(name='xray'):
    """
    Create custom colormaps optimized for X-ray data.
    
    Parameters
    ----------
    name : str
        'xray': Purple to yellow (good for dark background)
        'heat': Traditional heat map
        'ice': Blue to white (good for bright features)
    """
    from matplotlib.colors import LinearSegmentedColormap
    
    if name == 'xray':
        colors = ['#0d0416', '#3d1e6d', '#8b3a93', '#cd5c8a', '#f4a460', '#ffe4b5']
        cmap = LinearSegmentedColormap.from_list('xray', colors)
    elif name == 'heat':
        colors = ['black', '#4B0082', '#8B008B', '#DC143C', '#FF4500', '#FFD700', 'white']
        cmap = LinearSegmentedColormap.from_list('heat', colors)
    elif name == 'ice':
        colors = ['#041530', '#0a3d62', '#3282b8', '#89cff0', '#b8e7fc', 'white']
        cmap = LinearSegmentedColormap.from_list('ice', colors)
    else:
        cmap = plt.cm.viridis
    
    return cmap


def draw_ellipse_markers(ax, hits, scale=3.0, color='red', alpha=0.7):
    """
    Draw k-σ ellipses (scale = k). SEP a,b are 1σ semi-axes (px).
    """
    from matplotlib.patches import Ellipse
    k = float(scale)
    for h in hits:
        w   = 2.0 * k * float(h['a'])
        hgt = 2.0 * k * float(h['b'])
        if not np.isfinite(w) or not np.isfinite(hgt) or w <= 0 or hgt <= 0:
            continue
        ang = float(h['theta']) * 180.0 / np.pi
        e = Ellipse((float(h['x']), float(h['y'])), width=w, height=hgt, angle=ang)
        e.set_facecolor('none')
        e.set_edgecolor(color)
        e.set_alpha(alpha)
        e.set_linewidth(1.5)
        ax.add_patch(e)

def format_plot_axes(ax, title=None, xlabel='X [pixels]', ylabel='Y [pixels]', 
                    fontsize=10):
    """Apply consistent formatting to plot axes."""
    if title:
        ax.set_title(title, fontsize=fontsize+2, pad=10)
    ax.set_xlabel(xlabel, fontsize=fontsize)
    ax.set_ylabel(ylabel, fontsize=fontsize)
    ax.tick_params(labelsize=fontsize-1)
    
    # Better tick formatting
    ax.xaxis.set_major_locator(plt.MaxNLocator(6, integer=True))
    ax.yaxis.set_major_locator(plt.MaxNLocator(6, integer=True))


def add_scalebar(ax, img_shape, pixel_size_um=15, bar_length_um=100, 
                location='lower right', color='white'):
    """
    Add a scale bar to the image.
    
    Parameters
    ----------
    ax : matplotlib axis
        Axis to add scalebar to
    img_shape : tuple
        (height, width) of image
    pixel_size_um : float
        Physical size of one pixel in micrometers
    bar_length_um : float
        Desired length of scale bar in micrometers
    location : str
        'lower right', 'lower left', 'upper right', 'upper left'
    color : str
        Color of scale bar
    """
    from matplotlib.patches import Rectangle
    
    # Calculate bar length in pixels
    bar_length_px = bar_length_um / pixel_size_um
    
    # Position based on location
    h, w = img_shape[:2]
    pad = 0.05  # 5% padding
    bar_height = h * 0.01  # 1% of image height
    
    if 'lower' in location:
        y = h * pad
    else:
        y = h * (1 - pad - 0.01)
    
    if 'right' in location:
        x = w * (1 - pad) - bar_length_px
    else:
        x = w * pad
    
    # Draw bar
    rect = Rectangle((x, y), bar_length_px, bar_height, 
                    facecolor=color, edgecolor='none')
    ax.add_patch(rect)
    
    # Add text
    text_y = y - bar_height if 'lower' in location else y + bar_height * 2
    ax.text(x + bar_length_px/2, text_y, f'{bar_length_um} μm',
           ha='center', va='bottom' if 'lower' in location else 'top',
           color=color, fontsize=9, weight='bold')


def save_figure(fig, filepath, dpi=300, **kwargs):
    """
    Save figure with consistent settings.
    
    Parameters
    ----------
    fig : matplotlib figure
        Figure to save
    filepath : str
        Output path
    dpi : int
        Resolution (dots per inch)
    **kwargs : 
        Additional arguments for savefig
    """
    ensure_dir(filepath)
    fig.savefig(filepath, dpi=dpi, bbox_inches='tight', 
               facecolor='white', **kwargs)
    print(f"💾 Saved figure to: {filepath}")


def create_histogram(data, bins=50, title=None, xlabel=None, log=False):
    """
    Create a styled histogram for data analysis.
    
    Parameters
    ----------
    data : array
        Data to histogram
    bins : int or array
        Number of bins or bin edges
    title : str
        Plot title
    xlabel : str
        X-axis label
    log : bool
        Use log scale for y-axis
    
    Returns
    -------
    fig, ax : matplotlib objects
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Plot histogram
    n, bins, patches = ax.hist(data.flatten(), bins=bins, 
                              edgecolor='black', alpha=0.7)
    
    # Add statistics lines
    mean = np.mean(data)
    median = np.median(data)
    ax.axvline(mean, color='red', linestyle='--', linewidth=1.5, 
              label=f'Mean: {mean:.1f}')
    ax.axvline(median, color='green', linestyle='--', linewidth=1.5,
              label=f'Median: {median:.1f}')
    
    # Formatting
    if title:
        ax.set_title(title, fontsize=12)
    ax.set_xlabel(xlabel or 'Value', fontsize=10)
    ax.set_ylabel('Count' + (' (log)' if log else ''), fontsize=10)
    
    if log:
        ax.set_yscale('log')
    
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    return fig, ax


def compare_images(img1, img2, titles=None, method='difference', **kwargs):
    """
    Compare two images side by side with difference.
    
    Parameters
    ----------
    img1, img2 : ndarray
        Images to compare (must be same shape)
    titles : list of str
        Titles for [img1, img2, difference]
    method : str
        'difference': img2 - img1
        'ratio': img2 / img1
        'absolute': |img2 - img1|
    """
    if img1.shape != img2.shape:
        raise ValueError("Images must have the same shape")
    
    # Calculate comparison
    if method == 'ratio':
        # Avoid division by zero
        comparison = np.divide(img2, img1, 
                              out=np.ones_like(img2), 
                              where=(img1 != 0))
    elif method == 'absolute':
        comparison = np.abs(img2 - img1)
    else:  # difference
        comparison = img2 - img1
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Default titles
    if titles is None:
        titles = ['Image 1', 'Image 2', 
                 method.capitalize()]
    
    # Display images
    for ax, img, title in zip(axes, [img1, img2, comparison], titles):
        im = ax.imshow(img, cmap='viridis', origin='lower')
        ax.set_title(title)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    return fig, axes, comparison