# lib/ExtractLib.py - Updated overscan_noise with clean region option
"""Core extraction utilities - preprocessing and SEP interface."""
import numpy as np
from astropy.io import fits
from src.extract import GRADE_MAP
# === PREPROCESSING ===

def convert(path, amp):
    """Read FITS image from compressed file."""
    hdu = fits.open(path)
    data = hdu[amp].data
    hdr = hdu[amp].header
    hdu.close()
    return data, hdr

def skipper_average(img, nsamp, skip_first=False):
    """
    Average skipper samples.
    
    Parameters
    ----------
    img : 2D array
        Raw image with interleaved samples
    nsamp : int
        Number of samples per pixel
    skip_first : bool
        If True, exclude first sample (removes reset noise)
    
    Returns
    -------
    img_avg : 2D array
        Averaged image
    samples : 3D array
        Raw samples (rows, cols, nsamp)
    """
    rows, cols = img.shape
    ncols = cols // nsamp
    img_avg = np.zeros((rows, ncols))
    samples = np.zeros((rows, ncols, nsamp))
    
    for i in range(ncols):
        block = img[:, i*nsamp:(i+1)*nsamp]
        samples[:, i, :] = block
        
        if skip_first:
            # Average samples 1 through nsamp-1, skip sample 0
            img_avg[:, i] = np.mean(block[:, 1:], axis=1)
        else:
            # Average all samples
            img_avg[:, i] = np.mean(block, axis=1)
    
    return img_avg, samples

def remove_baseline(img, xos0, mask=None):
    ov = img[:, xos0:]
    if mask is not None:
        if mask.shape[0] != ov.shape[0]:
            raise ValueError(f"Mask rows {mask.shape[0]} != overscan rows {ov.shape[0]}")
        baselines = np.zeros(ov.shape[0])
        for i in range(ov.shape[0]):
            row_mask = mask[i] if mask.ndim == 2 else np.ones(ov.shape[1], dtype=bool)
            baselines[i] = np.median(ov[i][row_mask]) if row_mask.any() else np.median(ov[i])
    else:
        baselines = np.median(ov, axis=1)
    return img - baselines[:, None]

def remove_bias(img):
    """
    Subtract column-wise bias using MAD-based masking.
    
    Parameters
    ----------
    img : ndarray
        Input image
    
    Returns
    -------
    ndarray
        Bias-corrected image
    """
    col_bias = np.empty(img.shape[1])
    
    for j, col in enumerate(img.T):
        med = np.median(col)
        mad_val = np.median(np.abs(col - med))
        mask = np.abs(col - med) < mad_val
        col_bias[j] = np.median(col[mask]) if mask.any() else med
    
    return img - col_bias

def apply_filter(data, filt):
    """Apply science cuts from filter dict."""
    if len(data) == 0:
        return data
    
    names = data.dtype.names or ()
    mask = np.ones(len(data), dtype=bool)
    """
    Apply science cuts from filter dict.
    
    Parameters
    ----------
    data : ndarray
        Candidate array
    filt : dict
        Filter specifications
        
    Returns
    -------
    ndarray
        Filtered data
    """
    if len(data) == 0:
        return data
    
    names = data.dtype.names or ()
    mask = np.ones(len(data), dtype=bool)
    
    # Flux cuts
    if 'flux' in names:
        if filt.get('flux_min') is not None:
            mask &= data['flux'] >= filt['flux_min']
        if filt.get('flux_max') is not None:
            mask &= data['flux'] <= filt['flux_max']
    
    # Pixel cuts
    pix = data['tnpix'] if 'tnpix' in names else data['npix']
    if filt.get('tnpix_min') is not None:
        mask &= pix >= filt['tnpix_min']
    if filt.get('tnpix_max') is not None:
        mask &= pix <= filt['tnpix_max']
    if filt.get('tnpix_eq') is not None:
        mask &= pix == filt['tnpix_eq']
    
    # Position cuts
    if 'x' in names:
        if filt.get('x_min') is not None:
            mask &= data['x'] >= filt['x_min']
        if filt.get('x_max') is not None:
            mask &= data['x'] <= filt['x_max']
    if 'y' in names:
        if filt.get('y_min') is not None:
            mask &= data['y'] >= filt['y_min']
        if filt.get('y_max') is not None:
            mask &= data['y'] <= filt['y_max']
    
    if 'label' in names and filt.get('grade_filter') is not None:
        allowed_grades = [GRADE_MAP[g] for g in filt['grade_filter']]
        mask &= np.isin(data['label'], allowed_grades)
    
    return data[mask]

def mad(data, scale=1.4826):
    """
    Median Absolute Deviation - robust estimator of std.
    
    Parameters
    ----------
    data : array_like
        Input data
    scale : float, optional
        Scaling factor for Gaussian consistency.
        Default 1.4826 makes MAD equivalent to std for normal data.
    
    Returns
    -------
    float
        MAD estimate
    
    Notes
    -----
    MAD = scale * median(|x - median(x)|)
    
    For Gaussian data: MAD ≈ σ when scale = 1.4826
    """
    data = np.asarray(data).flatten()
    
    # Remove NaN/inf
    data = data[np.isfinite(data)]
    
    if len(data) == 0:
        return np.nan
    
    median = np.median(data)
    mad_val = np.median(np.abs(data - median))
    
    return scale * mad_val
