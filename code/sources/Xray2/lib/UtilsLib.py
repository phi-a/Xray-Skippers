import numpy as np
from astropy.io import fits
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.visualization import ZScaleInterval
from scipy.ndimage import gaussian_filter, sobel
from pathlib import Path
from datetime import datetime
import re
def imload(path, amp, nsamp, xos, yos):
    data = fits.open(path)[amp].data
    rows, cols = data.shape[0], data.shape[1] // nsamp
    avg = np.zeros((rows, cols))
    for i in range(nsamp):
        avg += data[:, range(i, cols * nsamp, nsamp)]
    image = avg / nsamp
    return np.ascontiguousarray(image[yos[0]:yos[1], xos[0]:xos[1]])

def overscan(fits_path, ext=1, show=False, frac=0.15):
    """
    Detects the overscan region boundaries in a FITS image by locating the 
    transition between overscan (low-noise, dark) and the active signal region.

    Parameters:
    -----------
    fits_path : str
        Path to the FITS (.fz or .fits) file.
    ext : int, default=1
        Extension index to load from the FITS file.
    show : bool, default=False
        If True, displays a ZScale-stretched image with cyan lines marking the 
        detected overscan boundaries and a deep-iris marker in the top-right corner.
    frac : float, default=0.25
        Fraction of the image edges to search for overscan transitions. A value of 
        0.25 searches the first and last 25% of each axis. Increase this if the 
        overscan region is wide; reduce it to avoid false detections in the active area.

    Returns:
    --------
    xos : tuple of int
        (x_start, x_end) pixel indices defining the science region bounds along X.
    yos : tuple of int
        (y_start, y_end) pixel indices defining the science region bounds along Y.

    Example:
    --------
    >>> xos, yos = detect_overscan("image.fz", ext=1, show=True)
    >>> print(f"Science region is X: {xos}, Y: {yos}")
    """

    with fits.open(fits_path) as hdul:
        data = hdul[ext].data.astype(np.float32)

    # ZScale + blur
    vmin, vmax = ZScaleInterval().get_limits(data)
    img = np.clip((data - vmin) / (vmax - vmin), 0, 1)
    blur = gaussian_filter(img, 2)

    gx = np.mean(np.abs(sobel(blur, axis=1)), axis=0)
    gy = np.mean(np.abs(sobel(blur, axis=0)), axis=1)
    avg_x = np.mean(blur, axis=0)
    avg_y = np.mean(blur, axis=1)

    def edge(profile, brightness, side):
        N = len(profile)
        w = int(N * frac)
        search = profile[:w] if side == 'min' else profile[-w:]
        peak = np.argmax(search)
        edge_idx = peak if side == 'min' else N - w + peak

        # refine: move inward until brightness rises
        signal = np.median(brightness)
        threshold = brightness[edge_idx] + 0.25 * (signal - brightness[edge_idx])

        if side == 'min':
            for i in range(edge_idx, N):
                if brightness[i] > threshold:
                    return i
        else:
            for i in range(edge_idx, 0, -1):
                if brightness[i] > threshold:
                    return i
        return edge_idx

    x1 = edge(gx, avg_x, 'min')
    x2 = edge(gx, avg_x, 'max')
    y1 = edge(gy, avg_y, 'min')
    y2 = edge(gy, avg_y, 'max')
    xos, yos = (x1, x2), (y1, y2)

    if show:
        plt.imshow(img, cmap='gray', origin='lower')
        for x in xos: plt.axvline(x, color='cyan', lw=0.25)
        for y in yos: plt.axhline(y, color='cyan', lw=0.25)
        plt.plot(x2, y2, marker='+', color='deepskyblue', markersize=10, markeredgewidth=1.5)
        plt.plot(
            x2, 
            y2, 
            marker='o', 
            color='none', markersize=14, 
            markeredgewidth=1.2, 
            markerfacecolor='none', 
            markeredgecolor='deepskyblue'
            )
        plt.title(f"Detected Overscan\nX: {xos}, Y: {yos}")
        plt.xlabel("X Pixel"); plt.ylabel("Y Pixel"); plt.tight_layout(); plt.show()

    return xos, yos


