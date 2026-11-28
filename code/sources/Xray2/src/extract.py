#!/usr/bin/env python3
"""
X-ray event clustering and grade classification.

Algorithm based on FNAL extractor (extractorFNAL.py).

Key parameters:
- eventThresh: Minimum peak value for valid cluster (FNAL default: 12σ)
- splitThresh: Threshold for pixel inclusion (FNAL default: 5σ)
  WARNING: Low splitThresh (e.g., 2σ) causes cluster merging!
- use_diagonal: 8-connected (True, FNAL default) vs 4-connected (False)
"""
import numpy as np
from scipy import ndimage
import json

# === GRADE CLASSIFICATION ===
GRADE_MAP = {
    "single": 0,
    "2-split": 1, 
    "L-split": 2,
    "C-split": 3,
    "extended": 4,
}

# FNAL default thresholds (in units of sigma)
FNAL_EVENT_THRESH = 12.0  # Peak threshold for valid cluster
FNAL_SPLIT_THRESH = 5.0   # Pixel inclusion threshold

# Flux thresholds for event classification (ADU)
# These separate X-rays from cosmic rays
FLUX_MIN_XRAY = 1e5      # Minimum flux for X-ray events
FLUX_MAX_XRAY = 5e5      # Maximum flux for X-ray events (above = cosmic)
COSMIC_FLUX_THRESH = 5e5 # Events above this are cosmic rays

TRAIL_DTYPE = np.dtype([
    ('x', 'f8'), ('y', 'f8'),
    ('flux', 'f8'), ('peak', 'f8'),
    ('npix', 'i8'), 
    ('label', 'i4'),  # Grade as integer
    ('detection_id', 'i4'),  # Original cluster ID from detect_tracks
    ('xmin', 'i4'), ('xmax', 'i4'),
    ('ymin', 'i4'), ('ymax', 'i4'),
    # SEP compatibility fields
    ('a', 'f8'), ('b', 'f8'), ('theta', 'f8'),
])

def detect_tracks(data, eventThresh, splitThresh, maskArray=None,
                  use_diagonal=True):
    """
    Find clusters using connected-component labeling.
    
    Parameters
    ----------
    data : ndarray (2D)
        Image data (already baseline/bias corrected)
    eventThresh : float
        Minimum peak value for valid cluster
    splitThresh : float
        Threshold for pixel inclusion in clustering
    maskArray : ndarray or None
        Optional mask (same shape as data), flagged pixels
    use_diagonal : bool
        Include diagonal neighbors (8-connected vs 4-connected)
        
    Returns
    -------
    tracks : ndarray
        Structured array with TRAIL_DTYPE fields
    cluster_dict : dict
        Raw cluster information (for JSON export if needed)
    """
    nRow, nCol = data.shape
    
    # Step 1: Create mask of all pixels above splitThresh
    mask = data > splitThresh
    
    # Step 2: Connected-component labeling
    if use_diagonal:
        structure = np.ones((3, 3), dtype=int)  # 8-connected
    else:
        structure = np.array([[0, 1, 0],
                              [1, 1, 1],
                              [0, 1, 0]])  # 4-connected
    
    labeled, num_features = ndimage.label(mask, structure=structure)
    clusters = ndimage.find_objects(labeled)
    
    # Storage for results
    track_list = []
    cluster_dict = {"hits": {}, "tracks": {}}
    
    trackCount = 0
    
    for i, sl in enumerate(clusters, start=1):
        if sl is None:
            continue
            
        # Extract coordinates first
        region = (labeled[sl] == i)
        rr, cc = np.where(region)
        rr += sl[0].start
        cc += sl[1].start
        
        # Extract values using coordinates
        values = data[rr, cc]
        nPixels = len(values)
        
        # Skip noise clusters without any pixel above eventThresh
        if np.max(values) <= eventThresh:
            continue
        
        # Classify grade
        grade_str = classify_grade(rr, cc)
        grade_int = GRADE_MAP[grade_str]
        
        # Compute cluster properties
        Etot = values.sum()
        Emax = values.max()
        xBary = np.sum(cc * values) / Etot
        yBary = np.sum(rr * values) / Etot
        
        # Bounding box
        xMin, xMax = cc.min(), cc.max()
        yMin, yMax = rr.min(), rr.max()
        
        # Cluster-level mask flag (check if any pixel is masked)
        if maskArray is not None:
            clusterMaskFlag = int(np.any(maskArray[rr, cc] > 0))
        else:
            clusterMaskFlag = 0
        
        # Store pixel-level info for JSON export
        cluster_dict['hits'][trackCount] = {}
        for j, (x, y, adu) in enumerate(zip(cc, rr, values)):
            cluster_dict['hits'][trackCount][j] = {
                "x": int(x), 
                "y": int(y), 
                "ADU": float(adu)
            }
        
        # Store track-level info
        cluster_dict['tracks'][trackCount] = {
            "xMin": int(xMin), "xMax": int(xMax),
            "yMin": int(yMin), "yMax": int(yMax),
            "xBary": float(xBary), "yBary": float(yBary),
            "Etot": float(Etot),
            "Emax": float(Emax),
            "npix": int(nPixels),
            "grade": grade_str,
            "grade_int": grade_int,
            "clusterMask": clusterMaskFlag
        }
        
        # Build SEP-compatible record
        # Note: SEP uses (x, y) = (col, row) convention
        track_rec = {
            'x': xBary,
            'y': yBary,
            'flux': Etot,
            'peak': Emax,
            'npix': nPixels,
            'label': grade_int,
            'detection_id': trackCount,  # Store original ID
            'xmin': xMin,
            'xmax': xMax,
            'ymin': yMin,
            'ymax': yMax,
            # SEP shape parameters (fill with defaults)
            'a': float(xMax - xMin + 1) / 2.0,  # Rough semi-major axis
            'b': float(yMax - yMin + 1) / 2.0,  # Rough semi-minor axis
            'theta': 0.0  # No rotation info
        }
        
        track_list.append(track_rec)
        trackCount += 1
    
    # Convert to structured array
    if len(track_list) == 0:
        # Return empty array with correct dtype
        return np.array([], dtype=TRAIL_DTYPE), cluster_dict
    
    tracks = np.zeros(len(track_list), dtype=TRAIL_DTYPE)
    for i, rec in enumerate(track_list):
        for key in rec:
            tracks[i][key] = rec[key]
    
    return tracks, cluster_dict, track_list
    # return tracks, cluster_dict

def classify_grade(rr, cc):
    rr = np.asarray(rr)
    cc = np.asarray(cc)
    
    nPix = len(rr)
    if nPix == 1:
        return "single"

    rr = rr - rr.min()
    cc = cc - cc.min()
    
    if nPix == 2:
        return "2-split" if (rr[0] == rr[1] or cc[0] == cc[1]) else "L-split"
    
    # Column-trails: 3-n pixels, vertical alignment
    n=4
    if 3 <= nPix <= n and cc.max() == 0 and rr.max() == nPix - 1:
        return "C-split"
    
    # L-split: 2-4 pixels in 2×2 corner
    if nPix <= 4 and rr.max() <= 1 and cc.max() <= 1:
        return "L-split"
    
    return "extended"

def validate(objs, shape_max=None, pix_min=1, pix_max=np.inf,
             grade_filter=None):
    """
    Validate and filter candidates.
    
    Parameters
    ----------
    objs : ndarray
        Candidate array from detect()
    shape_max : float or None
        Maximum a/b ratio (elongation limit)
    pix_min, pix_max : int
        Pixel count limits
    grade_filter : list of str or None
        Allowed grades: ['single', '2-split', 'L-split', 'extended']
        
    Returns
    -------
    ndarray
        Filtered candidates (independent copy)
    """

    if len(objs) == 0:
        return objs.copy()
    
    names = objs.dtype.names or ()
    pix = objs['tnpix'] if 'tnpix' in names else objs['npix']
    
    # Size cuts
    mask = (pix >= pix_min) & (pix <= pix_max)
    
    # Shape cuts
    #     
    # Grade filter
    if grade_filter is not None:
        allowed_grades = [GRADE_MAP[g] for g in grade_filter]
        grade_mask = np.isin(objs['label'], allowed_grades)
        mask &= grade_mask
    
    # Return independent copy
    return objs[mask].copy()

# === JSON I/O ===

def save_clusters_json(cluster_dict, filepath):
    """
    Save cluster dictionary to JSON file.
    
    Parameters
    ----------
    cluster_dict : dict
        Dictionary from detect_tracks()
    filepath : str
        Output JSON path
    """
    # Convert numpy types to native Python for JSON serialization
    def convert_types(obj):
        if isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj
    
    converted = convert_types(cluster_dict)
    
    with open(filepath, 'w') as f:
        json.dump(converted, f, indent=2)


def load_clusters_json(filepath):
    """
    Load cluster dictionary from JSON.
    
    Parameters
    ----------
    filepath : str
        Input JSON path
        
    Returns
    -------
    dict
        Cluster dictionary
    """
    with open(filepath, 'r') as f:
        return json.load(f)


# === HELPER FUNCTIONS ===

def get_cluster_pixels(data, track, cluster_dict, track_idx):
    """
    Extract pixel values for a specific track.
    
    Parameters
    ----------
    data : ndarray
        Image data
    track : single record from tracks array
        Track information
    cluster_dict : dict
        Dictionary from detect_tracks()
    track_idx : int
        Index of track in cluster_dict
        
    Returns
    -------
    pixels : ndarray
        Array of pixel values in cluster
    coords : tuple of arrays
        (rows, cols) for each pixel
    """
    hits = cluster_dict['hits'][track_idx]
    
    n_pix = len(hits)
    pixels = np.zeros(n_pix)
    rows = np.zeros(n_pix, dtype=int)
    cols = np.zeros(n_pix, dtype=int)
    
    for i in range(n_pix):
        cols[i] = hits[i]['x']
        rows[i] = hits[i]['y']
        pixels[i] = hits[i]['ADU']
    
    return pixels, (rows, cols)

def compute_cluster_moments(values, rr, cc):
    """
    Compute higher-order moments of a cluster.
    
    Parameters
    ----------
    values : ndarray
        Pixel values
    rr, cc : arrays
        Row and column coordinates
        
    Returns
    -------
    dict
        Moments: xVar, yVar, xSkew, ySkew
    """
    Etot = values.sum()
    xBary = np.sum(cc * values) / Etot
    yBary = np.sum(rr * values) / Etot
    
    dx = cc - xBary
    dy = rr - yBary
    
    # Variance (2nd moment)
    xVar = np.sum(dx**2 * values) / Etot
    yVar = np.sum(dy**2 * values) / Etot
    
    # Skewness (3rd moment / variance^1.5)
    if xVar > 0:
        xSkew = np.sum(dx**3 * values) / (Etot * xVar**1.5)
    else:
        xSkew = 0.0
    
    if yVar > 0:
        ySkew = np.sum(dy**3 * values) / (Etot * yVar**1.5)
    else:
        ySkew = 0.0
    
    return {
        'xVar': xVar,
        'yVar': yVar,
        'xSkew': xSkew,
        'ySkew': ySkew
    }


# === EVENT TYPE CLASSIFICATION ===

def classify_event_type(flux, grade_label, 
                        flux_min=None, flux_max=None, cosmic_thresh=None):
    """
    Classify event as X-ray, cosmic, or noise based on flux and grade.
    
    Parameters
    ----------
    flux : float
        Event flux in ADU
    grade_label : int
        Grade label from GRADE_MAP
    flux_min : float, optional
        Minimum X-ray flux (default: FLUX_MIN_XRAY)
    flux_max : float, optional
        Maximum X-ray flux (default: FLUX_MAX_XRAY)
    cosmic_thresh : float, optional
        Cosmic ray threshold (default: COSMIC_FLUX_THRESH)
        
    Returns
    -------
    str
        Event type: 'xray_good', 'xray_extended', 'cosmic', or 'noise'
    """
    if flux_min is None:
        flux_min = FLUX_MIN_XRAY
    if flux_max is None:
        flux_max = FLUX_MAX_XRAY
    if cosmic_thresh is None:
        cosmic_thresh = COSMIC_FLUX_THRESH
    
    GRADE_NAMES = {v: k for k, v in GRADE_MAP.items()}
    grade = GRADE_NAMES.get(grade_label, 'unknown')
    
    if flux > cosmic_thresh:
        return 'cosmic'
    elif flux < flux_min:
        return 'noise'
    elif grade == 'extended':
        return 'xray_extended'  # Merged X-rays (the problem we're diagnosing)
    else:
        return 'xray_good'


# === DIAGNOSTIC FUNCTIONS ===

def compare_clustering(data, sigma, eventThresh_sigma=None, splitThresh_sigma=None,
                       verbose=True):
    """
    Compare clustering results with different parameters.
    
    Helps diagnose cluster merging issues by comparing your settings
    to FNAL defaults.
    
    Parameters
    ----------
    data : ndarray (2D)
        Image data (baseline/bias corrected)
    sigma : float
        Noise level (overscan sigma)
    eventThresh_sigma : float, optional
        Event threshold in sigma units (default: FNAL_EVENT_THRESH=12)
    splitThresh_sigma : float, optional  
        Split threshold in sigma units (default: FNAL_SPLIT_THRESH=5)
    verbose : bool
        Print comparison results
        
    Returns
    -------
    dict
        Comparison results with grade counts for different configurations
    """
    if eventThresh_sigma is None:
        eventThresh_sigma = FNAL_EVENT_THRESH
    if splitThresh_sigma is None:
        splitThresh_sigma = FNAL_SPLIT_THRESH
    
    eventThresh = eventThresh_sigma * sigma
    splitThresh = splitThresh_sigma * sigma
    
    results = {}
    
    # Test configurations
    configs = {
        'FNAL_default': {
            'eventThresh': FNAL_EVENT_THRESH * sigma,
            'splitThresh': FNAL_SPLIT_THRESH * sigma,
            'use_diagonal': True  # FNAL uses 8-connected
        },
        'your_settings': {
            'eventThresh': eventThresh,
            'splitThresh': splitThresh,
            'use_diagonal': False  # pipeline.py uses 4-connected
        },
        'high_split_4conn': {
            'eventThresh': eventThresh,
            'splitThresh': FNAL_SPLIT_THRESH * sigma,  # Use FNAL split
            'use_diagonal': False
        },
        'low_split_8conn': {
            'eventThresh': eventThresh,
            'splitThresh': splitThresh,
            'use_diagonal': True
        },
    }
    
    GRADE_NAMES = {v: k for k, v in GRADE_MAP.items()}
    
    for name, cfg in configs.items():
        tracks, _, _ = detect_tracks(
            data,
            eventThresh=cfg['eventThresh'],
            splitThresh=cfg['splitThresh'],
            use_diagonal=cfg['use_diagonal']
        )
        
        # Count by grade
        grade_counts = {g: 0 for g in GRADE_MAP.keys()}
        for t in tracks:
            grade_name = GRADE_NAMES.get(t['label'], 'unknown')
            grade_counts[grade_name] = grade_counts.get(grade_name, 0) + 1
        
        results[name] = {
            'n_total': len(tracks),
            'grades': grade_counts,
            'eventThresh_sigma': cfg['eventThresh'] / sigma,
            'splitThresh_sigma': cfg['splitThresh'] / sigma,
            'use_diagonal': cfg['use_diagonal'],
        }
    
    if verbose:
        print("\n" + "="*70)
        print("CLUSTERING COMPARISON")
        print("="*70)
        print(f"Noise σ = {sigma:.2f} ADU")
        print(f"Your settings: eventThresh={eventThresh_sigma}σ, splitThresh={splitThresh_sigma}σ")
        print("-"*70)
        print(f"{'Config':<20} {'Total':>8} {'single':>8} {'2-split':>8} {'L-split':>8} {'extended':>8}")
        print("-"*70)
        
        for name, res in results.items():
            g = res['grades']
            print(f"{name:<20} {res['n_total']:>8} {g.get('single',0):>8} "
                  f"{g.get('2-split',0):>8} {g.get('L-split',0):>8} {g.get('extended',0):>8}")
        
        print("-"*70)
        
        # Highlight issue if present
        your_ext = results['your_settings']['grades'].get('extended', 0)
        fnal_ext = results['FNAL_default']['grades'].get('extended', 0)
        
        if your_ext > fnal_ext * 1.5:
            print(f"\n⚠️  WARNING: Your settings produce {your_ext - fnal_ext} more extended events!")
            print("   Likely cause: splitThresh too low, causing cluster merging.")
            print(f"   Recommendation: Increase split_threshold from {splitThresh_sigma}σ to {FNAL_SPLIT_THRESH}σ")
        
        print("="*70)
    
    return results


def count_merged_candidates(data, sigma, split_low=2.0, split_high=5.0):
    """
    Estimate how many clusters are being merged due to low splitThresh.
    
    Parameters
    ----------
    data : ndarray
        Image data
    sigma : float
        Noise level
    split_low : float
        Low split threshold (your current, in sigma)
    split_high : float
        High split threshold (FNAL default, in sigma)
        
    Returns
    -------
    dict
        Merge statistics
    """
    # Run with both thresholds
    tracks_low, _, _ = detect_tracks(
        data, 
        eventThresh=FNAL_EVENT_THRESH * sigma,
        splitThresh=split_low * sigma,
        use_diagonal=False
    )
    
    tracks_high, _, _ = detect_tracks(
        data,
        eventThresh=FNAL_EVENT_THRESH * sigma,
        splitThresh=split_high * sigma,
        use_diagonal=False
    )
    
    n_low = len(tracks_low)
    n_high = len(tracks_high)
    
    # Extended counts
    ext_low = np.sum(tracks_low['label'] == GRADE_MAP['extended'])
    ext_high = np.sum(tracks_high['label'] == GRADE_MAP['extended'])
    
    return {
        'n_clusters_low_split': n_low,
        'n_clusters_high_split': n_high,
        'n_extended_low': ext_low,
        'n_extended_high': ext_high,
        'estimated_merges': n_high - n_low,
        'extended_increase': ext_low - ext_high,
    }
