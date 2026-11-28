#!/usr/bin/env python3
import numpy as np
from scipy import ndimage
import json

# === GRADE CLASSIFICATION ===
GRADE_MAP = {
    "single":   1,
    "2-split":  2,
    "L-split":  3,
    "C-split":  4,
    "extended": 5,
}

TRAIL_DTYPE = np.dtype([
    ('x', 'f8'), ('y', 'f8'),
    ('flux', 'f8'), ('peak', 'f8'),
    ('npix', 'i8'),
    ('label', 'i4'),
    ('detection_id', 'i4'),
    ('xmin', 'i4'), ('xmax', 'i4'),
    ('ymin', 'i4'), ('ymax', 'i4'),
])


def xmorph(
    data,
    eventThresh,
    splitThresh,
    msk=None,
    use_diagonal=False,
    frame_id=None,  # NEW: optional frame/file identifier
):
    """
    X-ray clustering and morphology grading via connected components.
    
    Returns enhanced cluster structure with better organization.
    """
    # Work on a copy if we are going to modify
    if msk is not None:
        # Instead of only masking core cosmic pixels, remove ANY pixel touched by cosmic mask
        bad = msk.astype(bool)

        # Also mask their neighbors (cosmic footprint grows artificially after baseline subtraction)
        grown = ndimage.binary_dilation(bad, iterations=2)

        img = np.array(data, copy=True)
        img[grown] = 0.0    # fully exclude from clustering

        msk_bool = grown
    else:
        img = np.asarray(data)
        msk_bool = None

    nRow, nCol = img.shape

    # Step 1: threshold mask for clustering
    mask = img > splitThresh

    # Step 2: connected components
    if use_diagonal:
        structure = np.ones((3, 3), dtype=int)      # 8-connected
    else:
        structure = np.array([[0,1,0],
                              [1,1,1],
                              [0,1,0]], dtype=int)  # 4-connected

    labeled, num_features = ndimage.label(mask, structure=structure)
    clusters = ndimage.find_objects(labeled)

    track_list = []
    
    # NEW: Enhanced cluster dictionary structure
    cluster_dict = {
        "metadata": {
            "frame_id": frame_id,
            "n_clusters": 0,
            "image_shape": (nRow, nCol),
        },
        "clusters": {},  # Replaces "hits" and "tracks" with unified structure
    }
    
    trackCount = 0

    for i, sl in enumerate(clusters, start=1):
        if sl is None:
            continue

        region = (labeled[sl] == i)
        rr, cc = np.where(region)
        rr += sl[0].start
        cc += sl[1].start

        values = img[rr, cc]
        nPixels = len(values)

        # Skip clusters without any pixel above eventThresh
        if np.max(values) <= eventThresh:
            continue

        # Grade morphology
        grade_str = classify_grade(rr, cc)
        grade_int = GRADE_MAP[grade_str]

        # Cluster properties
        Etot = values.sum()
        Emax = values.max()
        xBary = np.sum(cc * values) / Etot
        yBary = np.sum(rr * values) / Etot

        xMin, xMax = cc.min(), cc.max()
        yMin, yMax = rr.min(), rr.max()

        # Mask flag: did this cluster touch any masked pixel?
        if msk_bool is not None:
            clusterMaskFlag = int(np.any(msk_bool[rr, cc]))
        else:
            clusterMaskFlag = 0

        # Unified cluster structure
        cluster_id = f"{frame_id}_{trackCount}" if frame_id else str(trackCount)
        
        cluster_dict['clusters'][cluster_id] = {
            # Identity
            "id": cluster_id,
            "detection_id": trackCount,
            "frame_id": frame_id,
            
            # Morphology
            "grade": grade_str,
            "grade_int": grade_int,
            "npix": int(nPixels),
            
            # Geometry
            "x": float(xBary),
            "y": float(yBary),
            "xmin": int(xMin),
            "xmax": int(xMax),
            "ymin": int(yMin),
            "ymax": int(yMax),
            "width": int(xMax - xMin + 1),
            "height": int(yMax - yMin + 1),
            
            # Photometry
            "flux": float(Etot),
            "peak": float(Emax),
            "mean": float(Etot / nPixels),
            
            # Quality
            "masked": bool(clusterMaskFlag),
            
            # Pixel data
            "pixels": [
                {"x": int(x), "y": int(y), "adu": float(adu)}
                for x, y, adu in zip(cc, rr, values)
            ]
        }

        track_rec = {
            'x': xBary,
            'y': yBary,
            'flux': Etot,
            'peak': Emax,
            'npix': nPixels,
            'label': grade_int,
            'detection_id': trackCount,
            'xmin': xMin,
            'xmax': xMax,
            'ymin': yMin,
            'ymax': yMax,
        }

        track_list.append(track_rec)
        trackCount += 1

    cluster_dict["metadata"]["n_clusters"] = trackCount

    if len(track_list) == 0:
        return np.array([], dtype=TRAIL_DTYPE), cluster_dict, track_list

    tracks = np.zeros(len(track_list), dtype=TRAIL_DTYPE)
    for i, rec in enumerate(track_list):
        for key in rec:
            tracks[i][key] = rec[key]

    return tracks, cluster_dict, track_list


def classify_grade(rr, cc):
    """
    Classify cluster grade based on geometry.

    rr, cc : arrays of row/col indices (global or local)
    """
    rr = np.asarray(rr)
    cc = np.asarray(cc)
    nPix = len(rr)

    # 1-pixel event
    if nPix == 1:
        return "single"

    # Normalize to local bounding-box origin
    rr_local = rr - rr.min()
    cc_local = cc - cc.min()

    # 2-pixel event: row/column vs corner
    if nPix == 2:
        same_row = (rr_local[0] == rr_local[1])
        same_col = (cc_local[0] == cc_local[1])
        return "2-split" if (same_row or same_col) else "L-split"

    width  = cc_local.max() + 1   # Fixed: use max + 1 directly (since min is 0)
    height = rr_local.max() + 1

    # L-split: 3-4 pixels fitting inside a 2×2 box
    if nPix <= 4 and height <= 2 and width <= 2:
        return "L-split"

    # C-split: strictly vertical column, contiguous, 3–10 pixels
    C_MAX = 4
    if 3 <= nPix <= C_MAX and width == 1 and height == nPix:
        return "C-split"

    # Everything else
    return "extended"

