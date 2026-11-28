# src/pipeline.py
"""Streamlined extraction and analysis pipeline."""
import os
import numpy as np
from astropy.io import fits
from lib.ExtractLib import (
    convert, skipper_average, remove_baseline, remove_bias, apply_filter
)

from src.extract import detect_tracks, validate
from lib.overscan import overscan_noise

class Pipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self._current = {}
        self._dataset = None
        self._cache = {}
    
    # === EXTRACTION ===

    def extract_file(self, idx, update=False):
        """Extract candidates from single file."""
        if not update and idx in self._cache:
            return self._cache[idx]
        
        fname = f"{self.cfg.file_prefix}{idx}.fz"
        path = os.path.join(self.cfg.data_root, self.cfg.dataset_name, fname)
        
        # Process
        imraw, hdr = convert(path, self.cfg.amp)
        # Skipper average
        nsamp = self.cfg.nsamp
        skip_first = getattr(self.cfg, 'skip_first', False)
        imsamp, _ = skipper_average(imraw, nsamp, skip_first=skip_first)
        
        # Crop to valid region (active + overscan)
        (xaa0, xaa1), (yaa0, yaa1) = self.cfg.aa
        (xos0, xos1), yos = self.cfg.os

        # Determine crop bounds
        x_min = min(xaa0, xos0)
        x_max = max(xaa1, xos1)
        y_min = min(yaa0, yos[0] if yos else 0)
        y_max = max(yaa1, yos[1] if yos else imsamp.shape[0])

        imsamp = imsamp[y_min:y_max, x_min:x_max]

        # Get overscan stats with mask
        nsig = getattr(self.cfg, 'nsigma_os', 5)
        sigma_os, stats, os_raw, os_masked = overscan_noise(
            imsamp, 
            self.cfg.os,
            nsigma=nsig,
            return_mask=True
        )

        # Derive boolean mask from os_masked (NaN = bad pixel)
        os_mask = ~np.isnan(os_masked)
        
        # Corrections with mask
        (xos0, xos1), _ = self.cfg.os
        imbase = remove_baseline(imsamp, xos0, mask=os_mask)
        imcorr = remove_bias(imbase)

        # Active
        (xaa0, xaa1), (yaa0, yaa1) = self.cfg.aa
        imaa = imcorr[yaa0:yaa1, xaa0:xaa1]
        imaa = np.ascontiguousarray(imaa, dtype=np.float32)
        
        # Detection thresholds
        # FNAL defaults: eventThresh=12σ, splitThresh=5σ
        # WARNING: Low splitThresh (e.g., 2σ) causes cluster merging!
        event_thresh = self.cfg.threshold * sigma_os
        split_thresh = getattr(self.cfg, 'split_threshold', self.cfg.threshold/2) * sigma_os
        
        # Warn if split_threshold is low (common cause of extended events)
        split_sigma = getattr(self.cfg, 'split_threshold', self.cfg.threshold/2)
        if split_sigma < 4.0:
            import warnings
            warnings.warn(
                f"split_threshold={split_sigma}σ is low (FNAL default: 5σ). "
                "This may cause cluster merging and excess extended events. "
                "Consider increasing to 4-5σ.",
                UserWarning
            )
        
        # Detect
        objs, cluster_dict, track_list = detect_tracks(
            imaa,
            eventThresh=event_thresh,
            splitThresh=split_thresh,
            use_diagonal=getattr(self.cfg, 'use_diagonal', False)
        )
        
        # Validate
        candidates = validate(
            objs,
            shape_max=self.cfg.threshold,
            pix_min=self.cfg.min_pix,
            pix_max=self.cfg.max_pix,
            grade_filter=getattr(self.cfg, 'grade_filter', None)
        )
        
        result = {
            'candidates': candidates,
            'cluster_dict': cluster_dict,
            'sigma': sigma_os,
            'stats': stats,
            'path': path,
            'index': idx,
            'images': {
                'raw': imraw,
                'samp': imsamp,
                'base': imbase,
                'corr': imcorr,
                'aa': imaa,
                'os_raw': os_raw,
                'os_masked': os_masked,
            }
        }
        
        self._current = result
        self._cache[idx] = result
        return result
    
    def extract_all(self, indices=None, exclude=None, store_images=False, verbose=True):
        """Extract full dataset."""
        if indices is None:
            indices = list(range(
                self.cfg.file_start,
                self.cfg.file_end + 1,
                self.cfg.file_step
            ))
        
        if exclude:
            indices = [i for i in indices if i not in exclude]
        
        all_cand = []
        all_sigma = []
        meta = {}
        
        for i, idx in enumerate(indices):
            if verbose:
                print(f"[{i+1}/{len(indices)}] File {idx}")
            
            try:
                res = self.extract_file(idx)
                cand = res['candidates']
                
                if len(cand) > 0:
                    tagged = np.zeros(
                        len(cand),
                        dtype=cand.dtype.descr + [('file_idx', 'i4')]
                    )
                    for field in cand.dtype.names:
                        tagged[field] = cand[field]
                    tagged['file_idx'] = idx
                    
                    all_cand.append(tagged)
                    all_sigma.append(res['sigma'])
                
                meta[idx] = {
                    'path': res['path'],
                    'n_cand': len(cand),
                    'sigma': res['sigma']
                }
                if store_images:
                    meta[idx]['images'] = res['images']
                    
            except Exception as e:
                print(f"  ⚠️  {e}")
                meta[idx] = {'error': str(e)}
        
        candidates = np.concatenate(all_cand) if all_cand else np.array([])
        
        self._dataset = {
            'indices': np.array(indices),
            'candidates': candidates,
            'sigmas': np.array(all_sigma) if all_sigma else np.array([]),
            'meta': meta
        }
        
        return self._dataset
    
    # === FILTERING (always from cfg.filter) ===
    
    def set_filter(self, filter_dict=None, **kwargs):
        """Update filter parameters in cfg.
        
        Args:
            filter_dict: Dictionary of filters to apply
            **kwargs: Individual filter parameters
        """
        if not hasattr(self.cfg, 'filter'):
            self.cfg.filter = {}
        
        # Apply dictionary if provided
        if filter_dict:
            for k, v in filter_dict.items():
                self.cfg.filter[k] = v
        
        # Apply kwargs (these override dict values if both provided)
        for k, v in kwargs.items():
            self.cfg.filter[k] = v
    
    def reset_filter(self, key=None):
        """Reset filter to None (disable)."""
        if not hasattr(self.cfg, 'filter'):
            return
        
        if key:
            self.cfg.filter[key] = None
        else:
            for k in self.cfg.filter:
                self.cfg.filter[k] = None
    
    def get_filtered(self, data=None):
        """Apply current cfg.filter to data."""
        if data is None:
            data = self.candidates
        
        if len(data) == 0:
            return np.array([])
        
        filt = getattr(self.cfg, 'filter', {})
        return apply_filter(data, filt)
    
    # === LOAD/SAVE ===
    def _apply_exclusion(self, exclude):
        """Remove excluded indices from dataset."""
        if not self._dataset or not exclude:
            return
        
        mask = ~np.isin(self._dataset['indices'], exclude)
        self._dataset['indices'] = self._dataset['indices'][mask]
        
        cand = self._dataset['candidates']
        if len(cand) > 0:
            cmask = ~np.isin(cand['file_idx'], exclude)
            self._dataset['candidates'] = cand[cmask]
        
        for idx in exclude:
            self._dataset['meta'].pop(idx, None)
        
        n = len(exclude)
        print(f"⏭️  Excluded {n} files")
        
    def load(self, idx=None, update=False, exclude=None):
        """Load cached or extract.
        
        Args:
            idx: File index (single file) or None (dataset)
            update: Force re-extraction
            exclude: List of file indices to skip
        """
        base = self.cfg.processed_path()
        root, _ = os.path.splitext(base)
        
        if idx is not None:
            # Single file
            if exclude and idx in exclude:
                print(f"⏭️  Skipping file {idx} (excluded)")
                return None
                
            cache = f"{root}_{idx}.npy"
            
            if not update and os.path.exists(cache):
                print(f"📂 Cached (file {idx})")
                cand = np.load(cache, allow_pickle=True)
                res = self.extract_file(idx)
                res['candidates'] = cand
            else:
                res = self.extract_file(idx, update=True)
                self.save(res['candidates'], idx)
            
            self._current = res
            return res
        else:
            # Dataset
            cache = f"{root}_dataset.npz"
            
            if not update and os.path.exists(cache):
                print(f"📂 Cached dataset")
                data = np.load(cache, allow_pickle=True)
                self._dataset = {
                    'indices': data['indices'],
                    'candidates': data.get('candidates', np.array([])),
                    'sigmas': data.get('sigmas', np.array([])),
                    'meta': data.get('meta', {}).item() if 'meta' in data else {}
                }
                
                # Apply exclusion
                if exclude:
                    self._apply_exclusion(exclude)
            else:
                self._dataset = self.extract_all(exclude=exclude)
                self.save(self._dataset)
            
            return self._dataset
    
    def save(self, data, idx=None):
        """Save results."""
        base = self.cfg.processed_path()
        root, _ = os.path.splitext(base)
        os.makedirs(os.path.dirname(root), exist_ok=True)
        
        if idx is not None:
            path = f"{root}_{idx}.npy"
            np.save(path, data)
            print(f"💾 File {idx}")
        else:
            path = f"{root}_dataset.npz"
            np.savez(
                path,
                indices=data['indices'],
                candidates=data['candidates'],
                sigmas=data['sigmas'],
                meta=data['meta']
            )
            n = len(data['indices'])
            c = len(data['candidates'])
            print(f"💾 Dataset: {n} files, {c} candidates")
    
    # === ACCESS ===
    
    def file(self, idx):
        """Get candidates from file."""
        if not self._dataset:
            raise ValueError("No dataset loaded")
        
        cand = self._dataset['candidates']
        if len(cand) == 0:
            return np.array([])
        
        return cand[cand['file_idx'] == idx]
    
    def range(self, start, end):
        """Get candidates from range."""
        if not self._dataset:
            raise ValueError("No dataset loaded")
        
        cand = self._dataset['candidates']
        if len(cand) == 0:
            return np.array([])
        
        mask = (cand['file_idx'] >= start) & (cand['file_idx'] <= end)
        return cand[mask]
    
    def sigma(self, idx=None):
        """Get overscan noise values."""
        if idx is not None:
            if idx in self._cache:
                return self._cache[idx]['sigma']
            if self._dataset:
                return self._dataset['meta'].get(idx, {}).get('sigma')
            return None
        
        # if self._current:
        #     return self._current.get('sigma')
        
        if self._dataset:
            return self._dataset.get('sigmas', np.array([]))
        
        return None
    
    # === STATUS ===
    def report(self):
        """Print status."""
        print("\n" + "="*50)
        print("Pipeline")
        print("-"*50)
        print(f"Dataset: {self.cfg.dataset_name}")
        print(f"Range: {self.cfg.file_start}-{self.cfg.file_end} (step {self.cfg.file_step})")
        print(f"Detection: {self.cfg.sig_thresh}σ, {self.cfg.min_pix}-{self.cfg.max_pix} px")
        
        if self._current:
            n = len(self._current.get('candidates', []))
            s = self._current.get('sigma')
            print(f"\nCurrent: File {self._current.get('index')}")
            print(f"  Candidates: {n}")
            if s:
                print(f"  σ: {s:.2f}")
        
        if self._dataset:
            nf = len(self._dataset['indices'])
            nc = len(self._dataset['candidates'])
            print(f"\nDataset: {nf} files, {nc} total candidates")
            
            sigs = self._dataset.get('sigmas', [])
            if len(sigs) > 0:
                print(f"  Avg σ: {np.mean(sigs):.2f} ± {np.std(sigs):.2f}")
            
            # Filtered count
            filtered = self.get_filtered()
            if len(filtered) > 0:
                print(f"\nFiltered: {len(filtered)}/{nc} ({len(filtered)/nc*100:.1f}%)")
        
        # Current filter
        filt = getattr(self.cfg, 'filter', {})
        active = {k: v for k, v in filt.items() if v is not None}
        if active:
            print(f"\nActive filters: {active}")
        
        print("="*50)
    
    def summary(self):
        """Quick dataset summary."""
        if not self._dataset:
            print("No dataset")
            return
        
        d = self._dataset
        nf = len(d['indices'])
        nc = len(d['candidates'])
        nfilt = len(self.get_filtered())
        
        print(f"{nf} files | {nc} candidates | {nfilt} filtered")
        
        if nc > 0:
            counts = [len(self.file(i)) for i in d['indices']]
            print(f"Per file: {np.min(counts)}-{np.max(counts)} (avg {np.mean(counts):.1f})")
    
    def clear_cache(self, idx=None):
        """Clear extraction cache."""
        if idx is None:
            self._cache.clear()
        elif idx in self._cache:
            del self._cache[idx]
    
    # === EXPORT ===
    def export(self, idx, stage='samp', force=False):
        """Export image stage to FITS.
        
        Args:
            idx: File index
            stage: 'samp', 'base', or 'corr'
            force: Force re-extraction if needed
        
        Returns:
            Path to exported FITS file
        """
        # Ensure extracted
        if idx not in self._cache or force:
            self.extract_file(idx, update=force)
        
        if idx not in self._cache:
            raise ValueError(f"Failed to extract file {idx}")
        
        res = self._cache[idx]
        
        # Get image
        if stage not in res['images']:
            raise ValueError(f"Stage '{stage}' not available")
        
        im = res['images'][stage]
        
        # Output path
        out = os.path.join(
            self.cfg.data_root,
            self.cfg.dataset_name,
            'processed'
        )
        os.makedirs(out, exist_ok=True)
        
        path = os.path.join(out, f'{stage}_{idx}.fits')
        
        # Create FITS
        hdu = fits.PrimaryHDU(im)
        
        # Metadata
        hdu.header['FILEIDX'] = idx
        hdu.header['DATASET'] = self.cfg.dataset_name
        hdu.header['STAGE'] = stage.upper()
        hdu.header['AMP'] = self.cfg.amp
        
        if stage != 'raw':
            hdu.header['NSAMP'] = getattr(self.cfg, 'nsamp', 1)
        
        if stage in ['base', 'corr']:
            hdu.header['BASELINE'] = self.cfg.baseline
            hdu.header['SIGMA'] = res['sigma']
        
        if stage == 'corr':
            hdu.header['BIAS'] = self.cfg.bias
            hdu.header['NSIGMA'] = self.cfg.nsigma
        
        # Region info
        (xos0, xos1), (yos0, yos1) = self.cfg.os
        (xaa0, xaa1), (yaa0, yaa1) = self.cfg.aa
        
        hdu.header['XOS0'] = xos0
        hdu.header['XOS1'] = xos1
        hdu.header['YOS0'] = yos0 if yos0 is not None else 0
        hdu.header['YOS1'] = yos1 if yos1 is not None else im.shape[0]
        hdu.header['XAA0'] = xaa0
        hdu.header['XAA1'] = xaa1
        hdu.header['YAA0'] = yaa0
        hdu.header['YAA1'] = yaa1
        
        # Save
        hdu.writeto(path, overwrite=True)
        print(f"✓ Exported: {path}")
        
        return path
    
    # === PROPERTIES ===
    
    @property
    def images(self):
        """Current images."""
        return self._current.get('images', {})
    
    @property
    def candidates(self):
        """All candidates (unfiltered)."""
        if self._dataset:
            return self._dataset['candidates']
        elif self._current:
            return self._current.get('candidates', np.array([]))
        return np.array([])
    
    @property
    def filtered(self):
        """Filtered candidates."""
        return self.get_filtered()
    
    @property
    def dataset(self):
        """Full dataset."""
        return self._dataset
    
    @property
    def current(self):
        """Current file result."""
        return self._current