# src/viewer.py
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle, Circle
from src.extract import GRADE_MAP

class Viewer:
    def __init__(self, pipeline):
        self.pipe = pipeline
        self.cfg = pipeline.cfg
        
        self.settings = {
            'cmap': 'viridis',
            'clip': 3,
            'figsize': (10, 8),
            'dpi': 150,
            'grid_alpha': 0.3,
            'k_sigma': 3.0,
            'alpha': 0.7,
            'max_ellipse': 2000
        }
    
    def view(self, idx, stage='corr', regions=False, marks=True, **kw):
        """View pipeline stage."""
        res = self.pipe.extract_file(idx)
        img = res['images'][stage]
        
        fig, ax = plt.subplots(figsize=kw.get('figsize', self.settings['figsize']))
        
        self._render(ax, img, **kw)
        
        if regions and stage != 'aa':
            self._regions(ax, stage, img.shape)
        
        if marks and stage == 'aa' and len(res['candidates']) > 0:
            self._markers(ax, res['candidates'], 'yellow', f"{len(res['candidates'])} hits")
        
        ax.set_title(self._title(idx, stage, res), fontweight='bold', pad=10)
        ax.set_xlabel('X [px]')
        ax.set_ylabel('Y [px]')
        
        if kw.get('stats', True):
            self._stats(ax, img, res.get('sigma'))
        
        if kw.get('grid', True):
            ax.grid(alpha=self.settings['grid_alpha'])
        
        plt.tight_layout()
        if kw.get('save'):
            plt.savefig(kw['save'], dpi=self.settings['dpi'], bbox_inches='tight')
        plt.show()
        
        return fig, ax
    
    def filtered(self, idx, **kw):
        """View filtered X-rays."""
        res = self.pipe.extract_file(idx)
        img = res['images']['aa']
        cand = res['candidates']
        xrays = self.pipe.get_filtered(cand)
        
        fig, ax = plt.subplots(figsize=kw.get('figsize', self.settings['figsize']))
        self._render(ax, img, **kw)
        
        if len(xrays) > 0:
            self._markers(ax, xrays, 'red', f"{len(xrays)} X-rays")
        
        n_cand = len(cand)
        keep = len(xrays) / n_cand * 100 if n_cand > 0 else 0
        
        ax.set_title(f"File {idx}: {len(xrays)}/{n_cand} ({keep:.1f}%)", 
                    fontweight='bold', pad=10)
        ax.set_xlabel('X [px]')
        ax.set_ylabel('Y [px]')
        
        if kw.get('stats', True):
            self._stats(ax, img, res.get('sigma'))
        if kw.get('grid', True):
            ax.grid(alpha=self.settings['grid_alpha'])
        
        plt.tight_layout()
        if kw.get('save'):
            plt.savefig(kw['save'], dpi=self.settings['dpi'], bbox_inches='tight')
        plt.show()
        
        return fig, ax
    
    def compare(self, idx, **kw):
        """Side-by-side: all vs filtered."""
        res = self.pipe.extract_file(idx)
        img = res['images']['aa']
        cand = res['candidates']
        xrays = self.pipe.get_filtered(cand)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=kw.get('figsize', (16, 7)))
        
        self._render(ax1, img, **kw)
        if len(cand) > 0:
            self._markers(ax1, cand, 'yellow', s=4, alpha=0.5)
        ax1.set_title(f"All: {len(cand)}")
        ax1.set_xlabel('X [px]')
        ax1.set_ylabel('Y [px]')
        
        self._render(ax2, img, **kw)
        if len(xrays) > 0:
            self._markers(ax2, xrays, 'red', s=4)
        keep = len(xrays) / len(cand) * 100 if len(cand) > 0 else 0
        ax2.set_title(f"Filtered: {len(xrays)} ({keep:.1f}%)")
        ax2.set_xlabel('X [px]')
        ax2.set_ylabel('Y [px]')
        
        fig.suptitle(f"File {idx}", fontsize=14, y=1.02)
        plt.tight_layout()
        if kw.get('save'):
            plt.savefig(kw['save'], dpi=self.settings['dpi'], bbox_inches='tight')
        plt.show()
        
        return fig, (ax1, ax2)
    
    def stages(self, idx, **kw):
        """Grid of pipeline stages."""
        res = self.pipe.extract_file(idx)
        imgs = res['images']
        cand = res['candidates']
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        names = [
            ('raw', 'Raw'),
            ('samp', 'Averaged'),
            ('base', 'Baseline'),
            ('corr', 'Corrected'),
            ('aa', 'Active'),
            ('aa', f'Hits ({len(cand)})')
        ]
        
        for ax, (stage, title) in zip(axes, names):
            img = imgs[stage]
            self._render(ax, img, cbar=False, **kw)
            ax.set_title(title, fontsize=10)
            ax.axis('off')
            
            if 'Hits' in title and len(cand) > 0:
                self._markers(ax, cand, 'yellow', s=2, alpha=0.8)
        
        fig.suptitle(f"Pipeline: File {idx}", fontsize=14, y=0.995)
        plt.tight_layout()
        if kw.get('save'):
            plt.savefig(kw['save'], dpi=self.settings['dpi'], bbox_inches='tight')
        plt.show()
        
        return fig, axes
    
    def inspect(self, idx, hit, win=20, **kw):
        """Zoom into specific hit."""
        res = self.pipe.extract_file(idx)
        img = res['images']['aa']
        cand = res['candidates']
        xrays = self.pipe.get_filtered(cand)
        
        if hit >= len(xrays):
            raise ValueError(f"Hit {hit} not found (max {len(xrays)-1})")
        
        h = xrays[hit]
        x, y = int(h['x']), int(h['y'])
        
        h_img, w = img.shape
        x1, x2 = max(0, x-win), min(w, x+win)
        y1, y2 = max(0, y-win), min(h_img, y+win)
        
        fig = plt.figure(figsize=(12, 5))
        ax1 = fig.add_subplot(121)
        ax2 = fig.add_subplot(122, projection='3d')
        
        zoom = img[y1:y2, x1:x2]
        self._render(ax1, zoom, **kw)
        ax1.scatter(x-x1, y-y1, s=100, facecolors='none', 
                   edgecolors='red', linewidths=2)
        ax1.set_title(f"Hit {hit}")
        
        X, Y = np.meshgrid(range(zoom.shape[1]), range(zoom.shape[0]))
        ax2.plot_surface(X, Y, zoom, cmap='viridis', alpha=0.9)
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_zlabel('ADU')
        ax2.set_title('Profile')
        
        npix = h['tnpix'] if 'tnpix' in h.dtype.names else h['npix']
        info = f"Hit {hit} | ({x:.1f}, {y:.1f}) | {h['flux']:.0f} ADU | {npix} px"
        fig.text(0.5, 0.02, info, ha='center', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        
        plt.tight_layout()
        if kw.get('save'):
            plt.savefig(kw['save'], dpi=self.settings['dpi'], bbox_inches='tight')
        plt.show()
        
        return fig, (ax1, ax2)
    
    def overscan(self, idx, **kw):
        """View overscan before/after masking."""
        res = self.pipe.extract_file(idx)
        os_raw = res['images']['os_raw']
        os_masked = res['images']['os_masked']
        stats = res['stats']
        
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
        
        # Raw overscan
        im1 = ax1.imshow(os_raw, cmap='viridis', aspect='auto', origin='lower')
        ax1.set_title('Raw Overscan')
        ax1.set_xlabel('Column')
        ax1.set_ylabel('Row')
        plt.colorbar(im1, ax=ax1, label='ADU')
        
        # Masked overscan
        im2 = ax2.imshow(os_masked, cmap='viridis', aspect='auto', origin='lower')
        ax2.set_title('Masked Overscan (hot → NaN)')
        ax2.set_xlabel('Column')
        ax2.set_ylabel('Row')
        plt.colorbar(im2, ax=ax2, label='ADU')
        
        # Histogram comparison
        raw_flat = os_raw.flatten()
        masked_flat = os_masked[~np.isnan(os_masked)].flatten()
        
        ax3.hist(raw_flat, bins=100, alpha=0.5, label='Raw', color='gray', density=True)
        ax3.hist(masked_flat, bins=100, alpha=0.7, label='Masked', color='steelblue', density=True)
        
        ax3.axvline(np.median(masked_flat), color='red', ls='--', lw=2, label='Median')
        ax3.set_xlabel('ADU')
        ax3.set_ylabel('Density')
        ax3.set_title('Distribution')
        ax3.legend()
        ax3.grid(alpha=0.3)
        
        # Stats text
        info = f"MAD={stats['mad']:.2f} | STD={stats['std']:.2f} | RMS={stats['rms']:.2f}"
        n_hot = np.sum(np.isnan(os_masked))
        n_total = os_raw.size
        pct = n_hot / n_total * 100
        info += f"\nMasked: {n_hot}/{n_total} ({pct:.1f}%)"
        
        fig.text(0.5, 0.02, info, ha='center', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        
        fig.suptitle(f'Overscan Analysis - File {idx}', fontsize=14, y=0.98)
        plt.tight_layout()
        
        if kw.get('save'):
            plt.savefig(kw['save'], dpi=self.settings['dpi'], bbox_inches='tight')
        plt.show()
        
        return fig, (ax1, ax2, ax3)
    
    def clusters(self, cluster_id, win=40, **kw):
        """Inspect single cluster in detail.
        
        Parameters
        ----------
        cluster_id : int
            Cluster index in the FILTERED dataset (pipe.filtered)
        win : int
            Window size around cluster
        """
        
        # Get the cluster from filtered dataset
        if not hasattr(self.pipe, 'filtered') or self.pipe.filtered is None:
            raise ValueError("No filtered dataset available. Run pipe.set_filter() first.")
        
        filtered = self.pipe.filtered
        if cluster_id >= len(filtered):
            raise ValueError(f"Cluster {cluster_id} not found in filtered dataset (max {len(filtered)-1})")
        
        c = filtered[cluster_id]
        
        # Get the file this cluster came from
        if 'file_idx' in c.dtype.names:
            file_idx = c['file_idx']
        else:
            if not self.pipe.current:
                raise ValueError("No current file loaded. Load a file first.")
            file_idx = self.pipe.current['index']
        
        res = self.pipe.extract_file(file_idx)
        img = res['images']['aa']
        sigma = res['sigma']
        
        if 'cluster_dict' not in res:
            print("Warning: cluster_dict not available")
            return
        
        cluster_dict = res['cluster_dict']
        file_candidates = res['candidates']
        
        # Use detection_id if available, otherwise search by position
        if 'detection_id' in c.dtype.names:
            match_idx = c['detection_id']
            print(f"Viewing filtered cluster {cluster_id} → file {file_idx}, detection {match_idx}")
        else:
            match_idx = None
            for i, fc in enumerate(file_candidates):
                if abs(fc['x'] - c['x']) < 0.01 and abs(fc['y'] - c['y']) < 0.01:
                    match_idx = i
                    break
            
            if match_idx is None:
                raise ValueError(f"Could not find cluster in original file {file_idx}!")
            
            print(f"Viewing filtered cluster {cluster_id} → file {file_idx}, cluster {match_idx} (matched by position)")
        
        # Get actual cluster pixels from dict
        hits = cluster_dict['hits'][match_idx]
        
        # Extract pixel coordinates (these are in ACTIVE AREA coordinates)
        pixel_x = [hits[i]['x'] for i in range(len(hits))]
        pixel_y = [hits[i]['y'] for i in range(len(hits))]
        pixel_vals = [hits[i]['ADU'] for i in range(len(hits))]
        
        # Use centroid from actual pixel data
        x = int(c['x'])
        y = int(c['y'])
        
        # Debug: print coordinates
        print(f"Cluster centroid: ({c['x']:.1f}, {c['y']:.1f})")
        print(f"Pixel coords: x={pixel_x}, y={pixel_y}")
        
        # Create window around cluster center (in active area coords)
        h_img, w_img = img.shape
        x1, x2 = max(0, x-win), min(w_img, x+win)
        y1, y2 = max(0, y-win), min(h_img, y+win)
        
        zoom = img[y1:y2, x1:x2]
        
        # Get grade info
        grade_name = {v: k for k, v in GRADE_MAP.items()}.get(c['label'], 'unknown')
        
        fig = plt.figure(figsize=(16, 5))
        
        # Image WITHOUT cluster markers
        ax1 = fig.add_subplot(131)
        self._render(ax1, zoom, cbar=True, **kw)
        ax1.set_title(f'Cluster {cluster_id} ({grade_name})')
        ax1.set_xlabel('X [px] (window)')
        ax1.set_ylabel('Y [px] (window)')
        
        # Mask overlay with purple heatmap
        ax2 = fig.add_subplot(132)

        # Create mask from ACTUAL cluster pixels
        cluster_mask = np.zeros_like(zoom, dtype=bool)
        for px, py in zip(pixel_x, pixel_y):
            wx, wy = px - x1, py - y1
            if 0 <= wx < zoom.shape[1] and 0 <= wy < zoom.shape[0]:
                cluster_mask[wy, wx] = True

        # Create a masked array
        zoom_masked = np.ma.masked_array(zoom, mask=~cluster_mask)

        # Show background in grayscale
        ax2.imshow(zoom, cmap='gray', origin='lower', alpha=0.3, interpolation='nearest')

        # Overlay cluster pixels in purple colormap
        if cluster_mask.any():
            cluster_vals = zoom[cluster_mask]
            vmin, vmax = cluster_vals.min(), cluster_vals.max()
            
            im = ax2.imshow(zoom_masked, cmap='Purples', origin='lower', 
                            alpha=0.8, interpolation='nearest',
                            vmin=vmin, vmax=vmax)
            
            cbar = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
            cbar.set_label('ADU', rotation=270, labelpad=15)

        # Draw boxes and annotate flux for each pixel
        for px, py, val in zip(pixel_x, pixel_y, pixel_vals):
            wx, wy = px - x1, py - y1
            if 0 <= wx < zoom.shape[1] and 0 <= wy < zoom.shape[0]:
                # Box around pixel
                square = Rectangle((wx-0.5, wy-0.5), 1, 1, 
                                fill=False, edgecolor='magenta', linewidth=1.5)
                ax2.add_patch(square)
                
                # Flux annotation in cyan
                ax2.text(wx-1.0, wy, f'{val:.0f}', 
                        color='cyan', fontsize=7, 
                        ha='right', va='center',)
                        # bbox=dict(boxstyle='round,pad=0.2', 
                        #         facecolor='black', alpha=0.6, linewidth=0))

        ax2.set_title(f'Cluster pixels ({len(hits)} px)')
        ax2.set_xlabel('X [px] (window)')
        ax2.set_ylabel('Y [px] (window)')
        ax2.set_xlim(-0.5, zoom.shape[1]-0.5)
        ax2.set_ylim(-0.5, zoom.shape[0]-0.5)
        
        # Profile - show pixel values vs Y position
        ax3 = fig.add_subplot(133)
        
        if pixel_x:
            # Sort by y coordinate
            pixel_data = sorted(zip(pixel_y, pixel_vals))
            y_coords = [p[0] for p in pixel_data]
            vals = [p[1] for p in pixel_data]
            
            ax3.scatter(y_coords, vals, s=50, alpha=0.7, 
                        color='purple', label='Cluster pixels', zorder=3)
            if len(y_coords) > 1:
                ax3.plot(y_coords, vals, 'purple', alpha=0.3, linewidth=1)
        
        threshold_val = getattr(self.cfg, 'threshold', 6.0) * sigma
        ax3.axhline(threshold_val, color='red', ls='--', lw=2, 
                    label=f'Threshold: {threshold_val:.0f}')
        ax3.axhline(0, color='gray', ls='-', lw=0.5)
        ax3.set_xlabel('Y [px] (active area)')
        ax3.set_ylabel('Pixel value [ADU]')
        ax3.set_title('Y-Profile')
        ax3.legend()
        ax3.grid(alpha=0.3)
        
        npix = c['tnpix'] if 'tnpix' in c.dtype.names else c['npix']
        info = (f"Cluster {cluster_id} (file {file_idx}) | Grade: {grade_name} | "
                f"Pos: ({c['x']:.1f}, {c['y']:.1f}) | "
                f"Flux: {c['flux']:.0f} | Pixels: {npix} | "
                f"Peak: {c['peak']:.0f}")
        fig.text(0.5, 0.02, info, ha='center', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        
        plt.tight_layout()
        if kw.get('save'):
            plt.savefig(kw['save'], dpi=self.settings['dpi'], bbox_inches='tight')
        plt.show()
        
        return fig, (ax1, ax2, ax3)
    
    def dataset_view(self, indices=None, **kw):
        """View multiple files in grid."""
        if indices is None:
            if self.pipe.dataset:
                indices = self.pipe.dataset['indices'][:6]
            else:
                indices = list(range(self.cfg.file_start, 
                                   min(self.cfg.file_start + 6, self.cfg.file_end + 1),
                                   self.cfg.file_step))
        
        n = len(indices)
        ncols = min(3, n)
        nrows = (n + ncols - 1) // ncols
        
        fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 5*nrows))
        axes = np.atleast_2d(axes)
        
        for i, idx in enumerate(indices):
            row, col = i // ncols, i % ncols
            ax = axes[row, col]
            
            res = self.pipe.extract_file(idx)
            img = res['images']['aa']
            cand = res['candidates']
            xrays = self.pipe.get_filtered(cand)
            
            self._render(ax, img, cbar=False, **kw)
            
            if len(xrays) > 0:
                self._markers(ax, xrays, 'red', s=3, alpha=0.8)
            
            ax.set_title(f"File {idx}: {len(xrays)} X-rays")
            ax.axis('off')
        
        # Hide empty subplots
        for i in range(n, nrows * ncols):
            row, col = i // ncols, i % ncols
            axes[row, col].axis('off')
        
        plt.suptitle('Dataset Overview', fontsize=14, y=1.02)
        plt.tight_layout()
        if kw.get('save'):
            plt.savefig(kw['save'], dpi=self.settings['dpi'], bbox_inches='tight')
        plt.show()
        
        return fig, axes
    
    # === Helpers (unchanged) ===
    
    def _render(self, ax, img, cbar=True, **kw):
        clip = kw.get('clip', self.settings['clip'])
        mu, sig = np.mean(img), np.std(img)
        
        im = ax.imshow(img, cmap=self.settings['cmap'], origin='lower',
                      vmin=mu - clip*sig, vmax=mu + clip*sig, 
                      interpolation='nearest')
        
        if cbar:
            cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.set_label('ADU', rotation=270, labelpad=15)
        
        return im
    
    def _markers(self, ax, hits, color, label=None, s=None, alpha=None):
        if len(hits) == 0:
            return
            
        if alpha is None:
            alpha = self.settings['alpha']
        
        has_ellipse = all(f in hits.dtype.names for f in ('a', 'b', 'theta'))
        
        if len(hits) > self.settings['max_ellipse'] or not has_ellipse:
            sz = s if s is not None else 8
            ax.scatter(hits['x'], hits['y'], s=sz, facecolors='none',
                      edgecolors=color, alpha=alpha, linewidths=0.8, label=label)
            if label:
                ax.legend(loc='upper right', fontsize=9)
            return
        
        k = self.settings['k_sigma']
        for h in hits:
            w, hgt = 2*k*h['a'], 2*k*h['b']
            if not np.isfinite(w) or w <= 0 or hgt <= 0:
                continue
            ang = h['theta'] * 180 / np.pi
            lw = 1.0 if len(hits) > 500 else 1.5
            e = Ellipse((h['x'], h['y']), w, hgt,
                       angle=ang,
                       fc='none', ec=color, alpha=alpha, lw=lw)
            ax.add_patch(e)
        
        if label:
            ax.plot([], [], color=color, label=label)
            ax.legend(loc='upper right', fontsize=9)
    
    def _regions(self, ax, stage, shape):
        (xos0, xos1), (yos0, yos1) = self.cfg.os
        (xaa0, xaa1), (yaa0, yaa1) = self.cfg.aa
        
        if stage in ['raw', 'samp', 'base', 'corr']:
            if yos0 and yos1:
                rect = Rectangle((xos0, yos0), xos1-xos0, yos1-yos0,
                               fc='none', ec='cyan', lw=2, label='Overscan')
            else:
                rect = Rectangle((xos0, 0), xos1-xos0, shape[0],
                               fc='none', ec='cyan', lw=2, label='Overscan')
            ax.add_patch(rect)
            
            if hasattr(self.cfg, 'os_clean'):
                c = self.cfg.os_clean
                if c and 'center' in c and 'radius' in c:
                    cx, cy = c['center']
                    yoff = yos0 if yos0 else 0
                    circ = Circle((xos0+cx, yoff+cy), c['radius'],
                                fc='none', ec='lime', lw=2, ls='--', 
                                label='Clean')
                    ax.add_patch(circ)
            
            if stage != 'aa':
                rect = Rectangle((xaa0, yaa0), xaa1-xaa0, yaa1-yaa0,
                               fc='none', ec='yellow', lw=2, ls='--', 
                               label='Active')
                ax.add_patch(rect)
            
            ax.legend(loc='upper right', fontsize=9)
    
    def _stats(self, ax, img, sig=None):
        mu, std, med = np.mean(img), np.std(img), np.median(img)
        txt = f"μ={mu:.1f}\nσ={std:.1f}\nmed={med:.1f}"
        if sig is not None:
            txt += f"\nσ_read={sig:.2f}"
        
        ax.text(0.98, 0.02, txt, transform=ax.transAxes,
               va='bottom', ha='right', fontsize=9,
               bbox=dict(boxstyle='round', fc='black', alpha=0.7),
               color='white')
    
    def _title(self, idx, stage, res):
        names = {
            'raw': 'Raw',
            'samp': f'Averaged ({self.cfg.nsamp})',
            'base': 'Baseline',
            'corr': 'Corrected',
            'aa': 'Active'
        }
        
        title = f"File {idx}: {names.get(stage, stage.upper())}"
        if res.get('sigma'):
            title += f" | σ_read={res['sigma']:.2f}"
        
        return title