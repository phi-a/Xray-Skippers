Figure 2 - unadopted 12/2 candidate preview

Candidate B2 (I002 amplifier 2), frame 17, active-image coordinates
x=[24,88), y=[8,72), a real 64x64-pixel crop. The five-grade illustration
contains 20 clusters, including isolated examples of all five grades.
No cluster is clipped by the crop and no cosmic-mask pixels lie in it.

The code calls Xray-morphology/src/xmorphology.py with event=12 sigma,
split=2 sigma, four-neighbor connectivity, and no cosmic mask. The image
preprocessing is the verified Xray2 preprocessing used for the spectral
results. All cluster fields match the Xray2 spectral extractor exactly
(after converting the morphology module's one-based grade numbers).
The comparison was made on all five search frames, not just the final tile.

The cosmic morphology code is used only to screen candidate crops for a
clear illustration; its mask is not applied to the displayed segmentation.
No pixels or clusters were manually erased, moved, or relabeled. All detected
clusters in the selected tile are displayed. The tile was selected for grade
diversity and clear shapes, not as a statistical sample or a spectral result.
Thus Table 3 remains the independent full-dataset morphology measurement.

This candidate is not adopted in the paper. Its insertion, replacement caption,
and C-split prose edit were reverted at the user's request. The manuscript
again uses the original figures/XRAY-morpholoy1.png with its prior caption.
The candidate image and reproducible search remain here for reference only.
The user wants the original figure formatting preserved in any future preview.
No extraction settings, numerical results, or Table 3 entries were changed.

Reproduce with Xray2 Python:
  python -B analysis/epsilon_3p7/figure2_tile.py --analysis-root PATH_TO_XRAY2 --morphology-root PATH_TO_XRAY_MORPHOLOGY --frame 17 --x 24 --y 8
Omit the frame/x/y options to repeat the fixed five-frame candidate search.
Source paths, hashes, crop details, and cluster records: selected_tile.json.
