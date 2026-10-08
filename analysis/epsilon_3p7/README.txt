3.7 eV calibration reconciliation - 2026-10-08

Baseline manuscript: Git commit b1e5938 (main-v10.tex).
Input copies were explicitly approved by the user. Original Drive CSVs and
event caches were read only. See provenance.json for source paths and SHA-256
hashes, including hashes of the frozen inputs.

Reproduce the corrected CSVs, numerical checks, and two paper figures:
  python -B analysis/epsilon_3p7/reconcile.py
Use an environment containing NumPy, SciPy, and Matplotlib (the Xray2 .venv
was used here). Drive access is not required after the approved initial capture.
Do not use --capture again; the script refuses to overwrite its baseline.

Scientific scope
- Pair-creation energy: 3.65 -> 3.7 eV; K-alpha energy remains 5895 eV.
- Full-spectrum ADU histograms, fit curves, and fit parameters are frozen.
  No event extraction or full-spectrum production refit was performed.
- Gains and their uncertainties scale by 3.7/3.65; measured electron-unit
  widths, read noise, and charge loss scale by 3.65/3.7. Fano noise scales by
  sqrt(3.65/3.7), and residual/grade noise is recomputed in quadrature.
- Calibrated energy, FWHM and its uncertainty in eV, line separations,
  morphology counts, and dimensionless CTI are unchanged by this conversion.
  AP9 resolution bounds therefore retain their existing laboratory anchors.
- The row spectra reproduce all twelve original figure gain labels to their
  published 0.01 ADU/e precision before applying the conversion. Original
  inclusive row cuts are retained, including two boundary events in B2.
  Figure legends use "Rows lo-hi" instead of claiming half-open intervals.

Discrepancies resolved
- B4 full-quadrant chi-square: the saved histogram and fit independently give
  178.87351660372548 / 131 = 1.3654466916314922. The manuscript's old
  196.9/143 (1.38) is replaced with 178.9/131 (1.37). The historical cause of
  that old entry is not established; the adopted value is directly verified.
- The publication notebook's saved B2 output was stale (582.0 eV and
  146.2/66). The verified CSV and manuscript give 583.7 eV and 152.6/88;
  refreshed notebook outputs now agree with them.
- The old B2 segment paragraph omitted the 100-200 row gain of 177.80.
  Its verified old range is 177.80-179.49; the corrected range is
  180.24-181.95 ADU/e. B4 endpoints become 174.16 and 151.08 ADU/e.
- The stored segmentation notebook had evolved to a slide layout. This
  script restores a reproducible two-panel paper figure from the matching
  cached event coordinates and fluxes.
- The method prose incorrectly described constrained Gaussian centroids and
  amplitudes. The actual six-parameter fit is unconstrained. The blue method
  text now describes that fit and its reporting convention: fitting weights
  1/(counts+1); reported chi-square uses nonempty bins with variance=counts;
  ndf is the number of nonempty fit bins minus six. This documents the
  existing convention and does not change the estimator.

Analysis code (Xray2)
- lib/calibration.py defines the current calibration and reads each CSV's
  own epsilon (inferred from centroid/gain for legacy CSVs), rejecting mixed
  calibration records. New CSV exports record epsilon explicitly.
- The six paper dataset notebooks and gain-trend notebook use the shared
  constant. Their stale outputs were cleared; extraction notebooks were not
  rerun. XrayAnalysis_PUBLISH.ipynb was rerun against corrected/ and uses
  C2/B2/B4 labels. Its optional grade-0 comparison is disabled because that
  dataset is outside the six audited paper datasets.
- process_results.py uses each input CSV's own calibration, including its
  separate energy-window CSV. Old exploratory notebooks, batch energy-window
  selections, and NIEL data were not mass-replaced.
- Thirteen original source files, including complete old notebook outputs,
  are preserved in Xray2/archive/epsilon_3p65_20261008. Xray2 is not a Git
  repository in this workspace. The paper's original files remain in Git.

Verification
- corrected/verification.json records frozen-input hash checks, all six
  histogram and energy/FWHM invariance checks, and independently recomputed
  fit statistics. corrected/calibration_summary.csv and segment_gains.csv
  contain unrounded results.
- An independent refit to the six saved histograms confirms their fit
  parameters are at the same numerical minima (objective differences below
  2e-7). Those diagnostic refits were not substituted for production values.
- Syntax checks, legacy/new metadata checks, a mixed-calibration rejection
  check, and full publication notebook execution are recorded in validation.json.
- The revised paper was built with pdflatex/BibTeX and visually inspected.
  New or replacement method prose and changed manuscript numbers are blue.

Threshold provenance follow-up - 2026-10-08
The spectral-method paragraph now specifies 12 sigma / 2 sigma in blue.
Five preserved original notebooks explicitly report these values in saved
execution output. Their corresponding saved fit outputs match the baseline
results. The C2 full-quadrant notebook has source configuration but no saved
execution output. To check it, all 23 raw frames were reprocessed in memory:
all 51,666 cached events match exactly in every field, and all frame noise
values match. The original cache hash is unchanged. No production event
catalogue, spectrum, or fit was replaced.

This is evidence of consistency with the recorded configuration, not proof
that every threshold is uniquely identifiable from these bright events.
On C2 frame 8, 9/3 yields 2,234 candidates instead of the cached 2,159;
9/2 yields the same 2,159 as 12/2. It is not a threshold-optimization study.
See threshold_verification.json for per-frame comparisons, source and raw
file hashes, and excerpts of preserved notebook output. The excerpts also
include exploratory fits; they are evidence records, not adopted results.

The existing morphology illustration is a separate case and was retained.
Its grayscale panel matches B2 frame 9, sigma=617.75 ADU, at active-image
x=[86,150), y=[0,64). Excluding the legend and separate cosmic examples,
all 55 colored foreground pixels match a 3-sigma split mask. A 2-sigma split
adds 14 pixels in that comparison region. Both 9- and 12-sigma seeds give
the same displayed foreground. The original caption's 9/3 description is
therefore retained explicitly as illustrative; new blue caption text
separates it from the 12/2 spectral catalogues. The original plotting source,
cosmic classifier, and unique seed threshold are not established by this
pixel comparison. See morphology_figure_verification.json.

Reproduce these read-only checks with Xray2's Python and original Drive data:
  python -B analysis/epsilon_3p7/verify_thresholds.py --analysis-root PATH_TO_XRAY2
  python -B analysis/epsilon_3p7/verify_morphology_figure.py --analysis-root PATH_TO_XRAY2
These scripts write audit JSON only. They do not save reconstructed catalogues
or change the original raw files, caches, figures, or spectral results.

Figure 2 preview and Table 3 follow-up - 2026-10-08
The original Figure 2 plotting source was not located in Xray2, Xray, or
Xray-morphology (including archived notebook source). preview_morphology.py
reconstructs the identified raw tile using the current Xray2 detector and
grade classifier. Separate previews are saved under output/threshold_preview;
the manuscript, original morphology PNG, and production catalogs are unchanged.
The orange class explicitly means clusters over the 25-pixel size limit;
it does not reproduce the unidentified original cosmic classifier. The current
C-split classifier accepts 3-4 pixels in a column; this also differs from the
longer yellow trails shown in the original illustration. Both comparison
panels use the same current classifier, so their differences isolate the two
threshold configurations rather than a change of grading code.
In the full displayed tile, split/event=3/9 gives 179 foreground pixels and
29 intersecting clusters; 2/12 gives 211 pixels and 28 intersecting clusters.
These are illustration counts before the spectral flux selection, not Table 3.

Table 3 (Cluster Morphology Distribution) contains the 100-row exposures only.
verify_table3.py reprocessed all 59 raw source frames in memory at event=12,
split=2, applied the original flux/spatial/grade selections, and reproduced
all 15 table entries and all unrounded CSV morphology counts exactly.
Counts are divided by 23 images for C2 and 18 each for B2/B4, then rounded.
The 3.65 -> 3.7 eV conversion does not change these ADU-selected counts.

One pre-selection cache discrepancy is preserved in table3_verification.json:
C2's current cache has 7,918 candidates versus 7,904 in the 12/2 reconstruction
and preserved notebook output. Its 14 extra candidates have peaks between
9.386 and 11.549 sigma and fluxes 11,447-82,896 ADU. All are rejected by the
100,000 ADU lower flux cut used for morphology and spectral selections.
A 9/2 control exactly reproduces the cached fields on the affected frames;
this supports consistency with a lower seed threshold but does not establish
when or why the cache changed. B2 and B4 caches reproduce exactly at 12/2.
No cache or manuscript table has been changed.

Reproduce these checks/previews (requires original Drive data and Xray2):
  python -B analysis/epsilon_3p7/preview_morphology.py --analysis-root PATH_TO_XRAY2
  python -B analysis/epsilon_3p7/verify_table3.py --analysis-root PATH_TO_XRAY2

9/3 sensitivity comparison - 2026-10-08
See output/threshold_sensitivity/README.txt and comparison.json. This is a
separate trial at fixed epsilon=3.7 with all six baseline spectral histograms
and all Table 3 counts verified before comparison. No 9/3 result was adopted
in the paper. All selected-data changes trace to the split threshold, with
unchanged selected events when only the seed threshold changes from 12 to 9.
A newly identified preprocessing/provenance mismatch in the frozen row-figure
cache is recorded separately in that report and remains to be reconciled.

Figure 2 candidate search - 2026-10-08
The B2 frame-17 candidate remains a separate preview only. Its insertion into
the manuscript, replacement caption, and accompanying C-split definition edit
were reverted at the user's request. The original figure formatting and prior
caption are restored. Earlier calibration corrections remain in place.
See output/figure2_selection/README.txt and selected_tile.json for the candidate.

Figure 2 final presentation - 2026-10-08
At the user's request, retain the original Figure 2 graphic as an illustration.
Remove numerical event/split thresholds from its caption and add one blue
sentence stating that morphology assignments are sensitive to both thresholds.
The extraction methods retain event=12 sigma and split=2 sigma for the spectral
event catalogues. The random-tile previews and favorites remain separate.
No figure, catalogue, numerical result, or Table 3 entry was changed here.
This presentation supersedes the earlier caption listing separate thresholds;
the historical pixel-comparison and threshold-sensitivity audits remain intact.
