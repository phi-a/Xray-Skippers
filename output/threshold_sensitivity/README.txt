Threshold sensitivity study - 2026-10-08

Notation throughout: EVENT / SPLIT in sigma. Trial only; paper, production
caches, and manuscript figures were not changed. Pair-creation energy is
3.7 eV in both cases. All other pipeline and fit settings are held fixed.

All six 12/2 trial spectra exactly reproduce the saved baseline histogram
counts and bin centers, accepted-event counts, and fitted FWHM (within
1e-4 eV). All unrounded Table 3 morphology counts also reproduce exactly.

Table 3: rounded mean counts per image, 100-row exposures only.
Columns: sample, event/split, single, 2-split, L-split, C-split, extended
C2  12/2  29  58  68  16  140
C2  9/3  48  81  95  14  82
B2  12/2  20  40  49  20  156
B2  9/3  37  68  77  21  92
B4  12/2  1  11  29  3  193
B4  9/3  3  23  57  5  160

The changed grade distribution changes the GRE interpretation. From the
rounded table entries, B2/C2 goes 0.70 -> 0.81; B4/C2 0.26 -> 0.37;
B4/B2 0.38 -> 0.46. Unrounded ratios are retained in comparison.json.
These changes describe selection-dependent morphology, not a change in
physical irradiation or detector damage.

Fitted FWHM at 5.895 keV, eV (errors from fit covariance only):
C2 100 rows: 166.76 +/- 2.21 -> 172.59 +/- 1.95
B2 100 rows: 181.37 +/- 3.26 -> 189.14 +/- 2.59
B4 100 rows: 249.58 +/- 9.27 -> 271.08 +/- 6.45
C2 full quadrant: 168.70 +/- 1.11 -> 177.53 +/- 0.93
B2 full quadrant: 196.66 +/- 2.37 -> 211.70 +/- 1.86
B4 full quadrant: 352.41 +/- 9.39 -> 463.70 +/- 8.56

Controls: at either split threshold, lowering the event threshold from
12 to 9 leaves all selected spectral events and all morphology counts
unchanged in all six datasets. Thus the selected-data differences in this
study originate from raising the split threshold from 2 to 3. This conclusion
is specific to these datasets and selections.

The change both alters collected charge and changes which clusters pass the
grade cuts. Broader fits cannot be assigned to either mechanism alone from
this comparison. In full-quadrant B4, the K-beta/K-alpha separation also
changes from 622.93 to 691.75 eV; chi-square/ndf rises from 1.37 to 2.38.
The 9/3 fit is therefore a sensitivity result requiring model/selection
review before adoption.

Additional provenance issue: fresh row-segment spectra at 12/2 do not
reproduce the frozen row-figure cache, despite exact reproduction of all
six primary spectral histograms. On B2 frame 5 the frozen cache noise is
611.05 ADU versus 616.35 ADU under current preprocessing. The source cache
has not changed since capture. Its historical preprocessing is unresolved.
The row trials in comparison.json must not be presented as validated
replacements for the manuscript row figure.

Recommendation: retain the verified 12/2 baseline while assessing 9/3 as a
systematic alternative. Consistency alone does not demonstrate that 9/3 is
better: it yields more accepted events but broader lines and different grade
ratios. If adopted, regenerate the event-dependent tables, gain calibration,
spectra, row/CTI analysis, GRE prose, and resolution-bound calculations from
one documented configuration. Do not choose thresholds based only on a
preferred GRE or FWHM result.

Reproduce with Xray2 Python and original data:
  python -B analysis/epsilon_3p7/compare_thresholds.py --analysis-root PATH_TO_XRAY2
