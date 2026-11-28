# Paper figure archive

This archive follows [main-v10.tex](../main-v10.tex) at paper commit
`c99e471d21bf9f365f6467a3e3f8db651529b37a`. The manuscript and its original
PNGs are unchanged.

| Figure | Manuscript asset | What is preserved and verified |
| --- | --- | --- |
| 1. Irradiation configuration | [Configuration PNG](../figures/XRAY-radiation-configuration1.png) | Exact manuscript image retained. The editable drawing was not located in the source folders reviewed. |
| 2. Cluster morphology | [Morphology PNG](../figures/XRAY-morpholoy1.png) | Exact manuscript image and [historical pixel audit](../analysis/epsilon_3p7/morphology_figure_verification.json). The audit identifies B2 frame 9, amp 2, active-image crop `x=[86,150), y=[0,64)`. The original plot and charged-particle classifier were not recovered. The separate 12/2 previews were not used in the manuscript. |
| 3. Full-quadrant Fe-55 spectra | [Spectra PNG](../figures/XRAY-histogram1.png) | Rebuilt byte-for-byte from the frozen C2, B2, and B4 histogram and fit CSVs, applying the paper's 3.7 eV pair-creation calibration. |
| 4. Vertical charge transfer | [Transfer PNG](../figures/XRAY-yTransfer-vs-PixelValue.png) | Exact manuscript image, [CTI notebook](sources/Xray2/HotPixelCTI1300.ipynb), [saved execution log](sources/Xray2/HotPixelCTI1300-cell-1-output.txt), and [fit summary](sources/Xray2/hot_pixel_cti_summary.csv). The notebook's CTI values agree with the manuscript legend to 0.01 ppm/px. The notebook output is not pixel-identical to the manuscript graphic, and raw-to-plot execution was not repeated here. |
| 5. Row-segmented spectra | [Row spectra PNG](../figures/XRAY-GAIN-segmentation1.png) | Rebuilt byte-for-byte from the frozen B2/B4 event fields and historical fitter. Fresh raw preprocessing is known not to reproduce the historical row cache. Retain the frozen inputs for this figure. |

## Verified rebuild, no Drive access

Run from the repository root with Python 3.11. The reference rebuild used
Python 3.11.9 on Windows.

```bash
python -m pip install -r code/requirements.txt
python -B code/rebuild.py
python -B code/verify.py --generated-root code/work/rebuilt
```

The rebuild uses a temporary copy of the original analysis inputs and writes
the results to `code/work/rebuilt`. The verifier
checks all five archived PNGs, the captured sources, the frozen calibration
inputs, the two regenerated PNGs, and six corrected spectrum CSVs. If a different
platform or font stack changes PNG rendering, use the reference environment for
the exact-image check. Do not replace the canonical PNGs with a new render.
The [calibration audit](../analysis/epsilon_3p7/README.txt) explains what was
reconciled and what remains unresolved.

## Google Drive inputs

The [DarkNESS/data folder](https://drive.google.com/drive/folders/1fguihaVvKKLf1gjp3R3izOtd9WOBM629)
holds the original files. The [input manifest](drive-inputs.csv) lists the 81
distinct raw `.fz` exposures, six processed fit CSVs and six event-catalogue
NPZs used by the paper workflows or their raw-data audits. The raw files are
about 2.62 GB and are not duplicated in Git. B2 and B4 share the same I002
exposures but use different amplifiers.

| Paper sample | Drive dataset | Amplifier | 100-row frames | Full-quadrant frames |
| --- | --- | ---: | ---: | ---: |
| C2 | `lotem01` | 2 | 23 | 23 |
| B2 | `I002` | 2 | 18 | 17 |
| B4 | `I002` | 4 | 18 | 17 |

Those counts describe the spectral audit. The CTI notebook uses a subset of
the full-quadrant files. All 93 paths were matched against Drive metadata.
The expected hashes are from prior analyses, not a fresh download. After
downloading or mounting the files, check the actual bytes before use.

```bash
python -B code/verify.py --data-root "/path/to/DarkNESS/data"
```

For raw investigations, install `code/requirements-raw.txt` instead.
Set `DARKNESS_DATA_ROOT` to a **local copy** of that folder before starting
Python. Some historical notebooks save processed data into the input tree.
For Figure 4, run cell 1 (zero-based) of
`HotPixelCTI1300.ipynb` with `code/sources/Xray2` on the Python
import path and a separate working directory for the output PNG and CSV. This
replays the saved analysis layout, not subsequent manuscript graphic edits.
For the publication notebook, set `XRAY_PAPER_RESULTS` to the absolute path of
`analysis/epsilon_3p7/corrected` and start Jupyter in the captured Xray2 folder.

The [source manifest](source-manifest.json) records exact source-file copies
and identifies notebooks whose outputs were stripped while retaining the code
cells. Captured notebooks are development snapshots, not a replacement for
the historical execution logs cited by the raw-data audits. Table 4 is outside
the figure rebuild. Its AP9/NIEL script and saved table are included for
reference and require a separate IRENE install for simulation.
