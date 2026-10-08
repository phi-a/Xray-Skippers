"""Reconstruct a threshold-comparison preview of the Figure 2 tile.

The original plotting script has not been located. This uses the current Xray2
extractor/classifier, labels clusters larger than its 25-pixel validation limit
explicitly, and does not attempt to reconstruct the old cosmic classifier.
Writes previews and their audit only; never edits the paper figure or catalogs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.analysis_root.resolve()
    sys.path.insert(0, str(root))
    from lib.ArchiveLib import DATA_ROOT, DatasetConfig
    from src.pipeline import Pipeline
    from src.extract import detect_tracks

    here = Path(__file__).resolve().parent
    paper = here.parents[1]
    output = paper / "output/threshold_preview"
    output.mkdir(exist_ok=True, parents=True)
    original = paper / "figures/XRAY-morpholoy1.png"
    original_hash = sha(original)
    cfg = DatasetConfig(
        "B2_threshold_preview", data_root=DATA_ROOT, dataset_name="I002",
        aa=((8, 537), (0, 639)), os=((538, 700), (0, 650)),
        file_prefix="dark_20m_1300_rows_", amp=2, nsamp=10,
        threshold=12., split_threshold=2., skip_first=True,
    )
    result = Pipeline(cfg).extract_file(9)
    active, sigma = result["images"]["aa"], result["sigma"]
    y0, y1, x0, x1 = 0, 64, 86, 150
    tile = active[y0:y1, x0:x1] / sigma
    records, masks = [], []
    colors = ["black", "#ff163d", "#39cfe8", "#a968ed", "#ffe44f", "#b9ed16", "#f6a400"]
    names = ["Background", "Single", "2-split", "L-split", "C-split", "Extended", "Over 25 pixels (rejected)"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-.5, 7, 1), 7)
    for event, split in ((9, 3), (12, 2)):
        objects, clusters, _ = detect_tracks(
            active, eventThresh=event*sigma, splitThresh=split*sigma, use_diagonal=False)
        mask = np.zeros_like(active, dtype=np.uint8)
        overlaps = []
        for obj in objects:
            index = int(obj["detection_id"])
            pixels = list(clusters["hits"][index].values())
            rr = np.array([p["y"] for p in pixels])
            cc = np.array([p["x"] for p in pixels])
            value = int(obj["label"]) + 1 if obj["npix"] <= cfg.max_pix else 6
            mask[rr, cc] = value
            inside = (rr >= y0) & (rr < y1) & (cc >= x0) & (cc < x1)
            if np.any(inside):
                overlaps.append({
                    "detection_id": index, "grade": names[value],
                    "full_cluster_pixels": int(obj["npix"]),
                    "pixels_in_tile": int(inside.sum()),
                    "flux_adu": float(obj["flux"]),
                    "peak_sigma": float(obj["peak"] / sigma),
                })
        visible = mask[y0:y1, x0:x1]
        masks.append(visible)
        records.append({
            "event_sigma": event, "split_sigma": split,
            "colored_pixels_in_tile": int(np.count_nonzero(visible)),
            "clusters_intersecting_tile": len(overlaps), "clusters": overlaps,
            "pixels_by_display_class": {name: int((visible == i).sum()) for i, name in enumerate(names)},
        })

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    def draw(path, comparison):
        count = 3 if comparison else 2
        fig, axes = plt.subplots(1, count, figsize=(5.1*count, 6.3),
                                 gridspec_kw={"wspace": .20})
        fig.subplots_adjust(left=.05, right=.99, top=.80, bottom=.25)
        fig.suptitle("B2 frame 9 · same 64 × 64 pixel tile as Figure 2", y=.97, fontsize=15)
        fig.text(.5, .92, "Reconstructed with the current extraction and grading code", ha="center", fontsize=11)
        im = axes[0].imshow(tile, origin="lower", cmap="gray", vmin=-3, vmax=14,
                            interpolation="nearest")
        axes[0].set_title("Corrected pixel signal", pad=10)
        bar = fig.colorbar(im, ax=axes[0], fraction=.046, pad=.025, ticks=[-3, 0, 2, 6, 9, 12, 14])
        bar.set_label(r"Signal / $\sigma_{\rm pix}$")
        shown = zip(axes[1:], (masks if comparison else masks[1:]),
                    (records if comparison else records[1:]))
        for ax, mask, record in shown:
            ax.imshow(mask, origin="lower", cmap=cmap, norm=norm, interpolation="nearest")
            ax.set_title(f"Split {record['split_sigma']}σ · event {record['event_sigma']}σ", pad=10)
        for ax in axes:
            ax.set(xlabel="Tile x [pixels]", ylabel="Tile y [pixels]", xlim=(-.5,63.5), ylim=(-.5,63.5))
            ax.set_xticks([0, 16, 32, 48, 63])
            ax.set_yticks([0, 16, 32, 48, 63])
        handles = [Patch(facecolor=color, label=name) for color, name in zip(colors[1:], names[1:])]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.075),
                   ncol=3 if count == 2 else 6, frameon=False, fontsize=10)
        fig.text(.5,.02, "4-neighbor clustering on the full image before cropping; no flux cut in this display. "
                 + "Orange marks the current size rejection, not the original cosmic classifier.",
                 ha="center", fontsize=8.5)
        fig.savefig(path, dpi=180, facecolor="white")
        plt.close(fig)

    draw(output / "figure2_split2_event12.png", False)
    draw(output / "figure2_threshold_comparison.png", True)
    report = {
        "raw_path": result["path"], "raw_sha256": sha(Path(result["path"])),
        "original_figure_sha256": original_hash, "original_figure_unchanged": sha(original) == original_hash,
        "sigma_adu": sigma, "tile_active_image_coordinates": [x0,x1,y0,y1],
        "source_hashes": {str(p.relative_to(root)): sha(p) for p in (root/"src/pipeline.py", root/"src/extract.py")},
        "note": __doc__, "configurations": records,
        "pixels_whose_display_class_changes": int(np.count_nonzero(masks[0] != masks[1])),
        "new_foreground_pixels": int(np.count_nonzero((masks[0] == 0) & (masks[1] > 0))),
        "lost_foreground_pixels": int(np.count_nonzero((masks[0] > 0) & (masks[1] == 0))),
    }
    (output / "figure2_preview_audit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "configurations"},indent=2))
    print([(r["split_sigma"],r["event_sigma"],r["colored_pixels_in_tile"],r["clusters_intersecting_tile"]) for r in records])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
