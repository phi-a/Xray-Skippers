"""Compare the unchanged morphology PNG with its raw B2 frame (read only).

Run with Xray2 Python and --analysis-root PATH. This checks the displayed split
mask; this bright tile cannot identify a unique seed threshold or cosmic model.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.analysis_root.resolve()))
    from lib.ArchiveLib import DATA_ROOT, DatasetConfig
    from src.pipeline import Pipeline

    paper = Path(__file__).resolve().parents[2]
    figure = paper / "figures/XRAY-morpholoy1.png"
    before = digest(figure)
    rgb = np.asarray(Image.open(figure).convert("RGB"))
    assert rgb.shape == (673, 1424, 3), "Reinspect pixel bounds if the PNG changes."
    # Pixel centers of the two 64x64 panels, identified in the original PNG.
    rows = np.round(35 + (np.arange(64) + .5) * 573 / 64).astype(int)
    gray_cols = np.round(69 + (np.arange(64) + .5) * 573 / 64).astype(int)
    mask_cols = np.round(841 + (np.arange(64) + .5) * 573 / 64).astype(int)
    displayed_gray = rgb[rows[:, None], gray_cols[None, :], 0][::-1].astype(float)
    displayed_mask = rgb[rows[:, None], mask_cols[None, :], :][::-1]
    foreground = displayed_mask.max(2) - displayed_mask.min(2) > 0
    gray_visible = np.ones((64, 64), bool)
    gray_visible[:6, 46:] = False  # printed noise annotation
    xray_visible = np.ones((64, 64), bool)
    xray_visible[41:, 44:] = False  # legend
    xray_visible[:, :10] = False  # separate orange cosmic examples and their edges

    cfg = DatasetConfig(
        "B2_morphology_figure_audit", data_root=DATA_ROOT, dataset_name="I002",
        aa=((8, 537), (0, 639)), os=((538, 700), (0, 650)),
        file_prefix="dark_20m_1300_rows_", amp=2, nsamp=10,
        threshold=12., split_threshold=2., skip_first=True,
    )
    result = Pipeline(cfg).extract_file(9)
    signal = result["images"]["aa"] / result["sigma"]
    tile = signal[:64, 86:150]
    expected_gray = np.clip((tile + 3) / 14, 0, 1) * 255
    gray_rmse = float(np.sqrt(np.mean((expected_gray[gray_visible] -
                                      displayed_gray[gray_visible]) ** 2)))
    comparisons = []
    for event, split in ((12, 2), (9, 3), (12, 3), (9, 2)):
        labels, count = ndimage.label(signal > split, ndimage.generate_binary_structure(2, 1))
        peaks = ndimage.maximum(signal, labels, np.arange(count + 1))
        peaks[0] = -np.inf
        expected = (peaks[labels] > event)[:64, 86:150]
        comparisons.append({
            "event_sigma": event, "split_sigma": split,
            "visible_xray_foreground_pixels": int((foreground & xray_visible).sum()),
            "reproduced_foreground_pixels": int((expected & xray_visible).sum()),
            "disagreeing_pixels": int(((expected != foreground) & xray_visible).sum()),
        })
    report = {
        "figure": str(figure), "figure_sha256": before,
        "figure_unchanged": before == digest(figure),
        "raw_path": result["path"], "raw_sha256": digest(Path(result["path"])),
        "frame": 9, "amplifier": 2, "sigma_adu": result["sigma"],
        "active_image_tile": {"x_start": 86, "x_stop": 150, "y_start": 0, "y_stop": 64},
        "gray_rmse_8bit": gray_rmse,
        "comparisons": comparisons,
        "interpretation": (
            "The pixel image and printed noise value identify B2 frame 9. "
            "Outside the legend and separate cosmic examples, the displayed foreground "
            "matches a 3-sigma split mask and differs from 2 sigma. Both 9- and 12-sigma "
            "seeds give the same visible mask, so the image does not uniquely establish "
            "the seed threshold. The original caption documents 9/3 for this illustration; "
            "retain it explicitly as an illustration distinct from the 12/2 spectral catalogs. "
            "This check does not establish the original figure's cosmic classifier or plotting source."
        ),
    }
    Path(__file__).with_name("morphology_figure_verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    assert gray_rmse < 1
    assert comparisons[1]["disagreeing_pixels"] == 0
    assert comparisons[0]["disagreeing_pixels"] > 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
