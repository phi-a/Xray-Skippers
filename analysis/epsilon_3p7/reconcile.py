"""Reproduce the paper's 3.7 eV correction from frozen ADU results.

Run with the Xray2 Python environment. --capture reads the original Drive CSVs
and two cached event catalogues once; subsequent runs need no Drive access.
No raw extraction, event selection, full-spectrum refit, or source overwrite.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
BASE = HERE / "baseline"
OUT = HERE / "corrected"
OLD, NEW, KA = 3.65, 3.7, 5895.0
NAMES = ["lotem01_r1300A2", "I002_r1300A2", "I002_r1300A4",
         "lotem01_r100A2", "I002_r100A2", "I002_r100A4"]
LABELS = ["C2", "B2", "B4", "C2", "B2", "B4"]
EXPECTED_SEGMENTS = [[178.36, 177.80, 178.15, 178.69, 179.31, 179.49],
                     [171.80, 167.50, 163.81, 158.25, 154.68, 149.04]]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(root, analysis):
    if BASE.exists():
        raise FileExistsError("Baseline already exists; refusing to replace it")
    BASE.mkdir(parents=True)
    sources = []
    for name in NAMES:
        src = root / name.split("_")[0] / "processed" / (name + ".csv")
        shutil.copy2(src, BASE / src.name)
        sources.append({"path": str(src), "sha256": sha(src), "snapshot": src.name})
    for name in NAMES[1:3]:
        src = root / "I002" / "processed" / (name + "_dataset.npz")
        with np.load(src, allow_pickle=False) as data:
            c = data["candidates"]
            # Numeric fields only; retain all candidates to preserve original cuts.
            np.savez_compressed(BASE / (name + "_segment_inputs.npz"),
                                x=c["x"], y=c["y"], flux=c["flux"])
        sources.append({"path": str(src), "sha256": sha(src),
                        "snapshot": name + "_segment_inputs.npz",
                        "retained_fields": ["x", "y", "flux"]})
    src = analysis / "lib" / "fe55fit.py"
    shutil.copy2(src, BASE / "fe55fit.py")
    sources.append({"path": str(src), "sha256": sha(src), "snapshot": "fe55fit.py"})
    manifest = {"captured_date": "2026-10-08", "paper_baseline_commit": "b1e5938",
                "sources": sources,
                "snapshot_sha256": {p.name: sha(p) for p in BASE.iterdir()}}
    (HERE / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")


def load_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    stop = next(i for i, r in enumerate(rows) if not r)
    hist = np.array(rows[1:stop], dtype=float)
    meta = {}
    for r in rows[stop:]:
        if len(r) == 2:
            try:
                meta[r[0]] = float(r[1])
            except ValueError:
                pass
    return rows, hist, meta


def convert(rows, m):
    ratio, inv = NEW / OLD, OLD / NEW
    scaled = dict(m)
    for key in ["gain_ADU_per_e", "gain_err_ADU_per_e"]:
        scaled[key] *= ratio
    for key in ["resolution_e", "resolution_err_e", "sigma2_e", "sigma2_e_err",
                "sigma_readout_e", "sigma_readout_single_e", "sigma_cti_e",
                "cti_charge_loss_e"]:
        if key in scaled:
            scaled[key] *= inv
    scaled["sigma_fano_e"] *= np.sqrt(inv)
    cti = scaled.get("sigma_cti_e", float("nan"))
    model2 = scaled["sigma_fano_e"]**2 + scaled["sigma_readout_e"]**2
    if np.isfinite(cti):
        model2 += cti**2
    scaled["sigma_residual_e"] = np.sqrt(max(scaled["resolution_e"]**2 - model2, 0))
    result = []
    grade_columns = None
    for row in rows:
        r = list(row)
        if len(r) == 2 and r[0] in scaled:
            r[1] = repr(float(scaled[r[0]]))
        if r and r[0] == "grade":
            grade_columns = r
        elif not r or r[0].startswith("#"):
            grade_columns = None
        elif grade_columns is not None and len(r) == len(grade_columns):
            g = dict(zip(grade_columns, map(float, r)))
            g["gain"] *= ratio
            for k in ["sig_meas", "sig_read_npx", "sig_read", "sig_read1"]:
                g[k] *= inv
            g["sig_fano"] *= np.sqrt(inv)
            g["sig_exp"] = np.sqrt(g["sig_fano"]**2 + g["sig_read_npx"]**2)
            r = [str(g[k]) if k not in ("grade", "n") else r[i]
                 for i, k in enumerate(grade_columns)]
        result.append(r)
        if r == ["# Calibration Results"]:
            result.extend([["epsilon_eV", str(NEW)], ["ka_energy_eV", str(KA)],
                           ["reference_charge_e", str(KA / NEW)],
                           ["previous_epsilon_eV", str(OLD)],
                           ["calibration_revision", "epsilon_3p7_20261008"],
                           ["fit_statistic", "sum((counts-fit)^2/counts), counts>0; ndf=nonzero_bins-6"]])
    return result, scaled


def spectra(datasets):
    colors = ["#7153A1", "#DD7E0E", "#B55475"]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), dpi=300)
    for ax, (name, label, h, m), color, tag in zip(axes, datasets[:3], colors, "abc"):
        x = h[:, 0] / m["gain_ADU_per_e"] * NEW / 1000
        n, fit = h[:, 1], h[:, 2]
        idx = np.arange(len(x)) % 4 == 0
        ax.plot(x, fit, color="0.05", lw=.8)
        ax.errorbar(x[idx], n[idx], yerr=np.sqrt(n[idx]),
                    xerr=np.abs(np.gradient(x))[idx]/2, fmt="none",
                    ecolor=color, elinewidth=.7, capsize=0, alpha=.95)
        for e in [5.895, 6.490]:
            ax.axvline(e, color=".7", ls=":", lw=.6)
        stats = (f'Gain {m["gain_ADU_per_e"]:.2f} ADU/e⁻\n'
                 + r'$\sigma_{\mathrm{E}}$' + f' {m["resolution_e"]:.1f} e⁻\n'
                 + r'$\bar{\sigma}_{\mathrm{read}}$' + f' {m["sigma_readout_e"]:.2f} e⁻\n'
                 + f'χ²/ndf {m["chisq"]/m["ndf"]:.2f}')
        ax.text(.03, .97, stats, transform=ax.transAxes, fontsize=7, ha="left", va="top")
        ax.text(-.02, 1.03, f"{tag}) {label}", transform=ax.transAxes, fontsize=9)
        # Leave room above B4's large Poisson bars for the calibration annotation.
        ax.set(xlim=(5.4, 6.8), ylim=(0, n.max()*(1.5 if label == "B4" else 1.2)), xlabel="Energy (keV)")
        ax.tick_params(labelsize=9, width=.6)
    axes[0].set_ylabel("Counts", fontsize=11)
    fig.tight_layout()
    fig.savefig(PAPER / "figures" / "XRAY-histogram1.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def segments():
    spec = importlib.util.spec_from_file_location("frozen_fe55fit", BASE / "fe55fit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=300)
    records = []
    for ax, name, label, expected, tag in zip(axes, NAMES[1:3], LABELS[1:3], EXPECTED_SEGMENTS, "ab"):
        with np.load(BASE / (name + "_segment_inputs.npz"), allow_pickle=False) as data:
            x, y, flux = data["x"], data["y"], data["flux"]
        for j, lo in enumerate(range(0, 600, 100)):
            selected = (flux >= 1e5) & (flux <= 5e5) & (x >= 8) & (x <= 537) & (y >= lo) & (y <= lo+100)
            fit = mod.fit_fe55(flux[selected], bins=500, roi=[200000, 330000],
                               peak_height=.1, prominence=180)
            mu = fit["opt"][0]
            old_gain, gain = mu * OLD / KA, mu * NEW / KA
            assert abs(old_gain - expected[j]) < .0051, (name, lo, old_gain)
            ax.plot(fit["ctr"], fit["cnt"], lw=.75,
                    label=f"Rows {lo}–{lo+100}: {gain:.2f} ADU/e⁻")
            records.append(dict(dataset=name, sample=label, row_start=lo, row_end=lo+100,
                                n_events=int(selected.sum()), ka_mean_ADU=mu,
                                gain_old=old_gain, gain_new=gain,
                                gain_err_new=np.sqrt(fit["cov"][0, 0])*NEW/KA,
                                chisq=fit["chi2"], ndf=int(fit["ndf"]),
                                upper_boundary_events=int((selected & (y == lo+100)).sum())))
        ax.set(xlabel="Flux [ADU]", ylabel="Counts")
        ax.set_title(f"{tag}) {label}", loc="left")
        ax.grid(alpha=.3)
        ax.legend(fontsize=8, loc="upper right")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(5, 5))
    fig.tight_layout()
    fig.savefig(PAPER / "figures" / "XRAY-GAIN-segmentation1.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    with (OUT / "segment_gains.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--data-root", type=Path, default=Path("G:/My Drive/DarkNESS/data"))
    parser.add_argument("--analysis-root", type=Path, default=Path("C:/Users/phial/Documents/Python/analysis/Xray2"))
    args = parser.parse_args()
    if args.capture:
        capture(args.data_root, args.analysis_root)
    manifest = json.loads((HERE / "provenance.json").read_text())
    for name, digest in manifest["snapshot_sha256"].items():
        assert sha(BASE / name) == digest, f"Baseline changed: {name}"
    OUT.mkdir(exist_ok=True)
    datasets, audit, summary = [], [], []
    for name, label in zip(NAMES, LABELS):
        rows, hist, meta = load_csv(BASE / (name + ".csv"))
        n, f = hist[:, 1], hist[:, 2]
        keep = n > 0
        chisq = float(np.sum((n[keep]-f[keep])**2/n[keep]))
        ndf = int(keep.sum() - 6)
        assert np.isclose(chisq, meta["chisq"], rtol=1e-12)
        assert ndf == meta["ndf"]
        assert np.isclose(meta["ka_mean_ADU"] / meta["gain_ADU_per_e"], KA/OLD, rtol=1e-12)
        corrected, m = convert(rows, meta)
        dest = OUT / (name + ".csv")
        with dest.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerows(corrected)
        _, new_hist, reread = load_csv(dest)
        assert np.array_equal(hist, new_hist)
        old_energy = hist[:, 0] / meta["gain_ADU_per_e"] * OLD
        new_energy = hist[:, 0] / m["gain_ADU_per_e"] * NEW
        assert np.allclose(old_energy, new_energy, atol=2e-12, rtol=0)
        assert np.isclose(2.355*m["resolution_e"]*NEW, meta["fwhm_eV"], rtol=1e-12)
        assert np.isclose(2.355*m["resolution_err_e"]*NEW, meta["fwhm_err_eV"], rtol=1e-12)
        summary.append(dict(dataset=name, sample=label, gain_old=meta["gain_ADU_per_e"],
                            gain_new=m["gain_ADU_per_e"], gain_err_new=m["gain_err_ADU_per_e"],
                            sigma_e_new=m["resolution_e"], read_noise_e_new=m["sigma_readout_e"],
                            fwhm_eV=m["fwhm_eV"], deltaE_eV=m["deltaE_meas_eV"],
                            chisq=chisq, ndf=ndf))
        audit.append(dict(dataset=name, histogram_unchanged=True, calibrated_energy_unchanged=True,
                          fwhm_and_uncertainty_unchanged=True, chisq_recomputed=chisq, ndf=ndf,
                          corrected_sha256=sha(dest)))
        datasets.append((name, label, hist, m))
    spectra(datasets)
    seg = segments()
    with (OUT / "calibration_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    result = dict(epsilon_old=OLD, epsilon_new=NEW, reference_charge_old=KA/OLD,
                  reference_charge_new=KA/NEW, gain_multiplier=NEW/OLD,
                  checks=audit, segments_reproduce_original_legends=True,
                  segment_selection="1e5 <= flux <= 5e5; 8 <= x <= 537; lo <= y <= hi; all cached grades; original inclusive row cuts retained",
                  python=sys.version, numpy=np.__version__, matplotlib=matplotlib.__version__)
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("B2 segment range:", min(r["gain_new"] for r in seg[:6]), max(r["gain_new"] for r in seg[:6]))
    print("B4 segment endpoints:", seg[6]["gain_new"], seg[-1]["gain_new"])
    print("All frozen-input calibration, fit-statistic, and segment checks passed.")


if __name__ == "__main__":
    main()
