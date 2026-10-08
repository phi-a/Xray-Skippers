"""Check manuscript numbers against frozen exports without changing analysis data."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "analysis/epsilon_3p7/corrected"
TEXT = (ROOT / "main-v10.tex").read_text(encoding="utf-8")


def csv_data(path):
    rows = list(csv.reader(path.open(encoding="utf-8", newline="")))
    stop = next(i for i, row in enumerate(rows) if not row)
    hist = [[float(x) for x in row] for row in rows[1:stop]]
    meta = {row[0]: row[1] for row in rows[stop:] if len(row) == 2}
    return hist, meta


def table(label):
    start = TEXT.index("\\label{" + label + "}")
    return TEXT[start:TEXT.index("\\end{table}", start)]


spectral_rows = [line for line in table("tab:result").splitlines()
                 if re.match(r"\\phx\{[CB][24]\}\s+&", line)]
summary = list(csv.DictReader((DATA / "calibration_summary.csv").open()))
spectra = []
for row, published in zip(summary, spectral_rows, strict=True):
    hist, meta = csv_data(DATA / (row["dataset"] + ".csv"))
    value = lambda key: float(meta[key])
    chi = sum((n - f) ** 2 / n for _, n, f in hist if n > 0)
    ndf = sum(n > 0 for _, n, _ in hist) - 6
    assert math.isclose(chi, value("chisq"), rel_tol=1e-12)
    assert ndf == value("ndf")
    assert math.isclose(value("ka_mean_ADU") / value("gain_ADU_per_e"),
                        5895 / 3.7, rel_tol=1e-12)
    assert math.isclose(2.355 * 3.7 * value("resolution_e"),
                        value("fwhm_eV"), rel_tol=1e-12)
    assert math.isclose(2.355 * 3.7 * value("resolution_err_e"),
                        value("fwhm_err_eV"), rel_tol=1e-12)
    expected = [f'{value("gain_ADU_per_e"):.2f} \\pm {value("gain_err_ADU_per_e"):.2f}',
                f'{value("fwhm_eV"):.0f} \\pm {value("fwhm_err_eV"):.0f}',
                f'{value("deltaE_meas_eV"):.1f}',
                f'{chi:.1f}/{ndf} ({chi / ndf:.2f})']
    assert all(item in published for item in expected), (row["dataset"], expected)
    spectra.append(dict(dataset=row["dataset"], sample=row["sample"],
                        published_values=expected, chi_square=chi, ndf=ndf,
                        separation_residual_FWHM=abs(value("deltaE_meas_eV")-595)/value("fwhm_eV"),
                        effective_noise_e=value("sigma_readout_e"),
                        inferred_single_sample_noise_e=value("sigma_readout_single_e")))

morphology = []
for dataset, label in [("lotem01_r100A2", "C2"), ("I002_r100A2", "B2"), ("I002_r100A4", "B4")]:
    _, meta = csv_data(DATA / (dataset + ".csv"))
    n = int(float(meta["morph_n_files"]))
    counts = [int(float(meta[k])) for k in
              ["morph_single", "morph_2split", "morph_Lsplit", "morph_Csplit", "morph_extended"]]
    means = [c / n for c in counts]
    published = next(line for line in table("tab:morphology").splitlines()
                     if line.startswith("\\phx{" + label + "}"))
    numbers = [int(re.search(r"\d+", field).group()) for field in published.split("&")[1:]]
    assert numbers == [round(v) for v in means]
    morphology.append(dict(sample=label, images=n, total_counts=counts,
                           mean_counts=means, compact_mean=sum(means[:3])))
compact = {r["sample"]: r["compact_mean"] for r in morphology}
gre = {k: v / compact["C2"] for k, v in compact.items()}
assert f'{gre["B4"]:.2f}' == "0.27" and f'{gre["B2"]:.2f}' == "0.70"
assert "0.27" in TEXT and "GRE is 0.26" not in TEXT

segments = list(csv.DictReader((DATA / "segment_gains.csv").open()))
gains = {k: [float(r["gain_new"]) for r in segments if r["sample"] == k] for k in ["B2", "B4"]}
spread = (max(gains["B2"])-min(gains["B2"])) / min(gains["B2"]) * 100
assert spread < 1 and all(a > b for a, b in zip(gains["B4"], gains["B4"][1:]))
assert all(f"{v:.2f}" in TEXT for v in [min(gains["B2"]), max(gains["B2"]), gains["B4"][0], gains["B4"][-1]])

f0, fl, dose_lab = 169, 352, 1.6e8
kl = (fl-f0)/dose_lab
kq = math.sqrt(fl**2-f0**2)/dose_lab
orbit = []
for label, years, dose, lin, quad in [("ISS",1,6.94e6,176.9,169.5), ("ISS",3,2.08e7,192.8,173.7),
                                      ("SSO",1,1.53e7,186.6,171.6), ("SSO",3,4.60e7,221.6,190.9)]:
    predicted = (f0+kl*dose, math.hypot(f0,kq*dose))
    # The table was calculated before rounding AP9 doses to three significant digits.
    assert abs(predicted[0]-lin) < 0.11 and abs(predicted[1]-quad) < 0.11
    orbit.append(dict(orbit=label, years=years, displayed_dose=dose,
                      from_displayed_dose=predicted, published_FWHM=(lin,quad)))

figures = re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", TEXT)
result = dict(spectra=spectra, morphology=morphology, GRE=gre,
              B4_over_B2=compact["B4"]/compact["B2"], segment_gain_range=gains,
              B2_segment_gain_spread_percent=spread, k_linear=kl, k_quadrature=kq,
              orbit=orbit, equivalent_years=dict(ISS=dose_lab/6.94e6, SSO=dose_lab/1.53e7),
              lab_over_three_year_dose=dict(ISS=dose_lab/2.08e7, SSO=dose_lab/4.60e7),
              figure_hashes={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in figures},
              limitations=["CTI legend values checked visually, not independently refitted.",
                           "Segment-cache historical preprocessing remains unresolved.",
                           "AP9 outputs compared with saved calculation; orbit simulations not rerun."])
(Path(__file__).parent / "audit.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
print("PASS: six spectral rows, 15 morphology entries, unrounded GRE, 12 segment gains, and four orbit bounds.")
print("GRE B4/C2 =", gre["B4"], "; B4/B2 =", compact["B4"]/compact["B2"])
