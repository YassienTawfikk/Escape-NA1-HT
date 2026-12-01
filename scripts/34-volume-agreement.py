"""Step 34: bleed volume agreement (Bland-Altman on a log scale) for nnU-Net and ResEnc L, Mixed model, 250 epochs,
all 5 rounds (344 patients). Same method as step 8 (log_bland_altman): per patient, ratio = predicted / reference
volume; patients with no predicted bleed are excluded and counted; geometric mean ratio = exp(mean log ratio);
95% limits of agreement = exp(mean +/- 1.96 x SD), SD with ddof=1; CT and MRI separately.
First reproduces the nnU-Net result in the Results Report (CT 0.86, 0.15-4.94, 202 plotted, 1 excluded;
MRI 0.96, 0.32-2.85, 140 plotted, 1 excluded) and stops if it does not match.
Reads only. Prints summary numbers only (no Case IDs)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]                     # .../ESCAPE-NA1
RES = ROOT / "ESCAPE-NA1 HT PROJECT" / "05 - Results"
FILES = {"nnU-Net": (RES / "Per-Patient Metrics.csv", "Mixed"),
         "ResEnc L": (RES / "Improvement Checks" / "ResEnc L Five Rounds" / "Per-Patient Metrics.csv", "Mixed-ResEncL")}
EXPECTED = {("CT"): (202, 1, 0.86, 0.15, 4.94), ("MRI"): (140, 1, 0.96, 0.32, 2.85)}


def agreement(df):
    out = {}
    for scan in ("CT", "MRI"):
        d = df[df["Modality"] == scan]
        pred, ref = d["Predicted Volume (mL)"].astype(float), d["Mask Volume (mL)"].astype(float)
        keep = (pred > 0) & (ref > 0)
        r = np.log(pred[keep] / ref[keep])
        mu, sd = float(r.mean()), float(r.std(ddof=1))
        out[scan] = (int(keep.sum()), int((pred == 0).sum()), np.exp(mu), np.exp(mu - 1.96 * sd), np.exp(mu + 1.96 * sd))
    return out


def load(model):
    path, run = FILES[model]
    df = pd.read_csv(path)
    df = df[df["Run"] == run]
    assert len(df) == 344, f"{model}: {len(df)} rows, expected 344"
    return df


results = {"nnU-Net": agreement(load("nnU-Net"))}
bad = [s for s, e in EXPECTED.items()
       if results["nnU-Net"][s][:2] != e[:2] or any(round(v, 2) != x for v, x in zip(results["nnU-Net"][s][2:], e[2:]))]
if bad:
    print("Method check FAILED for nnU-Net", bad, {s: results["nnU-Net"][s] for s in bad})
    sys.exit(1)
print("Method check passed: nnU-Net reproduces the Results Report (CT and MRI).")
results["ResEnc L"] = agreement(load("ResEnc L"))

print("\n| Model | Modality | Patients plotted | Excluded (no predicted bleed) | Geometric mean ratio | 95% limits of agreement |")
print("|---|---|---|---|---|---|")
for model, res in results.items():
    for scan, (n, ex, g, lo, hi) in res.items():
        print(f"| {model} | {scan} | {n} | {ex} | {g:.2f} | {lo:.2f}–{hi:.2f} |")
print("\nFiles:")
for model, (path, run) in FILES.items():
    print(f"- {model}: {path.relative_to(ROOT)} (Run = {run})")
