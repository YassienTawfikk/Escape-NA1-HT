"""Step 10 - Check: does removing small predicted spots raise Dice? (office PC; no training, nothing is changed)

Each prediction is split into its predicted spots (26-connected). For a size limit T, every predicted spot smaller
than T mL is removed and Dice is computed again from the voxel counts. T is never chosen on the patients it is
scored on: for each round, T is the limit with the best mean Dice on the other four rounds (leave one round out),
chosen separately for CT and MRI, since the scan type is known when the model is used. The same procedure is
applied to the Mixed model and to the CT-only and MRI-only models, and the paired Mixed-minus-specialist gap is
recomputed with a 90% percentile bootstrap interval (10,000 patient resamples, seed 620). This is an exploratory
check of a post-processing step, not a new run of the main study's test.

Reads (office PC):
  05 - Results/Predictions/<run>/round_<k>/<case>.nii.gz   the prediction masks, copied from ARC
  05 - Results/Per-Patient Metrics.csv     voxel counts per prediction (to check the copies)
  04 - nnU-Net Inputs/nnUNet_raw/Dataset801_HTMixed/labelsTr/<case>.nii.gz   the radiologist's masks
  04 - nnU-Net Inputs/Export Log.csv       true voxel volume per case
Writes 05 - Results/Improvement Checks/:
  Predicted Spots.csv               one row per predicted spot (holds Case IDs: never put it in git)
  Small Spot Removal Report.md      summary only

Usage:
    python 10-small-spot-removal.py [--max-seconds 150]
The spot pass resumes where it stopped: run it again until it reports that every prediction is done.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import os
import time
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))   # common.py
import common as C

MAIN_RUNS = ("Mixed", "CT", "MRI")
LIMITS_ML = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
OUT_DIR = C.RESULTS_DIR / "Improvement Checks"
PRED_DIR = C.RESULTS_DIR / "Predictions"
LABELS_DIR = C.NNUNET_DIR / "nnUNet_raw" / "Dataset801_HTMixed" / "labelsTr"
EXPORT_LOG = C.NNUNET_DIR / "Export Log.csv"
SPOTS_CSV = OUT_DIR / "Predicted Spots.csv"
RESAMPLES, SEED, CONF = 10000, 620, 0.90


def spot_pass(rows, max_seconds):
    import numpy as np
    import SimpleITK as sitk
    vox = {r["Case ID"]: float(r["True Voxel Volume (mm3)"]) for r in C.read_csv(EXPORT_LOG)}
    done = {(r["Run"], r["Case ID"]) for r in C.read_csv(SPOTS_CSV)} if SPOTS_CSV.exists() else set()
    todo = [r for r in rows if (r["Run"], r["Case ID"]) not in done]
    new, t0, n_done = [], time.time(), 0
    for r in todo:
        if time.time() - t0 > max_seconds:
            break
        path = PRED_DIR / r["Run"] / f"round_{r['Round']}" / f"{r['Case ID']}.nii.gz"
        gt = sitk.GetArrayFromImage(sitk.ReadImage(str(LABELS_DIR / f"{r['Case ID']}.nii.gz"))) > 0
        pr = sitk.GetArrayFromImage(sitk.ReadImage(str(path))) > 0
        if int(pr.sum()) != int(r["Predicted Voxels"]) or int((gt & pr).sum()) != int(r["Overlap Voxels"]):
            sys.exit(f"Prediction {r['Run']} {r['Case ID']} does not match the scored voxel counts: re-copy it")
        pl = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(pr.astype(np.uint8)), True))
        sizes = np.bincount(pl.ravel())
        over = np.bincount(pl[gt].ravel(), minlength=len(sizes))
        ml = vox[r["Case ID"]] / 1000.0
        if len(sizes) <= 1:
            new.append([r["Run"], r["Round"], r["Case ID"], 0, 0, 0.0, 0])   # no predicted spot at all
        for k in range(1, len(sizes)):
            new.append([r["Run"], r["Round"], r["Case ID"], k, int(sizes[k]), round(int(sizes[k]) * ml, 5), int(over[k])])
        n_done += 1
    path = C.guard_write(SPOTS_CSV)
    path.parent.mkdir(parents=True, exist_ok=True)
    first = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if first:
            w.writerow(["Run", "Round", "Case ID", "Spot", "Spot Voxels", "Spot Volume (mL)", "Overlap Voxels"])
        w.writerows(new)
    left = len(todo) - n_done
    return (f"{len(rows) - left} of {len(rows)} predictions done; run again to continue" if left
            else f"all {len(rows)} predictions done"), left == 0


def dice_after(p, limit):
    """Dice once every predicted spot below `limit` mL is removed."""
    kept = [s for s in p["spots"] if s[1] >= limit]
    P = sum(s[0] for s in kept)
    O = sum(s[2] for s in kept)
    return 1.0 if p["M"] + P == 0 else 2.0 * O / (p["M"] + P)


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def bootstrap(diffs):
    import numpy as np
    d = np.asarray(diffs)
    rng = np.random.default_rng(SEED)
    means = d[rng.integers(0, len(d), (RESAMPLES, len(d)))].mean(axis=1)
    a = (1 - CONF) / 2
    return float(d.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def table(header, body):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(v) for v in row) + " |" for row in body])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--max-seconds", type=float, default=150)
    args = ap.parse_args()
    rows = [r for r in C.read_csv(C.RESULTS_DIR / "Per-Patient Metrics.csv") if r["Run"] in MAIN_RUNS]
    note, ready = spot_pass(rows, args.max_seconds)
    print("Spot pass:", note)
    if not ready:
        return

    preds = {}
    for r in rows:
        preds[(r["Run"], r["Case ID"])] = {"run": r["Run"], "case": r["Case ID"], "round": int(r["Round"]),
                                           "mod": r["Modality"], "M": int(r["Mask Voxels"]), "dice": float(r["Dice"]),
                                           "P": int(r["Predicted Voxels"]), "O": int(r["Overlap Voxels"]), "spots": []}
    for s in C.read_csv(SPOTS_CSV):
        if int(s["Spot"]) > 0:
            preds[(s["Run"], s["Case ID"])]["spots"].append(
                (int(s["Spot Voxels"]), float(s["Spot Volume (mL)"]), int(s["Overlap Voxels"])))
    for p in preds.values():   # the spots must add up to the scored counts
        if sum(x[0] for x in p["spots"]) != p["P"] or sum(x[2] for x in p["spots"]) != p["O"]:
            sys.exit(f"Spots of {p['run']} {p['case']} do not add up to the scored voxel counts")
        if abs(dice_after(p, 0.0) - p["dice"]) > 1e-4:
            sys.exit(f"Recomputed Dice differs from the stored one for {p['run']} {p['case']}")

    groups = [("Mixed", "CT"), ("CT", "CT"), ("Mixed", "MRI"), ("MRI", "MRI")]
    after, chosen = {}, {}
    for run, mod in groups:
        ps = [p for p in preds.values() if p["run"] == run and p["mod"] == mod]
        for k in range(1, 6):
            others = [p for p in ps if p["round"] != k]
            best = max(LIMITS_ML, key=lambda t: (round(mean([dice_after(p, t) for p in others]), 6), -t))
            chosen[(run, mod, k)] = best
            for p in ps:
                if p["round"] == k:
                    after[(run, p["case"])] = dice_after(p, best)

    label = {("Mixed", "CT"): "Mixed on CT", ("CT", "CT"): "CT-only on CT", ("Mixed", "MRI"): "Mixed on MRI",
             ("MRI", "MRI"): "MRI-only on MRI"}
    body = []
    for run, mod in groups:
        ps = [p for p in preds.values() if p["run"] == run and p["mod"] == mod]
        before = mean([p["dice"] for p in ps])
        aft = mean([after[(run, p["case"])] for p in ps])
        limits = ", ".join(f"{chosen[(run, mod, k)]:g}" for k in range(1, 6))
        body.append([label[(run, mod)], len(ps), f"{before:.3f}", f"{aft:.3f}", f"{aft - before:+.3f}", limits])
    lines = ["# Small Spot Removal Check", "",
             f"Generated {datetime.now():%Y-%m-%d %H:%M} by `studies/error-analysis/scripts/10-small-spot-removal.py`. Predicted spots smaller "
             "than a size limit are removed; the limit for each round is chosen on the other four rounds, separately "
             "for CT and MRI. Exploratory: a post-processing check, not the main study's test.", "",
             "## Mean Dice before and after", "",
             table(["Model and patients", "Patients", "Dice now", "Dice after removal", "Change",
                    "Limit chosen per round (mL)"], body), ""]
    body = []
    for mod, spec in (("CT", "CT"), ("MRI", "MRI")):
        cases = [p["case"] for p in preds.values() if p["run"] == "Mixed" and p["mod"] == mod]
        now = [preds[("Mixed", c)]["dice"] - preds[(spec, c)]["dice"] for c in cases]
        new = [after[("Mixed", c)] - after[(spec, c)] for c in cases]
        m0, lo0, hi0 = bootstrap(now)
        m1, lo1, hi1 = bootstrap(new)
        body.append([mod, len(cases), f"{m0:+.3f} ({lo0:+.3f} to {hi0:+.3f})", f"{m1:+.3f} ({lo1:+.3f} to {hi1:+.3f})"])
    lines += ["## Gap between the Mixed model and the specialist (Mixed minus specialist, 90% interval)", "",
              table(["Scan", "Patients", "Now", "Both after removal"], body), ""]
    body = []
    for run, mod in groups:
        ps = [p for p in preds.values() if p["run"] == run and p["mod"] == mod]
        body.append([label[(run, mod)]] + [f"{mean([dice_after(p, t) for p in ps]):.3f}" for t in LIMITS_ML])
    lines += ["## Mean Dice for each limit, all rounds together (for reference only: chosen on the same patients)", "",
              table(["Model and patients"] + [f"{t:g} mL" for t in LIMITS_ML], body), ""]
    out = C.guard_write(OUT_DIR / "Small Spot Removal Report.md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
