"""Step 19 - Spot-level comparison of a model variant with the study's model on the same test patients (on the
cluster, CPU; exploratory).

Run after step 7 has scored the variant (studies/spot-first-sampling/slurm/12-evaluate-spotfirst.sbatch runs both). For every test patient of
the round, both models' predictions are compared with the radiologist's mask using step 9's definitions
(src/evaluate/09-error-analysis.py):
  spot           a 26-connected component (SimpleITK ConnectedComponent, fully connected), sized in mL with the
                 scan's true voxel volume (Export Log.csv) and grouped by step 9's spot sizes
  found          the prediction overlaps the spot; invented spot: a predicted spot that overlaps no bleed
  lost Dice      1 - Dice = (missed + extra) / (mask + predicted), split four ways that add up exactly: spots missed
                 whole, missed part of found bleeds, invented spots, extra around found bleeds; averaged over patients
Each patient's voxel counts must equal step 7's (both models), so both are scored on the same masks and files.
Reported (summary numbers only, no Case IDs), study model against variant, with the paired difference and its 90%
bootstrap interval (step 8's bootstrap: 10,000 resamples of patients) where a number is per patient:
  1. the lost-Dice split, all patients and by scan type
  2. spots found by size, and spots found by one model only
  3. invented spots: per scan, scans with one, the Dice they cost, by scan type

Usage (after 'source code/config/arc.env' and activating the venv; studies/spot-first-sampling/slurm/12-evaluate-spotfirst.sbatch does both):
    python 19-compare-spot-errors.py --run Mixed-SpotFirst [--against Mixed] [--round 1] [--report <file>]
Reads   $ENSF_INPUTS/nnUNet_raw/<dataset>/labelsTr/, Export Log.csv, splits/<dataset>/test_cases.json
        $ENSF_STUDY_PREDICTIONS/<against>/round_<k>/ and $ENSF_STUDY_RESULTS/Per-Patient Metrics.csv  (only read)
        $ENSF_PREDICTIONS/<run>/round_<k>/ and $ENSF_RESULTS/Per-Patient Metrics.csv
Writes  $ENSF_RESULTS/Spot Error Comparison.md (or --report)
"""
import sys
sys.dont_write_bytecode = True
import argparse
import importlib.util
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # common.py
import common as C

REPORT = "Spot Error Comparison.md"
PARTS = [("lost", "Lost Dice (1 - Dice)"), ("whole", "Spots missed whole"),
         ("edge_missed", "Missed part of found bleeds"), ("invented", "Invented spots"),
         ("edge_extra", "Extra around found bleeds")]


def sibling(filename):
    spec = importlib.util.spec_from_file_location("step" + filename[:2], C.step_path(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STEP8 = sibling("08-statistics.py")                  # the bootstrap and interval
SPOT_BINS = sibling("09-error-analysis.py").SPOT_BINS  # step 9's spot sizes


def env_folder(var):
    value = os.environ.get(var)
    if not value:
        sys.exit(f"{var} is not set. Use studies/spot-first-sampling/slurm/12-evaluate-spotfirst.sbatch, which sets it.")
    return Path(value).expanduser().resolve()


def model_errors(gt, gl, n_gt, pr):
    """Step 9's numbers for one prediction: voxel counts, the four parts, which mask spots are found, invented spots."""
    import SimpleITK as sitk
    m, p, o = int(gt.sum()), int(pr.sum()), int((gt & pr).sum())
    pl = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(pr.astype(np.uint8)), True))
    g_sizes = np.bincount(gl.ravel(), minlength=n_gt + 1)
    found = np.zeros(n_gt + 1, bool)
    found[np.unique(gl[pr])] = True
    found[0] = False
    p_sizes = np.bincount(pl.ravel())
    touch = np.zeros(len(p_sizes), bool)
    touch[np.unique(pl[gt])] = True
    invented = [k for k in range(1, len(p_sizes)) if not touch[k]]
    invented_vox = int(sum(int(p_sizes[k]) for k in invented))
    missed_whole = int(sum(int(g_sizes[k]) for k in range(1, n_gt + 1) if not found[k]))
    d = m + p
    return {"M": m, "P": p, "O": o, "dice": 1.0 if d == 0 else 2.0 * o / d,
            "whole": missed_whole / d, "edge_missed": (m - o - missed_whole) / d,
            "invented": invented_vox / d, "edge_extra": (p - o - invented_vox) / d,
            "lost": 1.0 - (1.0 if d == 0 else 2.0 * o / d),
            "n_invented": len(invented), "found": found[1:].tolist()}


def one_case(job):
    import SimpleITK as sitk
    case, mask_file, pred_a, pred_b, voxel_ml = job
    read = lambda f: sitk.GetArrayFromImage(sitk.ReadImage(str(f))) > 0
    gt, a, b = read(mask_file), read(pred_a), read(pred_b)
    if not (gt.shape == a.shape == b.shape):
        return {"case": case, "error": "a prediction is not on its mask's grid"}
    gl = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(gt.astype(np.uint8)), True))
    n_gt = int(gl.max())
    sizes = np.bincount(gl.ravel(), minlength=n_gt + 1)[1:]
    return {"case": case, "spot_ml": (sizes * voxel_ml).tolist(),
            "a": model_errors(gt, gl, n_gt, a), "b": model_errors(gt, gl, n_gt, b)}


def interval(diff, label, st):
    lo, hi = STEP8.percentile_interval(STEP8.bootstrap_means(np.asarray(diff, float), st["resamples"], st["seed"], label),
                                       st["confidence"])
    return f"{np.mean(diff):+.3f} ({lo:+.3f} to {hi:+.3f})"


def main():
    ap = argparse.ArgumentParser(description="Step 19: spot-level comparison of a variant with the study's model")
    ap.add_argument("--run", required=True, help="the variant's run, e.g. Mixed-SpotFirst")
    ap.add_argument("--against", default=None, help="the study's run (default: the variant's model)")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--report", default=None)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or 4))
    args = ap.parse_args()

    cfg = C.load_config()
    a_ = cfg["analysis"]
    st = {"resamples": int(a_["bootstrap_resamples"]), "confidence": float(a_["confidence"]),
          "seed": cfg.getint("analysis", "bootstrap_seed", fallback=cfg.getint("folds", "seed"))}
    against = args.against or args.run.split("-")[0]
    dataset = cfg["nnunet"][against.lower()].strip()
    inputs, results, study_results = env_folder("ENSF_INPUTS"), env_folder("ENSF_RESULTS"), env_folder("ENSF_STUDY_RESULTS")
    preds, study_preds = env_folder("ENSF_PREDICTIONS"), env_folder("ENSF_STUDY_PREDICTIONS")
    report = Path(args.report).expanduser().resolve() if args.report else results / REPORT
    t0 = time.time()

    tests = json.loads((inputs / "splits" / dataset / "test_cases.json").read_text(encoding="utf-8"))
    cases = sorted(next(t for t in tests if t["round"] == args.round)["test"])
    dir_a, dir_b = study_preds / against / f"round_{args.round}", preds / args.run / f"round_{args.round}"
    missing = [c for c in cases if not (dir_a / f"{c}.nii.gz").is_file() or not (dir_b / f"{c}.nii.gz").is_file()]
    if missing:
        sys.exit(f"{len(missing)} of {len(cases)} test patients lack a prediction in {dir_a} or {dir_b}")
    log = {r["Case ID"]: r for r in C.read_csv(inputs / "Export Log.csv")}
    counts = {}
    for path, run in ((study_results / "Per-Patient Metrics.csv", against), (results / "Per-Patient Metrics.csv", args.run)):
        for r in C.read_csv(path):
            if r["Run"] == run and int(r["Round"]) == args.round:
                counts[(run, r["Case ID"])] = (int(r["Mask Voxels"]), int(r["Predicted Voxels"]), int(r["Overlap Voxels"]))

    jobs = [(c, inputs / log[c]["Mask File"], dir_a / f"{c}.nii.gz", dir_b / f"{c}.nii.gz",
             float(log[c]["True Voxel Volume (mm3)"]) / 1000.0) for c in cases]
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for r in ex.map(one_case, jobs, chunksize=1):
            if "error" in r:
                sys.exit(f"Stopped: {r['error']}")
            for key, run in (("a", against), ("b", args.run)):
                x = r[key]
                if counts.get((run, r["case"])) != (x["M"], x["P"], x["O"]):
                    sys.exit(f"{run}: a patient's voxel counts differ from step 7's; stopping")
            r["modality"] = log[r["case"]]["Modality"]
            rows.append(r)

    groups = [("All", rows)] + [(m, [r for r in rows if r["modality"] == m]) for m in ("CT", "MRI")]
    groups = [(g, rr) for g, rr in groups if rr]
    A, B = against, args.run
    ci = f"{st['confidence'] * 100:.0f}% interval"
    L = [f"# Spot Error Comparison: {B} vs {A}, Round {args.round}", "",
         "Generated by `src/evaluate/19-compare-spot-errors.py`. Summary numbers only (no Case IDs). Exploratory.", "",
         f"- When: {time.strftime('%Y-%m-%d %H:%M')} on {platform.node()}"
         + (f" (Slurm job {os.environ['SLURM_JOB_ID']})" if os.environ.get("SLURM_JOB_ID") else ""),
         f"- The {len(rows)} test patients of Round {args.round}, each predicted by both models (trained on the same "
         "cases); every voxel count equals step 7's.",
         "- Definitions as step 9 (`09-error-analysis.py`): spots are 26-connected components; a spot is found when the "
         "prediction overlaps it; an invented spot overlaps no bleed; spot sizes use each scan's true voxel volume.",
         f"- Difference = {B} minus {A}, patient by patient, with its {ci} (percentile bootstrap, {st['resamples']:,} "
         f"resamples of patients, seed {st['seed']}).", "",
         "## 1. Where the Dice is lost", "",
         "Mean over patients; the four parts add up to the lost Dice.", "",
         f"| Patients | Part | {A} | {B} | Difference ({ci}) |", "|---|---|---|---|---|"]
    for g, rr in groups:
        for key, label in PARTS:
            va, vb = [r["a"][key] for r in rr], [r["b"][key] for r in rr]
            L.append(f"| {g} ({len(rr)}) | {label} | {np.mean(va):.3f} | {np.mean(vb):.3f} | "
                     f"{interval(np.subtract(vb, va), f'spots {g} {key}', st)} |")

    L += ["", "## 2. Spots found, by spot size", "",
          "Every bleed spot of the radiologist's masks; the same spots for both models.", "",
          f"| Spot size | Spots | {A}: found | {B}: found | Found by {B} only | Found by {A} only |",
          "|---|---|---|---|---|---|"]
    spots = [(ml, fa, fb) for r in rows for ml, fa, fb in zip(r["spot_ml"], r["a"]["found"], r["b"]["found"])]
    for lo, hi, name in SPOT_BINS + [(0, float("inf"), "All spots")]:
        ss = [(fa, fb) for ml, fa, fb in spots if lo <= ml < hi]
        if not ss:
            continue
        fa, fb = sum(x for x, _ in ss), sum(y for _, y in ss)
        L.append(f"| {name} | {len(ss)} | {fa} ({100 * fa / len(ss):.0f}%) | {fb} ({100 * fb / len(ss):.0f}%) | "
                 f"{sum(1 for x, y in ss if y and not x)} | {sum(1 for x, y in ss if x and not y)} |")

    L += ["", "## 3. Invented spots", "",
          f"| Patients | Measure | {A} | {B} | Difference ({ci}) |", "|---|---|---|---|---|"]
    for g, rr in groups:
        na, nb = [r["a"]["n_invented"] for r in rr], [r["b"]["n_invented"] for r in rr]
        ca, cb = [r["a"]["invented"] for r in rr], [r["b"]["invented"] for r in rr]
        L.append(f"| {g} ({len(rr)}) | Invented spots per scan (mean) | {np.mean(na):.2f} | {np.mean(nb):.2f} | "
                 f"{interval(np.subtract(nb, na), f'spots {g} n_invented', st)} |")
        L.append(f"| {g} ({len(rr)}) | Scans with an invented spot | {sum(1 for x in na if x)} of {len(rr)} | "
                 f"{sum(1 for x in nb if x)} of {len(rr)} | |")
        L.append(f"| {g} ({len(rr)}) | Dice lost to invented spots | {np.mean(ca):.3f} | {np.mean(cb):.3f} | "
                 f"{interval(np.subtract(cb, ca), f'spots {g} invented', st)} |")
    L.append("")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[9:]))
    print(f"Wrote {report} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
