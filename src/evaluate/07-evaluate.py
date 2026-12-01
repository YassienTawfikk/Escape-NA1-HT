"""Step 7 - Score every prediction against the radiologist's bleed mask (on the cluster).

Each training task already predicted its round's test patients (step 6: predictions/<model>/round_<k>/). For every
prediction, this script counts, voxel by voxel, the voxels the model marked, the voxels the radiologist marked and
the voxels both marked (the overlap), and from them:
  Dice    2 x overlap / (model's voxels + radiologist's voxels): 1 = the same outline, 0 = no overlap at all,
          so a missed bleed scores 0
  volume  voxels x the scan's true voxel volume (Export Log.csv), in mL, for the model and for the radiologist
Before scoring, every round of every run is checked: its predictions are exactly that round's test patients
(test_cases.json), none of them was among that round's training or validation cases, they were made with the
study's trainer, configuration and checkpoint, each lies on its mask's grid and holds only 0 and 1, and every mask
is the exported one (MD5 in Export Log.csv). A round of Mixed, CT or MRI made with another trainer (a test, say) is
left out and reported. An extra run (a folder named <model>-<name>) may use another trainer, such as the
exploratory 1000-epoch training; step 8 reports it apart. Anything else wrong stops the script.

Usage (after 'source code/config/arc.env' and activating the venv; studies/mixed-vs-specialists/slurm/04-evaluate.sbatch does both):
    python 07-evaluate.py [--workers 8]

Reads  $ENSF_PREDICTIONS/<run>/round_<k>/: the runs Mixed, CT and MRI, and any extra run named <model>-<name>
       (for example Mixed-repeat, Mixed-1000epochs)
Writes $ENSF_RESULTS/Per-Patient Metrics.csv   one row per prediction (holds Case IDs: never put it in git)
       $ENSF_RESULTS/Evaluated Runs.json       which rounds were scored, left out or still missing (counts only)
"""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # common.py
import common as C

MODELS = ("Mixed", "CT", "MRI")
COLUMNS = ["Run", "Model", "Round", "Case ID", "Modality", "Dice", "Mask Voxels", "Predicted Voxels",
           "Overlap Voxels", "Mask Volume (mL)", "Predicted Volume (mL)"]


def env_folder(var, default=None):
    value = os.environ.get(var) or default
    if not value:
        sys.exit(f"{var} is not set. Run 'source code/config/arc.env' first (the Slurm scripts do this).")
    return Path(value).expanduser().resolve()


def results_folder():
    return env_folder("ENSF_RESULTS", str(env_folder("ENSF_PREDICTIONS").parent / "results"))


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---- the measurements (checked with known answers by src/tests/check-statistics.py) ----

def dice(overlap, predicted, mask):
    """Dice from voxel counts. A missed bleed (no overlap) scores 0; no bleed drawn and none predicted scores 1."""
    return 1.0 if predicted + mask == 0 else 2.0 * overlap / (predicted + mask)


def volume_ml(voxels, voxel_mm3):
    return voxels * voxel_mm3 / 1000.0


def binary(arr, what):
    """The marked voxels of a 0/1 mask (True where 1); stops if the mask holds any other value."""
    import numpy as np
    if arr.dtype.kind in "biu":
        ok = arr.size == 0 or (arr.min() >= 0 and arr.max() <= 1)
    else:
        ok = bool(np.isin(arr, (0, 1)).all())
    if not ok:
        raise ValueError(f"{what} holds values other than 0 and 1")
    return arr > 0


def counts(pred, mask):
    """(model's voxels, radiologist's voxels, overlap) of two True/False arrays on the same grid."""
    import numpy as np
    return int(np.count_nonzero(pred)), int(np.count_nonzero(mask)), int(np.count_nonzero(pred & mask))


def read(path, what):
    """(image, its voxels) of a NIfTI file; a file that cannot be read stops the scoring with its name."""
    import numpy as np
    import nibabel as nib
    try:
        img = nib.load(str(path))
        return img, np.asarray(img.dataobj)
    except Exception as e:
        raise ValueError(f"{what} cannot be read ({type(e).__name__}: {e})")


def score_case(job):
    """One patient: check the radiologist's mask, then score each of the patient's predictions against it."""
    import numpy as np
    case, mask_path, mask_md5, mask_voxels, voxel_mm3, modality, predictions = job
    if not mask_path.is_file() or C.md5_file(mask_path) != mask_md5:
        raise ValueError(f"{case}: the mask is missing or differs from Export Log.csv (MD5); copy the inputs again")
    ref, data = read(mask_path, f"{case}: the mask")
    g = binary(data, f"{case}: the mask")
    if int(np.count_nonzero(g)) != mask_voxels:
        raise ValueError(f"{case}: the mask has {int(np.count_nonzero(g))} voxels, Export Log.csv says {mask_voxels}")
    rows = []
    for run, model, rnd, path in predictions:
        what = f"{run}, Round {rnd}, {case}: the prediction"
        img, data = read(path, what)
        if img.shape != ref.shape or not np.allclose(img.affine, ref.affine, atol=1e-3):
            raise ValueError(f"{what} is not on its mask's grid")
        p = binary(data, what)
        n_pred, n_mask, n_both = counts(p, g)
        rows.append({"Run": run, "Model": model, "Round": rnd, "Case ID": case, "Modality": modality,
                     "Dice": f"{dice(n_both, n_pred, n_mask):.6f}", "Mask Voxels": n_mask,
                     "Predicted Voxels": n_pred, "Overlap Voxels": n_both,
                     "Mask Volume (mL)": f"{volume_ml(n_mask, voxel_mm3):.6g}",
                     "Predicted Volume (mL)": f"{volume_ml(n_pred, voxel_mm3):.6g}"})
    return rows


# ---- finding and checking the runs ----

def find_runs(cfg, predictions, inputs, pre):
    """Every run folder, checked round by round: (runs, folders ignored, each patient's predictions, the study's
    trainer, configuration and checkpoint, rounds per model)."""
    n_folds = cfg.getint("folds", "n_folds")
    study = {"trainer": cfg["training"]["trainer"].strip(),
             "configuration": cfg["training"]["nnunet_configuration"].strip(),
             "checkpoint": cfg["training"]["checkpoint"].strip()}
    runs, ignored, per_case = [], [], {}
    folders = sorted(p for p in predictions.iterdir() if p.is_dir()) if predictions.is_dir() else []
    for folder in folders:
        model = folder.name if folder.name in MODELS else folder.name.split("-")[0]
        if model not in MODELS:
            ignored.append(folder.name)
            continue
        dataset = cfg["nnunet"][model.lower()].strip()
        tests = {t["round"]: t for t in load_json(inputs / "splits" / dataset / "test_cases.json")}
        splits = load_json(inputs / "splits" / dataset / "splits_final.json")
        if pre is not None and (pre / dataset / "splits_final.json").is_file() \
                and load_json(pre / dataset / "splits_final.json") != splits:
            sys.exit(f"{dataset}: the rounds used for training (nnUNet_preprocessed) differ from inputs/splits")
        run = {"run": folder.name, "model": model, "dataset": dataset, "main": folder.name == model,
               "rounds_scored": [], "rounds_missing": [], "rounds_left_out": {}, "predictions": 0, "trainers": []}
        for k in range(1, n_folds + 1):
            d = folder / f"round_{k}"
            if not (d / "cases.json").is_file():
                if run["main"] or d.exists():            # a repeat run only needs the rounds it has
                    run["rounds_missing"].append(k)
                continue
            info = load_json(d / "cases.json")
            if info.get("model") != model or info.get("dataset") != dataset or info.get("round") != k:
                sys.exit(f"{d}: cases.json is for {info.get('model')}, {info.get('dataset')}, Round {info.get('round')}")
            made = {key: info.get(key) for key in study}
            differs = {key for key in study if made[key] != study[key]}
            if differs and (run["main"] or differs != {"trainer"}):     # extra runs may use another trainer
                run["rounds_left_out"][str(k)] = "made with " + ", ".join(str(v) for v in made.values())
                continue
            test = tests.get(k)
            if test is None or info.get("nnunet_fold") != test["nnunet_fold"]:
                sys.exit(f"{d}: Round {k} is not in {dataset}/test_cases.json as predicted")
            cases = list(info.get("cases") or [])
            if sorted(cases) != sorted(test["test"]):
                sys.exit(f"{d}: the predicted patients are not exactly Round {k}'s test patients")
            seen = set(splits[test["nnunet_fold"]]["train"]) | set(splits[test["nnunet_fold"]]["val"])
            if seen & set(cases):
                sys.exit(f"{d}: {len(seen & set(cases))} test patients were among Round {k}'s training cases")
            lost = [c for c in cases if not (d / f"{c}.nii.gz").is_file()]
            if lost:
                sys.exit(f"{d}: {len(lost)} predictions are missing, e.g. {lost[0]}.nii.gz")
            for c in cases:
                if any(p[0] == folder.name for p in per_case.get(c, [])):
                    sys.exit(f"{folder.name}: a patient is predicted in two rounds ({c})")
                per_case.setdefault(c, []).append((folder.name, model, k, d / f"{c}.nii.gz"))
            run["rounds_scored"].append(k)
            run["predictions"] += len(cases)
            if made["trainer"] not in run["trainers"]:
                run["trainers"].append(made["trainer"])
        runs.append(run)
    for model in MODELS:                                  # a model with no predictions yet
        if not any(r["run"] == model for r in runs):
            runs.append({"run": model, "model": model, "dataset": cfg["nnunet"][model.lower()].strip(), "main": True,
                         "rounds_scored": [], "rounds_missing": list(range(1, n_folds + 1)),
                         "rounds_left_out": {}, "predictions": 0, "trainers": []})
    order = {m: i for i, m in enumerate(MODELS)}
    runs.sort(key=lambda r: (not r["main"], order[r["model"]], r["run"]))
    return runs, ignored, per_case, study, n_folds


def rounds_text(ks, n_folds):
    if not ks:
        return "none"
    return f"all {n_folds}" if list(ks) == list(range(1, n_folds + 1)) else ", ".join(str(k) for k in ks)


def main():
    ap = argparse.ArgumentParser(description="Step 7: score every prediction against the radiologist's mask")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or 2),
                    help="processes reading the scans (default: the job's CPUs)")
    args = ap.parse_args()
    cfg = C.load_config()
    inputs = env_folder("ENSF_INPUTS", str(env_folder("nnUNet_raw").parent))
    predictions = env_folder("ENSF_PREDICTIONS")
    results = results_folder()
    pre = Path(os.environ["nnUNet_preprocessed"]) if os.environ.get("nnUNet_preprocessed") else None
    log = {r["Case ID"]: r for r in C.read_csv(inputs / "Export Log.csv")}

    runs, ignored, per_case, study, n_folds = find_runs(cfg, predictions, inputs, pre)
    if not per_case:
        sys.exit(f"No finished predictions found in {predictions}")
    unknown = sorted(set(per_case) - set(log))
    if unknown:
        sys.exit(f"{len(unknown)} predicted patients are not in Export Log.csv, e.g. {unknown[0]}")
    jobs = [(c, inputs / log[c]["Mask File"], log[c]["Mask MD5"], int(log[c]["Mask Voxels"]),
             float(log[c]["True Voxel Volume (mm3)"]), log[c]["Modality"], per_case[c]) for c in sorted(per_case)]

    t = time.time()
    rows = []
    try:
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            for r in ex.map(score_case, jobs, chunksize=4):
                rows.extend(r)
    except ValueError as e:
        sys.exit(f"Stopped: {e}")
    position = {r["run"]: i for i, r in enumerate(runs)}
    rows.sort(key=lambda r: (position[r["Run"]], r["Round"], r["Case ID"]))

    results.mkdir(parents=True, exist_ok=True)
    (results / "Per-Patient Metrics.csv").write_text(C.csv_text(rows, COLUMNS), encoding="utf-8")
    info = {"generated": time.strftime("%Y-%m-%d %H:%M"), "rounds_per_model": n_folds, "study": study,
            "runs": runs, "ignored_folders": ignored, "predictions_scored": len(rows), "patients": len(jobs)}
    (results / "Evaluated Runs.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    print(f"Scored {len(rows)} predictions of {len(jobs)} patients in {time.time() - t:.0f} s")
    print(f"{'Run':<20}{'Rounds scored':<16}{'Predictions':>12}{'Mean Dice':>11}")
    for r in runs:
        d = [float(x["Dice"]) for x in rows if x["Run"] == r["run"]]
        mean = f"{sum(d) / len(d):.3f}" if d else "-"
        other = [t for t in r["trainers"] if t != study["trainer"]]
        print(f"{r['run']:<20}{rounds_text(r['rounds_scored'], n_folds):<16}{r['predictions']:>12}{mean:>11}"
              + (f"   (trained with {', '.join(other)}: exploratory)" if other else ""))
        if r["rounds_missing"]:
            ks = r["rounds_missing"]
            tasks = f" (training tasks {', '.join(str(MODELS.index(r['model']) * n_folds + k) for k in ks)})" if r["main"] else ""
            print(f"    not finished yet: Round{'s' if len(ks) > 1 else ''} {', '.join(str(k) for k in ks)}{tasks}")
        for k, why in r["rounds_left_out"].items():
            print(f"    left out: Round {k} ({why})")
    if ignored:
        print(f"Folders ignored (not a model's run): {', '.join(ignored)}")
    print(f"Wrote {results / 'Per-Patient Metrics.csv'} and Evaluated Runs.json")


if __name__ == "__main__":
    main()
