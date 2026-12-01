"""Known-answer test of steps 7 and 8 on synthetic data: predictions made by hand, so every result is known.

  make <scenario>  writes the predictions of <scenario> into $ENSF_PREDICTIONS, made from the exported synthetic
                   masks so that every Dice score, verdict and volume ratio is known in advance, plus the
                   expected results ($ENSF_PREDICTIONS/expected.json)
  check            compares what steps 7 and 8 wrote in $ENSF_RESULTS with expected.json, and checks that no
                   Case ID went into the summary files or into W&B (the offline run files in $WANDB_DIR)

Scenarios (CT patients and MRI patients are judged separately, as in the study):
  enough      CT: the Mixed and CT models make the same predictions, so every difference is exactly 0 ->
              Equivalent. MRI: Mixed perfect, the MRI model predicts nothing (every difference +1) -> Better.
              Answer: one model is enough. Plus a repeat run (Mixed-repeat, Round 1) that misses part of each bleed,
              and a longer training (Mixed-1000epochs, Round 1, another trainer) that is perfect: reported apart.
  not-enough  CT: Mixed predicts nothing, the CT model is perfect (every difference -1) -> Worse. MRI: half the
              patients +1, half -1 (mean 0, wide interval) -> Inconclusive. Answer: not shown to be enough.
  partial     only Mixed (all rounds) and CT (Rounds 1 and 2), plus one MRI round made with another trainer:
              both comparisons pending, the MRI round left out.
  bad-grid    one prediction is not on its mask's grid: step 7 must stop.

Usage (in the environment set up by src/tests/run-evaluation-test.sh):
    python src/tests/evaluation-known-answers.py make enough
    python src/tests/evaluation-known-answers.py check
"""
import sys
sys.dont_write_bytecode = True
import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import nibabel as nib

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import common as C

OTHER_TRAINER = "nnUNetTrainer_5epochs_WandB"
LONGER_TRAINER = "nnUNetTrainer_1000epochs_WandB"


def env(var):
    value = os.environ.get(var)
    if not value:
        sys.exit(f"{var} is not set (run this through src/tests/run-evaluation-test.sh)")
    return Path(value)


def shaped(kind, mask):
    """A prediction of a known kind, made from the radiologist's mask: (prediction, its voxels, overlap)."""
    g = np.ascontiguousarray(mask > 0)
    n = int(g.sum())
    p = g.copy()
    if kind == "same":                       # the same outline: Dice 1
        return p, n, n
    if kind == "none":                       # nothing predicted: Dice 0
        return np.zeros_like(g), 0, 0
    if kind == "double":                     # the bleed plus as many voxels again outside it: Dice 2/3, volume x2
        p.reshape(-1)[np.flatnonzero(~g.reshape(-1))[:n]] = True
        return p, 2 * n, n
    if kind == "half":                       # the first half of the bleed's voxels left out
        k = (n + 1) // 2
        p.reshape(-1)[np.flatnonzero(g.reshape(-1))[:k]] = False
        return p, n - k, n - k
    raise ValueError(kind)


def known_dice(predicted, overlap, mask):
    return 1.0 if predicted + mask == 0 else 2 * overlap / (predicted + mask)


def save(arr, ref, path):
    out = nib.Nifti1Image(arr.astype(np.uint8), ref.affine)
    out.set_qform(ref.affine, code=1)
    out.set_sform(ref.affine, code=1)
    nib.save(out, str(path))


def make(scenario):
    cfg = C.load_config()
    inputs, predictions = env("ENSF_INPUTS"), env("ENSF_PREDICTIONS")
    if predictions.exists() and any(predictions.iterdir()):
        sys.exit(f"Not empty: {predictions}")
    log = {r["Case ID"]: r for r in C.read_csv(inputs / "Export Log.csv")}
    ct = sorted(c for c in log if log[c]["Modality"] == "CT")
    mri = sorted(c for c in log if log[c]["Modality"] == "MRI")
    odd = set(mri[1::2])                     # every second MRI patient
    t = cfg["training"]
    study = (t["trainer"].strip(), t["nnunet_configuration"].strip(), t["checkpoint"].strip())
    runs = {   # run: (trainer, rounds or None for all, kind of prediction for each patient)
        "enough": {"Mixed": (study[0], None, lambda c: "double" if c in ct else "same"),
                   "CT": (study[0], None, lambda c: "double"),
                   "MRI": (study[0], None, lambda c: "none"),
                   "Mixed-repeat": (study[0], [1], lambda c: "half"),
                   "Mixed-1000epochs": (LONGER_TRAINER, [1], lambda c: "same")},
        "not-enough": {"Mixed": (study[0], None, lambda c: "none" if c in ct or c in odd else "same"),
                       "CT": (study[0], None, lambda c: "same"),
                       "MRI": (study[0], None, lambda c: "same" if c in odd else "none")},
        "partial": {"Mixed": (study[0], None, lambda c: "same"),
                    "CT": (study[0], [1, 2], lambda c: "same"),
                    "MRI": (OTHER_TRAINER, [1], lambda c: "same")},
        "bad-grid": {"Mixed": (study[0], None, lambda c: "same")},
    }[scenario]
    expected = {"scenario": scenario, "dice": {}, "rounds_scored": {}, "rounds_left_out": {}}
    kinds = {}
    for run, (trainer, rounds, kind) in runs.items():
        model = run.split("-")[0]
        dataset = cfg["nnunet"][model.lower()].strip()
        tests = json.loads((inputs / "splits" / dataset / "test_cases.json").read_text(encoding="utf-8"))
        for test in tests:
            k = test["round"]
            if rounds is not None and k not in rounds:
                continue
            out = predictions / run / f"round_{k}"
            out.mkdir(parents=True)
            for c in test["test"]:
                ref = nib.load(str(inputs / log[c]["Mask File"]))
                p, n_pred, n_both = shaped(kind(c), np.asarray(ref.dataobj))
                save(p, ref, out / f"{c}.nii.gz")
                if trainer == study[0] or run != model:       # an extra run may use another trainer
                    n_mask = int(log[c]["Mask Voxels"])
                    expected["dice"].setdefault(run, {})[c] = [known_dice(n_pred, n_both, n_mask), n_pred, n_both]
                    kinds.setdefault(run, {})[c] = kind(c)
            info = {"model": model, "dataset": dataset, "round": k, "nnunet_fold": test["nnunet_fold"],
                    "trainer": trainer, "configuration": study[1], "checkpoint": study[2], "device": "cpu",
                    "seconds": 0, "cases": test["test"]}
            (out / "cases.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
            key = "rounds_scored" if trainer == study[0] or run != model else "rounds_left_out"
            expected[key].setdefault(run, []).append(k)
    if scenario == "bad-grid":                   # one prediction cut by a slice: no longer on its mask's grid
        c = ct[0]
        path = next(predictions.glob(f"Mixed/round_*/{c}.nii.gz"))
        img = nib.load(str(path))
        nib.save(nib.Nifti1Image(np.asarray(img.dataobj)[..., :-1], img.affine), str(path))
        expected["step7_stops_with"] = "is not on its mask's grid"

    n_ct, n_mri = len(ct), len(mri)
    if scenario == "enough":
        expected |= {"answer": "One model is enough", "verdicts": {"CT": "Equivalent", "MRI": "Better"},
                     "differences": {"CT": 0.0, "MRI": 1.0},
                     "volume": {"Mixed model, CT patients": [2.0, n_ct, 0], "CT model": [2.0, n_ct, 0],
                                "Mixed model, MRI patients": [1.0, n_mri, 0], "MRI model": [None, 0, n_mri]},
                     "failures": {"CT": [0, 0], "MRI": [0, n_mri]}}
    elif scenario == "not-enough":
        expected |= {"answer": "One model is not shown to be enough",
                     "verdicts": {"CT": "Worse", "MRI": "Inconclusive"},
                     "differences": {"CT": -1.0, "MRI": None},
                     "volume": {"Mixed model, CT patients": [None, 0, n_ct], "CT model": [1.0, n_ct, 0],
                                "Mixed model, MRI patients": [1.0, n_mri - len(odd), len(odd)],
                                "MRI model": [1.0, len(odd), n_mri - len(odd)]},
                     "failures": {"CT": [n_ct, 0], "MRI": [len(odd), n_mri - len(odd)]}}
    elif scenario == "partial":
        expected |= {"answer": "Pending", "verdicts": {"CT": "pending", "MRI": "pending"},
                     "differences": {"CT": None, "MRI": None},
                     "volume": {"Mixed model, CT patients": [1.0, n_ct, 0], "Mixed model, MRI patients": [1.0, n_mri, 0]},
                     "failures": {"CT": [0, 0], "MRI": [0, 0]}}
    expected["kinds"] = kinds
    (predictions / "expected.json").write_text(json.dumps(expected, indent=1) + "\n", encoding="utf-8")
    print(f"Known-answer predictions '{scenario}' written to {predictions}")


def check():
    passed = []

    def ok(cond, what):
        if not cond:
            sys.exit(f"CHECK FAILED: {what}")
        passed.append(what)
        print(f"  ok  {what}")

    predictions, results, inputs = env("ENSF_PREDICTIONS"), env("ENSF_RESULTS"), env("ENSF_INPUTS")
    E = json.loads((predictions / "expected.json").read_text(encoding="utf-8"))
    ids = [r["Case ID"] for r in C.read_csv(inputs / "Export Log.csv")]
    modality = {r["Case ID"]: r["Modality"] for r in C.read_csv(inputs / "Export Log.csv")}
    print(f"Scenario '{E['scenario']}'")

    rows = {(r["Run"], r["Case ID"]): r for r in C.read_csv(results / "Per-Patient Metrics.csv")}
    want = {(run, c): v for run, cs in E["dice"].items() for c, v in cs.items()}
    ok(set(rows) == set(want), f"{len(want)} predictions scored: exactly the ones made with the study's trainer")
    wrong = [k for k, (d, n_pred, n_both) in want.items() if abs(float(rows[k]["Dice"]) - d) > 1e-6
             or int(rows[k]["Predicted Voxels"]) != n_pred or int(rows[k]["Overlap Voxels"]) != n_both]
    ok(not wrong, "every Dice score, predicted voxel count and overlap equals its known value")
    info = json.loads((results / "Evaluated Runs.json").read_text(encoding="utf-8"))
    got = {r["run"]: r for r in info["runs"]}
    for run, ks in E["rounds_scored"].items():
        ok(got[run]["rounds_scored"] == ks, f"{run}: Rounds {ks} scored")
    for run, ks in E["rounds_left_out"].items():
        ok(sorted(int(k) for k in got[run]["rounds_left_out"]) == ks, f"{run}: Rounds {ks} left out (another trainer)")

    S = json.loads((results / "Summary.json").read_text(encoding="utf-8"))
    ok(S["answer"] == E["answer"], f"answer: {E['answer']}")
    for scan, v in E["verdicts"].items():
        e = S["equivalence"][scan]
        ok((e.get("verdict") or e["status"]) == v, f"{scan}: {v}")
        d = E["differences"][scan]
        if d is not None:
            ok(all(abs(e[k] - d) < 1e-9 for k in ("mean_difference", "ci_low", "ci_high")),
               f"{scan}: every patient differs by {d:+g}, so mean and whole interval are {d:+g}")
    if E["verdicts"]["MRI"] == "Inconclusive":
        e = S["equivalence"]["MRI"]
        ok(abs(e["mean_difference"]) <= 1 / e["patients"] + 1e-9 and e["ci_low"] < -0.05 < 0.05 < e["ci_high"],
           f"MRI: mean near 0, interval {e['ci_low']:+.2f} to {e['ci_high']:+.2f} wider than the margins")
    margins = {r["margin"]: r for r in S["other_margins"]}
    if E["answer"] != "Pending":
        ok(all(r["CT"] == E["verdicts"]["CT"] and r["MRI"] == E["verdicts"]["MRI"] for r in margins.values()),
           "the same verdicts at every other margin (constant differences)" if E["scenario"] == "enough"
           else "the same verdicts at every other margin")
    va = {v["label"]: v for v in S["volume_agreement"]}
    for label, (ratio, n_plot, n_none) in E["volume"].items():
        v = va[label]
        same = v["ratio"] is None if ratio is None else abs(v["ratio"] - ratio) < 1e-9
        ok(same and v["patients"] == n_plot and v["no_bleed_predicted"] == n_none,
           f"volume, {label}: ratio {ratio}, {n_plot} on the plot, {n_none} with no bleed predicted")
    fails = {f["group"]: f for f in S["failures"] if f["factor"] == "Scan type"}
    for scan, (mixed, single) in E["failures"].items():
        f = fails[scan]
        ok(f["mixed_failures"] == mixed and f["single_failures"] == single,
           f"failures, {scan} patients: Mixed {mixed}, single-scan {single}")
    if E["answer"] != "Pending":
        paired = C.read_csv(results / "Paired Differences.csv")
        ok(len(paired) == len(ids) and {r["Case ID"] for r in paired} == set(ids),
           f"Paired Differences.csv: one row per patient ({len(ids)})")
        single = {r["Case ID"]: E["dice"][modality[r["Case ID"]]][r["Case ID"]][0] for r in paired}
        mixed = {r["Case ID"]: E["dice"]["Mixed"][r["Case ID"]][0] for r in paired}
        ok(all(abs(float(r["Difference (Mixed - Single)"]) - (mixed[r["Case ID"]] - single[r["Case ID"]])) < 2e-6
               for r in paired), "every paired difference equals Mixed minus single-scan Dice")
        figures = sorted(p.name for p in (results / "figures").glob("*.png"))
        ok(figures == ["Bland-Altman.png", "Equivalence.png", "Paired Dice.png"], "three figures drawn")
    else:
        ok(not (results / "Paired Differences.csv").exists(), "no paired differences while comparisons are pending")
    if "Mixed-repeat" in E["dice"]:
        rt = S["retraining"]
        ok({r["scan"] for r in rt} == {"CT", "MRI"} and all(r["run"] == "Mixed-repeat" and r["round"] == 1 for r in rt),
           "retraining check: Mixed-repeat Round 1, CT and MRI patients")
        for r in rt:
            ps = [c for c in E["dice"]["Mixed-repeat"] if modality[c] == r["scan"]]
            mean = sum(E["dice"]["Mixed-repeat"][c][0] for c in ps) / len(ps)
            ok(abs(r["run_mean"] - mean) < 1e-6 and r["patients"] == len(ps),
               f"retraining check, {r['scan']}: repeat mean Dice {mean:.4f} over {len(ps)} patients")
    if "Mixed-1000epochs" in E["dice"]:
        ot = S["other_training"]
        ok({r["scan"] for r in ot} == {"CT", "MRI"} and all(r["run"] == "Mixed-1000epochs" and r["round"] == 1
                                                          and r["training"] == "1000 epochs" for r in ot),
           "longer training: Mixed-1000epochs Round 1 (1000 epochs), CT and MRI patients, apart from the repeat")
        for r in ot:
            ps = [c for c in E["dice"]["Mixed-1000epochs"] if modality[c] == r["scan"]]
            orig = sum(E["dice"]["Mixed"][c][0] for c in ps) / len(ps)
            ok(abs(r["run_mean"] - 1.0) < 1e-9 and abs(r["original_mean"] - orig) < 1e-6,
               f"longer training, {r['scan']}: mean Dice 1.000 against the original's {orig:.4f}")

    shared = [results / "Results Report.md", results / "Summary.json", results / "Evaluated Runs.json"]
    wandb_files = [p for p in Path(env("WANDB_DIR")).glob("wandb/offline-run-*/**/*") if p.is_file()]
    if importlib.util.find_spec("wandb") is not None:
        runs = list(Path(env("WANDB_DIR")).glob("wandb/offline-run-*/run-*.wandb"))
        ok(len(runs) == 1 and runs[0].stat().st_size > 0, "W&B (offline): one evaluation run written")
    leaks = [p.name for p in shared + wandb_files if any(i.encode() in p.read_bytes() for i in ids)]
    ok(not leaks, f"no Case ID in the report, the summary or the {len(wandb_files)} W&B files" + (f": {leaks}" if leaks else ""))
    print(f"KNOWN ANSWERS OK: '{E['scenario']}' ({len(passed)} checks)")


def main():
    ap = argparse.ArgumentParser(description="Known-answer test of the evaluation (steps 7 and 8)")
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("make").add_argument("scenario", choices=["enough", "not-enough", "partial", "bad-grid"])
    sub.add_parser("check")
    args = ap.parse_args()
    make(args.scenario) if args.what == "make" else check()


if __name__ == "__main__":
    main()
