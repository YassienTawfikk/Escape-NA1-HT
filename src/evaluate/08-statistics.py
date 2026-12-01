"""Step 8 - The statistics: can one model segment the bleeds as well as two? (on the cluster, right after step 7)

Reads the per-patient scores of step 7 and runs the analysis fixed in the proposal (settings: config/study.ini,
[analysis]):
  1. Paired comparison. For each patient, the Mixed model's Dice minus the Dice of the matching single-scan model
     (the CT model for CT patients, the MRI model for MRI patients). Both models score the same patient, so
     differences between patients cancel out.
  2. Equivalence test, for CT and MRI separately: the average difference and its 90% confidence interval, from
     10,000 bootstrap resamples of patients. Read with Table 1 of the proposal: Equivalent if the whole interval
     lies inside -0.05 to +0.05, Worse if it lies fully below -0.05, Better if fully above +0.05, otherwise
     Inconclusive. One model is enough if the Mixed model is Equivalent or Better on both. Also shown: the same
     reading at other margins, and a paired t-test version as a cross-check.
  3. Exploratory: failures (Dice below 0.5) by scan type, MRI sequence, bleed type and bleed size; how well each
     model's bleed volume agrees with the radiologist's (Bland-Altman, on a log scale); the retraining check (a
     repeat run, once there is one); and runs trained for another number of epochs (the longer training).
A comparison is only made once every round of both its models is scored; until then it shows as pending.

Usage (after 'source code/config/arc.env' and activating the venv; studies/mixed-vs-specialists/slurm/04-evaluate.sbatch does both):
    python 08-statistics.py [--no-wandb]

Reads   $ENSF_RESULTS/Per-Patient Metrics.csv and Evaluated Runs.json (step 7), $ENSF_INPUTS/Export Log.csv,
        $ENSF_TABLES/Cases.csv (MRI sequence and bleed type; without it, those two breakdowns are skipped)
Writes  $ENSF_RESULTS/Results Report.md         the results, summary numbers only (no Case IDs)
        $ENSF_RESULTS/Summary.json              the same numbers, for programs
        $ENSF_RESULTS/Paired Differences.csv    one row per patient (holds Case IDs: never put it in git)
        $ENSF_RESULTS/figures/                  Equivalence.png, Paired Dice.png, Bland-Altman.png
W&B     one run, "evaluation" (group "evaluation"; "evaluation-partial" while trainings are missing), with the
        summary numbers and tables only: never Case IDs, per-patient values or images.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # common.py
import common as C

MODELS = ("Mixed", "CT", "MRI")
SCANS = ("CT", "MRI")                       # each scan type's single-scan model has the same name
OTHER_MARGINS = (0.02, 0.03, 0.05, 0.10)
PASSING = ("Equivalent", "Better")
FIGURES = ("Equivalence.png", "Paired Dice.png", "Bland-Altman.png")
SMALL_GROUP = 5                             # W&B never gets a failure count from fewer patients than this


# ---- the statistics (checked with known answers by src/tests/check-statistics.py) ----

def bootstrap_means(values, resamples, seed, label):
    """Means of bootstrap samples: each draws as many patients as there are, with replacement. Every analysis
    (label) has its own reproducible random stream, so adding one never changes another's result."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng([seed, zlib.crc32(label.encode())])
    means = np.empty(resamples)
    for start in range(0, resamples, 1000):             # in blocks of 1,000, to keep memory small
        idx = rng.integers(0, len(values), size=(min(1000, resamples - start), len(values)))
        means[start:start + len(idx)] = values[idx].mean(axis=1)
    return means


def percentile_interval(means, confidence):
    tail = (1 - confidence) / 2
    lo, hi = np.quantile(means, [tail, 1 - tail])
    return float(lo), float(hi)


def verdict(lo, hi, margin):
    """Table 1 of the proposal: how an interval of the difference (Mixed minus single-scan) is read."""
    if -margin < lo and hi < margin:
        return "Equivalent"
    if hi < -margin:
        return "Worse"
    if lo > margin:
        return "Better"
    return "Inconclusive"


def answer(verdicts):
    """One model is enough if the Mixed model is Equivalent or Better on every scan type."""
    return "One model is enough" if all(v in PASSING for v in verdicts.values()) else "One model is not shown to be enough"


def smallest_margin(lo, hi):
    """The interval counts as Equivalent for every margin above this one."""
    return max(-lo, hi) + 0.0                           # + 0.0: never -0.0


def t_check(diffs, confidence, margin):
    """Paired t-test version, as a cross-check: its interval and the p-value of the two one-sided tests (TOST)."""
    from scipy import stats
    d = np.asarray(diffs, dtype=float)
    n, m = len(d), float(d.mean())
    se = float(d.std(ddof=1)) / math.sqrt(n) if n > 1 else 0.0
    if se == 0:
        return m, m, (0.0 if -margin < m < margin else 1.0)
    q = float(stats.t.ppf(1 - (1 - confidence) / 2, n - 1))
    p = max(float(stats.t.sf((m + margin) / se, n - 1)), float(stats.t.cdf((m - margin) / se, n - 1)))
    return m - q * se, m + q * se, p


def log_bland_altman(model_ml, mask_ml):
    """Volume agreement on a log scale: each patient's ratio model volume / radiologist volume. A patient with no
    bleed predicted has no ratio: counted apart, not on the plot."""
    a, b = np.asarray(model_ml, dtype=float), np.asarray(mask_ml, dtype=float)
    keep = (a > 0) & (b > 0)
    r = np.log10(a[keep] / b[keep])
    out = {"patients": int(keep.sum()), "no_bleed_predicted": int(((a <= 0) & (b > 0)).sum())}
    if len(r) == 0:
        return {**out, "ratio": None, "loa_low": None, "loa_high": None}
    bias, sd = float(r.mean()), (float(r.std(ddof=1)) if len(r) > 1 else 0.0)
    return {**out, "ratio": 10 ** bias, "loa_low": 10 ** (bias - 1.96 * sd), "loa_high": 10 ** (bias + 1.96 * sd),
            "log10_mean": bias, "log10_sd": sd}


def describe(dice, failure):
    d = np.asarray(dice, dtype=float)
    if len(d) == 0:
        return {"patients": 0}
    q1, med, q3 = (float(x) for x in np.quantile(d, [0.25, 0.5, 0.75]))
    return {"patients": len(d), "mean": float(d.mean()), "sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
            "median": med, "q1": q1, "q3": q3, "dice_0": int((d == 0).sum()), "failures": int((d < failure).sum())}


def size_cuts(volumes):
    """Volumes that split the patients into thirds by bleed size."""
    a, b = np.quantile(np.asarray(volumes, dtype=float), [1 / 3, 2 / 3])
    return float(a), float(b)


def size_group(volume, cuts):
    return "small" if volume < cuts[0] else "medium" if volume < cuts[1] else "large"


# ---- reading ----

def env_folder(var, default=None):
    value = os.environ.get(var) or default
    if not value:
        sys.exit(f"{var} is not set. Run 'source code/config/arc.env' first (the Slurm scripts do this).")
    return Path(value).expanduser().resolve()


def results_folder():
    return env_folder("ENSF_RESULTS", str(env_folder("ENSF_PREDICTIONS").parent / "results"))


def read_all(results, inputs, tables):
    for name in ("Per-Patient Metrics.csv", "Evaluated Runs.json"):
        if not (results / name).is_file():
            sys.exit(f"Not found: {results / name}. Run step 7 (src/evaluate/07-evaluate.py) first.")
    log = {r["Case ID"]: r for r in C.read_csv(inputs / "Export Log.csv")}
    info = json.loads((results / "Evaluated Runs.json").read_text(encoding="utf-8"))
    scores = {}                                        # run -> Case ID -> one prediction's numbers
    for r in C.read_csv(results / "Per-Patient Metrics.csv"):
        c = r["Case ID"]
        voxel = float(log[c]["True Voxel Volume (mm3)"])
        scores.setdefault(r["Run"], {})[c] = {
            "model": r["Model"], "round": int(r["Round"]), "modality": r["Modality"], "dice": float(r["Dice"]),
            "model_ml": int(r["Predicted Voxels"]) * voxel / 1000, "mask_ml": int(r["Mask Voxels"]) * voxel / 1000}
    notes, details = [], None
    path = tables / "Cases.csv"
    if path.is_file():
        t = {r["Case ID"]: r for r in C.read_csv(path)}
        bad = [c for c in log if c not in t or t[c]["Modality"] != log[c]["Modality"]]
        if bad:
            notes.append(f"Cases.csv does not match Export Log.csv for {len(bad)} patients, so the MRI sequence and "
                         "bleed type breakdowns are skipped.")
        else:
            details = t
    else:
        notes.append("Cases.csv was not found (ENSF_TABLES), so the MRI sequence and bleed type breakdowns are "
                     "skipped. Copy it from '02 - Tables' and run this step again.")
    return log, info, scores, details, notes


def rounds_word(ks):
    return f"Round {ks[0]}" if len(ks) == 1 else f"Rounds {', '.join(str(k) for k in ks)}"


def training_text(trainers):
    """'nnUNetTrainer_1000epochs_WandB' -> '1000 epochs'; nnU-Net's default trainer has 1000."""
    out = []
    for t in trainers:
        m = re.search(r"_(\d+)epochs?", t)
        out.append(f"{m.group(1)} epochs" if m else ("1000 epochs" if t in ("nnUNetTrainer", "nnUNetTrainer_WandB") else t))
    return ", ".join(out) or "-"


def rounds_text(ks, n_folds):
    if not ks:
        return "none"
    return f"all {n_folds}" if list(ks) == list(range(1, n_folds + 1)) else f"{', '.join(str(k) for k in ks)} of {n_folds}"


# ---- the analysis ----

def analyse(cfg, log, info, scores, details, notes):
    a = cfg["analysis"]
    margin, confidence = float(a["equivalence_margin"]), float(a["confidence"])
    resamples, failure = int(a["bootstrap_resamples"]), float(a["failure_dice"])
    seed = cfg.getint("analysis", "bootstrap_seed", fallback=cfg.getint("folds", "seed"))
    n_folds = int(info["rounds_per_model"])
    every = list(range(1, n_folds + 1))
    runs = {r["run"]: r for r in info["runs"]}
    complete = {name: r["rounds_scored"] == every for name, r in runs.items()}
    S = {"generated": time.strftime("%Y-%m-%d %H:%M"),
         "settings": {"margin": margin, "confidence": confidence, "bootstrap_resamples": resamples,
                      "bootstrap_seed": seed, "failure_dice": failure, "rounds": n_folds, **info["study"]},
         "complete": all(complete.get(m, False) for m in MODELS),
         "runs": {name: {"model": r["model"], "main": r["main"], "rounds_scored": r["rounds_scored"],
                         "rounds_missing": r["rounds_missing"], "rounds_left_out": r["rounds_left_out"],
                         "predictions": r["predictions"], "complete": complete[name]} for name, r in runs.items()}}

    # 1-2. the paired comparison and the equivalence test
    eq, paired = {}, []
    for scan in SCANS:
        waiting = [f"the {m} model's {rounds_word([k for k in every if k not in runs[m]['rounds_scored']])}"
                   for m in ("Mixed", scan) if not complete[m]]
        if waiting:
            eq[scan] = {"status": "pending", "waiting_for": " and ".join(waiting)}
            continue
        patients = sorted(c for c in log if log[c]["Modality"] == scan)
        mixed, single = scores.get("Mixed", {}), scores.get(scan, {})
        lacking = [c for c in patients if c not in mixed or c not in single]
        if lacking:
            sys.exit(f"{scan}: {len(lacking)} patients have no score although every round was scored")
        if any(mixed[c]["round"] != single[c]["round"] for c in patients):
            sys.exit(f"{scan}: a patient was tested in different rounds by the two models")
        dm = np.array([mixed[c]["dice"] for c in patients])
        ds = np.array([single[c]["dice"] for c in patients])
        diff = dm - ds
        lo, hi = percentile_interval(bootstrap_means(diff, resamples, seed, scan), confidence)
        tlo, thi, p = t_check(diff, confidence, margin)
        eq[scan] = {"status": "done", "patients": len(patients), "mixed_mean_dice": float(dm.mean()),
                    "single_mean_dice": float(ds.mean()), "mean_difference": float(diff.mean()),
                    "sd_difference": float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
                    "ci_low": lo, "ci_high": hi, "verdict": verdict(lo, hi, margin),
                    "smallest_equivalence_margin": smallest_margin(lo, hi),
                    "t_ci_low": tlo, "t_ci_high": thi, "tost_p": p}
        paired += [{"Case ID": c, "Modality": scan, "Round": mixed[c]["round"], "Mixed Dice": f"{x:.6f}",
                    "Single-Scan Model": scan, "Single-Scan Dice": f"{y:.6f}",
                    "Difference (Mixed - Single)": f"{x - y:+.6f}"} for c, x, y in zip(patients, dm, ds)]
    done = [s for s in SCANS if eq[s]["status"] == "done"]
    S["equivalence"] = eq
    S["answer"] = answer({s: eq[s]["verdict"] for s in SCANS}) if len(done) == len(SCANS) else "Pending"
    S["other_margins"] = []
    for m in sorted(set(OTHER_MARGINS) | {margin}):
        v = {s: verdict(eq[s]["ci_low"], eq[s]["ci_high"], m) for s in done}
        S["other_margins"].append({"margin": m, **{s: v.get(s, "pending") for s in SCANS},
                                   "answer": answer(v) if len(done) == len(SCANS) else "Pending"})

    # test Dice of each model, overall and by round
    groups = []                                        # (label, run, scan type or None for all)
    for r in info["runs"]:
        if not scores.get(r["run"]):
            continue
        name = f"{r['model']} model" if r["main"] else r["run"]
        if r["model"] == "Mixed":
            groups += [(f"{name}, all patients", r["run"], None), (f"{name}, CT patients", r["run"], "CT"),
                       (f"{name}, MRI patients", r["run"], "MRI")]
        else:
            groups.append((name, r["run"], None))
    S["test_dice"], S["test_dice_by_round"] = [], []
    for label, run, scan in groups:
        rows = [s for s in scores[run].values() if scan is None or s["modality"] == scan]
        S["test_dice"].append({"label": label, "run": run, "scan": scan or "all",
                               "rounds": rounds_text(runs[run]["rounds_scored"], n_folds),
                               **describe([s["dice"] for s in rows], failure)})
        for k in runs[run]["rounds_scored"]:
            d = [s["dice"] for s in rows if s["round"] == k]
            if d:
                S["test_dice_by_round"].append({"label": label, "round": k, "patients": len(d), "mean": float(np.mean(d))})

    # extra runs against the original run of the same model and round: the retraining check (a repeat, same
    # trainer) and, apart, runs trained for another number of epochs (exploratory)
    S["retraining"], S["other_training"] = [], []
    study_trainer = info["study"]["trainer"]
    for r in info["runs"]:
        if r["main"] or not scores.get(r["run"]):
            continue
        run, model = r["run"], r["model"]
        same = r.get("trainers", [study_trainer]) == [study_trainer]
        original = scores.get(model, {})
        for k in r["rounds_scored"]:
            if k not in runs[model]["rounds_scored"]:
                notes.append(f"{run}, Round {k}: the original {model} model's Round {k} is not scored yet.")
                continue
            for scan in (SCANS if model == "Mixed" else (model,)):
                ps = sorted(c for c, s in scores[run].items() if s["round"] == k and s["modality"] == scan)
                if not ps:
                    continue
                o = np.array([original[c]["dice"] for c in ps])
                n = np.array([scores[run][c]["dice"] for c in ps])
                row = {"run": run, "model": model, "round": k, "scan": scan, "patients": len(ps),
                       "training": training_text(r.get("trainers", [study_trainer])),
                       "original_mean": float(o.mean()), "run_mean": float(n.mean()),
                       "change": float(n.mean() - o.mean()), "mean_patient_change": float(np.abs(n - o).mean())}
                partner = scores.get(scan if model == "Mixed" else "Mixed", {})
                if all(c in partner for c in ps):           # the round's comparison, with the original and this run
                    q = np.array([partner[c]["dice"] for c in ps])
                    row["difference_original"] = float((o - q).mean() if model == "Mixed" else (q - o).mean())
                    row["difference_run"] = float((n - q).mean() if model == "Mixed" else (q - n).mean())
                S["retraining" if same else "other_training"].append(row)

    # failures by scan type, MRI sequence, bleed type and bleed size (exploratory)
    volume = {c: int(log[c]["Mask Voxels"]) * float(log[c]["True Voxel Volume (mm3)"]) / 1000 for c in log}
    cuts = size_cuts(list(volume.values()))
    size_label = {"small": f"Smallest third (below {cuts[0]:.2g} mL)",
                  "medium": f"Middle third ({cuts[0]:.2g} to {cuts[1]:.2g} mL)",
                  "large": f"Largest third ({cuts[1]:.2g} mL or more)"}
    factors = [("Scan type", lambda c: log[c]["Modality"], ["CT", "MRI"])]
    if details:
        factors.append(("MRI sequence", lambda c: details[c]["Sequence Group"] if log[c]["Modality"] == "MRI" else None,
                        ["GRE", "SWI", "Other MRI"]))
        factors.append(("Bleed type", lambda c: details[c]["Bleed Group"], ["HI", "PH", "Other"]))
    factors.append(("Bleed size", lambda c: size_label[size_group(volume[c], cuts)],
                    [size_label[k] for k in ("small", "medium", "large")]))
    mixed = scores.get("Mixed", {})
    S["failures"], S["bleed_size_cuts_ml"] = [], list(cuts)
    for factor, key, preferred in factors:
        values = [key(c) for c in log]
        levels = [v for v in preferred if v in values] + sorted({v for v in values if v and v not in preferred})
        for level in levels:
            ps = [c for c in log if key(c) == level]
            dm = [mixed[c]["dice"] for c in ps if c in mixed]
            dsingle = [scores[log[c]["Modality"]][c]["dice"] for c in ps if c in scores.get(log[c]["Modality"], {})]
            S["failures"].append({"factor": factor, "group": level, "patients": len(ps),
                                  "mixed_scored": len(dm), "mixed_failures": int(sum(d < failure for d in dm)),
                                  "single_scored": len(dsingle),
                                  "single_failures": int(sum(d < failure for d in dsingle))})

    # volume agreement (exploratory)
    S["volume_agreement"], plots = [], []
    for label, run, scan in (("Mixed model, CT patients", "Mixed", "CT"), ("CT model", "CT", "CT"),
                             ("Mixed model, MRI patients", "Mixed", "MRI"), ("MRI model", "MRI", "MRI")):
        rows = [s for s in scores.get(run, {}).values() if s["modality"] == scan]
        if not rows:
            continue
        model_ml = np.array([s["model_ml"] for s in rows])
        mask_ml = np.array([s["mask_ml"] for s in rows])
        S["volume_agreement"].append({"label": label, "run": run, "scan": scan,
                                      "rounds": rounds_text(runs[run]["rounds_scored"], n_folds),
                                      **log_bland_altman(model_ml, mask_ml)})
        plots.append((label, run, model_ml, mask_ml, S["volume_agreement"][-1]))
    empty_masks = sum(1 for c in log if int(log[c]["Mask Voxels"]) == 0)
    if empty_masks:
        notes.append(f"{empty_masks} patients have an empty mask (no bleed drawn): Dice is 1 if the model also marks "
                     "nothing, else 0; they are not on the volume plots.")
    S["notes"] = notes
    return S, paired, plots


# ---- the report ----

def extra_run_rows(rows, with_training=False):
    """Table rows for runs compared with the original run of their model and round (sections 4 and 7)."""
    out = []
    for r in rows:
        dd = f"{r['difference_original']:+.3f}, {r['difference_run']:+.3f}" if "difference_run" in r else "pending"
        training = f" {r['training']} |" if with_training else ""
        out.append(f"| {r['run']} ({r['scan']} patients) |{training} {r['round']} | {r['patients']} | "
                   f"{r['original_mean']:.3f} | {r['run_mean']:.3f} | {r['change']:+.3f} | "
                   f"{r['mean_patient_change']:.3f} | {dd} |")
    return out


def share(k, n):
    return "pending" if n == 0 else f"{k} of {n} ({100 * k / n:.0f}%)"


def code_version():
    h = hashlib.sha256()
    for p in sorted(list((C.CODE_ROOT / "config").glob("*")) + C.step_scripts()):
        h.update(p.relative_to(C.CODE_ROOT).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    text = f"code fingerprint {h.hexdigest()[:12]}"
    try:
        git = lambda *a: subprocess.run(["git", "-C", str(C.CODE_ROOT), *a], capture_output=True, text=True,
                                        check=True).stdout.strip()
        changes = git("status", "--porcelain", "--untracked-files=no")
        text = f"git {git('rev-parse', '--short=12', 'HEAD')}{' with local changes' if changes else ''}, " + text
    except Exception:
        pass
    return text


def report(S, figures):
    st, eq = S["settings"], S["equivalence"]
    m, ci = st["margin"], f"{st['confidence']:.0%} CI"
    fail = f"below {st['failure_dice']:g}"
    L = ["# Results Report", "",
         f"Generated by `ESCAPE-NA1 HT CODE/src/evaluate/08-statistics.py` on {S['generated']} ({S['code']}). "
         "Do not edit by hand. Summary numbers only: the per-patient scores (with Case IDs) are in "
         "`Per-Patient Metrics.csv` and `Paired Differences.csv`.", "",
         f"Settings (`config/study.ini`): margin ±{m:g}; {ci}: percentile bootstrap, {st['bootstrap_resamples']:,} "
         f"resamples of patients (seed {st['bootstrap_seed']}); failure = Dice {fail}; every model trained with "
         f"`{st['trainer']}` (`{st['configuration']}`), scored with `{st['checkpoint']}`.", "",
         "## Answer", ""]
    if S["answer"] == "Pending":
        L.append("Pending: " + "; ".join(f"the {s} comparison waits for {eq[s]['waiting_for']}"
                                         for s in SCANS if eq[s]["status"] == "pending") + ".")
    else:
        L.append(f"**{S['answer']}**: the Mixed model is **{eq['CT']['verdict']}** on CT and "
                 f"**{eq['MRI']['verdict']}** on MRI (margin ±{m:g}).")
    L += ["", "## 1. Equivalence test", "",
          "For each patient: the Mixed model's Dice minus the Dice of the matching single-scan model (CT model for CT "
          "patients, MRI model for MRI patients). The interval comes from resampling patients (bootstrap) and is read "
          "with Table 1 of the proposal.", "",
          f"| Scan type | Patients | Mixed model mean Dice | Single-scan model mean Dice | Mean difference | {ci} | Verdict |",
          "|---|---|---|---|---|---|---|"]
    for s in SCANS:
        e = eq[s]
        if e["status"] == "done":
            L.append(f"| {s} | {e['patients']} | {e['mixed_mean_dice']:.3f} | {e['single_mean_dice']:.3f} | "
                     f"{e['mean_difference']:+.3f} | {e['ci_low']:+.3f} to {e['ci_high']:+.3f} | **{e['verdict']}** |")
        else:
            L.append(f"| {s} | | | | | | pending |")
    done = [s for s in SCANS if eq[s]["status"] == "done"]
    if done:
        L += ["", "The interval would count as Equivalent for any margin above: " +
              "; ".join(f"{s} {eq[s]['smallest_equivalence_margin']:.3f}" for s in done) + ".", "",
              "Cross-check, paired t-test instead of the bootstrap: " +
              "; ".join(f"{s} {ci} {eq[s]['t_ci_low']:+.3f} to {eq[s]['t_ci_high']:+.3f}, two one-sided tests "
                        f"p = {eq[s]['tost_p']:.3g}" for s in done) + "."]
    L += ["", "## 2. Other margins", "", "| Margin | CT | MRI | One model enough? |", "|---|---|---|---|"]
    for row in S["other_margins"]:
        tag = " (the study's)" if row["margin"] == m else ""
        L.append(f"| ±{row['margin']:g}{tag} | {row['CT']} | {row['MRI']} | {row['answer']} |")

    L += ["", "## 3. Test Dice of each model", "",
          "Each patient is scored by the model of the round that held them out. Dice 0 = no overlap with the "
          "radiologist's outline (a missed bleed).", "",
          f"| Model | Rounds | Patients | Mean | SD | Median (IQR) | Dice 0 | Dice {fail} |",
          "|---|---|---|---|---|---|---|---|"]
    for t in S["test_dice"]:
        L.append(f"| {t['label']} | {t['rounds']} | {t['patients']} | {t['mean']:.3f} | {t['sd']:.3f} | "
                 f"{t['median']:.3f} ({t['q1']:.3f} to {t['q3']:.3f}) | {t['dice_0']} | {t['failures']} |")
    n_folds = st["rounds"]
    L += ["", "Mean Dice by round (patients):", "",
          "| Model | " + " | ".join(f"Round {k}" for k in range(1, n_folds + 1)) + " |",
          "|---|" + "---|" * n_folds]
    for t in S["test_dice"]:
        cells = {r["round"]: f"{r['mean']:.3f} ({r['patients']})" for r in S["test_dice_by_round"] if r["label"] == t["label"]}
        L.append(f"| {t['label']} | " + " | ".join(cells.get(k, "-") for k in range(1, n_folds + 1)) + " |")

    L += ["", "## 4. Retraining check", ""]
    if not S["retraining"]:
        L.append("No repeat run yet: a second training of one round with a different random start, predicted into "
                 "`predictions/<model>-<name>/` (for example `predictions/Mixed-repeat/round_1/`).")
    else:
        L += ["The same model and round trained a second time with a different random start, on the same test "
              "patients. Last column: that round's mean difference, Mixed minus single-scan model, with the original "
              "training and with the repeat.", "",
              "| Run | Round | Patients | Original mean Dice | Repeat mean Dice | Change | Mean change per patient | "
              "Mean difference: original, repeat |", "|---|---|---|---|---|---|---|---|"]
        L += extra_run_rows(S["retraining"])

    L += ["", f"## 5. Failures (Dice {fail}), exploratory", "",
          "Patterns, not proof of cause. Mixed model: all its patients in the group; single-scan model: the group's "
          "patients scored by the CT model (CT) or the MRI model (MRI).", "",
          f"| Factor | Group | Patients | Mixed model: Dice {fail} | Single-scan model: Dice {fail} |",
          "|---|---|---|---|---|"]
    for f in S["failures"]:
        L.append(f"| {f['factor']} | {f['group']} | {f['patients']} | {share(f['mixed_failures'], f['mixed_scored'])} | "
                 f"{share(f['single_failures'], f['single_scored'])} |")

    L += ["", "## 6. Bleed volume against the radiologist's (Bland-Altman, log scale), exploratory", "",
          "Ratio = model's volume ÷ radiologist's volume (1 = the same). Average = geometric mean ratio; 95% limits of "
          "agreement = the range holding about 95% of patients' ratios. Patients with no bleed predicted have no ratio "
          "and are counted apart.", "",
          "| Model | Rounds | Patients on the plot | No bleed predicted | Average ratio | 95% limits of agreement |",
          "|---|---|---|---|---|---|"]
    for v in S["volume_agreement"]:
        lim = "-" if v["ratio"] is None else f"{v['loa_low']:.2f} to {v['loa_high']:.2f}"
        avg = "-" if v["ratio"] is None else f"{v['ratio']:.2f}"
        L.append(f"| {v['label']} | {v['rounds']} | {v['patients']} | {v['no_bleed_predicted']} | {avg} | {lim} |")

    L += ["", "## 7. Longer training, exploratory", ""]
    if not S["other_training"]:
        L.append("No run with another number of epochs yet (`studies/mixed-vs-specialists/slurm/06-longer.sbatch`: Mixed, Round 1, 1000 epochs, "
                 "predicted into `predictions/Mixed-1000epochs/round_1/`).")
    else:
        L += ["The same model and round trained from scratch for another number of epochs, on the same test patients; "
              "outside the study's comparison, which keeps 250 epochs for all three models. Read each change against "
              "the retraining check (section 4): a change much larger than the repeat's is likely due to the training "
              "length, not chance. Last column: that round's mean difference, Mixed minus single-scan model, with the "
              "original training and with this one.", "",
              "| Run | Training | Round | Patients | Original mean Dice | This run's mean Dice | Change | "
              "Mean change per patient | Mean difference: original, this run |", "|---|---|---|---|---|---|---|---|---|"]
        L += extra_run_rows(S["other_training"], with_training=True)

    L += ["", "## Runs scored", "", "| Run | Rounds scored | Predictions | Not finished | Left out |", "|---|---|---|---|---|"]
    for name, r in S["runs"].items():
        left = "; ".join(f"Round {k}: {why}" for k, why in r["rounds_left_out"].items()) or "-"
        L.append(f"| {name} | {rounds_text(r['rounds_scored'], n_folds)} | {r['predictions']} | "
                 f"{', '.join(str(k) for k in r['rounds_missing']) or '-'} | {left} |")
    if S["notes"]:
        L += ["", "## Notes", ""] + [f"- {n}" for n in S["notes"]]
    L += ["", "## Files", "",
          "- `Results Report.md` (this file) and `Summary.json`: summary numbers only.",
          "- `Per-Patient Metrics.csv` (step 7) and `Paired Differences.csv`: one row per patient, with Case IDs. "
          "Keep them on ARC and the office PC; never in git."]
    if figures:
        L.append("- `figures/`: " + ", ".join(f"`{f}`" for f in figures) + ".")
    return "\n".join(L) + "\n"


# ---- the figures (kept on ARC and the PC; never sent to W&B) ----

INK, INK2, MUTED, GRID, AXIS, SURFACE, ZONE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb", "#f0efec"
BLUE, ORANGE = "#2a78d6", "#eb6834"                 # Mixed model, single-scan model


def make_figures(S, paired, plots, folder):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter
    except ImportError:
        S["notes"].append("matplotlib is not installed: no figures.")
        return []
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                         "text.color": INK, "axes.labelcolor": INK2, "figure.facecolor": SURFACE})

    def style(ax):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
            ax.spines[side].set_linewidth(0.8)
        ax.tick_params(colors=AXIS, labelcolor=INK2, length=3)
        ax.grid(True, color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)

    folder.mkdir(parents=True, exist_ok=True)
    for name in FIGURES:                                # never leave a figure from an earlier run
        (folder / name).unlink(missing_ok=True)
    made, eq, m = [], S["equivalence"], S["settings"]["margin"]
    done = [s for s in SCANS if eq[s]["status"] == "done"]

    if done:                                            # the equivalence test, as an interval chart
        fig, ax = plt.subplots(figsize=(7.2, 1.2 + 0.7 * len(done)))
        style(ax)
        ax.grid(False, axis="y")
        reach = max([m * 1.6] + [abs(eq[s][k]) * 1.25 for s in done for k in ("ci_low", "ci_high")])
        ax.axvspan(-m, m, color=ZONE, zorder=0)
        ax.axvline(0, color=AXIS, linewidth=0.8, zorder=1)
        ax.text(0, len(done) - 0.35, f"equivalence zone ±{m:g}", ha="center", va="bottom", color=MUTED, fontsize=8,
                bbox={"facecolor": ZONE, "edgecolor": "none", "pad": 1.5}, zorder=2)
        for i, s in enumerate(reversed(done)):
            e = eq[s]
            ax.plot([e["ci_low"], e["ci_high"]], [i, i], color=BLUE, linewidth=2, solid_capstyle="round", zorder=2)
            ax.scatter([e["mean_difference"]], [i], s=60, color=BLUE, edgecolors=SURFACE, linewidths=1.5, zorder=3)
            ax.text(1.02, i, f"{e['mean_difference']:+.3f} ({e['ci_low']:+.3f} to {e['ci_high']:+.3f})  {e['verdict']}",
                    transform=ax.get_yaxis_transform(), va="center", color=INK, fontsize=9)
        ax.set_yticks(range(len(done)), [f"{s} patients (n = {eq[s]['patients']})" for s in reversed(done)])
        ax.set_ylim(-0.6, len(done) - 0.1)
        ax.set_xlim(-reach, reach)
        ax.set_xlabel(f"Mean Dice difference, Mixed model minus single-scan model ({S['settings']['confidence']:.0%} CI)")
        ax.set_title("Equivalence test", loc="left", color=INK)
        fig.savefig(folder / FIGURES[0], dpi=200, bbox_inches="tight")
        plt.close(fig)
        made.append(FIGURES[0])

    if done:                                            # each patient's two Dice scores
        fig, axes = plt.subplots(1, len(done), figsize=(3.8 * len(done), 3.9), squeeze=False)
        for ax, s in zip(axes[0], done):
            style(ax)
            rows = [r for r in paired if r["Modality"] == s]
            x = [float(r["Single-Scan Dice"]) for r in rows]
            y = [float(r["Mixed Dice"]) for r in rows]
            ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, zorder=1)
            ax.scatter(x, y, s=24, color=BLUE, alpha=0.8, edgecolors=SURFACE, linewidths=0.8, zorder=2)
            ax.text(0.03, 0.97, "Mixed model better", transform=ax.transAxes, va="top", color=MUTED, fontsize=8)
            ax.text(0.97, 0.03, f"{s} model better", transform=ax.transAxes, ha="right", color=MUTED, fontsize=8)
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(-0.03, 1.03)
            ax.set_aspect("equal")
            ax.set_xlabel(f"{s} model Dice")
            ax.set_ylabel("Mixed model Dice")
            ax.set_title(f"{s} patients (n = {len(rows)})", loc="left", color=INK)
        fig.tight_layout()
        fig.savefig(folder / FIGURES[1], dpi=200, bbox_inches="tight")
        plt.close(fig)
        made.append(FIGURES[1])

    if plots:                                           # volume agreement, log scales
        fig, axes = plt.subplots(2, 2, figsize=(8.4, 7.2), squeeze=False)
        spots = {"Mixed model, CT patients": (0, 0), "CT model": (0, 1), "Mixed model, MRI patients": (1, 0),
                 "MRI model": (1, 1)}
        ratios, means = [], []
        for _, _, a, b, _ in plots:
            k = (a > 0) & (b > 0)
            ratios += list(a[k] / b[k])
            means += list(np.sqrt(a[k] * b[k]))
        ylo, yhi = (min(ratios) / 1.6, max(ratios) * 1.6) if ratios else (0.1, 10)
        ylo, yhi = min(ylo, 0.5), max(yhi, 2)
        xlo, xhi = (min(means) / 1.6, max(means) * 1.6) if means else (0.01, 100)
        plain = FuncFormatter(lambda v, _: f"{v:g}")
        used = set()
        for label, run, a, b, v in plots:
            ax = axes[spots[label]]
            used.add(spots[label])
            style(ax)
            color = BLUE if run == "Mixed" else ORANGE
            k = (a > 0) & (b > 0)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.axhline(1, color=AXIS, linewidth=0.8)
            if v["ratio"] is not None:
                ax.scatter(np.sqrt(a[k] * b[k]), a[k] / b[k], s=18, color=color, alpha=0.75, edgecolors=SURFACE,
                           linewidths=0.6, zorder=2)
                for value, width, text in ((v["ratio"], 2, f"average {v['ratio']:.2f}"),
                                           (v["loa_high"], 1, f"upper {v['loa_high']:.2f}"),
                                           (v["loa_low"], 1, f"lower {v['loa_low']:.2f}")):
                    ax.axhline(value, color=color, linewidth=width, zorder=1)
                    ax.text(1.0, value, f" {text}", transform=ax.get_yaxis_transform(), va="center", color=INK2,
                            fontsize=8)
            else:
                ax.text(0.5, 0.5, "No bleed predicted for any patient", transform=ax.transAxes, ha="center",
                        color=MUTED)
            ax.set_xlim(xlo, xhi)
            ax.set_ylim(ylo, yhi)
            ticks = [t for t in (0.01, 0.03, 0.1, 0.25, 0.5, 1, 2, 4, 10, 30, 100) if ylo <= t <= yhi]
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_minor_locator(FixedLocator([]))
            ax.yaxis.set_major_formatter(plain)
            ax.xaxis.set_major_formatter(plain)
            ax.xaxis.set_minor_formatter(NullFormatter())
            missed = f"; {v['no_bleed_predicted']} with no bleed predicted (not shown)" if v["no_bleed_predicted"] else ""
            ax.set_title(label, loc="left", color=INK, pad=16)
            ax.text(0, 1.02, f"{v['patients']} patients{missed}", transform=ax.transAxes, color=MUTED, fontsize=8)
            ax.set_xlabel("Bleed volume, mean of model and radiologist (mL)")
            ax.set_ylabel("Model volume ÷ radiologist volume")
        for spot in ((0, 0), (0, 1), (1, 0), (1, 1)):
            if spot not in used:
                axes[spot].set_axis_off()
        fig.tight_layout(w_pad=3)
        fig.savefig(folder / FIGURES[2], dpi=200, bbox_inches="tight")
        plt.close(fig)
        made.append(FIGURES[2])
    return made


# ---- W&B: summary numbers and tables only ----

def failure_rows_for_wandb(failures):
    """The failure counts by group, for W&B. A group with fewer than 5 patients (in all, or scored so far by a model)
    is sent without numbers: a count over one or two patients would describe those patients."""
    rows = []
    for r in failures:
        if r["patients"] < SMALL_GROUP or 0 < r["mixed_scored"] < SMALL_GROUP or 0 < r["single_scored"] < SMALL_GROUP:
            rows.append([r["factor"], f"{r['group']} (fewer than {SMALL_GROUP} patients: not shown)",
                         None, None, None, None, None])
        else:
            rows.append([r["factor"], r["group"], r["patients"], r["mixed_scored"], r["mixed_failures"],
                         r["single_scored"], r["single_failures"]])
    return rows


def wandb_content(S):
    f = f"Dice below {S['settings']['failure_dice']:g}"
    eq = S["equivalence"]
    summary = {"answer": S["answer"], "complete": S["complete"]}
    for s in SCANS:
        e = eq[s]
        summary[f"{s}/verdict"] = e["status"] if e["status"] == "pending" else e["verdict"]
        if e["status"] == "done":
            for key in ("patients", "mixed_mean_dice", "single_mean_dice", "mean_difference", "ci_low", "ci_high",
                        "smallest_equivalence_margin", "t_ci_low", "t_ci_high", "tost_p"):
                summary[f"{s}/{key}"] = e[key]
    for t in S["test_dice"]:
        summary[f"test_dice/{t['label']}"] = t["mean"]
    tables = {
        "equivalence": (["Scan type", "Patients", "Mixed mean Dice", "Single-scan mean Dice", "Mean difference",
                         "CI low", "CI high", "Verdict"],
                        [[s, eq[s].get("patients"), eq[s].get("mixed_mean_dice"), eq[s].get("single_mean_dice"),
                          eq[s].get("mean_difference"), eq[s].get("ci_low"), eq[s].get("ci_high"),
                          eq[s].get("verdict", "pending")] for s in SCANS]),
        "other_margins": (["Margin", "CT", "MRI", "One model enough"],
                          [[r["margin"], r["CT"], r["MRI"], r["answer"]] for r in S["other_margins"]]),
        "test_dice": (["Model", "Rounds", "Patients", "Mean", "SD", "Median", "Q1", "Q3", "Dice 0", f],
                      [[t["label"], t["rounds"], t["patients"], t["mean"], t["sd"], t["median"], t["q1"], t["q3"],
                        t["dice_0"], t["failures"]] for t in S["test_dice"]]),
        "test_dice_by_round": (["Model", "Round", "Patients", "Mean Dice"],
                               [[r["label"], r["round"], r["patients"], r["mean"]] for r in S["test_dice_by_round"]]),
        "failures": (["Factor", "Group", "Patients", "Mixed scored", f"Mixed {f}", "Single-scan scored",
                      f"Single-scan {f}"],
                     failure_rows_for_wandb(S["failures"])),
        "volume_agreement": (["Model", "Rounds", "Patients on the plot", "No bleed predicted", "Average ratio",
                              "Limit low", "Limit high"],
                             [[v["label"], v["rounds"], v["patients"], v["no_bleed_predicted"], v["ratio"],
                               v["loa_low"], v["loa_high"]] for v in S["volume_agreement"]]),
    }
    for key in ("retraining", "other_training"):
        if not S[key]:
            continue
        tables[key] = (["Run", "Training", "Round", "Scan type", "Patients", "Original mean Dice", "This run's mean Dice",
                        "Change", "Mean change per patient"],
                       [[r["run"], r["training"], r["round"], r["scan"], r["patients"], r["original_mean"], r["run_mean"],
                         r["change"], r["mean_patient_change"]] for r in S[key]])
    return summary, tables


def log_to_wandb(S):
    if os.environ.get("WANDB_MODE", "").lower() == "disabled":
        return "W&B: off (WANDB_MODE=disabled)"
    try:
        import wandb
    except ImportError:
        return "W&B: not installed; the results files are complete without it"
    summary, tables = wandb_content(S)
    try:
        run = wandb.init(project=os.environ.get("WANDB_PROJECT") or "ESCAPE-NA1-HT",
                         entity=os.environ.get("WANDB_ENTITY") or None,
                         name=os.environ.get("WANDB_NAME") or ("evaluation" if S["complete"] else "evaluation-partial"),
                         group="evaluation", job_type="evaluation",
                         config={**S["settings"], "code": S["code"],
                                 "rounds_scored": {k: v["rounds_scored"] for k, v in S["runs"].items()}},
                         settings=wandb.Settings(console="off"))
        run.summary.update(summary)
        logs = {name: wandb.Table(columns=cols, data=rows) for name, (cols, rows) in tables.items()}
        bars = wandb.Table(columns=["Model", "Mean test Dice"],
                           data=[[t["label"], t["mean"]] for t in S["test_dice"] if t["run"] in MODELS])
        logs["mean_test_dice_chart"] = wandb.plot.bar(bars, "Model", "Mean test Dice", title="Mean test Dice")
        run.log(logs)
        name, url = run.name, run.url
        run.finish()
        return f"W&B: logged to run {name}" + (f" ({url})" if url else " (offline)")
    except Exception as e:
        return f"W&B: not logged ({type(e).__name__}: {e}); the results files are complete without it"


def main():
    ap = argparse.ArgumentParser(description="Step 8: the statistics, the Results Report and the W&B run")
    ap.add_argument("--no-wandb", action="store_true", help="do not send the summary numbers to W&B")
    args = ap.parse_args()
    cfg = C.load_config()
    inputs = env_folder("ENSF_INPUTS", str(env_folder("nnUNet_raw").parent))
    results = results_folder()
    tables = env_folder("ENSF_TABLES", str(inputs.parent / "tables"))

    log, info, scores, details, notes = read_all(results, inputs, tables)
    S, paired, plots = analyse(cfg, log, info, scores, details, notes)
    S["code"] = code_version()
    figures = make_figures(S, paired, plots, results / "figures")
    (results / "Results Report.md").write_text(report(S, figures), encoding="utf-8")
    (results / "Summary.json").write_text(json.dumps(S, indent=2) + "\n", encoding="utf-8")
    columns = ["Case ID", "Modality", "Round", "Mixed Dice", "Single-Scan Model", "Single-Scan Dice",
               "Difference (Mixed - Single)"]
    if paired:
        (results / "Paired Differences.csv").write_text(C.csv_text(paired, columns), encoding="utf-8")
    else:
        (results / "Paired Differences.csv").unlink(missing_ok=True)

    eq = S["equivalence"]
    print(f"Answer: {S['answer']}")
    for s in SCANS:
        e = eq[s]
        if e["status"] == "done":
            print(f"  {s}: {e['patients']} patients, mean difference {e['mean_difference']:+.3f}, "
                  f"{S['settings']['confidence']:.0%} CI {e['ci_low']:+.3f} to {e['ci_high']:+.3f}: {e['verdict']}")
        else:
            print(f"  {s}: pending, waits for {e['waiting_for']}")
    for t in S["test_dice"]:
        print(f"  {t['label']}: mean test Dice {t['mean']:.3f} ({t['patients']} patients; rounds: {t['rounds']})")
    for n in S["notes"]:
        print(f"Note: {n}")
    print(f"Wrote {results / 'Results Report.md'}, Summary.json" + (", Paired Differences.csv" if paired else "")
          + (f" and {len(figures)} figure{'s' if len(figures) > 1 else ''}" if figures else ""))
    print("W&B: skipped (--no-wandb)" if args.no_wandb else log_to_wandb(S))


if __name__ == "__main__":
    main()
