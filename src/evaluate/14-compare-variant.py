"""Step 14 - Compare a model variant with the study's model on the same test patients (on the cluster, CPU).

Run after step 7 has scored the variant's predictions; studies/resencl-fold1/slurm/09-evaluate-variant.sbatch runs both. Every patient the
variant predicted was also predicted by the study's model of the same round, trained on the same cases, so the
variant's Dice minus the study model's Dice is a paired difference: differences between patients cancel out.
Reported (summary numbers only, no Case IDs):
  1. Mean Dice of both models, the mean difference and its 90% confidence interval (10,000 bootstrap resamples of
     patients, as in step 8), for all patients and by scan type, MRI sequence, bleed type and bleed size (step 8's
     thirds, cut over all patients).
  2. Where the Dice is lost. 1 - Dice = missed / (drawn + predicted) + extra / (drawn + predicted), where missed are
     bleed voxels the model did not mark and extra are voxels it marked that are not bleed, so the lost Dice splits
     exactly into the two. Also failures (Dice below 0.5), Dice 0, and the predicted / drawn volume.
  3. The yardstick: how much a plain retraining changed the same patients' Dice (the study's repeat run,
     <model>-repeat, Round 1).
  4. The verdict. A clear gain is a mean gain of at least +0.02 with the whole interval above 0 (the retraining
     changed mean Dice by less than 0.01); only then is the variant worth training for the other rounds. Groups of
     at least 20 patients that lose more than 0.02 are named.

Usage (after 'source code/config/arc.env' and activating the venv):
    python 14-compare-variant.py [--run Mixed-ResEncL] [--report <file>]

Reads   $ENSF_RESULTS/Per-Patient Metrics.csv         the variant's scores (step 7 on the variant's predictions)
        $ENSF_STUDY_RESULTS/Per-Patient Metrics.csv   the study's scores: its model and the repeat run
        $ENSF_INPUTS/Export Log.csv                   every patient's bleed volume, for the size thirds
        $ENSF_TABLES/Cases.csv                        MRI sequence and bleed type (without it, those are skipped)
Writes  $ENSF_RESULTS/Variant Comparison Report.md    (or --report)
"""
import sys
sys.dont_write_bytecode = True
import argparse
import importlib.util
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # common.py
import common as C

CLEAR_GAIN = 0.02        # fixed before the variant's result is seen: well above the retraining change (below 0.01)
SMALL_GROUP = 20         # smaller groups are shown but never flagged: retraining alone moved a 6-patient group by 0.03
REPORT = "Variant Comparison Report.md"


def sibling(filename):
    """Another step's script, as a module (its name starts with a number, so it cannot be imported by name)."""
    spec = importlib.util.spec_from_file_location("step" + filename[:2], C.step_path(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STEP8 = sibling("08-statistics.py")     # step 8's bootstrap, interval and bleed-size thirds


def env_folder(var, default=None):
    value = os.environ.get(var) or default
    if not value:
        sys.exit(f"{var} is not set. Use studies/resencl-fold1/slurm/09-evaluate-variant.sbatch, which sets it.")
    return Path(value).expanduser().resolve()


def read_scores(path, run):
    """Case ID -> the numbers of one run's prediction, from a Per-Patient Metrics.csv (step 7)."""
    if not path.is_file():
        sys.exit(f"Not found: {path}. Run step 7 (src/evaluate/07-evaluate.py) first.")
    out = {}
    for r in C.read_csv(path):
        if r["Run"] == run:
            out[r["Case ID"]] = {"round": int(r["Round"]), "modality": r["Modality"], "dice": float(r["Dice"]),
                                 "mask": int(r["Mask Voxels"]), "pred": int(r["Predicted Voxels"]),
                                 "overlap": int(r["Overlap Voxels"])}
    return out


def lost(s):
    """(missed, extra): the two parts of one patient's 1 - Dice."""
    total = s["mask"] + s["pred"]
    if total == 0:
        return 0.0, 0.0
    return (s["mask"] - s["overlap"]) / total, (s["pred"] - s["overlap"]) / total


def model_numbers(scores, patients, failure):
    d = np.array([scores[c]["dice"] for c in patients])
    parts = np.array([lost(scores[c]) for c in patients])
    ratios = [scores[c]["pred"] / scores[c]["mask"] for c in patients if scores[c]["pred"] > 0 and scores[c]["mask"] > 0]
    return {"patients": len(patients), "mean": float(d.mean()), "lost": float(1 - d.mean()),
            "missed": float(parts[:, 0].mean()), "extra": float(parts[:, 1].mean()),
            "failures": int((d < failure).sum()), "dice_0": int((d == 0).sum()),
            "volume_ratio": float(np.median(ratios)) if ratios else None,
            "nothing_predicted": sum(1 for c in patients if scores[c]["pred"] == 0 and scores[c]["mask"] > 0)}


def compare(variant, original, patients, label, st):
    """The paired comparison on some patients: both means, the mean difference and its bootstrap interval."""
    diff = np.array([variant[c]["dice"] - original[c]["dice"] for c in patients])
    lo, hi = STEP8.percentile_interval(STEP8.bootstrap_means(diff, st["resamples"], st["seed"], label),
                                       st["confidence"])
    return {"patients": len(patients), "study": float(np.mean([original[c]["dice"] for c in patients])),
            "variant": float(np.mean([variant[c]["dice"] for c in patients])), "difference": float(diff.mean()),
            "ci_low": lo, "ci_high": hi, "better": int((diff > 0).sum()), "worse": int((diff < 0).sum())}


def verdict(row, clear, partial):
    gain, lo, hi = row["difference"], row["ci_low"], row["ci_high"]
    if lo > 0 and gain >= clear:
        return "Clear gain", (f"Mean Dice {gain:+.3f}, and the whole interval is above 0. "
                              + ("Worth training the other rounds with this variant." if partial
                                 else "Better than the study's model over all its rounds."))
    if hi < 0:
        return "Worse", f"Mean Dice {gain:+.3f}, and the whole interval is below 0."
    if lo > 0:
        return "Small gain", (f"Mean Dice {gain:+.3f}: above 0, but below the +{clear:.2f} that would be worth more "
                              "trainings.")
    return "No clear gain", f"Mean Dice {gain:+.3f}, and the interval ({lo:+.3f} to {hi:+.3f}) includes 0."


def rounds_text(rounds):
    return ("Round " if len(rounds) == 1 else "Rounds ") + ", ".join(str(k) for k in rounds)


def main():
    ap = argparse.ArgumentParser(description="Step 14: compare a model variant with the study's model")
    ap.add_argument("--run", default="Mixed-ResEncL", help="the variant's run in step 7's scores (default: %(default)s)")
    ap.add_argument("--against", default=None, help="the study's run to compare with (default: the variant's model)")
    ap.add_argument("--repeat", default=None, help="the study's repeat run, the yardstick (default: <model>-repeat)")
    ap.add_argument("--report", default=None, help=f"where to write the report (default: $ENSF_RESULTS/{REPORT})")
    args = ap.parse_args()

    cfg = C.load_config()
    a = cfg["analysis"]
    st = {"resamples": int(a["bootstrap_resamples"]), "confidence": float(a["confidence"]),
          "seed": cfg.getint("analysis", "bootstrap_seed", fallback=cfg.getint("folds", "seed"))}
    failure, n_folds = float(a["failure_dice"]), cfg.getint("folds", "n_folds")
    against = args.against or args.run.split("-")[0]
    repeat_run = args.repeat or f"{against}-repeat"
    results, study_results = env_folder("ENSF_RESULTS"), env_folder("ENSF_STUDY_RESULTS")
    inputs = env_folder("ENSF_INPUTS")
    tables = env_folder("ENSF_TABLES", str(inputs.parent / "tables"))
    report = Path(args.report).expanduser().resolve() if args.report else results / REPORT

    variant = read_scores(results / "Per-Patient Metrics.csv", args.run)
    original = read_scores(study_results / "Per-Patient Metrics.csv", against)
    repeat = read_scores(study_results / "Per-Patient Metrics.csv", repeat_run)
    if not variant:
        sys.exit(f"No scores for {args.run} in {results / 'Per-Patient Metrics.csv'}: did step 7 find "
                 f"predictions/{args.run}/?")
    patients = sorted(c for c in variant if c in original)
    if not patients:
        sys.exit(f"None of the {len(variant)} patients of {args.run} is scored for the study's {against} model")
    for c in patients:
        if variant[c]["round"] != original[c]["round"] or variant[c]["mask"] != original[c]["mask"]:
            sys.exit(f"{args.run} and {against} scored a patient in different rounds or against different masks")
    rounds = sorted({variant[c]["round"] for c in patients})
    label = f"variant {args.run} vs {against}"

    log = {r["Case ID"]: r for r in C.read_csv(inputs / "Export Log.csv")}
    volume = {c: int(log[c]["Mask Voxels"]) * float(log[c]["True Voxel Volume (mm3)"]) / 1000 for c in log}
    cuts = STEP8.size_cuts(list(volume.values()))
    size_label = {"small": f"Smallest third (below {cuts[0]:.2g} mL)",
                  "medium": f"Middle third ({cuts[0]:.2g} to {cuts[1]:.2g} mL)",
                  "large": f"Largest third ({cuts[1]:.2g} mL or more)"}
    notes, details = [], None
    if (tables / "Cases.csv").is_file():
        t = {r["Case ID"]: r for r in C.read_csv(tables / "Cases.csv")}
        if all(c in t and t[c]["Modality"] == log[c]["Modality"] for c in patients):
            details = t
        else:
            notes.append("Cases.csv does not match Export Log.csv, so the MRI sequence and bleed type are skipped.")
    else:
        notes.append(f"Cases.csv was not found in {tables}, so the MRI sequence and bleed type are skipped.")
    factors = [("Scan type", lambda c: log[c]["Modality"], ["CT", "MRI"])]
    if details:
        factors += [("MRI sequence", lambda c: details[c]["Sequence Group"] if log[c]["Modality"] == "MRI" else None,
                     ["GRE", "SWI", "Other MRI"]),
                    ("Bleed type", lambda c: details[c]["Bleed Group"], ["HI", "PH", "Other"])]
    factors.append(("Bleed size", lambda c: size_label[STEP8.size_group(volume[c], cuts)],
                    [size_label[k] for k in ("small", "medium", "large")]))

    # 1. mean Dice, overall and by group
    rows = [("All patients", "", compare(variant, original, patients, f"{label}: all", st))]
    for factor, key, preferred in factors:
        value = {c: key(c) for c in patients}
        found = set(value.values()) - {None, ""}
        for level in [v for v in preferred if v in found] + sorted(found - set(preferred)):
            ps = [c for c in patients if value[c] == level]
            rows.append((level, factor, compare(variant, original, ps, f"{label}: {factor}: {level}", st)))
    word, sentence = verdict(rows[0][2], CLEAR_GAIN, len(rounds) < n_folds)
    flagged = [f"{level} ({r['difference']:+.3f})" for level, factor, r in rows[1:]
               if r["patients"] >= SMALL_GROUP and r["difference"] < -CLEAR_GAIN]

    # 2. where the Dice is lost, by scan type
    scans = [("All", patients)] + [(s, [c for c in patients if log[c]["Modality"] == s]) for s in ("CT", "MRI")]
    scans = [(s, ps) for s, ps in scans if ps]
    numbers = {s: (model_numbers(original, ps, failure), model_numbers(variant, ps, failure)) for s, ps in scans}

    # 3. the yardstick: the repeat run against the same study model
    yard = []
    rp = sorted(c for c in repeat if c in original and repeat[c]["round"] == original[c]["round"])
    for s in ("All", "CT", "MRI"):
        ps = [c for c in rp if s == "All" or log[c]["Modality"] == s]
        if not ps:
            continue
        r_change = np.array([repeat[c]["dice"] - original[c]["dice"] for c in ps])
        both = [c for c in ps if c in variant]
        v_change = np.array([variant[c]["dice"] - original[c]["dice"] for c in both])
        yard.append({"scan": s, "patients": len(ps), "repeat_change": float(r_change.mean()),
                     "repeat_per_patient": float(np.abs(r_change).mean()), "variant_patients": len(both),
                     "variant_change": float(v_change.mean()) if both else None,
                     "variant_per_patient": float(np.abs(v_change).mean()) if both else None})

    # 4. the report
    trainers = []
    runs_file = results / "Evaluated Runs.json"
    if runs_file.is_file():
        for r in json.loads(runs_file.read_text(encoding="utf-8")).get("runs", []):
            if r.get("run") == args.run:
                trainers = r.get("trainers", [])
    ci = f"{st['confidence'] * 100:.0f}% interval"
    when = time.strftime("%Y-%m-%d %H:%M %Z") + f" on {platform.node()}" + (
        f" (Slurm job {os.environ['SLURM_JOB_ID']})" if os.environ.get("SLURM_JOB_ID") else "")
    L = [f"# Variant Comparison Report: {args.run}", "",
         "Generated by `src/evaluate/14-compare-variant.py`. Summary numbers only (no Case IDs). Do not edit by hand.", "",
         f"- When: {when}",
         f"- Variant: `{args.run}`, {rounds_text(rounds)}" + (f", trainer {', '.join(trainers)}" if trainers else "")
         + f"; scores from `{results / 'Per-Patient Metrics.csv'}`.",
         f"- Compared with the study's `{against}` model on the same {len(patients)} test patients: same rounds, so "
         "both models were trained on the same cases"
         + (f" ({len(variant) - len(patients)} patients of the variant have no study score and are left out)."
            if len(variant) > len(patients) else "."),
         f"- Settings (`config/study.ini`): {ci}: percentile bootstrap, {st['resamples']:,} resamples of patients "
         f"(seed {st['seed']}); failure = Dice below {failure:g}; a clear gain is at least +{CLEAR_GAIN:.2f} with "
         "the whole interval above 0.", "",
         "## Verdict", "",
         f"**{word}.** {sentence}" + (f" Worse by more than {CLEAR_GAIN:.2f} in (groups of {SMALL_GROUP} or more patients): {', '.join(flagged)}." if flagged
                                      else ""), "",
         "## Mean Dice", "",
         "Difference = variant minus study model, patient by patient; better / worse = patients whose Dice rose / fell.",
         "", f"| Group | Patients | Study model | Variant | Difference | {ci} | Better / worse |",
         "|---|---|---|---|---|---|---|"]
    last = None
    for level, factor, r in rows:
        if factor != last and factor:
            L.append(f"| *{factor}* | | | | | | |")
        last = factor
        L.append(f"| {level} | {r['patients']} | {r['study']:.3f} | {r['variant']:.3f} | {r['difference']:+.3f} | "
                 f"{r['ci_low']:+.3f} to {r['ci_high']:+.3f} | {r['better']} / {r['worse']} |")

    def cell(v, kind, n):
        if v is None:
            return "-"
        return {"dice": f"{v:.3f}", "count": f"{v} of {n}", "ratio": f"{v:.2f}"}[kind]

    L += ["", "## Where the Dice is lost", "",
          "Lost Dice = 1 - Dice = bleed voxels missed + extra voxels marked (each divided by drawn + predicted "
          "voxels), averaged over patients.", "",
          "| | " + " | ".join(f"{s}: study | {s}: variant" for s, _ in scans) + " |",
          "|---|" + "---|---|" * len(scans)]
    for label_, key, kind in (("Lost Dice (1 - mean Dice)", "lost", "dice"), ("of which: bleed voxels missed", "missed", "dice"),
                              ("of which: extra voxels marked", "extra", "dice"),
                              (f"Failures (Dice below {failure:g})", "failures", "count"),
                              ("Dice 0 (bleed missed entirely)", "dice_0", "count"),
                              ("No bleed predicted at all", "nothing_predicted", "count"),
                              ("Predicted / drawn volume (median)", "volume_ratio", "ratio")):
        L.append(f"| {label_} | " + " | ".join(f"{cell(o[key], kind, o['patients'])} | {cell(v[key], kind, v['patients'])}"
                                              for o, v in (numbers[s] for s, _ in scans)) + " |")
    L += ["", "## Yardstick: a plain retraining of the study's model", ""]
    if yard:
        L += [f"`{repeat_run}` is the study's model trained a second time from a different random start, with "
              "nothing else changed. A variant's change should be well beyond it.", "",
              f"| Scan type | Patients | {repeat_run}: change in mean Dice | mean change per patient | "
              f"{args.run}: change in mean Dice | mean change per patient |", "|---|---|---|---|---|---|"]
        for y in yard:
            v = (f"{y['variant_change']:+.3f} | {y['variant_per_patient']:.3f}" if y["variant_patients"] == y["patients"]
                 else "- | -")
            L.append(f"| {y['scan']} | {y['patients']} | {y['repeat_change']:+.3f} | {y['repeat_per_patient']:.3f} | {v} |")
    else:
        L.append(f"No `{repeat_run}` run in `{study_results / 'Per-Patient Metrics.csv'}`.")
    if notes:
        L += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    L += ["", "## Files", "",
          f"- `{report.name}` (this file): summary numbers only.",
          "- `Per-Patient Metrics.csv` and `Evaluated Runs.json` (step 7) in the same folder: the variant's "
          "scores, with Case IDs (never put them in git).", ""]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(L), encoding="utf-8")

    print(f"{args.run} vs the study's {against}, {rounds_text(rounds)}, {len(patients)} patients")
    for level, factor, r in rows:
        if factor in ("", "Scan type"):
            print(f"  {level:<14} study {r['study']:.3f}  variant {r['variant']:.3f}  difference {r['difference']:+.3f} "
                  f"({ci} {r['ci_low']:+.3f} to {r['ci_high']:+.3f})")
    for y in yard:
        if y["scan"] == "All":
            print(f"  Yardstick: {repeat_run} changed mean Dice by {y['repeat_change']:+.3f} on its {y['patients']} patients")
    print(f"VERDICT: {word}. {sentence}" + (f" Worse in: {', '.join(flagged)}." if flagged else ""))
    print(f"Wrote {report}")


if __name__ == "__main__":
    main()
