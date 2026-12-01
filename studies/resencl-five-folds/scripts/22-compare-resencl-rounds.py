"""Step 22 - ResEnc L against the default nnU-Net over all 5 rounds (on the cluster, CPU; exploratory).

Implements "ResEnc L Five-Round Plan.md" (16 November 2026), fixed before any Rounds 2-5 result of ResEnc L existed.
Main analysis: Rounds 2-5, which played no part in choosing ResEnc L; then all 5 rounds, labelled as including
Round 1. Run after step 7 (src/evaluate/07-evaluate.py, unchanged) has scored ResEnc L's predictions;
studies/resencl-five-folds/slurm/22-evaluate-resencl-rounds.sbatch does both. Reused, not rewritten: step 21's metrics and paired comparison
(which use step 14's compare, step 8's bootstrap and step 19's spots); new here: the round handling, the
hospital-level bootstrap and the report.

Usage (after 'source code/config/arc.env' and activating the venv; the job script sets the folders):
    python 22-compare-resencl-rounds.py --check-reproduction <Per-Patient Metrics.csv holding Mixed-ResEncL>
           [--expect all=+0.015,+0.005,+0.026 --expect CT=+0.016 --expect MRI=+0.015]
    python 22-compare-resencl-rounds.py --evaluate [--workers 8]

Reads   $ENSF_STUDY_RESULTS/Per-Patient Metrics.csv, Summary.json    Mixed (Rounds 1-5), Mixed-repeat (Round 1); cuts
        $ENSF_STUDY_PREDICTIONS/Mixed/round_<k>/, Mixed-repeat/round_1/
        $ENSF_RESULTS/Per-Patient Metrics.csv                        Mixed-ResEncL (step 7)
        $ENSF_PREDICTIONS/Mixed-ResEncL/round_<k>/
        $ENSF_INPUTS (Export Log.csv, masks, splits), $ENSF_TABLES/Cases.csv, the models' folders (training records)
Writes  $ENSF_RESULTS/ResEnc L Five-Round Report.md, ResEnc L Five-Round Summary.json. Summary numbers only.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import importlib.util
import json
import os
import platform
import re
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))   # common.py
import common as C


def sibling(filename):
    """Another step's script, as a module (its name starts with a number, so it cannot be imported by name)."""
    spec = importlib.util.spec_from_file_location("step" + filename[:2], C.step_path(filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module      # so its functions can be sent to worker processes
    spec.loader.exec_module(module)
    return module


STEP21 = sibling("21-compare-architectures.py")
STEP14, STEP8 = STEP21.STEP14, STEP21.STEP8
SPOT_BINS = STEP21.SPOT_BINS
METRICS, METRIC, LOST_PARTS = STEP21.METRICS, STEP21.METRIC, STEP21.LOST_PARTS
NET, REF = "Mixed-ResEncL", "Mixed"
NOISE = STEP21.NOISE                                  # ("Mixed-repeat", "Mixed"), Round 1 only
SETS = {"rounds 2-5": [2, 3, 4, 5], "rounds 1-5": [1, 2, 3, 4, 5]}
SET_TITLE = {"rounds 2-5": "Main analysis: Rounds 2–5 (not used to choose ResEnc L)",
             "rounds 1-5": "All 5 rounds (includes Round 1, where ResEnc L was chosen)"}
REPORT = "ResEnc L Five-Round Report.md"
SUMMARY = "ResEnc L Five-Round Summary.json"
EXPECTED_REPRODUCTION = STEP21.EXPECTED_REPRODUCTION  # all +0.015 (+0.005 to +0.026), CT +0.016, MRI +0.015
NAME = {NET: "ResEnc L", REF: "Default nnU-Net", NOISE[0]: "Default retrained"}


# ---- the hospital-level bootstrap (new) ----

def hospital_bootstrap(diff, hospital, resamples, seed, label, confidence):
    """Cluster bootstrap of the mean patient difference: hospitals drawn with replacement (as many as there are),
    all patients of each drawn hospital pooled, statistic = mean difference of the pool. diff: case -> difference;
    hospital: case -> hospital. None with fewer than 2 hospitals."""
    cases = sorted(diff)
    hosp = sorted({hospital[c] for c in cases})
    if len(hosp) < 2:
        return None
    sums = np.array([sum(diff[c] for c in cases if hospital[c] == h) for h in hosp], dtype=float)
    counts = np.array([sum(1 for c in cases if hospital[c] == h) for h in hosp], dtype=float)
    rng = np.random.default_rng([seed, zlib.crc32(label.encode())])      # step 8's seeding and block draws
    means = np.empty(resamples)
    for start in range(0, resamples, 1000):
        idx = rng.integers(0, len(hosp), size=(min(1000, resamples - start), len(hosp)))
        means[start:start + len(idx)] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = STEP8.percentile_interval(means, confidence)
    return {"hospitals": len(hosp), "patients": len(cases), "smallest": int(counts.min()), "largest": int(counts.max()),
            "mean_difference": float(np.mean([diff[c] for c in cases])), "ci_low": float(lo), "ci_high": float(hi)}


# ---- the reproduction check, Round 1 only ----

def check_reproduction(scores_file, expect):
    """ResEnc L minus default at 250 epochs on Round 1's patients, with step 14's compare and labels."""
    cfg = C.load_config()
    st = STEP21.settings(cfg)
    study = STEP21.env_folder("ENSF_STUDY_RESULTS")
    inputs = STEP21.env_folder("ENSF_INPUTS")
    variant = {c: v for c, v in STEP14.read_scores(Path(scores_file), NET).items() if v["round"] == 1}
    original = {c: v for c, v in STEP14.read_scores(study / "Per-Patient Metrics.csv", REF).items() if v["round"] == 1}
    patients = sorted(c for c in variant if c in original)
    if not patients:
        print(f"No Round 1 patients of {NET} and {REF} in the scores")
        print("REPRODUCTION CHECK FAILED: stop, nothing is evaluated")
        return False
    log = {r["Case ID"]: r for r in C.read_csv(inputs / "Export Log.csv")}
    label = f"variant {NET} vs {REF}"
    rows = {"all": STEP14.compare(variant, original, patients, f"{label}: all", st)}
    for scan in ("CT", "MRI"):
        ps = [c for c in patients if log[c]["Modality"] == scan]
        rows[scan] = STEP14.compare(variant, original, ps, f"{label}: Scan type: {scan}", st)
    got = {"all": tuple(f"{rows['all'][k]:+.3f}" for k in ("difference", "ci_low", "ci_high")),
           "CT": (f"{rows['CT']['difference']:+.3f}",), "MRI": (f"{rows['MRI']['difference']:+.3f}",)}
    ok = True
    print(f"Reproduction check: ResEnc L minus default, 250 epochs, Round 1 only, from {Path(scores_file).name} "
          f"({len(patients)} patients)")
    for key in ("all", "CT", "MRI"):
        same = got[key] == tuple(expect[key])
        ok &= same
        extra = f"  (90% interval {rows[key]['ci_low']:+.3f} to {rows[key]['ci_high']:+.3f})" if key != "all" else ""
        print(f"  {key:<4} expected {', '.join(expect[key]):<24} got {', '.join(got[key]):<24} "
              f"{'MATCH' if same else 'DIFFERENT'}{extra}")
    print("REPRODUCTION CHECK " + ("PASSED" if ok else "FAILED: stop, nothing is evaluated"))
    return ok


# ---- training records per round ----

def training_record(root, models, dataset, info):
    fold = (root / models / dataset / f"{info['trainer']}__{info.get('plans') or 'nnUNetPlans'}__"
            f"{info.get('configuration', '3d_fullres')}" / f"fold_{info['nnunet_fold']}")
    records = []
    if (fold / "ensf_runs.jsonl").is_file():
        records = [json.loads(x) for x in (fold / "ensf_runs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    logs = sorted(fold.glob("training_log_*.txt"))
    per_epoch = []
    for log in logs:
        t = [float(x) for x in re.findall(r"Epoch time: ([0-9.]+) s", log.read_text(encoding="utf-8", errors="replace"))]
        per_epoch += t[1:]
    return {"gpus": sorted({r.get("gpu") for r in records if r.get("gpu")}),
            "training_h": sum(r.get("seconds", 0) for r in records) / 3600 if records else None,
            "incomplete": len(logs) > len(records), "s_per_epoch": float(np.mean(per_epoch)) if per_epoch else None}


# ---- the report ----

def f3(x, sign=False):
    return STEP21.f3(x, sign)


def fnum(x, d=2, sign=False):
    return STEP21.fnum(x, d, sign)


def paired_row(label, r, z, key):
    """One table row: network, reference, mean difference (interval), median, better / worse / equal, noise floor."""
    unit = METRIC[key][2]
    if not r.get("n"):
        return f"| {label} | 0 | - | - | - | - | - | - |"
    if METRIC[key][4] == "count":
        vals = (f"{r['network_total']:.0f} | {r['reference_total']:.0f} | {r['total_difference']:+.0f} "
                f"({r['total_ci_low']:+.1f} to {r['total_ci_high']:+.1f})")
        zz = (f"{z['total_difference']:+.0f} ({z['total_ci_low']:+.1f} to {z['total_ci_high']:+.1f})" if z.get("n") else "-")
        med = fnum(r["median_difference"], 2, True)
    else:
        d = 3 if unit == "" else 2
        vals = (f"{fnum(r['network_mean'], d)} | {fnum(r['reference_mean'], d)} | {fnum(r['mean_difference'], d, True)} "
                f"({fnum(r['ci_low'], d, True)} to {fnum(r['ci_high'], d, True)})")
        zz = (f"{fnum(z['mean_difference'], d, True)} ({fnum(z['ci_low'], d, True)} to {fnum(z['ci_high'], d, True)})"
              if z.get("n") else "-")
        med = fnum(r["median_difference"], d, True)
    return f"| {label} | {r['n']} | {vals} | {med} | {r['better']} / {r['worse']} / {r['equal']} | {zz} |"


HEAD = ("| Measure | Patients | ResEnc L | Default | Mean difference (90% interval) | Median difference | "
        "Better / worse / equal | Retraining, Round 1 only (90% interval) |")
SEP = "|---|---|---|---|---|---|---|---|"


def section(L, S, name):
    A = S["sets"][name]
    z = S["noise_floor"]["metrics"]
    n = A["patients"]
    L += [f"## {SET_TITLE[name]}", "",
          f"{n['All']} patients ({n['CT']} CT, {n['MRI']} MRI). ResEnc L minus default, patient by patient.", "",
          "### Dice", "", HEAD, SEP]
    for scope in ("All", "CT", "MRI"):
        L.append(paired_row("Dice" + ("" if scope == "All" else f", {scope}"), A["metrics"][scope]["dice"],
                            z[scope]["dice"], "dice"))
    L.append("")
    if name == "rounds 2-5":
        h = S["hospital_bootstrap"]
        if h.get("computed"):
            L += [f"Hospital-level bootstrap of the Dice difference (all {h['patients']} patients, {h['hospitals']} "
                  f"hospitals, {h['smallest']} to {h['largest']} patients each): {h['mean_difference']:+.3f} "
                  f"(90% interval {h['ci_low']:+.3f} to {h['ci_high']:+.3f}).", ""]
        else:
            L += [f"Hospital-level bootstrap: not computed ({h['why']}).", ""]
    L += ["### Key secondary measures", "", HEAD, SEP]
    for key in ("any_invented", "invented_spots", "invented_ml", "precision", "sensitivity", "fp_ml", "fn_ml",
                "spots_found", "nsd2", "hd95", "signed_ml", *LOST_PARTS, "dice0", "fail", "empty"):
        m = METRIC[key]
        label = m[1] + (f" ({m[2]})" if m[2] and m[4] == "mean" else "")
        L.append(paired_row(label, A["metrics"]["All"][key], z["All"][key], key))
    L += ["", "Count measures: totals and the difference in totals (interval = patients x the interval of the mean). "
          f"The retraining column covers Round 1's {S['noise_floor']['patients']} patients only.", ""]

    L += ["### Spots found, by size band", "", "Reference spots (26-connected) found: found of all (%).", "",
          "| Spot size | Spots | ResEnc L | Default |", "|---|---|---|---|"]
    for b in [x[2] for x in SPOT_BINS] + ["All spots"]:
        a, d = A["models"][NET]["All"]["spots_by_size"][b], A["models"][REF]["All"]["spots_by_size"][b]
        cell = lambda x: f"{x['found']} ({100 * x['found'] / x['spots']:.0f}%)" if x["spots"] else "-"
        L.append(f"| {b} | {a['spots']} | {cell(a)} | {cell(d)} |")
    L.append("")

    L += ["### Per model", "", "| | ResEnc L, All | Default, All | ResEnc L, CT | Default, CT | ResEnc L, MRI | Default, MRI |",
          "|---|---|---|---|---|---|---|"]
    cells = [(A["models"][run][scope]) for scope in ("All", "CT", "MRI") for run in (NET, REF)]

    def row(text, fn):
        L.append(f"| {text} | " + " | ".join(fn(m) for m in cells) + " |")
    row("Dice, mean ± SD", lambda m: f"{m['dice']['mean']:.3f} ± {m['dice']['sd']:.3f}")
    row("Dice, median (IQR)", lambda m: f"{m['dice']['median']:.3f} ({m['dice']['q1']:.3f} to {m['dice']['q3']:.3f})")
    row(f"Dice below {S['settings']['failure']:g}", lambda m: f"{m['fail']['total']:.0f}")
    row("Dice 0", lambda m: f"{m['dice0']['total']:.0f}")
    row("Precision, mean (n)", lambda m: f"{f3(m['precision'].get('mean'))} ({m['precision']['n']})")
    row("Sensitivity, mean", lambda m: f3(m["sensitivity"].get("mean")))
    row("False-positive volume, mean (mL)", lambda m: fnum(m["fp_ml"].get("mean")))
    row("False-negative volume, mean (mL)", lambda m: fnum(m["fn_ml"].get("mean")))
    row("NSD at 2 mm, mean", lambda m: f3(m["nsd2"].get("mean")))
    row("HD95 (mm), mean; median (n)", lambda m: f"{fnum(m['hd95'].get('mean'), 1)}; {fnum(m['hd95'].get('median'), 1)} "
                                                 f"({m['hd95']['n']})")
    row("Bland-Altman bias (95% limits), mL", lambda m: f"{fnum(m['bland_altman']['bias'], 2, True)} "
                                                       f"({fnum(m['bland_altman']['lower'], 1, True)} to "
                                                       f"{fnum(m['bland_altman']['upper'], 1, True)})")
    row("Reference spots found", lambda m: f"{m['spots_found']['total']:.0f} of {m['spots_total']}")
    row("Invented spots per scan, mean", lambda m: fnum(m["invented_spots"].get("mean")))
    row("Scans with an invented spot", lambda m: f"{m['any_invented']['total']:.0f}")
    row("Empty predictions", lambda m: f"{m['empty']['total']:.0f}")
    L.append("")

    L += ["### Dice by subgroup (descriptive)", "",
          "| Subgroup | n | ResEnc L | Default | Mean difference (90% interval) | Better / worse |", "|---|---|---|---|---|---|"]
    for g, r in A["subgroups"].items():
        if r.get("n"):
            L.append(f"| {g} | {r['n']} | {r['network_mean']:.3f} | {r['reference_mean']:.3f} | {r['mean_difference']:+.3f} "
                     f"({r['ci_low']:+.3f} to {r['ci_high']:+.3f}) | {r['better']} / {r['worse']} |")
    L.append("")


def write_report(out, S):
    L = ["# ResEnc L Five-Round Report", "",
         "Generated by `studies/resencl-five-folds/scripts/22-compare-resencl-rounds.py`, following `ResEnc L Five-Round Plan.md` (16 November "
         "2026, fixed before any Rounds 2–5 result of ResEnc L existed). Summary numbers only (no Case IDs). "
         "Exploratory; internal testing (cross-validation within one trial). Do not edit by hand.", "",
         f"- When: {S['when']}",
         f"- ResEnc L (`nnUNetResEncUNetLPlans`) and the default nnU-Net, both 250 epochs with the study's trainer, "
         "Mixed model, each round's own test patients.",
         f"- Paired differences: ResEnc L minus default; mean with its 90% interval (percentile bootstrap, "
         f"{S['settings']['resamples']:,} resamples of patients, seed {S['settings']['seed']}); median difference; "
         "patients better / worse / equal.",
         f"- Reproduction check (Round 1 alone): {S['reproduction']}",
         f"- Bleed-size thirds: cuts {S['size_cuts'][0]:.3g} and {S['size_cuts'][1]:.3g} mL from the study's Summary.json, "
         "applied to each patient's reference volume from Export Log.csv.",
         "- No p-values and no verdicts.", ""]

    L += ["## Rounds", "",
          "| Round | Patients (CT / MRI) | ResEnc L: GPU | ResEnc L: training (h) | ResEnc L: s per epoch | "
          "Default: GPU | Default: training (h) | Mean Dice difference (90% interval) |",
          "|---|---|---|---|---|---|---|---|"]
    for k, r in S["rounds"].items():
        a, d, x = r["training"][NET], r["training"][REF], r["dice"]
        L.append(f"| {k}{' (ResEnc L chosen here)' if k == '1' else ''} | {r['patients']} ({r['CT']} / {r['MRI']}) | "
                 f"{'; '.join(a['gpus']) or '-'} | {fnum(a['training_h'], 1)}{' *' if a['incomplete'] else ''} | "
                 f"{fnum(a['s_per_epoch'], 0)} | {'; '.join(d['gpus']) or '-'} | "
                 f"{fnum(d['training_h'], 1)}{' *' if d['incomplete'] else ''} | {x['mean_difference']:+.3f} "
                 f"({x['ci_low']:+.3f} to {x['ci_high']:+.3f}) |")
    L += ["", "Training (h): the jobs' recorded time; * a job stopped at the time limit recorded no time. "
          "GPU types differ between rounds, so times are not comparable. The by-round differences are descriptive; "
          "Round 1's row uses step 14's label, so it equals the reproduction check.", ""]
    for name in SETS:
        section(L, S, name)
    L += ["## Deviations and gaps", ""]
    L += [f"- {x}" for x in S["notes"]]
    L += ["", "## Files", "",
          f"- `{REPORT}` (this file) and `{SUMMARY}` (every number, unrounded): summary numbers only.",
          "- `Per-Patient Metrics.csv` and `Evaluated Runs.json` (step 7): with Case IDs; they stay on ARC.", ""]
    (out / REPORT).write_text("\n".join(L), encoding="utf-8")


# ---- main ----

def main():
    ap = argparse.ArgumentParser(description="Step 22: ResEnc L against the default over 5 rounds (exploratory)")
    ap.add_argument("--check-reproduction", metavar="SCORES", default=None)
    ap.add_argument("--expect", action="append", default=[], help="tests only: e.g. all=+0.015,+0.005,+0.026")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or 4))
    args = ap.parse_args()
    if args.check_reproduction:
        expect = dict(EXPECTED_REPRODUCTION)
        for e in args.expect:
            k, _, v = e.partition("=")
            expect[k] = tuple(v.split(","))
        sys.exit(0 if check_reproduction(args.check_reproduction, expect) else 1)
    if not args.evaluate:
        sys.exit("Give --evaluate or --check-reproduction <scores>")

    t0 = time.time()
    cfg = C.load_config()
    st = STEP21.settings(cfg)
    dataset = cfg["nnunet"]["mixed"].strip()
    inputs = STEP21.env_folder("ENSF_INPUTS")
    root = inputs.parent
    tables = STEP21.env_folder("ENSF_TABLES", str(root / "tables"))
    study_preds, study_res = STEP21.env_folder("ENSF_STUDY_PREDICTIONS"), STEP21.env_folder("ENSF_STUDY_RESULTS")
    preds, out = STEP21.env_folder("ENSF_PREDICTIONS"), STEP21.env_folder("ENSF_RESULTS")
    if out == study_res:
        sys.exit("ENSF_RESULTS is the study's results folder; the comparison must be written elsewhere")
    where = {REF: (study_preds, study_res, "nnUNet_results"), NOISE[0]: (study_preds, study_res, "repeat/nnUNet_results"),
             NET: (preds, out, "improve/nnUNet_results")}

    tests = json.loads((inputs / "splits" / dataset / "test_cases.json").read_text(encoding="utf-8"))
    round_of = {c: t["round"] for t in tests for c in t["test"]}
    log = {r["Case ID"]: r for r in C.read_csv(inputs / "Export Log.csv")}
    details = {r["Case ID"]: r for r in C.read_csv(tables / "Cases.csv")}
    every = sorted(round_of)
    if any(c not in details or details[c]["Modality"] != log[c]["Modality"] for c in every):
        sys.exit("Cases.csv does not match Export Log.csv for the test patients")
    cuts = json.loads((study_res / "Summary.json").read_text(encoding="utf-8")).get("bleed_size_cuts_ml")
    if not cuts or len(cuts) != 2:
        sys.exit(f"No bleed_size_cuts_ml in {study_res / 'Summary.json'}")
    voxel_ml = {c: float(log[c]["True Voxel Volume (mm3)"]) / 1000 for c in every}
    volume = {c: int(log[c]["Mask Voxels"]) * voxel_ml[c] for c in every}

    # scores and completeness: every patient of every round, for both runs; Round 1 for the retraining
    scores, infos = {}, {}
    for run in (REF, NET, NOISE[0]):
        s = STEP14.read_scores(where[run][1] / "Per-Patient Metrics.csv", run)
        want = [c for c in every if run != NOISE[0] or round_of[c] == 1]
        missing = [c for c in want if c not in s or s[c]["round"] != round_of[c]]
        if missing:
            rounds = sorted({round_of[c] for c in missing})
            sys.exit(f"{run}: {len(missing)} test patients not scored by step 7 in their round (Rounds "
                     f"{', '.join(map(str, rounds))}); stopping, nothing is evaluated")
        scores[run] = {c: s[c] for c in want}
        for k in sorted({round_of[c] for c in want}):
            infos[(run, k)] = json.loads((where[run][0] / run / f"round_{k}" / "cases.json").read_text(encoding="utf-8"))
    for c in every:
        if scores[NET][c]["mask"] != scores[REF][c]["mask"]:
            sys.exit("ResEnc L and the default were scored against different masks; stopping")
    print(f"Patients: {len(every)} in {len(tests)} rounds; all scored for {NET} and {REF}; Round 1 for {NOISE[0]}",
          flush=True)

    # image-based numbers (step 21's case_metrics), patient by patient
    jobs = []
    for c in every:
        k = round_of[c]
        runs = [REF, NET] + ([NOISE[0]] if k == 1 else [])
        jobs.append((c, inputs / log[c]["Mask File"], {r: where[r][0] / r / f"round_{k}" / f"{c}.nii.gz" for r in runs},
                     voxel_ml[c]))
    per = {r: {} for r in (REF, NET, NOISE[0])}
    spot_ml = {}
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for res in ex.map(STEP21.case_metrics, jobs, chunksize=1):
            if "error" in res:
                sys.exit(f"Stopped: {res['error']}")
            c = res["case"]
            spot_ml[c] = res["spot_ml"]
            for r, x in res["runs"].items():
                s = scores[r][c]
                if (x["M"], x["P"], x["O"]) != (s["mask"], s["pred"], s["overlap"]):
                    sys.exit(f"{r}: a patient's voxel counts differ from step 7's; stopping")
                m = STEP21.count_metrics(s["mask"], s["pred"], s["overlap"], voxel_ml[c])
                if bool(m["empty"]) != x["surface_empty"]:
                    sys.exit(f"{r}: empty prediction disagrees between step 7 and the image")
                per[r][c] = {"dice": s["dice"], **m, "nsd2": x["nsd2"], "hd95": x["hd95"], "lost": 1 - s["dice"],
                             **{key: x[key] for key in LOST_PARTS}, "invented_spots": x["invented_spots"],
                             "invented_ml": x["invented_ml"], "any_invented": int(x["invented_spots"] > 0),
                             "spots_found": int(sum(x["found"])), "found": x["found"], "dice0": int(s["dice"] == 0),
                             "fail": int(s["dice"] < st["failure"])}
    print(f"Image metrics in {time.time() - t0:.0f} s", flush=True)

    size_label = {"small": f"Smallest third (below {cuts[0]:.2g} mL)", "medium": f"Middle third ({cuts[0]:.2g} to {cuts[1]:.2g} mL)",
                  "large": f"Largest third ({cuts[1]:.2g} mL or more)"}
    factors = [("Scan type", lambda c: log[c]["Modality"], ["CT", "MRI"]),
               ("MRI sequence", lambda c: details[c]["Sequence Group"] if log[c]["Modality"] == "MRI" else None,
                ["GRE", "SWI", "Other MRI"]),
               ("Bleed type", lambda c: details[c]["Bleed Group"], ["HI", "PH", "Other"]),
               ("Bleed size", lambda c: size_label[STEP8.size_group(volume[c], cuts)],
                [size_label[k] for k in ("small", "medium", "large")])]

    def groups_of(patients):
        out_ = {"All patients": ("", patients)}
        for factor, key, preferred in factors:
            value = {c: key(c) for c in patients}
            found = set(value.values()) - {None, ""}
            for level in [v for v in preferred if v in found] + sorted(found - set(preferred)):
                out_[level] = (factor, [c for c in patients if value[c] == level])
        return out_

    def scans_of(patients):
        return {"All": patients, "CT": [c for c in patients if log[c]["Modality"] == "CT"],
                "MRI": [c for c in patients if log[c]["Modality"] == "MRI"]}

    def model_summary(run, patients):
        res = {}
        for scan, ps in scans_of(patients).items():
            m = {key: STEP21.describe([per[run][c][key] for c in ps]) for key in [k for k, *_ in METRICS] + ["lost"]}
            m["bland_altman"] = STEP21.bland_altman([per[run][c]["signed_ml"] for c in ps])
            m["spots_total"] = int(sum(len(spot_ml[c]) for c in ps))
            sb = {}
            for lo, hi, band in SPOT_BINS + [(0, float("inf"), "All spots")]:
                pairs = [(ml, f) for c in ps for ml, f in zip(spot_ml[c], per[run][c]["found"]) if lo <= ml < hi]
                sb[band] = {"spots": len(pairs), "found": int(sum(f for _, f in pairs))}
            m["spots_by_size"] = sb
            res[scan] = m
        return res

    def comparison(net, ref, patients, prefix):
        label = f"{prefix}variant {net} vs {ref}"
        res = {"metrics": {}, "subgroups": {}}
        for scan, ps in scans_of(patients).items():
            res["metrics"][scan] = {}
            for key, *_ in METRICS:
                where_ = "all" if scan == "All" else f"Scan type: {scan}"
                lab = f"{label}: {where_}" if key == "dice" else f"{label}: {key}: {where_}"
                res["metrics"][scan][key] = STEP21.paired(per[net], per[ref], ps, key, lab, st)
        for g, (factor, ps) in groups_of(patients).items():
            lab = f"{label}: all" if g == "All patients" else f"{label}: {factor}: {g}"
            res["subgroups"][g] = STEP21.paired(per[net], per[ref], ps, "dice", lab, st)
        return res

    S = {"when": time.strftime("%Y-%m-%d %H:%M %Z") + f" on {platform.node()}" +
                 (f" (Slurm job {os.environ['SLURM_JOB_ID']})" if os.environ.get("SLURM_JOB_ID") else ""),
         "plan": "ResEnc L Five-Round Plan.md (16 November 2026)", "settings": st, "size_cuts": cuts,
         "size_volume_source": "Export Log.csv: Mask Voxels x True Voxel Volume (mm3)", "sets": {}, "rounds": {},
         "notes": [
             "The noise floor is the default network retrained once, Round 1 only (69 patients); no round was "
             "retrained for ResEnc L.",
             "ResEnc L's plans differ from the default's in more than the network: patch 40 x 320 x 320 (default "
             "32 x 256 x 224) and batch_dice false (default true).",
             "Round 1 of ResEnc L was trained before Rounds 2–5 (its scores date from 4 November 2026); GPU types "
             "differ between rounds and between the two networks (Rounds table).",
             "Distances (NSD, HD95) use each mask's header spacing; for the CTs with uneven slice spacing the header "
             "holds one spacing. Volumes use the true voxel volume."]}

    # Round 1 alone, as the reproduction check computes it (step 14's labels)
    r1 = [c for c in every if round_of[c] == 1]
    rep = STEP14.compare({c: {"dice": per[NET][c]["dice"]} for c in r1}, {c: {"dice": per[REF][c]["dice"]} for c in r1},
                         r1, f"variant {NET} vs {REF}: all", st)
    S["reproduction"] = (f"{rep['difference']:+.3f} (90% interval {rep['ci_low']:+.3f} to {rep['ci_high']:+.3f}), "
                         f"{len(r1)} patients; expected {EXPECTED_REPRODUCTION['all'][0]} ({EXPECTED_REPRODUCTION['all'][1]} "
                         f"to {EXPECTED_REPRODUCTION['all'][2]})")
    for k in sorted({round_of[c] for c in every}):
        ps = [c for c in every if round_of[c] == k]
        lab = f"variant {NET} vs {REF}: all" if k == 1 else f"variant {NET} vs {REF}: Round {k}: all"
        S["rounds"][str(k)] = {"patients": len(ps), "CT": sum(log[c]["Modality"] == "CT" for c in ps),
                               "MRI": sum(log[c]["Modality"] == "MRI" for c in ps),
                               "dice": STEP21.paired(per[NET], per[REF], ps, "dice", lab, st),
                               "training": {run: training_record(root, where[run][2], dataset, infos[(run, k)])
                                            for run in (NET, REF)}}
    S["noise_floor"] = comparison(NOISE[0], NOISE[1], r1, "")
    S["noise_floor"]["patients"] = len(r1)
    for name, rounds in SETS.items():
        ps = [c for c in every if round_of[c] in rounds]
        A = comparison(NET, REF, ps, f"five-round {name}: ")
        A["patients"] = {k: len(v) for k, v in scans_of(ps).items()}
        A["models"] = {run: model_summary(run, ps) for run in (NET, REF)}
        S["sets"][name] = A

    # hospital-level bootstrap, main Dice result
    main_ps = [c for c in every if round_of[c] in SETS["rounds 2-5"]]
    hosp = {c: (details[c].get("Hospital") or "").strip() for c in main_ps}
    if "Hospital" not in next(iter(details.values())):
        S["hospital_bootstrap"] = {"computed": False, "why": "Cases.csv has no Hospital column"}
    elif any(not v for v in hosp.values()):
        S["hospital_bootstrap"] = {"computed": False,
                                   "why": f"{sum(1 for v in hosp.values() if not v)} patients have no hospital in Cases.csv"}
    else:
        diff = {c: per[NET][c]["dice"] - per[REF][c]["dice"] for c in main_ps}
        h = hospital_bootstrap(diff, hosp, st["resamples"], st["seed"],
                               "five-round rounds 2-5: hospital bootstrap: Dice: all", st["confidence"])
        S["hospital_bootstrap"] = ({"computed": False, "why": "fewer than 2 hospitals"} if h is None
                                   else {"computed": True, **h})

    out.mkdir(parents=True, exist_ok=True)
    (out / SUMMARY).write_text(json.dumps(S, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    write_report(out, S)
    print(f"Wrote {out / REPORT} and {SUMMARY} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
