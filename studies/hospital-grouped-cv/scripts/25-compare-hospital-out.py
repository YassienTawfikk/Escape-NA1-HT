"""Step 25 - Hospital-out rounds against cross-validation (on the cluster, CPU; exploratory).

Implements "Hospital-Out Plan.md" (17 November 2026), fixed before any hospital-out prediction was scored.
Internal-external cross-validation within one trial (same protocol, core lab and annotator): not external testing.

Main analysis, for each model (default nnU-Net, ResEnc L): per patient, Dice with the patient's hospital (outside North
America: country and continent) held out minus Dice from the existing cross-validation, same model, paired by Case ID
(not by round); mean with a hospital-level and a patient-level 90% interval. Secondary: ResEnc L minus default, both
held out, beside the same comparison in cross-validation. Noise floor: the study's Round 1 retraining. Subsets are
descriptive; region results are paired differences only, never raw means.

Reused, not rewritten: step 21's metrics and paired comparison (which use step 14's compare, step 8's bootstrap and
step 19's spots), step 22's hospital-level bootstrap and training records, step 23's case-mix tables, step 24's check
of the locked folds. New here: the pairing across rounds, the subsets, the reproduction check's image re-read, the
report.

Usage (after 'source code/config/arc.env' and activating the venv; studies/hospital-grouped-cv/slurm/26-evaluate-hospital-out.sbatch runs them):
    python 25-compare-hospital-out.py --check-reproduction [--expect all=+0.015,+0.005,+0.026 ...] [--workers 8]
    python 25-compare-hospital-out.py --prepare        links hospout/inputs to the study's Export Log.csv and nnUNet_raw
    python 25-compare-hospital-out.py --evaluate [--workers 8]
    (--root <folder>: default $ENSF_ROOT, else ~/ensf620/ESCAPE-NA1-HT)

Reads (only)  inputs/ (study splits, Export Log.csv, masks), tables/Cases.csv, results/ and predictions/ (Mixed,
              Mixed-repeat), improve/results-resencl-rounds/ and improve/predictions/Mixed-ResEncL/,
              hospout/tables/ (locked folds), hospout/inputs/splits/, hospout/results/Per-Patient Metrics.csv (step 7),
              hospout/predictions/, hospout/nnUNet_results/ (training records)
Writes        hospout/results/Hospital-Out Report.md, Hospital-Out Summary.json (summary numbers only);
              --prepare: two links in hospout/inputs/
"""
import sys
sys.dont_write_bytecode = True
import argparse
import collections
import importlib.util
import json
import os
import platform
import time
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


STEP22 = sibling("22-compare-resencl-rounds.py")
STEP21, STEP14, STEP8 = STEP22.STEP21, STEP22.STEP14, STEP22.STEP8
STEP23 = sibling("23-make-hospital-out-folds.py")
STEP24 = sibling("24-setup-hospital-out.py")
METRICS, METRIC, LOST_PARTS, SPOT_BINS = STEP21.METRICS, STEP21.METRIC, STEP21.LOST_PARTS, STEP21.SPOT_BINS
KEY_SECONDARY = ["any_invented", "invented_spots", "invented_ml", "precision", "sensitivity", "fp_ml", "fn_ml",
                 "spots_found", "nsd2", "hd95", "signed_ml", *LOST_PARTS, "dice0", "fail", "empty"]
EXPECTED_REPRODUCTION = STEP21.EXPECTED_REPRODUCTION       # all +0.015 (+0.005 to +0.026), CT +0.016, MRI +0.015
REPORT, SUMMARY = "Hospital-Out Report.md", "Hospital-Out Summary.json"
HO_DEF, HO_RES, CV_DEF, CV_RES, REPEAT = "HO-Default", "HO-ResEncL", "CV-Default", "CV-ResEncL", "Repeat"
MODELS = {"Default": (HO_DEF, CV_DEF), "ResEnc L": (HO_RES, CV_RES)}
NAME = {HO_DEF: "Default, held out", HO_RES: "ResEnc L, held out", CV_DEF: "Default, cross-validation",
        CV_RES: "ResEnc L, cross-validation", REPEAT: "Default, retrained (study Round 1)"}
NOISE_LABEL = "variant Mixed-repeat vs Mixed"              # step 21's labels: the five-round report's noise floor
CV_GAIN_ALL_LABEL = "five-round rounds 1-5: variant Mixed-ResEncL vs Mixed: all"   # the five-round report's +0.027


class Paths:
    def __init__(self, root, dataset):
        self.root, self.dataset = root, dataset
        self.inputs, self.tables = root / "inputs", root / "tables"
        self.ho = root / "hospout"
        self.ho_inputs, self.ho_tables, self.ho_results = self.ho / "inputs", self.ho / "tables", self.ho / "results"
        # run -> (folder holding <run name>/round_<k>/, scores file, run name in the scores, which rounds)
        self.runs = {
            HO_DEF: (self.ho / "predictions", self.ho_results / "Per-Patient Metrics.csv", "Mixed-Default", "hospout"),
            HO_RES: (self.ho / "predictions", self.ho_results / "Per-Patient Metrics.csv", "Mixed-ResEncL", "hospout"),
            CV_DEF: (root / "predictions", root / "results" / "Per-Patient Metrics.csv", "Mixed", "study"),
            CV_RES: (root / "improve" / "predictions",
                     root / "improve" / "results-resencl-rounds" / "Per-Patient Metrics.csv", "Mixed-ResEncL", "study"),
            REPEAT: (root / "predictions", root / "results" / "Per-Patient Metrics.csv", "Mixed-repeat", "study")}

    def rounds(self, which):
        folder = self.inputs if which == "study" else self.ho_inputs
        tests = json.loads((folder / "splits" / self.dataset / "test_cases.json").read_text(encoding="utf-8"))
        return {c: t["round"] for t in tests for c in t["test"]}, {t["round"]: t for t in tests}

    def prediction(self, run, case, k):
        folder, _, name, _ = self.runs[run]
        return folder / name / f"round_{k}" / f"{case}.nii.gz"


def stop(text):
    sys.exit(f"STOPPED: {text}")


def say(text):
    print(text, flush=True)


def scores_of(P, run):
    _, path, name, _ = P.runs[run]
    return STEP14.read_scores(path, name)


def image_numbers(P, jobs, workers):
    """case -> step 21's case_metrics result, in parallel; stops on any error."""
    out = {}
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for res in ex.map(STEP21.case_metrics, jobs, chunksize=1):
            if "error" in res:
                stop(res["error"])
            out[res["case"]] = res
    return out


def diff_text(row):
    return f"{row['mean_difference']:+.3f} ({row['ci_low']:+.3f} to {row['ci_high']:+.3f})"


# ---- the reproduction check (before any new number) ----

def check_reproduction(P, st, expect, workers):
    """ResEnc L minus default at 250 epochs on the study's Round 1, from the existing cross-validation runs, with this
    evaluation's own pairing; the predictions are re-read first and must give the stored voxel counts."""
    study_round, _ = P.rounds("study")
    r1 = sorted(c for c in study_round if study_round[c] == 1)
    log = {r["Case ID"]: r for r in C.read_csv(P.inputs / "Export Log.csv")}
    sc = {run: scores_of(P, run) for run in (CV_DEF, CV_RES)}
    lacking = sum(1 for run in sc for c in r1 if c not in sc[run] or sc[run][c]["round"] != 1)
    if lacking:
        say(f"{lacking} Round 1 scores are missing")
        say("REPRODUCTION CHECK FAILED: stop, nothing is evaluated")
        return False
    jobs = [(c, P.inputs / log[c]["Mask File"], {run: P.prediction(run, c, 1) for run in (CV_DEF, CV_RES)},
             float(log[c]["True Voxel Volume (mm3)"]) / 1000) for c in r1]
    img = image_numbers(P, jobs, workers)
    bad = sum(1 for c in r1 for run in (CV_DEF, CV_RES)
              if (img[c]["runs"][run]["M"], img[c]["runs"][run]["P"], img[c]["runs"][run]["O"])
              != (sc[run][c]["mask"], sc[run][c]["pred"], sc[run][c]["overlap"]))
    say(f"Re-read {2 * len(r1)} Round 1 predictions (default and ResEnc L, cross-validation): "
        f"{2 * len(r1) - bad} give the stored voxel counts, {bad} do not")
    per = {run: {c: {"dice": sc[run][c]["dice"]} for c in r1} for run in (CV_DEF, CV_RES)}
    label = "variant Mixed-ResEncL vs Mixed"
    rows = {"all": STEP21.paired(per[CV_RES], per[CV_DEF], r1, "dice", f"{label}: all", st)}
    for scan in ("CT", "MRI"):
        ps = [c for c in r1 if log[c]["Modality"] == scan]
        rows[scan] = STEP21.paired(per[CV_RES], per[CV_DEF], ps, "dice", f"{label}: Scan type: {scan}", st)
    got = {"all": tuple(f"{rows['all'][k]:+.3f}" for k in ("mean_difference", "ci_low", "ci_high")),
           "CT": (f"{rows['CT']['mean_difference']:+.3f}",), "MRI": (f"{rows['MRI']['mean_difference']:+.3f}",)}
    ok = bad == 0
    say(f"Reproduction check: ResEnc L minus default, 250 epochs, study Round 1 ({len(r1)} patients), "
        "cross-validation scores, this evaluation's pairing")
    for key in ("all", "CT", "MRI"):
        same = got[key] == tuple(expect[key])
        ok &= same
        say(f"  {key:<4} expected {', '.join(expect[key]):<24} got {', '.join(got[key]):<24} "
            f"{'MATCH' if same else 'DIFFERENT'}")
    say("REPRODUCTION CHECK " + ("PASSED" if ok else "FAILED: stop, nothing is evaluated"))
    return ok


# ---- links for step 7 ----

def prepare(P):
    """hospout/inputs gets links to the study's Export Log.csv and nnUNet_raw, so step 7 (unchanged) finds the
    radiologist's masks next to the hospital-out split lists. Existing links are checked, never changed."""
    if not (P.ho_inputs / "splits" / P.dataset / "test_cases.json").is_file():
        stop(f"{P.ho_inputs / 'splits' / P.dataset / 'test_cases.json'} not found")
    if P.ho.is_symlink() or P.ho_inputs.is_symlink():
        stop("hospout/ and hospout/inputs/ must be real folders")
    made = 0
    for name in ("Export Log.csv", "nnUNet_raw"):
        target, link = (P.inputs / name).resolve(), P.ho_inputs / name
        if not target.exists():
            stop(f"not found: {P.inputs / name}")
        if link.is_symlink():
            if Path(os.readlink(link)) != target:
                stop(f"{link} points to {os.readlink(link)}, not {target}")
        elif link.exists():
            stop(f"{link} exists and is not a link")
        else:
            link.symlink_to(target, target_is_directory=target.is_dir())
            made += 1
    say(f"hospout/inputs: links to the study's Export Log.csv and nnUNet_raw ({made} new, {2 - made} already there)")


# ---- the evaluation ----

def per_patient(res, s, voxel_ml, failure):
    """Step 22's per-patient record of one run: step 7's Dice and counts, step 21's image metrics."""
    m = STEP21.count_metrics(s["mask"], s["pred"], s["overlap"], voxel_ml)
    if bool(m["empty"]) != res["surface_empty"]:
        stop("an empty prediction disagrees between step 7 and the image")
    return {"dice": s["dice"], **m, "nsd2": res["nsd2"], "hd95": res["hd95"], "lost": 1 - s["dice"],
            **{key: res[key] for key in LOST_PARTS}, "invented_spots": res["invented_spots"],
            "invented_ml": res["invented_ml"], "any_invented": int(res["invented_spots"] > 0),
            "spots_found": int(sum(res["found"])), "found": res["found"], "dice0": int(s["dice"] == 0),
            "fail": int(s["dice"] < failure)}


def subsets(cases, info):
    """(group, display name, label text, patients, kind) in report order; kind: full | dice | nointerval."""
    out = [("All", "All patients", "all", cases, "full"),
           ("Region", "North America (unseen hospital)", "North America",
            [c for c in cases if info[c]["Region"] == "North America"], "full"),
           ("Region", "Outside North America, pooled (unseen country and continent)", "outside North America",
            [c for c in cases if info[c]["Region"] != "North America"], "full")]
    for region in ("Europe", "Korea", "Australia"):
        out.append(("Region", f"{region} (unseen country and continent)", region,
                    [c for c in cases if info[c]["Region"] == region], "dice"))
    for country in ("Ireland", "Sweden", "United Kingdom"):
        out.append(("Country (no intervals)", country, country, [c for c in cases if info[c]["Country"] == country],
                    "nointerval"))
    for scan in ("CT", "MRI"):
        out.append(("Scan type", scan, f"Scan type: {scan}", [c for c in cases if info[c]["Modality"] == scan], "dice"))
    found = sorted({info[c]["Sequence"] for c in cases if info[c]["Modality"] == "MRI"})
    for level in [x for x in ("GRE", "SWI") if x in found] + [x for x in found if x not in ("GRE", "SWI")]:
        out.append(("MRI sequence", level, f"MRI sequence: {level}",
                    [c for c in cases if info[c]["Modality"] == "MRI" and info[c]["Sequence"] == level], "dice"))
    found = sorted({info[c]["Bleed"] for c in cases})
    for level in [x for x in ("HI", "PH", "Other") if x in found] + [x for x in found if x not in ("HI", "PH", "Other")]:
        out.append(("Bleed type", level, f"Bleed type: {level}", [c for c in cases if info[c]["Bleed"] == level], "dice"))
    return [s for s in out if s[3]]


def dice_row(per, net, ref, ps, kind, label, hosp_label, hospital, st):
    """The Dice row of one subset: mean difference, both intervals (unless kind is nointerval), median, counts."""
    diff = {c: per[net][c]["dice"] - per[ref][c]["dice"] for c in ps}
    hosp = {c: hospital[c] for c in ps}
    row = {"n": len(ps), "hospitals": len(set(hosp.values()))}
    if kind == "nointerval":
        a = np.array([per[net][c]["dice"] for c in ps])
        b = np.array([per[ref][c]["dice"] for c in ps])
        better, worse, equal = STEP21.better_worse_equal(a, b, True)
        row.update(mean_difference=float(np.mean(a - b)), median_difference=float(np.median(a - b)),
                   better=better, worse=worse, equal=equal)
        return row
    p = STEP21.paired(per[net], per[ref], ps, "dice", label, st)
    row.update({k: p[k] for k in ("mean_difference", "ci_low", "ci_high", "median_difference", "better", "worse",
                                  "equal")})
    h = STEP22.hospital_bootstrap(diff, hosp, st["resamples"], st["seed"], hosp_label, st["confidence"])
    row["hospital_level"] = (None if h is None else {k: h[k] for k in ("ci_low", "ci_high", "smallest", "largest")})
    return row


def full_comparison(per, net, ref, ps, base, where, st):
    """Every metric (net minus ref) over the patients, step 21's paired; labels '<base>: <where>' for Dice and
    '<base>: <metric>: <where>' for the others."""
    return {key: STEP21.paired(per[net], per[ref], ps, key,
                               f"{base}: {where}" if key == "dice" else f"{base}: {key}: {where}", st)
            for key, *_ in METRICS}


def model_summary(per, run, ps, spot_ml):
    m = {key: STEP21.describe([per[run][c][key] for c in ps]) for key in [k for k, *_ in METRICS] + ["lost"]}
    m["bland_altman"] = STEP21.bland_altman([per[run][c]["signed_ml"] for c in ps])
    m["spots_total"] = int(sum(len(spot_ml[c]) for c in ps))
    sb = {}
    for lo, hi, band in SPOT_BINS + [(0, float("inf"), "All spots")]:
        pairs = [(ml, f) for c in ps for ml, f in zip(spot_ml[c], per[run][c]["found"]) if lo <= ml < hi]
        sb[band] = {"spots": len(pairs), "found": int(sum(f for _, f in pairs))}
    m["spots_by_size"] = sb
    return m


def case_mix(cohort, fold, role, n_folds):
    """Step 23's balance tables, from the locked folds and Cases.csv (bleed-size thirds as step 23 makes them)."""
    rows = []
    for m in ("CT", "MRI"):
        sub = sorted((r for r in cohort if r["Modality"] == m), key=lambda r: (r["Volume"], r["Case ID"]))
        for i, r in enumerate(sub):
            rows.append({**r, "Band": f"{m} {['small', 'middle', 'large'][3 * i // len(sub)]}"})
    return STEP23.balance_tables(sorted(rows, key=lambda r: r["Case ID"]), fold, role, n_folds)


def evaluate(P, st, cfg, workers):
    t0 = time.time()
    n_folds = cfg.getint("folds", "n_folds")
    # the locked folds, and the setup made for exactly these folds
    fold, role, sha = STEP24.read_locked_folds(P.ho_tables, n_folds)
    if not (P.ho / "setup.ok").is_file() or (P.ho / "setup.ok").read_text(encoding="utf-8").split()[0] != sha:
        stop("hospout/setup.ok does not hold the SHA-256 of the folds in hospout/tables/: not the folds trained on")
    STEP24.check_splits(P.ho_inputs / "splits" / P.dataset, fold, role, n_folds)
    folds_rows = {r["Case ID"]: r for r in C.read_csv(P.ho_tables / "Hospital-Out Folds.csv")}
    ho_round, ho_tests = P.rounds("hospout")
    study_round, _ = P.rounds("study")
    cases = sorted(fold)
    if set(ho_round) != set(cases) or set(study_round) != set(cases) or any(ho_round[c] != fold[c] for c in cases):
        stop("the hospital-out rounds, the study's rounds and the locked folds do not hold the same patients")
    log = {r["Case ID"]: r for r in C.read_csv(P.inputs / "Export Log.csv")}
    details = {r["Case ID"]: r for r in C.read_csv(P.tables / "Cases.csv")}
    if any(c not in log or c not in details or details[c]["Modality"] != log[c]["Modality"] for c in cases):
        stop("Cases.csv and Export Log.csv do not match the patients of the folds")
    info = {c: {"Region": folds_rows[c]["Region"], "Country": folds_rows[c]["Country"],
                "Hospital": folds_rows[c]["Hospital"], "Modality": log[c]["Modality"],
                "Sequence": details[c]["Sequence Group"], "Bleed": details[c]["Bleed Group"]} for c in cases}
    hospital = {c: info[c]["Hospital"] for c in cases}
    voxel_ml = {c: float(log[c]["True Voxel Volume (mm3)"]) / 1000 for c in cases}
    r1 = [c for c in cases if study_round[c] == 1]

    # completeness: every patient, every run, in its round; the same mask everywhere
    round_in = {HO_DEF: ho_round, HO_RES: ho_round, CV_DEF: study_round, CV_RES: study_round, REPEAT: study_round}
    want = {run: (r1 if run == REPEAT else cases) for run in round_in}
    scores = {}
    for run in round_in:
        s = scores_of(P, run)
        missing = [c for c in want[run] if c not in s or s[c]["round"] != round_in[run][c]]
        if missing:
            rounds = sorted({round_in[run][c] for c in missing})
            stop(f"{NAME[run]}: {len(missing)} patients not scored by step 7 in their round (Round"
                 f"{'s' if len(rounds) > 1 else ''} {', '.join(map(str, rounds))}); nothing is evaluated")
        scores[run] = {c: s[c] for c in want[run]}
    if any(scores[run][c]["mask"] != scores[CV_DEF][c]["mask"] for run in scores for c in want[run]):
        stop("the runs were scored against different masks")
    say(f"Patients: {len(cases)}; every run scored in its round ({len(r1)} for the retraining); same masks")

    # image numbers of every prediction (step 21), checked against step 7's counts
    jobs = []
    for c in cases:
        runs = [HO_DEF, HO_RES, CV_DEF, CV_RES] + ([REPEAT] if study_round[c] == 1 else [])
        jobs.append((c, P.inputs / log[c]["Mask File"], {r: P.prediction(r, c, round_in[r][c]) for r in runs},
                     voxel_ml[c]))
    img = image_numbers(P, jobs, workers)
    per = {run: {} for run in round_in}
    spot_ml = {}
    for c in cases:
        spot_ml[c] = img[c]["spot_ml"]
        for run, x in img[c]["runs"].items():
            s = scores[run][c]
            if (x["M"], x["P"], x["O"]) != (s["mask"], s["pred"], s["overlap"]):
                stop(f"{NAME[run]}: a patient's voxel counts differ from step 7's")
            per[run][c] = per_patient(x, s, voxel_ml[c], st["failure"])
    say(f"Image metrics of {sum(len(v) for v in per.values())} predictions in {time.time() - t0:.0f} s")

    subs = subsets(cases, info)
    S = {"when": time.strftime("%Y-%m-%d %H:%M %Z") + f" on {platform.node()}" +
                 (f" (Slurm job {os.environ['SLURM_JOB_ID']})" if os.environ.get("SLURM_JOB_ID") else ""),
         "plan": "Hospital-Out Plan.md (17 November 2026)", "folds_sha256": sha, "settings": st,
         "patients": len(cases), "hospitals": len(set(hospital.values())),
         "subsets": [{"group": g, "name": n, "label": lab, "patients": len(ps), "kind": k,
                      "hospitals": len({hospital[c] for c in ps})} for g, n, lab, ps, k in subs],
         "main": {}, "secondary": {}, "rounds": {}}

    # main analysis: held out minus cross-validation, each model
    for model, (ho, cv) in MODELS.items():
        base = f"hospital-out {model}: held out vs cross-validation"
        M = {"dice": {}, "full": {}}
        for g, n, lab, ps, kind in subs:
            M["dice"][n] = dice_row(per, ho, cv, ps, kind, f"{base}: {lab}",
                                    f"hospital-out {model}: hospital bootstrap: Dice: {lab}", hospital, st)
            if kind == "full":
                M["full"][n] = full_comparison(per, ho, cv, ps, base, lab, st)
        M["models"] = {run: model_summary(per, run, cases, spot_ml) for run in (ho, cv)}
        S["main"][model] = M

    # secondary: ResEnc L minus default, held out and in cross-validation
    base_ho, base_cv = "hospital-out: ResEnc L vs default, held out", "hospital-out: ResEnc L vs default, cross-validation"
    X = {"held out": {"dice": {}, "full": {}}, "cross-validation": {"dice": {}}}
    for g, n, lab, ps, kind in subs:
        X["held out"]["dice"][n] = dice_row(per, HO_RES, HO_DEF, ps, kind, f"{base_ho}: {lab}",
                                            f"{base_ho}: hospital bootstrap: Dice: {lab}", hospital, st)
        cv_label = CV_GAIN_ALL_LABEL if lab == "all" else f"{base_cv}: {lab}"
        X["cross-validation"]["dice"][n] = dice_row(per, CV_RES, CV_DEF, ps, kind, cv_label,
                                                    f"{base_cv}: hospital bootstrap: Dice: {lab}", hospital, st)
        if kind == "full":
            X["held out"]["full"][n] = full_comparison(per, HO_RES, HO_DEF, ps, base_ho, lab, st)
    S["secondary"] = X

    # noise floor: the study's Round 1 retraining, step 21's labels (as in the five-round report)
    noise = {}
    for scan in ("All", "CT", "MRI"):
        ps = r1 if scan == "All" else [c for c in r1 if info[c]["Modality"] == scan]
        where = "all" if scan == "All" else f"Scan type: {scan}"
        noise[scan] = {key: STEP21.paired(per[REPEAT], per[CV_DEF], ps, key, f"{NOISE_LABEL}: {where}" if key == "dice"
                                          else f"{NOISE_LABEL}: {key}: {where}", st) for key, *_ in METRICS}
    S["noise_floor"] = {"patients": len(r1), "metrics": noise}

    # the reproduction check's number, from the same records (the job ran the check itself before step 7)
    rep = STEP21.paired(per[CV_RES], per[CV_DEF], r1, "dice", "variant Mixed-ResEncL vs Mixed: all", st)
    e = EXPECTED_REPRODUCTION["all"]
    S["reproduction"] = (f"{rep['mean_difference']:+.3f} (90% interval {rep['ci_low']:+.3f} to {rep['ci_high']:+.3f}), "
                         f"ResEnc L minus default, cross-validation, study Round 1 ({len(r1)} patients); expected "
                         f"{e[0]} ({e[1]} to {e[2]})")

    # by round (descriptive)
    for k, t in sorted(ho_tests.items()):
        ps = sorted(t["test"])
        regions = collections.Counter(info[c]["Region"] for c in ps)
        R = {"patients": len(ps), "CT": sum(info[c]["Modality"] == "CT" for c in ps),
             "MRI": sum(info[c]["Modality"] == "MRI" for c in ps), "regions": dict(sorted(regions.items())),
             "dice": {}, "training": {}}
        for model, (ho, cv) in MODELS.items():
            R["dice"][model] = STEP21.paired(per[ho], per[cv], ps, "dice",
                                             f"hospital-out {model}: held out vs cross-validation: Round {k}", st)
            cj = P.ho / "predictions" / P.runs[ho][2] / f"round_{k}" / "cases.json"
            R["training"][model] = STEP22.training_record(P.root, "hospout/nnUNet_results", P.dataset,
                                                          json.loads(cj.read_text(encoding="utf-8")))
        S["rounds"][str(k)] = R

    # appendix: case mix per fold
    cohort = [{"Case ID": c, "Hospital": hospital[c], "Country": info[c]["Country"], "Region": info[c]["Region"],
               "Modality": info[c]["Modality"], "Fold Group": folds_rows[c]["Fold Group"],
               "Volume": float(details[c]["Bleed Volume (mL)"])} for c in cases]
    S["case_mix"] = case_mix(cohort, fold, role, n_folds)
    S["notes"] = [
        "Internal-external cross-validation within one trial (same imaging protocol, core lab and annotator): not "
        "external testing.",
        "A held-out minus cross-validation difference mixes the effect of the unseen hospital (country, continent) "
        "with a different set of training patients and a new random start. The noise floor measures the random "
        "start alone (the default network, same training patients, study Round 1).",
        "Whole hospitals and countries leave the folds' case mix uneven (appendix); region results are therefore "
        "given as paired differences only, never as raw means.",
        "Hospital-level intervals with few hospitals (Korea, Australia) are unstable; the number of hospitals is "
        "given with every interval. Ireland, Sweden and the UK have too few patients for intervals.",
        "ResEnc L's cross-validation rounds: Round 1 from 4 November 2026, Rounds 2-5 from 16 November 2026. GPU "
        "types differ between trainings.",
        "Distances (NSD, HD95) use each mask's header spacing; for the CTs with uneven slice spacing the header holds "
        "one spacing. Volumes use the true voxel volume."]
    P.ho_results.mkdir(parents=True, exist_ok=True)
    (P.ho_results / SUMMARY).write_text(json.dumps(S, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    write_report(P.ho_results / REPORT, S)
    say(f"Wrote {P.ho_results / REPORT} and {SUMMARY} ({time.time() - t0:.0f} s)")


# ---- the report ----

def fnum(x, d=3, sign=False):
    return STEP21.fnum(x, d, sign)


def interval(lo, hi, d=3):
    return f"{fnum(lo, d, True)} to {fnum(hi, d, True)}"


def dice_table(L, rows, subs, noise=None):
    L += ["| Subset | Patients | Hospitals | Mean difference | 90% interval, hospital level | 90% interval, patient "
          "level | Median difference | Better / worse / equal |", "|---|---|---|---|---|---|---|---|"]
    group = None
    for s in subs:
        r = rows[s["name"]]
        if s["group"] != group and s["group"] != "All":
            L.append(f"| **{s['group']}** | | | | | | | |")
        group = s["group"]
        if s["kind"] == "nointerval":
            hl = pl = "not given"
        else:
            h = r.get("hospital_level")
            hl = "– (fewer than 2 hospitals)" if h is None else \
                f"{interval(h['ci_low'], h['ci_high'])} ({h['smallest']}–{h['largest']} per hospital)"
            pl = interval(r["ci_low"], r["ci_high"])
        L.append(f"| {s['name']} | {r['n']} | {r['hospitals']} | {r['mean_difference']:+.3f} | {hl} | {pl} | "
                 f"{r['median_difference']:+.3f} | {r['better']} / {r['worse']} / {r['equal']} |")
    if noise:
        L.append(f"| *Noise floor: default retrained, study Round 1 only* | {noise['n']} | – | "
                 f"{noise['mean_difference']:+.3f} | – | {interval(noise['ci_low'], noise['ci_high'])} | "
                 f"{noise['median_difference']:+.3f} | {noise['better']} / {noise['worse']} / {noise['equal']} |")
    L.append("")


def metric_label(key):
    m = METRIC[key]
    return m[1] + (f" ({m[2]})" if m[2] and m[4] == "mean" else "")


def full_table(L, comp, noise, raw, names):
    """Every metric of one subset; raw values only when raw is True (all patients, never a region)."""
    head = "| Measure | Patients | " + (f"{names[0]} | {names[1]} | " if raw else "") + \
           "Mean difference (90% interval) | Median difference | Better / worse / equal | Noise floor: default " \
           "retrained, study Round 1 only (90% interval) |"
    L += [head, "|" + "---|" * (head.count("|") - 1)]
    for key in ["dice"] + KEY_SECONDARY:
        r, z = comp[key], (noise[key] if noise else {})
        if not r.get("n"):
            L.append(f"| {metric_label(key)} | 0 |" + (" - | - |" if raw else "") + " - | - | - | - |")
            continue
        d = 3 if METRIC[key][2] == "" else 2
        if METRIC[key][4] == "count":
            vals = (f"{r['network_total']:.0f} | {r['reference_total']:.0f} | " if raw else "") + \
                   f"{r['total_difference']:+.0f} ({r['total_ci_low']:+.1f} to {r['total_ci_high']:+.1f})"
            zz = f"{z['total_difference']:+.0f} ({z['total_ci_low']:+.1f} to {z['total_ci_high']:+.1f})" if z.get("n") else "-"
        else:
            vals = (f"{fnum(r['network_mean'], d)} | {fnum(r['reference_mean'], d)} | " if raw else "") + \
                   f"{fnum(r['mean_difference'], d, True)} ({interval(r['ci_low'], r['ci_high'], d)})"
            zz = f"{fnum(z['mean_difference'], d, True)} ({interval(z['ci_low'], z['ci_high'], d)})" if z.get("n") else "-"
        L.append(f"| {metric_label(key)} | {r['n']} | {vals} | {fnum(r['median_difference'], d, True)} | "
                 f"{r['better']} / {r['worse']} / {r['equal']} | {zz} |")
    L += ["", "Count measures: totals and the difference in totals (interval = patients × the interval of the mean).", ""]


def write_report(path, S):
    st = S["settings"]
    subs = S["subsets"]
    full_names = [s["name"] for s in subs if s["kind"] == "full"]
    noise_all = S["noise_floor"]["metrics"]["All"]
    L = ["# Hospital-Out Report", "",
         "Generated by `studies/hospital-grouped-cv/scripts/25-compare-hospital-out.py`, following `Hospital-Out Plan.md` (17 November 2026, fixed "
         "before any hospital-out prediction was scored). Summary numbers only (no Case IDs, no hospital codes). "
         "Exploratory. Do not edit by hand.", "",
         "**Internal-external cross-validation within one trial (same imaging protocol, core lab and annotator). This "
         "is not external testing.**", "",
         f"- When: {S['when']}",
         f"- Folds: `Hospital-Out Folds.csv` SHA-256 `{S['folds_sha256']}`; {S['patients']} patients, "
         f"{S['hospitals']} hospitals. Europe in fold 1, Korea in fold 2, Australia in fold 3; North American "
         "hospitals whole.",
         "- Held out: each patient predicted by the hospital-out round whose training never saw their hospital "
         "(outside North America: their country and continent). Cross-validation: the same model's existing "
         "prediction (the study's rounds, hospitals shared between training and test). Pairs matched by Case ID.",
         f"- Paired differences: mean; 90% intervals by percentile bootstrap ({st['resamples']:,} resamples, seed "
         f"{st['seed']}), resampling hospitals (hospital level) or patients (patient level); median difference; "
         "patients better / worse / equal.",
         f"- Reproduction check (run by the job before step 7 scored any held-out prediction): {S['reproduction']}",
         "- Region results are paired differences only, never raw means. All subsets are descriptive. No p-values, "
         "no pass/fail, no verdicts.", ""]

    L += ["## Rounds", "",
          "| Round | Test patients (CT / MRI) | Regions in the test fold | Default: GPU; training (h) | ResEnc L: GPU; "
          "training (h) | Default: held out − cross-validation (90% interval) | ResEnc L: held out − cross-validation "
          "(90% interval) |", "|---|---|---|---|---|---|---|"]
    for k, r in S["rounds"].items():
        reg = ", ".join(f"{name} {n}" for name, n in r["regions"].items())
        tr = {m: r["training"][m] for m in MODELS}
        cell = {m: f"{'; '.join(tr[m]['gpus']) or '-'}; {fnum(tr[m]['training_h'], 1)}{' *' if tr[m]['incomplete'] else ''}"
                for m in MODELS}
        L.append(f"| {k} | {r['patients']} ({r['CT']} / {r['MRI']}) | {reg} | {cell['Default']} | {cell['ResEnc L']} | "
                 f"{diff_text(r['dice']['Default'])} | {diff_text(r['dice']['ResEnc L'])} |")
    L += ["", "Training (h): the jobs' recorded time; * a job stopped at the time limit recorded no time. GPU types "
          "differ, so times are not comparable. Patient-level intervals; descriptive.", ""]

    for model in MODELS:
        M = S["main"][model]
        L += [f"## Main analysis, {model}: held out minus cross-validation", "", "### Dice", ""]
        dice_table(L, M["dice"], subs, noise=noise_all["dice"])
        L += ["### All metrics", ""]
        for name in full_names:
            L += [f"#### {name}", ""]
            raw = name == "All patients"
            full_table(L, M["full"][name], noise_all, raw, (f"{model}, held out", f"{model}, cross-validation"))

    L += ["## Secondary: ResEnc L minus default", "", "### Dice, both held out", ""]
    dice_table(L, S["secondary"]["held out"]["dice"], subs)
    L += ["### Dice, both in cross-validation (same patients; for comparison)", ""]
    dice_table(L, S["secondary"]["cross-validation"]["dice"], subs)
    L += ["The all-patient cross-validation row uses the five-round report's own bootstrap label, so it equals that "
          "report's all-5-rounds result.", "", "### All metrics, both held out", ""]
    for name in full_names:
        L += [f"#### {name}", ""]
        full_table(L, S["secondary"]["held out"]["full"][name], None, name == "All patients",
                   ("ResEnc L, held out", "Default, held out"))

    L += ["## Spots found, by size band (all patients)", "", "Reference spots (26-connected) found: found of all (%).", "",
          "| Spot size | Spots | Default, held out | Default, cross-validation | ResEnc L, held out | "
          "ResEnc L, cross-validation |", "|---|---|---|---|---|---|"]
    runs = [(m, x) for m in MODELS for x in MODELS[m]]
    for b in [x[2] for x in SPOT_BINS] + ["All spots"]:
        cells = []
        for m, run in runs:
            v = S["main"][m]["models"][run]["spots_by_size"][b]
            cells.append(f"{v['found']} ({100 * v['found'] / v['spots']:.0f}%)" if v["spots"] else "-")
        n = S["main"]["Default"]["models"][HO_DEF]["spots_by_size"][b]["spots"]
        L.append(f"| {b} | {n} | " + " | ".join(cells) + " |")
    L.append("")

    L += ["## Per model (all patients)", "",
          "| | Default, held out | Default, cross-validation | ResEnc L, held out | ResEnc L, cross-validation |",
          "|---|---|---|---|---|"]
    cells = [S["main"][m]["models"][run] for m, run in runs]

    def row(text, fn):
        L.append(f"| {text} | " + " | ".join(fn(m) for m in cells) + " |")
    row("Dice, mean ± SD", lambda m: f"{m['dice']['mean']:.3f} ± {m['dice']['sd']:.3f}")
    row("Dice, median (IQR)", lambda m: f"{m['dice']['median']:.3f} ({m['dice']['q1']:.3f} to {m['dice']['q3']:.3f})")
    row(f"Dice below {st['failure']:g}", lambda m: f"{m['fail']['total']:.0f}")
    row("Dice 0", lambda m: f"{m['dice0']['total']:.0f}")
    row("Precision, mean (n)", lambda m: f"{fnum(m['precision'].get('mean'))} ({m['precision']['n']})")
    row("Sensitivity, mean", lambda m: fnum(m["sensitivity"].get("mean")))
    row("False-positive volume, mean (mL)", lambda m: fnum(m["fp_ml"].get("mean"), 2))
    row("False-negative volume, mean (mL)", lambda m: fnum(m["fn_ml"].get("mean"), 2))
    row("NSD at 2 mm, mean", lambda m: fnum(m["nsd2"].get("mean")))
    row("HD95 (mm), mean; median (n)", lambda m: f"{fnum(m['hd95'].get('mean'), 1)}; {fnum(m['hd95'].get('median'), 1)} "
                                                 f"({m['hd95']['n']})")
    row("Volume bias (Bland-Altman, 95% limits), mL", lambda m: f"{fnum(m['bland_altman']['bias'], 2, True)} "
                                                                f"({fnum(m['bland_altman']['lower'], 1, True)} to "
                                                                f"{fnum(m['bland_altman']['upper'], 1, True)})")
    row("Reference spots found", lambda m: f"{m['spots_found']['total']:.0f} of {m['spots_total']}")
    row("Invented spots per scan, mean", lambda m: fnum(m["invented_spots"].get("mean"), 2))
    row("Scans with an invented spot", lambda m: f"{m['any_invented']['total']:.0f}")
    row("Empty predictions", lambda m: f"{m['empty']['total']:.0f}")
    L.append("")

    L += ["## Notes", ""] + [f"- {x}" for x in S["notes"]] + [""]
    L += ["## Appendix: case mix per fold", "",
          "Counts only; the same tables as `Hospital-Out Folds Balance.md` (bleed-size thirds within CT and within MRI).",
          ""] + S["case_mix"] + [""]
    L += ["## Files", "",
          f"- `{REPORT}` (this file) and `{SUMMARY}` (every number, unrounded): summary numbers only.",
          "- `Per-Patient Metrics.csv` and `Evaluated Runs.json` (step 7): with Case IDs; they stay on ARC.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


# ---- main ----

def main():
    ap = argparse.ArgumentParser(description="Step 25: hospital-out rounds against cross-validation (exploratory)")
    ap.add_argument("--root", default=os.environ.get("ENSF_ROOT") or str(Path.home() / "ensf620" / "ESCAPE-NA1-HT"))
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-reproduction", action="store_true")
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    ap.add_argument("--expect", action="append", default=[], help="tests only: e.g. all=+0.015,+0.005,+0.026")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or 4))
    args = ap.parse_args()
    cfg = C.load_config()
    st = STEP21.settings(cfg)
    P = Paths(Path(args.root).expanduser().resolve(), cfg["nnunet"]["mixed"].strip())
    if args.check_reproduction:
        expect = dict(EXPECTED_REPRODUCTION)
        for e in args.expect:
            k, _, v = e.partition("=")
            expect[k] = tuple(v.split(","))
        sys.exit(0 if check_reproduction(P, st, expect, args.workers) else 1)
    if args.prepare:
        prepare(P)
        return
    evaluate(P, st, cfg, args.workers)


if __name__ == "__main__":
    main()
