"""End-to-end test of step 25 (studies/hospital-grouped-cv/scripts/25-compare-hospital-out.py) on synthetic data: predictions made by hand.

Commands (run through studies/hospital-grouped-cv/tests/run-hospital-out-evaluation-test.sh; ROOT is a fake ~/ensf620/ESCAPE-NA1-HT):
  unit                 step 25's case-mix appendix against step 23's balance tables (344 synthetic patients)
  folds <ROOT>         hospital-out folds of the 60 synthetic cases, as step 23 writes them, plus the files the setup
                       (step 24) leaves: hospout/tables/, hospout/inputs/splits/, hospout/setup.ok, the preprocessed
                       split list. Europe (Germany 2 hospitals, Ireland, UK) in fold 1, Korea (2 hospitals) in fold 2,
                       Australia (1 hospital) in fold 3, 11 North American hospitals filling the folds
  make <ROOT>          predictions: study (Mixed Rounds 1-5, Mixed-repeat Round 1), improve (Mixed-ResEncL Rounds
                       1-5), hospout (Mixed-Default and Mixed-ResEncL, the hospital-out rounds)
  round1 <csv> <dir>   <dir>/Per-Patient Metrics.csv with Round 1's rows only (step 14's view, for the expected
                       reproduction numbers)
  drop5 <csv> <dir>    the same file without Mixed-ResEncL's Round 5 rows (an unfinished hospital-out round)
  expect <report>      step 14's all / CT / MRI rows -> --expect arguments
  check <ROOT>         step 25's summary and report against the known answers

Kinds of prediction (from each synthetic mask):
  Mixed (CV)            shifted one voxel along the first axis           Mixed-repeat   shifted along the second axis
  Mixed-ResEncL (CV)    perfect; study Round 2: plus one invented spot
  Mixed-Default (held out)  North America: as Mixed (CV), so the difference is exactly 0; elsewhere shifted along the
                            second axis
  Mixed-ResEncL (held out)  North America: perfect; elsewhere dilated by one voxel
"""
import sys
sys.dont_write_bytecode = True
import collections
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import nibabel as nib

CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE / "src"))
import common as C


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


KA = load("ka", CODE / "src/tests/evaluation-known-answers.py")
ARCH = load("archka", CODE / "studies/network-comparison/tests/architecture-evaluation-known-answers.py")
S25 = load("step25", CODE / "studies/hospital-grouped-cv/scripts/25-compare-hospital-out.py")
S23, S14 = S25.STEP23, S25.STEP14
DS = C.load_config()["nnunet"]["mixed"].strip()
CASE_ID = re.compile(r"\b90-\d{3}\b")
NA_SIZES = [6, 6, 5, 5, 4, 4, 4, 4, 3, 3, 2]          # 46 North American patients, 11 hospitals
NA_FOLD = [1, 2, 3, 4, 5, 5, 5, 4, 3, 4, 2]           # fold of each North American hospital: 12 to 14 per fold


def ho_design(cases):
    """Case ID -> (hospital, country, region, fold)."""
    ids = sorted(cases)
    out = {}
    outside = [("SYNDE1", "Germany", "Europe", 1)] * 2 + [("SYNDE2", "Germany", "Europe", 1)] * 2 + \
              [("SYNIE1", "Ireland", "Europe", 1), ("SYNUK1", "United Kingdom", "Europe", 1)] + \
              [("SYNKR1", "Korea", "Korea", 2)] * 2 + [("SYNKR2", "Korea", "Korea", 2)] * 2 + \
              [("SYNAU1", "Australia", "Australia", 3)] * 4
    for c, d in zip(ids, outside):
        out[c] = d
    rest = ids[len(outside):]
    i = 0
    for h, (n, k) in enumerate(zip(NA_SIZES, NA_FOLD)):
        for c in rest[i:i + n]:
            out[c] = (f"SYNNA{h:02d}", "Canada" if h % 2 == 0 else "United States", "North America", k)
        i += n
    assert i == len(rest) == sum(NA_SIZES), (i, len(rest))
    return out


def folds(root):
    root = Path(root)
    cases = {r["Case ID"]: r for r in C.read_csv(root / "tables" / "Cases.csv")}
    d = ho_design(cases)
    fold = {c: d[c][3] for c in cases}
    cohort = [{"Case ID": c, "Fold Group": S23.fold_group(cases[c])} for c in sorted(cases)]
    role = S23.pick_validation(fold, cohort, 5, 620, 0.10)
    rows = [{"Case ID": c, "Hospital": d[c][0], "Country": d[c][1], "Region": d[c][2],
             "Modality": cases[c]["Modality"], "Fold Group": S23.fold_group(cases[c]), "Fold": fold[c],
             **{f"Round {k}": role[c][k] for k in range(1, 6)}} for c in sorted(cases)]
    text = C.csv_text(rows, ["Case ID", "Hospital", "Country", "Region", "Modality", "Fold Group", "Fold"] +
                      [f"Round {k}" for k in range(1, 6)])
    sha = hashlib.sha256(text.encode()).hexdigest()
    ho = root / "hospout"
    (ho / "tables").mkdir(parents=True)
    (ho / "tables" / "Hospital-Out Folds.csv").write_text(text, encoding="utf-8")
    (ho / "tables" / "Hospital-Out Folds.sha256").write_text(f"{sha}  Hospital-Out Folds.csv\n", encoding="utf-8")
    (ho / "setup.ok").write_text(f"{sha}  Hospital-Out Folds.csv\n", encoding="utf-8")
    sp, te = S23.nnunet_splits(fold, role, 5)
    for folder in (ho / "inputs" / "splits" / DS, ho / "nnUNet_preprocessed" / DS):
        folder.mkdir(parents=True)
        (folder / "splits_final.json").write_text(sp, encoding="utf-8")
    (ho / "inputs" / "splits" / DS / "test_cases.json").write_text(te, encoding="utf-8")
    study = {c: t["round"] for t in json.loads((root / "inputs" / "splits" / DS / "test_cases.json").read_text())
             for c in t["test"]}
    moved = sum(study[c] != fold[c] for c in cases)
    print(f"Hospital-out folds: {len(cases)} cases, sizes {sorted(collections.Counter(fold.values()).items())}; "
          f"{moved} patients in another round than in the study (pairing must be by Case ID)")
    assert moved > len(cases) // 2


def write_run(folder, run, rnd, fold, cases, plans, preds, ref_of):
    out = folder / run / f"round_{rnd}"
    out.mkdir(parents=True)
    for c in cases:
        KA.save(preds[c], ref_of[c], out / f"{c}.nii.gz")
    info = {"model": "Mixed", "dataset": DS, "round": rnd, "nnunet_fold": fold, "trainer": "nnUNetTrainer_250epochs_WandB",
            "configuration": "3d_fullres", "checkpoint": "checkpoint_final.pth", "device": "cpu", "seconds": 0,
            "cases": cases}
    if plans:
        info["plans"] = plans
    (out / "cases.json").write_text(json.dumps(info, indent=2) + "\n")


def make(root):
    root = Path(root)
    inputs = root / "inputs"
    log = {r["Case ID"]: r for r in C.read_csv(inputs / "Export Log.csv")}
    region = {r["Case ID"]: r["Region"] for r in C.read_csv(root / "hospout" / "tables" / "Hospital-Out Folds.csv")}
    ref, g = {}, {}
    for c in log:
        ref[c] = nib.load(str(inputs / log[c]["Mask File"]))
        g[c] = np.asarray(ref[c].dataobj) > 0
    study = json.loads((inputs / "splits" / DS / "test_cases.json").read_text())
    ho = json.loads((root / "hospout" / "inputs" / "splits" / DS / "test_cases.json").read_text())
    for t in study:
        k, cs = t["round"], t["test"]
        write_run(root / "predictions", "Mixed", k, t["nnunet_fold"], cs, None,
                  {c: ARCH.predict("shift0", g[c], False) for c in cs}, ref)
        if k == 1:
            write_run(root / "predictions", "Mixed-repeat", k, t["nnunet_fold"], cs, None,
                      {c: ARCH.predict("shift1", g[c], False) for c in cs}, ref)
        write_run(root / "improve" / "predictions", "Mixed-ResEncL", k, t["nnunet_fold"], cs, "nnUNetResEncUNetLPlans",
                  {c: ARCH.predict("invent" if k == 2 else "same", g[c], False) for c in cs}, ref)
    for t in ho:
        k, cs = t["round"], t["test"]
        na = {c: region[c] == "North America" for c in cs}
        write_run(root / "hospout" / "predictions", "Mixed-Default", k, t["nnunet_fold"], cs, None,
                  {c: ARCH.predict("shift0" if na[c] else "shift1", g[c], False) for c in cs}, ref)
        write_run(root / "hospout" / "predictions", "Mixed-ResEncL", k, t["nnunet_fold"], cs, "nnUNetResEncUNetLPlans",
                  {c: ARCH.predict("same" if na[c] else "dilate", g[c], False) for c in cs}, ref)
    (root / "hospout" / "nnUNet_results").mkdir(parents=True, exist_ok=True)
    print("Made: Mixed (5 rounds), Mixed-repeat (Round 1), Mixed-ResEncL (5 rounds), and the held-out Mixed-Default "
          "and Mixed-ResEncL (5 hospital-out rounds)")


def unit():
    """Step 25's case-mix appendix equals step 23's balance tables on step 23's own synthetic 344-patient cohort
    (bleed-size thirds made from Cases.csv by step 25, from step 23's cohort by step 23)."""
    import tempfile
    T = load("folds_tests", CODE / "studies/hospital-grouped-cv/tests/hospital-out-folds-tests.py")
    with tempfile.TemporaryDirectory() as tmp:
        cases, clinical = T.synthetic()
        project, curated = T.write_inputs(Path(tmp), cases, clinical)
        cohort = S23.load_cohort(project / "02 - Tables" / "Cases.csv", curated / "02 - Tables" / "Clinical.csv")
    fold = {r["Case ID"]: 1 + int(hashlib.md5(r["Hospital"].encode()).hexdigest(), 16) % 5 for r in cohort}
    role = S23.pick_validation(fold, cohort, 5, 620, 0.10)
    want = S23.balance_tables(cohort, fold, role, 5)
    mine = [{k: r[k] for k in ("Case ID", "Hospital", "Country", "Region", "Modality", "Fold Group", "Volume")}
            for r in cohort]
    got = S25.case_mix(mine, fold, role, 5)
    if got != want:
        sys.exit("FAIL: step 25's case-mix tables differ from step 23's balance tables")
    print(f"  ok   case-mix appendix = step 23's balance tables (344 synthetic patients, {len(want)} lines)")


def filtered(src, dst, keep):
    rows = [r for r in C.read_csv(Path(src)) if keep(r)]
    Path(dst).mkdir(parents=True, exist_ok=True)
    (Path(dst) / "Per-Patient Metrics.csv").write_text(C.csv_text(rows, list(rows[0].keys())), encoding="utf-8")


def check(root):
    root = Path(root)
    out = root / "hospout" / "results"
    S = json.loads((out / S25.SUMMARY).read_text())
    report = (out / S25.REPORT).read_text()
    f = {r["Case ID"]: r for r in C.read_csv(root / "hospout" / "tables" / "Hospital-Out Folds.csv")}
    study = {c: t["round"] for t in json.loads((root / "inputs" / "splits" / DS / "test_cases.json").read_text())
             for c in t["test"]}
    dice = collections.defaultdict(dict)
    for name, path in (("cv", root / "results"), ("cvres", root / "improve" / "results-resencl-rounds"),
                       ("ho", root / "hospout" / "results")):
        for r in C.read_csv(path / "Per-Patient Metrics.csv"):
            dice[(name, r["Run"])][r["Case ID"]] = float(r["Dice"])
    d = {"HO-Default": dice[("ho", "Mixed-Default")], "HO-ResEncL": dice[("ho", "Mixed-ResEncL")],
         "CV-Default": dice[("cv", "Mixed")], "CV-ResEncL": dice[("cvres", "Mixed-ResEncL")],
         "Repeat": dice[("cv", "Mixed-repeat")]}
    cases = sorted(f)
    fails = []

    def ok(name, cond):
        print(f"  {'ok  ' if cond else 'FAIL'} {name}")
        if not cond:
            fails.append(name)

    def near(a, b, tol=1e-9):
        return a is not None and b is not None and abs(a - b) <= tol

    def mean_diff(a, b, ps):
        return float(np.mean([d[a][c] - d[b][c] for c in ps]))

    na = [c for c in cases if f[c]["Region"] == "North America"]
    outside = [c for c in cases if f[c]["Region"] != "North America"]
    ok("patients and hospitals (4 in Europe, 2 Korea, 1 Australia, 11 North America)", S["patients"] == 60 and S["hospitals"] == 18)
    names = [s["name"] for s in S["subsets"]]
    ok("subsets: Sweden has no patients and is left out; Ireland and the UK have no intervals",
       "Sweden" not in names and all(s["kind"] == "nointerval" for s in S["subsets"] if s["name"] in ("Ireland", "United Kingdom")))
    M = S["main"]["Default"]["dice"]
    ok("Default, all: mean = mean of step 7's per-patient differences, paired by Case ID",
       near(M["All patients"]["mean_difference"], mean_diff("HO-Default", "CV-Default", cases)))
    r = M["North America (unseen hospital)"]
    ok("Default, North America: identical predictions -> difference 0, both intervals 0 to 0",
       r["mean_difference"] == 0 and r["ci_low"] == 0 == r["ci_high"] and r["hospital_level"]["ci_low"] == 0 ==
       r["hospital_level"]["ci_high"] and r["n"] == len(na) == 46 and r["hospitals"] == 11)
    ok("Default, outside North America: mean of the 14 differences",
       near(M["Outside North America, pooled (unseen country and continent)"]["mean_difference"],
            mean_diff("HO-Default", "CV-Default", outside)))
    for region, n, h in (("Europe", 6, 4), ("Korea", 4, 2), ("Australia", 4, 1)):
        r = M[f"{region} (unseen country and continent)"]
        ps = [c for c in cases if f[c]["Region"] == region]
        ok(f"Default, {region}: {n} patients, {h} hospitals, mean right",
           r["n"] == n and r["hospitals"] == h and near(r["mean_difference"], mean_diff("HO-Default", "CV-Default", ps)))
    ok("Australia: one hospital -> no hospital-level interval; Korea: two -> one",
       M["Australia (unseen country and continent)"]["hospital_level"] is None
       and M["Korea (unseen country and continent)"]["hospital_level"] is not None)
    ok("Ireland: no interval given", "ci_low" not in M["Ireland"] and M["Ireland"]["n"] == 1)
    R = S["main"]["ResEnc L"]["dice"]
    ok("ResEnc L, all: mean right", near(R["All patients"]["mean_difference"], mean_diff("HO-ResEncL", "CV-ResEncL", cases)))
    r2 = [c for c in na if study[c] == 2]
    ok("ResEnc L, North America: gains only where the CV prediction had an invented spot (study Round 2)",
       all(d["HO-ResEncL"][c] == 1.0 for c in na) and near(R["North America (unseen hospital)"]["mean_difference"],
                                                           float(np.sum([1 - d["CV-ResEncL"][c] for c in r2])) / len(na)))
    X = S["secondary"]
    ok("secondary, held out: ResEnc L minus default, mean right",
       near(X["held out"]["dice"]["All patients"]["mean_difference"], mean_diff("HO-ResEncL", "HO-Default", cases)))
    cv = X["cross-validation"]["dice"]["All patients"]
    c14 = S14.compare({c: {"dice": d["CV-ResEncL"][c]} for c in cases}, {c: {"dice": d["CV-Default"][c]} for c in cases},
                      cases, S25.CV_GAIN_ALL_LABEL, S25.STEP21.settings(C.load_config()))
    ok("secondary, cross-validation, all: the five-round report's label and number (step 14)",
       near(cv["mean_difference"], c14["difference"]) and near(cv["ci_low"], c14["ci_low"]) and near(cv["ci_high"], c14["ci_high"]))
    r1 = [c for c in cases if study[c] == 1]
    nf = S["noise_floor"]
    ok("noise floor: the study's Round 1 only, retrained minus default",
       nf["patients"] == len(r1) and near(nf["metrics"]["All"]["dice"]["mean_difference"], mean_diff("Repeat", "CV-Default", r1)))
    full = S["main"]["Default"]["full"]
    ok("all metrics for all patients, North America and outside North America only",
       sorted(full) == sorted(["All patients", "North America (unseen hospital)",
                               "Outside North America, pooled (unseen country and continent)"]))
    ok("all metrics: the Dice row equals the Dice table",
       near(full["All patients"]["dice"]["mean_difference"], M["All patients"]["mean_difference"]))
    res = S["main"]["ResEnc L"]["models"]["HO-ResEncL"]
    ok("ResEnc L held out finds every reference spot", res["spots_found"]["total"] == res["spots_total"])
    ok("by round: 5 hospital-out rounds, with their regions",
       sorted(S["rounds"]) == ["1", "2", "3", "4", "5"] and S["rounds"]["1"]["regions"].get("Europe") == 6
       and S["rounds"]["2"]["regions"].get("Korea") == 4 and S["rounds"]["3"]["regions"].get("Australia") == 4)
    sizes = collections.Counter(int(f[c]["Fold"]) for c in cases)
    mix = "\n".join(S["case_mix"])
    ok("appendix: case mix per fold with the fold sizes", all(f"| {k} | {sizes[k]} |" in mix for k in range(1, 6)))
    rep = S14.compare({c: {"dice": d["CV-ResEncL"][c]} for c in r1}, {c: {"dice": d["CV-Default"][c]} for c in r1},
                      r1, "variant Mixed-ResEncL vs Mixed: all", S25.STEP21.settings(C.load_config()))
    ok("reproduction line: step 14's Round 1 number, in the report", S["reproduction"].startswith(
       f"{rep['difference']:+.3f} (90% interval {rep['ci_low']:+.3f} to {rep['ci_high']:+.3f})")
       and S["reproduction"] in report)
    for head in ["## Rounds", "## Main analysis, Default", "## Main analysis, ResEnc L", "### Dice", "### All metrics",
                 "## Secondary: ResEnc L minus default", "## Spots found, by size band", "## Per model (all patients)",
                 "## Notes", "## Appendix: case mix per fold", "not external testing", "Noise floor"]:
        ok(f"report has '{head}'", head in report)
    # region tables: paired differences only, never raw means
    region_heads = [m.end() for m in re.finditer(r"#### (North America|Outside North America)[^\n]*\n\n", report)]
    ok("region tables have no raw-mean columns", region_heads and all(
       report[i:].startswith("| Measure | Patients | Mean difference") for i in region_heads))
    ok("report: no verdict words", not re.search(r"\b(winner|superior|significant|better than|worse than|outperform|"
                                                 r"generali[sz]es)\b", report, re.I))
    text = report + (out / S25.SUMMARY).read_text()
    ok("no Case ID and no hospital code in the report or the summary", not CASE_ID.search(text) and "SYN" not in text)
    print()
    if fails:
        print(f"HOSPITAL-OUT EVALUATION CHECK FAILED: {len(fails)}: " + "; ".join(fails))
        sys.exit(1)
    print("HOSPITAL-OUT EVALUATION CHECK PASSED")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["unit"]:
        unit()
    elif a[:1] == ["folds"]:
        folds(a[1])
    elif a[:1] == ["make"]:
        make(a[1])
    elif a[:1] == ["round1"]:
        filtered(a[1], a[2], lambda r: int(r["Round"]) == 1)
    elif a[:1] == ["drop5"]:
        filtered(a[1], a[2], lambda r: not (r["Run"] == "Mixed-ResEncL" and int(r["Round"]) == 5))
    elif a[:1] == ["expect"]:
        ARCH.expect(a[1])
    elif a[:1] == ["check"]:
        check(a[1])
    else:
        sys.exit("usage: folds <root> | make <root> | round1 <csv> <dir> | drop5 <csv> <dir> | expect <report> | "
                 "check <root>")
