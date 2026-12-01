"""End-to-end test of step 22 (studies/resencl-five-folds/scripts/22-compare-resencl-rounds.py) on synthetic data: predictions made by hand.

  make                 study's runs in $ENSF_STUDY_PREDICTIONS (Mixed, Rounds 1-5; Mixed-repeat, Round 1) and
                       ResEnc L in $ENSF_PREDICTIONS (Rounds 1-5); the study's Summary.json; hospitals in the test
                       copy of Cases.csv (4 hospitals)
  round1 <csv> <dir>   writes <dir>/Per-Patient Metrics.csv with only Round 1's rows of <csv> (step 14's view of
                       Round 1, for the reproduction check's expected numbers)
  drop5 <csv> <dir>    the same file without Mixed-ResEncL's Round 5 rows (an unfinished round)
  check                compares step 22's summary and report with the known answers; no Case ID in the outputs

Kinds of prediction (from each synthetic mask):
  Mixed          shifted one voxel along the first array axis, every round
  Mixed-repeat   shifted one voxel along the second axis, Round 1
  Mixed-ResEncL  perfect, every round; in Round 2, plus one invented 2 x 2 x 2 spot per scan
"""
import sys
sys.dont_write_bytecode = True
import importlib.util
import json
import os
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
S22 = load("step22", CODE / "studies/resencl-five-folds/scripts/22-compare-resencl-rounds.py")
CASE_ID = re.compile(r"\b90-\d{3}\b")
RUNS = {"Mixed": ("study", None, "shift0", [1, 2, 3, 4, 5]), "Mixed-repeat": ("study", None, "shift1", [1]),
        "Mixed-ResEncL": ("improve", "nnUNetResEncUNetLPlans", "same", [1, 2, 3, 4, 5])}


def env(var):
    v = os.environ.get(var)
    if not v:
        sys.exit(f"{var} is not set (run this through studies/resencl-five-folds/tests/run-resencl-rounds-test.sh)")
    return Path(v)


def make():
    inputs, tables = env("ENSF_INPUTS"), env("ENSF_TABLES")
    folders = {"study": env("ENSF_STUDY_PREDICTIONS"), "improve": env("ENSF_PREDICTIONS")}
    dataset = C.load_config()["nnunet"]["mixed"].strip()
    log = {r["Case ID"]: r for r in C.read_csv(inputs / "Export Log.csv")}
    tests = json.loads((inputs / "splits" / dataset / "test_cases.json").read_text())
    for run, (where, plans, kind, rounds) in RUNS.items():
        for t in tests:
            if t["round"] not in rounds:
                continue
            out = folders[where] / run / f"round_{t['round']}"
            out.mkdir(parents=True)
            for c in t["test"]:
                ref = nib.load(str(inputs / log[c]["Mask File"]))
                g = np.asarray(ref.dataobj) > 0
                if run == "Mixed-ResEncL" and t["round"] == 2:
                    p = ARCH.predict("invent", g, False)
                else:
                    p = ARCH.predict(kind, g, False)
                KA.save(p, ref, out / f"{c}.nii.gz")
            info = {"model": "Mixed", "dataset": dataset, "round": t["round"], "nnunet_fold": t["nnunet_fold"],
                    "trainer": "nnUNetTrainer_250epochs_WandB", "configuration": "3d_fullres",
                    "checkpoint": "checkpoint_final.pth", "device": "cpu", "seconds": 0, "cases": t["test"]}
            if plans:
                info["plans"] = plans
            (out / "cases.json").write_text(json.dumps(info, indent=2) + "\n")
    volume = [int(r["Mask Voxels"]) * float(r["True Voxel Volume (mm3)"]) / 1000 for r in log.values()]
    cuts = [float(x) for x in S22.STEP8.size_cuts(volume)]
    res = env("ENSF_STUDY_RESULTS")
    res.mkdir(parents=True, exist_ok=True)
    (res / "Summary.json").write_text(json.dumps({"bleed_size_cuts_ml": cuts}) + "\n")
    rows = C.read_csv(tables / "Cases.csv")
    for i, r in enumerate(sorted(rows, key=lambda r: r["Case ID"])):
        r["Hospital"] = f"H{i % 4}"
    (tables / "Cases.csv").write_text(C.csv_text(rows, list(rows[0].keys())), encoding="utf-8")   # the test copy
    print(f"Made Mixed (5 rounds), Mixed-repeat (Round 1), Mixed-ResEncL (5 rounds); {len(log)} cases; 4 hospitals")


def filtered(src, dst, keep):
    rows = [r for r in C.read_csv(Path(src)) if keep(r)]
    Path(dst).mkdir(parents=True, exist_ok=True)
    (Path(dst) / "Per-Patient Metrics.csv").write_text(C.csv_text(rows, list(rows[0].keys())), encoding="utf-8")


def check():
    out, inputs = env("ENSF_RESULTS"), env("ENSF_INPUTS")
    S = json.loads((out / S22.SUMMARY).read_text())
    dataset = C.load_config()["nnunet"]["mixed"].strip()
    tests = json.loads((inputs / "splits" / dataset / "test_cases.json").read_text())
    round_of = {c: t["round"] for t in tests for c in t["test"]}
    sc = {}
    for path in (env("ENSF_STUDY_RESULTS") / "Per-Patient Metrics.csv", out / "Per-Patient Metrics.csv"):
        for r in C.read_csv(path):
            sc.setdefault(r["Run"], {})[r["Case ID"]] = float(r["Dice"])
    fails = []

    def ok(name, cond, detail=""):
        print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f": {detail}" if detail and not cond else ""))
        if not cond:
            fails.append(name)

    def near(a, b, tol=1e-9):
        return a is not None and b is not None and abs(a - b) <= tol

    main = [c for c in round_of if round_of[c] >= 2]
    r2 = [c for c in round_of if round_of[c] == 2]
    A, B = S["sets"]["rounds 2-5"], S["sets"]["rounds 1-5"]
    ok("patients: Rounds 2-5 and all 5 rounds", A["patients"]["All"] == len(main) and B["patients"]["All"] == len(round_of))
    ok("noise floor on Round 1 only", S["noise_floor"]["patients"] == sum(1 for c in round_of if round_of[c] == 1))
    d = A["metrics"]["All"]["dice"]
    ok("Rounds 2-5: Dice difference = mean of step 7's per-patient differences",
       near(d["mean_difference"], np.mean([sc["Mixed-ResEncL"][c] - sc["Mixed"][c] for c in main])) and d["n"] == len(main))
    ok("ResEnc L perfect outside Round 2: Dice 1 there", all(sc["Mixed-ResEncL"][c] == 1.0 for c in round_of if round_of[c] != 2))
    m = A["metrics"]["All"]["any_invented"]
    ok(f"scans with an invented spot (ResEnc L): the {len(r2)} Round 2 scans", m["network_total"] == len(r2))
    ok("all reference spots found by ResEnc L", A["models"]["Mixed-ResEncL"]["All"]["spots_found"]["total"]
       == A["models"]["Mixed-ResEncL"]["All"]["spots_total"])
    ok("ResEnc L: no false-negative volume", A["models"]["Mixed-ResEncL"]["All"]["fn_ml"]["mean"] == 0)
    h = S["hospital_bootstrap"]
    ok("hospital bootstrap: 4 hospitals, mean = main difference", h.get("computed") and h["hospitals"] == 4
       and near(h["mean_difference"], d["mean_difference"]) and h["ci_low"] <= h["mean_difference"] <= h["ci_high"])
    ok("count interval = n x mean interval", near(m["total_ci_low"], len(main) * m["ci_low"]))
    ok("rounds 1-5 differ from rounds 2-5", B["metrics"]["All"]["dice"]["n"] == len(round_of))
    ok("by-round table has 5 rounds", sorted(S["rounds"]) == ["1", "2", "3", "4", "5"])
    rep = S["rounds"]["1"]["dice"]
    ok("Round 1 by-round row = the reproduction check's number", S["reproduction"].startswith(
       f"{rep['mean_difference']:+.3f} (90% interval {rep['ci_low']:+.3f} to {rep['ci_high']:+.3f})"))
    report = (out / S22.REPORT).read_text()
    for head in ["## Rounds", "## Main analysis: Rounds 2–5", "## All 5 rounds", "### Key secondary measures",
                 "### Spots found, by size band", "### Dice by subgroup", "## Deviations and gaps", "Hospital-level bootstrap"]:
        ok(f"report has '{head}'", head in report)
    ok("report: no verdict words", not re.search(r"\b(winner|superior|significant|better than|worse than|outperform)\b",
                                                 report, re.I))
    ok("no Case ID in the report or the summary", not CASE_ID.search(report) and not CASE_ID.search(
       (out / S22.SUMMARY).read_text()))
    ok("no hospital code in the report", not re.search(r"\bH[0-3]\b", report))
    print()
    if fails:
        print(f"RESENC L ROUND CHECK FAILED: {len(fails)}: " + "; ".join(fails))
        sys.exit(1)
    print("RESENC L ROUND CHECK PASSED")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["make"]:
        make()
    elif a[:1] == ["round1"]:
        filtered(a[1], a[2], lambda r: int(r["Round"]) == 1)
    elif a[:1] == ["drop5"]:
        filtered(a[1], a[2], lambda r: not (r["Run"] == "Mixed-ResEncL" and int(r["Round"]) == 5))
    elif a[:1] == ["expect"]:
        ARCH.expect(a[1])
    elif a[:1] == ["check"]:
        check()
    else:
        sys.exit("usage: make | round1 <csv> <dir> | drop5 <csv> <dir> | expect <step 14 report> | check")
