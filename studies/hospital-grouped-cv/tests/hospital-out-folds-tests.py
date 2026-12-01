"""Tests of step 23 (studies/hospital-grouped-cv/scripts/23-make-hospital-out-folds.py) on a synthetic cohort: no patient data.

The synthetic cohort has the real design's shape: 344 patients, 44 hospitals; Germany 23 (3 hospitals), Ireland 3,
Sweden 2, UK 1, Korea 19 (2 hospitals), Australia 19 (3 hospitals) and 277 North American patients in 33 hospitals of
very different sizes (Canada and US). Case IDs are <hospital>-<number>, as in the real data; every synthetic ID and
hospital code starts with "SYN", so any leak into the printed output is easy to find. Clinical.csv is written with
", " between fields (so it is only read correctly with skipinitialspace=True) and holds extra clinical-only subjects.

Checks:
  1. every patient in exactly one fold, all 344 assigned
  2. every hospital whole
  3. Europe, Korea and Australia each whole in their own fold (1, 2, 3); folds 4 and 5 North American only
  4. fold sizes 66-72
  5. the same seed gives the same folds (in the script's functions and in its printed output)
  6. the printed output has counts only (no Case ID, no hospital code), and a preview writes nothing
  7. validation: 02-make-folds.py's rule exactly (known answer: on 02's own folds it gives 02's validation lists);
     train / validation / test disjoint, every patient tested once, validation about 10% of training
  8. --write: the files, their fingerprint and nnU-Net split lists agree; a second --write changes nothing;
     a locked file that differs is refused and left as it is
  9. bad inputs stop the script before any fold is made, with counts only: an unknown country, a hospital in two
     countries, per-country counts that differ from the design, a case without a clinical row, a wrong total

Usage (any machine with Python 3.10+; standard library only):
    python -B studies/hospital-grouped-cv/tests/hospital-out-folds-tests.py
Ends with "HOSPITAL-OUT FOLDS TEST PASSED". Takes a few minutes: the fold search runs several times.
"""
import sys
sys.dont_write_bytecode = True
import collections
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "scripts"
SCRIPT = SCRIPTS / "23-make-hospital-out-folds.py"
sys.path.insert(0, str(HERE.parents[2] / "src"))
import common as C


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, C.step_path(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S23 = load("23-make-hospital-out-folds.py", "step23")
S02 = load("02-make-folds.py", "step02")
SEED, N_FOLDS, VAL = 620, 5, 0.10          # as config/study.ini

# ---- synthetic cohort --------------------------------------------------------------------------------------------
OUTSIDE = [("SYNDE1", "Germany", 12), ("SYNDE2", "Germany", 8), ("SYNDE3", "Germany", 3), ("SYNIE1", "Ireland", 3),
           ("SYNSE1", "Sweden", 2), ("SYNUK1", "UK(N Ireland)", 1), ("SYNKR1", "Republic of Korea", 11),
           ("SYNKR2", "Republic of Korea", 8), ("SYNAU1", "Australia", 9), ("SYNAU2", "Australia", 6),
           ("SYNAU3", "Australia", 4)]
NA_SIZES = [31, 24, 20, 18, 16, 14, 13, 12, 11, 10, 9, 9, 8, 8, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1]


def synthetic(seed=0):
    """Returns (cases rows, clinical rows as (subject, country text))."""
    rng = random.Random(seed)
    hospitals = list(OUTSIDE)
    sizes = NA_SIZES + [277 - sum(NA_SIZES)]
    assert len(sizes) == 33 and sizes[-1] > 0
    for i, n in enumerate(sizes):
        if i % 3 == 2:
            hospitals.append((f"SYNUS{i:02d}", "USA", n))
        else:
            hospitals.append((f"SYNCA{i:02d}", "Canada", n))
    cases, clinical = [], []
    for h, country, n in hospitals:
        p_ct = rng.choice([0.0, 0.3, 0.6, 0.85, 1.0])
        for j in range(n):
            cid = f"{h}-{j + 1:03d}"
            ct = rng.random() < p_ct
            u = rng.random()
            seq = "NCCT" if ct else ("GRE" if u < 0.64 else "SWI" if u < 0.97 else "Other")
            u = rng.random()
            group = "HI" if u < 0.62 else "PH" if u < 0.92 else "Other"
            vol = round(math.exp(rng.gauss(math.log(6.4), 1.3)), 3)
            cases.append({"Case ID": cid, "Hospital": h, "Modality": "CT" if ct else "MRI", "Sequence Group": seq,
                          "Bleed Group": group, "Bleed Volume (mL)": f"{vol}"})
            clinical.append((cid, country))
    for j in range(50):                                     # clinical-only subjects, never in Cases.csv
        clinical.append((f"SYNXX-{j:03d}", rng.choice(["Canada", "USA", "Germany", "Republic of Korea"])))
    assert len(cases) == 344 and len({c["Hospital"] for c in cases}) == 44
    return cases, clinical


def write_inputs(root, cases, clinical):
    project, curated = root / "project", root / "curated"
    (project / "02 - Tables").mkdir(parents=True, exist_ok=True)
    (curated / "02 - Tables").mkdir(parents=True, exist_ok=True)
    cols = ["Case ID", "Hospital", "Modality", "Sequence Group", "Bleed Group", "Bleed Volume (mL)"]
    with open(project / "02 - Tables" / "Cases.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(cases)
    lines = ["Subject ID, country, age_years"] + [f"{s}, {c}, {60 + i % 30}" for i, (s, c) in enumerate(clinical)]
    (curated / "02 - Tables" / "Clinical.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return project, curated


def run(project, curated, *args):
    env = dict(os.environ, ESCAPE_PROJECT=str(project), ESCAPE_CURATED=str(curated))
    r = subprocess.run([sys.executable, "-B", str(SCRIPT), *args], env=env, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


# ---- checks ------------------------------------------------------------------------------------------------------
FAILED = []


def expect(ok, what):
    print(("  ok    " if ok else "  FAIL  ") + what, flush=True)
    if not ok:
        FAILED.append(what)


def no_ids(text, cases):
    ids = {c["Case ID"] for c in cases} | {c["Hospital"] for c in cases}
    return "SYN" not in text and not any(x in text for x in ids)


def check_rules(cohort, fold):
    ids = [r["Case ID"] for r in cohort]
    expect(len(ids) == 344 and set(fold) == set(ids) and all(fold[i] in range(1, 6) for i in ids),
           "1. every patient in exactly one fold, all 344 assigned")
    folds_of = collections.defaultdict(set)
    for r in cohort:
        folds_of[r["Hospital"]].add(fold[r["Case ID"]])
    expect(all(len(s) == 1 for s in folds_of.values()), "2. every hospital whole (44 hospitals)")
    where = collections.defaultdict(set)
    for r in cohort:
        where[r["Region"]].add(fold[r["Case ID"]])
    outside_ok = all(r["Region"] == "North America" or fold[r["Case ID"]] == {"Europe": 1, "Korea": 2, "Australia": 3}[r["Region"]]
                     for r in cohort)
    expect(where["Europe"] == {1} and where["Korea"] == {2} and where["Australia"] == {3} and outside_ok,
           "3. Europe whole in fold 1, Korea in fold 2, Australia in fold 3; folds 4-5 North American only")
    sizes = collections.Counter(fold.values())
    expect(all(66 <= sizes[k] <= 72 for k in range(1, 6)),
           "4. fold sizes 66-72: " + ", ".join(str(sizes[k]) for k in range(1, 6)))


def check_validation(cohort, fold, role):
    ok = True
    for k in range(1, 6):
        te = {c for c in role if role[c][k] == "test"}
        va = {c for c in role if role[c][k] == "validation"}
        tr = {c for c in role if role[c][k] == "train"}
        ok &= te == {c for c in fold if fold[c] == k} and not (te & va) and not (tr & va) and len(te | va | tr) == 344
        ok &= 0.08 <= len(va) / (len(va) + len(tr)) <= 0.12
    tested = collections.Counter(c for c in role for k in range(1, 6) if role[c][k] == "test")
    ok &= set(tested.values()) == {1}
    expect(ok, "7. train / validation / test disjoint, test = fold k, every patient tested once, validation 8-12%")


def main():
    t0 = time.time()
    cases, clinical = synthetic()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        project, curated = write_inputs(root / "good", cases, clinical)
        cohort = S23.load_cohort(project / "02 - Tables" / "Cases.csv", curated / "02 - Tables" / "Clinical.csv")
        print(f"Synthetic cohort: {len(cohort)} patients, {len({r['Hospital'] for r in cohort})} hospitals; "
              f"regions {dict(collections.Counter(r['Region'] for r in cohort))}", flush=True)

        print("Fold rules (in-process):", flush=True)
        fold, s = S23.make_folds(cohort, N_FOLDS, SEED)
        role = S23.pick_validation(fold, cohort, N_FOLDS, SEED, VAL)
        check_rules(cohort, fold)
        fold2, s2 = S23.make_folds(cohort, N_FOLDS, SEED)
        expect(fold == fold2 and s == s2, "5. the same seed gives the same folds (functions)")
        check_validation(cohort, fold, role)

        # known answer: the fast balance score equals the direct sum it stands for, on folds and random patient sets
        totals = S23.vector(cohort)
        score = S23.Score(totals, N_FOLDS)
        rng = random.Random(1)
        sets = [[r for r in cohort if fold[r["Case ID"]] == k] for k in range(1, 6)] + \
               [rng.sample(cohort, rng.randint(0, 120)) for _ in range(200)]
        worst = 0.0
        for members in sets:
            v = S23.vector(members)
            n = v[0]
            direct = S23.W_SIZE * (n - totals[0] / N_FOLDS) ** 2 + S23.W_RANGE * (max(S23.FOLD_MIN - n, 0) ** 2 + max(n - S23.FOLD_MAX, 0) ** 2)
            if n:
                direct += sum((v[j] - totals[j] * n / totals[0]) ** 2 / (totals[j] * n / totals[0])
                              for j in range(1, len(v)) if totals[j])
            worst = max(worst, abs(direct - score(n, score.q(v))))
        expect(worst < 1e-9, f"balance score formula = direct chi-square sum (largest difference {worst:.1e})")

        # the script's own check() must catch a broken assignment
        def caught(bad_fold):
            try:
                S23.check(cohort, bad_fold, S23.pick_validation(bad_fold, cohort, N_FOLDS, SEED, VAL), N_FOLDS)
            except SystemExit:
                return True
            return False
        big = next(h for h, n in collections.Counter(r["Hospital"] for r in cohort if r["Region"] == "North America").items() if n > 1)
        one = next(r["Case ID"] for r in cohort if r["Hospital"] == big)
        de = next(r["Case ID"] for r in cohort if r["Region"] == "Europe")
        moved = dict(fold, **{one: fold[one] % 5 + 1})
        expect(caught(moved), "check() stops when a hospital is split")
        expect(caught(dict(fold, **{de: 4})), "check() stops when Europe is not whole in fold 1")
        expect(caught(dict(fold, **{c: 5 for c in fold if fold[c] == 4})), "check() stops when a fold is out of range")

        # known answer: on 02-make-folds.py's own folds, step 23's validation rule gives 02's validation lists
        f02, r02 = S02.make_folds([dict(c) for c in cases], N_FOLDS, SEED, VAL)
        expect(S23.pick_validation(f02, cohort, N_FOLDS, SEED, VAL) == r02,
               "7. validation = 02-make-folds.py's rule (known answer on 02's folds)")

        print("Script (preview):", flush=True)
        rc1, out1 = run(project, curated)
        rc2, out2 = run(project, curated)
        expect(rc1 == 0 and "Checks passed" in out1 and "nothing written" in out1, "preview runs and its checks pass")
        expect(out1 == out2, "5. the same seed gives the same folds (two runs print the same)")
        expect(no_ids(out1, cases), "6. printed output has counts only (no Case ID, no hospital code)")
        expect(not (project / "03 - Splits").exists(), "6. a preview writes nothing")
        print("\n".join("        " + x for x in out1.splitlines()[:4]), flush=True)

        print("Script (--write and the lock):", flush=True)
        rc, out = run(project, curated, "--write")
        sp = project / "03 - Splits"
        csv_path, sha_path, md_path = sp / "Hospital-Out Folds.csv", sp / "Hospital-Out Folds.sha256", sp / "Hospital-Out Folds Balance.md"
        nn = sp / "Hospital-Out nnU-Net Splits" / "Dataset801_HTMixed"
        files_ok = rc == 0 and all(p.is_file() for p in (csv_path, sha_path, md_path, nn / "splits_final.json", nn / "test_cases.json"))
        expect(files_ok, "8. --write writes the folds, fingerprint, balance report and nnU-Net split lists")
        if files_ok:
            text = csv_path.read_text(encoding="utf-8")
            expect(sha_path.read_text(encoding="utf-8").split()[0] == hashlib.sha256(text.encode("utf-8")).hexdigest(),
                   "8. the fingerprint is the CSV's SHA-256")
            rows = list(csv.DictReader(text.splitlines()))
            wfold = {r["Case ID"]: int(r["Fold"]) for r in rows}
            wrole = {r["Case ID"]: {k: r[f"Round {k}"] for k in range(1, 6)} for r in rows}
            expect(wfold == fold and wrole == role, "8. the written folds are the ones the functions make")
            splits = json.loads((nn / "splits_final.json").read_text(encoding="utf-8"))
            tests = json.loads((nn / "test_cases.json").read_text(encoding="utf-8"))
            ok = len(splits) == 5 and len(tests) == 5
            for k in range(1, 6):
                t = tests[k - 1]
                ok &= t["round"] == k and t["nnunet_fold"] == k - 1
                ok &= set(t["test"]) == {c for c in fold if fold[c] == k}
                ok &= not set(t["test"]) & (set(splits[k - 1]["train"]) | set(splits[k - 1]["val"]))
                ok &= set(splits[k - 1]["val"]) == {c for c in role if role[c][k] == "validation"}
            expect(ok, "8. splits_final.json and test_cases.json match the folds; no test case in training")
            expect(no_ids(md_path.read_text(encoding="utf-8"), cases) and no_ids(out, cases),
                   "6. balance report and --write output have counts only")
            rc, out = run(project, curated)
            expect(rc == 0 and "matches the locked file" in out, "8. a preview after --write matches the locked file")
            rc, out = run(project, curated, "--write")
            expect(rc == 0 and "unchanged" in out and csv_path.read_text(encoding="utf-8") == text,
                   "8. a second --write changes nothing")
            csv_path.write_text(text + "tampered\n", encoding="utf-8")
            rc, out = run(project, curated, "--write")
            expect(rc != 0 and "locked" in out and csv_path.read_text(encoding="utf-8") == text + "tampered\n",
                   "8. a locked file that differs is refused and left as it is")

        print("Bad inputs (each must stop before any fold is made):", flush=True)

        def bad(name, cases_x, clinical_x, needle):
            p, c = write_inputs(root / name, cases_x, clinical_x)
            rc, out = run(p, c)
            expect(rc != 0 and needle in out and "STOPPED" in out and no_ids(out, cases)
                   and not (p / "03 - Splits").exists(), f"9. {name}: stops ('{needle}'), counts only, nothing written")

        na = [c["Case ID"] for c in cases if c["Hospital"].startswith("SYNCA")]
        bad("unknown country", cases, [(s, "Atlantis" if s == na[0] else c) for s, c in clinical], "'Atlantis': 1")
        bad("hospital in two countries", cases, [(s, "USA" if s == na[0] else c) for s, c in clinical],
            "1 hospitals have patients from more than one country")
        kr = next(c["Case ID"] for c in cases if c["Hospital"] == "SYNKR1")
        bad("country count differs", cases, [(s, "Canada" if s == kr else c) for s, c in clinical], "Korea: 18 / 19")
        bad("case without clinical row", cases, [(s, c) for s, c in clinical if s != na[1]], "1 cases have no row")
        bad("wrong total", cases[:-1], clinical, "343 cases")

    print(f"({time.time() - t0:.0f} s)")
    if FAILED:
        sys.exit(f"HOSPITAL-OUT FOLDS TEST FAILED: {len(FAILED)} check(s)")
    print("HOSPITAL-OUT FOLDS TEST PASSED")


if __name__ == "__main__":
    main()
