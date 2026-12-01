"""Step 23 - Hospital-out folds (internal-external cross-validation): '03 - Splits/Hospital-Out Folds.csv'.

Exploratory study, separate from the study's folds: the study's Folds.csv is neither read nor changed here.
Question: how much does Dice change when the model has never seen the patient's hospital, or (outside North
America) the patient's country and continent?

Design (approved by Yassien, 17 Nov 2026; do not change):
  - 5 new folds. Round k trains on the other 4 folds and tests on fold k.
  - Canada and US: grouped by hospital. A hospital's patients are always in one fold.
  - Outside North America: grouped by country, with fixed placements:
        Fold 1  all of Europe (Germany 23, Ireland 3, Sweden 2, UK 1) + North American hospitals
        Fold 2  Korea (19)                                           + North American hospitals
        Fold 3  Australia (19)                                       + North American hospitals
        Folds 4 and 5                                                  North American hospitals only
  - North American hospitals fill the folds to 66-72 patients each, balancing as far as possible the study's 7 groups
    (CT HI / PH / Other, MRI GRE HI / not HI, MRI SWI HI / not HI, exactly as 02-make-folds.py) and bleed size
    (thirds of bleed volume, within CT and within MRI).
  - Seed: [folds] seed in config/study.ini (620).
  - Validation: about 10% of each round's training patients, chosen exactly as 02-make-folds.py chooses them
    (same share, same 7 groups, same per-round seeds).

How the North American hospitals are placed: a balance score adds, for every fold, a chi-square-like term for each of
the 7 groups and 6 bleed-size thirds (observed minus expected, squared, over expected; expected = the group's total
times the fold's share of all patients), a small term for the distance of the fold size from 344/5, and a large
penalty outside 66-72. Seeded iterated local search: from random greedy placements, hospitals are moved and swapped
between folds while the score falls, then repeatedly shaken (a few hospitals moved at random) and improved again; the
best result is kept. Europe, Korea and Australia never move. Same seed and same inputs -> same folds.

Reads (never writes):  02 - Tables/Cases.csv (HT PROJECT) and 02 - Tables/Clinical.csv (CURATED; column `country`,
                       read with skipinitialspace=True; Subject ID = Case ID).
Writes (only with --write, inside '03 - Splits'):
  Hospital-Out Folds.csv                    Case ID, Hospital, Country, Region, Modality, Fold Group, Fold, Round 1-5
  Hospital-Out Folds.sha256                 its fingerprint (commit this, never the CSV: it lists patient IDs)
  Hospital-Out Folds Balance.md             the tables printed below (counts only)
  Hospital-Out nnU-Net Splits/<Mixed dataset>/splits_final.json   train and validation per round (fold 0 = Round 1)
  Hospital-Out nnU-Net Splits/<Mixed dataset>/test_cases.json     test cases per round (never in splits_final.json)
The folds are locked: if the CSV already exists and differs, nothing is written (--replace only before training).

Usage (Office PC, from the code folder):
    python -B studies/hospital-grouped-cv/scripts/23-make-hospital-out-folds.py              preview: checks and balance tables, writes nothing
    python -B studies/hospital-grouped-cv/scripts/23-make-hospital-out-folds.py --write      locks the folds (writes the files above)
The printed output has counts only: no Case IDs, no hospital codes.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import collections
import csv
import importlib.util
import json
import os
import platform
import random
import re
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))   # common.py
import common as C


def sibling(filename):
    """Another step's script, as a module (its name starts with a number, so it cannot be imported by name)."""
    spec = importlib.util.spec_from_file_location("step" + filename[:2], C.step_path(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STEP2 = sibling("02-make-folds.py")
GROUP_ORDER = STEP2.GROUP_ORDER          # the study's 7 groups, unchanged
fold_group = STEP2.fold_group

# ---- the approved design -------------------------------------------------------------------------------------------
CLINICAL_CSV = C.CURATED_ROOT / "02 - Tables" / "Clinical.csv"
COUNTRY_COLUMN = "country"
EXPECTED_TOTAL = 344
EXPECTED_COUNTRY = {"Germany": 23, "Ireland": 3, "Sweden": 2, "United Kingdom": 1, "Korea": 19, "Australia": 19}
REGION_OF = {"Canada": "North America", "United States": "North America",
             "Germany": "Europe", "Ireland": "Europe", "Sweden": "Europe", "United Kingdom": "Europe",
             "Korea": "Korea", "Australia": "Australia"}
FIXED_FOLD = {"Europe": 1, "Korea": 2, "Australia": 3}      # whole regions, never moved
FOLD_MIN, FOLD_MAX = 66, 72
RESTARTS, KICKS, KICK_SIZE = 20, 300, 3                 # fold search effort (see search())
W_SIZE, W_RANGE = 0.05, 100.0                               # balance score: fold size near 344/5; penalty outside range
SIZE_BANDS = ["CT small", "CT middle", "CT large", "MRI small", "MRI middle", "MRI large"]
REGION_COLUMNS = ["Canada", "US", "Europe", "Korea", "Australia"]

# Spellings accepted for each country (compared in lower case, punctuation removed). Anything else stops the script.
ALIASES = {
    "Canada": ["canada", "ca", "can"],
    "United States": ["united states", "united states of america", "usa", "us", "u s", "u s a"],
    "Germany": ["germany", "de", "deu", "deutschland"],
    "Ireland": ["ireland", "republic of ireland", "ie", "irl"],
    "Sweden": ["sweden", "se", "swe"],
    "United Kingdom": ["united kingdom", "uk", "u k", "gb", "gbr", "great britain", "england", "scotland", "wales",
                       "northern ireland", "uk n ireland"],     # "UK(N Ireland)" in Clinical.csv
    "Korea": ["korea", "south korea", "republic of korea", "korea republic of", "korea south", "kr", "kor"],
    "Australia": ["australia", "au", "aus"],
}
ALIAS = {a: country for country, names in ALIASES.items() for a in names}


def norm(text):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def stop(lines):
    """Stop with a message (counts and country names only, never IDs)."""
    sys.exit("\n".join(["STOPPED:"] + ["  " + x for x in lines]))


# ---- inputs --------------------------------------------------------------------------------------------------------
def read_countries(path):
    """Subject ID -> raw country text, from Clinical.csv read with skipinitialspace=True."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    if not rows or "Subject ID" not in rows[0] or COUNTRY_COLUMN not in rows[0]:
        stop([f"{path.name}: columns 'Subject ID' and '{COUNTRY_COLUMN}' not found"])
    out = {}
    for r in rows:
        sid = (r["Subject ID"] or "").strip()
        if sid in out:
            stop([f"{path.name}: a Subject ID appears more than once"])
        out[sid] = (r[COUNTRY_COLUMN] or "").strip()
    return out


def load_cohort(cases_csv, clinical_csv):
    """The cases with their hospital, country, region, group and bleed-size third. Stops on any inconsistency."""
    cases = C.read_csv(cases_csv)
    ids = [c["Case ID"] for c in cases]
    if len(ids) != len(set(ids)):
        stop(["Cases.csv: a Case ID appears more than once"])
    if len(cases) != EXPECTED_TOTAL:
        stop([f"Cases.csv has {len(cases)} cases; the design expects {EXPECTED_TOTAL}"])
    raw = read_countries(clinical_csv)
    missing = [cid for cid in ids if cid not in raw]
    if missing:
        stop([f"{len(missing)} cases have no row in Clinical.csv"])
    empty = [cid for cid in ids if not raw[cid]]
    if empty:
        stop([f"{len(empty)} cases have no country in Clinical.csv"])
    unknown = collections.Counter(raw[cid] for cid in ids if norm(raw[cid]) not in ALIAS)
    if unknown:
        stop(["Country values not recognised (value: patients):"] +
             [f"'{v}': {n}" for v, n in sorted(unknown.items())])
    country = {cid: ALIAS[norm(raw[cid])] for cid in ids}

    found = collections.Counter(country.values())
    bad = [(k, found.get(k, 0), v) for k, v in EXPECTED_COUNTRY.items() if found.get(k, 0) != v]
    if bad:
        stop(["Patients per country differ from the design (country: found / expected):"] +
             [f"{k}: {f} / {e}" for k, f, e in bad])

    countries_of = collections.defaultdict(set)
    for c in cases:
        countries_of[c["Hospital"]].add(country[c["Case ID"]])
    mixed = [h for h, s in countries_of.items() if len(s) > 1]
    if mixed:
        stop([f"{len(mixed)} hospitals have patients from more than one country"])

    for c in cases:
        g = fold_group(c)
        if g not in GROUP_ORDER:
            stop([f"Unexpected group '{g}' in Cases.csv"])
    # bleed-size thirds within each modality (by rank; ties broken by Case ID)
    band = {}
    for m in ("CT", "MRI"):
        sub = sorted((c for c in cases if c["Modality"] == m), key=lambda c: (float(c["Bleed Volume (mL)"]), c["Case ID"]))
        for i, c in enumerate(sub):
            band[c["Case ID"]] = f"{m} {['small', 'middle', 'large'][3 * i // len(sub)]}"
    if len(band) != len(cases):
        stop(["Some cases are neither CT nor MRI"])

    cohort = []
    for c in cases:
        cid = c["Case ID"]
        cohort.append({"Case ID": cid, "Hospital": c["Hospital"], "Country": country[cid],
                       "Region": REGION_OF[country[cid]], "Modality": c["Modality"], "Fold Group": fold_group(c),
                       "Band": band[cid], "Volume": float(c["Bleed Volume (mL)"])})
    return sorted(cohort, key=lambda r: r["Case ID"])


# ---- the fold search ------------------------------------------------------------------------------------------------
FEATURES = ["n"] + GROUP_ORDER + SIZE_BANDS


def vector(rows):
    v = [0] * len(FEATURES)
    for r in rows:
        v[0] += 1
        v[1 + GROUP_ORDER.index(r["Fold Group"])] += 1
        v[1 + len(GROUP_ORDER) + SIZE_BANDS.index(r["Band"])] += 1
    return v


class Score:
    """Balance score of one fold from its size n and q = sum over features of v_j^2 / T_j (T_j: the feature's total).

    The chi-square-like part, sum_j (v_j - e_j)^2 / e_j with e_j = T_j * n / N, equals (N / n) * q - 2n, because every
    patient is in exactly one group and one bleed-size third (sum_j v_j = 2n, sum_j e_j = 2n). With q kept per fold
    and the weighted dot products of hospitals with folds (G) and with each other (P), a move or a swap is scored in
    constant time. Standard library only."""

    def __init__(self, totals, n_folds):
        self.N, self.target = totals[0], totals[0] / n_folds
        self.w = [1.0 / t if t else 0.0 for t in totals[1:]]

    def q(self, v):
        return sum(w * x * x for w, x in zip(self.w, v[1:]))

    def dot(self, u, v):
        return sum(w * x * y for w, x, y in zip(self.w, u[1:], v[1:]))

    def __call__(self, n, q):
        s = W_SIZE * (n - self.target) ** 2
        if n < FOLD_MIN:
            s += W_RANGE * (FOLD_MIN - n) ** 2
        elif n > FOLD_MAX:
            s += W_RANGE * (n - FOLD_MAX) ** 2
        if n:
            s += self.N / n * q - 2 * n
        return s


class State:
    """Folds during the search: size n, q and score per fold, and G[h][k] = weighted dot of hospital h with fold k."""

    def __init__(self, fixed, hosp, assign, score, P):
        K, H = len(fixed), len(hosp)
        F = [list(v) for v in fixed]
        for h, k in enumerate(assign):
            if k is not None:
                F[k] = [x + y for x, y in zip(F[k], hosp[h])]
        self.n = [v[0] for v in F]
        self.q = [score.q(v) for v in F]
        self.G = [[score.dot(F[k], hosp[h]) for k in range(K)] for h in range(H)]
        self.cost = [score(self.n[k], self.q[k]) for k in range(K)]
        self.assign, self.score, self.P = list(assign), score, P

    def add(self, h, k, nh, qh):
        """Hospital h joins fold k."""
        G = self.G
        self.q[k] += 2 * G[h][k] + qh
        self.n[k] += nh
        for i, row in enumerate(G):
            row[k] += self.P[i][h]
        self.cost[k] = self.score(self.n[k], self.q[k])
        self.assign[h] = k

    def move(self, h, b, nh, qh):
        a, G = self.assign[h], self.G
        self.q[a] += qh - 2 * G[h][a]
        self.q[b] += qh + 2 * G[h][b]
        self.n[a] -= nh
        self.n[b] += nh
        for i, row in enumerate(G):
            row[a] -= self.P[i][h]
            row[b] += self.P[i][h]
        self.cost[a], self.cost[b] = self.score(self.n[a], self.q[a]), self.score(self.n[b], self.q[b])
        self.assign[h] = b

    def swap(self, h1, h2, nh, qh):
        a, b, G, P = self.assign[h1], self.assign[h2], self.G, self.P
        qd = qh[h1] + qh[h2] - 2 * P[h1][h2]
        self.q[a] += 2 * (G[h2][a] - G[h1][a]) + qd
        self.q[b] += qd - 2 * (G[h2][b] - G[h1][b])
        dn = nh[h2] - nh[h1]
        self.n[a] += dn
        self.n[b] -= dn
        for i, row in enumerate(G):
            d = P[i][h2] - P[i][h1]
            row[a] += d
            row[b] -= d
        self.cost[a], self.cost[b] = self.score(self.n[a], self.q[a]), self.score(self.n[b], self.q[b])
        self.assign[h1], self.assign[h2] = b, a


def local_search(st, nh, qh, K):
    """Moves one hospital, or swaps two, while the score falls (best step first; moves before swaps on ties)."""
    H, score, P = len(nh), st.score, st.P
    while True:
        n, q, G, cost, assign = st.n, st.q, st.G, st.cost, st.assign
        gain, step = -1e-9, None
        for h in range(H):
            a, Gh = assign[h], G[h]
            ca = score(n[a] - nh[h], q[a] - 2 * Gh[a] + qh[h]) - cost[a]
            for b in range(K):
                if b != a:
                    d = ca + score(n[b] + nh[h], q[b] + 2 * Gh[b] + qh[h]) - cost[b]
                    if d < gain:
                        gain, step = d, (h, b)
        for h1 in range(H):
            a, G1, P1 = assign[h1], G[h1], P[h1]
            for h2 in range(h1 + 1, H):
                b = assign[h2]
                if a != b:
                    G2 = G[h2]
                    qd = qh[h1] + qh[h2] - 2 * P1[h2]
                    dn = nh[h2] - nh[h1]
                    d = (score(n[a] + dn, q[a] + 2 * (G2[a] - G1[a]) + qd) - cost[a]
                         + score(n[b] - dn, q[b] - 2 * (G2[b] - G1[b]) + qd) - cost[b])
                    if d < gain:
                        gain, step = d, (h1, -1 - h2)
        if step is None:
            return
        if step[1] >= 0:
            st.move(step[0], step[1], nh[step[0]], qh[step[0]])
        else:
            st.swap(step[0], -1 - step[1], nh, qh)


def search(fixed, hosp, n_folds, seed, restarts=RESTARTS, kicks=KICKS):
    """Iterated local search. fixed: per fold (0-based) the vector of its fixed region; hosp: per movable hospital its
    vector. Each start: a seeded random greedy placement, then local search; then KICKS times: move KICK_SIZE random
    hospitals to random other folds, local search again, keep the result if the score fell. Best of all starts.
    Returns (assignment as a list of 0-based folds, score)."""
    rng = random.Random(seed)
    H, K = len(hosp), n_folds
    score = Score([sum(col) for col in zip(*(fixed + hosp))], n_folds)
    nh, qh = [v[0] for v in hosp], [score.q(v) for v in hosp]
    P = [[score.dot(u, v) for v in hosp] for u in hosp]
    best, best_s = None, float("inf")
    for _ in range(restarts):
        st = State(fixed, hosp, [None] * H, score, P)
        order = list(range(H))
        rng.shuffle(order)
        for h in order:
            ks = list(range(K))
            rng.shuffle(ks)
            k = min(ks, key=lambda k: score(st.n[k] + nh[h], st.q[k] + 2 * st.G[h][k] + qh[h]) - st.cost[k])
            st.add(h, k, nh[h], qh[h])
        local_search(st, nh, qh, K)
        cur, cur_s = list(st.assign), sum(st.cost)
        for _ in range(kicks):
            cand = list(cur)
            for h in rng.sample(range(H), min(KICK_SIZE, H)):
                cand[h] = rng.choice([k for k in range(K) if k != cand[h]])
            st = State(fixed, hosp, cand, score, P)
            local_search(st, nh, qh, K)
            s = sum(st.cost)
            if s < cur_s - 1e-9:
                cur, cur_s = list(st.assign), s
        if cur_s < best_s - 1e-9:
            best, best_s = cur, cur_s
    final = State(fixed, hosp, best, score, P)          # score recomputed from scratch for the report
    return best, sum(final.cost)


def make_folds(cohort, n_folds, seed, restarts=RESTARTS, kicks=KICKS):
    """Case ID -> fold (1-based), and the balance score."""
    if n_folds < max(FIXED_FOLD.values()):
        stop([f"{n_folds} folds are too few for the fixed placements"])
    by_region = collections.defaultdict(list)
    for r in cohort:
        by_region[r["Region"]].append(r)
    fixed = [[0] * len(FEATURES) for _ in range(n_folds)]
    fold = {}
    for region, k in FIXED_FOLD.items():
        fixed[k - 1] = [x + y for x, y in zip(fixed[k - 1], vector(by_region[region]))]
        for r in by_region[region]:
            fold[r["Case ID"]] = k
    hospitals = collections.defaultdict(list)
    for r in by_region["North America"]:
        hospitals[r["Hospital"]].append(r)
    names = sorted(hospitals)
    assign, s = search(fixed, [vector(hospitals[h]) for h in names], n_folds, seed, restarts, kicks)
    for h, k in zip(names, assign):
        for r in hospitals[h]:
            fold[r["Case ID"]] = k + 1
    return fold, s


def pick_validation(fold, cohort, n_folds, seed, val_fraction):
    """Exactly 02-make-folds.py's rule: per round, the same share of every group, from the training folds only."""
    groups = collections.defaultdict(list)
    for r in cohort:
        groups[r["Fold Group"]].append(r["Case ID"])
    role = {cid: {} for cid in fold}
    for k in range(1, n_folds + 1):
        val = set()
        rk = random.Random(seed + 1000 * k)
        for g in GROUP_ORDER:
            pool = sorted(cid for cid in groups[g] if fold[cid] != k)
            rk.shuffle(pool)
            val.update(pool[:int(val_fraction * len(pool) + 0.5)])
        for cid in fold:
            role[cid][k] = "test" if fold[cid] == k else "validation" if cid in val else "train"
    return role


def check(cohort, fold, role, n_folds):
    """The design's rules; any failure stops the script (counts only)."""
    ids = {r["Case ID"] for r in cohort}
    problems = []
    if set(fold) != ids or len(fold) != len(cohort):
        problems.append("not every patient is in exactly one fold")
    if any(not 1 <= k <= n_folds for k in fold.values()):
        problems.append("a fold number is out of range")
    folds_of = collections.defaultdict(set)
    for r in cohort:
        folds_of[r["Hospital"]].add(fold[r["Case ID"]])
    split = sum(len(s) > 1 for s in folds_of.values())
    if split:
        problems.append(f"{split} hospitals are split over folds")
    for region, k in FIXED_FOLD.items():
        if {fold[r["Case ID"]] for r in cohort if r["Region"] == region} != {k}:
            problems.append(f"{region} is not whole in fold {k}")
    for r in cohort:
        k = fold[r["Case ID"]]
        if r["Region"] != "North America" and FIXED_FOLD.get(r["Region"]) != k:
            problems.append(f"fold {k} holds patients from outside North America that do not belong there")
            break
    sizes = collections.Counter(fold.values())
    out = [k for k in range(1, n_folds + 1) if not FOLD_MIN <= sizes.get(k, 0) <= FOLD_MAX]
    if out:
        problems.append(f"fold sizes outside {FOLD_MIN}-{FOLD_MAX}: " +
                        ", ".join(f"fold {k} = {sizes.get(k, 0)}" for k in out))
    for cid, r in role.items():
        roles = [r[k] for k in range(1, n_folds + 1)]
        if roles.count("test") != 1 or r[fold[cid]] != "test":
            problems.append("a patient is not tested exactly once, by the round of its fold")
            break
    if problems:
        stop(problems)


# ---- reports and files ----------------------------------------------------------------------------------------------
def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
           ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]


def balance_tables(cohort, fold, role, n_folds):
    """Counts only."""
    def region_col(r):
        return {"Canada": "Canada", "United States": "US"}.get(r["Country"], r["Region"])

    def rows_for(members, label):
        reg = collections.Counter(region_col(r) for r in members)
        grp = collections.Counter(r["Fold Group"] for r in members)
        bnd = collections.Counter(r["Band"] for r in members)
        mod = collections.Counter(r["Modality"] for r in members)
        return ([label, len(members), len({r["Hospital"] for r in members})] + [reg.get(x, 0) for x in REGION_COLUMNS]
                + [mod.get("CT", 0), mod.get("MRI", 0)],
                [label] + [grp.get(g, 0) for g in GROUP_ORDER],
                [label] + [bnd.get(b, 0) for b in SIZE_BANDS] + [sum(r["Volume"] < 1 for r in members)])

    t1, t2, t3 = [], [], []
    for k in list(range(1, n_folds + 1)) + ["All"]:
        members = cohort if k == "All" else [r for r in cohort if fold[r["Case ID"]] == k]
        a, b, c = rows_for(members, k)
        t1.append(a), t2.append(b), t3.append(c)
    t4 = []
    for k in range(1, n_folds + 1):
        cnt = collections.Counter(role[cid][k] for cid in role)
        t4.append([k, cnt["train"], cnt["validation"], cnt["test"]])
    return (["### Patients, hospitals and regions per fold", ""]
            + table(["Fold", "Patients", "Hospitals"] + REGION_COLUMNS + ["CT", "MRI"], t1)
            + ["", "### The study's 7 groups per fold", ""]
            + table(["Fold"] + GROUP_ORDER, t2)
            + ["", "### Bleed size per fold (thirds of bleed volume within CT and within MRI)", ""]
            + table(["Fold"] + SIZE_BANDS + ["Bleeds under 1 mL"], t3)
            + ["", "### Patients per round (Mixed model)", ""]
            + table(["Round", "Train", "Validation", "Test"], t4))


def nnunet_splits(fold, role, n_folds):
    ids = sorted(fold)
    splits, tests = [], []
    for k in range(1, n_folds + 1):
        tr = [cid for cid in ids if role[cid][k] == "train"]
        va = [cid for cid in ids if role[cid][k] == "validation"]
        te = [cid for cid in ids if role[cid][k] == "test"]
        assert not (set(tr) & set(va)) and not (set(te) & (set(tr) | set(va))) and len(tr) + len(va) + len(te) == len(ids)
        assert set(te) == {cid for cid in ids if fold[cid] == k}
        splits.append({"train": tr, "val": va})
        tests.append({"round": k, "nnunet_fold": k - 1, "test": te})
    tested = collections.Counter(cid for t in tests for cid in t["test"])
    assert set(tested) == set(ids) and set(tested.values()) == {1}
    return json.dumps(splits, indent=2) + "\n", json.dumps(tests, indent=2) + "\n"


def paths(dataset):
    base = C.SPLITS_DIR
    nn = base / "Hospital-Out nnU-Net Splits" / dataset
    return {"csv": base / "Hospital-Out Folds.csv", "sha": base / "Hospital-Out Folds.sha256",
            "md": base / "Hospital-Out Folds Balance.md",
            "splits": nn / "splits_final.json", "tests": nn / "test_cases.json"}


def main():
    ap = argparse.ArgumentParser(description="Step 23: hospital-out folds (internal-external cross-validation)")
    ap.add_argument("--write", action="store_true", help="lock the folds: write the files in '03 - Splits'")
    ap.add_argument("--replace", action="store_true", help="with --write: overwrite different locked files (only before any training)")
    args = ap.parse_args()
    cfg = C.load_config()
    n_folds, seed = cfg.getint("folds", "n_folds"), cfg.getint("folds", "seed")
    val_fraction = cfg.getfloat("folds", "validation_fraction")
    dataset = cfg["nnunet"]["mixed"].strip()

    cohort = load_cohort(C.CASES_CSV, CLINICAL_CSV)
    fold, s = make_folds(cohort, n_folds, seed)
    role = pick_validation(fold, cohort, n_folds, seed, val_fraction)
    check(cohort, fold, role, n_folds)

    rows = [{**{k: r[k] for k in ("Case ID", "Hospital", "Country", "Region", "Modality", "Fold Group")},
             "Fold": fold[r["Case ID"]], **{f"Round {k}": role[r["Case ID"]][k] for k in range(1, n_folds + 1)}}
            for r in cohort]
    columns = ["Case ID", "Hospital", "Country", "Region", "Modality", "Fold Group", "Fold"] + \
              [f"Round {k}" for k in range(1, n_folds + 1)]
    text = C.csv_text(rows, columns)
    sha = C.sha256_text(text)
    splits_text, tests_text = nnunet_splits(fold, role, n_folds)
    tables = balance_tables(cohort, fold, role, n_folds)
    P = paths(dataset)

    locked = P["csv"].exists()
    same = locked and P["csv"].read_text(encoding="utf-8") == text
    head = [f"Hospital-out folds: {len(cohort)} patients, {len({r['Hospital'] for r in cohort})} hospitals, "
            f"{n_folds} folds; seed {seed}; search {RESTARTS} starts x {KICKS} kicks; balance score {s:.2f} (lower is better)",
            f"Fixed: Europe in fold {FIXED_FOLD['Europe']}, Korea in fold {FIXED_FOLD['Korea']}, "
            f"Australia in fold {FIXED_FOLD['Australia']}; North American hospitals whole; fold sizes {FOLD_MIN}-{FOLD_MAX}",
            f"Validation share of each round's training part: {val_fraction:.0%} (02-make-folds.py's rule)",
            "Checks passed: every patient in exactly one fold; every hospital whole; Europe, Korea and Australia whole "
            "in their folds; fold sizes in range; every patient tested exactly once."]
    print("\n".join(head))
    print()
    print("\n".join(tables))
    print()
    if not args.write:
        state = ("It matches the locked file." if same else "It DIFFERS from the locked file.") if locked else "No locked file yet."
        print(f"Preview only: nothing written. {state}")
        return

    if locked and not same and not args.replace:
        sys.exit("Hospital-Out Folds.csv already exists and differs from this result. The folds are locked; "
                 "use --replace only if no training has started.")
    for key, new in (("splits", splits_text), ("tests", tests_text)):
        if P[key].exists() and P[key].read_text(encoding="utf-8") != new and not args.replace:
            sys.exit(f"{P[key].name} already exists and differs from this result; nothing written.")
    report = ["# Hospital-Out Folds Balance", "",
              "Generated by `ESCAPE-NA1 HT CODE/studies/hospital-grouped-cv/scripts/23-make-hospital-out-folds.py`. Do not edit by hand.", "",
              f"- Python {platform.python_version()}",
              f"- `Hospital-Out Folds.csv` SHA-256: `{sha}`"] + ["- " + x for x in head] + [""] + tables
    C.write_text(P["csv"], text)
    C.write_text(P["sha"], f"{sha}  Hospital-Out Folds.csv\n")
    C.write_text(P["md"], "\n".join(report) + "\n")
    C.write_text(P["splits"], splits_text)
    C.write_text(P["tests"], tests_text)
    print(("Hospital-Out Folds.csv unchanged" if same else "Hospital-Out Folds.csv written") +
          f"; SHA-256 {sha}")


if __name__ == "__main__":
    main()
