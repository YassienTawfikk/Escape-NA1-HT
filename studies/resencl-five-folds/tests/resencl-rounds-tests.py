"""Known-answer tests of the new code in studies/resencl-five-folds/scripts/22-compare-resencl-rounds.py (no patient data): the hospital-level
bootstrap. The metrics and the paired comparison are step 21's, tested by studies/network-comparison/tests/architecture-metrics-tests.py.
Usage, with the Python environment active:  python studies/resencl-five-folds/tests/resencl-rounds-tests.py
"""
import sys
sys.dont_write_bytecode = True
import importlib.util
import zlib
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("step22", CODE / "studies/resencl-five-folds/scripts/22-compare-resencl-rounds.py")
S22 = importlib.util.module_from_spec(spec)
sys.modules["step22"] = S22
spec.loader.exec_module(S22)
HB = S22.hospital_bootstrap
failures = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


rng = np.random.default_rng(620)
print("Hospital-level bootstrap")
d = {f"c{i:03d}": float(v) for i, v in enumerate(rng.normal(0.01, 0.05, 40))}
check("one hospital: not computed", HB(d, {c: "A" for c in d}, 2000, 620, "x", 0.9) is None)

# one patient per hospital: the same draws as step 8's patient bootstrap, so the same interval
one = {c: c for c in d}
h = HB(d, one, 10000, 620, "label one", 0.9)
lo, hi = S22.STEP8.percentile_interval(S22.STEP8.bootstrap_means([d[c] for c in sorted(d)], 10000, 620, "label one"), 0.9)
check("one patient per hospital = step 8's patient bootstrap (same label)", h["ci_low"] == lo and h["ci_high"] == hi,
      f"{h['ci_low']}, {h['ci_high']} vs {lo}, {hi}")
check("mean difference = mean over patients", abs(h["mean_difference"] - np.mean(list(d.values()))) < 1e-15)

# every hospital has the same mean difference: every resample gives it, so the interval has no width
hosp = {c: f"H{i % 5}" for i, c in enumerate(sorted(d))}
flat = {c: 0.02 for c in d}
h = HB(flat, hosp, 2000, 620, "flat", 0.9)
check("same difference everywhere: interval = that value", abs(h["ci_low"] - 0.02) < 1e-12 and abs(h["ci_high"] - 0.02) < 1e-12)
check("counts: 5 hospitals, 8 patients each", h["hospitals"] == 5 and h["smallest"] == 8 and h["largest"] == 8)

# against a direct calculation of the same draws (unequal hospital sizes: pooled patients, not hospital means)
sizes = [3, 12, 5, 20]
cases = [f"p{i:03d}" for i in range(sum(sizes))]
hosp = {c: f"H{j}" for j, n in enumerate(sizes) for c in cases[sum(sizes[:j]):sum(sizes[:j + 1])]}
diff = {c: float(v) for c, v in zip(cases, rng.normal(0, 0.1, len(cases)))}
h = HB(diff, hosp, 3000, 620, "direct", 0.9)
names = sorted(set(hosp.values()))
g = np.random.default_rng([620, zlib.crc32(b"direct")])
means = []
for start in range(0, 3000, 1000):
    for row in g.integers(0, len(names), size=(1000, len(names))):
        pool = [diff[c] for j in row for c in cases if hosp[c] == names[j]]
        means.append(np.mean(pool))
elo, ehi = np.quantile(means, [0.05, 0.95])
check("unequal sizes: equals a direct pooled calculation", abs(h["ci_low"] - elo) < 1e-12 and abs(h["ci_high"] - ehi) < 1e-12,
      f"{h['ci_low']}, {h['ci_high']} vs {elo}, {ehi}")
check("unequal sizes: smallest 3, largest 20", h["smallest"] == 3 and h["largest"] == 20)
h2 = HB(diff, hosp, 3000, 620, "another label", 0.9)
check("another label gives another random stream", (h2["ci_low"], h2["ci_high"]) != (h["ci_low"], h["ci_high"]))

print()
if failures:
    print(f"RESENC L ROUND TESTS FAILED: {len(failures)}: " + "; ".join(failures))
    sys.exit(1)
print("RESENC L ROUND TESTS PASSED")
