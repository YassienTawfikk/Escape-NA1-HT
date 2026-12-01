"""Known-answer checks of the evaluation's measurements and statistics (steps 7 and 8); no data files needed.

Every check feeds numbers whose right answer is known in advance (worked out by hand, or true by construction)
and compares: Dice and volumes, the Table 1 reading of an interval and the overall answer, the bootstrap
interval (exact for constant differences, close to the t-interval for normal data, and covering the true mean
about 90% of the time), the two one-sided tests, the Bland-Altman ratios and the bleed-size thirds.

Usage (with the Python environment active; src/tests/run-evaluation-test.sh runs it):
    python src/tests/check-statistics.py
"""
import sys
sys.dont_write_bytecode = True
import importlib.util
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[2] / "src" / "evaluate"   # steps 7 and 8
sys.path.insert(0, str(SCRIPTS.parent))   # src: common.py
passed = 0


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(ok, what):
    global passed
    if not ok:
        sys.exit(f"CHECK FAILED: {what}")
    passed += 1
    print(f"  ok  {what}")


def near(a, b, tol=1e-12):
    return abs(a - b) <= tol


def main():
    E = load("07-evaluate")
    S = load("08-statistics")

    print("Dice and volume")
    check(E.dice(4, 4, 4) == 1.0, "same outline: Dice 1")
    check(E.dice(0, 0, 4) == 0.0, "missed bleed (nothing predicted): Dice 0")
    check(E.dice(0, 3, 4) == 0.0, "prediction elsewhere, no overlap: Dice 0")
    check(E.dice(2, 4, 4) == 0.5, "4 and 4 voxels, 2 shared: Dice 2x2/8 = 0.5")
    check(near(E.dice(3, 6, 4), 0.6), "6 and 4 voxels, 3 shared: Dice 6/10 = 0.6")
    check(E.dice(0, 0, 0) == 1.0, "no bleed drawn, none predicted: Dice 1")
    g = np.zeros((4, 4, 3), bool)
    g[1:3, 1:3, 1] = True                                     # 4 voxels
    p = np.zeros_like(g)
    p[1:3, 1, 1] = True                                       # 2 of them
    p[0, 0, 0] = True                                         # and 1 outside
    check(E.counts(p, g) == (3, 4, 2), "voxel counts of two masks: (3 predicted, 4 drawn, 2 shared)")
    check(near(E.volume_ml(1000, 0.5), 0.5), "1000 voxels of 0.5 mm3 = 0.5 mL")
    check(bool(E.binary(np.array([0, 1, 1], np.uint8), "x").sum() == 2), "0/1 mask read as 2 marked voxels")
    for bad in (np.array([0, 2], np.uint8), np.array([0.0, 0.5])):
        try:
            E.binary(bad, "x")
            check(False, f"a mask holding {bad.max()} is refused")
        except ValueError:
            check(True, f"a mask holding {bad.max()} is refused")

    print("Table 1 reading (margin 0.05) and the answer")
    for lo, hi, want in ((-0.04, 0.04, "Equivalent"), (-0.2, -0.1, "Worse"), (0.1, 0.2, "Better"),
                         (-0.06, 0.01, "Inconclusive"), (0.02, 0.08, "Inconclusive"), (-0.08, -0.02, "Inconclusive"),
                         (-0.05, 0.0, "Inconclusive"), (-0.3, 0.3, "Inconclusive")):
        check(S.verdict(lo, hi, 0.05) == want, f"interval {lo:+} to {hi:+}: {want}")
    for v, want in ((("Equivalent", "Equivalent"), True), (("Equivalent", "Better"), True), (("Better", "Better"), True),
                    (("Equivalent", "Inconclusive"), False), (("Worse", "Equivalent"), False), (("Better", "Worse"), False)):
        got = S.answer({"CT": v[0], "MRI": v[1]}) == "One model is enough"
        check(got == want, f"CT {v[0]}, MRI {v[1]}: one model is {'enough' if want else 'not shown to be enough'}")
    check(near(S.smallest_margin(-0.021, 0.009), 0.021), "interval -0.021 to +0.009: Equivalent for margins above 0.021")

    print("Bootstrap interval")
    B, seed = 10000, 620
    for value, want in ((0.0, "Equivalent"), (-0.2, "Worse"), (0.2, "Better"), (0.04, "Equivalent")):
        lo, hi = S.percentile_interval(S.bootstrap_means(np.full(150, value), B, seed, "x"), 0.90)
        check(near(lo, value) and near(hi, value) and S.verdict(lo, hi, 0.05) == want,
              f"every patient differs by exactly {value:+}: interval {value:+} to {value:+}, {want}")
    lo, hi = S.percentile_interval(S.bootstrap_means(np.full(150, 0.04), B, seed, "x"), 0.90)
    check(S.verdict(lo, hi, 0.03) == "Better", "the same +0.04 at margin 0.03: Better")
    alternating = np.array([1.0, -1.0] * 12)
    lo, hi = S.percentile_interval(S.bootstrap_means(alternating, B, seed, "x"), 0.90)
    check(S.verdict(lo, hi, 0.05) == "Inconclusive" and lo < -0.25 and hi > 0.25,
          f"24 patients at +1 or -1 (mean 0): wide interval {lo:+.2f} to {hi:+.2f}, Inconclusive")
    rng = np.random.default_rng(1)
    d = rng.normal(0.01, 0.1, 200)
    m1 = S.bootstrap_means(d, B, seed, "CT")
    check(np.array_equal(m1, S.bootstrap_means(d, B, seed, "CT")), "same seed and analysis: identical resamples")
    check(not np.array_equal(m1, S.bootstrap_means(d, B, seed, "MRI")), "CT and MRI use separate random streams")
    lo, hi = S.percentile_interval(m1, 0.90)
    check(d.min() <= lo <= d.mean() <= hi <= d.max(), "interval holds the observed mean, within the data's range")
    tlo, thi, p = S.t_check(d, 0.90, 0.05)
    width = thi - tlo
    check(abs(lo - tlo) < 0.1 * width and abs(hi - thi) < 0.1 * width,
          f"normal data (n=200): bootstrap {lo:+.4f} to {hi:+.4f} close to t-interval {tlo:+.4f} to {thi:+.4f}")
    covered, sims = 0, 400
    for i in range(sims):
        x = rng.normal(0.02, 0.15, 60)
        lo, hi = S.percentile_interval(S.bootstrap_means(x, 1000, i, "coverage"), 0.90)
        covered += lo <= 0.02 <= hi
    check(0.85 <= covered / sims <= 0.95, f"90% interval covers the true mean in {covered} of {sims} simulated studies")

    print("Two one-sided tests (cross-check)")
    for mean, want in ((0.0, True), (0.048, False), (-0.2, False)):
        x = rng.normal(0, 1, 300)
        x = mean + 0.05 * (x - x.mean()) / x.std(ddof=1)        # exactly this mean, SD 0.05
        tlo, thi, p = S.t_check(x, 0.90, 0.05)
        inside = -0.05 < tlo and thi < 0.05
        check(near(np.mean([tlo, thi]), mean, 1e-9) and inside == want and (p < 0.05) == inside,
              f"mean {mean:+}: t-interval {tlo:+.4f} to {thi:+.4f}, p = {p:.3g} (below 0.05 exactly when inside)")

    print("Bland-Altman on a log scale")
    ref = np.array([0.2, 1.0, 5.0, 30.0])
    r = S.log_bland_altman(2 * ref, ref)
    check(near(r["ratio"], 2.0) and near(r["loa_low"], 2.0) and near(r["loa_high"], 2.0) and r["patients"] == 4,
          "every model volume twice the radiologist's: average ratio 2, limits 2 to 2")
    r = S.log_bland_altman(ref, ref)
    check(near(r["ratio"], 1.0) and near(r["loa_low"], 1.0), "same volumes: ratio 1")
    r = S.log_bland_altman(np.array([2.0, 0.5]), np.array([1.0, 1.0]))
    spread = 10 ** (1.96 * np.log10(2) * np.sqrt(2))
    check(near(r["ratio"], 1.0) and near(r["loa_high"], spread, 1e-9) and near(r["loa_low"], 1 / spread, 1e-9),
          f"ratios 2 and 0.5: average 1, limits {1 / spread:.3f} to {spread:.3f}")
    r = S.log_bland_altman(np.array([0.0, 2.0, 4.0]), np.array([1.0, 1.0, 2.0]))
    check(r["no_bleed_predicted"] == 1 and r["patients"] == 2 and near(r["ratio"], 2.0),
          "a patient with no bleed predicted is counted apart, not averaged in")

    print("Summaries and bleed-size thirds")
    s = S.describe([0.0, 0.2, 0.6, 0.8, 1.0], 0.5)
    check(near(s["mean"], 0.52) and near(s["median"], 0.6) and s["dice_0"] == 1 and s["failures"] == 2,
          "Dice 0, 0.2, 0.6, 0.8, 1: mean 0.52, median 0.6, one Dice 0, two below 0.5")
    cuts = S.size_cuts(range(1, 10))
    groups = [S.size_group(v, cuts) for v in range(1, 10)]
    check(groups == ["small"] * 3 + ["medium"] * 3 + ["large"] * 3, "volumes 1..9 mL: thirds 1-3, 4-6, 7-9")

    print("Small groups never reach W&B with numbers")
    one = {"factor": "MRI sequence", "group": "Other MRI", "patients": 1, "mixed_scored": 1, "mixed_failures": 0,
           "single_scored": 1, "single_failures": 1}
    many = dict(one, group="GRE", patients=40, mixed_scored=40, mixed_failures=6, single_scored=40, single_failures=9)
    early = dict(many, group="SWI", single_scored=3, single_failures=1)          # only 3 scored so far
    rows = S.failure_rows_for_wandb([one, many, early])
    check(rows[0][2:] == [None] * 5 and rows[2][2:] == [None] * 5,
          "a group of 1 patient, or with 3 scored so far: sent without numbers")
    check(rows[1] == ["MRI sequence", "GRE", 40, 40, 6, 40, 9], "a group of 40 patients: sent with its counts")

    print(f"STATISTICS CHECKS PASSED ({passed} checks)")


if __name__ == "__main__":
    main()
