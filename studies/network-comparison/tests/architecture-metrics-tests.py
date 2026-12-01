"""Known-answer tests of the new metrics in studies/network-comparison/scripts/21-compare-architectures.py (no patient data).

Checks: perfect and empty predictions; NSD and HD95 of shifted boxes with uneven spacing, worked out by hand;
the cropped, EDT-based surface distances against a brute-force calculation on random masks (also touching the image
border); false-positive and false-negative volume, precision, sensitivity; Bland-Altman; the paired comparison (Dice
equal to step 14's compare; count totals = n x the interval of the mean; better / worse / equal by direction).
Usage, with the Python environment active:  python studies/network-comparison/tests/architecture-metrics-tests.py
"""
import sys
sys.dont_write_bytecode = True
import importlib.util
from pathlib import Path

import numpy as np
from scipy import ndimage

CODE = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("step21", CODE / "studies/network-comparison/scripts/21-compare-architectures.py")
S21 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S21)

failures = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol


def box(shape, z, y, x):
    m = np.zeros(shape, bool)
    m[z[0]:z[1], y[0]:y[1], x[0]:x[1]] = True
    return m


def brute(ref, pred, spacing, tau=2.0):
    """Surface distances by checking every pair of surface voxels (small masks only)."""
    sr = np.argwhere(S21.surface(ref)) * np.asarray(spacing)
    sp = np.argwhere(S21.surface(pred)) * np.asarray(spacing)
    d = np.sqrt(((sp[:, None, :] - sr[None, :, :]) ** 2).sum(-1))
    a, b = d.min(1), d.min(0)
    return {"hd95": max(np.percentile(a, 95), np.percentile(b, 95)),
            "nsd": ((a <= tau + 1e-6).sum() + (b <= tau + 1e-6).sum()) / (a.size + b.size)}


print("Surface definition")
m = box((7, 7, 7), (1, 6), (1, 6), (1, 6))                  # a 5 x 5 x 5 cube: 125 - 27 inner = 98 surface voxels
check("cube surface = 98 voxels", int(S21.surface(m).sum()) == 98)
edge = box((5, 5, 5), (0, 3), (0, 3), (0, 3))              # touching the border: the border counts as outside
check("box at the image border: 26 surface voxels", int(S21.surface(edge).sum()) == 26)
one = box((3, 3, 3), (1, 2), (1, 2), (1, 2))
check("single voxel is its own surface", int(S21.surface(one).sum()) == 1)

print("Perfect and empty predictions")
spacing = (2.5, 0.5, 0.5)
ref = box((20, 30, 30), (5, 10), (8, 20), (8, 20))
r = S21.surface_metrics(ref, ref, spacing)
check("perfect: NSD 1, HD95 0", close(r["nsd"], 1.0) and close(r["hd95"], 0.0) and not r["empty"])
r = S21.surface_metrics(ref, np.zeros_like(ref), spacing)
check("empty prediction: NSD 0, HD95 not computed, counted", r["nsd"] == 0.0 and r["hd95"] is None and r["empty"])
try:
    S21.surface_metrics(np.zeros_like(ref), ref, spacing)
    check("empty reference refused", False)
except ValueError:
    check("empty reference refused", True)

print("Shifted boxes with uneven spacing (answers by hand)")
# Two equal boxes shifted by one slice along z (2.5 mm): the top and bottom faces move by 2.5 mm, the side
# surfaces are unchanged. Every surface voxel is either on the common sides (distance 0) or on a moved face.
ref = box((20, 20, 20), (5, 10), (5, 15), (5, 15))
pred = box((20, 20, 20), (6, 11), (5, 15), (5, 15))
r = S21.surface_metrics(ref, pred, (2.5, 1.0, 1.0))
b = brute(ref, pred, (2.5, 1.0, 1.0))
check("z shift 2.5 mm: HD95 = 2.5", close(r["hd95"], 2.5), f"{r['hd95']}")
check("z shift 2.5 mm: NSD below 1 (faces 2.5 mm away)", r["nsd"] < 1.0)
check("z shift: NSD and HD95 equal brute force", close(r["nsd"], b["nsd"]) and close(r["hd95"], b["hd95"]))
# Same shift along y with 0.5 mm voxels: 0.5 mm, inside 2 mm: NSD 1, HD95 0.5.
pred = box((20, 20, 20), (5, 10), (6, 16), (5, 15))
r = S21.surface_metrics(ref, pred, (2.5, 0.5, 0.5))
check("y shift 0.5 mm: NSD 1, HD95 0.5", close(r["nsd"], 1.0) and close(r["hd95"], 0.5), f"{r}")
# Shift by 5 voxels along x at 0.5 mm = 2.5 mm, and by 4 voxels = 2.0 mm (2 mm counts as within).
pred = box((20, 20, 20), (5, 10), (5, 15), (9, 19))
r = S21.surface_metrics(ref, pred, (1.0, 1.0, 0.5))
b = brute(ref, pred, (1.0, 1.0, 0.5))
check("x shift 2.0 mm: HD95 = 2.0 and every distance within 2 mm", close(r["hd95"], 2.0) and close(r["nsd"], 1.0),
      f"{r}")
check("x shift 2.0 mm equals brute force", close(r["nsd"], b["nsd"]) and close(r["hd95"], b["hd95"]))
# A far invented box adds distances: the HD95 is dominated if it holds more than 5% of the surface.
pred = ref | box((20, 20, 20), (5, 10), (17, 20), (5, 15))
r = S21.surface_metrics(ref, pred, (1.0, 1.0, 1.0))
b = brute(ref, pred, (1.0, 1.0, 1.0))
check("invented box: equals brute force", close(r["nsd"], b["nsd"]) and close(r["hd95"], b["hd95"]), f"{r} vs {b}")

print("Random masks against brute force (crop, border, spacing)")
rng = np.random.default_rng(620)
worst = 0.0
for i in range(40):
    shape = tuple(rng.integers(6, 14, 3))
    sp = tuple(rng.choice([0.4, 0.5, 0.9, 1.0, 2.5, 5.0], 3))
    a = ndimage.binary_opening(rng.random(shape) < 0.35) | (rng.random(shape) < 0.03)
    b = ndimage.binary_dilation(a, iterations=int(rng.integers(0, 2))) ^ (rng.random(shape) < 0.04)
    if i % 4 == 0:                                          # touch the image border
        a[0, :2, :2] = True
        b[-1, -2:, -2:] = True
    if not a.any() or not b.any():
        continue
    r, q = S21.surface_metrics(a, b, sp), brute(a, b, sp)
    worst = max(worst, abs(r["nsd"] - q["nsd"]), abs(r["hd95"] - q["hd95"]))
check("40 random pairs: NSD and HD95 equal brute force", worst < 1e-9, f"largest difference {worst}")

print("Against MONAI 1.5.2 (masks not touching the border; MONAI works in float32)")
try:
    import torch
    from monai.metrics import compute_hausdorff_distance, compute_surface_dice
except ImportError:
    check("MONAI installed (src/nnunet/install-architectures.sh)", False)
else:
    as_onehot = lambda x: torch.tensor(np.stack([~x, x])[None].astype(np.float32))
    worst = [0.0, 0.0]
    for i in range(30):
        shape = (12, 16, 16)
        sp = tuple(float(v) for v in rng.choice([0.5, 1.0, 2.5], 3))
        inside = np.zeros(shape, bool)
        inside[1:-1, 1:-1, 1:-1] = True
        a = ndimage.binary_opening(rng.random(shape) < 0.4) & inside
        b = (ndimage.binary_dilation(a) ^ (rng.random(shape) < 0.03)) & inside
        if not a.any() or not b.any():
            continue
        r = S21.surface_metrics(a, b, sp)
        h = float(compute_hausdorff_distance(as_onehot(b), as_onehot(a), include_background=False, percentile=95,
                                             spacing=sp))
        n = float(compute_surface_dice(as_onehot(b), as_onehot(a), class_thresholds=[2.0], include_background=False,
                                       spacing=sp))
        worst = [max(worst[0], abs(h - r["hd95"])), max(worst[1], abs(n - r["nsd"]))]
    check("30 random pairs: HD95 and NSD equal MONAI's (within 1e-4)", max(worst) < 1e-4, f"{worst}")

print("Count metrics")
m = S21.count_metrics(mask=100, pred=80, overlap=60, voxel_ml=0.002)
check("FP 20 voxels x 0.002 = 0.04 mL", close(m["fp_ml"], 0.04))
check("FN 40 voxels x 0.002 = 0.08 mL", close(m["fn_ml"], 0.08))
check("precision 60/80, sensitivity 60/100", close(m["precision"], 0.75) and close(m["sensitivity"], 0.6))
check("signed volume error -20 voxels = -0.04 mL", close(m["signed_ml"], -0.04) and m["empty"] == 0)
m = S21.count_metrics(mask=50, pred=0, overlap=0, voxel_ml=0.001)
check("empty: precision not computed, sensitivity 0, counted", m["precision"] is None and m["sensitivity"] == 0
      and m["empty"] == 1 and close(m["fn_ml"], 0.05) and m["fp_ml"] == 0)

print("Bland-Altman")
ba = S21.bland_altman([1.0, -1.0, 2.0, 0.0])
sd = np.std([1.0, -1.0, 2.0, 0.0], ddof=1)
check("bias = mean; limits = bias +- 1.96 SD (ddof 1)", close(ba["bias"], 0.5) and close(ba["upper"], 0.5 + 1.96 * sd)
      and close(ba["lower"], 0.5 - 1.96 * sd) and ba["n"] == 4)

print("Paired comparison")
st = {"resamples": 2000, "confidence": 0.90, "seed": 620, "failure": 0.5}
cases = [f"c{i:02d}" for i in range(30)]
dice_a = rng.random(30)
dice_b = np.clip(dice_a + rng.normal(0.02, 0.05, 30), 0, 1)
net = {c: {"dice": float(dice_b[i]), "fp_ml": float(i % 3), "hd95": None if i == 4 else float(i),
           "signed_ml": float(i - 15), "dice0": int(i % 5 == 0)} for i, c in enumerate(cases)}
ref = {c: {"dice": float(dice_a[i]), "fp_ml": float(i % 2), "hd95": float(i) + 1,
           "signed_ml": float(15 - i) if i < 10 else float(i - 15), "dice0": int(i % 6 == 0)} for i, c in enumerate(cases)}
label = "variant X vs Y: all"
r = S21.paired(net, ref, cases, "dice", label, st)
s14 = S21.STEP14.compare({c: {"dice": net[c]["dice"]} for c in cases}, {c: {"dice": ref[c]["dice"]} for c in cases},
                         cases, label, st)
check("Dice: same difference and interval as step 14's compare", r["mean_difference"] == s14["difference"]
      and r["ci_low"] == s14["ci_low"] and r["ci_high"] == s14["ci_high"])
check("Dice: better and worse as step 14", r["better"] == s14["better"] and r["worse"] == s14["worse"])
r = S21.paired(net, ref, cases, "hd95", "variant X vs Y: hd95: all", st)
check("HD95: patients without a value left out (n = 29)", r["n"] == 29)
check("HD95: lower is better (all 29 better)", r["better"] == 29 and r["worse"] == 0 and close(r["mean_difference"], -1))
r = S21.paired(net, ref, cases, "fp_ml", "variant X vs Y: fp_ml: all", st)
diff = np.array([i % 3 - i % 2 for i in range(30)], float)
check("FP: mean and median difference", close(r["mean_difference"], diff.mean()) and close(r["median_difference"],
                                                                                         np.median(diff)))
check("FP: better / worse / equal add up to n", r["better"] + r["worse"] + r["equal"] == 30
      and r["better"] == int((diff < 0).sum()))
r = S21.paired(net, ref, cases, "signed_ml", "variant X vs Y: signed_ml: all", st)
check("signed error: compared by absolute value (all 30 equal)", r["equal"] == 30 and r["better"] == 0)
r = S21.paired(net, ref, cases, "dice0", "variant X vs Y: dice0: all", st)
d0 = np.array([int(i % 5 == 0) - int(i % 6 == 0) for i in range(30)], float)
check("count: totals and difference in totals", r["network_total"] == 6 and r["reference_total"] == 5
      and r["total_difference"] == d0.sum())
check("count: interval of the total = n x interval of the mean", close(r["total_ci_low"], 30 * r["ci_low"])
      and close(r["total_ci_high"], 30 * r["ci_high"]))
lo, hi = S21.STEP8.percentile_interval(S21.STEP8.bootstrap_means(d0, 2000, 620, "variant X vs Y: dice0: all"), 0.90)
check("count: interval from step 8's bootstrap with this label", close(r["ci_low"], lo) and close(r["ci_high"], hi))

print("Spot sizes are step 9's")
check("five bands, 0.1 / 0.5 / 2 / 10 mL", [b[:2] for b in S21.SPOT_BINS] ==
      [(0, 0.1), (0.1, 0.5), (0.5, 2), (2, 10), (10, float("inf"))])

print()
if failures:
    print(f"ARCHITECTURE METRIC TESTS FAILED: {len(failures)}: " + "; ".join(failures))
    sys.exit(1)
print("ARCHITECTURE METRIC TESTS PASSED")
