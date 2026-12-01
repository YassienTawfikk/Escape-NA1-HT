"""Step 21 - Compare the network architectures on Round 1's 69 test patients (on the cluster, CPU; exploratory).

Implements "Architecture Evaluation Plan.md" (14 November 2026), fixed before any of the new runs was evaluated. Run
after step 7 (src/evaluate/07-evaluate.py, unchanged) has scored the new runs; studies/network-comparison/slurm/20-evaluate-architectures.sbatch does
both. What is reused, not rewritten:
  step 14 (14-compare-variant.py)    read_scores, and compare for Dice: pairing, bootstrap labels, interval
  step 8  (08-statistics.py)         bootstrap_means and percentile_interval (through step 14), size_group
  step 19 (19-compare-spot-errors.py) model_errors: step 9's spots, found and invented spots, the lost-Dice split;
                                     SPOT_BINS: step 9's spot sizes
New code: false-positive and false-negative volume, precision, sensitivity, NSD at 2 mm and HD95 (surface_metrics),
the per-model summaries, the report, the summary file and the figures. Every definition is in Part 2 of the plan.

Usage (after 'source code/config/arc.env' and activating the venv; the job script sets the folders):
    python 21-compare-architectures.py --epochs 250|1000 [--workers 8]
    python 21-compare-architectures.py --spot-reports          step 19, unchanged, on each pair compared
    python 21-compare-architectures.py --check-reproduction <Per-Patient Metrics.csv holding Mixed-ResEncL>
           [--expect all=+0.015,+0.005,+0.026 --expect CT=+0.016 --expect MRI=+0.015]

Reads   $ENSF_STUDY_RESULTS/Per-Patient Metrics.csv, Summary.json    the study's runs (Mixed, Mixed-repeat,
                                                                     Mixed-1000epochs); bleed-size cuts
        $ENSF_STUDY_PREDICTIONS/<run>/round_1/                       their predictions
        $ENSF_RESULTS/Per-Patient Metrics.csv                        the new runs' scores (step 7)
        $ENSF_PREDICTIONS/<run>/round_1/                             their predictions
        $ENSF_INPUTS (Export Log.csv, masks, splits), $ENSF_TABLES/Cases.csv, the models' folders (cost only)
Writes  $ENSF_RESULTS/Architecture Comparison Report.md, Architecture Comparison Summary.json,
        Architecture Forest Plot.png, Spot Detection by Size.png, False Positive and False Negative Volume.png,
        Spot Comparison Pairs.tsv (the pairs step 19 compares; run names only). Summary numbers only, no Case IDs.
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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))   # common.py
import common as C


def sibling(filename):
    """Another step's script, as a module (its name starts with a number, so it cannot be imported by name)."""
    spec = importlib.util.spec_from_file_location("step" + filename[:2], C.step_path(filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module      # so its functions can be sent to worker processes (step 19's one_case)
    spec.loader.exec_module(module)
    return module


STEP14 = sibling("14-compare-variant.py")
STEP8 = STEP14.STEP8                                  # the bootstrap step 14 uses
STEP19 = sibling("19-compare-spot-errors.py")
SPOT_BINS = STEP19.SPOT_BINS                          # step 9's spot sizes

TAU_MM = 2.0
TAU_EPS = 1e-6           # distances within 2 mm "inclusive", allowing for floating-point rounding
REPORT = "Architecture Comparison Report.md"
SUMMARY = "Architecture Comparison Summary.json"
PAIRS = "Spot Comparison Pairs.tsv"
DATASET_MODEL = "Mixed"

# run -> (network, epochs, where its predictions and scores are, its models' folder under the project root)
RUNS = {
    "Mixed": ("Default nnU-Net", 250, "study", "nnUNet_results"),
    "Mixed-repeat": ("Default nnU-Net, retrained", 250, "study", "repeat/nnUNet_results"),
    "Mixed-1000epochs": ("Default nnU-Net", 1000, "study", "longer/nnUNet_results"),
    "Mixed-ResEncL": ("ResEnc L", 250, "improve", "improve/nnUNet_results"),
    "Mixed-ResEncXL": ("ResEnc XL", 250, "improve", "improve/nnUNet_results"),
    "Mixed-AttentionUNet": ("Attention U-Net", 250, "improve", "improve/nnUNet_results"),
    "Mixed-ResEncL1000": ("ResEnc L", 1000, "improve", "improve/nnUNet_results"),
    "Mixed-ResEncXL1000": ("ResEnc XL", 1000, "improve", "improve/nnUNet_results"),
    "Mixed-AttentionUNet1000": ("Attention U-Net", 1000, "improve", "improve/nnUNet_results"),
    "Mixed-MedNeXt1000BF16": ("MedNeXt-L k3 (bfloat16)", 1000, "improve", "improve/nnUNet_results"),
}
NOISE = ("Mixed-repeat", "Mixed")
SECTIONS = {   # section -> (title, [(network run, reference run)])
    "1000": ("1,000 epochs", [(n, r) for n in ("Mixed-ResEncL1000", "Mixed-ResEncXL1000", "Mixed-AttentionUNet1000",
                                                "Mixed-MedNeXt1000BF16")
                              for r in ("Mixed-1000epochs", "Mixed-ResEncL1000") if n != r]),
    "250": ("250 epochs", [("Mixed-ResEncL", "Mixed")] + [(n, r) for n in ("Mixed-ResEncXL", "Mixed-AttentionUNet")
                                                         for r in ("Mixed", "Mixed-ResEncL")]),
    "epochs": ("1,000 vs 250 epochs (same network)", [("Mixed-1000epochs", "Mixed"), ("Mixed-ResEncL1000", "Mixed-ResEncL"),
                                                       ("Mixed-ResEncXL1000", "Mixed-ResEncXL"),
                                                       ("Mixed-AttentionUNet1000", "Mixed-AttentionUNet")]),
}
SECTIONS_OF = {"250": ["250"], "1000": ["1000", "250", "epochs"]}
RUNS_OF = {"250": ["Mixed", "Mixed-repeat", "Mixed-ResEncL", "Mixed-ResEncXL", "Mixed-AttentionUNet"],
           "1000": list(RUNS)}
# key, label, unit, higher is better (None: smaller absolute value is better), "mean" or "count"
METRICS = [
    ("dice", "Dice", "", True, "mean"),
    ("fp_ml", "False-positive volume", "mL", False, "mean"),
    ("fn_ml", "False-negative volume", "mL", False, "mean"),
    ("precision", "Precision", "", True, "mean"),
    ("sensitivity", "Sensitivity", "", True, "mean"),
    ("nsd2", "NSD at 2 mm", "", True, "mean"),
    ("hd95", "HD95", "mm", False, "mean"),
    ("signed_ml", "Signed volume error (predicted - reference)", "mL", None, "mean"),
    ("lost_whole", "Lost Dice: spots missed whole", "", False, "mean"),
    ("lost_edge_missed", "Lost Dice: missed part of found bleeds", "", False, "mean"),
    ("lost_invented", "Lost Dice: invented spots", "", False, "mean"),
    ("lost_edge_extra", "Lost Dice: extra around found bleeds", "", False, "mean"),
    ("invented_ml", "Invented-spot volume", "mL", False, "mean"),
    ("spots_found", "Reference spots found", "spots", True, "count"),
    ("invented_spots", "Invented spots", "spots", False, "count"),
    ("any_invented", "Scans with an invented spot", "scans", False, "count"),
    ("dice0", "Dice 0", "patients", False, "count"),
    ("fail", "Dice below 0.5", "patients", False, "count"),
    ("empty", "Empty predictions", "patients", False, "count"),
]
METRIC = {m[0]: m for m in METRICS}
LOST_PARTS = ["lost_whole", "lost_edge_missed", "lost_invented", "lost_edge_extra"]
EXPECTED_REPRODUCTION = {"all": ("+0.015", "+0.005", "+0.026"), "CT": ("+0.016",), "MRI": ("+0.015",)}
DEVIATIONS = [
    "MedNeXt-L k3 has no 250-epoch run, so it appears in the 1,000-epoch comparison only.",
    "ResEnc L and ResEnc XL: their plans give patches of 40 x 320 x 320 and 56 x 384 x 384 (default 32 x 256 x 224) "
    "and set batch_dice false (the Dice part of the loss computed per patch; default: over the batch); 7 levels, so "
    "6 deep-supervision outputs (default 5).",
    "Attention U-Net (MONAI 1.5.2): no deep supervision (one output); batch normalization and ReLU; 3 x 3 x 3 "
    "convolutions at every level; PyTorch's default initialization. Channels and strides from the default plans.",
    "MedNeXt-L k3 (the authors' code): AdamW, learning rate 0.001, eps 1e-4, as published (default: SGD, 0.01, "
    "Nesterov momentum 0.99); deep supervision at its own resolutions; torch.compile off; bfloat16 instead of fp16, "
    "after its fp16 run overflowed (NaN loss from epoch 0, jobs 51294876 to 51294878, cancelled).",
    "MedNeXt computes in bfloat16; the other networks train in fp16. The 1,000-epoch MedNeXt trainer saves a "
    "checkpoint every 10 epochs instead of 50 (its run spans two jobs); saving does not change the training.",
    "The noise floor is the default network retrained once at 250 epochs; no 1,000-epoch or other network was "
    "retrained.",
    "Distances (NSD, HD95) use each mask's header spacing; for the 18 CTs with uneven slice spacing the header holds "
    "one spacing. Volumes use the true voxel volume.",
]


# ---- the new metrics ----

FACE = ndimage.generate_binary_structure(3, 1)


def surface(mask):
    """Surface voxels: voxels of the mask with at least one of their 6 face neighbours outside (or outside the image)."""
    return mask & ~ndimage.binary_erosion(mask, structure=FACE, border_value=0)


def surface_metrics(ref, pred, spacing, tau=TAU_MM):
    """NSD at tau mm and HD95 (mm) of two boolean (z, y, x) arrays with spacing (z, y, x) in mm.

    Empty prediction: NSD 0, HD95 None. Computed on the bounding box of both masks with a 1-voxel margin, which
    gives the same values as the whole image (every surface voxel lies inside it, and the margin keeps the erosion's
    view of the outside)."""
    ref, pred = np.asarray(ref, dtype=bool), np.asarray(pred, dtype=bool)
    if ref.shape != pred.shape:
        raise ValueError("the two masks are not on the same grid")
    if not ref.any():
        raise ValueError("the reference mask is empty")
    if not pred.any():
        return {"nsd": 0.0, "hd95": None, "empty": True}
    box = ndimage.find_objects((ref | pred).astype(np.uint8))[0]
    crop = tuple(slice(max(s.start - 1, 0), min(s.stop + 1, n)) for s, n in zip(box, ref.shape))
    sr, sp = surface(ref[crop]), surface(pred[crop])
    spacing = tuple(float(s) for s in spacing)
    to_ref = ndimage.distance_transform_edt(~sr, sampling=spacing)
    to_pred = ndimage.distance_transform_edt(~sp, sampling=spacing)
    a, b = to_ref[sp], to_pred[sr]               # prediction surface -> reference surface, and the reverse
    hd95 = float(max(np.percentile(a, 95), np.percentile(b, 95)))
    nsd = float(((a <= tau + TAU_EPS).sum() + (b <= tau + TAU_EPS).sum()) / (a.size + b.size))
    return {"nsd": nsd, "hd95": hd95, "empty": False}


def count_metrics(mask, pred, overlap, voxel_ml):
    """False-positive and false-negative volume (mL), precision, sensitivity, signed volume error, from step 7's
    voxel counts and the true voxel volume (mL). Precision is None when nothing is predicted."""
    return {"fp_ml": (pred - overlap) * voxel_ml, "fn_ml": (mask - overlap) * voxel_ml,
            "precision": overlap / pred if pred > 0 else None, "sensitivity": overlap / mask,
            "signed_ml": (pred - mask) * voxel_ml, "empty": int(pred == 0)}


def bland_altman(signed):
    d = np.asarray(signed, dtype=float)
    bias, sd = float(d.mean()), float(d.std(ddof=1)) if d.size > 1 else float("nan")
    return {"n": int(d.size), "bias": bias, "sd": sd, "lower": bias - 1.96 * sd, "upper": bias + 1.96 * sd}


def describe(values):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return {"n": 0}
    q1, med, q3 = np.quantile(v, [0.25, 0.5, 0.75])
    return {"n": int(v.size), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else float("nan"),
            "median": float(med), "q1": float(q1), "q3": float(q3), "total": float(v.sum())}


def better_worse_equal(a, b, higher_better):
    """Patients whose value is better, worse or exactly equal in the network (a) than in the reference (b)."""
    if higher_better is None:
        a, b = np.abs(a), np.abs(b)
        higher_better = False
    better = (a > b) if higher_better else (a < b)
    worse = (a < b) if higher_better else (a > b)
    return int(better.sum()), int(worse.sum()), int((a == b).sum())


def paired(net, ref, patients, key, label, st):
    """The paired difference net - ref of one metric over the patients where both have a value."""
    _, _, _, higher, kind = METRIC[key]
    ps = [c for c in patients if net[c][key] is not None and ref[c][key] is not None]
    if not ps:
        return {"n": 0}
    a = np.array([net[c][key] for c in ps], dtype=float)
    b = np.array([ref[c][key] for c in ps], dtype=float)
    diff = a - b
    if key == "dice":                              # step 14's own pairing and interval, with its labels
        r = STEP14.compare({c: {"dice": net[c]["dice"]} for c in ps}, {c: {"dice": ref[c]["dice"]} for c in ps},
                           ps, label, st)
        lo, hi, mean = r["ci_low"], r["ci_high"], r["difference"]
    else:
        lo, hi = STEP8.percentile_interval(STEP8.bootstrap_means(diff, st["resamples"], st["seed"], label),
                                           st["confidence"])
        mean = float(diff.mean())
    better, worse, equal = better_worse_equal(a, b, higher)
    out = {"n": len(ps), "network_mean": float(a.mean()), "reference_mean": float(b.mean()),
           "mean_difference": float(mean), "ci_low": float(lo), "ci_high": float(hi),
           "median_difference": float(np.median(diff)), "better": better, "worse": worse, "equal": equal}
    if kind == "count":
        out.update(network_total=float(a.sum()), reference_total=float(b.sum()), total_difference=float(diff.sum()),
                   total_ci_low=float(len(ps) * lo), total_ci_high=float(len(ps) * hi))
    return out


# ---- per patient ----

def case_metrics(job):
    """Image-based numbers of one patient for every run: step 9's spots and lost-Dice split (step 19's
    model_errors), NSD and HD95. Returns no Case ID-bearing text other than the key used to file it."""
    import SimpleITK as sitk
    case, mask_file, preds, voxel_ml = job
    ref_img = sitk.ReadImage(str(mask_file))
    gt = sitk.GetArrayFromImage(ref_img) > 0
    spacing = tuple(reversed(ref_img.GetSpacing()))      # SimpleITK gives (x, y, z); the array is (z, y, x)
    gl = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(gt.astype(np.uint8)), True))
    n_gt = int(gl.max())
    sizes = np.bincount(gl.ravel(), minlength=n_gt + 1)[1:]
    out = {"case": case, "spot_ml": (sizes * voxel_ml).tolist(), "runs": {}}
    for run, path in preds.items():
        pr = sitk.GetArrayFromImage(sitk.ReadImage(str(path))) > 0
        if pr.shape != gt.shape:
            return {"case": case, "error": f"{run}: a prediction is not on its mask's grid"}
        e = STEP19.model_errors(gt, gl, n_gt, pr)
        s = surface_metrics(gt, pr, spacing)
        d = e["M"] + e["P"]
        out["runs"][run] = {"M": e["M"], "P": e["P"], "O": e["O"], "lost_whole": e["whole"],
                            "lost_edge_missed": e["edge_missed"], "lost_invented": e["invented"],
                            "lost_edge_extra": e["edge_extra"], "invented_spots": e["n_invented"],
                            "invented_ml": round(e["invented"] * d) * voxel_ml, "found": e["found"],
                            "nsd2": s["nsd"], "hd95": s["hd95"], "surface_empty": s["empty"]}
    return out


# ---- inputs ----

def env_folder(var, default=None):
    value = os.environ.get(var) or default
    if not value:
        sys.exit(f"{var} is not set. Use studies/network-comparison/slurm/20-evaluate-architectures.sbatch, which sets it.")
    return Path(value).expanduser().resolve()


def settings(cfg):
    a = cfg["analysis"]
    return {"resamples": int(a["bootstrap_resamples"]), "confidence": float(a["confidence"]),
            "seed": cfg.getint("analysis", "bootstrap_seed", fallback=cfg.getint("folds", "seed")),
            "failure": float(a["failure_dice"])}


def check_reproduction(scores_file, expect):
    """ResEnc L minus default at 250 epochs, with step 14's own compare and labels; True if every number matches."""
    cfg = C.load_config()
    st = settings(cfg)
    study = env_folder("ENSF_STUDY_RESULTS")
    inputs = env_folder("ENSF_INPUTS")
    variant = STEP14.read_scores(Path(scores_file), "Mixed-ResEncL")
    original = STEP14.read_scores(study / "Per-Patient Metrics.csv", "Mixed")
    patients = sorted(c for c in variant if c in original)
    log = {r["Case ID"]: r for r in C.read_csv(inputs / "Export Log.csv")}
    label = "variant Mixed-ResEncL vs Mixed"
    rows = {"all": STEP14.compare(variant, original, patients, f"{label}: all", st)}
    for scan in ("CT", "MRI"):
        ps = [c for c in patients if log[c]["Modality"] == scan]
        rows[scan] = STEP14.compare(variant, original, ps, f"{label}: Scan type: {scan}", st)
    got = {"all": tuple(f"{rows['all'][k]:+.3f}" for k in ("difference", "ci_low", "ci_high")),
           "CT": (f"{rows['CT']['difference']:+.3f}",), "MRI": (f"{rows['MRI']['difference']:+.3f}",)}
    ok = True
    print(f"Reproduction check: ResEnc L minus default, 250 epochs, Round 1, from {Path(scores_file).name} "
          f"({len(patients)} patients)")
    for key in ("all", "CT", "MRI"):
        same = got[key] == tuple(expect[key])
        ok &= same
        extra = (f"  (90% interval {rows[key]['ci_low']:+.3f} to {rows[key]['ci_high']:+.3f})" if key != "all" else "")
        print(f"  {key:<4} expected {', '.join(expect[key]):<24} got {', '.join(got[key]):<24} "
              f"{'MATCH' if same else 'DIFFERENT'}{extra}")
    print("REPRODUCTION CHECK " + ("PASSED" if ok else "FAILED: stop, nothing is evaluated"))
    return ok


def cost_of(run, root, dataset, info):
    """Parameters, GPU types, training time, seconds per epoch, peak GPU memory, prediction time per scan."""
    out = {"trainer": info.get("trainer"), "plans": info.get("plans") or "nnUNetPlans",
           "prediction_s_per_scan": (info["seconds"] / len(info["cases"])) if info.get("seconds") and info.get("cases")
           else None}
    fold = (root / RUNS[run][3] / dataset / f"{out['trainer']}__{out['plans']}__{info.get('configuration', '3d_fullres')}"
            / f"fold_{info.get('nnunet_fold', 0)}")
    records = []
    if (fold / "ensf_runs.jsonl").is_file():
        records = [json.loads(line) for line in (fold / "ensf_runs.jsonl").read_text(encoding="utf-8").splitlines()
                   if line.strip()]
    out["jobs"] = len(records)
    out["gpus"] = sorted({r.get("gpu") for r in records if r.get("gpu")})
    out["training_h"] = sum(r.get("seconds", 0) for r in records) / 3600 if records else None
    per_epoch, all_epochs, logs = [], [], sorted(fold.glob("training_log_*.txt"))
    for log in sorted(fold.glob("training_log_*.txt")):
        t = [float(x) for x in re.findall(r"Epoch time: ([0-9.]+) s", log.read_text(encoding="utf-8", errors="replace"))]
        per_epoch += t[1:]                             # each job's first epoch includes its start-up
        all_epochs += t
    out["training_logs"] = len(logs)
    # a job stopped at the time limit writes no line to ensf_runs.jsonl: its time is then missing from training_h
    out["training_h_incomplete"] = len(logs) > len(records)
    out["epoch_time_total_h"] = sum(all_epochs) / 3600 if all_epochs else None
    out["s_per_epoch"] = float(np.mean(per_epoch)) if per_epoch else None
    peaks = [float(x) for log in sorted(fold.glob("training_log_*.txt")) for x in
             re.findall(r"Peak GPU memory during training: ([0-9.]+) GB", log.read_text(encoding="utf-8", errors="replace"))]
    out["peak_gpu_gb"] = max(peaks) if peaks else None
    out["parameters"] = None
    if (fold / "checkpoint_final.pth").is_file():
        import torch
        weights = torch.load(fold / "checkpoint_final.pth", map_location="cpu", weights_only=False)["network_weights"]
        # count each tensor once: in nnU-Net's U-Nets the decoder holds the encoder, so the state dict lists the
        # encoder's weights again under decoder.encoder.* (same storage)
        unique = {v.data_ptr(): v.numel() for k, v in weights.items() if k != "dummy_tensor" and v.is_floating_point()}
        out["parameters"] = int(sum(unique.values()))
    return out


# ---- the report ----

def f3(x, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:+.3f}" if sign else f"{x:.3f}"


def fnum(x, digits=2, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"


def figures(out, S, runs_done, sections):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # one colour per network (grey is kept for the retraining), one marker per training length; bars: lighter at 250
    network_color = {"Default nnU-Net": "#2563eb", "Default nnU-Net, retrained": "#9ca3af", "ResEnc L": "#ea580c",
                     "ResEnc XL": "#7c3aed", "Attention U-Net": "#16a34a", "MedNeXt-L k3 (bfloat16)": "#dc2626"}
    colors = {r: network_color[RUNS[r][0]] for r in RUNS}
    marker = {r: "s" if RUNS[r][1] == 1000 else "o" for r in RUNS}
    shade = {r: 1.0 if RUNS[r][1] == 1000 or r == NOISE[0] else 0.55 for r in RUNS}
    name = {r: f"{RUNS[r][0]}, {RUNS[r][1]}" for r in RUNS}

    # forest plot: one panel per reference (and the epoch effect); rows = subgroups; markers = networks
    panels = []
    for sec in sections:
        comps = [c for c in S["comparisons"][sec] if c.get("finished")]
        refs = []
        for c in comps:
            key = "same network" if sec == "epochs" else c["reference"]
            if key not in refs:
                refs.append(key)
        for key in refs:
            group = [c for c in comps if (sec == "epochs" or c["reference"] == key)]
            title = (f"{SECTIONS[sec][0]}" if sec == "epochs" else f"{SECTIONS[sec][0]}: minus {name[key]}")
            panels.append((title, group, sec == "epochs"))
    if panels:
        groups = S["subgroup_order"]
        fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 0.42 * len(groups) + 3.0), sharey=True,
                                 squeeze=False)
        noise = S["noise_floor"]["subgroups"]
        for ax, (title, comps, epoch_panel) in zip(axes[0], panels):
            k = len(comps) + 1
            for j, comp in enumerate(comps + [None]):
                rows = noise if comp is None else comp["subgroups"]
                for i, g in enumerate(groups):
                    r = rows.get(g)
                    if not r or not r.get("n"):
                        continue
                    y = i + (j - (k - 1) / 2) * 0.8 / k
                    c = "0.55" if comp is None else colors[comp["network"]]
                    ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=c, lw=1.4)
                    ax.plot(r["mean_difference"], y, "D" if comp is None else marker[comp["network"]], color=c, ms=4)
            ax.axvline(0, color="0.3", lw=0.8)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("Paired Dice difference (90% interval)", fontsize=8)
            handles = [plt.Line2D([], [], color=colors[c["network"]], marker=marker[c["network"]], lw=1.4,
                                  label=f"{RUNS[c['network']][0]} ({RUNS[c['network']][1]} minus {RUNS[c['reference']][1]})"
                                  if epoch_panel else name[c["network"]])
                       for c in comps]
            handles.append(plt.Line2D([], [], color="0.55", marker="D", lw=1.4, label="Retraining (noise floor)"))
            ax.legend(handles=handles, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=False)
        axes[0][0].set_yticks(range(len(groups)))
        axes[0][0].set_yticklabels([f"{g} (n={S['subgroup_n'][g]})" for g in groups], fontsize=7.5)
        axes[0][0].invert_yaxis()
        fig.suptitle("Architecture comparison, Round 1 (exploratory): network minus reference", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "Architecture Forest Plot.png", dpi=150)
        plt.close(fig)

    # spot detection by size
    bands = [b[2] for b in SPOT_BINS]
    fig, ax = plt.subplots(figsize=(1.2 + 1.6 * len(bands), 4.6))
    w = 0.8 / max(1, len(runs_done))
    for j, run in enumerate(runs_done):
        sp = S["models"][run]["All"]["spots_by_size"]
        vals = [100 * sp[b]["found"] / sp[b]["spots"] if sp[b]["spots"] else np.nan for b in bands]
        ax.bar(np.arange(len(bands)) + (j - (len(runs_done) - 1) / 2) * w, vals, w, color=colors[run], alpha=shade[run],
               hatch="//" if RUNS[run][1] == 1000 else None, edgecolor="white", label=name[run])
    first = S["models"][runs_done[0]]["All"]["spots_by_size"]
    ax.set_xticks(range(len(bands)))
    ax.set_xticklabels([f"{b}\n({first[b]['spots']} spots)" for b in bands], fontsize=8)
    ax.set_ylabel("Reference spots found (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Spot detection by size, Round 1 ({S['patients']['All']} patients)", fontsize=10)
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    fig.tight_layout()
    fig.savefig(out / "Spot Detection by Size.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # false-positive and false-negative volume
    fig, axes = plt.subplots(1, 2, figsize=(1.5 + 1.1 * len(runs_done) * 2, 4), sharey=True)
    for ax, scan in zip(axes, ("CT", "MRI")):
        x = np.arange(len(runs_done))
        fp = [S["models"][r][scan]["fp_ml"].get("mean", np.nan) for r in runs_done]
        fn = [S["models"][r][scan]["fn_ml"].get("mean", np.nan) for r in runs_done]
        ax.bar(x - 0.2, fp, 0.4, color="#d97706", label="False positive")
        ax.bar(x + 0.2, fn, 0.4, color="#2563eb", label="False negative")
        ax.set_xticks(x)
        ax.set_xticklabels([name[r].replace(", ", "\n") for r in runs_done], fontsize=7)
        n = S["models"][runs_done[0]][scan]["dice"]["n"]
        ax.set_title(f"{scan} ({n} patients)", fontsize=10)
        ax.set_ylabel("Mean volume per patient (mL)")
        ax.legend(fontsize=8)
    fig.suptitle("False-positive and false-negative volume, Round 1", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "False Positive and False Negative Volume.png", dpi=150)
    plt.close(fig)


def write_report(out, S, runs_done, sections):
    name = {r: f"{RUNS[r][0]}, {RUNS[r][1]}" for r in RUNS}
    ci = f"{S['settings']['confidence'] * 100:.0f}% interval"
    L = ["# Architecture Comparison Report", "",
         "Generated by `studies/network-comparison/scripts/21-compare-architectures.py`, following `Architecture Evaluation Plan.md` "
         "(14 November 2026, fixed before any of the new runs was evaluated). Summary numbers only (no Case IDs). "
         "Do not edit by hand.", "",
         f"- When: {S['when']}",
         f"- Epoch set: {S['epoch_set']}. Round 1 only: {S['patients']['All']} test patients "
         f"({S['patients']['CT']} CT, {S['patients']['MRI']} MRI). Exploratory; internal testing (cross-validation "
         "within one trial).",
         f"- Paired differences: network minus reference, patient by patient; mean with its {ci} (percentile bootstrap, "
         f"{S['settings']['resamples']:,} resamples of patients, seed {S['settings']['seed']}, step 14's functions); "
         "median difference; patients better / worse / equal.",
         f"- Bleed-size thirds: cuts {S['size_cuts'][0]:.3g} and {S['size_cuts'][1]:.3g} mL from the study's "
         "Summary.json, applied to each patient's reference volume from Export Log.csv (mask voxels x true voxel "
         "volume).",
         "- No p-values and no verdicts: the reader applies the bar.", ""]
    if S["unfinished"]:
        L += ["**Runs not finished, left out:** " + "; ".join(f"`{r}` ({why})" for r, why in S["unfinished"].items()), ""]

    # runs
    L += ["## Runs", "",
          "| Run | Network | Epochs | Trainer | Plans | GPU | Training time (h) | Sum of epoch times (h) | Seconds per epoch | Parameters | "
          "Peak GPU memory (10^9 bytes) | Prediction (s per scan) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs_done:
        c = S["cost"][r]
        params = f"{c['parameters'] / 1e6:.1f} M" if c["parameters"] else "-"
        L.append(f"| `{r}` | {RUNS[r][0]} | {RUNS[r][1]} | `{c['trainer']}` | `{c['plans']}` | "
                 f"{'; '.join(c['gpus']) or '-'} | {fnum(c['training_h'], 1)}{' *' if c['training_h_incomplete'] else ''} | "
                 f"{fnum(c['epoch_time_total_h'], 1)} | {fnum(c['s_per_epoch'], 0)} | "
                 f"{params} | {fnum(c['peak_gpu_gb'], 1)} | {fnum(c['prediction_s_per_scan'], 1)} |")
    L += ["", "Training time: the training jobs' recorded time (ensf_runs.jsonl), including nnU-Net's final validation. "
          "* a job stopped at the 24-hour limit records no time, so this is only the recorded jobs' time; GPU lists the "
          "recorded jobs only. Sum of epoch times: every epoch in the training logs (epochs repeated after a restart "
          "counted again; no start-up or final validation). Parameters: each weight tensor counted once. "
          "'-': not recorded.", ""]

    # per-model summary
    L += ["## Per-model summary", ""]
    for scan in ("All", "CT", "MRI"):
        M = {r: S["models"][r][scan] for r in runs_done}
        n = M[runs_done[0]]["dice"]["n"]
        L += [f"### {scan} ({n} patients)", "", "| | " + " | ".join(f"{name[r]}" for r in runs_done) + " |",
              "|---|" + "---|" * len(runs_done)]

        def row(text, fn):
            L.append(f"| {text} | " + " | ".join(fn(M[r]) for r in runs_done) + " |")
        row("Dice, mean ± SD", lambda m: f"{m['dice']['mean']:.3f} ± {m['dice']['sd']:.3f}")
        row("Dice, median (IQR)", lambda m: f"{m['dice']['median']:.3f} ({m['dice']['q1']:.3f} to {m['dice']['q3']:.3f})")
        row("Dice 0", lambda m: f"{m['dice0']['total']:.0f}")
        row(f"Dice below {S['settings']['failure']:g}", lambda m: f"{m['fail']['total']:.0f}")
        row("False-positive volume, mean (mL)", lambda m: fnum(m["fp_ml"].get("mean")))
        row("False-negative volume, mean (mL)", lambda m: fnum(m["fn_ml"].get("mean")))
        row("Precision, mean (n)", lambda m: f"{f3(m['precision'].get('mean'))} ({m['precision']['n']})")
        row("Sensitivity, mean", lambda m: f3(m["sensitivity"].get("mean")))
        row("NSD at 2 mm, mean", lambda m: f3(m["nsd2"].get("mean")))
        row("HD95 (mm), mean; median (n)", lambda m: f"{fnum(m['hd95'].get('mean'), 1)}; {fnum(m['hd95'].get('median'), 1)} "
                                                     f"({m['hd95']['n']})")
        row("Empty predictions", lambda m: f"{m['empty']['total']:.0f}")
        row("Signed volume error, mean (mL)", lambda m: fnum(m["signed_ml"].get("mean"), 2, True))
        row("Bland-Altman bias (95% limits), mL", lambda m: f"{fnum(m['bland_altman']['bias'], 2, True)} "
                                                           f"({fnum(m['bland_altman']['lower'], 1, True)} to "
                                                           f"{fnum(m['bland_altman']['upper'], 1, True)})")
        row("Reference spots found", lambda m: f"{m['spots_found']['total']:.0f} of {m['spots_total']}")
        row("Invented spots per scan, mean", lambda m: fnum(m["invented_spots"].get("mean")))
        row("Invented-spot volume per scan, mean (mL)", lambda m: fnum(m["invented_ml"].get("mean")))
        row("Scans with an invented spot", lambda m: f"{m['any_invented']['total']:.0f}")
        L.append("")

    # paired comparisons
    noise = S["noise_floor"]["metrics"]
    L += ["## Paired comparisons", "",
          f"Network minus reference over the patients where both have a value (n). Count metrics: totals and the "
          f"difference in totals. Last column: the default network retrained once ({NOISE[0]} minus {NOISE[1]}), "
          "the noise floor, computed the same way.", ""]
    for sec in sections:
        L += [f"### {SECTIONS[sec][0]}", ""]
        for comp in S["comparisons"][sec]:
            title = f"{name[comp['network']]} minus {name[comp['reference']]}"
            if not comp.get("finished"):
                L += [f"#### {title}", "", f"Not computed: {comp['why']}.", ""]
                continue
            L += [f"#### {title}", "",
                  f"| Metric | Patients | Network | Reference | Mean difference ({ci}) | Median difference | "
                  f"Better / worse / equal | Retraining: mean difference ({ci}) |",
                  "|---|---|---|---|---|---|---|---|"]
            for scope, key in [("All", "dice"), ("CT", "dice"), ("MRI", "dice")] + [("All", m[0]) for m in METRICS[1:]]:
                r = comp["metrics"][scope][key]
                z = noise[scope][key]
                label = METRIC[key][1] + (f" ({METRIC[key][2]})" if METRIC[key][2] and METRIC[key][4] == "mean" else "")
                label += "" if scope == "All" else f", {scope}"
                if not r.get("n"):
                    L.append(f"| {label} | 0 | - | - | - | - | - | - |")
                    continue
                if METRIC[key][4] == "count":
                    vals = (f"{r['network_total']:.0f} | {r['reference_total']:.0f} | "
                            f"{r['total_difference']:+.0f} ({r['total_ci_low']:+.1f} to {r['total_ci_high']:+.1f})")
                    zz = (f"{z['total_difference']:+.0f} ({z['total_ci_low']:+.1f} to {z['total_ci_high']:+.1f})"
                          if z.get("n") else "-")
                else:
                    d = 3 if METRIC[key][2] in ("",) else 2
                    vals = (f"{fnum(r['network_mean'], d)} | {fnum(r['reference_mean'], d)} | "
                            f"{fnum(r['mean_difference'], d, True)} ({fnum(r['ci_low'], d, True)} to "
                            f"{fnum(r['ci_high'], d, True)})")
                    zz = (f"{fnum(z['mean_difference'], d, True)} ({fnum(z['ci_low'], d, True)} to "
                          f"{fnum(z['ci_high'], d, True)})" if z.get("n") else "-")
                med = fnum(r["median_difference"], 3 if METRIC[key][2] == "" else 2, True)
                L.append(f"| {label} | {r['n']} | {vals} | {med} | {r['better']} / {r['worse']} / {r['equal']} | {zz} |")
            L.append("")

    # error breakdown
    L += ["## Error breakdown: where the Dice is lost", "",
          "Mean over patients; step 9's four parts add up to 1 - Dice.", ""]
    for scan in ("CT", "MRI"):
        L += [f"### {scan}", "", "| Part | " + " | ".join(name[r] for r in runs_done) + " |",
              "|---|" + "---|" * len(runs_done)]
        for key in ["lost"] + LOST_PARTS:
            text = "Lost Dice (1 - Dice)" if key == "lost" else METRIC[key][1].replace("Lost Dice: ", "")
            L.append(f"| {text} | " + " | ".join(f3(S["models"][r][scan][key].get("mean")) for r in runs_done) + " |")
        L.append("")

    # spot detection
    L += ["## Spot detection by size band", "",
          "Reference spots (26-connected) found by each run: found of all (%). Step 9's size bands.", ""]
    for scan in ("All", "CT", "MRI"):
        L += [f"### {scan}", "", "| Spot size | Spots | " + " | ".join(name[r] for r in runs_done) + " |",
              "|---|---|" + "---|" * len(runs_done)]
        for b in [x[2] for x in SPOT_BINS] + ["All spots"]:
            first = S["models"][runs_done[0]][scan]["spots_by_size"][b]
            cells = []
            for r in runs_done:
                x = S["models"][r][scan]["spots_by_size"][b]
                cells.append(f"{x['found']} ({100 * x['found'] / x['spots']:.0f}%)" if x["spots"] else "-")
            L.append(f"| {b} | {first['spots']} | " + " | ".join(cells) + " |")
        L.append("")

    # subgroups
    L += ["## Subgroups (descriptive)", "", "### Mean Dice per run", "",
          "| Subgroup | n | " + " | ".join(name[r] for r in runs_done) + " |", "|---|---|" + "---|" * len(runs_done)]
    for g in S["subgroup_order"]:
        L.append(f"| {g} | {S['subgroup_n'][g]} | " +
                 " | ".join(f3(S["models"][r]["subgroups"].get(g, {}).get("mean")) for r in runs_done) + " |")
    L.append("")
    for sec in sections:
        comps = [c for c in S["comparisons"][sec] if c.get("finished")]
        if not comps:
            continue
        L += [f"### Paired Dice difference by subgroup: {SECTIONS[sec][0]}", "",
              "| Subgroup | n | " + " | ".join(f"{RUNS[c['network']][0]}: 1,000 minus 250" if sec == "epochs" else
                                              f"{RUNS[c['network']][0]} minus {RUNS[c['reference']][0]}"
                                              for c in comps) + " | Retraining |",
              "|---|---|" + "---|" * (len(comps) + 1)]
        for g in S["subgroup_order"]:
            cells = []
            for rows in [c["subgroups"] for c in comps] + [S["noise_floor"]["subgroups"]]:
                r = rows.get(g, {})
                cells.append(f"{r['mean_difference']:+.3f} ({r['ci_low']:+.3f} to {r['ci_high']:+.3f})" if r.get("n") else "-")
            L.append(f"| {g} | {S['subgroup_n'][g]} | " + " | ".join(cells) + " |")
        L.append("")

    # deviations
    L += ["## Deviations and gaps", ""] + [f"- {d}" for d in DEVIATIONS]
    if S["unfinished"]:
        L.append("- Runs not finished when this report was made: " + ", ".join(f"`{r}`" for r in S["unfinished"]) + ".")
    L += ["", "## Files", "",
          f"- `{REPORT}` (this file), `{SUMMARY}` (every number, unrounded), `Architecture Forest Plot.png`, "
          "`Spot Detection by Size.png`, `False Positive and False Negative Volume.png`: summary numbers only.",
          "- Step 19's spot reports: `spot-reports/`.",
          "- `Per-Patient Metrics.csv` and `Evaluated Runs.json` (step 7): with Case IDs; they stay on ARC.", ""]
    (out / REPORT).write_text("\n".join(L), encoding="utf-8")


# ---- step 19 on each pair ----

def spot_reports(workers):
    """Step 19, unchanged, on every pair in Spot Comparison Pairs.tsv, one report per pair in spot-reports/.

    Step 19 reads the network's predictions and scores from ENSF_PREDICTIONS / ENSF_RESULTS and the reference's from
    ENSF_STUDY_PREDICTIONS / ENSF_STUDY_RESULTS, so these are set per pair. It finds the nnU-Net dataset from the
    reference's name (Mixed -> Dataset801_HTMixed); for a reference such as Mixed-ResEncL1000 the same dataset is
    added to the configuration in memory only (config/study.ini is not changed)."""
    out = env_folder("ENSF_RESULTS")
    folders = {"study": (os.environ["ENSF_STUDY_PREDICTIONS"], os.environ["ENSF_STUDY_RESULTS"]),
               "improve": (os.environ["ENSF_PREDICTIONS"], os.environ["ENSF_RESULTS"])}
    lines = [l.split("\t") for l in (out / PAIRS).read_text(encoding="utf-8").splitlines() if l.strip()]
    load = C.load_config
    try:
        for net, net_at, ref, ref_at in lines:
            def load_config(name="study", _ref=ref):
                cfg = load(name)
                if not cfg.has_option("nnunet", _ref.lower()):
                    cfg.set("nnunet", _ref.lower(), cfg["nnunet"][DATASET_MODEL.lower()])
                return cfg
            C.load_config = load_config
            os.environ["ENSF_PREDICTIONS"], os.environ["ENSF_RESULTS"] = folders[net_at]
            os.environ["ENSF_STUDY_PREDICTIONS"], os.environ["ENSF_STUDY_RESULTS"] = folders[ref_at]
            report = out / "spot-reports" / f"Spot Error Comparison {net} vs {ref}.md"
            print(f"== Step 19: {net} vs {ref}", flush=True)
            sys.argv = ["19-compare-spot-errors.py", "--run", net, "--against", ref, "--round", "1",
                        "--workers", str(workers), "--report", str(report)]
            STEP19.main()
    finally:
        C.load_config = load
        (os.environ["ENSF_PREDICTIONS"], os.environ["ENSF_RESULTS"]) = folders["improve"]
        (os.environ["ENSF_STUDY_PREDICTIONS"], os.environ["ENSF_STUDY_RESULTS"]) = folders["study"]
    print(f"Step 19 reports: {len(lines)} in {out / 'spot-reports'}")


# ---- main ----

def main():
    ap = argparse.ArgumentParser(description="Step 21: compare the network architectures (exploratory)")
    ap.add_argument("--epochs", choices=["250", "1000"])
    ap.add_argument("--check-reproduction", metavar="SCORES", default=None,
                    help="only check that ResEnc L minus default (250 epochs) is reproduced from this scores file")
    ap.add_argument("--expect", action="append", default=[],
                    help="tests only: expected values, e.g. all=+0.015,+0.005,+0.026 or CT=+0.016")
    ap.add_argument("--spot-reports", action="store_true",
                    help="run step 19 on each pair the last comparison listed (Spot Comparison Pairs.tsv)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or 4))
    args = ap.parse_args()

    if args.check_reproduction:
        expect = dict(EXPECTED_REPRODUCTION)
        for e in args.expect:
            k, _, v = e.partition("=")
            expect[k] = tuple(v.split(","))
        sys.exit(0 if check_reproduction(args.check_reproduction, expect) else 1)
    if args.spot_reports:
        spot_reports(args.workers)
        return
    if not args.epochs:
        sys.exit("Give --epochs 250 or --epochs 1000 (or --check-reproduction or --spot-reports)")

    t0 = time.time()
    cfg = C.load_config()
    st = settings(cfg)
    dataset = cfg["nnunet"][DATASET_MODEL.lower()].strip()
    inputs = env_folder("ENSF_INPUTS")
    root = inputs.parent
    tables = env_folder("ENSF_TABLES", str(root / "tables"))
    where = {"study": (env_folder("ENSF_STUDY_PREDICTIONS"), env_folder("ENSF_STUDY_RESULTS")),
             "improve": (env_folder("ENSF_PREDICTIONS"), env_folder("ENSF_RESULTS"))}
    out = env_folder("ENSF_RESULTS")
    if where["improve"][1] == where["study"][1]:
        sys.exit("ENSF_RESULTS is the study's results folder; the comparison must be written elsewhere")

    tests = json.loads((inputs / "splits" / dataset / "test_cases.json").read_text(encoding="utf-8"))
    patients = sorted(next(t for t in tests if t["round"] == 1)["test"])
    log = {r["Case ID"]: r for r in C.read_csv(inputs / "Export Log.csv")}
    details = {r["Case ID"]: r for r in C.read_csv(tables / "Cases.csv")}
    if any(c not in details or details[c]["Modality"] != log[c]["Modality"] for c in patients):
        sys.exit("Cases.csv does not match Export Log.csv for Round 1's patients")
    summary_file = where["study"][1] / "Summary.json"
    cuts = json.loads(summary_file.read_text(encoding="utf-8")).get("bleed_size_cuts_ml") if summary_file.is_file() else None
    if not cuts or len(cuts) != 2:
        sys.exit(f"No bleed_size_cuts_ml in {summary_file}")
    voxel_ml = {c: float(log[c]["True Voxel Volume (mm3)"]) / 1000 for c in patients}
    volume = {c: int(log[c]["Mask Voxels"]) * voxel_ml[c] for c in patients}

    # which runs are finished
    scores, unfinished, infos = {}, {}, {}
    for run in RUNS_OF[args.epochs]:
        preds, results = where[RUNS[run][2]]
        d = preds / run / "round_1"
        if not (d / "cases.json").is_file():
            unfinished[run] = "no finished predictions"
            continue
        s = STEP14.read_scores(results / "Per-Patient Metrics.csv", run) if (results / "Per-Patient Metrics.csv").is_file() else {}
        s = {c: v for c, v in s.items() if v["round"] == 1}
        if sorted(s) != patients:
            unfinished[run] = f"{len(s)} of {len(patients)} patients scored by step 7"
            continue
        scores[run], infos[run] = s, json.loads((d / "cases.json").read_text(encoding="utf-8"))
    runs_done = [r for r in RUNS_OF[args.epochs] if r in scores]
    if NOISE[0] not in scores or NOISE[1] not in scores:
        sys.exit(f"The noise floor needs {NOISE[0]} and {NOISE[1]}; missing: {', '.join(r for r in NOISE if r not in scores)}")
    print(f"Runs: {', '.join(runs_done)}" + (f"; not finished: {', '.join(unfinished)}" if unfinished else ""), flush=True)

    # image-based numbers, patient by patient
    jobs = [(c, inputs / log[c]["Mask File"], {r: where[RUNS[r][2]][0] / r / "round_1" / f"{c}.nii.gz" for r in runs_done},
             voxel_ml[c]) for c in patients]
    per = {r: {} for r in runs_done}
    spot_ml = {}
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for res in ex.map(case_metrics, jobs, chunksize=1):
            if "error" in res:
                sys.exit(f"Stopped: {res['error']}")
            c = res["case"]
            spot_ml[c] = res["spot_ml"]
            for r, x in res["runs"].items():
                s = scores[r][c]
                if (x["M"], x["P"], x["O"]) != (s["mask"], s["pred"], s["overlap"]):
                    sys.exit(f"{r}: a patient's voxel counts differ from step 7's; stopping")
                m = count_metrics(s["mask"], s["pred"], s["overlap"], voxel_ml[c])
                if bool(m["empty"]) != x["surface_empty"]:
                    sys.exit(f"{r}: empty prediction disagrees between step 7 and the image")
                found = x["found"]
                per[r][c] = {"dice": s["dice"], **m, "nsd2": x["nsd2"], "hd95": x["hd95"],
                             "lost": 1 - s["dice"], **{k: x[k] for k in LOST_PARTS},
                             "invented_spots": x["invented_spots"], "invented_ml": x["invented_ml"],
                             "any_invented": int(x["invented_spots"] > 0), "spots_found": int(sum(found)),
                             "found": found, "dice0": int(s["dice"] == 0), "fail": int(s["dice"] < st["failure"])}
    print(f"Image metrics for {len(patients)} patients x {len(runs_done)} runs in {time.time() - t0:.0f} s", flush=True)

    # groups
    size_label = {"small": f"Smallest third (below {cuts[0]:.2g} mL)", "medium": f"Middle third ({cuts[0]:.2g} to {cuts[1]:.2g} mL)",
                  "large": f"Largest third ({cuts[1]:.2g} mL or more)"}
    factors = [("Scan type", lambda c: log[c]["Modality"], ["CT", "MRI"]),
               ("MRI sequence", lambda c: details[c]["Sequence Group"] if log[c]["Modality"] == "MRI" else None,
                ["GRE", "SWI", "Other MRI"]),
               ("Bleed type", lambda c: details[c]["Bleed Group"], ["HI", "PH", "Other"]),
               ("Bleed size", lambda c: size_label[STEP8.size_group(volume[c], cuts)],
                [size_label[k] for k in ("small", "medium", "large")])]
    subgroups = {"All patients": ("", patients)}
    for factor, key, preferred in factors:
        value = {c: key(c) for c in patients}
        found = set(value.values()) - {None, ""}
        for level in [v for v in preferred if v in found] + sorted(found - set(preferred)):
            subgroups[level] = (factor, [c for c in patients if value[c] == level])
    scans = {"All": patients, "CT": subgroups["CT"][1] if "CT" in subgroups else [],
             "MRI": subgroups["MRI"][1] if "MRI" in subgroups else []}

    def model_summary(run):
        res = {}
        for scan, ps in scans.items():
            m = {key: describe([per[run][c][key] for c in ps]) for key in [k for k, *_ in METRICS] + ["lost"]}
            m["bland_altman"] = bland_altman([per[run][c]["signed_ml"] for c in ps])
            m["spots_total"] = int(sum(len(spot_ml[c]) for c in ps))
            sb = {}
            for lo, hi, band in SPOT_BINS + [(0, float("inf"), "All spots")]:
                pairs = [(ml, f) for c in ps for ml, f in zip(spot_ml[c], per[run][c]["found"]) if lo <= ml < hi]
                sb[band] = {"spots": len(pairs), "found": int(sum(f for _, f in pairs))}
            m["spots_by_size"] = sb
            res[scan] = m
        res["subgroups"] = {g: describe([per[run][c]["dice"] for c in ps]) for g, (_, ps) in subgroups.items()}
        return res

    def comparison(net, ref):
        label = f"variant {net} vs {ref}"
        res = {"network": net, "reference": ref, "finished": True, "metrics": {}, "subgroups": {}}
        for scan, ps in scans.items():
            res["metrics"][scan] = {}
            for key, *_ in METRICS:
                if key == "dice":
                    lab = f"{label}: all" if scan == "All" else f"{label}: Scan type: {scan}"
                else:
                    lab = f"{label}: {key}: " + ("all" if scan == "All" else f"Scan type: {scan}")
                res["metrics"][scan][key] = paired(per[net], per[ref], ps, key, lab, st)
        for g, (factor, ps) in subgroups.items():
            lab = f"{label}: all" if g == "All patients" else f"{label}: {factor}: {g}"
            res["subgroups"][g] = paired(per[net], per[ref], ps, "dice", lab, st)
        return res

    S = {"when": time.strftime("%Y-%m-%d %H:%M %Z") + f" on {platform.node()}" +
                 (f" (Slurm job {os.environ['SLURM_JOB_ID']})" if os.environ.get("SLURM_JOB_ID") else ""),
         "plan": "Architecture Evaluation Plan.md (14 November 2026)", "epoch_set": args.epochs,
         "settings": st, "size_cuts": cuts, "size_volume_source": "Export Log.csv: Mask Voxels x True Voxel Volume (mm3)",
         "spot_bins": [[lo, hi if np.isfinite(hi) else None, b] for lo, hi, b in SPOT_BINS], "tau_mm": TAU_MM,
         "patients": {k: len(v) for k, v in scans.items()}, "runs": runs_done, "unfinished": unfinished,
         "subgroup_order": list(subgroups), "subgroup_n": {g: len(ps) for g, (_, ps) in subgroups.items()},
         "models": {r: model_summary(r) for r in runs_done}, "comparisons": {}, "deviations": DEVIATIONS}
    S["noise_floor"] = comparison(*NOISE)
    sections = SECTIONS_OF[args.epochs]
    pair_lines = []
    for sec in sections:
        S["comparisons"][sec] = []
        for net, ref in SECTIONS[sec][1]:
            if net in scores and ref in scores:
                S["comparisons"][sec].append(comparison(net, ref))
                pair_lines.append(f"{net}\t{RUNS[net][2]}\t{ref}\t{RUNS[ref][2]}")
            else:
                missing = [r for r in (net, ref) if r not in scores]
                S["comparisons"][sec].append({"network": net, "reference": ref, "finished": False,
                                              "why": "not finished: " + ", ".join(f"`{r}`" for r in missing)})
    pair_lines.append(f"{NOISE[0]}\t{RUNS[NOISE[0]][2]}\t{NOISE[1]}\t{RUNS[NOISE[1]][2]}")
    S["cost"] = {r: cost_of(r, root, dataset, infos[r]) for r in runs_done}

    out.mkdir(parents=True, exist_ok=True)
    (out / SUMMARY).write_text(json.dumps(S, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    write_report(out, S, runs_done, sections)
    figures(out, S, runs_done, sections)
    (out / PAIRS).write_text("\n".join(pair_lines) + "\n", encoding="utf-8")
    print(f"Wrote {out / REPORT}, {SUMMARY}, 3 figures and {PAIRS} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
