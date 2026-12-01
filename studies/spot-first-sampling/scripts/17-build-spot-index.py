"""Step 17 - Build the spot index for spot-first patch sampling (on the cluster, CPU; exploratory).

Spot-first sampling (src/nnunet/nnUNetTrainer_SpotFirst.py) centres the forced patch of each training batch on a random
voxel of one bleed spot, each spot of the case with an equal chance. This script finds every case's spots once, in
the preprocessed segmentation that the training reads, on the same array grid as nnU-Net's class_locations.
In order:
  1. Refuses to write into the study's folders: the training folder (nnUNet_preprocessed) and the index folder
     (ENSF_SPOT_INDEX) must lie outside ENSF_STUDY_PREPROCESSED.
  2. Default plans: copies the study's <plans>.json (default nnUNetPlans) into the training folder if it is not
     there, or checks that it is the same file. Also checks dataset.json. Nothing is preprocessed again.
  3. Same data: for every case, the training folder's preprocessed image, segmentation and properties (class
     locations, crop box, shapes, spacing) must equal the study's, value for value.
  4. Spots: 26-connected components of each case's preprocessed bleed label (as 09-error-analysis.py counts spots
     on the original grid), one file per case, plus spot_index.json. Every class_locations voxel must be a bleed
     voxel of the segmentation used (same grid). The index is built in <index>.partial (an unfinished one from an
     earlier run is removed first) and moved into place when complete; if an index is already there, the new one
     must be identical (the old one is then kept as it is), otherwise nothing is replaced.
  5. Writes 'Spot Index Report.md' in the index folder: counts and spot sizes only (no Case IDs).

Usage (after 'source code/config/arc.env' and activating the venv; studies/spot-first-sampling/slurm/10-spotfirst-checks.sbatch does both and
sets the folders):
    python 17-build-spot-index.py [--model Mixed] [--plans nnUNetPlans] [--workers 8]
Reads   $ENSF_STUDY_PREPROCESSED/<dataset>/            the study's preprocessed data (only read)
        $nnUNet_preprocessed/<dataset>/                the training folder (improve/nnUNet_preprocessed)
Writes  $nnUNet_preprocessed/<dataset>/<plans>.json    only if missing (a copy of the study's)
        $ENSF_SPOT_INDEX/                              <case>.npz, spot_index.json, Spot Index Report.md
"""
import sys
sys.dont_write_bytecode = True
import argparse
import importlib.util
import json
import os
import pickle
import platform
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))   # common.py
import common as C

CODE = Path(__file__).resolve().parents[3]
REPORT = "Spot Index Report.md"
PROPERTY_KEYS = ("spacing", "shape_before_cropping", "bbox_used_for_cropping",
                 "shape_after_cropping_and_before_resampling")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SF = load_module(CODE / "src/nnunet/nnUNetTrainer_SpotFirst.py", "spot_first")
SPOT_BINS = load_module(CODE / "src/evaluate/09-error-analysis.py", "step09").SPOT_BINS   # sizes as step 9


def env_folder(var):
    value = os.environ.get(var)
    if not value:
        sys.exit(f"{var} is not set. Use studies/spot-first-sampling/slurm/10-spotfirst-checks.sbatch, which sets it.")
    return Path(value).expanduser().resolve()


def inside(path, folder):
    return path == folder or folder in path.parents


def load_array(folder, case, kind):
    """nnU-Net's preprocessed image ('data') or segmentation ('seg'): the unpacked .npy if there, else the .npz."""
    npy = folder / (f"{case}.npy" if kind == "data" else f"{case}_seg.npy")
    if npy.is_file():
        return np.load(npy, mmap_mode="r")
    with np.load(folder / f"{case}.npz") as z:
        return z[kind]


def load_properties(folder, case):
    with open(folder / f"{case}.pkl", "rb") as f:
        return pickle.load(f)


def same_locations(a, b):
    if set(a) != set(b):
        return False
    return all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a)


def one_case(job):
    """Checks one case against the study's copy and writes its spot file. Returns its counts, or an error text."""
    case, train_dir, study_dir, out_dir, label = job
    seg = load_array(train_dir, case, "seg")
    if not np.array_equal(seg, load_array(study_dir, case, "seg")):
        return {"case": case, "error": "segmentation differs from the study's"}
    if not np.array_equal(load_array(train_dir, case, "data"), load_array(study_dir, case, "data")):
        return {"case": case, "error": "image differs from the study's"}
    props, study_props = load_properties(train_dir, case), load_properties(study_dir, case)
    for key in PROPERTY_KEYS:
        if not np.array_equal(np.asarray(props.get(key)), np.asarray(study_props.get(key))):
            return {"case": case, "error": f"property '{key}' differs from the study's"}
    if not same_locations(props["class_locations"], study_props["class_locations"]):
        return {"case": case, "error": "class_locations differ from the study's"}
    if seg.ndim != 4 or seg.shape[0] != 1:
        return {"case": case, "error": f"segmentation shape {seg.shape}, expected (1, z, y, x)"}
    fg = np.asarray(seg[0]) == label
    voxels, offsets = SF.find_spots(fg)
    locs = np.asarray(props["class_locations"].get(label, []))
    if len(locs):
        if locs.shape[1] != 4 or (locs[:, 0] != 0).any() or not fg[tuple(locs[:, 1:].T)].all():
            return {"case": case, "error": "class_locations are not bleed voxels of this segmentation (grid mismatch)"}
    if int(offsets[-1]) != int(fg.sum()):
        return {"case": case, "error": "spot voxels do not add up to the bleed voxels"}
    SF.write_spot_file(str(out_dir / f"{case}.npz"), voxels, offsets, fg.shape)
    return {"case": case, "shape": list(fg.shape), "foreground_voxels": int(offsets[-1]),
            "spots": int(len(offsets) - 1), "spot_voxels": np.diff(offsets).astype(int).tolist(),
            "class_locations": int(len(locs))}


def same_index(a, b, cases):
    for c in cases:
        va, oa, sa = SF.read_spot_file(str(a / f"{c}.npz"))
        vb, ob, sb = SF.read_spot_file(str(b / f"{c}.npz"))
        if sa != sb or not np.array_equal(va, vb) or not np.array_equal(oa, ob):
            return False
    return True


def quantiles(x):
    q = np.percentile(x, [25, 50, 75])
    return f"{q[1]:g} (IQR {q[0]:g}-{q[2]:g}), range {min(x)}-{max(x)}"


def main():
    ap = argparse.ArgumentParser(description="Step 17: build the spot index for spot-first sampling")
    ap.add_argument("--model", default="Mixed", choices=["Mixed", "CT", "MRI"])
    ap.add_argument("--plans", default="nnUNetPlans")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or 4))
    args = ap.parse_args()

    cfg = C.load_config()
    dataset = cfg["nnunet"][args.model.lower()].strip()
    configuration = cfg["training"]["nnunet_configuration"].strip()
    pre, study_pre, out = env_folder("nnUNet_preprocessed"), env_folder("ENSF_STUDY_PREPROCESSED"), env_folder("ENSF_SPOT_INDEX")

    # 1. never the study's folders
    if inside(pre, study_pre) or inside(study_pre, pre):
        sys.exit(f"nnUNet_preprocessed ({pre}) is or contains the study's folder ({study_pre}); use the variant's")
    if inside(out, study_pre):
        sys.exit(f"ENSF_SPOT_INDEX ({out}) is inside the study's folder ({study_pre})")

    # 2. the default plans and dataset.json
    t0 = time.time()
    plans_name = f"{args.plans}.json"
    study_plans, plans = study_pre / dataset / plans_name, pre / dataset / plans_name
    if not study_plans.is_file():
        sys.exit(f"Not found: {study_plans}")
    if not plans.is_file():
        plans.parent.mkdir(parents=True, exist_ok=True)
        tmp = plans.with_name(plans.name + ".partial")
        shutil.copyfile(study_plans, tmp)
        os.replace(tmp, plans)
        print(f"Copied the study's {plans_name} into {plans.parent}", flush=True)
    elif plans.read_bytes() != study_plans.read_bytes():
        sys.exit(f"{plans} differs from the study's {study_plans}; stopping (nothing changed)")
    else:
        print(f"{plans_name} in {plans.parent} is the study's file", flush=True)
    for name in ("dataset.json",):
        if not (pre / dataset / name).is_file() or (pre / dataset / name).read_bytes() != (study_pre / dataset / name).read_bytes():
            sys.exit(f"{pre / dataset / name} is missing or differs from the study's")
    conf = json.loads(plans.read_text(encoding="utf-8"))["configurations"][configuration]
    data_id = conf["data_identifier"]
    train_dir, study_dir = pre / dataset / data_id, study_pre / dataset / data_id
    labels = json.loads((pre / dataset / "dataset.json").read_text(encoding="utf-8"))["labels"]
    fg = [v for k, v in labels.items() if k != "ignore" and v != 0]
    if len(fg) != 1 or not isinstance(fg[0], int):
        sys.exit(f"Expected exactly one foreground label in dataset.json, found {fg}")
    label = fg[0]
    cases = sorted(p.name[:-4] for p in study_dir.glob("*.pkl"))
    if not cases or sorted(p.name[:-4] for p in train_dir.glob("*.pkl")) != cases:
        sys.exit(f"{train_dir} does not hold the same {len(cases)} preprocessed cases as {study_dir}")
    spacing = [float(x) for x in conf["spacing"]]
    voxel_ml = float(np.prod(spacing)) / 1000.0
    print(f"{dataset}, {configuration}, data {data_id}: {len(cases)} cases; voxel "
          f"{' x '.join(f'{x:.4g}' for x in spacing)} mm ({voxel_ml * 1000:.4g} mm3); bleed label {label}", flush=True)

    # 3 and 4. same data, spots
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)          # an unfinished index from an earlier run of this script
        print(f"Removed the unfinished index of an earlier run ({partial})", flush=True)
    partial.mkdir()
    jobs = [(c, train_dir, study_dir, partial, label) for c in cases]
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for i, r in enumerate(ex.map(one_case, jobs, chunksize=1), 1):
            if "error" in r:
                ex.shutdown(cancel_futures=True)
                sys.exit(f"Stopped: a case's {r['error']} (index left unfinished in {partial})")
            rows.append(r)
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i} of {len(jobs)} cases checked and indexed ({time.time() - t0:.0f} s)", flush=True)
    print(f"All {len(cases)} cases: image, segmentation and properties equal the study's", flush=True)

    info = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "host": platform.node(),
            "script": "studies/spot-first-sampling/scripts/17-build-spot-index.py", "nnunetv2": version("nnunetv2"), "scipy": version("scipy"),
            "connectivity": 26, "dataset": dataset, "plans": args.plans, "configuration": configuration,
            "data_identifier": data_id, "preprocessed_folder": str(train_dir.resolve()),
            "same_as_study_folder": str(study_dir.resolve()), "spacing_mm": spacing, "voxel_volume_ml": voxel_ml,
            "foreground_label": label,
            "cases": {r["case"]: {k: r[k] for k in ("shape", "foreground_voxels", "spots", "class_locations")}
                      for r in rows}}
    (partial / SF.INDEX_FILE).write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")

    # 5. report (counts only)
    spots = np.array([r["spots"] for r in rows])
    vols = np.array([v * voxel_ml for r in rows for v in r["spot_voxels"]])
    bins = [(name, int(((vols >= lo) & (vols < hi)).sum())) for lo, hi, name in SPOT_BINS]
    L = ["# Spot Index Report", "",
         "Generated by `studies/spot-first-sampling/scripts/17-build-spot-index.py`. Counts only (no Case IDs). Do not edit by hand.", "",
         f"- When: {info['made']} on {info['host']}" + (f" (Slurm job {os.environ['SLURM_JOB_ID']})"
                                                         if os.environ.get("SLURM_JOB_ID") else ""),
         f"- Data: {dataset}, {configuration}, `{data_id}` in the training folder `{train_dir}`; every case's image, "
         f"segmentation and properties equal the study's (`{study_dir}`), {len(cases)} of {len(cases)}.",
         f"- Plans: `{plans_name}`, the study's file. Voxel {' x '.join(f'{x:.4g}' for x in spacing)} mm "
         f"= {voxel_ml * 1000:.4g} mm3 (spot volumes below use this preprocessed spacing).",
         "- Spots: 26-connected components of the bleed label in the preprocessed segmentation (the grid of nnU-Net's "
         "class_locations). Resampling can merge, split or drop tiny spots, so the counts differ from step 9's, which "
         "are made on the original scans.", "",
         "| | Value |", "|---|---|",
         f"| Cases | {len(cases)} |",
         f"| Spots | {int(spots.sum())} |",
         f"| Spots per case, median | {quantiles(spots.tolist())} |",
         f"| Cases with one spot | {int((spots == 1).sum())} |",
         f"| Cases without a spot | {int((spots == 0).sum())} |",
         f"| Bleed voxels indexed | {int(sum(r['foreground_voxels'] for r in rows)):,} |", "",
         "| Spot size | Spots | Share |", "|---|---|---|"]
    L += [f"| {name} | {n} | {100 * n / max(1, len(vols)):.1f}% |" for name, n in bins]
    (partial / REPORT).write_text("\n".join(L) + "\n", encoding="utf-8")

    if out.exists():
        old = json.loads((out / SF.INDEX_FILE).read_text(encoding="utf-8"))
        if old.get("cases") == info["cases"] and old.get("preprocessed_folder") == info["preprocessed_folder"] \
                and same_index(out, partial, cases):
            shutil.rmtree(partial)
            print(f"The index already in {out} is identical; kept as it is")
        else:
            sys.exit(f"{out} holds a different index; the new one is in {partial}. Nothing was replaced.")
    else:
        os.replace(partial, out)
        print(f"Wrote the spot index to {out}")
    print("\n".join(L[9:]))
    print(f"Done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
