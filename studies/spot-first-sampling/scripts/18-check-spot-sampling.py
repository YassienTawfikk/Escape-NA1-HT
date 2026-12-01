"""Step 18 - Sampling check of spot-first patch sampling on the real training cases (on the cluster, CPU; no training).

Where do the forced patches' centres land, by spot size, under nnU-Net's own rule and under spot-first? Only the
training cases of one round are used (not its validation or test cases), as the training sees them: each forced
patch comes from a training case drawn with equal chance (nnU-Net's loader), then
  nnU-Net's rule   a random voxel of the case's class_locations (preprocessing's sample of up to 10,000 bleed voxels)
  spot-first       a random spot of the case, each with an equal chance, then a random voxel inside it
Spot sizes use the preprocessed voxel size (spot_index.json) and step 9's size groups. Two numbers per rule:
  expected   the exact share, from the counts (class_locations per spot; spots per case)
  simulated  the share in N draws: nnU-Net's rule draws from class_locations as its get_bbox does; spot-first draws
             through nnUNetDatasetSpotFirst.draw, the code the training runs
Summary numbers only (no Case IDs): printed, and written to 'Spot Sampling Check - Round <k>.md' in the index folder.

Usage (after 'source code/config/arc.env' and activating the venv; studies/spot-first-sampling/slurm/10-spotfirst-checks.sbatch does both):
    python 18-check-spot-sampling.py [--model Mixed] [--round 1] [--plans nnUNetPlans] [--draws 20000] [--seed 620]
Reads   $nnUNet_preprocessed/<dataset>/splits_final.json and <data>/<case>.pkl (class_locations), $ENSF_SPOT_INDEX
"""
import sys
sys.dont_write_bytecode = True
import argparse
import importlib.util
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))   # common.py
import common as C

CODE = Path(__file__).resolve().parents[3]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SF = load_module(CODE / "src/nnunet/nnUNetTrainer_SpotFirst.py", "spot_first")
SPOT_BINS = load_module(CODE / "src/evaluate/09-error-analysis.py", "step09").SPOT_BINS


def env_folder(var):
    value = os.environ.get(var)
    if not value:
        sys.exit(f"{var} is not set. Use studies/spot-first-sampling/slurm/10-spotfirst-checks.sbatch, which sets it.")
    return Path(value).expanduser().resolve()


def size_group(ml):
    return next(i for i, (lo, hi, _) in enumerate(SPOT_BINS) if lo <= ml < hi)


def main():
    ap = argparse.ArgumentParser(description="Step 18: where forced-patch centres land, nnU-Net's rule vs spot-first")
    ap.add_argument("--model", default="Mixed", choices=["Mixed", "CT", "MRI"])
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--plans", default="nnUNetPlans")
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=620)
    args = ap.parse_args()

    cfg = C.load_config()
    dataset = cfg["nnunet"][args.model.lower()].strip()
    configuration = cfg["training"]["nnunet_configuration"].strip()
    pre, index, inputs = env_folder("nnUNet_preprocessed"), env_folder("ENSF_SPOT_INDEX"), env_folder("ENSF_INPUTS")
    t0 = time.time()

    split_file = pre / dataset / "splits_final.json"
    if split_file.read_bytes() != (inputs / "splits" / dataset / "splits_final.json").read_bytes():
        sys.exit(f"{split_file} is not the exported splits_final.json")
    train = sorted(json.loads(split_file.read_text(encoding="utf-8"))[args.round - 1]["train"])
    conf = json.loads((pre / dataset / f"{args.plans}.json").read_text(encoding="utf-8"))["configurations"][configuration]
    data_dir = pre / dataset / conf["data_identifier"]
    info = SF.read_index_info(str(index))
    if Path(info["preprocessed_folder"]).resolve() != data_dir.resolve():
        sys.exit(f"The index in {index} was made from {info['preprocessed_folder']}, not {data_dir}")
    voxel_ml, label = float(info["voxel_volume_ml"]), int(info["foreground_label"])
    n_bins = len(SPOT_BINS)

    # per case: each spot's size group, and the spot of every class_locations voxel
    cases = []
    for c in train:
        voxels, offsets, shape = SF.read_spot_file(str(index / f"{c}.npz"))
        sizes = np.diff(offsets)
        groups = np.array([size_group(n * voxel_ml) for n in sizes], dtype=int)
        with open(data_dir / f"{c}.pkl", "rb") as f:
            locs = np.asarray(pickle.load(f)["class_locations"].get(label, []))
        if len(sizes):
            lin = np.ravel_multi_index(tuple(voxels.T.astype(np.int64)), shape)
            order = np.argsort(lin)
            spot_sorted = np.repeat(np.arange(len(sizes)), sizes)[order]
            loc_lin = np.ravel_multi_index(tuple(locs[:, 1:].T.astype(np.int64)), shape)
            pos = np.searchsorted(lin[order], loc_lin)
            if (pos >= len(lin)).any() or not np.array_equal(lin[order][pos], loc_lin):
                sys.exit("class_locations of a case are not in its spot index (different grid); rebuild the index")
            loc_spot = spot_sorted[pos]
        else:
            loc_spot = np.zeros(0, int)
        cases.append({"key": c, "shape": shape, "groups": groups, "loc_spot": loc_spot,
                      "old": np.bincount(groups[loc_spot], minlength=n_bins) / len(loc_spot) if len(loc_spot) else None,
                      "new": np.bincount(groups, minlength=n_bins) / len(groups) if len(groups) else None})
    with_spot = [x for x in cases if x["new"] is not None]
    no_spot = len(cases) - len(with_spot)
    if any(x["old"] is None for x in with_spot):
        sys.exit("A case has spots but no class_locations; this should not happen")

    # expected shares: cases drawn with equal chance; a case without a spot gets a random patch under both rules
    exp_old = sum(x["old"] for x in with_spot) / len(cases)
    exp_new = sum(x["new"] for x in with_spot) / len(cases)

    # simulated shares
    np.random.seed(args.seed)
    ds = SF.nnUNetDatasetSpotFirst(str(data_dir), [x["key"] for x in cases], spot_index_folder=str(index),
                                   foreground_label=label)
    sim_old, sim_new = np.zeros(n_bins + 1), np.zeros(n_bins + 1)   # last column: no spot in the case
    for _ in range(args.draws):
        x = cases[np.random.randint(len(cases))]
        if len(x["loc_spot"]):
            sim_old[x["groups"][x["loc_spot"][np.random.choice(len(x["loc_spot"]))]]] += 1
        else:
            sim_old[-1] += 1
        spot, _, _ = ds.draw(x["key"], x["shape"])
        if spot is None:
            sim_new[-1] += 1
        else:
            sim_new[x["groups"][spot]] += 1
    sim_old, sim_new = sim_old / args.draws, sim_new / args.draws

    spots = np.concatenate([x["groups"] for x in cases])
    n_spots = np.bincount(spots, minlength=n_bins)
    pct = lambda v: f"{100 * v:.1f}%"
    L = [f"# Spot Sampling Check - Round {args.round}", "",
         "Generated by `studies/spot-first-sampling/scripts/18-check-spot-sampling.py`. Summary numbers only (no Case IDs). No training.", "",
         f"- {dataset}, Round {args.round}: the {len(cases)} training cases (validation and test cases not used); "
         f"{int(n_spots.sum())} spots on the preprocessed grid ({info['data_identifier']}, voxel "
         f"{voxel_ml * 1000:.4g} mm3); {no_spot} cases without a spot.",
         f"- Share of forced-patch centres in each spot size group. Expected: exact, from the counts. Simulated: "
         f"{args.draws:,} draws (seed {args.seed}); spot-first through `nnUNetDatasetSpotFirst.draw`.", "",
         "| Spot size (preprocessed grid) | Spots | Share of spots | nnU-Net's rule: expected | simulated "
         "| Spot-first: expected | simulated |", "|---|---|---|---|---|---|---|"]
    for i, (_, _, name) in enumerate(SPOT_BINS):
        L.append(f"| {name} | {n_spots[i]} | {pct(n_spots[i] / max(1, n_spots.sum()))} | {pct(exp_old[i])} | "
                 f"{pct(sim_old[i])} | {pct(exp_new[i])} | {pct(sim_new[i])} |")
    L.append(f"| No spot in the case (random centre) | - | - | {pct(no_spot / len(cases))} | {pct(sim_old[-1])} | "
             f"{pct(no_spot / len(cases))} | {pct(sim_new[-1])} |")
    L += ["", f"**Forced-patch centres in spots below 0.1 mL: {pct(exp_old[0])} under nnU-Net's rule, "
              f"{pct(exp_new[0])} under spot-first (expected).**", ""]
    out = index / f"Spot Sampling Check - Round {args.round}.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[4:]))
    print(f"Wrote {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
