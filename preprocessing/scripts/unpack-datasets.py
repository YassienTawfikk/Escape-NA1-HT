"""Unpack nnU-Net's preprocessed files of some datasets, once, before their first trainings (run by preprocessing/slurm/unpack.sbatch).

nnU-Net trains from uncompressed copies (.npy) of its compressed preprocessed files (.npz). A training normally makes
them when it starts, but several trainings starting at the same moment would write the same files and could damage
them. Already unpacked files are only checked, not rewritten.

Usage (after 'source code/config/arc.env' and activating the venv):
    python unpack-datasets.py [--workers 8] CT MRI
"""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import os
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))   # common.py
import common as C


def main():
    ap = argparse.ArgumentParser(description="Unpack nnU-Net's preprocessed data for the given models")
    ap.add_argument("models", nargs="+", choices=["Mixed", "CT", "MRI"])
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or 4))
    args = ap.parse_args()
    from nnunetv2.training.dataloading.utils import unpack_dataset

    cfg = C.load_config()
    configuration = cfg["training"]["nnunet_configuration"].strip()
    pre = Path(os.environ.get("nnUNet_preprocessed") or sys.exit("nnUNet_preprocessed is not set"))
    for model in args.models:
        name = cfg["nnunet"][model.lower()].strip()
        plans = json.loads((pre / name / "nnUNetPlans.json").read_text(encoding="utf-8"))
        folder = pre / name / plans["configurations"][configuration]["data_identifier"]
        n = len(list(folder.glob("*.npz")))
        t = time.time()
        unpack_dataset(str(folder), unpack_segmentation=True, overwrite_existing=False,
                       num_processes=max(1, args.workers), verify_npy=True)
        images = len([p for p in folder.glob("*.npy") if not p.name.endswith("_seg.npy")])
        masks = len(list(folder.glob("*_seg.npy")))
        if not images == masks == n:
            sys.exit(f"{model} ({name}): {images} image and {masks} mask files unpacked for {n} cases")
        size = sum(p.stat().st_size for p in folder.glob("*.npy")) / 1e9
        print(f"{model} ({name}): {n} cases unpacked and checked in {time.time() - t:.0f} s, {size:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
