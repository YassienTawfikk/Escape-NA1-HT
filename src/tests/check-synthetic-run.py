"""Last part of src/tests/run-synthetic-test.sh: checks that one round's training and prediction did what we intend.

  1. Training used our rounds: nnU-Net's training log reports exactly the train / validation counts of
     splits_final.json, read from the file we put in place (not a split nnU-Net made itself).
  2. The predictions are exactly that round's test cases, none of which was in training.
  3. Every prediction lies on the grid of its exported mask (same shape and position) and holds only 0 and 1.
  4. For a W&B trainer (name ending in _WandB): W&B started and wrote this run's files.

Usage (same environment as the test):
    python src/tests/check-synthetic-run.py --model Mixed --round 1 --trainer nnUNetTrainer_1epoch_WandB
"""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import nibabel as nib

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import common as C


def fail(msg):
    sys.exit(f"CHECK FAILED: {msg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["Mixed", "CT", "MRI"])
    ap.add_argument("--round", required=True, type=int)
    ap.add_argument("--trainer", required=True)
    args = ap.parse_args()
    cfg = C.load_config()
    name = cfg["nnunet"][args.model.lower()].strip()
    mixed = cfg["nnunet"]["mixed"].strip()
    configuration = cfg["training"]["nnunet_configuration"].strip()
    raw, pre, res = (Path(os.environ[v]) for v in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"))
    inputs = Path(os.environ.get("ENSF_INPUTS") or raw.parent)
    preds = Path(os.environ.get("ENSF_PREDICTIONS") or res.parent / "predictions")
    fold = args.round - 1

    split = json.loads((pre / name / "splits_final.json").read_text(encoding="utf-8"))[fold]
    if (pre / name / "splits_final.json").read_bytes() != (inputs / "splits" / name / "splits_final.json").read_bytes():
        fail("nnUNet_preprocessed holds a different splits_final.json than the export")
    tests = next(t for t in json.loads((inputs / "splits" / name / "test_cases.json").read_text(encoding="utf-8"))
                 if t["round"] == args.round)["test"]

    fold_dir = res / name / f"{args.trainer}__nnUNetPlans__{configuration}" / f"fold_{fold}"
    logs = sorted(fold_dir.glob("training_log_*.txt"))
    if not logs:
        fail("no training log found")
    text = logs[-1].read_text(encoding="utf-8", errors="replace")
    m = re.search(r"This split has (\d+) training and (\d+) validation cases", text)
    if "Using splits from existing split file" not in text or not m:
        fail("the training log does not show that our split file was used")
    if (int(m.group(1)), int(m.group(2))) != (len(split["train"]), len(split["val"])):
        fail(f"training used {m.group(1)} train / {m.group(2)} validation cases, our Round {args.round} has "
             f"{len(split['train'])} / {len(split['val'])}")
    print(f"1. Training used our Round {args.round}: {m.group(1)} train / {m.group(2)} validation cases")

    out = preds / args.model / f"round_{args.round}"
    got = sorted(p.name[:-len(".nii.gz")] for p in out.glob("*.nii.gz"))
    if got != sorted(tests):
        fail(f"predictions {got} are not the test cases {sorted(tests)}")
    if set(tests) & (set(split["train"]) | set(split["val"])):
        fail("a test case was in training")
    print(f"2. {len(got)} predictions = Round {args.round}'s test cases; none of them was in training")

    dice = []
    for c in tests:
        p, g = nib.load(out / f"{c}.nii.gz"), nib.load(raw / mixed / "labelsTr" / f"{c}.nii.gz")
        if p.shape != g.shape or not np.allclose(p.affine, g.affine, atol=1e-3):
            fail(f"{c}: prediction is not on the grid of the exported mask")
        a = np.asarray(p.dataobj)
        if not set(np.unique(a).tolist()) <= {0, 1}:
            fail(f"{c}: prediction holds values other than 0 and 1")
        a, b = a > 0, np.asarray(g.dataobj) > 0
        dice.append(2 * (a & b).sum() / max(int(a.sum() + b.sum()), 1))
    print(f"3. Every prediction is on its mask's grid and holds only 0 and 1 "
          f"(mean Dice {np.mean(dice):.2f} after 1 tiny epoch: information only, not a result)")

    if args.trainer.endswith("_WandB"):
        id_file = fold_dir / "wandb_run_id.txt"
        if not id_file.is_file() or "W&B: logging to run" not in text:
            fail("the W&B trainer did not start W&B (see the training log)")
        run_id = id_file.read_text(encoding="utf-8").strip()
        wdir = Path(os.environ.get("WANDB_DIR") or ".") / "wandb"
        runs = [p for p in wdir.glob(f"*-{run_id}") if (p / f"run-{run_id}.wandb").is_file()
                and (p / f"run-{run_id}.wandb").stat().st_size > 0] if wdir.is_dir() else []
        if not runs:
            fail(f"no W&B files for run {run_id} in {wdir}")
        print(f"4. W&B logged the training (run {run_id}, mode {os.environ.get('WANDB_MODE', 'online')})")


if __name__ == "__main__":
    main()
