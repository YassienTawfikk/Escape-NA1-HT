#!/bin/bash
# Smoke test of the MedNeXt trainer on synthetic data (no patient data), through the same scripts as the real run:
#   fake project -> folds (step 2) -> export (step 3) -> copy -> nnU-Net planning and preprocessing (step 4)
#   -> a variant folder like improve/nnUNet_preprocessed (the study's data, rounds and default plans)
#   -> test plans nnUNetPlansMedNeXtSmoke: the default plans with a patch of 16 x 64 x 64 and batch 2. MedNeXt needs
#      patch sides that are multiples of 16; the synthetic scans' own patch is 20 x 64 x 64 (the study's real patch,
#      32 x 256 x 224, fits as it is). Same preprocessed data.
#   -> CPU training of the Mixed model, Round 1, with nnUNetTrainer_1epoch_WandB_MedNeXtLk3Smoke through step 12:
#      the real MedNeXt-L, 1 epoch of 30 + 5 iterations (one step takes seconds on CPUs), 2 multiprocess
#      augmentation workers, W&B offline -> prediction of Round 1's test cases through step 13
#   -> checks: the log names the network and the optimizer, the checkpoint holds MedNeXt-L and the AdamW state and
#      names the trainer, the losses are finite, the predictions are exactly Round 1's test cases, each on its
#      mask's grid with only 0 and 1, and W&B wrote the run's files.
# Do not set TMPDIR to a long folder for this test: nnU-Net's data-loading workers make socket files in TMPDIR, and
# a socket file's path may be at most 107 characters (see studies/network-comparison/slurm/16-attention-unet-checks.sbatch).
# Usage, with the Python environment active and after 'bash src/nnunet/install-architectures.sh':
#   bash studies/network-comparison/tests/run-mednext-smoke-test.sh <new empty folder, no spaces in its path>
set -euo pipefail

WORK="${1:?usage: bash studies/network-comparison/tests/run-mednext-smoke-test.sh <new empty folder>}"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CPUS="${SLURM_CPUS_PER_TASK:-2}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
if [ -n "$(ls -A "$WORK")" ]; then echo "Not empty: $WORK"; exit 1; fi
case "$WORK" in *" "*) echo "The folder path must not contain spaces: $WORK"; exit 1 ;; esac

# Every path points into the test folder, never at real data.
export ESCAPE_PROJECT="$WORK/project"
export ESCAPE_CURATED="$WORK/no-curated"
export ESCAPE_EXPORT_CACHE="$WORK/export-cache.json"
export ENSF_INPUTS="$WORK/inputs"
export ENSF_PREDICTIONS="$WORK/predictions"
export nnUNet_raw="$ENSF_INPUTS/nnUNet_raw"
export nnUNet_preprocessed="$WORK/nnUNet_preprocessed"
export nnUNet_results="$WORK/nnUNet_results"
export nnUNet_n_proc_DA=2                    # 2 augmentation worker processes for training, 1 for validation
export WANDB_MODE=offline WANDB_DIR="$WORK" WANDB_NAME=mednext-smoke-test WANDB_RUN_GROUP=test
TRAINER=nnUNetTrainer_1epoch_WandB_MedNeXtLk3Smoke
PLANS=nnUNetPlansMedNeXtSmoke
RUN=Mixed-MedNeXtLk3
MIXED="$(python - "$CODE" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/src")
import common
print(common.load_config()["nnunet"]["mixed"].strip())
PY
)"

step() { echo; echo "=== $(date +%H:%M:%S) $*"; }
start=$(date +%s)

step "1/7 Synthetic project, folds, export, copy (as the setup job's test)"
python "$CODE/src/tests/make-synthetic-project.py" "$ESCAPE_PROJECT"
python "$CODE/preprocessing/scripts/02-make-folds.py"
python "$CODE/preprocessing/scripts/03-export-nnunet.py" --workers "$CPUS"
cp -r "$ESCAPE_PROJECT/04 - nnU-Net Inputs" "$ENSF_INPUTS"

step "2/7 nnU-Net planning and preprocessing (step 4): the 'study' folder"
python "$CODE/preprocessing/scripts/04-preprocess-nnunet.py" --workers "$CPUS"

step "3/7 A variant folder like improve/nnUNet_preprocessed: the study's data, rounds and default plans"
export ENSF_STUDY_PREPROCESSED="$nnUNet_preprocessed" ENSF_STUDY_MODELS="$nnUNet_results" \
       ENSF_STUDY_PREDICTIONS="$ENSF_PREDICTIONS"
export nnUNet_preprocessed="$WORK/improve/nnUNet_preprocessed"
export nnUNet_results="$WORK/improve/nnUNet_results"
export ENSF_PREDICTIONS="$WORK/improve/predictions"
mkdir -p "$nnUNet_preprocessed"
cp -r "$ENSF_STUDY_PREPROCESSED/$MIXED" "$nnUNet_preprocessed/"

step "4/7 Test plans $PLANS: the default plans with a patch of 16 x 64 x 64 and batch 2"
python - "$nnUNet_preprocessed/$MIXED" "$PLANS" <<'PY'
import json, sys
from pathlib import Path
folder, name = Path(sys.argv[1]), sys.argv[2]
plans = json.loads((folder / "nnUNetPlans.json").read_text(encoding="utf-8"))
conf = plans["configurations"]["3d_fullres"]
print(f"Default plans of the synthetic scans: patch {conf['patch_size']}, batch {conf['batch_size']}")
plans["plans_name"] = name
conf["patch_size"], conf["batch_size"] = [16, 64, 64], 2
(folder / f"{name}.json").write_text(json.dumps(plans, indent=2), encoding="utf-8")
print(f"Wrote {name}.json: patch {conf['patch_size']}, batch {conf['batch_size']}, data {conf['data_identifier']}")
PY

step "5/7 Train the Mixed model, Round 1, on CPU with MedNeXt-L (step 12): 1 epoch of 30 + 5 iterations"
python "$CODE/src/train/12-train-variant.py" --model Mixed --round 1 --plans "$PLANS" --trainer "$TRAINER" --device cpu

step "6/7 Predict Round 1's test cases (step 13)"
python "$CODE/src/train/13-predict-variant.py" --model Mixed --round 1 --plans "$PLANS" --trainer "$TRAINER" \
    --results-name "$RUN" --device cpu --workers "$CPUS"

step "7/7 Checks"
FOLD="$nnUNet_results/$MIXED/${TRAINER}__${PLANS}__3d_fullres/fold_0"
python - "$FOLD" "$ENSF_PREDICTIONS/$RUN/round_1" "$ENSF_INPUTS" "$MIXED" "$WORK" "$TRAINER" "$PLANS" <<'PY'
import csv, json, re, sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import torch
fold, pred, inputs, work = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[5])
dataset, trainer, plans = sys.argv[4], sys.argv[6], sys.argv[7]
log = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted(fold.glob("training_log_*.txt")))
assert "MedNeXt: the network is MedNeXt-L, kernel 3" in log, "the training log does not name the network"
assert "AdamW, learning rate 0.001, weight decay 3e-05, eps 0.0001" in log, "the training log does not name the optimizer"
losses = [float(x) for x in re.findall(r"(?:train_loss|val_loss) (-?[0-9.]+(?:e-?[0-9]+)?|nan|inf)", log)]
assert len(losses) >= 2 and all(np.isfinite(losses)), f"training or validation loss missing or not finite: {losses}"
assert (fold / "checkpoint_final.pth").is_file(), "no final checkpoint"
ckpt = torch.load(fold / "checkpoint_final.pth", map_location="cpu", weights_only=False)
assert ckpt["trainer_name"] == trainer, f"the checkpoint names the trainer {ckpt['trainer_name']}"
weights = ckpt["network_weights"]
n = sum(int(np.prod(v.shape)) for v in weights.values())
assert n == 61781195 and "out_4.conv_out.weight" in weights and "bottleneck.7.conv1.weight" in weights, \
    f"the checkpoint does not hold MedNeXt-L ({n:,} parameters)"
group = ckpt["optimizer_state"]["param_groups"][0]
assert (group["eps"], tuple(group["betas"]), group["weight_decay"]) == (1e-4, (0.9, 0.999), 3e-5), \
    "the checkpoint's optimizer is not AdamW as published"
assert (fold / "validation" / "summary.json").is_file(), "nnU-Net's final validation did not run"
test = next(t for t in json.loads((inputs / "splits" / dataset / "test_cases.json").read_text()) if t["round"] == 1)["test"]
assert sorted(p.name[:-7] for p in pred.glob("*.nii.gz")) == sorted(test), "predictions are not Round 1's test cases"
masks = {r["Case ID"]: inputs / r["Mask File"] for r in csv.DictReader(open(inputs / "Export Log.csv", newline="", encoding="utf-8"))}
for case in test:
    p, m = sitk.ReadImage(str(pred / f"{case}.nii.gz")), sitk.ReadImage(str(masks[case]))
    assert p.GetSize() == m.GetSize() and np.allclose(p.GetSpacing(), m.GetSpacing(), atol=1e-4), \
        "a prediction is not on its mask's grid"
    assert set(np.unique(sitk.GetArrayFromImage(p)).tolist()) <= {0, 1}, "a prediction holds values other than 0 and 1"
info = json.loads((pred / "cases.json").read_text())
assert info["trainer"] == trainer and info["plans"] == plans
assert list((work / "wandb").glob("offline-run-*")), "W&B wrote no run files"
print(f"Training log names the network and the optimizer; losses finite ({losses[0]:.3f} train, {losses[1]:.3f} "
      f"validation); the checkpoint holds MedNeXt-L ({n:,} parameters) and the AdamW state and names {trainer}; "
      f"{len(test)} test cases predicted, each on its mask's grid with only 0 and 1; W&B wrote the run")
PY

echo
echo "MEDNEXT SMOKE TEST PASSED in $(( ($(date +%s) - start) / 60 )) min (files in $WORK)"
