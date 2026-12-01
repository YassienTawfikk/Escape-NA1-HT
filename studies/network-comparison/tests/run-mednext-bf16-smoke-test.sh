#!/bin/bash
# Smoke test of the bfloat16 MedNeXt trainers and their guard against non-finite losses, on synthetic data (no
# patient data), through the same scripts as the real run:
#   fake project -> folds (step 2) -> export (step 3) -> copy -> nnU-Net planning and preprocessing (step 4)
#   -> a variant folder like improve/nnUNet_preprocessed -> test plans nnUNetPlansMedNeXtSmoke (patch 16 x 64 x 64,
#      batch 2; MedNeXt needs patch sides that are multiples of 16)
#   -> CPU training with nnUNetTrainer_1epoch_WandB_MedNeXtLk3BF16Smoke through step 12 (1 epoch of 30 + 5
#      iterations, 2 augmentation workers, W&B offline), in bfloat16 (ENSF_BF16_ON_CPU=1: on GPUs it always is)
#   -> prediction of Round 1's test cases through step 13, also in bfloat16
#   -> the guard: step 12 with nnUNetTrainer_1epoch_WandB_MedNeXtLk3BF16NaNTest (every step reports a non-finite
#      loss) must stop with an error after its epoch, write the stop file and save no checkpoint; run again, it must
#      refuse to start
#   -> checks.
# Do not set TMPDIR to a long folder for this test: nnU-Net's data-loading workers make socket files in TMPDIR, and
# a socket file's path may be at most 107 characters (see studies/network-comparison/slurm/16-attention-unet-checks.sbatch).
# Usage, with the Python environment active and after 'bash src/nnunet/install-architectures.sh':
#   bash studies/network-comparison/tests/run-mednext-bf16-smoke-test.sh <new empty folder, no spaces in its path>
set -euo pipefail

WORK="${1:?usage: bash studies/network-comparison/tests/run-mednext-bf16-smoke-test.sh <new empty folder>}"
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
export nnUNet_n_proc_DA=2
export WANDB_MODE=offline WANDB_DIR="$WORK" WANDB_RUN_GROUP=test
export ENSF_BF16_ON_CPU=1                     # tests only: bfloat16 on CPUs too
TRAINER=nnUNetTrainer_1epoch_WandB_MedNeXtLk3BF16Smoke
NANTEST=nnUNetTrainer_1epoch_WandB_MedNeXtLk3BF16NaNTest
PLANS=nnUNetPlansMedNeXtSmoke
RUN=Mixed-MedNeXtBF16
MIXED="$(python - "$CODE" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/src")
import common
print(common.load_config()["nnunet"]["mixed"].strip())
PY
)"

step() { echo; echo "=== $(date +%H:%M:%S) $*"; }
start=$(date +%s)

step "1/8 Synthetic project, folds, export, copy (as the setup job's test)"
python "$CODE/src/tests/make-synthetic-project.py" "$ESCAPE_PROJECT"
python "$CODE/preprocessing/scripts/02-make-folds.py"
python "$CODE/preprocessing/scripts/03-export-nnunet.py" --workers "$CPUS"
cp -r "$ESCAPE_PROJECT/04 - nnU-Net Inputs" "$ENSF_INPUTS"

step "2/8 nnU-Net planning and preprocessing (step 4): the 'study' folder"
python "$CODE/preprocessing/scripts/04-preprocess-nnunet.py" --workers "$CPUS"

step "3/8 A variant folder like improve/nnUNet_preprocessed, and test plans $PLANS (patch 16 x 64 x 64, batch 2)"
export ENSF_STUDY_PREPROCESSED="$nnUNet_preprocessed" ENSF_STUDY_MODELS="$nnUNet_results" \
       ENSF_STUDY_PREDICTIONS="$ENSF_PREDICTIONS"
export nnUNet_preprocessed="$WORK/improve/nnUNet_preprocessed"
export nnUNet_results="$WORK/improve/nnUNet_results"
export ENSF_PREDICTIONS="$WORK/improve/predictions"
mkdir -p "$nnUNet_preprocessed"
cp -r "$ENSF_STUDY_PREPROCESSED/$MIXED" "$nnUNet_preprocessed/"
python - "$nnUNet_preprocessed/$MIXED" "$PLANS" <<'PY'
import json, sys
from pathlib import Path
folder, name = Path(sys.argv[1]), sys.argv[2]
plans = json.loads((folder / "nnUNetPlans.json").read_text(encoding="utf-8"))
plans["plans_name"] = name
plans["configurations"]["3d_fullres"]["patch_size"] = [16, 64, 64]
plans["configurations"]["3d_fullres"]["batch_size"] = 2
(folder / f"{name}.json").write_text(json.dumps(plans, indent=2), encoding="utf-8")
print(f"Wrote {name}.json")
PY

step "4/8 Train the Mixed model, Round 1, on CPU with MedNeXt-L in bfloat16 (step 12): 1 epoch of 30 + 5 iterations"
WANDB_NAME=mednext-bf16-smoke-test \
    python "$CODE/src/train/12-train-variant.py" --model Mixed --round 1 --plans "$PLANS" --trainer "$TRAINER" --device cpu

step "5/8 Predict Round 1's test cases in bfloat16 (step 13)"
python "$CODE/src/train/13-predict-variant.py" --model Mixed --round 1 --plans "$PLANS" --trainer "$TRAINER" \
    --results-name "$RUN" --device cpu --workers "$CPUS"

step "6/8 The guard: a training whose every step reports a non-finite loss must stop after its epoch"
G0=$(date +%s)
if WANDB_NAME=mednext-bf16-guard-test python "$CODE/src/train/12-train-variant.py" --model Mixed --round 1 \
        --plans "$PLANS" --trainer "$NANTEST" --device cpu > "$WORK/guard-1.txt" 2>&1; then
    echo "The guard did not stop the training"; exit 1
fi
echo "Stopped with an error after $(( $(date +%s) - G0 )) s, as it should"
grep -h "GUARD: training stopped" "$WORK/guard-1.txt"

step "7/8 The guard: the same training submitted again (as a resume job) must refuse to start"
G0=$(date +%s)
if WANDB_NAME=mednext-bf16-guard-test python "$CODE/src/train/12-train-variant.py" --model Mixed --round 1 \
        --plans "$PLANS" --trainer "$NANTEST" --device cpu > "$WORK/guard-2.txt" 2>&1; then
    echo "The stopped training started again"; exit 1
fi
grep -h -o "^RuntimeError: This training was stopped by the guard[^;]*" "$WORK/guard-2.txt" | head -n 1 \
    || { echo "The second start did not give the guard's refusal"; exit 1; }
if grep -q "Epoch 0" "$WORK/guard-2.txt"; then echo "The refused training ran an epoch first"; exit 1; fi
echo "Refused after $(( $(date +%s) - G0 )) s, without training"

step "8/8 Checks"
FOLD="$nnUNet_results/$MIXED/${TRAINER}__${PLANS}__3d_fullres/fold_0"
GUARD="$nnUNet_results/$MIXED/${NANTEST}__${PLANS}__3d_fullres/fold_0"
python - "$FOLD" "$GUARD" "$ENSF_PREDICTIONS/$RUN/round_1" "$ENSF_INPUTS" "$MIXED" "$WORK" "$TRAINER" "$PLANS" <<'PY'
import csv, json, re, sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import torch
fold, guard, pred, inputs = (Path(a) for a in sys.argv[1:5])
dataset, work, trainer, plans = sys.argv[5], Path(sys.argv[6]), sys.argv[7], sys.argv[8]
log = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted(fold.glob("training_log_*.txt")))
assert "MedNeXt precision: the network runs in bfloat16" in log, "the training log does not state bfloat16"
assert "Non-finite training loss" not in log and "GUARD" not in log, "the normal training reported non-finite losses"
losses = [float(x) for x in re.findall(r"(?:train_loss|val_loss) (-?[0-9.]+(?:e-?[0-9]+)?|nan|inf)", log)]
assert len(losses) >= 2 and all(np.isfinite(losses)), f"losses missing or not finite: {losses}"
ckpt = torch.load(fold / "checkpoint_final.pth", map_location="cpu", weights_only=False)
assert ckpt["trainer_name"] == trainer and sum(int(np.prod(v.shape)) for v in ckpt["network_weights"].values()) == 61781195
assert all(v.dtype == torch.float32 for v in ckpt["network_weights"].values()), "weights not stored in 32-bit"
test = next(t for t in json.loads((inputs / "splits" / dataset / "test_cases.json").read_text()) if t["round"] == 1)["test"]
assert sorted(p.name[:-7] for p in pred.glob("*.nii.gz")) == sorted(test), "predictions are not Round 1's test cases"
masks = {r["Case ID"]: inputs / r["Mask File"] for r in csv.DictReader(open(inputs / "Export Log.csv", newline="", encoding="utf-8"))}
for case in test:
    p, m = sitk.ReadImage(str(pred / f"{case}.nii.gz")), sitk.ReadImage(str(masks[case]))
    assert p.GetSize() == m.GetSize(), "a prediction is not on its mask's grid"
    assert set(np.unique(sitk.GetArrayFromImage(p)).tolist()) <= {0, 1}, "a prediction holds values other than 0 and 1"
stop = guard / "nonfinite_loss_stop.txt"
assert stop.is_file() and "30 of 30" in stop.read_text(encoding="utf-8"), "the guard's stop file is missing or wrong"
assert not list(guard.glob("checkpoint_*.pth")), "the stopped training saved a checkpoint"
glog = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted(guard.glob("training_log_*.txt")))
assert "Non-finite training loss in 30 of 30 steps of epoch 0" in glog and "GUARD: training stopped" in glog
print(f"Normal training in bfloat16: losses finite ({losses[0]:.3f} train, {losses[1]:.3f} validation), weights saved in "
      f"32-bit, {len(test)} test cases predicted in bfloat16 on their masks' grids; guard: stopped after epoch 0 "
      "(30 of 30 steps non-finite) with no checkpoint, and refused the second start")
PY

echo
echo "MEDNEXT BF16 SMOKE TEST PASSED in $(( ($(date +%s) - start) / 60 )) min (files in $WORK)"
