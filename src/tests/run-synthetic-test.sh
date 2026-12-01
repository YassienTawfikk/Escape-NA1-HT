#!/bin/bash
# Whole-pipeline test on synthetic data (no patient data). Run by preprocessing/slurm/00-setup-env.sbatch on ARC.
#   fake project -> folds (step 2) -> export (step 3) -> copy, as the transfer to ARC does -> nnU-Net planning
#   and preprocessing (step 4) -> 1-epoch CPU training of the Mixed model, Round 1, with W&B logging (offline)
#   -> prediction of Round 1's test cases (step 6) -> checks (src/tests/check-synthetic-run.py).
# Usage, with the Python environment active:
#   bash src/tests/run-synthetic-test.sh <new empty folder, no spaces in its path>
set -euo pipefail

WORK="${1:?usage: bash src/tests/run-synthetic-test.sh <new empty folder>}"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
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
export nnUNet_n_proc_DA=2                    # augmentation workers; the CPU training itself uses the rest
export WANDB_MODE=offline                    # W&B charts are written locally only: the test needs no login or network
export WANDB_DIR="$WORK"
export WANDB_NAME=synthetic-test
TRAINER=nnUNetTrainer_1epoch_WandB
read -r MIXED CONFIGURATION < <(python - "$CODE" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1] + "/src")
import common
cfg = common.load_config()
print(cfg["nnunet"]["mixed"].strip(), cfg["training"]["nnunet_configuration"].strip())
EOF
)
[ -n "${CONFIGURATION:-}" ] || { echo "Could not read config/study.ini"; exit 1; }

step() { echo; echo "=== $(date +%H:%M:%S) $*"; }
start=$(date +%s)

step "1/7 Make a synthetic project (36 CT + 24 MRI fake cases)"
python "$CODE/src/tests/make-synthetic-project.py" "$ESCAPE_PROJECT"

step "2/7 Folds (step 2)"
python "$CODE/preprocessing/scripts/02-make-folds.py"

step "3/7 Export to nnU-Net (step 3)"
python "$CODE/preprocessing/scripts/03-export-nnunet.py" --workers "$CPUS"

step "4/7 Copy the export, as the transfer to ARC does"
cp -r "$ESCAPE_PROJECT/04 - nnU-Net Inputs" "$ENSF_INPUTS"

step "5/7 nnU-Net planning and preprocessing (step 4)"
python "$CODE/preprocessing/scripts/04-preprocess-nnunet.py" --workers "$CPUS"

step "6/7 Train the Mixed model, Round 1 (nnU-Net fold 0), for 1 epoch on CPU"
nnUNetv2_train "$MIXED" "$CONFIGURATION" 0 -tr "$TRAINER" -device cpu

step "7/7 Predict Round 1's test cases (step 6) and check"
python "$CODE/src/train/06-predict-round.py" --model Mixed --round 1 --trainer "$TRAINER" --device cpu --workers "$CPUS"
python "$CODE/src/tests/check-synthetic-run.py" --model Mixed --round 1 --trainer "$TRAINER"

echo
echo "SYNTHETIC TEST PASSED in $(( ($(date +%s) - start) / 60 )) min (files in $WORK)"
