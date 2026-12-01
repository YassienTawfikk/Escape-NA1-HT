#!/bin/bash
# Smoke test of spot-first patch sampling on synthetic data (no patient data), as the setup job's synthetic test:
#   fake project -> folds (step 2) -> export (step 3) -> copy -> nnU-Net planning and preprocessing (step 4)
#   -> a variant folder like improve/nnUNet_preprocessed, without nnUNetPlans.json -> spot index (step 17, which
#   copies the plans in and checks the data) -> sampling check (step 18) -> 1-epoch CPU training of the Mixed model,
#   Round 1, with nnUNetTrainer_1epoch_WandB_SpotFirst through step 12, with 2 multiprocess augmentation workers
#   (W&B offline) -> prediction of Round 1's test cases (step 13) -> checks.
# Usage, with the Python environment active and after 'bash src/nnunet/install-spotfirst.sh':
#   bash studies/spot-first-sampling/tests/run-spotfirst-smoke-test.sh <new empty folder, no spaces in its path>
set -euo pipefail

WORK="${1:?usage: bash studies/spot-first-sampling/tests/run-spotfirst-smoke-test.sh <new empty folder>}"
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
export WANDB_MODE=offline WANDB_DIR="$WORK" WANDB_NAME=spotfirst-smoke-test WANDB_RUN_GROUP=test
TRAINER=nnUNetTrainer_1epoch_WandB_SpotFirst
MIXED="$(python - "$CODE" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1] + "/src")
import common
print(common.load_config()["nnunet"]["mixed"].strip())
EOF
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

step "3/8 A variant folder as improve/nnUNet_preprocessed after the ResEnc L planning: data, no nnUNetPlans.json"
export ENSF_STUDY_PREPROCESSED="$nnUNet_preprocessed" ENSF_STUDY_MODELS="$nnUNet_results" \
       ENSF_STUDY_PREDICTIONS="$ENSF_PREDICTIONS"
export nnUNet_preprocessed="$WORK/improve/nnUNet_preprocessed"
export nnUNet_results="$WORK/improve/nnUNet_results"
export ENSF_PREDICTIONS="$WORK/improve/predictions"
export ENSF_SPOT_INDEX="$WORK/improve/spot_index/$MIXED/nnUNetPlans_3d_fullres"
mkdir -p "$nnUNet_preprocessed"
cp -r "$ENSF_STUDY_PREPROCESSED/$MIXED" "$nnUNet_preprocessed/"
rm "$nnUNet_preprocessed/$MIXED/nnUNetPlans.json"

step "4/8 Spot index (step 17): copies the plans in, checks the data against the study's, finds the spots"
python "$CODE/studies/spot-first-sampling/scripts/17-build-spot-index.py" --model Mixed --workers "$CPUS"
cmp "$nnUNet_preprocessed/$MIXED/nnUNetPlans.json" "$ENSF_STUDY_PREPROCESSED/$MIXED/nnUNetPlans.json"
echo "Run again: the index already there must be found identical and kept"
python "$CODE/studies/spot-first-sampling/scripts/17-build-spot-index.py" --model Mixed --workers "$CPUS" | grep "identical; kept"

step "5/8 Sampling check (step 18), Round 1"
python "$CODE/studies/spot-first-sampling/scripts/18-check-spot-sampling.py" --model Mixed --round 1 --draws 5000

step "6/8 Train the Mixed model, Round 1, for 1 epoch on CPU with spot-first (step 12), 2 augmentation workers"
export ENSF_SPOT_TRACE="$WORK/spot-trace"
mkdir -p "$ENSF_SPOT_TRACE"
python "$CODE/src/train/12-train-variant.py" --model Mixed --round 1 --plans nnUNetPlans --trainer "$TRAINER" --device cpu
unset ENSF_SPOT_TRACE

step "7/8 Predict Round 1's test cases (step 13)"
python "$CODE/src/train/13-predict-variant.py" --model Mixed --round 1 --plans nnUNetPlans --trainer "$TRAINER" \
    --results-name Mixed-SpotFirst --device cpu --workers "$CPUS"

step "8/8 Checks"
FOLD="$nnUNet_results/$MIXED/${TRAINER}__nnUNetPlans__3d_fullres/fold_0"
python - "$FOLD" "$WORK/spot-trace" "$ENSF_PREDICTIONS/Mixed-SpotFirst/round_1" "$ENSF_INPUTS/splits/$MIXED" <<'EOF'
import json, sys
from pathlib import Path
fold, trace, pred, splits = (Path(a) for a in sys.argv[1:])
logs = sorted(fold.glob("training_log_*.txt"))
assert (fold / "checkpoint_final.pth").is_file(), "no final checkpoint"
assert logs and any("Spot-first sampling" in p.read_text() for p in logs), "the training log does not show spot-first"
files = list(trace.glob("*.txt"))
draws = [tuple(map(int, l.split())) for f in files for l in f.read_text().split("\n") if l]
multi = [s for s, n in draws if n > 1]
assert len(files) >= 3, f"draws from {len(files)} processes; expected the main process and 2 workers"
assert len(draws) >= 500, f"only {len(draws)} spot-first draws for 250 iterations of batch 2"
assert all(0 <= s < n for s, n in draws if s >= 0), "a drawn spot is out of range"
assert len(set(multi)) > 1, "cases with several spots always gave the same spot"
test = next(t for t in json.loads((splits / "test_cases.json").read_text()) if t["round"] == 1)["test"]
assert sorted(p.name[:-7] for p in pred.glob("*.nii.gz")) == sorted(test), "predictions are not Round 1's test cases"
print(f"Training log shows spot-first; {len(draws)} draws in {len(files)} processes (main + augmentation "
      f"workers); {len(test)} test cases predicted")
EOF

echo
echo "SPOT-FIRST SMOKE TEST PASSED in $(( ($(date +%s) - start) / 60 )) min (files in $WORK)"
