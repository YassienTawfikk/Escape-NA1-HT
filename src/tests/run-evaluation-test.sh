#!/bin/bash
# Known-answer test of the evaluation (steps 7 and 8) on synthetic data (no patient data). studies/mixed-vs-specialists/slurm/04-evaluate.sbatch
# runs it before every real evaluation, so the scoring and the statistics are shown to be right first.
#   fake project -> folds (step 2) -> export (step 3) -> copy, as the transfer to ARC does
#   -> src/tests/check-statistics.py: the measurements and statistics on numbers with known answers
#   -> three scenarios of src/tests/evaluation-known-answers.py (one model enough, not shown to be enough, trainings
#      still missing): predictions made by hand -> step 7 -> step 8 (W&B offline) -> compared with the known answers
#   -> step 7 must refuse a prediction that is not on its mask's grid
# Usage, with the Python environment active:
#   bash src/tests/run-evaluation-test.sh <new empty folder>
set -euo pipefail

WORK="${1:?usage: bash src/tests/run-evaluation-test.sh <new empty folder>}"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CPUS="${SLURM_CPUS_PER_TASK:-2}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
if [ -n "$(ls -A "$WORK")" ]; then echo "Not empty: $WORK"; exit 1; fi

# Every path points into the test folder, never at real data.
export ESCAPE_PROJECT="$WORK/project" ESCAPE_CURATED="$WORK/no-curated" ESCAPE_EXPORT_CACHE="$WORK/export-cache.json"
export ENSF_INPUTS="$WORK/inputs" ENSF_TABLES="$WORK/tables"
export nnUNet_raw="$ENSF_INPUTS/nnUNet_raw" nnUNet_preprocessed="$WORK/no-preprocessed" nnUNet_results="$WORK/no-results"
export WANDB_MODE=offline                    # W&B runs are written locally only: no login or network needed
unset WANDB_NAME WANDB_RUN_GROUP

step() { echo; echo "=== $(date +%H:%M:%S) $*"; }
start=$(date +%s)

step "1/6 Synthetic project (36 CT + 24 MRI fake cases), folds and export (steps 2 and 3)"
python "$CODE/src/tests/make-synthetic-project.py" "$ESCAPE_PROJECT"
python "$CODE/preprocessing/scripts/02-make-folds.py"
python "$CODE/preprocessing/scripts/03-export-nnunet.py" --workers "$CPUS"
cp -r "$ESCAPE_PROJECT/04 - nnU-Net Inputs" "$ENSF_INPUTS"
mkdir -p "$ENSF_TABLES"
cp "$ESCAPE_PROJECT/02 - Tables/Cases.csv" "$ENSF_TABLES/"

step "2/6 Measurements and statistics on numbers with known answers"
python "$CODE/src/tests/check-statistics.py"

n=3
for scenario in enough not-enough partial; do
    step "$n/6 Scenario '$scenario': predictions with known scores -> step 7 -> step 8 -> compare"
    export ENSF_PREDICTIONS="$WORK/$scenario/predictions" ENSF_RESULTS="$WORK/$scenario/results" WANDB_DIR="$WORK/$scenario"
    mkdir -p "$WANDB_DIR"
    python "$CODE/src/tests/evaluation-known-answers.py" make "$scenario"
    python "$CODE/src/evaluate/07-evaluate.py" --workers "$CPUS"
    python "$CODE/src/evaluate/08-statistics.py"
    python "$CODE/src/tests/evaluation-known-answers.py" check
    n=$((n + 1))
done

step "6/6 Step 7 must refuse a prediction that is not on its mask's grid"
export ENSF_PREDICTIONS="$WORK/bad-grid/predictions" ENSF_RESULTS="$WORK/bad-grid/results"
python "$CODE/src/tests/evaluation-known-answers.py" make bad-grid
if python "$CODE/src/evaluate/07-evaluate.py" --workers "$CPUS" > "$WORK/bad-grid/step7.log" 2>&1; then
    echo "CHECK FAILED: step 7 scored a prediction that is not on its mask's grid"; exit 1
fi
if ! grep -q "is not on its mask's grid" "$WORK/bad-grid/step7.log"; then
    cat "$WORK/bad-grid/step7.log"; echo "CHECK FAILED: step 7 stopped, but for another reason"; exit 1
fi
echo "  ok  step 7 stopped: $(tail -n 1 "$WORK/bad-grid/step7.log")"

echo
echo "EVALUATION TEST PASSED in $(( $(date +%s) - start )) s (files in $WORK)"
