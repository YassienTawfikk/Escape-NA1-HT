#!/bin/bash
# End-to-end test of the five-round ResEnc L comparison (step 22) on synthetic data (no patient data):
#   fake project -> folds (step 2) -> export (step 3) -> copy, as the transfer to ARC does
#   -> predictions made by hand: the default (Rounds 1-5), its retraining (Round 1), ResEnc L (Rounds 1-5)
#   -> step 7 on both folders -> step 14 on Round 1's scores alone -> step 22's reproduction check with step 14's
#      numbers (must pass) and with a wrong number (must fail) -> step 22 --evaluate -> known answers
#   -> step 22 must stop when a round of ResEnc L is not scored
# Usage, with the Python environment active:
#   bash studies/resencl-five-folds/tests/run-resencl-rounds-test.sh <new empty folder>
set -euo pipefail

WORK="${1:?usage: bash studies/resencl-five-folds/tests/run-resencl-rounds-test.sh <new empty folder>}"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CPUS="${SLURM_CPUS_PER_TASK:-2}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
if [ -n "$(ls -A "$WORK")" ]; then echo "Not empty: $WORK"; exit 1; fi

export ESCAPE_PROJECT="$WORK/project" ESCAPE_CURATED="$WORK/no-curated" ESCAPE_EXPORT_CACHE="$WORK/export-cache.json"
export ENSF_INPUTS="$WORK/inputs" ENSF_TABLES="$WORK/tables"
export nnUNet_raw="$ENSF_INPUTS/nnUNet_raw" nnUNet_preprocessed="$WORK/no-preprocessed" nnUNet_results="$WORK/no-results"
export ENSF_STUDY_PREDICTIONS="$WORK/predictions" ENSF_STUDY_RESULTS="$WORK/results"
export ENSF_PREDICTIONS="$WORK/improve/predictions" ENSF_RESULTS="$WORK/improve/results-resencl-rounds"
export WANDB_MODE=disabled MPLBACKEND=Agg
HELPER="$CODE/studies/resencl-five-folds/tests/resencl-rounds-known-answers.py"
S22="$CODE/studies/resencl-five-folds/scripts/22-compare-resencl-rounds.py"

step() { echo; echo "=== $(date +%H:%M:%S) $*"; }
start=$(date +%s)

step "1/6 Synthetic project (36 CT + 24 MRI fake cases), folds and export (steps 2 and 3)"
python "$CODE/src/tests/make-synthetic-project.py" "$ESCAPE_PROJECT" > "$WORK/make.log"
python "$CODE/preprocessing/scripts/02-make-folds.py" > "$WORK/folds.log"
python "$CODE/preprocessing/scripts/03-export-nnunet.py" --workers "$CPUS" > "$WORK/export.log"
cp -r "$ESCAPE_PROJECT/04 - nnU-Net Inputs" "$ENSF_INPUTS"
mkdir -p "$ENSF_TABLES"
cp "$ESCAPE_PROJECT/02 - Tables/Cases.csv" "$ENSF_TABLES/"

step "2/6 Predictions made by hand"
python "$HELPER" make

step "3/6 Step 7 on the study's runs, then on ResEnc L"
ENSF_PREDICTIONS="$ENSF_STUDY_PREDICTIONS" ENSF_RESULTS="$ENSF_STUDY_RESULTS" \
    python "$CODE/src/evaluate/07-evaluate.py" --workers "$CPUS" > "$WORK/step7-study.log"
python "$CODE/src/evaluate/07-evaluate.py" --workers "$CPUS" > "$WORK/step7-new.log"

step "4/6 Step 14 on Round 1 alone, then step 22's reproduction check with its numbers"
python "$HELPER" round1 "$ENSF_RESULTS/Per-Patient Metrics.csv" "$WORK/round1-only"
ENSF_RESULTS="$WORK/round1-only" python "$CODE/src/evaluate/14-compare-variant.py" --run Mixed-ResEncL \
    --report "$WORK/Step 14 Report.md" > "$WORK/step14.log"
read -r -a EXPECT <<< "$(python "$HELPER" expect "$WORK/Step 14 Report.md")"
echo "  step 14 on Round 1: ${EXPECT[*]}"
python "$S22" --check-reproduction "$ENSF_RESULTS/Per-Patient Metrics.csv" "${EXPECT[@]}"
if python "$S22" --check-reproduction "$ENSF_RESULTS/Per-Patient Metrics.csv" "${EXPECT[@]}" --expect all=+9.999,+0.000,+0.000 \
        > "$WORK/wrong-expect.log" 2>&1; then
    cat "$WORK/wrong-expect.log"; echo "CHECK FAILED: the reproduction check passed a wrong number"; exit 1
fi
grep -q "REPRODUCTION CHECK FAILED" "$WORK/wrong-expect.log" || { cat "$WORK/wrong-expect.log"; exit 1; }
echo "  ... and failed with a wrong number, as it should"

step "5/6 Step 22 --evaluate, known answers"
python "$S22" --evaluate --workers "$CPUS"
python "$HELPER" check

step "6/6 Step 22 stops when ResEnc L's Round 5 is not scored"
python "$HELPER" drop5 "$ENSF_RESULTS/Per-Patient Metrics.csv" "$WORK/no-round5"
if ENSF_RESULTS="$WORK/no-round5" python "$S22" --evaluate --workers "$CPUS" > "$WORK/no-round5.log" 2>&1; then
    echo "CHECK FAILED: step 22 evaluated without Round 5"; exit 1
fi
grep -q "not scored by step 7" "$WORK/no-round5.log" || { cat "$WORK/no-round5.log"; exit 1; }
echo "  stopped: $(tail -n 1 "$WORK/no-round5.log")"

echo
echo "RESENC L ROUND TEST PASSED in $(( $(date +%s) - start )) s"
