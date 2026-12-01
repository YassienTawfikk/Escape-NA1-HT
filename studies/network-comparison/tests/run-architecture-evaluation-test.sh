#!/bin/bash
# End-to-end test of the architecture comparison (step 21) on synthetic data (no patient data):
#   fake project -> folds (step 2) -> export (step 3) -> copy, as the transfer to ARC does
#   -> predictions made by hand for the study's runs and the new runs, Round 1 (MedNeXt left unfinished)
#   -> step 7 on both folders -> step 14 (ResEnc L vs default) -> step 21's reproduction check with step 14's numbers
#      (must pass) and with a wrong number (must fail) -> step 21 at 250 and at 1,000 epochs, step 19 on every pair
#   -> known answers (studies/network-comparison/tests/architecture-evaluation-known-answers.py check), no Case ID in any output
# Usage, with the Python environment active:
#   bash studies/network-comparison/tests/run-architecture-evaluation-test.sh <new empty folder>
set -euo pipefail

WORK="${1:?usage: bash studies/network-comparison/tests/run-architecture-evaluation-test.sh <new empty folder>}"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CPUS="${SLURM_CPUS_PER_TASK:-2}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
if [ -n "$(ls -A "$WORK")" ]; then echo "Not empty: $WORK"; exit 1; fi

# Every path points into the test folder, never at real data.
export ESCAPE_PROJECT="$WORK/project" ESCAPE_CURATED="$WORK/no-curated" ESCAPE_EXPORT_CACHE="$WORK/export-cache.json"
export ENSF_INPUTS="$WORK/inputs" ENSF_TABLES="$WORK/tables"
export nnUNet_raw="$ENSF_INPUTS/nnUNet_raw" nnUNet_preprocessed="$WORK/no-preprocessed" nnUNet_results="$WORK/no-results"
export ENSF_STUDY_PREDICTIONS="$WORK/predictions" ENSF_STUDY_RESULTS="$WORK/results"
export ENSF_PREDICTIONS="$WORK/improve/predictions" ENSF_RESULTS="$WORK/improve/results-architectures"
export WANDB_MODE=disabled MPLBACKEND=Agg
HELPER="$CODE/studies/network-comparison/tests/architecture-evaluation-known-answers.py"

step() { echo; echo "=== $(date +%H:%M:%S) $*"; }
start=$(date +%s)

step "1/7 Synthetic project (36 CT + 24 MRI fake cases), folds and export (steps 2 and 3)"
python "$CODE/src/tests/make-synthetic-project.py" "$ESCAPE_PROJECT" > "$WORK/make.log"
python "$CODE/preprocessing/scripts/02-make-folds.py" > "$WORK/folds.log"
python "$CODE/preprocessing/scripts/03-export-nnunet.py" --workers "$CPUS" > "$WORK/export.log"
cp -r "$ESCAPE_PROJECT/04 - nnU-Net Inputs" "$ENSF_INPUTS"
mkdir -p "$ENSF_TABLES"
cp "$ESCAPE_PROJECT/02 - Tables/Cases.csv" "$ENSF_TABLES/"

step "2/7 Predictions made by hand (study's runs and new runs, Round 1)"
python "$HELPER" make

step "3/7 Step 7 on the study's runs, then on the new runs"
ENSF_PREDICTIONS="$ENSF_STUDY_PREDICTIONS" ENSF_RESULTS="$ENSF_STUDY_RESULTS" \
    python "$CODE/src/evaluate/07-evaluate.py" --workers "$CPUS" > "$WORK/step7-study.log"
python "$CODE/src/evaluate/07-evaluate.py" --workers "$CPUS" > "$WORK/step7-new.log"
grep -c "" "$ENSF_STUDY_RESULTS/Per-Patient Metrics.csv" "$ENSF_RESULTS/Per-Patient Metrics.csv" | sed 's/^/  rows: /'

step "4/7 Step 14 (ResEnc L vs default), then step 21's reproduction check with its numbers"
python "$CODE/src/evaluate/14-compare-variant.py" --run Mixed-ResEncL --report "$WORK/Step 14 Report.md" > "$WORK/step14.log"
read -r -a EXPECT <<< "$(python "$HELPER" expect "$WORK/Step 14 Report.md")"
echo "  step 14: ${EXPECT[*]}"
python "$CODE/studies/network-comparison/scripts/21-compare-architectures.py" --check-reproduction "$ENSF_RESULTS/Per-Patient Metrics.csv" "${EXPECT[@]}"
echo "  ... and with a wrong expected CT difference it must fail:"
if python "$CODE/studies/network-comparison/scripts/21-compare-architectures.py" --check-reproduction "$ENSF_RESULTS/Per-Patient Metrics.csv" \
        "${EXPECT[@]}" --expect CT=+9.999 > "$WORK/wrong-expect.log" 2>&1; then
    cat "$WORK/wrong-expect.log"; echo "CHECK FAILED: the reproduction check passed a wrong number"; exit 1
fi
grep -q "REPRODUCTION CHECK FAILED" "$WORK/wrong-expect.log" || { cat "$WORK/wrong-expect.log"; echo "CHECK FAILED: stopped for another reason"; exit 1; }
echo "  failed as it should"

step "5/7 Step 21 at 250 epochs, step 19 on each pair, known answers"
python "$CODE/studies/network-comparison/scripts/21-compare-architectures.py" --epochs 250 --workers "$CPUS"
python "$CODE/studies/network-comparison/scripts/21-compare-architectures.py" --spot-reports --workers "$CPUS" > "$WORK/spots-250.log"
python "$HELPER" check 250

step "6/7 Step 21 at 1,000 epochs (MedNeXt unfinished), step 19 on each pair, known answers"
python "$CODE/studies/network-comparison/scripts/21-compare-architectures.py" --epochs 1000 --workers "$CPUS"
python "$CODE/studies/network-comparison/scripts/21-compare-architectures.py" --spot-reports --workers "$CPUS" > "$WORK/spots-1000.log"
ls "$ENSF_RESULTS/spot-reports" | sed 's/^/  /'
python "$HELPER" check 1000

step "7/7 Step 21 refuses to write into the study's results folder"
if ENSF_RESULTS="$ENSF_STUDY_RESULTS" python "$CODE/studies/network-comparison/scripts/21-compare-architectures.py" --epochs 250 \
        > "$WORK/same-folder.log" 2>&1; then
    echo "CHECK FAILED: step 21 wrote into the study's results folder"; exit 1
fi
grep -q "must be written elsewhere" "$WORK/same-folder.log" || { cat "$WORK/same-folder.log"; exit 1; }
echo "  refused"

echo
echo "ARCHITECTURE EVALUATION TEST PASSED in $(( $(date +%s) - start )) s"
