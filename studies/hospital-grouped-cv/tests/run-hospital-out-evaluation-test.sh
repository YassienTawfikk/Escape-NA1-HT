#!/bin/bash
# End-to-end test of the hospital-out evaluation (step 25) on synthetic data (no patient data). Builds a fake
# ~/ensf620/ESCAPE-NA1-HT in <folder>/root:
#   fake project -> folds (step 2) -> export (step 3) -> inputs/ and tables/, as the transfer to ARC does
#   -> hospital-out folds as step 23 writes them, and what the setup (step 24) leaves
#   -> predictions made by hand: the study's (Mixed, Mixed-repeat), improve's (Mixed-ResEncL), the held-out ones
#   -> step 7 on the study's and improve's runs -> step 14 on Round 1 alone gives the expected reproduction numbers
#   -> step 25 --check-reproduction: passes with them; fails with a wrong number; fails when a prediction was changed
#   -> step 25 --prepare (twice) -> step 7 on the held-out runs -> step 25 --evaluate -> known answers
#   -> step 25 --evaluate must stop: a hospital-out round not scored; folds not the ones the setup was made for
# Usage, with the Python environment active:
#   bash studies/hospital-grouped-cv/tests/run-hospital-out-evaluation-test.sh <new empty folder>
# Ends with "HOSPITAL-OUT EVALUATION TEST PASSED".
set -euo pipefail

WORK="${1:?usage: bash studies/hospital-grouped-cv/tests/run-hospital-out-evaluation-test.sh <new empty folder>}"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CPUS="${SLURM_CPUS_PER_TASK:-2}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
if [ -n "$(ls -A "$WORK")" ]; then echo "Not empty: $WORK"; exit 1; fi
ROOT="$WORK/root"
mkdir -p "$ROOT"

unset ENSF_STUDY_RESULTS ENSF_STUDY_PREDICTIONS ENSF_PREDICTIONS ENSF_RESULTS ENSF_INPUTS ENSF_TABLES nnUNet_preprocessed
export ESCAPE_PROJECT="$WORK/project" ESCAPE_CURATED="$WORK/no-curated" ESCAPE_EXPORT_CACHE="$WORK/export-cache.json"
export nnUNet_raw="$ROOT/inputs/nnUNet_raw" nnUNet_results="$WORK/no-results"
export WANDB_MODE=disabled MPLBACKEND=Agg
HELPER="$CODE/studies/hospital-grouped-cv/tests/hospital-out-evaluation-known-answers.py"
S25="$CODE/studies/hospital-grouped-cv/scripts/25-compare-hospital-out.py"
S7="$CODE/src/evaluate/07-evaluate.py"

step() { echo; echo "=== $(date +%H:%M:%S) $*"; }
start=$(date +%s)

step "1/7 Synthetic project (36 CT + 24 MRI fake cases), folds and export (steps 2 and 3)"
python "$CODE/src/tests/make-synthetic-project.py" "$ESCAPE_PROJECT" > "$WORK/make.log"
python "$CODE/preprocessing/scripts/02-make-folds.py" > "$WORK/folds.log"
python "$CODE/preprocessing/scripts/03-export-nnunet.py" --workers "$CPUS" > "$WORK/export.log"
cp -r "$ESCAPE_PROJECT/04 - nnU-Net Inputs" "$ROOT/inputs"
mkdir -p "$ROOT/tables"
cp "$ESCAPE_PROJECT/02 - Tables/Cases.csv" "$ROOT/tables/"

step "2/7 Case-mix appendix against step 23; hospital-out folds and predictions made by hand"
python "$HELPER" unit
python "$HELPER" folds "$ROOT"
python "$HELPER" make "$ROOT"

step "3/7 Step 7 on the study's runs and on improve's ResEnc L"
ENSF_INPUTS="$ROOT/inputs" ENSF_PREDICTIONS="$ROOT/predictions" ENSF_RESULTS="$ROOT/results" \
    python "$S7" --workers "$CPUS" > "$WORK/step7-study.log"
ENSF_INPUTS="$ROOT/inputs" ENSF_PREDICTIONS="$ROOT/improve/predictions" ENSF_RESULTS="$ROOT/improve/results-resencl-rounds" \
    python "$S7" --workers "$CPUS" > "$WORK/step7-improve.log"

step "4/7 Reproduction check: expected numbers from step 14 on Round 1 alone"
python "$HELPER" round1 "$ROOT/improve/results-resencl-rounds/Per-Patient Metrics.csv" "$WORK/round1-only"
ENSF_INPUTS="$ROOT/inputs" ENSF_TABLES="$ROOT/tables" ENSF_STUDY_RESULTS="$ROOT/results" ENSF_RESULTS="$WORK/round1-only" \
    python "$CODE/src/evaluate/14-compare-variant.py" --run Mixed-ResEncL --report "$WORK/Step 14 Report.md" > "$WORK/step14.log"
read -r -a EXPECT <<< "$(python "$HELPER" expect "$WORK/Step 14 Report.md")"
echo "  step 14 on Round 1: ${EXPECT[*]}"
python "$S25" --root "$ROOT" --check-reproduction "${EXPECT[@]}" --workers "$CPUS"
if python "$S25" --root "$ROOT" --check-reproduction "${EXPECT[@]}" --expect all=+9.999,+0.000,+0.000 \
        --workers "$CPUS" > "$WORK/wrong-expect.log" 2>&1; then
    cat "$WORK/wrong-expect.log"; echo "CHECK FAILED: the reproduction check passed a wrong number"; exit 1
fi
grep -q "REPRODUCTION CHECK FAILED" "$WORK/wrong-expect.log" || { cat "$WORK/wrong-expect.log"; exit 1; }
echo "  ... and failed with a wrong number, as it should"
ONE="$(ls "$ROOT/improve/predictions/Mixed-ResEncL/round_1/"*.nii.gz | head -n 1)"
cp "$ONE" "$WORK/saved.nii.gz"
cp "$ROOT/predictions/Mixed/round_1/$(basename "$ONE")" "$ONE"          # another prediction in its place
if python "$S25" --root "$ROOT" --check-reproduction "${EXPECT[@]}" --workers "$CPUS" > "$WORK/changed.log" 2>&1; then
    cat "$WORK/changed.log"; echo "CHECK FAILED: the reproduction check passed a changed prediction"; exit 1
fi
grep -q "1 do not" "$WORK/changed.log" || { cat "$WORK/changed.log"; exit 1; }
cp "$WORK/saved.nii.gz" "$ONE"
echo "  ... and failed when a prediction no longer gave its stored voxel counts, as it should"

step "5/7 Links for step 7, then step 7 on the held-out runs"
python "$S25" --root "$ROOT" --prepare
python "$S25" --root "$ROOT" --prepare
ENSF_INPUTS="$ROOT/hospout/inputs" ENSF_PREDICTIONS="$ROOT/hospout/predictions" ENSF_RESULTS="$ROOT/hospout/results" \
    nnUNet_preprocessed="$ROOT/hospout/nnUNet_preprocessed" python "$S7" --workers "$CPUS" > "$WORK/step7-hospout.log"
grep -E "^Mixed-" "$WORK/step7-hospout.log" | sed 's/^/  /'

step "6/7 Step 25 --evaluate, known answers"
python "$S25" --root "$ROOT" --evaluate --workers "$CPUS"
python "$HELPER" check "$ROOT"

step "7/7 Step 25 must stop: an unscored hospital-out round; folds that are not the ones set up"
SCORES="$ROOT/hospout/results/Per-Patient Metrics.csv"
cp "$SCORES" "$WORK/scores.csv"
python "$HELPER" drop5 "$WORK/scores.csv" "$WORK/no-round5"
cp "$WORK/no-round5/Per-Patient Metrics.csv" "$SCORES"
if python "$S25" --root "$ROOT" --evaluate --workers "$CPUS" > "$WORK/no-round5.log" 2>&1; then
    echo "CHECK FAILED: step 25 evaluated without Round 5"; exit 1
fi
grep -q "not scored by step 7" "$WORK/no-round5.log" || { cat "$WORK/no-round5.log"; exit 1; }
echo "  stopped: $(tail -n 1 "$WORK/no-round5.log")"
cp "$WORK/scores.csv" "$SCORES"
cp "$ROOT/hospout/setup.ok" "$WORK/setup.ok"
echo "0000  Hospital-Out Folds.csv" > "$ROOT/hospout/setup.ok"
if python "$S25" --root "$ROOT" --evaluate --workers "$CPUS" > "$WORK/other-folds.log" 2>&1; then
    echo "CHECK FAILED: step 25 evaluated folds that were not set up"; exit 1
fi
grep -q "setup.ok" "$WORK/other-folds.log" || { cat "$WORK/other-folds.log"; exit 1; }
echo "  stopped: $(tail -n 1 "$WORK/other-folds.log")"
cp "$WORK/setup.ok" "$ROOT/hospout/setup.ok"

echo
echo "HOSPITAL-OUT EVALUATION TEST PASSED in $(( $(date +%s) - start )) s"
