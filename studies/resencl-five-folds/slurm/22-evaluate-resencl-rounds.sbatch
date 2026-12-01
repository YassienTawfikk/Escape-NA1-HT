#!/bin/bash
#SBATCH --job-name=ht-evaluate-resencl-rounds
#SBATCH --account=all
#SBATCH --partition=cpu2019
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, ResEnc L over 5 rounds (exploratory): the evaluation fixed in "ResEnc L Five-Round Plan.md"
# (16 November 2026). CPU only. Everything it writes goes to improve/results-resencl-rounds/ (and tmp/ for the
# tests); the study's results and predictions and the other improve/ folders are only read. Nothing goes to /scratch.
#   check     1. Known-answer tests: studies/resencl-five-folds/tests/resencl-rounds-tests.py (hospital bootstrap) and
#                studies/network-comparison/tests/architecture-metrics-tests.py (the metrics, step 21's).
#             2. End-to-end test on synthetic data (studies/resencl-five-folds/tests/run-resencl-rounds-test.sh), in tmp/.
#             3. Reproduction check on the scores of 4 November (improve/results/Per-Patient Metrics.csv): ResEnc L
#                minus default, Round 1 alone, must give +0.015 (90% interval +0.005 to +0.026), CT +0.016, MRI +0.015.
#   evaluate  1 and 2 as above; step 7 (src/evaluate/07-evaluate.py, unchanged) on improve/predictions/, writing
#             improve/results-resencl-rounds/Per-Patient Metrics.csv; the reproduction check on these new scores (the
#             job stops if it fails); step 22 (studies/resencl-five-folds/scripts/22-compare-resencl-rounds.py --evaluate): report and summary.
#             Step 22 stops, evaluating nothing, if any round of ResEnc L is not finished.
# Submit from ~/ensf620/ESCAPE-NA1-HT:
#   sbatch code/studies/resencl-five-folds/slurm/22-evaluate-resencl-rounds.sbatch check
#   sbatch code/studies/resencl-five-folds/slurm/22-evaluate-resencl-rounds.sbatch evaluate
# To start the evaluation by itself when the trainings end, give their job IDs (training and resume jobs):
#   sbatch --dependency=afterany:<id>:<id>:... code/studies/resencl-five-folds/slurm/22-evaluate-resencl-rounds.sbatch evaluate
# Log: logs/ht-evaluate-resencl-rounds-<job ID>.out, ending with "RESENC L ROUND EVALUATION DONE (<mode>)".
# Reports: summary numbers only. Per-Patient Metrics.csv holds Case IDs: it stays on ARC, never in git.
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u
MODE="${1:-}"
case "$MODE" in check|evaluate) ;; *) echo "Give the mode: check or evaluate (got '$MODE')"; exit 1 ;; esac
CPUS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p "$ENSF_ROOT/tmp"
WORK="$ENSF_ROOT/tmp/resencl-rounds-test-${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
export MPLBACKEND=Agg WANDB_MODE=disabled

export ENSF_STUDY_RESULTS="$ENSF_RESULTS" ENSF_STUDY_PREDICTIONS="$ENSF_PREDICTIONS"     # the study's: only read
export nnUNet_preprocessed="$ENSF_ROOT/improve/nnUNet_preprocessed"   # the variants' rounds, checked by step 7
export ENSF_PREDICTIONS="$ENSF_ROOT/improve/predictions"
export ENSF_RESULTS="$ENSF_ROOT/improve/results-resencl-rounds"
OLD_SCORES="$ENSF_ROOT/improve/results/Per-Patient Metrics.csv"      # ResEnc L Round 1, scored on 4 November 2026
S22="$ENSF_CODE/studies/resencl-five-folds/scripts/22-compare-resencl-rounds.py"

echo "== 1. Known-answer tests"
python "$ENSF_CODE/studies/resencl-five-folds/tests/resencl-rounds-tests.py"
python -W ignore::FutureWarning "$ENSF_CODE/studies/network-comparison/tests/architecture-metrics-tests.py" | tail -n 1

echo
echo "== 2. End-to-end test on synthetic data (in $WORK)"
( unset ENSF_STUDY_RESULTS ENSF_STUDY_PREDICTIONS ENSF_PREDICTIONS ENSF_RESULTS nnUNet_preprocessed
  timeout 30m bash "$ENSF_CODE/studies/resencl-five-folds/tests/run-resencl-rounds-test.sh" "$WORK" > "$WORK.log" 2>&1 ) \
    || { tail -n 60 "$WORK.log"; echo "END-TO-END TEST FAILED (full log: $WORK.log)"; exit 1; }
grep -E "MATCH|DIFFERENT|PASSED|FAIL|stopped:" "$WORK.log" | grep -v "^  ok" || true

if [ "$MODE" = check ]; then
    echo
    echo "== 3. Reproduction check on the scores of 4 November ($OLD_SCORES)"
    python "$S22" --check-reproduction "$OLD_SCORES"
    echo
    echo "RESENC L ROUND EVALUATION DONE (check) $(date)"
    exit 0
fi

echo
echo "== 3. Step 7: score every run in improve/predictions/ (writes $ENSF_RESULTS)"
echo "(Only variants are in improve/predictions/, so step 7 lists Mixed, CT and MRI as not finished: expected.)"
python "$ENSF_CODE/src/evaluate/07-evaluate.py" --workers "$CPUS"

echo
echo "== 4. Reproduction check on the new scores, Round 1 alone (stops here if it fails)"
python "$S22" --check-reproduction "$ENSF_RESULTS/Per-Patient Metrics.csv"

echo
echo "== 5. Step 22: ResEnc L against the default, Rounds 2-5 and all 5 rounds"
python "$S22" --evaluate --workers "$CPUS"

echo
echo "RESENC L ROUND EVALUATION DONE (evaluate) $(date)"
