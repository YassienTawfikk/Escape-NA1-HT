#!/bin/bash
#SBATCH --job-name=ht-evaluate-spotfirst
#SBATCH --account=all
#SBATCH --partition=cpu2019
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, improving the model (exploratory): score the spot-first predictions and compare them with the
# study's Mixed model on the same test patients. Like studies/resencl-fold1/slurm/09-evaluate-variant.sbatch, but everything it writes goes
# to improve/results-spotfirst/, so the ResEnc L run's files in improve/results/ are never touched, and nothing goes
# to /scratch (writes there hung on ARC on 8 Nov 2026).
#   1. Known-answer test of the evaluation code on synthetic data (src/tests/run-evaluation-test.sh), in tmp/.
#   2. Step 7 (src/evaluate/07-evaluate.py) on improve/predictions/ (spot-first, and ResEnc L again): writes
#      improve/results-spotfirst/Per-Patient Metrics.csv and Evaluated Runs.json.
#   3. Step 14 (src/evaluate/14-compare-variant.py): Dice against the study's Mixed model and the retraining yardstick,
#      with the verdict. Writes improve/results-spotfirst/Spot-First Comparison Report.md.
#   4. Step 19 (src/evaluate/19-compare-spot-errors.py): spots found by size, invented spots, the lost-Dice split, step 9's
#      definitions. Writes improve/results-spotfirst/Spot-First Error Comparison.md.
# The study's predictions and results are only read. Reports: summary numbers only. Per-Patient Metrics.csv holds
# Case IDs (never in git). Submit from ~/ensf620/ESCAPE-NA1-HT; the round is optional (1 by default):
#   sbatch code/studies/spot-first-sampling/slurm/12-evaluate-spotfirst.sbatch
# Log: logs/ht-evaluate-spotfirst-<job ID>.out, ending with "SPOT-FIRST EVALUATION DONE".
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u
RUN=Mixed-SpotFirst
ROUND="${1:-1}"
case "$ROUND" in [1-5]) ;; *) echo "The round must be 1 to 5 (got '$ROUND')"; exit 1 ;; esac
CPUS="${SLURM_CPUS_PER_TASK:-8}"
WORK="$ENSF_ROOT/tmp/evaluation-test-${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"

echo "== 1. Known-answer test of the evaluation code (synthetic data, in $WORK)"
timeout 20m bash "$ENSF_CODE/src/tests/run-evaluation-test.sh" "$WORK"

echo
echo "== 2. Step 7: score the predictions in improve/predictions/"
echo "(Only variants are in improve/predictions/, so step 7 lists Mixed, CT and MRI as not finished: expected.)"
export ENSF_STUDY_RESULTS="$ENSF_RESULTS" ENSF_STUDY_PREDICTIONS="$ENSF_PREDICTIONS"   # the study's: only read
export nnUNet_preprocessed="$ENSF_ROOT/improve/nnUNet_preprocessed"   # the variant's rounds, checked by step 7
export ENSF_PREDICTIONS="$ENSF_ROOT/improve/predictions"
export ENSF_RESULTS="$ENSF_ROOT/improve/results-spotfirst"
[ -d "$ENSF_PREDICTIONS/$RUN/round_$ROUND" ] || { echo "Not found: $ENSF_PREDICTIONS/$RUN/round_$ROUND"; exit 1; }
python "$ENSF_CODE/src/evaluate/07-evaluate.py" --workers "$CPUS"

echo
echo "== 3. Step 14: $RUN against the study's Mixed model and the retraining yardstick"
python "$ENSF_CODE/src/evaluate/14-compare-variant.py" --run "$RUN" \
    --report "$ENSF_RESULTS/Spot-First Comparison Report.md"

echo
echo "== 4. Step 19: spots found, invented spots and the lost-Dice split, Round $ROUND"
python "$ENSF_CODE/src/evaluate/19-compare-spot-errors.py" --run "$RUN" --round "$ROUND" --workers "$CPUS" \
    --report "$ENSF_RESULTS/Spot-First Error Comparison.md"

echo
echo "SPOT-FIRST EVALUATION DONE $(date)"
