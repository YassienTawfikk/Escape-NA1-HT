#!/bin/bash
#SBATCH --job-name=ht-evaluate-architectures
#SBATCH --account=all
#SBATCH --partition=cpu2019
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, other architectures (exploratory): the evaluation fixed in "Architecture Evaluation Plan.md"
# (14 November 2026). CPU only. Everything it writes goes to improve/results-architectures/ (and tmp/ for the tests);
# the study's results and predictions and improve/results/ are only read. Nothing goes to /scratch.
#   check  1. Known-answer tests of the new metrics (studies/network-comparison/tests/architecture-metrics-tests.py).
#          2. End-to-end test on synthetic data (studies/network-comparison/tests/run-architecture-evaluation-test.sh), in tmp/.
#          3. Reproduction check on the scores of 4 November (improve/results/Per-Patient Metrics.csv): ResEnc L minus
#             default at 250 epochs must give +0.015 (90% interval +0.005 to +0.026), CT +0.016, MRI +0.015.
#   250    1 and 2 as above; then step 7 (src/evaluate/07-evaluate.py, unchanged) on improve/predictions/, writing
#   1000   improve/results-architectures/Per-Patient Metrics.csv; the reproduction check on these new scores (the job
#          stops if it fails); step 21 (studies/network-comparison/scripts/21-compare-architectures.py --epochs 250|1000): report, summary,
#          figures; step 19 (unchanged) on every pair compared: spot-reports/. Unfinished runs are left out and listed.
# Submit from ~/ensf620/ESCAPE-NA1-HT:
#   sbatch code/studies/network-comparison/slurm/20-evaluate-architectures.sbatch check
#   sbatch code/studies/network-comparison/slurm/20-evaluate-architectures.sbatch 250
#   sbatch code/studies/network-comparison/slurm/20-evaluate-architectures.sbatch 1000
# Log: logs/ht-evaluate-architectures-<job ID>.out, ending with "ARCHITECTURE EVALUATION DONE (<mode>)".
# Reports and figures: summary numbers only. Per-Patient Metrics.csv holds Case IDs: it stays on ARC, never in git.
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u
MODE="${1:-}"
case "$MODE" in check|250|1000) ;; *) echo "Give the mode: check, 250 or 1000 (got '$MODE')"; exit 1 ;; esac
CPUS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p "$ENSF_ROOT/tmp"
WORK="$ENSF_ROOT/tmp/architecture-evaluation-test-${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
export MPLBACKEND=Agg WANDB_MODE=disabled

# The study's folders (only read), then the comparison's own folders.
export ENSF_STUDY_RESULTS="$ENSF_RESULTS" ENSF_STUDY_PREDICTIONS="$ENSF_PREDICTIONS"
export nnUNet_preprocessed="$ENSF_ROOT/improve/nnUNet_preprocessed"   # the new runs' rounds, checked by step 7
export ENSF_PREDICTIONS="$ENSF_ROOT/improve/predictions"
export ENSF_RESULTS="$ENSF_ROOT/improve/results-architectures"
OLD_SCORES="$ENSF_ROOT/improve/results/Per-Patient Metrics.csv"      # ResEnc L, scored on 4 November 2026

echo "== 1. Known-answer tests of the new metrics"
python -W ignore::FutureWarning "$ENSF_CODE/studies/network-comparison/tests/architecture-metrics-tests.py"

echo
echo "== 2. End-to-end test on synthetic data (in $WORK)"
( unset ENSF_STUDY_RESULTS ENSF_STUDY_PREDICTIONS ENSF_PREDICTIONS ENSF_RESULTS nnUNet_preprocessed
  timeout 30m bash "$ENSF_CODE/studies/network-comparison/tests/run-architecture-evaluation-test.sh" "$WORK" > "$WORK.log" 2>&1 ) \
    || { tail -n 60 "$WORK.log"; echo "END-TO-END TEST FAILED (full log: $WORK.log)"; exit 1; }
grep -E "MATCH|DIFFERENT|PASSED|FAIL" "$WORK.log" | grep -v "^  ok" || true

if [ "$MODE" = check ]; then
    echo
    echo "== 3. Reproduction check on the scores of 4 November ($OLD_SCORES)"
    python "$ENSF_CODE/studies/network-comparison/scripts/21-compare-architectures.py" --check-reproduction "$OLD_SCORES"
    echo
    echo "ARCHITECTURE EVALUATION DONE (check) $(date)"
    exit 0
fi

echo
echo "== 3. Step 7: score every run in improve/predictions/ (writes $ENSF_RESULTS)"
echo "(Only variants are in improve/predictions/, so step 7 lists Mixed, CT and MRI as not finished: expected.)"
python "$ENSF_CODE/src/evaluate/07-evaluate.py" --workers "$CPUS"

echo
echo "== 4. Reproduction check on the new scores (stops here if it fails)"
python "$ENSF_CODE/studies/network-comparison/scripts/21-compare-architectures.py" --check-reproduction "$ENSF_RESULTS/Per-Patient Metrics.csv"

echo
echo "== 5. Step 21: the comparison at $MODE epochs"
python "$ENSF_CODE/studies/network-comparison/scripts/21-compare-architectures.py" --epochs "$MODE" --workers "$CPUS"

echo
echo "== 6. Step 19 on every pair compared (spot-reports/)"
python "$ENSF_CODE/studies/network-comparison/scripts/21-compare-architectures.py" --spot-reports --workers "$CPUS" > "$ENSF_RESULTS/spot-reports.log"
grep -E "^== Step 19|^Wrote|Step 19 reports" "$ENSF_RESULTS/spot-reports.log"

echo
echo "ARCHITECTURE EVALUATION DONE ($MODE) $(date)"
