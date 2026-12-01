#!/bin/bash
#SBATCH --job-name=ht-evaluate-hospout
#SBATCH --account=all
#SBATCH --partition=cpu2019
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, hospital-out rounds (internal-external cross-validation, exploratory): the evaluation fixed in
# "Hospital-Out Plan.md" (17 November 2026). CPU only. It writes only to hospout/results/, two links in hospout/inputs/
# and tmp/ (tests); the study's results and predictions and improve/ are only read.
#   check     1. Known-answer tests of step 21's metrics (studies/network-comparison/tests/architecture-metrics-tests.py).
#             2. End-to-end test on synthetic data (studies/hospital-grouped-cv/tests/run-hospital-out-evaluation-test.sh), in tmp/.
#             3. Reproduction check (studies/hospital-grouped-cv/scripts/25-compare-hospital-out.py --check-reproduction): from the existing
#                cross-validation runs, study Round 1, the predictions re-read and ResEnc L minus default must give
#                +0.015 (90% interval +0.005 to +0.026), CT +0.016, MRI +0.015. Needs no hospital-out training.
#   evaluate  1 to 3 as above (the job stops if the reproduction check fails: nothing is scored); then
#             4. links for step 7 (--prepare); 5. step 7 (src/evaluate/07-evaluate.py, unchanged) on hospout/predictions/,
#             writing hospout/results/Per-Patient Metrics.csv; 6. step 25 --evaluate: report and summary.
#             Step 25 stops, evaluating nothing, if any hospital-out round of either model is not finished.
# Submit from ~/ensf620/ESCAPE-NA1-HT:
#   sbatch code/studies/hospital-grouped-cv/slurm/26-evaluate-hospital-out.sbatch check
#   sbatch --dependency=afterany:<training and resume job IDs, joined by :> code/studies/hospital-grouped-cv/slurm/26-evaluate-hospital-out.sbatch evaluate
# Log: logs/ht-evaluate-hospout-<job ID>.out, ending with "HOSPITAL-OUT EVALUATION DONE (<mode>)".
# Report: hospout/results/Hospital-Out Report.md (summary numbers only). Per-Patient Metrics.csv holds Case IDs: it
# stays on ARC, never in git.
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
WORK="$ENSF_ROOT/tmp/hospout-evaluation-test-${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
export MPLBACKEND=Agg WANDB_MODE=disabled
S25="$ENSF_CODE/studies/hospital-grouped-cv/scripts/25-compare-hospital-out.py"
HO="$ENSF_ROOT/hospout"

echo "== 1. Known-answer tests of the metrics (step 21's)"
python -W ignore::FutureWarning "$ENSF_CODE/studies/network-comparison/tests/architecture-metrics-tests.py" | tail -n 1

echo
echo "== 2. End-to-end test on synthetic data (in $WORK)"
( timeout 30m bash "$ENSF_CODE/studies/hospital-grouped-cv/tests/run-hospital-out-evaluation-test.sh" "$WORK" > "$WORK.log" 2>&1 ) \
    || { tail -n 60 "$WORK.log"; echo "END-TO-END TEST FAILED (full log: $WORK.log)"; exit 1; }
grep -E "MATCH|DIFFERENT|PASSED|FAIL|stopped:" "$WORK.log" | grep -v "^  ok" || true

echo
echo "== 3. Reproduction check, before any new number (stops here if it fails)"
python "$S25" --root "$ENSF_ROOT" --check-reproduction --workers "$CPUS"
if [ "$MODE" = check ]; then
    echo
    echo "HOSPITAL-OUT EVALUATION DONE (check) $(date)"
    exit 0
fi

echo
echo "== 4. Links for step 7 (hospout/inputs -> the study's Export Log.csv and nnUNet_raw)"
python "$S25" --root "$ENSF_ROOT" --prepare

echo
echo "== 5. Step 7: score the held-out predictions (writes hospout/results/)"
echo "(Only Mixed-Default and Mixed-ResEncL are in hospout/predictions/, so step 7 lists Mixed, CT and MRI as not"
echo " finished: expected.)"
ENSF_INPUTS="$HO/inputs" ENSF_PREDICTIONS="$HO/predictions" ENSF_RESULTS="$HO/results" \
    nnUNet_preprocessed="$HO/nnUNet_preprocessed" python "$ENSF_CODE/src/evaluate/07-evaluate.py" --workers "$CPUS"

echo
echo "== 6. Step 25: held out against cross-validation"
python "$S25" --root "$ENSF_ROOT" --evaluate --workers "$CPUS"

echo
echo "HOSPITAL-OUT EVALUATION DONE (evaluate) $(date)"
