#!/bin/bash
#SBATCH --job-name=ht-evaluate
#SBATCH --account=all
#SBATCH --partition=cpu2019
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, steps 7 and 8: the evaluation of all the models on their test patients.
#   1. Known-answer test of the evaluation code on synthetic data (src/tests/run-evaluation-test.sh; no patient data):
#      if the scoring or the statistics give a wrong known answer, the job stops before the real data.
#   2. Step 7: every prediction in predictions/ scored against the radiologist's mask (src/evaluate/07-evaluate.py).
#   3. Step 8: the equivalence test and the exploratory analyses, the Results Report and the W&B run
#      "evaluation" (src/evaluate/08-statistics.py).
# A comparison whose trainings are not all finished shows as pending, so the job can run at any time: run it
# again when more trainings have finished (it redoes everything from the predictions, in a few minutes).
# Submit from ~/ensf620/ESCAPE-NA1-HT:
#   sbatch code/studies/mixed-vs-specialists/slurm/04-evaluate.sbatch
#   sbatch --dependency=afterany:<training array ID> code/studies/mixed-vs-specialists/slurm/04-evaluate.sbatch    once that array has ended
# Results in results/: Results Report.md and Summary.json (summary numbers only), figures/, and with Case IDs
# (never in git): Per-Patient Metrics.csv, Paired Differences.csv. The log ends with "EVALUATION DONE".
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u
CPUS="${SLURM_CPUS_PER_TASK:-8}"

echo "== 1. Known-answer test of the evaluation code (synthetic data)"
if [ -n "${SLURM_JOB_ID:-}" ] && [ -d "/scratch/$SLURM_JOB_ID" ]; then
    WORK="/scratch/$SLURM_JOB_ID/evaluation-test"      # ARC deletes this job folder later on its own
else
    WORK="$ENSF_ROOT/tmp/evaluation-test-$(date +%Y%m%d-%H%M%S)"
fi
bash "$ENSF_CODE/src/tests/run-evaluation-test.sh" "$WORK"

echo
echo "== 2. Step 7: score every prediction"
python "$ENSF_CODE/src/evaluate/07-evaluate.py" --workers "$CPUS"

echo
echo "== 3. Step 8: statistics, report, W&B"
python "$ENSF_CODE/src/evaluate/08-statistics.py"

echo
echo "EVALUATION DONE $(date)"
