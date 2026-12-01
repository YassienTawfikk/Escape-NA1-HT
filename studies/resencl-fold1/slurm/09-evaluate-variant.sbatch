#!/bin/bash
#SBATCH --job-name=ht-evaluate-variant
#SBATCH --account=all
#SBATCH --partition=cpu2019
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, improving the model, step 14: score a model variant's predictions and compare them with the
# study's model on the same test patients.
#   1. Known-answer test of the evaluation code on synthetic data (src/tests/run-evaluation-test.sh; no patient data).
#   2. Step 7 on the variant's predictions only (src/evaluate/07-evaluate.py): improve/predictions/ -> improve/results/.
#   3. Step 14 (src/evaluate/14-compare-variant.py): the variant against the study's model and the study's repeat run,
#      from results/Per-Patient Metrics.csv (only read).
# Submit from ~/ensf620/ESCAPE-NA1-HT; the run is optional (Mixed-ResEncL by default):
#   sbatch code/studies/resencl-fold1/slurm/09-evaluate-variant.sbatch
#   sbatch --dependency=afterok:<training job ID> code/studies/resencl-fold1/slurm/09-evaluate-variant.sbatch
# Results in improve/results/: Variant Comparison Report.md (summary numbers only) and, with Case IDs (never in
# git), Per-Patient Metrics.csv. The log ends with "VARIANT EVALUATION DONE".
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u
RUN="${1:-Mixed-ResEncL}"
CPUS="${SLURM_CPUS_PER_TASK:-8}"

echo "== 1. Known-answer test of the evaluation code (synthetic data)"
if [ -n "${SLURM_JOB_ID:-}" ] && [ -d "/scratch/$SLURM_JOB_ID" ]; then
    WORK="/scratch/$SLURM_JOB_ID/evaluation-test"      # ARC deletes this job folder later on its own
else
    WORK="$ENSF_ROOT/tmp/evaluation-test-$(date +%Y%m%d-%H%M%S)"
fi
bash "$ENSF_CODE/src/tests/run-evaluation-test.sh" "$WORK"

echo
echo "== 2. Step 7: score the variant's predictions"
echo "(Only the variant is in improve/predictions/, so step 7 lists Mixed, CT and MRI as not finished: expected.)"
export ENSF_STUDY_RESULTS="$ENSF_RESULTS"                              # the study's results: only read
export nnUNet_preprocessed="$ENSF_ROOT/improve/nnUNet_preprocessed"   # the variant's rounds, checked by step 7
export ENSF_PREDICTIONS="$ENSF_ROOT/improve/predictions"
export ENSF_RESULTS="$ENSF_ROOT/improve/results"
python "$ENSF_CODE/src/evaluate/07-evaluate.py" --workers "$CPUS"

echo
echo "== 3. Step 14: the variant against the study's model"
python "$ENSF_CODE/src/evaluate/14-compare-variant.py" --run "$RUN"

echo
echo "VARIANT EVALUATION DONE $(date)"
