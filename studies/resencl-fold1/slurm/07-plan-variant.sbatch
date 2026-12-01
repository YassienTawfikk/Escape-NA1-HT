#!/bin/bash
#SBATCH --job-name=ht-plan-variant
#SBATCH --account=all
#SBATCH --partition=cpu2019
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, improving the model, step 11: plan and preprocess a model variant (CPU, about 1 h).
# By default the variant is nnU-Net's Residual Encoder U-Net, size L (planner nnUNetPlannerResEncL, plans
# nnUNetResEncUNetLPlans), for the Mixed model. It goes to its own folder, improve/nnUNet_preprocessed/; the study's
# nnUNet_preprocessed/ is only read (its dataset fingerprint is copied, so nnU-Net does not measure the data again).
# Submit from ~/ensf620/ESCAPE-NA1-HT; model and planner are optional (Mixed and nnUNetPlannerResEncL by default).
# The training can wait for it, and the evaluation for the training:
#   plan=$(sbatch --parsable code/studies/resencl-fold1/slurm/07-plan-variant.sbatch)
#   train=$(sbatch --parsable --dependency=afterok:$plan code/studies/resencl-fold1/slurm/08-train-variant.sbatch Mixed 1)
#   sbatch --dependency=afterok:$train code/studies/resencl-fold1/slurm/09-evaluate-variant.sbatch
# Success: logs/ht-plan-variant-<job ID>.out ends with "VARIANT PLANNING DONE"; what nnU-Net chose is in
# improve/nnUNet_preprocessed/Variant Plans Report.md.
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u

MODEL="${1:-Mixed}"
PLANNER="${2:-nnUNetPlannerResEncL}"
case "$MODEL" in Mixed|CT|MRI) ;; *) echo "The model must be Mixed, CT or MRI (got '$MODEL')"; exit 1 ;; esac
export ENSF_STUDY_PREPROCESSED="$nnUNet_preprocessed"               # the study's folder: only read
export nnUNet_preprocessed="$ENSF_ROOT/improve/nnUNet_preprocessed"
export nnUNet_results="$ENSF_ROOT/improve/nnUNet_results"           # the variant's models (none yet)
mkdir -p "$nnUNet_preprocessed"

python "$ENSF_CODE/studies/resencl-fold1/scripts/11-plan-variant.py" --model "$MODEL" --planner "$PLANNER" --workers "${SLURM_CPUS_PER_TASK:-8}"

echo
echo "VARIANT PLANNING DONE $(date)"
