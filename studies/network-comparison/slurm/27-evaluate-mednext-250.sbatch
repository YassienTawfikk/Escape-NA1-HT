#!/bin/bash
#SBATCH --job-name=ht-evaluate-mednext-250
#SBATCH --account=all
#SBATCH --partition=cpu2019
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, other architectures (exploratory): evaluation of MedNeXt-L k3 (bfloat16) trained for 250
# epochs (Mixed model, Round 1; run Mixed-MedNeXtBF16). CPU only. Submitted by studies/network-comparison/slurm/28-submit-mednext-250.sh after
# the training job, with --dependency=afterok, so it starts only if the training and prediction finished.
#   1. Step 7 (src/evaluate/07-evaluate.py, unchanged) scores every run in improve/predictions/ into
#      improve/results-mednext-250/ (Per-Patient Metrics.csv holds Case IDs: it stays on ARC, never in git).
#   2. Step 37 (studies/network-comparison/scripts/37-compare-mednext-250.py): reproduction check (stops the job if it fails), then MedNeXt at
#      250 epochs against nnU-Net and the other networks at 250, MedNeXt 1,000 minus 250, Friedman + Wilcoxon.
# The study's results and predictions and the other improve/results* folders are only read.
# Submit from ~/ensf620/ESCAPE-NA1-HT (normally done by 28-submit-mednext-250.sh):
#   sbatch code/studies/network-comparison/slurm/27-evaluate-mednext-250.sbatch
# Log: logs/ht-evaluate-mednext-250-<job ID>.out, ending with "MEDNEXT 250 EVALUATION DONE".
# Report: improve/results-mednext-250/MedNeXt 250 Report.md (summary numbers only).
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u
CPUS="${SLURM_CPUS_PER_TASK:-8}"
export MPLBACKEND=Agg WANDB_MODE=disabled

[ -f "$ENSF_ROOT/improve/predictions/Mixed-MedNeXtBF16/round_1/cases.json" ] \
    || { echo "MedNeXt predictions not found (improve/predictions/Mixed-MedNeXtBF16/round_1/); stopping"; exit 1; }

# The study's folders (only read), then this evaluation's own folders.
export ENSF_STUDY_RESULTS="$ENSF_RESULTS" ENSF_STUDY_PREDICTIONS="$ENSF_PREDICTIONS"
export nnUNet_preprocessed="$ENSF_ROOT/improve/nnUNet_preprocessed"   # the variant runs' rounds, checked by step 7
export ENSF_PREDICTIONS="$ENSF_ROOT/improve/predictions"
export ENSF_RESULTS="$ENSF_ROOT/improve/results-mednext-250"
mkdir -p "$ENSF_RESULTS"

echo "== 1. Step 7: score every run in improve/predictions/ (writes $ENSF_RESULTS)"
echo "(Only variants are in improve/predictions/, so step 7 lists Mixed, CT and MRI as not finished: expected.)"
python "$ENSF_CODE/src/evaluate/07-evaluate.py" --workers "$CPUS"

echo
echo "== 2. Step 37: MedNeXt-L k3 at 250 epochs"
python "$ENSF_CODE/studies/network-comparison/scripts/37-compare-mednext-250.py"

echo
echo "MEDNEXT 250 EVALUATION DONE $(date)"
