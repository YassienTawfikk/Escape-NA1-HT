#!/bin/bash
#SBATCH --job-name=ht-preprocess
#SBATCH --account=all
#SBATCH --partition=single
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, once: step 4, nnU-Net planning and preprocessing of the real data (Mixed, CT, MRI).
# Submit from ~/ensf620/ESCAPE-NA1-HT after the setup job:   sbatch code/slurm/01-preprocess.sbatch
# Success: logs/ht-preprocess-<job ID>.out shows "PREPROCESSING DONE"; the summary is in
# nnUNet_preprocessed/Preprocessing Report.md. Afterwards "seff <job ID>" shows the time and memory really used.
# 8 CPUs and 60G stay inside the per-user limit of the single partition (8 CPUs, 64 GB).
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u

python "$ENSF_CODE/scripts/04-preprocess-nnunet.py" --workers "${SLURM_CPUS_PER_TASK:-8}"
echo "Finished $(date)"
