#!/bin/bash
#SBATCH --job-name=ht-unpack
#SBATCH --account=all
#SBATCH --partition=cpu2019
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC: one-time unpack of a dataset's preprocessed files, before its first trainings.
# nnU-Net trains from uncompressed copies (.npy) of its compressed preprocessed files (.npz). A training normally
# makes them when it starts, but several trainings starting at the same moment would all write the same files and
# could damage them. So this job makes them first, and the trainings wait for it. (The GPU pilot already unpacked
# the Mixed data.) Already unpacked files are only checked, not rewritten.
# Submit from ~/ensf620/ESCAPE-NA1-HT, with the trainings waiting for it:
#   unpack=$(sbatch --parsable code/preprocessing/slurm/unpack.sbatch)
#   sbatch --dependency=afterok:$unpack --array=6-15%4 code/studies/mixed-vs-specialists/slurm/03-train.sbatch
# Models to unpack: CT and MRI by default; others can be named, e.g. "sbatch code/preprocessing/slurm/unpack.sbatch Mixed".
# Success: logs/ht-unpack-<job ID>.out ends with "UNPACK DONE".
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u

MODELS=("$@")
[ "${#MODELS[@]}" -gt 0 ] || MODELS=(CT MRI)
python "$ENSF_CODE/preprocessing/scripts/unpack-datasets.py" --workers "${SLURM_CPUS_PER_TASK:-8}" "${MODELS[@]}"

echo
echo "UNPACK DONE $(date)"
