#!/bin/bash
#SBATCH --job-name=ht-hospout-setup
#SBATCH --account=all
#SBATCH --partition=cpu2019
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, hospital-out rounds (internal-external cross-validation, exploratory): the setup, on CPU.
#   1. Known-answer test of the setup on synthetic data (studies/hospital-grouped-cv/tests/hospital-out-setup-tests.py; no patient data).
#   2. The setup (studies/hospital-grouped-cv/scripts/24-setup-hospital-out.py): checks the locked folds and split lists copied from the PC, checks
#      that improve's ResEnc L data and plans equal the study's (option B), then links hospout/nnUNet_preprocessed to
#      the study's data. If anything differs it stops, says how many and which kind, and links nothing.
# Needs, copied from the PC first: hospout/inputs/splits/Dataset801_HTMixed/ and hospout/tables/ (see the commands
# in studies/hospital-grouped-cv/slurm/25-submit-hospital-out.sh).
# Submit from ~/ensf620/ESCAPE-NA1-HT:   sbatch code/studies/hospital-grouped-cv/slurm/23-setup-hospital-out.sbatch
# Log: logs/ht-hospout-setup-<job ID>.out, ending with "HOSPITAL-OUT SETUP DONE". Report: hospout/Setup Report.md.
# Safe to run again: links already in place are only checked.
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u

python "$ENSF_CODE/studies/hospital-grouped-cv/tests/hospital-out-setup-tests.py"
echo
python "$ENSF_CODE/studies/hospital-grouped-cv/scripts/24-setup-hospital-out.py" --root "$ENSF_ROOT" --workers "${SLURM_CPUS_PER_TASK:-8}"
echo
echo "HOSPITAL-OUT SETUP DONE, $(date)"
