#!/bin/bash
#SBATCH --job-name=ht-pilot
#SBATCH --account=all
#SBATCH --partition=gpu-a100,gpu-h100,gpu-l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC: the GPU pilot, before the 16 real trainings. It trains the Mixed model on Round 1 for 5
# epochs (instead of 250), then predicts Round 1's test cases with it, to check everything works on a GPU and to
# measure the time per epoch, GPU memory, CPUs and RAM. Its files go to pilot/ and are not one of the 16 runs.
# Submit from ~/ensf620/ESCAPE-NA1-HT:   sbatch code/studies/mixed-vs-specialists/slurm/02-pilot.sbatch
# Afterwards: the end of logs/ht-pilot-<job ID>.out (estimated time for 250 epochs), "seff <job ID>", and the
# run "pilot-Mixed-round1" in W&B. The three GPU partitions are listed so Slurm uses whichever starts first.
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u
nvidia-smi || true
bash "$ENSF_CODE/src/nnunet/install.sh"

export nnUNet_results="$ENSF_ROOT/pilot/nnUNet_results"     # kept apart from the 16 real runs
export ENSF_PREDICTIONS="$ENSF_ROOT/pilot/predictions"
export nnUNet_n_proc_DA=8                                   # augmentation workers: 8 for training + 4 for validation = 12 CPUs
export WANDB_NAME="pilot-Mixed-round1" WANDB_RUN_GROUP="pilot"

python "$ENSF_CODE/src/train/05-train-round.py" --model Mixed --round 1 --trainer nnUNetTrainer_5epochs_WandB
python "$ENSF_CODE/src/train/06-predict-round.py" --model Mixed --round 1 --trainer nnUNetTrainer_5epochs_WandB

echo
echo "PILOT DONE $(date)"
