#!/bin/bash
#SBATCH --job-name=ht-longer
#SBATCH --account=all
#SBATCH --partition=gpu-a100,gpu-h100,gpu-l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC: an exploratory longer training, outside the study's comparison (which keeps 250 epochs for
# all three models). Trains one model for one round from scratch for 1000 epochs, nnU-Net's default length
# (trainer nnUNetTrainer_1000epochs_WandB: nnU-Net's own default trainer plus W&B charts), then predicts that
# round's test patients. Everything else is as in studies/mixed-vs-specialists/slurm/03-train.sbatch.
#   models       longer/nnUNet_results/                    (the study's trainings are not touched)
#   predictions  predictions/<model>-1000epochs/round_<k>/   (step 8 reports it in its own, exploratory section)
#   W&B          run <model>-round<k>-1000epochs, group "longer"
# About 4.5 h on an H100, 6.5 h on an A100, 9.5 h on an L40S. Submit from ~/ensf620/ESCAPE-NA1-HT; model and round
# are optional (Mixed 1 by default). The evaluation can wait for it:
#   long=$(sbatch --parsable code/studies/mixed-vs-specialists/slurm/06-longer.sbatch Mixed 1)
#   sbatch --dependency=afterok:$long code/studies/mixed-vs-specialists/slurm/04-evaluate.sbatch
# If it stops (for example at the time limit), submit it again: it continues from its last checkpoint (saved every
# 50 epochs). Log: logs/ht-longer-<job ID>.out, ending with "LONGER TRAINING DONE".
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u

MODEL="${1:-Mixed}"
ROUND="${2:-1}"
case "$MODEL" in Mixed|CT|MRI) ;; *) echo "The model must be Mixed, CT or MRI (got '$MODEL')"; exit 1 ;; esac
case "$ROUND" in [1-5]) ;; *) echo "The round must be 1 to 5 (got '$ROUND')"; exit 1 ;; esac
NAME="$MODEL-1000epochs"
TRAINER="${ENSF_TRAINER:-nnUNetTrainer_1000epochs_WandB}"     # ENSF_TRAINER: tests only
DEVICE="${ENSF_DEVICE:-cuda}"                                  # ENSF_DEVICE: tests only
echo "1000-epoch training of $MODEL, Round $ROUND; job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

bash "$ENSF_CODE/src/nnunet/install.sh"
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-8}"   # augmentation workers: 8 for training + 4 for validation = 12 CPUs
export nnUNet_results="$ENSF_ROOT/longer/nnUNet_results"
export WANDB_NAME="$MODEL-round$ROUND-1000epochs" WANDB_RUN_GROUP="longer"

python "$ENSF_CODE/src/train/05-train-round.py" --model "$MODEL" --round "$ROUND" --trainer "$TRAINER" --device "$DEVICE"

OUT="$ENSF_PREDICTIONS/$NAME/round_$ROUND"
if [ -f "$OUT/cases.json" ]; then
    echo "Predictions already there: $OUT"
else
    python "$ENSF_CODE/src/train/06-predict-round.py" --model "$MODEL" --round "$ROUND" --trainer "$TRAINER" \
        --device "$DEVICE" --results-name "$NAME"
fi

echo
echo "LONGER TRAINING DONE: $MODEL, Round $ROUND, $(date)"
