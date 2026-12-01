#!/bin/bash
#SBATCH --job-name=ht-repeat
#SBATCH --account=all
#SBATCH --partition=gpu-a100,gpu-h100,gpu-l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC: the retraining check of the proposal. Trains one model for one round a second time, from a
# different random start (nnU-Net fixes no random seed: the starting weights, the patches drawn and the augmentation
# all change), then predicts that round's test patients. Everything else is as in studies/mixed-vs-specialists/slurm/03-train.sbatch: the same
# trainer, data, round and settings.
#   models       repeat/nnUNet_results/                  (the original trainings in nnUNet_results/ are not touched)
#   predictions  predictions/<model>-repeat/round_<k>/   (step 7 scores it as a repeat of <model>)
#   W&B          run <model>-round<k>-repeat, group "repeat"
# Submit from ~/ensf620/ESCAPE-NA1-HT; model and round are optional (Mixed 1 by default). The evaluation can wait
# for it and then fill in the retraining check (section 4 of results/Results Report.md):
#   rep=$(sbatch --parsable code/studies/mixed-vs-specialists/slurm/05-repeat.sbatch Mixed 1)
#   sbatch --dependency=afterok:$rep code/studies/mixed-vs-specialists/slurm/04-evaluate.sbatch
# If it stops (for example at the time limit), submit it again: it continues from its last checkpoint.
# Log: logs/ht-repeat-<job ID>.out, ending with "REPEAT DONE".
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u

MODEL="${1:-Mixed}"
ROUND="${2:-1}"
case "$MODEL" in Mixed|CT|MRI) ;; *) echo "The model must be Mixed, CT or MRI (got '$MODEL')"; exit 1 ;; esac
case "$ROUND" in [1-5]) ;; *) echo "The round must be 1 to 5 (got '$ROUND')"; exit 1 ;; esac
NAME="$MODEL-repeat"
echo "Repeat of $MODEL, Round $ROUND; job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

TRAINER_ARG=()     # tests only: ENSF_TRAINER / ENSF_DEVICE replace the study's trainer and the GPU
[ -n "${ENSF_TRAINER:-}" ] && TRAINER_ARG=(--trainer "$ENSF_TRAINER")
DEVICE="${ENSF_DEVICE:-cuda}"
bash "$ENSF_CODE/src/nnunet/install.sh"
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-8}"   # augmentation workers: 8 for training + 4 for validation = 12 CPUs
export nnUNet_results="$ENSF_ROOT/repeat/nnUNet_results"
export WANDB_NAME="$MODEL-round$ROUND-repeat" WANDB_RUN_GROUP="repeat"

python "$ENSF_CODE/src/train/05-train-round.py" --model "$MODEL" --round "$ROUND" ${TRAINER_ARG[@]+"${TRAINER_ARG[@]}"} --device "$DEVICE"

OUT="$ENSF_PREDICTIONS/$NAME/round_$ROUND"
if [ -f "$OUT/cases.json" ]; then
    echo "Predictions already there: $OUT"
else
    python "$ENSF_CODE/src/train/06-predict-round.py" --model "$MODEL" --round "$ROUND" ${TRAINER_ARG[@]+"${TRAINER_ARG[@]}"} \
        --device "$DEVICE" --results-name "$NAME"
fi

echo
echo "REPEAT DONE: $MODEL, Round $ROUND, $(date)"
