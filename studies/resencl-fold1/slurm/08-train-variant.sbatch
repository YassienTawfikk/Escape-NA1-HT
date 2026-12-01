#!/bin/bash
#SBATCH --job-name=ht-train-variant
#SBATCH --account=all
#SBATCH --partition=gpu-a100,gpu-h100,gpu-l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, improving the model, steps 12 and 13: train a model variant (planned by
# studies/resencl-fold1/slurm/07-plan-variant.sbatch) for one round, then predict that round's test patients. Everything else is as in
# studies/mixed-vs-specialists/slurm/03-train.sbatch: the same trainer (250 epochs), data, rounds and settings.
#   models       improve/nnUNet_results/                              (the study's nnUNet_results/ is not touched)
#   predictions  improve/predictions/<model>-<variant>/round_<k>/     e.g. improve/predictions/Mixed-ResEncL/round_1/
#   W&B          run <model>-round<k>-<variant>, group "improve"      e.g. Mixed-round1-ResEncL
# ResEnc L takes about 4 times the study's training time: about 5 h on an H100, 7 h on an A100, 10 h on an L40S.
# Submit from ~/ensf620/ESCAPE-NA1-HT; model, round and plans are optional (Mixed, 1, nnUNetResEncUNetLPlans):
#   sbatch code/studies/resencl-fold1/slurm/08-train-variant.sbatch Mixed 1
# If it stops (for example at the time limit), submit it again: it continues from its last checkpoint (saved every
# 50 epochs), and predictions already made are kept. Log: logs/ht-train-variant-<job ID>.out, ending with
# "VARIANT TRAINING DONE".
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u

MODEL="${1:-Mixed}"
ROUND="${2:-1}"
PLANS="${3:-nnUNetResEncUNetLPlans}"
case "$MODEL" in Mixed|CT|MRI) ;; *) echo "The model must be Mixed, CT or MRI (got '$MODEL')"; exit 1 ;; esac
case "$ROUND" in [1-5]) ;; *) echo "The round must be 1 to 5 (got '$ROUND')"; exit 1 ;; esac
VARIANT="${PLANS#nnUNet}"; VARIANT="${VARIANT%Plans}"; VARIANT="${VARIANT//UNet/}"   # nnUNetResEncUNetLPlans -> ResEncL
[ -n "$VARIANT" ] || VARIANT="$PLANS"
NAME="$MODEL-$VARIANT"
echo "Variant $PLANS of $MODEL, Round $ROUND; job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

TRAINER_ARG=()     # tests only: ENSF_TRAINER / ENSF_DEVICE replace the study's trainer and the GPU
[ -n "${ENSF_TRAINER:-}" ] && TRAINER_ARG=(--trainer "$ENSF_TRAINER")
DEVICE="${ENSF_DEVICE:-cuda}"
bash "$ENSF_CODE/src/nnunet/install.sh"
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-8}"   # augmentation workers: 8 for training + 4 for validation = 12 CPUs
export ENSF_STUDY_PREPROCESSED="$nnUNet_preprocessed" ENSF_STUDY_MODELS="$nnUNet_results" \
       ENSF_STUDY_PREDICTIONS="$ENSF_PREDICTIONS"                   # the study's folders: only read
export nnUNet_preprocessed="$ENSF_ROOT/improve/nnUNet_preprocessed"
export nnUNet_results="$ENSF_ROOT/improve/nnUNet_results"
export ENSF_PREDICTIONS="$ENSF_ROOT/improve/predictions"
export WANDB_NAME="$MODEL-round$ROUND-$VARIANT" WANDB_RUN_GROUP="improve"

python "$ENSF_CODE/src/train/12-train-variant.py" --model "$MODEL" --round "$ROUND" --plans "$PLANS" \
    ${TRAINER_ARG[@]+"${TRAINER_ARG[@]}"} --device "$DEVICE"
python "$ENSF_CODE/src/train/13-predict-variant.py" --model "$MODEL" --round "$ROUND" --plans "$PLANS" \
    --results-name "$NAME" ${TRAINER_ARG[@]+"${TRAINER_ARG[@]}"} --device "$DEVICE"

echo
echo "VARIANT TRAINING DONE: $NAME, Round $ROUND, $(date)"
