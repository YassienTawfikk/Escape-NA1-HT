#!/bin/bash
#SBATCH --job-name=ht-train
#SBATCH --account=all
#SBATCH --partition=gpu-a100,gpu-h100,gpu-l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=1-5%4
#SBATCH --output=logs/%x-%A_%a.out
# ESCAPE-NA1 HT on ARC, step 5: the trainings, as one job array. Each task trains one model for one round with
# src/train/05-train-round.py, then predicts that round's test cases with src/train/06-predict-round.py.
#   tasks 1-5    Mixed  Rounds 1-5   (the default --array above: the modality-agnostic model first)
#   tasks 6-10   CT     Rounds 1-5
#   tasks 11-15  MRI    Rounds 1-5
# At most 4 tasks run at once (%4): ARC allows 4 GPUs per user. Each task needs about 2.6 h (pilot on an L40S).
# Submit from ~/ensf620/ESCAPE-NA1-HT:
#   sbatch code/studies/mixed-vs-specialists/slurm/03-train.sbatch                     Mixed, Rounds 1-5
#   unpack=$(sbatch --parsable code/preprocessing/slurm/unpack.sbatch)  CT and MRI: unpack their data once first, then
#   sbatch --dependency=afterok:$unpack --array=6-15 code/studies/mixed-vs-specialists/slurm/03-train.sbatch
#   sbatch --array=3 code/studies/mixed-vs-specialists/slurm/03-train.sbatch           one task again (continues from its last checkpoint)
# A finished training is not repeated, and existing predictions are kept.
# Logs: logs/ht-train-<array job ID>_<task>.out. W&B: one run per task, named like Mixed-round1.
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u

RUNS=(
    "Mixed 1" "Mixed 2" "Mixed 3" "Mixed 4" "Mixed 5"
    "CT 1" "CT 2" "CT 3" "CT 4" "CT 5"
    "MRI 1" "MRI 2" "MRI 3" "MRI 4" "MRI 5"
)
TASK="${SLURM_ARRAY_TASK_ID:-}"
if [ -z "$TASK" ] || [ "$TASK" -lt 1 ] || [ "$TASK" -gt "${#RUNS[@]}" ]; then
    echo "Submit as a job array with task numbers 1-${#RUNS[@]} (got '${TASK}')"; exit 1
fi
read -r MODEL ROUND <<< "${RUNS[$((TASK - 1))]}"
echo "Task $TASK = $MODEL, Round $ROUND; job ${SLURM_ARRAY_JOB_ID:-none}_${TASK} on $(hostname), $(date)"

TRAINER_ARG=()     # tests only: ENSF_TRAINER / ENSF_DEVICE replace the study's trainer and the GPU
[ -n "${ENSF_TRAINER:-}" ] && TRAINER_ARG=(--trainer "$ENSF_TRAINER")
DEVICE="${ENSF_DEVICE:-cuda}"
bash "$ENSF_CODE/src/nnunet/install.sh"
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-8}"   # augmentation workers: 8 for training + 4 for validation = 12 CPUs

python "$ENSF_CODE/src/train/05-train-round.py" --model "$MODEL" --round "$ROUND" ${TRAINER_ARG[@]+"${TRAINER_ARG[@]}"} --device "$DEVICE"

OUT="$ENSF_PREDICTIONS/$MODEL/round_$ROUND"
if [ -f "$OUT/cases.json" ]; then
    echo "Predictions already there: $OUT"
else
    python "$ENSF_CODE/src/train/06-predict-round.py" --model "$MODEL" --round "$ROUND" ${TRAINER_ARG[@]+"${TRAINER_ARG[@]}"} --device "$DEVICE"
fi

echo
echo "TASK DONE: $MODEL, Round $ROUND, $(date)"
