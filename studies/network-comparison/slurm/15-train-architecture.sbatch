#!/bin/bash
#SBATCH --job-name=ht-train-architecture
#SBATCH --account=all
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, other architectures (exploratory): train one network for one round of the Mixed model, then
# predict that round's test patients (steps 12 and 13: src/train/12-train-variant.py, 13-predict-variant.py).
# Everything but the network is the study's: the same preprocessed data and rounds, the 250-epoch trainer and its
# W&B logging (or a trainer built on it), the same prediction settings.
#   needs        the network's plans in improve/nnUNet_preprocessed/Dataset801_HTMixed/ and a pilot
#                (studies/network-comparison/slurm/14-pilot-architecture.sbatch) for the time and memory
#   models       improve/nnUNet_results/Dataset801_HTMixed/<trainer>__<plans>__3d_fullres/
#   predictions  improve/predictions/Mixed-<name>/round_<k>/
#   W&B          run Mixed-round<k>-<name>, group "improve" (numbers and settings only)
# The study's folders and the earlier runs' files in improve/ are only read.
# Submit from ~/ensf620/ESCAPE-NA1-HT:
#   sbatch code/studies/network-comparison/slurm/15-train-architecture.sbatch <name> <plans> [trainer] [round]
#     name      the network's short name, letters and digits only: ResEncXL
#     plans     its plans: nnUNetResEncUNetXLPlans
#     trainer   default: the study's trainer in config/study.ini (nnUNetTrainer_250epochs_WandB)
#     round     1 by default
# Options go before the script name and replace the #SBATCH lines above: --partition=gpu-l40 (the fallback
# partition), --mem=<RAM>.
#
# Every ARC GPU partition stops a job after 24 hours, so always submit a resume job with the training. It starts
# only if the training job fails or runs out of time, and continues from the last checkpoint (nnU-Net saves one
# every 50 epochs; nnUNetv2_train --c). If the training job succeeds, Slurm cancels the resume job by itself.
# ResEnc XL, with the same options on both lines:
#   train=$(sbatch --parsable code/studies/network-comparison/slurm/15-train-architecture.sbatch ResEncXL nnUNetResEncUNetXLPlans)
#   sbatch --dependency=afternotok:$train --kill-on-invalid-dep=yes code/studies/network-comparison/slurm/15-train-architecture.sbatch ResEncXL nnUNetResEncUNetXLPlans
# The resume job also starts after a failure that is not the time limit (out of memory, a crash); it then fails
# the same way within minutes. Read the first job's log before submitting again.
# Log: logs/ht-train-architecture-<job ID>.out, ending with "ARCHITECTURE TRAINING DONE".
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u

USAGE="usage: sbatch code/studies/network-comparison/slurm/15-train-architecture.sbatch <name> <plans> [trainer] [round]"
NAME="${1:?$USAGE}"
PLANS="${2:?$USAGE}"
TRAINER="${3:-}"
ROUND="${4:-1}"
MODEL=Mixed
[[ "$NAME" =~ ^[A-Za-z0-9]+$ ]] || { echo "The name must be letters and digits only (got '$NAME')"; exit 1; }
case "$ROUND" in [1-5]) ;; *) echo "The round must be 1 to 5 (got '$ROUND')"; exit 1 ;; esac
TRAINER_ARG=()
[ -n "$TRAINER" ] && TRAINER_ARG=(--trainer "$TRAINER")
DEVICE="${ENSF_DEVICE:-cuda}"       # tests only: ENSF_DEVICE=cpu
RUN="$MODEL-$NAME"
echo "$NAME ($PLANS, trainer ${TRAINER:-as in config/study.ini}), $MODEL, Round $ROUND; job ${SLURM_JOB_ID:-none} on $(hostname)," \
     "partition ${SLURM_JOB_PARTITION:-none}, $(date)"

bash "$ENSF_CODE/src/nnunet/install.sh"
# Networks with their own trainer file are installed by src/nnunet/install-architectures.sh, once that file exists.
if [ -f "$ENSF_CODE/src/nnunet/install-architectures.sh" ]; then bash "$ENSF_CODE/src/nnunet/install-architectures.sh"; fi
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-8}"   # augmentation workers: 8 for training + 4 for validation = 12 CPUs
export ENSF_STUDY_PREPROCESSED="$nnUNet_preprocessed" ENSF_STUDY_MODELS="$nnUNet_results" \
       ENSF_STUDY_PREDICTIONS="$ENSF_PREDICTIONS"                   # the study's folders: only read
export nnUNet_preprocessed="$ENSF_ROOT/improve/nnUNet_preprocessed"
export nnUNet_results="$ENSF_ROOT/improve/nnUNet_results"
export ENSF_PREDICTIONS="$ENSF_ROOT/improve/predictions"
export WANDB_NAME="$MODEL-round$ROUND-$NAME" WANDB_RUN_GROUP="improve"

python "$ENSF_CODE/src/train/12-train-variant.py" --model "$MODEL" --round "$ROUND" --plans "$PLANS" \
    ${TRAINER_ARG[@]+"${TRAINER_ARG[@]}"} --device "$DEVICE"
python "$ENSF_CODE/src/train/13-predict-variant.py" --model "$MODEL" --round "$ROUND" --plans "$PLANS" \
    --results-name "$RUN" ${TRAINER_ARG[@]+"${TRAINER_ARG[@]}"} --device "$DEVICE"

echo
echo "ARCHITECTURE TRAINING DONE: $RUN, Round $ROUND, $(date)"
