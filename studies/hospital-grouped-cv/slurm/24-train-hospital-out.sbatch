#!/bin/bash
#SBATCH --job-name=ht-hospout
#SBATCH --account=all
#SBATCH --partition=gpu-a100,gpu-h100,gpu-l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, hospital-out rounds (internal-external cross-validation, exploratory): trains one network for
# one hospital-out round of the Mixed model, then predicts that round's test patients, with steps 12 and 13 unchanged
# (src/train/12-train-variant.py, 13-predict-variant.py). Only the folders differ from the study's runs:
#   inputs       hospout/inputs/splits/Dataset801_HTMixed/   the hospital-out rounds (step 23)
#   preprocessed hospout/nnUNet_preprocessed/                links to the study's data and plans (step 24)
#   models       hospout/nnUNet_results/Dataset801_HTMixed/nnUNetTrainer_250epochs_WandB__<plans>__3d_fullres/
#   predictions  hospout/predictions/Mixed-<name>/round_<k>/
#   W&B          run Mixed-round<k>-hospout-<name>, group "hospout" (numbers and settings only)
# The study's folders and improve/ are only read. Everything else is the study's: the 250-epoch trainer, its W&B
# logging, nnU-Net's 3d_fullres settings, the prediction settings.
# Usage (normally through studies/hospital-grouped-cv/slurm/25-submit-hospital-out.sh, which also submits the resume job), from ~/ensf620/ESCAPE-NA1-HT:
#   sbatch code/studies/hospital-grouped-cv/slurm/24-train-hospital-out.sbatch <name> <round>
#     name    Default (nnUNetPlans) or ResEncL (nnUNetResEncUNetLPlans)
#     round   1 to 5
# Refuses to start unless the setup job finished (hospout/setup.ok) for the folds now in hospout/tables/.
# A resume job (same command, --dependency=afternotok:<training job>) continues from the last checkpoint.
# Log: logs/<job name>-<job ID>.out, ending with "HOSPITAL-OUT TRAINING DONE".
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u

USAGE="usage: sbatch code/studies/hospital-grouped-cv/slurm/24-train-hospital-out.sbatch <Default|ResEncL> <round 1-5>"
NAME="${1:?$USAGE}"
ROUND="${2:?$USAGE}"
case "$NAME" in
    Default) PLANS=nnUNetPlans ;;
    ResEncL) PLANS=nnUNetResEncUNetLPlans ;;
    *) echo "$USAGE (got '$NAME')"; exit 1 ;;
esac
case "$ROUND" in [1-5]) ;; *) echo "$USAGE (got round '$ROUND')"; exit 1 ;; esac
TRAINER=nnUNetTrainer_250epochs_WandB
DEVICE="${ENSF_DEVICE:-cuda}"       # tests only: ENSF_DEVICE=cpu
HO="$ENSF_ROOT/hospout"
echo "Hospital-out $NAME ($PLANS, $TRAINER), Mixed, Round $ROUND; job ${SLURM_JOB_ID:-none} on $(hostname)," \
     "partition ${SLURM_JOB_PARTITION:-none}, $(date)"

# the setup must have run for exactly the folds now in hospout/tables/
[ -f "$HO/setup.ok" ] || { echo "STOPPED: hospout/setup.ok not found; run studies/hospital-grouped-cv/slurm/23-setup-hospital-out.sbatch first"; exit 1; }
SHA="$(cut -d' ' -f1 "$HO/tables/Hospital-Out Folds.sha256")"
[ "$(cut -d' ' -f1 "$HO/setup.ok")" = "$SHA" ] \
    || { echo "STOPPED: the folds in hospout/tables/ changed since the setup; run the setup job again"; exit 1; }
echo "Folds: Hospital-Out Folds.csv SHA-256 $SHA (setup done for these folds)"

bash "$ENSF_CODE/src/nnunet/install.sh"
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-8}"   # augmentation workers: 8 for training + 4 for validation = 12 CPUs
export ENSF_STUDY_PREPROCESSED="$nnUNet_preprocessed" ENSF_STUDY_MODELS="$nnUNet_results" \
       ENSF_STUDY_PREDICTIONS="$ENSF_PREDICTIONS"                   # the study's folders: only read
# nnUNet_raw stays the study's (set in config/arc.env from the study's inputs folder)
export ENSF_INPUTS="$HO/inputs"
export nnUNet_preprocessed="$HO/nnUNet_preprocessed"
export nnUNet_results="$HO/nnUNet_results"
export ENSF_PREDICTIONS="$HO/predictions"
export WANDB_NAME="Mixed-round$ROUND-hospout-$NAME" WANDB_RUN_GROUP="hospout"

python "$ENSF_CODE/src/train/12-train-variant.py" --model Mixed --round "$ROUND" --plans "$PLANS" --trainer "$TRAINER" \
    --device "$DEVICE"
python "$ENSF_CODE/src/train/13-predict-variant.py" --model Mixed --round "$ROUND" --plans "$PLANS" \
    --results-name "Mixed-$NAME" --trainer "$TRAINER" --device "$DEVICE"

echo
echo "HOSPITAL-OUT TRAINING DONE: Mixed-$NAME, Round $ROUND, $(date)"
