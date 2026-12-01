#!/bin/bash
#SBATCH --job-name=ht-train-spotfirst
#SBATCH --account=all
#SBATCH --partition=gpu-a100,gpu-h100,gpu-l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, improving the model (exploratory): train the Mixed model for one round with spot-first patch
# sampling, then predict that round's test patients (steps 12 and 13). Only the forced patch of each batch changes
# (src/nnunet/nnUNetTrainer_SpotFirst.py); everything else is the study's: default plans (nnUNetPlans, 3d_fullres), the
# 250-epoch trainer and loss, the same preprocessed data and rounds.
#   needs        studies/spot-first-sampling/slurm/10-spotfirst-checks.sbatch done (default plans and spot index in improve/)
#   models       improve/nnUNet_results/Dataset801_HTMixed/nnUNetTrainer_250epochs_WandB_SpotFirst__nnUNetPlans__3d_fullres/
#   predictions  improve/predictions/Mixed-SpotFirst/round_<k>/
#   W&B          run Mixed-round<k>-SpotFirst, group "improve" (numbers and settings only)
# The study's folders and the ResEnc L run's files are only read. About 2.6 h on an L40S.
# Submit from ~/ensf620/ESCAPE-NA1-HT; the round is optional (1 by default):
#   sbatch code/studies/spot-first-sampling/slurm/11-train-spotfirst.sbatch 1
# If it stops (for example at the time limit), submit it again: it continues from its last checkpoint (saved every
# 50 epochs), and predictions already made are kept. Log: logs/ht-train-spotfirst-<job ID>.out, ending with
# "SPOT-FIRST TRAINING DONE".
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u

MODEL=Mixed
ROUND="${1:-1}"
case "$ROUND" in [1-5]) ;; *) echo "The round must be 1 to 5 (got '$ROUND')"; exit 1 ;; esac
PLANS=nnUNetPlans
TRAINER=nnUNetTrainer_250epochs_WandB_SpotFirst
NAME="$MODEL-SpotFirst"
echo "Spot-first, $MODEL, Round $ROUND; job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

bash "$ENSF_CODE/src/nnunet/install-spotfirst.sh"
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-8}"   # augmentation workers: 8 for training + 4 for validation = 12 CPUs
export ENSF_STUDY_PREPROCESSED="$nnUNet_preprocessed" ENSF_STUDY_MODELS="$nnUNet_results" \
       ENSF_STUDY_PREDICTIONS="$ENSF_PREDICTIONS"                   # the study's folders: only read
export nnUNet_preprocessed="$ENSF_ROOT/improve/nnUNet_preprocessed"
export nnUNet_results="$ENSF_ROOT/improve/nnUNet_results"
export ENSF_PREDICTIONS="$ENSF_ROOT/improve/predictions"
export ENSF_SPOT_INDEX="$ENSF_ROOT/improve/spot_index/Dataset801_HTMixed/nnUNetPlans_3d_fullres"
export WANDB_NAME="$MODEL-round$ROUND-SpotFirst" WANDB_RUN_GROUP="improve"
for f in "$nnUNet_preprocessed/Dataset801_HTMixed/$PLANS.json" "$ENSF_SPOT_INDEX/spot_index.json"; do
    [ -f "$f" ] || { echo "Not found: $f. Run studies/spot-first-sampling/slurm/10-spotfirst-checks.sbatch first."; exit 1; }
done

python "$ENSF_CODE/src/train/12-train-variant.py" --model "$MODEL" --round "$ROUND" --plans "$PLANS" \
    --trainer "$TRAINER" --device cuda
python "$ENSF_CODE/src/train/13-predict-variant.py" --model "$MODEL" --round "$ROUND" --plans "$PLANS" \
    --trainer "$TRAINER" --results-name "$NAME" --device cuda

echo
echo "SPOT-FIRST TRAINING DONE: $NAME, Round $ROUND, $(date)"
