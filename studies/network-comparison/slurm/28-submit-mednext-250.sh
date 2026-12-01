#!/bin/bash
# ESCAPE-NA1 HT on ARC, other architectures (exploratory): MedNeXt-L k3 (bfloat16) for 250 epochs, Mixed model,
# Round 1, as the other networks' 250-epoch runs; then its evaluation. Run it on the login node with bash, not with
# sbatch, from ~/ensf620/ESCAPE-NA1-HT:
#   bash code/studies/network-comparison/slurm/28-submit-mednext-250.sh --dry-run     shows the sbatch commands; submits nothing
#   bash code/studies/network-comparison/slurm/28-submit-mednext-250.sh               submits both jobs
#
# It submits:
#   1. the training job (studies/network-comparison/slurm/15-train-architecture.sbatch MedNeXtBF16 nnUNetPlans
#      nnUNetTrainer_250epochs_WandB_MedNeXtLk3BF16 1) on gpu-h100 (any node), 64G RAM, 24 h: trains, then predicts
#      Round 1's test patients into improve/predictions/Mixed-MedNeXtBF16/round_1/. W&B run Mixed-round1-MedNeXtBF16.
#      Estimate: about 11 h (157 s per epoch on an H100 PCIe in the pilot; 250 epochs = 10.9 h) plus prediction.
#   2. the evaluation job (studies/network-comparison/slurm/27-evaluate-mednext-250.sbatch, CPU), with --dependency=afterok on the training,
#      so it starts only if the training and the prediction succeeded; Slurm cancels it otherwise.
# bfloat16 trainer: the fp16 MedNeXt run overflowed (Other Architectures.md); the 1,000-epoch MedNeXt in Study 1
# used this same bfloat16 code. A guard stops the training if losses are not finite in more than 10% of an
# epoch's steps (nonfinite_loss_stop.txt in the fold folder).
# If the training stops early (crash, time limit), the evaluation is cancelled; submitting this script again
# continues the training from its last checkpoint (every 50 epochs) and queues a new evaluation.
# Job IDs are written to logs/submit-mednext-250-<date and time>.txt.
set -euo pipefail
ENSF_ROOT="${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}"
CODE="$ENSF_ROOT/code"
cd "$ENSF_ROOT"
NAME=MedNeXtBF16
PLANS=nnUNetPlans
TRAINER=nnUNetTrainer_250epochs_WandB_MedNeXtLk3BF16
DRY=0
case "${1:-}" in
    --dry-run) DRY=1 ;;
    "") ;;
    *) echo "Unknown option: $1 (only --dry-run)"; exit 1 ;;
esac

for f in "$CODE/studies/network-comparison/slurm/15-train-architecture.sbatch" "$CODE/studies/network-comparison/slurm/27-evaluate-mednext-250.sbatch" \
         "$CODE/studies/network-comparison/scripts/37-compare-mednext-250.py"; do
    [ -f "$f" ] || { echo "Not found: $f. Copy the code to ARC first (rsync)."; exit 1; }
done
grep -q "class $TRAINER" "$CODE/src/nnunet/nnUNetTrainer_MedNeXt.py" || { echo "Trainer $TRAINER not found; stopping"; exit 1; }
[ -f "improve/nnUNet_preprocessed/Dataset801_HTMixed/$PLANS.json" ] \
    || { echo "Plans not found (improve/nnUNet_preprocessed/Dataset801_HTMixed/$PLANS.json); stopping"; exit 1; }
if squeue --me -h -o %j 2>/dev/null | grep -qx "ht-$NAME"; then
    echo "A job named ht-$NAME is already queued or running (squeue --me); nothing submitted"; exit 0
fi
if [ -f "improve/predictions/Mixed-$NAME/round_1/cases.json" ]; then
    echo "Already trained and predicted (improve/predictions/Mixed-$NAME/round_1/). For the evaluation only:"
    echo "  sbatch code/studies/network-comparison/slurm/27-evaluate-mednext-250.sbatch"
    exit 0
fi

mkdir -p logs
TRAIN_ARGS=(--job-name="ht-$NAME" --partition=gpu-h100 --mem=64G
            "$CODE/studies/network-comparison/slurm/15-train-architecture.sbatch" "$NAME" "$PLANS" "$TRAINER" 1)
if [ "$DRY" = 1 ]; then
    echo "Dry run: these are the commands; nothing is submitted."
    echo "  sbatch ${TRAIN_ARGS[*]}"
    echo "  sbatch --dependency=afterok:<training job ID> --kill-on-invalid-dep=yes $CODE/studies/network-comparison/slurm/27-evaluate-mednext-250.sbatch"
    exit 0
fi
TRAIN="$(sbatch --parsable "${TRAIN_ARGS[@]}")"
EVAL="$(sbatch --parsable --dependency="afterok:$TRAIN" --kill-on-invalid-dep=yes "$CODE/studies/network-comparison/slurm/27-evaluate-mednext-250.sbatch")"
RECORD="logs/submit-mednext-250-$(date +%Y%m%d-%H%M%S).txt"
echo "training job $TRAIN (ht-$NAME, gpu-h100); evaluation job $EVAL (afterok:$TRAIN)" | tee "$RECORD"
echo
echo "Watch them with:   squeue --me -o \"%.10i %.24j %.9P %.2t %.10M %R\""
echo "Training log:      logs/ht-$NAME-$TRAIN.out   (ends with ARCHITECTURE TRAINING DONE)"
echo "Evaluation log:    logs/ht-evaluate-mednext-250-$EVAL.out   (ends with MEDNEXT 250 EVALUATION DONE)"
