#!/bin/bash
# ESCAPE-NA1 HT on ARC, hospital-out rounds (internal-external cross-validation, exploratory): submits the 10
# trainings (default nnU-Net and ResEnc L, Rounds 1-5 of step 23's folds), each followed by the prediction of its
# round's test patients. Run it on the login node with bash, not with sbatch, from ~/ensf620/ESCAPE-NA1-HT, AFTER the
# setup job (studies/hospital-grouped-cv/slurm/23-setup-hospital-out.sbatch) has ended with "HOSPITAL-OUT SETUP DONE":
#   bash code/studies/hospital-grouped-cv/slurm/25-submit-hospital-out.sh --dry-run            checks, shows the sbatch commands, submits nothing
#   bash code/studies/hospital-grouped-cv/slurm/25-submit-hospital-out.sh                      submits all 10
#   bash code/studies/hospital-grouped-cv/slurm/25-submit-hospital-out.sh Default ResEncL:3    submits only these (a name = its 5 rounds)
#
# What it submits, per run and round: one training job (studies/hospital-grouped-cv/slurm/24-train-hospital-out.sbatch) and one resume job that
# starts only if the training job fails or reaches the 24-hour limit (it continues from the last checkpoint; Slurm
# cancels it otherwise). Partitions gpu-a100, gpu-h100 or gpu-l40, whichever starts first:
#   Default  about 1.2-2.4 h per training, 64 GB RAM
#   ResEncL  about 3.5-8.8 h per training, 96 GB RAM (as its cross-validation rounds)
# Both fit 24 h on any of these GPUs. At most 4 GPUs run at once per user; the rest wait in the queue.
# It skips a round that is finished (its cases.json exists) or already queued, and refuses to submit (not in a dry
# run) unless hospout/setup.ok matches the folds in hospout/tables/.
# Files: models hospout/nnUNet_results/, predictions hospout/predictions/Mixed-<name>/round_<k>/, logs
# logs/ht-ho-<name>-r<k>-<job ID>.out, W&B runs Mixed-round<k>-hospout-<name> (group "hospout").
# Job IDs: logs/submit-hospital-out-<date and time>.txt. To stop a round, cancel its training job AND its resume job.
#
# Before this, from WSL on the office PC (after locking the folds with studies/hospital-grouped-cv/scripts/23-make-hospital-out-folds.py --write):
#   ssh yassien.tawfik@arc.ucalgary.ca 'mkdir -p ~/ensf620/ESCAPE-NA1-HT/hospout/inputs/splits ~/ensf620/ESCAPE-NA1-HT/hospout/tables'
#   rsync -rth --chmod=D700,F600 "/mnt/e/ESCAPE-NA1/ESCAPE-NA1 HT PROJECT/03 - Splits/Hospital-Out nnU-Net Splits/" \
#       yassien.tawfik@arc.ucalgary.ca:ensf620/ESCAPE-NA1-HT/hospout/inputs/splits/
#   rsync -th --chmod=D700,F600 "/mnt/e/ESCAPE-NA1/ESCAPE-NA1 HT PROJECT/03 - Splits/Hospital-Out Folds.csv" \
#       "/mnt/e/ESCAPE-NA1/ESCAPE-NA1 HT PROJECT/03 - Splits/Hospital-Out Folds.sha256" \
#       yassien.tawfik@arc.ucalgary.ca:ensf620/ESCAPE-NA1-HT/hospout/tables/
set -euo pipefail
ENSF_ROOT="${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}"
CODE="$ENSF_ROOT/code"
cd "$ENSF_ROOT"

DATASET=Dataset801_HTMixed
TRAINER=nnUNetTrainer_250epochs_WandB
HO=hospout
#   run      plans                    sbatch options (training and resume jobs)
RUNS="
Default  nnUNetPlans              --partition=gpu-a100,gpu-h100,gpu-l40|--mem=64G
ResEncL  nnUNetResEncUNetLPlans   --partition=gpu-a100,gpu-h100,gpu-l40|--mem=96G
"

DRY=0
WANTED=()
for a in "$@"; do
    case "$a" in
        --dry-run) DRY=1 ;;
        Default|ResEncL|Default:[1-5]|ResEncL:[1-5]) WANTED+=("$a") ;;
        *) echo "Unknown argument: $a (give --dry-run, Default, ResEncL, or <name>:<round 1-5>)"; exit 1 ;;
    esac
done
wanted() {      # wanted <run> <round>: true if selected (everything when nothing was named)
    [ ${#WANTED[@]} -eq 0 ] && return 0
    printf '%s\n' "${WANTED[@]}" | grep -qx -e "$1" -e "$1:$2"
}

fail() { echo "STOPPED: $*"; exit 1; }
echo "== Checks"
for f in "$CODE/studies/hospital-grouped-cv/slurm/24-train-hospital-out.sbatch" "$CODE/src/train/12-train-variant.py" "$CODE/src/train/13-predict-variant.py"; do
    [ -f "$f" ] || fail "not found: $f. Copy the code first."
done
grep -qx "trainer = $TRAINER" "$CODE/config/study.ini" || fail "the study's trainer in config/study.ini is not $TRAINER"
for f in "$HO/tables/Hospital-Out Folds.csv" "$HO/tables/Hospital-Out Folds.sha256" \
         "$HO/inputs/splits/$DATASET/splits_final.json" "$HO/inputs/splits/$DATASET/test_cases.json"; do
    [ -f "$f" ] || fail "not found: $f. Copy it from the PC first (commands at the top of this script)."
done
SHA="$(cut -d' ' -f1 "$HO/tables/Hospital-Out Folds.sha256")"
[ "$(sha256sum "$HO/tables/Hospital-Out Folds.csv" | cut -d' ' -f1)" = "$SHA" ] \
    || fail "Hospital-Out Folds.csv does not match its .sha256; copy both again"
echo "  folds:  Hospital-Out Folds.csv SHA-256 $SHA"
if [ -f "$HO/setup.ok" ] && [ "$(cut -d' ' -f1 "$HO/setup.ok")" = "$SHA" ]; then
    echo "  setup:  done for these folds (hospout/setup.ok; report: hospout/Setup Report.md)"
elif [ "$DRY" = 1 ]; then
    echo "  setup:  NOT DONE for these folds. A real submission refuses until studies/hospital-grouped-cv/slurm/23-setup-hospital-out.sbatch has run."
else
    fail "the setup has not run for these folds (hospout/setup.ok). Run: sbatch code/studies/hospital-grouped-cv/slurm/23-setup-hospital-out.sbatch"
fi

mkdir -p logs
QUEUED="$(squeue --me -h -o %j 2>/dev/null || true)"
STAMP="$(date +%Y%m%d-%H%M%S)"
RECORD="logs/submit-hospital-out-$STAMP.txt"
submit() {      # submit <label> <sbatch arguments...>: prints the job ID (in a dry run, <label> in its place)
    local label="$1"
    shift
    if [ "$DRY" = 1 ]; then
        echo "  sbatch $*" >&2
        echo "<$label>"
    else
        sbatch --parsable "$@"
    fi
}

echo
echo "== Runs (models: $HO/nnUNet_results/$DATASET/${TRAINER}__<plans>__3d_fullres/fold_<round-1>/;"
echo "   predictions: $HO/predictions/Mixed-<run>/round_<round>/)"
SELECTED=()
while read -r run plans options; do
    [ -n "$run" ] || continue
    models="$HO/nnUNet_results/$DATASET/${TRAINER}__${plans}__3d_fullres"
    for k in 1 2 3 4 5; do
        wanted "$run" "$k" || continue
        fold=$((k - 1))
        label="$(printf "  %-7s Round %s (%s, fold_%s):" "$run" "$k" "$plans" "$fold")"
        if [ -f "$HO/predictions/Mixed-$run/round_$k/cases.json" ]; then
            echo "$label finished already; not submitted"
            continue
        fi
        if echo "$QUEUED" | grep -qx "ht-ho-$run-r$k"; then
            echo "$label a job named ht-ho-$run-r$k is already queued or running; not submitted"
            continue
        fi
        if [ -f "$models/fold_$fold/checkpoint_final.pth" ]; then
            echo "$label trained already; the job only predicts"
        elif ls "$models/fold_$fold"/checkpoint_*.pth > /dev/null 2>&1; then
            echo "$label a checkpoint exists; training continues from it"
        else
            echo "$label new"
        fi
        SELECTED+=("$run $k $options")
    done
done <<< "$RUNS"
if [ ${#SELECTED[@]} -eq 0 ]; then
    echo "Nothing to submit."
    exit 0
fi

echo
[ "$DRY" = 1 ] && echo "Dry run: these are the commands; nothing is submitted." >&2
for line in "${SELECTED[@]}"; do
    read -r run k options <<< "$line"
    IFS='|' read -r -a OPTS <<< "$options"
    args=("$CODE/studies/hospital-grouped-cv/slurm/24-train-hospital-out.sbatch" "$run" "$k")
    train="$(submit "$run-r$k-train" --job-name="ht-ho-$run-r$k" "${OPTS[@]}" "${args[@]}")"
    resume="$(submit "$run-r$k-resume" --job-name="ht-ho-$run-r$k" "${OPTS[@]}" --dependency="afternotok:$train" \
                     --kill-on-invalid-dep=yes "${args[@]}")"
    echo "$run Round $k: training job $train, resume job $resume" | tee -a "$RECORD"
done
if [ "$DRY" = 1 ]; then
    rm -f "$RECORD"
else
    echo
    echo "Job IDs written to $RECORD. Watch them with:"
    echo "  squeue --me -o \"%.10i %.18j %.9P %.2t %.10M %R\""
fi
