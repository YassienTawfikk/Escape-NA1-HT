#!/bin/bash
# ESCAPE-NA1 HT on ARC, ResEnc L on Rounds 2-5 (exploratory): submits the 250-epoch trainings of the Mixed model
# with ResEnc L for Rounds 2, 3, 4 and 5, each followed by the prediction of that round's test patients, so that
# ResEnc L has all 5 rounds, like the default nnU-Net. Round 1 already exists and is never submitted.
# Run it on the login node with bash, not with sbatch, from ~/ensf620/ESCAPE-NA1-HT:
#   bash code/studies/resencl-five-folds/slurm/21-submit-resencl-rounds.sh --dry-run        checks the folders, shows the sbatch commands
#   bash code/studies/resencl-five-folds/slurm/21-submit-resencl-rounds.sh                  submits Rounds 2-5
#   bash code/studies/resencl-five-folds/slurm/21-submit-resencl-rounds.sh 3 5              submits only these rounds
#
# What it submits, per round: one training job (studies/network-comparison/slurm/15-train-architecture.sbatch, unchanged) with the study's
# 250-epoch trainer and nnUNetResEncUNetLPlans, and one resume job that starts only if the training job fails or
# reaches the 24-hour limit (it continues from the last checkpoint; Slurm cancels it otherwise).
# Partitions: gpu-a100, gpu-h100 or gpu-l40, whichever starts first. ResEnc L at 250 epochs: about 2.8 h on an
# H100 SXM (40 s per epoch in its 1,000-epoch run), 9 h on an L40S (Round 1), 22.4 GB peak: under 24 h anywhere.
#
# Before submitting, it checks that these runs land in the same places as Round 1 (made on 4 Nov 2026 with
# studies/resencl-fold1/slurm/08-train-variant.sbatch), so all 5 rounds sit together:
#   models       improve/nnUNet_results/Dataset801_HTMixed/nnUNetTrainer_250epochs_WandB__nnUNetResEncUNetLPlans__3d_fullres/fold_<k-1>/
#   predictions  improve/predictions/Mixed-ResEncL/round_<k>/
#   W&B          run Mixed-round<k>-ResEncL, group "improve"
# It stops if Round 1 is not where expected or was made with other settings, and skips a round that is finished
# (its cases.json exists) or already queued. Job IDs: logs/submit-resencl-rounds-<date and time>.txt.
# To stop a round, cancel its training job AND its resume job.
set -euo pipefail
ENSF_ROOT="${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}"
CODE="$ENSF_ROOT/code"
cd "$ENSF_ROOT"

NAME=ResEncL
PLANS=nnUNetResEncUNetLPlans
TRAINER=nnUNetTrainer_250epochs_WandB
DATASET=Dataset801_HTMixed
RUN="Mixed-$NAME"
MODELS="improve/nnUNet_results/$DATASET/${TRAINER}__${PLANS}__3d_fullres"
PREDS="improve/predictions/$RUN"
OPTIONS=(--partition=gpu-a100,gpu-h100,gpu-l40 --mem=96G)

DRY=0
ROUNDS=()
for a in "$@"; do
    case "$a" in
        --dry-run) DRY=1 ;;
        [2-5]) ROUNDS+=("$a") ;;
        1) echo "Round 1 already exists and is not trained again."; exit 1 ;;
        *) echo "Unknown argument: $a (give --dry-run and/or rounds 2 to 5)"; exit 1 ;;
    esac
done
[ ${#ROUNDS[@]} -gt 0 ] || ROUNDS=(2 3 4 5)

fail() { echo "STOPPED: $*"; exit 1; }
echo "== Folder check: Round 1 of $RUN and the settings of the new rounds"
[ -f "$CODE/studies/network-comparison/slurm/15-train-architecture.sbatch" ] || fail "not found: $CODE/studies/network-comparison/slurm/15-train-architecture.sbatch. Copy the code first."
grep -qx "trainer = $TRAINER" "$CODE/config/study.ini" \
    || fail "the study's trainer in config/study.ini is not $TRAINER"
[ -f "improve/nnUNet_preprocessed/$DATASET/$PLANS.json" ] \
    || fail "plans not found: improve/nnUNet_preprocessed/$DATASET/$PLANS.json"
echo "  plans:                improve/nnUNet_preprocessed/$DATASET/$PLANS.json  (found)"
R1="$PREDS/round_1/cases.json"
[ -f "$R1" ] || fail "Round 1 predictions not found: $R1"
for want in "\"model\": \"Mixed\"" "\"round\": 1" "\"nnunet_fold\": 0" "\"trainer\": \"$TRAINER\"" "\"plans\": \"$PLANS\"" \
            "\"configuration\": \"3d_fullres\"" "\"checkpoint\": \"checkpoint_final.pth\""; do
    grep -q "$want" "$R1" || fail "Round 1's cases.json does not hold $want: it was made with other settings"
done
echo "  Round 1 predictions:  $PREDS/round_1/  (cases.json: Mixed, Round 1, fold 0, $TRAINER, $PLANS, 3d_fullres, checkpoint_final.pth)"
[ -f "$MODELS/fold_0/checkpoint_final.pth" ] || fail "Round 1 model not found: $MODELS/fold_0/checkpoint_final.pth"
echo "  Round 1 model:        $MODELS/fold_0/  (checkpoint_final.pth found)"
W1="$(grep -l "Mixed-round1-$NAME" logs/ht-train-variant-*.out 2>/dev/null | head -1 || true)"
if [ -n "$W1" ]; then
    echo "  Round 1 W&B run:      Mixed-round1-$NAME  (named in $W1)"
else
    echo "  Round 1 W&B run:      Mixed-round1-$NAME expected (studies/resencl-fold1/slurm/08-train-variant.sbatch); not found in logs/ht-train-variant-*.out, check W&B"
fi
echo "  The new rounds use the same trainer, plans, configuration, model folder, prediction folder and W&B naming."
# Step 12 trains Round k as nnU-Net fold k-1 and step 13 predicts with the fold in test_cases.json: they must agree.
# The preprocessed data of the plans must hold every case (Rounds 2-5 train on Round 1's test cases too).
if command -v python3 > /dev/null; then
    python3 - "$ENSF_ROOT" "$DATASET" "$PLANS" "${ROUNDS[@]}" <<'EOF' || fail "see the line above"
import json, sys
from pathlib import Path
root, dataset, plans, rounds = Path(sys.argv[1]), sys.argv[2], sys.argv[3], [int(r) for r in sys.argv[4:]]
tests = json.loads((root / "inputs" / "splits" / dataset / "test_cases.json").read_text())
folds = {t["round"]: t["nnunet_fold"] for t in tests}
bad = [k for k in rounds if folds.get(k) != k - 1]
if bad:
    sys.exit(f"test_cases.json does not give nnU-Net fold k-1 for Round(s) {bad}: {folds}")
cases = {c for t in tests for c in t["test"]}
ident = json.loads((root / "improve" / "nnUNet_preprocessed" / dataset / f"{plans}.json").read_text())[
    "configurations"]["3d_fullres"]["data_identifier"]
data = root / "improve" / "nnUNet_preprocessed" / dataset / ident
have = {p.stem for p in data.glob("*.pkl")}
missing = cases - have
if missing:
    sys.exit(f"{len(missing)} of {len(cases)} cases are not preprocessed in {data}")
print(f"  Rounds {', '.join(map(str, rounds))} = nnU-Net folds {', '.join(str(k - 1) for k in rounds)} (test_cases.json); "
      f"preprocessed data {data.relative_to(root)}: all {len(cases)} cases")
EOF
else
    echo "  (python3 not found: fold numbers and preprocessed data not checked here; step 12 checks them when it starts)"
fi

mkdir -p logs
QUEUED="$(squeue --me -h -o %j 2>/dev/null || true)"
STAMP="$(date +%Y%m%d-%H%M%S)"
RECORD="logs/submit-resencl-rounds-$STAMP.txt"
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
echo "== Rounds"
SELECTED=()
for k in "${ROUNDS[@]}"; do
    fold=$((k - 1))
    printf "  Round %s: model %s/fold_%s/, predictions %s/round_%s/, W&B Mixed-round%s-%s\n" \
        "$k" "$MODELS" "$fold" "$PREDS" "$k" "$k" "$NAME"
    if [ -f "$PREDS/round_$k/cases.json" ]; then
        echo "           finished already ($PREDS/round_$k/cases.json); not submitted"
        continue
    fi
    if echo "$QUEUED" | grep -qx "ht-$NAME-r$k"; then
        echo "           a job named ht-$NAME-r$k is already queued or running; not submitted"
        continue
    fi
    if [ -f "$MODELS/fold_$fold/checkpoint_final.pth" ]; then
        echo "           trained already; the job only predicts"
    elif ls "$MODELS/fold_$fold"/checkpoint_*.pth > /dev/null 2>&1; then
        echo "           a checkpoint exists; training continues from it"
    else
        echo "           new"
    fi
    SELECTED+=("$k")
done
if [ ${#SELECTED[@]} -eq 0 ]; then
    echo "Nothing to submit."
    exit 0
fi

echo
[ "$DRY" = 1 ] && echo "Dry run: these are the commands; nothing is submitted." >&2
for k in "${SELECTED[@]}"; do
    args=("$CODE/studies/network-comparison/slurm/15-train-architecture.sbatch" "$NAME" "$PLANS" "$TRAINER" "$k")
    train="$(submit "r$k-train" --job-name="ht-$NAME-r$k" "${OPTIONS[@]}" "${args[@]}")"
    resume="$(submit "r$k-resume" --job-name="ht-$NAME-r$k" "${OPTIONS[@]}" --dependency="afternotok:$train" \
                     --kill-on-invalid-dep=yes "${args[@]}")"
    echo "Round $k: training job $train, resume job $resume" | tee -a "$RECORD"
done
if [ "$DRY" = 1 ]; then
    rm -f "$RECORD"
else
    echo
    echo "Job IDs written to $RECORD. Watch them with:"
    echo "  squeue --me -o \"%.10i %.16j %.9P %.2t %.10M %R\""
fi
