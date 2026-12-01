#!/bin/bash
# ESCAPE-NA1 HT on ARC, other architectures (exploratory): submits the 1000-epoch trainings of the Mixed model,
# Round 1, from scratch, each followed by the prediction of Round 1's test patients. Run it on the login node with
# bash, not with sbatch, from ~/ensf620/ESCAPE-NA1-HT:
#   bash code/studies/network-comparison/slurm/19-submit-1000-epochs.sh --dry-run          shows the sbatch commands; submits nothing
#   bash code/studies/network-comparison/slurm/19-submit-1000-epochs.sh                    submits all four
#   bash code/studies/network-comparison/slurm/19-submit-1000-epochs.sh ResEncL1000 AttentionUNet1000     submits only these
#
# What it submits:
#   1. one CPU check job (studies/network-comparison/slurm/18-check-1000-epochs.sbatch, a few minutes): installs and tests the trainers;
#   2. per run, one training job (studies/network-comparison/slurm/15-train-architecture.sbatch), which starts only if the check succeeded;
#   3. per run, resume jobs: each starts only if the job before it failed or reached the 24-hour limit, and
#      continues from the last checkpoint; Slurm cancels it by itself otherwise. MedNeXt gets two, the others one.
#
# Partitions (24 hours at most per job on every ARC GPU partition). Estimates from the pilots and earlier runs;
# GPU types from the logs: mgh5 = H100 SXM (HBM3), mgh1 = H100 PCIe, egh2 = H200 NVL; mgh3 and mgh4 not seen yet.
#   AttentionUNet1000  about 6 h on an H100 PCIe (21 s per epoch); fits in 24 h anywhere  -> any GPU partition
#   ResEncL1000        about 36 h on an L40S (its 250-epoch job took 9 h 04 min); not measured on an H100,
#                      estimated 11 to 17 h                                                -> gpu-h100
#   ResEncXL1000       about 21.5 h on mgh5 (76 s per epoch); more than 24 h on the H100 PCIe and probably on
#                      the H200 NVL                                                        -> gpu-h100, node mgh5
#   MedNeXt1000BF16    about 44 h on an H100 PCIe (157 s per epoch), about 35 h on mgh5 (about 125 s per epoch
#                      in the fp16 run): more than 24 h anywhere, so 2 jobs at least      -> gpu-h100, node mgh5
#                      for the first job (fewer GPU-hours), any node for the resume jobs
#                      bfloat16: the fp16 run (MedNeXt1000, 13 Nov 2026, jobs 51294876-78, cancelled) overflowed,
#                      training loss NaN from epoch 0. A guard in the trainer stops a run whose losses are not
#                      finite in more than 10% of an epoch's steps, and its resume jobs then refuse to start.
# Pinning to mgh5 can make a job wait longer to start. To unpin, edit the run's line below.
#
# Files: models in improve/nnUNet_results/, predictions in improve/predictions/Mixed-<run>/round_1/, logs in
# logs/ht-<run>-<job ID>.out, W&B run Mixed-round1-<run>. The job IDs are also written to
# logs/submit-1000-epochs-<date and time>.txt. To stop a run, cancel its training job AND its resume jobs.
set -euo pipefail
ENSF_ROOT="${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}"
CODE="$ENSF_ROOT/code"
cd "$ENSF_ROOT"

#   run            plans                     trainer                                        options of the first job                                      options of the resume jobs                  resumes
RUNS="
ResEncL1000       nnUNetResEncUNetLPlans    nnUNetTrainer_1000epochs_WandB                 --partition=gpu-h100|--mem=96G                                --partition=gpu-h100|--mem=96G              1
ResEncXL1000      nnUNetResEncUNetXLPlans   nnUNetTrainer_1000epochs_WandB                 --partition=gpu-h100|--nodelist=mgh5|--mem=128G               --partition=gpu-h100|--mem=128G             1
AttentionUNet1000 nnUNetPlans               nnUNetTrainer_1000epochs_WandB_AttentionUNet   --partition=gpu-a100,gpu-h100,gpu-l40|--mem=64G               --partition=gpu-a100,gpu-h100,gpu-l40|--mem=64G 1
MedNeXt1000BF16   nnUNetPlans               nnUNetTrainer_1000epochs_WandB_MedNeXtLk3BF16  --partition=gpu-h100|--nodelist=mgh5|--mem=64G                --partition=gpu-h100|--mem=64G              2
"

DRY=0
WANTED=()
for a in "$@"; do
    case "$a" in
        --dry-run) DRY=1 ;;
        -*) echo "Unknown option: $a"; exit 1 ;;
        *) WANTED+=("$a") ;;
    esac
done
KNOWN="$(echo "$RUNS" | awk 'NF {print $1}')"
for w in ${WANTED[@]+"${WANTED[@]}"}; do
    echo "$KNOWN" | grep -qx "$w" || { echo "Unknown run '$w'. Runs: $(echo $KNOWN)"; exit 1; }
done

for f in "$CODE/studies/network-comparison/slurm/15-train-architecture.sbatch" "$CODE/studies/network-comparison/slurm/18-check-1000-epochs.sbatch"; do
    [ -f "$f" ] || { echo "Not found: $f. Copy the code to ARC first."; exit 1; }
done
mkdir -p logs
QUEUED="$(squeue --me -h -o %j 2>/dev/null || true)"
STAMP="$(date +%Y%m%d-%H%M%S)"
RECORD="logs/submit-1000-epochs-$STAMP.txt"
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

# which runs to submit
SELECTED=()
while read -r run plans trainer first resume n; do
    [ -n "$run" ] || continue
    if [ ${#WANTED[@]} -gt 0 ] && ! printf '%s\n' "${WANTED[@]}" | grep -qx "$run"; then
        continue
    fi
    if echo "$QUEUED" | grep -qx "ht-$run"; then
        echo "$run: a job named ht-$run is already queued or running (squeue --me); not submitted again"
        continue
    fi
    if [ -f "improve/predictions/Mixed-$run/round_1/cases.json" ]; then
        echo "$run: already finished (improve/predictions/Mixed-$run/round_1/); not submitted again"
        continue
    fi
    if [ ! -f "improve/nnUNet_preprocessed/Dataset801_HTMixed/$plans.json" ]; then
        echo "$run: plans not found (improve/nnUNet_preprocessed/Dataset801_HTMixed/$plans.json); not submitted"
        continue
    fi
    SELECTED+=("$run $plans $trainer $first $resume $n")
done <<< "$RUNS"
if [ ${#SELECTED[@]} -eq 0 ]; then
    echo "Nothing to submit."
    exit 0
fi

[ "$DRY" = 1 ] && echo "Dry run: these are the commands; nothing is submitted." >&2
CHECK="$(submit check "$CODE/studies/network-comparison/slurm/18-check-1000-epochs.sbatch")"
echo "check job: $CHECK" | tee -a "$RECORD"
for line in "${SELECTED[@]}"; do
    read -r run plans trainer first resume n <<< "$line"
    IFS='|' read -r -a FIRST <<< "$first"
    IFS='|' read -r -a RESUME <<< "$resume"
    args=("$CODE/studies/network-comparison/slurm/15-train-architecture.sbatch" "$run" "$plans" "$trainer" 1)
    train="$(submit "$run-train" --job-name="ht-$run" "${FIRST[@]}" --dependency="afterok:$CHECK" --kill-on-invalid-dep=yes \
                    "${args[@]}")"
    ids="$train"
    deps="afterok:$CHECK,afternotok:$train"
    for i in $(seq 1 "$n"); do
        r="$(submit "$run-resume$i" --job-name="ht-$run" "${RESUME[@]}" --dependency="$deps" --kill-on-invalid-dep=yes "${args[@]}")"
        ids="$ids $r"
        deps="$deps,afternotok:$r"          # a later resume starts only if every job before it failed
    done
    echo "$run: training job and resume jobs: $ids" | tee -a "$RECORD"
done
if [ "$DRY" = 1 ]; then
    rm -f "$RECORD"
else
    echo
    echo "Job IDs written to $RECORD. Watch them with:"
    echo "  squeue --me -o \"%.10i %.18j %.9P %.2t %.10M %R\""
fi
