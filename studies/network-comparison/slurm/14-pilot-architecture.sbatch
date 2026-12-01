#!/bin/bash
#SBATCH --job-name=ht-pilot-architecture
#SBATCH --account=all
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, other architectures (exploratory): the GPU pilot of one network, before its full run. It
# trains the Mixed model on one round for 5 epochs (instead of 250) through step 12 (src/train/12-train-variant.py),
# to check that the network trains on a GPU and to measure the time per epoch, the peak GPU memory and the RAM.
# No test patient is predicted (nnU-Net's own validation after the 5 epochs runs on the round's validation cases).
#   models   improve/pilot/<name>-<job ID>/nnUNet_results/    (a new folder per pilot; never one of the real runs)
#   W&B      run pilot-Mixed-round<k>-<name>, group "pilot" (numbers and settings only)
# The study's folders and improve/nnUNet_preprocessed/ are only read.
# Submit from ~/ensf620/ESCAPE-NA1-HT:
#   sbatch code/studies/network-comparison/slurm/14-pilot-architecture.sbatch <name> <plans> [pilot trainer] [round]
#     name            the network's short name, letters and digits only: ResEncXL
#     plans           its plans in improve/nnUNet_preprocessed/Dataset801_HTMixed/: nnUNetResEncUNetXLPlans
#     pilot trainer   the 5-epoch trainer (default nnUNetTrainer_5epochs_WandB, nnU-Net's own training)
#     round           1 by default
#   ResEnc XL:   sbatch code/studies/network-comparison/slurm/14-pilot-architecture.sbatch ResEncXL nnUNetResEncUNetXLPlans
# Options go before the script name and replace the #SBATCH lines above:
#   another partition   sbatch --partition=gpu-l40 code/studies/network-comparison/slurm/14-pilot-architecture.sbatch ...
#   another RAM size    sbatch --mem=96G code/studies/network-comparison/slurm/14-pilot-architecture.sbatch ...
# Log: logs/ht-pilot-architecture-<job ID>.out, ending with the measurements and "ARCHITECTURE PILOT DONE".
# Afterwards also:  seff <job ID>   (RAM and CPU really used).
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u

USAGE="usage: sbatch code/studies/network-comparison/slurm/14-pilot-architecture.sbatch <name> <plans> [pilot trainer] [round]"
NAME="${1:?$USAGE}"
PLANS="${2:?$USAGE}"
TRAINER="${3:-nnUNetTrainer_5epochs_WandB}"
ROUND="${4:-1}"
MODEL=Mixed
[[ "$NAME" =~ ^[A-Za-z0-9]+$ ]] || { echo "The name must be letters and digits only (got '$NAME')"; exit 1; }
case "$ROUND" in [1-5]) ;; *) echo "The round must be 1 to 5 (got '$ROUND')"; exit 1 ;; esac
case "$TRAINER" in *_5epochs*) ;; *) echo "The pilot trainer must be a 5-epoch trainer (got '$TRAINER')"; exit 1 ;; esac
DEVICE="${ENSF_DEVICE:-cuda}"       # tests only: ENSF_DEVICE=cpu
JOB="${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
echo "Pilot of $NAME ($PLANS, $TRAINER), $MODEL, Round $ROUND; job $JOB on $(hostname)," \
     "partition ${SLURM_JOB_PARTITION:-none}, $(date)"
if [ "$DEVICE" = cuda ]; then nvidia-smi || true; fi

bash "$ENSF_CODE/src/nnunet/install.sh"
# Networks with their own trainer file are installed by src/nnunet/install-architectures.sh, once that file exists.
if [ -f "$ENSF_CODE/src/nnunet/install-architectures.sh" ]; then bash "$ENSF_CODE/src/nnunet/install-architectures.sh"; fi
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-8}"   # augmentation workers: 8 for training + 4 for validation = 12 CPUs
export ENSF_STUDY_PREPROCESSED="$nnUNet_preprocessed" ENSF_STUDY_MODELS="$nnUNet_results"   # the study's: only read
export nnUNet_preprocessed="$ENSF_ROOT/improve/nnUNet_preprocessed"
export nnUNet_results="$ENSF_ROOT/improve/pilot/$NAME-$JOB/nnUNet_results"
export WANDB_NAME="pilot-$MODEL-round$ROUND-$NAME" WANDB_RUN_GROUP="pilot"

# GPU memory in use, read every 15 s while the pilot trains (numbers only), next to the job's log.
GPU_CSV="$ENSF_ROOT/logs/ht-pilot-architecture-$JOB.gpu.csv"
SAMPLER=""
if [ "$DEVICE" = cuda ]; then
    nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 15 > "$GPU_CSV" &
    SAMPLER=$!
    trap '[ -n "$SAMPLER" ] && kill "$SAMPLER" 2>/dev/null || true' EXIT
fi

python "$ENSF_CODE/src/train/12-train-variant.py" --model "$MODEL" --round "$ROUND" --plans "$PLANS" \
    --trainer "$TRAINER" --device "$DEVICE"

if [ -n "$SAMPLER" ]; then kill "$SAMPLER" 2>/dev/null || true; SAMPLER=""; fi
echo
echo "== Pilot measurements: $NAME"
python - "$ENSF_CODE" "$nnUNet_results" "$MODEL" "$ROUND" "$PLANS" "$TRAINER" "$GPU_CSV" <<'PY'
import json, re, sys
from pathlib import Path
code, results, model, rnd, plans, trainer, gpu_csv = sys.argv[1:]
sys.path.insert(0, code + "/src")
import common
cfg = common.load_config()
dataset = cfg["nnunet"][model.lower()].strip()
configuration = cfg["training"]["nnunet_configuration"].strip()
study_trainer = cfg["training"]["trainer"].strip()
m = re.search(r"_(\d+)epochs?", study_trainer)
epochs = int(m.group(1)) if m else 1000
fold = Path(results) / dataset / f"{trainer}__{plans}__{configuration}" / f"fold_{int(rnd) - 1}"
run = json.loads((fold / "ensf_runs.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
print(f"GPU: {run.get('gpu')}; torch.compile: {run.get('torch_compile')}")
if run.get("epoch_mean_s"):
    s = run["epoch_mean_s"]
    print(f"Time per epoch: {s:.0f} s (mean of epochs 2 to {run['epochs_logged']}; the first took "
          f"{run['first_epoch_s']:.0f} s with start-up)")
    print(f"Estimated time for {epochs} epochs: {epochs * s / 3600:.1f} h, plus start-up, nnU-Net's final "
          "validation and the prediction of the test patients")
else:
    print("No epoch time in the training log")
peaks = [float(x) for log in sorted(fold.glob("training_log_*.txt"))
         for x in re.findall(r"Peak GPU memory during training: ([0-9.]+) GB", log.read_text(encoding="utf-8", errors="replace"))]
if peaks:
    print(f"Peak GPU memory held by PyTorch during training: {max(peaks):.1f} GB")
rows = []
for line in (Path(gpu_csv).read_text().splitlines() if Path(gpu_csv).is_file() else []):
    try:
        rows.append([float(x) for x in line.split(",")][:3])
    except ValueError:
        pass                                  # a reading nvidia-smi could not give
rows = [r for r in rows if len(r) == 3]
if rows:
    used, total = max(r[0] for r in rows), rows[0][1]
    busy = sum(r[2] for r in rows) / len(rows)
    print(f"Peak GPU memory in use on the card (nvidia-smi, every 15 s, training and validation): "
          f"{used / 1024:.1f} of {total / 1024:.1f} GB; mean GPU utilization {busy:.0f}%")
PY
if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "RAM so far (MaxRSS of this job's batch step; 'seff $SLURM_JOB_ID' after the job gives the final number):"
    sstat -j "$SLURM_JOB_ID.batch" --format=MaxRSS,AveCPU --noheader || true
fi

echo
echo "ARCHITECTURE PILOT DONE: $NAME, Round $ROUND, $(date)"
