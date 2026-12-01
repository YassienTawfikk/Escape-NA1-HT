#!/bin/bash
#SBATCH --job-name=ht-attention-unet-checks
#SBATCH --account=all
#SBATCH --partition=cpu2019
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, other architectures (exploratory): everything the Attention U-Net needs before its GPU
# pilot (CPU, synthetic data only; no patient data is read).
#   1. Installs MONAI (the version pinned in requirements-architectures.txt, with --no-deps: nothing else in the
#      venv changes) and the Attention U-Net trainers into nnU-Net (src/nnunet/install-architectures.sh).
#   2. Unit tests (studies/network-comparison/tests/attention-unet-unit-tests.py).
#   3. Smoke test on synthetic data (studies/network-comparison/tests/run-attention-unet-smoke-test.sh): a 1-epoch CPU training with 2
#      augmentation workers and a prediction, through the same scripts as the real run (steps 12 and 13).
# Do not submit it while a training job is starting: step 1 adds a package to the venv the trainings use.
# Submit from ~/ensf620/ESCAPE-NA1-HT:
#   sbatch code/studies/network-comparison/slurm/16-attention-unet-checks.sbatch
# Log: logs/ht-attention-unet-checks-<job ID>.out, ending with "ATTENTION U-NET CHECKS DONE". Then the GPU pilot:
#   sbatch code/studies/network-comparison/slurm/14-pilot-architecture.sbatch AttentionUNet nnUNetPlans nnUNetTrainer_5epochs_WandB_AttentionUNet
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u
# Not /scratch: on 8 Nov 2026 writing a file there never finished on ARC nodes. The synthetic test files go to the
# project's own tmp folder instead; delete it afterwards.
SCRATCH="$ENSF_ROOT/tmp/attention-unet-checks-${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$SCRATCH"
echo "Synthetic test files: $SCRATCH"
# TMPDIR is set for the unit tests only (step 2), never exported. The smoke test's training must keep the node's own
# temporary folder, as the real trainings do: nnU-Net's data-loading workers hand their batches over through socket
# files that Python makes in TMPDIR, and a socket file's path may be at most 107 characters. With TMPDIR in this
# job's folder the path was 109 characters, the workers failed ("AF_UNIX path too long", then "Too many open
# files") and the training stopped at its first batch (jobs 51283375 and 51289609, 13 Nov 2026).

echo "== 1. Install MONAI and the Attention U-Net trainers"
bash "$ENSF_CODE/src/nnunet/install-architectures.sh"
python - <<'PY'
from importlib.metadata import version
print("Versions: " + ", ".join(f"{p} {version(p)}" for p in ("torch", "nnunetv2", "monai", "numpy", "wandb")))
PY

echo
echo "== 2. Unit tests (synthetic arrays; any step over 10 minutes stops them)"
TMPDIR="$SCRATCH" python -u "$ENSF_CODE/studies/network-comparison/tests/attention-unet-unit-tests.py"

echo
echo "== 3. Smoke test (synthetic data, 1 epoch on CPU; stopped after 120 minutes)"
timeout 120m bash "$ENSF_CODE/studies/network-comparison/tests/run-attention-unet-smoke-test.sh" "$SCRATCH/smoke"

echo
echo "ATTENTION U-NET CHECKS DONE $(date)"
