#!/bin/bash
#SBATCH --job-name=ht-mednext-checks
#SBATCH --account=all
#SBATCH --partition=cpu2019
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, other architectures (exploratory): everything MedNeXt-L (kernel 3) needs before its GPU
# pilot (CPU, synthetic data only; no patient data is read).
#   1. Installs the authors' network files and the MedNeXt trainers into the venv
#      (src/nnunet/install-architectures.sh; plain files, no pip package is added or changed for MedNeXt).
#   2. Unit tests (studies/network-comparison/tests/mednext-unit-tests.py).
#   3. Smoke test on synthetic data (studies/network-comparison/tests/run-mednext-smoke-test.sh): a short CPU training with 2 augmentation
#      workers and a prediction, through the same scripts as the real run (steps 12 and 13).
# Submit from ~/ensf620/ESCAPE-NA1-HT:
#   sbatch code/studies/network-comparison/slurm/17-mednext-checks.sbatch
# Log: logs/ht-mednext-checks-<job ID>.out, ending with "MEDNEXT CHECKS DONE". Then the GPU pilot:
#   sbatch code/studies/network-comparison/slurm/14-pilot-architecture.sbatch MedNeXtLk3 nnUNetPlans nnUNetTrainer_5epochs_WandB_MedNeXtLk3
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u
# Not /scratch: on 8 Nov 2026 writing a file there never finished on ARC nodes. The synthetic test files go to the
# project's own tmp folder instead; delete it afterwards.
SCRATCH="$ENSF_ROOT/tmp/mednext-checks-${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$SCRATCH"
echo "Synthetic test files: $SCRATCH"
# TMPDIR is set for the unit tests only (step 2), never exported: the smoke test's training must keep the node's
# own temporary folder, as the real trainings do (see studies/network-comparison/slurm/16-attention-unet-checks.sbatch).

echo "== 1. Install the MedNeXt network files and trainers"
bash "$ENSF_CODE/src/nnunet/install-architectures.sh"
python - <<'PY'
from importlib.metadata import version
print("Versions: " + ", ".join(f"{p} {version(p)}" for p in ("torch", "nnunetv2", "monai", "numpy", "wandb")))
PY

echo
echo "== 2. Unit tests (synthetic arrays; any step over 10 minutes stops them)"
TMPDIR="$SCRATCH" python -u "$ENSF_CODE/studies/network-comparison/tests/mednext-unit-tests.py"

echo
echo "== 3. Smoke test (synthetic data, a short training on CPU; stopped after 120 minutes)"
timeout 120m bash "$ENSF_CODE/studies/network-comparison/tests/run-mednext-smoke-test.sh" "$SCRATCH/smoke"

echo
echo "MEDNEXT CHECKS DONE $(date)"
