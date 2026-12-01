#!/bin/bash
#SBATCH --job-name=ht-check-1000
#SBATCH --account=all
#SBATCH --partition=cpu2019
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, other architectures (exploratory): the check before the 1000-epoch trainings (CPU, about
# 15 to 25 minutes; no patient data is read). studies/network-comparison/slurm/19-submit-1000-epochs.sh submits it first and makes every training wait
# for it: if it fails, the trainings are cancelled before they use a GPU.
#   1. Installs the trainer files into the venv (src/nnunet/install-architectures.sh).
#   2. Checks the four 1000-epoch trainers against their 250-epoch versions (studies/network-comparison/tests/thousand-epoch-trainer-tests.py).
#   3. The bfloat16 MedNeXt trainers: unit tests (studies/network-comparison/tests/mednext-bf16-unit-tests.py) and a smoke test on synthetic
#      data (studies/network-comparison/tests/run-mednext-bf16-smoke-test.sh), including the guard against non-finite losses.
#   4. Checks that the plans files the trainings read are in improve/nnUNet_preprocessed/.
# Log: logs/ht-check-1000-<job ID>.out, ending with "1000-EPOCH CHECK DONE".
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u
SCRATCH="$ENSF_ROOT/tmp/check-1000-${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$SCRATCH"

echo "== 1. Install the trainer files"
bash "$ENSF_CODE/src/nnunet/install-architectures.sh"

echo
echo "== 2. The 1000-epoch trainers against their 250-epoch versions"
TMPDIR="$SCRATCH" python -u "$ENSF_CODE/studies/network-comparison/tests/thousand-epoch-trainer-tests.py"

echo
echo "== 3a. bfloat16 MedNeXt: unit tests"
TMPDIR="$SCRATCH" python -u "$ENSF_CODE/studies/network-comparison/tests/mednext-bf16-unit-tests.py"

echo
echo "== 3b. bfloat16 MedNeXt: smoke test (synthetic data, CPU; stopped after 60 minutes)"
# TMPDIR is not set here: nnU-Net's data-loading workers need short socket paths (studies/network-comparison/slurm/16-attention-unet-checks.sbatch)
timeout 60m bash "$ENSF_CODE/studies/network-comparison/tests/run-mednext-bf16-smoke-test.sh" "$SCRATCH/bf16-smoke"

echo
echo "== 4. Plans files"
for plans in nnUNetPlans nnUNetResEncUNetLPlans nnUNetResEncUNetXLPlans; do
    f="$ENSF_ROOT/improve/nnUNet_preprocessed/Dataset801_HTMixed/$plans.json"
    [ -f "$f" ] || { echo "Not found: $f"; exit 1; }
    echo "found: $plans.json"
done

echo
echo "1000-EPOCH CHECK DONE $(date)"
