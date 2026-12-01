#!/bin/bash
#SBATCH --job-name=ht-plan-resenc-xl
#SBATCH --account=all
#SBATCH --partition=cpu2019
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, other architectures (exploratory), step 20: plan nnU-Net's Residual Encoder U-Net, size XL
# (planner nnUNetPlannerResEncXL, 40 GB GPU memory target, plans nnUNetResEncUNetXLPlans) for the Mixed model.
# Planning only (CPU, a few minutes). Nothing is preprocessed: the XL plans read the data already in
# improve/nnUNet_preprocessed/Dataset801_HTMixed/nnUNetPlans_3d_fullres/, as the ResEnc L plans do.
# Do NOT use studies/resencl-fold1/slurm/07-plan-variant.sbatch for XL: it runs nnU-Net's preprocessing, which deletes that data folder
# and builds it again.
#   1. Smoke test on synthetic data (studies/network-comparison/tests/run-plan-only-smoke-test.sh; no patient data), in tmp/.
#   2. Step 20 on the real data (studies/network-comparison/scripts/20-plan-architecture.py): adds nnUNetResEncUNetXLPlans.json to
#      improve/nnUNet_preprocessed/Dataset801_HTMixed/ and checks that no other file there changed and that the
#      plans ask for the study's preprocessing. The study's nnUNet_preprocessed/ is only read.
# Needs improve/nnUNet_preprocessed/ as the ResEnc L and spot-first runs left it, and no training running on it.
# Submit from ~/ensf620/ESCAPE-NA1-HT:
#   sbatch code/studies/network-comparison/slurm/13-plan-resenc-xl.sbatch
# Log: logs/ht-plan-resenc-xl-<job ID>.out, ending with "RESENC XL PLANNING DONE". What nnU-Net chose (network,
# patch, batch; numbers only) is in improve/results-architectures/ResEnc XL Plans Report.md.
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u

echo "== 1. Smoke test (synthetic data; stopped after 30 minutes)"
# Not /scratch: on 8 Nov 2026 writing a file there never finished on ARC nodes. Delete tmp/ afterwards.
WORK="$ENSF_ROOT/tmp/plan-only-test-${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
echo "Synthetic test files: $WORK"
timeout 30m bash "$ENSF_CODE/studies/network-comparison/tests/run-plan-only-smoke-test.sh" "$WORK"

echo
echo "== 2. Step 20 on the real data: plan ResEnc XL for the Mixed model, without preprocessing"
export ENSF_STUDY_PREPROCESSED="$nnUNet_preprocessed"               # the study's folder: only read
export nnUNet_preprocessed="$ENSF_ROOT/improve/nnUNet_preprocessed"
export nnUNet_results="$ENSF_ROOT/improve/nnUNet_results"           # trainings already made with these plans, if any
export ENSF_RESULTS="$ENSF_ROOT/improve/results-architectures"      # the report goes here (new folder)
python "$ENSF_CODE/studies/network-comparison/scripts/20-plan-architecture.py" --model Mixed --planner nnUNetPlannerResEncXL

echo
echo "RESENC XL PLANNING DONE $(date)"
