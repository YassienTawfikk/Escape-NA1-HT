#!/bin/bash
#SBATCH --job-name=ht-spotfirst-checks
#SBATCH --account=all
#SBATCH --partition=cpu2019
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, improving the model: everything spot-first patch sampling needs before its GPU training (CPU).
#   1. Installs the spot-first trainers into nnU-Net (src/nnunet/install-spotfirst.sh, after the W&B trainers).
#   2. Unit tests on synthetic segmentations (studies/spot-first-sampling/tests/spot-first-unit-tests.py).
#   3. Smoke test on synthetic data (studies/spot-first-sampling/tests/run-spotfirst-smoke-test.sh): spot index, sampling check, a 1-epoch CPU
#      training with 2 augmentation workers and a prediction, through the same scripts as the real run.
#   4. Real data, step 17 (studies/spot-first-sampling/scripts/17-build-spot-index.py): copies the study's nnUNetPlans.json into
#      improve/nnUNet_preprocessed/ if missing, checks that every preprocessed case there equals the study's, and
#      builds the spot index in improve/spot_index/. Nothing is preprocessed again; the study's folders are only read.
#   5. Real data, step 18 (studies/spot-first-sampling/scripts/18-check-spot-sampling.py): where the forced-patch centres land by spot size,
#      nnU-Net's rule against spot-first, on Round 1's training cases. Summary numbers only.
# Submit from ~/ensf620/ESCAPE-NA1-HT; the model is optional (Mixed by default):
#   sbatch code/studies/spot-first-sampling/slurm/10-spotfirst-checks.sbatch
# Log: logs/ht-spotfirst-checks-<job ID>.out, ending with "SPOT-FIRST CHECKS DONE". Reports (counts only) in
# improve/spot_index/<dataset>/nnUNetPlans_3d_fullres/: Spot Index Report.md, Spot Sampling Check - Round 1.md.
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

module load "$ENSF_PYTHON_MODULE"
source "$ENSF_VENV/bin/activate"
set -u
MODEL="${1:-Mixed}"
case "$MODEL" in Mixed|CT|MRI) ;; *) echo "The model must be Mixed, CT or MRI (got '$MODEL')"; exit 1 ;; esac
CPUS="${SLURM_CPUS_PER_TASK:-8}"
# Not /scratch: on 8 Nov 2026 writing a file there never finished on ARC nodes (the unit tests stalled in a file
# close). The synthetic test files go to the project's own tmp folder instead; delete it afterwards.
SCRATCH="$ENSF_ROOT/tmp/spotfirst-checks-${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$SCRATCH"
export TMPDIR="$SCRATCH"                             # the unit tests' synthetic files go here
echo "Synthetic test files: $SCRATCH"

echo "== 1. Install the spot-first trainers"
bash "$ENSF_CODE/src/nnunet/install-spotfirst.sh"

echo
echo "== 2. Unit tests (synthetic segmentations; any step over 10 minutes stops them)"
python -u "$ENSF_CODE/studies/spot-first-sampling/tests/spot-first-unit-tests.py"

echo
echo "== 3. Smoke test (synthetic data, 1 epoch on CPU; stopped after 90 minutes)"
timeout 90m bash "$ENSF_CODE/studies/spot-first-sampling/tests/run-spotfirst-smoke-test.sh" "$SCRATCH/smoke"

echo
echo "== 4. Step 17 on the real data: default plans, same data as the study, spot index"
DATASET="$(python - "$ENSF_CODE" "$MODEL" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1] + "/src")
import common
print(common.load_config()["nnunet"][sys.argv[2].lower()].strip())
EOF
)"
export ENSF_STUDY_PREPROCESSED="$nnUNet_preprocessed"               # the study's folder: only read
export nnUNet_preprocessed="$ENSF_ROOT/improve/nnUNet_preprocessed"
export ENSF_SPOT_INDEX="$ENSF_ROOT/improve/spot_index/$DATASET/nnUNetPlans_3d_fullres"
python "$ENSF_CODE/studies/spot-first-sampling/scripts/17-build-spot-index.py" --model "$MODEL" --plans nnUNetPlans --workers "$CPUS"

echo
echo "== 5. Step 18 on the real data: sampling check, Round 1"
python "$ENSF_CODE/studies/spot-first-sampling/scripts/18-check-spot-sampling.py" --model "$MODEL" --round 1 --plans nnUNetPlans

echo
echo "SPOT-FIRST CHECKS DONE $(date)"
