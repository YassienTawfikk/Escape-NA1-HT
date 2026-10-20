#!/bin/bash
#SBATCH --job-name=ht-setup
#SBATCH --account=all
#SBATCH --partition=cpu2019
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# ESCAPE-NA1 HT on ARC, once: build the Python environment, add the W&B trainers to nnU-Net, then test the whole
# pipeline on synthetic data, so any problem shows up before the real data is touched. Running it again on an
# existing environment only installs what changed in requirements-cluster.txt.
# Submit from ~/ensf620/ESCAPE-NA1-HT:   sbatch code/slurm/00-setup-env.sbatch
# Success: logs/ht-setup-<job ID>.out ends with "SETUP OK".
set -eo pipefail
source "${ENSF_ROOT:-$HOME/ensf620/ESCAPE-NA1-HT}/code/config/arc.env"
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"

module load "$ENSF_PYTHON_MODULE"
if [ ! -x "$ENSF_VENV/bin/python" ]; then
    python3 -m venv "$ENSF_VENV"
fi
source "$ENSF_VENV/bin/activate"
set -u

echo "== Installing the exact package versions in requirements-cluster.txt (first time: about 10 minutes)"
python -m pip install --quiet --disable-pip-version-check --requirement "$ENSF_CODE/requirements-cluster.txt"
python -m pip check --disable-pip-version-check

echo "== Adding the W&B trainers to nnU-Net (it only finds trainers inside its own folder)"
VARIANTS="$(python -c 'import os, nnunetv2; print(os.path.join(nnunetv2.__path__[0], "training", "nnUNetTrainer", "variants"))')"
cp "$ENSF_CODE/nnunet/nnUNetTrainer_WandB.py" "$VARIANTS/"
python - "$ENSF_CODE" <<'EOF'
import os, platform, sys
from importlib.metadata import version
import torch, nnunetv2
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
sys.path.insert(0, sys.argv[1] + "/scripts")
import common
trainer = common.load_config()["training"]["trainer"].strip()
print(f"Python {platform.python_version()} | PyTorch {torch.__version__} (CUDA {torch.version.cuda}) | "
      f"nnU-Net {version('nnunetv2')} | W&B {version('wandb')} | numpy {version('numpy')}")
for t in (trainer, "nnUNetTrainer_1epoch_WandB"):
    if recursive_find_python_class(os.path.join(nnunetv2.__path__[0], "training", "nnUNetTrainer"), t,
                                   "nnunetv2.training.nnUNetTrainer") is None:
        sys.exit(f"nnU-Net trainer not found: {t}")
print(f"Trainers found: {trainer} (study), nnUNetTrainer_1epoch_WandB (test)")
EOF

echo "== Synthetic test"
if [ -n "${SLURM_JOB_ID:-}" ] && [ -d "/scratch/$SLURM_JOB_ID" ]; then
    WORK="/scratch/$SLURM_JOB_ID/synthetic"            # ARC deletes this job folder later on its own
else
    WORK="$ENSF_ROOT/tmp/synthetic-$(date +%Y%m%d-%H%M%S)"
fi
bash "$ENSF_CODE/tests/run-synthetic-test.sh" "$WORK"

echo
echo "SETUP OK $(date)"
