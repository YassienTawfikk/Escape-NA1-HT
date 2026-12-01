#!/bin/bash
# Puts src/nnunet/nnUNetTrainer_SpotFirst.py (spot-first patch sampling, exploratory) into the venv's nnU-Net, next to the
# W&B trainers it builds on, the way src/nnunet/install.sh installs those. Runs src/nnunet/install.sh first.
# Run by studies/spot-first-sampling/slurm/10-spotfirst-checks.sbatch and studies/spot-first-sampling/slurm/11-train-spotfirst.sbatch, so the installed trainer always
# matches this code. Safe when several jobs start at once: the file is replaced only if it changed, in one step.
# Usage, with the venv active:   bash src/nnunet/install-spotfirst.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$HERE/install.sh"
SRC="$HERE/nnUNetTrainer_SpotFirst.py"
DEST_DIR="$(python -c 'import os, nnunetv2; print(os.path.join(nnunetv2.__path__[0], "training", "nnUNetTrainer", "variants"))')"
DEST="$DEST_DIR/nnUNetTrainer_SpotFirst.py"
if cmp -s "$SRC" "$DEST"; then
    echo "Spot-first trainers already installed in nnU-Net"
else
    TMP="$(mktemp "$DEST_DIR/.nnUNetTrainer_SpotFirst.XXXXXX")"
    cp "$SRC" "$TMP"
    mv -f "$TMP" "$DEST"
    echo "Spot-first trainers installed in nnU-Net: $DEST"
fi
python - <<'EOF'
import os, sys, nnunetv2
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
folder = os.path.join(nnunetv2.__path__[0], "training", "nnUNetTrainer")
for name in ("nnUNetTrainer_250epochs_WandB_SpotFirst", "nnUNetTrainer_1epoch_WandB_SpotFirst"):
    if recursive_find_python_class(folder, name, "nnunetv2.training.nnUNetTrainer") is None:
        sys.exit(f"nnU-Net cannot find the trainer {name}")
# the study's trainer must still be the W&B module's own class
study = recursive_find_python_class(folder, "nnUNetTrainer_250epochs_WandB", "nnunetv2.training.nnUNetTrainer")
if study is None or study.__module__ != "nnunetv2.training.nnUNetTrainer.variants.nnUNetTrainer_WandB":
    sys.exit("nnU-Net's search for the study's trainer no longer finds nnUNetTrainer_WandB.py")
print("nnU-Net finds nnUNetTrainer_250epochs_WandB_SpotFirst and nnUNetTrainer_1epoch_WandB_SpotFirst; "
      "the study's trainer is unchanged")
EOF
