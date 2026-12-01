#!/bin/bash
# Puts src/nnunet/nnUNetTrainer_WandB.py into the venv's nnU-Net, the only place where nnU-Net looks for trainers.
# Run by the setup job and by every training job, so the installed trainer always matches this code.
# Safe when several jobs start at once: the file is replaced only if it changed, and in one step (rename).
# Usage, with the venv active:   bash src/nnunet/install.sh
set -euo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/nnUNetTrainer_WandB.py"
DEST_DIR="$(python -c 'import os, nnunetv2; print(os.path.join(nnunetv2.__path__[0], "training", "nnUNetTrainer", "variants"))')"
DEST="$DEST_DIR/nnUNetTrainer_WandB.py"
if cmp -s "$SRC" "$DEST"; then
    echo "W&B trainers already installed in nnU-Net"
else
    TMP="$(mktemp "$DEST_DIR/.nnUNetTrainer_WandB.XXXXXX")"
    cp "$SRC" "$TMP"
    mv -f "$TMP" "$DEST"
    echo "W&B trainers installed in nnU-Net: $DEST"
fi
