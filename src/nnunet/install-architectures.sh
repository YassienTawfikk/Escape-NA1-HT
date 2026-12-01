#!/bin/bash
# Installs what the other architectures (exploratory) need into the venv, next to the W&B trainers they build on:
#   1. the W&B trainers (src/nnunet/install.sh);
#   2. the packages pinned in requirements-architectures.txt (MONAI, for the Attention U-Net), with --no-deps so no
#      package of requirements-cluster.txt is changed, then "pip check"; skipped when already installed;
#   3. the MedNeXt authors' network files (src/nnunet/third_party/mednext/nnunet_mednext/, copied unchanged from their repository)
#      into the venv's site-packages, as the package nnunet_mednext. Plain files, not a pip package;
#   4. src/nnunet/nnUNetTrainer_AttentionUNet.py and src/nnunet/nnUNetTrainer_MedNeXt.py into
#      nnunetv2/training/nnUNetTrainer/variants/, the only place where nnU-Net looks for trainers;
#   5. checks: nnU-Net finds the new trainers, the study's trainer is still the W&B module's own class, the new
#      trainer files can be imported without MONAI or the MedNeXt files being loaded, and the installed MONAI
#      version and MedNeXt files are the pinned ones.
# Run by studies/network-comparison/slurm/16-attention-unet-checks.sbatch and studies/network-comparison/slurm/17-mednext-checks.sbatch first (the first of them does
# the pip install), then by the pilot and training jobs (studies/network-comparison/slurm/14-pilot-architecture.sbatch,
# studies/network-comparison/slurm/15-train-architecture.sbatch), so the installed files always match this code. Safe when several jobs start
# at once: a file is replaced only if it changed, in one step.
# Usage, with the venv active:   bash src/nnunet/install-architectures.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQUIREMENTS="$HERE/../../requirements-architectures.txt"
bash "$HERE/install.sh"

install_file() {     # install_file <source> <destination>: copies when the destination is missing or differs
    local src="$1" dest="$2" tmp
    if cmp -s "$src" "$dest"; then return 1; fi
    # "|| exit 1": inside an "if", bash does not stop on a failed command by itself
    mkdir -p "$(dirname "$dest")" || exit 1
    tmp="$(mktemp "$(dirname "$dest")/.$(basename "$dest").XXXXXX")" || exit 1
    cp "$src" "$tmp" || exit 1
    mv -f "$tmp" "$dest" || exit 1
    return 0
}

if python - "$REQUIREMENTS" <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version
ok = True
for line in open(sys.argv[1], encoding="utf-8"):
    line = line.split("#")[0].strip()
    if not line:
        continue
    name, _, wanted = line.partition("==")
    try:
        have = version(name)
    except PackageNotFoundError:
        have = None
    if not wanted or have != wanted:
        ok = False
        print(f"{name}: installed {have}, wanted {wanted or '(every line must be name==version)'}")
sys.exit(0 if ok else 1)
PY
then
    echo "Packages of requirements-architectures.txt already installed"
else
    python -m pip install --quiet --disable-pip-version-check --no-deps --requirement "$REQUIREMENTS"
    python -m pip check --disable-pip-version-check
    echo "Packages of requirements-architectures.txt installed"
fi

SITE="$(python -c 'import os, nnunetv2; print(os.path.dirname(nnunetv2.__path__[0]))')"
DEST_DIR="$SITE/nnunetv2/training/nnUNetTrainer/variants"

# The MedNeXt authors' network files. A pip-installed MedNeXt would own the same folder, so it is refused.
if python -c 'from importlib.metadata import version; version("mednextv1")' 2>/dev/null; then
    echo "The pip package mednextv1 is installed in this venv; remove it (pip uninstall mednextv1): the MedNeXt"
    echo "trainer uses the network files in src/nnunet/third_party/mednext/ and nothing else of that package."
    exit 1
fi
changed=0
for f in __init__.py network_architecture/__init__.py network_architecture/mednextv1/__init__.py \
         network_architecture/mednextv1/blocks.py network_architecture/mednextv1/MedNextV1.py \
         network_architecture/mednextv1/create_mednext_v1.py; do
    if install_file "$HERE/third_party/mednext/nnunet_mednext/$f" "$SITE/nnunet_mednext/$f"; then changed=1; fi
done
if [ "$changed" = 1 ]; then
    echo "MedNeXt network files installed: $SITE/nnunet_mednext"
else
    echo "MedNeXt network files already installed"
fi

for name in AttentionUNet MedNeXt; do
    if install_file "$HERE/nnUNetTrainer_$name.py" "$DEST_DIR/nnUNetTrainer_$name.py"; then
        echo "$name trainers installed in nnU-Net: $DEST_DIR/nnUNetTrainer_$name.py"
    else
        echo "$name trainers already installed in nnU-Net"
    fi
done

python - <<'PY'
import os, sys, nnunetv2
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
folder = os.path.join(nnunetv2.__path__[0], "training", "nnUNetTrainer")
# the study's trainer must still be the W&B module's own class; the search imports the new files on its way
study = recursive_find_python_class(folder, "nnUNetTrainer_250epochs_WandB", "nnunetv2.training.nnUNetTrainer")
if study is None or study.__module__ != "nnunetv2.training.nnUNetTrainer.variants.nnUNetTrainer_WandB":
    sys.exit("nnU-Net's search for the study's trainer no longer finds nnUNetTrainer_WandB.py")
loaded = [m for m in sys.modules if m.split(".")[0] in ("monai", "nnunet_mednext")]
if loaded:
    sys.exit(f"Searching for the study's trainer loaded {loaded[0]}; the new trainer files must import their "
             "networks only when they build one")
trainers = {"nnUNetTrainer_AttentionUNet": ("nnUNetTrainer_250epochs_WandB_AttentionUNet",
                                            "nnUNetTrainer_5epochs_WandB_AttentionUNet",
                                            "nnUNetTrainer_1epoch_WandB_AttentionUNet"),
            "nnUNetTrainer_MedNeXt": ("nnUNetTrainer_250epochs_WandB_MedNeXtLk3",
                                      "nnUNetTrainer_5epochs_WandB_MedNeXtLk3",
                                      "nnUNetTrainer_1epoch_WandB_MedNeXtLk3Smoke")}
for module, names in trainers.items():
    for name in names:
        found = recursive_find_python_class(folder, name, "nnunetv2.training.nnUNetTrainer")
        if found is None or found.__module__ != f"nnunetv2.training.nnUNetTrainer.variants.{module}":
            sys.exit(f"nnU-Net cannot find the trainer {name}")
    sys.modules[found.__module__].check_versions()
    print(f"nnU-Net finds {', '.join(names)}")
print("The study's trainer is unchanged; MONAI and the MedNeXt files are the pinned ones and are loaded only to "
      "build a network")
PY
