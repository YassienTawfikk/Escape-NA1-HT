#!/bin/bash
# Smoke test of planning without preprocessing (studies/network-comparison/scripts/20-plan-architecture.py) on synthetic data (no patient data):
#   fake project -> folds (step 2) -> export (step 3) -> copy -> nnU-Net planning and preprocessing (step 4)
#   -> a variant folder like improve/nnUNet_preprocessed -> step 20 for ResEnc L (standing for the plans step 11
#   made on the real data), then for ResEnc XL, then XL again (must not plan twice) -> step 20 must refuse the
#   study's folder and a variant folder with a preprocessed file missing -> checks: no file of the variant folder
#   changed apart from the two new plans files, the report is there, and nnU-Net builds the XL network from the
#   plans and runs one patch through it.
# No training: on the small synthetic scans the XL planner picks a batch of 60 patches, far too slow on CPUs. The
# training path (steps 12 and 13 with other plans) is the one the ResEnc L run used; the GPU pilot
# (studies/network-comparison/slurm/14-pilot-architecture.sbatch) is the first training with the XL plans.
# Usage, with the Python environment active:
#   bash studies/network-comparison/tests/run-plan-only-smoke-test.sh <new empty folder, no spaces in its path>
set -euo pipefail

WORK="${1:?usage: bash studies/network-comparison/tests/run-plan-only-smoke-test.sh <new empty folder>}"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CPUS="${SLURM_CPUS_PER_TASK:-2}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
if [ -n "$(ls -A "$WORK")" ]; then echo "Not empty: $WORK"; exit 1; fi
case "$WORK" in *" "*) echo "The folder path must not contain spaces: $WORK"; exit 1 ;; esac

# Every path points into the test folder, never at real data.
export ESCAPE_PROJECT="$WORK/project"
export ESCAPE_CURATED="$WORK/no-curated"
export ESCAPE_EXPORT_CACHE="$WORK/export-cache.json"
export ENSF_INPUTS="$WORK/inputs"
export ENSF_PREDICTIONS="$WORK/predictions"
export nnUNet_raw="$ENSF_INPUTS/nnUNet_raw"
export nnUNet_preprocessed="$WORK/nnUNet_preprocessed"
export nnUNet_results="$WORK/nnUNet_results"
MIXED="$(python - "$CODE" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/src")
import common
print(common.load_config()["nnunet"]["mixed"].strip())
PY
)"

step() { echo; echo "=== $(date +%H:%M:%S) $*"; }
checksums() { (cd "$1" && find . -type f ! -name 'nnUNetResEncUNet*Plans.json' -exec md5sum {} + | sort -k2); }
start=$(date +%s)

step "1/6 Synthetic project, folds, export, copy (as the setup job's test)"
python "$CODE/src/tests/make-synthetic-project.py" "$ESCAPE_PROJECT"
python "$CODE/preprocessing/scripts/02-make-folds.py"
python "$CODE/preprocessing/scripts/03-export-nnunet.py" --workers "$CPUS"
cp -r "$ESCAPE_PROJECT/04 - nnU-Net Inputs" "$ENSF_INPUTS"

step "2/6 nnU-Net planning and preprocessing (step 4): the 'study' folder"
python "$CODE/preprocessing/scripts/04-preprocess-nnunet.py" --workers "$CPUS"

step "3/6 A variant folder like improve/nnUNet_preprocessed: the study's data, fingerprint, rounds and plans"
export ENSF_STUDY_PREPROCESSED="$nnUNet_preprocessed"
export nnUNet_preprocessed="$WORK/improve/nnUNet_preprocessed"
export nnUNet_results="$WORK/improve/nnUNet_results"
export ENSF_RESULTS="$WORK/improve/results-architectures"
mkdir -p "$nnUNet_preprocessed"
cp -r "$ENSF_STUDY_PREPROCESSED/$MIXED" "$nnUNet_preprocessed/"
checksums "$nnUNet_preprocessed" > "$WORK/before.md5"

step "4/6 Step 20: ResEnc L (standing for step 11's plans), then ResEnc XL, then XL again"
python "$CODE/studies/network-comparison/scripts/20-plan-architecture.py" --model Mixed --planner nnUNetPlannerResEncL
python "$CODE/studies/network-comparison/scripts/20-plan-architecture.py" --model Mixed --planner nnUNetPlannerResEncXL
python "$CODE/studies/network-comparison/scripts/20-plan-architecture.py" --model Mixed --planner nnUNetPlannerResEncXL | grep "not planned again"

step "5/6 Step 20 must refuse the study's folder, and a variant folder with a preprocessed file missing"
if nnUNet_preprocessed="$ENSF_STUDY_PREPROCESSED" python "$CODE/studies/network-comparison/scripts/20-plan-architecture.py" --model Mixed \
        > "$WORK/refused-1.txt" 2>&1; then
    echo "Step 20 planned in the study's folder"; exit 1
fi
grep "study's folder" "$WORK/refused-1.txt"
BROKEN="$WORK/broken/nnUNet_preprocessed"
mkdir -p "$BROKEN"
cp -r "$nnUNet_preprocessed/$MIXED" "$BROKEN/"
rm "$BROKEN/$MIXED/nnUNetResEncUNetXLPlans.json"
rm "$(ls "$BROKEN/$MIXED/nnUNetPlans_3d_fullres/"*.npz | head -n 1)"
if nnUNet_preprocessed="$BROKEN" python "$CODE/studies/network-comparison/scripts/20-plan-architecture.py" --model Mixed \
        > "$WORK/refused-2.txt" 2>&1; then
    echo "Step 20 planned although a preprocessed file is missing"; exit 1
fi
grep "nothing was planned" "$WORK/refused-2.txt"
[ ! -e "$BROKEN/$MIXED/nnUNetResEncUNetXLPlans.json" ] || { echo "Step 20 wrote plans before refusing"; exit 1; }

step "6/6 Checks"
checksums "$nnUNet_preprocessed" > "$WORK/after.md5"
cmp "$WORK/before.md5" "$WORK/after.md5"
cmp "$nnUNet_preprocessed/$MIXED/splits_final.json" "$ENSF_INPUTS/splits/$MIXED/splits_final.json"
python - "$nnUNet_preprocessed/$MIXED" "$ENSF_RESULTS/ResEnc XL Plans Report.md" <<'PY'
import json, sys
from pathlib import Path
import torch
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
folder, report = Path(sys.argv[1]), Path(sys.argv[2])
study = json.loads((folder / "nnUNetPlans.json").read_text())["configurations"]["3d_fullres"]
xl = json.loads((folder / "nnUNetResEncUNetXLPlans.json").read_text())["configurations"]["3d_fullres"]
assert xl["data_identifier"] == study["data_identifier"] == "nnUNetPlans_3d_fullres", "XL does not reuse the data"
assert xl["architecture"]["network_class_name"].endswith("ResidualEncoderUNet"), "XL is not a ResEnc U-Net"
text = report.read_text(encoding="utf-8")
patch = " x ".join(str(x) for x in xl["patch_size"])
assert "ResEnc XL (nnUNetResEncUNetXLPlans)" in text and patch in text, "the report lacks the XL plans"
assert "ResEnc L (nnUNetResEncUNetLPlans)" in text, "the report lacks the ResEnc L column"
cm = PlansManager(str(folder / "nnUNetResEncUNetXLPlans.json")).get_configuration("3d_fullres")
net = get_network_from_plans(cm.network_arch_class_name, cm.network_arch_init_kwargs,
                             cm.network_arch_init_kwargs_req_import, 1, 2, allow_init=True)
net.decoder.deep_supervision = True          # as nnUNetTrainer.set_deep_supervision_enabled does for training
with torch.no_grad():
    out = net(torch.zeros(1, 1, *cm.patch_size))
levels = cm.network_arch_init_kwargs["n_stages"]
assert len(out) == levels - 1, f"{len(out)} deep-supervision outputs for {levels} levels"
assert tuple(out[0].shape) == (1, 2, *cm.patch_size), f"output shape {tuple(out[0].shape)}"
print(f"No file of the variant folder changed; the report holds the plans; nnU-Net builds the XL network "
      f"({levels} levels) and one {patch} patch gives {len(out)} outputs, the first at full size")
PY

echo
echo "PLAN-ONLY SMOKE TEST PASSED in $(( ($(date +%s) - start) / 60 )) min (files in $WORK)"
