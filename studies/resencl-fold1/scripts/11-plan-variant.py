"""Step 11 - Plan and preprocess a model variant (on the cluster, CPU), in its own folder.

The variant is a larger nnU-Net network, by default the Residual Encoder U-Net, size L (nnUNetPlannerResEncL):
residual blocks in the encoder, planned for 24 GB of GPU memory. Only the Mixed dataset is planned, into a separate
nnUNet_preprocessed folder; the study's folders are only read.
In order:
  1. Refuses to write into the study's nnUNet_preprocessed (studies/resencl-fold1/slurm/07-plan-variant.sbatch points nnUNet_preprocessed
     at $ENSF_ROOT/improve/nnUNet_preprocessed and names the study's folder in ENSF_STUDY_PREPROCESSED).
  2. Copies into the variant folder the study's dataset fingerprint (so nnU-Net does not measure the dataset again)
     and our rounds (inputs/splits/<dataset>/splits_final.json), checking them against what is already there.
  3. Runs nnU-Net:   nnUNetv2_plan_and_preprocess -d <id> -pl <planner> -c 3d_fullres -np N -npfp N
  4. Checks the result: the rounds are unchanged, nnU-Net does not normalize again, and the variant folder holds one
     preprocessed file per case, the same cases as the study's. (For 3d_fullres the ResEnc plans keep nnU-Net's
     default data folder name, nnUNetPlans_3d_fullres: the preprocessing is the same, only the network differs.
     Here that folder is the variant's own copy, made by this run.)
  5. Writes 'Variant Plans Report.md' in the variant folder: patch size, batch size, voxel size, levels, features
     and blocks per level of the variant, next to the study's plans.

Usage (after 'source code/config/arc.env' and activating the venv; the Slurm script does both):
    python 11-plan-variant.py [--model Mixed] [--planner nnUNetPlannerResEncL] [--workers 8] [--force]
Refuses to run once a training with these plans has started (in the variant's nnUNet_results): planning again
would rebuild the data under it. --force runs anyway.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))   # common.py
import common as C

PLANS_OF = {"nnUNetPlannerResEncM": "nnUNetResEncUNetMPlans", "nnUNetPlannerResEncL": "nnUNetResEncUNetLPlans",
            "nnUNetPlannerResEncXL": "nnUNetResEncUNetXLPlans"}


def env_folder(var):
    value = os.environ.get(var)
    if not value:
        sys.exit(f"{var} is not set. Use studies/resencl-fold1/slurm/07-plan-variant.sbatch, which sets it.")
    return Path(value).expanduser().resolve()


def describe(plans_file, configuration):
    """The facts of one configuration of a plans file, for the report."""
    plans = json.loads(plans_file.read_text(encoding="utf-8"))
    conf = plans["configurations"][configuration]
    arch = conf.get("architecture", {})
    kw = arch.get("arch_kwargs", {})
    blocks = kw.get("n_blocks_per_stage") or kw.get("n_conv_per_stage")
    return {"network": arch.get("network_class_name", "?").split(".")[-1],
            "patch": " x ".join(str(x) for x in conf["patch_size"]), "batch": conf["batch_size"],
            "spacing": " x ".join(f"{x:.3g}" for x in conf["spacing"]), "levels": kw.get("n_stages"),
            "features": ", ".join(str(x) for x in kw.get("features_per_stage", [])),
            "encoder": ", ".join(str(x) for x in (blocks or [])),
            "decoder": ", ".join(str(x) for x in kw.get("n_conv_per_stage_decoder", [])),
            "normalization": ", ".join(conf.get("normalization_schemes", []))}


def main():
    ap = argparse.ArgumentParser(description="Step 11: plan and preprocess a model variant")
    ap.add_argument("--model", default="Mixed", choices=["Mixed", "CT", "MRI"])
    ap.add_argument("--planner", default="nnUNetPlannerResEncL", choices=sorted(PLANS_OF))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or 8))
    ap.add_argument("--force", action="store_true", help="plan again although a training with these plans has started")
    args = ap.parse_args()

    cfg = C.load_config()
    dataset = cfg["nnunet"][args.model.lower()].strip()
    configuration = cfg["training"]["nnunet_configuration"].strip()
    dataset_id = int(re.match(r"Dataset(\d+)_", dataset).group(1))
    plans_name = PLANS_OF[args.planner]
    pre = env_folder("nnUNet_preprocessed")
    study_pre = env_folder("ENSF_STUDY_PREPROCESSED")
    inputs = env_folder("ENSF_INPUTS")

    # 1. never the study's folder
    if pre == study_pre:
        sys.exit(f"nnUNet_preprocessed is the study's folder ({pre}); the variant must go to its own folder")
    results = os.environ.get("nnUNet_results")
    started = sorted(p.name for p in (Path(results) / dataset).glob(f"*__{plans_name}__*")) if results else []
    if started and not args.force:
        sys.exit(f"Training with {plans_name} has already started ({', '.join(started)} in {results}); planning "
                 "again would rebuild the data under it, so nothing was done (--force runs anyway)")

    # 2. the fingerprint and our rounds
    (pre / dataset).mkdir(parents=True, exist_ok=True)
    for src, name in ((study_pre / dataset / "dataset_fingerprint.json", "dataset_fingerprint.json"),
                      (inputs / "splits" / dataset / "splits_final.json", "splits_final.json")):
        dst = pre / dataset / name
        if not src.is_file():
            sys.exit(f"Not found: {src}")
        if dst.is_file() and dst.read_bytes() != src.read_bytes():
            sys.exit(f"{dst} differs from {src}; remove the variant folder and plan again")
        if not dst.is_file():
            shutil.copyfile(src, dst)
    print(f"{dataset}: fingerprint and rounds copied into {pre / dataset}", flush=True)

    # 3. nnU-Net
    exe = shutil.which("nnUNetv2_plan_and_preprocess") or sys.exit("nnUNetv2_plan_and_preprocess not found: activate the venv")
    cmd = [exe, "-d", str(dataset_id), "-pl", args.planner, "-c", configuration,
           "-np", str(args.workers), "-npfp", str(args.workers)]
    print("Running: " + " ".join(["nnUNetv2_plan_and_preprocess"] + cmd[1:]), flush=True)
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        sys.exit(f"nnU-Net planning or preprocessing failed (exit code {rc})")

    # 4. check the result
    if (pre / dataset / "splits_final.json").read_bytes() != (inputs / "splits" / dataset / "splits_final.json").read_bytes():
        sys.exit("splits_final.json changed during planning; stopping")
    conf = json.loads((pre / dataset / f"{plans_name}.json").read_text(encoding="utf-8"))["configurations"][configuration]
    if conf["normalization_schemes"] != ["NoNormalization"]:
        sys.exit(f"{plans_name}: nnU-Net would normalize again ({conf['normalization_schemes']}); expected NoNormalization")
    study_conf = json.loads((study_pre / dataset / "nnUNetPlans.json").read_text(encoding="utf-8"))["configurations"][configuration]
    expected = sorted(p.name[:-4] for p in (study_pre / dataset / study_conf["data_identifier"]).glob("*.pkl"))
    data_dir = pre / dataset / conf["data_identifier"]
    got = {ext: sorted(p.name[:-4] for p in data_dir.glob(f"*.{ext}")) for ext in ("npz", "pkl")}
    if not expected or not got["npz"] == got["pkl"] == expected:
        sys.exit(f"{data_dir}: {len(got['npz'])} .npz and {len(got['pkl'])} .pkl files, but the study has "
                 f"{len(expected)} preprocessed cases")
    n_cases = len(expected)

    # 5. report
    var = describe(pre / dataset / f"{plans_name}.json", configuration)
    old = describe(study_pre / dataset / "nnUNetPlans.json", configuration)
    rows = [("Network", "network"), ("Patch (voxels, z x y x x)", "patch"), ("Batch size", "batch"),
            ("Voxel size (mm)", "spacing"), ("Levels", "levels"), ("Features per level", "features"),
            ("Encoder blocks (or convolutions) per level", "encoder"), ("Decoder convolutions per level", "decoder"),
            ("Normalization", "normalization")]
    lines = [f"# Variant Plans Report: {plans_name}", "",
             f"{dataset}, configuration {configuration}, planned with {args.planner}; {n_cases} cases preprocessed "
             f"into {data_dir.name}.", "",
             f"| | Study (nnUNetPlans) | Variant ({plans_name}) |", "|---|---|---|"]
    lines += [f"| {label} | {old[key]} | {var[key]} |" for label, key in rows]
    lines += ["", f"Same voxel size and normalization as the study: "
                  f"{'yes' if (old['spacing'], old['normalization']) == (var['spacing'], var['normalization']) else 'NO'}."]
    (pre / "Variant Plans Report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[4:]))
    print(f"Wrote {pre / 'Variant Plans Report.md'}")


if __name__ == "__main__":
    main()
