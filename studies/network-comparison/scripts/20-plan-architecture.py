"""Step 20 - Plan a larger nnU-Net network WITHOUT preprocessing again (on the cluster, CPU; exploratory).

For a network whose plans reuse data that is already preprocessed: by default nnU-Net's Residual Encoder U-Net,
size XL (planner nnUNetPlannerResEncXL, planned for 40 GB of GPU memory, plans nnUNetResEncUNetXLPlans). For
3d_fullres the ResEnc plans keep nnU-Net's default data folder name, nnUNetPlans_3d_fullres, and that folder is
already in the variant folder (improve/nnUNet_preprocessed): made by step 11 for ResEnc L, checked equal to the
study's by step 17.

Why not step 11 (studies/resencl-fold1/scripts/11-plan-variant.py)? It runs nnUNetv2_plan_and_preprocess, and nnU-Net 2.5.1's preprocessor
deletes the data folder before filling it again (DefaultPreprocessor.run: shutil.rmtree). That would rebuild the
data the ResEnc L and spot-first models were trained on. This step only plans: nnUNetv2_plan_experiment.

In order:
  1. Refuses the study's folder: nnUNet_preprocessed must differ from ENSF_STUDY_PREPROCESSED
     (studies/network-comparison/slurm/13-plan-resenc-xl.sbatch sets both).
  2. Checks what planning needs and what training will reuse, all already in the variant folder: the study's
     dataset fingerprint (so the plans come from the same measurements), our rounds (splits_final.json is the
     exported file), and one preprocessed file per case of the study, in the study's data folder name.
  3. Notes every file of the variant's dataset folder (name, size, time; the small files' contents).
  4. Runs nnU-Net:   nnUNetv2_plan_experiment -d <id> -pl <planner>
     Skipped when the plans file is already there (--force plans again; refused once a training with these plans
     has started, unless --force).
  5. Checks the result: only the new plans file was added (nnU-Net also rewrites dataset.json, with the same
     contents); no preprocessed file changed; the rounds are unchanged; the new plans read the same data folder and
     ask for the same preprocessing as the study's plans (voxel size, no second normalization, resampling,
     preprocessor, axis order), so reusing the data is right.
  6. Writes '<network> Plans Report.md' (numbers only) in $ENSF_RESULTS: network, patch, batch and the other plan
     settings, next to the study's plans and, if it is there, ResEnc L; and every plan setting used in training,
     other than the network itself, that differs from the study's.

Usage (after 'source code/config/arc.env' and activating the venv; studies/network-comparison/slurm/13-plan-resenc-xl.sbatch does both):
    python 20-plan-architecture.py [--model Mixed] [--planner nnUNetPlannerResEncXL] [--report <file>] [--force]
"""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))   # common.py
import common as C

PLANNERS = {"nnUNetPlannerResEncM": ("nnUNetResEncUNetMPlans", "ResEnc M"),
            "nnUNetPlannerResEncL": ("nnUNetResEncUNetLPlans", "ResEnc L"),
            "nnUNetPlannerResEncXL": ("nnUNetResEncUNetXLPlans", "ResEnc XL")}
STUDY_PLANS = "nnUNetPlans"
REFERENCE_PLANS = "nnUNetResEncUNetLPlans"      # shown in the report when it is in the variant folder
# What decides the preprocessed data. All of it must equal the study's, or the data could not be reused.
SAME_IN_CONFIGURATION = ("data_identifier", "preprocessor_name", "spacing", "normalization_schemes",
                         "use_mask_for_norm", "resampling_fn_data", "resampling_fn_data_kwargs",
                         "resampling_fn_seg", "resampling_fn_seg_kwargs")
SAME_IN_PLANS = ("transpose_forward", "transpose_backward", "image_reader_writer")
# Expected to differ (the network and what nnU-Net sizes with it), so not listed as "other differences".
NETWORK_SETTINGS = ("architecture", "patch_size", "batch_size")


def env_folder(var):
    value = os.environ.get(var)
    if not value:
        sys.exit(f"{var} is not set. Use studies/network-comparison/slurm/13-plan-resenc-xl.sbatch, which sets it.")
    return Path(value).expanduser().resolve()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def snapshot(folder):
    """Every file under a folder: (size, modification time), plus the SHA-256 of the files directly in it."""
    files = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            st = p.stat()
            small = p.parent == folder
            files[str(p.relative_to(folder))] = (st.st_size, st.st_mtime_ns,
                                                 hashlib.sha256(p.read_bytes()).hexdigest() if small else None)
    return files


def changes(before, after, allowed_new, same_content_ok):
    """What differs between two snapshots, apart from the files planning may add or rewrite."""
    out = []
    for name in sorted(set(before) | set(after)):
        b, a = before.get(name), after.get(name)
        if b == a:
            continue
        if b is None:
            if name not in allowed_new:
                out.append(f"new file: {name}")
        elif a is None:
            out.append(f"file removed: {name}")
        elif name in allowed_new:
            continue                                   # the plans file itself, planned again with --force
        elif name in same_content_ok and b[2] is not None and b[2] == a[2]:
            continue                                   # rewritten with the same contents
        else:
            out.append(f"file changed: {name}")
    return out


def describe(plans, configuration):
    """The facts of one configuration of a plans file, for the report."""
    conf = plans["configurations"][configuration]
    arch = conf.get("architecture", {})
    kw = arch.get("arch_kwargs", {})
    blocks = kw.get("n_blocks_per_stage") or kw.get("n_conv_per_stage")
    patch, spacing = conf["patch_size"], conf["spacing"]
    voxels = 1
    for x in patch:
        voxels *= int(x)
    return {"network": arch.get("network_class_name", "?").split(".")[-1],
            "patch": " x ".join(str(x) for x in patch),
            "patch_mm": " x ".join(f"{p * s:.0f}" for p, s in zip(patch, spacing)),
            "patch_voxels": voxels, "batch": conf["batch_size"],
            "spacing": " x ".join(f"{x:.3g}" for x in spacing), "levels": kw.get("n_stages"),
            "features": ", ".join(str(x) for x in kw.get("features_per_stage", [])),
            "encoder": ", ".join(str(x) for x in (blocks or [])),
            "decoder": ", ".join(str(x) for x in kw.get("n_conv_per_stage_decoder", [])),
            "pooling": ", ".join("x".join(str(x) for x in s) for s in kw.get("strides", [])),
            "batch_dice": {True: "all patches of a batch together", False: "each patch on its own"}.get(
                conf.get("batch_dice"), str(conf.get("batch_dice"))),
            "normalization": ", ".join(conf.get("normalization_schemes", [])),
            "data": conf["data_identifier"]}


def main():
    ap = argparse.ArgumentParser(description="Step 20: plan a larger network without preprocessing again")
    ap.add_argument("--model", default="Mixed", choices=["Mixed", "CT", "MRI"])
    ap.add_argument("--planner", default="nnUNetPlannerResEncXL", choices=sorted(PLANNERS))
    ap.add_argument("--report", default=None, help="default: $ENSF_RESULTS/<network> Plans Report.md")
    ap.add_argument("--force", action="store_true", help="plan again although the plans file is already there")
    args = ap.parse_args()

    cfg = C.load_config()
    dataset = cfg["nnunet"][args.model.lower()].strip()
    configuration = cfg["training"]["nnunet_configuration"].strip()
    dataset_id = int(re.match(r"Dataset(\d+)_", dataset).group(1))
    plans_name, label = PLANNERS[args.planner]
    pre, study_pre, inputs = env_folder("nnUNet_preprocessed"), env_folder("ENSF_STUDY_PREPROCESSED"), env_folder("ENSF_INPUTS")
    report = Path(args.report).expanduser().resolve() if args.report else env_folder("ENSF_RESULTS") / f"{label} Plans Report.md"
    folder, study_folder = pre / dataset, study_pre / dataset
    plans_file = folder / f"{plans_name}.json"

    # 1. never the study's folder
    if pre == study_pre:
        sys.exit(f"nnUNet_preprocessed is the study's folder ({pre}); the variant must use its own")

    # 2. what planning needs and what training will reuse
    for name, src in (("dataset_fingerprint.json", study_folder / "dataset_fingerprint.json"),
                      ("splits_final.json", inputs / "splits" / dataset / "splits_final.json")):
        if not src.is_file():
            sys.exit(f"Not found: {src}")
        if not (folder / name).is_file() or (folder / name).read_bytes() != src.read_bytes():
            sys.exit(f"{folder / name} is missing or differs from {src}; the variant folder is made by step 11 "
                     "(studies/resencl-fold1/slurm/07-plan-variant.sbatch), which ran for ResEnc L")
    study_plans = load(study_folder / f"{STUDY_PLANS}.json")
    study_conf = study_plans["configurations"][configuration]
    data_dir = folder / study_conf["data_identifier"]
    expected = sorted(p.name[:-4] for p in (study_folder / study_conf["data_identifier"]).glob("*.pkl"))
    got = {ext: sorted(p.name[:-4] for p in data_dir.glob(f"*.{ext}")) for ext in ("npz", "pkl")}
    if not expected or not got["npz"] == got["pkl"] == expected:
        sys.exit(f"{data_dir}: {len(got['npz'])} .npz and {len(got['pkl'])} .pkl files, but the study has "
                 f"{len(expected)} preprocessed cases; nothing was planned")
    n_cases = len(expected)
    print(f"{dataset}: fingerprint and rounds are the study's; {n_cases} preprocessed cases in {data_dir}", flush=True)

    # 3. and 4. plan, unless already planned
    before = snapshot(folder)
    results = os.environ.get("nnUNet_results")
    started = sorted(p.name for p in (Path(results) / dataset).glob(f"*__{plans_name}__*")) if results else []
    if plans_file.is_file() and not args.force:
        planned = False
        print(f"{plans_file.name} is already there; not planned again (--force plans again)", flush=True)
    else:
        if started and not args.force:
            sys.exit(f"Training with {plans_name} has already started ({', '.join(started)} in {results}); "
                     "nothing was done (--force plans again)")
        exe = shutil.which("nnUNetv2_plan_experiment") or sys.exit("nnUNetv2_plan_experiment not found: activate the venv")
        cmd = [exe, "-d", str(dataset_id), "-pl", args.planner]
        print("Running: " + " ".join(["nnUNetv2_plan_experiment"] + cmd[1:]), flush=True)
        run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if run.returncode != 0:              # nnU-Net prints every configuration in full: shown only on failure
            print(run.stdout)
            sys.exit(f"nnU-Net planning failed (exit code {run.returncode})")
        print("\n".join(l for l in run.stdout.splitlines() if l.startswith(("Plans were saved", "Dropping"))), flush=True)
        planned = True
    if not plans_file.is_file():
        sys.exit(f"{plans_file} was not written")

    # 5. check the result
    problems = changes(before, snapshot(folder), allowed_new={plans_file.name}, same_content_ok={"dataset.json"})
    if (folder / "splits_final.json").read_bytes() != (inputs / "splits" / dataset / "splits_final.json").read_bytes():
        problems.append("splits_final.json is no longer the exported file")
    plans = load(plans_file)
    conf = plans["configurations"][configuration]
    if conf["normalization_schemes"] != ["NoNormalization"]:
        problems.append(f"nnU-Net would normalize again ({conf['normalization_schemes']}); expected NoNormalization")
    for key in SAME_IN_CONFIGURATION:
        if conf.get(key) != study_conf.get(key):
            problems.append(f"{configuration}: {key} is {conf.get(key)!r}, the study's is {study_conf.get(key)!r}")
    for key in SAME_IN_PLANS:
        if plans.get(key) != study_plans.get(key):
            problems.append(f"{key} is {plans.get(key)!r}, the study's is {study_plans.get(key)!r}")
    if problems:
        sys.exit(f"{plans_name}: {len(problems)} problem(s); do not train with these plans:\n  - " + "\n  - ".join(problems))
    print(f"{plans_name}: reads {conf['data_identifier']} with the study's preprocessing settings; no preprocessed "
          "file was changed", flush=True)

    # 6. report
    columns = [(f"Study ({STUDY_PLANS})", study_plans)]
    if plans_name != REFERENCE_PLANS and (folder / f"{REFERENCE_PLANS}.json").is_file():
        columns.append((f"ResEnc L ({REFERENCE_PLANS})", load(folder / f"{REFERENCE_PLANS}.json")))
    columns.append((f"{label} ({plans_name})", plans))
    facts = [describe(p, configuration) for _, p in columns]
    base = facts[0]["patch_voxels"]
    rows = [("Network", "network"), ("Patch (voxels, z x y x x)", "patch"), ("Patch (mm, z x y x x)", "patch_mm"),
            ("Patch voxels, relative to the study's", None), ("Batch size", "batch"), ("Voxel size (mm)", "spacing"),
            ("Levels", "levels"), ("Features per level", "features"),
            ("Encoder blocks (or convolutions) per level", "encoder"), ("Decoder convolutions per level", "decoder"),
            ("Downsampling per level (z x y x x)", "pooling"), ("Dice part of the loss, computed over", "batch_dice"),
            ("Normalization by nnU-Net", "normalization"), ("Preprocessed data folder", "data")]
    L = [f"# {label} Plans Report", "",
         "Generated by `studies/network-comparison/scripts/20-plan-architecture.py`. Numbers and settings only (no Case IDs). Exploratory.", "",
         f"- {dataset}, configuration `{configuration}`, planner `{args.planner}`"
         + (" (planned by this run)." if planned else " (plans file already there; read, not planned again)."),
         f"- Planning only: nothing was preprocessed. The plans read the data already in `{data_dir.name}` "
         f"({n_cases} cases, the same cases as the study's); no file in it was changed.",
         "- Checked equal to the study's plans: " + ", ".join(SAME_IN_CONFIGURATION + SAME_IN_PLANS) + ".", "",
         "| | " + " | ".join(name for name, _ in columns) + " |", "|---|" + "---|" * len(columns)]
    for text, key in rows:
        cells = [f"{f['patch_voxels'] / base:.2f}x" for f in facts] if key is None else [str(f[key]) for f in facts]
        L.append(f"| {text} | " + " | ".join(cells) + " |")
    other = sorted(k for k in set(conf) | set(study_conf)
                   if k not in NETWORK_SETTINGS and k not in SAME_IN_CONFIGURATION and conf.get(k) != study_conf.get(k))
    L += ["", f"## Other settings of `{configuration}` that differ from the study's plans", "",
          "Apart from the network, the patch and the batch size."
          + (" None." if not other else ""), ""]
    if other:
        L += ["| Setting | Study | " + label + " |", "|---|---|---|"]
        L += [f"| `{k}` | `{json.dumps(study_conf.get(k))}` | `{json.dumps(conf.get(k))}` |" for k in other]
        L.append("")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[8:]))
    print(f"Wrote {report}")


if __name__ == "__main__":
    main()
