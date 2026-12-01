"""Step 4 - nnU-Net planning and preprocessing, on the cluster (run by preprocessing/slurm/01-preprocess.sbatch on ARC).

Needs the folders from config/arc.env (nnUNet_raw, nnUNet_preprocessed, nnUNet_results, ENSF_INPUTS) and, in
ENSF_INPUTS, a copy of '04 - nnU-Net Inputs' (nnUNet_raw, splits, Export Log.csv).

  1. Checks the copy: every image and mask in Export Log.csv is there with the same MD5 (nothing lost or damaged
     on the way) and nothing extra; in every round the train / validation / test lists do not overlap and
     together hold every case; every case is tested exactly once.
  2. Runs nnU-Net's own planning and preprocessing for the three datasets (Mixed, CT, MRI), 3d_fullres only:
         nnUNetv2_plan_and_preprocess -d 801 802 803 -c 3d_fullres --verify_dataset_integrity --clean -np N -npfp N
     nnU-Net looks at each dataset, picks its voxel size, patch size and network, and resamples every case.
  3. Puts our rounds in place: copies splits/<dataset>/splits_final.json into nnUNet_preprocessed/<dataset>/, so
     nnU-Net fold k-1 trains only on Round k's train cases. Round k's test cases are not in that file.
  4. Checks the result (one preprocessed file per case; nnU-Net did not normalize again) and writes
     nnUNet_preprocessed/Preprocessing Report.md: what nnU-Net chose for each model.

Refuses to run once training has started (nnUNet_results holds one of these datasets): new plans would no longer
match the trained models.

Usage:
    python 04-preprocess-nnunet.py [--workers 8]
"""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))   # common.py
import common as C

MODELS = ("Mixed", "CT", "MRI")
KEEP = {"Mixed": ("CT", "MRI"), "CT": ("CT",), "MRI": ("MRI",)}
REPORT = "Preprocessing Report.md"


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def folder(var, default=None):
    value = os.environ.get(var) or default
    if not value:
        sys.exit(f"{var} is not set. Run 'source code/config/arc.env' first (the Slurm scripts do this).")
    p = Path(value).expanduser().resolve()
    if " " in str(p):
        sys.exit(f"{var} must not contain spaces: {p}")
    return p


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dataset_id(name):
    """'Dataset801_HTMixed' -> 801"""
    return int(name.split("_")[0][len("Dataset"):])


def default_workers():
    return int(os.environ.get("SLURM_CPUS_PER_TASK") or 0) or min(8, os.cpu_count() or 1)


# ---------------------------------------------------------------- 1. check the copied inputs
def check_inputs(inputs, raw, names, n_folds, workers):
    log_path = inputs / "Export Log.csv"
    if not log_path.is_file():
        sys.exit(f"Not found: {log_path} (copy all of '04 - nnU-Net Inputs' into {inputs})")
    log = C.read_csv(log_path)
    modality = {r["Case ID"]: r["Modality"] for r in log}
    files = [(inputs / r[f], r[m]) for r in log for f, m in (("Image File", "Image MD5"), ("Mask File", "Mask MD5"))]

    def intact(item):
        path, md5 = item
        return path.is_file() and C.md5_file(path) == md5

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        good = list(ex.map(intact, files))
    bad = [p.relative_to(inputs).as_posix() for (p, _), g in zip(files, good) if not g]
    if bad:
        sys.exit(f"{len(bad)} of {len(files)} files are missing or differ from Export Log.csv; copy the inputs again. "
                 f"First ones: {bad[:5]}")
    mixed = raw / names["Mixed"]
    listed = {p.resolve() for p, _ in files}
    present = {p.resolve() for d in ("imagesTr", "labelsTr") for p in (mixed / d).glob("*.nii.gz")}
    if present != listed:
        sys.exit(f"{names['Mixed']}: imagesTr/labelsTr do not hold exactly the files in Export Log.csv "
                 f"(extra: {sorted(p.name for p in present - listed)[:5]})")

    cases = {}
    for model, name in names.items():
        dj = load(raw / name / "dataset.json")
        if "dataset" in dj:
            ids = sorted(dj["dataset"])
        else:
            ids = sorted(p.name[:-len("_0000.nii.gz")] for p in (raw / name / "imagesTr").glob("*_0000.nii.gz"))
        expected = sorted(c for c, m in modality.items() if m in KEEP[model])
        if ids != expected or dj.get("numTraining") != len(ids):
            sys.exit(f"{name}: dataset.json does not hold the {len(expected)} {model} cases of Export Log.csv")
        if dj.get("channel_names") != {"0": "noNorm"}:
            sys.exit(f"{name}: channel_names must be noNorm (the export already standardized the scans)")
        splits = load(inputs / "splits" / name / "splits_final.json")
        tests = load(inputs / "splits" / name / "test_cases.json")
        if len(splits) != n_folds or len(tests) != n_folds:
            sys.exit(f"{name}: expected {n_folds} rounds in splits_final.json and test_cases.json")
        tested = []
        for k, (sp, te) in enumerate(zip(splits, tests)):
            tr, va, ts = set(sp["train"]), set(sp["val"]), set(te["test"])
            clean = (te["round"] == k + 1 and te["nnunet_fold"] == k and tr and va and ts
                     and not tr & va and not ts & (tr | va) and tr | va | ts == set(ids))
            if not clean:
                sys.exit(f"{name}: Round {k + 1} is not a clean train / validation / test split")
            tested += te["test"]
        if sorted(tested) != ids:
            sys.exit(f"{name}: not every case is tested exactly once")
        cases[model] = ids
    return log, cases


# ---------------------------------------------------------------- 2. nnU-Net
def run_nnunet(names, configuration, workers):
    exe = shutil.which("nnUNetv2_plan_and_preprocess")
    if not exe:
        sys.exit("nnUNetv2_plan_and_preprocess not found: activate the Python environment (venv) first")
    cmd = [exe, "-d", *[str(dataset_id(n)) for n in names.values()], "-c", configuration,
           "--verify_dataset_integrity", "--clean", "-np", str(workers), "-npfp", str(workers)]
    say("    " + " ".join(["nnUNetv2_plan_and_preprocess"] + cmd[1:]))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        sys.exit(f"nnU-Net planning/preprocessing failed (exit code {result.returncode}); see the messages above")


# ---------------------------------------------------------------- 3. our rounds
def install_splits(inputs, pre, names):
    for name in names.values():
        src = inputs / "splits" / name / "splits_final.json"
        dst = pre / name / "splits_final.json"
        if not dst.parent.is_dir():
            sys.exit(f"nnU-Net did not create {dst.parent}")
        shutil.copyfile(src, dst)
        if dst.read_bytes() != src.read_bytes():
            sys.exit(f"Copy check failed: {dst}")


# ---------------------------------------------------------------- 4. check and report
def check_outputs(pre, names, cases, configuration):
    info = {}
    for model, name in names.items():
        plans = load(pre / name / "nnUNetPlans.json")
        conf = plans["configurations"][configuration]
        data = pre / name / conf["data_identifier"]
        ids = cases[model]
        npz = sorted(p.name[:-4] for p in data.glob("*.npz"))
        pkl = sorted(p.name[:-4] for p in data.glob("*.pkl"))
        gt = sorted(p.name[:-7] for p in (pre / name / "gt_segmentations").glob("*.nii.gz"))
        if not npz == pkl == gt == ids:
            sys.exit(f"{name}: preprocessed cases do not match the dataset ({len(npz)} .npz, {len(pkl)} .pkl, "
                     f"{len(gt)} masks for {len(ids)} cases)")
        if conf["normalization_schemes"] != ["NoNormalization"]:
            sys.exit(f"{name}: nnU-Net would normalize again ({conf['normalization_schemes']}); expected NoNormalization")
        info[model] = {"name": name, "n": len(ids), "plans": plans, "conf": conf,
                       "fingerprint": load(pre / name / "dataset_fingerprint.json"),
                       "splits": load(pre / name / "splits_final.json"),
                       "bytes": sum(p.stat().st_size for p in data.iterdir() if p.is_file())}
    return info


def code_version():
    h = hashlib.sha256()
    for p in sorted(list((C.CODE_ROOT / "config").glob("*")) + C.step_scripts()):
        h.update(p.relative_to(C.CODE_ROOT).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    text = f"code fingerprint {h.hexdigest()[:12]}"
    try:
        git = lambda *a: subprocess.run(["git", "-C", str(C.CODE_ROOT), *a], capture_output=True, text=True,
                                        check=True).stdout.strip()
        changes = git("status", "--porcelain", "--untracked-files=no")
        text = f"git {git('rev-parse', '--short=12', 'HEAD')}{' with local changes' if changes else ''}, " + text
    except Exception:
        pass
    return text


def x(values, digits=3):
    return " x ".join(f"{v:.{digits}g}" for v in values)


def write_report(pre, info, n_files, configuration, workers, minutes):
    L = ["# Preprocessing Report", "",
         "Generated by `preprocessing/scripts/04-preprocess-nnunet.py`. Do not edit by hand.", "",
         f"- When: {time.strftime('%Y-%m-%d %H:%M %Z')} on {platform.node()}"
         + (f" (Slurm job {os.environ['SLURM_JOB_ID']})" if os.environ.get("SLURM_JOB_ID") else ""),
         f"- Software: nnU-Net {version('nnunetv2')}, PyTorch {version('torch')}, Python {platform.python_version()}; {code_version()}",
         f"- {workers} processes; nnU-Net took {minutes:.0f} min.", "",
         f"## What nnU-Net chose ({configuration})", "",
         "Sizes are given as slices x rows x columns (nnU-Net's order: the first number is the direction between slices).", "",
         "| | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]

    def row(label, f):
        L.append(f"| {label} | " + " | ".join(f(info[m]) for m in MODELS) + " |")

    row("nnU-Net dataset", lambda i: f"`{i['name']}`")
    row("Cases", lambda i: str(i["n"]))
    row("Voxel size used for training (mm)", lambda i: x(i["conf"]["spacing"]))
    row("Typical scan after resampling (voxels, median)", lambda i: x(i["conf"]["median_image_size_in_voxels"], 4))
    row("Patch: the piece of scan the network sees at once (voxels)", lambda i: x(i["conf"]["patch_size"], 4))
    row("Patch (mm)", lambda i: x([p * s for p, s in zip(i["conf"]["patch_size"], i["conf"]["spacing"])]))
    row("Patches per training step (batch size)", lambda i: str(i["conf"]["batch_size"]))
    row("Network depth (stages) and widths",
        lambda i: f"{i['conf']['architecture']['arch_kwargs']['n_stages']} "
                  f"({i['conf']['architecture']['arch_kwargs']['features_per_stage'][0]} to "
                  f"{i['conf']['architecture']['arch_kwargs']['features_per_stage'][-1]} features)")
    row("Normalization by nnU-Net", lambda i: "none (the export standardized)" if i["conf"]["normalization_schemes"] == ["NoNormalization"] else str(i["conf"]["normalization_schemes"]))
    row("Share of scan kept by nnU-Net's crop (median)", lambda i: f"{i['fingerprint']['median_relative_size_after_cropping']:.2f}")
    row("Disk used (preprocessed)", lambda i: f"{i['bytes'] / 1e9:.1f} GB" if i["bytes"] >= 1e8 else f"{i['bytes'] / 1e6:.0f} MB")

    L += ["", "## Our rounds, in place for training", "",
          "`splits_final.json` was copied into each dataset folder (identical to the exported file). nnU-Net fold *k-1* = Round *k*. "
          "Test cases are not in it; they are only in `splits/<dataset>/test_cases.json`.", "",
          "| Round | nnU-Net fold | " + " | ".join(f"{m}: train / validation" for m in MODELS) + " |",
          "|---|---|" + "---|" * len(MODELS)]
    for k in range(len(info["Mixed"]["splits"])):
        L.append(f"| {k + 1} | {k} | " + " | ".join(
            f"{len(info[m]['splits'][k]['train'])} / {len(info[m]['splits'][k]['val'])}" for m in MODELS) + " |")
    L += ["", "## Checks", "",
          f"- All {n_files} copied files have the MD5 recorded in `Export Log.csv`; no extra files.",
          "- Every round: train, validation and test do not overlap and together hold every case; every case is tested exactly once.",
          "- nnU-Net's own dataset check passed (`--verify_dataset_integrity`).",
          "- One preprocessed file and one reference mask per case in each dataset; nnU-Net does not normalize again.", ""]
    path = pre / REPORT
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    return path


def main():
    ap = argparse.ArgumentParser(description="Step 4: nnU-Net planning and preprocessing (cluster)")
    ap.add_argument("--workers", type=int, default=default_workers(), help="processes (default: the job's CPUs)")
    ap.add_argument("--force", action="store_true",
                    help="run even though training has started (then every model must be trained again)")
    args = ap.parse_args()
    raw, pre, res = folder("nnUNet_raw"), folder("nnUNet_preprocessed"), folder("nnUNet_results")
    inputs = folder("ENSF_INPUTS", str(raw.parent))
    cfg = C.load_config()
    names = {m: cfg["nnunet"][m.lower()].strip() for m in MODELS}
    configuration = cfg["training"]["nnunet_configuration"].strip()
    n_folds = cfg.getint("folds", "n_folds")

    trained = [n for n in names.values() if (res / n).is_dir() and any((res / n).iterdir())]
    if trained and not args.force:
        sys.exit(f"Training has already started for {trained} (in {res}). Preprocessing again would change the plans "
                 "under the trained models, so nothing was done.")

    say(f"1/4 Checking the copied inputs in {inputs}")
    log, cases = check_inputs(inputs, raw, names, n_folds, args.workers)
    say(f"    {2 * len(log)} files intact; rounds clean for " + ", ".join(f"{m} ({len(cases[m])} cases)" for m in MODELS))

    say(f"2/4 nnU-Net planning and preprocessing with {args.workers} processes (the long part)")
    pre.mkdir(parents=True, exist_ok=True)
    t = time.time()
    run_nnunet(names, configuration, args.workers)
    minutes = (time.time() - t) / 60

    say("3/4 Putting our rounds in place (splits_final.json)")
    install_splits(inputs, pre, names)

    say("4/4 Checking the result and writing the report")
    info = check_outputs(pre, names, cases, configuration)
    path = write_report(pre, info, 2 * len(log), configuration, args.workers, minutes)
    print()
    print(path.read_text(encoding="utf-8"))
    say(f"PREPROCESSING DONE: report in {path}")


if __name__ == "__main__":
    main()
