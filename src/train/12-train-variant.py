"""Step 12 - Train one model variant for one round with nnU-Net (on the cluster, on one GPU), in its own folders.

The variant was planned by step 11 (studies/resencl-fold1/scripts/11-plan-variant.py): by default nnU-Net's Residual Encoder U-Net, size L
(plans nnUNetResEncUNetLPlans). Everything else is the study's: the same trainer (250 epochs), data, rounds and
settings, so a change in Dice comes from the network. The study's folders are only read.

Usage (after 'source code/config/arc.env' and activating the venv; studies/resencl-fold1/slurm/08-train-variant.sbatch does both and
points nnU-Net at the variant's folders):
    python 12-train-variant.py --round 1 [--model Mixed] [--plans nnUNetResEncUNetLPlans] [--trainer ...] [--device cuda]

In order:
  1. Refuses the study's folders: nnUNet_preprocessed and nnUNet_results must differ from ENSF_STUDY_PREPROCESSED
     and ENSF_STUDY_MODELS (the job script sets all four).
  2. Checks, as step 5 does, that nnU-Net will train on our rounds (the variant's splits_final.json is the exported
     file; none of Round k's test cases is in its train or validation lists), and that step 11's plans and
     preprocessed files are there for every training case.
  3. On a GPU, checks that torch.compile works on this node (step 5's test); if not, trains without it.
  4. Runs nnU-Net:   nnUNetv2_train <dataset> 3d_fullres <k-1> -tr <trainer> -p <plans> --c
     --c continues from the last saved checkpoint (saved every 50 epochs), so a run stopped by the 24-hour limit
     goes on where it stopped when it is submitted again. A finished run is skipped.
  5. Prints the epoch times and adds one line per job to <fold folder>/ensf_runs.jsonl (as step 5).

W&B: the run is named <model>-round<k>-<variant> (e.g. Mixed-round1-ResEncL), in group "improve", unless
WANDB_NAME / WANDB_RUN_GROUP are already set.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # common.py
import common as C

MODELS = ("Mixed", "CT", "MRI")
DEFAULT_PLANS = "nnUNetResEncUNetLPlans"


def sibling(filename):
    """Another step's script, as a module (its name starts with a number, so it cannot be imported by name)."""
    spec = importlib.util.spec_from_file_location("step" + filename[:2], C.step_path(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STEP5 = sibling("05-train-round.py")     # step 5's torch.compile test, GPU name and epoch times


def short_name(plans):
    """'nnUNetResEncUNetLPlans' -> 'ResEncL', for run and folder names."""
    return re.sub(r"Plans$", "", re.sub(r"^nnUNet", "", plans)).replace("UNet", "") or plans


def env_folder(var):
    value = os.environ.get(var)
    if not value:
        sys.exit(f"{var} is not set. Use studies/resencl-fold1/slurm/08-train-variant.sbatch, which sets it.")
    return Path(value).expanduser().resolve()


def main():
    ap = argparse.ArgumentParser(description="Step 12: train one model variant for one round")
    ap.add_argument("--model", default="Mixed", choices=MODELS)
    ap.add_argument("--round", required=True, type=int)
    ap.add_argument("--plans", default=DEFAULT_PLANS, help="plans made by step 11 (default: %(default)s)")
    ap.add_argument("--trainer", default=None, help="default: [training] trainer in config/study.ini")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    cfg = C.load_config()
    dataset = cfg["nnunet"][args.model.lower()].strip()
    trainer = args.trainer or cfg["training"]["trainer"].strip()
    configuration = cfg["training"]["nnunet_configuration"].strip()
    n_folds = cfg.getint("folds", "n_folds")
    if not 1 <= args.round <= n_folds:
        sys.exit(f"--round must be 1 to {n_folds}")
    pre, results, inputs = env_folder("nnUNet_preprocessed"), env_folder("nnUNet_results"), env_folder("ENSF_INPUTS")
    fold = args.round - 1

    # 1. never the study's folders
    for var, study_var in (("nnUNet_preprocessed", "ENSF_STUDY_PREPROCESSED"), ("nnUNet_results", "ENSF_STUDY_MODELS")):
        if env_folder(var) == env_folder(study_var):
            sys.exit(f"{var} is the study's folder ({env_folder(var)}); the variant must use its own")

    # 2. our rounds, the plans and the preprocessed files
    ours = inputs / "splits" / dataset / "splits_final.json"
    used = pre / dataset / "splits_final.json"
    if not used.is_file() or used.read_bytes() != ours.read_bytes():
        sys.exit(f"{used} is missing or is not the exported file; run step 11 (studies/resencl-fold1/slurm/07-plan-variant.sbatch) first")
    split = json.loads(used.read_text(encoding="utf-8"))[fold]
    tests = json.loads((inputs / "splits" / dataset / "test_cases.json").read_text(encoding="utf-8"))
    test = next(t for t in tests if t["round"] == args.round)["test"]
    if set(test) & (set(split["train"]) | set(split["val"])):
        sys.exit(f"{dataset} Round {args.round}: test cases are in the training split; stopping")
    plans_file = pre / dataset / f"{args.plans}.json"
    if not plans_file.is_file():
        sys.exit(f"{plans_file} not found; run step 11 (studies/resencl-fold1/slurm/07-plan-variant.sbatch) first")
    conf = json.loads(plans_file.read_text(encoding="utf-8"))["configurations"][configuration]
    data = pre / dataset / conf["data_identifier"]
    lacking = [c for c in split["train"] + split["val"] if not (data / f"{c}.pkl").is_file()]
    if lacking:
        sys.exit(f"{data}: {len(lacking)} training cases have no preprocessed file; run step 11 again")

    fold_dir = results / dataset / f"{trainer}__{args.plans}__{configuration}" / f"fold_{fold}"
    if (fold_dir / "checkpoint_final.pth").is_file() and (fold_dir / "validation" / "summary.json").is_file():
        print(f"{args.model}, Round {args.round}, {args.plans}: already finished ({fold_dir}). Nothing to do.")
        return

    env = os.environ.copy()
    env.setdefault("WANDB_NAME", f"{args.model}-round{args.round}-{short_name(args.plans)}")
    env.setdefault("WANDB_RUN_GROUP", "improve")
    continued = any((fold_dir / f).is_file() for f in ("checkpoint_final.pth", "checkpoint_latest.pth", "checkpoint_best.pth"))
    record = {"model": args.model, "round": args.round, "dataset": dataset, "nnunet_fold": fold, "trainer": trainer,
              "plans": args.plans, "device": args.device, "host": platform.node(),
              "slurm_job": os.environ.get("SLURM_JOB_ID"),
              "gpu": STEP5.gpu_name() if args.device == "cuda" else "none", "continued": continued,
              "start": time.strftime("%Y-%m-%d %H:%M:%S")}
    network = conf["architecture"]["network_class_name"].split(".")[-1]
    patch = " x ".join(str(x) for x in conf["patch_size"])
    print(f"{args.model}, Round {args.round} = nnU-Net fold {fold} of {dataset}: {len(split['train'])} train / "
          f"{len(split['val'])} validation cases; trainer {trainer}; plans {args.plans} ({network}, patch {patch}, "
          f"batch {conf['batch_size']}); {'continuing from the last checkpoint' if continued else 'new training'}",
          flush=True)
    if args.device == "cuda":
        print(f"GPU: {record['gpu']}", flush=True)

    # 3. torch.compile
    if args.device == "cuda" and "nnUNet_compile" not in env:
        ok, why = STEP5.compile_works()
        record["torch_compile"] = ok
        if ok:
            print("torch.compile works on this node", flush=True)
        else:
            env["nnUNet_compile"] = "f"
            print(f"torch.compile does not work on this node ({why}); training without it", flush=True)

    # 4. nnU-Net
    exe = shutil.which("nnUNetv2_train") or sys.exit("nnUNetv2_train not found: activate the venv first")
    cmd = [exe, dataset, configuration, str(fold), "-tr", trainer, "-p", args.plans, "--c", "-device", args.device]
    print("Running: " + " ".join(["nnUNetv2_train"] + cmd[1:]), flush=True)
    t = time.time()
    rc = subprocess.run(cmd, env=env).returncode

    # 5. summary
    record.update(end=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t), exit_code=rc)
    times = STEP5.epoch_times(fold_dir)
    print()
    print(f"nnU-Net finished with exit code {rc} after {record['seconds'] / 60:.0f} min")
    if times:
        later = times[1:] or times
        mean = sum(later) / len(later)
        record.update(epochs_logged=len(times), first_epoch_s=round(times[0], 1), epoch_mean_s=round(mean, 1))
        n = STEP5.epochs_in(trainer)
        print(f"Epochs logged: {len(times)}; first epoch {times[0]:.0f} s (includes start-up), "
              f"the others {mean:.0f} s on average")
        print(f"Estimated time for {n} epochs: {n * mean / 3600:.1f} h (plus start-up and the final validation)")
    fold_dir.mkdir(parents=True, exist_ok=True)
    with open(fold_dir / "ensf_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    sys.exit(rc)


if __name__ == "__main__":
    main()
