"""Step 5 - Train one model for one round with nnU-Net (on the cluster, on one GPU).

Usage (after 'source code/config/arc.env' and activating the venv; the Slurm scripts do both):
    python 05-train-round.py --model Mixed --round 1 [--trainer ...] [--device cuda]

In order:
  1. Checks that nnU-Net will train on our rounds: nnUNet_preprocessed/<dataset>/splits_final.json must be the
     exported file (otherwise nnU-Net would make its own random split), and none of Round k's test cases may be in
     its train or validation lists.
  2. On a GPU, checks that torch.compile (nnU-Net's speed-up) works on this node; if not, trains without it. The
     results are the same, only a little slower.
  3. Runs nnU-Net:   nnUNetv2_train <dataset> 3d_fullres <k-1> -tr <trainer> --c
     --c continues from the last saved checkpoint if there is one, so a run stopped by the 24-hour limit goes on
     where it stopped; with none, nnU-Net starts from scratch. A finished run (final checkpoint and validation) is
     skipped.
  4. Prints the epoch times and the estimated time for the study's 250 epochs, and adds one line per job to
     <fold folder>/ensf_runs.jsonl (when, where, which GPU, how long, exit code).

W&B: the run is named <model>-round<k> and grouped by model, unless WANDB_NAME / WANDB_RUN_GROUP are already set.
"""
import sys
sys.dont_write_bytecode = True
import argparse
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

COMPILE_TEST = r"""
import torch
net = torch.nn.Sequential(torch.nn.Conv3d(1, 8, 3, padding=1), torch.nn.InstanceNorm3d(8, affine=True),
                          torch.nn.LeakyReLU(), torch.nn.Conv3d(8, 2, 1)).cuda()
fast = torch.compile(net)
x = torch.randn(2, 1, 16, 32, 32, device="cuda")
with torch.autocast("cuda", dtype=torch.float16):
    y = fast(x)
y.float().mean().backward()
torch.cuda.synchronize()
"""


def env_folder(var, default=None):
    value = os.environ.get(var) or default
    if not value:
        sys.exit(f"{var} is not set. Run 'source code/config/arc.env' first (the Slurm scripts do this).")
    return Path(value).expanduser().resolve()


def epochs_in(trainer):
    """'nnUNetTrainer_250epochs_WandB' -> 250 (nnU-Net's default trainer has 1000)."""
    m = re.search(r"_(\d+)epochs?", trainer)
    return int(m.group(1)) if m else 1000


def gpu_name():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60).stdout.strip()
        return out or "none"
    except Exception:
        return "none"


def compile_works():
    """Runs a tiny torch.compile test in a separate process (a crash there cannot hurt this job)."""
    try:
        r = subprocess.run([sys.executable, "-c", COMPILE_TEST], capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return False, "the test timed out"
    last = (r.stderr.strip().splitlines() or [""])[-1]
    return r.returncode == 0, last


def epoch_times(fold_dir):
    times = []
    for log in sorted(fold_dir.glob("training_log_*.txt")):
        times += [float(t) for t in re.findall(r"Epoch time: ([0-9.]+) s", log.read_text(encoding="utf-8", errors="replace"))]
    return times


def main():
    ap = argparse.ArgumentParser(description="Step 5: train one model for one round")
    ap.add_argument("--model", required=True, choices=["Mixed", "CT", "MRI"])
    ap.add_argument("--round", required=True, type=int)
    ap.add_argument("--trainer", default=None, help="default: [training] trainer in config/study.ini")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    cfg = C.load_config()
    dataset = cfg["nnunet"][args.model.lower()].strip()
    study_trainer = cfg["training"]["trainer"].strip()
    trainer = args.trainer or study_trainer
    configuration = cfg["training"]["nnunet_configuration"].strip()
    raw = env_folder("nnUNet_raw")
    pre = env_folder("nnUNet_preprocessed")
    results = env_folder("nnUNet_results")
    inputs = env_folder("ENSF_INPUTS", str(raw.parent))
    fold = args.round - 1

    # 1. our rounds
    ours = inputs / "splits" / dataset / "splits_final.json"
    used = pre / dataset / "splits_final.json"
    if not used.is_file() or used.read_bytes() != ours.read_bytes():
        sys.exit(f"{used} is missing or is not the exported file; run step 4 (preprocessing/slurm/01-preprocess.sbatch) first")
    split = json.loads(used.read_text(encoding="utf-8"))[fold]
    tests = json.loads((inputs / "splits" / dataset / "test_cases.json").read_text(encoding="utf-8"))
    test = next(t for t in tests if t["round"] == args.round)["test"]
    if set(test) & (set(split["train"]) | set(split["val"])):
        sys.exit(f"{dataset} Round {args.round}: test cases are in the training split; stopping")

    fold_dir = results / dataset / f"{trainer}__nnUNetPlans__{configuration}" / f"fold_{fold}"
    if (fold_dir / "checkpoint_final.pth").is_file() and (fold_dir / "validation" / "summary.json").is_file():
        print(f"{args.model}, Round {args.round}: already finished ({fold_dir}). Nothing to do.")
        return

    env = os.environ.copy()
    env.setdefault("WANDB_NAME", f"{args.model}-round{args.round}")
    env.setdefault("WANDB_RUN_GROUP", args.model)
    continued = any((fold_dir / f).is_file() for f in ("checkpoint_final.pth", "checkpoint_latest.pth", "checkpoint_best.pth"))
    record = {"model": args.model, "round": args.round, "dataset": dataset, "nnunet_fold": fold, "trainer": trainer,
              "device": args.device, "host": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
              "gpu": gpu_name() if args.device == "cuda" else "none", "continued": continued,
              "start": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(f"{args.model}, Round {args.round} = nnU-Net fold {fold} of {dataset}: {len(split['train'])} train / "
          f"{len(split['val'])} validation cases; trainer {trainer}; "
          f"{'continuing from the last checkpoint' if continued else 'new training'}", flush=True)
    if args.device == "cuda":
        print(f"GPU: {record['gpu']}", flush=True)

    # 2. torch.compile
    if args.device == "cuda" and "nnUNet_compile" not in env:
        ok, why = compile_works()
        record["torch_compile"] = ok
        if ok:
            print("torch.compile works on this node", flush=True)
        else:
            env["nnUNet_compile"] = "f"
            print(f"torch.compile does not work on this node ({why}); training without it", flush=True)

    # 3. nnU-Net
    exe = shutil.which("nnUNetv2_train") or sys.exit("nnUNetv2_train not found: activate the venv first")
    cmd = [exe, dataset, configuration, str(fold), "-tr", trainer, "--c", "-device", args.device]
    print("Running: " + " ".join(["nnUNetv2_train"] + cmd[1:]), flush=True)
    t = time.time()
    rc = subprocess.run(cmd, env=env).returncode

    # 4. summary
    record.update(end=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t), exit_code=rc)
    times = epoch_times(fold_dir)
    print()
    print(f"nnU-Net finished with exit code {rc} after {record['seconds'] / 60:.0f} min")
    if times:
        later = times[1:] or times
        mean = sum(later) / len(later)
        record.update(epochs_logged=len(times), first_epoch_s=round(times[0], 1), epoch_mean_s=round(mean, 1))
        n = epochs_in(study_trainer)
        print(f"Epochs logged: {len(times)}; first epoch {times[0]:.0f} s (includes start-up), "
              f"the others {mean:.0f} s on average")
        print(f"Estimated time for the study's {n} epochs: {n * mean / 3600:.1f} h (plus start-up and the final validation)")
    fold_dir.mkdir(parents=True, exist_ok=True)
    with open(fold_dir / "ensf_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    sys.exit(rc)


if __name__ == "__main__":
    main()
