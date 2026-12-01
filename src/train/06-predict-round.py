"""Step 6 - Predict one round's test cases with the model trained in that round (on the cluster).

Each model (Mixed, CT, MRI) is trained once per round. Round k's model never saw Round k's test cases: they are
only in splits/<dataset>/test_cases.json, never in the splits_final.json that training used (checked here again).
This script loads that model's final checkpoint and writes one prediction per test case, on the grid of the
exported scan.

Usage (after 'source code/config/arc.env' and activating the venv; the Slurm scripts do both):
    python 06-predict-round.py --model Mixed --round 1 [--device cuda] [--workers 4]

Writes $ENSF_PREDICTIONS/<model>/round_<k>/<case>.nii.gz and cases.json (what was predicted, with which model).
"""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import os
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # common.py
import common as C


def env_folder(var, default=None):
    value = os.environ.get(var) or default
    if not value:
        sys.exit(f"{var} is not set. Run 'source code/config/arc.env' first (the Slurm scripts do this).")
    return Path(value).expanduser().resolve()


def main():
    ap = argparse.ArgumentParser(description="Step 6: predict one round's test cases")
    ap.add_argument("--model", required=True, choices=["Mixed", "CT", "MRI"])
    ap.add_argument("--round", required=True, type=int)
    ap.add_argument("--trainer", default=None, help="default: [training] trainer in config/study.ini")
    ap.add_argument("--checkpoint", default=None, help="default: [training] checkpoint in config/study.ini")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or 2),
                    help="processes for reading and writing scans (default: the job's CPUs)")
    ap.add_argument("--results-name", default=None, help="folder name under predictions/ (default: the model)")
    args = ap.parse_args()

    cfg = C.load_config()
    dataset = cfg["nnunet"][args.model.lower()].strip()
    trainer = args.trainer or cfg["training"]["trainer"].strip()
    configuration = cfg["training"]["nnunet_configuration"].strip()
    checkpoint = args.checkpoint or cfg["training"]["checkpoint"].strip()
    raw = env_folder("nnUNet_raw")
    pre = env_folder("nnUNet_preprocessed")
    results = env_folder("nnUNet_results")
    inputs = env_folder("ENSF_INPUTS", str(raw.parent))
    predictions = env_folder("ENSF_PREDICTIONS", str(results.parent / "predictions"))

    tests = json.loads((inputs / "splits" / dataset / "test_cases.json").read_text(encoding="utf-8"))
    entry = next((t for t in tests if t["round"] == args.round), None)
    if entry is None:
        sys.exit(f"{dataset}: no Round {args.round} in test_cases.json")
    fold, cases = entry["nnunet_fold"], entry["test"]
    used = json.loads((pre / dataset / "splits_final.json").read_text(encoding="utf-8"))[fold]
    seen = set(used["train"]) | set(used["val"])
    if seen & set(cases):
        sys.exit(f"{dataset} Round {args.round}: test cases were in the training split: {sorted(seen & set(cases))[:5]}")
    model_dir = results / dataset / f"{trainer}__nnUNetPlans__{configuration}"
    if not (model_dir / f"fold_{fold}" / checkpoint).is_file():
        sys.exit(f"Trained model not found: {model_dir / f'fold_{fold}' / checkpoint}")

    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.utilities.utils import get_filenames_of_train_images_and_targets

    files = get_filenames_of_train_images_and_targets(str(raw / dataset))
    out = predictions / (args.results_name or args.model) / f"round_{args.round}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{args.model}, Round {args.round} (nnU-Net fold {fold}): {len(cases)} test cases; "
          f"model {model_dir.name}/fold_{fold}/{checkpoint}; device {args.device}", flush=True)
    t = time.time()
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                                device=torch.device(args.device), verbose=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(model_dir), use_folds=(fold,), checkpoint_name=checkpoint)
    workers = max(1, args.workers)
    predictor.predict_from_files([files[c]["images"] for c in cases], [str(out / c) for c in cases],
                                 save_probabilities=False, overwrite=True,
                                 num_processes_preprocessing=workers, num_processes_segmentation_export=workers)
    missing = [c for c in cases if not (out / f"{c}.nii.gz").is_file()]
    if missing:
        sys.exit(f"Missing predictions: {missing}")
    info = {"model": args.model, "dataset": dataset, "round": args.round, "nnunet_fold": fold,
            "trainer": trainer, "configuration": configuration, "checkpoint": checkpoint, "device": args.device,
            "seconds": round(time.time() - t), "cases": cases}
    (out / "cases.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(cases)} predictions to {out} in {info['seconds']} s")


if __name__ == "__main__":
    main()
