"""Step 13 - Predict one round's test cases with a model variant trained by step 12 (on the cluster).

As step 6 (src/train/06-predict-round.py), with the variant's plans: the same test cases and checks, and the same
nnU-Net settings (tiles overlapping by half, Gaussian weighting, mirroring); only the model differs.

Usage (after 'source code/config/arc.env' and activating the venv; studies/resencl-fold1/slurm/08-train-variant.sbatch does both):
    python 13-predict-variant.py --round 1 [--model Mixed] [--plans nnUNetResEncUNetLPlans]
                                 [--results-name Mixed-ResEncL] [--trainer ...] [--checkpoint ...] [--device cuda]

Writes $ENSF_PREDICTIONS/<results name>/round_<k>/<case>.nii.gz and cases.json (what was predicted, with which
model). Step 7 (src/evaluate/07-evaluate.py) scores that folder as an extra run of <model>. ENSF_PREDICTIONS must not be
the study's folder (ENSF_STUDY_PREDICTIONS): the study's evaluation would then read the variant as a retraining of
the study's model. Predictions already made with the same model are kept.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import os
import re
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # common.py
import common as C

MODELS = ("Mixed", "CT", "MRI")
DEFAULT_PLANS = "nnUNetResEncUNetLPlans"


def short_name(plans):
    """'nnUNetResEncUNetLPlans' -> 'ResEncL', for run and folder names."""
    return re.sub(r"Plans$", "", re.sub(r"^nnUNet", "", plans)).replace("UNet", "") or plans


def env_folder(var):
    value = os.environ.get(var)
    if not value:
        sys.exit(f"{var} is not set. Use studies/resencl-fold1/slurm/08-train-variant.sbatch, which sets it.")
    return Path(value).expanduser().resolve()


def main():
    ap = argparse.ArgumentParser(description="Step 13: predict one round's test cases with a model variant")
    ap.add_argument("--model", default="Mixed", choices=MODELS)
    ap.add_argument("--round", required=True, type=int)
    ap.add_argument("--plans", default=DEFAULT_PLANS, help="the variant's plans (default: %(default)s)")
    ap.add_argument("--results-name", default=None,
                    help="folder name under predictions/ (default: <model>-<variant>, e.g. Mixed-ResEncL)")
    ap.add_argument("--trainer", default=None, help="default: [training] trainer in config/study.ini")
    ap.add_argument("--checkpoint", default=None, help="default: [training] checkpoint in config/study.ini")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or 2),
                    help="processes for reading and writing scans (default: the job's CPUs)")
    args = ap.parse_args()

    cfg = C.load_config()
    dataset = cfg["nnunet"][args.model.lower()].strip()
    trainer = args.trainer or cfg["training"]["trainer"].strip()
    configuration = cfg["training"]["nnunet_configuration"].strip()
    checkpoint = args.checkpoint or cfg["training"]["checkpoint"].strip()
    name = args.results_name or f"{args.model}-{short_name(args.plans)}"
    if "-" not in name or name.split("-")[0] != args.model:
        sys.exit(f"--results-name must be <model>-<name>, e.g. {args.model}-ResEncL "
                 f"(step 7 reads it as an extra run of {args.model})")
    raw, pre, results = env_folder("nnUNet_raw"), env_folder("nnUNet_preprocessed"), env_folder("nnUNet_results")
    inputs, predictions = env_folder("ENSF_INPUTS"), env_folder("ENSF_PREDICTIONS")
    if predictions == env_folder("ENSF_STUDY_PREDICTIONS"):
        sys.exit(f"ENSF_PREDICTIONS is the study's folder ({predictions}); the variant's predictions need their own")

    tests = json.loads((inputs / "splits" / dataset / "test_cases.json").read_text(encoding="utf-8"))
    entry = next((t for t in tests if t["round"] == args.round), None)
    if entry is None:
        sys.exit(f"{dataset}: no Round {args.round} in test_cases.json")
    fold, cases = entry["nnunet_fold"], entry["test"]
    used = json.loads((pre / dataset / "splits_final.json").read_text(encoding="utf-8"))[fold]
    seen = set(used["train"]) | set(used["val"])
    if seen & set(cases):
        sys.exit(f"{dataset} Round {args.round}: {len(seen & set(cases))} test cases were in the training split")
    model_dir = results / dataset / f"{trainer}__{args.plans}__{configuration}"
    if not (model_dir / f"fold_{fold}" / checkpoint).is_file():
        sys.exit(f"Trained model not found: {model_dir / f'fold_{fold}' / checkpoint}")

    out = predictions / name / f"round_{args.round}"
    made = {"trainer": trainer, "plans": args.plans, "configuration": configuration, "checkpoint": checkpoint}
    if (out / "cases.json").is_file():
        old = json.loads((out / "cases.json").read_text(encoding="utf-8"))
        if {k: old.get(k) for k in made} == made and sorted(old.get("cases") or []) == sorted(cases):
            print(f"Predictions already there: {out}")
            return
        sys.exit(f"{out} holds predictions of another model ({', '.join(str(old.get(k)) for k in made)}); "
                 "choose another --results-name")

    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.utilities.utils import get_filenames_of_train_images_and_targets

    files = get_filenames_of_train_images_and_targets(str(raw / dataset))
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
        sys.exit(f"{len(missing)} of {len(cases)} predictions are missing")
    info = {"model": args.model, "dataset": dataset, "round": args.round, "nnunet_fold": fold, **made,
            "device": args.device, "seconds": round(time.time() - t), "cases": cases}
    (out / "cases.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(cases)} predictions to {out} in {info['seconds']} s")


if __name__ == "__main__":
    main()
