"""Tests of the four 1000-epoch trainers of the exploratory comparison (no patient data, no GPU, no training).

Each 1000-epoch trainer must be its 250-epoch version with only the number of epochs changed (and, for MedNeXt,
the checkpoint interval):
    ResEnc L, ResEnc XL   nnUNetTrainer_1000epochs_WandB                vs nnUNetTrainer_250epochs_WandB
    Attention U-Net       nnUNetTrainer_1000epochs_WandB_AttentionUNet  vs nnUNetTrainer_250epochs_WandB_AttentionUNet
    MedNeXt-L k3          nnUNetTrainer_1000epochs_WandB_MedNeXtLk3     vs nnUNetTrainer_250epochs_WandB_MedNeXtLk3
    MedNeXt-L k3, bf16    nnUNetTrainer_1000epochs_WandB_MedNeXtLk3BF16 vs nnUNetTrainer_250epochs_WandB_MedNeXtLk3BF16
(ResEnc L and XL use nnU-Net's own trainers; their network comes from their plans. Here both are built on the
study's default plans, which is enough to compare the trainers.)
  1. nnU-Net finds the four trainers, each built on nnUNetTrainer_1000epochs_WandB; the installed trainer files are
     the same as the code's.
  2. Next to its 250-epoch version: every plain setting is the same except num_epochs (1000 vs 250) and, for
     MedNeXt, save_every (10 vs 50); the optimizer, its settings and the loss settings are the same; the learning-
     rate schedule is the same apart from its length (1000 vs 250 epochs); the network has the same class and
     parameter count.
  3. MedNeXt saves checkpoint_latest.pth after every 10th epoch (nnU-Net's own on_epoch_end), and not after others.
Usage, with the venv active and after 'bash src/nnunet/install-architectures.sh':
    python studies/network-comparison/tests/thousand-epoch-trainer-tests.py
Ends with "1000-EPOCH TRAINER TESTS PASSED".
"""
import sys
sys.dont_write_bytecode = True
import copy
import os
import tempfile
import time
import traceback
import warnings
from pathlib import Path

CODE = Path(__file__).resolve().parents[3]
WORK = Path(tempfile.mkdtemp(prefix="thousand-epoch-"))
os.environ.update(nnUNet_raw=str(WORK / "raw"), nnUNet_preprocessed=str(WORK / "preprocessed"),
                  nnUNet_results=str(WORK / "results"), WANDB_MODE="disabled")
warnings.filterwarnings("ignore", message=".*use_reentrant.*")
warnings.filterwarnings("ignore", message=".*verbose parameter is deprecated.*")

import numpy as np
import torch
import nnunetv2
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

TRAINER_FOLDER = os.path.join(nnunetv2.__path__[0], "training", "nnUNetTrainer")
PAIRS = [  # (network, 1000-epoch trainer, its 250-epoch version, settings allowed to differ besides num_epochs)
    ("ResEnc L and XL", "nnUNetTrainer_1000epochs_WandB", "nnUNetTrainer_250epochs_WandB", {}),
    ("Attention U-Net", "nnUNetTrainer_1000epochs_WandB_AttentionUNet", "nnUNetTrainer_250epochs_WandB_AttentionUNet", {}),
    ("MedNeXt-L k3", "nnUNetTrainer_1000epochs_WandB_MedNeXtLk3", "nnUNetTrainer_250epochs_WandB_MedNeXtLk3",
     {"save_every": (10, 50)}),
    ("MedNeXt-L k3, bfloat16", "nnUNetTrainer_1000epochs_WandB_MedNeXtLk3BF16",
     "nnUNetTrainer_250epochs_WandB_MedNeXtLk3BF16", {"save_every": (10, 50)}),
]
DATASET_JSON = {"channel_names": {"0": "noNorm"}, "labels": {"background": 0, "bleed": 1}, "numTraining": 344,
                "file_ending": ".nii.gz"}


def find(name):
    cls = recursive_find_python_class(TRAINER_FOLDER, name, "nnunetv2.training.nnUNetTrainer")
    assert cls is not None, f"nnU-Net cannot find {name}: run 'bash src/nnunet/install-architectures.sh' first"
    return cls


def study_plans(patch=(32, 256, 224)):
    """The Mixed model's default plans, 3d_fullres (numbers as in 'ResEnc XL Plans Report.md', column Study)."""
    arch = {"network_class_name": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
            "arch_kwargs": {"n_stages": 6, "features_per_stage": [32, 64, 128, 256, 320, 320],
                            "conv_op": "torch.nn.modules.conv.Conv3d",
                            "kernel_sizes": [[1, 3, 3], [1, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]],
                            "strides": [[1, 1, 1], [1, 2, 2], [1, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
                            "n_conv_per_stage": [2, 2, 2, 2, 2, 2], "n_conv_per_stage_decoder": [2, 2, 2, 2, 2],
                            "conv_bias": True, "norm_op": "torch.nn.modules.instancenorm.InstanceNorm3d",
                            "norm_op_kwargs": {"eps": 1e-05, "affine": True}, "dropout_op": None,
                            "dropout_op_kwargs": None, "nonlin": "torch.nn.LeakyReLU",
                            "nonlin_kwargs": {"inplace": True}},
            "_kw_requires_import": ["conv_op", "norm_op", "dropout_op", "nonlin"]}
    resample = {"order_z": 0, "force_separate_z": None}
    conf = {"data_identifier": "nnUNetPlans_3d_fullres", "preprocessor_name": "DefaultPreprocessor",
            "batch_size": 2, "patch_size": list(patch), "median_image_size_in_voxels": [64.0, 491.0, 491.0],
            "spacing": [2.5, 0.469, 0.469], "normalization_schemes": ["NoNormalization"],
            "use_mask_for_norm": [False], "resampling_fn_data": "resample_data_or_seg_to_shape",
            "resampling_fn_seg": "resample_data_or_seg_to_shape",
            "resampling_fn_data_kwargs": {"is_seg": False, "order": 3, **resample},
            "resampling_fn_seg_kwargs": {"is_seg": True, "order": 1, **resample},
            "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
            "resampling_fn_probabilities_kwargs": {"is_seg": False, "order": 1, **resample},
            "architecture": arch, "batch_dice": True}
    return {"dataset_name": "Dataset801_HTMixed", "plans_name": "nnUNetPlans",
            "original_median_spacing_after_transp": [2.5, 0.469, 0.469],
            "original_median_shape_after_transp": [64, 491, 491], "image_reader_writer": "SimpleITKIO",
            "transpose_forward": [0, 1, 2], "transpose_backward": [0, 1, 2],
            "configurations": {"3d_fullres": conf}, "experiment_planner_used": "ExperimentPlanner",
            "label_manager": "LabelManager",
            "foreground_intensity_properties_per_channel": {"0": {"max": 1.0, "mean": 0.0, "median": 0.0, "min": -1.0,
                                                                  "percentile_00_5": -1.0, "percentile_99_5": 1.0,
                                                                  "std": 1.0}}}


def make_trainer(name, plans):
    trainer = find(name)(plans=copy.deepcopy(plans), configuration="3d_fullres", fold=0,
                         dataset_json=copy.deepcopy(DATASET_JSON), unpack_dataset=False, device=torch.device("cpu"))
    trainer.initialize()
    return trainer


def optimizer_settings(trainer):
    opt = trainer.optimizer
    return {"class": type(opt).__name__, **{k: v for k, v in opt.defaults.items() if k != "params"}}


def loss_settings(trainer):
    loss = getattr(trainer.loss, "loss", trainer.loss)
    dc = getattr(loss.dc, "_orig_mod", loss.dc)
    return {"wrapper": type(trainer.loss).__name__,
            "weights": [float(x) for x in getattr(trainer.loss, "weight_factors", [])],
            "class": type(loss).__name__, "weight_ce": loss.weight_ce, "weight_dice": loss.weight_dice,
            "batch_dice": dc.batch_dice, "do_bg": dc.do_bg, "smooth": dc.smooth}


# ---- 1. found and installed ----

def test_trainers_found_and_installed():
    for _, new, _, _ in PAIRS:
        cls = find(new)
        names = [c.__name__ for c in cls.__mro__]
        assert "nnUNetTrainer_1000epochs_WandB" in names, f"{new} is not built on nnUNetTrainer_1000epochs_WandB"
        assert "nnUNetTrainer_250epochs" not in names, f"{new} is built on the 250-epoch trainer"
    for module in ("nnUNetTrainer_AttentionUNet", "nnUNetTrainer_MedNeXt"):
        installed = Path(sys.modules[f"nnunetv2.training.nnUNetTrainer.variants.{module}"].__file__).read_bytes()
        assert installed == (CODE / "src/nnunet" / f"{module}.py").read_bytes(), f"installed {module}.py is outdated"
    return "nnU-Net finds the four 1000-epoch trainers, each built on nnUNetTrainer_1000epochs_WandB; the installed files are the code's"


# ---- 2. only the length changes ----

def test_only_the_length_changes():
    plain = (int, float, bool, str, type(None))
    paths = {"output_folder_base", "output_folder", "log_file"}
    done = []
    for network, new_name, old_name, allowed in PAIRS:
        new, old = make_trainer(new_name, study_plans()), make_trainer(old_name, study_plans())
        assert (new.num_epochs, old.num_epochs) == (1000, 250), f"{network}: {new.num_epochs} vs {old.num_epochs} epochs"
        settings = {k for t in (new, old) for k, v in vars(t).items() if isinstance(v, plain)} - paths - {"num_epochs"}
        for attr in sorted(settings):
            a, b = getattr(new, attr, "absent"), getattr(old, attr, "absent")
            if attr in allowed:
                assert (a, b) == allowed[attr], f"{network}: {attr} is {a} vs {b}, expected {allowed[attr]}"
            else:
                assert a == b, f"{network}: {attr} is {a} in the 1000-epoch trainer, {b} in the 250-epoch one"
        assert optimizer_settings(new) == optimizer_settings(old), f"{network}: the optimizer differs"
        s_new, s_old = new.lr_scheduler, old.lr_scheduler
        assert type(s_new) is type(s_old) and (s_new.initial_lr, s_new.exponent) == (s_old.initial_lr, s_old.exponent)
        assert (s_new.max_steps, s_old.max_steps) == (1000, 250), f"{network}: schedule lengths {s_new.max_steps}, {s_old.max_steps}"
        assert loss_settings(new) == loss_settings(old), f"{network}: the loss differs"
        assert type(new.network) is type(old.network)
        assert sum(p.numel() for p in new.network.parameters()) == sum(p.numel() for p in old.network.parameters())
        a, b = (t.configure_rotation_dummyDA_mirroring_and_inital_patch_size() for t in (new, old))
        assert repr(a) == repr(b), f"{network}: augmentation settings differ"
        opt = optimizer_settings(new)
        done.append(f"{network}: {type(new.network).__name__}, {opt['class']} lr {opt['lr']:g}"
                    + (", checkpoint every 10 epochs" if allowed else ""))
        del new, old
    return "only the length differs (1000 vs 250 epochs, schedule included): " + "; ".join(done)


# ---- 3. MedNeXt's checkpoint interval ----

def test_mednext_saves_every_10_epochs():
    done = []
    for name in ("nnUNetTrainer_1000epochs_WandB_MedNeXtLk3", "nnUNetTrainer_1000epochs_WandB_MedNeXtLk3BF16"):
        trainer = make_trainer(name, study_plans((16, 32, 32)))
        os.makedirs(trainer.output_folder, exist_ok=True)
        latest = Path(trainer.output_folder) / "checkpoint_latest.pth"
        saved_after = []
        for epoch in range(25):
            trainer.current_epoch = epoch
            lg = trainer.logger
            for key, value in (("epoch_start_timestamps", time.time()), ("train_losses", 0.0), ("val_losses", 0.0),
                               ("mean_fg_dice", 0.0), ("dice_per_class_or_region", [0.0]), ("lrs", 0.001)):
                lg.log(key, value, epoch)
            if latest.exists():
                latest.unlink()
            trainer.on_epoch_end()                  # nnU-Net's own, through the W&B and MedNeXt trainers
            if latest.exists():
                saved_after.append(epoch + 1)
        assert saved_after == [10, 20], f"{name}: checkpoint_latest.pth saved after epochs {saved_after}"
        done.append(name.split("_")[-1])
    return f"{' and '.join(done)}: nnU-Net's on_epoch_end saves checkpoint_latest.pth after epochs 10 and 20 of the first 25"


TESTS = [test_trainers_found_and_installed, test_only_the_length_changes, test_mednext_saves_every_10_epochs]


def main():
    failed = 0
    t0 = time.time()
    for test in TESTS:
        print(f"{time.strftime('%H:%M:%S')} RUN {test.__name__}", flush=True)
        try:
            print(f"PASS {test.__name__}: {test()}", flush=True)
        except Exception as e:
            failed += 1
            print(f"FAIL {test.__name__}: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
    print()
    if failed:
        print(f"{failed} of {len(TESTS)} 1000-EPOCH TRAINER TESTS FAILED (files in {WORK})")
        sys.exit(1)
    print(f"1000-EPOCH TRAINER TESTS PASSED: {len(TESTS)} tests in {time.time() - t0:.0f} s (files in {WORK})")


if __name__ == "__main__":
    main()
