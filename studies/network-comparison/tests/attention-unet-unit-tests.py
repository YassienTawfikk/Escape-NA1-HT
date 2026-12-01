"""Unit tests of the Attention U-Net trainer (src/nnunet/nnUNetTrainer_AttentionUNet.py).

No patient data, no GPU: plans written here from the study's settings (numbers only) and small random arrays.
nnU-Net's own code is used as it is (its trainer, train_step, validation_step, checkpoints), so the tests show what
the training and the prediction will do.
  1. The network: built from the study's plan settings it is MONAI's AttentionUnet with the plans' channels and
     strides and 5 attention gates; one output, at the input's size, for a small patch and for the study's patch
     (32 x 256 x 224). Plans it cannot use are refused; another nnU-Net or MONAI version is refused.
  2. Importing the trainer file does not load MONAI (nnU-Net's trainer search imports every trainer file).
  3. Only the network changes: next to the study's trainer on the same plans, the new trainer has the same epochs,
     iterations, optimizer and its settings, learning-rate schedule, loss settings, patch, batch and augmentation
     settings. The differences are the network and deep supervision (off), nothing else.
  4. nnU-Net's own train_step and validation_step run with the network: every parameter gets a gradient, the loss
     on a fixed toy batch goes down, and nnU-Net's deep-supervision switch does nothing.
  5. Checkpoints: nnU-Net saves and loads one (the resume path), and the network nnU-Net builds for prediction
     loads its weights and gives the same output.
  6. nnU-Net finds the installed trainers (same file as the code); the study's trainer is still its own class.
Usage, with the venv active and after 'bash src/nnunet/install-architectures.sh':
    python studies/network-comparison/tests/attention-unet-unit-tests.py
Ends with "ATTENTION U-NET UNIT TESTS PASSED". If any step takes more than 10 minutes, Python prints where every
thread is (faulthandler) and stops with an error, so a stall never uses up a job's time limit.
"""
import sys
sys.dont_write_bytecode = True
import faulthandler
WATCHDOG_S = 600    # a step that runs longer than this prints where every thread is, then stops the tests
faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
print(f"{__import__('time').strftime('%H:%M:%S')} loading nnU-Net", flush=True)
import copy
import os
import subprocess
import tempfile
import time
import traceback
from pathlib import Path

CODE = Path(__file__).resolve().parents[3]
WORK = Path(tempfile.mkdtemp(prefix="attention-unet-unit-"))
# nnU-Net reads its folders when it is imported; the tests only ever write into the temporary folder.
os.environ.update(nnUNet_raw=str(WORK / "raw"), nnUNet_preprocessed=str(WORK / "preprocessed"),
                  nnUNet_results=str(WORK / "results"), WANDB_MODE="disabled")

import numpy as np
import torch
import nnunetv2
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

TRAINER_FOLDER = os.path.join(nnunetv2.__path__[0], "training", "nnUNetTrainer")
NEW_250, NEW_5, NEW_1 = ("nnUNetTrainer_250epochs_WandB_AttentionUNet", "nnUNetTrainer_5epochs_WandB_AttentionUNet",
                         "nnUNetTrainer_1epoch_WandB_AttentionUNet")
STUDY = "nnUNetTrainer_250epochs_WandB"
DATASET_JSON = {"channel_names": {"0": "noNorm"}, "labels": {"background": 0, "bleed": 1}, "numTraining": 344,
                "file_ending": ".nii.gz"}
STUDY_PATCH = (32, 256, 224)


def find(name):
    cls = recursive_find_python_class(TRAINER_FOLDER, name, "nnunetv2.training.nnUNetTrainer")
    assert cls is not None, f"nnU-Net cannot find {name}: run 'bash src/nnunet/install-architectures.sh' first"
    return cls


AU = sys.modules[find(NEW_250).__module__]      # the installed trainer file, as the training loads it


# ---- plans, written from the study's settings (numbers only) ----

def study_plans():
    """The Mixed model's default plans, 3d_fullres: patch, batch, voxel size, levels, channels and strides as in
    'ResEnc XL Plans Report.md' (column Study); the rest as nnU-Net 2.5.1's planner writes it."""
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
            "batch_size": 2, "patch_size": list(STUDY_PATCH), "median_image_size_in_voxels": [64.0, 491.0, 491.0],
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


def tiny_plans():
    """The same plans with a 3-level network and an 8 x 32 x 32 patch, small enough to train on a CPU in seconds."""
    plans = study_plans()
    conf = plans["configurations"]["3d_fullres"]
    conf["patch_size"] = [8, 32, 32]
    kw = conf["architecture"]["arch_kwargs"]
    kw.update(n_stages=3, features_per_stage=[8, 16, 32], kernel_sizes=[[1, 3, 3], [3, 3, 3], [3, 3, 3]],
              strides=[[1, 1, 1], [1, 2, 2], [2, 2, 2]], n_conv_per_stage=[2, 2, 2], n_conv_per_stage_decoder=[2, 2])
    return plans


def make_trainer(name, plans):
    trainer = find(name)(plans=copy.deepcopy(plans), configuration="3d_fullres", fold=0,
                         dataset_json=copy.deepcopy(DATASET_JSON), unpack_dataset=False, device=torch.device("cpu"))
    trainer.initialize()
    return trainer


def toy_batch(seed=0):
    """Two 8 x 32 x 32 patches: a bright box on noise, and its mask. The same every time."""
    g = torch.Generator().manual_seed(seed)
    target = torch.zeros(2, 1, 8, 32, 32)
    target[0, 0, 2:6, 8:20, 8:20] = 1
    target[1, 0, 1:5, 14:28, 4:16] = 1
    data = 0.3 * torch.randn(2, 1, 8, 32, 32, generator=g) + 2.0 * target
    return {"data": data, "target": target}


def arch_kwargs(plans):
    return plans["configurations"]["3d_fullres"]["architecture"]["arch_kwargs"]


# ---- 1. the network ----

def test_network_from_the_study_plans():
    from monai.networks.nets import AttentionUnet
    net = AU.build_attention_unet(arch_kwargs(study_plans()), 1, 2)
    assert type(net) is AttentionUnet, f"the network is {type(net).__name__}"
    assert tuple(net.channels) == (32, 64, 128, 256, 320, 320), f"channels {net.channels}"
    assert tuple(net.strides) == ((1, 2, 2), (1, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2)), f"strides {net.strides}"
    gates = sum(1 for m in net.modules() if type(m).__name__ == "AttentionBlock")
    assert gates == 5, f"{gates} attention gates for 6 levels"
    params = sum(p.numel() for p in net.parameters())
    net.eval()
    with torch.no_grad():
        for shape in ((8, 32, 32), STUDY_PATCH):
            out = net(torch.zeros(1, 1, *shape))
            assert isinstance(out, torch.Tensor), f"the output is a {type(out).__name__}, not one tensor"
            assert tuple(out.shape) == (1, 2, *shape), f"output {tuple(out.shape)} for input {shape}"
    return (f"MONAI AttentionUnet, channels and strides from the plans, 5 attention gates, {params / 1e6:.1f} million "
            f"parameters; one output at the input's size for 8 x 32 x 32 and for the study's patch")


def test_unusable_plans_are_refused():
    cases = {"2D strides": {"features_per_stage": [8, 16], "strides": [[1, 1], [2, 2]]},
             "first level downsampled": {"features_per_stage": [8, 16], "strides": [[2, 2, 2], [2, 2, 2]]},
             "strides and channels of different lengths": {"features_per_stage": [8, 16, 32],
                                                           "strides": [[1, 1, 1], [2, 2, 2]]}}
    for what, kw in cases.items():
        try:
            AU.attention_unet_settings(kw)
        except RuntimeError:
            continue
        raise AssertionError(f"accepted plans with {what}")
    channels, strides = AU.attention_unet_settings({"features_per_stage": [8, 16, 32], "strides": [1, 2, [1, 2, 2]]})
    assert channels == (8, 16, 32) and strides == ((2, 2, 2), (1, 2, 2))
    return "2D plans, a downsampled first level and mismatched lengths refused; whole-number strides read as 3D"


def test_other_versions_are_refused():
    real = AU.version
    try:
        for package, pinned in (("nnunetv2", AU.NNUNET_VERSION), ("monai", AU.MONAI_VERSION)):
            assert real(package) == pinned, f"{package} {real(package)} is installed, the trainer wants {pinned}"
            AU.version = lambda name, package=package: "0.0.0" if name == package else real(name)
            try:
                AU.build_attention_unet(arch_kwargs(tiny_plans()), 1, 2)
            except RuntimeError:
                continue
            raise AssertionError(f"built a network with another {package} version")
    finally:
        AU.version = real
    return f"nnU-Net {AU.NNUNET_VERSION} and MONAI {AU.MONAI_VERSION} installed; any other version is refused"


# ---- 2. no MONAI at import ----

def test_import_does_not_load_monai():
    code = ("import sys\n"
            "import nnunetv2.training.nnUNetTrainer.variants.nnUNetTrainer_AttentionUNet\n"
            "sys.exit(1 if any(m == 'monai' or m.startswith('monai.') for m in sys.modules) else 0)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"importing the trainer file loaded MONAI or failed: {r.stderr.strip()[-300:]}"
    return "the trainer file is imported without MONAI being loaded"


# ---- 3. only the network changes ----

def optimizer_settings(trainer):
    opt = trainer.optimizer
    keys = ("lr", "momentum", "nesterov", "weight_decay", "dampening")
    return {"class": type(opt).__name__, **{k: opt.defaults[k] for k in keys},
            "groups": [{k: g[k] for k in keys} for g in opt.param_groups],
            "schedule": type(trainer.lr_scheduler).__name__,
            "schedule_settings": {k: v for k, v in vars(trainer.lr_scheduler).items()
                                  if k in ("initial_lr", "max_steps", "exponent")}}


def loss_settings(loss):
    dc = getattr(loss.dc, "_orig_mod", loss.dc)
    return {"class": type(loss).__name__, "weight_ce": loss.weight_ce, "weight_dice": loss.weight_dice,
            "ignore_label": loss.ignore_label, "dice_class": type(dc).__name__, "batch_dice": dc.batch_dice,
            "do_bg": dc.do_bg, "smooth": dc.smooth, "ce_class": type(loss.ce).__name__}


def test_only_the_network_changes():
    from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
    from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import nnUNetTrainer_250epochs
    study, new = make_trainer(STUDY, study_plans()), make_trainer(NEW_250, study_plans())
    # every plain setting the trainers hold (numbers, switches, names), except the ones that must differ
    plain = (int, float, bool, str, type(None))
    expected_to_differ = {"enable_deep_supervision", "output_folder_base", "output_folder", "log_file"}
    settings = {k for t in (study, new) for k, v in vars(t).items() if isinstance(v, plain)} - expected_to_differ
    for attr in sorted(settings):
        assert getattr(study, attr, "absent") == getattr(new, attr, "absent"), \
            f"{attr}: {getattr(study, attr, 'absent')} vs {getattr(new, attr, 'absent')}"
    needed = {"num_epochs", "num_iterations_per_epoch", "num_val_iterations_per_epoch", "initial_lr", "weight_decay",
              "oversample_foreground_percent", "save_every", "current_epoch"}
    assert needed <= settings, f"not compared: {sorted(needed - settings)}"
    assert (new.num_epochs, new.num_iterations_per_epoch, new.num_val_iterations_per_epoch) == (250, 250, 50)
    for attr in ("patch_size", "batch_size", "spacing", "batch_dice", "data_identifier"):
        a, b = getattr(study.configuration_manager, attr), getattr(new.configuration_manager, attr)
        assert np.array_equal(a, b), f"plans {attr}: {a} vs {b}"
    assert tuple(new.configuration_manager.patch_size) == STUDY_PATCH and new.configuration_manager.batch_size == 2
    assert optimizer_settings(study) == optimizer_settings(new), "optimizer or schedule differ"
    opt = optimizer_settings(new)
    assert (opt["class"], opt["lr"], opt["momentum"], opt["nesterov"], opt["weight_decay"]) == ("SGD", 0.01, 0.99, True, 3e-5)
    a, b = (t.configure_rotation_dummyDA_mirroring_and_inital_patch_size() for t in (study, new))
    assert repr(a) == repr(b), f"augmentation settings differ: {a} vs {b}"
    # the two stated differences: the network, and deep supervision
    assert type(study.network).__name__ == "PlainConvUNet" and type(new.network).__name__ == "AttentionUnet"
    assert study.enable_deep_supervision is True and new.enable_deep_supervision is False
    assert len(study._get_deep_supervision_scales()) == 5 and new._get_deep_supervision_scales() is None
    assert isinstance(study.loss, DeepSupervisionWrapper), "the study's loss is not wrapped for deep supervision"
    assert not isinstance(new.loss, DeepSupervisionWrapper), "the new trainer's loss is still wrapped"
    assert loss_settings(study.loss.loss) == loss_settings(new.loss), "the loss settings differ"
    cls = find(NEW_250)
    names = [c.__name__ for c in cls.__mro__]
    assert names.index("_AttentionUNet") < names.index("_WandBLogging") < names.index("nnUNetTrainer_250epochs")
    assert issubclass(cls, nnUNetTrainer_250epochs) and not vars(cls).keys() - {"__module__", "__doc__", "__firstlineno__",
                                                                               "__static_attributes__"}
    ls = loss_settings(new.loss)
    return (f"same as the study's trainer: 250 epochs, 250 + 50 iterations, SGD (lr 0.01, Nesterov momentum 0.99, "
            f"weight decay 3e-5) with {opt['schedule']}, {ls['class']} (batch_dice {ls['batch_dice']}), patch, batch, "
            "augmentation settings; different: the network, and deep supervision (study: 5 outputs' losses added; "
            "new: one output)")


# ---- 4. nnU-Net's training and validation steps ----

def test_train_and_validation_steps():
    torch.manual_seed(0)
    trainer = make_trainer(NEW_1, tiny_plans())
    batch = toy_batch()
    trainer.network.train()
    losses = [float(trainer.train_step(batch)["loss"])]
    without = [n for n, p in trainer.network.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not without, f"{len(without)} parameters without a finite gradient, e.g. {without[:3]}"
    gate = [float(p.grad.abs().sum()) for n, p in trainer.network.named_parameters() if ".attention.psi." in n]
    assert gate and all(g > 0 for g in gate), "an attention gate got no gradient"
    losses += [float(trainer.train_step(batch)["loss"]) for _ in range(39)]
    assert all(np.isfinite(losses)), "a training loss is not finite"
    assert min(losses[-5:]) < losses[0] - 0.3, f"the loss did not go down: {losses[0]:.3f} -> {min(losses[-5:]):.3f}"
    for enabled in (True, False):
        trainer.set_deep_supervision_enabled(enabled)
    trainer.network.eval()
    with torch.no_grad():
        out = trainer.network(batch["data"])
        val = trainer.validation_step(batch)
    assert isinstance(out, torch.Tensor) and tuple(out.shape) == (2, 2, 8, 32, 32)
    assert {"loss", "tp_hard", "fp_hard", "fn_hard"} <= set(val) and np.isfinite(val["loss"])
    return (f"nnU-Net's train_step: every parameter and every attention gate gets a gradient; loss on a fixed toy "
            f"batch {losses[0]:.2f} -> {min(losses[-5:]):.2f} in 40 steps; validation_step works; the "
            "deep-supervision switch does nothing")


# ---- 5. checkpoints ----

def test_checkpoint_resume_and_prediction_network():
    torch.manual_seed(1)
    trainer = make_trainer(NEW_1, tiny_plans())
    batch = toy_batch(1)
    trainer.network.train()
    for _ in range(3):
        trainer.train_step(batch)
    trainer.network.eval()
    with torch.no_grad():
        expected = trainer.network(batch["data"])
    path = str(WORK / "checkpoint_test.pth")
    trainer.save_checkpoint(path)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert saved["trainer_name"] == NEW_1, f"the checkpoint names the trainer {saved['trainer_name']}"
    assert set(saved["init_args"]) == {"plans", "configuration", "fold", "dataset_json", "unpack_dataset", "device"}
    # resume: a new trainer loads the checkpoint
    again = make_trainer(NEW_1, tiny_plans())
    again.load_checkpoint(path)
    again.network.eval()
    with torch.no_grad():
        assert torch.allclose(again.network(batch["data"]), expected, atol=1e-6), "a resumed network gives another output"
    # prediction: nnU-Net's predictor builds the network with the trainer class named in the checkpoint
    cm = again.configuration_manager
    net = find(saved["trainer_name"]).build_network_architecture(
        cm.network_arch_class_name, cm.network_arch_init_kwargs, cm.network_arch_init_kwargs_req_import, 1, 2,
        enable_deep_supervision=False)
    net.load_state_dict(saved["network_weights"])
    net.eval()
    with torch.no_grad():
        out = net(batch["data"])
    assert isinstance(out, torch.Tensor) and torch.allclose(out, expected, atol=1e-6), "the prediction network differs"
    return ("nnU-Net saves a checkpoint naming this trainer; a new trainer resumes from it and the network built "
            "for prediction loads its weights: the same output both times")


# ---- 6. the installed trainers ----

def test_installed_trainers():
    installed = Path(AU.__file__).read_bytes()
    assert installed == (CODE / "src/nnunet/nnUNetTrainer_AttentionUNet.py").read_bytes(), "installed copy is outdated"
    epochs = {NEW_250: 250, NEW_5: 5, NEW_1: 1}
    for name, n in epochs.items():
        cls = find(name)
        assert cls.__module__.endswith("variants.nnUNetTrainer_AttentionUNet"), f"{name} comes from {cls.__module__}"
        base = [c.__name__ for c in cls.__mro__ if c.__name__.endswith("_WandB")]
        assert base == [f"nnUNetTrainer_{n}epoch{'s' if n > 1 else ''}_WandB"], f"{name} is built on {base}"
    study = find(STUDY)
    assert study.__module__.endswith("variants.nnUNetTrainer_WandB")
    assert not any(hasattr(AU, n) for n in (STUDY, "nnUNetTrainer_5epochs_WandB", "nnUNetTrainer_1epoch_WandB"))
    return ("nnU-Net finds the three installed trainers (same file as the code), each built on its W&B trainer; "
            "the study's trainer is still found in nnUNetTrainer_WandB.py")


TESTS = [test_network_from_the_study_plans, test_unusable_plans_are_refused, test_other_versions_are_refused,
         test_import_does_not_load_monai, test_only_the_network_changes, test_train_and_validation_steps,
         test_checkpoint_resume_and_prediction_network, test_installed_trainers]


def main():
    failed = 0
    t0 = time.time()
    print(f"{time.strftime('%H:%M:%S')} setup done; {len(TESTS)} tests", flush=True)
    for test in TESTS:
        faulthandler.cancel_dump_traceback_later()
        faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
        print(f"{time.strftime('%H:%M:%S')} RUN {test.__name__}", flush=True)
        try:
            print(f"PASS {test.__name__}: {test()}", flush=True)
        except Exception as e:
            failed += 1
            print(f"FAIL {test.__name__}: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
    faulthandler.cancel_dump_traceback_later()
    print()
    if failed:
        print(f"{failed} of {len(TESTS)} ATTENTION U-NET UNIT TESTS FAILED (files in {WORK})")
        sys.exit(1)
    print(f"ATTENTION U-NET UNIT TESTS PASSED: {len(TESTS)} tests in {time.time() - t0:.0f} s (files in {WORK})")


if __name__ == "__main__":
    main()
