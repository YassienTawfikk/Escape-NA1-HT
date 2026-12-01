"""Unit tests of the MedNeXt trainer (src/nnunet/nnUNetTrainer_MedNeXt.py).

No patient data, no GPU: plans written here from the study's settings (numbers only) and small random arrays.
nnU-Net's own code is used as it is (its trainer, train_step, validation_step, deep-supervision transform and
checkpoints), so the tests show what the training and the prediction will do.
  1. The network: it is the authors' MedNeXt, large, kernel 3 (9 stages of 3, 4, 8, 8, 8, 8, 8, 4, 3 blocks with
     the same expansion ratios, 61,781,195 parameters, gradient checkpointing on); 5 outputs at 1, 1/2, 1/4, 1/8 and
     1/16 of the patch for a small patch and for the study's patch (32 x 256 x 224), or the full-size one alone.
  2. The authors' files are unchanged: the installed files and the copies in this code have the pinned SHA-256
     values; a file with another hash, or another nnU-Net version, is refused.
  3. Importing the trainer file loads neither the MedNeXt files nor MONAI.
  4. What changes and what does not: next to the study's trainer on the same plans, the new trainer has the same
     epochs, iterations, schedule, loss settings and weights, patch, batch and augmentation settings. The
     differences are the network, the optimizer (AdamW, learning rate 0.001, weight decay 3e-5, eps 1e-4, as
     published), the resolutions of the deep-supervision outputs, and torch.compile (off).
  5. nnU-Net's own deep-supervision transform, with the trainer's scales, makes targets of exactly the sizes of the
     network's 5 outputs. A patch whose sides are not multiples of 16 is refused.
  6. nnU-Net's own train_step and validation_step run with the network: every parameter that should get a gradient
     gets one, the loss on a fixed toy batch goes down, and nnU-Net's deep-supervision switch works.
  7. Checkpoints: nnU-Net saves and loads one (the resume path, with the AdamW state), and the network nnU-Net
     builds for prediction loads its weights and gives the same output.
  8. nnU-Net finds the installed trainers (same file as the code); the study's trainer is still its own class.
Usage, with the venv active and after 'bash src/nnunet/install-architectures.sh':
    python studies/network-comparison/tests/mednext-unit-tests.py
Ends with "MEDNEXT UNIT TESTS PASSED". Needs about 6 GB of RAM (one study-size patch through the network on CPUs).
If any step takes more than 10 minutes, Python prints where every thread is (faulthandler) and stops with an
error, so a stall never uses up a job's time limit.
"""
import sys
sys.dont_write_bytecode = True
import faulthandler
WATCHDOG_S = 600    # a step that runs longer than this prints where every thread is, then stops the tests
faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
print(f"{__import__('time').strftime('%H:%M:%S')} loading nnU-Net", flush=True)
import copy
import gc
import hashlib
import os
import subprocess
import tempfile
import time
import traceback
import warnings
from pathlib import Path

CODE = Path(__file__).resolve().parents[3]
WORK = Path(tempfile.mkdtemp(prefix="mednext-unit-"))
# nnU-Net reads its folders when it is imported; the tests only ever write into the temporary folder.
os.environ.update(nnUNet_raw=str(WORK / "raw"), nnUNet_preprocessed=str(WORK / "preprocessed"),
                  nnUNet_results=str(WORK / "results"), WANDB_MODE="disabled")
# PyTorch 2.5.1 warns at every checkpointed call that use_reentrant is not given (the authors' code predates it).
warnings.filterwarnings("ignore", message=".*use_reentrant.*")

import numpy as np
import torch
import nnunetv2
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

TRAINER_FOLDER = os.path.join(nnunetv2.__path__[0], "training", "nnUNetTrainer")
NEW_250, NEW_5, NEW_SMOKE = ("nnUNetTrainer_250epochs_WandB_MedNeXtLk3", "nnUNetTrainer_5epochs_WandB_MedNeXtLk3",
                             "nnUNetTrainer_1epoch_WandB_MedNeXtLk3Smoke")
STUDY = "nnUNetTrainer_250epochs_WandB"
DATASET_JSON = {"channel_names": {"0": "noNorm"}, "labels": {"background": 0, "bleed": 1}, "numTraining": 344,
                "file_ending": ".nii.gz"}
STUDY_PATCH = (32, 256, 224)
SMALL_PATCH = (16, 32, 32)
PARAMETERS = 61781195
BLOCKS = [3, 4, 8, 8, 8, 8, 8, 4, 3]
STAGES = ("enc_block_0", "enc_block_1", "enc_block_2", "enc_block_3", "bottleneck", "dec_block_3", "dec_block_2",
          "dec_block_1", "dec_block_0")


def find(name):
    cls = recursive_find_python_class(TRAINER_FOLDER, name, "nnunetv2.training.nnUNetTrainer")
    assert cls is not None, f"nnU-Net cannot find {name}: run 'bash src/nnunet/install-architectures.sh' first"
    return cls


MN = sys.modules[find(NEW_250).__module__]      # the installed trainer file, as the training loads it


def ds_shapes(patch):
    return [tuple(round(x * s) for x, s in zip(patch, scale)) for scale in MN.DEEP_SUPERVISION_SCALES]


# ---- plans, written from the study's settings (numbers only) ----

def study_plans(patch=STUDY_PATCH):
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


def make_trainer(name, plans, initialize=True):
    trainer = find(name)(plans=copy.deepcopy(plans), configuration="3d_fullres", fold=0,
                         dataset_json=copy.deepcopy(DATASET_JSON), unpack_dataset=False, device=torch.device("cpu"))
    if initialize:
        trainer.initialize()
    return trainer


def toy_batch(trainer, seed=0):
    """Two 16 x 32 x 32 patches: a bright box on noise, and its mask at the trainer's deep-supervision sizes, made
    with nnU-Net's own transform. The same every time."""
    from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform
    g = torch.Generator().manual_seed(seed)
    target = torch.zeros(2, 1, *SMALL_PATCH)
    target[0, 0, 4:12, 8:20, 8:20] = 1
    target[1, 0, 2:10, 14:28, 4:16] = 1
    data = 0.3 * torch.randn(2, 1, *SMALL_PATCH, generator=g) + 2.0 * target
    transform = DownsampleSegForDSTransform(ds_scales=trainer._get_deep_supervision_scales())
    per_sample = [transform(image=data[b], segmentation=target[b])["segmentation"] for b in range(2)]
    return {"data": data, "target": [torch.stack([s[i] for s in per_sample]) for i in range(len(per_sample[0]))]}


# ---- 1. the network ----

def test_network_is_the_authors_large_kernel_3():
    from nnunet_mednext.network_architecture.mednextv1.MedNextV1 import MedNeXt
    net = MN.build_mednext_l_k3(1, 2, True)
    assert type(net) is MedNeXt, f"the network is {type(net).__name__}"
    params = sum(p.numel() for p in net.parameters())
    assert params == PARAMETERS, f"{params:,} parameters, expected {PARAMETERS:,}"
    assert [len(getattr(net, s)) for s in STAGES] == BLOCKS, "block counts differ from the large model's"
    ratios = [getattr(net, s)[0].conv2.out_channels // getattr(net, s)[0].conv1.out_channels for s in STAGES]
    assert ratios == BLOCKS, f"expansion ratios {ratios}"       # the large model's ratios equal its block counts
    first = net.enc_block_0[0]
    assert first.conv1.kernel_size == (3, 3, 3) and first.conv1.groups == 32 and net.stem.out_channels == 32
    assert net.outside_block_checkpointing is True, "gradient checkpointing is off"
    net.eval()
    with torch.no_grad():
        for shape in (SMALL_PATCH, STUDY_PATCH):
            net.do_ds = True
            out = net(torch.zeros(1, 1, *shape))
            got = [tuple(o.shape) for o in out]
            assert got == [(1, 2, *s) for s in ds_shapes(shape)], f"outputs {got} for input {shape}"
            net.do_ds = False
            one = net(torch.zeros(1, 1, *shape))
            assert isinstance(one, torch.Tensor) and tuple(one.shape) == (1, 2, *shape)
            del out, one
    alone = MN.build_mednext_l_k3(1, 2, False)
    assert alone.do_ds is False and hasattr(alone, "out_4"), "the prediction network lacks the 5 output layers"
    return (f"the authors' MedNeXt: 9 stages of {BLOCKS} blocks, the same expansion ratios, kernel 3, "
            f"{params:,} parameters, checkpointing on; 5 outputs at {ds_shapes(STUDY_PATCH)} for the study's patch, "
            "or the full-size one alone")


# ---- 2. the authors' files ----

def test_authors_files_are_unchanged():
    folder = CODE / "src/nnunet/third_party/mednext" / "nnunet_mednext" / "network_architecture" / "mednextv1"
    for module, expected in MN.MEDNEXT_FILES.items():
        installed = Path(MN.mednext_file(module))
        for path in (installed, folder / f"{module}.py"):
            found = hashlib.sha256(path.read_bytes()).hexdigest()
            assert found == expected, f"{path} has SHA-256 {found}, the pinned one is {expected}"
    real_files, real_version = dict(MN.MEDNEXT_FILES), MN.version
    try:
        MN.MEDNEXT_FILES["blocks"] = "0" * 64
        try:
            MN.build_mednext_l_k3(1, 2, True)
            raise AssertionError("built the network from a file with another hash")
        except RuntimeError:
            pass
        MN.MEDNEXT_FILES.update(real_files)
        MN.version = lambda name: "0.0.0" if name == "nnunetv2" else real_version(name)
        try:
            MN.build_mednext_l_k3(1, 2, True)
            raise AssertionError("built the network with another nnU-Net version")
        except RuntimeError:
            pass
    finally:
        MN.MEDNEXT_FILES.update(real_files)
        MN.version = real_version
    return (f"blocks.py, MedNextV1.py and create_mednext_v1.py, installed and in the code, have the SHA-256 values "
            f"of commit {MN.MEDNEXT_COMMIT[:12]}; another hash or another nnU-Net version is refused")


# ---- 3. nothing loaded at import ----

def test_import_does_not_load_the_networks():
    code = ("import sys\n"
            "import nnunetv2.training.nnUNetTrainer.variants.nnUNetTrainer_MedNeXt\n"
            "sys.exit(1 if any(m.split('.')[0] in ('nnunet_mednext', 'monai') for m in sys.modules) else 0)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"importing the trainer file loaded a network package or failed: {r.stderr.strip()[-300:]}"
    return "the trainer file is imported without the MedNeXt files or MONAI being loaded"


# ---- 4. what changes and what does not ----

def loss_settings(loss):
    dc = getattr(loss.dc, "_orig_mod", loss.dc)
    return {"class": type(loss).__name__, "weight_ce": loss.weight_ce, "weight_dice": loss.weight_dice,
            "ignore_label": loss.ignore_label, "dice_class": type(dc).__name__, "batch_dice": dc.batch_dice,
            "do_bg": dc.do_bg, "smooth": dc.smooth, "ce_class": type(loss.ce).__name__}


def schedule_settings(trainer):
    s = trainer.lr_scheduler
    return type(s).__name__, s.max_steps, s.exponent


def test_what_changes_and_what_does_not():
    from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
    from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import nnUNetTrainer_250epochs
    study, new = make_trainer(STUDY, study_plans()), make_trainer(NEW_250, study_plans())
    # every plain setting the trainers hold (numbers, switches, names), except the ones that must differ
    plain = (int, float, bool, str, type(None))
    expected_to_differ = {"initial_lr", "output_folder_base", "output_folder", "log_file"}
    settings = {k for t in (study, new) for k, v in vars(t).items() if isinstance(v, plain)} - expected_to_differ
    for attr in sorted(settings):
        assert getattr(study, attr, "absent") == getattr(new, attr, "absent"), \
            f"{attr}: {getattr(study, attr, 'absent')} vs {getattr(new, attr, 'absent')}"
    needed = {"num_epochs", "num_iterations_per_epoch", "num_val_iterations_per_epoch", "weight_decay",
              "oversample_foreground_percent", "save_every", "current_epoch", "enable_deep_supervision"}
    assert needed <= settings, f"not compared: {sorted(needed - settings)}"
    assert (new.num_epochs, new.num_iterations_per_epoch, new.num_val_iterations_per_epoch) == (250, 250, 50)
    for attr in ("patch_size", "batch_size", "spacing", "batch_dice", "data_identifier"):
        a, b = getattr(study.configuration_manager, attr), getattr(new.configuration_manager, attr)
        assert np.array_equal(a, b), f"plans {attr}: {a} vs {b}"
    a, b = (t.configure_rotation_dummyDA_mirroring_and_inital_patch_size() for t in (study, new))
    assert repr(a) == repr(b), f"augmentation settings differ: {a} vs {b}"
    # the loss: the same settings and the same weights for the 5 outputs
    assert isinstance(study.loss, DeepSupervisionWrapper) and isinstance(new.loss, DeepSupervisionWrapper)
    assert loss_settings(study.loss.loss) == loss_settings(new.loss.loss), "the loss settings differ"
    w_study, w_new = (tuple(float(x) for x in t.loss.weight_factors) for t in (study, new))
    assert w_study == w_new and np.allclose(w_new, np.array([1, 0.5, 0.25, 0.125, 0]) / 1.875), \
        f"deep-supervision weights {w_study} vs {w_new}"
    # the schedule: the same class, length and exponent; it starts from the optimizer's own learning rate
    assert schedule_settings(study) == schedule_settings(new) == ("PolyLRScheduler", 250, 0.9)
    assert (study.lr_scheduler.initial_lr, new.lr_scheduler.initial_lr) == (0.01, 0.001)
    # the stated differences
    assert type(study.network).__name__ == "PlainConvUNet" and type(new.network).__name__ == "MedNeXt"
    so, no = study.optimizer, new.optimizer
    assert type(so).__name__ == "SGD" and (so.defaults["lr"], so.defaults["momentum"], so.defaults["nesterov"],
                                           so.defaults["weight_decay"]) == (0.01, 0.99, True, 3e-5)
    assert type(no).__name__ == "AdamW", f"the optimizer is {type(no).__name__}"
    assert (no.defaults["lr"], no.defaults["weight_decay"], no.defaults["eps"], tuple(no.defaults["betas"]),
            no.defaults["amsgrad"]) == (0.001, 3e-5, 1e-4, (0.9, 0.999), False), f"AdamW settings {no.defaults}"
    assert len(no.param_groups) == 1 and sum(p.numel() for p in no.param_groups[0]["params"]) == PARAMETERS
    assert (study.initial_lr, new.initial_lr) == (0.01, 0.001)
    assert study._get_deep_supervision_scales() == [[1.0, 1.0, 1.0], [1.0, 0.5, 0.5], [1.0, 0.25, 0.25],
                                                    [0.5, 0.125, 0.125], [0.25, 0.0625, 0.0625]]
    assert new._get_deep_supervision_scales() == MN.DEEP_SUPERVISION_SCALES
    assert new._do_i_compile() is False
    cls = find(NEW_250)
    names = [c.__name__ for c in cls.__mro__]
    assert names.index("_MedNeXtLk3") < names.index("_WandBLogging") < names.index("nnUNetTrainer_250epochs")
    assert issubclass(cls, nnUNetTrainer_250epochs)
    return ("same as the study's trainer: 250 epochs, 250 + 50 iterations, PolyLRScheduler (exponent 0.9), "
            "DC_and_CE_loss (batch_dice True) with weights 1, 1/2, 1/4, 1/8, 0 over 5 outputs, patch, batch, "
            "augmentation settings; different: the network, the optimizer (study: SGD, lr 0.01, Nesterov momentum "
            "0.99; new: AdamW, lr 0.001, weight decay 3e-5, eps 1e-4, betas 0.9 and 0.999), the 5 outputs' "
            "resolutions, torch.compile off")


# ---- 5. deep-supervision targets ----

def test_targets_have_the_outputs_sizes():
    from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform
    transform = DownsampleSegForDSTransform(ds_scales=MN.DEEP_SUPERVISION_SCALES)
    for patch in (STUDY_PATCH, SMALL_PATCH):
        seg = torch.zeros(1, *patch, dtype=torch.int16)
        got = [tuple(t.shape[1:]) for t in transform(image=seg.float(), segmentation=seg)["segmentation"]]
        assert got == ds_shapes(patch), f"targets {got}, outputs {ds_shapes(patch)}"
    for patch in ((20, 64, 64), (32, 256, 200)):
        try:
            make_trainer(NEW_SMOKE, study_plans(patch))
        except RuntimeError:
            continue
        raise AssertionError(f"accepted a patch of {patch}")
    return (f"nnU-Net's own transform makes targets of {ds_shapes(STUDY_PATCH)} for the study's patch, the sizes of "
            "the 5 outputs; patches of 20 x 64 x 64 and 32 x 256 x 200 are refused")


# ---- 6. nnU-Net's training and validation steps ----

def test_train_and_validation_steps():
    torch.manual_seed(0)
    trainer = make_trainer(NEW_SMOKE, study_plans(SMALL_PATCH))
    assert (trainer.num_iterations_per_epoch, trainer.num_val_iterations_per_epoch, trainer.num_epochs) == (30, 5, 1)
    batch = toy_batch(trainer)
    assert [tuple(t.shape[2:]) for t in batch["target"]] == ds_shapes(SMALL_PATCH)
    trainer.network.train()
    losses = [float(trainer.train_step(batch)["loss"])]
    without = sorted(n for n, p in trainer.network.named_parameters() if p.grad is None)
    # dummy_tensor is the authors' helper for checkpointing; out_4 is the 1/16 output, whose loss weight is 0
    allowed = {"dummy_tensor"} | {n for n, _ in trainer.network.named_parameters() if n.startswith("out_4.")}
    assert set(without) == allowed, f"parameters without a gradient: {without}"
    bad = [n for n, p in trainer.network.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad, f"gradients that are not finite: {bad[:3]}"
    losses += [float(trainer.train_step(batch)["loss"]) for _ in range(11)]
    assert all(np.isfinite(losses)), "a training loss is not finite"
    assert min(losses[-3:]) < losses[0] - 0.3, f"the loss did not go down: {losses[0]:.3f} -> {min(losses[-3:]):.3f}"
    trainer.network.eval()
    with torch.no_grad():
        trainer.set_deep_supervision_enabled(False)
        one = trainer.network(batch["data"])
        trainer.set_deep_supervision_enabled(True)
        five = trainer.network(batch["data"])
        val = trainer.validation_step(batch)
    assert isinstance(one, torch.Tensor) and tuple(one.shape) == (2, 2, *SMALL_PATCH)
    assert isinstance(five, (list, tuple)) and len(five) == 5 and torch.equal(five[0], one)
    assert {"loss", "tp_hard", "fp_hard", "fn_hard"} <= set(val) and np.isfinite(val["loss"])
    return (f"nnU-Net's train_step: every parameter gets a gradient except the checkpointing helper and the 1/16 "
            f"output layer (loss weight 0); loss on a fixed toy batch {losses[0]:.2f} -> {min(losses[-3:]):.2f} in "
            "12 steps; validation_step works; nnU-Net's deep-supervision switch gives 1 or 5 outputs")


# ---- 7. checkpoints ----

def test_checkpoint_resume_and_prediction_network():
    torch.manual_seed(1)
    trainer = make_trainer(NEW_SMOKE, study_plans(SMALL_PATCH))
    batch = toy_batch(trainer, 1)
    trainer.network.train()
    for _ in range(2):
        trainer.train_step(batch)
    trainer.network.eval()
    trainer.set_deep_supervision_enabled(False)
    with torch.no_grad():
        expected = trainer.network(batch["data"])
    path = str(WORK / "checkpoint_test.pth")
    trainer.save_checkpoint(path)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert saved["trainer_name"] == NEW_SMOKE, f"the checkpoint names the trainer {saved['trainer_name']}"
    group = saved["optimizer_state"]["param_groups"][0]
    assert (group["eps"], tuple(group["betas"]), group["weight_decay"]) == (1e-4, (0.9, 0.999), 3e-5)
    del trainer
    gc.collect()
    # resume: a new trainer loads the checkpoint, with the optimizer's state
    again = make_trainer(NEW_SMOKE, study_plans(SMALL_PATCH))
    again.load_checkpoint(path)
    assert any("exp_avg" in s for s in again.optimizer.state_dict()["state"].values()), "the AdamW state was not loaded"
    again.network.eval()
    again.set_deep_supervision_enabled(False)
    with torch.no_grad():
        assert torch.allclose(again.network(batch["data"]), expected, atol=1e-5), "a resumed network gives another output"
    # prediction: nnU-Net's predictor builds the network with the trainer class named in the checkpoint
    cm = again.configuration_manager
    net = find(saved["trainer_name"]).build_network_architecture(
        cm.network_arch_class_name, cm.network_arch_init_kwargs, cm.network_arch_init_kwargs_req_import, 1, 2,
        enable_deep_supervision=False)
    net.load_state_dict(saved["network_weights"])
    net.eval()
    with torch.no_grad():
        out = net(batch["data"])
    assert isinstance(out, torch.Tensor) and torch.allclose(out, expected, atol=1e-5), "the prediction network differs"
    return ("nnU-Net saves a checkpoint naming this trainer, with the AdamW state; a new trainer resumes from it "
            "and the network built for prediction loads its weights: the same output both times")


# ---- 8. the installed trainers ----

def test_installed_trainers():
    installed = Path(MN.__file__).read_bytes()
    assert installed == (CODE / "src/nnunet/nnUNetTrainer_MedNeXt.py").read_bytes(), "installed copy is outdated"
    built_on = {NEW_250: "nnUNetTrainer_250epochs_WandB", NEW_5: "nnUNetTrainer_5epochs_WandB",
                NEW_SMOKE: "nnUNetTrainer_1epoch_WandB"}
    for name, base in built_on.items():
        cls = find(name)
        assert cls.__module__.endswith("variants.nnUNetTrainer_MedNeXt"), f"{name} comes from {cls.__module__}"
        found = [c.__name__ for c in cls.__mro__ if c.__name__.endswith("_WandB")]
        assert found == [base], f"{name} is built on {found}"
    study = find(STUDY)
    assert study.__module__.endswith("variants.nnUNetTrainer_WandB")
    assert not any(hasattr(MN, n) for n in (STUDY, "nnUNetTrainer_5epochs_WandB", "nnUNetTrainer_1epoch_WandB"))
    return ("nnU-Net finds the three installed trainers (same file as the code), each built on its W&B trainer; "
            "the study's trainer is still found in nnUNetTrainer_WandB.py")


TESTS = [test_network_is_the_authors_large_kernel_3, test_authors_files_are_unchanged,
         test_import_does_not_load_the_networks, test_what_changes_and_what_does_not,
         test_targets_have_the_outputs_sizes, test_train_and_validation_steps,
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
        gc.collect()
    faulthandler.cancel_dump_traceback_later()
    print()
    if failed:
        print(f"{failed} of {len(TESTS)} MEDNEXT UNIT TESTS FAILED (files in {WORK})")
        sys.exit(1)
    print(f"MEDNEXT UNIT TESTS PASSED: {len(TESTS)} tests in {time.time() - t0:.0f} s (files in {WORK})")


if __name__ == "__main__":
    main()
