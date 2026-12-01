"""Unit tests of the bfloat16 MedNeXt trainers and their guard against non-finite losses
(src/nnunet/nnUNetTrainer_MedNeXt.py, trainers ending in MedNeXtLk3BF16).

No patient data, no GPU: plans written here from the study's settings (numbers only) and small random arrays. The
network runs in bfloat16 only on GPUs; these tests also switch it on for CPUs (ENSF_BF16_ON_CPU=1), so the same
code runs here. nnU-Net's own code is used as it is.
  1. The network: the authors' MedNeXt-L (kernel 3) in a subclass; the same layers and weight names as the
     authors' network (checkpoints load either way), the same parameter count.
  2. bfloat16 inside: every convolution computes in bfloat16, also inside nnU-Net's own fp16 setting (as in its
     training step, validation step and predictor); the outputs come back in 32-bit; with the switch off, nothing
     changes.
  3. The overflow it prevents: inputs and weights scaled so that values exceed fp16's largest number (65,504). The
     authors' network in fp16 gives non-finite outputs; the bfloat16 network gives finite ones.
  4. Training through gradient checkpointing: the recomputation during the backward pass is in bfloat16 too, and
     every gradient is finite.
  5. nnU-Net's own train_step with the bfloat16 trainer: finite losses that go down on a fixed toy batch.
  6. The guard: one non-finite step in 250 is logged and training goes on; 26 of 250 (more than 10%) stops it with
     an error, writes the stop file and saves no checkpoint; a new trainer for the same folder (a resume job)
     refuses to start.
  7. The prediction network is the bfloat16 one; the 1000-epoch trainer saves every 10 epochs; nnU-Net finds the
     installed trainers (same file as the code).
Usage, with the venv active and after 'bash src/nnunet/install-architectures.sh':
    python studies/network-comparison/tests/mednext-bf16-unit-tests.py
Ends with "MEDNEXT BF16 UNIT TESTS PASSED". If any step takes more than 10 minutes, Python prints where every thread
is (faulthandler) and stops with an error.
"""
import sys
sys.dont_write_bytecode = True
import faulthandler
WATCHDOG_S = 600
faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
import copy
import gc
import os
import tempfile
import time
import traceback
import warnings
from pathlib import Path

CODE = Path(__file__).resolve().parents[3]
WORK = Path(tempfile.mkdtemp(prefix="mednext-bf16-unit-"))
os.environ.update(nnUNet_raw=str(WORK / "raw"), nnUNet_preprocessed=str(WORK / "preprocessed"),
                  nnUNet_results=str(WORK / "results"), WANDB_MODE="disabled", ENSF_BF16_ON_CPU="1")
warnings.filterwarnings("ignore", message=".*use_reentrant.*")
warnings.filterwarnings("ignore", message=".*verbose parameter is deprecated.*")

import numpy as np
import torch
import nnunetv2
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

TRAINER_FOLDER = os.path.join(nnunetv2.__path__[0], "training", "nnUNetTrainer")
B250, B5, B1000 = ("nnUNetTrainer_250epochs_WandB_MedNeXtLk3BF16", "nnUNetTrainer_5epochs_WandB_MedNeXtLk3BF16",
                   "nnUNetTrainer_1000epochs_WandB_MedNeXtLk3BF16")
BSMOKE, BNAN = "nnUNetTrainer_1epoch_WandB_MedNeXtLk3BF16Smoke", "nnUNetTrainer_1epoch_WandB_MedNeXtLk3BF16NaNTest"
DATASET_JSON = {"channel_names": {"0": "noNorm"}, "labels": {"background": 0, "bleed": 1}, "numTraining": 344,
                "file_ending": ".nii.gz"}
SMALL = (16, 32, 32)
PARAMETERS = 61781195


def find(name):
    cls = recursive_find_python_class(TRAINER_FOLDER, name, "nnunetv2.training.nnUNetTrainer")
    assert cls is not None, f"nnU-Net cannot find {name}: run 'bash src/nnunet/install-architectures.sh' first"
    return cls


MN = sys.modules[find(B250).__module__]


def plans(patch=(32, 256, 224)):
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


def make_trainer(name, patch=SMALL, initialize=True):
    trainer = find(name)(plans=copy.deepcopy(plans(patch)), configuration="3d_fullres", fold=0,
                         dataset_json=copy.deepcopy(DATASET_JSON), unpack_dataset=False, device=torch.device("cpu"))
    if initialize:
        trainer.initialize()
    return trainer


def conv_dtypes(network, run):
    """The dtypes of every convolution's output while run() runs."""
    seen, hooks = [], []
    for m in network.modules():
        if isinstance(m, (torch.nn.Conv3d, torch.nn.ConvTranspose3d)):
            hooks.append(m.register_forward_hook(lambda mod, inp, out: seen.append(out.dtype)))
    try:
        result = run()
    finally:
        for h in hooks:
            h.remove()
    return seen, result


def toy_batch(trainer, seed=0):
    from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform
    g = torch.Generator().manual_seed(seed)
    target = torch.zeros(2, 1, *SMALL)
    target[0, 0, 4:12, 8:20, 8:20] = 1
    target[1, 0, 2:10, 14:28, 4:16] = 1
    data = 0.3 * torch.randn(2, 1, *SMALL, generator=g) + 2.0 * target
    transform = DownsampleSegForDSTransform(ds_scales=trainer._get_deep_supervision_scales())
    per = [transform(image=data[b], segmentation=target[b])["segmentation"] for b in range(2)]
    return {"data": data, "target": [torch.stack([s[i] for s in per]) for i in range(len(per[0]))]}


# ---- 1. the network ----

def test_network_is_the_authors_in_a_subclass():
    from nnunet_mednext.network_architecture.mednextv1.MedNextV1 import MedNeXt
    net = find(B250).build_network_architecture("", {}, [], 1, 2, enable_deep_supervision=True)
    plain = MN.build_mednext_l_k3(1, 2, True)
    assert isinstance(net, MedNeXt) and type(net).__name__ == "MedNeXtBF16", f"the network is {type(net).__name__}"
    assert list(net.state_dict()) == list(plain.state_dict()), "the weights' names differ from the authors' network"
    assert sum(p.numel() for p in net.parameters()) == PARAMETERS
    plain.load_state_dict(net.state_dict())
    return f"MedNeXtBF16, a subclass of the authors' MedNeXt: same {PARAMETERS:,} parameters, same weight names"


# ---- 2. bfloat16 inside ----

def test_bfloat16_inside_also_under_fp16():
    torch.manual_seed(0)
    net = MN.build_mednext_l_k3_bf16(1, 2, True).eval()
    x = torch.randn(1, 1, *SMALL)
    with torch.no_grad():
        alone, out = conv_dtypes(net, lambda: net(x))
        def under_fp16():
            with torch.autocast("cpu", dtype=torch.float16):     # nnU-Net's own setting, as on a GPU
                return net(x)
        nested, out16 = conv_dtypes(net, under_fp16)
    assert alone and set(alone) == {torch.bfloat16}, f"convolutions computed in {set(alone)}"
    assert nested and set(nested) == {torch.bfloat16}, f"under nnU-Net's fp16: convolutions in {set(nested)}"
    assert all(o.dtype == torch.float32 for o in out) and all(o.dtype == torch.float32 for o in out16)
    os.environ["ENSF_BF16_ON_CPU"] = "0"
    try:
        with torch.no_grad():
            off, _ = conv_dtypes(net, lambda: net(x))
    finally:
        os.environ["ENSF_BF16_ON_CPU"] = "1"
    assert set(off) == {torch.float32}, f"with bfloat16 off, convolutions in {set(off)}"
    return (f"all {len(alone)} convolutions compute in bfloat16, also inside nnU-Net's fp16 setting; outputs come "
            "back in 32-bit; switched off, everything stays 32-bit")


# ---- 3. the overflow it prevents ----

def test_no_overflow_where_fp16_overflows():
    torch.manual_seed(0)
    plain = MN.build_mednext_l_k3(1, 2, False).eval()
    with torch.no_grad():
        plain.stem.weight.mul_(1e3)                        # first layer's values now far above 65,504
    net = MN.build_mednext_l_k3_bf16(1, 2, False).eval()
    net.load_state_dict(plain.state_dict())
    x = 100 * torch.randn(1, 1, *SMALL)
    with torch.no_grad():
        first, _ = conv_dtypes(plain, lambda: plain.stem(x))
        peak = float(plain.stem(x).abs().max())
        with torch.autocast("cpu", dtype=torch.float16):
            out16 = plain(x)
            out_bf = net(x)
    assert peak > 65504, f"the test did not reach fp16's limit (peak {peak:.0f})"
    assert not torch.isfinite(out16).all(), "the authors' network in fp16 did not overflow"
    assert torch.isfinite(out_bf).all(), "the bfloat16 network gave non-finite outputs"
    return (f"values up to {peak:,.0f}: the authors' network in fp16 gives non-finite outputs, the bfloat16 network "
            "finite ones")


# ---- 4. gradient checkpointing ----

def test_checkpointing_recomputes_in_bfloat16():
    torch.manual_seed(0)
    net = MN.build_mednext_l_k3_bf16(1, 2, True).train()
    assert net.outside_block_checkpointing
    x = torch.randn(2, 1, *SMALL)
    seen, out = conv_dtypes(net, lambda: net(x))
    during_backward, _ = conv_dtypes(net, lambda: sum(o.mean() for o in out).backward())
    assert set(seen) == {torch.bfloat16}
    assert during_backward and set(during_backward) == {torch.bfloat16}, \
        f"recomputation during the backward pass in {set(during_backward)}"
    bad = [n for n, p in net.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad, f"non-finite gradients: {bad[:3]}"
    return (f"the backward pass recomputed {len(during_backward)} convolutions, all in bfloat16; every gradient "
            "is finite")


# ---- 5. nnU-Net's train_step ----

def test_train_steps():
    torch.manual_seed(0)
    trainer = make_trainer(BSMOKE)
    batch = toy_batch(trainer)
    trainer.network.train()
    losses = [float(trainer.train_step(batch)["loss"]) for _ in range(10)]
    assert all(np.isfinite(losses)), f"losses {losses}"
    assert min(losses[-3:]) < losses[0] - 0.3, f"the loss did not go down: {losses[0]:.3f} -> {min(losses[-3:]):.3f}"
    trainer.network.eval()
    with torch.no_grad():
        trainer.set_deep_supervision_enabled(False)       # as in nnU-Net's final validation and prediction
        out = trainer.network(batch["data"])
        trainer.set_deep_supervision_enabled(True)        # as in nnU-Net's per-epoch validation
        val = trainer.validation_step(batch)
    assert isinstance(out, torch.Tensor) and out.dtype == torch.float32 and np.isfinite(val["loss"])
    return f"nnU-Net's train_step in bfloat16: loss {losses[0]:.2f} -> {min(losses[-3:]):.2f} in 10 steps; validation_step works"


# ---- 6. the guard ----

def run_epoch_end(trainer, epoch, n_bad, n=250):
    losses = [np.array(np.nan if i < n_bad else 0.5, dtype=np.float32) for i in range(n)]
    trainer.current_epoch = epoch
    for key, value in (("epoch_start_timestamps", time.time()), ("val_losses", 0.0), ("mean_fg_dice", 0.0),
                       ("dice_per_class_or_region", [0.0]), ("lrs", 0.001)):
        trainer.logger.log(key, value, epoch)
    trainer.on_train_epoch_end([{"loss": l} for l in losses])
    trainer.on_epoch_end()


def test_guard():
    trainer = make_trainer(B250)
    folder = Path(trainer.output_folder)
    folder.mkdir(parents=True, exist_ok=True)
    stop = folder / MN.STOP_FILE
    for f in folder.glob("checkpoint_*.pth"):
        f.unlink()
    run_epoch_end(trainer, 0, 1)                       # 1 of 250: logged, training goes on
    log = Path(trainer.log_file).read_text(encoding="utf-8")
    assert "Non-finite training loss in 1 of 250 steps of epoch 0" in log and not stop.exists()
    assert trainer.current_epoch == 1
    before = {f.name for f in folder.glob("checkpoint_*.pth")}
    try:
        run_epoch_end(trainer, 1, 26)                  # 26 of 250: more than 10%
        raise AssertionError("26 non-finite steps of 250 did not stop the training")
    except RuntimeError as e:
        assert "Guard against non-finite losses" in str(e)
    assert stop.exists() and "26 of 250" in stop.read_text(encoding="utf-8")
    assert {f.name for f in folder.glob("checkpoint_*.pth")} == before, "a checkpoint was saved for the stopped epoch"
    try:
        make_trainer(B250, initialize=False)           # a resume job for the same folder
        raise AssertionError("a new trainer started in a stopped folder")
    except RuntimeError as e:
        assert "stopped by the guard" in str(e)
    stop.unlink()
    make_trainer(B250, initialize=False)               # after deleting the file it starts again
    return ("1 non-finite step of 250 is logged and training goes on; 26 of 250 stop it with an error, write the "
            "stop file and save no checkpoint; a resume job for that folder refuses to start until the file is deleted")


# ---- 7. prediction network, 1000 epochs, installed trainers ----

def test_prediction_network_1000_epochs_and_installed():
    for name in (B250, B5, B1000, BSMOKE, BNAN):
        cls = find(name)
        assert cls.__module__.endswith("variants.nnUNetTrainer_MedNeXt"), f"{name} comes from {cls.__module__}"
        assert "_MedNeXtLk3BF16" in [c.__name__ for c in cls.__mro__], f"{name} is not a bfloat16 trainer"
        net = cls.build_network_architecture("", {}, [], 1, 2, enable_deep_supervision=False)
        assert type(net).__name__ == "MedNeXtBF16" and net.do_ds is False, f"{name}: prediction network {type(net).__name__}"
    t = make_trainer(B1000, initialize=False)
    assert (t.num_epochs, t.save_every) == (1000, 10)
    installed = Path(MN.__file__).read_bytes()
    assert installed == (CODE / "src/nnunet/nnUNetTrainer_MedNeXt.py").read_bytes(), "installed copy is outdated"
    assert not hasattr(MN, "nnUNetTrainer_250epochs_WandB"), "the trainer file answers a search for the study's trainer"
    return ("nnU-Net finds the five bfloat16 trainers (same file as the code); the network nnU-Net builds for "
            "prediction is the bfloat16 one; the 1000-epoch trainer has 1000 epochs and saves every 10")


TESTS = [test_network_is_the_authors_in_a_subclass, test_bfloat16_inside_also_under_fp16,
         test_no_overflow_where_fp16_overflows, test_checkpointing_recomputes_in_bfloat16, test_train_steps,
         test_guard, test_prediction_network_1000_epochs_and_installed]


def main():
    failed = 0
    t0 = time.time()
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
        print(f"{failed} of {len(TESTS)} MEDNEXT BF16 UNIT TESTS FAILED (files in {WORK})")
        sys.exit(1)
    print(f"MEDNEXT BF16 UNIT TESTS PASSED: {len(TESTS)} tests in {time.time() - t0:.0f} s (files in {WORK})")


if __name__ == "__main__":
    main()
