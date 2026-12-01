"""MedNeXt-L (kernel 3) as the network of an nnU-Net training, added for the ESCAPE-NA1 HT project (exploratory).

The network is the authors' own code, unchanged: the three network files of https://github.com/MIC-DKFZ/MedNeXt at
commit 0b78ed869fbd1cc2fd38754d2f8519f1b72d43ba, copied into src/nnunet/third_party/mednext/ (see its README.md). It is built with
the authors' function for the large model, create_mednextv1_large(..., kernel_size=3, ds=True)
(create_mednext_v1.py, lines 49-62): 32 base channels, 9 stages of 3, 4, 8, 8, 8, 8, 8, 4, 3 blocks with expansion
ratios 3, 4, 8, 8, 8, 8, 8, 4, 3, residual connections, 4 downsamplings by 2 x 2 x 2, gradient checkpointing
("outside_block"), 61.8 million parameters. The authors' own trainer for this model builds the same network
(nnunet_mednext/training/network_training/MedNeXt/nnUNetTrainerV2_MedNeXt.py, lines 102-118).

Everything else is nnU-Net's and the study's, unchanged: the plans (nnUNetPlans: the same preprocessed data, voxel
size, patch 32 x 256 x 224 and batch 2), the rounds, 250 epochs of 250 iterations, the polynomial learning-rate
schedule, the Dice + cross-entropy loss and its settings, gradient clipping at 12, the augmentation, the validation,
the checkpoints, the sliding-window prediction and the W&B logging.

Deviations from "only the network changes":
  1. Optimizer, as published instead of nnU-Net's SGD (learning rate 0.01, Nesterov momentum 0.99). All from the
     authors' code at the commit above:
       AdamW                      nnUNetTrainerV2_MedNeXt.py, lines 36-40
       learning rate 0.001        nnUNetTrainerV2_MedNeXt.py, line 26
       eps 1e-4                   nnUNetTrainerV2_MedNeXt.py, line 39 ("1e-8 might cause nans in fp16")
       weight decay 3e-5          nnunet_mednext/training/network_training/nnUNetTrainer.py, line 128
                                  (the same value as nnU-Net's and the study's)
       betas (0.9, 0.999)         not set by the authors: PyTorch's defaults
     The schedule is not a deviation: the authors use the same polynomial decay with exponent 0.9, once per epoch
     (nnUNetTrainerV2.py, line 405; learning_rate/poly_lr.py, lines 16-17), as nnU-Net 2.5.1's PolyLRScheduler,
     which is used here, starting from 0.001.
  2. Deep supervision stays on, but at the network's own resolutions. MedNeXt gives 5 outputs, at 1, 1/2, 1/4, 1/8
     and 1/16 of the patch in every direction (for the study's patch: 32 x 256 x 224, 16 x 128 x 112, 8 x 64 x 56,
     4 x 32 x 28, 2 x 16 x 14). nnU-Net's default network also gives 5 outputs, but following the plans' own
     downsampling, which leaves the slice direction alone at first. The loss weights are nnU-Net 2.5.1's rule for 5
     outputs, the same numbers as in the study: 1, 1/2, 1/4, 1/8 and 0, divided by their sum. The authors' trainer
     also gives the fifth output a weight, 1/16 (nnUNetTrainerV2_MedNeXt.py, lines 28-32, with nnUNetTrainerV2.py,
     lines 77-87); that is not done here, so that the loss stays the study's.
  3. torch.compile is off. Almost all of the network runs inside PyTorch's gradient checkpointing
     (torch.utils.checkpoint), which torch.compile does not compile (PyTorch 2.5.1 marks it _disable_dynamo), so
     compiling would bring little and has not been tried with this network. The numbers trained are the same.
  4. Inside the network, the authors' choices (these are part of "the network", listed so that nothing is hidden):
     the same downsampling in every direction, so the 32 slices of a patch are 2 at the lowest level (nnU-Net's
     plans downsample the slice direction only from the fourth level on, because the slices are 2.5 mm apart);
     3 x 3 x 3 depthwise convolutions at every level; group normalization with one group per channel and GELU;
     PyTorch's default weight initialization.

How: a mixin placed before the W&B trainers. It replaces nnU-Net's build_network_architecture (used for training
and, through the trainer's name stored in the checkpoint, for prediction), configure_optimizers, the
deep-supervision scales and nnU-Net's switch for the deep-supervision outputs (this network's switch is do_ds).

The authors' files are imported only when a network is built, never when this file is imported: nnU-Net's search
for a trainer imports every file in its trainer folder, so missing network files must not stop the study's own
trainers.

nnU-Net only finds trainers inside its own package, so src/nnunet/install-architectures.sh copies this file next to the
W&B trainers in nnunetv2/training/nnUNetTrainer/variants/ and the folder src/nnunet/third_party/mednext/nnunet_mednext into the
venv's site-packages. Only nnU-Net 2.5.1 and the authors' three files with the SHA-256 values below are accepted:
what is said above was checked in their source.

bfloat16 trainers (added 13 November 2026; use these): in fp16 the network's values overflowed on ARC (job
51294876: training loss NaN from epoch 0, no learning from epoch 7; the 5-epoch pilot, job 51293560, had not
overflowed). The trainers whose names end in MedNeXtLk3BF16 differ from the ones above in two ways only:
  5. Precision: the network runs in bfloat16, in training and in prediction. bfloat16 has the range of 32-bit
     floating point, so values that overflow fp16 do not overflow it; it keeps fewer digits (8 significant bits
     instead of fp16's 11). Done inside the network's forward, so nnU-Net's own fp16 setting (in its training and
     validation steps and in its predictor) is overridden for this network only; the network's outputs are
     returned in 32-bit. The weights stay 32-bit, and nnU-Net's gradient scaler still skips a step whose loss is
     not finite. The other networks of the comparison train in fp16.
  6. A guard: after every epoch the trainer counts the training steps whose loss was not finite. Any such step is
     written to the log (and to W&B); if more than 10% of an epoch's steps had one, the training stops with an
     error and writes nonfinite_loss_stop.txt in its fold folder, and every later job for that folder (the resume
     jobs) refuses to start, so a broken run costs one epoch, not a day. Delete the file to train in that folder
     again.
"""
import hashlib
import importlib.util
import os
from importlib.metadata import version

import numpy as np
import torch
from torch._dynamo import OptimizedModule

from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
# The W&B trainers are imported as a module, not by class name: nnU-Net's trainer search takes the first module
# that has an attribute of the wanted name, and this file must never answer a search for the study's trainer.
from nnunetv2.training.nnUNetTrainer.variants import nnUNetTrainer_WandB as _wandb_trainers

NNUNET_VERSION = "2.5.1"
NETWORK_NAME = "MedNeXt-L, kernel 3"
MEDNEXT_REPOSITORY = "https://github.com/MIC-DKFZ/MedNeXt"
MEDNEXT_COMMIT = "0b78ed869fbd1cc2fd38754d2f8519f1b72d43ba"
MEDNEXT_PACKAGE = "nnunet_mednext.network_architecture.mednextv1"
MEDNEXT_FILES = {      # module -> SHA-256 of its file at that commit
    "blocks": "2af27e80a743c84020df50c775e56f83a97a9f4be9d3e461c53b023f2a7da2fe",
    "MedNextV1": "c6cdc72029a145d6e4d7bff40c8c3bc6d2c62f212853aa95b889d16562a4fcca",
    "create_mednext_v1": "374008990583498b07d157f485a6e9032697bb1a0aa4e167090e12eda9b8b09d",
}
KERNEL_SIZE = 3
INITIAL_LR = 1e-3            # as published
ADAMW_EPS = 1e-4             # as published
WEIGHT_DECAY = 3e-5          # as published, and nnU-Net's own value
PATCH_DIVISOR = 16           # 4 downsamplings by 2 in every direction
DEEP_SUPERVISION_SCALES = [[1.0, 1.0, 1.0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25], [0.125, 0.125, 0.125],
                           [0.0625, 0.0625, 0.0625]]


# ---- the network ----

def mednext_file(module):
    """The installed file of one of the authors' three modules (found without importing it)."""
    try:
        spec = importlib.util.find_spec(f"{MEDNEXT_PACKAGE}.{module}")
    except ModuleNotFoundError:
        spec = None
    if spec is None or not spec.origin:
        raise RuntimeError(f"The MedNeXt network files are not installed ({MEDNEXT_PACKAGE}.{module} not found); "
                           "run 'bash src/nnunet/install-architectures.sh'")
    return spec.origin


def check_versions():
    """Stops unless nnU-Net is the version this file was checked against and the authors' files are unchanged."""
    if version("nnunetv2") != NNUNET_VERSION:
        raise RuntimeError(f"The MedNeXt trainer was checked against nnU-Net {NNUNET_VERSION}, "
                           f"not {version('nnunetv2')}")
    for module, expected in MEDNEXT_FILES.items():
        path = mednext_file(module)
        with open(path, "rb") as f:
            found = hashlib.sha256(f.read()).hexdigest()
        if found != expected:
            raise RuntimeError(f"{path} is not the authors' file of commit {MEDNEXT_COMMIT[:12]} (SHA-256 {found}); "
                               "run 'bash src/nnunet/install-architectures.sh'")


def build_mednext_l_k3(num_input_channels, num_output_channels, deep_supervision):
    """The authors' large MedNeXt with kernel 3, built by their own function. The 5 output layers are always
    built (the weights of a checkpoint need them); deep_supervision only says whether all 5 outputs are returned
    (training) or the full-resolution one alone (validation and prediction)."""
    check_versions()
    from nnunet_mednext.network_architecture.mednextv1.create_mednext_v1 import create_mednextv1_large
    network = create_mednextv1_large(num_input_channels, num_output_channels, kernel_size=KERNEL_SIZE, ds=True)
    network.do_ds = bool(deep_supervision)
    return network


# ---- the trainers ----

class _MedNeXtLk3:
    """Mixin, placed before an nnU-Net trainer: the network is the authors' MedNeXt-L (kernel 3), trained with
    AdamW as published."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        if self.weight_decay != WEIGHT_DECAY:
            raise RuntimeError(f"The trainer's weight decay is {self.weight_decay}, the published one {WEIGHT_DECAY}")
        self.initial_lr = INITIAL_LR

    @staticmethod
    def build_network_architecture(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                   num_input_channels, num_output_channels, enable_deep_supervision=True):
        """nnU-Net calls this for training and for prediction. The plans' network class and settings are not used:
        MedNeXt-L has its own fixed size."""
        return build_mednext_l_k3(num_input_channels, num_output_channels, enable_deep_supervision)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay,
                                      eps=ADAMW_EPS)
        lr_scheduler = PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)      # as nnU-Net's own trainer
        return optimizer, lr_scheduler

    def _get_deep_supervision_scales(self):
        if not self.enable_deep_supervision:
            return None
        return [list(s) for s in DEEP_SUPERVISION_SCALES]

    def set_deep_supervision_enabled(self, enabled: bool):
        """nnU-Net switches the extra outputs off for validation and on again; in MedNeXt the switch is do_ds."""
        mod = self.network.module if self.is_ddp else self.network
        if isinstance(mod, OptimizedModule):
            mod = mod._orig_mod
        mod.do_ds = bool(enabled)

    def _do_i_compile(self):
        return False        # see deviation 3 in the module text

    def _mednext_facts(self):
        return {"network": NETWORK_NAME, "mednext_commit": MEDNEXT_COMMIT, "optimizer": "AdamW",
                "adamw_eps": ADAMW_EPS, "deep_supervision_scales": self._get_deep_supervision_scales(),
                "torch_compile": False,
                "network_parameters": int(sum(p.numel() for p in self.network.parameters()))}

    def initialize(self):
        patch = [int(x) for x in self.configuration_manager.patch_size]
        if len(patch) != 3 or self.is_cascaded:
            raise RuntimeError("The MedNeXt trainer is for 3D, non-cascaded configurations only")
        if any(x % PATCH_DIVISOR for x in patch):
            raise RuntimeError(f"MedNeXt halves the patch 4 times in every direction, so every side of the patch "
                               f"must be a multiple of {PATCH_DIVISOR}; the plans' patch is {patch}")
        super().initialize()
        if self.local_rank == 0:
            f = self._mednext_facts()
            self.print_to_log_file(
                f"MedNeXt: the network is {NETWORK_NAME}, the authors' code ({MEDNEXT_REPOSITORY}, commit "
                f"{MEDNEXT_COMMIT[:12]}), not the plans' "
                f"{self.configuration_manager.network_arch_class_name.split('.')[-1]}; "
                f"{f['network_parameters'] / 1e6:.1f} million parameters. Optimizer as published: AdamW, learning "
                f"rate {self.initial_lr:g}, weight decay {self.weight_decay:g}, eps {ADAMW_EPS:g}; nnU-Net's "
                f"polynomial schedule over {self.num_epochs} epochs. Deep supervision on 5 outputs at 1, 1/2, 1/4, "
                "1/8 and 1/16 of the patch in every direction, with nnU-Net's loss weights. torch.compile is off. "
                "Everything else is the trainer's own: plans, data, rounds, loss settings, augmentation, validation.")

    def on_train_start(self):
        super().on_train_start()
        run = getattr(self, "_wandb_run", None)
        if run is not None:
            try:
                run.config.update(self._mednext_facts(), allow_val_change=True)
            except Exception as e:       # W&B must never stop the training
                self.print_to_log_file(f"W&B: network settings not logged ({type(e).__name__}: {e})")


class nnUNetTrainer_250epochs_WandB_MedNeXtLk3(_MedNeXtLk3, _wandb_trainers.nnUNetTrainer_250epochs_WandB):
    """The study's trainer (nnUNetTrainer_250epochs plus W&B logging) with MedNeXt-L (kernel 3) and AdamW."""


class nnUNetTrainer_5epochs_WandB_MedNeXtLk3(_MedNeXtLk3, _wandb_trainers.nnUNetTrainer_5epochs_WandB):
    """For the GPU pilot: 5 epochs, W&B logging, MedNeXt-L (kernel 3) and AdamW."""


class nnUNetTrainer_1epoch_WandB_MedNeXtLk3Smoke(_MedNeXtLk3, _wandb_trainers.nnUNetTrainer_1epoch_WandB):
    """For the synthetic smoke test only: 1 epoch of 30 training and 5 validation iterations instead of nnU-Net's
    250 and 50, because one MedNeXt-L step takes seconds on CPUs."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.num_iterations_per_epoch = 30
        self.num_val_iterations_per_epoch = 5


class nnUNetTrainer_1000epochs_WandB_MedNeXtLk3(_MedNeXtLk3, _wandb_trainers.nnUNetTrainer_1000epochs_WandB):
    """For the exploratory 1000-epoch comparison: nnU-Net's default trainer (1000 epochs) plus W&B logging, with
    MedNeXt-L (kernel 3) and AdamW. 1000 epochs is also the authors' own length (nnUNetTrainerV2.py, line 48).

    The only other difference from nnUNetTrainer_250epochs_WandB_MedNeXtLk3: checkpoint_latest.pth is saved every
    10 epochs instead of 50. One run takes longer than a job's 24-hour limit, and the next job continues from the
    last saved epoch, so less training is done twice. Saving a checkpoint does not change the training."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.save_every = 10



# ---- bfloat16 and the guard against non-finite losses (deviations 5 and 6 in the module text) ----

STOP_FILE = "nonfinite_loss_stop.txt"
NONFINITE_STOP_FRACTION = 0.10     # stop when more than this share of an epoch's training steps had a non-finite loss
ENV_BF16_ON_CPU = "ENSF_BF16_ON_CPU"   # tests only: "1" runs the network in bfloat16 on CPUs too
_BF16_CLASSES = {}


def bf16_device(device_type):
    """Whether the network runs in bfloat16 on this kind of device: always on GPUs; on CPUs only in tests."""
    return device_type == "cuda" or (device_type == "cpu" and os.environ.get(ENV_BF16_ON_CPU) == "1")


def bf16_class(base):
    """A subclass of the authors' network class whose forward runs in bfloat16. Same layers, same weights' names."""
    cls = _BF16_CLASSES.get(base)
    if cls is None:
        def forward(self, x):
            if not bf16_device(x.device.type):
                return base.forward(self, x)
            # an inner autocast overrides nnU-Net's outer fp16 autocast for everything the network computes;
            # PyTorch's checkpointing records it and recomputes in bfloat16 too
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
                out = base.forward(self, x)
            if isinstance(out, (list, tuple)):
                return type(out)(o.float() for o in out)
            return out.float()

        cls = type(f"{base.__name__}BF16", (base,),
                   {"forward": forward, "__module__": __name__,
                    "__doc__": f"{base.__name__} whose forward runs in bfloat16 (src/nnunet/nnUNetTrainer_MedNeXt.py)."})
        _BF16_CLASSES[base] = cls
    return cls


def build_mednext_l_k3_bf16(num_input_channels, num_output_channels, deep_supervision):
    """The authors' MedNeXt-L (kernel 3), built by their own function, running in bfloat16."""
    network = build_mednext_l_k3(num_input_channels, num_output_channels, deep_supervision)
    network.__class__ = bf16_class(type(network))
    return network


class _MedNeXtLk3BF16(_MedNeXtLk3):
    """Mixin: MedNeXt-L (kernel 3) as in _MedNeXtLk3, running in bfloat16, with the guard against non-finite losses."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        stop = os.path.join(self.output_folder, STOP_FILE)
        if os.path.isfile(stop):
            with open(stop, encoding="utf-8") as f:
                why = f.read().strip()
            raise RuntimeError(f"This training was stopped by the guard against non-finite losses ({why}); not "
                               f"started again. Delete {stop} to train in this folder again.")
        self._nonfinite = (0, 0)

    @staticmethod
    def build_network_architecture(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                   num_input_channels, num_output_channels, enable_deep_supervision=True):
        return build_mednext_l_k3_bf16(num_input_channels, num_output_channels, enable_deep_supervision)

    def _mednext_facts(self):
        return {**super()._mednext_facts(), "precision": "bfloat16",
                "nonfinite_stop_fraction": NONFINITE_STOP_FRACTION}

    def initialize(self):
        super().initialize()
        if self.local_rank == 0:
            self.print_to_log_file(
                "MedNeXt precision: the network runs in bfloat16 (training, validation and prediction); its outputs "
                f"are returned in 32-bit. Guard: an epoch with non-finite training losses in more than "
                f"{NONFINITE_STOP_FRACTION:.0%} of its steps stops the training.")

    def on_train_epoch_end(self, train_outputs):
        losses = np.array([float(o["loss"]) for o in train_outputs], dtype=np.float64)
        self._nonfinite = (int((~np.isfinite(losses)).sum()), int(losses.size))
        super().on_train_epoch_end(train_outputs)

    def _stop_data_loaders(self):
        for name in ("dataloader_train", "dataloader_val"):
            loader = getattr(self, name, None)
            if loader is not None and hasattr(loader, "_finish"):
                try:
                    loader._finish()
                except Exception:
                    pass

    def on_epoch_end(self):
        bad, steps = self._nonfinite
        epoch = self.current_epoch
        if bad:
            self.print_to_log_file(f"Non-finite training loss in {bad} of {steps} steps of epoch {epoch} "
                                   "(nnU-Net skipped their updates)")
        self._wandb_log({"epoch": epoch, "train/nonfinite_steps": bad})
        if steps and bad > NONFINITE_STOP_FRACTION * steps:
            why = (f"epoch {epoch}: non-finite training loss in {bad} of {steps} steps, more than "
                   f"{NONFINITE_STOP_FRACTION:.0%}")
            if self.local_rank == 0:
                os.makedirs(self.output_folder, exist_ok=True)
                with open(os.path.join(self.output_folder, STOP_FILE), "w", encoding="utf-8") as f:
                    f.write(why + "\n")
                self.print_to_log_file(f"GUARD: training stopped, {why}. No checkpoint of this epoch was saved.")
            run = getattr(self, "_wandb_run", None)
            if run is not None:
                try:
                    run.finish(exit_code=1)
                except Exception:
                    pass
                self._wandb_run = None
            self._stop_data_loaders()
            raise RuntimeError(f"Guard against non-finite losses: {why}")
        super().on_epoch_end()


class nnUNetTrainer_250epochs_WandB_MedNeXtLk3BF16(_MedNeXtLk3BF16, _wandb_trainers.nnUNetTrainer_250epochs_WandB):
    """The study's trainer (250 epochs plus W&B logging) with MedNeXt-L (kernel 3), AdamW, in bfloat16, with the guard."""


class nnUNetTrainer_5epochs_WandB_MedNeXtLk3BF16(_MedNeXtLk3BF16, _wandb_trainers.nnUNetTrainer_5epochs_WandB):
    """For a GPU pilot: 5 epochs, W&B logging, MedNeXt-L (kernel 3), AdamW, in bfloat16, with the guard."""


class nnUNetTrainer_1000epochs_WandB_MedNeXtLk3BF16(_MedNeXtLk3BF16, _wandb_trainers.nnUNetTrainer_1000epochs_WandB):
    """For the exploratory 1000-epoch comparison: as nnUNetTrainer_1000epochs_WandB_MedNeXtLk3 (1000 epochs, checkpoint
    every 10 epochs), in bfloat16, with the guard."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.save_every = 10


class nnUNetTrainer_1epoch_WandB_MedNeXtLk3BF16Smoke(_MedNeXtLk3BF16, _wandb_trainers.nnUNetTrainer_1epoch_WandB):
    """For the synthetic smoke test only: 1 epoch of 30 training and 5 validation iterations, bfloat16, the guard."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.num_iterations_per_epoch = 30
        self.num_val_iterations_per_epoch = 5


class nnUNetTrainer_1epoch_WandB_MedNeXtLk3BF16NaNTest(nnUNetTrainer_1epoch_WandB_MedNeXtLk3BF16Smoke):
    """For the synthetic smoke test of the guard only: every training step reports a non-finite loss."""

    def train_step(self, batch: dict) -> dict:
        out = super().train_step(batch)
        out["loss"] = np.array(np.nan, dtype=np.float32)
        return out
