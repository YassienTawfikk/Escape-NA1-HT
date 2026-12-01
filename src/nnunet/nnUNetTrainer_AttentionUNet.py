"""Attention U-Net as the network of an nnU-Net training, added for the ESCAPE-NA1 HT project (exploratory).

The network is MONAI's AttentionUnet (monai.networks.nets.AttentionUnet, MONAI 1.5.2), used as it is: Oktay et al.,
"Attention U-Net: Learning Where to Look for the Pancreas" (arXiv:1804.03999), an attention gate on every skip
connection. Only the network changes. Everything else is nnU-Net's and the study's, unchanged: the plans (nnUNetPlans:
the same preprocessed data, voxel size, patch 32 x 256 x 224 and batch 2), the rounds, the 250-epoch schedule, the
optimizer and learning rate, the Dice + cross-entropy loss, the augmentation, the validation, the checkpoints, the
sliding-window prediction, and the W&B logging.

MONAI's class has no fixed size: the channels and strides must be given. They are taken from the plans, so the
network has the size of the study's default U-Net: for the Mixed model 6 levels with 32, 64, 128, 256, 320, 320
channels and downsampling by 1x2x2, 1x2x2, 2x2x2, 2x2x2, 2x2x2 (30.6 million parameters; nnU-Net's default has 30.8).

Deviations from "only the network changes" (all follow from using MONAI's network as it is):
  1. No deep supervision. MONAI's AttentionUnet gives one output, at full resolution; nnU-Net's default network also
     gives outputs at 4 lower resolutions and adds their losses. Here the same loss (Dice + cross-entropy, same
     settings) is computed on the one output.
  2. Inside the network, MONAI's choices instead of nnU-Net's (these are part of "the network", listed so that
     nothing is hidden): batch normalization and ReLU in the convolution blocks, the upsampling and the attention
     gates (nnU-Net: instance normalization and leaky ReLU everywhere); instance normalization and PReLU only in the
     one convolution that merges each gate's output with the upsampled features; 3 x 3 x 3 convolutions at every
     level (nnU-Net's plans: 1 x 3 x 3 at the first two levels, because the slices are 2.5 mm apart); transposed
     convolutions with kernel 3 for upsampling; PyTorch's default weight initialization (nnU-Net: He
     initialization). With batch size 2, batch normalization estimates its statistics from 2 patches per step.

How: a mixin placed before the W&B trainers. It replaces nnU-Net's build_network_architecture (used for training
and, through the trainer's name stored in the checkpoint, for prediction), turns deep supervision off the way
nnU-Net's own nnUNetTrainerNoDeepSupervision does, and makes nnU-Net's switch for the network's deep-supervision
outputs a no-op (this network has none).

MONAI is imported only when a network is built, never when this file is imported: nnU-Net's search for a trainer
imports every file in its trainer folder, so a missing MONAI must not stop the study's own trainers.

nnU-Net only finds trainers inside its own package, so src/nnunet/install-architectures.sh copies this file next to the
W&B trainers (src/nnunet/install.sh) in nnunetv2/training/nnUNetTrainer/variants/, and installs the MONAI version pinned
in requirements-architectures.txt. Only nnU-Net 2.5.1 and MONAI 1.5.2 are accepted: what is said above was checked
in their source.
"""
from importlib.metadata import PackageNotFoundError, version

import torch

# The W&B trainers are imported as a module, not by class name: nnU-Net's trainer search takes the first module
# that has an attribute of the wanted name, and this file must never answer a search for the study's trainer.
from nnunetv2.training.nnUNetTrainer.variants import nnUNetTrainer_WandB as _wandb_trainers

NNUNET_VERSION = "2.5.1"
MONAI_VERSION = "1.5.2"
NETWORK_NAME = "MONAI AttentionUnet"


# ---- the network ----

def attention_unet_settings(arch_init_kwargs):
    """(channels, strides) for MONAI's AttentionUnet from the plans' network settings.

    channels: the plans' features per level. strides: the plans' downsampling of every level after the first
    (the first level works at full resolution, so its stride must be 1).
    """
    channels = tuple(int(c) for c in arch_init_kwargs["features_per_stage"])
    plan_strides = [tuple(int(s) for s in ((st,) * 3 if isinstance(st, int) else st))
                    for st in arch_init_kwargs["strides"]]
    if len(channels) < 2 or len(plan_strides) != len(channels):
        raise RuntimeError(f"Attention U-Net: {len(channels)} channel counts but {len(plan_strides)} strides in the plans")
    if any(len(s) != 3 for s in plan_strides):
        raise RuntimeError("Attention U-Net: this trainer is for 3D configurations only")
    if any(s != 1 for s in plan_strides[0]):
        raise RuntimeError(f"Attention U-Net: the plans' first level has stride {plan_strides[0]}, expected 1 x 1 x 1")
    return channels, tuple(plan_strides[1:])


def check_versions():
    """Stops unless the nnU-Net and MONAI versions are the ones this file was checked against."""
    if version("nnunetv2") != NNUNET_VERSION:
        raise RuntimeError(f"The Attention U-Net trainer was checked against nnU-Net {NNUNET_VERSION}, "
                           f"not {version('nnunetv2')}")
    try:
        monai = version("monai")
    except PackageNotFoundError:
        raise RuntimeError(f"MONAI is not installed; run 'bash src/nnunet/install-architectures.sh' "
                           f"(it installs monai=={MONAI_VERSION})") from None
    if monai != MONAI_VERSION:
        raise RuntimeError(f"The Attention U-Net trainer was checked against MONAI {MONAI_VERSION}, not {monai}; "
                           "run 'bash src/nnunet/install-architectures.sh'")


def build_attention_unet(arch_init_kwargs, num_input_channels, num_output_channels):
    """MONAI's AttentionUnet, 3D, with the plans' channels and strides and MONAI's defaults for everything else
    (kernel size 3, upsampling kernel size 3, no dropout)."""
    check_versions()
    from monai.networks.nets import AttentionUnet        # here, not at the top: see the module text
    channels, strides = attention_unet_settings(arch_init_kwargs)
    return AttentionUnet(spatial_dims=3, in_channels=num_input_channels, out_channels=num_output_channels,
                         channels=channels, strides=strides)


# ---- the trainers ----

class _AttentionUNet:
    """Mixin, placed before an nnU-Net trainer: the network is MONAI's AttentionUnet, without deep supervision."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.enable_deep_supervision = False      # as nnU-Net's nnUNetTrainerNoDeepSupervision

    @staticmethod
    def build_network_architecture(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                   num_input_channels, num_output_channels, enable_deep_supervision=True):
        """nnU-Net calls this for training and for prediction. The plans' network class is not used; the network
        has one output whatever enable_deep_supervision says."""
        return build_attention_unet(arch_init_kwargs, num_input_channels, num_output_channels)

    def set_deep_supervision_enabled(self, enabled: bool):
        """nnU-Net switches its own network's extra outputs off for validation and on again; this network has none."""

    def _attention_unet_facts(self):
        channels, strides = attention_unet_settings(self.configuration_manager.network_arch_init_kwargs)
        return {"network": NETWORK_NAME, "monai_version": version("monai"), "deep_supervision": False,
                "network_channels": list(channels), "network_strides": [list(s) for s in strides],
                "network_parameters": int(sum(p.numel() for p in self.network.parameters()))}

    def initialize(self):
        if len(self.configuration_manager.patch_size) != 3 or self.is_cascaded:
            raise RuntimeError("The Attention U-Net trainer is for 3D, non-cascaded configurations only")
        super().initialize()
        if self.local_rank == 0:
            f = self._attention_unet_facts()
            self.print_to_log_file(
                f"Attention U-Net: the network is {NETWORK_NAME} (MONAI {f['monai_version']}), not the plans' "
                f"{self.configuration_manager.network_arch_class_name.split('.')[-1]}. Channels per level "
                f"{f['network_channels']}, downsampling {f['network_strides']}, both from the plans; "
                f"{f['network_parameters'] / 1e6:.1f} million parameters. No deep supervision: one output at full "
                "resolution, the loss on that output. Everything else is the trainer's own: plans, data, rounds, "
                "optimizer, schedule, loss settings, augmentation, validation.")

    def on_train_start(self):
        super().on_train_start()
        run = getattr(self, "_wandb_run", None)
        if run is not None:
            try:
                run.config.update(self._attention_unet_facts(), allow_val_change=True)
            except Exception as e:       # W&B must never stop the training
                self.print_to_log_file(f"W&B: network settings not logged ({type(e).__name__}: {e})")


class nnUNetTrainer_250epochs_WandB_AttentionUNet(_AttentionUNet, _wandb_trainers.nnUNetTrainer_250epochs_WandB):
    """The study's trainer (nnUNetTrainer_250epochs plus W&B logging) with MONAI's Attention U-Net as the network."""


class nnUNetTrainer_5epochs_WandB_AttentionUNet(_AttentionUNet, _wandb_trainers.nnUNetTrainer_5epochs_WandB):
    """For the GPU pilot: 5 epochs, W&B logging, MONAI's Attention U-Net."""


class nnUNetTrainer_1epoch_WandB_AttentionUNet(_AttentionUNet, _wandb_trainers.nnUNetTrainer_1epoch_WandB):
    """For the synthetic smoke test only: 1 epoch, W&B logging, MONAI's Attention U-Net."""


class nnUNetTrainer_1000epochs_WandB_AttentionUNet(_AttentionUNet, _wandb_trainers.nnUNetTrainer_1000epochs_WandB):
    """For the exploratory 1000-epoch comparison: nnU-Net's default trainer (1000 epochs) plus W&B logging, with
    MONAI's Attention U-Net. Only the number of epochs differs from nnUNetTrainer_250epochs_WandB_AttentionUNet."""
