"""Weights & Biases (W&B) logging for nnU-Net training, added for the ESCAPE-NA1 HT project.

The trainers below train exactly like nnU-Net's own nnUNetTrainer_250epochs (the study), nnUNetTrainer (its default
1000 epochs: the exploratory longer training), nnUNetTrainer_5epochs (the GPU pilot) and nnUNetTrainer_1epoch (the
synthetic test). They only add this: after every epoch, the numbers nnU-Net
already prints (training and validation loss, pseudo Dice and its moving average, learning rate, epoch time) and the
peak GPU memory also go to W&B; after the final validation, its mean Dice. Nothing else leaves the cluster: no
images, no patient IDs and no console output (console capture is off).

nnU-Net only finds trainers inside its own package, so src/nnunet/install.sh (run by the setup and training jobs)
copies this file into nnunetv2/training/nnUNetTrainer/variants/ in the venv.

Settings come from environment variables (config/arc.env and the job scripts):
    WANDB_ENTITY, WANDB_PROJECT   where the runs go
    WANDB_NAME                    the run's name, e.g. Mixed-round1 (default: <dataset>-fold<k>)
    WANDB_MODE                    online (default), offline (no network; the synthetic test uses this) or disabled
If W&B cannot start (not logged in, no network), training carries on without it and says so in its log.
A training continued with "nnUNetv2_train ... --c" carries on in the same W&B run (its ID is kept in the fold folder).
"""
import json
import os
import uuid

import torch
from batchgenerators.utilities.file_and_folder_operations import isfile, join
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import (
    nnUNetTrainer_1epoch, nnUNetTrainer_5epochs, nnUNetTrainer_250epochs)

RUN_ID_FILE = "wandb_run_id.txt"


class _WandBLogging:
    """Mixin, placed before an nnU-Net trainer class. Changes nothing in the training itself."""
    _wandb_run = None

    def _wandb_start(self):
        if self.local_rank != 0 or os.environ.get("WANDB_MODE", "").lower() == "disabled":
            return
        try:
            import wandb
            id_file = join(self.output_folder, RUN_ID_FILE)
            resuming = self.current_epoch > 0 and isfile(id_file)
            if resuming:
                with open(id_file) as f:
                    run_id = f.read().strip()
            else:
                run_id = uuid.uuid4().hex[:12]
            cm = self.configuration_manager
            self._wandb_run = wandb.init(
                id=run_id, resume="allow",
                name=os.environ.get("WANDB_NAME") or f"{self.plans_manager.dataset_name}-fold{self.fold}",
                config={"dataset": self.plans_manager.dataset_name, "fold": self.fold,
                        "configuration": self.configuration_name, "trainer": self.__class__.__name__,
                        "epochs": self.num_epochs, "iterations_per_epoch": self.num_iterations_per_epoch,
                        "initial_lr": self.initial_lr, "weight_decay": self.weight_decay,
                        "batch_size": cm.batch_size, "patch_size": list(cm.patch_size),
                        "voxel_size_mm": list(cm.spacing), "device": str(self.device)},
                settings=wandb.Settings(console="off"))
            with open(id_file, "w") as f:
                f.write(run_id + "\n")
            self._wandb_run.define_metric("epoch")
            self._wandb_run.define_metric("*", step_metric="epoch")
            self.print_to_log_file(f"W&B: logging to run '{self._wandb_run.name}' "
                                   f"({'continued' if resuming else 'new'}, id {run_id})")
        except Exception as e:  # W&B must never stop the training
            self._wandb_run = None
            self.print_to_log_file(f"W&B: not logging ({type(e).__name__}: {e})")

    def _wandb_log(self, values):
        if self._wandb_run is None:
            return
        try:
            self._wandb_run.log(values)
        except Exception as e:
            self._wandb_run = None
            self.print_to_log_file(f"W&B: logging stopped ({type(e).__name__}: {e})")

    def on_train_start(self):
        super().on_train_start()
        self._wandb_start()

    def _gpu_memory_peak_gb(self):
        if self.device.type != "cuda":
            return None
        return torch.cuda.max_memory_reserved(self.device) / 1e9

    def on_epoch_end(self):
        epoch = self.current_epoch
        super().on_epoch_end()
        log = self.logger.my_fantastic_logging
        values = {"epoch": epoch,
                  "train/loss": float(log["train_losses"][-1]),
                  "val/loss": float(log["val_losses"][-1]),
                  "val/pseudo_dice": float(log["mean_fg_dice"][-1]),
                  "val/pseudo_dice_ema": float(log["ema_fg_dice"][-1]),
                  "learning_rate": float(log["lrs"][-1]),
                  "epoch_time_s": float(log["epoch_end_timestamps"][-1] - log["epoch_start_timestamps"][-1])}
        gpu = self._gpu_memory_peak_gb()
        if gpu is not None:
            values["gpu_memory_peak_gb"] = gpu
        self._wandb_log(values)

    def on_train_end(self):
        super().on_train_end()
        gpu = self._gpu_memory_peak_gb()
        if gpu is not None:
            self.print_to_log_file(f"Peak GPU memory during training: {gpu:.1f} GB")

    def perform_actual_validation(self, save_probabilities: bool = False):
        super().perform_actual_validation(save_probabilities)
        if self._wandb_run is None:
            return
        try:
            summary = join(self.output_folder, "validation", "summary.json")
            if isfile(summary):
                with open(summary) as f:
                    self._wandb_run.summary["final_validation_dice"] = json.load(f)["foreground_mean"]["Dice"]
            self._wandb_run.finish()
        except Exception as e:
            self.print_to_log_file(f"W&B: could not finish the run ({type(e).__name__}: {e})")
        self._wandb_run = None


class nnUNetTrainer_250epochs_WandB(_WandBLogging, nnUNetTrainer_250epochs):
    """The study's trainer: nnUNetTrainer_250epochs plus W&B logging."""


class nnUNetTrainer_1000epochs_WandB(_WandBLogging, nnUNetTrainer):
    """For the exploratory longer training: nnU-Net's default trainer (1000 epochs) plus W&B logging."""


class nnUNetTrainer_5epochs_WandB(_WandBLogging, nnUNetTrainer_5epochs):
    """For the GPU pilot: nnUNetTrainer_5epochs plus W&B logging."""


class nnUNetTrainer_1epoch_WandB(_WandBLogging, nnUNetTrainer_1epoch):
    """For the synthetic test only: nnUNetTrainer_1epoch plus W&B logging."""
