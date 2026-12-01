# Other Architectures (Step 4, exploratory)

Other networks trained on Round 1 of the Mixed model and compared, on the same 69 test patients, with the study's default nnU-Net and with ResEnc L. Only the network should change. Every result is exploratory. No patient data in this folder.

## Networks

| Network | Plans | Trainer | Status |
|---|---|---|---|
| ResEnc XL | `nnUNetResEncUNetXLPlans` (planner `nnUNetPlannerResEncXL`, 40 GB target) | the study's, `nnUNetTrainer_250epochs_WandB` | 250 epochs done (job 51228670, H200 NVL, 6 h 28 min). Not evaluated yet |
| Attention U-Net 3D (MONAI 1.5.2 `AttentionUnet`) | the study's `nnUNetPlans` | `nnUNetTrainer_250epochs_WandB_AttentionUNet` | 250 epochs done (job 51291295, H100 PCIe, 1 h 50 min). Not evaluated yet |
| MedNeXt-L, kernel 3 (the authors' code, commit `0b78ed869fbd`) | the study's `nnUNetPlans` | `nnUNetTrainer_250epochs_WandB_MedNeXtLk3` | Checks (job 51293444) and GPU pilot (job 51293560) passed on ARC. 250 epochs not run |
| nnU-Net 2D | the study's `nnUNetPlans`, configuration `2d` | the study's | Not built. What it would need is listed below. Third network: MedNeXt or 2D, to be decided |

## Plans (read from the ARC plans files, `ResEnc XL Plans Report.md`, 10 Nov 2026)

| | Default | ResEnc L | ResEnc XL |
|---|---|---|---|
| Network | PlainConvUNet, 6 levels | ResidualEncoderUNet, 7 levels | ResidualEncoderUNet, 7 levels |
| Patch | 32 x 256 x 224 | 40 x 320 x 320 | 56 x 384 x 384 |
| Patch voxels, relative to the default | 1.00x | 2.23x | 4.50x |
| Batch | 2 | 2 | 2 |
| `batch_dice` | true | false | false |

## Pilots (5 epochs, Round 1)

| Network | GPU | Time per epoch | Estimated 250 epochs | Peak GPU memory (PyTorch) | RAM (MaxRSS) |
|---|---|---|---|---|---|
| ResEnc XL | H100 80 GB | 76 s | 5.3 h | 40.6 GB | 33.9 GB in a 15-minute job |
| Attention U-Net | H100 SXM | 15 s (21 s in the full run, on an H100 PCIe) | 1.0 h | 12.9 GB | 10.3 GB (39.3 GB in the full run) |
| MedNeXt-L k3 | H100 PCIe | 157 s | 10.9 h | 80.5 GB, a brief peak; 12.7 GiB in steady use (nvidia-smi) | 9.0 GB |

Units: the PyTorch peak is in 10^9 bytes; nvidia-smi's figures are in GiB (2^30 bytes).

## Deviations from "only the network changes"

Kept for every network: data, preprocessing, voxel size, Round 1 split, 250 epochs, optimizer, learning rate and schedule, loss settings, augmentation, prediction settings, evaluation.

| Network | What else differs from the default nnU-Net | Source |
|---|---|---|
| ResEnc XL | Patch 56 x 384 x 384 instead of 32 x 256 x 224 (4.5 times the voxels); batch 2 as before | ARC plans files |
| ResEnc XL | `batch_dice` is false instead of true: the Dice part of the loss is computed for each patch on its own, not over the two patches of a batch together. nnU-Net sets it to true only when the plans also hold a `3d_lowres` configuration. The same holds for the ResEnc L run already made | ARC plans files |
| ResEnc XL | 7 levels instead of 6, so 6 deep-supervision outputs instead of 5 | Follows from the network |
| Attention U-Net | No deep supervision. MONAI's network gives one output, at full resolution; the same Dice + cross-entropy loss (same settings, `batch_dice` true) is computed on that output only | `nnUNetTrainer_AttentionUNet.py`; unit test 3 |
| Attention U-Net | MONAI's class has no fixed size, so the channels and strides are taken from the default plans: 6 levels, 32, 64, 128, 256, 320, 320 channels, the default network's downsampling. 30.6 million parameters; nnU-Net's default has 30.8 | Unit test 1; parameter counts computed from the plan settings |
| Attention U-Net | Inside the network, MONAI's choices: batch normalization and ReLU (nnU-Net: instance normalization and leaky ReLU); 3 x 3 x 3 convolutions at every level (nnU-Net: 1 x 3 x 3 at the first two levels); transposed convolutions with kernel 3; PyTorch's default weight initialization (nnU-Net: He) | MONAI 1.5.2 source, `monai/networks/nets/attentionunet.py` |

| MedNeXt-L k3 | Optimizer as published instead of nnU-Net's SGD (learning rate 0.01, Nesterov momentum 0.99): AdamW, learning rate 0.001, weight decay 3e-5 (nnU-Net's own value), eps 1e-4, PyTorch's default betas. The polynomial schedule (exponent 0.9, per epoch) is the authors' too | Authors' repository at commit `0b78ed869fbd`: `nnunet_mednext/training/network_training/MedNeXt/nnUNetTrainerV2_MedNeXt.py` lines 26 (learning rate), 36-40 (AdamW), 39 (eps); `.../network_training/nnUNetTrainer.py` line 128 (weight decay); `.../network_training/nnUNetTrainerV2.py` line 405 with `.../learning_rate/poly_lr.py` lines 16-17 (schedule) |
| MedNeXt-L k3 | Deep supervision stays on, with the same loss weights as the study (1, 1/2, 1/4, 1/8, 0 over 5 outputs), but at MedNeXt's own resolutions: 1, 1/2, 1/4, 1/8, 1/16 of the patch in every direction. The authors also weight the fifth output (1/16); not done here, to keep the study's loss | Unit tests 4 and 5; authors' `nnUNetTrainerV2_MedNeXt.py` lines 28-32 with `nnUNetTrainerV2.py` lines 77-87 |
| MedNeXt-L k3 | torch.compile is off: almost all of the network runs inside PyTorch's gradient checkpointing, which torch.compile does not compile. Same numbers trained; possibly slower | `torch/utils/checkpoint.py` (PyTorch 2.5.1): `checkpoint` is marked `_disable_dynamo` |
| MedNeXt-L k3 | Inside the network, the authors' choices: 61.8 million parameters (nnU-Net's default: 30.8); the same downsampling in every direction, so a patch's 32 slices are 2 at the lowest level; 3 x 3 x 3 depthwise convolutions at every level; group normalization and GELU; gradient checkpointing; PyTorch's default weight initialization | Authors' `create_mednext_v1.py` lines 49-62; unit test 1 |

Against ResEnc L, ResEnc XL is the same network with a larger patch. It tests the patch size, not a new architecture.

Risks to state with the MedNeXt result: the optimizer differs from every other network here, so a difference in Dice cannot be put down to the architecture alone; and MedNeXt was designed for isotropic voxels, while these are 2.5 x 0.469 x 0.469 mm.

Risks to state with the Attention U-Net result: batch normalization estimates its statistics from 2 patches per step (batch size 2), and 3 x 3 x 3 convolutions mix slices that are 2.5 mm apart at the first two levels. Either can lower its score for reasons that are not the attention gates.

## Files

| File | What it does |
|---|---|
| `studies/network-comparison/scripts/20-plan-architecture.py` | Plans a ResEnc network without preprocessing again; checks that the data, rounds and preprocessing settings are the study's and that no preprocessed file changed; writes the plans report |
| `studies/network-comparison/tests/run-plan-only-smoke-test.sh` | The same on synthetic data, with the cases where step 20 must refuse |
| `studies/network-comparison/slurm/13-plan-resenc-xl.sbatch` | CPU job: the plan-only smoke test, then step 20 on the real data |
| `studies/network-comparison/slurm/14-pilot-architecture.sbatch` | GPU pilot of one network: 5 epochs; time per epoch, peak GPU memory, RAM |
| `studies/network-comparison/slurm/15-train-architecture.sbatch` | Full run of one network: training (resumes from the last checkpoint), then the prediction of Round 1's test patients |
| `requirements-architectures.txt` | `monai==1.5.2`, the newest MONAI that accepts PyTorch 2.5.1 |
| `src/nnunet/nnUNetTrainer_AttentionUNet.py` | The Attention U-Net trainers (250 epochs, 5 epochs for the pilot, 1 epoch for the smoke test), built on the W&B trainers |
| `src/nnunet/install-architectures.sh` | Installs MONAI (`--no-deps`) and the trainer file into the venv; checks that the study's trainer is untouched |
| `studies/network-comparison/tests/attention-unet-unit-tests.py` | 8 unit tests: the network, refusals, only the network changes, nnU-Net's training step, checkpoints, the installed trainers |
| `studies/network-comparison/tests/run-attention-unet-smoke-test.sh` | Synthetic data: 1-epoch CPU training and a prediction through steps 12 and 13 |
| `studies/network-comparison/slurm/16-attention-unet-checks.sbatch` | CPU job: install, unit tests, smoke test |
| `src/nnunet/third_party/mednext/` | The MedNeXt authors' three network files, unchanged, with their licence and a note on the source (repository, commit, SHA-256 values) |
| `src/nnunet/nnUNetTrainer_MedNeXt.py` | The MedNeXt-L k3 trainers (250 epochs, 5 epochs for the pilot, a short one for the smoke test), built on the W&B trainers |
| `studies/network-comparison/tests/mednext-unit-tests.py` | 8 unit tests: the network, the authors' files unchanged, what changes and what does not, deep-supervision sizes, nnU-Net's training step, checkpoints, the installed trainers |
| `studies/network-comparison/tests/run-mednext-smoke-test.sh` | Synthetic data: a short CPU training of the real MedNeXt-L and a prediction through steps 12 and 13 |
| `studies/network-comparison/slurm/17-mednext-checks.sbatch` | CPU job: install, unit tests, smoke test |

Do not plan ResEnc XL with `studies/resencl-fold1/slurm/07-plan-variant.sbatch`: it preprocesses, and nnU-Net 2.5.1 deletes `nnUNetPlans_3d_fullres/` before filling it again (`DefaultPreprocessor.run`). That folder is the data of the ResEnc L and spot-first runs.

## Where things go on ARC

| What | Folder under `~/ensf620/ESCAPE-NA1-HT/` |
|---|---|
| Plans (next to the data they read) | `improve/nnUNet_preprocessed/Dataset801_HTMixed/` |
| Pilots | `improve/pilot/<name>-<job ID>/` |
| Models | `improve/nnUNet_results/` |
| Predictions | `improve/predictions/Mixed-<name>/round_1/` |
| Reports | `improve/results-architectures/` (new; `improve/results/` and `improve/results-spotfirst/` are not written) |

## Commands (ARC, from `~/ensf620/ESCAPE-NA1-HT`)

ResEnc XL:

```bash
sbatch code/studies/network-comparison/slurm/13-plan-resenc-xl.sbatch
sbatch code/studies/network-comparison/slurm/14-pilot-architecture.sbatch ResEncXL nnUNetResEncUNetXLPlans
train=$(sbatch --parsable code/studies/network-comparison/slurm/15-train-architecture.sbatch ResEncXL nnUNetResEncUNetXLPlans)
sbatch --dependency=afternotok:$train --kill-on-invalid-dep=yes code/studies/network-comparison/slurm/15-train-architecture.sbatch ResEncXL nnUNetResEncUNetXLPlans
```

Attention U-Net:

```bash
sbatch code/studies/network-comparison/slurm/16-attention-unet-checks.sbatch
sbatch code/studies/network-comparison/slurm/14-pilot-architecture.sbatch AttentionUNet nnUNetPlans nnUNetTrainer_5epochs_WandB_AttentionUNet
train=$(sbatch --parsable code/studies/network-comparison/slurm/15-train-architecture.sbatch AttentionUNet nnUNetPlans nnUNetTrainer_250epochs_WandB_AttentionUNet)
sbatch --dependency=afternotok:$train --kill-on-invalid-dep=yes code/studies/network-comparison/slurm/15-train-architecture.sbatch AttentionUNet nnUNetPlans nnUNetTrainer_250epochs_WandB_AttentionUNet
```

MedNeXt-L k3:

```bash
sbatch code/studies/network-comparison/slurm/17-mednext-checks.sbatch
sbatch code/studies/network-comparison/slurm/14-pilot-architecture.sbatch MedNeXtLk3 nnUNetPlans nnUNetTrainer_5epochs_WandB_MedNeXtLk3
train=$(sbatch --parsable code/studies/network-comparison/slurm/15-train-architecture.sbatch MedNeXtLk3 nnUNetPlans nnUNetTrainer_250epochs_WandB_MedNeXtLk3)
sbatch --dependency=afternotok:$train --kill-on-invalid-dep=yes code/studies/network-comparison/slurm/15-train-architecture.sbatch MedNeXtLk3 nnUNetPlans nnUNetTrainer_250epochs_WandB_MedNeXtLk3
```

The second `sbatch` of each full run is the resume job: it starts only if the first job fails or reaches the 24-hour limit, and Slurm cancels it if the first job succeeds. Fallback partition: add `--partition=gpu-l40` after `sbatch` (on both lines). Another RAM size: `--mem=<size>`. ResEnc XL held 40.6 GB of GPU memory in its pilot, close to an L40S card's 46 GB.

## nnU-Net 2D: what it would need (not built)

| Item | What | Source |
|---|---|---|
| Model code | None. nnU-Net's own 2D U-Net and the study's trainer | nnU-Net 2.5.1 |
| Plans | Already there: the default plans hold a `2d` configuration. Recomputed from the summary numbers: patch 512 x 512 (whole slices), batch 12, 8 levels with 32 to 512 features, in-plane voxel 0.469 mm, `batch_dice` true, data folder `nnUNetPlans_2d`. Confirm from the ARC plans file | Context file, section 10.1; recomputed with nnU-Net 2.5.1's planner |
| Preprocessing | Needed. Only `3d_fullres` was preprocessed. In 2D, nnU-Net resamples in the slice plane only and keeps each scan's own slice spacing, so the 3D data cannot be reused. A CPU job would write `improve/nnUNet_preprocessed/Dataset801_HTMixed/nnUNetPlans_2d/` and no other data folder. Time and disk not measured | `preprocessing/scripts/04-preprocess-nnunet.py` (`-c 3d_fullres`); nnU-Net 2.5.1 `DefaultPreprocessor` |
| New script files | Steps 12 and 13 take the configuration from `config/study.ini` (`3d_fullres`), so they cannot train or predict `2d`. Step 7 leaves out an extra run made with another configuration. New versions of all three are needed, as new files | `src/train/12-train-variant.py`, `13-predict-variant.py`, `07-evaluate.py` |
| Deviations | The network (2D), the patch and batch (12 whole slices instead of 2 patches of 32 x 256 x 224), and the preprocessing (slice spacing not resampled to 2.5 mm). The last one breaks "same preprocessing and voxel size" | nnU-Net 2.5.1 |
| Cost | Not measured. A GPU pilot would give the time per epoch and the memory | |

## 1,000 epochs from scratch (exploratory)

ResEnc L, ResEnc XL, Attention U-Net and MedNeXt-L k3, Mixed model, Round 1, trained from scratch for 1,000 epochs (nnU-Net's default length), to be compared with the default network's 1,000-epoch run (`Mixed-1000epochs`, section 9.4 of the project context; also from scratch). Everything else is as in the 250-epoch runs: the 1,000-epoch trainers differ from their 250-epoch versions only in the number of epochs (and the schedule's length), which `studies/network-comparison/tests/thousand-epoch-trainer-tests.py` checks. Exception: MedNeXt saves `checkpoint_latest.pth` every 10 epochs instead of 50, because its run spans two jobs; saving does not change the training.

The 250-epoch comparison has no MedNeXt run: its 250-epoch training has not been done.

**MedNeXt in fp16 failed (13 Nov 2026).** The first 1,000-epoch MedNeXt run (`MedNeXt1000`, jobs 51294876 to 51294878, cancelled) had training and validation loss NaN from epoch 0: the network's values overflowed fp16 (largest number 65,504). nnU-Net skipped those steps; from epoch 7 every step was skipped and the pseudo Dice was 0. The 5-epoch pilot (job 51293560) had finite losses with the same learning rate in epoch 0, so the overflow is not caused by the run's length. Its folder (`nnUNetTrainer_1000epochs_WandB_MedNeXtLk3__nnUNetPlans__3d_fullres`) holds checkpoints of the frozen network: do not resume or predict from it.

**MedNeXt now runs in bfloat16** (trainers ending in `MedNeXtLk3BF16`): the network computes in bfloat16, which has the range of 32-bit floating point, in training, validation and prediction; its weights stay 32-bit. A deviation to state: the other networks train in fp16. A guard stops a run when more than 10% of an epoch's training steps have a non-finite loss, writes `nonfinite_loss_stop.txt` in the fold folder, and the resume jobs then refuse to start. Tests: `studies/network-comparison/tests/mednext-bf16-unit-tests.py` (7 tests, including an input that overflows fp16 and not bfloat16) and `studies/network-comparison/tests/run-mednext-bf16-smoke-test.sh` (training and prediction in bfloat16, the guard stopping a run and refusing its restart); both run in the check job.

| Run | Trainer | Estimate | Partition |
|---|---|---|---|
| `ResEncL1000` | `nnUNetTrainer_1000epochs_WandB` | about 36 h on an L40S (its 250-epoch job took 9 h 04 min); 11 to 17 h on an H100 (not measured) | `gpu-h100` |
| `ResEncXL1000` | `nnUNetTrainer_1000epochs_WandB` | about 21.5 h on mgh5 (76 s per epoch); more than 24 h on the H100 PCIe and probably the H200 NVL | `gpu-h100`, node `mgh5` |
| `AttentionUNet1000` | `nnUNetTrainer_1000epochs_WandB_AttentionUNet` | about 6 h on an H100 PCIe | any GPU partition |
| `MedNeXt1000BF16` | `nnUNetTrainer_1000epochs_WandB_MedNeXtLk3BF16` | about 44 h on an H100 PCIe, about 35 h on mgh5 (about 125 s per epoch in the fp16 run): two jobs at least | `gpu-h100`, node `mgh5` for the first job |

GPU types seen on ARC (from the job logs, 13 Nov 2026): mgh5 = H100 SXM (HBM3), mgh1 = H100 PCIe, egh2 = H200 NVL. mgh3 and mgh4 not seen.

| File | What it does |
|---|---|
| `studies/network-comparison/slurm/18-check-1000-epochs.sbatch` | CPU job: installs the trainer files, runs `studies/network-comparison/tests/thousand-epoch-trainer-tests.py`, checks the plans files |
| `studies/network-comparison/slurm/19-submit-1000-epochs.sh` | Run on the login node: submits the check job, then each training (which waits for the check) and its resume jobs. `--dry-run` shows the commands |
| `studies/network-comparison/tests/thousand-epoch-trainer-tests.py` | The 1,000-epoch trainers against their 250-epoch versions; MedNeXt's checkpoint interval |
| `studies/network-comparison/tests/mednext-bf16-unit-tests.py` | The bfloat16 MedNeXt trainers and the guard |
| `studies/network-comparison/tests/run-mednext-bf16-smoke-test.sh` | Synthetic data: bfloat16 training and prediction through steps 12 and 13; the guard stopping a run and refusing its restart |

```bash
bash code/studies/network-comparison/slurm/19-submit-1000-epochs.sh --dry-run
bash code/studies/network-comparison/slurm/19-submit-1000-epochs.sh                    # all four
bash code/studies/network-comparison/slurm/19-submit-1000-epochs.sh MedNeXt1000BF16    # one run
```
