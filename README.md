<div align="center">

# Haemorrhagic Transformation Segmentation on CT and MRI

**One nnU-Net for bleeding after ischaemic stroke, trained and tested on follow-up CT and MRI from the ESCAPE-NA1 trial**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![nnU-Net](https://img.shields.io/badge/nnU--Net%20v2-2.5.1-0A7BBB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)
![Slurm](https://img.shields.io/badge/HPC-Slurm%20on%20ARC-555555)

</div>

Haemorrhagic transformation (HT) is bleeding into infarcted brain tissue after ischaemic stroke. It is assessed on follow-up non-contrast CT or MRI, and outlining it by hand takes 15–20 minutes per scan. This repository holds the code that trains and evaluates automatic HT segmentation on **344 patients from the ESCAPE-NA1 trial: 44 hospitals in 8 countries, 203 CT and 141 MRI scans from five scanner manufacturers.** Every model is trained on CT and MRI together, following earlier work in the lab (Kindleman, 2026, MSc thesis, University of Calgary).

The work began as an ENSF 620 course project at the University of Calgary, which asked whether one model trained on both CT and MRI does as well as two specialist models (that version is tagged [`ensf620-final`](../../tree/ensf620-final)). It continued with three studies on network choice and on hospitals unseen in training; a paper on these is under review.

> [!IMPORTANT]
> **No patient data is in this repository.** The ESCAPE-NA1 images and masks are confidential to the lab; they are used only on lab-approved storage and never enter git, W&B or AI tools. The tests run on synthetic data.

## Results at a glance

| Question | Answer | Study |
|---|---|---|
| Does one model trained on CT and MRI match a CT-only and an MRI-only model? | **Yes**, within the ±0.05 Dice margin fixed before training: −0.007 on CT, −0.026 on MRI | Mixed vs specialists (ENSF 620) |
| Does another network beat nnU-Net? | **Not clearly.** On one fold, all five networks were within 0.012 mean Dice after 1,000 epochs; ResEnc L ranked first | Study 1 |
| Does ResEnc L beat nnU-Net on every fold? | **Yes, modestly**: higher in all five folds; mean Dice 0.666 → 0.693 (+0.027, 90% CI +0.020 to +0.034) | Study 2 |
| Does accuracy hold at hospitals unseen in training? | **Yes**: mean Dice 0.667 (nnU-Net) and 0.688 (ResEnc L), within 0.005 of patient-level cross-validation | Study 3 |
| What still fails? | **HI-1 and tiny bleeds.** Every complete miss was HI-1 (9 of 111 with nnU-Net, 8 with ResEnc L); about 80% of components below 0.1 mL are missed | All |

The course study's equivalence test was planned before training. Studies 1–3 are exploratory. All testing is cross-validation within this one trial: Study 3 holds out whole hospitals, but it is not an independent external test.

## Results

### Where nnU-Net loses Dice

Patient-level 5-fold cross-validation, 250 epochs: nnU-Net reaches a mean Dice of **0.666 ± 0.228** (CT 0.636, MRI 0.708). About two-thirds of the lost Dice comes from outlines that are too small (0.122) or too large (0.099); the rest from bleed components that are missed entirely (0.063) or invented (0.050). Patients with haemorrhagic infarction (HI) are 62% of the cohort but carry 73% of the lost Dice.

<p align="center"><img src="docs/figures/lost-dice-nnunet.png" width="820" alt="Mean lost Dice for nnU-Net split into four error types, for all patients, CT and MRI, and HI, PH and other bleeds"></p>

### Study 1: five networks on one fold

Fold 1 (69 patients: 40 CT, 29 MRI), 1,000 epochs. Differences are paired against nnU-Net with 90% bootstrap intervals; every interval includes zero.

| Network | Dice (mean ± SD) | Difference vs nnU-Net | Precision | Sensitivity |
|---|---|---|---|---|
| nnU-Net | 0.705 ± 0.180 | – | 0.758 | 0.705 |
| **ResEnc L** | **0.711 ± 0.174** | +0.006 (−0.004 to +0.016) | 0.785 | 0.692 |
| ResEnc XL | 0.702 ± 0.174 | −0.003 (−0.012 to +0.007) | 0.784 | 0.681 |
| Attention U-Net | 0.700 ± 0.181 | −0.005 (−0.015 to +0.005) | 0.757 | 0.701 |
| MedNeXt-L | 0.699 ± 0.192 | −0.006 (−0.013 to +0.002) | 0.776 | 0.682 |

Going from 250 to 1,000 epochs changed mean Dice by less than 0.01 for nnU-Net, ResEnc L, ResEnc XL and MedNeXt-L; only Attention U-Net gained clearly (0.633 → 0.700). ResEnc L ranked first at both lengths and went on to Study 2.

<p align="center"><img src="docs/figures/study1-networks-by-epochs.png" width="620" alt="Mean Dice of the five networks at 250 and 1,000 epochs on fold 1"></p>

### Study 2: ResEnc L against nnU-Net on all five folds

ResEnc L scored higher in every fold (paired differences +0.015 to +0.043, all 90% intervals above zero), and on both CT (0.636 → 0.664) and MRI (0.708 → 0.734).

<p align="center"><img src="docs/figures/study2-resencl-vs-nnunet-by-fold.png" width="620" alt="ResEnc L minus nnU-Net mean Dice for each fold and all patients, with 90% intervals"></p>

The gain comes mostly from **fewer false positives**: precision rose from 0.715 to 0.756 while sensitivity fell slightly (0.692 → 0.686), and scans with a false-positive component dropped from 240 to 210. Scans with Dice below 0.5 fell from 67 to 57. ResEnc L is more conservative: it underestimates bleed volume more (by 2.20 mL per patient on average, against 1.35 mL), and it trains 2–4 times longer (3.5–8.8 h per fold against 1.2–2.4 h, depending on the GPU).

| HT type | Patients (CT / MRI) | nnU-Net | ResEnc L |
|---|---|---|---|
| HI-1 | 111 (74 / 37) | 0.515 ± 0.262 | 0.563 ± 0.247 |
| HI-2 | 103 (53 / 50) | 0.705 ± 0.169 | 0.722 ± 0.160 |
| PH-1 | 67 (32 / 35) | 0.779 ± 0.170 | 0.798 ± 0.147 |
| PH-2 | 36 (23 / 13) | 0.839 ± 0.072 | 0.853 ± 0.061 |
| Non-parenchymal | 19 (17 / 2) | 0.620 ± 0.169 | 0.652 ± 0.143 |
| Remote PH | 6 (3 / 3) | 0.657 ± 0.118 | 0.620 ± 0.143 |
| Not recorded | 2 (1 / 1) | 0.579 ± 0.076 | 0.583 ± 0.057 |
| **All** | **344 (203 / 141)** | **0.666 ± 0.228** | **0.693 ± 0.210** |

Small bleeds remain the main limit for both networks: they find every component of 10 mL or more, but miss about 80% of those below 0.1 mL.

<p align="center"><img src="docs/figures/component-detection-by-size.png" width="820" alt="Share of reference bleed components detected, by component volume, for all scans, CT and MRI"></p>

### Study 3: hospitals unseen in training

Hospital-grouped internal–external cross-validation (250 epochs): each fold tests on hospitals that none of its training data came from. Mean Dice barely moved from patient-level cross-validation (+0.001 for nnU-Net, −0.005 for ResEnc L), and ResEnc L stayed ahead overall (+0.021, 90% CI +0.013 to +0.029), in every fold and region, and at 33 of the 44 hospitals.

<p align="center"><img src="docs/figures/study3-hospital-grouped-cv.png" width="820" alt="Composition of the five hospital-grouped test folds by region, and mean Dice of nnU-Net and ResEnc L in each"></p>

| Region | Patients (CT / MRI) | Hospitals | nnU-Net | ResEnc L |
|---|---|---|---|---|
| Europe | 29 (25 / 4) | 8 | 0.603 ± 0.238 | 0.617 ± 0.257 |
| Korea | 19 (6 / 13) | 4 | 0.631 ± 0.284 | 0.667 ± 0.272 |
| Australia | 19 (5 / 14) | 2 | 0.764 ± 0.179 | 0.781 ± 0.179 |
| North America | 277 (167 / 110) | 30 | 0.670 ± 0.217 | 0.690 ± 0.209 |
| **All** | **344 (203 / 141)** | **44** | **0.667 ± 0.222** | **0.688 ± 0.217** |

Regions differ in size and in their share of MRI, so their differences are not a fair ranking of hospitals.

### Course study (ENSF 620): one model or two?

Three nnU-Nets, 5-fold cross-validation, 250 epochs: a Mixed model (all 344 patients), a CT-only model (203) and an MRI-only model (141). The equivalence margin of ±0.05 Dice was fixed before training (paired differences, 90% bootstrap intervals).

| Scans | Mixed model | Specialist model | Difference | Verdict |
|---|---|---|---|---|
| CT (203) | 0.636 ± 0.233 | 0.643 ± 0.228 | −0.007 | within ±0.05 |
| MRI (141) | 0.708 ± 0.215 | 0.734 ± 0.211 | −0.026 | within ±0.05 |

Retraining from a different random start, or training four times longer, moved Dice by less than 0.01.

## Repository layout

```
config/            study.ini (every fixed choice) and arc.env (the folders on ARC)
preprocessing/     steps 1-4 and unpack-datasets.py (scripts/); jobs 00, 01 and unpack (slurm/)
src/               what every study shares
  common.py          shared helpers (folders, settings, tables); C.step_path() finds any step by file name
  train/             steps 5, 6, 12, 13: train and predict
  evaluate/          steps 7, 8, 9, 14, 19: score, statistics, error analysis, comparisons
  nnunet/            nnU-Net add-ons: trainers, install scripts; third_party/mednext/ (the authors' MedNeXt files)
  tests/             the pipeline and the evaluation on synthetic data with known answers
studies/<study>/   one folder per study: scripts/, slurm/, tests/, plans/ (only those it has)
paper/             significance/ (steps 30-32) and figures/ (steps 26-29, 35, 36 and the figure scripts)
docs/figures/      the summary figures shown in this README
```

Step numbers stay in the file names, so a step keeps its number wherever it sits.

## Studies in the code

| Study | Folder | What it compares | Its own steps and jobs | Shared steps it uses |
|---|---|---|---|---|
| Mixed vs specialists (ENSF 620) | `studies/mixed-vs-specialists/` | One Mixed CT+MRI model against CT-only and MRI-only models (equivalence test), with the retraining check and the 1000-epoch run | jobs 02-06 | 5, 6, 7, 8 |
| Error analysis | `studies/error-analysis/` | Where the Mixed model loses Dice | steps 10, 15, 16 | 9 (its output) |
| ResEnc L, Round 1 | `studies/resencl-fold1/` | nnU-Net's Residual Encoder U-Net L against the default network | step 11; jobs 07-09 | 7, 12, 13, 14 |
| Spot-first sampling | `studies/spot-first-sampling/` | A trainer that centres patches on bleed spots | steps 17, 18; jobs 10-12 | 7, 9, 12, 13, 14, 19 |
| Network comparison | `studies/network-comparison/` | nnU-Net, ResEnc L, ResEnc XL, Attention U-Net, MedNeXt-L k3; 250 and 1000 epochs | steps 20, 21, 37; jobs 13-20, 27, 28 | 7, 12, 13, 14 |
| ResEnc L, five rounds | `studies/resencl-five-folds/` | ResEnc L against nnU-Net on all five rounds | steps 22, 33, 34; jobs 21, 22 (training through job 15 of the network comparison) | 7, 12, 13, 14 |
| Hospital-grouped cross-validation | `studies/hospital-grouped-cv/` | Folds that hold out whole hospitals | steps 23, 24, 25, 38; jobs 23-26 | 2, 7, 12, 13, 14 |

`paper/` turns the results into the paper's tables and figures: significance tests (30-32), the qualitative figures (35, 36), the examples (26-29), the figure scripts (`make_*.py`) and the scripts of the first two qualitative-figure versions (`figures/qualitative-v1-v2/`). They only read the results and write into `ESCAPE-NA1 HT PROJECT`.

## Pipeline steps

| Step | Script | Where | Writes |
|---|---|---|---|
| 1 | `preprocessing/scripts/01-build-cases.py`: the project's cases and tables from ESCAPE-NA1 CURATED | PC | `01 - Cases/`, `02 - Tables/Cases.csv` |
| 2 | `preprocessing/scripts/02-make-folds.py`: the five patient-level cross-validation folds | PC | `03 - Splits/` |
| 3 | `preprocessing/scripts/03-export-nnunet.py`: export to nnU-Net's format | PC | `04 - nnU-Net Inputs/` |
| 4 | `preprocessing/scripts/04-preprocess-nnunet.py` (job `preprocessing/slurm/01-preprocess.sbatch`): nnU-Net planning and preprocessing | ARC | `nnUNet_preprocessed/` |
| 5 | `src/train/05-train-round.py`: one model, one round (job array `studies/mixed-vs-specialists/slurm/03-train.sbatch`) | ARC | `nnUNet_results/` |
| 6 | `src/train/06-predict-round.py`: that round's test patients, run by the same task after its training | ARC | `predictions/` |
| 7 | `src/evaluate/07-evaluate.py`: every prediction scored against the radiologist's mask (Dice, volumes), after checking that no test patient was in its training | ARC | `results/` |
| 8 | `src/evaluate/08-statistics.py`: the equivalence test, failures, Bland-Altman, retraining check; `Results Report.md` and the W&B run `evaluation` (steps 7 and 8 run as one job, after a known-answer test of their code) | ARC, then copied to the PC | `results/`, then `05 - Results/` |
| 12, 13 | `src/train/12-train-variant.py`, `13-predict-variant.py`: the same for any other network or trainer (Studies 1-3) | ARC | `improve/`, `hospout/` |
| 9, 14, 19 | `src/evaluate/`: error analysis by bleed component, a variant against nnU-Net, spot errors | ARC or PC | `results/` |

## Running on the PC (steps 1-3)

Python 3.10 or newer, then `pip install -r requirements.txt`.

```
python preprocessing/scripts/01-build-cases.py      # add --max-seconds 150 to copy in parts
python preprocessing/scripts/02-make-folds.py
python preprocessing/scripts/03-export-nnunet.py    # --workers 2, --max-seconds 150 to export in parts
```

The scripts find the data folders next to this one (`../ESCAPE-NA1 CURATED`, `../ESCAPE-NA1 HT PROJECT`). Anywhere else, set the environment variables `ESCAPE_CURATED` and `ESCAPE_PROJECT`. They only ever write inside ESCAPE-NA1 HT PROJECT; CURATED is read-only.

## Running on ARC (step 4 onwards)

Everything lives in one private folder, `~/ensf620/ESCAPE-NA1-HT` (see `config/arc.env`); the Python environment comes from `requirements-cluster.txt` (exact versions, tested together). Training charts and the evaluation's summary go to W&B, project `ESCAPE-NA1-HT`: only numbers and settings, never images or patient IDs.

<details>
<summary><b>ARC jobs, copy commands and W&B login</b></summary>

Job scripts for ARC sit in `preprocessing/slurm/` and in each study's `slurm/`. Submit them from `~/ensf620/ESCAPE-NA1-HT`; each writes its log to `~/ensf620/ESCAPE-NA1-HT/logs/<job name>-<job ID>.out`.

| Job | What it does | Asks for | When |
|---|---|---|---|
| `preprocessing/slurm/00-setup-env.sbatch` | Builds the Python environment (`~/ensf620/ESCAPE-NA1-HT/venv`) from `requirements-cluster.txt`, adds the W&B trainers (`src/nnunet/`) to nnU-Net, then runs `src/tests/run-synthetic-test.sh`: the whole pipeline on fake data, including a 1-epoch CPU training with W&B (offline) and a prediction. Log ends with `SETUP OK`. | `cpu2019`, 8 CPUs, 16 GB, 2 h | once; again when `requirements-cluster.txt` or `src/nnunet/` changes (it then only installs what changed) |
| `preprocessing/slurm/01-preprocess.sbatch` | Step 4 on the real data: checks the copy (MD5 of every file), runs nnU-Net planning and preprocessing for Mixed, CT and MRI, puts our rounds in place. Summary: `nnUNet_preprocessed/Preprocessing Report.md`. | `cpu2019`, 8 CPUs, 60 GB, 4 h | once, before training |
| `studies/mixed-vs-specialists/slurm/02-pilot.sbatch` | GPU pilot: trains the Mixed model on Round 1 for 5 epochs (instead of 250) with `src/train/05-train-round.py`, then predicts Round 1's test cases. Measures the time per epoch and the GPU memory, CPUs and RAM used; its files go to `pilot/`, apart from the real runs. Log ends with `PILOT DONE`. | 1 GPU (A100, H100 or L40S, whichever starts first), 12 CPUs, 64 GB, 2 h | once, before the training array |
| `studies/mixed-vs-specialists/slurm/03-train.sbatch` | Step 5, one job array: each task trains one model for one round (`src/train/05-train-round.py`), then predicts that round's test cases (`src/train/06-predict-round.py`). Tasks 1-5 = Mixed Rounds 1-5, 6-10 = CT, 11-15 = MRI. A finished training is not repeated; existing predictions are kept. Log of each task ends with `TASK DONE`. | per task: 1 GPU, 12 CPUs, 64 GB, 6 h; at most 4 tasks at once | Mixed (tasks 1-5), then CT and MRI (tasks 6-15) |
| `preprocessing/slurm/unpack.sbatch` | One-time unpack of a dataset's preprocessed files (`preprocessing/scripts/unpack-datasets.py`), so that several trainings of that dataset can start at the same moment without writing the same files. CT and MRI by default; the pilot already unpacked Mixed. Log ends with `UNPACK DONE`. | `cpu2019`, 8 CPUs, 32 GB, 1 h | once, before the first CT and MRI trainings |
| `studies/mixed-vs-specialists/slurm/04-evaluate.sbatch` | Steps 7 and 8: first a known-answer test of the evaluation code on synthetic data (`src/tests/run-evaluation-test.sh`), then every prediction in `predictions/` scored against the radiologist's masks (`src/evaluate/07-evaluate.py`), then the statistics (`src/evaluate/08-statistics.py`): `results/Results Report.md`, `Summary.json`, figures, and the W&B run `evaluation`. A comparison whose trainings are not all finished shows as pending. Log ends with `EVALUATION DONE`. | `cpu2019`, 8 CPUs, 16 GB, 1 h | any time (it redoes everything in a few minutes); the final results once all trainings are done |
| `studies/mixed-vs-specialists/slurm/05-repeat.sbatch` | The retraining check: trains one model for one round a second time, from a different random start (Mixed, Round 1 by default), into `repeat/nnUNet_results/`, then predicts that round's test patients into `predictions/Mixed-repeat/round_1/`. The original trainings are not touched. W&B run `Mixed-round1-repeat`, group `repeat`. Log ends with `REPEAT DONE`. | 1 GPU, 12 CPUs, 64 GB, 6 h | once, then the evaluation again |
| `studies/mixed-vs-specialists/slurm/06-longer.sbatch` | Exploratory, outside the study's comparison: trains one model for one round from scratch for 1000 epochs, nnU-Net's default length (Mixed, Round 1 by default), into `longer/nnUNet_results/`, then predicts that round's test patients into `predictions/Mixed-1000epochs/round_1/`. The evaluation reports it in its own section. W&B run `Mixed-round1-1000epochs`, group `longer`. Log ends with `LONGER TRAINING DONE`. | 1 GPU, 12 CPUs, 64 GB, 16 h | once, then the evaluation again |

`single` can't be used: ARC refuses jobs with 8 CPUs there.

#### 1. Copy to ARC

Once, on ARC: `mkdir -p ~/ensf620/ESCAPE-NA1-HT/logs && chmod 700 ~/ensf620/ESCAPE-NA1-HT` (the folder is then private to you).

Then from WSL Ubuntu on the office PC (on campus or VPN). Keep the `/` at the end of each source; run the code line again after every code change (only changed files are sent):

```bash
rsync -rth --partial --info=progress2 --chmod=D700,F600 "/mnt/e/ESCAPE-NA1/ESCAPE-NA1 HT PROJECT/04 - nnU-Net Inputs/" yassien.tawfik@arc.ucalgary.ca:ensf620/ESCAPE-NA1-HT/inputs/
rsync -rth --partial --info=progress2 --chmod=D700,F600 "/mnt/e/ESCAPE-NA1/ESCAPE-NA1 HT CODE/" yassien.tawfik@arc.ucalgary.ca:ensf620/ESCAPE-NA1-HT/code/
```

#### 2. Submit (on ARC)

```bash
cd ~/ensf620/ESCAPE-NA1-HT
setup=$(sbatch --parsable code/preprocessing/slurm/00-setup-env.sbatch)
sbatch --dependency=afterok:$setup code/preprocessing/slurm/01-preprocess.sbatch
squeue --me
```

The preprocessing job waits (`PD (Dependency)`) until the setup job succeeds. If the setup fails, it never starts: cancel it with `scancel <job ID>`, read the setup log, fix, and submit both again.

#### 3. W&B login (once, on the ARC login node, after the setup job)

```bash
module load python/3.12.5
source ~/ensf620/ESCAPE-NA1-HT/venv/bin/activate
wandb login
```

Paste your API key when asked. It is saved in `~/.netrc`, readable only by you; it never goes into the code or git. Without a login, training still runs, just without charts.

#### 4. GPU pilot (on ARC)

```bash
cd ~/ensf620/ESCAPE-NA1-HT
sbatch code/studies/mixed-vs-specialists/slurm/02-pilot.sbatch
squeue --me --start                     # estimated start time while it waits
```

Afterwards: `tail -n 25 logs/ht-pilot-<job ID>.out` (time per epoch and the estimate for 250 epochs), `seff <job ID>`, and the run `pilot-Mixed-round1` in W&B (project `ESCAPE-NA1-HT`). GPU partitions allow at most 24 hours per job and 4 GPUs per user at once.

Pilot result (2026-10-20, L40S): 33 s per epoch (about 2.3 h for 250), 11 GB of GPU memory, 42 GB of RAM, 69 test cases predicted in 9 min; a full run is about 2.6 h.

#### 5. Training (on ARC)

```bash
cd ~/ensf620/ESCAPE-NA1-HT
sbatch code/studies/mixed-vs-specialists/slurm/03-train.sbatch                    # tasks 1-5: Mixed, Rounds 1-5
squeue --me                                          # running tasks show as <array ID>_<task>
```

CT and MRI: unpack their data once, and let the trainings wait for it:

```bash
unpack=$(sbatch --parsable code/preprocessing/slurm/unpack.sbatch)
sbatch --dependency=afterok:$unpack --array=6-15 code/studies/mixed-vs-specialists/slurm/03-train.sbatch
```

Without `%4` after the task numbers, as many tasks run at once as ARC gives GPUs (at most 4 per GPU partition). A task that failed or ran out of time is submitted again on its own, e.g. `sbatch --array=3 code/studies/mixed-vs-specialists/slurm/03-train.sbatch`: it continues from its last checkpoint (saved every 50 epochs).

#### 6. Evaluation (steps 7 and 8)

Once, from WSL Ubuntu on the office PC: copy `Cases.csv` (MRI sequence and bleed type of each patient, for the failure breakdowns) into `tables/` on ARC:

```bash
rsync -th --chmod=D700,F600 "/mnt/e/ESCAPE-NA1/ESCAPE-NA1 HT PROJECT/02 - Tables/Cases.csv" yassien.tawfik@arc.ucalgary.ca:ensf620/ESCAPE-NA1-HT/tables/
```

Then on ARC:

```bash
cd ~/ensf620/ESCAPE-NA1-HT
sbatch code/studies/mixed-vs-specialists/slurm/04-evaluate.sbatch
tail -n 25 logs/ht-evaluate-<job ID>.out                # the answer, or what it is still waiting for
cat "results/Results Report.md"
```

To run it as soon as a training array ends: `sbatch --dependency=afterany:<array ID> code/studies/mixed-vs-specialists/slurm/04-evaluate.sbatch`. In W&B the run is `evaluation` (`evaluation-partial` while trainings are missing), group `evaluation`: summary numbers and tables only.

Copy the results back to the PC (from WSL Ubuntu); `Per-Patient Metrics.csv` and `Paired Differences.csv` hold Case IDs, so they stay on ARC and the PC:

```bash
rsync -rth --partial --info=progress2 yassien.tawfik@arc.ucalgary.ca:ensf620/ESCAPE-NA1-HT/results/ "/mnt/e/ESCAPE-NA1/ESCAPE-NA1 HT PROJECT/05 - Results/"
```

#### 7. Retraining check (on ARC)

One round trained a second time from a different random start, to see how much the results move from retraining alone. The evaluation waits for it, then fills in section 4 of `results/Results Report.md`:

```bash
cd ~/ensf620/ESCAPE-NA1-HT
rep=$(sbatch --parsable code/studies/mixed-vs-specialists/slurm/05-repeat.sbatch Mixed 1)
sbatch --dependency=afterok:$rep code/studies/mixed-vs-specialists/slurm/04-evaluate.sbatch
```

#### 8. Longer training (on ARC, exploratory)

The same model and round trained from scratch for 1000 epochs instead of 250, to see whether longer training helps. It stays outside the equivalence test, which keeps 250 epochs for all three models; the evaluation reports it in section 7, next to the retraining check (section 4), which shows how much a round changes by chance alone. About 4.5 h on an H100, 9.5 h on an L40S:

```bash
cd ~/ensf620/ESCAPE-NA1-HT
long=$(sbatch --parsable code/studies/mixed-vs-specialists/slurm/06-longer.sbatch Mixed 1)
sbatch --dependency=afterok:$long code/studies/mixed-vs-specialists/slurm/04-evaluate.sbatch
```

#### 9. Check

```bash
tail -n 3 logs/ht-setup-*.out           # ... SETUP OK
tail -n 3 logs/ht-preprocess-*.out      # ... PREPROCESSING DONE
cat "nnUNet_preprocessed/Preprocessing Report.md"
tail -n 4 logs/ht-train-<array ID>_*.out   # ... TASK DONE for each task
tail -n 3 logs/ht-evaluate-*.out        # ... EVALUATION DONE
tail -n 3 logs/ht-repeat-*.out          # ... REPEAT DONE
tail -n 3 logs/ht-longer-*.out          # ... LONGER TRAINING DONE
sacct -j <array ID> -X --format=JobID,State,ExitCode,Elapsed,NodeList
seff <job ID>                           # time and memory really used, to size the next jobs
```

</details>

## Tests

<details>
<summary><b>The synthetic-data tests</b></summary>

`src/tests/`: the whole pipeline on synthetic data with known answers, so the code can be checked without patient data. Each study's own checks are in its `tests/` folder; the job that uses them runs them first.

| File | What it does |
|---|---|
| `make-synthetic-project.py` | Makes a fake project (36 CT + 24 MRI head scans with known bleed masks) with the same layout and tables as ESCAPE-NA1 HT PROJECT. |
| `run-synthetic-test.sh` | Runs steps 2, 3, 4 and 6 on it, with a 1-epoch CPU training of the Mixed model for Round 1 in between (W&B trainer, W&B offline: no login or network needed), then the checks. Ends with `SYNTHETIC TEST PASSED`. |
| `check-synthetic-run.py` | The checks: training used our Round 1 split (not one nnU-Net made itself); the predictions are exactly Round 1's test cases, none seen in training; every prediction is on its mask's grid and holds only 0 and 1; W&B started and wrote the run's files. |
| `check-statistics.py` | Known-answer checks of the evaluation's measurements and statistics, on numbers alone: Dice and volumes; the reading of an interval (Table 1 of the proposal) and the answer; the bootstrap interval (exact when every patient's difference is the same, close to the t-interval on normal data, covering the true mean about 90% of the time in 400 simulated studies); the two one-sided tests; Bland-Altman ratios; bleed-size thirds. |
| `evaluation-known-answers.py` | Makes predictions by hand from the synthetic masks, so every Dice score, verdict and volume ratio is known in advance, then checks what steps 7 and 8 report. Scenarios: one model enough (Equivalent on CT, Better on MRI, with a repeat run and a longer training made with another trainer, reported apart); not shown to be enough (Worse on CT, Inconclusive on MRI); trainings still missing (pending, a round made with another trainer left out); a prediction on the wrong grid (step 7 must stop). Also checks that no Case ID reaches the report, the summary or W&B. |
| `run-evaluation-test.sh` | Runs the evaluation test: synthetic project, steps 2 and 3, `check-statistics.py`, then each scenario through steps 7 and 8 (W&B offline). Ends with `EVALUATION TEST PASSED` (about 30 s). `studies/mixed-vs-specialists/slurm/04-evaluate.sbatch` runs it before every real evaluation. |

On ARC the setup job runs the pipeline test (`preprocessing/slurm/00-setup-env.sbatch`), and the evaluation job the evaluation test (`studies/mixed-vs-specialists/slurm/04-evaluate.sbatch`). To run them by hand, inside a job or `salloc` session with the environment active: `bash src/tests/run-synthetic-test.sh <new empty folder>` or `bash src/tests/run-evaluation-test.sh <new empty folder>`.

</details>

## Rules

- `config/study.ini` is decided before training and not changed afterwards.
- The folds are locked once training starts: `02-make-folds.py` refuses to overwrite a different `Folds.csv` unless given `--replace`.
- Preprocessing is locked once training starts: `04-preprocess-nnunet.py` refuses to run when trained models exist.
- Commit the fingerprint from `03 - Splits/Folds.sha256`, never the folds file itself (it lists patient IDs).
- Never commit images, masks, tables or figures made from patient scans; `.gitignore` blocks them, and only the summary figures in `docs/figures/` are allowed.

## Contributors

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/YassienTawfikk">
        <img src="https://github.com/YassienTawfikk.png?size=200" width="120" alt="Yassien Tawfik"><br>
        <b>Yassien Tawfik</b>
      </a><br>
      <sub>MSc student, Biomedical Engineering<br>University of Calgary</sub>
    </td>
  </tr>
</table>
