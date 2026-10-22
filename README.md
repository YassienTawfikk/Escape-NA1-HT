# ESCAPE-NA1 HT CODE

Code for the ENSF 620 project *Can One Model Segment Haemorrhagic Transformation on CT and MRI?* It builds the project data from ESCAPE-NA1 CURATED, makes the cross-validation folds and exports to nnU-Net (on the office PC), then preprocesses, trains, predicts and evaluates on ARC.

**No patient data goes in this folder or in git.** The data lives in `ESCAPE-NA1 HT PROJECT` (and, on ARC, in `~/ensf620/ESCAPE-NA1-HT`).

## Layout

| Folder | What it holds |
|---|---|
| `config/` | `study.ini`: every fixed choice (data, folds, preprocessing, training, analysis). `arc.env`: the folders on ARC. |
| `scripts/` | The steps, run in order; `common.py` holds the shared helpers. |
| `nnunet/` | Add-on for nnU-Net: trainers that train exactly like nnU-Net's own and also send their training charts to W&B (`nnUNetTrainer_WandB.py`), and `install.sh`, which puts them where nnU-Net looks for trainers. |
| `slurm/` | Job scripts for ARC. |
| `tests/` | The whole pipeline, and the evaluation, on synthetic data with known answers (no patient data). |

## Steps

| Step | Script | Where | Writes | Status |
|---|---|---|---|---|
| 1 | `scripts/01-build-cases.py` | PC | `01 - Cases/`, `02 - Tables/Cases.csv` | done |
| 2 | `scripts/02-make-folds.py` | PC | `03 - Splits/` | done |
| 3 | `scripts/03-export-nnunet.py` | PC | `04 - nnU-Net Inputs/` | done |
| 4 | `scripts/04-preprocess-nnunet.py` (job `slurm/01-preprocess.sbatch`) | ARC | `~/ensf620/ESCAPE-NA1-HT/nnUNet_preprocessed/` | done |
| 5 | `scripts/05-train-round.py`: one model, one round. GPU pilot (`slurm/02-pilot.sbatch`) done; the trainings run as one job array (`slurm/03-train.sbatch`): Mixed first, then CT and MRI; then 1 repeat run (`slurm/05-repeat.sbatch`: Mixed, Round 1, from a different random start); exploratory: Mixed, Round 1 for 1000 epochs (`slurm/06-longer.sbatch`) | ARC | `~/ensf620/ESCAPE-NA1-HT/nnUNet_results/`, repeat in `repeat/`, 1000 epochs in `longer/` | 15 trainings done; repeat and 1000 epochs ready |
| 6 | `scripts/06-predict-round.py`: each round's test cases, run by the same array task after its training | ARC | `~/ensf620/ESCAPE-NA1-HT/predictions/` | done with each training |
| 7 | `scripts/07-evaluate.py`: every prediction scored against the radiologist's mask (Dice, volumes), after checks that each round's test patients were never in its training | ARC | `~/ensf620/ESCAPE-NA1-HT/results/` | done |
| 8 | `scripts/08-statistics.py`: the equivalence test (Table 1 of the proposal), other margins, failures, Bland-Altman, retraining check, longer training (exploratory); `Results Report.md` and the W&B run `evaluation`. Steps 7 and 8 run as one job (`slurm/04-evaluate.sbatch`), after a known-answer test of their code | ARC, then copied to the PC | `results/`, then `05 - Results/` | done; again after the repeat |

## Running on the PC (steps 1-3)

Python 3.10 or newer, then `pip install -r requirements.txt`.

```
python scripts/01-build-cases.py      # add --max-seconds 150 to copy in parts
python scripts/02-make-folds.py
python scripts/03-export-nnunet.py    # --workers 2, --max-seconds 150 to export in parts
```

The scripts find the data folders next to this one (`../ESCAPE-NA1 CURATED`, `../ESCAPE-NA1 HT PROJECT`). Anywhere else, set the environment variables `ESCAPE_CURATED` and `ESCAPE_PROJECT`. They only ever write inside ESCAPE-NA1 HT PROJECT; CURATED is read-only.

## Running on ARC (step 4 onwards)

Everything lives in one private folder, `~/ensf620/ESCAPE-NA1-HT` (see `config/arc.env`); the Python environment comes from `requirements-cluster.txt` (exact versions, tested together). Training charts and the evaluation's summary go to W&B, project `ESCAPE-NA1-HT`: only numbers and settings, never images or patient IDs. See `slurm/README.md` for the copy commands, the W&B login and the jobs.

## Rules

- `config/study.ini` is decided before training and not changed afterwards.
- The folds are locked once training starts: `02-make-folds.py` refuses to overwrite a different `Folds.csv` unless given `--replace`.
- Preprocessing is locked once training starts: `04-preprocess-nnunet.py` refuses to run when trained models exist.
- Commit the fingerprint from `03 - Splits/Folds.sha256`, never the folds file itself (it lists patient IDs).
