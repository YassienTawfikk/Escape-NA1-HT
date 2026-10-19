# ESCAPE-NA1 HT CODE

Code for the ENSF 620 project *Can One Model Segment Haemorrhagic Transformation on CT and MRI?* It builds the project data from ESCAPE-NA1 CURATED and makes the cross-validation folds; later it exports to nnU-Net, trains on ARC or DRAC, predicts, evaluates and runs the statistics.

**No patient data goes in this folder or in git.** The data lives in `ESCAPE-NA1 HT PROJECT`.

## Layout

| Folder | What it holds |
|---|---|
| `config/` | `study.ini`: every fixed choice (data, folds, preprocessing, training, analysis). Cluster settings come later. |
| `scripts/` | The steps, run in order; `common.py` holds the shared helpers. |
| `slurm/` | Job scripts for ARC / DRAC (later). |
| `tests/` | Synthetic data with known answers (later). |

## Steps

| Step | Script | Writes in ESCAPE-NA1 HT PROJECT | Status |
|---|---|---|---|
| 1 | `scripts/01-build-cases.py` | `01 - Cases/`, `02 - Tables/Cases.csv` | done |
| 2 | `scripts/02-make-folds.py` | `03 - Splits/` | done |
| 3 | `scripts/03-export-nnunet.py` | `04 - nnU-Net Inputs/` | done |
| 4 | Train: one Slurm job array, 16 runs (3 models x 5 rounds + 1 repeat) | cluster | later |
| 5 | Predict each round's test fold | `05 - Results/` | later |
| 6 | Evaluate and statistics | `05 - Results/` | later |

## Running

Python 3.10 or newer, then `pip install -r requirements.txt`.

```
python scripts/01-build-cases.py      # add --max-seconds 150 to copy in parts
python scripts/02-make-folds.py
python scripts/03-export-nnunet.py    # --workers 2, --max-seconds 150 to export in parts
```

The scripts find the data folders next to this one (`../ESCAPE-NA1 CURATED`, `../ESCAPE-NA1 HT PROJECT`). Anywhere else, set the environment variables `ESCAPE_CURATED` and `ESCAPE_PROJECT`. They only ever write inside ESCAPE-NA1 HT PROJECT; CURATED is read-only.

## Rules

- `config/study.ini` is decided before training and not changed afterwards.
- The folds are locked once training starts: `02-make-folds.py` refuses to overwrite a different `Folds.csv` unless given `--replace`.
- Commit the fingerprint from `03 - Splits/Folds.sha256`, never the folds file itself (it lists patient IDs).
