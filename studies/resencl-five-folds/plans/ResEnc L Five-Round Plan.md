# ResEnc L Five-Round Plan

Saved 16 November 2026, while the ResEnc L trainings of Rounds 2–5 were queued (jobs 51363479 to 51363486) and before any of them had produced a prediction. No Rounds 2–5 result of ResEnc L existed when this plan was fixed. The only ResEnc L test results that existed were Round 1's (250 epochs: 3–4 November 2026; 1,000 epochs: 15 November 2026).

Part 1 is the plan as set by Yassien. Part 2 gives the technical definitions needed to compute it, fixed at the same time.

## Part 1. The plan

### Why

ResEnc L was chosen on Round 1's 69 test patients. Rounds 2–5 (275 patients) played no part in that choice, so they are the clean test of whether its gains hold. The two gains to test: Dice (+0.015 on Round 1 at 250 epochs) and fewer scans with an invented spot (43 → 33 on Round 1 at 1,000 epochs).

### Training

- Mixed model, plans `nnUNetResEncUNetLPlans`, the study's 250-epoch trainer (`nnUNetTrainer_250epochs_WandB`), Rounds 2, 3, 4 and 5. Round 1 already exists; it is not retrained or overwritten.
- `studies/network-comparison/slurm/15-train-architecture.sbatch` as it is, submitted by `studies/resencl-five-folds/slurm/21-submit-resencl-rounds.sh` (one resume job per training; partitions gpu-a100, gpu-h100, gpu-l40).

### Evaluation

- **Main analysis, Rounds 2–5 only (275 patients):** ResEnc L minus default, per patient, paired, mean with 90% bootstrap interval (10,000 resamples, seed 620). Also CT and MRI separately, and patients better / worse.
- **Key secondary, same patients:** scans with at least one invented spot, precision, sensitivity, false-positive and false-negative volume, spots found by size band, NSD at 2 mm, HD95. The same definitions and code as the 1,000-epoch report.
- **All 5 rounds (344 patients):** the same tables, labelled as including Round 1, where ResEnc L was chosen.
- **Subgroups (descriptive):** CT/MRI, GRE/SWI, HI/PH, bleed-size thirds.
- **Noise floor:** the Round 1 retraining row, labelled as Round 1 only.
- **Sensitivity:** if each case's hospital is available in the case tables, also give a hospital-level bootstrap interval for the main result. If not, say so; do not look for it in patient-level files outside the code folder.
- The default model's 5-round predictions are the study's existing ones; they are not rerun.
- No verdict words.

### Tests

- Reproduction check before any new number: Round 1 alone must reproduce ResEnc L vs default at 250 epochs, +0.015 (90% interval +0.005 to +0.026). If it does not, stop.

## Part 2. Definitions (fixed with the plan)

### Runs

| Run | What | Rounds | Predictions | Scores |
|---|---|---|---|---|
| `Mixed` | Default nnU-Net, 250 epochs (the study's) | 1–5 | `predictions/Mixed/round_<k>/` | `results/Per-Patient Metrics.csv` (study, only read) |
| `Mixed-ResEncL` | ResEnc L, 250 epochs | 1–5 (Round 1 from 4 Nov; Rounds 2–5 new) | `improve/predictions/Mixed-ResEncL/round_<k>/` | step 7 (unchanged) into `improve/results-resencl-rounds/Per-Patient Metrics.csv` |
| `Mixed-repeat` | Default retrained once (noise floor) | 1 only | `predictions/Mixed-repeat/round_1/` | `results/Per-Patient Metrics.csv` |

- **Patients:** each round's test patients from `inputs/splits/Dataset801_HTMixed/test_cases.json`. Main set: Rounds 2–5. Full set: Rounds 1–5. The counts are taken from that file and printed (expected 275 and 344).
- **Completeness:** every patient of the set must have a step 7 score for both runs, in the same round and against the same mask. If any is missing, the job stops and nothing is evaluated (no partial analysis).

### Metrics and statistics

- Every per-patient metric, its direction and its handling of empty predictions are those of `Architecture Evaluation Plan.md` Part 2, computed by step 21's own functions (`count_metrics`, `case_metrics`, `surface_metrics`, `paired`, `describe`, `bland_altman`); spots by step 9's definitions through step 19's `model_errors`; size bands `SPOT_BINS` (step 9).
- **Bootstrap labels** (they set the random stream of step 8's `bootstrap_means`):
  - Dice: `five-round <set>: variant Mixed-ResEncL vs Mixed: all`, and `...: Scan type: CT` etc. for groups (step 14's pattern with a prefix), through step 14's `compare`.
  - Other metrics: `five-round <set>: variant Mixed-ResEncL vs Mixed: <metric>: all` or `...: <metric>: Scan type: CT`.
  - `<set>` is `rounds 2-5` or `rounds 1-5`.
- **Count metrics** (spots found, invented spots, scans with an invented spot, Dice 0, Dice below 0.5, empty predictions): difference in totals, interval = number of patients × the interval of the mean.
- **Subgroups** (descriptive, n shown): Scan type (CT, MRI); MRI sequence (GRE, SWI, Other MRI) from `Cases.csv` "Sequence Group"; Bleed type (HI, PH, Other) from "Bleed Group"; bleed-size thirds with the cuts in the study's `results/Summary.json` (`bleed_size_cuts_ml`) applied to each patient's reference volume from `Export Log.csv`.
- **By round (descriptive):** the Dice difference of each round on its own, Round 1 marked as the round where ResEnc L was chosen. Labels: Round 1 uses step 14's own label (`variant Mixed-ResEncL vs Mixed: all`), so its row is the reproduction check's number; Rounds 2–5 use `variant Mixed-ResEncL vs Mixed: Round <k>: all`.
- **Noise floor:** `Mixed-repeat` minus `Mixed` on Round 1's 69 patients, every metric, with step 21's labels (`variant Mixed-repeat vs Mixed: ...`), shown beside each comparison and labelled "Round 1 only".
- **Hospital-level bootstrap** (main Dice result, Rounds 2–5, all patients): only if `tables/Cases.csv` has a filled "Hospital" column for every patient. Hospitals are resampled with replacement (as many as there are), all patients of each drawn hospital are pooled, and the statistic is the mean patient difference of the pool; 10,000 resamples; random stream `np.random.default_rng([620, zlib.crc32(label)])` with label `five-round rounds 2-5: hospital bootstrap: Dice: all`; 90% percentile interval. Reported with the number of hospitals and the smallest and largest number of patients per hospital; hospital codes are not printed. Not computed with fewer than 2 hospitals. If the column is missing or incomplete, the report says so.

### Reproduction check

- Round 1 patients only, ResEnc L minus default at 250 epochs, with step 14's own `compare` and labels (`variant Mixed-ResEncL vs Mixed: all`, `...: Scan type: CT`, `...: Scan type: MRI`).
- Must give, rounded to 3 decimals: all +0.015 (+0.005 to +0.026), CT +0.016, MRI +0.015.
- Run on the scores of 4 November (`improve/results/Per-Patient Metrics.csv`) in the check mode, and on the new scores before the evaluation. A mismatch stops the job before any new number.

### Outputs

- `improve/results-resencl-rounds/`: "ResEnc L Five-Round Report.md" and "ResEnc L Five-Round Summary.json" (summary numbers only; the JSON unrounded).
- `Per-Patient Metrics.csv` and `Evaluated Runs.json` (step 7) hold Case IDs and stay on ARC.

### Code (new files only)

- `studies/resencl-five-folds/scripts/22-compare-resencl-rounds.py` (imports steps 21, 14, 8 and 19; new code: the round handling, the hospital bootstrap and the report).
- `studies/resencl-five-folds/slurm/22-evaluate-resencl-rounds.sbatch <check|evaluate>`.
- `studies/resencl-five-folds/tests/resencl-rounds-tests.py` (known answers for the hospital bootstrap and the patient sets) and `studies/resencl-five-folds/tests/run-resencl-rounds-test.sh` with `studies/resencl-five-folds/tests/resencl-rounds-known-answers.py` (synthetic end-to-end test).
