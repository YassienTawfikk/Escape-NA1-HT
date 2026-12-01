# Hospital-Out Plan

Saved 17 November 2026, while the 10 hospital-out trainings were queued or running (jobs 51376544 to 51376563, submitted 17 November 2026, 01:07 Alberta time) and before any hospital-out prediction had been scored. No hospital-out result existed when this plan was fixed.

Part 1 is the plan as set by Yassien. Part 2 gives the technical definitions needed to compute it, fixed at the same time.

## Part 1. The plan

### Question

How much does Dice change when the model has never seen the patient's hospital or, outside North America, the patient's country and continent?

### What this is, and is not

Internal-external cross-validation within one trial: the same imaging protocol, the same core lab and the same annotator throughout. It is **not** external testing, and must never be called that.

### Design (approved; locked)

- 5 new folds (`studies/hospital-grouped-cv/scripts/23-make-hospital-out-folds.py`, seed 620). Round k trains on the other 4 folds and tests on fold k.
- Canada and US: grouped by hospital (a hospital's patients are always in one fold).
- Outside North America, grouped by country, with fixed placements: Fold 1 all of Europe (Germany 23, Ireland 3, Sweden 2, UK 1), Fold 2 Korea (19), Fold 3 Australia (19). Folds 4–5 are North American only.
- Fold sizes as locked: 70, 69, 67, 67, 71 patients. `Hospital-Out Folds.csv` SHA-256 `99047fa12f6dc8eafa8cfc24fe35c5f997969bddb6a8b0c22d5dcfe5ee04c679`.
- Validation: about 10% of each round's training patients, chosen as `02-make-folds.py` chooses them.
- Models: the default nnU-Net (`nnUNetPlans`) and ResEnc L (`nnUNetResEncUNetLPlans`), both `nnUNetTrainer_250epochs_WandB`, 250 epochs, Mixed model, 5 rounds each (10 trainings). The existing preprocessed data and plans are reused (option B: improve's copy of the data was checked identical to the study's on 17 November 2026: 344 of 344 images, masks, ground-truth masks and properties; 7 of 7 plans and dataset checks).

### Decisions of 17 November 2026

- The folds are locked as they are, although whole hospitals and countries leave some imbalance: MRI GRE HI 9–17 per fold (about 12 expected), CT middle third 10–16 (about 14), bleeds under 1 mL 2–12 (about 9).
- Each fold's case mix is reported in an appendix table.
- Region results are reported only as paired differences, never as raw means.

### Main analysis (for each model)

- Per patient: Dice with the hospital or country held out minus Dice from the existing cross-validation, same model. Pairs are matched by Case ID, not by round.
- Mean difference with a 90% hospital-level bootstrap interval (10,000 resamples, seed 620), plus the patient-level interval.
- No pass/fail rule: this is a study, not a test.
- Existing cross-validation predictions to pair with:
  - default: the study's `predictions/Mixed/round_k`;
  - ResEnc L: `improve/predictions/Mixed-ResEncL/round_k`.

### Secondary analysis

ResEnc L minus default, both held out: does the ResEnc L gain survive unseen hospitals? Shown beside the same comparison in cross-validation on the same patients.

### Subsets (all descriptive)

- North America (277): unseen hospital.
- Europe (29), Korea (19), Australia (19): unseen country and continent.
- All 67 outside North America, pooled.
- Ireland, Sweden and the UK individually, without intervals.
- Also by CT/MRI, GRE/SWI and HI/PH/Other.

### Metrics

The same set and definitions as the ResEnc L five-round report: Dice (primary), precision, sensitivity, false-positive and false-negative volume, scans with an invented spot, spots found by size band, NSD at 2 mm, HD95, Dice below 0.5, volume bias.

### Noise floor

The Round 1 retraining row (the default network retrained from a new random start on the study's Round 1), labelled as such.

### Tests

- Fold builder: done before the folds were locked (`studies/hospital-grouped-cv/tests/hospital-out-folds-tests.py`).
- Before any new number, the scoring code must reproduce the known Round 1 result: ResEnc L minus default at 250 epochs = +0.015 (90% interval +0.005 to +0.026). If it does not, stop and report.

## Part 2. Definitions (fixed with the plan)

### Runs

| Name in the report | What | Predictions | Scores (step 7) |
|---|---|---|---|
| Default, held out | default nnU-Net, hospital-out rounds | `hospout/predictions/Mixed-Default/round_<k>/` | `hospout/results/Per-Patient Metrics.csv`, run `Mixed-Default` |
| ResEnc L, held out | ResEnc L, hospital-out rounds | `hospout/predictions/Mixed-ResEncL/round_<k>/` | `hospout/results/Per-Patient Metrics.csv`, run `Mixed-ResEncL` |
| Default, cross-validation | the study's Mixed model | `predictions/Mixed/round_<k>/` | `results/Per-Patient Metrics.csv`, run `Mixed` (only read) |
| ResEnc L, cross-validation | ResEnc L, study rounds | `improve/predictions/Mixed-ResEncL/round_<k>/` | `improve/results-resencl-rounds/Per-Patient Metrics.csv`, run `Mixed-ResEncL` (only read) |
| Default, retrained (noise floor) | the study's retraining, Round 1 | `predictions/Mixed-repeat/round_1/` | `results/Per-Patient Metrics.csv`, run `Mixed-repeat` (only read) |

- **Patients:** all 344, each in its hospital-out round (`hospout/inputs/splits/Dataset801_HTMixed/test_cases.json`) and in its study round (`inputs/splits/Dataset801_HTMixed/test_cases.json`).
- **Scoring:** the held-out predictions are scored by step 7 (`src/evaluate/07-evaluate.py`, unchanged), with `hospout/inputs` holding the hospital-out split lists and links to the study's `Export Log.csv` and `nnUNet_raw` (the radiologist's masks).
- **Completeness:** every patient must have a score for all four runs (held-out run in its hospital-out round, cross-validation run in its study round), all against the same mask; otherwise the job stops and nothing is evaluated (no partial analysis). The folds must be the locked ones: the CSV's SHA-256 must equal both `Hospital-Out Folds.sha256` and `hospout/setup.ok`.
- **Region, country and hospital** of each patient: the columns Region, Country and Hospital of the locked `hospout/tables/Hospital-Out Folds.csv`. Scan type: `Export Log.csv`. MRI sequence: `Cases.csv` "Sequence Group" (levels as found: GRE, SWI and any other MRI level). Bleed type: `Cases.csv` "Bleed Group" (HI, PH, Other).

### Per-patient metrics

Every metric, its direction and its handling of empty predictions are those of `Architecture Evaluation Plan.md` Part 2, computed by step 21's own functions (`case_metrics`, `count_metrics`, `surface_metrics`, `describe`, `bland_altman`, `paired`); spots by step 9's definitions through step 19's `model_errors`; size bands `SPOT_BINS` (step 9). Dice comes from step 7; the images' voxel counts must equal step 7's for every prediction. "Volume bias" is the signed volume error (predicted − reference, mL) and its Bland–Altman bias. The list reported is the five-round report's: Dice, scans with an invented spot, invented spots, invented-spot volume, precision, sensitivity, false-positive and false-negative volume, reference spots found, NSD at 2 mm, HD95, signed volume error, the four lost-Dice parts, Dice 0, Dice below 0.5, empty predictions.

### Statistics

- **Paired difference** of every metric over the patients where both runs have a value: mean, median, patients better / worse / equal. Patient-level 90% interval: step 8's percentile bootstrap through step 14's `compare` (Dice) or step 21's `paired` (other metrics); 10,000 resamples, seed 620.
- **Hospital-level 90% interval** (Dice): step 22's `hospital_bootstrap`: hospitals drawn with replacement (as many as there are in the subset), all patients of each drawn hospital pooled, statistic = the pool's mean patient difference; 10,000 resamples; random stream `np.random.default_rng([620, zlib.crc32(label)])`. Reported with the number of hospitals and the smallest and largest number of patients per hospital; hospital codes are never printed. Not computed with fewer than 2 hospitals ("–"); with few hospitals it is unstable, which the report says.
- **Count metrics** (spots found, invented spots, scans with an invented spot, Dice 0, Dice below 0.5, empty predictions): difference in totals; interval = number of patients × the interval of the mean.
- **Which numbers for which subset:**
  - Dice, both intervals: all patients, North America, outside North America (pooled), Europe, Korea, Australia, CT, MRI, each MRI sequence, HI, PH, Other.
  - Dice, mean difference with median and better / worse only (no intervals): Ireland, Sweden, United Kingdom.
  - The full metric list (patient-level intervals): all patients, North America, outside North America (pooled).
  - Spots found by size band and the per-model summary (raw values of each run): all patients only.
  - Region rows never show raw means, only paired differences.
- **Bootstrap labels** (they set the random streams):
  - held out vs cross-validation, Dice: `hospital-out <model>: held out vs cross-validation: <subset>`; other metrics: `hospital-out <model>: held out vs cross-validation: <metric>: <subset>`; hospital level: `hospital-out <model>: hospital bootstrap: Dice: <subset>`. `<model>` is `Default` or `ResEnc L`.
  - secondary, held out: `hospital-out: ResEnc L vs default, held out: <subset>` (and `...: <metric>: <subset>`, `...: hospital bootstrap: Dice: <subset>`).
  - secondary, cross-validation, all patients: the five-round report's own label `five-round rounds 1-5: variant Mixed-ResEncL vs Mixed: all` (so it equals that report's +0.027, +0.020 to +0.034); other subsets: `hospital-out: ResEnc L vs default, cross-validation: <subset>`.
  - noise floor: step 21's labels (`variant Mixed-repeat vs Mixed: ...`), so it equals the five-round report's noise floor.
  - `<subset>`: `all`, `North America`, `outside North America`, `Europe`, `Korea`, `Australia`, `Ireland`, `Sweden`, `United Kingdom`, `Scan type: CT`, `Scan type: MRI`, `MRI sequence: <level>`, `Bleed type: <level>`.
- **By round (descriptive):** each hospital-out round's paired Dice difference (held out minus cross-validation) per model, patient-level interval, label `hospital-out <model>: held out vs cross-validation: Round <k>`; with each training's GPU and time.
- **Noise floor:** `Mixed-repeat` minus `Mixed` on the study's Round 1 patients, every metric, shown beside the held-out-minus-cross-validation comparisons and labelled "default retrained, study Round 1 only". It measures retraining alone (same training patients, new random start); a held-out minus cross-validation difference also includes a different training set.
- No p-values, no pass/fail, no verdict words.

### Reproduction check (before any new number)

- On the study's Round 1 patients (from `inputs/splits/.../test_cases.json`), from the existing cross-validation runs: ResEnc L (`improve/results-resencl-rounds`) minus default (`results`), with the evaluation's own pairing (step 21's `paired`, Dice through step 14's `compare`) and step 14's labels (`variant Mixed-ResEncL vs Mixed: all`, `...: Scan type: CT`, `...: Scan type: MRI`).
- First, every one of these predictions is re-read and its voxel counts must equal the stored scores.
- Must give, rounded to 3 decimals: all +0.015 (+0.005 to +0.026), CT +0.016, MRI +0.015.
- It runs before step 7 scores any hospital-out prediction. A mismatch stops the job: nothing is scored or evaluated.

### Outputs

- `hospout/results/Hospital-Out Report.md` and `Hospital-Out Summary.json`: summary numbers only (no Case IDs, no hospital codes); the JSON unrounded.
- The report's appendix: each fold's case mix (patients, hospitals, regions, CT/MRI, the study's 7 groups, bleed-size thirds within CT and within MRI, bleeds under 1 mL), the same table as `Hospital-Out Folds Balance.md`.
- `hospout/results/Per-Patient Metrics.csv` and `Evaluated Runs.json` (step 7) hold Case IDs and stay on ARC.

### Code (new files only)

- `studies/hospital-grouped-cv/scripts/25-compare-hospital-out.py` (`--check-reproduction`, `--prepare`, `--evaluate`; imports steps 21, 22, 14, 8, 19, 23 and 24; new code: the pairing across rounds, the subsets, the report).
- `studies/hospital-grouped-cv/slurm/26-evaluate-hospital-out.sbatch <check|evaluate>`.
- `studies/hospital-grouped-cv/tests/hospital-out-evaluation-known-answers.py` and `studies/hospital-grouped-cv/tests/run-hospital-out-evaluation-test.sh` (synthetic end-to-end test with known answers, including the reproduction check passing with the right numbers and failing with a wrong one).
