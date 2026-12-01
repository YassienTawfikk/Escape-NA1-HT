# Architecture Evaluation Plan

Saved 14 November 2026, before any evaluation code was written and before any of the new runs was evaluated. No Dice or other test result of ResEnc XL, Attention U-Net or MedNeXt, at 250 or 1,000 epochs, had been computed when this plan was fixed. The only comparison result that existed was ResEnc L against the default at 250 epochs (3–4 November 2026), which is used below as a reproduction check.

Part 1 is the plan as set by Yassien. Part 2 gives the technical definitions needed to compute it, fixed at the same time, also before any result.

## Part 1. The plan

### Scope

- Round 1 only: the 69 test patients (40 CT, 29 MRI). Everything is exploratory and internal.
- Main comparison, 1,000 epochs: ResEnc L, ResEnc XL, Attention U-Net and MedNeXt, each against:
  - (a) the default nnU-Net at 1,000 epochs (the existing run in `longer/`);
  - (b) ResEnc L at 1,000 epochs.
- Supporting, 250 epochs: ResEnc XL and Attention U-Net against the default and ResEnc L at 250. MedNeXt has no 250-epoch run; say so.
- Epoch effect: 1,000 vs 250 for every network that has both, including the default.
- Noise floor: the default network's retraining (`repeat/`) against its original run, computed the same way, shown beside every comparison.

### Metrics (per patient, against the radiologist's mask)

- Overlap: Dice (primary).
- Voxel errors:
  - false-positive volume (mL predicted outside the reference);
  - false-negative volume (mL of reference not predicted);
  - precision and sensitivity.
- Where the Dice is lost: step 9's split into missed spots, invented spots and edges.
- Spots (26-connected, step 9's definitions):
  - reference spots found and missed, by size band (<0.1, 0.1–0.5, 0.5–2, 2–10, ≥10 mL);
  - invented spots per scan and their volume;
  - scans with at least one invented spot.
- Failures: Dice 0 and Dice < 0.5 counts.
- Volume: signed error (predicted − reference, mL); Bland–Altman bias and 95% limits.
- Boundary:
  - NSD at 2 mm and HD95, in mm, using each scan's own voxel spacing;
  - empty prediction: NSD = 0; HD95 is not computed, and empty predictions are counted separately. Never impute a value.
- Cost, from the logs:
  - parameters, GPU type, training time, seconds per epoch;
  - peak GPU memory, prediction time per scan.

### Statistics

- For every comparison and every per-patient metric: the paired difference (network − reference), mean with a 90% paired bootstrap interval (10,000 resamples, seed 620), computed with step 14's own functions. Also the median difference and the counts of patients better, worse and equal.
- For count metrics (spots found, invented spots, Dice 0): the difference in totals, with a bootstrap interval over patients.
- Per model: Dice mean ± SD and median (IQR), as in the study's main table.
- Subgroups:
  - CT vs MRI;
  - MRI sequence (GRE, SWI, other);
  - HI vs PH;
  - bleed-size thirds (cuts 3.7 and 11.8 mL from `Summary.json`; state which volume source is used).

  n is shown in every row. Subgroups are descriptive only.
- No p-values, no "winner", no verdict words. Yassien applies his own bar when he reads the report.

### Outputs

Folder `improve/results-architectures/` on ARC; summary numbers only, no Case IDs.

1. `Architecture Comparison Report.md`, with these sections:
   - Runs: network, epochs, trainer, plans, GPU, training time, parameters, peak memory.
   - Per-model summary: every metric above, CT and MRI separately.
   - Paired comparisons: 1,000 epochs first, then 250, then 1,000 vs 250. The retraining row sits beside each.
   - Error breakdown: where the Dice is lost, CT and MRI.
   - Spot detection by size band.
   - Subgroup table.
   - Deviations and gaps: MedNeXt has no 250-epoch run; every deviation from "only the network changes".
2. `Architecture Comparison Summary.json`: all unrounded numbers.
3. Figures (no Case IDs):
   - `Architecture Forest Plot.png`: paired Dice differences with 90% intervals, overall and by subgroup;
   - `Spot Detection by Size.png`;
   - `False Positive and False Negative Volume.png`.
4. Per-patient tables stay on ARC; they hold Case IDs. They are never printed or pasted.

### Code

New files only; existing scripts unchanged.

- Score the new runs with `07-evaluate.py`, unchanged.
- A new comparison script, `studies/network-comparison/scripts/21-compare-architectures.py`. It imports step 14's bootstrap and pairing functions and step 9's spot definitions; they are not rewritten. Only the new metrics are new code: false-positive and false-negative volume, precision, sensitivity, NSD and HD95.
- `19-compare-spot-errors.py` for the spot comparisons, pointed at each pair of runs.
- One CPU job script that runs everything for a chosen epoch set (250 or 1000) and skips runs that have not finished.

### Tests (before any real data)

- Known-answer tests on synthetic masks for every new metric, including anisotropic spacing, an empty prediction and a perfect prediction.
- Reproduction check: the new script must reproduce ResEnc L vs default at 250 epochs exactly: +0.015, 90% interval +0.005 to +0.026, CT +0.016, MRI +0.015. If it does not match, stop and report.

### Stages

Each stage stops for Yassien's OK.

1. Save this plan, build the code, run the tests; report the results and give the ARC commands.
2. Run the 250-epoch evaluation; Yassien pastes the report's summary tables.
3. When all four 1,000-epoch runs have finished, run the 1,000-epoch evaluation.

## Part 2. Definitions fixed with the plan (before any result)

### Runs

All Mixed model, Round 1. A run's predictions are `<predictions>/<run>/round_1/`. Its scores are step 7's `Per-Patient Metrics.csv`: the study's in `results/`, the new runs' in `improve/results-architectures/`.

| Run | Network | Epochs | Predictions and models |
|---|---|---|---|
| `Mixed` | Default nnU-Net | 250 | `predictions/`, `nnUNet_results/` |
| `Mixed-repeat` | Default nnU-Net, retrained (noise floor) | 250 | `predictions/`, `repeat/nnUNet_results/` |
| `Mixed-1000epochs` | Default nnU-Net | 1,000 | `predictions/`, `longer/nnUNet_results/` |
| `Mixed-ResEncL` | ResEnc L | 250 | `improve/predictions/`, `improve/nnUNet_results/` |
| `Mixed-ResEncXL` | ResEnc XL | 250 | same |
| `Mixed-AttentionUNet` | Attention U-Net | 250 | same |
| `Mixed-ResEncL1000` | ResEnc L | 1,000 | same |
| `Mixed-ResEncXL1000` | ResEnc XL | 1,000 | same |
| `Mixed-AttentionUNet1000` | Attention U-Net | 1,000 | same |
| `Mixed-MedNeXt1000BF16` | MedNeXt-L k3, bfloat16 | 1,000 | same |

A run counts as finished when step 7 has scored all 69 Round 1 test patients. Unfinished runs are listed as such and left out; nothing is imputed.

### Comparisons

- **1,000 epochs**: each of ResEnc L, ResEnc XL, Attention U-Net and MedNeXt against `Mixed-1000epochs`; ResEnc XL, Attention U-Net and MedNeXt also against `Mixed-ResEncL1000`.
- **250 epochs**: ResEnc XL and Attention U-Net against `Mixed` and `Mixed-ResEncL`. ResEnc L against `Mixed` is shown too, as the reproduced baseline.
- **Epoch effect** (1,000 minus 250): default, ResEnc L, ResEnc XL, Attention U-Net.
- **Noise floor**: `Mixed-repeat` minus `Mixed`, every metric, beside every comparison.

### Metric definitions

- **Dice, voxel counts:** from step 7 (`07-evaluate.py`), unchanged.
- **Volumes** in mL = voxels × the scan's true voxel volume (`True Voxel Volume (mm3)` in `Export Log.csv`), as steps 7 and 8 use.
- **False-positive volume** = (predicted − overlap) voxels × voxel volume. **False-negative volume** = (reference − overlap) voxels × voxel volume.
- **Precision** = overlap / predicted voxels. Not computed when nothing is predicted; those patients are counted.
- **Sensitivity** = overlap / reference voxels.
- **Signed volume error** = predicted − reference volume, mL.
- **Bland–Altman:** bias = mean signed error; 95% limits = bias ± 1.96 × SD (sample SD, ddof = 1), in mL.
- **Spots, found, invented, lost-Dice parts:** step 9's definitions, as implemented in `19-compare-spot-errors.py` (`model_errors`).
  - A spot is a 26-connected component (SimpleITK `ConnectedComponent`, fully connected).
  - A reference spot is found when the prediction overlaps it.
  - An invented spot is a predicted spot that overlaps no reference voxel.
  - Spot sizes in mL use the true voxel volume.
  - Size bands are step 9's `SPOT_BINS`: lower bound included, upper excluded.
- **Surfaces, NSD, HD95 (new code):**
  - **Surface voxels:** the voxels of a mask with at least one of their 6 face neighbours outside the mask; the image border counts as outside.
  - **Distances:** between voxel centres, in mm, using the reference mask's header spacing (the prediction is on the same grid; step 7 checks this). Exact Euclidean distance transform (`scipy.ndimage.distance_transform_edt` with that spacing).
  - **HD95:** the larger of the two directed 95th percentiles (prediction surface to reference surface, and the reverse). This is the convention of MONAI's percentile Hausdorff distance.
  - **NSD at 2 mm:** the surface voxels of both masks lying within 2 mm (inclusive) of the other mask's surface, divided by all surface voxels of both masks. This is the voxel-count version, not the surface-area-weighted version of Nikolov et al.
  - **Empty prediction:** NSD = 0; HD95 not computed; counted separately.
  - **Limitation:** for the 18 CTs with uneven slice spacing the header holds one spacing, so their distances use it (volumes use the true voxel volume).
- **Failures:** Dice = 0; Dice < 0.5 (`failure_dice` in `config/study.ini`).

### Statistics, as computed

- **Bootstrap:** step 8's `bootstrap_means` and `percentile_interval`, through step 14. 10,000 resamples and seed 620 (`config/study.ini`); 90% percentile interval; patients in sorted order.
  - Each analysis has its own random stream, named by a label.
  - For Dice the label and the pairing are step 14's own (`compare`, labels `variant <run> vs <reference>: all` and `...: <factor>: <level>`), so the ResEnc L check reproduces step 14 exactly.
  - Other metrics: `variant <run> vs <reference>: <metric>: <group>`.
- **Pairing:** each metric is paired over the patients for whom both runs have a value; n is shown. Values are missing only for precision and HD95 with an empty prediction.
- **Median difference**, and the counts of patients better, worse and equal (exactly equal).
  - Higher is better for Dice, precision, sensitivity, NSD and spots found.
  - Lower is better for false-positive and false-negative volume, HD95, invented spots and their volume, every lost-Dice part, and the absolute signed volume error.
- **Count metrics** (spots found, invented spots, scans with an invented spot, Dice 0, Dice < 0.5, empty predictions): the difference in totals = the sum of per-patient differences. Its 90% interval = n × the bootstrap interval of the mean per-patient difference (the same as bootstrapping the total).
- **Per model:** mean ± SD (ddof = 1), median (IQR), for all patients, CT and MRI.
- **Subgroups:**
  - Scan type: CT, MRI.
  - MRI sequence: GRE, SWI, Other MRI.
  - Bleed type: HI, PH; the remaining patients are shown as Other, so that every patient is in a row.
  - Bleed size: thirds with the cuts in the study's `results/Summary.json` (`bleed_size_cuts_ml`, 3.7 and 11.8 mL), applied to each patient's reference volume from `Export Log.csv`. This is the volume source of steps 7, 8 and 14.
  - Sequence and bleed type come from `tables/Cases.csv`.
- **Reproduction check:** ResEnc L minus default at 250 epochs, step 14's labels. All patients' mean and 90% interval, and CT and MRI means, rounded to 3 decimals, must equal +0.015 (+0.005 to +0.026), +0.016 and +0.015. Otherwise the job stops before writing any report. It runs twice:
  - in Stage 1, on the scores of 4 November (`improve/results/`), before any new run is scored;
  - in Stages 2 and 3, again on the newly scored data, before the comparisons.

### Cost, from the logs

| Item | Source |
|---|---|
| Parameters | Counted from `checkpoint_final.pth` |
| GPU type | Every training job's record in `ensf_runs.jsonl` |
| Training time | Sum of the jobs' seconds in `ensf_runs.jsonl` (includes nnU-Net's final validation) |
| Seconds per epoch | Mean epoch time in nnU-Net's training logs, first epoch excluded |
| Peak GPU memory | The largest "Peak GPU memory during training" in the training logs, in units of 10⁹ bytes |
| Prediction time per scan | `seconds` in the predictions' `cases.json`, divided by the number of scans |

Anything not recorded is shown as not recorded.

### Files written

- **250-epoch evaluation:** writes the outputs named above with the 250-epoch sections only.
- **1,000-epoch evaluation:** rewrites them with all sections, including the 250-epoch ones.
- **Spot comparisons:** step 19's reports go to `improve/results-architectures/spot-reports/`.
