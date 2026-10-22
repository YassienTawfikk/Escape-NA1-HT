# tests

The whole pipeline on synthetic data with known answers, so the code can be checked without patient data.

| File | What it does |
|---|---|
| `make-synthetic-project.py` | Makes a fake project (36 CT + 24 MRI head scans with known bleed masks) with the same layout and tables as ESCAPE-NA1 HT PROJECT. |
| `run-synthetic-test.sh` | Runs steps 2, 3, 4 and 6 on it, with a 1-epoch CPU training of the Mixed model for Round 1 in between (W&B trainer, W&B offline: no login or network needed), then the checks. Ends with `SYNTHETIC TEST PASSED`. |
| `check-synthetic-run.py` | The checks: training used our Round 1 split (not one nnU-Net made itself); the predictions are exactly Round 1's test cases, none seen in training; every prediction is on its mask's grid and holds only 0 and 1; W&B started and wrote the run's files. |
| `check-statistics.py` | Known-answer checks of the evaluation's measurements and statistics, on numbers alone: Dice and volumes; the reading of an interval (Table 1 of the proposal) and the answer; the bootstrap interval (exact when every patient's difference is the same, close to the t-interval on normal data, covering the true mean about 90% of the time in 400 simulated studies); the two one-sided tests; Bland-Altman ratios; bleed-size thirds. |
| `evaluation-known-answers.py` | Makes predictions by hand from the synthetic masks, so every Dice score, verdict and volume ratio is known in advance, then checks what steps 7 and 8 report. Scenarios: one model enough (Equivalent on CT, Better on MRI, with a repeat run and a longer training made with another trainer, reported apart); not shown to be enough (Worse on CT, Inconclusive on MRI); trainings still missing (pending, a round made with another trainer left out); a prediction on the wrong grid (step 7 must stop). Also checks that no Case ID reaches the report, the summary or W&B. |
| `run-evaluation-test.sh` | Runs the evaluation test: synthetic project, steps 2 and 3, `check-statistics.py`, then each scenario through steps 7 and 8 (W&B offline). Ends with `EVALUATION TEST PASSED` (about 30 s). `slurm/04-evaluate.sbatch` runs it before every real evaluation. |

On ARC the setup job runs the pipeline test (`slurm/00-setup-env.sbatch`), and the evaluation job the evaluation test (`slurm/04-evaluate.sbatch`). To run them by hand, inside a job or `salloc` session with the environment active: `bash tests/run-synthetic-test.sh <new empty folder>` or `bash tests/run-evaluation-test.sh <new empty folder>`.
