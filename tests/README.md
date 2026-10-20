# tests

The whole pipeline on synthetic data with known answers, so the code can be checked without patient data.

| File | What it does |
|---|---|
| `make-synthetic-project.py` | Makes a fake project (36 CT + 24 MRI head scans with known bleed masks) with the same layout and tables as ESCAPE-NA1 HT PROJECT. |
| `run-synthetic-test.sh` | Runs steps 2, 3, 4 and 6 on it, with a 1-epoch CPU training of the Mixed model for Round 1 in between (W&B trainer, W&B offline: no login or network needed), then the checks. Ends with `SYNTHETIC TEST PASSED`. |
| `check-synthetic-run.py` | The checks: training used our Round 1 split (not one nnU-Net made itself); the predictions are exactly Round 1's test cases, none seen in training; every prediction is on its mask's grid and holds only 0 and 1; W&B started and wrote the run's files. |

On ARC the setup job runs the test (`slurm/00-setup-env.sbatch`). To run it by hand, inside a job or `salloc` session with the environment active: `bash tests/run-synthetic-test.sh <new empty folder>`.
