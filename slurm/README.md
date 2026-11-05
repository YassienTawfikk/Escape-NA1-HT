# slurm

Job scripts for ARC. Submit them from `~/ensf620/ESCAPE-NA1-HT`; each writes its log to `~/ensf620/ESCAPE-NA1-HT/logs/<job name>-<job ID>.out`.

| Job | What it does | Asks for | When |
|---|---|---|---|
| `00-setup-env.sbatch` | Builds the Python environment (`~/ensf620/ESCAPE-NA1-HT/venv`) from `requirements-cluster.txt`, adds the W&B trainers (`nnunet/`) to nnU-Net, then runs `tests/run-synthetic-test.sh`: the whole pipeline on fake data, including a 1-epoch CPU training with W&B (offline) and a prediction. Log ends with `SETUP OK`. | `cpu2019`, 8 CPUs, 16 GB, 2 h | once; again when `requirements-cluster.txt` or `nnunet/` changes (it then only installs what changed) |
| `01-preprocess.sbatch` | Step 4 on the real data: checks the copy (MD5 of every file), runs nnU-Net planning and preprocessing for Mixed, CT and MRI, puts our rounds in place. Summary: `nnUNet_preprocessed/Preprocessing Report.md`. | `cpu2019`, 8 CPUs, 60 GB, 4 h | once, before training |
| `02-pilot.sbatch` | GPU pilot: trains the Mixed model on Round 1 for 5 epochs (instead of 250) with `scripts/05-train-round.py`, then predicts Round 1's test cases. Measures the time per epoch and the GPU memory, CPUs and RAM used; its files go to `pilot/`, apart from the real runs. Log ends with `PILOT DONE`. | 1 GPU (A100, H100 or L40S, whichever starts first), 12 CPUs, 64 GB, 2 h | once, before the training array |
| `03-train.sbatch` | Step 5, one job array: each task trains one model for one round (`scripts/05-train-round.py`), then predicts that round's test cases (`scripts/06-predict-round.py`). Tasks 1-5 = Mixed Rounds 1-5, 6-10 = CT, 11-15 = MRI. A finished training is not repeated; existing predictions are kept. Log of each task ends with `TASK DONE`. | per task: 1 GPU, 12 CPUs, 64 GB, 6 h; at most 4 tasks at once | Mixed now (tasks 1-5), CT and MRI later |
| `unpack.sbatch` | One-time unpack of a dataset's preprocessed files (`scripts/unpack-datasets.py`), so that several trainings of that dataset can start at the same moment without writing the same files. CT and MRI by default; the pilot already unpacked Mixed. Log ends with `UNPACK DONE`. | `cpu2019`, 8 CPUs, 32 GB, 1 h | once, before the first CT and MRI trainings |
| `04-evaluate.sbatch` | Steps 7 and 8: first a known-answer test of the evaluation code on synthetic data (`tests/run-evaluation-test.sh`), then every prediction in `predictions/` scored against the radiologist's masks (`scripts/07-evaluate.py`), then the statistics (`scripts/08-statistics.py`): `results/Results Report.md`, `Summary.json`, figures, and the W&B run `evaluation`. A comparison whose trainings are not all finished shows as pending. Log ends with `EVALUATION DONE`. | `cpu2019`, 8 CPUs, 16 GB, 1 h | any time (it redoes everything in a few minutes); the final results once all trainings are done |
| `05-repeat.sbatch` | The retraining check: trains one model for one round a second time, from a different random start (Mixed, Round 1 by default), into `repeat/nnUNet_results/`, then predicts that round's test patients into `predictions/Mixed-repeat/round_1/`. The original trainings are not touched. W&B run `Mixed-round1-repeat`, group `repeat`. Log ends with `REPEAT DONE`. | 1 GPU, 12 CPUs, 64 GB, 6 h | once, then the evaluation again |
| `06-longer.sbatch` | Exploratory, outside the study's comparison: trains one model for one round from scratch for 1000 epochs, nnU-Net's default length (Mixed, Round 1 by default), into `longer/nnUNet_results/`, then predicts that round's test patients into `predictions/Mixed-1000epochs/round_1/`. The evaluation reports it in its own section. W&B run `Mixed-round1-1000epochs`, group `longer`. Log ends with `LONGER TRAINING DONE`. | 1 GPU, 12 CPUs, 64 GB, 16 h | once, then the evaluation again |

`single` can't be used: ARC refuses jobs with 8 CPUs there.

## 1. Copy to ARC

Once, on ARC: `mkdir -p ~/ensf620/ESCAPE-NA1-HT/logs && chmod 700 ~/ensf620/ESCAPE-NA1-HT` (the folder is then private to you).

Then from WSL Ubuntu on the office PC (on campus or VPN). Keep the `/` at the end of each source; run the code line again after every code change (only changed files are sent):

```bash
rsync -rth --partial --info=progress2 --chmod=D700,F600 "/mnt/e/ESCAPE-NA1/ESCAPE-NA1 HT PROJECT/04 - nnU-Net Inputs/" yassien.tawfik@arc.ucalgary.ca:ensf620/ESCAPE-NA1-HT/inputs/
rsync -rth --partial --info=progress2 --chmod=D700,F600 "/mnt/e/ESCAPE-NA1/ESCAPE-NA1 HT CODE/" yassien.tawfik@arc.ucalgary.ca:ensf620/ESCAPE-NA1-HT/code/
```

## 2. Submit (on ARC)

```bash
cd ~/ensf620/ESCAPE-NA1-HT
setup=$(sbatch --parsable code/slurm/00-setup-env.sbatch)
sbatch --dependency=afterok:$setup code/slurm/01-preprocess.sbatch
squeue --me
```

The preprocessing job waits (`PD (Dependency)`) until the setup job succeeds. If the setup fails, it never starts: cancel it with `scancel <job ID>`, read the setup log, fix, and submit both again.

## 3. W&B login (once, on the ARC login node, after the setup job)

```bash
module load python/3.12.5
source ~/ensf620/ESCAPE-NA1-HT/venv/bin/activate
wandb login
```

Paste your API key when asked. It is saved in `~/.netrc`, readable only by you; it never goes into the code or git. Without a login, training still runs, just without charts.

## 4. GPU pilot (on ARC)

```bash
cd ~/ensf620/ESCAPE-NA1-HT
sbatch code/slurm/02-pilot.sbatch
squeue --me --start                     # estimated start time while it waits
```

Afterwards: `tail -n 25 logs/ht-pilot-<job ID>.out` (time per epoch and the estimate for 250 epochs), `seff <job ID>`, and the run `pilot-Mixed-round1` in W&B (project `ESCAPE-NA1-HT`). GPU partitions allow at most 24 hours per job and 4 GPUs per user at once.

Pilot result (2026-10-20, L40S): 33 s per epoch (about 2.3 h for 250), 11 GB of GPU memory, 42 GB of RAM, 69 test cases predicted in 9 min; a full run is about 2.6 h.

## 5. Training (on ARC)

```bash
cd ~/ensf620/ESCAPE-NA1-HT
sbatch code/slurm/03-train.sbatch                    # tasks 1-5: Mixed, Rounds 1-5
squeue --me                                          # running tasks show as <array ID>_<task>
```

CT and MRI: unpack their data once, and let the trainings wait for it:

```bash
unpack=$(sbatch --parsable code/slurm/unpack.sbatch)
sbatch --dependency=afterok:$unpack --array=6-15 code/slurm/03-train.sbatch
```

Without `%4` after the task numbers, as many tasks run at once as ARC gives GPUs (at most 4 per GPU partition). A task that failed or ran out of time is submitted again on its own, e.g. `sbatch --array=3 code/slurm/03-train.sbatch`: it continues from its last checkpoint (saved every 50 epochs).

## 6. Evaluation (steps 7 and 8)

Once, from WSL Ubuntu on the office PC: copy `Cases.csv` (MRI sequence and bleed type of each patient, for the failure breakdowns) into `tables/` on ARC:

```bash
rsync -th --chmod=D700,F600 "/mnt/e/ESCAPE-NA1/ESCAPE-NA1 HT PROJECT/02 - Tables/Cases.csv" yassien.tawfik@arc.ucalgary.ca:ensf620/ESCAPE-NA1-HT/tables/
```

Then on ARC:

```bash
cd ~/ensf620/ESCAPE-NA1-HT
sbatch code/slurm/04-evaluate.sbatch
tail -n 25 logs/ht-evaluate-<job ID>.out                # the answer, or what it is still waiting for
cat "results/Results Report.md"
```

To run it as soon as a training array ends: `sbatch --dependency=afterany:<array ID> code/slurm/04-evaluate.sbatch`. In W&B the run is `evaluation` (`evaluation-partial` while trainings are missing), group `evaluation`: summary numbers and tables only.

Copy the results back to the PC (from WSL Ubuntu); `Per-Patient Metrics.csv` and `Paired Differences.csv` hold Case IDs, so they stay on ARC and the PC:

```bash
rsync -rth --partial --info=progress2 yassien.tawfik@arc.ucalgary.ca:ensf620/ESCAPE-NA1-HT/results/ "/mnt/e/ESCAPE-NA1/ESCAPE-NA1 HT PROJECT/05 - Results/"
```

## 7. Retraining check (on ARC)

One round trained a second time from a different random start, to see how much the results move from retraining alone. The evaluation waits for it, then fills in section 4 of `results/Results Report.md`:

```bash
cd ~/ensf620/ESCAPE-NA1-HT
rep=$(sbatch --parsable code/slurm/05-repeat.sbatch Mixed 1)
sbatch --dependency=afterok:$rep code/slurm/04-evaluate.sbatch
```

## 8. Longer training (on ARC, exploratory)

The same model and round trained from scratch for 1000 epochs instead of 250, to see whether longer training helps. It stays outside the equivalence test, which keeps 250 epochs for all three models; the evaluation reports it in section 7, next to the retraining check (section 4), which shows how much a round changes by chance alone. About 4.5 h on an H100, 9.5 h on an L40S:

```bash
cd ~/ensf620/ESCAPE-NA1-HT
long=$(sbatch --parsable code/slurm/06-longer.sbatch Mixed 1)
sbatch --dependency=afterok:$long code/slurm/04-evaluate.sbatch
```

## 9. Check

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
