# slurm

Job scripts for ARC. Submit them from `~/ensf620/ESCAPE-NA1-HT`; each writes its log to `~/ensf620/ESCAPE-NA1-HT/logs/<job name>-<job ID>.out`.

| Job | What it does | Asks for | When |
|---|---|---|---|
| `00-setup-env.sbatch` | Builds the Python environment (`~/ensf620/ESCAPE-NA1-HT/venv`) from `requirements-cluster.txt`, adds the W&B trainers (`nnunet/`) to nnU-Net, then runs `tests/run-synthetic-test.sh`: the whole pipeline on fake data, including a 1-epoch CPU training with W&B (offline) and a prediction. Log ends with `SETUP OK`. | `cpu2019`, 8 CPUs, 16 GB, 2 h | once; again when `requirements-cluster.txt` or `nnunet/` changes (it then only installs what changed) |
| `01-preprocess.sbatch` | Step 4 on the real data: checks the copy (MD5 of every file), runs nnU-Net planning and preprocessing for Mixed, CT and MRI, puts our rounds in place. Summary: `nnUNet_preprocessed/Preprocessing Report.md`. | `cpu2019`, 8 CPUs, 60 GB, 4 h | once, before training |
| `02-pilot.sbatch` | GPU pilot: trains the Mixed model on Round 1 for 5 epochs (instead of 250) with `scripts/05-train-round.py`, then predicts Round 1's test cases. Measures the time per epoch and the GPU memory, CPUs and RAM used; its files go to `pilot/`, apart from the real runs. Log ends with `PILOT DONE`. | 1 GPU (A100, H100 or L40S, whichever starts first), 12 CPUs, 64 GB, 2 h | once, before the training array |
| training array, evaluation | later | | |

`single` can't be used: ARC refuses jobs with 8 CPUs there.

## 1. Copy to ARC

Once, on ARC: `mkdir -p ~/ensf620/ESCAPE-NA1-HT/logs && chmod 700 ~/ensf620/ESCAPE-NA1-HT` (the folder is then private to you).

Then from WSL Ubuntu on the office PC (on campus or VPN). Keep the `/` at the end of each source; run the code line again after every code change (only changed files are sent):

```bash
rsync -rth --partial --info=progress2 --chmod=D700,F600 "/mnt/e/ESCAPE-NA1 HT PROJECT/04 - nnU-Net Inputs/" yassien.tawfik@arc.ucalgary.ca:ensf620/ESCAPE-NA1-HT/inputs/
rsync -rth --partial --info=progress2 --chmod=D700,F600 "/mnt/e/ESCAPE-NA1 HT CODE/" yassien.tawfik@arc.ucalgary.ca:ensf620/ESCAPE-NA1-HT/code/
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

## 5. Check

```bash
tail -n 3 logs/ht-setup-*.out           # ... SETUP OK
tail -n 3 logs/ht-preprocess-*.out      # ... PREPROCESSING DONE
cat "nnUNet_preprocessed/Preprocessing Report.md"
seff <job ID>                           # time and memory really used, to size the next jobs
```
