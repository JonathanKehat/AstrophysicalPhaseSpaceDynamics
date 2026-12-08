# Error-diagnosis runs on Moriah

Branch `error-diagnosis-cluster` of this repository holds the code, the Slurm scripts and the small inputs the jobs
read (`cluster/moriah/inputs/`, 5 MB: the cached fits and data sets of the two mocks). Everything on the cluster
lives in lab storage, in the project's own environment `venvs/phasespace` (`venvs/judge` is not modified).

Order: clone → environment → pilot (CPU) and GPU benchmark (one short job each) → decide → full submission → download.

## 1. Moriah login node: clone

```bash
ssh -J $USER@bava.cs.huji.ac.il $USER@moriah-gw.cs.huji.ac.il
cd /sci/labs/orenslone/$USER
git clone -b error-diagnosis-cluster https://github.com/JonathanKehat/AstrophysicalPhaseSpaceDynamics.git phasespace_diag
cd phasespace_diag
```

(The repository is public, so the https clone needs no key. Later updates: `git pull --ff-only`, never while jobs
are pending or running.)

## 1b. The project's own environment (once, on a compute node)

```bash
cd /sci/labs/orenslone/$USER/phasespace_diag
srun --account=orenslone --partition=glacier -c 4 --mem=8G -t 40 bash cluster/moriah/make_env.sh
```

Creates `/sci/labs/orenslone/$USER/venvs/phasespace` with the same Python and torch version as `judge`, plus numpy,
scipy, pandas, matplotlib and scikit-learn; pip cache and temporary files in lab storage. Ends with `ENVIRONMENT OK`.

## 2. Moriah login node: the two short test jobs

```bash
cd /sci/labs/orenslone/$USER/phasespace_diag
DRY_RUN=1 bash cluster/moriah/submit.sh        # prints the sbatch line of the full array, submits nothing
PILOT=1 bash cluster/moriah/submit.sh          # glacier, 1 core, 20-minute limit
GPU_BENCH=1 bash cluster/moriah/submit.sh      # catfish, one L4, 20-minute limit
squeue -u $USER
cat run_diag/logs/pilot_*.out run_diag/logs/gpu_bench_*.out      # when both have finished
```

- The **pilot** checks the packages, loads the cached fits and times the likelihood on a `glacier` node. Last line:
  `PILOT OK: one TDP likelihood + gradient on 20000 stars = X s on 1 thread(s) (laptop: 11.0 s -> scale factor ...)`.
- The **GPU benchmark** runs no fit. It compares −lnL on the CPU and the GPU, times both, and times the GPU with
  the stars repeated 4× and 16× (can several fits share one GPU?). Last line: `GPU BENCH DONE: ...`.

If a log reports a missing package, the environment of step 1b is not there or incomplete.

## 3. Moriah login node: the full submission (CPU), only after step 2

```bash
cd /sci/labs/orenslone/$USER/phasespace_diag
MAX_PARALLEL=45 bash cluster/moriah/submit.sh
```

45 jobs in one array, 1 core and 8 GB each, 24-hour limit. One core per job is deliberate: a fit is only 1.7×
faster on 6 cores, so many single-core jobs side by side use the cluster best. Other settings: `MAX_PARALLEL`
(default 8), `INDICES=43,44`, `TIME=12:00:00`, `CPUS=2`, `MEM=12G`, `MAIL_USER=...`, `OUT_DIR=...`.
Re-running the same command submits only what is neither complete nor in the queue; a job that hit the time limit
continues from its saved state (a checkpoint every 25 likelihood evaluations).

## 4. The jobs

`python -m experiments.diag_cluster list` prints the index of each. Hours are per job on one core at laptop speed
(multiply by the pilot's scale factor); "at most" = every fit runs to its evaluation cap.

| Indices | Jobs | Content | Hours per job |
|---|---:|---|---|
| 0–23 | 24 | Task 1 + 3: −lnL at the true potential with the TDP and DF re-optimised, two starts (2 mocks × 3 data sets × 4 DF models) | about 3, at most 9 |
| 24–29 | 6 | Task 2: (ρ_dm, h) likelihood surfaces (static, NN frozen, NN re-optimised), 1-D scans, offset starts | about 10, at most 24 |
| 30 | 1 | Task 2: 13-data-set coverage test of the static fit, 10+20 mock | about 3 |
| 31–42 | 12 | Task 4: extreme TDP, 20000 stars, 2 / 8 / 24 hidden units (2 mocks × 3 data sets × cases A, B) | at most 15 |
| 43–44 | 2 | Task 5: error vs number of stars, error scale, max \|z\| (one per mock) | about 2.5 |

Total: roughly 250 core-hours typical, 550 if every fit runs to its cap. With all 45 running at once the wall clock
is set by the Task 2 jobs: about 10 hours typical, 24 at most, queue time excluded.

## 5. Monitoring (login node)

```bash
squeue -u $USER
sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode,MaxRSS
cd /sci/labs/orenslone/$USER/phasespace_diag/run_diag
PYTHONPATH=.. /sci/labs/orenslone/$USER/venvs/phasespace/bin/python -m experiments.diag_cluster status
tail -3 logs/slurm_*_24.out
```

A job is complete only when `run_diag/results/DIAG_done/<index>_<name>.json` exists (written last, atomically, with
the configuration, git commit, node and elapsed time).

## 6. Output

```text
phasespace_diag/                     the clone
    run_diag/                        (git-ignored)
        logs/slurm_<array>_<index>.out|.err, pilot_<job>.out, gpu_bench_<job>.out
        results/DIAG_*.json, *.part-*.json, *.npz, *.pt       the new results
        results/DIAG_done/<index>_<name>.json                  completion records
        results/*_cmp_s*.pkl, *_data_s*.npz                    the inputs (copied once from cluster/moriah/inputs/)
```

## 7. Mac: download and build the deliverables

```bash
mkdir -p ~/moriah_diag_20261208
scp -O -r -J $USER@bava.cs.huji.ac.il \
    $USER@moriah-gw.cs.huji.ac.il:/sci/labs/orenslone/$USER/phasespace_diag/run_diag/results \
    ~/moriah_diag_20261208/
cd "/Users/jonathankehat/Library/CloudStorage/OneDrive2-Tel-AvivUniversity/Astrophisical_PhaseSpace"
cp -R ~/moriah_diag_20261208/results/DIAG_* results/
```

Then (seconds each, no fits): the CSV table, the Task 2 tables and the two notebooks.

```bash
for c in shifted w10_20; do SNN_CASE=$c /usr/bin/python3 -m experiments.diag_task1 table; done
SNN_CASE=shifted /usr/bin/python3 -m experiments.diag_task1 merge
for c in shifted w10_20; do SNN_CASE=$c /usr/bin/python3 -m experiments.diag_task2 sigmas; done
/usr/bin/python3 -m experiments.diag_make_notebooks
```
