# Error-diagnosis runs on Moriah

Branch `error-diagnosis-cluster` of this repository holds the code, the Slurm scripts and the small inputs the jobs
read (`cluster/moriah/inputs/`, 5 MB: the cached fits and data sets of the two mocks). Everything on the cluster
lives in lab storage, in the project's own environment `venvs/phasespace` (`venvs/judge` is not modified).

Order: clone → environment → pilot (CPU) and GPU test (one job each) → full submission → download.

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

## 2. Moriah login node: the test jobs

```bash
cd /sci/labs/orenslone/$USER/phasespace_diag
PILOT=1 bash cluster/moriah/submit.sh          # glacier, 1 core, 20-minute limit: packages + CPU timing
GPU_TEST=1 bash cluster/moriah/submit.sh       # catfish, one L4, 1-hour limit: every job type, small, CPU vs GPU
squeue -u $USER
cat run_diag/logs/gpu_test_*.out               # when it has finished
```

The GPU test runs each kind of job on 1200 stars for a few optimiser steps, on the node's CPU and on the GPU,
compares the numbers, and times the full 20000-star likelihood on the GPU. Its last line is
`GPU SELFTEST PASSED: ...` or `NOT PASSED` with the failing steps listed above it.

Measured 2026-12-08: one TDP likelihood + gradient on 20000 stars takes 25.4 s on one `glacier` core (2.3× slower
than the laptop's 11.0 s); the static likelihood takes 1.1 s on an L4.

## 3. Moriah login node: the full submission, only after the tests

On GPUs (after `GPU SELFTEST PASSED`): 45 jobs, one L4 + 2 cores + 12 GB each, 12-hour limit, 8 at a time.

```bash
cd /sci/labs/orenslone/$USER/phasespace_diag
DRY_RUN=1 DEVICE=cuda bash cluster/moriah/submit.sh
DEVICE=cuda MAX_PARALLEL=8 bash cluster/moriah/submit.sh
```

On CPUs instead: 45 jobs, 1 core + 8 GB each, 24-hour limit (`MAX_PARALLEL=45 bash cluster/moriah/submit.sh`).

Other settings: `INDICES=43,44`, `TIME=...`, `CPUS=...`, `MEM=...`, `MAIL_USER=...`, `OUT_DIR=...`.
Re-running the same command submits only what is neither complete nor in the queue; a job that hit the time limit
continues from its saved state (a checkpoint every 25 likelihood evaluations). Do not mix: a job started on one
device can be continued on the other, but never run the same index on both at once.

## 4. The jobs

`python -m experiments.diag_cluster list` prints the index of each. Hours are per job on ONE CPU CORE at laptop
speed: multiply by 2.3 for a `glacier` core; on an L4 expect roughly a tenth of the laptop figure (to be confirmed
by the GPU test's TDP timing). "At most" = every fit runs to its evaluation cap.

| Indices | Jobs | Content | Hours per job |
|---|---:|---|---|
| 0–23 | 24 | Task 1 + 3: −lnL at the true potential with the TDP and DF re-optimised, two starts (2 mocks × 3 data sets × 4 DF models) | about 3, at most 9 |
| 24–29 | 6 | Task 2: (ρ_dm, h) likelihood surfaces (static, NN frozen, NN re-optimised), 1-D scans, offset starts | about 10, at most 24 |
| 30 | 1 | Task 2: 13-data-set coverage test of the static fit, 10+20 mock | about 3 |
| 31–42 | 12 | Task 4: extreme TDP, 20000 stars, 2 / 8 / 24 hidden units (2 mocks × 3 data sets × cases A, B) | at most 15 |
| 43–44 | 2 | Task 5: error vs number of stars, error scale, max \|z\| (one per mock) | about 2.5 |

Total at laptop speed: roughly 250 core-hours typical, 550 if every fit runs to its cap.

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
        logs/slurm_<array>_<index>.out|.err, pilot_<job>.out, gpu_test_<job>.out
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

## 8. The free network potential from a harmonic start (2026-12-10)

Indices 45–68 (`experiments/free_nn_potential.py`): the whole potential as a free network of (z, t) with 32, 96, 152
and 1000 weights, pre-fitted to the harmonic potential ½(σ_w/σ_z)² z² of the observed stars instead of a copy of the
true form. 24 jobs = 4 sizes × 2 mocks × 3 data sets, ordered by size (45–50: 32 weights, 51–56: 96, 57–62: 152,
63–68: 1000). Each stops at 4000 likelihood evaluations (`DIAG_FREE_CAP`) or at convergence; at about 1.5 s per
evaluation on an L4 that is at most 1.7 h per job, 41 GPU-hours in total, about 5 h of wall time with 8 at a time.

```bash
cd /sci/labs/orenslone/$USER/phasespace_diag
git pull --ff-only                                              # never while jobs are pending or running
INDICES=47 DEVICE=cuda TIME=03:00:00 bash cluster/moriah/submit.sh          # pilot: one 32-weight fit
DRY_RUN=1 INDICES=45-68 DEVICE=cuda TIME=03:00:00 bash cluster/moriah/submit.sh
INDICES=45-68 DEVICE=cuda TIME=03:00:00 MAX_PARALLEL=8 bash cluster/moriah/submit.sh
```

Results: `run_diag/results/DIAG_free_<mock>.part-s<seed>-H<units>.json` and `DIAG_free_<mock>_N20000_s<seed>_A_H<units>.npz|.pt`.

## 9. Static potential with a free Δt (2026-12-12)

Indices 69–77 (`experiments/free_dt.py`, NEXT_STEPS Task 2): Δt is fitted together with (ρ_dm, h_dm) and f₀ on the
data with measurement errors. One job = one mock (shifted Gaussian, 10+20, isothermal) × one data set (122, 3, 7),
20 000 stars, and runs the six fits in order (true f₀ family, NF 8 / 16 / 32, NF 16 / 32 + the 10 % network potential),
each followed by its Hessian and its ln L map over (ρ_dm, Δt). The stars are generated by the job (no input files).
Every stage is saved when done; a job stopped by the time limit continues from its last checkpoint (every 25
likelihood evaluations) when its index is submitted again.

Estimate per job on an L4 (from 1.1–1.5 s per likelihood + gradient): fits about 3 h (at most 4000 evaluations per
start, `FDT_CAP`), Hessians about 0.3 h, maps about 3 h → 6–7 h; 9 jobs ≈ 60 GPU-hours, about 14 h of wall time with
8 at a time. The pilot below measures it.

```bash
cd /sci/labs/orenslone/$USER/phasespace_diag
git pull --ff-only                                              # never while jobs are pending or running
INDICES=71 DEVICE=cuda TIME=12:00:00 bash cluster/moriah/submit.sh          # pilot: shifted Gaussian, data set 7
DRY_RUN=1 INDICES=69-77 DEVICE=cuda TIME=12:00:00 bash cluster/moriah/submit.sh
INDICES=69-77 DEVICE=cuda TIME=12:00:00 MAX_PARALLEL=8 bash cluster/moriah/submit.sh
```

Results: `run_diag/results/FDT_<mock>.part-s<seed>.json` and `FDT_<mock>_N20000_s<seed>_<fit>{.pt,_hess.npz,_grid.npz}`.
On the Mac, after the download (section 7, `cp -R .../results/FDT_* results/`):

```bash
/usr/bin/python3 free_dt_with_errors/make_notebooks.py && free_dt_with_errors/run_notebooks.sh
```

## Valley test on the constant-density halo (2026-12-16)

Indices 78–140 (`valley_*`): 3 mocks (shifted, 10+20, isothermal) × 3 data sets × 7 f0 models (true family; NF 8,
16, 32 free; NF 8, 16, 32 z-mirror). One job fits 4000 stars from 7 starts (3 lowest teeth of a Δt scan at ρ_dm 0.006
and at 0.012, plus a reference start at the truth), then refits f0 on 60 000 new stars at every minimum and at the
truth (`experiments/valley_test.py`). Output: `results/VAL_<case>_s<seed>_<key>[_zm].json`.

```bash
cd /sci/labs/orenslone/$USER/phasespace_diag && git pull --ff-only
PILOT=1 bash cluster/moriah/submit_valley.sh            # one L4, <= 1.5 h; must end with VALLEY PILOT PASSED
cat run_valley/logs/valley_pilot_*.out
DRY_RUN=1 bash cluster/moriah/submit_valley.sh
MAX_PARALLEL=8 bash cluster/moriah/submit_valley.sh     # 63 jobs, one L4 + 4 cores + 24 GB each, 8-hour limit
```

The pilot prints the unit costs on one CPU core, on the GPU, and on the GPU with 4 processes at once; the job sizes
above assume the GPU is no slower than the laptop per fit (not yet measured: the split fitter has never run on a GPU).
Download: `run_valley/results/VAL_*.json` (+ `FDTC_*_split.json`, `*_big_*.json` for the details).

### The blind fit on 60 000 stars (2026-12-17)

Indices 141–167 (`valleybest_*`): 3 mocks × 3 data sets × (true family 141–149, NF 16 z-mirror 150–158, NF 32 z-mirror
159–167). One job (`valley_test.run_best`): the Δt teeth at 10 starting densities (0.0055 … 0.0145, never the true
0.0100) with f0 alone fitted on the 60 000 stars at each; the 7 best starts and one reference start at the truth are
then fitted in every parameter on the 60 000 stars; the deepest blind minimum is the answer, checked on 60 000 stars no
fit has seen. Output: `results/VALBEST_<case>_s<seed>_<key>[_zm].json`. Needs nothing from the `valley_*` jobs.

```bash
PILOT=best bash cluster/moriah/submit_valley.sh                    # before: one L4 + 8 cores, <= 3 h; the pieces of a fit on
cat run_valley/logs/valley_best_pilot_*.out                        # 60 000 stars at 1, 2, 4, 8 processes per card (UNIT lines)
BEST=1 INDICES=141,150,159 bash cluster/moriah/submit_valley.sh    # first: one job per model (they count for the full run)
BEST=1 MAX_PARALLEL=12 bash cluster/moriah/submit_valley.sh        # the rest; 16-hour limit, one L4 + 8 cores + 32 GB each
```

Pilot 47421431 (one L4, 60 000 stars, NF 32 z-mirror): one basin hop 65 s alone, 140 s at 2, 282 s at 4, 352 s at 8
processes per card (throughput 1, 0.92, 0.92, 1.45); 2.7 GiB of GPU memory per fit; one CPU core is 6-18x slower than
the card alone. Hence 8 fits at once. Expected per job: true family ~0.3 h, NF 16 ~0.7 h, NF 32 ~7 h.
