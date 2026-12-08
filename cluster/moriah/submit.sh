#!/bin/bash
# Submits the error-diagnosis jobs on Moriah.  Run on the LOGIN node (it computes nothing itself):
#
#     DRY_RUN=1 bash cluster/moriah/submit.sh        print the sbatch line, submit nothing
#     PILOT=1   bash cluster/moriah/submit.sh        ONE 20-minute job: environment check + timing (do this first)
#     GPU_BENCH=1 bash cluster/moriah/submit.sh      ONE 20-minute job on one L4 (catfish): CPU against GPU timing
#     bash cluster/moriah/submit.sh                  the array of every job that is not complete and not queued
#     INDICES=25-27 bash cluster/moriah/submit.sh    only these indices (python -m experiments.diag_cluster list)
#
# Variables: MAX_PARALLEL (8), TIME (24:00:00), CPUS (1), MEM (8G), PARTITION (glacier), ACCOUNT (orenslone),
#            VENV_DIR, OUT_DIR (default <code dir>/run_diag), MAIL_USER (mail on END,FAIL; delivery unverified).
# Re-running it is safe: complete indices (results/DIAG_done/*.json) and indices already in the queue are skipped;
# an index killed by the time limit continues from its saved state.
set -euo pipefail
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV_DIR="${VENV_DIR:-/sci/labs/orenslone/$USER/venvs/phasespace}"
OUT_DIR="${OUT_DIR:-$CODE_DIR/run_diag}"
MAX_PARALLEL="${MAX_PARALLEL:-8}"
TIME="${TIME:-24:00:00}"; CPUS="${CPUS:-1}"; MEM="${MEM:-8G}"      # 1 core: 6 cores are only 1.7x faster per fit
PARTITION="${PARTITION:-glacier}"; ACCOUNT="${ACCOUNT:-orenslone}"
PY="$VENV_DIR/bin/python"

case "$OUT_DIR" in /sci/labs/*) ;; *) echo "WARNING: OUT_DIR=$OUT_DIR is not in lab storage (/sci/labs/...)";; esac
mkdir -p "$OUT_DIR/results" "$OUT_DIR/logs"
# the cached fits and data sets the jobs read (cluster/moriah/inputs/): copied once, never overwritten
for f in "$CODE_DIR"/cluster/moriah/inputs/*; do [[ -e "$OUT_DIR/results/$(basename "$f")" ]] || cp "$f" "$OUT_DIR/results/"; done

common=(--account="$ACCOUNT" --partition="$PARTITION" --cpus-per-task="$CPUS"
        --export="ALL,CODE_DIR=$CODE_DIR,OUT_DIR=$OUT_DIR,VENV_DIR=$VENV_DIR${PILOT:+,PILOT=1}")
[[ -n "${MAIL_USER:-}" ]] && common+=(--mail-user="$MAIL_USER" --mail-type=END,FAIL)

if [[ -n "${GPU_BENCH:-}" ]]; then
    cmd=(sbatch --parsable --account="$ACCOUNT" --export="ALL,CODE_DIR=$CODE_DIR,OUT_DIR=$OUT_DIR,VENV_DIR=$VENV_DIR"
         --output="$OUT_DIR/logs/gpu_bench_%j.out" --error="$OUT_DIR/logs/gpu_bench_%j.err" "$CODE_DIR/cluster/moriah/gpu_bench.sh")
elif [[ -n "${PILOT:-}" ]]; then
    cmd=(sbatch --parsable "${common[@]}" --job-name=psdiag_pilot --mem=12G --time=00:20:00
         --output="$OUT_DIR/logs/pilot_%j.out" --error="$OUT_DIR/logs/pilot_%j.err" "$CODE_DIR/cluster/moriah/job.sh")
else
    todo="${INDICES:-$(cd "$OUT_DIR" && PYTHONPATH="$CODE_DIR" "$PY" -m experiments.diag_cluster todo)}"
    if [[ -z "${INDICES:-}" ]]; then            # drop what is already pending or running
        active="$( (squeue -u "$USER" -h -r -n psdiag -o %K 2>/dev/null || true) | sort -n | tr '\n' ' ')"
        keep=()
        for i in ${todo//,/ }; do [[ " $active " == *" $i "* ]] || keep+=("$i"); done
        todo="$(IFS=,; echo "${keep[*]:-}")"
        [[ -n "$active" ]] && echo "already in the queue: $active"
    fi
    if [[ -z "$todo" ]]; then echo "nothing to submit: every index is complete or queued"; exit 0; fi
    n=$(echo "$todo" | tr ',' '\n' | wc -l | tr -d ' ')
    echo "$n job(s) to submit: $todo   (at most $MAX_PARALLEL at a time, $CPUS core(s), $MEM, limit $TIME each)"
    cmd=(sbatch --parsable "${common[@]}" --job-name=psdiag --mem="$MEM" --time="$TIME" --array="$todo%$MAX_PARALLEL"
         --output="$OUT_DIR/logs/slurm_%A_%a.out" --error="$OUT_DIR/logs/slurm_%A_%a.err" "$CODE_DIR/cluster/moriah/job.sh")
fi
echo "${cmd[*]}"
if [[ -n "${DRY_RUN:-}" ]]; then echo "(dry run: nothing submitted)"; exit 0; fi
id="$("${cmd[@]}")"
echo "submitted job $id    logs: $OUT_DIR/logs    monitor: squeue -u $USER ; sacct -j $id --format=JobID,State,Elapsed,ExitCode,MaxRSS"
