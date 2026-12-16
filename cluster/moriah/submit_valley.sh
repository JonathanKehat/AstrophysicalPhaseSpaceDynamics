#!/bin/bash
# Submits the valley test (experiments/valley_test.py; the jobs named valley_* of `python -m experiments.diag_cluster
# list`: 3 mocks x 3 data sets x 7 f0 models = 63).  Run on the LOGIN node (it computes nothing itself):
#
#     PILOT=1   bash cluster/moriah/submit_valley.sh      ONE job on one L4 (<= 1.5 h): timings + three small jobs (first)
#     DRY_RUN=1 bash cluster/moriah/submit_valley.sh      print the sbatch line, submit nothing
#     bash cluster/moriah/submit_valley.sh                every valley job that is not complete
#     INDICES=78-84 bash cluster/moriah/submit_valley.sh  only these (78-84 = the shifted mock, data set 122)
#
# One job = one L4 + 4 cores + 24 GB, 8-hour limit; its fits run 4 at a time on the one card (VAL_PROCS, default =
# CPUS).  DEVICE=cpu runs it on glacier instead (CPUS cores, one fit per core).  Other variables: as submit.sh.
# A job is complete when results/DIAG_done/<index>_valley_*.json exists; run again, it repeats only the pieces
# (fits, new-star checks) that are missing.  Do not submit again while valley jobs are pending or running.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "$HERE/../.." && pwd)"
export VENV_DIR="${VENV_DIR:-/sci/labs/orenslone/$USER/venvs/phasespace}"
export OUT_DIR="${OUT_DIR:-$CODE_DIR/run_valley}"
export DEVICE="${DEVICE:-cuda}" CPUS="${CPUS:-4}" MEM="${MEM:-24G}" TIME="${TIME:-08:00:00}"
mkdir -p "$OUT_DIR/results" "$OUT_DIR/logs"

if [[ -n "${PILOT:-}" ]]; then
    cmd=(sbatch --parsable --account="${ACCOUNT:-orenslone}" --export="ALL,CODE_DIR=$CODE_DIR,OUT_DIR=$OUT_DIR,VENV_DIR=$VENV_DIR"
         --output="$OUT_DIR/logs/valley_pilot_%j.out" --error="$OUT_DIR/logs/valley_pilot_%j.err" "$HERE/valley_pilot.sh")
    echo "${cmd[*]}"
    if [[ -n "${DRY_RUN:-}" ]]; then echo "(dry run: nothing submitted)"; exit 0; fi
    echo "submitted job $("${cmd[@]}")    output: $OUT_DIR/logs/valley_pilot_<job>.out"
    exit 0
fi
INDICES="${INDICES:-$(cd "$OUT_DIR" && PYTHONPATH="$CODE_DIR" "$VENV_DIR/bin/python" -m experiments.diag_cluster todo valley_)}"
if [[ -z "$INDICES" ]]; then echo "nothing to submit: every valley job is complete"; exit 0; fi
export INDICES
exec bash "$HERE/submit.sh"
