#!/bin/bash
# Submits the valley test (experiments/valley_test.py; the jobs named valley_* of `python -m experiments.diag_cluster
# list`: 3 mocks x 3 data sets x 7 f0 models = 63).  Run on the LOGIN node (it computes nothing itself):
#
#     PILOT=1   bash cluster/moriah/submit_valley.sh      ONE job on one L4 (<= 1.5 h): timings + three small jobs (first)
#     PILOT=best bash cluster/moriah/submit_valley.sh     ONE job on one L4 + 8 cores (<= 3 h): how to pack the blind fits
#                                                         on 60 000 stars (valley_best_pilot.sh); before BEST=1
#     DRY_RUN=1 bash cluster/moriah/submit_valley.sh      print the sbatch line, submit nothing
#     bash cluster/moriah/submit_valley.sh                every valley job that is not complete
#     INDICES=78-84 bash cluster/moriah/submit_valley.sh  only these (78-84 = the shifted mock, data set 122)
#     BEST=1 bash cluster/moriah/submit_valley.sh         the blind fits on 60 000 stars (valleybest_*, indices 141-167:
#                                                         141-149 true family, 150-158 NF 16, 159-167 NF 32, z-mirror),
#                                                         16-hour limit; BEST=1 INDICES=150,159 first: the pilot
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
# the blind fits on 60 000 stars: 6 fits at once on the card.  8 at once had 1.45x the throughput of one alone (pilot
# 47421431; 4 at once 0.92x) but each takes 3.2 GiB of the card's 22 GiB: the last 2 of 8 died out of memory (job 47431110)
if [[ -n "${BEST:-}" ]]; then export CPUS="${CPUS:-8}" MEM="${MEM:-32G}" VAL_PROCS="${VAL_PROCS:-6}"; fi
export DEVICE="${DEVICE:-cuda}" CPUS="${CPUS:-4}" MEM="${MEM:-24G}" TIME="${TIME:-08:00:00}"
mkdir -p "$OUT_DIR/results" "$OUT_DIR/logs"

if [[ -n "${PILOT:-}" ]]; then
    PILOT_SH=valley_pilot.sh; if [[ "$PILOT" == best ]]; then PILOT_SH=valley_best_pilot.sh; fi
    cmd=(sbatch --parsable --account="${ACCOUNT:-orenslone}" --export="ALL,CODE_DIR=$CODE_DIR,OUT_DIR=$OUT_DIR,VENV_DIR=$VENV_DIR"
         --output="$OUT_DIR/logs/${PILOT_SH%.sh}_%j.out" --error="$OUT_DIR/logs/${PILOT_SH%.sh}_%j.err" "$HERE/$PILOT_SH")
    echo "${cmd[*]}"
    if [[ -n "${DRY_RUN:-}" ]]; then echo "(dry run: nothing submitted)"; exit 0; fi
    echo "submitted job $("${cmd[@]}")    output: $OUT_DIR/logs/${PILOT_SH%.sh}_<job>.out"
    exit 0
fi
PREFIX=valley_
if [[ -n "${BEST:-}" ]]; then PREFIX=valleybest_; export TIME="${TIME_BEST:-16:00:00}"; fi     # the blind fits on 60 000 stars
INDICES="${INDICES:-$(cd "$OUT_DIR" && PYTHONPATH="$CODE_DIR" "$VENV_DIR/bin/python" -m experiments.diag_cluster todo $PREFIX)}"
if [[ -z "$INDICES" ]]; then echo "nothing to submit: every valley job is complete"; exit 0; fi
export INDICES
exec bash "$HERE/submit.sh"
