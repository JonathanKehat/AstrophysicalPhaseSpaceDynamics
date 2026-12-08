#!/bin/bash
# One job of the error-diagnosis extension on Moriah (CPU only).  Submitted by cluster/moriah/submit.sh as a job
# array (index = the job of `python -m experiments.diag_cluster list`) or as the pilot (PILOT=1); never by hand
# without CODE_DIR and OUT_DIR.  Resources and the time limit come from submit.sh's sbatch line.
#SBATCH --job-name=psdiag
#SBATCH --account=orenslone
#SBATCH --partition=glacier

set -euo pipefail
VENV_DIR="${VENV_DIR:-/sci/labs/orenslone/$USER/venvs/phasespace}"
CODE_DIR="${CODE_DIR:?CODE_DIR must be defined}"
OUT_DIR="${OUT_DIR:?OUT_DIR must be defined}"
cd "$OUT_DIR"                                   # the code reads and writes ./results/
source "$VENV_DIR/bin/activate"
export PYTHONPATH="$CODE_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg SNN_ERRORS=1 DIAG_DEVICE="${DIAG_DEVICE:-cpu}"   # cuda: stops if no GPU
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export MPLCONFIGDIR="$OUT_DIR/.mplconfig"       # not in the 5 GB home

echo "host=$(hostname) job=${SLURM_JOB_ID:-?} task=${SLURM_ARRAY_TASK_ID:-pilot} cpus=$OMP_NUM_THREADS start=$(date '+%F %T')"
if [[ -n "${PILOT:-}" ]]; then
    python -m experiments.diag_cluster pilot
else
    python -m experiments.diag_cluster run --index "$SLURM_ARRAY_TASK_ID"
fi
echo "end=$(date '+%F %T')"
