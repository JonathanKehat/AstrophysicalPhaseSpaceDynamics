#!/bin/bash
# ONE job on one L4: the small end-to-end test of every job type (experiments/diag_selftest.py), first on the
# node's CPU, then on the GPU, then the comparison.  Submitted by  GPU_TEST=1 bash cluster/moriah/submit.sh.
#SBATCH --job-name=psdiag_gpu_test
#SBATCH --account=orenslone
#SBATCH --partition=catfish
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00

set -euo pipefail
VENV_DIR="${VENV_DIR:-/sci/labs/orenslone/$USER/venvs/phasespace}"
CODE_DIR="${CODE_DIR:?CODE_DIR must be defined}"
OUT_DIR="${OUT_DIR:?OUT_DIR must be defined}"
cd "$OUT_DIR"
source "$VENV_DIR/bin/activate"
export PYTHONPATH="$CODE_DIR:${PYTHONPATH:-}" PYTHONUNBUFFERED=1 SNN_ERRORS=1 MPLBACKEND=Agg MPLCONFIGDIR="$OUT_DIR/.mplconfig"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date '+%F %T')"
for c in shifted w10_20; do
    for d in cuda cpu; do
        echo "===== $c on $d  $(date '+%T')"
        SNN_CASE=$c DIAG_DEVICE=$d python -m experiments.diag_selftest || echo "selftest $c $d exited with an error"
    done
done
echo "===== comparison"
python -m experiments.diag_selftest compare
echo "end=$(date '+%F %T')"
