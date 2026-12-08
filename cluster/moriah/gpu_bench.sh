#!/bin/bash
# ONE short GPU job: times the likelihood on an L4 against the node's CPU (experiments/diag_gpu_bench.py).
# Submitted by  GPU_BENCH=1 bash cluster/moriah/submit.sh  (which sets CODE_DIR, OUT_DIR and the log files).
#SBATCH --job-name=psdiag_gpu_bench
#SBATCH --account=orenslone
#SBATCH --partition=catfish
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00

set -euo pipefail
VENV_DIR="${VENV_DIR:-/sci/labs/orenslone/$USER/venvs/phasespace}"
CODE_DIR="${CODE_DIR:?CODE_DIR must be defined}"
OUT_DIR="${OUT_DIR:?OUT_DIR must be defined}"
cd "$OUT_DIR"
source "$VENV_DIR/bin/activate"
export PYTHONPATH="$CODE_DIR:${PYTHONPATH:-}" PYTHONUNBUFFERED=1 SNN_ERRORS=1 SNN_CASE=shifted
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date '+%F %T')"
python -m experiments.diag_gpu_bench --device cuda --n 20000 --reps 1,4,16
echo "end=$(date '+%F %T')"
