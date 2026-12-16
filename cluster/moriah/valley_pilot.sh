#!/bin/bash
# ONE job on one L4: the pilot of the valley test (experiments/valley_test.py).  Submitted by
# PILOT=1 bash cluster/moriah/submit_valley.sh.  It measures what the full submission is sized by:
#   1. the unit costs (back-integration, likelihood gradient, f0 fit step) on one CPU core and on the GPU
#   2. the same on the GPU with 4 processes at once: what packing several fits on one card costs each of them
#   3. three small jobs end to end on the GPU (1500 fitted stars, 6000 new stars, 2-minute fits)
#SBATCH --job-name=psvalley_pilot
#SBATCH --account=orenslone
#SBATCH --partition=catfish
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00

set -euo pipefail
VENV_DIR="${VENV_DIR:-/sci/labs/orenslone/$USER/venvs/phasespace}"
CODE_DIR="${CODE_DIR:?CODE_DIR must be defined}"
OUT_DIR="${OUT_DIR:?OUT_DIR must be defined}"
mkdir -p "$OUT_DIR/pilot/results"
cd "$OUT_DIR/pilot"                              # its own results/: nothing of the pilot mixes with the real run
source "$VENV_DIR/bin/activate"
export PYTHONPATH="$CODE_DIR:${PYTHONPATH:-}" PYTHONUNBUFFERED=1 SNN_ERRORS=1 SNN_DM=const MPLBACKEND=Agg MPLCONFIGDIR="$OUT_DIR/.mplconfig"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date '+%F %T')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
bad=0

echo "===== 1. unit costs, one process  $(date '+%T')"
SNN_CASE=w10_20 DIAG_DEVICE=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.valley_test time || bad=1
SNN_CASE=w10_20 DIAG_DEVICE=cuda OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.valley_test time || bad=1

echo "===== 2. unit costs, 4 processes on the one GPU  $(date '+%T')"
for i in 1 2 3 4; do
    SNN_CASE=w10_20 DIAG_DEVICE=cuda OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.valley_test time > "packed_$i.out" 2>&1 &
done
wait
grep -h UNIT packed_*.out || bad=1
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader || true

echo "===== 3. small jobs end to end on the GPU  $(date '+%T')"
export DIAG_DEVICE=cuda DIAG_SEEDS=7
SNN_CASE=shifted VAL_KEY=true python -m experiments.valley_test run smoke || bad=1
SNN_CASE=iso VAL_KEY=NF16 FDT_MIRROR=z python -m experiments.valley_test run smoke || bad=1
SNN_CASE=w10_20 VAL_KEY=NF32 python -m experiments.valley_test run smoke || bad=1
if [[ $bad == 0 ]]; then echo "VALLEY PILOT PASSED"; else echo "VALLEY PILOT NOT PASSED (see above and $OUT_DIR/pilot/results/valley_logs)"; fi
echo "end=$(date '+%F %T')"
