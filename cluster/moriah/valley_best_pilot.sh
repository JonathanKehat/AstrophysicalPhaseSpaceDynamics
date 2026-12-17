#!/bin/bash
# ONE job on one L4 + 8 cores: how to run the blind fits on 60 000 stars (experiments.valley_test.run_best, the
# valleybest_* jobs).  Submitted by PILOT=best bash cluster/moriah/submit_valley.sh.  It measures what decides the
# submission, all on 60 000 stars with the z-mirror flows NF 16 and NF 32:
#   1. the pieces of a fit (back-integration, potential gradient, f0 gradient, f0 Hessian, f0 fit, basin hop) and the
#      peak GPU memory, one process alone on the card
#   2. the same with 2, 4 and 8 processes at once on the one card: fits per hour of a card against the packing
#   3. the same on one CPU core (NF 16 only): is the card worth it for every piece?
# Read the UNIT lines: throughput at packing p = p / (time of a piece at packing p).
#SBATCH --job-name=psbest_pilot
#SBATCH --account=orenslone
#SBATCH --partition=catfish
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00

set -euo pipefail
VENV_DIR="${VENV_DIR:-/sci/labs/orenslone/$USER/venvs/phasespace}"
CODE_DIR="${CODE_DIR:?CODE_DIR must be defined}"
OUT_DIR="${OUT_DIR:?OUT_DIR must be defined}"
mkdir -p "$OUT_DIR/pilot_best/results"
cd "$OUT_DIR/pilot_best"                         # its own results/: nothing of the pilot mixes with the real run
source "$VENV_DIR/bin/activate"
export PYTHONPATH="$CODE_DIR:${PYTHONPATH:-}" PYTHONUNBUFFERED=1 SNN_ERRORS=1 SNN_DM=const SNN_CASE=w10_20 FDT_MIRROR=z
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$OUT_DIR/.mplconfig"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date '+%F %T')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
bad=0

for p in 1 2 4 8; do
    echo "===== GPU, $p process(es) at once  $(date '+%T')"
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 20 > "smi_$p.out" 2>/dev/null &
    smi=$!
    for i in $(seq "$p"); do
        DIAG_DEVICE=cuda python -m experiments.valley_test time 60000 NF16,NF32 > "gpu_${p}_$i.out" 2>&1 &
        pids[$i]=$!
    done
    for i in $(seq "$p"); do wait "${pids[$i]}" || bad=1; done
    kill "$smi" 2>/dev/null || true
    grep -h UNIT gpu_${p}_*.out || bad=1
    echo "GPU utilisation / memory used, mean of the samples: $(awk -F'[ ,%]+' '{u += $1; m += $2; n++} END {if (n) printf "%.0f %%, %.0f MiB", u / n, m / n}' "smi_$p.out")"
done

echo "===== one CPU core  $(date '+%T')"
DIAG_DEVICE=cpu python -m experiments.valley_test time 60000 NF16 || bad=1

echo "end=$(date '+%F %T')"
if [[ $bad -ne 0 ]]; then echo "VALLEY-BEST PILOT FAILED"; exit 1; fi
echo "VALLEY-BEST PILOT PASSED"
