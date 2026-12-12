#!/bin/zsh
# Execute the free_dt_with_errors notebooks in place with the miniforge3 kernel (mf3), one after the other.
# usage: run_notebooks.sh [shifted | w10_20 | iso ...]   (default: all three)
ROOT="${0:A:h:h}"
typeset -A NB
NB=(shifted NF_fit__shifted_gaussian__free_dt.ipynb
    w10_20 NF_fit__two_width_10_20_snail__free_dt.ipynb
    iso NF_fit__isothermal_snail__free_dt.ipynb)
cd "$ROOT/free_dt_with_errors" || exit 1
for c in "${@:-shifted w10_20 iso}"; do
  for c in ${=c}; do
    echo "##### $c ${NB[$c]} $(date +%H:%M:%S)"
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 JUPYTER_PATH="$ROOT/with_measurement_errors/jupyter" /usr/bin/python3 -m jupyter nbconvert \
        --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=mf3 --ExecutePreprocessor.timeout=-1 \
        "${NB[$c]}" 2>&1 | grep -v "distutils-precedence\|site.py\|exec(line)"
    echo "##### $c exit ${pipestatus[1]} $(date +%H:%M:%S)"
  done
done
