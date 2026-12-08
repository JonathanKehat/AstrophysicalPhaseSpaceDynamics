#!/bin/bash
# Creates this project's own Python environment on Moriah, in lab storage:  /sci/labs/orenslone/$USER/venvs/phasespace
# (separate from venvs/judge, which is only used as the source of the Python interpreter and is not modified).
# Run it ON A COMPUTE NODE, from the code directory on the login node:
#     srun --account=orenslone --partition=glacier -c 4 --mem=8G -t 40 bash cluster/moriah/make_env.sh
set -euo pipefail
LAB="/sci/labs/orenslone/$USER"
ENV="${ENV_DIR:-$LAB/venvs/phasespace}"
BASE_PY="${BASE_PY:-$LAB/venvs/judge/bin/python}"
export PIP_CACHE_DIR="$LAB/pip-cache" TMPDIR="$LAB/tmp"      # nothing in the 5 GB home
mkdir -p "$TMPDIR"
if [[ -e "$ENV" ]]; then echo "$ENV exists already: not touching it (remove it yourself to rebuild)"; exit 1; fi
TORCH="$("$BASE_PY" -c 'import torch; print(torch.__version__.split("+")[0])')"    # the build already proven on the L4
echo "python: $("$BASE_PY" --version)   torch to install: $TORCH   environment: $ENV"
"$BASE_PY" -m venv "$ENV"
"$ENV/bin/pip" install --upgrade pip
"$ENV/bin/pip" install "torch==$TORCH" numpy scipy pandas matplotlib scikit-learn
"$ENV/bin/python" - <<'PY'
import numpy, scipy, pandas, matplotlib, sklearn, torch
print("torch", torch.__version__, "| numpy", numpy.__version__, "| scipy", scipy.__version__, "| sklearn", sklearn.__version__)
print("ENVIRONMENT OK")
PY
du -sh "$ENV"
