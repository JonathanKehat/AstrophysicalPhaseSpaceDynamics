"""Builds and executes the two notebooks of the error-diagnosis extension from the saved results (results/DIAG_*):

    /usr/bin/python3 -m experiments.diag_make_notebooks

  extreme_tdp_experiment.ipynb               Task 4
  potential_error_vs_data_quality.ipynb      Task 5
The notebooks only load and plot (experiments/diag_plots.py); the heavy runs are experiments/extreme_tdp.py and
experiments/diag_task5.py.  The conclusions cells are the texts below (written from the runs of 2026-12-08).
"""
import os
import subprocess
import sys

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETUP = """%matplotlib inline
import os, sys
sys.path.insert(0, os.getcwd())
import pandas as pd
from experiments import diag_plots as P        # loads results/DIAG_* only: no fit is run in this notebook
pd.set_option("display.float_format", "{:.3g}".format)"""

T4_INTRO = """# Extreme time-dependent potential: can the TDP carry the whole potential?

**Question.** In the production fits the time-dependent potential (TDP) is a neural network capped at 10 % of the static
potential. Here the cap is removed and the static part is reduced or removed:

| case | potential | free potential parameters |
|---|---|---|
| **S** | $\\Phi_0(z;\\rho_{dm},h)$ — the standard static fit (yardstick) | 2 |
| **A** | $\\Phi_{TD}(z,t)$ only: no static potential, no baryons | 4 per hidden unit (8 or 32) |
| **B** | $0.5\\,\\Phi_0(z;\\rho_{dm},h)+\\Phi_{TD}(z,t)$ | 2 + 4 per hidden unit |

$\\Phi_{TD}(z,t)=P_0\\,[s(z,t)-s(0,t)]$, $s=\\sum_j v_j\\tanh(a_j z/Z+b_j t/T+c_j)$: the production network without the cap and
without the removal of its time average (`experiments/extreme_tdp.py`, class `FreeNN`).

**Start (not the truth).** $\\rho_{dm}$ = 0.6 × truth, $h$ = 1.4 × truth, and the network pre-fitted to 0.65 × its share of
that offset potential, static. The DF is the true family (one Gaussian with free mean and widths) from a generic start.
Because the baryons are fixed, a 40 % offset of $(\\rho_{dm},h)$ alone moves the static potential by only ≈ 3 %; the
network's amplitude offset is what puts cases A and B 20 – 40 % from the truth (column "start").

**Data.** Shifted-Gaussian mock, data set 7, **4000 stars** with Gaia-like errors (the laptop configuration; the
20000-star, 3-data-set, 3-network-size version is `extreme_tdp full` in `cluster/diag_heavy_jobs.sh`). Each fit was
stopped after at most 250 likelihood evaluations.

**Metrics** (`experiments/potential_metrics.py`, on the $|z|$ range holding 95 % of the stars): relative RMS of $\\Phi$ and
of $K_z$, and $\\chi^2_\\Phi$ per grid node with the $\\sigma_\\Phi$ of the static yardstick fit S (a free network has no usable
covariance of its own). "−lnL − truth" is against the true potential with the DF family re-optimised."""

T5_INTRO = """# Error of the fitted potential against the quality of the data

Static potential $(\\rho_{dm}, h)$ + the true DF family, convolved likelihood, Hessian errors — the standard fit without
the time-dependent potential, on the shifted-Gaussian mock (`experiments/diag_task5.py`; 3 data sets per point: 122, 3, 7).
Every fit starts at the true $(\\rho_{dm}, h)$ with a generic DF start.

Three metrics of the potential error, all on $|z| \\le 600$ pc so that points can be compared (`experiments/potential_metrics.py`):

1. $\\chi^2_\\Phi$ per grid node $=\\langle(\\Phi_{fit}-\\Phi_{true})^2/\\sigma_\\Phi^2\\rangle$, $\\sigma_\\Phi$ from 1000 draws of the fit's own
   covariance — the potential error **in units of its reported error** (≈ 1 if the reported errors are right);
2. the relative RMS of $\\Phi$;
3. the relative RMS of the vertical force $K_z$, which is also the relative error of the surface density
   $\\Sigma(<z)=K_z/2\\pi G$ — the physically meaningful one.

The fourth panel of each figure shows the reported (Hessian) relative errors of $\\rho_{dm}$ and $h$.
Note that the baryons are fixed in the model, so the total potential is known to a few per cent before any fit: the
relative errors of $\\Phi$ and $K_z$ are far smaller than those of $\\rho_{dm}$."""

T4_CONCL = "## Conclusions\n\n(to be written from the runs)"
T5_CONCL = "## Conclusions\n\n(to be written from the runs)"


def nb_task4():
    c = [nbf.v4.new_markdown_cell(T4_INTRO), nbf.v4.new_code_cell(SETUP),
         nbf.v4.new_markdown_cell("## 1. Summary of the runs"),
         nbf.v4.new_code_cell('T = P.task4_table("shifted")\nT.to_csv("results/DIAG_task4_shifted_summary.csv")\nT.T'),
         nbf.v4.new_markdown_cell("## 2. The potentials: truth, start, fit\n\nTop: $\\Phi(z)$. Bottom: the fit minus the truth at "
                                  "nine times between 0 and 800 Myr (orange, light to dark) and its time average (blue dashed)."),
         nbf.v4.new_code_cell('fig = P.task4_potentials("shifted")'),
         nbf.v4.new_markdown_cell("## 3. The likelihood along the optimisation\n\n$-\\ln L$ minus its value at the true potential "
                                  "(DF family re-optimised there); below zero = the fit describes these stars better than the truth."),
         nbf.v4.new_code_cell('fig = P.task4_traces("shifted")'),
         nbf.v4.new_markdown_cell(T4_CONCL)]
    return c


def nb_task5():
    c = [nbf.v4.new_markdown_cell(T5_INTRO), nbf.v4.new_code_cell(SETUP)]
    for i, (sweep, xl, title, note, logx) in enumerate((
            ("N", "number of stars", "Figure 1 — error against the number of stars",
             "Gaia-like errors at their nominal size, all stars ($|z|$ up to ≈ 1.2 kpc). The N = 20000 points are the cached production fits.", True),
            ("scale", "error scale (× nominal Gaia-like errors)", "Figure 2 — error against the measurement errors",
             "5000 stars; every catalogue uncertainty (parallax, proper motion, radial velocity) multiplied by the scale "
             "before the noise is drawn and before the per-star covariance is built.", True),
            ("zmax", "maximum |z| of the sample [pc]", "Figure 3 — error against the spatial coverage",
             "Always 5000 stars, selected with $|z_{obs}| < z_{max}$; the likelihood is normalised over the selected window "
             "(`TruncFit`). The point at 1200 pc is the uncut sample. Metrics on $|z| \\le 600$ pc for every point: for "
             "$z_{max} < 600$ pc they include an extrapolation of the fitted potential beyond the data.", False)), 1):
        c += [nbf.v4.new_markdown_cell(f"## {title}\n\n{note}"),
              nbf.v4.new_code_cell(f'fig = P.task5_figure("shifted", "{sweep}", "{xl}", logx={logx})'),
              nbf.v4.new_code_cell(f'P.task5_table("shifted", "{sweep}")')]
    c.append(nbf.v4.new_markdown_cell(T5_CONCL))
    return c


def build(name, cells):
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    path = os.path.join(ROOT, name)
    nbf.write(nb, path)
    env = dict(os.environ, JUPYTER_PATH=os.path.join(ROOT, "with_measurement_errors", "jupyter"), OMP_NUM_THREADS="2")
    r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.kernel_name=mf3", "--ExecutePreprocessor.timeout=600", path],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    print(name, "exit", r.returncode, r.stderr[-600:] if r.returncode else "")


if __name__ == "__main__":
    which = sys.argv[1:] or ["4", "5"]
    if "4" in which:
        build("extreme_tdp_experiment.ipynb", nb_task4())
    if "5" in which:
        build("potential_error_vs_data_quality.ipynb", nb_task5())
