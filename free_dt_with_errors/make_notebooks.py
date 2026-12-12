"""Build the three "free Delta t" notebooks (NEXT_STEPS, Task 2; USER request 2026-12-12): a static parametric potential
(rho_dm, h_dm) with the time of flight Delta t free, on mock data with Gaia-like measurement errors, one notebook per
true f0.  The fits are made by experiments/free_dt.py (laptop: `local`, 4000 stars; Moriah: `full`, indices 69-77 of
experiments/diag_cluster.py); the notebooks show whatever results/FDT_<case>* hold, and run the local example
themselves if there is nothing.  Run from the repo root:
    python free_dt_with_errors/make_notebooks.py [case ...];   execute with free_dt_with_errors/run_notebooks.sh [case ...]"""
import os
import sys

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
OUT = os.environ.get("MK_OUT_DIR", "free_dt_with_errors")
CASES = {
    "shifted": dict(file="NF_fit__shifted_gaussian__free_dt.ipynb", name="Gaussian $f_0$ shifted by $-4$ km/s",
                    truth="$f_0=\\mathcal N(z;0,259\\ {\\rm pc})\\,\\mathcal N(w;-4\\ {\\rm km/s},20\\ {\\rm km/s})$",
                    family="one Gaussian with free mean and widths (4 parameters)"),
    "w10_20": dict(file="NF_fit__two_width_10_20_snail__free_dt.ipynb", name="two Gaussian populations, $\\sigma_w$ = 10 + 20 km/s",
                   truth="$f_0=\\frac12\\sum_k\\mathcal N(z;0,\\sigma_{w,k}/\\nu)\\,\\mathcal N(w;-4\\ {\\rm km/s},\\sigma_{w,k})$, $\\sigma_{w,k}$ = 10, 20 km/s",
                   family="2 Gaussians with one mean (7 parameters)"),
    "iso": dict(file="NF_fit__isothermal_snail__free_dt.ipynb", name="isothermal $f_0$ kicked by $-4$ km/s",
                truth="$f_0\\propto\\exp\\{-[(w+4)^2/2+\\Phi_0(z)]/\\sigma^2\\}$, $\\sigma$ = 20 km/s: a steady state of the true potential, kicked by $-4$ km/s",
                family="the isothermal of the fit's own potential, displaced (3 parameters)"),
}

INTRO = """# NF fit — {name}, observed with Gaia-like errors: static potential with a **free $\\Delta t$**

**The truth.** At $t=0$: {truth}. The potential is static: three fixed baryon sheets + a dark-matter sech² sheet, $\\rho_{{\\rm dm}}=0.01\\ M_\\odot/{{\\rm pc}}^3$, $h_{{\\rm dm}}=250$ pc. The stars are observed after $\\Delta t$ = 800 Myr with Gaia-DR3-like errors (the mock of `with_measurement_errors/`).

**The question.** Every earlier fit back-integrated the stars by exactly 800 Myr. Here $\\Delta t$ is a fit parameter: is it recovered together with $\\rho_{{\\rm dm}}$ and $h_{{\\rm dm}}$?

**The fits.** The convolved likelihood of the observed stars, every star's error cloud back-integrated by $\\Delta t$ in the model potential (1600 leapfrog steps of $\\Delta t/1600$). Free in every fit: $\\rho_{{\\rm dm}}$, $h_{{\\rm dm}}$, $\\Delta t$ and the $f_0$ parameters.

1. the true $f_0$ family — {family} — + static potential
2. NF 8 parameters + static potential
3. NF 16 parameters + static potential
4. NF 32 parameters + static potential
5. NF 16 + static potential + a network potential $\\delta\\Phi(z,t)$ capped at 10 % of the fit's own static potential
6. NF 32 + the same

**The start** uses nothing of the truth: $\\rho_{{\\rm dm}}$ = 0.006, $h_{{\\rm dm}}$ = 350 pc. $-\\ln L(\\Delta t)$ is a comb (Fig. 1), so fits 1 and 2 are run from each of the three lowest teeth of a quick $\\Delta t$ scan and the highest $\\ln L$ is kept; fit 3 starts at fit 2, fit 4 at fit 3, fits 5 and 6 at fits 3 and 4.

**Per fit:** (a) $\\rho_{{\\rm dm}}$, $h_{{\\rm dm}}$, $\\Delta t$ and $\\ln L$ along the minimisation; (b) $\\ln L$ over $(\\rho_{{\\rm dm}},\\Delta t)$ with the optimisation path, the truth ★ and the end point ■; (c) the errors and covariance of the three parameters from the Hessian at the minimum, the $f_0$ (and network) parameters marginalised; (d) the fitted against the true total potential $\\Phi(z)$. In every header: $\\Delta\\ln L=\\ln L_{{\\rm fit}}-\\ln L_{{\\rm truth}}$, the truth being the true $f_0$ in the true potential at 800 Myr on the same stars, same likelihood code.

Code: `experiments/free_dt.py` (fits), `experiments/free_dt_plots.py` (figures; saved to `free_dt_with_errors/figures/`), results in `results/FDT_{case}*`.
"""

SETUP = '''%matplotlib inline
import os, sys
if not os.path.isdir("experiments"):               # the notebook lives in free_dt_with_errors/: work from the repo root
    os.chdir(os.path.dirname(os.path.abspath(os.getcwd())))
sys.path.insert(0, os.getcwd())
os.environ["SNN_CASE"] = "{case}"
os.environ["SNN_ERRORS"] = "1"
import numpy as np, pandas as pd, torch
from IPython.display import display
from experiments import free_dt as FD, free_dt_plots as FDP, satellite_nn as S
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 90)

if FDP.load() is None:                             # no saved fits: the local example (4000 stars, true family + NF 16; ~30 min)
    FD.run("local")
run = FDP.load(seed=FDP.middle_seed())             # the largest saved run; the data set with the median rho_dm of fit 1
print(f"{{run['N']}} stars | data sets with fits: {{run['seeds']}} | figures show data set {{run['seed']}} | fits: {{list(run['fits'])}}")
'''

DATA_MD = """## 1. The data and the $\\Delta t$ scan

Left: the observed stars. Right: $-\\ln L(\\Delta t)$ at the start potential with the errors ignored and a Gaussian $f_0$ — a quick scan whose only job is to find the teeth of the comb. ▼ = the three lowest teeth = the starts of fits 1 and 2."""

FITS_MD = """## 2. Fit by fit

Three figures per fit. **(a)** the minimisation: every start, the kept one bold; dashed = the truth. **(b)** $\\ln L$ over $(\\rho_{\\rm dm},\\Delta t)$ with $h_{\\rm dm}$ held at the fit and $f_0$ re-optimised at every point, as the distance below the highest value on the map; left the whole path of every start, right the neighbourhood of the fit with the 1, 2, 3σ levels of a two-parameter likelihood ratio. **(c)** the Hessian errors: 1σ and 2σ ellipses, the truth as ★. **(d)** the fitted against the true total potential $\\Phi(z)$ (baryons + dark matter) and its relative error, with the 1σ band of the fit."""

SUM_MD = """## 3. Summary

One row per fit and data set. Pulls = (fit − truth) / σ with the Hessian σ. $\\Delta\\ln L=\\ln L_{\\rm fit}-\\ln L_{\\rm truth}$. The second table lists every start of the multi-start fits."""

_LOCAL = ("## Conclusions of the local example\n\n*Laptop run of 2026-12-12: 4000 stars, data set 7, fits 1 and 3 only (NF 16 from the scan's "
          "teeth, not from NF 8), at most 300 likelihood evaluations per start. The six fits on 20 000 stars and data sets 122, 3, 7 are "
          "cluster jobs 69 – 77.*\n\n")
CONCL = {
    "shifted": _LOCAL + """- **The true family recovers $\\Delta t$:** 800.4 ± 4.7 Myr, with $\\rho_{\\rm dm}$ = 0.0128 ± 0.0017 (+1.6σ) and $h_{\\rm dm}$ = 188 ± 33 pc (−1.9σ); $\\Delta\\ln L$ = +5.6. Converged in 62 evaluations.
- **NF 16 recovers it too:** 800.6 ± 4.7 Myr, $\\rho_{\\rm dm}$ = 0.0107 ± 0.0019, $h_{\\rm dm}$ = 207 ± 33 pc; $\\Delta\\ln L$ = +13.3. It stopped at the 300-evaluation cap, so it is not formally converged.
- **The comb is real.** The starts on the wrong teeth end at 856 and 876 – 878 Myr, 10 and 22 nats below the right tooth for NF 16, 6 and 32 for the true family. The right tooth wins in both fits, by a margin that is small for 4000 stars.
- **The optimiser needs the potential-first step.** Without it NF 16 spent its whole budget on the flow, with $(\\rho_{\\rm dm},h_{\\rm dm})$ still at the start (first run, kept in `results/FDT_first_local_run/`).""",
    "w10_20": _LOCAL + """- **The true family recovers $\\Delta t$:** 801.5 ± 6.7 Myr, with $\\rho_{\\rm dm}$ = 0.0105 ± 0.0019 and $h_{\\rm dm}$ = 228 ± 24 pc; $\\Delta\\ln L$ = +5.7. But the wrong teeth (845 and 886 Myr) are only 2.0 and 2.6 nats lower: with 4000 stars the tooth is barely decided.
- **NF 16 fails,** as it does on this mock at fixed $\\Delta t$: every start ends 41 – 59 nats **below** the truth's likelihood (16 parameters do not describe the two populations), and the best of them is on a wrong tooth: $\\Delta t$ = 849.8 ± 4.8 Myr, $\\rho_{\\rm dm}$ = 0.0054, $h_{\\rm dm}$ = 613 pc. Its small error bars are those of a wrong model. None of the three starts converged within 300 evaluations.""",
    "iso": _LOCAL + """- **The true family recovers $\\Delta t$:** 797.9 ± 15.6 Myr, with $\\rho_{\\rm dm}$ = 0.0133 ± 0.0022 (+1.5σ) and $h_{\\rm dm}$ = 189 ± 32 pc (−1.9σ); $\\Delta\\ln L$ = +6.4. The error on $\\Delta t$ is three times that of the Gaussian mocks: here only the kick winds up, the population itself is a steady state. The two starts on wrong teeth both end at 845 Myr, 2.0 nats lower.
- **NF 16 ends on the right tooth, without an error bar:** $\\Delta t$ = 791.8 Myr, $\\rho_{\\rm dm}$ = 0.0130, $h_{\\rm dm}$ = 195 pc, $\\Delta\\ln L$ = +7.3. The right tooth wins by 2.4 and 3.4 nats over the starts that end at 880 and 869 Myr. All three starts stopped at the 300-evaluation cap, and the Hessian at the end point is not positive definite, so this is not a converged fit.""",
}


def build(case):
    c = CASES[case]
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.cells = [
        md(INTRO.format(case=case, **{k: c[k] for k in ("name", "truth", "family")})), code(SETUP.format(case=case)),
        md(DATA_MD), code('FDP.plot_data(run, "Fig. 1");'),
        md(FITS_MD),
        code('for i, key in enumerate(run["fits"], start=1):\n'
             '    FDP.plot_trace(run, key, f"Fig. 2.{i}a")\n'
             '    FDP.plot_map(run, key, f"Fig. 2.{i}b")\n'
             '    FDP.plot_corner(run, key, f"Fig. 2.{i}c")\n'
             '    FDP.plot_potential(run, key, f"Fig. 2.{i}d")'),
        md(SUM_MD),
        code('for s in run["seeds"]:\n'
             '    r = FDP.load(run["N"], s)\n'
             '    print(f"data set {s}, {r[\'N\']} stars")\n'
             '    display(FDP.summary(r))\n'
             '    display(FDP.starts_table(r))'),
        md(CONCL[case])]
    os.makedirs(OUT, exist_ok=True)
    nbf.write(nb, os.path.join(OUT, c["file"]))
    print("wrote", os.path.join(OUT, c["file"]))


if __name__ == "__main__":
    for case in CASES:
        if sys.argv[1:] and case not in sys.argv[1:]:
            continue
        build(case)
