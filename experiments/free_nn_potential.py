"""The whole potential as a free network of (z, t), from a start that knows nothing of the true functional form.

    SNN_CASE=<shifted|w10_20> python -m experiments.free_nn_potential [smoke|full]        (USER request 2026-12-10)

The model is case A of experiments.extreme_tdp: Phi(z, t) = P0 [s(z, t) - s(0, t)], s = sum_j v_j tanh(a_j z / Z_EDGE +
b_j t / T_OBS + c_j), no static part, no baryons, no cap; the DF is the true family.  Two differences from Task 4:

  sizes   H = 8, 24, 38, 250 hidden units = 32, 96, 152, 1000 weights (DIAG_FREE_H=38: one size per cluster job).
  start   Task 4 pre-fitted the network to a scaled copy of the true static form.  Here it is pre-fitted (static,
          every b_j = 0) to the HARMONIC potential the stars themselves suggest,
              Phi_start(z) = 0.5 (sigma_w / sigma_z)^2 z^2,      sigma_z, sigma_w = the rms of the observed z, w,
          so nothing of the truth (ln cosh layers, rho_dm, h_dm) enters; its distance from the truth is in the
          results ("init" metrics).

Per run: extreme_tdp.one (capped joint L-BFGS, resumable every 25 evaluations; metrics of the fitted potential at
the time of the snapshot and of its time average; -ln L against the truth).  The static fit of the same stars (case
S, the yardstick of sigma_Phi) and -ln L at the true potential are recomputed by each job (about 2 minutes).
Results: results/DIAG_free_<case>.json (+ .part-* files of the cluster jobs) and results/DIAG_free_<case>_<key>.npz|.pt.
"""
import os
import sys
import time

from experiments import diag_common as DC          # first: threads, device

import numpy as np                                  # noqa: E402

from experiments import extreme_tdp as X            # noqa: E402
from experiments import satellite_nn as S           # noqa: E402

SIZES = (8, 24, 38, 250)
CONFIG = {"smoke": dict(N=1500, seeds=(7,), sizes=(8, 250), cap=6),
          "full": dict(N=20000, seeds=(122, 3, 7), sizes=SIZES, cap=int(os.environ.get("DIAG_FREE_CAP", 4000)))}


def harmonic(z, w):
    """Phi_start on ZGRID [(km/s)^2] from the observed stars alone."""
    return 0.5 * (np.std(w) / np.std(z)) ** 2 * S.ZGRID ** 2


def run(mode="full"):
    cfg = CONFIG[mode]
    X.PREFIX = "DIAG_free" if mode == "full" else "DIAG_free_smoke"
    st = DC.Store(f"results/{X.PREFIX}_{S.CASE}.json")
    sizes = tuple(int(h) for h in os.environ["DIAG_FREE_H"].split(",")) if "DIAG_FREE_H" in os.environ else cfg["sizes"]
    for seed in (DC.SEEDS if "DIAG_SEEDS" in os.environ else cfg["seeds"]):
        z, w, info = S.make_data(cfg["N"], seed=seed)
        Sg = info["S"]
        tag = f"N{cfg['N']}|s{seed}"
        if f"{tag}|truth" not in st:
            zt, wt = DC.tens(z, w)
            mt = S.Fit(S.TRUE_F0, "static").set_errors(Sg)
            st.put(f"{tag}|truth", dict(nll_exact=S.nll_of(S.TRUTH_REC, z, w, Sg),
                                        nll_family=DC.profile_at(mt, zt, wt, S.A_TRUE, S.H_TRUE, starts=("reset",))[0]))
        X.START_TARGET = None
        yard = X.one("S", 0, z, w, Sg, cfg["cap"], f"{tag}|S|H0", st)
        X.START_TARGET = harmonic(z, w)
        for H in sizes:
            t0 = time.time()
            r = X.one("A", H, z, w, Sg, cfg["cap"], f"{tag}|A|H{H}", st, yard)
            DC.log(f"{tag} free network, {4 * H} weights: NLL - true potential {r['nll'] - st[f'{tag}|truth']['nll_family']:+.2f} "
                   f"(start {r['nll_init'] - st[f'{tag}|truth']['nll_family']:+.0f}), Phi rel rms {r['init']['rel_rms']:.3f} -> "
                   f"{r['fit_obs']['rel_rms']:.3f} (at t_obs), {r['fit_mean']['rel_rms']:.3f} (time mean), prefit residual "
                   f"{r['prefit_resid']:.1e}  [{r['n_eval']} evals, converged {r['converged']}, {r['wall'] / 60:.0f} min, "
                   f"{(time.time() - t0) / max(r['n_eval'], 1):.2f} s per evaluation this session]")
    X.START_TARGET = None


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "full")
