"""The likelihood of the truth against every existing fit (NEXT_STEPS, Task 1; USER request 2026-12-12).

    SNN_CASE=<shifted|w10_20|iso> python -m experiments.truth_lnl            the table of one mock (~2 min)
    python -m experiments.truth_lnl merge                                    one table of all mocks

Per cached fit, on the fit's own stars:
    lnL_fit     the fit as stored (potential, f0, NN), re-evaluated now
    lnL_truth   the TRUE f0 in the TRUE potential at the TRUE Delta t = 800 Myr, nothing fitted
    dlnL        lnL_fit - lnL_truth      (> 0: the fit describes its stars better than the truth does)
Both are evaluated by the SAME function (satellite_nn.nll_of: the convolved likelihood of the observed stars, the
same cubature nodes, the same back-integration), so no constant differs between them; `lnL_fit_stored` is the number
the fit itself saved (the two agree unless the code changed since).

Normalisation.  ln L = sum_i ln p_i with p_i a probability DENSITY in (z [pc], w [km/s]) in both: the true f0 is an
analytic normalised density, a flow is the base Gaussian density times the Jacobian of its map (the log-determinant),
a mixture / isothermal is normalised analytically / on a grid, and the back-integration is symplectic (Jacobian 1).
Column `norm_f0` is the check: the integral of the fitted f0 over (z, w) on a grid, which must be 1.
On the figures: the header line of every fit figure (satellite_steps_plots.lnl_text, extreme_tdp_plots._header).

The fits covered: the ladder of the measurement-error notebooks (results/<PREFIX>_cmp_s<seed>.pkl: true family and
NF 8 / 16 / 32, static and "+NN"), and from their stores (stored numbers, same code at the time) the no-cap fits
(DIAG_task4) and the free-network fits (DIAG_free).  Output: results/TRUTH_lnL_<case>.csv, results/TRUTH_lnL_table.csv.
"""
import glob
import os
import sys

from experiments import diag_common as DC          # first: threads, SNN_ERRORS = 1

import numpy as np                                  # noqa: E402
import torch                                        # noqa: E402

from experiments import diag_plots as DP            # noqa: E402
from experiments import satellite_nn as S           # noqa: E402

CASES = ("shifted", "w10_20", "iso")
_ZN = torch.linspace(-5000.0, 5000.0, 2501, dtype=torch.float64)      # the normalisation grid: 4 pc x 0.5 km/s
_WN = torch.linspace(-250.0, 250.0, 1001, dtype=torch.float64)


def norm_f0(rec):
    """The integral of the fit's f0 over (z, w) (trapezoid on a 4 pc x 0.5 km/s grid): 1 for a normalised density."""
    Z, W = torch.meshgrid(_ZN, _WN, indexing="ij")
    with torch.no_grad():
        m = S.fit_of(rec)
        p = torch.exp(m.logf0_t(Z.reshape(-1), W.reshape(-1))).reshape(Z.shape)
        return float(torch.trapezoid(torch.trapezoid(p, _WN, dim=1), _ZN))


def _seeds():
    return sorted(int(p.rsplit("_s", 1)[1][:-4]) for p in glob.glob(f"results/{DC.PREFIX}_cmp_s*.pkl"))


def table():
    import pandas as pd
    rows = []
    for seed in _seeds():
        try:
            z, w, Sg, res = DC.load_set(seed)
        except (OSError, KeyError) as e:
            DC.log(f"data set {seed}: no stars ({e})")
            continue
        nll_t = S.nll_of(S.TRUTH_REC, z, w, Sg)
        for key, r in res.items():
            if not (isinstance(r, dict) and "state" in r and "nll" in r):
                continue
            nll_f = S.nll_of(r, z, w, Sg)
            rows.append(dict(case=S.CASE, source="ladder", seed=seed, fit=key, f0=str(r["f0"]), potential=r["pot"], n_stars=len(z),
                             lnL_fit=-nll_f, lnL_truth=-nll_t, dlnL=nll_t - nll_f, lnL_fit_stored=-r["nll"],
                             dlnL_stored=-r["nll_vs_truth"] if "nll_vs_truth" in r else np.nan,
                             rho_dm=S.RHO_DM * r["A"], h_dm=r["h"], norm_f0=norm_f0(r)))
            DC.log(f"s{seed} {key}: lnL_fit {-nll_f:.2f}  lnL_truth {-nll_t:.2f}  dlnL {nll_t - nll_f:+.2f}  "
                   f"(stored {rows[-1]['dlnL_stored']:+.2f})  int f0 = {rows[-1]['norm_f0']:.6f}")
    for src, name in (("DIAG_task4", "no cap"), ("DIAG_free", "free network")):      # stored numbers of the other fits
        st = DP.jload(f"{src}_{S.CASE}.json")
        for k, r in st.items():
            tag, _, fit = k.partition("|s")
            if fit.endswith("|truth") or not isinstance(r, dict) or "nll" not in r or r.get("partial") or not tag.startswith("N20000"):
                continue
            seed, fit = fit.split("|", 1)
            t = st.get(f"{tag}|s{seed}|truth")
            if t is None:
                continue
            rows.append(dict(case=S.CASE, source=name, seed=int(seed), fit=fit, f0=str(S.TRUE_F0), n_stars=r.get("N"),
                             potential={"S": "static", "A": "network only", "B": "half static + network"}[r["case"]],
                             lnL_fit=np.nan, lnL_truth=-t["nll_exact"], dlnL=np.nan, lnL_fit_stored=-r["nll"],
                             dlnL_stored=t["nll_exact"] - r["nll"], rho_dm=S.RHO_DM * r["A"] if r["case"] != "A" else np.nan,
                             h_dm=r["h"] if r["case"] != "A" else np.nan, norm_f0=np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(f"results/TRUTH_lnL_{S.CASE}.csv", index=False)
    lad = df[df.source == "ladder"]
    if len(lad):
        DC.log(f"{len(df)} fits ({len(lad)} re-evaluated).  Largest |lnL_fit - stored|: {np.abs(lad.lnL_fit - lad.lnL_fit_stored).max():.3g} nats; "
               f"largest |dlnL - stored|: {np.nanmax(np.abs(lad.dlnL - lad.dlnL_stored)):.3g} nats; "
               f"int f0 in [{lad.norm_f0.min():.6f}, {lad.norm_f0.max():.6f}]")
    return df


def load(case=None):
    """The saved table of one mock (None: all mocks, the merged table), or None if it was not made."""
    import pandas as pd
    p = os.path.join(DP.RES, f"TRUTH_lnL_{case}.csv" if case else "TRUTH_lnL_table.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def show(case=None, source="ladder"):
    """The table as the notebooks display it: one row per fit and data set."""
    df = load(case)
    if df is None:
        return None
    df = df[(df.source == source) & ~df.fit.str.contains("@")].copy()          # "@stalled" = superseded fits (kept in the CSV)
    df["lnL_fit"] = df.lnL_fit.fillna(df.lnL_fit_stored)
    df["ΔlnL = lnL_fit − lnL_truth"] = df.dlnL.fillna(df.dlnL_stored)
    cols = ["case"] * (case is None) + ["fit", "seed", "lnL_fit", "lnL_truth", "ΔlnL = lnL_fit − lnL_truth", "norm_f0"]
    return df[cols].rename(columns={"seed": "data set", "norm_f0": "∫f0 dz dw"}).set_index(cols[:-4]).round({"lnL_fit": 2, "lnL_truth": 2, "ΔlnL = lnL_fit − lnL_truth": 2, "∫f0 dz dw": 6})


def merge():
    import pandas as pd
    parts = [load(c) for c in CASES if load(c) is not None]
    df = pd.concat(parts, ignore_index=True)
    df.to_csv("results/TRUTH_lnL_table.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 500, "display.float_format", "{:.2f}".format):
        print(df[["case", "source", "seed", "fit", "lnL_fit", "lnL_fit_stored", "lnL_truth", "dlnL", "dlnL_stored", "norm_f0"]].to_string(index=False))


if __name__ == "__main__":
    {"merge": merge}.get(sys.argv[1] if len(sys.argv) > 1 else "table", table)()
