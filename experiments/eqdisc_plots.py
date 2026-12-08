"""Figures and tables of the equilibrium-disc f0 notebook (experiments/eqdisc_f0.py fits, SNN_CASE "w2").

The fits are drawn with satellite_steps_plots (plot_fit, results_table): load_runs() returns them in its
`runs` layout {seed: (res, evs)}, res = {"1b": the true model (2-Gaussian mixture), <key>: equilibrium-disc
fit}, evs[key] = {"maps": f0, f(t_obs), df/dt on the data set's grid} for the fits drawn one by one, on
every data set (cached in results/W2EQ2_maps_s<seed>.pkl), {} otherwise.
"""
import math
import os
import pickle

import numpy as np
import torch

from experiments import common as C
from experiments import eqdisc_f0 as E
from experiments import satellite_nn as S
from experiments import satellite_steps as ST
from experiments import satellite_steps_plots as STP

TAG = "W2EQ2"
SHOW = ["1", "EQ0", "EQ3", "EQ8", "EQ16", "EQ4+psi4", "EQ8+psi8", "EQ16+psi16"]    # drawn one by one
KEYS = ["EQ" + str(K) + (f"+psi{n}" if n else "") for K, n in E.LADDER]


def _eq(seed, K, n):
    r = pickle.load(open(E._path(TAG, seed, K, n), "rb"))
    r["key"] = r["f0"]
    r["name"] = STP.label(r)
    return r


def load_runs(seeds, N):
    """{seed: (res, evs)} of every equilibrium-disc fit + the true model, with the maps of the SHOW fits on
    every data set (cached in results/W2EQ2_maps_s<seed>.pkl), and STP.shown_sets of the data sets."""
    outs = {s: ST.prepare(s) for s in seeds}
    sets = STP.shown_sets(outs, N)
    runs = {}
    for s in seeds:
        grid = sets[s][0]
        path = f"results/{TAG}_maps_s{s}.pkl"
        store = ST._load(path)
        res = {"1b": ST._load(ST.path_of(s))["1b"]}
        res.update({k: _eq(s, K, n) for k, (K, n) in zip(KEYS, E.LADDER)})
        evs = {r["key"]: {} for r in res.values()}
        for k in SHOW:
            r = STP._rec(res, k)
            tag = (k, round(r["A"], 9), round(r["h"], 6), round(r["nll"], 4), grid.key)
            if tag not in store:
                store[tag] = dict(name=r["name"], maps=grid.maps(S.rec_logf0(r), S.TDPot.of(r)))
                ST._save(store, path)
            evs[r["key"]] = dict(store[tag], pot=S.potential_test(r))
        runs[s] = (res, evs)
    return runs, sets


def f0_table(runs, keys):
    """The fitted f0's shape (mean, rms width, excess kurtosis in z and w), value (pull) against the truth
    (first row), sigma from each fit's own Hessian (delta method).  — = fixed by the model (the Gaussian's
    kurtosis is 0)."""
    import pandas as pd
    tr = STP.mix_truth(shape=True)
    rows = [{"fit": "TRUTH", "data set": "", **{nm: STP._mix_fmt(nm, v) for nm, v in zip(STP.MIX_SHAPE, tr)}}]
    for k in keys:
        for s, (res, _) in runs.items():
            r = STP._rec(res, k)
            if r["f0"] == "mix":
                _, vals, sd = STP.mix_numbers(r, shape=True)
            else:
                vals, sd = r["shape"], r["shape_sd"]
            row = {"fit": STP.label(r), "data set": s}
            for i, nm in enumerate(STP.MIX_SHAPE):
                ok = sd is not None and sd[i] > 1e-6 * max(abs(vals[i]), 1e-3)
                row[nm] = STP._mix_fmt(nm, vals[i]) + (f" ({(vals[i] - tr[i]) / sd[i]:+.1f}σ)" if ok else " (—)")
            rows.append(row)
    return STP._mix_columns(pd.DataFrame(rows).set_index(["fit", "data set"]))


def _nsig(r, res):
    return STP.joint_true_cov(r, res)


def plot_ladder(runs, main, fig_name):
    """(a) (rho_dm, h_dm) from the truth in n-sigma (true model's sigma), (b) NLL - NLL(truth) on 3 new data
    sets, (c) N x KL(true f0 || fitted f0), each against the number of f0 parameters, every data set (lines =
    median); the spline f0 with no assumption (logspline_f0, results/W2LS_*) for scale.  (d) The curvature of
    the fitted reference potential psi''(z) / nu^2 on data set `main` (the truth: 1)."""
    import matplotlib.pyplot as plt
    c_eq, c_psi, c_ls, ink = "#2a78d6", "#1baf7a", "#eb6834", "#0b0b0b"
    mark = dict(zip(runs, ("o", "s", "^")))
    rows = []                                  # (family, seed, n_f0, n-sigma, new-star NLL, N KL)
    for s, (res, _) in runs.items():
        for k in KEYS:
            r = res[k]
            if r["K"] == 1:                    # a fixed-width base + 1 spline: the Gaussian's 4 numbers
                continue
            v = (r["n_f0"], _nsig(r, res), float(np.mean(r["heldout"])), r["kl_true"])
            if r["n_psi"] == 0:
                rows.append(("eq", s) + v)
            if r["n_psi"] or r["K"] == 0:      # both curves start at the Gaussian
                rows.append(("psi", s) + v)
        m = res["1b"]
        rows.append(("mix", s, 7, _nsig(m, res), float(np.mean(m["heldout"])), np.nan))
        for nb in (4, 6, 8, 12, 16, 20):
            f = f"results/W2LS_s{s}_nb{nb}.pkl"
            if os.path.exists(f):
                r = pickle.load(open(f, "rb"))
                rows.append(("ls", s, r["n_params"] - 2, _nsig(r, res), float(np.mean(r["heldout"])), np.nan))
    rows = np.array(rows, dtype=object)
    fams = [("eq", "f0(E) with harmonic ψ: K energy splines", c_eq),
            ("psi", "f0(E) with free ψ: K energy splines + ψ splines", c_psi),
            ("ls", "for scale: spline f0 with no assumption (logspline_f0)", c_ls)]
    fig, ax = plt.subplots(1, 4, figsize=(26, 6.2), layout="constrained", width_ratios=(1, 1, 1, 1.1))
    spec = ((3, "(ρ_dm, h_dm) from the truth [n-σ, true model's σ]"),
            (4, "NLL − NLL(truth) on 3 new data sets [nats, mean]"),
            (5, "N·KL(true f0 ‖ fitted f0) [nats, 20 000 stars]"))
    for j, (col, ylab) in enumerate(spec):
        a = ax[j]
        for fam, lab, colr in fams:
            sel = [x for x in rows[rows[:, 0] == fam] if np.isfinite(float(x[col]))]
            if not sel:
                continue
            ps = sorted(set(x[2] for x in sel))
            a.plot(ps, [np.median([float(x[col]) for x in sel if x[2] == q]) for q in ps], "-", color=colr, lw=2,
                   label=lab)
            for x in sel:
                a.plot(x[2], float(x[col]), mark[x[1]], color=colr, ms=7, mec="white", mew=1.0, ls="none")
        for x in rows[rows[:, 0] == "mix"]:
            if np.isfinite(float(x[col])):
                a.plot(7, float(x[col]), mark[x[1]], color=ink, ms=8, mec="white", mew=1.0)
        a.set_xscale("log")
        a.set_xticks([4, 6, 10, 15, 20, 30, 50, 100, 170])
        a.set_xticklabels(["4", "6", "10", "15", "20", "30", "50", "100", "170"])
        a.set_xlabel("number of f0 parameters"); a.set_ylabel(ylab)
        a.grid(True, color="#e4e3df", lw=0.8); a.set_axisbelow(True)
    ax[0].set_yscale("log"); ax[0].set_ylim(0.08, 20)
    ax[0].set_yticks([0.1, 0.3, 1, 2, 3, 5, 10]); ax[0].set_yticklabels(["0.1", "0.3", "1", "2", "3", "5", "10"])
    ax[0].axhspan(0.08, 2.0, color="#f1f0ec", zorder=0); ax[0].set_title("(a) the potential")
    ax[1].set_yscale("symlog", linthresh=10); ax[1].axhline(0, color="0.4", lw=0.8)
    ax[1].set_title("(b) f0 + potential on new stars (0 = as good as the truth)")
    ax[2].set_yscale("log"); ax[2].set_ylim(0.5, 120)
    q = np.array([4, 40])
    ax[2].plot(q, q / 2, ":", color="0.35", lw=1.2, label="k / 2 = expected for a correct model with k parameters")
    ax[2].set_title("(c) the f0: distance of the fitted f0 from the true f0")
    ax[2].legend(loc="upper center", fontsize=8.5, frameon=False)
    ax[0].plot([], [], "s", color=ink, label="2-Gaussian mixture = the true f0 family (7 parameters)")
    for s, m in mark.items():
        ax[0].plot([], [], m, color="0.4", ls="none", label=f"data set {s}" + (" (shown)" if s == main else ""))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=10, frameon=False)
    # (d) the reference potential's curvature on the shown data set
    a = ax[3]
    zs = torch.linspace(-1100.0, 1100.0, 441)
    res = runs[main][0]
    for k, colr in (("EQ0", "0.6"), ("EQ3", c_eq), ("EQ16", "#0d2a57"), ("EQ4+psi4", "#7fd3b4"), ("EQ8+psi8", c_psi),
                    ("EQ16+psi16", "#0e6b49")):
        r = res[k]
        f0, p = E.EqDiscF0(r["K"], r["n_psi"], r["ref"], r["N"]), torch.as_tensor(r["p"])
        with torch.no_grad():
            d2 = (f0.ref_potential(p, zs + 1.0) - 2 * f0.ref_potential(p, zs) + f0.ref_potential(p, zs - 1.0))
        a.plot(zs, (d2 / C.NU ** 2).numpy(), color=colr, lw=1.8, label=f"{STP._eq_name(r)} ({r['n_f0']} p)")
    a.axhline(1.0, color="k", lw=1.0, ls="--", label="truth")
    a.set_ylim(0.0, 2.5); a.set_xlabel("$z$ [pc]"); a.set_ylabel("ψ''(z) / ν²")
    a.set_title(f"(d) data set {main}: curvature ψ''(z) of the f0(E) fits\n(truth: harmonic, ψ'' = ν²)")
    a.grid(True, color="#e4e3df", lw=0.8); a.legend(fontsize=8.5, loc="upper right", frameon=False)
    fig.suptitle(fig_name, fontsize=14)
    plt.show()
    return fig
