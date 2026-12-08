"""Figures and tables of the generic-f0 notebooks (experiments/f0_compare.py fits, one truth = one SNN_CASE).

load_runs() returns the fits in satellite_steps_plots' `runs` layout {seed: (res, evs)}: res = {"1b": the
yardstick (the true f0 family, not a tested model), <key>: NF 8 / 16 / 32, EQ...}, each the lower-NLL of its
blind start and its start at the true (A, h) (f0_compare.best_of), evs[key] = {"maps": f0, f(t_obs), df/dt on
the shown data set's grid} for the SHOW fits (cached in results/<PREFIX>_cmp_maps_s<seed>.pkl).
"""
import math

import numpy as np
import torch

from experiments import common as C
from experiments import eqdisc_f0 as E
from experiments import f0_compare as F
from experiments import satellite_nn as S
from experiments import satellite_steps as ST
from experiments import satellite_steps_plots as STP

NF_KEYS = [f"NF{n}" for n in F.NF_SIZES]
EQ_KEYS = ["EQ" + str(K) + (f"+psi{n}" if n else "") for K, n in F.LADDER]
KEYS = NF_KEYS + EQ_KEYS          # the notebooks use the keys a truth has (have_keys)


def have_keys(runs):
    """KEYS that every data set of `runs` has (NF 64 / 128 were fitted on some truths only)."""
    return [k for k in KEYS if all(k in res for res, _ in runs.values())]
SHOW = ["EQ0", "NF8", "NF16", "NF32", "EQ4", "EQ8", "EQ16", "EQ4+psi4", "EQ8+psi8"]    # drawn one by one


def load_runs(seeds, main=F.YARDSTICK_SEED):
    """The shown data set `main`, its data, and {seed: (res, evs)} with the maps of the SHOW fits on it.  The
    true family (the yardstick "1b") is fitted once, on `main`; data sets without their own use that one."""
    raw = {s: ST._load(F.path_of(s)) for s in seeds}
    res_all = {s: {k: F.best_of(raw[s], k) for k in ["1"] + KEYS if k in raw[s] or k + "@truth" in raw[s]}
               for s in seeds}
    out = F.prepare(main)
    grid, truth = ST.test_grid(out)
    path = f"results/{ST.PREFIX}_cmp_maps_s{main}.pkl"
    store = ST._load(path)
    runs = {}
    for s in [main] + [s for s in seeds if s != main]:
        res = {"1b": res_all[s].get("1", res_all[main]["1"]), **{k: res_all[s][k] for k in KEYS if k in res_all[s]}}
        evs = {r["key"]: {} for r in res.values()}
        if s == main:
            for k in show_keys(res):
                r = res[k]
                tag = (k, round(r["A"], 9), round(r["h"], 6), round(r["nll"], 4), grid.key)
                if tag not in store:
                    store[tag] = dict(name=r["name"], maps=grid.maps(S.rec_logf0(r), S.TDPot.of(r)))
                    ST._save(store, path)
                evs[k] = dict(store[tag], pot=S.potential_test(r))
        runs[s] = (res, evs)
    return main, out, runs, grid, truth


def show_keys(res):
    """SHOW keys the shown data set has, + NF 64 / 128 where fitted."""
    return [k for k in SHOW + ["NF64", "NF128"] if k in res]


def f0_table(runs, keys):
    """The fitted f0's shape (mean, rms width, excess kurtosis in z and w) by quadrature, value and
    (fit - truth)/sigma where the fit has a sigma for it (the f0(E) models: their Hessian); first row: the
    truth.  — = no sigma (the flows) or fixed by the model (a Gaussian has no excess kurtosis)."""
    import pandas as pd
    tr = F.true_shape()
    rows = [{"fit": "TRUTH", "data set": "", **{nm: STP._mix_fmt(nm, v) for nm, v in zip(STP.MIX_SHAPE, tr)}}]
    for k in keys:
        for s, (res, _) in runs.items():
            r = res.get(k)
            if r is None:                         # this data set does not have this fit
                continue
            vals, sd = r["shape_q"], r.get("shape_sd")
            row = {"fit": STP.label(r), "data set": s}
            for i, nm in enumerate(STP.MIX_SHAPE):
                ok = sd is not None and sd[i] > 1e-6 * max(abs(vals[i]), 1e-3)
                row[nm] = STP._mix_fmt(nm, vals[i]) + (f" ({(vals[i] - tr[i]) / sd[i]:+.1f}σ)" if ok else " (—)")
            rows.append(row)
    return STP._mix_columns(pd.DataFrame(rows).set_index(["fit", "data set"]))


def own_nsig(r):
    """n-sigma of the truth from the fit with the fit's OWN covariance (does its valley hold the truth?);
    None if its Hessian is not positive-definite (no valley)."""
    C = r.get("cov")
    if C is None or not np.all(np.isfinite(C)) or np.linalg.eigvalsh(C).min() <= 0:
        return None
    d = np.log([S.A_TRUE, S.H_TRUE]) - np.log([r["A"], r["h"]])
    return S._H.chi2_to_sigma(float(d @ np.linalg.solve(C, d)), 2)


def _true_curvature(z):
    """psi''(z) / nu^2 of the truth's reference potential: harmonic (1) for the Gaussian mixtures, the true
    potential's curvature 4 pi G rho(z) / nu^2 for the isothermal."""
    if S.CASE != "iso":
        return np.ones_like(z)
    e = 1.0
    return (S.phi_static(z + e) - 2 * S.phi_static(z) + S.phi_static(z - e)) / e ** 2 / C.NU ** 2


def plot_compare(runs, main, fig_name):
    """(a) the truth's n-sigma from each fit with the fit's own covariance (hollow = no positive-definite
    Hessian: the true family's sigma instead), (b) NLL - NLL(truth) on 3 new
    data sets, (c) N x KL(true f0 || fitted f0) with the k/2 of a correct model, each against the number of f0
    parameters for the flows and the two f0(E) ladders, every data set (lines = median); (d) data set `main`:
    the curvature of the f0(E) fits' reference potential against the truth's."""
    import matplotlib.pyplot as plt
    c_nf, c_eq, c_psi = "#eb6834", "#2a78d6", "#1baf7a"
    mark = dict(zip(runs, ("o", "s", "^")))
    rows = []
    for s, (res, _) in runs.items():
        for k in KEYS:
            if k not in res:
                continue
            r = res[k]
            own = own_nsig(r)
            v = (r["n_f0"], own if own is not None else -STP.joint_true_cov(r, res), float(np.mean(r["heldout"])),
                 r["kl_true"])
            if k.startswith("NF"):
                rows.append(("nf", s) + v)
            else:
                if r["n_psi"] == 0:
                    rows.append(("eq", s) + v)
                if r["n_psi"] or r["K"] == 0:
                    rows.append(("psi", s) + v)
    rows = np.array(rows, dtype=object)
    fams = [("nf", "normalizing flows (8 / 16 / 32 parameters)", c_nf),
            ("eq", "f0(E) with harmonic ψ: K energy splines", c_eq),
            ("psi", "f0(E) with free ψ: K energy splines + ψ splines", c_psi)]
    fig, ax = plt.subplots(1, 4, figsize=(26, 6.4), layout="constrained", width_ratios=(1, 1, 1, 1.1))
    spec = ((3, "truth from the fit [n-σ, the fit's own σ]"),
            (4, "NLL − NLL(truth) on 3 new data sets [nats, mean]"),
            (5, "N·KL(true f0 ‖ fitted f0) [nats, 20 000 stars]"))
    for j, (col, ylab) in enumerate(spec):
        a = ax[j]
        for fam, lab, colr in fams:
            sel = [x for x in rows[rows[:, 0] == fam] if np.isfinite(float(x[col]))]
            if not sel:
                continue
            ps = sorted(set(x[2] for x in sel))
            a.plot(ps, [np.median([abs(float(x[col])) for x in sel if x[2] == q]) for q in ps], "-", color=colr, lw=2,
                   label=lab)
            for x in sel:
                y, hollow = float(x[col]), col == 3 and float(x[col]) < 0      # no own sigma: hollow, true family's
                a.plot(x[2], abs(y), mark[x[1]], color=colr, ms=7, mec=colr if hollow else "white",
                       mfc="white" if hollow else colr, mew=1.2, ls="none")
        a.set_xscale("log")
        a.set_xticks([4, 6, 10, 15, 20, 30, 40]); a.set_xticklabels(["4", "6", "10", "15", "20", "30", "40"])
        a.set_xlabel("number of f0 parameters"); a.set_ylabel(ylab)
        a.grid(True, color="#e4e3df", lw=0.8); a.set_axisbelow(True)
    ax[0].set_yscale("log"); ax[0].set_ylim(0.05, 50)
    ax[0].set_yticks([0.1, 0.3, 1, 2, 3, 5, 10, 30]); ax[0].set_yticklabels(["0.1", "0.3", "1", "2", "3", "5", "10", "30"])
    ax[0].axhspan(0.05, 2.0, color="#f1f0ec", zorder=0)
    ax[0].set_title("(a) the potential: is the truth inside the fit's valley?\n(hollow: no own σ, true family's σ)")
    ax[1].set_yscale("symlog", linthresh=10); ax[1].axhline(0, color="0.4", lw=0.8)
    ax[1].set_title("(b) f0 + potential on new stars (0 = as good as the truth)")
    ax[2].set_yscale("log")
    q = np.array([4, 40])
    ax[2].plot(q, q / 2, ":", color="0.35", lw=1.2, label="k / 2 = expected for a correct model with k parameters")
    ax[2].set_title("(c) the f0: distance of the fitted f0 from the true f0")
    for s, m in mark.items():
        ax[0].plot([], [], m, color="0.4", ls="none", label=f"data set {s}" + (" (shown)" if s == main else ""))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=10, frameon=False)
    ax[2].legend(loc="lower right", fontsize=8.5, frameon=False)
    # (d) the reference potential's curvature on the shown data set
    a = ax[3]
    zs = torch.linspace(-1100.0, 1100.0, 441)
    res = runs[main][0]
    for k, colr in (("EQ0", "0.6"), ("EQ4", c_eq), ("EQ16", "#0d2a57"), ("EQ4+psi4", "#7fd3b4"), ("EQ8+psi8", c_psi)):
        if k not in res:
            continue
        r = res[k]
        f0, p = E.EqDiscF0(r["K"], r["n_psi"], r["ref"], r["N"]), torch.as_tensor(r["p"])
        with torch.no_grad():
            d2 = (f0.ref_potential(p, zs + 1.0) - 2 * f0.ref_potential(p, zs) + f0.ref_potential(p, zs - 1.0))
        a.plot(zs, (d2 / C.NU ** 2).numpy(), color=colr, lw=1.8, label=f"{STP._eq_name(r)} ({r['n_f0']} p)")
    a.plot(zs, _true_curvature(zs.numpy()), "k--", lw=1.2, label="truth")
    a.set_ylim(0.0, 2.5); a.set_xlabel("$z$ [pc]"); a.set_ylabel("ψ''(z) / ν²")
    a.set_title(f"(d) data set {main}: curvature ψ''(z) of the f0(E) fits\n(f0 depends on z only through ψ)")
    a.grid(True, color="#e4e3df", lw=0.8); a.legend(fontsize=8.5, loc="upper right", frameon=False)
    fig.suptitle(fig_name, fontsize=14)
    plt.show()
    return fig


def _stuck(r):
    """'—' if the blind start reached the lower minimum (within 0.5 nat), else how much higher it stayed."""
    d = r.get("dnll_start", float("nan"))
    return "—" if not np.isfinite(d) or d < 0.5 else f"{d:.1f}"


def summary(runs, keys):
    """One row per fit: the cells of the conclusions table, data sets in runs order."""
    import pandas as pd
    rows = []
    for k in keys:
        r0 = runs[next(iter(runs))][0][k]
        cells = {"fit": STP.label(r0).replace(" + static potential", ""), "params": r0["n_f0"]}
        for name, f in (("truth from fit, own σ", lambda r, res: "no σ" if own_nsig(r) is None else f"{own_nsig(r):.1f}"),
                        ("true family's σ", lambda r, res: f"{STP.joint_true_cov(r, res):.1f}"),
                        ("NLL − truth, own stars", lambda r, res: f"{r['nll_vs_truth']:+.1f}"),
                        ("NLL − truth, new", lambda r, res: f"{np.mean(r['heldout']):+.1f}"),
                        ("f0 distance N·KL", lambda r, res: f"{r['kl_true']:.1f}"),
                        ("blind start stuck by [nats]", lambda r, res: _stuck(r))):
            cells[name] = " / ".join(f(res[k], res) for _, (res, _) in runs.items())
        rows.append(cells)
    return pd.DataFrame(rows).set_index("fit")


# ---- the "+ time-dependent NN" notebooks: the true family (once) and NF 8 / 16 / 32, each + Phi_NN ----------
def load_runs_nn(seed=F.YARDSTICK_SEED):
    """The data set, {seed: (res, evs)} of the NN fits and of the same fits without the NN (res["1b"] = the
    static true family, the yardstick of sigma; res["NF<n>"] = the static flows), all with their maps, and
    {NN key: the same fit without the NN}."""
    raw = ST._load(F.path_of(seed))
    out = F.prepare(seed)
    grid, truth = ST.test_grid(out)
    keys = [k for k in F.NN_KEYS if k in raw]
    static = {k: F.best_of(raw, k[:-3]) for k in keys}
    res = {"1b": F.best_of(raw, "1"), **{k: raw[k] for k in keys},
           **{k[:-3]: static[k] for k in keys if k != "1+NN"}}
    path = f"results/{ST.PREFIX}_cmp_maps_s{seed}.pkl"
    store = ST._load(path)
    evs = {}
    for r in res.values():
        tag = (r["key"], round(r["A"], 9), round(r["h"], 6), round(r["nll"], 4), grid.key)
        if tag not in store:
            store[tag] = dict(name=r["key"], maps=grid.maps(S.rec_logf0(r), S.TDPot.of(r)))
            ST._save(store, path)
        evs[r["key"]] = dict(store[tag], pot=S.potential_test(r))
    return seed, out, {seed: (res, evs)}, grid, truth, static


def plot_nn_results(runs, static, fig_name):
    """Per fit, without (blue) and with (orange) the time-dependent NN: (a) the truth's n-sigma with the fit's
    own sigma (hollow: NN held fixed or no sigma -> the true family's), (b) the largest |Phi_NN| / Phi_0 against
    the 10 % cap, (c) NLL - NLL(truth) on its own stars, (d) on 3 new data sets (mean, bar = range)."""
    import matplotlib.pyplot as plt
    (seed, (res, _)), = runs.items()
    keys = [k for k in F.NN_KEYS if k in res]
    x = np.arange(len(keys))
    names = [STP.label(static[k]).replace(" + static potential", "").replace(" f0", "\nf0") for k in keys]
    c_s, c_n = "#2a78d6", "#eb6834"
    fig, ax = plt.subplots(1, 4, figsize=(26, 6.0), layout="constrained")

    def nsig(r):
        pt = S.potential_test(r)
        if pt["sigma"] is None:
            return STP.joint_true_cov(r, res), True
        return pt["sigma"], bool(pt.get("conditional"))
    for i, k in enumerate(keys):
        for dx, r, c in ((-0.15, static[k], c_s), (0.15, res[k], c_n)):
            v, hollow = nsig(r)
            ax[0].plot(i + dx, v, "o", ms=10, color=c, mfc="white" if hollow else c, mew=2)
            ho = np.asarray(r["heldout"])
            ax[2].plot(i + dx, r["nll_vs_truth"], "o", ms=10, color=c)
            ax[3].errorbar(i + dx, ho.mean(), yerr=[[ho.mean() - ho.min()], [ho.max() - ho.mean()]], fmt="o", ms=10,
                           color=c, capsize=4)
        ax[1].bar(i, 100 * res[k]["nn_share"], width=0.5, color=c_n)
    ax[1].axhline(100 * S.ALPHA, color="k", ls="--", lw=1.2, label="the cap (10 %)")
    ax[0].set_yscale("log"); ax[0].set_ylim(0.05, 50); ax[0].axhspan(0.05, 2.0, color="#f1f0ec", zorder=0)
    ax[0].set_yticks([0.1, 0.3, 1, 2, 3, 5, 10, 30]); ax[0].set_yticklabels(["0.1", "0.3", "1", "2", "3", "5", "10", "30"])
    ax[0].set_ylabel("truth from the fit [n-σ, the fit's own σ]")
    ax[0].set_title("(a) the static potential: is the truth inside the valley?\n(hollow: NN held fixed / no own σ)")
    ax[1].set_ylabel("largest |Φ_NN(z,t)| / Φ0,fit(z)  [%]"); ax[1].set_title("(b) how much time-dependent potential the fit uses")
    ax[2].set_ylabel("NLL − NLL(truth) [nats]"); ax[2].set_title("(c) on its own stars")
    ax[3].set_ylabel("NLL − NLL(truth) [nats]"); ax[3].set_title("(d) on 3 new data sets (0 = as good as the truth)")
    for a in ax[2:]:
        a.set_yscale("symlog", linthresh=10); a.axhline(0, color="0.4", lw=0.8)
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(names, fontsize=10); a.grid(True, axis="y", color="#e4e3df", lw=0.8)
        a.set_axisbelow(True)
    ax[0].plot([], [], "o", color=c_s, ms=10, label="static potential only")
    ax[0].plot([], [], "o", color=c_n, ms=10, label="static + time-dependent NN (cap 10 %)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=11, frameon=False)
    ax[1].legend(fontsize=10, frameon=False)
    fig.suptitle(fig_name, fontsize=14)
    plt.show()
    return fig


def nn_summary(runs, static):
    """One row per fit: own n-sigma, NN share, NLL against the truth's, without -> with the NN."""
    import pandas as pd
    (seed, (res, _)), = runs.items()
    rows = []
    for k in [k for k in F.NN_KEYS if k in res]:
        s, n = static[k], res[k]
        def ns(r):
            pt = S.potential_test(r)
            return "no σ" if pt["sigma"] is None else f"{pt['sigma']:.1f}" + ("*" if pt.get("conditional") else "")
        rows.append({"fit": STP.label(s).replace(" + static potential", ""),
                     "truth from fit, own σ: static → +NN": f"{ns(s)} → {ns(n)}",
                     "largest |Φ_NN|/Φ0": f"{100 * n['nn_share']:.1f} %",
                     "NLL − truth, own stars": f"{s['nll_vs_truth']:+.1f} → {n['nll_vs_truth']:+.1f}",
                     "NLL − truth, new (mean)": f"{np.mean(s['heldout']):+.1f} → {np.mean(n['heldout']):+.1f}",
                     "f0 distance N·KL": f"{s['kl_true']:.1f} → {n['kl_true']:.1f}"})
    return pd.DataFrame(rows).set_index("fit")
