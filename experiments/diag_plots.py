"""Figures and small tables of the error-diagnosis extension, from the SAVED results only (results/DIAG_*): nothing
here evaluates a likelihood, and satellite_nn is not imported (the notebooks and error_diagnosis.md use this module).
"""
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
A_TRUE, H_TRUE, RHO = 1.0, 250.0, 0.01
C = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", yellow="#eda100", violet="#6250d6", red="#e34948",
         ink="#0b0b0b", muted="#52514e", surface="#fcfcfb", grid="#e4e3df")
LEV = (1.15, 3.09, 5.91)                              # Delta(-ln L) of 1, 2, 3 sigma for 2 parameters
CASE_NAME = {"shifted": "shifted Gaussian", "w10_20": "double Gaussian (10 + 20 km/s)", "iso": "isothermal"}


def _plt():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": C["surface"], "axes.facecolor": C["surface"], "axes.edgecolor": C["muted"],
                         "axes.labelcolor": C["ink"], "xtick.color": C["muted"], "ytick.color": C["muted"],
                         "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10, "legend.frameon": False, "lines.linewidth": 2})
    return plt


def jload(name):
    """A results/DIAG_*.json store with its part files (<name>.part-*.json, written by the cluster jobs) merged."""
    import glob
    p, out = os.path.join(RES, name), {}
    for q in [p] + sorted(glob.glob(p[:-5] + ".part-*.json")):
        if os.path.exists(q):
            out.update(json.load(open(q)))
    return out


# ---- Task 2 -----------------------------------------------------------------------------------------------------
def grid_stats(path):
    """From a saved -ln L(A, h) grid: the minimum, the profile-likelihood 1-sigma intervals (Delta = 0.5 after
    minimising over the other parameter) and the mean / sd of the grid posterior exp(-Delta) (flat prior in A, h)."""
    from scipy.interpolate import RectBivariateSpline
    d = np.load(path)
    As, hs, G = d["As"], d["hs"], d["nll"]
    if not np.all(np.isfinite(G)):
        return None
    sp = RectBivariateSpline(As, hs, G - G.min(), kx=3, ky=3)
    a, h = np.linspace(As[0], As[-1], 641), np.linspace(hs[0], hs[-1], 681)
    D = sp(a, h)
    D = D - D.min()
    i, j = np.unravel_index(D.argmin(), D.shape)
    out = dict(A_min=float(a[i]), h_min=float(h[j]), nll_min=float(G.min()), dnll_truth=float(sp(A_TRUE, H_TRUE)[0, 0] - sp(a[i], h[j])[0, 0]),
               A_fit=float(d["A_fit"]), h_fit=float(d["h_fit"]), nll_fit=float(d["nll_fit"]))
    for name, x, prof in (("A", a, D.min(1)), ("h", h, D.min(0))):
        ok = x[prof <= 0.5]
        out[f"{name}_lo"], out[f"{name}_hi"] = float(ok.min()), float(ok.max())
        out[f"sig_{name}_profile"] = float(0.5 * (ok.max() - ok.min()))
    P = np.exp(-D)
    P /= P.sum()
    for name, x, p in (("A", a, P.sum(1)), ("h", h, P.sum(0))):
        mu = float((x * p).sum())
        out[f"{name}_post"], out[f"sig_{name}_post"] = mu, float(math.sqrt(((x - mu) ** 2 * p).sum()))
    return out


def cut_width(t, y, level=0.5):
    """Half-width in ln units where the cut y(t) rises by `level` above its minimum (mean of both sides)."""
    y = y - np.nanmin(y)
    k = int(np.nanargmin(y))
    w = []
    for sl in (slice(k, None), slice(k, None, -1)):
        tt, yy = np.abs(t[sl] - t[k]), y[sl]
        up = np.where(yy >= level)[0]
        if len(up) and up[0] > 0:
            i = up[0]
            w.append(tt[i - 1] + (level - yy[i - 1]) * (tt[i] - tt[i - 1]) / (yy[i] - yy[i - 1]))
    return float(np.mean(w)) if w else float("nan")


def _ellipse(ax, A, h, sA, sh, corr, color, label, ls="-"):
    if not all(np.isfinite([sA, sh, corr])):
        return
    th = np.linspace(0, 2 * np.pi, 200)
    L = np.linalg.cholesky(np.array([[sA ** 2, corr * sA * sh], [corr * sA * sh, sh ** 2]]))
    r = math.sqrt(2 * LEV[0])                         # the 2-parameter 1-sigma contour (39 % -> 68 %: Delta chi2 = 2.30)
    xy = L @ np.vstack([np.cos(th), np.sin(th)]) * r
    ax.plot(RHO * (A + xy[0]), h + xy[1], color=color, ls=ls, lw=1.5, label=label)


def task2_surface(case, seed=7):
    """The 2-D likelihood surface, static and with the NN of the "+NN" fit frozen, with the Hessian ellipses."""
    import pandas as pd
    plt = _plt()
    sg = pd.read_csv(os.path.join(RES, f"DIAG_task2_sigmas_{case}.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, sharey=True)
    for ax, mode, key, title in zip(axes, ("static", "nnfrozen"), ("1", "1+NN"),
                                    ("static potential (DF re-optimised at every node)",
                                     "TDP on: NN frozen at its fit (DF re-optimised)")):
        p = os.path.join(RES, f"DIAG_task2_{case}_s{seed}_grid_{mode}.npz")
        if not os.path.exists(p):
            ax.set_title(title + "\n(not computed yet)", fontsize=10)
            continue
        d = np.load(p)
        D = d["nll"] - np.nanmin(d["nll"])
        cs = ax.contour(RHO * d["As"], d["hs"], D.T, levels=LEV, colors=[C["blue"]], linewidths=[2, 1.4, 0.9])
        ax.clabel(cs, fmt={LEV[0]: "1σ", LEV[1]: "2σ", LEV[2]: "3σ"}, fontsize=8)
        ax.contourf(RHO * d["As"], d["hs"], D.T, levels=[0, *LEV], colors=[C["blue"]], alpha=0.10)
        r = sg[(sg.seed == seed) & (sg.fit == key)].iloc[0]
        _ellipse(ax, r.rho0 / RHO, r.h, r.sig_rho0_reported / RHO, r.sigh_reported, r.corr_reported, C["orange"],
                 f"reported error ellipse ({'NN held fixed' if r.reported_kind == 'cond' else 'Hessian, all parameters'})")
        ax.plot(r.rho0, r.h, "o", color=C["orange"], ms=7, mec=C["surface"], mew=1.5, label="the fit")
        ax.plot(RHO * A_TRUE, H_TRUE, "*", color=C["ink"], ms=13, mec=C["surface"], mew=1, label="truth")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(r"$\rho_{\rm dm}$ [M$_\odot$ pc$^{-3}$]")
    axes[0].set_ylabel(r"$h_{\rm dm}$ [pc]")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{CASE_NAME[case]}, true DF family, data set {seed}: likelihood-ratio contours (blue) against the reported ellipse",
                 fontsize=11)
    fig.tight_layout()
    return fig


def task2_cuts(case, seed=7):
    """1-D cuts through each fit's minimum: everything else fixed against the DF re-optimised, static against NN frozen."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    rows = []
    for mode, col, lab in (("static", C["blue"], "static fit"), ("nnfrozen", C["orange"], "TDP fit, NN frozen")):
        p = os.path.join(RES, f"DIAG_task2_{case}_s{seed}_cuts_{mode}.npz")
        if not os.path.exists(p):
            continue
        d = np.load(p)
        for ax, name, x0, unit in zip(axes, ("A", "h"), (RHO * d["A_fit"], d["h_fit"]), (RHO, 1.0)):
            x = x0 * np.exp(d["t"])
            for kind, ls in (("fixed", ":"), ("prof", "-")):
                y = d[f"{name}_{kind}"] - np.nanmin(d[f"{name}_prof"])
                ax.plot(x, y, color=col, ls=ls, label=f"{lab}: {'all other parameters fixed' if kind == 'fixed' else 'DF re-optimised'}")
                rows.append(dict(model=lab, parameter="rho_dm" if name == "A" else "h", scan=kind,
                                 half_width=float(x0) * cut_width(d["t"], d[f"{name}_{kind}"])))
    for ax, xl in zip(axes, (r"$\rho_{\rm dm}$ [M$_\odot$ pc$^{-3}$]", r"$h_{\rm dm}$ [pc]")):
        ax.axhline(0.5, color=C["muted"], lw=0.8)
        ax.set_ylim(-0.2, 6)
        ax.set_xlabel(xl)
    axes[0].set_ylabel(r"$\Delta(-\ln L)$")
    axes[0].axvline(RHO, color=C["ink"], lw=0.8, ls="--")
    axes[1].axvline(H_TRUE, color=C["ink"], lw=0.8, ls="--", label="truth")
    axes[1].legend(fontsize=7.5, loc="upper center")
    fig.suptitle(f"{CASE_NAME[case]}, data set {seed}: 1-D scans through each fit's own minimum (grey line: Δ = 0.5)", fontsize=11)
    fig.tight_layout()
    return fig, rows


# ---- Task 4 -----------------------------------------------------------------------------------------------------
def task4_table(case="shifted"):
    import pandas as pd
    st = jload(f"DIAG_task4_{case}.json")
    rows = []
    for key, r in st.items():
        if key.endswith("truth") or r.get("partial"):
            continue
        tr = st[key.rsplit("|", 2)[0] + "|truth"]
        rows.append({"run": key, "case": r["case"], "NN weights": r["n_weights"], "stars": r["N"],
                     "start: Phi rel. RMS": r["init"]["rel_rms"], "fit: Phi rel. RMS (t_obs)": r["fit_obs"]["rel_rms"],
                     "fit: Phi rel. RMS (time mean)": r["fit_mean"]["rel_rms"], "fit: K_z rel. RMS (t_obs)": r["fit_obs"]["kz_rms"],
                     "chi2 / node (yardstick sigma_Phi)": r["fit_obs"]["chi2_yard"] / r["fit_obs"]["n_nodes"]
                     if r["fit_obs"].get("chi2_yard") is not None else np.nan,
                     "time dependence": r["time_dep"],
                     "-lnL(start) - truth": r["nll_init"] - tr["nll_family"], "-lnL(fit) - truth": r["nll"] - tr["nll_family"],
                     "evaluations": r["n_eval"], "converged": r["converged"], "minutes": r["wall"] / 60})
    return pd.DataFrame(rows).set_index("run") if rows else pd.DataFrame()


def task4_potentials(case="shifted"):
    """Phi(z) of the truth, the start and the fit (at the snapshot and its time average), one panel per run."""
    plt = _plt()
    st = jload(f"DIAG_task4_{case}.json")
    keys = [k for k in st if not k.endswith("truth") and not st[k].get("partial")]
    if not keys:
        return None
    fig, axes = plt.subplots(2, len(keys), figsize=(3.6 * len(keys), 6.2), sharex=True, squeeze=False)
    for j, k in enumerate(keys):
        d = np.load(os.path.join(RES, f"DIAG_task4_{case}_{k.replace('|', '_')}.npz"))
        z, zm = d["z"], st[k]["z_max"]
        sel = np.abs(z) <= 1.6 * zm
        ax = axes[0, j]
        ax.plot(z[sel], d["phi_true"][sel], color=C["ink"], lw=2.5, label="truth")
        ax.plot(z[sel], d["phi_init"][-1][sel], color=C["muted"], ls=":", label="start")
        ax.plot(z[sel], d["phi_fit"][-1][sel], color=C["orange"], label="fit at $t_{obs}$")
        ax.plot(z[sel], d["phi_fit_mean"][sel], color=C["blue"], ls="--", label="fit, time average")
        ax.axvspan(-zm, zm, color=C["blue"], alpha=0.05)
        r = st[k]
        name = {"A": "A: TDP only", "B": "B: 50 % static + TDP", "S": "standard static fit"}[r["case"]]
        ax.set_title(f"{name}" + (f", {r['n_weights']} weights" if r["n_weights"] else "") +
                     f"\n{r['n_eval']} evaluations" + ("" if r["converged"] else " (cap reached)"), fontsize=9)
        ax = axes[1, j]
        for i, t in enumerate(d["t"]):
            ax.plot(z[sel], (d["phi_fit"][i] - d["phi_true"])[sel], color=C["orange"], lw=0.8, alpha=0.25 + 0.75 * i / (len(d["t"]) - 1))
        ax.plot(z[sel], (d["phi_fit_mean"] - d["phi_true"])[sel], color=C["blue"], ls="--")
        ax.axhline(0, color=C["ink"], lw=0.8)
        ax.axvspan(-zm, zm, color=C["blue"], alpha=0.05)
        ax.set_xlabel("z [pc]")
    axes[0, 0].set_ylabel(r"$\Phi$ [(km/s)$^2$]")
    axes[1, 0].set_ylabel(r"$\Phi_{\rm fit}(z, t) - \Phi_{\rm true}$   (t = 0 … 800 Myr, light → dark)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{CASE_NAME[case]}: potentials of the extreme-TDP runs (shaded: the range holding 95 % of the stars)", fontsize=11)
    fig.tight_layout()
    return fig


def task4_traces(case="shifted"):
    plt = _plt()
    st = jload(f"DIAG_task4_{case}.json")
    keys = [k for k in st if not k.endswith("truth") and not st[k].get("partial") and st[k]["case"] != "S"]
    if not keys:
        return None
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for k, col in zip(keys, (C["blue"], C["orange"], C["aqua"], C["yellow"], C["violet"], C["red"])):
        d = np.load(os.path.join(RES, f"DIAG_task4_{case}_{k.replace('|', '_')}.npz"))
        tr = st[k.rsplit("|", 2)[0] + "|truth"]["nll_family"]
        ax.plot(d["trace"][:, 0], d["trace"][:, 1] - tr, color=col, label=f"case {st[k]['case']}, {st[k]['n_weights']} weights")
    ax.axhline(0, color=C["ink"], lw=0.8)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xlabel("likelihood + gradient evaluations")
    ax.set_ylabel(r"$-\ln L - (-\ln L)_{\rm true\ potential}$")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ---- Task 5 -----------------------------------------------------------------------------------------------------
METRICS = (("chi2", r"$\chi^2_\Phi$ per node  (own $\sigma_\Phi$)", C["blue"]),
           ("rel_rms", r"relative RMS of $\Phi$", C["orange"]),
           ("kz_rms", r"relative RMS of $K_z$ (= of $\Sigma(<z)$)", C["aqua"]))


def task5_points(case, sweep):
    """{x: [per-seed summaries]} of one sweep ("N" | "scale" | "zmax")."""
    st = jload(f"DIAG_task5_{case}.json")
    out = {}
    for k, r in st.items():
        s, x, _ = k.split("|")
        if s == sweep:
            out.setdefault(1200.0 if x == "none" else float(x), []).append(r)
    return dict(sorted(out.items()))


def task5_figure(case, sweep, xlabel, which="ref", logx=True):
    """The three metrics against one data-quality axis: per-seed points, their mean and the seed scatter."""
    plt = _plt()
    pts = task5_points(case, sweep)
    if not pts:
        return None
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    xs = np.array(list(pts))
    for ax, (key, label, col) in zip(axes, METRICS):
        Y = [[(r[which][key] / r[which]["n_nodes"] if key == "chi2" else r[which][key]) for r in pts[x]] for x in xs]
        for x, y in zip(xs, Y):
            ax.plot([x] * len(y), y, "o", color=col, ms=4, alpha=0.45, mec="none")
        mu = np.array([np.mean(y) for y in Y])
        sd = np.array([np.std(y, ddof=1) if len(y) > 1 else 0.0 for y in Y])
        ax.errorbar(xs, mu, sd, color=col, marker="o", ms=7, mec=C["surface"], mew=1.5, capsize=3)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel(xlabel)
        ax.set_yscale("log")
        if logx:
            ax.set_xscale("log")
            ax.set_xticks(xs); ax.set_xticklabels([f"{x:g}" for x in xs]); ax.minorticks_off()
    ax = axes[3]
    for key, label, col in (("sig_A", r"$\sigma(\rho_{\rm dm}) / \rho_{\rm dm}$", C["violet"]), ("sig_h", r"$\sigma(h) / h$", C["yellow"])):
        Y = [[r[key] / (r["A"] if key == "sig_A" else r["h"]) for r in pts[x]] for x in xs]
        ax.errorbar(xs, [np.mean(y) for y in Y], [np.std(y, ddof=1) for y in Y], color=col, marker="o", ms=7,
                    mec=C["surface"], mew=1.5, capsize=3, label=label)
    ax.set_title("reported parameter errors (Hessian)", fontsize=10)
    ax.set_xlabel(xlabel); ax.set_yscale("log"); ax.legend(fontsize=8)
    if logx:
        ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels([f"{x:g}" for x in xs]); ax.minorticks_off()
    fig.suptitle(f"{CASE_NAME[case]}: static true-family fits, {len(next(iter(pts.values())))} data sets per point "
                 f"(small dots; large = mean ± scatter); metrics on |z| ≤ {'600 pc' if which == 'ref' else 'the own range'}", fontsize=11)
    fig.tight_layout()
    return fig


def task5_table(case, sweep):
    import pandas as pd
    rows = []
    for x, rs in task5_points(case, sweep).items():
        f = lambda k: np.mean([r["ref"][k] for r in rs])
        rows.append({sweep: x, "data sets": len(rs), "stars": int(np.mean([r["N"] for r in rs])),
                     "rho_dm / truth": np.mean([r["A"] for r in rs]), "scatter of rho_dm": np.std([r["A"] for r in rs], ddof=1),
                     "mean reported sigma(rho_dm)": np.mean([r["sig_A"] for r in rs]),
                     "h [pc]": np.mean([r["h"] for r in rs]), "mean reported sigma(h)": np.mean([r["sig_h"] for r in rs]),
                     "rms joint n-sigma": float(np.sqrt(np.mean([r["nsig"] ** 2 for r in rs]))),
                     "chi2 per node": np.mean([r["ref"]["chi2"] / r["ref"]["n_nodes"] for r in rs]),
                     "Phi rel. RMS": f("rel_rms"), "K_z rel. RMS": f("kz_rms")})
    return pd.DataFrame(rows).set_index(sweep) if rows else pd.DataFrame()
