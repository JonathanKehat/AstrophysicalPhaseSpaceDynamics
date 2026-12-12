"""Figures and tables of the free-Delta-t fits (experiments/free_dt.py), from the SAVED results only (results/FDT_*).

    run = load()                 the largest run of this mock (SNN_CASE): its truth record, fits and starts
    plot_data(run, "Fig. 1")     the observed stars and the Delta t scan that picks the starts
    plot_trace / plot_map / plot_corner / plot_potential(run, key, "Fig. ...")      per fit
    summary(run), starts_table(run)

Every figure is also saved to free_dt_with_errors/figures/<case>_N<N>_s<seed>_<name>.png.  ln L = minus the -ln L of
the records; Delta ln L = ln L_fit - ln L_truth, the truth = the true f0 in the true potential at the true Delta t
on the same stars (nothing fitted).
"""
import math
import os

import numpy as np

from experiments import diag_plots as DP
from experiments import free_dt as FD
from experiments import satellite_nn as S

C = DP.C
FIG_DIR = os.path.join(DP.ROOT, "free_dt_with_errors", "figures")
TRUE = (S.RHO_DM * S.A_TRUE, S.H_TRUE, FD.T_TRUE)
LABEL = (r"$\rho_{\rm dm}$ [M$_\odot$/pc$^3$]", r"$h_{\rm dm}$ [pc]", r"$\Delta t$ [Myr]")
LEV2 = (1.15, 3.09, 5.91)                            # Delta ln L of 1, 2, 3 sigma for 2 parameters


def load(N=None, seed=None, prefix="FDT"):
    """The fits of one data set of this mock: N = the largest in the results unless given, seed = the first one
    with fits.  dict(tag, N, seed, truth, fits {key: record + grid}, starts {label: record})."""
    st = DP.jload(f"{prefix}_{S.CASE}.json")
    tags = [k[:-6] for k in st if k.endswith("|truth")]
    tags = [t for t in tags if (N is None or t.startswith(f"N{N}|")) and (seed is None or t.endswith(f"|s{seed}"))
            and any(k.startswith(t + "|") and st[k].get("stage") == "done" for k in st if not k.endswith("|truth"))]
    if not tags:
        return None
    tag = max(tags, key=lambda t: int(t[1:].split("|")[0]))
    run = dict(tag=tag, N=int(tag[1:].split("|")[0]), seed=int(tag.split("|s")[1]), truth=st[f"{tag}|truth"], fits={}, starts={},
               seeds=sorted(int(t.split("|s")[1]) for t in tags if t.split("|")[0] == tag.split("|")[0]))
    for key in FD.KEYS:
        r = st.get(f"{tag}|{key}")
        if r is None or r.get("stage") != "done":
            continue
        base = os.path.join(DP.ROOT, f"results/{prefix}_{S.CASE}_{tag.replace('|', '_')}_{key.replace('+', '_')}")
        run["fits"][key] = dict(r, grid=dict(np.load(base + "_grid.npz")), trace=np.asarray(r["trace"], float), state=base + ".pt")
        for lab in r.get("starts", []):
            run["starts"][lab] = dict(st[f"{tag}|{lab}"], trace=np.asarray(st[f"{tag}|{lab}"]["trace"], float))
    return run


def middle_seed(N=None, key="true"):
    """The data set the figures show: the one whose `key` fit has the median rho_dm (as in the other notebooks)."""
    first = load(N)
    if first is None:
        return None
    v = sorted((r["fits"][key]["A"], s) for s in first["seeds"] for r in [load(first["N"], s)] if key in r["fits"])
    return v[len(v) // 2][1] if v else first["seed"]


def values(r):
    """(fit, sigma) of (rho_dm, h_dm, Delta t) in physical units."""
    sA, sh, sT = FD.sigmas(r)
    return np.array([S.RHO_DM * r["A"], r["h"], r["T"]]), np.array([S.RHO_DM * sA, sh, sT])


def cov_phys(r):
    """The covariance of (rho_dm, h_dm, Delta t) (None without a positive-definite Hessian)."""
    c = r.get("cov")
    if c is None or any(x is None for row in c for x in row):
        return None
    v = values(r)[0]
    return np.asarray(c, float) * np.outer(v, v)


def dlnl(run, r):
    return run["truth"]["nll"] - r["nll"]


def lnl_text(run, r):
    return (rf"$\ln L_{{\rm fit}}={-r['nll']:.1f}$,   $\ln L_{{\rm truth}}={-run['truth']['nll']:.1f}$,   "
            rf"$\Delta\ln L=\ln L_{{\rm fit}}-\ln L_{{\rm truth}}={dlnl(run, r):+.1f}$")


def _head(run, key, fig_name, what):
    r = run["fits"][key]
    v, s = values(r)
    par = ",   ".join(f"{n} = {a:{f}} ± {b:{f}}" if math.isfinite(b) else f"{n} = {a:{f}} (no σ)"
                      for n, a, b, f in zip((r"$\rho_{\rm dm}$", r"$h_{\rm dm}$", r"$\Delta t$"), v, s, (".5f", ".1f", ".2f")))
    return "\n".join([f"{fig_name}:  {FD.name(key)} — {what}",
                      f"{DP.CASE_NAME[S.CASE]} mock, data set {run['seed']}, {run['N']} stars:   {par}   (truth 0.01000, 250, 800)",
                      lnl_text(run, r) + ("" if r["converged"] else "   (stopped at the evaluation cap: not converged)")])


def _save(fig, run, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{S.CASE}_N{run['N']}_s{run['seed']}_{name}.png"), dpi=130, facecolor=fig.get_facecolor())


def _starts(run, key):
    """[(label, record, is the kept one)] of the starts of a fit (a warm-started fit: itself only)."""
    r = run["fits"][key]
    labs = r.get("starts") or []
    return [(lab, run["starts"][lab], lab == r.get("best_start")) for lab in labs] or [(key, r, True)]


# ---- the data and the scan --------------------------------------------------------------------------------------
def plot_data(run, fig_name):
    """Left: the observed stars.  Right: the Delta t scan at the start potential (errors ignored, Gaussian f0
    profiled) with the teeth the fits start from."""
    plt = DP._plt()
    z, w, _ = S.make_data(run["N"], seed=run["seed"])
    tr = run["truth"]
    T, sc = np.asarray(tr["scan_T"]), np.asarray(tr["scan_nll"])
    with plt.rc_context():
        DP._plt()
        fig, ax = plt.subplots(1, 2, figsize=(15, 5.2), layout="constrained", width_ratios=(1, 1.5))
        ax[0].hist2d(z, w, bins=(90, 90), range=((-1200, 1200), (-70, 70)), cmap="Blues", norm=plt.matplotlib.colors.LogNorm(vmin=1))
        ax[0].grid(False)
        ax[0].set_xlabel("$z$ [pc]"); ax[0].set_ylabel("$w$ [km/s]")
        ax[0].set_title(f"the observed stars at 800 Myr (data set {run['seed']}, {run['N']} stars)", fontsize=10)
        ax[1].plot(T, sc - sc.min(), color=C["blue"])
        ax[1].axvline(FD.T_TRUE, color=C["ink"], lw=1, ls="--")
        ax[1].text(FD.T_TRUE, ax[1].get_ylim()[1], " true Δt", va="top", fontsize=9)
        for t0 in tr["teeth"]:
            y = float(sc[np.argmin(np.abs(T - t0))] - sc.min())
            ax[1].plot(t0, y, "v", color=C["orange"], ms=9)
            ax[1].annotate(f"{t0:.0f}", (t0, y), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=9, color=C["orange"])
        ax[1].set_xlabel(LABEL[2]); ax[1].set_ylabel(r"$-\ln L$ above its lowest point [nats]")
        ax[1].set_title(rf"the $\Delta t$ scan at the start potential ($\rho_{{\rm dm}}$ = {S.RHO_DM * FD.START[0]:.3f}, $h_{{\rm dm}}$ = {FD.START[1]:.0f} pc; "
                        "errors ignored, Gaussian $f_0$):  ▼ = the starts of the fits", fontsize=10)
        fig.suptitle(fig_name, fontsize=13)
        _save(fig, run, "data_scan")
        plt.show()
    return fig


# ---- the minimisation ---------------------------------------------------------------------------------------------
def plot_trace(run, key, fig_name):
    """(rho_dm, h_dm, Delta t, ln L - ln L_truth) along the minimisation, every start (the kept one bold)."""
    plt = DP._plt()
    cols = (C["blue"], C["orange"], C["aqua"], C["violet"])
    with plt.rc_context():
        DP._plt()
        fig, ax = plt.subplots(1, 4, figsize=(19, 4.6), layout="constrained")
        for j, (lab, r, best) in enumerate(_starts(run, key)):
            t = r["trace"]
            ys = (S.RHO_DM * t[:, 1], t[:, 2], t[:, 3], run["truth"]["nll"] - t[:, 4])
            for a, y in zip(ax, ys):
                a.plot(t[:, 0], y, color=cols[j % 4], lw=2.4 if best else 1.3, alpha=1 if best else 0.75,
                       label=(f"start Δt = {lab.split('@')[1]} Myr" if "@" in lab else f"from the {FD.WARM.get(key, 'start')} fit") + (" (kept)" if best and "@" in lab else ""))
                a.plot(t[-1, 0], y[-1], "s", color=cols[j % 4], ms=7 if best else 5)
        for a, true, lab in zip(ax, TRUE, LABEL):
            a.axhline(true, color=C["ink"], lw=1, ls="--")
            a.set_ylabel(lab)
        ax[3].axhline(0, color=C["ink"], lw=1, ls="--")
        ax[3].set_ylabel(r"$\ln L-\ln L_{\rm truth}$ [nats]")
        ax[3].set_yscale("symlog", linthresh=10)
        for a in ax:
            a.set_xlabel("likelihood evaluations")
        ax[0].legend(fontsize=8.5)
        fig.suptitle(_head(run, key, fig_name, "the minimisation (dashed: the truth; ■ = where each start ended)"), fontsize=11, x=0.01, ha="left")
        _save(fig, run, f"{key.replace('+', '_')}_trace")
        plt.show()
    return fig


def _path(a, t, color, best, clip):
    import matplotlib.patheffects as pe
    x, y = S.RHO_DM * t[:, 1], t[:, 3]
    halo = [pe.Stroke(linewidth=3.6 if best else 2.6, foreground="white"), pe.Normal()]
    a.plot(x, y, "-", color=color, lw=1.8 if best else 1.1, path_effects=halo, zorder=4, clip_on=clip)
    a.plot(x[0], y[0], "o", color=color, mec="white", ms=8, zorder=5, clip_on=clip)
    a.plot(x[-1], y[-1], "s", color=color, mec="white", ms=9 if best else 7, zorder=6, clip_on=clip)


def plot_map(run, key, fig_name):
    """ln L over (rho_dm, Delta t) (h_dm and the NN at the fit, the f0 parameters re-optimised at every point), as
    the distance below the highest ln L of the map.  Left: the whole optimisation path of every start (o start,
    ■ end).  Right: the neighbourhood of the fit with the 1, 2, 3 sigma levels of a 2-parameter likelihood ratio.
    ★ = the truth."""
    plt = DP._plt()
    r = run["fits"][key]
    g = r["grid"]
    cols = (C["blue"], C["orange"], C["violet"], C["aqua"])
    with plt.rc_context():
        DP._plt()
        fig, ax = plt.subplots(1, 2, figsize=(16, 6.4), layout="constrained")
        for a, w in zip(ax, ("wide", "zoom")):
            A, T, G = S.RHO_DM * g[w + "_A"], g[w + "_T"], g[w + "_lnL"]
            d = np.clip(G.max() - G, 0.05, None)
            im = a.pcolormesh(A, T, d, cmap="viridis_r", shading="gouraud" if w == "zoom" else "nearest",
                              norm=plt.matplotlib.colors.LogNorm(vmin=0.3, vmax=max(float(d.max()), 3.0)))
            a.grid(False)
            if w == "zoom" and min(G.shape) >= 5:
                cs = a.contour(A, T, G.max() - G, levels=LEV2, colors="white", linewidths=1.1)
                a.clabel(cs, fmt=dict(zip(LEV2, ("1σ", "2σ", "3σ"))), fontsize=8)
            for j, (lab, s, best) in enumerate(_starts(run, key)):
                _path(a, s["trace"], cols[j % 4] if w == "wide" else C["red"], best, True)
                if w == "zoom" and not best:
                    a.lines[-1].set_visible(False); a.lines[-2].set_visible(False); a.lines[-3].set_visible(False)
            a.plot(TRUE[0], TRUE[2], "*", color=C["yellow"], mec=C["ink"], ms=20, zorder=7, clip_on=False if w == "wide" else True)
            a.set_xlim(A[0], A[-1]); a.set_ylim(T[0], T[-1])
            a.set_xlabel(LABEL[0]); a.set_ylabel(LABEL[2])
            fig.colorbar(im, ax=a, label=r"$\ln L_{\max}-\ln L$ on this map [nats]", fraction=0.045, pad=0.02)
            a.set_title({"wide": "every start: o = start, ■ = end (colours as in the minimisation figure)",
                         "zoom": rf"around the fit ■ ($h_{{\rm dm}}$ = {float(g['h']):.1f} pc held)"}[w]
                        + ";   ★ = the truth", fontsize=10)
        fig.suptitle(_head(run, key, fig_name, r"$\ln L$ over ($\rho_{\rm dm}$, $\Delta t$), $f_0$ re-optimised at every point"),
                     fontsize=11, x=0.01, ha="left")
        _save(fig, run, f"{key.replace('+', '_')}_map")
        plt.show()
    return fig


def plot_corner(run, key, fig_name):
    """The Gaussian approximation of the likelihood at the minimum (the Hessian, every other parameter
    marginalised): 1-D errors on the diagonal, the 1 and 2 sigma ellipses below; the truth in black."""
    plt = DP._plt()
    r = run["fits"][key]
    v, s = values(r)
    cov = cov_phys(r)
    with plt.rc_context():
        DP._plt()
        fig, ax = plt.subplots(3, 3, figsize=(12.5, 11), layout="constrained")
        if cov is None or not np.all(np.isfinite(cov)):
            for a in ax.ravel():
                a.axis("off")
            h = r.get("hess", {})
            ax[1, 1].text(0.5, 0.5, "no error estimate: the Hessian at the end point is not positive definite\n"
                          f"(lowest eigenvalue {h.get('eig_min', float('nan')):.2g}, {h.get('n_negative', '?')} negative directions among the "
                          f"other parameters)", ha="center", va="center", fontsize=11, transform=ax[1, 1].transAxes)
        else:
            half = [max(3.5 * s[i], 1.25 * abs(TRUE[i] - v[i])) for i in range(3)]
            t = np.linspace(0, 2 * np.pi, 200)
            for i in range(3):
                for j in range(3):
                    a = ax[i, j]
                    if j > i:
                        a.axis("off")
                        continue
                    a.set_xlim(v[j] - half[j], v[j] + half[j])
                    if i == j:
                        x = np.linspace(v[j] - half[j], v[j] + half[j], 400)
                        a.plot(x, np.exp(-0.5 * ((x - v[j]) / s[j]) ** 2), color=C["blue"])
                        a.axvspan(v[j] - s[j], v[j] + s[j], color=C["blue"], alpha=0.12, lw=0)
                        a.axvline(TRUE[j], color=C["ink"], lw=1.4, ls="--")
                        a.set_yticks([]); a.set_ylim(0, 1.08)
                        fm = (".5f", ".1f", ".2f")[j]
                        a.set_title(f"{v[j]:{fm}} ± {s[j]:{fm}}    pull {(v[j] - TRUE[j]) / s[j]:+.1f}σ", fontsize=10)
                    else:
                        c2 = cov[np.ix_([j, i], [j, i])]
                        lam, V = np.linalg.eigh(c2)
                        for k, alpha in ((math.sqrt(6.18), 0.10), (math.sqrt(2.30), 0.22)):     # 2 sigma, 1 sigma (2 dof)
                            e = V @ (k * np.sqrt(lam)[:, None] * np.vstack([np.cos(t), np.sin(t)]))
                            a.fill(v[j] + e[0], v[i] + e[1], color=C["blue"], alpha=alpha, lw=0)
                            a.plot(v[j] + e[0], v[i] + e[1], color=C["blue"], lw=1.2)
                        a.plot(v[j], v[i], "s", color=C["red"], ms=7)
                        a.plot(TRUE[j], TRUE[i], "*", color=C["yellow"], mec=C["ink"], ms=17)
                        a.set_ylim(v[i] - half[i], v[i] + half[i])
                        a.text(0.04, 0.94, f"corr {c2[0, 1] / math.sqrt(c2[0, 0] * c2[1, 1]):+.2f}", transform=a.transAxes, va="top", fontsize=9)
                    if i == 2:
                        a.set_xlabel(LABEL[j])
                    if j == 0 and i > 0:
                        a.set_ylabel(LABEL[i])
        fig.suptitle(_head(run, key, fig_name, "errors and covariance from the Hessian (ellipses: 1σ, 2σ; ■ fit, ★ / dashed: truth)"),
                     fontsize=10, x=0.01, ha="left")
        _save(fig, run, f"{key.replace('+', '_')}_corner")
        plt.show()
    return fig


def phi_fit(r, z):
    """(Phi_0(z) of the fit, its 1-sigma error from the covariance of (rho_dm, h_dm), Phi_0 + Phi_NN at the snapshot,
    Phi_0 + the time average of Phi_NN): the total potential [(km/s)^2] (baryons + dark matter); the last two are
    None without a network, the error NaN without a covariance."""
    import torch
    p0 = S.phi_static(z, r["A"], r["h"])
    e = 1e-4
    J = np.stack([(S.phi_static(z, r["A"] * math.exp(e), r["h"]) - S.phi_static(z, r["A"] * math.exp(-e), r["h"])) / (2 * e),
                  (S.phi_static(z, r["A"], r["h"] * math.exp(e)) - S.phi_static(z, r["A"], r["h"] * math.exp(-e))) / (2 * e)])
    c = r.get("cov")
    ok = c is not None and all(x is not None for row in c for x in row)
    sig = np.sqrt(np.einsum("iz,ij,jz->z", J, np.asarray(c, float)[:2, :2], J)) if ok else np.full(len(z), np.nan)
    if r["pot"] != "nn":
        return p0, sig, None, None
    m = FD.make(r["key"], torch.load(r["state"]))
    with torch.no_grad():
        ph = m.nn.phi(FD._TS[::8], m.A(), m.h()).numpy()             # (times from the snapshot back to t = 0, ZGRID)
    return p0, sig, p0 + np.interp(z, S.ZGRID, ph[0]), p0 + np.interp(z, S.ZGRID, ph.mean(0))


def plot_potential(run, key, fig_name):
    """The fitted against the true TOTAL potential Phi(z) (baryons + dark matter).  Left: Phi(z); right: the relative
    error (Phi_fit - Phi_true) / Phi_true.  Band: 1 sigma from the Hessian covariance of (rho_dm, h_dm).  A fit with
    the network: also Phi_0 + Phi_NN at the snapshot and with Phi_NN averaged over the time of flight.  The shaded
    |z| range holds 95 % of the stars."""
    plt = DP._plt()
    r = run["fits"][key]
    z = np.linspace(-S.Z_EDGE, S.Z_EDGE, 482)             # both sides: the network part need not be symmetric (no node at z = 0)
    true = S.phi_static(z)
    p0, sig, p_obs, p_mean = phi_fit(r, z)
    zs, _, _ = S.make_data(run["N"], seed=run["seed"])
    z95 = float(np.quantile(np.abs(zs), 0.95))
    k = (np.abs(z) > 20) & (np.abs(z) <= z95)
    rms = lambda p: 100 * math.sqrt(np.mean(((p - true) / true)[k] ** 2))
    curves = [(p0, C["red"], "-", rf"fit: static $\Phi_0(z;\rho_{{\rm dm}},h_{{\rm dm}})$,  rel. RMS error {rms(p0):.2f} %")]
    if p_obs is not None:
        curves += [(p_obs, C["violet"], "--", rf"fit: $\Phi_0+\delta\Phi(z,t)$ at the snapshot,  {rms(p_obs):.2f} %"),
                   (p_mean, C["aqua"], ":", rf"fit: $\Phi_0$ + time average of $\delta\Phi$,  {rms(p_mean):.2f} %")]
    with plt.rc_context():
        DP._plt()
        fig, ax = plt.subplots(1, 2, figsize=(16, 5.4), layout="constrained")
        ax[0].plot(z, true, color=C["ink"], lw=3, label="truth: baryons + dark matter (0.01000, 250 pc)")
        ax[0].plot(z, S.phi_baryons(z), color=C["muted"], lw=1, ls="-.", label="the baryons alone (fixed in every fit)")
        for p, c, ls, lab in curves:
            ax[0].plot(z, p, color=c, ls=ls, lw=2, label=lab)
            ax[1].plot(z, 100 * (p - true) / true, color=c, ls=ls, lw=2)
        if np.all(np.isfinite(sig)):
            ax[0].fill_between(z, p0 - sig, p0 + sig, color=C["red"], alpha=0.18, lw=0)
            ax[1].fill_between(z, 100 * (p0 - sig - true) / true, 100 * (p0 + sig - true) / true, color=C["red"],
                               alpha=0.18, lw=0, label="1σ of the fit (Hessian)")
            ax[1].legend(fontsize=9)
        ax[1].axhline(0, color=C["ink"], lw=1)
        for a in ax:
            a.axvspan(-z95, z95, color=C["blue"], alpha=0.05, lw=0)
            a.set_xlabel("$z$ [pc]"); a.set_xlim(-S.Z_EDGE, S.Z_EDGE)
        ax[0].set_ylabel(r"$\Phi(z)$ [(km/s)$^2$]"); ax[0].legend(fontsize=9)
        ax[1].set_ylabel(r"$(\Phi_{\rm fit}-\Phi_{\rm true})/\Phi_{\rm true}$ [%]")
        ax[1].set_title(f"relative error (shaded: $|z|$ < {z95:.0f} pc holds 95 % of the stars; the RMS values are over it)", fontsize=10)
        fig.suptitle(_head(run, key, fig_name, "the fitted against the true total potential"), fontsize=11, x=0.01, ha="left")
        _save(fig, run, f"{key.replace('+', '_')}_potential")
        plt.show()
    return fig


# ---- tables -------------------------------------------------------------------------------------------------------
def _row(run, r):
    v, s = values(r)
    pm = lambda i, f: f"{v[i]:{f}} ± {s[i]:{f}}" if math.isfinite(s[i]) else f"{v[i]:{f}}"
    pull = lambda i: f"{(v[i] - TRUE[i]) / s[i]:+.1f}σ" if math.isfinite(s[i]) else "no σ"
    return {"ρ_dm [M☉/pc³]": pm(0, ".5f"), "pull ρ": pull(0), "h_dm [pc]": pm(1, ".1f"), "pull h": pull(1),
            "Δt [Myr]": pm(2, ".2f"), "pull Δt": pull(2), "lnL_fit": round(-r["nll"], 2), "lnL_truth": round(-run["truth"]["nll"], 2),
            "ΔlnL": round(dlnl(run, r), 2), "evaluations": r["n_eval"], "converged": r["converged"]}


def summary(run):
    """One row per fit: the three parameters with their Hessian errors and pulls, ln L of the fit and of the
    truth, Delta ln L = ln L_fit - ln L_truth."""
    import pandas as pd
    rows = []
    for key, r in run["fits"].items():
        row = {"fit": FD.name(key), "f0 parameters": r["n_f0"], "NN weights": r["n_nn"] or "",
               "start": (r.get("best_start") or "").split("@")[-1] + " Myr" if r.get("best_start") else f"the {FD.WARM[key]} fit"}
        row.update(_row(run, r))
        row["max |Φ_NN|/Φ_0"] = f"{100 * r['nn_share']:.1f} %" if r.get("nn_share") is not None else ""
        rows.append(row)
    df = pd.DataFrame(rows).set_index("fit")
    os.makedirs(FIG_DIR, exist_ok=True)
    df.to_csv(os.path.join(FIG_DIR, f"{S.CASE}_N{run['N']}_s{run['seed']}_summary.csv"))
    return df


def starts_table(run):
    """Every start of every multi-start fit: where it began and where it ended."""
    import pandas as pd
    rows = []
    for key, r in run["fits"].items():
        for lab, s, best in _starts(run, key):
            if "@" not in lab:
                continue
            rows.append({"fit": FD.name(key), "start Δt [Myr]": lab.split("@")[1], "kept": "yes" if best else "",
                         "ρ_dm [M☉/pc³]": round(S.RHO_DM * s["A"], 5), "h_dm [pc]": round(s["h"], 1), "Δt [Myr]": round(s["T"], 2),
                         "ΔlnL": round(dlnl(run, s), 2), "evaluations": s["n_eval"], "converged": s["converged"]})
    return pd.DataFrame(rows).set_index(["fit", "start Δt [Myr]"]) if rows else None
