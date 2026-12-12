"""Fit figures of the fits WITHOUT the 10 % cap on the time-dependent potential (experiments/extreme_tdp.py, the
cluster runs of 2026-12-08: results/DIAG_task4_<case>*), in the layout of satellite_steps_plots.plot_fit: the phase
space at t = 0 and at t_obs, the potential in (t, z), df/dt.  Nothing is fitted here: the saved states are loaded and
the maps drawn once (cache results/DIAG_task4_<case>_maps.pkl).

    runs, sets = load_runs()          {seed: {key: record}}, {seed: (grid, true maps, stars at t = 0, observed stars)}
    plot_fit(key, runs, sets, mt, "Fig. 3.1", main)
"""
import os

import numpy as np
import torch

from experiments import extreme_tdp as X
from experiments import diag_plots as DP
from experiments import f0_compare as F
from experiments import potential_metrics as PM
from experiments import satellite_nn as S
from experiments import satellite_steps as ST
from experiments import satellite_steps_plots as STP
from experiments.extreme_tdp import D

SEEDS = (122, 3, 7)
KEYS = ("S|H0", "A|H2", "A|H8", "A|H24", "B|H2", "B|H8", "B|H24")
PREFIX, CAP = "DIAG_task4", 1500                    # the results' file prefix and the evaluation cap of those runs
PHI_PANEL = False                                   # plot_fit: also the true against the fitted Phi(z) (_phi_panel)
CASE_NAME = {"S": "static potential only (the yardstick, from the same start)",
             "A": "the network is the WHOLE potential (no static part, no baryons)",
             "B": "50 % of the static potential + the network"}


class FreePot(S._H.Pot):
    """The potential of one ExtremeFit, frac Phi_0(z; A, h) + FreeNN(z, t), as a hop_hdm.Pot (back, dphi at t_obs)."""

    def __init__(self, m):
        self.m, self.A, self.h, self.frac = m, m.A().detach(), m.h().detach(), m.frac
        self.t_obs, self.dm, self.rho, self.nn = S.T_OBS, "td", float(S._rho(float(self.A))), m.nn

    def back(self, z, w, t_obs=None):
        return X.backint_frac(z, w, self.A, self.h, self.nn, self.frac, self.t_obs if t_obs is None else float(t_obs))

    def dphi(self, z):
        f = self.frac * D.dphi_dz(z, self.h, S._rho(self.A), torch) if self.frac > 0 else torch.zeros_like(z)
        if self.nn is not None:
            with torch.no_grad():
                Ft = self.nn.force_table(torch.tensor([self.t_obs]))
            f = f + S._interp(Ft[0], z)
        return f


def use_free():
    """Show the free-network runs from a harmonic start instead (experiments/free_nn_potential.py, cluster runs of
    2026-12-10: results/DIAG_free_<case>*; network only, 32 / 96 / 152 / 1000 weights, cap 4000 evaluations)."""
    global KEYS, PREFIX, CAP, PHI_PANEL
    KEYS, PREFIX, CAP, PHI_PANEL = ("S|H0", "A|H8", "A|H24", "A|H38", "A|H250"), "DIAG_free", 4000, True


def name(r):
    return CASE_NAME[r["case"]] + (f", {r['n_weights']} weights" if r["n_weights"] else "")


def short(r):
    return "static" if r["case"] == "S" else f"{r['case']}, {r['n_weights']} weights"


def load_runs(seeds=SEEDS, N=20000):
    """(runs, sets) of the module docstring.  A record = the saved summary + model (ExtremeFit, frozen), P (FreePot),
    logf0, maps (f0, f, dfdt on the data set's grid), marg (1-D marginals), npz (the saved potentials and trace),
    truth_nll (-ln L at the true potential with the f0 family re-optimised)."""
    st = DP.jload(f"{PREFIX}_{S.CASE}.json")
    path = f"results/{PREFIX}_{S.CASE}_maps.pkl"
    store = ST._load(path) or {}
    runs, sets = {}, {}
    for s in seeds:
        out = F.prepare(s, N)
        grid, truth = ST.test_grid(out)
        sets[s] = (grid, truth, STP.initial_stars(N, s), (out["z_obs"], out["w_obs"]))
        runs[s] = {}
        for k in KEYS:
            key = f"N{N}|s{s}|{k}"
            if key not in st or st[key].get("partial"):
                continue
            r = dict(st[key], key=key, seed=s, truth_nll=st[f"N{N}|s{s}|truth"]["nll_family"],
                     truth_exact=st[f"N{N}|s{s}|truth"]["nll_exact"])
            base = f"results/{PREFIX}_{S.CASE}_{key.replace('|', '_')}"
            m = X.ExtremeFit(S.TRUE_F0, {"A": 0.0, "B": 0.5, "S": 1.0}[r["case"]], 0 if r["case"] == "S" else r["H"])
            m.load_state_dict(torch.load(base + ".pt"))
            m.requires_grad_(False)
            r.update(model=m, P=FreePot(m), logf0=m.logf0(), npz=dict(np.load(base + ".npz")))
            tag = (key, round(r["nll"], 4), grid.key)
            if tag not in store:
                store[tag] = dict(maps=grid.maps(r["logf0"], r["P"]), marg=STP.marginals(r["logf0"], r["P"]))
                ST._save(store, path)
            r.update(store[tag])
            runs[s][k] = r
    return runs, sets


def middle_set(runs):
    """The data set every figure shows: the one whose static yardstick fit has the median rho_dm."""
    v = sorted((rs["S|H0"]["A"], s) for s, rs in runs.items())
    return v[(len(v) - 1) // 2][1]


def phi_maps(r, n_t=161):
    """t, z, the fitted total Phi(z, t) and the true Phi(z) [(km/s)^2] on satellite_nn.ZGRID."""
    t = np.linspace(0.0, S.T_OBS, n_t)
    return t, S.ZGRID, r["model"].phi_total(t)[0], S.phi_static(S.ZGRID)


def _header(r, fig_name, ds):
    fo, fm = r["fit_obs"], r["fit_mean"]
    pot = {"S": r"potential: static $\Phi_0(z)=\Phi_{\rm baryons}(z)+4\pi G\rho_{\rm dm}h_{\rm dm}^2\ln\cosh(z/h_{\rm dm})$,   no time-dependent part",
           "A": r"potential: $\Phi(z,t)=\Phi_{\rm NN}(z,t)$ only,   $\Phi_{\rm NN}=P_0\,[s(z,t)-s(0,t)]$,  $s=\sum_j v_j\tanh(a_jz+b_jt+c_j)$:   NO cap, NO static part, no baryons",
           "B": r"potential: $\Phi(z,t)=0.5\,\Phi_0(z;\rho_{\rm dm},h_{\rm dm})+\Phi_{\rm NN}(z,t)$,   $\Phi_{\rm NN}=P_0\,[s(z,t)-s(0,t)]$:   NO cap"}[r["case"]]
    if r["case"] == "S":
        C = np.asarray(r["cov"])
        par = (f"$\\rho_{{\\rm dm}}={S.RHO_DM * r['A']:.5f}\\pm{S.RHO_DM * r['A'] * np.sqrt(C[0, 0]):.5f}$ M$_\\odot$/pc$^3$,   "
               f"$h_{{\\rm dm}}={r['h']:.1f}\\pm{r['h'] * np.sqrt(C[1, 1]):.1f}$ pc,   truth {r['nsig']:.1f}σ away   (truth 0.01000, 250 pc)")
    elif r["case"] == "B":
        par = (f"parameters: {r['n_weights']} network weights + the static half's $\\rho_{{\\rm dm}}={S.RHO_DM * r['A']:.5f}$ M$_\\odot$/pc$^3$, "
               f"$h_{{\\rm dm}}={r['h']:.1f}$ pc (start 0.00600, 350 pc; no σ: a free network has no usable covariance)")
    else:
        par = f"parameters: {r['n_weights']} network weights (no $\\rho_{{\\rm dm}}$, $h_{{\\rm dm}}$ in this model; no σ: a free network has no usable covariance)"
    rms = (f"relative RMS error of $\\Phi$ on $|z|\\leq{r['z_max']:.0f}$ pc: {100 * fo['rel_rms']:.2f} % at 800 Myr"
           + ("" if r["case"] == "S" else f", {100 * fm['rel_rms']:.0f} % for its time average (start: {100 * r['init']['rel_rms']:.0f} %)"))
    lik = (f"$-\\ln L$ − ($-\\ln L$ at the true potential) = {r['nll'] - r['truth_nll']:+.1f} nats"
           + ("" if r["case"] == "S" else f" (start {r['nll_init'] - r['truth_nll']:+.0f})")
           + f";   {r['n_eval']} evaluations" + ("" if r["converged"] else ", stopped at the cap: not converged"))
    f0 = STP.fit_formula(dict(f0=S.TRUE_F0))
    tru = (rf"$\ln L_{{\rm fit}}={-r['nll']:.1f}$,   $\ln L_{{\rm truth}}={-r['truth_exact']:.1f}$ (true $f_0$, true potential, nothing fitted),   "
           rf"$\Delta\ln L=\ln L_{{\rm fit}}-\ln L_{{\rm truth}}={r['truth_exact'] - r['nll']:+.1f}$ nats")
    return [f"{fig_name}:  " + f0[0], *f0[1:], pot, f"shown: {ds}", par, rms, lik, tru]


def chi2_both(r, yard, z_obs):
    """potential_metrics.chi2_red_both of fit `r` at t_obs: the reduced chi2 of its potential per grid height and per
    star, sigma_Phi of the static fit `yard` on the same data set (a free network has no usable covariance)."""
    idx = PM.z_nodes(r["z_max"])
    d = r["npz"]
    sig = PM.sigma_phi(yard["A"], yard["h"], np.asarray(yard["cov"]), idx)
    p2 = ((np.interp(S.ZGRID[idx], d["z"], d["phi_fit"][-1]) - S.phi_static(S.ZGRID[idx])) / sig) ** 2
    return PM.chi2_red_both(S.ZGRID[idx], p2, z_obs, chi2_pars(r))


def chi2_pars(r):
    return r["n_weights"] + (2 if r["case"] != "A" else 0)


def chi2_text(r, yard, z_obs):
    """The potential panel's only title (USER 2026-12-10): chi2_both in two lines."""
    return PM.chi2_title(chi2_both(r, yard, z_obs), chi2_pars(r))


def _rho_h_panel(a, r, yard, ds, z_obs):
    """rho_dm and h_dm of fit `r` in their plane, as in satellite_steps_plots.plot_fit: the truth, the static fit `yard`
    of the same data set with its 1-sigma ellipse, and (case B) the start and the fitted value of the static half; a
    network-only fit (case A) has neither parameter.  Title: chi2_text for the fits with a network (their potential
    panel is gone: USER 2026-12-10; the static fit has it on its dark-matter potential panel)."""
    import matplotlib.pyplot as plt
    th = np.linspace(0, 2 * np.pi, 100)
    m = np.array([S.RHO_DM * yard["A"], yard["h"]])
    J = np.diag(m)
    wv, V = np.linalg.eigh(J @ np.asarray(yard["cov"]) @ J)
    el = V @ (np.sqrt(np.maximum(wv, 0.0))[:, None] * np.vstack([np.cos(th), np.sin(th)]))
    own = r["case"] == "S"
    c = "C3" if own else "0.45"
    a.plot(*m, "o", color=c, ms=7, label=f"static fit, {ds}" if own else f"static fit of {ds} (for reference)")
    a.plot(m[0] + el[0], m[1] + el[1], color=c, lw=1.5, label="1σ, the static fit's σ")
    if r["case"] == "B":
        s0, f1 = (S.RHO_DM * X.A_INIT, X.H_INIT), (S.RHO_DM * r["A"], r["h"])
        a.plot(*s0, "s", color="0.55", ms=8, label="start of this fit")
        a.plot(*f1, "o", color="C3", ms=8, label=f"this fit, {ds}: the static half's values (no σ)")
        a.annotate("", f1, s0, arrowprops=dict(arrowstyle="->", color="C3", lw=1.2))
    elif r["case"] == "A":
        a.text(0.5, 0.8, r"this fit has no $\rho_{\rm dm}$, $h_{\rm dm}$:" + "\nits potential is the network alone", transform=a.transAxes,
               ha="center", va="bottom", fontsize=11, color="C3")
    a.plot(S.RHO_DM, S.H_TRUE, "k+", ms=18, mew=2.5, label="truth")
    a.ticklabel_format(axis="x", style="plain", useOffset=False)
    a.xaxis.set_major_locator(plt.MaxNLocator(4))
    a.set_xlabel(r"$\rho_{\rm dm}$ [M$_\odot$/pc$^3$]"); a.set_ylabel(r"$h_{\rm dm}$ [pc]")
    a.margins(0.08)
    a.legend(fontsize=9) if own else a.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.07))     # below: the points sit in the corners
    a.set_title(rf"$\rho_{{\rm dm}}$ and $h_{{\rm dm}}$ with the 1σ ellipse, {ds}" if own else chi2_text(r, yard, z_obs), fontsize=12 if own else 11)


def _phi_panel(a, r, yard, ds, z_obs):
    """The true against the fitted total potential Phi(z) of fit `r` (USER 2026-12-11): the fit at t_obs, its average
    over 0 - t_obs and its start; shaded: the heights holding 95 % of the stars.  Title: chi2_text only."""
    d, zm = r["npz"], r["z_max"]
    z = d["z"]
    a.axvspan(-zm, zm, color="0.92", zorder=0, label="95 % of the stars")
    a.plot(z, d["phi_true"], "k", lw=3, label=r"true $\Phi(z)$")
    a.plot(z, d["phi_init"][-1], color="0.45", ls=":", lw=1.8, label="start of this fit")
    if r["case"] != "S":
        a.plot(z, d["phi_fit_mean"], color="C0", ls="--", lw=1.6, label=rf"fit, average over 0 – {S.T_OBS:.0f} Myr")
    a.plot(z, d["phi_fit"][-1], color="C3", lw=1.8, label=rf"fit at {S.T_OBS:.0f} Myr, {ds}")
    a.set_xlim(-1.5 * zm, 1.5 * zm); a.set_ylim(0, 1.25 * float(np.interp(1.5 * zm, z, d["phi_true"])))
    a.set_xlabel("$z$ [pc]"); a.set_ylabel(r"total potential $\Phi(z)$ [(km/s)$^2$]")
    a.legend(fontsize=9, loc="upper center")
    a.set_title(chi2_text(r, yard, z_obs), fontsize=11)


def plot_fit(k, runs, sets, mt, fig_name, main, n_show=4000):
    """One fit without the cap on one data set, in plot_fit's layout.  Rows 1-2: the z, w marginals and the 2-D density
    of f0 (t = 0) and of f (t_obs), stars grey, truth black, fit red; right: rho_dm and h_dm in their plane (_rho_h_panel).
    Row 3: the fitted total potential minus the true one in (t, z), the departure of the fitted potential from its own
    time average, the network's part alone.  Row 4: df/dt at t_obs true / fitted / fitted - true.  Right of rows 3-4:
    the optimisation (static fit: the baryons' and the dark-matter potential, as in plot_fit)."""
    import matplotlib.pyplot as plt
    r = runs[main][k]
    grid, truth, stars0, stars = sets[main]
    mf, d = r["marg"], r["npz"]
    zg, wg = STP.ZW_WIDE
    ds = f"data set {main}"
    low = ("pc", "gc") if r["case"] == "S" else ("tr", "tr")       # S: the baryons' and the dark-matter potential; else the trace
    top = ("rh", "rh") if not PHI_PANEL else ("rh", "ph") if r["case"] == "S" else ("ph", "ph")     # a network alone has no rho_dm, h_dm
    fig, ax = plt.subplot_mosaic([["z0", "w0", "f0", top[0]], ["zo", "wo", "fo", top[1]],
                                  ["pT", "pF", "pD", low[0]], ["gT", "gF", "gD", low[1]]],
                                 figsize=(25, 23), layout="constrained", width_ratios=(1, 1, 1, 0.8))
    idx = np.random.default_rng(0).choice(len(stars[0]), min(n_show, len(stars[0])), replace=False)
    for (km, kw, k2, kk, st, tl) in (("z0", "w0", "f0", "f0", stars0, "$t=0$"),
                                     ("zo", "wo", "fo", "f", stars, f"$t={S.T_OBS:.0f}$ Myr")):
        sfx = "0" if kk == "f0" else "obs"
        for key, g, data, xl in ((km, zg, st[0], "$z$ [pc]"), (kw, wg, st[1], "$w$ [km/s]")):
            a = ax[key]
            a.hist(data, bins=np.linspace(g[0], g[-1], 80), density=True, color="0.8", label=f"stars ({ds})")
            a.plot(g, mt[key[0] + sfx], "k--", lw=2, label="true")
            a.plot(g, mf[key[0] + sfx], "C3", lw=1.8, label=f"fit ({ds})")
            a.set_xlabel(xl); a.set_ylabel("density")
            a.set_title(f"{tl}, {ds}: {xl.split(' ')[0]} marginal", fontsize=12)
        a = ax[k2]
        tr = np.asarray(truth[kk]).reshape(grid.shape)
        lev = tr.max() * np.array([0.05, 0.2, 0.4, 0.6, 0.8, 0.95])
        a.plot(st[0][idx], st[1][idx], ".", color="0.75", ms=1.5)
        a.contour(grid.zg, grid.wg, tr, levels=lev, colors="k", linewidths=1.2)
        a.contour(grid.zg, grid.wg, np.asarray(r["maps"][kk]).reshape(grid.shape), levels=lev, colors="crimson",
                  linewidths=1.2, linestyles="--")
        a.set_xlim(grid.zg[0], grid.zg[-1]); a.set_ylim(grid.wg[0], grid.wg[-1])
        a.set_xlabel("$z$ [pc]"); a.set_ylabel("$w$ [km/s]")
        a.set_title(f"{tl}, {ds}: 2-D, true (black) vs fitted (red dashed)", fontsize=12)
    ax["z0"].legend(fontsize=10)
    if "rh" in ax:
        _rho_h_panel(ax["rh"], r, runs[main]["S|H0"], ds, stars[0])
    if "ph" in ax:
        _phi_panel(ax["ph"], r, runs[main]["S|H0"], ds, stars[0])
    zm = r["z_max"]
    # the potential in (t, z)
    t, zz, P, pt = phi_maps(r)
    dP, dT = P - pt[None, :], P - P.mean(0)[None, :]
    nn = np.zeros_like(P)
    if r["model"].nn is not None:
        with torch.no_grad():
            nn = r["model"].nn.phi(torch.as_tensor(t)).numpy()
    zs = np.abs(zz) <= 1.6 * zm
    v = max(float(np.abs(dP[:, zs]).max()), float(np.abs(dT[:, zs]).max()), 1e-6)
    ext = (t[0], t[-1], zz[zs][0], zz[zs][-1])
    for key, m, vv, ttl in (
            ("pT", dP, v, f"FITTED potential − TRUE potential, {ds}\n$\\Phi_{{\\rm fit}}(z,t)-\\Phi_{{\\rm true}}(z)$"),
            ("pF", dT, v, f"how the FITTED potential changes in time, {ds}\n$\\Phi_{{\\rm fit}}(z,t)-\\langle\\Phi_{{\\rm fit}}\\rangle_t(z)$   "
             f"(the truth's is 0; largest {100 * r['time_dep']:.0f} % of $\\Phi_{{\\rm true}}$ at the edge)"),
            ("pD", nn, max(float(np.abs(nn[:, zs]).max()), 1e-6), f"the network's potential $\\Phi_{{\\rm NN}}(z,t)$ alone, {ds}\n" +
             ("none in this fit" if r["model"].nn is None else f"max {np.abs(nn[:, zs]).max():.0f} (km/s)$^2$; the true $\\Phi$ at the edge of the data is {S.phi_static(zm):.0f}"))):
        im = ax[key].imshow(m[:, zs].T, origin="lower", extent=ext, aspect="auto", cmap="PuOr_r", vmin=-vv, vmax=vv, interpolation="nearest")
        ax[key].set_xlabel("t [Myr]"); ax[key].set_ylabel("$z$ [pc]"); ax[key].set_title(ttl, fontsize=12)
        fig.colorbar(im, ax=ax[key], label="[(km/s)$^2$]", fraction=0.05, pad=0.02)
    # df/dt
    ext = (grid.zg[0], grid.zg[-1], grid.wg[0], grid.wg[-1])
    gt = np.asarray(truth["dfdt"]).reshape(grid.shape)
    gf = np.asarray(r["maps"]["dfdt"]).reshape(grid.shape)
    v = float(np.abs(gt).max())
    for key, m, ttl in (("gT", gt, rf"TRUE $\partial f/\partial t$ at $t={S.T_OBS:.0f}$ Myr"),
                        ("gF", gf, rf"FITTED $\partial f/\partial t$, {ds}"),
                        ("gD", gf - gt, f"fitted − true, {ds}   (rms {np.sqrt(np.mean((gf - gt) ** 2)) / np.sqrt(np.mean(gt ** 2)):.2f} of the true rms)")):
        im = ax[key].imshow(m, origin="lower", extent=ext, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v)
        ax[key].set_xlabel("$z$ [pc]"); ax[key].set_ylabel("$w$ [km/s]"); ax[key].set_title(ttl, fontsize=12)
    fig.colorbar(im, ax=[ax["gT"], ax["gF"], ax["gD"]], label=r"$\partial f/\partial t$ [per Myr]", fraction=0.03, pad=0.01)
    if r["case"] == "S":
        STP._baryon_potential_panel(ax["pc"])
        STP._dm_potential_panel(ax["gc"], r, ds)
        ax["gc"].set_title(chi2_text(r, runs[main]["S|H0"], stars[0]), fontsize=11)
    else:
        a, tr = ax["tr"], d["trace"]
        a.plot(tr[:, 0], tr[:, 1] - r["truth_nll"], color="C3", lw=1.8)
        a.axhline(0, color="k", ls="--", lw=1.2, label="the true potential ($f_0$ family re-optimised)")
        a.set_yscale("symlog", linthresh=10)
        a.set_xlabel("likelihood + gradient evaluations"); a.set_ylabel(r"$-\ln L-(-\ln L)_{\rm true\ potential}$ [nats]")
        a.legend(fontsize=9)
        a.set_title(f"the optimisation, {ds}\n" + ("converged" if r["converged"] else f"stopped at the {CAP}-evaluation cap"), fontsize=12)
    fig.suptitle("\n".join(_header(r, fig_name, ds)), fontsize=16, fontweight="bold", linespacing=1.6)
    plt.show()
    return fig


def results_table(runs, sets):
    """One row per fit and data set."""
    import pandas as pd
    rows = []
    for k in KEYS:
        for s, rs in runs.items():
            if k not in rs:
                continue
            r = rs[k]
            n = r["fit_obs"]["n_nodes"]
            npar = chi2_pars(r)
            bb = chi2_both(r, rs["S|H0"], sets[s][3][0])
            gt, gf = np.asarray(sets[s][1]["dfdt"]), np.asarray(r["maps"]["dfdt"])
            zg, wg = STP.ZW_WIDE
            sd = lambda g, p: float(np.sqrt(np.sum(p * (g - np.sum(p * g) / p.sum()) ** 2) / p.sum()))
            rows.append({"fit": short(r), "data set": s,
                         "f0: σ_z [pc]": f"{sd(zg, r['marg']['z0']):.0f}", "f0: σ_w [km/s]": f"{sd(wg, r['marg']['w0']):.1f}",
                         "ρ_dm [Msun/pc³]": "—" if r["case"] == "A" else f"{S.RHO_DM * r['A']:.5f}", "h_dm [pc]": "—" if r["case"] == "A" else f"{r['h']:.1f}",
                         "Φ rel. RMS, start [%]": f"{100 * r['init']['rel_rms']:.1f}", "Φ rel. RMS at 800 Myr [%]": f"{100 * r['fit_obs']['rel_rms']:.2f}",
                         "Φ rel. RMS, time average [%]": f"{100 * r['fit_mean']['rel_rms']:.1f}",
                         "χ² (static fit's σ_Φ)": f"{r['fit_obs']['chi2_yard']:.0f}", "N": n, "p": npar,
                         "χ²_red per height = χ²/(N−p)": f"{bb['red_grid']:.1f}" if n > npar else "p ≥ N",
                         "N stars": bb["n_star"], "χ²_red per star": f"{bb['red_star']:.1f}",
                         "time dependence [% of Φ_true]": f"{100 * r['time_dep']:.0f}",
                         "∂f/∂t error / true rms": f"{np.sqrt(np.mean((gf - gt) ** 2) / np.mean(gt ** 2)):.2f}",
                         "−lnL − true potential: start": f"{r['nll_init'] - r['truth_nll']:+.0f}" if r["case"] != "S" else "",
                         "−lnL − true potential: fit": f"{r['nll'] - r['truth_nll']:+.1f}", "evaluations": r["n_eval"], "converged": r["converged"]})
    return pd.DataFrame(rows).set_index(["fit", "data set"])


def summary(runs):
    """Every network-only fit against the number of network weights, one colour per data set (x = stopped at the cap).
    Left: relative RMS error of Phi at t_obs (dotted: the start; band: the static fits).  Middle: the same for the
    time-averaged Phi.  Right: -ln L minus its value at the true potential."""
    import matplotlib.pyplot as plt
    ks = [k for k in KEYS if k != "S|H0"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), layout="constrained")
    for a, get, yl in zip(axes, (lambda r: 100 * r["fit_obs"]["rel_rms"], lambda r: 100 * r["fit_mean"]["rel_rms"], lambda r: r["nll"] - r["truth_nll"]),
                          (rf"relative RMS error of $\Phi$ at {S.T_OBS:.0f} Myr [%]", r"relative RMS error of the time-averaged $\Phi$ [%]",
                           r"$-\ln L-(-\ln L)_{\rm true\ potential}$ [nats]")):
        for j, (s, rs) in enumerate(runs.items()):
            for i, k in enumerate(ks):
                if k in rs:
                    a.plot(i + 0.15 * (j - 1), get(rs[k]), "o" if rs[k]["converged"] else "X", color=f"C{j}", ms=9, mec="w",
                           label=f"data set {s}" if i == 0 else None)
        ys = [get(rs["S|H0"]) for rs in runs.values()]
        a.axhspan(min(ys), max(ys), color="0.6", alpha=0.5, label="static fits of the three data sets")
        if a is axes[0]:
            st = np.mean([100 * rs[k]["init"]["rel_rms"] for rs in runs.values() for k in ks if k in rs])
            a.axhline(st, color="0.4", ls=":", lw=1.5, label=f"the harmonic start ({st:.0f} %)")
            a.set_yscale("log")
        elif a is axes[1]:
            a.set_yscale("log")
        else:
            a.set_yscale("symlog", linthresh=10); a.axhline(0, color="k", lw=0.8)
        a.set_xticks(range(len(ks))); a.set_xticklabels([str(4 * int(k.split("H")[1])) for k in ks])
        a.set_xlabel("network weights"); a.set_ylabel(yl)
    axes[0].legend(fontsize=9)
    fig.suptitle(f"the network is the whole potential, harmonic start, 20000 stars   (× = stopped at the {CAP}-evaluation cap)", fontsize=12)
    plt.show()
    return fig


def profiles(runs, main):
    """The fitted potential at t_obs against height on data set `main`: Phi_fit / Phi_true - 1 for every network size,
    the harmonic start and the static fit; the shaded range holds 95 % of the stars."""
    import matplotlib.pyplot as plt
    fig, a = plt.subplots(figsize=(11, 5), layout="constrained")
    rs = runs[main]
    for i, k in enumerate(KEYS):
        if k not in rs:
            continue
        r, d = rs[k], rs[k]["npz"]
        ok = np.abs(d["z"]) >= 45
        if i == 1:
            a.plot(d["z"][ok], 100 * (d["phi_init"][-1][ok] / d["phi_true"][ok] - 1), color="0.4", ls=":", lw=1.8, label="the harmonic start")
        a.plot(d["z"][ok], 100 * (d["phi_fit"][-1][ok] / d["phi_true"][ok] - 1), color="k" if k == "S|H0" else f"C{i - 1}", lw=2.2 if k == "S|H0" else 1.6,
               label="static fit" if k == "S|H0" else f"network, {r['n_weights']} weights")
    zm = rs["S|H0"]["z_max"]
    a.axvspan(-zm, zm, color="0.9", zorder=0)
    a.axhline(0, color="k", lw=0.8)
    a.set_xlim(-1.6 * zm, 1.6 * zm); a.set_ylim(-60, 60)
    a.set_xlabel("$z$ [pc]"); a.set_ylabel(rf"$\Phi_{{\rm fit}}/\Phi_{{\rm true}}-1$ at {S.T_OBS:.0f} Myr [%]")
    a.legend(fontsize=9, ncol=2)
    a.set_title(f"error of the fitted potential at {S.T_OBS:.0f} Myr against height, data set {main}   (grey: the range holding 95 % of the stars)", fontsize=11)
    plt.show()
    return fig
