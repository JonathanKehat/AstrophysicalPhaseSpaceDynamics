"""Figures and tables of the NF_fit__double_gaussian_satellite__NN_time_potential notebook
(fits and tests are in experiments/satellite_nn.py)."""
import math

import numpy as np
import torch

from experiments import satellite_nn as S
from experiments import fit_tests as T


def _rel_residual(z, w, k=3.0, nb=80, sm=2.5, n_min=25, E_bins=40):
    """(density - its average over shells of E = w^2/2 + Phi_0(z)) / that average: the
    non-stationary part of f (the spiral), as gaia_spiral.relative_residual."""
    from experiments.gaia_spiral import relative_residual
    return relative_residual(z, w, nb=nb, sm=sm, k=k, n_min=n_min, E_bins=E_bins)


# ---- 1. the data -------------------------------------------------------------------------------
def plot_data(N, seed, fig_name):
    """Snapshots at t = 0, just before and after the satellite, and t_obs (density and the
    relative residual), and the centroid <z>(t), <w>(t) over the whole run."""
    import matplotlib.pyplot as plt
    times = np.arange(0.0, S.T_OBS + 1e-9, 2.0)
    show = (0.0, S.T_SAT - 10.0, S.T_SAT + 10.0, S.T_OBS)
    _, _, snaps = S.make_data(N=N, seed=seed, snaps=sorted(set(times) | set(show)))
    fig = plt.figure(figsize=(22, 13), layout="constrained")
    gs = fig.add_gridspec(3, 4, height_ratios=(1, 1, 0.8))
    for j, t in enumerate(show):
        z, w = snaps[t]
        a = fig.add_subplot(gs[0, j])
        a.hist2d(z, w, bins=[np.linspace(-1000, 1000, 101), np.linspace(-70, 70, 101)], cmap="magma")
        lab = {0.0: "start: the double Gaussian", S.T_SAT - 10.0: "10 Myr BEFORE the satellite",
               S.T_SAT + 10.0: "10 Myr AFTER the satellite", S.T_OBS: "the snapshot (the data)"}[t]
        a.set_title(f"t = {t:.0f} Myr — {lab}\n<w> = {w.mean():+.2f} km/s", fontsize=11)
        a.set_xlabel(r"$z$ [pc]"); a.set_ylabel(r"$w$ [km/s]")
        a = fig.add_subplot(gs[1, j])
        rel, ext = _rel_residual(z, w)
        im = a.imshow(rel.T, origin="lower", extent=ext, aspect="auto", cmap="RdBu_r", vmin=-0.3, vmax=0.3)
        a.set_title("(density $-$ average at fixed energy) / average", fontsize=11)
        a.set_xlabel(r"$z$ [pc]"); a.set_ylabel(r"$w$ [km/s]")
    fig.colorbar(im, ax=fig.axes[-1], label="relative residual")
    a = fig.add_subplot(gs[2, :2])
    mz = np.array([snaps[t][0].mean() for t in times]); mw = np.array([snaps[t][1].mean() for t in times])
    a.plot(times, mw, "C3", lw=1.8, label=r"$\langle w\rangle$ [km/s]")
    a2 = a.twinx(); a2.plot(times, mz, "C0", lw=1.8, label=r"$\langle z\rangle$ [pc]")
    a.axvline(S.T_SAT, color="k", ls="--", lw=1)
    a.text(S.T_SAT + 5, mw.min(), f"satellite: t = {S.T_SAT:.0f} Myr", fontsize=10)
    a.set_xlabel("t [Myr]"); a.set_ylabel(r"$\langle w\rangle$ [km/s]", color="C3")
    a2.set_ylabel(r"$\langle z\rangle$ [pc]", color="C0")
    a.set_title("centroid of the stars: the kick, then its phase mixing", fontsize=11)
    a = fig.add_subplot(gs[2, 2:])
    t = np.linspace(S.T_SAT - 6 * S.TAU_SAT, S.T_SAT + 6 * S.TAU_SAT, 400)
    acc = S.sat_accel(t) * S._MY                                   # km/s per Myr
    a.plot(t, acc, "k", lw=2, label="satellite acceleration $a(t)$ [km/s per Myr]")
    a.fill_between(t, acc, color="0.7", alpha=0.5)
    a.plot(t, np.cumsum(acc) * (t[1] - t[0]), "C3", lw=2, label=r"$\int a\,dt$ [km/s] $\to$ " + f"{S.KICK:g}")
    a.set_xlabel("t [Myr]"); a.legend(fontsize=10)
    a.set_title(f"the satellite: uniform pull, Gaussian pulse σ_t = {S.TAU_SAT:g} Myr at t = {S.T_SAT:g} Myr",
                fontsize=11)
    fig.suptitle(fig_name, fontsize=15, fontweight="bold")
    plt.show()
    return fig


# ---- 2. the potential --------------------------------------------------------------------------
def plot_potential(z_obs, fig_name):
    """Phi_0 and moves of A and h; the satellite potential at its peak against Phi_0; the cap."""
    import matplotlib.pyplot as plt
    z = np.linspace(-S.Z_EDGE, S.Z_EDGE, 601)
    P0 = S.phi_static(z)
    fig, ax = plt.subplots(1, 3, figsize=(22, 5.5), layout="constrained")
    ax[0].plot(z, P0, "k", lw=2.5, label="truth (A = 1, h = 250 pc)")
    moves = (("A = 0.95", 0.95, 250.0, "C3", "-"), ("A = 1.05", 1.05, 250.0, "C3", "--"),
             ("h = 200 pc", 1.0, 200.0, "C0", "-"), ("h = 300 pc", 1.0, 300.0, "C0", "--"))
    for lab, A, h, c, ls in moves:
        ax[0].plot(z, S.phi_static(z, A, h), color=c, ls=ls, lw=1.2, label=lab)
        ax[1].plot(z, np.where(P0 > 5.0, (S.phi_static(z, A, h) - P0) / np.maximum(P0, 5.0), np.nan),
                   color=c, ls=ls, label=lab)
    zq = np.percentile(np.abs(z_obs), 97)
    for a in ax[:2]:
        a.axvspan(-zq, zq, color="grey", alpha=0.12, label="97 % of the stars")
        a.set_xlabel(r"$z$ [pc]"); a.legend(fontsize=8)
    ax[0].set_ylabel(r"$\Phi_0(z)$ [(km/s)$^2$]"); ax[0].set_title(r"static potential $A\,\Phi_0(z;h)$")
    ax[1].set_ylim(-0.3, 0.3); ax[1].set_ylabel(r"$[\Phi-\Phi_{\rm true}]/\Phi_{\rm true}$")
    ax[1].set_title("fractional change: A is a uniform 5 %, h changes the shape")
    cap = S.ALPHA * S.phi_static(S.Z_EDGE)
    ax[2].plot(z, P0, "k", lw=2, label=r"$\Phi_0(z)$ (truth)")
    ax[2].plot(z, S.phi_sat(z, S.T_SAT), "C3", lw=2, label=r"$\Phi_{\rm sat}(z, t_{\rm sat}) = -a(t_{\rm sat})\,z$ (its peak)")
    ax[2].axhline(cap, color="C2", ls="--", lw=1.5,
                  label=rf"cap of the NN: $\alpha\,\Phi_0(Z)$ = {cap:.0f} (km/s)$^2$, $\alpha$ = {100 * S.ALPHA:.1f} %")
    ax[2].axhline(-cap, color="C2", ls="--", lw=1.5)
    ax[2].set_xlabel(r"$z$ [pc]"); ax[2].set_ylabel(r"[(km/s)$^2$]"); ax[2].set_ylim(-1.3 * cap, 1.3 * cap)
    ax[2].set_title(rf"the satellite's potential at its peak vs $\Phi_0$; $Z$ = {S.Z_EDGE:.0f} pc = edge of the data")
    ax[2].legend(fontsize=9, loc="upper center")
    fig.suptitle(fig_name, fontsize=15, fontweight="bold")
    plt.show()
    return fig


# ---- 3. the basin scan -------------------------------------------------------------------------
def plot_scan(scan, recs, fig_name):
    """The Gaussian static NLL on the (A, h) grid (subsample), its local minima, and the
    best fits."""
    import matplotlib.pyplot as plt
    G = scan["nll"] - scan["nll"].min()
    fig, ax = plt.subplots(1, 2, figsize=(19, 6), layout="constrained")
    im = ax[0].imshow(np.minimum(G, 60).T, origin="lower", aspect="auto", cmap="viridis",
                      extent=(scan["As"][0], scan["As"][-1], scan["hs"][0], scan["hs"][-1]))
    ax[0].contour(scan["As"], scan["hs"], G.T, levels=[0.5, 2, 4.5, 8, 12.5, 18], colors="w", linewidths=0.6)
    for A, h, d in scan["minima"][:8]:
        ax[0].plot(A, h, "o", mfc="none", mec="w", ms=9)
        ax[0].text(A, h + 4, f"+{d:.0f}", color="w", fontsize=8, ha="center")
    ax[0].plot(S.A_TRUE, S.H_TRUE, "r+", ms=16, mew=2, label="truth")
    ax[0].set_xlabel("A"); ax[0].set_ylabel("h [pc]"); ax[0].legend()
    fig.colorbar(im, ax=ax[0], label=f"$\\Delta$NLL ({scan['n_sub']} stars, clipped at 60)")
    ax[0].set_title("Gaussian static fit: $\\Delta$NLL(A, h); circles = local minima (+$\\Delta$NLL)")
    j = int(np.argmin(np.abs(scan["hs"] - S.H_TRUE)))
    ax[1].plot(scan["As"], scan["nll"].min(1) - scan["nll"].min(), "k-o", ms=3, label="min over h")
    ax[1].plot(scan["As"], G[:, j], "C0--", lw=1, label=f"at h = {scan['hs'][j]:.0f} pc")
    ax[1].axvline(S.A_TRUE, color="r", lw=1)
    ax[1].set_ylim(-1, 80); ax[1].set_xlabel("A"); ax[1].set_ylabel(r"$\Delta$NLL")
    ax[1].set_title("the comb in A: each tooth winds the spiral a little further")
    ax[1].legend()
    fig.suptitle(fig_name, fontsize=15, fontweight="bold")
    plt.show()
    return fig


# ---- 4. tables -----------------------------------------------------------------------------------
def summary_table(recs, evals):
    """One row per fit: the potential in sigma, the EMD tests as p-values (n-sigma)."""
    import pandas as pd
    rows = []
    s = lambda v, k=1: None if v is None else round(v, k)
    for r, e in zip(recs, evals):
        pt = e["pot"]
        rows.append({
            "fit": r["name"], "#f0 params": r["n_f0"],
            "#time-dep. params": n_td(r),
            "NLL - NLL(oracle)": round(r["nll"] - recs[0]["nll"], 1),
            "A": round(r["A"], 4), "sigma_A": s(pt["sig_A"], 4), "(A-1)/sigma_A": s(pt["pull_A"]),
            "h [pc]": round(r["h"], 1), "sigma_h": s(pt["sig_h"]), "(h-250)/sigma_h": s(pt["pull_h"]),
            "POTENTIAL (A,h) jointly": "n/a" if pt["sigma"] is None else
            f"{pt['sigma']:.1f}σ (p = {pt['p']:.2g})" + (" *" if pt.get("conditional") else ""),
            "f0 vs truth (EMD)": T.fmt_p(e["acc"]["f0"]),
            "f(t_obs) vs truth (EMD)": T.fmt_p(e["acc"]["f"]),
            "f(t_obs) vs DATA (EMD)": T.fmt_p(e["gof"]),
            "df/dt vs truth (KR)": T.fmt_p(e["acc"]["dfdt"])})
    return pd.DataFrame(rows).set_index("fit")


def nn_table(recs):
    """What each time-dependent potential does: the 30-Myr window with the largest velocity
    change at z ~ 0 (when, how much), the velocity change it gives within +-15 Myr of the true
    satellite time at z = 0 / 300 / 600 pc (truth: -4 km/s everywhere), and how much of the
    cap it uses."""
    import pandas as pd
    rows = []
    for r in recs:
        if r["pot"] not in ("nn", "nnu", "pulse", "sat"):
            continue
        P = S.TDPot.of(r)
        t, F = S.force_history(P)
        tk, dk = S.largest_impulse(t, F)
        im = S.impulse(t, F, S.T_SAT)
        cap = S.ALPHA * S.phi_static(S.Z_EDGE, r["A"], r["h"])
        used = (np.abs(P.phi_nn(np.linspace(0, S.T_OBS, 801))).max() / cap
                if r["pot"] in ("nn", "nnu", "pulse") else np.nan)
        rows.append({"fit": r["name"], "largest 30-Myr kick at z=0: time [Myr]": round(tk, 1),
                     "its size [km/s]": round(dk, 2),
                     "kick at t_sat +-15 Myr, z=0 [km/s]": round(im[0], 2), "z=300 pc": round(im[1], 2),
                     "z=600 pc": round(im[2], 2), "max |Phi_NN| / cap": round(used, 2)})
    return pd.DataFrame(rows).set_index("fit")


def force_spectrum_table(recs, omegas=(0.03, 0.05, 0.070, 0.0745, 0.079, 0.10, 0.15)):
    """|F^(Omega)| = |int F(t) exp(i Omega t) dt| [km/s] of the time-dependent force at z = 0 (its
    time mean removed) for a set of frequencies; the vertical frequencies of the disc's stars span
    0.070-0.079 rad/Myr.  For a uniform force this is the size of the velocity kick it gives a
    harmonic oscillator of frequency Omega.  Also the phase of F^ against the satellite's at the
    centre of that band."""
    import pandas as pd
    om = np.asarray(omegas, float)

    def fhat(P):
        t, F = S.force_history(P, (0.0,), np.linspace(0.0, S.T_OBS, 8001))
        F = F[0] - F[0].mean()
        return np.array([-np.trapz(F * np.exp(1j * o * t), t) for o in om])
    f_sat = fhat(S.TDPot(S.A_TRUE, S.H_TRUE, sat=True))
    k = int(np.argmin(np.abs(om - 0.0745)))
    rows = []
    for r in recs:
        if r["pot"] not in ("nn", "nnu", "pulse", "sat"):
            continue
        f = fhat(S.TDPot.of(r))
        row = {"fit": r["name"]}
        row.update({f"|F^| at {o:g} rad/Myr": round(abs(v), 2) for o, v in zip(om, f)})
        row["phase vs satellite at 0.0745 [deg]"] = round(float(np.degrees(np.angle(f[k] / f_sat[k]))), 0)
        rows.append(row)
    return pd.DataFrame(rows).set_index("fit")


def _force_panel(a, P, t, title):
    """Force of the time-dependent potential at z = 0 / 300 / 600 pc vs t, the satellite dotted."""
    _, Ft = S.force_history(S.TDPot(S.A_TRUE, S.H_TRUE, sat=True), (0.0,), t)
    a.plot(t, Ft[0], color="k", ls=":", lw=1.5, label="true satellite (any z)")
    lim = 0.4
    if P is not None:
        _, F = S.force_history(P, (0.0, 300.0, 600.0), t)
        for k, zz in enumerate((0, 300, 600)):
            a.plot(t, F[k], color=f"C{k}", lw=1.2, label=f"z = {zz} pc")
        lim = max(lim, 1.1 * float(np.abs(F).max()))
    a.axhline(0, color="0.5", lw=0.8); a.axvline(S.T_SAT, color="k", ls=":", lw=0.8)
    a.set_ylim(-lim, lim)
    a.set_xlabel("t [Myr]"); a.set_ylabel(r"$\partial_z\Phi_{\rm td}$ [km/s per Myr]")
    a.set_title(title, fontsize=10); a.legend(fontsize=8)


def nn_hessian_table(fits, diag):
    """Per "+NN" fit: the curvature of the NLL in ln A and ln h with everything else re-optimised
    to second order (the Schur complement of the Hessian), with the NN held fixed and (Gaussian
    fits) with the NN free.  A positive curvature c gives sigma = 1/sqrt(c); zero or negative =
    the data do not fix that parameter once the NN can compensate (locally)."""
    import pandas as pd
    rows = []
    for r in fits:
        d = diag.get(r["name"])
        if d is None:
            continue
        Sc = d["info_cond"]["schur_ln"]
        row = {"fit": r["name"], "d2NLL/d(lnA)^2, NN fixed": Sc[0, 0], "d2NLL/d(lnh)^2, NN fixed": Sc[1, 1],
               "sigma_A, NN fixed": r["A"] * math.sqrt(d["cov_cond"][0, 0]) if np.isfinite(d["cov_cond"][0, 0]) else None,
               "sigma_h [pc], NN fixed": r["h"] * math.sqrt(d["cov_cond"][1, 1]) if np.isfinite(d["cov_cond"][1, 1]) else None}
        if "info_full" in d:
            Sf = d["info_full"]["schur_ln"]
            ev = np.linalg.eigvalsh(Sf)
            row.update({"d2NLL/d(lnA)^2, NN free": Sf[0, 0], "d2NLL/d(lnh)^2, NN free": Sf[1, 1],
                        "eigenvalues of the 2x2, NN free": f"{ev[0]:.3g}, {ev[1]:.3g}",
                        "negative eigenvalues of the full Hessian": int((d["eig"] < 0).sum()),
                        "parameters": len(d["eig"])})
        rows.append(row)
    return pd.DataFrame(rows).set_index("fit")


# ---- 5. the scorecard ----------------------------------------------------------------------------
def plot_scorecard(recs, evals, fig_name):
    import matplotlib.pyplot as plt
    tests = (("POTENTIAL\n$(A,h)$ jointly", lambda e: e["pot"]["sigma"]),
             ("$f_0$ vs truth\n(EMD)", lambda e: e["acc"]["f0"]["sigma"]),
             ("$f(t_{\\rm obs})$ vs truth\n(EMD)", lambda e: e["acc"]["f"]["sigma"]),
             ("$f(t_{\\rm obs})$ vs DATA\n(EMD)", lambda e: e["gof"]["sigma"]),
             ("$\\partial f/\\partial t$ vs truth\n(KR)", lambda e: e["acc"]["dfdt"]["sigma"]))
    fig, ax = plt.subplots(1, len(tests), figsize=(4.0 * len(tests) + 4, 0.5 * len(recs) + 2.2),
                           sharey=True, layout="constrained")
    y = np.arange(len(recs))[::-1]
    colors = ["#7a7a7a" if r["pot"] in ("sat",) or r["f0"] == "true" else
              ("#2a78d6" if r["pot"] == "static" else "#d6542a") for r in recs]
    for a, (lab, get) in zip(ax, tests):
        v = [get(e) for e in evals]
        x = [np.nan if q is None else max(q, 0.05) for q in v]
        a.barh(y, x, color=colors, height=0.6)
        for yi, q, e in zip(y, v, evals):
            star = "*" if (a is ax[0] and e["pot"].get("conditional")) else ""
            a.text(max(q, 0.05) * 1.08 if q is not None else 0.06, yi, "n/a" if q is None else f"{q:.1f}σ{star}",
                   va="center", fontsize=9)
        for t in (2, 3):
            a.axvline(t, color="0.3", ls=":" if t == 2 else "--", lw=1)
        a.set_xscale("log"); a.set_xlim(0.05, max(5, np.nanmax(x) * 3))
        a.set_title(lab, fontsize=11); a.set_xlabel("n-σ (dotted 2σ, dashed 3σ)")
    ax[0].set_yticks(y); ax[0].set_yticklabels([r["name"] for r in recs], fontsize=10)
    fig.suptitle(fig_name + "\ngrey = references (true satellite or true f0),  blue = static potential,  "
                 "red = static + NN(t);  * = σ with the NN held fixed (a lower bound, so n-σ is an upper bound)",
                 fontsize=13, fontweight="bold")
    plt.show()
    return fig


# ---- 6. the NN potentials --------------------------------------------------------------------------
def plot_nn(recs, fig_name):
    """Per "+NN" fit: Phi_NN(z, t) (top, the truth first), and its force at z = 0 / 300 / 600 pc
    against time (bottom; the satellite's dotted)."""
    import matplotlib.pyplot as plt
    nn = [r for r in recs if r["pot"] in ("nn", "nnu", "pulse")]
    t = np.linspace(0.0, S.T_OBS, 601)
    Zg = S.ZGRID
    true_map = S.phi_sat(Zg[None, :], t[:, None])
    cap = S.ALPHA * S.phi_static(S.Z_EDGE)
    fig, ax = plt.subplots(2, len(nn) + 1, figsize=(4.6 * (len(nn) + 1), 9.5), layout="constrained", squeeze=False)
    maps = [("truth: $\\Phi_{\\rm sat}(z,t)$", true_map)] + [(r["name"], S.TDPot.of(r).phi_nn(t)) for r in nn]
    for a, (lab, mp) in zip(ax[0], maps):
        im = a.imshow(mp.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-cap, vmax=cap,
                      extent=(t[0], t[-1], Zg[0], Zg[-1]))
        a.axvline(S.T_SAT, color="k", ls=":", lw=1)
        a.set_title(lab, fontsize=11); a.set_xlabel("t [Myr]"); a.set_ylabel("z [pc]")
    fig.colorbar(im, ax=ax[0, :], label=r"$\Phi_{\rm NN}$ [(km/s)$^2$] (colour range = the cap)", shrink=0.8)
    for a, r in zip(ax[1], [None] + nn):
        _force_panel(a, None if r is None else S.TDPot.of(r), t,
                     "truth: the satellite's force" if r is None else f"{r['name']}: force at fixed z")
    fig.suptitle(fig_name, fontsize=15, fontweight="bold")
    plt.show()
    return fig


# ---- 7. fit by fit ---------------------------------------------------------------------------------
def plot_fit_report(rec, ev, grid, truth, ref, z0_true, w0_true, z_obs, w_obs, fig_name):
    """Row 1: z and w marginals of f0 and f(t_obs) (stars grey, truth dashed, fit red).
    Row 2: A Phi_0 - Phi_true with the fit's 1-sigma band; the NN potential (if any) against
    the satellite at its peak; true and fitted df/dt.  Row 3: f0 and f pulls; the data test;
    the distances to the truth against the reference refits."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 4, figsize=(23, 16), layout="constrained")
    ng = grid.ng
    marg = lambda f, axis: np.asarray(f).reshape(ng, ng).sum(axis) * (grid.dw if axis == 0 else grid.dz)
    for j, (k, axis, g, data, xl, ttl) in enumerate((
            ("f0", 0, grid.zg, z0_true, r"$z$ [pc]", r"$z$ marginal of $f_0$ ($t=0$)"),
            ("f0", 1, grid.wg, w0_true, r"$w$ [km/s]", r"$w$ marginal of $f_0$ ($t=0$)"),
            ("f", 0, grid.zg, z_obs, r"$z$ [pc]", r"$z$ marginal of $f$ at $t_{\rm obs}$"),
            ("f", 1, grid.wg, w_obs, r"$w$ [km/s]", r"$w$ marginal of $f$ at $t_{\rm obs}$"))):
        a = ax[0, j]
        a.hist(data, bins=np.linspace(g[0], g[-1], 61), density=True, color="0.75", alpha=0.6,
               label="stars" + (" (back-integrated in the TRUE potential + satellite)" if k == "f0" else ""))
        nt = marg(truth[k], axis); nf = marg(ev["maps"][k], axis)
        a.plot(g, nt / np.trapz(nt, g), "k--", lw=2, label="truth")
        a.plot(g, nf / np.trapz(nf, g), "C3", lw=2, label="fit")
        a.set_xlabel(xl); a.set_title(ttl, fontsize=11)
    ax[0, 0].legend(fontsize=9)
    # the static potential
    a = ax[1, 0]
    z = np.linspace(grid.zg[0], grid.zg[-1], 300)
    pt = S.phi_static(z)
    pf = S.phi_static(z, rec["A"], rec["h"])
    a.axhline(0, color="k", ls="--", lw=1.5, label="truth")
    a.plot(z, pf - pt, "C3", lw=2, label=r"$A\Phi_0(z;h)_{\rm fit}-\Phi_{0,\rm true}$")
    Cv = rec.get("cov")
    if Cv is not None and np.all(np.isfinite(Cv)):
        eps = 1e-4
        J = np.c_[(S.phi_static(z, rec["A"] * math.exp(eps), rec["h"]) - pf) / eps,
                  (S.phi_static(z, rec["A"], rec["h"] * math.exp(eps)) - pf) / eps]
        sg = np.sqrt(np.einsum("ia,ab,ib->i", J, Cv, J))
        a.fill_between(z, pf - pt - sg, pf - pt + sg, color="C3", alpha=0.25, label=r"fit $\pm1\sigma$")
    a.set_xlabel(r"$z$ [pc]"); a.set_ylabel(r"[(km/s)$^2$]"); a.legend(fontsize=9)
    a.set_title("static potential: fit $-$ truth, with the fit's ±1σ band", fontsize=11)
    # the time-dependent part
    P = S.TDPot.of(rec)
    _force_panel(ax[1, 1], P if (P.nn is not None or P.sat) else None, np.linspace(0, S.T_OBS, 1601),
                 "time-dependent potential: its force at fixed z\n(dotted = the true satellite)")
    vm = float(np.abs(truth["dfdt"]).max())
    im = T._imshow(ax[1, 2], grid, truth["dfdt"], r"TRUE $\partial f/\partial t$ at $t_{\rm obs}$", vm)
    T._imshow(ax[1, 3], grid, ev["maps"]["dfdt"], r"FITTED $\partial f/\partial t$", vm)
    fig.colorbar(im, ax=ax[1, 2:], label=T._CB, shrink=0.6, location="bottom", aspect=40)
    imp = T._imshow(ax[2, 0], grid, T._pull_map(ev["maps"]["f0"], truth["f0"], ref["sd_f0"], truth["f0"]),
                    r"$f_0$ pull = (fit $-$ truth) / $\sigma$", 5)
    T._imshow(ax[2, 1], grid, T._pull_map(ev["maps"]["f"], truth["f"], ref["sd_f"], truth["f"]),
              r"$f(t_{\rm obs})$ pull = (fit $-$ truth) / $\sigma$", 5)
    fig.colorbar(imp, ax=ax[2, 0:2], shrink=0.6, location="bottom", aspect=40,
                 label=r"pull [$\sigma$ = pixel scatter of the reference refits]")
    a = ax[2, 2]
    g = ev["gof"]
    a.hist(g["null"], bins=20, color="0.6", label="null: N stars drawn from the fit")
    a.axvline(g["T"], color="C3", lw=2.5, label=f"observed stars: {g['T']:.4f}")
    a.set_xlabel("EMD(stars, fitted $f(t_{\\rm obs})$) [data-sd units]")
    a.set_title(r"$f(t_{\rm obs})$ vs DATA: " + T.fmt_p(g), fontsize=11); a.legend(fontsize=9)
    if g["T"] > 3 * g["null"].max():
        a.set_xscale("log")
    a = ax[2, 3]
    for i, (k, lab) in enumerate((("f0", r"$f_0$ (EMD)"), ("f", r"$f(t_{\rm obs})$ (EMD)"),
                                  ("dfdt", r"$\partial f/\partial t$ (KR)"))):
        r = ref[f"d_{k}"]; med = np.median(r)
        a.plot(r / med, np.full(len(r), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(r)),
               "o", color="0.55", ms=4, label="reference refits" if i == 0 else None)
        a.plot(max(ev["acc"][k]["d"] / med, 1e-3), i, "D", color="C3", ms=11, label="this fit" if i == 0 else None)
        a.text(1.02, i, T.fmt_p(ev["acc"][k]), transform=a.get_yaxis_transform(), va="center", fontsize=9)
    a.set_yticks([0, 1, 2]); a.set_yticklabels([r"$f_0$ (EMD)", r"$f(t_{\rm obs})$ (EMD)", r"$\partial f/\partial t$ (KR)"])
    a.set_xscale("log"); a.set_xlabel("distance to the truth / median of the reference")
    a.set_title(f"vs TRUTH: against the reference model refitted on {len(ref['seeds'])} data sets", fontsize=11)
    a.legend(fontsize=9, loc="lower left")
    pt_ = ev["pot"]
    if pt_["sigma"] is None:
        pot = f"$A={rec['A']:.4f}$, $h={rec['h']:.1f}$ pc (no σ)"
    else:
        pot = (f"$A={rec['A']:.4f}\\pm{pt_['sig_A']:.4f}$ ({pt_['pull_A']:+.1f}σ),   "
               f"$h={rec['h']:.1f}\\pm{pt_['sig_h']:.1f}$ pc ({pt_['pull_h']:+.1f}σ),   "
               f"POTENTIAL $(A,h)$ jointly {pt_['sigma']:.1f}σ (p = {pt_['p']:.2g})"
               + ("  [σ with the NN held fixed: lower bounds]" if pt_.get("conditional") else ""))
    emd = (f"EMD:  $f_0$ vs truth {T.fmt_p(ev['acc']['f0'])}   |   $f(t_{{\\rm obs}})$ vs truth "
           f"{T.fmt_p(ev['acc']['f'])}   |   $f(t_{{\\rm obs}})$ vs DATA {T.fmt_p(ev['gof'])}   |   "
           f"$\\partial f/\\partial t$ vs truth {T.fmt_p(ev['acc']['dfdt'])}")
    fig.suptitle(f"{fig_name}\n{pot}\n{emd}", fontsize=15, fontweight="bold", linespacing=1.7)
    plt.show()
    return fig


# ---- 8. 2-D f0 ---------------------------------------------------------------------------------------
def plot_f0_maps(recs, evals, grid, truth, fig_name, per_row=6):
    """The fitted f0 of every fit (red contours) on the true f0 (black), and fit - truth."""
    import matplotlib.pyplot as plt
    n = len(recs)
    nr = -(-n // per_row)
    fig, ax = plt.subplots(2 * nr, per_row, figsize=(3.9 * per_row, 7.4 * nr), layout="constrained", squeeze=False)
    ext = (grid.zg[0], grid.zg[-1], grid.wg[0], grid.wg[-1])
    tr = np.asarray(truth["f0"]).reshape(grid.shape)
    lev = tr.max() * np.array([0.05, 0.2, 0.4, 0.6, 0.8, 0.95])
    vm = tr.max() * 0.3
    for i, (r, e) in enumerate(zip(recs, evals)):
        a, b = ax[2 * (i // per_row), i % per_row], ax[2 * (i // per_row) + 1, i % per_row]
        f = np.asarray(e["maps"]["f0"]).reshape(grid.shape)
        a.contour(grid.zg, grid.wg, tr, levels=lev, colors="k", linewidths=1.2)
        a.contour(grid.zg, grid.wg, f, levels=lev, colors="C3", linewidths=1.2, linestyles="--")
        a.set_title(r["name"], fontsize=10)
        im = b.imshow(f - tr, origin="lower", extent=ext, aspect="auto", cmap="RdBu_r", vmin=-vm, vmax=vm)
        b.set_title("fit $-$ truth", fontsize=10)
        for c in (a, b):
            c.set_xlabel("$z_0$ [pc]"); c.set_ylabel("$w_0$ [km/s]")
    for j in range(n, nr * per_row):
        ax[2 * (j // per_row), j % per_row].axis("off"); ax[2 * (j // per_row) + 1, j % per_row].axis("off")
    fig.colorbar(im, ax=ax, shrink=0.5, label="$f_0$ fit $-$ truth (colour range = 30 % of the peak)")
    fig.suptitle(fig_name, fontsize=15, fontweight="bold")
    plt.show()
    return fig


# ---- 9. making the NN catch the satellite --------------------------------------------------------
def n_td(r):
    """Number of parameters of the time-dependent part of a fit."""
    return {"nn": 4, "nnu": 3}.get(r["pot"], 0) * len(r["state"]["nn.v"]) if "nn.v" in r["state"] else \
        (3 if r["pot"] == "pulse" else 0)


def heldout_table(recs, ho):
    """NLL - NLL(truth) on the fitted stars and on the held-out data sets, per fit."""
    import pandas as pd
    rows = []
    for r in recs:
        h = ho[r["name"]]
        rows.append({"fit": r["name"], "time-dep. params": n_td(r), "on its own stars": round(h["fit"], 1),
                     **{f"new data, seed {s}": round(v, 1) for s, v in zip(S.HELDOUT_SEEDS, h["heldout"])},
                     "new data: mean": round(float(np.mean(h["heldout"])), 1)})
    return pd.DataFrame(rows).set_index("fit")


def plot_heldout(recs, ho, fig_name):
    """NLL - NLL(truth) on the fitted stars (open) and on 3 new data sets (filled, mean and range)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 0.48 * len(recs) + 2.2), layout="constrained")
    y = np.arange(len(recs))[::-1]
    for yi, r in zip(y, recs):
        h = ho[r["name"]]
        c = "#7a7a7a" if r["pot"] == "sat" or r["f0"] == "true" else ("#2a78d6" if r["pot"] == "static" else "#d6542a")
        ax.plot(h["fit"], yi, "o", mfc="none", mec=c, ms=9, mew=1.8)
        ax.plot(np.mean(h["heldout"]), yi, "o", color=c, ms=9)
        ax.plot([np.min(h["heldout"]), np.max(h["heldout"])], [yi, yi], color=c, lw=2)
    ax.axvline(0, color="k", lw=1)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_yticks(y); ax.set_yticklabels([f"{r['name']}  [{n_td(r)}]" for r in recs], fontsize=9)
    ax.set_xlabel("NLL $-$ NLL(truth) on the same stars [nats]  (left of 0 = better than the truth)")
    ax.plot([], [], "o", mfc="none", mec="k", label="on the stars it was fitted to")
    ax.plot([], [], "o", color="k", label="on 3 NEW data sets (mean, range)")
    ax.legend(loc="lower right")
    fig.suptitle(fig_name + "\n[n] = parameters of the time-dependent part;  grey = references, blue = static, "
                 "red = static + time-dependent", fontsize=12, fontweight="bold")
    plt.show()
    return fig


def plot_alias(res, fig_name):
    """NLL of one 5-Myr pulse against its time t_s (kick fitted) on all stars of 3 data sets."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(19, 5), layout="constrained")
    for i, (s, sc) in enumerate(sorted(res.items())):
        ax[0].plot(sc[:, 0], sc[:, 2] - sc[:, 2].min(), "-o", ms=3, color=f"C{i}", label=f"data seed {s}")
        ax[1].plot(sc[:, 0], sc[:, 1], "-o", ms=3, color=f"C{i}")
    for a in ax:
        a.axvline(S.T_SAT, color="k", ls=":", lw=1.2)
        a.set_xlabel("time of the pulse $t_s$ [Myr]")
    ax[0].set_ylim(-0.5, 40); ax[0].set_ylabel(r"$\Delta$NLL (all 20000 stars)"); ax[0].legend()
    ax[0].set_title("how well a single pulse at time $t_s$ explains the stars (dotted = the truth)")
    ax[1].axhline(S.KICK, color="k", ls="--", lw=1, label="true kick")
    ax[1].set_ylabel("best kick at that $t_s$ [km/s]"); ax[1].legend()
    ax[1].set_title("the best kick flips sign every half vertical period (~45 Myr)")
    fig.suptitle(fig_name, fontsize=14, fontweight="bold")
    plt.show()
    return fig


# ---- 10. the number of parameters of the time-dependent potential --------------------------------
def _arch(r):
    return {"nn": "NN(z,t)", "nnu": "uniform-force NN a(t)", "pulse": "one pulse", "static": "static",
            "sat": "true satellite"}[r["pot"]]


def ladder_records(fits, variants):
    """The Gaussian-f0 fits ordered as a ladder in the number of time-dependent parameters: the
    static fit, the true satellite, the pulse, then each NN architecture by size (the 96-parameter
    NN(z,t) is the fit of sections 6-11)."""
    g = [r for r in fits if r["f0"] == "gauss" and r.get("start") != "satellite"]
    recs = [r for r in g if r["pot"] in ("static", "sat")] + list(variants) + [r for r in g if r["pot"] == "nn"]
    key = {"sat": 0, "static": 1, "pulse": 2, "nnu": 3, "nn": 4}
    return sorted(recs, key=lambda r: (key[r["pot"]], n_td(r)))


def ladder_table(recs, ev_by_name, ho):
    """One row per fit of the ladder: the NLL against the truth (fitted / new stars), the potential
    in sigma, the distribution tests, and what the time-dependent part does at the satellite's time."""
    import pandas as pd
    rows = []
    for r in recs:
        e, h, pt = ev_by_name[r["name"]], ho[r["name"]], S.potential_test(r)
        t, F = S.force_history(S.TDPot.of(r))
        kick = S.impulse(t, F, S.T_SAT)[0] if r["pot"] != "static" else 0.0
        joint = ("n/a" if pt["sigma"] is None else f"{pt['sigma']:.1f}σ" + ("*" if pt.get("conditional") else ""))
        rows.append({"time-dependent potential": _arch(r), "params": n_td(r),
                     "NLL - truth: fitted stars": round(h["fit"], 1),
                     "NLL - truth: new stars (mean)": round(float(np.mean(h["heldout"])), 1),
                     "new stars (min..max)": f"{np.min(h['heldout']):.0f}..{np.max(h['heldout']):.0f}",
                     "A": round(r["A"], 4), "(A-1)/σ": None if pt["pull_A"] is None else round(pt["pull_A"], 1),
                     "h [pc]": round(r["h"], 1), "(h-250)/σ": None if pt["pull_h"] is None else round(pt["pull_h"], 1),
                     "POTENTIAL jointly": joint,
                     "f0 vs truth": f"{e['acc']['f0']['sigma']:.1f}σ", "f(t_obs) vs truth": f"{e['acc']['f']['sigma']:.1f}σ",
                     "f(t_obs) vs DATA": f"{e['gof']['sigma']:.1f}σ", "df/dt vs truth": f"{e['acc']['dfdt']['sigma']:.1f}σ",
                     "kick at t_sat ±15 Myr [km/s]": round(float(kick), 2)})
    return pd.DataFrame(rows)


def plot_ladder(recs, ev_by_name, ho, fig_name):
    """Against the number of time-dependent parameters: (1) NLL - truth on the fitted and on new stars,
    (2) the potential's joint n-sigma, (3) the f0 test, (4) the kick delivered at the satellite's time.
    The static fit and the true satellite (0 parameters) are horizontal lines."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(25, 5.6), layout="constrained")
    style = {"nn": ("C3", "o", "NN(z,t)"), "nnu": ("C0", "s", "uniform-force NN a(t)"), "pulse": ("C2", "*", "one pulse")}
    ref = {"static": ("0.45", "--", "static (0)"), "sat": ("k", ":", "true satellite (0)")}

    def vals(r):
        e, h, pt = ev_by_name[r["name"]], ho[r["name"]], S.potential_test(r)
        t, F = S.force_history(S.TDPot.of(r))
        return dict(fit=h["fit"], new=np.mean(h["heldout"]), lo=np.min(h["heldout"]), hi=np.max(h["heldout"]),
                    pot=pt["sigma"], cond=pt.get("conditional", False), f0=e["acc"]["f0"]["sigma"],
                    kick=0.0 if r["pot"] == "static" else S.impulse(t, F, S.T_SAT)[0])
    for pot, (c, ls, lab) in ref.items():
        for r in recs:
            if r["pot"] == pot:
                v = vals(r)
                ax[0].axhline(v["new"], color=c, ls=ls, lw=1.2, label=lab + ": new stars")
                if v["pot"] is not None:
                    ax[1].axhline(v["pot"], color=c, ls=ls, lw=1.2, label=lab)
                ax[2].axhline(v["f0"], color=c, ls=ls, lw=1.2, label=lab)
                ax[3].axhline(v["kick"], color=c, ls=ls, lw=1.2, label=lab)
    for pot, (c, m, lab) in style.items():
        rr = [r for r in recs if r["pot"] == pot]
        if not rr:
            continue
        k = np.array([n_td(r) for r in rr]); V = [vals(r) for r in rr]
        ax[0].plot(k, [v["fit"] for v in V], m + "--", color=c, mfc="none", ms=9, lw=1, label=f"{lab}: fitted stars")
        ax[0].errorbar(k, [v["new"] for v in V], yerr=[[v["new"] - v["lo"] for v in V], [v["hi"] - v["new"] for v in V]],
                       fmt=m + "-", color=c, ms=9, lw=1.6, capsize=3, label=f"{lab}: new stars")
        for kk, v in zip(k, V):
            if v["pot"] is not None:
                ax[1].plot(kk, v["pot"], m, color=c, ms=10, mfc="none" if v["cond"] else c)
        ax[1].plot([], [], m, color=c, label=lab)
        ax[2].plot(k, [v["f0"] for v in V], m + "-", color=c, ms=9, label=lab)
        ax[3].plot(k, [v["kick"] for v in V], m + "-", color=c, ms=9, label=lab)
    kk = np.geomspace(2, 120, 50)
    ax[0].plot(kk, -kk / 2, color="0.6", lw=1, label="$-k/2$: what fitting noise alone gains")
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_yscale("symlog", linthresh=10)
    ax[0].set_ylabel("NLL $-$ NLL(truth) [nats]"); ax[0].set_title("fit to the stars: fitted (open) vs NEW (filled)")
    ax[1].set_yscale("log"); ax[1].axhline(2, color="0.3", ls=":"); ax[1].axhline(3, color="0.3", ls="--")
    ax[1].set_ylabel("joint n-σ of the truth"); ax[1].set_title("potential $(A,h)$ (open = σ with the NN fixed)")
    ax[2].axhline(2, color="0.3", ls=":"); ax[2].axhline(3, color="0.3", ls="--")
    ax[2].set_ylabel("n-σ"); ax[2].set_title("$f_0$ vs truth (EMD)")
    ax[3].axhline(S.impulse(*S.force_history(S.TDPot(1.0, 250.0, sat=True)), S.T_SAT)[0], color="C1", lw=2, alpha=0.5,
                  label="the satellite")
    ax[3].set_ylabel("kick within ±15 Myr of $t_{\\rm sat}$ at $z=0$ [km/s]")
    ax[3].set_title("does it kick at the satellite's time?")
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("parameters of the time-dependent potential")
        a.legend(fontsize=7)
    fig.suptitle(fig_name, fontsize=14, fontweight="bold")
    plt.show()
    return fig
