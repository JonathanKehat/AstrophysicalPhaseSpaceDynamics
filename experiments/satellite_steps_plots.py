"""Tables and figures of the step-by-step notebook (experiments/satellite_steps.py)."""
import math

import numpy as np
import torch

from experiments import common as C
from experiments import satellite_nn as S
from experiments import satellite_nn_plots as SP
from experiments import satellite_steps as ST


def _kick(r):
    """Velocity change [km/s] delivered at z = 0 within +-15 Myr of the satellite's time (time-mean force
    removed, satellite_nn.impulse)."""
    if r["pot"] == "static":
        return 0.0
    t, F = S.force_history(S.TDPot.of(r))
    return float(S.impulse(t, F, S.T_SAT)[0])


TRUE_KICK = float(S.impulse(*S.force_history(S.TDPot(S.A_TRUE, S.H_TRUE, sat=True)), S.T_SAT)[0])


def _largest(r):
    """'kick @ time': the 30-Myr window with the largest velocity change at z = 0 (satellite_nn.largest_impulse)."""
    if r["pot"] == "static":
        return ""
    tk, dk = S.largest_impulse(*S.force_history(S.TDPot.of(r)))
    return f"{dk:+.2f} @ {tk:.0f} Myr"


# ---- the fits, one row each -----------------------------------------------------------------------------
GROUPS = ({
    "known": ["1", "3a NF8", "3a NF16"],
    "check": ["2-check H=1", "2-check H=2", "2-check H=4", "2-check H=8", "3b-check NF8", "3b-check NF16"],
    "blind": ["2-blind H=1", "2-blind H=2", "2-blind H=4", "2-blind H=8", "3b-blind NF8", "3b-blind NF16"]}
    if S.SAT_IN_DATA else {                         # cases "static" / "shifted": no satellite
    # the true f0 family, then NF with more parameters, each + the smallest NN; then the larger NN the same way;
    # then the static fits
    "main": [f"2 H={ST.NN_SIZES[0]}"] + [ST.nf_key(k, ST.NN_SIZES[0]) for k in ST.NF_SIZES],
    "nn": [x for h in ST.NN_SIZES[1:] for x in [f"2 H={h}"] + [ST.nf_key(k, h) for k in ST.NF_SIZES]],
    "static": ["1", "3a NF8", "3a NF16"]})
GROUP_NAMES = ({"known": "satellite known", "check": "NN started at the satellite", "blind": "NN blind"}
               if S.SAT_IN_DATA else {"main": f"static + NN(z,t), {4 * ST.NN_SIZES[0]} weights",
                                      "nn": "static + larger NN(z,t)", "static": "static potential, no NN"})


def _rec(res, k):
    """Fit `k` of a data set; if it was also refitted from the linear-f0 fit's NN (k + ST.FROM_NN), the
    lower NLL of the two starts."""
    r, r2 = res.get("1b" if k == "1" else k), res.get(k + ST.FROM_NN)
    return r2 if r is None or (r2 is not None and r2["nll"] < r["nll"]) else r


def label(r):
    """'Gaussian f0 (4 p) + NN 8 weights (blind)'-style name of a fit (fit_formula() gives the f0 written out)."""
    f0 = {"gauss": "Gaussian f0 (4 p)",
          "mix": f"{S.K_TRUE}-Gaussian f0 ({3 * S.K_TRUE + 1} p)" if S.K_TRUE > 1 else "Gaussian f0 (4 p)",
          "iso": "isothermal f0 of the fitted potential (3 p)"}.get(r["f0"], f"normalizing flow f0 ({r['f0']} p)")
    if str(r["f0"]).startswith("EQ"):                   # experiments/eqdisc_f0.py
        f0 = f"f0(E): {_eq_name(r)} ({r['n_f0']} p)"
    if r["pot"] == "sat":
        return f"{f0} + the TRUE satellite"
    if r["pot"] == "static":
        return f"{f0} + static potential"
    k = r.get("key", "")
    start = (" — started at the satellite" if "check" in k else " — blind" if "blind" in k else
             " — NN started at the analytic fit's NN" if ST.FROM_NN in k else "")
    return f"{f0} + NN(z,t) {4 * r['n_hidden']} weights{start}"


def _eq_name(r):
    """'Gaussian' / 'K=8 energy splines, harmonic ψ' / 'K=8 energy + 4 ψ splines' of an f0(E) record."""
    if r["K"] == 0 and r["n_psi"] == 0:
        return "Gaussian"
    return (f"K={r['K']} energy + {r['n_psi']} ψ splines" if r["n_psi"]
            else f"K={r['K']} energy splines, harmonic ψ")


def fit_formula(r):
    """The fitted f0 written out (mathtext lines), for the figure headers."""
    if "formula" in r:                                  # a model outside satellite_nn (experiments/overfit_flows.py)
        return list(r["formula"])
    f = r["f0"]
    if f == "gauss" or (f == "mix" and S.K_TRUE == 1) or (str(f).startswith("EQ") and r["K"] == 0 and r["n_psi"] == 0):
        return [r"$f_{\rm fit}\propto\exp[-(z-m_z)^2/2\sigma_z^2-(w-m_w)^2/2\sigma_w^2]$   (Gaussian, 4 parameters)"]
    if f == "mix":
        return [rf"$f_{{\rm fit}}=\sum_{{k=1}}^{{{S.K_TRUE}}}p_k\,\mathcal{{N}}(z;m_z,\sigma_{{z,k}})\,\mathcal{{N}}(w;m_w,\sigma_{{w,k}})$"
                f"   ({3 * S.K_TRUE + 1} parameters)"]
    if f == "iso":
        return [r"$f_{\rm fit}\propto\exp\{-[(w-m_w)^2/2+\Phi(z-m_z)]/\sigma^2\}$, $\Phi$ = the fitted potential   (3 parameters)"]
    if f == "true":
        return [r"$f_{\rm fit}$ = the true $f_0$ (fixed)"]
    if str(f).startswith("EQ"):
        K, n = r["K"], r["n_psi"]
        g = rf"$f_{{\rm fit}}\propto\exp[-E/\sigma^2+\sum_{{k=1}}^{{{K}}}\theta_k B_k(\sqrt{{2E}})]$"
        if not n:
            return [g + r",   $E=(w-m_w)^2/2+\nu^2(z-m_z)^2/2$" + f"   ({r['n_f0']} parameters)"]
        return [g + r",   $E=(w-m_w)^2/2+\psi(z-m_z)$",
                rf"$\psi''=\nu^2[1+\sum_{{j=1}}^{{{n}}}a_j(B_j(z)-B_j(0))]$" + f"   ($B$ = cubic B-splines; {r['n_f0']} parameters)"]
    return [rf"$f_{{\rm fit}}(z,w)=\mathcal{{N}}(T(z,w))\,|\det\partial T|$, $T$ = {(int(f) - 4) // 4} RealNVP coupling{'s' if int(f) > 8 else ''} $\circ$ affine map"
            f"   (normalizing flow, {f} parameters)"]


def potential_formula(r):
    """The fitted potential: the static model (the same for every fit) + the time-dependent part."""
    from experiments import cosh_dm as D
    dm = (r"\ln\cosh(z/h_{\rm dm})" if D.DM_FORM == "lncosh" else r"[\cosh(z/h_{\rm dm})-1]")
    static = r"potential: static $\Phi_0(z)=\Phi_{\rm baryons}(z)+4\pi G\rho_{\rm dm}h_{\rm dm}^2" + dm + "$"
    td = {"static": "none", "sat": "the true satellite (given)",
          "nn": rf"$\Phi_{{\rm NN}}(z,t)=0.1\,\Phi_0\tanh S(z,t)$, {4 * r.get('n_hidden', 0)} weights"
                + (" (bounded: no feature narrower than 30 pc, 2.5 Myr)" if r.get("nn_bounds") else " (unbounded weights)"),
          "nnu": "a uniform force $a(t)$ from an NN", "pulse": "one pulse of uniform force"}.get(r["pot"], r["pot"])
    return f"{static}   +   time-dependent: {td}"


def _cov(r):
    """The (ln A, ln h) covariance potential_test uses (marginal, else NN held fixed)."""
    C = r.get("cov")
    if C is None or not np.all(np.isfinite(C)):
        C = r.get("cov_cond")
    return None if C is None or not np.all(np.isfinite(C)) else np.asarray(C)


def rho_h(r):
    """(rho_dm, h) of a fit and their covariance (the fit parameter A = rho_dm / 0.01, satellite_nn.SCALE "rho")."""
    m = np.array([S.RHO_DM * r["A"], r["h"]])
    C = _cov(r)
    return m, (None if C is None else np.diag(m) @ C @ np.diag(m))


def _contrast(fmap, grid):
    """(f - its mean over pixels of the same energy w^2/2 + Phi_0,true(z)) / that mean: the spiral.  Only the
    energies whose whole shell lies inside the map window (NaN outside)."""
    E = 0.5 * grid.W.ravel() ** 2 + S.phi_static(grid.Z.ravel())
    e_max = min(float(S.phi_static(min(-grid.zg[0], grid.zg[-1]))), 0.5 * min(-grid.wg[0], grid.wg[-1]) ** 2)
    ok = E <= e_max
    edges = np.quantile(E[ok], np.linspace(0, 1, 31))
    k = np.clip(np.searchsorted(edges, E, side="right") - 1, 0, 29)
    mean = np.bincount(k[ok], fmap[ok], 30) / np.bincount(k[ok], None, 30)
    out = np.where(ok, fmap / mean[k] - 1, np.nan)
    return out.reshape(grid.shape)


def plot_fits(keys, runs, grid, truth, fig_name, main=3):
    """One row per fit (data set `main`):
    (1) f0 at t = 0, fit (red) on truth (black);  (2) the phase space today: the fit's spiral (colour) and the
    true spiral (black contours);  (3) df/dt today, fit (colour) and truth (contours);  (4) the static
    potential, fit - truth with +-1 sigma;  (5) the time-dependent potential: its force at z = 0 and 600 pc
    against time, the true satellite dotted;  (6) rho_dm and h with their 1-sigma ellipse on every data set
    of `runs` (`main` red)."""
    import matplotlib.pyplot as plt
    res, evs = runs[main]
    n = len(keys)
    fig = plt.figure(figsize=(33, 6.0 * n), layout="constrained")
    rows = np.atleast_1d(fig.subfigures(n, 1))
    ext = (grid.zg[0], grid.zg[-1], grid.wg[0], grid.wg[-1])
    f0t = np.asarray(truth["f0"]).reshape(grid.shape)
    lev0 = f0t.max() * np.array([0.05, 0.2, 0.4, 0.6, 0.8, 0.95])
    dt = _contrast(np.asarray(truth["f"]), grid)
    vd = float(np.nanpercentile(np.abs(dt), 99.0))
    gt = np.asarray(truth["dfdt"]).reshape(grid.shape)
    vg = float(np.abs(gt).max())
    tt = np.linspace(0, S.T_OBS, 1601)
    _, Fs = S.force_history(S.TDPot(S.A_TRUE, S.H_TRUE, sat=True), (0.0,), tt)
    zz = np.linspace(0, S.Z_EDGE, 300)
    ptrue = S.phi_static(zz)
    cols = {main: "C3", **{s: c for s, c in zip([s for s in runs if s != main], ("C0", "C2", "C4"))}}
    for i, k in enumerate(keys):
        r = _rec(res, k)
        e, pt = evs[r["key"]], S.potential_test(r)
        a = rows[i].subplots(1, 6)
        rows[i].suptitle(f"({i + 1})  {label(r)}", fontsize=15, fontweight="bold", x=0.005, ha="left")
        if i % 2:
            rows[i].set_facecolor("0.96")
        star = "*" if pt.get("conditional") else ""
        # (1) f0
        a[0].contour(grid.zg, grid.wg, f0t, levels=lev0, colors="k", linewidths=1.2)
        a[0].contour(grid.zg, grid.wg, np.asarray(e["maps"]["f0"]).reshape(grid.shape), levels=lev0, colors="C3",
                     linewidths=1.3, linestyles="--")
        a[0].set_title(f"$f_0$ at t = 0 (red dashed = fit, black = truth)\nvs truth (EMD) {e['acc']['f0']['sigma']:.1f}σ",
                       fontsize=11)
        # (2) the spiral today
        im2 = a[1].imshow(_contrast(np.asarray(e["maps"]["f"]), grid), origin="lower", extent=ext, aspect="auto",
                          cmap="RdBu_r", vmin=-vd, vmax=vd)
        a[1].contour(grid.zg, grid.wg, dt, levels=[0.5 * vd], colors="k", linewidths=0.8)
        rows[i].colorbar(im2, ax=a[1], fraction=0.05, pad=0.01)
        a[1].set_title(f"phase space today: fitted spiral (colour), true crests (black)\n"
                       f"$f(t_{{\\rm obs}})$ vs truth {e['acc']['f']['sigma']:.1f}σ,  vs DATA {e['gof']['sigma']:.1f}σ",
                       fontsize=11)
        # (3) df/dt
        im3 = a[2].imshow(np.asarray(e["maps"]["dfdt"]).reshape(grid.shape), origin="lower", extent=ext, aspect="auto",
                          cmap="PuOr_r", vmin=-vg, vmax=vg)
        a[2].contour(grid.zg, grid.wg, gt, levels=[-0.5 * vg, 0.5 * vg], colors="k", linewidths=0.8,
                     linestyles=["--", "-"])
        rows[i].colorbar(im3, ax=a[2], fraction=0.05, pad=0.01)
        a[2].set_title(f"$\\partial f/\\partial t$ today: fit (colour), truth (black)\nvs truth (KR) "
                       f"{e['acc']['dfdt']['sigma']:.1f}σ", fontsize=11)
        for j in (0, 1, 2):
            a[j].set_xlabel("$z$ [pc]"); a[j].set_ylabel("$w$ [km/s]")
        # (4) the static potential
        pf = S.phi_static(zz, r["A"], r["h"])
        a[3].axhline(0, color="k", ls="--", lw=1.2, label="truth")
        a[3].plot(zz, pf - ptrue, "C3", lw=2, label=r"fit $-$ truth")
        C = _cov(r)
        if C is not None:
            eps = 1e-4
            J = np.c_[(S.phi_static(zz, r["A"] * math.exp(eps), r["h"]) - pf) / eps,
                      (S.phi_static(zz, r["A"], r["h"] * math.exp(eps)) - pf) / eps]
            sg = np.sqrt(np.einsum("ia,ab,ib->i", J, C, J))
            a[3].fill_between(zz, pf - ptrue - sg, pf - ptrue + sg, color="C3", alpha=0.25, label="±1σ")
        a[3].set_xlabel("$z$ [pc]"); a[3].set_ylabel(r"$\Phi_0(z;\rho_{\rm dm},h)-\Phi_{0,\rm true}$ [(km/s)$^2$]")
        js = "n/a (no finite error)" if pt["sigma"] is None else f"{pt['sigma']:.1f}σ{star}"
        a[3].set_title(f"static potential\n(ρ_dm, h) jointly: {js}", fontsize=11)
        a[3].legend(fontsize=9, loc="upper left")
        # (5) the time-dependent potential
        a[4].plot(tt, Fs[0], "k:", lw=2, label="true satellite")
        if r["pot"] != "sat":
            _, F = S.force_history(S.TDPot.of(r), (0.0, 600.0), tt)
            a[4].plot(tt, F[0], "C3", lw=1.4, label="fit, z = 0")
            a[4].plot(tt, F[1], "C1", lw=1.0, label="fit, z = 600 pc")
            what = f"largest kick {_largest(r)}"
        else:
            what = "the true satellite, given"
        a[4].axhline(0, color="0.6", lw=0.8)
        a[4].set_ylim(-0.55, 0.55)
        a[4].set_xlabel("t [Myr]"); a[4].set_ylabel(r"$\partial_z\Phi_{\rm td}$ [km/s per Myr]")
        a[4].set_title(f"time-dependent potential: its force\n{what}  (truth {TRUE_KICK:+.2f} @ 300 Myr)", fontsize=11)
        a[4].legend(fontsize=9, loc="upper left")
        # (6) rho_dm and h on every data set
        tline = []
        for s, (res_s, _) in runs.items():
            rs = _rec(res_s, k)
            if rs is None:
                continue
            m, Cm = rho_h(rs)
            a[5].plot(*m, "o", color=cols[s], ms=7)
            if Cm is None:
                a[5].plot([], [], "o", color=cols[s], label=f"data set {s}")
                tline.append(f"set {s}: ρ = {m[0]:.5f}, h = {m[1]:.1f} (no finite error)")
            else:
                wv, V = np.linalg.eigh(Cm)
                th = np.linspace(0, 2 * np.pi, 100)
                el = V @ (np.sqrt(wv)[:, None] * np.vstack([np.cos(th), np.sin(th)]))
                a[5].plot(m[0] + el[0], m[1] + el[1], color=cols[s], lw=1.6, label=f"data set {s}")
                ps = S.potential_test(rs)
                sr, sh = math.sqrt(Cm[0, 0]), math.sqrt(Cm[1, 1])
                tline.append(f"set {s}: ρ = {m[0]:.5f} ({(m[0] - S.RHO_DM) / sr:+.1f}σ), "
                             f"h = {m[1]:.1f} ({(m[1] - S.H_TRUE) / sh:+.1f}σ){'*' if ps.get('conditional') else ''}")
        a[5].plot(S.RHO_DM, S.H_TRUE, "k+", ms=18, mew=2.5, label="truth")
        a[5].ticklabel_format(axis="x", style="plain", useOffset=False)
        a[5].set_xlabel(r"$\rho_{\rm dm}$ [M$_\odot$/pc$^3$]"); a[5].set_ylabel(r"$h_{\rm dm}$ [pc]")
        a[5].set_title("\n".join(tline), fontsize=10)
        a[5].legend(fontsize=8, loc="lower right")
    fig.suptitle(fig_name, fontsize=17, fontweight="bold")
    plt.show()
    return fig


def summary(runs, keys):
    """Every fit on every data set: rho_dm and h (pulls), the potential jointly, the EMD tests, the kick and
    the NLL on new stars."""
    import pandas as pd
    rows = []
    for k in keys:
        r0 = next(_rec(res, k) for res, _ in runs.values() if _rec(res, k) is not None)
        row = {("fit", ""): label(r0)}
        for s, (res, evs) in runs.items():
            r = _rec(res, k)
            if r is None:
                continue
            e, pt = evs[r["key"]], S.potential_test(r)
            m, Cm = rho_h(r)
            star = "*" if pt.get("conditional") else ""
            if Cm is not None:
                row[("ρ_dm: (fit-true)/σ", f"set {s}")] = f"{(m[0] - S.RHO_DM) / math.sqrt(Cm[0, 0]):+.1f}{star}"
                row[("h_dm: (fit-true)/σ", f"set {s}")] = f"{(m[1] - S.H_TRUE) / math.sqrt(Cm[1, 1]):+.1f}{star}"
            row[("potential jointly", f"set {s}")] = "n/a" if pt["sigma"] is None else f"{pt['sigma']:.1f}σ{star}"
            row[("f0 vs truth", f"set {s}")] = f"{e['acc']['f0']['sigma']:.1f}σ"
            row[("f today vs truth", f"set {s}")] = f"{e['acc']['f']['sigma']:.1f}σ"
            row[("f today vs DATA", f"set {s}")] = f"{e['gof']['sigma']:.1f}σ"
            row[("df/dt vs truth", f"set {s}")] = f"{e['acc']['dfdt']['sigma']:.1f}σ"
            row[("largest kick", f"set {s}")] = _largest(r) if r["pot"] != "sat" else "given"
            row[("NLL-truth, new stars", f"set {s}")] = round(float(np.mean(r["heldout"])), 1)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df.set_index(("fit", ""))


# ---- what an EMD value means --------------------------------------------------------------------------
def emd_calibration(grid, ref):
    """The f0 EMD test applied to KNOWN errors: the true f0 against the same Gaussian with one number
    changed, on the test grid, with its p-value against the reference refits.  Also the EMD at which the
    test reads 1, 2, 3, 5 sigma (the log-normal model of the 30 reference distances)."""
    import pandas as pd
    from scipy.stats import norm
    from experiments import fit_tests as T

    def g(mz=0.0, sz=S.SIGMA_Z, mw=0.0, sw=S.SIGMA_W):
        return (np.exp(-0.5 * ((grid.Z - mz) / sz) ** 2 - 0.5 * ((grid.W - mw) / sw) ** 2) / (sz * sw)).ravel()
    f = g()
    rows = []
    for lab, h in (("sd of z0 +1 %", g(sz=1.01 * S.SIGMA_Z)), ("sd of z0 +2 %", g(sz=1.02 * S.SIGMA_Z)),
                   ("sd of z0 +5 %", g(sz=1.05 * S.SIGMA_Z)), ("sd of w0 +1 %", g(sw=1.01 * S.SIGMA_W)),
                   ("sd of w0 +5 %", g(sw=1.05 * S.SIGMA_W)), ("mean of z0 +2 pc", g(mz=2.0)),
                   ("mean of z0 +5 pc", g(mz=5.0)), ("mean of w0 +0.25 km/s", g(mw=0.25)),
                   ("mean of w0 +0.5 km/s", g(mw=0.5)), ("mean of w0 +1 km/s", g(mw=1.0)),
                   ("mean of w0 +4 km/s (the whole kick)", g(mw=4.0))):
        d = grid.emd(h, f)
        rows.append({"f0 = the true one with": lab, "EMD [sd units]": round(d, 4), "test result": T.fmt_p(T.ref_pvalue(d, ref["d_f0"]))})
    lr = np.log(ref["d_f0"])
    thr = {f"{n} σ": round(math.exp(lr.mean() + norm.isf(2 * norm.sf(n)) * lr.std(ddof=1)), 4) for n in (1, 2, 3, 5)}
    return pd.DataFrame(rows).set_index("f0 = the true one with"), thr


# ---- step 1 ---------------------------------------------------------------------------------------------
def plot_scan(scan, rec, fig_name):
    """The true model's NLL on the (A, h) grid (all stars): the comb in A, its local minima, the fit."""
    import matplotlib.pyplot as plt
    G = scan["nll"] - scan["nll"].min()
    fig, ax = plt.subplots(1, 2, figsize=(19, 6), layout="constrained")
    im = ax[0].imshow(np.minimum(G, 300).T, origin="lower", aspect="auto", cmap="viridis",
                      extent=(scan["As"][0], scan["As"][-1], scan["hs"][0], scan["hs"][-1]))
    ax[0].contour(scan["As"], scan["hs"], G.T, levels=[2, 8, 18, 32, 50], colors="w", linewidths=0.6)
    for A, h, d in scan["minima"][:6]:
        ax[0].plot(A, h, "o", mfc="none", mec="w", ms=9)
        ax[0].text(A, h + 4, f"+{d:.0f}", color="w", fontsize=8, ha="center")
    ax[0].plot(S.A_TRUE, S.H_TRUE, "r+", ms=18, mew=2.5, label="truth (A = 1, h = 250)")
    ax[0].plot(rec["A"], rec["h"], "x", color="orange", ms=12, mew=2.5, label="the step-1 fit")
    ax[0].set_xlabel("A"); ax[0].set_ylabel("h [pc]"); ax[0].legend(loc="upper right")
    fig.colorbar(im, ax=ax[0], label=f"$\\Delta$NLL (all {scan['n_sub']} stars, clipped at 300)")
    ax[0].set_title("TRUE model: $\\Delta$NLL(A, h); circles = local minima of the grid (+$\\Delta$NLL)")
    ax[1].plot(scan["As"], scan["nll"].min(1) - scan["nll"].min(), "k-o", ms=3, label="lowest over h")
    ax[1].axvline(S.A_TRUE, color="r", lw=1, label="true A")
    ax[1].set_yscale("symlog", linthresh=10)
    ax[1].set_ylim(-0.5, None)
    ax[1].set_xlabel("A"); ax[1].set_ylabel(r"$\Delta$NLL"); ax[1].legend()
    ax[1].set_title("the comb in A: A rescales time, so each tooth winds the spiral a little further")
    fig.suptitle(fig_name, fontsize=15, fontweight="bold")
    plt.show()
    return fig


def starts_table(res):
    """Step 1b: the L-BFGS + Newton fits from the 3 deepest grid minima."""
    import pandas as pd
    nll_t = res["1b"]["nll"] - res["1b"]["nll_vs_truth"]
    return pd.DataFrame([{"start (A, h)": f"({s['start'][0]:.2f}, {s['start'][1]:.0f})", "fitted A": round(s["A"], 4),
                          "fitted h [pc]": round(s["h"], 2), "NLL - NLL(truth)": round(s["nll"] - nll_t, 2)}
                         for s in res["1b_starts"]]).set_index("start (A, h)")


def _f0_numbers(r):
    """(mu_z, sd_z, mu_w, sd_w) of the step-1 fit's linear f0 (its ML values at the fitted potential)."""
    return np.asarray(r["state"]["g0"], float)


def step1_table(rec, seedfits):
    """The six numbers of the step-1 fit against the truth.  sigma of A and h: the Hessian (validated in
    1c); sigma of the f0 numbers: their scatter over the 30 refits of 1c."""
    import pandas as pd
    pt = S.potential_test(rec)
    g = _f0_numbers(rec)
    G = np.array([_f0_numbers(r) for r in seedfits])
    sd = G.std(0, ddof=1)
    truth = (0.0, S.SIGMA_Z, 0.0, S.SIGMA_W)
    rows = [("A (scale of the whole potential)", S.A_TRUE, rec["A"], pt["sig_A"]),
            ("h (DM scale height) [pc]", S.H_TRUE, rec["h"], pt["sig_h"])]
    rows += [(n, t, v, s) for n, t, v, s in zip(("f0: mean of z0 [pc]", "f0: sd of z0 [pc]", "f0: mean of w0 [km/s]",
                                                 "f0: sd of w0 [km/s]"), truth, g, sd)]
    return pd.DataFrame([{"parameter": n, "true": round(t, 4), "fitted": round(v, 4), "sigma": round(s, 4),
                          "(fitted - true) / sigma": round((v - t) / s, 2)} for n, t, v, s in rows]).set_index("parameter")


def seeds_table(res, seedfits, truth_nll, ref, ev1=None):
    """Step 1c, every data set: the step-1 model's fit (A, h with sigma and pull, the joint n-sigma, the
    NLL against the truth's, the f0 EMD test, the 4 numbers of f0).  The f0 test of each of the 30 is
    against the OTHER 29 (leave one out).  Row 0 = the notebook's data set (seed 3, from the grid start)."""
    import pandas as pd
    from experiments import fit_tests as T
    d = np.asarray(ref["d_f0"], float)
    rows = []
    for i, r in enumerate([res["1b"]] + list(seedfits)):
        pt = S.potential_test(r)
        g = _f0_numbers(r)
        if i == 0:
            seed, dnll = 3, r["nll_vs_truth"]
            f0 = f"{ev1['acc']['f0']['sigma']:.1f}σ" if ev1 is not None else ""
        else:
            seed, dnll = int(r["seed"]), r["nll"] - truth_nll[int(r["seed"])]
            k = list(ref["seeds"]).index(seed)
            f0 = f"{T.ref_pvalue(d[k], np.delete(d, k))['sigma']:.1f}σ"
        rows.append({"data set (seed)": seed, "A": round(r["A"], 4), "σ_A": round(pt["sig_A"], 4),
                     "(A-1)/σ": round(pt["pull_A"], 2), "h [pc]": round(r["h"], 2), "σ_h": round(pt["sig_h"], 2),
                     "(h-250)/σ": round(pt["pull_h"], 2), "joint χ²": round(pt["chi2"], 2),
                     "POTENTIAL jointly": f"{pt['sigma']:.1f}σ", "NLL - NLL(truth)": round(dnll, 2), "f0 vs truth (EMD)": f0,
                     "mean z0": round(g[0], 2), "sd z0": round(g[1], 2), "mean w0": round(g[2], 3), "sd w0": round(g[3], 3)})
    return pd.DataFrame(rows).set_index("data set (seed)")


def plot_seeds(res, seedfits, fig_name):
    """Step 1c: the fitted (A, h) of every data set with its 1-sigma error ellipse, the truth, and the
    notebook's data set (seed 3) in red."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(17, 6.5), layout="constrained")
    t = np.linspace(0, 2 * np.pi, 100)
    for i, r in enumerate(list(seedfits) + [res["1b"]]):
        main = i == len(seedfits)
        C = np.asarray(r["cov"]) * np.outer([r["A"], r["h"]], [r["A"], r["h"]])      # (A, h) covariance
        w, V = np.linalg.eigh(C)
        e = V @ (np.sqrt(w)[:, None] * np.vstack([np.cos(t), np.sin(t)]))
        c = "C3" if main else "0.55"
        ax[0].plot(r["A"] + e[0], r["h"] + e[1], color=c, lw=2 if main else 0.8, alpha=1 if main else 0.6)
        ax[0].plot(r["A"], r["h"], "o", color=c, ms=7 if main else 4)
    ax[0].plot(S.A_TRUE, S.H_TRUE, "k+", ms=20, mew=2.5)
    ax[0].plot([], [], "o-", color="0.55", label="30 independent data sets: fit and 1σ ellipse")
    ax[0].plot([], [], "o-", color="C3", label="the notebook's data set (seed 3)")
    ax[0].plot([], [], "k+", ms=12, mew=2, label="truth")
    ax[0].set_xlabel("A"); ax[0].set_ylabel("h [pc]"); ax[0].legend(fontsize=9)
    ax[0].set_title("the true model fitted on 31 data sets")
    pts = [S.potential_test(r) for r in seedfits]
    s = np.array([p["sigma"] for p in pts])
    s3 = S.potential_test(res["1b"])["sigma"]
    ax[1].hist(s, bins=np.arange(0, 3.01, 0.25), color="0.6", label="30 data sets")
    ax[1].axvline(s3, color="C3", lw=2.5, label=f"seed 3: {s3:.1f}σ")
    from scipy import stats
    x = np.linspace(0, 3, 200)
    # n-sigma is defined from p, so for an unbiased fit with honest errors it is distributed as |N(0, 1)|
    ax[1].plot(x, 30 * 0.25 * 2 * stats.norm.pdf(x), "k--", label="expected for an unbiased fit, honest σ")
    ax[1].set_xlabel("potential (A, h): joint n-σ from the truth"); ax[1].set_ylabel("data sets")
    ax[1].legend(); ax[1].set_title("how far each fit is from the truth, jointly")
    fig.suptitle(fig_name, fontsize=15, fontweight="bold")
    plt.show()
    return fig


def plot_pulls(seedfits, fig_name):
    """Step 1c: the true model refitted on 30 independent data sets: pulls of A and h, their joint chi^2,
    and the f0 numbers."""
    import matplotlib.pyplot as plt
    from scipy import stats
    pt = [S.potential_test(r) for r in seedfits]
    pA, ph = np.array([p["pull_A"] for p in pt]), np.array([p["pull_h"] for p in pt])
    c2 = np.array([p["chi2"] for p in pt])
    G = np.array([_f0_numbers(r) for r in seedfits])
    fig, ax = plt.subplots(1, 4, figsize=(24, 5), layout="constrained")
    x = np.linspace(-4, 4, 200)
    for a, p, lab in ((ax[0], pA, "A"), (ax[1], ph, "h")):
        a.hist(p, bins=np.linspace(-4, 4, 17), density=True, color="0.6", label=f"30 data sets: mean {p.mean():+.2f}, sd {p.std(ddof=1):.2f}")
        a.plot(x, stats.norm.pdf(x), "k--", label="N(0, 1) = unbiased, honest σ")
        a.set_xlabel(f"({lab}$_{{\\rm fit}}$ $-$ {lab}$_{{\\rm true}}$) / σ$_{{\\rm Hessian}}$"); a.legend(fontsize=9)
        a.set_title(f"pull of {lab}")
    a = ax[2]
    a.hist(c2, bins=np.linspace(0, 12, 13), density=True, color="0.6", label=f"⟨χ²⟩ = {c2.mean():.2f}")
    xx = np.linspace(0, 12, 200)
    a.plot(xx, stats.chi2.pdf(xx, 2), "k--", label="χ² with 2 dof (mean 2)")
    a.set_xlabel("joint χ² of the truth, (A, h)"); a.legend(); a.set_title("A and h jointly")
    a = ax[3]
    for k, (t, lab, c) in enumerate(((S.SIGMA_Z, "sd of $z_0$", "C0"), (S.SIGMA_W, "sd of $w_0$", "C3"))):
        v = G[:, 1 + 2 * k] / t - 1
        a.plot(np.full(len(v), k) + np.random.default_rng(k).uniform(-0.12, 0.12, len(v)), 100 * v, "o", color=c)
        a.errorbar(k + 0.3, 100 * v.mean(), 100 * v.std(ddof=1) / math.sqrt(len(v)), fmt="s", color="k", capsize=4)
    a.axhline(0, color="k", lw=1)
    a.set_xticks([0, 1]); a.set_xticklabels(["sd of $z_0$", "sd of $w_0$"])
    a.set_ylabel("fitted / true $-$ 1 [%]"); a.set_title("the linear f0: its two widths (black = mean ± error)")
    fig.suptitle(fig_name, fontsize=15, fontweight="bold")
    plt.show()
    return fig


# ---- steps 2 and 3 -------------------------------------------------------------------------------------
def _start(r):
    k = r.get("key", "")
    return "blind" if "blind" in k else ("from the satellite" if "check" in k else
                                         ("grid minimum" if k == "1" else "step-1 fit"))


def step_table(recs, evs, extra=()):
    """One row per fit: the start, the NLL against the truth (fitted and new stars), A and h in sigma, the
    potential jointly, the f0 EMD test, and the kick at the satellite's time.  `extra`: rows shown first
    for comparison (step-1 fit, ...).  The first row is the truth itself."""
    import pandas as pd
    rows = [{"fit": "truth (the model that made the data)", "start": "", "NLL - truth: fitted stars": 0.0,
             "NLL - truth: new stars (mean of 3)": 0.0, "A": S.A_TRUE, "(A-1)/σ": None, "h [pc]": S.H_TRUE,
             "(h-250)/σ": None, "POTENTIAL (A,h) jointly": "", "f0 vs truth (EMD)": "",
             "kick at 300±15 Myr [km/s]": round(TRUE_KICK, 2), "largest kick [km/s] @ time": f"{TRUE_KICK:+.2f} @ 300 Myr"}]
    for r in list(extra) + list(recs):
        e, pt = evs[r["key"]], S.potential_test(r)
        rows.append({"fit": r["name"], "start": _start(r),
                     "NLL - truth: fitted stars": round(r["nll_vs_truth"], 1),
                     "NLL - truth: new stars (mean of 3)": round(float(np.mean(r["heldout"])), 1),
                     "A": round(r["A"], 4), "(A-1)/σ": None if pt["pull_A"] is None else round(pt["pull_A"], 1),
                     "h [pc]": round(r["h"], 1), "(h-250)/σ": None if pt["pull_h"] is None else round(pt["pull_h"], 1),
                     "POTENTIAL (A,h) jointly": "n/a" if pt["sigma"] is None else
                     f"{pt['sigma']:.1f}σ" + ("*" if pt.get("conditional") else ""),
                     "f0 vs truth (EMD)": f"{e['acc']['f0']['sigma']:.1f}σ",
                     "kick at 300±15 Myr [km/s]": round(_kick(r), 2), "largest kick [km/s] @ time": _largest(r)})
    return pd.DataFrame(rows).set_index("fit")


def multi_table(runs, keys):
    """Every data set side by side: one row per fit (`keys`), for each data set in `runs` = {seed: (res,
    evs)} the potential (joint n-sigma), f0 vs truth (EMD n-sigma), the largest kick (size @ time) and the
    NLL against the truth on new stars."""
    import pandas as pd
    rec = lambda res, k: res.get("1b" if k == "1" else k)        # the step-1 fit is stored as "1b"
    rows = []
    for k in keys:
        row = {("fit", ""): next(rec(res, k)["name"] for res, _ in runs.values() if rec(res, k) is not None)}
        for seed, (res, evs) in runs.items():
            r = rec(res, k)
            if r is None:
                continue
            e, pt = evs[r["key"]], S.potential_test(r)
            row[("potential (A,h)", f"set {seed}")] = ("n/a" if pt["sigma"] is None else
                                                       f"{pt['sigma']:.1f}σ" + ("*" if pt.get("conditional") else ""))
            row[("f0 vs truth (EMD)", f"set {seed}")] = f"{e['acc']['f0']['sigma']:.1f}σ"
            row[("largest kick [km/s] @ time", f"set {seed}")] = _largest(r) if r["pot"] != "sat" else "the true satellite"
            row[("NLL - truth: new stars", f"set {seed}")] = round(float(np.mean(r["heldout"])), 1)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df.set_index(("fit", ""))


def verdict_table(res, pairs):
    """For each (blind key, check key): which ended lower on the fitted stars, and on new stars."""
    import pandas as pd
    rows = []
    for kb, kc in pairs:
        b, c = res[kb], res[kc]
        d = c["nll"] - b["nll"]
        dn = float(np.mean(c["heldout"]) - np.mean(b["heldout"]))
        rows.append({"model": b["name"].split(": ", 1)[1], "NLL(check) - NLL(blind): fitted stars": round(d, 2),
                     "same, new stars": round(dn, 2),
                     "verdict": ("CHECK lower: the blind optimiser MISSED the minimum" if d < -1.0 else
                                 "BLIND lower: the data prefer the blind solution" if d > 1.0 else
                                 "tie (< 1 nat): the data cannot choose")})
    return pd.DataFrame(rows).set_index("model")


def plot_forces(recs, fig_name, ncols=4):
    """The force of each fit's time-dependent potential at z = 0 / 300 / 600 pc against time (the true
    satellite dotted), and a zoom on 200-450 Myr."""
    import matplotlib.pyplot as plt
    n = len(recs)
    nr = -(-n // ncols)
    fig, ax = plt.subplots(nr, ncols, figsize=(6.2 * ncols, 4.4 * nr), layout="constrained", squeeze=False)
    t = np.linspace(0, S.T_OBS, 1601)
    for i, r in enumerate(recs):
        a = ax[i // ncols, i % ncols]
        SP._force_panel(a, S.TDPot.of(r), t, f"{r['name']}\nkick at 300±15 Myr: {_kick(r):+.2f} km/s "
                        f"(truth {TRUE_KICK:+.2f})")
    for j in range(n, nr * ncols):
        ax[j // ncols, j % ncols].axis("off")
    fig.suptitle(fig_name, fontsize=15, fontweight="bold")
    plt.show()
    return fig


def plot_vs_size(recs, evs, fig_name):
    """Step 2 against the number of NN weights: NLL - truth on the fitted and on new stars, the potential
    in sigma, the f0 test; blind (open) and check (filled)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(21, 5.2), layout="constrained")
    for start, mk, c in (("blind", "o", "C0"), ("check", "s", "C3")):
        rr = [r for r in recs if start in r["key"]]
        k = np.array([4 * r["n_hidden"] for r in rr])
        lab = "BLIND (from the static fit)" if start == "blind" else "CHECK (from the satellite)"
        ax[0].plot(k, [r["nll_vs_truth"] for r in rr], mk + "--", color=c, mfc="none", ms=9, label=lab + ": fitted stars")
        ax[0].plot(k, [np.mean(r["heldout"]) for r in rr], mk + "-", color=c, ms=9, label=lab + ": new stars")
        pts = [S.potential_test(r) for r in rr]
        ax[1].plot(k, [p["sigma"] if p["sigma"] is not None else np.nan for p in pts], mk + "-", color=c, ms=9, label=lab)
        ax[2].plot(k, [evs[r["key"]]["acc"]["f0"]["sigma"] for r in rr], mk + "-", color=c, ms=9, label=lab)
    ax[0].axhline(0, color="k", lw=1)
    ax[0].plot(k, -k / 2, "k:", lw=1, label="$-k/2$: what fitting noise gains")
    ax[0].set_ylabel("NLL $-$ NLL(truth) [nats]"); ax[0].set_title("likelihood against the truth (0 = the truth)")
    ax[1].set_ylabel("potential (A, h): joint n-σ"); ax[1].set_title("is the potential right?")
    ax[2].set_ylabel("$f_0$ vs truth: EMD n-σ"); ax[2].set_title("is $f_0$ right?")
    for a in ax[1:]:
        a.axhline(2, color="0.5", ls="--", lw=1); a.axhline(3, color="0.5", ls=":", lw=1)
    for a in ax:
        a.set_xscale("log", base=2); a.set_xticks([4, 8, 16, 32]); a.set_xticklabels(["4", "8", "16", "32"])
        a.set_xlabel("NN weights (4 per hidden unit)"); a.legend(fontsize=8)
    fig.suptitle(fig_name, fontsize=15, fontweight="bold")
    plt.show()
    return fig


# ---- the notebook in the layout of old_notebooks/NF_hdm_fit__gaussian.ipynb ------------------------------
#   the simulated data; one figure per fit; true vs fitted f0 in 2-D with the data; the results table and figure.
#   Every comparison of distributions is the EMD test (n-sigma), every parameter offset is in its own sigma.
ZW_WIDE = (np.linspace(-1300.0, 1300.0, 261), np.linspace(-90.0, 90.0, 181))   # grid of the 1-D marginals
if max(s for _, s in S.MIX) > 25.0:               # the wide two-width cases: 5 sd in z, 4.5 sd in w of the widest
    _sw = max(s for _, s in S.MIX)
    ZW_WIDE = (np.linspace(-5 * _sw / C.NU, 5 * _sw / C.NU, 401), np.linspace(-4.5 * _sw, 4.5 * _sw, 241))


def initial_stars(N, seed):
    """The stars at t = 0 of data set `seed` (the draw satellite_nn.make_data starts from)."""
    return S.initial_draw(N, seed)


def marginals(logf0, P):
    """1-D marginals in z and w of f0 (t = 0) and of f(t_obs) = f0(back-integrated point) on ZW_WIDE."""
    zg, wg = ZW_WIDE
    Z, W = np.meshgrid(zg, wg, indexing="ij")
    zt, wt = torch.tensor(Z.ravel()), torch.tensor(W.ravel())
    with torch.no_grad():
        f0 = torch.exp(logf0(zt, wt)).numpy().reshape(Z.shape)
        zb, wb = P.back(zt, wt)
        f = torch.exp(logf0(zb, wb)).numpy().reshape(Z.shape)
    dz, dw = zg[1] - zg[0], wg[1] - wg[0]
    out = {}
    for k, m in (("0", f0), ("obs", f)):
        out[f"z{k}"] = m.sum(1) * dw / (m.sum() * dz * dw)
        out[f"w{k}"] = m.sum(0) * dz / (m.sum() * dz * dw)
    return out


def truth_marginals():
    return marginals(S.true_logf0, S.TDPot(S.A_TRUE, S.H_TRUE, sat=S.SAT_IN_DATA))


def fit_marginals(r):
    return marginals(S.rec_logf0(r), S.TDPot.of(r))


def plot_sim_data(N, seed, fig_name, n_display=80000):
    """The simulated data: rows t = 0, 10 Myr after the satellite, t_obs; columns the phase-space density
    (true f0 contours in white at t = 0) and the relative over-density at fixed energy (the spiral)."""
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter
    t_kick = S.T_SAT + 10.0 if S.SAT_IN_DATA else 100.0
    mid = (f"t = {t_kick:.0f} Myr: 10 Myr after the satellite (kick −4 km/s at 300 Myr)" if S.SAT_IN_DATA else
           f"t = {t_kick:.0f} Myr" + (": the −4 km/s offset winding up" if S.MU_W else ""))
    first = ("t = 0: the double Gaussian" if S.K_TRUE == 1 else
             f"t = 0: {S.K_TRUE} Gaussians, σ_w = {', '.join(f'{s:.0f}' for _, s in S.MIX)} km/s")
    if S.CASE == "iso":
        first = f"t = 0: an isothermal of the true potential, σ_w = {S.ISO_S:.0f} km/s"
    first += f" (mean w = {S.MU_W:+.0f} km/s)" if S.MU_W else ""
    *_, snaps = S.make_data(N=n_display, seed=seed, snaps=(0.0, t_kick, S.T_OBS))   # with S.ERRORS the t_obs snapshot is the observed one
    fig, ax = plt.subplots(3, 2, figsize=(14, 17), layout="constrained")
    ze, we = np.linspace(-650, 650, 131), np.linspace(-45, 45, 91)
    if max(s for _, s in S.MIX) > 25.0:           # the wide two-width cases: 2.5 sd of the widest
        zm, wm = 2.5 * max(s for _, s in S.MIX) / C.NU, 2.5 * max(s for _, s in S.MIX)
        ze, we = np.linspace(-zm, zm, 131), np.linspace(-wm, wm, 91)
    for i, (t, lab) in enumerate(((0.0, first), (t_kick, mid),
                                  (S.T_OBS, f"t = {S.T_OBS:.0f} Myr: the snapshot = the data"
                                   + (" (observed with Gaia-like errors)" if S.ERRORS else "")))):
        z, w = snaps[t]
        H, _, _ = np.histogram2d(z, w, bins=[ze, we], density=True)
        H = gaussian_filter(H, 1.0)
        im = ax[i, 0].imshow(H.T, origin="lower", extent=(ze[0], ze[-1], we[0], we[-1]), aspect="auto", cmap="magma")
        fig.colorbar(im, ax=ax[i, 0], label="density")
        if t == 0.0:
            zc, wc = 0.5 * (ze[1:] + ze[:-1]), 0.5 * (we[1:] + we[:-1])
            Zc, Wc = np.meshgrid(zc, wc)
            with torch.no_grad():
                ft = torch.exp(S.true_logf0(torch.tensor(Zc), torch.tensor(Wc))).numpy()
            ft = ft / ft.max()
            ax[i, 0].contour(zc, wc, ft, levels=[0.1, 0.3, 0.5, 0.7, 0.9], colors="w", linewidths=0.8)
        ax[i, 0].set_title(f"{lab}\nphase-space density (mean w = {w.mean():+.2f} km/s)", fontsize=11)
        rel, ext = SP._rel_residual(z, w)
        im = ax[i, 1].imshow(rel.T, origin="lower", extent=ext, aspect="auto", cmap="RdBu_r", vmin=-0.3, vmax=0.3)
        fig.colorbar(im, ax=ax[i, 1], label="(density − mean at fixed energy) / mean")
        ax[i, 1].set_xlim(ze[0], ze[-1]); ax[i, 1].set_ylim(we[0], we[-1])
        ax[i, 1].set_title(f"{lab}\nrelative over-density at fixed energy: the spiral", fontsize=11)
        for a in ax[i]:
            a.set_xlabel("$z$ [pc]"); a.set_ylabel("$w$ [km/s]")
    fig.suptitle(fig_name, fontsize=14)
    plt.show()
    return fig


def _rho_h_parts(r, res):
    """[rho_dm, h_dm (sigma and pull from the fit's own Hessian), the truth's joint n-sigma with the fit's own
    sigma, with the true model's sigma on the same data set] of fit `r` on the data set of `res`."""
    m, C = rho_h(r)
    true_cov = f"truth {joint_true_cov(r, res):.1f}σ away with the true model's σ"
    if C is None:
        return [f"$\\rho_{{\\rm dm}}={m[0]:.5f}$ M$_\\odot$/pc$^3$", f"$h_{{\\rm dm}}={m[1]:.1f}$ pc",
                "no σ of its own (Hessian not positive-definite)", true_cov]
    pt = S.potential_test(r)
    sr, sh = math.sqrt(C[0, 0]), math.sqrt(C[1, 1])
    star = "*" if pt.get("conditional") else ""
    return [f"$\\rho_{{\\rm dm}}={m[0]:.5f}\\pm{sr:.5f}$ M$_\\odot$/pc$^3$ ({(m[0] - S.RHO_DM) / sr:+.1f}σ{star})",
            f"$h_{{\\rm dm}}={m[1]:.1f}\\pm{sh:.1f}$ pc ({(m[1] - S.H_TRUE) / sh:+.1f}σ{star})",
            f"truth {pt['sigma']:.1f}σ{star} away with the fit's own σ", true_cov]


def _emd_text(e):
    if "acc" not in e:                            # EMD tests not run (satellite_steps.fit_maps)
        return ""
    return (f"EMD test against the truth:  $f_0$ {e['acc']['f0']['sigma']:.1f}σ   |   $f(t_{{\\rm obs}})$ "
            f"{e['acc']['f']['sigma']:.1f}σ   |   $\\partial f/\\partial t$ {e['acc']['dfdt']['sigma']:.1f}σ"
            f"        EMD test against the DATA:  $f(t_{{\\rm obs}})$ {e['gof']['sigma']:.1f}σ")


def potential_maps(r, t=None):
    """Phi(z, t) - Phi_0,true(z) on (t, z) = (t grid, satellite_nn.ZGRID) for the truth and for fit `r`: the
    true one is the satellite's -a(t) z; the fitted one is the static error Phi_0,fit - Phi_0,true plus the
    fit's time-dependent part (its NN, or the satellite if given).  Returns t, z, true, fitted [(km/s)^2]."""
    t = np.linspace(0.0, S.T_OBS, 801) if t is None else t
    z = S.ZGRID
    true = -S.sat_accel(t)[:, None] * z[None, :] * float(S.SAT_IN_DATA)
    fit = (S.phi_static(z, r["A"], r["h"]) - S.phi_static(z))[None, :] * np.ones((len(t), 1))
    if r["pot"] == "sat":
        fit = fit + true
    elif r["pot"] in ("nn", "nnu", "pulse"):
        fit = fit + S.TDPot.of(r).phi_nn(t)
    return t, z, true, fit


def middle_set(runs, k):
    """The data set a figure of fit `k` shows: of the data sets it was made on, the one whose fitted rho_dm is the
    MEDIAN (USER 2026-11-25: rho_dm is the measurement, h_dm is a nuisance; before: the middle joint n-sigma)."""
    v = sorted((_rec(res, k)["A"], s) for s, (res, _) in runs.items() if _rec(res, k) is not None)
    return v[(len(v) - 1) // 2][1]


def shown_sets(outs, N):
    """{seed: (grid, true maps, stars at t = 0, stars at t_obs)} of the prepared data sets outs = {seed: out}."""
    return {s: (*ST.test_grid(o), initial_stars(N, s), (o["z_obs"], o["w_obs"])) for s, o in outs.items()}


def _which(runs, s, anchored=False):
    n = len(runs)
    if n <= 1:
        return f"data set {s}"
    if anchored:
        return (f"data set {s}: the SAME data set for every fit of this section — the one on which the static true "
                f"family's fitted ρ_dm is the median of its {n} ({' / '.join(map(str, runs))})")
    return (f"data set {s}: of the {n} this fit was made on ({' / '.join(map(str, runs))}) the one with the median "
            "fitted ρ_dm")


def shown_set(runs, k, main=None):
    """The data set a figure of fit `k` shows and whether it is the section's common one: `main` if given and the
    fit exists there (USER 2026-11-26: the true family and the flows on the SAME data set, the one the true family's
    figure shows), else the fit's own median-rho_dm data set (middle_set)."""
    if main is not None and main in runs and _rec(runs[main][0], k) is not None:
        return main, True
    return middle_set(runs, k), False


def plot_fit(k, runs, sets, mt, fig_name, n_show=4000, main=None):
    """One fit on one data set: `main` (the section's common data set, shown_set) or else the middle one of those
    it was made on (middle_set); sets = {seed: (grid, true maps, stars at t = 0, stars at t_obs)}.  Header: which
    data set, its rho_dm and h_dm with their sigma and pull, the EMD tests.  Row 1, t = 0: the z and w marginals
    of f0 (stars grey, truth black dashed, fit red) and f0 in 2-D (truth black, fit red dashed, over the stars);
    right: rho_dm - h_dm with the 1-sigma ellipse.  Row 2, t = t_obs: the same for f.  Row 3: the potential
    Phi(z, t) - Phi_0,true(z) as a heatmap in (t, z): TRUE (the satellite), FITTED (static error + time-dependent
    part), fitted - true (no satellite: _potential_row, with the baryons' potential on the right).  Row 4: TRUE,
    FITTED and fitted - true df/dt at t_obs (no satellite: on the right the dark-matter potential as ln cosh,
    true vs fitted rho_dm, h_dm)."""
    import matplotlib.pyplot as plt
    main, anchored = shown_set(runs, k, main)
    res, evs = runs[main]
    grid, truth, stars0, stars = sets[main]
    r = _rec(res, k)
    e = evs[r["key"]]
    mf = fit_marginals(r)
    zg, wg = ZW_WIDE
    ds = f"data set {main}"
    fig, ax = plt.subplot_mosaic([["z0", "w0", "f0", "rh"], ["zo", "wo", "fo", "rh"],
                                  ["pT", "pF", "pD", "pc"], ["gT", "gF", "gD", "gc"]],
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
        a.contour(grid.zg, grid.wg, np.asarray(e["maps"][kk]).reshape(grid.shape), levels=lev, colors="crimson",
                  linewidths=1.2, linestyles="--")
        a.set_xlim(grid.zg[0], grid.zg[-1]); a.set_ylim(grid.wg[0], grid.wg[-1])
        a.set_xlabel("$z$ [pc]"); a.set_ylabel("$w$ [km/s]")
        a.set_title(f"{tl}, {ds}: 2-D, true (black) vs fitted (red dashed)" + _emd_vs_truth(e, kk, "\n"), fontsize=12)
    ax["z0"].legend(fontsize=10)
    # rho_dm and h_dm with the 1-sigma ellipse
    a = ax["rh"]
    m, Cm = rho_h(r)
    a.plot(*m, "o", color="C3", ms=7, label=ds)
    th = np.linspace(0, 2 * np.pi, 100)

    def ellipse(C):
        wv, V = np.linalg.eigh(C)
        return V @ (np.sqrt(np.maximum(wv, 0.0))[:, None] * np.vstack([np.cos(th), np.sin(th)]))
    if Cm is not None:                     # (the dashed true-family ellipse of 2026-11-24/25 was removed: USER "confusing")
        el = ellipse(Cm)
        a.plot(m[0] + el[0], m[1] + el[1], color="C3", lw=1.5, label="1σ, the fit's own σ" + ("*" if S.potential_test(r).get("conditional") else ""))
    a.plot(S.RHO_DM, S.H_TRUE, "k+", ms=18, mew=2.5, label="truth")
    a.ticklabel_format(axis="x", style="plain", useOffset=False)
    a.xaxis.set_major_locator(plt.MaxNLocator(4))
    a.set_xlabel(r"$\rho_{\rm dm}$ [M$_\odot$/pc$^3$]"); a.set_ylabel(r"$h_{\rm dm}$ [pc]")
    star = "\n(* σ with the NN held fixed: a lower bound)" if Cm is not None and S.potential_test(r).get("conditional") else ""
    a.set_title(rf"$\rho_{{\rm dm}}$ and $h_{{\rm dm}}$ with the 1σ ellipse, {ds}{star}", fontsize=12)
    a.legend(fontsize=9)
    # the potential as a heatmap in (t, z)
    if not S.SAT_IN_DATA:
        _potential_row(fig, ax, r, ds)
    else:
        _satellite_row(fig, ax, r, ds)
    # df/dt
    ext = (grid.zg[0], grid.zg[-1], grid.wg[0], grid.wg[-1])
    gt = np.asarray(truth["dfdt"]).reshape(grid.shape)
    gf = np.asarray(e["maps"]["dfdt"]).reshape(grid.shape)
    v = float(np.abs(gt).max())
    for key, m, ttl in (("gT", gt, rf"TRUE $\partial f/\partial t$ at $t={S.T_OBS:.0f}$ Myr"),
                        ("gF", gf, rf"FITTED $\partial f/\partial t$, {ds}"),
                        ("gD", gf - gt, f"fitted − true, {ds}" + _emd_vs_truth(e, "dfdt", "   "))):
        im = ax[key].imshow(m, origin="lower", extent=ext, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v)
        ax[key].set_xlabel("$z$ [pc]"); ax[key].set_ylabel("$w$ [km/s]"); ax[key].set_title(ttl, fontsize=12)
    if S.SAT_IN_DATA:
        _side_colorbar(fig, ax["gc"], im, r"$\partial f/\partial t$ [per Myr]")
    else:                                      # ax["gc"] holds the dark-matter potential
        fig.colorbar(im, ax=[ax["gT"], ax["gF"], ax["gD"]], label=r"$\partial f/\partial t$ [per Myr]", fraction=0.03,
                     pad=0.01)
    head = [f"{fig_name}:  " + fit_formula(r)[0], *fit_formula(r)[1:], potential_formula(r),
            "shown: " + _which(runs, main, anchored),
            f"{ds}:  " + ",   ".join(_rho_h_parts(r, res)) + "   (truth 0.01000, 250 pc)",
            _emd_text(e), lnl_text(r)]
    if not S.SAT_IN_DATA:                      # USER 2026-12-10: the potential panel's title is chi2_red and nothing else
        ax["gc"].set_title(chi2_text(r, res, stars[0]), fontsize=11)
    fig.suptitle("\n".join(x for x in head if x), fontsize=16, fontweight="bold", linespacing=1.6)
    plt.show()
    return fig


def potential_chi2(r, res, z_obs):
    """The potential_metrics of fit `r` on the |z| range holding 95 % of the stars `z_obs` of its data set, with the
    static true family of the same data set (res["1b"]) as the yardstick; the total potential at t_obs for a fit
    with the NN, else the static one.  Returns (metrics without the _static / _total suffix, own sigma conditional?)."""
    from experiments import potential_metrics as PM
    y = res.get("1b")
    cy = None if y is None else _cov(y)
    m = PM.metrics(r, PM.z_range(z_obs), cov_yard=cy, yard=None if cy is None else (y["A"], y["h"]))
    sfx = "_total" if r["pot"] == "nn" else "_static"
    return {"z_max": m["z_max"], **{k[:-len(sfx)]: v for k, v in m.items() if k.endswith(sfx)}}, bool(S.potential_test(r).get("conditional"))


def chi2_pars(r):
    """The number of fitted parameters of the potential: rho_dm, h_dm (+ the NN's weights)."""
    return 2 + (4 * r.get("n_hidden", 0) if r["pot"] == "nn" else 0)


def chi2_both(r, res, z_obs):
    """potential_metrics.chi2_red_both of fit `r`: the reduced chi2 of its potential per grid height and per star."""
    from experiments import potential_metrics as PM
    y = res.get("1b")
    cy = None if y is None else _cov(y)
    z, p2 = PM.node_pull2(r, PM.z_range(z_obs), cov_yard=cy, yard=None if cy is None else (y["A"], y["h"]))
    return PM.chi2_red_both(z, p2, z_obs, chi2_pars(r))


def chi2_text(r, res, z_obs):
    """The title of plot_fit's dark-matter potential panel: the reduced chi2 of the fitted potential against the true
    one counted per grid height and per measured star (chi2_both); nothing else (USER 2026-12-10)."""
    from experiments import potential_metrics as PM
    return PM.chi2_title(chi2_both(r, res, z_obs), chi2_pars(r))


def chi2_table(runs, sets, keys):
    """One row per fit and data set: chi2 and reduced chi2 of the fitted potential against the true one."""
    import pandas as pd
    rows = []
    for k in keys:
        for s, (res, _) in runs.items():
            r = _rec(res, k)
            if r is None:
                continue
            m, cond = potential_chi2(r, res, sets[s][3][0])
            n, npar = m["n_nodes"], chi2_pars(r)
            own = np.isfinite(m["chi2"])
            bb = chi2_both(r, res, sets[s][3][0])
            rows.append({"fit": label(r), "data set": s, "|z| range [pc]": f"{m['z_max']:.0f}", "N heights": n, "p parameters": npar,
                         "χ² (own σ_Φ)": f"{m['chi2']:.0f}{'*' if cond else ''}" if own else "no σ",
                         "χ²_red per height = χ²/(N−p)": f"{m['chi2'] / (n - npar):.2f}" if own else "",
                         "χ² (true model's σ_Φ)": f"{m['chi2_yard']:.0f}", "χ²_red per height ": f"{m['chi2_yard'] / (n - npar):.2f}",
                         "N stars": bb["n_star"], "χ²_red per star (σ_Φ as in the figure)": f"{bb['red_star']:.2f}",
                         "Φ rel. RMS [%]": f"{100 * m['rel_rms']:.2f}", "K_z rel. RMS [%]": f"{100 * m['kz_rms']:.2f}"})
    return pd.DataFrame(rows).set_index(["fit", "data set"])


def _emd_vs_truth(e, kk, sep):
    """'<sep>EMD test vs truth 1.2σ', or '' if the EMD tests were not run."""
    return f"{sep}EMD test vs truth {e['acc'][kk]['sigma']:.1f}σ" if "acc" in e else ""


def _potential_row(fig, ax, r, ds):
    """Cases without a satellite (the true potential is static): heatmaps in (t, z) of the FITTED potential
    minus the true one (static error + the NN), of the fitted TIME-DEPENDENT potential Phi_NN alone, and of
    Phi_NN / Phi_0,fit (its share of the potential; the cap is +-ALPHA); right: the baryons' potential, and under
    it (row 4) the dark-matter part as ln cosh, true vs fitted rho_dm, h_dm; `ds` names the data set in the titles."""
    t, z, _, pf = potential_maps(r)
    nn = r["pot"] == "nn"
    pn = S.TDPot.of(r).phi_nn(t) if nn else np.zeros_like(pf)
    p0 = S.phi_static(z, r["A"], r["h"])[None, :]
    frac = np.divide(pn, p0, out=np.zeros_like(pn), where=p0 > 0)
    v = max(float(np.abs(pf).max()), float(np.abs(pn).max()), 1e-6)
    ext = (t[0], t[-1], z[0], z[-1])
    for key, m, vv, ttl, cl in (
            ("pT", pf, v, f"FITTED potential − TRUE potential, {ds}\n"
             "$\\Phi_{0,\\rm fit}(z)+\\Phi_{\\rm NN}(z,t)-\\Phi_{\\rm true}(z)$   "
             f"(ρ_dm, h_dm jointly {_joint(r)})", "[(km/s)$^2$]"),
            ("pF", pn, v, f"FITTED time-dependent potential $\\Phi_{{\\rm NN}}(z,t)$, {ds}\n" +
             (f"max |Φ_NN| = {np.abs(pn).max():.0f} (km/s)$^2$" if nn else "none in this fit"), "[(km/s)$^2$]"),
            ("pD", frac, S.ALPHA, f"$\\Phi_{{\\rm NN}}/\\Phi_{{0,\\rm fit}}$: its share of the potential, {ds}\n"
             f"(the cap is ±{100 * S.ALPHA:.0f} %; largest {100 * np.abs(frac).max():.1f} %)", "")):
        im = ax[key].imshow(m.T, origin="lower", extent=ext, aspect="auto", cmap="PuOr_r", vmin=-vv, vmax=vv,
                            interpolation="nearest")
        ax[key].set_xlabel("t [Myr]"); ax[key].set_ylabel("$z$ [pc]"); ax[key].set_title(ttl, fontsize=12)
        fig.colorbar(im, ax=ax[key], label=cl, fraction=0.05, pad=0.02)
    _baryon_potential_panel(ax["pc"])
    _dm_potential_panel(ax["gc"], r, ds)


def _baryon_potential_panel(a):
    """The baryons' potential alone (fixed in every fit: no fit to show)."""
    from experiments import cosh_dm as D
    z = S.ZGRID
    layers = ", ".join(f"({r:g}, {hh:g})" for r, hh in D._BARYONS)
    a.plot(z, S.phi_baryons(z), "k", lw=2.0, label=f"$(\\rho_i, h_i)$ = {layers}\n[M$_\\odot$/pc$^3$, pc]")
    a.set_xlabel("$z$ [pc]"); a.set_ylabel(r"$\Phi_{\rm baryons}(z)$ [(km/s)$^2$]")
    a.legend(fontsize=9, loc="upper center")
    a.set_title("the baryons' potential (fixed, not fitted)\n"
                r"$\Phi_{\rm baryons}=\sum_i 4\pi G\rho_i h_i^2\ln\cosh(z/h_i)$", fontsize=12)


def _dm_potential_panel(a, r, ds):
    """The dark-matter potential written as 4 pi G rho_dm h^2 ln cosh(z/h), with the true and with the fitted
    rho_dm, h (left axis), and fitted - true (right axis); `ds` names the data set in the title."""
    z = S.ZGRID
    p_t, p_f = S.phi_dm_lncosh(z), S.phi_dm_lncosh(z, r["A"], r["h"])
    l1, = a.plot(z, p_t, "k--", lw=2.0, label=r"true $\rho$, $h$")
    l2, = a.plot(z, p_f, color="C3", lw=1.6, label=r"fitted $\rho$, $h$")
    a.set_xlabel("$z$ [pc]"); a.set_ylabel(r"$\Phi_{\rm dm}(z)$ [(km/s)$^2$]")
    b = a.twinx()
    l3, = b.plot(z, p_f - p_t, color="#2a78d6", lw=1.6, label="fitted − true (right axis)")
    hs = [l1, l2, l3]
    b.axhline(0.0, color="#2a78d6", lw=0.7, ls=":")
    d = max(float(np.abs(p_f - p_t).max()), 1e-3)
    b.set_ylim(-1.1 * d, 1.1 * d)
    b.set_ylabel(r"fitted − true [(km/s)$^2$]", color="#2a78d6")
    b.tick_params(axis="y", colors="#2a78d6")
    a.legend(handles=hs, fontsize=9, loc="upper center")
    from experiments import cosh_dm as D
    form = "the fitted form" if D.DM_FORM == "lncosh" else "not the cosh−1 form of the fit"
    a.set_title(f"the dark-matter potential as $4\\pi G\\rho h^2\\ln\\cosh(z/h)$ ({form})\n{ds}: true vs fitted ρ_dm, h_dm\n"
                "(difference on the right axis)", fontsize=12)


def _satellite_row(fig, ax, r, ds):
    t, z, pt_, pf = potential_maps(r)
    v = float(np.abs(pt_).max())
    ext = (t[0], t[-1], z[0], z[-1])
    what = (f"largest kick {_largest(r)} (truth {TRUE_KICK:+.2f} @ 300 Myr)" if r["pot"] != "sat"
            else "the true satellite (given)")
    for key, m, ttl in (("pT", pt_, "TRUE: the satellite's potential $-a(t)\\,z$"),
                        ("pF", pf, f"FITTED, {ds}: static error + time-dependent part\n{what}"),
                        ("pD", pf - pt_, f"fitted − true, {ds}   (ρ_dm, h_dm jointly {_joint(r)})")):
        im = ax[key].imshow(m.T, origin="lower", extent=ext, aspect="auto", cmap="PuOr_r", vmin=-v, vmax=v,
                            interpolation="nearest")
        ax[key].set_xlabel("t [Myr]"); ax[key].set_ylabel("$z$ [pc]"); ax[key].set_title(ttl, fontsize=12)
    _side_colorbar(fig, ax["pc"], im, r"$\Phi(z,t)-\Phi_{0,\rm true}(z)$ [(km/s)$^2$]" + "\n(colour range = the satellite's\n"
                   "largest potential = the NN's cap)")


def _joint(r):
    pt = S.potential_test(r)
    return "n/a" if pt["sigma"] is None else f"{pt['sigma']:.1f}σ" + ("*" if pt.get("conditional") else "")


def _side_colorbar(fig, host, im, text):
    """A colour bar on the left of the empty axes `host`, with `text` next to it."""
    host.axis("off")
    cax = host.inset_axes([0.0, 0.05, 0.07, 0.9])
    fig.colorbar(im, cax=cax)
    host.text(0.45, 0.5, text, transform=host.transAxes, ha="left", va="center", fontsize=11)


def plot_f0_2d(keys, runs, sets, fig_name, n_show=4000, main=None):
    """True (black) vs fitted (red dashed) f0 at t = 0 and f at t_obs, the same levels, over the stars (grey);
    one row per fit, on the data set its plot_fit figure shows (shown_set: `main`, else middle_set)."""
    import matplotlib.pyplot as plt
    n = len(keys)
    fig, ax = plt.subplots(n, 2, figsize=(12, 3.6 * n), layout="constrained", squeeze=False)
    for i, k in enumerate(keys):
        main, _ = shown_set(runs, k, main)
        res, evs = runs[main]
        grid, truth, stars0, stars = sets[main]
        idx = np.random.default_rng(0).choice(len(stars[0]), min(n_show, len(stars[0])), replace=False)
        r = _rec(res, k)
        e = evs[r["key"]]
        for j, (kk, st, tl) in enumerate((("f0", stars0, "$t=0$"), ("f", stars, f"$t={S.T_OBS:.0f}$ Myr"))):
            a = ax[i, j]
            tr = np.asarray(truth[kk]).reshape(grid.shape)
            lev = tr.max() * np.array([0.05, 0.2, 0.4, 0.6, 0.8, 0.95])
            a.plot(st[0][idx], st[1][idx], ".", color="0.75", ms=1.5)
            a.contour(grid.zg, grid.wg, tr, levels=lev, colors="k", linewidths=1.2)
            a.contour(grid.zg, grid.wg, np.asarray(e["maps"][kk]).reshape(grid.shape), levels=lev, colors="crimson",
                      linewidths=1.2, linestyles="--")
            a.set_xlim(grid.zg[0], grid.zg[-1]); a.set_ylim(grid.wg[0], grid.wg[-1])
            a.set_xlabel("$z$ [pc]"); a.set_ylabel("$w$ [km/s]")
            test = f"   ({_emd_vs_truth(e, kk, '')})" if "acc" in e else ""
            tl = f"{tl}, data set {main}{test}"
            a.set_title(tl if i else f"{tl}\nblack = true, red dashed = fitted, grey = stars", fontsize=10)
        ax[i, 0].annotate(label(r).replace(" + ", "\n+ ").replace(" — ", "\n"), xy=(-0.32, 0.5),
                          xycoords="axes fraction", rotation=90, ha="center", va="center", fontsize=9)
    fig.suptitle(fig_name, fontsize=13)
    plt.show()
    return fig


def results_table(runs, keys):
    """One row per fit and data set: rho_dm and h_dm with sigma and pull, the potential jointly, the EMD tests."""
    import pandas as pd
    rows = []
    for k in keys:
        for s, (res, evs) in runs.items():
            r = _rec(res, k)
            if r is None:                         # this data set does not have this fit
                continue
            e, pt = evs[r["key"]], S.potential_test(r)
            m, C = rho_h(r)
            star = "*" if pt.get("conditional") else ""
            row = {"fit": label(r), "data set": s}
            if C is None:
                row.update({"ρ_dm [Msun/pc³]": f"{m[0]:.5f} (no σ)", "h_dm [pc]": f"{m[1]:.1f} (no σ)", "(ρ_dm, h_dm) jointly": "n/a"})
            else:
                sr, sh = math.sqrt(C[0, 0]), math.sqrt(C[1, 1])
                row.update({"ρ_dm [Msun/pc³]": f"{m[0]:.5f} ± {sr:.5f} ({(m[0] - S.RHO_DM) / sr:+.1f}σ{star})",
                            "h_dm [pc]": f"{m[1]:.1f} ± {sh:.1f} ({(m[1] - S.H_TRUE) / sh:+.1f}σ{star})",
                            "(ρ_dm, h_dm) jointly": f"{pt['sigma']:.1f}σ{star}"})
            row["jointly, with the true model's σ"] = f"{joint_true_cov(r, res):.1f}σ"
            if "acc" in e:
                row.update({"EMD f0 vs truth": f"{e['acc']['f0']['sigma']:.1f}σ",
                            "EMD f(t_obs) vs truth": f"{e['acc']['f']['sigma']:.1f}σ",
                            "EMD ∂f/∂t vs truth": f"{e['acc']['dfdt']['sigma']:.1f}σ",
                            "EMD f(t_obs) vs DATA": f"{e['gof']['sigma']:.1f}σ"})
            else:                                 # no EMD tests: the likelihood against the truth's
                row.update({"NLL − NLL(truth), own stars": f"{r['nll_vs_truth']:+.1f}",
                            "NLL − NLL(truth), 3 new data sets": " ".join(f"{v:+.1f}" for v in r["heldout"])})
            rows.append(row)
    return pd.DataFrame(rows).set_index(["fit", "data set"])


MIX_SHAPE = ["m_z", "m_w", "rms s_z", "rms s_w", "kurt z", "kurt w"]
MIX_UNIT = {"m_z": "pc", "m_w": "km/s", "s_w": "km/s", "s_z": "pc", "rms s_z": "pc", "rms s_w": "km/s"}


def _shape(mz, mw, p, s):
    """(m_z, m_w, rms width in z and w, excess kurtosis in z and w) of a one-mean mixture (weights p [K],
    widths s [K, 2] = (s_z, s_w)): what does not depend on how f0 is split into components."""
    m2, m4 = (p[:, None] * s ** 2).sum(0), (p[:, None] * s ** 4).sum(0)
    return torch.stack([mz, mw, m2[0].sqrt(), m2[1].sqrt(), 3 * m4[0] / m2[0] ** 2 - 3, 3 * m4[1] / m2[1] ** 2 - 3])


def mix_numbers(r, shape=False):
    """The fitted mixture f0 of a "mix" fit: names, values and sigmas.  shape=False: the components (ordered by
    sigma_w); their sigmas need a positive-definite full Hessian (its inverse, marginal over everything else, by
    the delta method; else None).  shape=True: MIX_SHAPE (mean, rms width, excess kurtosis); a static fit with
    a flat direction (two components trading weight) gets them from the pseudo-inverse, as the shape does not
    move along it."""
    m = S.fit_of(r).mix
    K, U = m.K, m.U
    th0 = torch.cat([m.m.detach(), m.ls.detach().reshape(-1), m.lp.detach()])
    o = torch.argsort(m.ls.detach()[:, 1])

    def f(th):                                         # optimiser units -> the numbers
        s = S.MixF0.widths(th[2:2 + 2 * K].reshape(K, 2))
        p = torch.softmax(torch.cat([torch.zeros(1), U * th[2 + 2 * K:]]), 0)
        mz, mw = S.SIGMA_Z * U * th[0], S.SIGMA_W * U * th[1]
        if shape:
            return _shape(mz, mw, p, s)
        return torch.cat([mz[None], mw[None], p[o], s[o, 1], s[o, 0]])
    names = MIX_SHAPE if shape else (["m_z", "m_w"] + [f"p_{i + 1}" for i in range(K)] + [f"s_w{i + 1}" for i in range(K)]
                                     + [f"s_z{i + 1}" for i in range(K)])
    vals = f(th0).detach().numpy()
    H, sd, C = r.get("info", {}).get("H"), None, None
    if H is not None and np.all(np.isfinite(H)):
        lam, V = np.linalg.eigh(H)
        if lam.min() > 0:
            C = np.linalg.inv(H)
        elif shape and r["pot"] == "static":
            keep = lam > 1e-9 * lam.max()
            C = (V[:, keep] / lam[keep]) @ V[:, keep].T
    if C is not None:
        n = len(th0)
        C = C[-n:, -n:]                                # the mixture's parameters are the last ones of the Fit
        J = torch.autograd.functional.jacobian(f, th0).numpy()
        sd = np.sqrt(np.diag(J @ C @ J.T))
    return names, vals, sd


def mix_truth(shape=False):
    """The true mixture's numbers, in mix_numbers' order."""
    import experiments.common as C
    p, s = np.array(S.MIX).T
    if shape:
        return _shape(torch.tensor(0.0), torch.tensor(S.MU_W), torch.tensor(p),
                      torch.tensor(np.c_[s / C.NU, s])).numpy()
    return np.r_[0.0, S.MU_W, p, s, s / C.NU]


def _mix_fmt(nm, v):
    if nm.startswith("p_") or nm.startswith("kurt"):
        return f"{v:.3f}"
    return f"{v:+.2f}" if nm == "m_w" else (f"{v:.2f}" if nm == "rms s_w" else f"{v:.1f}")


def _mix_columns(df):
    df.columns = [f"{c} [{MIX_UNIT.get(c if c in MIX_UNIT else c.rstrip('0123456789').rstrip('_'), '')}]".replace(" []", "")
                  for c in df.columns]
    return df


def mix_table(runs, keys, shape=False):
    """One row per mixture fit and data set: the fitted f0 (shape=False: mean, weights and widths; True: mean,
    rms width, excess kurtosis), each as value (pull) against the truth (first row).  A fit without its own
    sigma (most NN fits) is measured with the true model's sigma on the same data set (marked †)."""
    import pandas as pd
    rows, tr = [], mix_truth(shape)
    sd_true = {s: mix_numbers(_rec(res, "1"), shape)[2] for s, (res, _) in runs.items()}
    for k in keys:
        for s, (res, _) in runs.items():
            r = _rec(res, k)
            if r is None or r["f0"] != "mix":
                continue
            names, vals, sd = mix_numbers(r, shape)
            mark = ""
            if sd is None:
                sd, mark = sd_true[s], "†"
            row = {"fit": label(r), "data set": s}
            for i, nm in enumerate(names):
                pull = "" if sd is None else f" ({(vals[i] - tr[i]) / sd[i]:+.1f}σ{mark})"
                row[nm] = _mix_fmt(nm, vals[i]) + pull
            rows.append(row)
    names = mix_numbers(_rec(next(iter(runs.values()))[0], "1"), shape)[0]
    rows.insert(0, {"fit": "TRUTH", "data set": "", **{nm: _mix_fmt(nm, v) for nm, v in zip(names, tr)}})
    return _mix_columns(pd.DataFrame(rows).set_index(["fit", "data set"]))


def mix_pulls(recs, shape=False):
    """The true model's mixture f0 on many data sets (records of the "mix" + static fits): per number the
    truth, the mean fitted value and the mean and standard deviation of the pulls (0 and 1 if unbiased with an
    honest sigma), and the largest |pull|; data sets without a sigma are left out (their count in the header)."""
    import pandas as pd
    tr, P, V = mix_truth(shape), [], []
    for r in recs:
        names, vals, sd = mix_numbers(r, shape)
        if sd is not None:
            P.append((vals - tr) / sd); V.append(vals)
    P, V = np.array(P), np.array(V)
    df = pd.DataFrame({"truth": tr, "mean fit": V.mean(0), "pull mean": P.mean(0), "pull sd": P.std(0, ddof=1),
                       "largest |pull|": np.abs(P).max(0)}, index=names).round(3)
    return df.rename_axis(f"{len(P)} of {len(recs)} data sets")


def joint_true_cov(r, res):
    """n-sigma of the fit's (rho_dm, h_dm) from the truth with the TRUE model's covariance on the same data set
    (step 1, res["1b"]): one yardstick for every fit, also those whose own sigma is missing or unreliable."""
    d = np.log([S.A_TRUE, S.H_TRUE]) - np.log([r["A"], r["h"]])
    C = _cov(res["1b"])                        # the marginal covariance, else the conditional one (f0 held)
    if C is None:
        return float("nan")
    return S._H.chi2_to_sigma(float(d @ np.linalg.solve(C, d)), 2)


def lnl_text(r):
    """'ln L_fit = ..., ln L_truth = ..., Delta ln L = ...' of a fit record (mathtext, for the figure headers):
    the truth = the true f0 in the true potential on the fit's own stars, nothing fitted, same likelihood code
    (the record's nll_vs_truth; experiments/truth_lnl.py re-evaluates both)."""
    if r.get("nll_vs_truth") is None:
        return ""
    return (rf"$\ln L_{{\rm fit}}={-r['nll']:.1f}$,   $\ln L_{{\rm truth}}={-(r['nll'] - r['nll_vs_truth']):.1f}$,   "
            rf"$\Delta\ln L=\ln L_{{\rm fit}}-\ln L_{{\rm truth}}={-r['nll_vs_truth']:+.1f}$ nats")


def short(r):
    """'analytic\n+ NN 8w'-style tick label."""
    f0 = "analytic" if r["f0"] in ("gauss", "mix") else f"NF {r['f0']}"
    if str(r["f0"]).startswith("EQ"):
        f0 = f"EQ {_eq_name(r).replace(' splines', '')}"
    return f"{f0}\n+ " +{"sat": "satellite", "static": "static"}.get(r["pot"], f"NN {4 * r.get('n_hidden', 0)}w")


def _plot_nll_vs_truth(a, runs, keys, x, CC):
    """NLL(fit) - NLL(truth) per fit and data set: on the fitted stars (o) and on 3 new data sets (s, their
    mean +- range).  Below 0 on its own stars but above 0 on new stars = fitting the noise."""
    seeds = list(runs)
    for si, s in enumerate(seeds):
        res, _ = runs[s]
        for xi, k in zip(x, keys):
            r = _rec(res, k)
            xx = xi + (si - 0.5 * (len(seeds) - 1)) * 0.22
            ho = np.asarray(r["heldout"])
            a.plot(xx - 0.04, r["nll_vs_truth"], "o", color=CC[si], ms=6, label=f"data set {s}" if xi == 0 else None)
            a.errorbar(xx + 0.04, ho.mean(), yerr=[[ho.mean() - ho.min()], [ho.max() - ho.mean()]], fmt="s", color=CC[si],
                       mfc="w", ms=6, capsize=3)
    a.axhline(0, color="k", lw=1)
    a.plot([], [], "ko", ms=6, label="on its own stars"); a.plot([], [], "ks", mfc="w", ms=6, label="on 3 new data sets")
    a.set_ylabel("NLL − NLL(truth) [nats]"); a.set_xticks(x); a.set_xticklabels([short(_rec(runs[seeds[0]][0], k)) for k in keys],
                                                                                 fontsize=10)
    a.set_title("likelihood against the truth's (the EMD tests were not run)\n", fontsize=12); a.legend(fontsize=9)


def plot_results(runs, keys, fig_name):
    """Top: fitted rho_dm and h_dm +- 1 sigma per fit (both data sets; points off the zoomed axis marked by an
    arrow and their value).  Bottom: the n-sigma of the potential (jointly) and of the EMD tests vs truth."""
    import matplotlib.pyplot as plt
    seeds = list(runs)
    CC = ("C3", "C0", "C2")                       # the shown data set red, the others blue, green (as in plot_fit)
    x = np.arange(len(keys))
    names = [short(_rec(runs[seeds[0]][0], k)) for k in keys]
    groups = [(GROUP_NAMES[g], [x[i] for i, k in enumerate(keys) if k in ks]) for g, ks in GROUPS.items()]
    fig, ax = plt.subplots(2, 2, figsize=(26, 13), layout="constrained")
    lim = {0: (0.0096, 0.0106), 1: (240.0, 262.0)}
    for p, (truth_v, lab) in enumerate(((S.RHO_DM, r"$\rho_{\rm dm}$ [M$_\odot$/pc$^3$]"), (S.H_TRUE, r"$h_{\rm dm}$ [pc]"))):
        a = ax[0, p]
        for si, s in enumerate(seeds):
            res, _ = runs[s]
            for xi, k in zip(x, keys):
                m, C = rho_h(_rec(res, k))
                xx = xi + (si - 0.5 * (len(seeds) - 1)) * 0.22
                val, err = m[p], (math.sqrt(C[p, p]) if C is not None else 0.0)
                lo, hi = lim[p]
                if lo <= val <= hi:
                    a.errorbar(xx, val, yerr=err, fmt="o", color=CC[si], ms=6, capsize=3,
                               mfc="w" if C is None else CC[si])
                else:
                    yy = hi - 0.03 * (hi - lo) if val > hi else lo + 0.03 * (hi - lo)
                    a.annotate("", xy=(xx, yy + (0.03 if val > hi else -0.03) * (hi - lo)), xytext=(xx, yy),
                               arrowprops=dict(arrowstyle="->", color=CC[si], lw=1.5))
                    a.text(xx, yy - (0.05 if val > hi else -0.05) * (hi - lo), f"{val:.4f}" if p == 0 else f"{val:.0f}",
                           color=CC[si], ha="center", fontsize=8, rotation=90)
        for si, s in enumerate(seeds):                # legend entries even if a data set's points are off the axis
            a.plot([], [], "o", color=CC[si], ms=6, label=f"data set {s}")
        a.axhline(truth_v, color="k", ls="--", lw=1.2, label="truth")
        a.set_ylim(*lim[p]); a.set_ylabel(lab); a.legend(fontsize=9, loc="lower left")
        a.set_xticks(x); a.set_xticklabels(names, fontsize=10)
        a.set_title(f"fitted {lab.split(' [')[0]} ± 1σ (open = no σ; arrows = off this axis, value written)\n", fontsize=12)
    emd = all("acc" in e for _, evs in runs.values() for e in evs.values())
    for p, (what, ttl) in enumerate((("pot", r"potential: $(\rho_{\rm dm},h_{\rm dm})$ jointly vs truth"),
                                     ("emd", "EMD tests vs truth: $f_0$ (o), $f(t_{\\rm obs})$ (s), ∂f/∂t (^)"))):
        a = ax[1, p]
        if what == "emd" and not emd:             # EMD tests not run: the likelihood against the truth's
            _plot_nll_vs_truth(a, runs, keys, x, CC)
            continue
        for si, s in enumerate(seeds):
            res, evs = runs[s]
            for xi, k in zip(x, keys):
                r = _rec(res, k)
                xx = xi + (si - 0.5 * (len(seeds) - 1)) * 0.22
                if what == "pot":
                    pt = S.potential_test(r)
                    if pt["sigma"] is not None:
                        a.plot(xx, pt["sigma"], "o", color=CC[si], ms=7, mfc="w" if pt.get("conditional") else CC[si])
                else:
                    e = evs[r["key"]]
                    for mk, kk in (("o", "f0"), ("s", "f"), ("^", "dfdt")):
                        a.plot(xx, e["acc"][kk]["sigma"], mk, color=CC[si], ms=6,
                               label=f"data set {s}" if (xi == 0 and kk == "f0") else None)
        if what == "pot":
            for si, s in enumerate(seeds):
                a.plot([], [], "o", color=CC[si], ms=7, label=f"data set {s}")
        for yv, ls in ((2, "--"), (3, ":")):
            a.axhline(yv, color="0.5", ls=ls, lw=1)
        if what == "pot":
            a.set_yscale("symlog", linthresh=5); a.set_ylim(0, None)
            a.set_yticks([0, 1, 2, 3, 5, 10, 30, 100, 200]); a.set_yticklabels(["0", "1", "2", "3", "5", "10", "30", "100", "200"])
        else:
            a.set_ylim(0, None)
        a.set_ylabel("n-σ"); a.set_xticks(x); a.set_xticklabels(names, fontsize=10)
        a.set_title(ttl + "   (dashed 2σ, dotted 3σ; open = σ with the NN held fixed)\n", fontsize=12); a.legend(fontsize=9)
    for a in ax.ravel():
        for g, xs in groups:
            if xs:
                a.axvline(min(xs) - 0.5, color="0.6", lw=0.8)
                a.text(0.5 * (min(xs) + max(xs)), 1.0, g, transform=a.get_xaxis_transform(), ha="center",
                       va="bottom", fontsize=11, fontweight="bold")
    fig.suptitle(fig_name, fontsize=15)
    plt.show()
    return fig


# ---- how much time dependence the NN takes: every f0 x every NN size ----------------------------------------
NN_F0S = (("gauss", "NF 4 p (= the Gaussian)", "1", lambda h: f"2 H={h}"),
          (8, "NF 8 p", "3a NF8", lambda h: ST.nf_key(8, h)),
          (16, "NF 16 p", "3a NF16", lambda h: ST.nf_key(16, h)))


def _nn_usage(res, static_key, key):
    """(largest |Phi_NN| / Phi_0 [%], NLL - NLL(static fit of the same f0) on its own stars and on the 3 new
    data sets (mean), refitted from the analytic fit's NN?) of one NN fit."""
    r, r0 = _rec(res, key), _rec(res, static_key)
    return (100 * ST.nn_share(r), r["nll"] - r0["nll"], float(np.mean(r["heldout"]) - np.mean(r0["heldout"])),
            ST.FROM_NN in r["key"])


def nn_usage_table(runs):
    """One row per f0 and NN size; per data set the largest |Phi_NN| / Phi_0 and the NLL change against the
    static fit of the same f0, on its own stars and on 3 new data sets (+ = worse).  † = the refit from the
    analytic fit's NN ended lower than the start from 0."""
    import pandas as pd
    rows = []
    for _, name, k0, key in NN_F0S:
        for h in ST.NN_SIZES:
            row = {("f0", ""): name, ("NN weights", ""): 4 * h}
            for s, (res, _) in runs.items():
                share, own, new, warm = _nn_usage(res, k0, key(h))
                d = "†" if warm else ""
                row[(f"data set {s}", "|Φ_NN|/Φ_0 [%]")] = f"{share:.1f}{d}"
                row[(f"data set {s}", "ΔNLL own")] = f"{own:+.1f}"
                row[(f"data set {s}", "ΔNLL new")] = f"{new:+.1f}"
            rows.append(row)
    df = pd.DataFrame(rows)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df.set_index([("f0", ""), ("NN weights", "")]).rename_axis(["f0", "NN weights"])


def plot_nn_usage(runs, fig_name):
    """Columns: NF 4 (= Gaussian), 8, 16 p.  Rows against the NN size: the largest |Phi_NN| / Phi_0 the fit
    chose (the cap 10 %), and the NLL change against the static fit of the same f0 on its own stars (with
    -k/2, what k parameters gain by fitting noise) and on 3 new data sets.  Open = the refit from the
    analytic fit's NN ended lower than the start from 0."""
    import matplotlib.pyplot as plt
    CC = ("C3", "C0", "C2")
    k = 4 * np.array(ST.NN_SIZES)
    fig, ax = plt.subplots(3, len(NN_F0S), figsize=(20, 14), layout="constrained", sharey="row", sharex=True)
    for j, (_, name, k0, key) in enumerate(NN_F0S):
        for si, (s, (res, _)) in enumerate(runs.items()):
            u = np.array([_nn_usage(res, k0, key(h)) for h in ST.NN_SIZES], dtype=object)
            for i in range(3):
                ax[i, j].plot(k, u[:, i].astype(float), "-", color=CC[si], lw=1.2, label=f"data set {s}")
                for kk, v, warm in zip(k, u[:, i], u[:, 3]):
                    ax[i, j].plot(kk, v, "o", color=CC[si], ms=8, mfc="w" if warm else CC[si])
        ax[0, j].axhline(100 * S.ALPHA, color="k", ls="--", lw=1, label="the cap")
        ax[1, j].plot(k, -k / 2, "k:", lw=1.2, label="$-k/2$: what fitting noise gains")
        for i in (1, 2):
            ax[i, j].axhline(0, color="k", lw=0.8)
        ax[0, j].set_title(f"{name} + NN", fontsize=13, fontweight="bold")
        ax[2, j].set_xscale("log", base=2); ax[2, j].set_xticks(k); ax[2, j].set_xticklabels([str(x) for x in k])
        ax[2, j].set_xlabel("NN weights")
    ax[0, 0].set_ylim(0, 110 * S.ALPHA)
    ax[0, 0].set_ylabel("largest $|\\Phi_{\\rm NN}|/\\Phi_0$ [%]")
    ax[1, 0].set_ylabel("NLL − NLL(static fit), own stars [nats]")
    ax[2, 0].set_ylabel("NLL − NLL(static fit), 3 new data sets [nats]\n(+ = worse)")
    ax[0, 0].plot([], [], "o", color="0.5", mfc="w", ms=8, label="refit from the analytic fit's NN was lower")
    for i in range(3):
        ax[i, 0].legend(fontsize=9)
    fig.suptitle(fig_name, fontsize=15, fontweight="bold")
    plt.show()
    return fig


def plot_true_model(plan, runs, fig_name):
    """The true model (linear f0 + the true potential) on every data set it was fitted on (the 30 refits and
    step 1 of the others): (rho_dm, h) with 1-sigma ellipses, the pulls of rho_dm and of h_dm, and the joint
    n-sigma with the data sets of the notebook marked (the shown one = the median)."""
    import matplotlib.pyplot as plt
    from scipy import stats
    from experiments import satellite_steps as ST
    recs = {int(r["seed"]): r for r in S.seed_fits(range(100, 130), tag=f"{ST.PREFIX}_ref")}
    for s_, (res, _) in runs.items():
        recs.setdefault(s_, res["1b"])
    cols = dict(zip(runs, ("C3", "C0", "C2")))
    fig, ax = plt.subplots(1, 4, figsize=(26, 6), layout="constrained", width_ratios=(1.2, 1, 1, 1.2))
    th = np.linspace(0, 2 * np.pi, 100)
    pr, ph = [], []
    for s_, r in sorted(recs.items()):
        m, Cm = rho_h(r)
        pt = S.potential_test(r)
        pr.append(pt["pull_A"]); ph.append(pt["pull_h"])
        c, lw = cols.get(s_, "0.6"), 2.0 if s_ in cols else 0.7
        wv, V = np.linalg.eigh(Cm)
        el = V @ (np.sqrt(wv)[:, None] * np.vstack([np.cos(th), np.sin(th)]))
        ax[0].plot(m[0] + el[0], m[1] + el[1], color=c, lw=lw, alpha=1 if s_ in cols else 0.6, zorder=3 if s_ in cols else 1)
        ax[0].plot(*m, "o", color=c, ms=6 if s_ in cols else 3, zorder=3 if s_ in cols else 1,
                   label=f"data set {s_}" if s_ in cols else None)
    ax[0].plot(S.RHO_DM, S.H_TRUE, "k+", ms=20, mew=2.5, label="truth", zorder=4)
    ax[0].plot([], [], "o-", color="0.6", lw=0.7, ms=3, label="the other data sets")
    ax[0].ticklabel_format(axis="x", style="plain", useOffset=False)
    ax[0].xaxis.set_major_locator(plt.MaxNLocator(5))
    ax[0].set_xlabel(r"$\rho_{\rm dm}$ [M$_\odot$/pc$^3$]"); ax[0].set_ylabel(r"$h_{\rm dm}$ [pc]"); ax[0].legend(fontsize=9)
    ax[0].set_title(f"the true model on {len(recs)} data sets: fit and 1σ ellipse", fontsize=12)
    x = np.linspace(-4, 4, 200)
    for a, p, lab in ((ax[1], np.array(pr), r"\rho_{\rm dm}"), (ax[2], np.array(ph), r"h_{\rm dm}")):
        a.hist(p, bins=np.linspace(-4, 4, 17), density=True, color="0.6",
               label=f"{len(p)} data sets: mean {p.mean():+.2f}, sd {p.std(ddof=1):.2f}")
        a.plot(x, stats.norm.pdf(x), "k--", label="N(0, 1): unbiased, honest σ")
        a.set_xlabel(f"$({lab}^{{\\rm fit}}-{lab}^{{\\rm true}})/\\sigma$"); a.legend(fontsize=9)
        a.set_title(f"pull of ${lab}$", fontsize=12)
    a = ax[3]
    ranked = plan["ranked"]
    a.plot(np.arange(1, len(ranked) + 1), [v for _, v in ranked], "o", color="0.6", ms=5)
    for i, (s_, v) in enumerate(ranked):
        if s_ in cols:
            a.plot(i + 1, v, "o", color=cols[s_], ms=10)
            a.annotate(f"data set {s_}" + ("  (shown: the median)" if s_ == plan["show"] else ""), (i + 1, v),
                       xytext=(6, -12 if s_ == plan["show"] else 6), textcoords="offset points", color=cols[s_], fontsize=10)
    a.set_xlabel("rank"); a.set_ylabel(r"$(\rho_{\rm dm},h_{\rm dm})$ jointly: n-σ from the truth")
    a.set_title("the data sets ordered by the true model's distance from the truth", fontsize=12)
    fig.suptitle(fig_name, fontsize=15, fontweight="bold")
    plt.show()
    return fig
