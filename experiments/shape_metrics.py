"""Shape comparisons of a fitted distribution with the truth, on top of the
grid-averaged relative error eps = ||fit - true|| / ||true||.

eps sums the squared difference over every grid point, so it says how LARGE the
difference is but not what it LOOKS like: a small shift of the whole pattern, a
wrong overall amplitude and many small wiggles can all give the same eps.  Three
complementary tests of the shape and of the large-scale structure:

  1. pattern(true, fit): splits eps of a map (df/dt) into an AMPLITUDE part and a
     SHAPE part.  fit = A true + R with R orthogonal to true (A = regression
     slope); then eps^2 = (1 - A)^2 + |R|^2/|true|^2 exactly, and the Pearson
     correlation r measures the pattern match independently of amplitude.

  2. harmonics(...): the spiral itself.  In angle-action variables (J, theta) of
     the TRUE potential the phase-space spiral is the angle dependence of f at
     fixed action; its m-th harmonic c_m(J) = int f e^{-i m theta} dtheta has an
     amplitude (how strong the spiral is) and a phase (WHERE the spiral arm is:
     arg c_m(J) traces the winding).  Truth and fit are compared harmonic by
     harmonic and action by action, a direct test of the large-scale spiral.
     df/dt = -Omega(J) d f/d theta, so its harmonics are -i m Omega c_m: the m=0
     part of the true df/dt vanishes identically (a consistency check).

  3. ks2d(...): the 2-D Kolmogorov-Smirnov distance (Peacock / Fasano-
     Franceschini): the largest difference of the cumulative probability over the
     four quadrants about every grid point.  Cumulative, so it is sensitive to
     shifts, broadenings and missing/extra mass at large scales and blind to
     wiggles that average out.  Calibrated on the data: ks_test() gives the
     p-value of the observed stars against a model (Monte-Carlo, N stars drawn
     from the model), i.e. whether the 20000 stars can tell the model apart from
     the truth at all.
"""
import math

import numpy as np
import torch

from experiments import angle_action as AA
from experiments import common as C
from experiments import hop_hdm as H


# ---- 1. amplitude vs shape of a map ----------------------------------------
def pattern(true, fit):
    t, f = np.ravel(true), np.ravel(fit)
    nt = float(t @ t)
    A = float(f @ t) / nt
    return dict(eps=float(np.linalg.norm(f - t) / math.sqrt(nt)),
                r=float(np.corrcoef(t, f)[0, 1]), A=A,
                amp_part=abs(1.0 - A),
                shape_part=float(np.linalg.norm(f - A * t) / math.sqrt(nt)))


# ---- 2. spiral harmonics in (J, theta) -------------------------------------
def angle_action_grid(Dm, P_true, n_J=14):
    """(J, theta) of the dfdt_maps grid in the true potential, and the J bins of
    orbits that lie ENTIRELY inside the window (so every bin covers all angles)."""
    Z, W = np.meshgrid(Dm["zg"], Dm["wg"])
    aa = AA.to_angle_action(Z.ravel(), W.ravel(), P_true)
    zl = min(abs(Dm["zg"][0]), abs(Dm["zg"][-1])); wl = min(abs(Dm["wg"][0]), abs(Dm["wg"][-1]))
    J_max = 0.98 * min(AA.to_angle_action([zl], [0.0], P_true)["J"][0],
                       AA.to_angle_action([0.0], [wl], P_true)["J"][0])
    edges = J_max * np.linspace(0.0, 1.0, n_J + 1) ** 2      # ~equal area per bin
    return dict(J=aa["J"], theta=aa["theta"], edges=edges, Jc=0.5 * (edges[1:] + edges[:-1]),
                shape=Z.shape)


def harmonics(field, G, m_max=4):
    """c_m(J) = sum over the bin of field * e^{-i m theta} / bin size, m = 0..m_max
    (the grid is uniform in (z, w), hence in (J, theta): dz dw = dJ dtheta)."""
    g = np.ravel(field)
    k = np.digitize(G["J"], G["edges"]) - 1
    c = np.zeros((m_max + 1, len(G["Jc"])), complex)
    for b in range(len(G["Jc"])):
        s = k == b
        n = max(s.sum(), 1)
        for m in range(m_max + 1):
            c[m, b] = np.sum(g[s] * np.exp(-1j * m * G["theta"][s])) / n
    return c


def spiral_map(f, G):
    """Relative spiral f / <f>_theta - 1 on the grid (NaN outside the full-orbit
    region): the angle average at fixed J is the phase-mixed background."""
    g = np.ravel(f)
    k = np.digitize(G["J"], G["edges"]) - 1
    inside = (k >= 0) & (k < len(G["Jc"]))
    mean = np.array([g[k == b].mean() for b in range(len(G["Jc"]))])
    bg = np.interp(G["J"], G["Jc"], mean)
    out = np.where(inside, g / bg - 1.0, np.nan)
    return out.reshape(G["shape"])


def spiral_compare(c_true, c_fit, m):
    """Power-weighted comparison of harmonic m: amplitude ratio and RMS phase
    error [deg] over the J bins (bins weighted by the true |c_m|^2)."""
    wt = np.abs(c_true[m]) ** 2
    dphi = np.angle(c_fit[m] / c_true[m])
    return dict(amp_ratio=float(np.sqrt(np.sum(np.abs(c_fit[m]) ** 2) / np.sum(wt))),
                phase_err=float(np.degrees(np.sqrt(np.sum(wt * dphi ** 2) / np.sum(wt)))))


# ---- 3. 2-D Kolmogorov-Smirnov ----------------------------------------------
def ks2d(p, q):
    """max over grid points and the 4 quadrants of |P(quadrant) - Q(quadrant)|
    for two cell-probability arrays of the same shape (each summing to 1)."""
    D = 0.0
    for a in (slice(None), slice(None, None, -1)):
        for b in (slice(None), slice(None, None, -1)):
            cp = p[a, b].cumsum(0).cumsum(1)
            cq = q[a, b].cumsum(0).cumsum(1)
            D = max(D, float(np.abs(cp - cq).max()))
    return D


def wide_grid(z, w, n=240, k=4.5):
    """Cell edges/centres covering +-k sd of the stars (all of the mass)."""
    ez = np.linspace(-k * z.std(), k * z.std(), n + 1) + np.median(z)
    ew = np.linspace(-k * w.std(), k * w.std(), n + 1) + np.median(w)
    cz, cw = 0.5 * (ez[1:] + ez[:-1]), 0.5 * (ew[1:] + ew[:-1])
    Z, W = np.meshgrid(cz, cw)
    return dict(ez=ez, ew=ew, Z=Z, W=W)


def cell_probs(logf0, P, Gw, t_obs):
    """Model probability per cell of the wide grid at t_obs (t_obs=0: f0 itself)."""
    if t_obs == 0:
        with torch.no_grad():
            v = torch.exp(logf0(torch.tensor(Gw["Z"].ravel()), torch.tensor(Gw["W"].ravel())))
    else:
        v = H._f_values(logf0, P, Gw["Z"], Gw["W"], t_obs)
    v = v.numpy().reshape(Gw["Z"].shape)
    return v / v.sum()


def hist_probs(z, w, Gw):
    Hh, _, _ = np.histogram2d(w, z, bins=[Gw["ew"], Gw["ez"]])
    return Hh / Hh.sum()


def ks_test(data_p, model_p, N, n_mc=200, seed=0):
    """D(data, model) and its p-value: fraction of N-star samples drawn from the
    model whose D to the model is at least as large."""
    rng = np.random.default_rng(seed)
    D = ks2d(data_p, model_p)
    flat = model_p.ravel()
    sims = np.array([ks2d(rng.multinomial(N, flat).reshape(model_p.shape) / N, model_p)
                     for _ in range(n_mc)])
    return D, float(np.mean(sims >= D)), float(np.median(sims))


# ---- everything, per fit ----------------------------------------------------
def shape_table(res, zlim, wlim, smooth, n_mc=200, m_spiral=None):
    """One row per fit: amplitude/shape split of df/dt, spiral harmonic m_spiral of
    f and df/dt (default: 1 for the one-armed Gaia-like spiral, 2 for the
    anharmonic two-armed pattern of the Gaussian f0), and 2-D KS distances of f0
    and f(t_obs).  Returns (DataFrame, extras) with extras = the harmonics and
    spiral maps for plots (extras["m"] = the harmonic used)."""
    import pandas as pd
    Dm = H.dfdt_maps(res, zlim, wlim, smooth=smooth)
    Pt = H.res_pot(res)
    G = angle_action_grid(Dm, Pt)
    ct_f, ct_d = harmonics(Dm["f_true"], G), harmonics(Dm["true"], G)
    z, w = res["z_data"], res["w_data"]
    N = z.size
    true_lp = H.true_logf0(res)
    t_obs = res.get("t_obs", C.T_OBS)
    ms = m_spiral or (1 if res.get("truth") == "gaia_spiral" else 2)
    Gw = wide_grid(z, w)
    z0, w0 = Pt.back_np(z, w)
    Gw0 = wide_grid(z0, w0)
    pt_obs, pt0 = cell_probs(true_lp, Pt, Gw, t_obs), cell_probs(true_lp, Pt, Gw0, 0)
    data_obs, data0 = hist_probs(z, w, Gw), hist_probs(z0, w0, Gw0)
    Dd_obs, p_true, Dmed = ks_test(data_obs, pt_obs, N, n_mc)
    rows, extras = [], dict(G=G, Jc=G["Jc"], c_true_f=ct_f, c_true_d=ct_d, m=ms,
                            spiral_true=spiral_map(Dm["f_true"], G), fits=[],
                            ks_floor_obs=Dd_obs, ks_floor0=ks2d(data0, pt0), ks_med=Dmed,
                            ks_p_true=p_true, m0_true=float(np.linalg.norm(ct_d[0]) /
                                                            np.linalg.norm(ct_d[1:])))
    for m, dm in zip(res["models"], Dm["models"]):
        Pm = H.res_pot(res, m)
        lp = H._model_logf0(res, m)
        cf_f, cf_d = harmonics(dm["f"], G), harmonics(dm["dfdt"], G)
        pa = pattern(Dm["true"], dm["dfdt"])
        sf, sd = spiral_compare(ct_f, cf_f, ms), spiral_compare(ct_d, cf_d, ms)
        pm_obs = cell_probs(lp, Pm, Gw, t_obs)
        pm0 = cell_probs(lp, Pm, Gw0, 0)
        D_fit, p_fit, _ = ks_test(data_obs, pm_obs, N, n_mc)
        rows.append({"fit": f"{m['label']}",
                     "eps_df/dt [%]": 100 * pa["eps"],
                     "corr r": pa["r"], "amplitude A": pa["A"],
                     "amplitude part [%]": 100 * pa["amp_part"],
                     "shape part [%]": 100 * pa["shape_part"],
                     f"spiral m={ms} amp ratio (f)": sf["amp_ratio"],
                     f"spiral m={ms} phase err (f) [deg]": sf["phase_err"],
                     f"spiral m={ms} amp ratio (df/dt)": sd["amp_ratio"],
                     f"spiral m={ms} phase err (df/dt) [deg]": sd["phase_err"],
                     "KS f0 vs true f0 / noise": ks2d(pm0, pt0) / extras["ks_floor0"],
                     "KS f(t_obs) vs true / noise": ks2d(pm_obs, pt_obs) / Dd_obs,
                     "KS p-value (data vs fit)": p_fit})
        extras["fits"].append(dict(label=m["label"], n=m.get("n"), c_f=cf_f, c_d=cf_d,
                                   spiral=spiral_map(dm["f"], G), D_data=D_fit))
    tab = pd.DataFrame(rows).set_index("fit")
    return tab, extras
