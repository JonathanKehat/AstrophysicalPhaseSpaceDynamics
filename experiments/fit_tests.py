"""How good is a fit?  The tests used by the NF_hdm_fit__*_cosh_dm notebooks.

A FIT is a potential (h, rho) with the covariance of (ln h, ln rho), and an initial
distribution f0 (a torch log-density).  It is judged on three things:

  potential    (h, rho) in sigma: the pull of each parameter, and the joint chi^2 of
               the truth with the fit's own covariance -> n-sigma and p (2 dof).
               Phi(z) is drawn with its 1-sigma band.
  phase space  the Earth mover's distance (EMD, Wasserstein-1) between distributions:
               f0 vs the true f0, f(t_obs) vs the true f(t_obs), and f(t_obs) vs the
               observed stars.
  df/dt        the Kantorovich-Rubinstein norm (the EMD of a signed map of zero total
               mass) of df/dt(fit) - df/dt(true), coarse-grained at the inter-star scale.

The EMD is the least average distance the stars of one distribution must be moved to
make the other; here distances are measured in units of the observed stars' spread,
(z / sd_z, w / sd_w).  It is computed SLICED: the exact 1-D EMD, int |F_a - F_b|,
averaged over 180 directions in the (z, w) plane.  For a zero-mass map s (df/dt) the
same formula gives the KR norm = the largest |d<g>/dt| over observables g with slope
<= 1 (here: of the projections).

p-values (the n-sigma quoted is the two-sided Gaussian equivalent, p = 0.0027 <-> 3
sigma, as hop_hdm.chi2_to_sigma):
  vs the DATA   T = EMD(observed stars, fitted f(t_obs)); null = EMD(N stars drawn
                from the fit, the fit), 100 draws (stars drawn from the pixel map with
                a uniform jitter inside the pixel).  The parameters are NOT refitted
                inside the null (Hallin, Mordant & Segers 2021 do), so a fit with many
                parameters gets no penalty here.
  vs the TRUTH  D = EMD(fit, truth) (KR for df/dt); null = the same distance for the
                RIGHT-FAMILY model refitted on independent data sets of the same N:
                the error a correct model makes from N stars.  p = the fraction of
                those refits at least as far from the truth (empirical, 1 + k over
                1 + n); with fewer than 3 refits that far, a log-normal fit to the
                reference gives the tail (flagged `extrapolated`).
"""
import math
import os
import pickle

import numpy as np
import torch
from scipy.stats import norm

from experiments import hop_hdm as H

N_DIR = 180
_U = np.c_[np.cos(np.linspace(0, np.pi, N_DIR, endpoint=False)),
           np.sin(np.linspace(0, np.pi, N_DIR, endpoint=False))]


# ---- distances ----------------------------------------------------------------
def sliced_w1(Xa, wa, Xb, wb):
    """Sliced EMD between two weighted point sets (weights normalised to 1 each)."""
    X = np.r_[Xa, Xb]
    s = np.r_[wa / wa.sum(), -wb / wb.sum()]
    return _sliced(X, s)


def kr_norm(X, s):
    """Sliced Kantorovich-Rubinstein norm of a signed measure s (total mass ~ 0)."""
    return _sliced(X, s)


def _sliced(X, s):
    out = 0.0
    for u in _U:
        p = X @ u
        o = np.argsort(p)
        out += np.sum(np.abs(np.cumsum(s[o])[:-1]) * np.diff(p[o]))
    return float(out / N_DIR)


# ---- p-values and sigmas ---------------------------------------------------------
def sigma_from_logp(lp):
    """Two-sided Gaussian n-sigma with log p-value lp (p = 0.0027 -> 3)."""
    lq = lp - math.log(2.0)                          # one-sided tail probability
    if lq >= math.log(0.5):
        return 0.0
    if lq > -700:
        return float(norm.isf(math.exp(lq)))
    from scipy.optimize import brentq                # Q(s) underflows: asymptotic tail
    return float(brentq(lambda s: -0.5 * s * s - math.log(s * math.sqrt(2 * math.pi)) - lq, 1.0, 1e5))


def ref_pvalue(d, ref):
    """p-value of a distance d against the reference distances `ref` (see module doc)."""
    ref = np.asarray(ref, float)
    k, n = int(np.sum(ref >= d)), len(ref)
    if k >= 3 or d <= 0:
        lp = math.log((1 + k) / (1 + n))
        return dict(p=math.exp(lp), sigma=sigma_from_logp(lp), extrapolated=False)
    lr = np.log(ref)
    zsc = (math.log(d) - lr.mean()) / lr.std(ddof=1)
    lp = min(float(norm.logsf(zsc)), math.log((1 + k) / (1 + n)))
    return dict(p=math.exp(lp), sigma=sigma_from_logp(lp), extrapolated=True)


def fmt_p(t):
    """'p = 0.43 (0.8 sigma)' / 'p ~ 1e-12 (7.1 sigma, extrapolated)'."""
    if t is None:
        return "n/a"
    p, s = t["p"], t["sigma"]
    ps = f"{p:.2f}" if p >= 0.01 else (f"{p:.0e}" if p > 1e-300 else "< 1e-300")
    return f"p = {ps} ({s:.1f}σ{', extrap.' if t.get('extrapolated') else ''})"


# ---- the comparison grid -------------------------------------------------------
class Grid:
    """ng x ng grid over (zlim x wlim) on which every map is evaluated; distances in
    units of the observed stars' sd.  df/dt maps are coarse-grained at `smooth` x the
    local inter-star spacing (hop_hdm._Fields)."""

    def __init__(self, z_obs, w_obs, zlim, wlim, smooth, t_obs, ng=160):
        self.zlim, self.wlim, self.smooth, self.t_obs, self.ng = zlim, wlim, smooth, t_obs, ng
        self.zg, self.wg = np.linspace(*zlim, ng), np.linspace(*wlim, ng)
        self.Z, self.W = np.meshgrid(self.zg, self.wg)
        self.shape = self.Z.shape
        self.sz, self.sw = float(np.std(z_obs)), float(np.std(w_obs))
        self.X = np.c_[self.Z.ravel() / self.sz, self.W.ravel() / self.sw]
        self.dz, self.dw = self.zg[1] - self.zg[0], self.wg[1] - self.wg[0]
        self.pix = self.dz / self.sz * self.dw / self.sw
        self.Xo = self.stars(z_obs, w_obs)
        self.F = H._Fields(self.zg, self.wg, z_obs, w_obs, smooth)
        self.key = (tuple(np.round(zlim, 3)), tuple(np.round(wlim, 3)), ng, smooth, t_obs)

    def stars(self, z, w):
        k = (z > self.zg[0]) & (z < self.zg[-1]) & (w > self.wg[0]) & (w < self.wg[-1])
        return np.c_[z[k] / self.sz, w[k] / self.sw]

    def maps(self, logf0, P):
        """f0, f(t_obs) and the coarse-grained df/dt [per Myr], flattened."""
        with torch.no_grad():
            f0 = torch.exp(logf0(torch.tensor(self.Z.ravel()), torch.tensor(self.W.ravel()))).numpy()
        f = H._f_values(logf0, P, self.Z, self.W).numpy()
        return dict(f0=f0, f=f, dfdt=np.asarray(self.F.dfdt(logf0, P)))

    def emd(self, fa, fb):
        return sliced_w1(self.X, fa, self.X, fb)

    def kr(self, d):
        return kr_norm(self.X, d * self.pix)

    def draw(self, fmap, n, rng):
        i = rng.choice(fmap.size, n, p=fmap / fmap.sum())
        return np.c_[(self.Z.ravel()[i] + self.dz * (rng.random(n) - 0.5)) / self.sz,
                     (self.W.ravel()[i] + self.dw * (rng.random(n) - 0.5)) / self.sw]

    def gof(self, fmap, n_null=100, seed=0):
        """EMD of the observed stars vs the map, and its null (stars drawn from the map)."""
        rng = np.random.default_rng(seed)
        n = len(self.Xo)
        T = sliced_w1(self.Xo, np.ones(n), self.X, fmap)
        null = np.array([sliced_w1(self.draw(fmap, n, rng), np.ones(n), self.X, fmap)
                         for _ in range(n_null)])
        lp = math.log((1 + np.sum(null >= T)) / (1 + n_null))
        out = dict(T=T, null=null, p=math.exp(lp), sigma=sigma_from_logp(lp), extrapolated=False)
        if np.sum(null >= T) < 3:                    # beyond the draws: Gaussian tail of the null
            lp = min(float(norm.logsf((T - null.mean()) / null.std(ddof=1))), lp)
            out.update(p=math.exp(lp), sigma=sigma_from_logp(lp), extrapolated=True)
        return out


# ---- fits -------------------------------------------------------------------------
def make_fit(name, family, n_f0, h, rho, cov, logf0, note=""):
    """A fit: `name` (shown in every title), `family` (its f0 model), n_f0 = number of
    f0 parameters (the potential adds 2), (h, rho), cov = 2x2 covariance of (ln h,
    ln rho) or None, logf0 = torch log f0(z, w)."""
    return dict(name=name, family=family, n_f0=int(n_f0), h=float(h), rho=float(rho),
                cov=None if cov is None else np.asarray(cov, float), logf0=logf0, note=note)


def cov_from_sigmas(h, rho, sig_h, sig_rho, corr):
    """Covariance of (ln h, ln rho) from linear sigmas and their correlation."""
    if sig_h is None or sig_rho is None or corr is None:
        return None
    a, b = sig_h / h, sig_rho / rho
    return np.array([[a * a, corr * a * b], [corr * a * b, b * b]])


def potential_test(fit, h_true, rho_true):
    """Pulls of h and rho and the joint n-sigma / p of the truth (2 dof)."""
    C = fit["cov"]
    if C is None:
        return dict(sig_h=None, sig_rho=None, corr=None, pull_h=None, pull_rho=None,
                    chi2=None, sigma=None, p=None)
    sh, sr = fit["h"] * math.sqrt(C[0, 0]), fit["rho"] * math.sqrt(C[1, 1])
    d = np.log([h_true, rho_true]) - np.log([fit["h"], fit["rho"]])
    chi2 = float(d @ np.linalg.solve(C, d))
    return dict(sig_h=sh, sig_rho=sr, corr=C[0, 1] / math.sqrt(C[0, 0] * C[1, 1]),
                pull_h=(fit["h"] - h_true) / sh, pull_rho=(fit["rho"] - rho_true) / sr,
                chi2=chi2, sigma=H.chi2_to_sigma(chi2, 2), p=math.exp(-0.5 * chi2))


def phi_band(fit, z, potential):
    """Phi(z) of the fit and its 1-sigma band (linear propagation of the (ln h, ln rho)
    covariance); potential(z, h, rho) -> Phi."""
    phi = potential(z, fit["h"], fit["rho"])
    if fit["cov"] is None:
        return phi, None
    eps = 1e-4
    J = np.c_[(potential(z, fit["h"] * math.exp(eps), fit["rho"]) - phi) / eps,
              (potential(z, fit["h"], fit["rho"] * math.exp(eps)) - phi) / eps]
    return phi, np.sqrt(np.einsum("ia,ab,ib->i", J, fit["cov"], J))


# ---- the reference: the right-family model refitted on independent data sets ------
def _seed_job(job):
    data, fitter, seed, N, t_obs = job
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    from experiments import cosh_dm
    cosh_dm.set_t_obs(t_obs)
    z, w = data(N, seed)
    r = fitter(z, w)
    return seed, {k: r[k] for k in ("h", "rho", "cov", "th", "nll") if k in r}


def seed_fits(tag, data, fitter, seeds, N=20000, t_obs=None, workers=2, force=False):
    """fitter(z, w) -> dict(h, rho, cov, th, nll) on data(N, seed) for every seed,
    cached to results/<tag>_N<N>_seedfits.pkl (list of dicts with the seed).  `data`
    and `fitter` must be module-level (they go to spawned workers; ~1.7 GB each)."""
    from multiprocessing import get_context
    from experiments import RESULTS_DIR
    path = os.path.join(RESULTS_DIR, f"{tag}_N{N}_seedfits.pkl")
    if not force and os.path.exists(path):
        return pickle.load(open(path, "rb"))
    jobs = [(data, fitter, int(s), int(N), float(t_obs)) for s in seeds]
    out = []
    with get_context("spawn").Pool(min(workers, len(jobs))) as p:
        for seed, r in p.imap_unordered(_seed_job, jobs):
            out.append(dict(seed=seed, **r))
            print(f"  {tag} seed {seed}: h = {r['h']:.2f}, rho = {r['rho']:.5f}", flush=True)
    out.sort(key=lambda r: r["seed"])
    pickle.dump(out, open(path, "wb"))
    return out


def reference(tag, grid, truth, fits, logf0_of, pot_of, force=False):
    """The distances to the truth of the right-family refits `fits` (seed_fits), on
    `grid`: d_f0, d_f (EMD) and d_dfdt (KR), and the pixel scatter over the refits of
    each map (sd_f0, sd_f, sd_dfdt: the sigma maps of the pull maps).  logf0_of(r) /
    pot_of(r) build the refit's f0 / potential.  Cached to
    results/<tag>_reference.pkl (keyed by the grid)."""
    from experiments import RESULTS_DIR
    path = os.path.join(RESULTS_DIR, f"{tag}_reference.pkl")
    if not force and os.path.exists(path):
        R = pickle.load(open(path, "rb"))
        if R["key"] == grid.key and len(R["seeds"]) == len(fits):
            return R
    d = {k: [] for k in ("f0", "f", "dfdt")}
    s1 = {k: 0.0 for k in d}
    s2 = {k: 0.0 for k in d}
    for r in fits:
        m = grid.maps(logf0_of(r), pot_of(r))
        d["f0"].append(grid.emd(m["f0"], truth["f0"]))
        d["f"].append(grid.emd(m["f"], truth["f"]))
        d["dfdt"].append(grid.kr(m["dfdt"] - truth["dfdt"]))
        for k in d:
            s1[k] = s1[k] + m[k]
            s2[k] = s2[k] + m[k] ** 2
    n = len(fits)
    R = dict(key=grid.key, seeds=[r["seed"] for r in fits], h=np.array([r["h"] for r in fits]),
             rho=np.array([r["rho"] for r in fits]),
             **{f"d_{k}": np.array(v) for k, v in d.items()},
             **{f"sd_{k}": np.sqrt(np.maximum(s2[k] / n - (s1[k] / n) ** 2, 0) * n / (n - 1))
                for k in d})
    pickle.dump(R, open(path, "wb"))
    return R


# ---- evaluate fits ---------------------------------------------------------------
def evaluate(fit, grid, truth, ref, h_true, rho_true, pot_cls, n_null=100):
    """Every test of one fit: maps, potential pulls, EMD vs truth (+ p vs the
    reference) and vs the data (+ p vs the null).  pot_cls(h, rho) -> hop_hdm.Pot."""
    m = grid.maps(fit["logf0"], pot_cls(fit["h"], fit["rho"]))
    acc = {}
    for k in ("f0", "f", "dfdt"):
        dk = grid.kr(m[k] - truth[k]) if k == "dfdt" else grid.emd(m[k], truth[k])
        acc[k] = dict(d=dk, **ref_pvalue(dk, ref[f"d_{k}"]))
    return dict(name=fit["name"], maps=m, pot=potential_test(fit, h_true, rho_true),
                acc=acc, gof=grid.gof(m["f"], n_null=n_null))


def evaluate_all(fits, grid, truth, ref, h_true, rho_true, pot_cls, cache=None, n_null=100):
    """evaluate() every fit, cached by (name, h, rho, grid) in `cache` (a path)."""
    store = {}
    if cache is not None and os.path.exists(cache):
        store = pickle.load(open(cache, "rb"))
    out, dirty = [], False
    for f in fits:
        key = (f["name"], round(f["h"], 6), round(f["rho"], 9), grid.key, n_null,
               None if f["cov"] is None else tuple(np.round(f["cov"].ravel(), 12)))
        if key not in store:
            store[key] = evaluate(f, grid, truth, ref, h_true, rho_true, pot_cls, n_null)
            dirty = True
        ev = store[key]
        ev["pot"] = potential_test(f, h_true, rho_true)
        for k in ("f0", "f", "dfdt"):                # p-values always against the CURRENT reference
            ev["acc"][k].update(ref_pvalue(ev["acc"][k]["d"], ref[f"d_{k}"]))
        out.append(ev)
    if dirty and cache is not None:
        pickle.dump(store, open(cache, "wb"))
    return out


def summary_table(fits, evals):
    """One row per fit: potential in sigma, EMD p-values (with n-sigma)."""
    import pandas as pd
    rows = []
    for f, e in zip(fits, evals):
        pt = e["pot"]
        s = lambda v, k=1: None if v is None else round(v, k)
        rows.append({
            "fit": f["name"], "f0 model": f["family"], "#f0 params (+2 potential)": f["n_f0"],
            "h [pc]": round(f["h"], 1), "sigma_h": s(pt["sig_h"]), "(h-250)/sigma_h": s(pt["pull_h"]),
            "rho [Msun/pc^3]": round(f["rho"], 5), "sigma_rho": s(pt["sig_rho"], 5),
            "(rho-0.01)/sigma_rho": s(pt["pull_rho"]),
            "POTENTIAL (h,rho) jointly": "n/a" if pt["sigma"] is None else
            f"{pt['sigma']:.1f}σ (p = {pt['p']:.2g})",
            "f0 vs truth (EMD)": fmt_p(e["acc"]["f0"]),
            "f(t_obs) vs truth (EMD)": fmt_p(e["acc"]["f"]),
            "f(t_obs) vs DATA (EMD)": fmt_p(e["gof"]),
            "df/dt vs truth (KR)": fmt_p(e["acc"]["dfdt"])})
    return pd.DataFrame(rows).set_index("fit")


# ---- put any fit into a notebook result, so the common.plot_* views draw it --------
def add_to_res(res, fit, pot_cls):
    """A res["models"] entry for `fit` (as hop_hdm.assemble_hop_result builds for the
    flows): f0 on the t=0 grid, f on the t_obs grid, marginals, the displayed stars
    back-integrated in the fitted potential, + logf0 and the sigmas (hop_hdm hooks)."""
    P = pot_cls(fit["h"], fit["rho"])

    def dens0(zz, ww):
        with torch.no_grad():
            return torch.exp(fit["logf0"](torch.as_tensor(np.asarray(zz, float)),
                                          torch.as_tensor(np.asarray(ww, float)))).numpy()
    zg0, wg0, zgt, wgt = res["zg0"], res["wg0"], res["zgt"], res["wgt"]
    ZG0, WG0 = np.meshgrid(zg0, wg0)
    ZGt, WGt = np.meshgrid(zgt, wgt)
    fit0 = dens0(ZG0.ravel(), WG0.ravel()).reshape(ZG0.shape)
    z0e, w0e = P.back_np(ZGt.ravel(), WGt.ravel())
    fitt = dens0(z0e, w0e).reshape(ZGt.shape)
    zb, wb = P.back_np(res["z_obs"], res["w_obs"])
    pt = potential_test(fit, res["h_true"], res["rho_true"])
    return dict(kind="", label=fit["name"], n=fit["n_f0"], h=fit["h"], rho=fit["rho"],
                fit0=fit0, fitt=fitt, z0=zb, w0=wb, featured=True, logf0=fit["logf0"],
                fit_z0=fit0.sum(0) * (wg0[1] - wg0[0]), fit_w0=fit0.sum(1) * (zg0[1] - zg0[0]),
                fit_zt=fitt.sum(0) * (wgt[1] - wgt[0]), fit_wt=fitt.sum(1) * (zgt[1] - zgt[0]),
                sig_h=pt["sig_h"], sig_rho=pt["sig_rho"], corr_hrho=pt["corr"])


# ---- figures ------------------------------------------------------------------------
_CB = r"$\partial f/\partial t$  [Myr$^{-1}$ pc$^{-1}$ (km/s)$^{-1}$]"


def _pull_map(fit_map, true_map, sd, f_true):
    """(fit - truth) / sigma where there are stars and the reference scatter is resolved."""
    ok = (f_true > 1e-3 * f_true.max()) & (sd > 1e-6 * np.abs(sd).max())
    return np.where(ok, (fit_map - true_map) / np.where(ok, sd, 1.0), np.nan)


def _imshow(ax, grid, arr, title, v, cmap="RdBu_r"):
    im = ax.imshow(np.asarray(arr).reshape(grid.shape), origin="lower", aspect="auto", cmap=cmap,
                   extent=(grid.zg[0], grid.zg[-1], grid.wg[0], grid.wg[-1]), vmin=-v, vmax=v)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(r"$z$ [pc]"); ax.set_ylabel(r"$w$ [km/s]")
    return im


def results_header(fit, ev):
    """Two text lines: the potential in sigma, and the four EMD p-values."""
    pt = ev["pot"]
    if pt["sigma"] is None:
        pot = (f"$h={fit['h']:.1f}$ pc, $\\rho={fit['rho']:.5f}$ (no σ: "
               + (fit["note"] or "no covariance") + ")")
    else:
        pot = (f"$h={fit['h']:.1f}\\pm{pt['sig_h']:.1f}$ pc ({pt['pull_h']:+.1f}σ),   "
               f"$\\rho={fit['rho']:.5f}\\pm{pt['sig_rho']:.5f}$ ({pt['pull_rho']:+.1f}σ),   "
               f"POTENTIAL $(h,\\rho)$ jointly {pt['sigma']:.1f}σ (p = {pt['p']:.2g})")
    emd = (f"EMD:  $f_0$ vs truth {fmt_p(ev['acc']['f0'])}   |   $f(t_{{\\rm obs}})$ vs truth "
           f"{fmt_p(ev['acc']['f'])}   |   $f(t_{{\\rm obs}})$ vs DATA {fmt_p(ev['gof'])}   |   "
           f"$\\partial f/\\partial t$ vs truth {fmt_p(ev['acc']['dfdt'])}")
    return pot, emd


def plot_fit_report(fit, ev, m, res, grid, truth, ref, potential, fig_name, t_lab):
    """One figure per fit.  Row 1: z and w marginals at t=0 and t_obs (data grey, truth
    dashed, fit red).  Row 2: Phi_fit - Phi_true with the fit's 1-sigma band; true,
    fitted df/dt; df/dt pull.  Row 3: f0 and f(t_obs) pulls (fit - truth over the
    scatter of the right-family refits); the EMD to the data against its null; the
    distances to the truth against the right-family refits."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 4, figsize=(23, 16), layout="constrained")
    for j, (gk, tk, fk, dk, xl, ttl) in enumerate((
            ("zg0", "true_z0", "fit_z0", "z0_data", r"$z$ [pc]", r"$z$ marginal of $f_0$ ($t=0$)"),
            ("wg0", "true_w0", "fit_w0", "w0_data", r"$w$ [km/s]", r"$w$ marginal of $f_0$ ($t=0$)"),
            ("zgt", "true_zt", "fit_zt", "z_data", r"$z$ [pc]", r"$z$ marginal of $f$ at " + t_lab),
            ("wgt", "true_wt", "fit_wt", "w_data", r"$w$ [km/s]", r"$w$ marginal of $f$ at " + t_lab))):
        a = ax[0, j]
        a.hist(res[dk], bins=60, density=True, color="0.75", alpha=0.6,
               label="data" + (" (back-integrated in the TRUE potential)" if j < 2 else ""))
        a.plot(res[gk], res[tk], "k--", lw=2.0, label="truth")
        a.plot(res[gk], m[fk], color="C3", lw=2.0, label="fit")
        a.set_xlabel(xl); a.set_ylabel("density"); a.set_title(ttl, fontsize=11)
    ax[0, 0].legend(fontsize=9)
    # potential
    a = ax[1, 0]
    z = np.linspace(grid.zg[0], grid.zg[-1], 300)
    ptrue = potential(z, res["h_true"], res["rho_true"])
    phi, sg = phi_band(fit, z, potential)
    a.axhline(0, color="k", ls="--", lw=1.5, label="truth")
    a.plot(z, phi - ptrue, color="C3", lw=2, label=r"$\Phi_{\rm fit}-\Phi_{\rm true}$")
    if sg is not None:
        a.fill_between(z, phi - ptrue - sg, phi - ptrue + sg, color="C3", alpha=0.25,
                       label=r"fit $\pm1\sigma$ (from its $(h,\rho)$ covariance)")
    a.set_xlabel(r"$z$ [pc]"); a.set_ylabel(r"$\Phi_{\rm fit}-\Phi_{\rm true}$ [(km/s)$^2$]")
    a.set_title(r"potential: fit $-$ truth, with the fit's $\pm1\sigma$ band", fontsize=11)
    a.legend(fontsize=9, loc="upper center")
    # df/dt
    vm = float(np.abs(truth["dfdt"]).max())
    im = _imshow(ax[1, 1], grid, truth["dfdt"], r"TRUE $\partial f/\partial t$", vm)
    _imshow(ax[1, 2], grid, ev["maps"]["dfdt"], r"FITTED $\partial f/\partial t$ (own $f_0$, own $\Phi$)", vm)
    fig.colorbar(im, ax=ax[1, 1:3], label=_CB, shrink=0.6, location="bottom", aspect=40)
    imp = _imshow(ax[1, 3], grid, _pull_map(ev["maps"]["dfdt"], truth["dfdt"], ref["sd_dfdt"], truth["f"]),
                  r"$\partial f/\partial t$ pull = (fit $-$ truth) / $\sigma$", 5)
    _imshow(ax[2, 0], grid, _pull_map(ev["maps"]["f0"], truth["f0"], ref["sd_f0"], truth["f0"]),
            r"$f_0$ pull = (fit $-$ truth) / $\sigma$", 5)
    _imshow(ax[2, 1], grid, _pull_map(ev["maps"]["f"], truth["f"], ref["sd_f"], truth["f"]),
            r"$f(t_{\rm obs})$ pull = (fit $-$ truth) / $\sigma$", 5)
    fig.colorbar(imp, ax=ax[1, 3], shrink=0.9, location="bottom", aspect=25,
                 label=r"pull [$\sigma$ = pixel scatter of the right-family refits]")
    fig.colorbar(imp, ax=ax[2, 0:2], shrink=0.6, location="bottom", aspect=40, label=r"pull [$\sigma$]")
    # EMD vs the data
    a = ax[2, 2]
    g = ev["gof"]
    a.hist(g["null"], bins=20, color="0.6", label="null: N stars drawn from the fit")
    a.axvline(g["T"], color="C3", lw=2.5, label=f"observed stars: {g['T']:.4f}")
    a.set_xlabel("EMD(stars, fitted $f(t_{\\rm obs})$) [data-sd units]")
    a.set_title(r"$f(t_{\rm obs})$ vs DATA: " + fmt_p(g), fontsize=11)
    a.legend(fontsize=9)
    if g["T"] > 3 * g["null"].max():
        a.set_xscale("log")
    # distances to the truth vs the right-family refits
    a = ax[2, 3]
    for i, (k, lab) in enumerate((("f0", r"$f_0$ (EMD)"), ("f", r"$f(t_{\rm obs})$ (EMD)"),
                                  ("dfdt", r"$\partial f/\partial t$ (KR)"))):
        r = ref[f"d_{k}"]
        med = np.median(r)
        a.plot(r / med, np.full(len(r), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(r)),
               "o", color="0.55", ms=4, label="right-family refits" if i == 0 else None)
        d = ev["acc"][k]["d"]
        a.plot(max(d / med, 1e-3), i, "D", color="C3", ms=11, label="this fit" if i == 0 else None)
        a.text(1.02, i, fmt_p(ev["acc"][k]), transform=a.get_yaxis_transform(), va="center", fontsize=9)
    a.set_yticks([0, 1, 2]); a.set_yticklabels([r"$f_0$ (EMD)", r"$f(t_{\rm obs})$ (EMD)",
                                                r"$\partial f/\partial t$ (KR)"])
    a.set_xscale("log"); a.set_xlabel("distance to the truth / median of the refits")
    a.set_title(f"vs TRUTH: against the right-family model refitted on {len(ref['seeds'])} data sets",
                fontsize=11)
    a.legend(fontsize=9, loc="lower left")
    pot, emd = results_header(fit, ev)
    fig.suptitle(f"{fig_name}\n{pot}\n{emd}", fontsize=15, fontweight="bold", linespacing=1.7)
    plt.show()
    return fig


def plot_dfdt_overview(fits, evals, grid, truth, ref, fig_name, per_fig=5):
    """df/dt of every fit: row 1 the fitted map, row 2 fit - truth, row 3 the pull;
    first column the truth, the sigma map and where the stars are."""
    import matplotlib.pyplot as plt
    vm = float(np.abs(truth["dfdt"]).max())
    figs = []
    for c0 in range(0, len(fits), per_fig):
        chunk = list(zip(fits, evals))[c0:c0 + per_fig]
        fig, ax = plt.subplots(3, len(chunk) + 1, figsize=(4.3 * (len(chunk) + 1), 12.5),
                               layout="constrained", squeeze=False)
        im0 = _imshow(ax[0, 0], grid, truth["dfdt"], r"TRUE $\partial f/\partial t$", vm)
        ax[1, 0].imshow(ref["sd_dfdt"].reshape(grid.shape), origin="lower", aspect="auto", cmap="Blues",
                        extent=(grid.zg[0], grid.zg[-1], grid.wg[0], grid.wg[-1]))
        ax[1, 0].set_title(r"$\sigma$ of $\partial f/\partial t$ (scatter of the refits)", fontsize=11)
        ax[2, 0].imshow(truth["f"].reshape(grid.shape), origin="lower", aspect="auto", cmap="Greys",
                        extent=(grid.zg[0], grid.zg[-1], grid.wg[0], grid.wg[-1]))
        ax[2, 0].set_title(r"true $f(t_{\rm obs})$ (where the stars are)", fontsize=11)
        for j, (f, e) in enumerate(chunk, start=1):
            _imshow(ax[0, j], grid, e["maps"]["dfdt"], f["name"], vm)
            im1 = _imshow(ax[1, j], grid, e["maps"]["dfdt"] - truth["dfdt"], "fit $-$ truth", vm)
            pm = _pull_map(e["maps"]["dfdt"], truth["dfdt"], ref["sd_dfdt"], truth["f"])
            im2 = _imshow(ax[2, j], grid, pm, f"pull:  median |pull| {np.nanmedian(np.abs(pm)):.1f}, "
                          f"max {np.nanmax(np.abs(pm)):.0f}\nKR test: {fmt_p(e['acc']['dfdt'])}", 5)
        fig.colorbar(im0, ax=ax[0, :], label=_CB, shrink=0.8)
        fig.colorbar(im1, ax=ax[1, 1:], label=_CB, shrink=0.8)
        fig.colorbar(im2, ax=ax[2, 1:], label=r"pull [$\sigma$]", shrink=0.8)
        fig.suptitle(fig_name + (f" (part {c0 // per_fig + 1})" if len(fits) > per_fig else ""),
                     fontsize=15, fontweight="bold")
        plt.show()
        figs.append(fig)
    return figs


def plot_scorecard(fits, evals, fig_name):
    """n-sigma of every test of every fit (one panel per test; 2 and 3 sigma marked)."""
    import matplotlib.pyplot as plt
    tests = (("POTENTIAL\n$(h,\\rho)$ jointly", lambda e: e["pot"]["sigma"]),
             ("$f_0$ vs truth\n(EMD)", lambda e: e["acc"]["f0"]["sigma"]),
             ("$f(t_{\\rm obs})$ vs truth\n(EMD)", lambda e: e["acc"]["f"]["sigma"]),
             ("$f(t_{\\rm obs})$ vs DATA\n(EMD)", lambda e: e["gof"]["sigma"]),
             ("$\\partial f/\\partial t$ vs truth\n(KR)", lambda e: e["acc"]["dfdt"]["sigma"]))
    names = [f["name"] for f in fits]
    fig, ax = plt.subplots(1, len(tests), figsize=(4.0 * len(tests) + 3, 0.55 * len(fits) + 2.2),
                           sharey=True, layout="constrained")
    y = np.arange(len(fits))[::-1]
    for a, (lab, get) in zip(ax, tests):
        v = [get(e) for e in evals]
        x = [np.nan if s is None else max(s, 0.05) for s in v]
        a.barh(y, x, color="#2a78d6", height=0.6)
        for yi, s in zip(y, v):
            a.text(max(s, 0.05) * 1.08 if s is not None else 0.06, yi,
                   "n/a" if s is None else f"{s:.1f}σ", va="center", fontsize=9)
        for t in (2, 3):
            a.axvline(t, color="0.3", ls=":" if t == 2 else "--", lw=1)
        a.set_xscale("log"); a.set_xlim(0.05, max(5, np.nanmax(x) * 3))
        a.set_title(lab, fontsize=11); a.set_xlabel("n-σ (dotted 2σ, dashed 3σ)")
    ax[0].set_yticks(y); ax[0].set_yticklabels(names, fontsize=10)
    fig.suptitle(fig_name, fontsize=14, fontweight="bold")
    plt.show()
    return fig


def plot_emd_nulls(fits, evals, ref, fig_name):
    """How each p-value is obtained: the three reference distributions (right-family
    refits) with every fit's distance, and the data-test null of every fit."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(24, 5.5), layout="constrained")
    for a, (k, lab) in zip(ax[:3], (("f0", "$f_0$: EMD(fit, truth)"),
                                    ("f", "$f(t_{\\rm obs})$: EMD(fit, truth)"),
                                    ("dfdt", "$\\partial f/\\partial t$: KR(fit $-$ truth)"))):
        r = ref[f"d_{k}"]
        zero = 1e-6 * r.min()                        # below this a distance is 0 up to rounding
        lo = min(r.min(), *[e["acc"][k]["d"] for e in evals if e["acc"][k]["d"] > zero]) / 2
        hi = max(r.max(), *[e["acc"][k]["d"] for e in evals]) * 2
        a.hist(r, bins=np.geomspace(max(lo, r.min() / 3), r.max() * 1.5, 18), color="0.65",
               label=f"right-family refits ({len(r)} data sets)")
        for i, (f, e) in enumerate(zip(fits, evals)):
            d = e["acc"][k]["d"]
            if d > zero:
                a.axvline(d, color=f"C{i % 10}", lw=1.8, label=f"{f['name']}: {fmt_p(e['acc'][k])}")
            else:
                a.plot([], [], color=f"C{i % 10}", lw=1.8, label=f"{f['name']}: distance 0 (not drawn)")
        a.set_xscale("log"); a.set_xlim(lo, hi)
        a.set_title(lab, fontsize=12); a.set_xlabel("distance [data-sd units" + (" / Myr]" if k == "dfdt" else "]"))
        a.legend(fontsize=7)
    a = ax[3]
    for i, (f, e) in enumerate(zip(fits, evals)):
        g = e["gof"]
        a.plot(np.sort(g["null"]), np.linspace(0, 1, len(g["null"])), color=f"C{i % 10}", lw=1, alpha=0.6)
        a.axvline(g["T"], color=f"C{i % 10}", lw=1.8, label=f"{f['name']}: {fmt_p(g)}")
    a.set_xscale("log"); a.set_xlabel("EMD(observed stars, fitted $f(t_{\\rm obs})$)")
    a.set_ylabel("cumulative fraction of the null draws")
    a.set_title("$f(t_{\\rm obs})$ vs DATA: each fit's null (thin) and the observed value", fontsize=12)
    a.legend(fontsize=7)
    fig.suptitle(fig_name, fontsize=14, fontweight="bold")
    plt.show()
    return fig


def scale_scan(res, zlim, wlim, scales, cache=None, ng=160):
    """The coarse-graining scale of df/dt, checked on the TRUTH at each scale (x the
    local inter-star spacing): kernel at the median star, the finite-difference
    check KR([f(t+1) - f(t-1)]/2 - df/dt) / KR(df/dt), the Boltzmann cancellation
    |w df/dz| / |df/dt|, and the KR size of the true df/dt.  Cached to `cache`."""
    import pandas as pd
    if cache is not None and os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    zg, wg = np.linspace(*zlim, ng), np.linspace(*wlim, ng)
    Z, W = np.meshgrid(zg, wg)
    sz, sw = np.std(res["z_data"]), np.std(res["w_data"])
    X = np.c_[Z.ravel() / sz, W.ravel() / sw]
    pix = (zg[1] - zg[0]) / sz * (wg[1] - wg[0]) / sw
    lp, Pt, t_obs = H.true_logf0(res), H.res_pot(res), res["t_obs"]
    rows = []
    for s in scales:
        F = H._Fields(zg, wg, res["z_data"], res["w_data"], s)
        _, _, _, _, _, (d, tz) = F.grads_ext(lp, Pt, [
            lambda fz, fw, z, w: H._dfdt(fz, fw, z, w, Pt),
            lambda fz, fw, z, w: -w * fz * H.sim.MYR_TO_TUNIT])
        fd = (F.values(lp, Pt, t_obs + 1.0) - F.values(lp, Pt, t_obs - 1.0)) / 2.0
        d, tz, fd = np.asarray(d), np.asarray(tz), np.asarray(fd)
        kr_true = kr_norm(X, d * pix)
        rows.append({"scale (x inter-star spacing)": f"{s:g}x",
                     "kernel at the median star": f"{s * F.ell_med[0]:.0f} pc x {s * F.ell_med[1]:.1f} km/s",
                     "finite-difference check (KR ratio)": kr_norm(X, (fd - d) * pix) / kr_true,
                     "cancellation |w df/dz| / |df/dt|": np.linalg.norm(tz) / np.linalg.norm(d),
                     "KR size of the true df/dt [data-sd / Myr]": kr_true})
    out = pd.DataFrame(rows).set_index("scale (x inter-star spacing)")
    if cache is not None:
        pickle.dump(out, open(cache, "wb"))
    return out
