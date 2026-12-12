"""How far is a fitted potential from the true one?  (Task 3 of the error-diagnosis extension, 2026-12-08.)

All metrics are taken on the z range the DATA cover: |z| <= z_max with z_max = the 95th percentile of |z_obs| of the
data set (z_range; ~570 pc for the shifted Gaussian, ~475 pc for the 10 + 20 mock), on the nodes of satellite_nn's z
grid (15 pc apart) with |z| >= Z_MIN = 50 pc (Phi -> 0 at the midplane, so a relative error is undefined there).

  chi2      = sum_k (Phi_fit(z_k) - Phi_true(z_k))^2 / sigma_Phi(z_k)^2
              sigma_Phi = the scatter of Phi over N_SAMP draws of (ln rho_dm, ln h) from the fit's covariance.
              The nodes are fully correlated (2 parameters move all of them), so this chi2 is NOT chi2-distributed
              with n_nodes degrees of freedom: chi2 / n_nodes is the mean squared pull of Phi, in sigma^2.
              `chi2_yard` uses the sigma_Phi of a common yardstick covariance instead (the static true-family fit
              of the same data set), so that fits whose own covariance is missing or conditional can be compared.
  rel_rms   = sqrt(mean(((Phi_fit - Phi_true) / Phi_true)^2))
  kz_rms    = the same for the vertical force K_z = dPhi/dz, which is also the relative error of the surface
              density Sigma(<|z|) = K_z / (2 pi G); `sigma_edge` = the relative error of Sigma(< z_max).

With a time-dependent NN every metric exists twice: for the static part alone ("..._static") and for the total
potential at the time of the snapshot, Phi_0 + Phi_NN(z, T_OBS) ("..._total"; both signs of z, the NN is not even).
"""
import math

import numpy as np
import torch

from experiments import satellite_nn as S

Z_MIN, Q_RANGE, N_SAMP = 50.0, 95.0, 1000


def z_range(z_obs, q=Q_RANGE):
    """The |z| range covered by the data: the q-th percentile of |z_obs| [pc]."""
    return float(np.percentile(np.abs(np.asarray(z_obs)), q))


def z_nodes(z_max, z_min=Z_MIN):
    """Indices of satellite_nn.ZGRID with z_min <= |z| <= z_max."""
    return np.where((np.abs(S.ZGRID) >= z_min) & (np.abs(S.ZGRID) <= z_max))[0]


def compare(phi_fit, phi_true, kz_fit, kz_true, sig_phi=None, sig_yard=None):
    """The metrics from arrays on the same z nodes (module docstring)."""
    d = phi_fit - phi_true
    out = dict(rel_rms=float(np.sqrt(np.mean((d / phi_true) ** 2))),
               kz_rms=float(np.sqrt(np.mean(((kz_fit - kz_true) / kz_true) ** 2))),
               sigma_edge=float(np.mean(((kz_fit - kz_true) / kz_true)[[0, -1]])), n_nodes=int(len(d)))
    for name, s in (("chi2", sig_phi), ("chi2_yard", sig_yard)):
        out[name] = float(np.sum((d / s) ** 2)) if s is not None and np.all(np.isfinite(s)) and np.all(s > 0) else float("nan")
    return out


def _nn_at_obs(rec):
    """(tanh S(z, T_OBS) on ZGRID, the NN force at T_OBS on ZGRID) of a "+NN" record (zeros without an NN)."""
    if rec.get("pot") != "nn":
        return np.zeros(S.N_GRID), np.zeros(S.N_GRID)
    P = S.TDPot.of(rec)
    phi_nn = P.phi_nn([S.T_OBS])[0]
    cap = S.ALPHA * (S.phi_static(S.ZGRID, rec["A"], rec["h"]) if S.NN_CAP == "local"
                     else S.phi_static(S.Z_EDGE, rec["A"], rec["h"]))
    with np.errstate(invalid="ignore", divide="ignore"):
        th = np.where(cap > 0, phi_nn / cap, 0.0)
    return th, P.nn_force(torch.tensor(S.ZGRID), S.T_OBS).numpy()


def sigma_phi(A, h, cov, idx, tanhS=None, n=N_SAMP, seed=0):
    """Scatter of Phi at the nodes idx over n draws of (ln A, ln h) ~ N((ln A, ln h), cov); with tanhS (local cap)
    of the total potential Phi_0 (1 + ALPHA tanh S), the NN's shape held."""
    if cov is None or not np.all(np.isfinite(cov)):
        return None
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        return None
    x = np.log([A, h]) + np.random.default_rng(seed).normal(size=(n, 2)) @ L.T
    z = S.ZGRID[idx]
    P = np.array([S.phi_static(z, math.exp(a), math.exp(b)) for a, b in x])
    if tanhS is not None and S.NN_CAP == "local":
        P = P * (1.0 + S.ALPHA * tanhS[idx])
    return P.std(0)


def metrics(rec, z_max, cov=None, cov_yard=None, yard=None):
    """Every metric of one fit record on |z| <= z_max.  `cov`: the covariance of (ln A, ln h) used for sigma_Phi
    (default: the record's own, else its cov_cond); `cov_yard` + `yard` = (A, h): the yardstick fit (module
    docstring).  Returns a flat dict: <metric>_static, and <metric>_total if the fit has an NN."""
    if cov is None:
        cov = rec.get("cov")
        if cov is None or not np.all(np.isfinite(cov)):
            cov = rec.get("cov_cond")
    idx = z_nodes(z_max)
    z = S.ZGRID[idx]
    A, h = rec["A"], rec["h"]
    pt, kt = S.phi_static(z), S.dphi_static(z, S.A_TRUE, S.H_TRUE)
    sy = sigma_phi(yard[0], yard[1], cov_yard, idx) if yard is not None else None
    out = dict(z_max=z_max)
    for k, v in compare(S.phi_static(z, A, h), pt, S.dphi_static(z, A, h), kt, sigma_phi(A, h, cov, idx), sy).items():
        out[k + "_static"] = v
    if rec.get("pot") == "nn":
        th, fnn = _nn_at_obs(rec)
        phi_tot = S.phi_static(z, A, h) + (S.TDPot.of(rec).phi_nn([S.T_OBS])[0])[idx]
        for k, v in compare(phi_tot, pt, S.dphi_static(z, A, h) + fnn[idx], kt, sigma_phi(A, h, cov, idx, th), sy).items():
            out[k + "_total"] = v
    return out


def node_pull2(rec, z_max, cov=None, cov_yard=None, yard=None):
    """(z nodes, [(Phi_fit - Phi_true) / sigma_Phi]^2 at them) of the potential `metrics` calls total (with an NN: the
    static part + Phi_NN at T_OBS) or else static; sigma_Phi from the fit's own covariance, else the yardstick's."""
    if cov is None:
        cov = rec.get("cov")
        if cov is None or not np.all(np.isfinite(cov)):
            cov = rec.get("cov_cond")
    idx = z_nodes(z_max)
    z = S.ZGRID[idx]
    A, h = rec["A"], rec["h"]
    phi, th = S.phi_static(z, A, h), None
    if rec.get("pot") == "nn":
        th = _nn_at_obs(rec)[0]
        phi = phi + (S.TDPot.of(rec).phi_nn([S.T_OBS])[0])[idx]
    sig = sigma_phi(A, h, cov, idx, th)
    if sig is None or not (np.all(np.isfinite(sig)) and np.all(sig > 0)):
        sig = sigma_phi(yard[0], yard[1], cov_yard, idx)
    return z, ((phi - S.phi_static(z)) / sig) ** 2


def chi2_red_both(z, pull2, z_stars, npar, z_min=Z_MIN):
    """The reduced chi2 of the potential counted in two ways on the same range (the nodes z): per height, every grid
    height once, chi2 / (N_heights - p); per star, every measured star in that range once, at its own height (pull2
    interpolated to it), chi2 / (N_stars - p).  Returns dict(n_grid, red_grid, n_star, red_star); nan when p >= N."""
    zs = np.asarray(z_stars)
    zs = zs[(np.abs(zs) >= z_min) & (np.abs(zs) <= np.abs(z).max())]
    red = lambda c, n: float(c / (n - npar)) if n > npar else float("nan")
    return dict(n_grid=int(len(z)), red_grid=red(np.sum(pull2), len(z)),
                n_star=int(len(zs)), red_star=red(np.sum(np.interp(zs, z, pull2)), len(zs)))


def chi2_title(b, npar):
    """The two-line panel title of chi2_red_both (the potential panel's only title: USER 2026-12-10)."""
    f = lambda v, n: f"{v:.2f}" if np.isfinite(v) else f"undefined ($p$ = {npar} ≥ {n})"
    return (f"$\\chi^2_{{\\rm red}}$ per height (each of the {b['n_grid']} grid heights counts once) = {f(b['red_grid'], b['n_grid'])}\n"
            f"$\\chi^2_{{\\rm red}}$ per star (each of the {b['n_star']:,} measured stars counts once) = {f(b['red_star'], b['n_star'])}".replace(",", " "))
