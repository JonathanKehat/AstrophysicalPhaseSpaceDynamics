"""Log-spline f0: a smooth, unconstrained density for f0 whose fit at a fixed potential is CONVEX.

    log f0(z, w) = -(u^2 + v^2) / 2 + th . phi(u, v) - log Z(th) - log(s_z s_w),
    u = (z - m_z) / s_z,  v = (w - m_w) / s_w

  phi = the nb x nb tensor products B_i(u) B_j(v) of uniform cubic B-splines, every one supported inside the box
  [-L_SPL, L_SPL]^2, which holds every star (|u|, |v| < 4.9 on the data): the correction is C2 and vanishes
  smoothly at the box edge, beyond which f0 is the fixed unit-Gaussian base (no free tail that could put mass
  where there are no stars).  Only the products expected to hold >= N_MIN of the N stars are kept (the box
  corners are empty: there the ML coefficient is -infinity).  `mirror`: f0(-z, w) = f0(z, w) (m_z = 0 and the
  products paired with their z-mirror images; the only option here that is an assumption on f0).  (m_z, s_z, m_w, s_w) = the mean and sd of the OBSERVED stars: a fixed change of
  units, not a parameter.  Z = the integral on a fine (u, v) grid over [-L_GRID, L_GRID]^2 (trapezoid = sum:
  the integrand vanishes at the edge, accurate to ~1e-8).

  No symmetry, no number of populations, no equilibrium: nb sets only the RESOLUTION (knot spacing
  2 L_SPL / (nb + 3) sd).  An exponential family: at fixed (rho_dm, h) the NLL is convex in th, so the f0 fit has
  ONE minimum, found exactly by Newton.  The fit of (rho_dm, h) is then a 2-D minimisation of the PROFILE
  P(rho_dm, h) = min_th NLL (its gradient = the partial derivative at th*, the envelope theorem), and the
  Hessian of P is the (rho_dm, h) Hessian marginalised over f0.  This removes the flow-parameter local minima
  (a few nats apart, the size of the whole h signal) that left the 16/32-parameter flows unconverged.
"""
import math
import os
import pickle
import time

import numpy as np
import torch

from experiments import cosh_dm as D
from experiments import satellite_nn as S

torch.set_default_dtype(torch.float64)

L_SPL = 5.5           # the spline box [-L_SPL, L_SPL]^2 [data sd]
L_GRID = 8.0          # the normalisation grid [-L_GRID, L_GRID]^2 [data sd]
N_NODE = 201          # grid nodes per axis (spacing 0.08 sd)
N_MIN = 3             # keep a spline only if >= N_MIN stars are expected in its support (under the base Gaussian):
                      # a spline over an empty corner of the box has no data, its coefficient runs to -infinity
LADDER = (4, 6, 8, 12, 16, 20)
SEEDS = (122, 3, 7)   # the median data set of the 32 first (satellite_steps.run_case)


def bspl(x, nb, L=L_SPL):
    """[nb, len(x)] uniform cubic B-splines, knots -L + k d (d = 2 L / (nb + 3)), each supported in [-L, L]."""
    s = (x[None, :] + L) / (2 * L / (nb + 3)) - torch.arange(nb, dtype=x.dtype)[:, None]
    b = torch.where(s < 1, s ** 3 / 6,
                    torch.where(s < 2, (-3 * s ** 3 + 12 * s ** 2 - 12 * s + 4) / 6,
                                torch.where(s < 3, (3 * s ** 3 - 24 * s ** 2 + 60 * s - 44) / 6, (4 - s) ** 3 / 6)))
    return torch.where((s >= 0) & (s < 4), b, torch.zeros_like(b))


def _phi(u, v, nb):
    """[len(u), nb^2] features."""
    return (bspl(u, nb)[:, None, :] * bspl(v, nb)[None, :, :]).reshape(nb * nb, -1).T


class LogSplineF0(torch.nn.Module):
    """The log-spline f0 (module docstring); `ref` = (m_z, s_z, m_w, s_w) of the observed stars."""

    def __init__(self, nb, ref, N=20000, mirror=False):
        super().__init__()
        self.nb, self.mirror = nb, mirror
        ref = np.asarray(ref, float).copy()
        if mirror:
            ref[0] = 0.0                                   # mirror about the midplane
        self.register_buffer("ref", torch.as_tensor(ref))
        g = torch.linspace(-L_GRID, L_GRID, N_NODE)
        b = bspl(g, nb) @ torch.exp(-0.5 * g ** 2) * float(g[1] - g[0]) / math.sqrt(2 * math.pi)
        keep = (N * torch.outer(b, b) >= N_MIN).reshape(-1)
        M = torch.eye(nb * nb)[:, keep]                    # full products -> kept features
        if mirror:                                         # pair (i, j) with (nb - 1 - i, j); keep one of each
            i, j = np.divmod(np.arange(nb * nb), nb)
            mi = (nb - 1 - i) * nb + j
            first = [k for k in range(nb * nb) if keep[k] and k <= mi[k]]
            M = torch.zeros(nb * nb, len(first))
            for c, k in enumerate(first):
                M[k, c] = 1.0
                M[mi[k], c] = 1.0
        self.register_buffer("M", M)
        self.th = torch.nn.Parameter(torch.zeros(M.shape[1]))     # start: the unit Gaussian
        U, V = torch.meshgrid(g, g, indexing="ij")
        self.register_buffer("U", U.reshape(-1))
        self.register_buffer("V", V.reshape(-1))
        self.register_buffer("G", self.phi(self.U, self.V))
        self.register_buffer("b0", -0.5 * (self.U ** 2 + self.V ** 2))
        self.log_dA = 2 * math.log(float(g[1] - g[0]))

    def uv(self, z, w):
        mz, sz, mw, sw = self.ref
        return (z - mz) / sz, (w - mw) / sw

    def phi(self, u, v):
        return _phi(u, v, self.nb) @ self.M

    def feats(self, z, w):
        """(spline features [N, n_kept], base log-density [N]) of the stars."""
        u, v = self.uv(z, w)
        return self.phi(u, v), -0.5 * (u ** 2 + v ** 2)

    def log_norm(self, th):
        """log Z(th) + log(s_z s_w): the normaliser of the density in (z, w)."""
        return torch.logsumexp(self.b0 + self.G @ th, 0) + self.log_dA + torch.log(self.ref[1] * self.ref[3])

    def nll_at(self, fb, th):
        F, b = fb
        return -(F @ th + b).sum() + F.shape[0] * self.log_norm(th)

    def log_prob(self, z, w):
        F, b = self.feats(z, w)
        return F @ self.th + b - self.log_norm(self.th)

    @torch.no_grad()
    def newton(self, fb, n_iter=60, tol=1e-11):
        """th* = argmin of the (convex) NLL of the stars' features fb = feats(); Newton with backtracking from
        the current th.  Returns (NLL, Newton decrement)."""
        F, b = fb
        N, s, th, sb = F.shape[0], F.sum(0), self.th.detach().clone(), float(b.sum())

        def J(t):
            return float(-s @ t - sb + N * self.log_norm(t))
        Jc, dec = J(th), float("nan")
        for _ in range(n_iter):
            q = torch.softmax(self.b0 + self.G @ th, 0)
            m = q @ self.G
            H = N * ((self.G * q[:, None]).T @ self.G - torch.outer(m, m))
            g = -s + N * m
            lam = 1e-12 * float(torch.diagonal(H).mean())            # numerical jitter (collinear features)
            d = torch.linalg.solve(H + lam * torch.eye(len(th)), -g)
            dec = float(-g @ d)
            if dec < tol:
                break
            t = 1.0
            while t > 1e-8:
                Jn = J(th + t * d)
                if Jn <= Jc - 0.25 * t * dec:
                    break
                t *= 0.5
            th, Jc = th + t * d, Jn
        self.th.copy_(th)
        return Jc, dec

    def hess_th(self):
        """d2 NLL / d th2 per star (= Cov_q(phi), independent of the stars)."""
        with torch.no_grad():
            q = torch.softmax(self.b0 + self.G @ self.th, 0)
            m = q @ self.G
            return ((self.G * q[:, None]).T @ self.G - torch.outer(m, m)).numpy()

    def shape(self, th=None):
        """(m_z, m_w, rms s_z, rms s_w, excess kurtosis z, w) of the density th (torch, differentiable): the
        split-independent f0 numbers of satellite_steps_plots.MIX_SHAPE."""
        th = self.th if th is None else th
        q = torch.softmax(self.b0 + self.G @ th, 0)
        mz, sz, mw, sw = self.ref
        z, w = mz + sz * self.U, mw + sw * self.V
        out = []
        for x in (z, w):
            m = q @ x
            c2, c4 = q @ (x - m) ** 2, q @ (x - m) ** 4
            out.append((m, c2.sqrt(), c4 / c2 ** 2 - 3))
        return torch.stack([out[0][0], out[1][0], out[0][1], out[1][1], out[0][2], out[1][2]])


def profile_nll(zt, wt, f0, nn=None):
    """Torch P(ln A, ln h) = min_th NLL: the back-integrated cloud, th* by Newton (no graph), then the NLL at
    th* (its gradient in (ln A, ln h) = dP: envelope theorem)."""
    def nll(x):
        zb, wb = S.backint(zt, wt, torch.exp(x[0]), torch.exp(x[1]), nn)
        with torch.no_grad():
            f0.newton(f0.feats(zb, wb))
        return f0.nll_at(f0.feats(zb, wb), f0.th.detach())
    return nll


def full_hessian(zt, wt, f0, x, eps=1e-5):
    """Hessian of the NLL in (ln A, ln h, th) at (x, th*): the th block analytic, the (ln A, ln h) columns by
    central differences of the autograd gradient (th fixed at th*)."""
    th0 = f0.th.detach().clone()

    def grad(xx):
        t = torch.tensor(xx, requires_grad=True)
        th = th0.clone().requires_grad_(True)
        zb, wb = S.backint(zt, wt, torch.exp(t[0]), torch.exp(t[1]))
        J = f0.nll_at(f0.feats(zb, wb), th)
        J.backward()
        return np.concatenate([t.grad.numpy(), th.grad.numpy()])
    P = len(th0)
    H = np.zeros((2 + P, 2 + P))
    H[2:, 2:] = zt.numel() * f0.hess_th()
    for j in range(2):
        dx = np.zeros(2); dx[j] = eps
        H[:, j] = (grad(x + dx) - grad(x - dx)) / (2 * eps)
    H[:2, 2:] = H[2:, :2].T
    return 0.5 * (H + H.T)


def shape_sigma(f0, H, rel_cut=1e-10):
    """sd of the 6 shape numbers (delta method, every parameter marginalised: pseudo-inverse of H on its
    positive directions)."""
    lam, V = np.linalg.eigh(H)
    keep = lam > rel_cut * lam.max()
    C = (V[:, keep] / lam[keep]) @ V[:, keep].T
    th = f0.th.detach().clone().requires_grad_(True)
    J = torch.autograd.functional.jacobian(lambda t: f0.shape(t), th).numpy()
    Cth = C[2:, 2:]
    return np.sqrt(np.einsum("ij,jk,ik->i", J, Cth, J)), C[:2, :2], int((~keep).sum())


def true_nll(z, w):
    """NLL of the truth (true f0, true static potential) with the same integrator."""
    zt, wt = torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float))
    with torch.no_grad():
        zb, wb = S.backint(zt, wt, torch.tensor(S.A_TRUE), torch.tensor(S.H_TRUE))
        return -float(S.true_logf0(zb, wb).sum())


def nll_frozen(rec, z, w):
    """NLL of the frozen fit (its A, h, th) on the stars (z, w)."""
    f0 = LogSplineF0(rec["nb"], rec["ref"], rec["N"], rec.get("mirror", False))
    with torch.no_grad():
        f0.th.copy_(torch.as_tensor(rec["th"]))
        zb, wb = S.backint(torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float)),
                           torch.tensor(rec["A"]), torch.tensor(rec["h"]))
        return -float(f0.log_prob(zb, wb).sum())


def fit(z, w, nb, start=(S.A_TRUE, S.H_TRUE), log=print, mirror=False):
    """Log-spline f0 + static potential: (A, h) by cosh_dm.minimize_theta on the profile; then the full Hessian
    (f0 shape sigma, and the (ln A, ln h) covariance cross-check).  Returns a fit record."""
    t0 = time.time()
    zt, wt = torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float))
    ref = (float(np.mean(z)), float(np.std(z)), float(np.mean(w)), float(np.std(w)))
    f0 = LogSplineF0(nb, ref, len(z), mirror)
    nev = [0]
    prof = profile_nll(zt, wt, f0)

    def counted(x):
        nev[0] += 1
        return prof(x)
    x, f, cov, dec = D.minimize_theta(counted, np.log(start), S._TH_BOUNDS, scale=(0.01, 0.01))
    with torch.no_grad():
        J = float(prof(torch.tensor(x)))                    # th* at the optimum
    t1 = time.time()
    H = full_hessian(zt, wt, f0, x)
    ssd, cov_full, n_flat = shape_sigma(f0, H)
    with torch.no_grad():
        zb, wb = S.backint(zt, wt, torch.tensor(math.exp(x[0])), torch.tensor(math.exp(x[1])))
        u, v = f0.uv(zb, wb)
    rec = dict(f0=f"LS{nb}" + "m" * mirror, pot="static", nb=nb, mirror=mirror, ref=tuple(f0.ref.tolist()), N=len(z), A=math.exp(x[0]), h=math.exp(x[1]), cov=cov,
               cov_full=cov_full, nll=J, th=f0.th.detach().numpy().copy(), n_params=2 + len(f0.th),
               shape=f0.shape().detach().numpy(), shape_sd=ssd, n_flat=n_flat, newton_dec=dec,
               max_uv=float(max(u.abs().max(), v.abs().max())), n_eval=nev[0], wall_fit=t1 - t0,
               wall=time.time() - t0, start=tuple(start))
    log(f"  {rec['f0']} ({rec['n_params']} params): A = {rec['A']:.5f} +- {rec['A'] * math.sqrt(cov[0, 0]):.5f}, "
        f"h = {rec['h']:.2f} +- {rec['h'] * math.sqrt(cov[1, 1]):.2f}, NLL {J:.2f}, dec {dec:.1e}, "
        f"{nev[0]} evals, {t1 - t0:.0f}s + hess {time.time() - t1:.0f}s", flush=True)
    return rec


def profile_h(z, w, rec, hs):
    """P(h) with A re-minimised at each h (th profiled): the 1-D profile of h through the fit."""
    zt, wt = torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float))
    f0 = LogSplineF0(rec["nb"], rec["ref"], rec["N"], rec.get("mirror", False))
    with torch.no_grad():
        f0.th.copy_(torch.as_tensor(rec["th"]))
    prof = profile_nll(zt, wt, f0)
    out, lnA = [], math.log(rec["A"])
    for h in hs:
        def nll1(t, lh=math.log(h)):
            return prof(torch.stack([t[0], torch.tensor(lh)]))
        xa, fa, _, _ = D.minimize_theta(nll1, [lnA], [S._TH_BOUNDS[0]], scale=(0.01,), newton=10)
        out.append((float(h), math.exp(xa[0]), float(fa)))
        lnA = xa[0]
    return np.array(out)


# ---- the test: every ladder size on the 3 data sets ----------------------------------------------------
def _job(job):
    seed, nb, path, mirror = job
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    st = pickle.load(open(f"results/W2NN_steps_s{seed}_static.pkl", "rb"))
    z, w = st["z_obs"], st["w_obs"]
    g = next(r for r in st["fits"] if r["f0"] == "gauss")          # the blind start: the linear-f0 fit
    rec = fit(z, w, nb, start=(g["A"], g["h"]), log=lambda s, **k: print(f"[s{seed}] {s}", flush=True), mirror=mirror)
    rec["seed"] = seed
    rec["nll_vs_truth"] = rec["nll"] - true_nll(z, w)
    rec["heldout"] = np.array([nll_frozen(rec, *S.make_data(len(z), seed=s)) - true_nll(*S.make_data(len(z), seed=s))
                               for s in S.HELDOUT_SEEDS])
    print(f"[s{seed}] {rec['f0']}: NLL - truth {rec['nll_vs_truth']:.2f}, new stars {np.round(rec['heldout'], 1)}, "
          f"{rec['wall'] / 60:.1f} min", flush=True)
    pickle.dump(rec, open(path, "wb"))
    return rec


def run(seeds=SEEDS, ladder=LADDER, workers=2, tag="W2LS", mirror=False):
    """Every (seed, nb) fit (results/<tag>[m]_s<seed>_nb<nb>.pkl, cached)."""
    from multiprocessing import get_context
    tag = tag + "m" * mirror
    jobs = [(s, nb, f"results/{tag}_s{s}_nb{nb}.pkl", mirror) for nb in ladder for s in seeds]
    todo = [j for j in jobs if not os.path.exists(j[2])]
    if todo:
        with get_context("spawn").Pool(workers) as p:
            p.map(_job, todo, chunksize=1)
    return {(s, nb): pickle.load(open(p, "rb")) for s, nb, p, _ in jobs}


# ---- + the time-dependent NN potential (f0 still profiled) ------------------------------------------------
class LSFit(torch.nn.Module):
    """(A, h) [+ satellite_nn.TimeNN] with the log-spline f0 PROFILED: the spline is not a parameter of this
    module, every nll() re-fits it by Newton at the current potential.  So satellite_nn.lbfgs / fit_cov work on
    (A, h, NN) only, and the Hessian they give is already marginalised over f0."""

    def __init__(self, nb, ref, N, n_hidden=0, A=S.A_TRUE, h=S.H_TRUE, nn_seed=0, mirror=False):
        super().__init__()
        self.f0, self.pot, self.n_hidden = f"LS{nb}", "nn" if n_hidden else "static", n_hidden
        self.xA = torch.nn.Parameter(torch.tensor(math.log(A) / S.SA))
        self.xh = torch.nn.Parameter(torch.tensor(math.log(h / S.H_TRUE) / S.SH))
        self.nn = S.TimeNN(n_hidden, nn_seed) if n_hidden else None
        object.__setattr__(self, "spl", LogSplineF0(nb, ref, N, mirror))    # not a submodule: not optimised

    A, h = S.Fit.A, S.Fit.h

    def cloud(self, zt, wt):
        return S.backint(zt, wt, self.A(), self.h(), self.nn)

    def nll(self, zt, wt):
        zb, wb = self.cloud(zt, wt)
        with torch.no_grad():
            self.spl.newton(self.spl.feats(zb.detach(), wb.detach()))
        return self.spl.nll_at(self.spl.feats(zb, wb), self.spl.th.detach())


def lsfit_of(rec):
    m = LSFit(rec["nb"], rec["ref"], rec["N"], rec.get("n_hidden", 0), mirror=rec.get("mirror", False))
    m.load_state_dict(rec["state"])
    with torch.no_grad():
        m.spl.th.copy_(torch.as_tensor(rec["th"]))
    return m


def nll_frozen_nn(rec, z, w):
    """NLL of a frozen LSFit record (potential + NN + th as fitted) on the stars (z, w)."""
    m = lsfit_of(rec)
    with torch.no_grad():
        zb, wb = m.cloud(torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float)))
        return -float(m.spl.log_prob(zb, wb).sum())


def fit_nn(z, w, static_rec, n_hidden, max_iter=1200, log=print):
    """Log-spline f0 + static + TimeNN(n_hidden), from the static log-spline fit with the NN output 0
    (satellite_nn's BLIND start); joint L-BFGS over (A, h, NN) with f0 profiled, then the Hessian errors."""
    t0 = time.time()
    zt, wt = torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float))
    m = LSFit(static_rec["nb"], static_rec["ref"], len(z), n_hidden, static_rec["A"], static_rec["h"],
              mirror=static_rec.get("mirror", False))
    with torch.no_grad():
        m.spl.th.copy_(torch.as_tensor(static_rec["th"]))
    nev = [0]
    J = S.lbfgs(m, zt, wt, max_iter, counter=nev, reset=False)
    t1 = time.time()
    cov, info = S.fit_cov(m, zt, wt)
    with torch.no_grad():
        m.nll(zt, wt)                                      # th* back at the optimum after the Hessian
    rec = dict(f0=m.f0, pot="nn", nb=static_rec["nb"], mirror=static_rec.get("mirror", False), ref=static_rec["ref"],
               N=len(z), n_hidden=n_hidden,
               A=m.A().item(), h=m.h().item(), cov=cov, nll=J, th=m.spl.th.detach().numpy().copy(),
               state={k: v.detach().clone() for k, v in m.state_dict().items()}, info=info,
               shape=m.spl.shape().detach().numpy(), n_eval=nev[0], wall_fit=t1 - t0, wall=time.time() - t0)
    log(f"  LS{rec['nb']} + NN {4 * n_hidden}w: A = {rec['A']:.5f}, h = {rec['h']:.2f}, NLL {J:.2f} "
        f"(static {static_rec['nll']:.2f}), {nev[0]} evals, {(t1 - t0) / 60:.1f} min + hess "
        f"{(time.time() - t1) / 60:.1f} min", flush=True)
    return rec


def nn_share(rec):
    """Largest |Phi_NN| / Phi_0 over the data (satellite_nn's local cap is 10 %)."""
    m = lsfit_of(rec)
    with torch.no_grad():
        ts = torch.linspace(0.0, S.T_OBS, 801)
        F = m.nn.phi(ts, m.A(), m.h()) if hasattr(m.nn, "phi") else None
    if F is None:
        return float("nan")
    with torch.no_grad():
        P0 = S._phi0_t(S._ZG, m.A(), m.h())
        ok = S._ZG.abs() > 50.0
        return float((F[:, ok].abs() / P0[ok]).max())
