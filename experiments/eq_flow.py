"""Equilibrium-base flow: an f0 model for a PERTURBED disc.

A normalizing flow whose base density is an equilibrium disc instead of a unit
Gaussian:

    f0(z, w)  = f_eq(T(z, w)) |det dT/d(z, w)|
    f_eq(z, w) = sum_k pi_k exp(-E / s_k^2) / Z_k,     E = w^2/2 + Phi_0(z)
    T         = couplings o affine,   affine: z -> (z - zeta) e^-az,  w -> (w - mu) e^-aw

* f_eq depends on (z, w) only through the energy, so it is steady in Phi_0
  (Jeans' theorem: every equilibrium is a function of E).  It is a mixture of
  K isothermals with free weights and dispersions: by Bernstein's theorem any
  completely monotone DF of E is a mixture of exponentials.
* T is the perturbation that took the disc out of equilibrium.  The affine part
  holds a velocity kick mu (the Sagittarius-type impulse of Antoja+2018 and
  Binney & Schoenrich 2018), a displacement zeta and a breathing (scale) mode
  az, aw; L TinyCouplings (4 params each, zero-init) any smooth remainder.
* Phi_0 is the potential the disc was in equilibrium in: its own parameters
  (h0, rho0) by default -- then only the PHASE MIXING (the spiral) measures the
  (h, rho) the stars are back-integrated in -- or tied to (h, rho) (`tie`: a
  static potential; the bulk's vertical profile then measures it too).

A generic flow (Gaussian base, cosh_dm/hop_hdm) assumes f0 is a smooth blob in
Cartesian (z, w); a kicked two-population disc is not, and a flow flexible
enough to describe it also absorbs a wrong potential (gaia_spiral notebook,
sections 6-7).  Here the flexibility sits where the physics allows it.

theta = [ln h, ln rho | ln h0, ln rho0 (unless tie) | K-1 weight logits, K ln s_k
         | zeta, mu, az, aw (affine) | 4 L coupling params]
"""
import math

import numpy as np
import torch

from experiments import cosh_dm as D
from experiments import gaia_spiral as G

_ZG = torch.linspace(-6000.0, 6000.0, 8001, dtype=torch.float64)
_LDZ = math.log(float(_ZG[1] - _ZG[0]))


def layout(K=3, L=0, tie=False, affine=True):
    """Parameter names, in theta order."""
    names = ["ln h", "ln rho"] + ([] if tie else ["ln h0", "ln rho0"])
    names += [f"logit pi{k}" for k in range(1, K)] + [f"ln s{k}" for k in range(K)]
    names += ["zeta", "mu"] + (["az", "aw"] if affine else [])
    names += [f"c{l}.{j}" for l in range(L) for j in range(4)]
    return names


def _coupling(xy, p, flip):
    """TinyCoupling (exp_B_tiny_nn) as a function of its 4 params p = (Ws, Wt,
    bs, bt): the passive coordinate a sets log-scale s and shift t of the other."""
    a, b = (xy[:, 1], xy[:, 0]) if flip else (xy[:, 0], xy[:, 1])
    ta = torch.tanh(a)
    s = 1.5 * torch.tanh((p[0] * ta + p[2]) / 1.5)
    b = (b - (p[1] * ta + p[3])) * torch.exp(-s)
    return (torch.stack([b, a], 1) if flip else torch.stack([a, b], 1)), -s


class EqFlow:
    """log f0 of the equilibrium-base flow at theta (see the module docstring).
    `scale` = (z, w) units the couplings act in (fixed, not fitted)."""

    def __init__(self, K=3, L=0, tie=False, affine=True, scale=(300.0, 20.0)):
        self.K, self.L, self.tie, self.affine = int(K), int(L), bool(tie), bool(affine)
        self.names = layout(K, L, tie, affine)
        self.scale = torch.tensor(scale, dtype=torch.float64)

    def split(self, th):
        i = 2 if self.tie else 4
        h0, r0 = (torch.exp(th[0]), torch.exp(th[1])) if self.tie else (torch.exp(th[2]), torch.exp(th[3]))
        lpi = torch.log_softmax(torch.cat([th.new_zeros(1), th[i:i + self.K - 1]]), 0)
        i += self.K - 1
        s = torch.exp(th[i:i + self.K]); i += self.K
        zeta, mu = th[i], th[i + 1]; i += 2
        az, aw = (th[i], th[i + 1]) if self.affine else (th.new_zeros(()), th.new_zeros(()))
        i += 2 if self.affine else 0
        return h0, r0, lpi, s, zeta, mu, az, aw, th[i:].reshape(self.L, 4)

    def log_prob(self, th, z, w):
        h0, r0, lpi, s, zeta, mu, az, aw, cp = self.split(th)
        # perturbation T: affine, then couplings in fixed units
        y = torch.stack([(z - zeta) * torch.exp(-az), (w - mu) * torch.exp(-aw)], 1)
        ld = -(az + aw) * y.new_ones(y.shape[0])
        u = y / self.scale
        for l in range(self.L):
            u, d = _coupling(u, cp[l], flip=(l % 2 == 1))
            ld = ld + d
        y = u * self.scale
        # base: isothermal mixture in Phi_0, normalised on the z grid (analytic in w)
        p0 = G._phi_t_any(_ZG, h0, r0)
        pz = G._phi_t_any(y[:, 0], h0, r0)
        terms = [lpi[k] - pz / s[k] ** 2 - (torch.logsumexp(-p0 / s[k] ** 2, 0) + _LDZ)
                 - 0.5 * (y[:, 1] / s[k]) ** 2 - torch.log(s[k]) - 0.5 * math.log(2 * math.pi)
                 for k in range(self.K)]
        return torch.logsumexp(torch.stack(terms), 0) + ld

    def x0(self, h, rho, zb, wb):
        """Start: (h, rho) and Phi_0 at the given potential, dispersions spread
        around the back-integrated cloud's, its mean as the shift, no scaling."""
        sd = float(np.std(wb))
        fr = np.geomspace(0.5, 1.6, self.K) if self.K > 1 else np.array([1.0])
        x = [math.log(h), math.log(rho)] + ([] if self.tie else [math.log(h), math.log(rho)])
        x += [0.0] * (self.K - 1) + list(np.log(fr * sd))
        x += [float(np.mean(zb)), float(np.mean(wb))] + ([0.0, 0.0] if self.affine else [])
        return np.array(x + [0.0] * (4 * self.L))

    def bounds(self):
        hb, rb = tuple(map(math.log, D.H_BOUNDS)), tuple(map(math.log, D.RHO_BOUNDS))
        b = [hb, rb] + ([] if self.tie else [hb, rb])
        b += [(-8.0, 8.0)] * (self.K - 1) + [(math.log(3.0), math.log(60.0))] * self.K
        b += [(-200.0, 200.0), (-20.0, 20.0)] + ([(-1.0, 1.0)] * 2 if self.affine else [])
        return b + [(-5.0, 5.0)] * (4 * self.L)

    def steps(self):
        """Typical step per parameter (minimize_theta's rescaling)."""
        sc = [0.05, 0.05] + ([] if self.tie else [0.05, 0.05])
        sc += [0.5] * (self.K - 1) + [0.05] * self.K
        sc += [10.0, 1.0] + ([0.05, 0.05] if self.affine else [])
        return np.array(sc + [0.1] * (4 * self.L))


def eq_nll(z, w, flow, t_obs=G.T_SPIRAL):
    zt, wt = torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float))

    def nll(th):
        zb, wb = D.backint(zt, wt, torch.exp(th[0]), torch.exp(th[1]), t_obs)
        return -flow.log_prob(th, zb, wb).sum()
    return nll


def eq_fit(z, w, K=3, L=0, tie=False, affine=True, start=None, t_obs=G.T_SPIRAL,
           newton=30, x0=None):
    """Joint MLE of (h, rho) and every f0 parameter (D.minimize_theta: scaled
    L-BFGS-B + damped Newton, FD Hessian).  `start` = (h, rho); default the 4p
    Gaussian optimum, which ignores the sign of the kick and so lands in the
    right winding basin (gaia_spiral.iso_fit_best).  `x0` = a full theta to
    start from instead (warm start of a bigger model).  Returns dict(h, rho,
    cov of (ln h, ln rho) marginalised over f0, th, names, nll, dec)."""
    flow = EqFlow(K, L, tie, affine)
    if start is None:
        start = G.gauss4p_fitter(z, w)[:2]
    if x0 is None:
        zb, wb = D.backint_np(z, w, *start, t_obs)
        x0 = flow.x0(*start, zb, wb)
    x, f, cov, dec = D.minimize_theta(eq_nll(z, w, flow, t_obs), x0, flow.bounds(),
                                      scale=flow.steps(), newton=newton)
    return dict(h=math.exp(x[0]), rho=math.exp(x[1]), cov=cov[:2, :2], th=x, names=flow.names,
                nll=f, dec=dec, K=K, L=L, tie=tie, affine=affine, start=tuple(start))


ALIAS_START = (311.6, 0.0176)      # where the 32p Gaussian-base flow ended (the winding alias)


def notebook_fits(z, w, N=20000, force=False):
    """The equilibrium-base fits of the Gaia-spiral notebook, K = 2 (the true number of
    populations): 'K2' started at the 4p Gaussian optimum, 'K2 alias start' started at
    ALIAS_START.  Cached to results/PGS_eqflow_N<N>.pkl (~5-15 min each if missing)."""
    import os, pickle
    from experiments import RESULTS_DIR
    path = os.path.join(RESULTS_DIR, f"PGS_eqflow_N{N}.pkl")
    if not force and os.path.exists(path):
        return pickle.load(open(path, "rb"))
    out = {"K2": eq_fit(z, w, K=2), "K2 alias start": eq_fit(z, w, K=2, start=ALIAS_START)}
    pickle.dump(out, open(path, "wb"))
    return out
