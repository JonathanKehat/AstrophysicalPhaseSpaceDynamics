"""Finish a free-Delta t fit at a real minimum: trust-region Newton steps from where L-BFGS stopped (USER 2026-12-14).

    SNN_CASE=<shifted|w10_20|iso> python -m experiments.free_dt_newton <label> [N] [seed]
        <label> = a fit of results/FDT_<case>.json, e.g. NF16 or NF16@806

The L-BFGS fits of the flows stop on a slope (gradient far from 0, negative curvatures), where a Hessian gives no
error.  Here every step minimises the quadratic model of -ln L (the gradient + the finite-difference Hessian in
EVERY parameter) inside a trust region, solved exactly in the Hessian's eigenbasis: a direction of negative
curvature is followed downhill to the region's edge, not dropped.  A step is accepted when -ln L falls; the region
grows / shrinks with the ratio of the actual to the predicted decrease.  The Hessian is recomputed every `refresh`
accepted steps (the gradient at every step), and always before the fit may stop.

Stop (a minimum): with a fresh Hessian, every curvature > 0 and the Newton decrement 1/2 g H^-1 g < TOL nats.
Saved: results/FDT_<case>_<tag>_<label>_newton.pt (the state), .json (trace, the stop test, the covariance of
(ln rho_dm, ln h_dm, ln Delta t) by free_dt.cov3, given only at a minimum).  The L-BFGS results are not touched.
"""
import json
import sys
import time

from experiments import diag_common as DC          # first: threads, SNN_ERRORS = 1

import numpy as np                                  # noqa: E402
import torch                                        # noqa: E402
from torch.nn.utils import parameters_to_vector, vector_to_parameters   # noqa: E402

from experiments import free_dt as FD               # noqa: E402
from experiments import satellite_nn as S           # noqa: E402

TOL = 1e-4                                          # Newton decrement at the stop [nats]


def tr_step(lam, V, g, delta):
    """(p, predicted decrease): the minimiser of g.p + p.H.p / 2 in |p| <= delta, H = V diag(lam) V^T."""
    gt = V.T @ g
    norm = lambda mu: np.sqrt(np.sum((gt / (lam + mu)) ** 2))
    if lam[0] > 0 and norm(0.0) <= delta:
        q = -gt / lam
    else:
        lo = max(0.0, -lam[0]) + 1e-12 * max(1.0, abs(lam[-1]))
        if norm(lo) < delta:                        # the hard case: the rest of the step along the lowest curvature
            q = -gt / (lam + lo)
            q[0] += np.sign(q[0] or 1.0) * np.sqrt(max(delta ** 2 - q @ q, 0.0))
        else:
            hi = lo + max(1.0, abs(lam[-1]))
            while norm(hi) > delta:
                hi *= 2.0
            for _ in range(200):
                mu = 0.5 * (lo + hi)
                lo, hi = (mu, hi) if norm(mu) > delta else (lo, mu)
            q = -gt / (lam + hi)
    return V @ q, -(gt @ q + 0.5 * q @ (lam * q))


def newton(m, zt, wt, max_iter=200, wall=5400.0, refresh=3, delta=1.0, tag=""):
    """Trust-region Newton on every parameter of `m` (in place).  Returns dict(trace, converged, ...)."""
    params = list(m.parameters())
    x = parameters_to_vector(params).detach().clone().numpy()

    def put(v):
        vector_to_parameters(torch.as_tensor(v), params)

    def fg(v):
        put(v)
        return S._flat_grad(m, zt, wt, params)
    f, g = fg(x)
    t0, trace, age, lam, V, conv, n_h = time.time(), [], refresh, None, None, False, 0
    for it in range(max_iter):
        fresh = age >= refresh
        if fresh:
            put(x)
            lam, V = np.linalg.eigh(S.hessian(m, zt, wt))
            put(x)
            age, n_h = 0, n_h + 1
        pos = lam > 0
        dec = 0.5 * float(np.sum((V[:, pos].T @ g) ** 2 / lam[pos]))
        trace.append([it, n_h, *FD._point(m), f, float(np.abs(g).max()), float(lam[0]), int((~pos).sum()), dec, delta, time.time() - t0])
        DC.log(f"  {tag} it {it}: -lnL {f:.4f}  |g|max {np.abs(g).max():.3g}  curv min {lam[0]:.3g} ({int((~pos).sum())} <= 0)  "
               f"to gain {dec:.3g}  rho {trace[-1][2]:.4f} h {trace[-1][3]:.1f} dt {trace[-1][4]:.2f}  R {delta:.3g}{'  [H]' if fresh else ''} [{time.time() - t0:.0f}s]")
        if fresh and pos.all() and dec < TOL:
            conv = True
            break
        if time.time() - t0 > wall:
            break
        if dec < TOL and not fresh:                 # looks done with an old Hessian: check with a fresh one
            age = refresh
            continue
        while True:
            p, pred = tr_step(lam, V, g, delta)
            fn, gn = fg(x + p)
            ratio = (f - fn) / pred if np.isfinite(fn) and pred > 0 else -1.0
            if ratio > 0.05:
                break
            delta = 0.25 * min(delta, float(np.linalg.norm(p)))
            if delta < 1e-7:
                break
        if delta < 1e-7:                            # no decrease along the model: a fresh Hessian, or give up
            put(x)
            if fresh:
                DC.log(f"  {tag} no step decreases -lnL (trust region collapsed)")
                break
            age, delta = refresh, 1e-2
            continue
        if ratio > 0.75 and np.linalg.norm(p) > 0.9 * delta:
            delta *= 2.0
        elif ratio < 0.25:
            delta *= 0.5
        x, f, g = x + p, fn, gn
        age = age + 1 if ratio > 0.5 else refresh
    put(x)
    return dict(trace=trace, converged=conv, n_hess=n_h, wall=time.time() - t0)


def main(label, N=4000, seed=7):
    tag = f"N{N}|s{seed}"
    st = DC.Store(f"results/FDT_{S.CASE}.json")
    r0, tr = st[f"{tag}|{label}"], st[f"{tag}|truth"]
    z, w, info = S.make_data(N, seed=seed)
    zt, wt = DC.tens(z, w)
    base = FD.path(tag, label)
    m = FD.make(r0["key"], None, info["S"])
    m.load_state_dict(torch.load(base + ".pt"))
    DC.log(f"{tag} {label}: from the L-BFGS end, -lnL {r0['nll']:.3f} (lnL - lnL_truth {tr['nll'] - r0['nll']:+.2f})")
    out = newton(m, zt, wt, tag=label)
    DC.save_atomic(torch.save, DC.state_of(m), base + "_newton.pt")
    cov, hi = FD.cov3(m, zt, wt)
    hi.pop("H"), hi.pop("cond")
    A, h, T = FD._point(m)
    with torch.no_grad():
        J = float(m.nll(zt, wt))
    minimum = bool(out["converged"] and hi["n_flat"] == 0)
    rec = dict(out, label=label, key=r0["key"], A=A, h=h, T=T, nll=J, nll_lbfgs=r0["nll"], nll_truth=tr["nll"], hess=hi,
               minimum=minimum, cov=cov.tolist() if minimum else None)
    with open(base + "_newton.json", "w") as fh:
        json.dump(rec, fh)
    sg = FD.sigmas(dict(rec, cov=cov)) if minimum else (float("nan"),) * 3
    DC.log(f"{tag} {label} NEWTON: minimum {minimum}  rho_dm {S.RHO_DM * A:.5f} +- {S.RHO_DM * sg[0]:.5f}, h_dm {h:.1f} +- {sg[1]:.1f}, "
           f"Delta t {T:.2f} +- {sg[2]:.2f};  lnL - lnL_truth {tr['nll'] - J:+.3f} (L-BFGS end {tr['nll'] - r0['nll']:+.3f});  "
           f"|g|max {hi['grad_max']:.3g}, curv min {hi['eig_min']:.3g}, dropped {hi['n_flat']}  [{out['n_hess']} Hessians, {out['wall'] / 60:.1f} min]")


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:4]))
