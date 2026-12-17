"""A free-Delta t fit split in two: the potential outside, the f0 model inside, basin hopping on f0 (USER 2026-12-14).

    SNN_CASE=<shifted|w10_20|iso> python -m experiments.free_dt_split <label> [N] [seed] [wall minutes]
        <label> = a fit of results/FDT_<case>.json to start from, e.g. NF32@806; a label with no saved state
        (<key>@<Delta t>) starts fresh: free_dt.START's potential, that Delta t, the f0 model centred on the cloud;
        <key>@<Delta t>x<rho_dm / 0.01> starts at that density instead

    min over (theta, phi) of -ln L  =  min over theta of F(theta),     F(theta) = min over phi of -ln L(theta, phi)

theta = (rho_dm, h_dm, Delta t): the back-integration depends on these alone (2 s per evaluation); phi = the f0
parameters, which act on the already back-integrated node cloud (10 ms per evaluation).  The same joint minimum
as free_dt.minimise, and the same errors: the Hessian of F in theta is the Schur complement of the joint Hessian.

INNER (inner_min): L-BFGS over phi on the fixed cloud, then trust-region Newton with the Hessian in phi to a
    point with zero gradient and no negative curvature.  Basin hopping (hop): random kicks of phi + the same local
    fit, a lower -ln L kept; many hops at the start and at the end, a few along the way.
OUTER (tr_newton): trust-region Newton on F in the 3 parameters.  dF/dtheta = the partial gradient at the inner
    optimum (the envelope theorem), its Hessian by central differences with the inner fit redone at every point.

A minimum: outer gradient ~ 0 and the 3 x 3 Hessian positive definite, the inner Hessian positive (semi-)definite.
Saved: results/FDT_<case>_<tag>_<label>_split.pt | .json; the joint 35-parameter Hessian (free_dt.cov3) is computed
at the end as an independent check of the stop and of the errors.
"""
import json
import os
import sys
import time

from experiments import diag_common as DC          # first: threads, SNN_ERRORS = 1

import numpy as np                                  # noqa: E402
import torch                                        # noqa: E402
from torch.nn.utils import parameters_to_vector, vector_to_parameters   # noqa: E402

from experiments import free_dt as FD               # noqa: E402
from experiments import satellite_nn as S           # noqa: E402
from experiments.free_dt_newton import tr_step      # noqa: E402

TOL = 1e-4                                          # outer Newton decrement at the stop [nats]
KICK = 0.3                                          # r.m.s. kick of every f0 parameter in a hop
MIRROR = os.environ.get("FDT_MIRROR") == "z"        # the flow restricted to f0(z, w) = f0(-z, w) (JointFlow(mirror=True))
START = os.environ.get("FDT_START", "")             # suffix of the state to start from ("_split": a split fit's end;
#                                                     "[_zm]_screen": a start of valley_test.run_best)
OUT = "_zm" if MIRROR else ""
HOPS = tuple(int(v) for v in os.environ.get("FDT_HOPS", "30,4").split(","))    # basin hops at the start / stop, along the way


# ---- inner: the f0 parameters on a fixed cloud ------------------------------------------------------------------
def _inner_fg(m, zb, wb, ps, v=None):
    if v is not None:
        vector_to_parameters(torch.as_tensor(v), ps)
    J = DC.nll_cloud(m, zb, wb)
    g = torch.autograd.grad(J, ps)
    return float(J), torch.cat([x.reshape(-1) for x in g]).numpy()


def _inner_hess(m, zb, wb, ps, x, eps=1e-4):
    n = len(x)
    Hm = np.empty((n, n))
    for j in range(n):
        e = np.zeros(n); e[j] = eps
        Hm[:, j] = (_inner_fg(m, zb, wb, ps, x + e)[1] - _inner_fg(m, zb, wb, ps, x - e)[1]) / (2 * eps)
    return 0.5 * (Hm + Hm.T)


def inner_newton(m, zb, wb, max_iter=40, tol=1e-9):
    """Trust-region Newton over the f0 parameters.  Returns (-ln L, lowest curvature, |gradient| max)."""
    ps = DC.f0_params(m)
    x = parameters_to_vector(ps).detach().numpy().copy()
    f, g = _inner_fg(m, zb, wb, ps, x)
    delta, lam = 1.0, np.zeros(1)
    for _ in range(max_iter):
        lam, V = np.linalg.eigh(_inner_hess(m, zb, wb, ps, x))
        pos = lam > 1e-8 * lam[-1]                   # an exactly flat direction (redundant parameters) is not a step
        if lam[0] > -1e-8 * lam[-1] and 0.5 * np.sum((V[:, pos].T @ g) ** 2 / lam[pos]) < tol:
            break
        lam_s, V_s = (lam[pos], V[:, pos]) if lam[0] > -1e-8 * lam[-1] else (lam, V)
        while delta > 1e-9:
            q, pred = tr_step(lam_s, V_s, V_s @ (V_s.T @ g), delta)
            fn, gn = _inner_fg(m, zb, wb, ps, x + q)
            ratio = (f - fn) / pred if np.isfinite(fn) and pred > 0 else -1.0
            if ratio > 0.05:
                break
            delta = 0.25 * min(delta, float(np.linalg.norm(q)))
        if delta <= 1e-9:
            break
        delta = 2 * delta if ratio > 0.75 else 0.5 * delta if ratio < 0.25 else delta
        x, f, g = x + q, fn, gn
    vector_to_parameters(torch.as_tensor(x), ps)
    return f, float(lam[0]), float(np.abs(g).max())


def inner_min(m, zb, wb, warm=False):
    """The local minimum of the f0 parameters on the cloud: L-BFGS (skipped when `warm`: already near), then Newton."""
    if not warm:
        DC.fit_f0_on_cloud(m, zb, wb, max_iter=600, tol=1e-7)
    return inner_newton(m, zb, wb)


def hop(m, zb, wb, n, rng, tag=""):
    """n basin hops of the f0 parameters from the current (locally optimal) ones; the lowest -ln L is kept.
    Returns (-ln L, number of hops that found a lower minimum)."""
    ps = DC.f0_params(m)
    best = parameters_to_vector(ps).detach().clone()
    with torch.no_grad():
        Jb = float(DC.nll_cloud(m, zb, wb))
    won = 0
    for i in range(n):
        vector_to_parameters(best + KICK * torch.as_tensor(rng.normal(size=len(best))), ps)
        J = DC.fit_f0_on_cloud(m, zb, wb, max_iter=300, tol=1e-6)
        if np.isfinite(J) and J < Jb + 2.0:          # near or below the best: finish it properly
            J = inner_newton(m, zb, wb)[0]
        if np.isfinite(J) and J < Jb - 1e-3:         # 1e-3 nats: less is the same minimum (a flat f0 direction)
            DC.log(f"  {tag} hop {i}: a lower f0 minimum, -lnL {Jb:.4f} -> {J:.4f}")
            Jb, best, won = J, parameters_to_vector(ps).detach().clone(), won + 1
    vector_to_parameters(best, ps)
    return Jb, won


# ---- outer: F(theta) ------------------------------------------------------------------------------------------
class Outer:
    def __init__(self, m, zt, wt):
        self.m, self.zt, self.wt = m, zt, wt
        self.pot = [p for n, p in m.named_parameters() if n in FD.POT]
        self.f0 = DC.f0_params(m)
        self.n_eval = 0

    def x(self):
        return np.array([p.item() for p in self.pot])

    def phi(self):
        return parameters_to_vector(self.f0).detach().clone()

    def cloud(self, x):
        with torch.no_grad():
            for p, v in zip(self.pot, x):
                p.fill_(float(v))
        return DC.cloud_nograd(self.m, self.zt, self.wt)

    def fg(self, x, phi, warm=True):
        """(F, dF/dtheta, the inner optimum, its lowest curvature) at theta = x, the inner fit started at phi."""
        self.n_eval += 1
        zb, wb = self.cloud(x)
        vector_to_parameters(phi.clone(), self.f0)
        _, lam0, _ = inner_min(self.m, zb, wb, warm=warm)
        f, g = S._flat_grad(self.m, self.zt, self.wt, self.pot)
        return f, g, self.phi(), lam0

    def hess(self, x, phi, eps=2e-3):
        n = len(self.pot)
        Hm = np.empty((n, n))
        for j in range(n):
            e = np.zeros(n); e[j] = eps
            Hm[:, j] = (self.fg(x + e, phi)[1] - self.fg(x - e, phi)[1]) / (2 * eps)
        return 0.5 * (Hm + Hm.T)


def tr_newton(O, x, phi, rng, wall, tag="", refresh=3, hops=(30, 4), max_iter=400):
    """Trust-region Newton on F with basin hops of the inner fit: hops[0] at the start and before the stop,
    hops[1] every 5 iterations.  Returns (x, phi, trace, converged)."""
    t0, trace, delta, age, lam, V, conv, checked = time.time(), [], 1.0, refresh, None, None, False, False

    def hopped(n, x, phi):
        zb, wb = O.cloud(x)
        vector_to_parameters(phi.clone(), O.f0)
        inner_min(O.m, zb, wb)
        _, won = hop(O.m, zb, wb, n, rng, tag)
        return (*O.fg(x, O.phi())[:3], won)
    f, g, phi, _ = hopped(hops[0], x, phi)
    for it in range(max_iter):
        if it and it % 5 == 0 and hops[1]:
            f, g, phi, won = hopped(hops[1], x, phi)
            age = refresh if won else age
        fresh = age >= refresh
        if fresh:
            lam, V = np.linalg.eigh(O.hess(x, phi))
            age = 0
        pos = lam > 0
        dec = 0.5 * float(np.sum((V[:, pos].T @ g) ** 2 / lam[pos]))
        O.cloud(x); vector_to_parameters(phi.clone(), O.f0)
        A, h, T = FD._point(O.m)
        trace.append([it, O.n_eval, A, h, T, f, float(np.abs(g).max()), float(lam[0]), dec, delta, time.time() - t0])
        DC.log(f"  {tag} it {it}: -lnL {f:.4f}  |g|max {np.abs(g).max():.3g}  curv {np.array2string(lam, precision=3)}  to gain {dec:.3g}  "
               f"rho {A:.4f} h {h:.1f} dt {T:.2f}  R {delta:.3g}{'  [H]' if fresh else ''} [{O.n_eval} evals, {time.time() - t0:.0f}s]")
        if fresh and pos.all() and dec < TOL:
            if checked or time.time() - t0 > wall:
                conv = checked
                break
            f, g, phi, won = hopped(hops[0], x, phi)     # the stop: is the inner minimum the lowest one?
            checked, age = not won, refresh
            continue
        checked = False
        if time.time() - t0 > wall:
            break
        if dec < TOL and not fresh:
            age = refresh
            continue
        while delta > 1e-7:
            p, pred = tr_step(lam, V, g, delta)
            fn, gn, phin, _ = O.fg(x + p, phi)
            ratio = (f - fn) / pred if np.isfinite(fn) and pred > 0 else -1.0
            if ratio > 0.05:
                break
            delta = 0.25 * min(delta, float(np.linalg.norm(p)))
        if delta <= 1e-7:
            if fresh:
                DC.log(f"  {tag} no step decreases -lnL (trust region collapsed)")
                break
            age, delta = refresh, 1e-2
            continue
        if ratio > 0.75 and np.linalg.norm(p) > 0.9 * delta:
            delta *= 2.0
        elif ratio < 0.25:
            delta *= 0.5
        x, f, g, phi = x + p, fn, gn, phin
        age = age + 1 if ratio > 0.5 else refresh
    O.cloud(x); vector_to_parameters(phi.clone(), O.f0)
    return x, phi, trace, conv, lam, V


def main(label, N=4000, seed=7, wall_min=60):
    tag = f"N{N}|s{seed}"
    z, w, info = S.make_data(N, seed=seed)
    zt, wt = DC.tens(z, w)
    base = FD.path(tag, label)
    tr = dict(nll=FD.truth_nll(zt, wt, info["S"]))
    if os.path.exists(base + START + ".pt"):
        r0 = (json.load(open(base + START + ".json")) if START      # from a split fit: its own record
              else DC.Store(f"results/{FD.PREFIX}_{S.CASE}.json")[f"{tag}|{label}"])
        m = FD.make(r0["key"], None, info["S"])
        m.load_state_dict(torch.load(base + START + ".pt"))
    else:                                            # a fresh start at the Delta t of the label
        key, T0 = label.split("@")
        T0, _, A0 = T0.partition("x")                # <key>@<Delta t>x<rho_dm / 0.01>: the starting density in the label
        m = FD.make(key, None, info["S"])
        DC.set_pot(m, float(A0 or os.environ.get("FDT_A0", FD.START[0])), FD.START[1])    # FDT_A0: another starting rho_dm / 0.01
        FD.set_T(m, float(T0))
        m.set_ref(zt, wt)
        with torch.no_grad():
            r0 = dict(key=key, nll=float(m.nll(zt, wt)))
    DC.log(f"{tag} {label}: from the start, -lnL {r0['nll']:.3f} (lnL - lnL_truth {tr['nll'] - r0['nll']:+.2f})")
    O = Outer(m, zt, wt)
    if MIRROR:                                       # f0(z, w) = f0(-z, w): the better of the given flow and a fresh one
        m.flow.mirror = True
        zb, wb = O.cloud(O.x())
        J1, keep = inner_min(m, zb, wb)[0], O.phi()
        with torch.no_grad():
            for p in O.f0:
                p.zero_()
        m.flow.set_ref(zb[:len(zt)], wb[:len(zt)])
        J2 = inner_min(m, zb, wb)[0]
        DC.log(f"  {label} z-mirror f0: -lnL {J1:.3f} from the fitted flow mirrored, {J2:.3f} from a fresh flow")
        if J1 < J2:
            vector_to_parameters(keep, O.f0)
    base += OUT
    x, phi, trace, conv, lam, V = tr_newton(O, O.x(), O.phi(), np.random.default_rng(seed), 60.0 * wall_min, tag=label, hops=HOPS)
    DC.save_atomic(torch.save, DC.state_of(m), base + "_split.pt")
    A, h, T = FD._point(m)
    D3 = np.diag([FD._UNIT[n] for n in FD.POT])
    cov = D3 @ (V / lam) @ V.T @ D3 if lam[0] > 0 else np.full((len(FD.POT),) * 2, np.nan)
    sg = FD.sigmas(dict(A=A, h=h, T=T, cov=cov))
    J = trace[-1][5]
    DC.log(f"{tag} {label} SPLIT: converged {conv}  rho_dm {S.RHO_DM * A:.5f} +- {S.RHO_DM * sg[0]:.5f}, h_dm {h:.1f} +- {sg[1]:.1f}, "
           f"Delta t {T:.2f} +- {sg[2]:.2f};  lnL - lnL_truth {tr['nll'] - J:+.3f} (L-BFGS end {tr['nll'] - r0['nll']:+.3f})  "
           f"[{O.n_eval} outer evaluations, {trace[-1][-1] / 60:.1f} min]")
    rec = dict(label=label, key=r0["key"], A=A, h=h, T=T, nll=J, nll_lbfgs=r0["nll"], nll_truth=tr["nll"], converged=bool(conv),
               cov=cov.tolist(), curv=lam.tolist(), trace=trace, n_eval=O.n_eval)
    with open(base + "_split.json", "w") as fh:
        json.dump(rec, fh)
    covj, hi = FD.cov3(m, zt, wt)                    # the independent check: the joint Hessian in every parameter
    Hj = hi.pop("H"); hi.pop("cond")
    sj = FD.sigmas(dict(A=A, h=h, T=T, cov=covj))
    rec.update(joint=hi, cov_joint=covj.tolist(), eig_joint=np.linalg.eigvalsh(Hj).tolist())
    with open(base + "_split.json", "w") as fh:
        json.dump(rec, fh)
    DC.log(f"{tag} {label} joint check ({hi['n_params']} parameters): |g|max {hi['grad_max']:.3g}, lowest curvatures "
           f"{np.array2string(np.linalg.eigvalsh(Hj)[:4], precision=3)}, dropped {hi['n_flat']};  sigma: rho_dm {S.RHO_DM * sj[0]:.5f}, "
           f"h_dm {sj[1]:.1f}, Delta t {sj[2]:.2f}")


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:5]))
