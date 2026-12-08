"""Basin-hopping h_dm fit for the NF_hdm_fit__gaussian notebook.

The same global optimiser as the time-parameter notebook (`C.basin_hop_h_dt`,
local="joint"), reduced to ONE Hamiltonian parameter: the total time is pinned
at the truth (T_OBS = 400 Myr, fixed 0.5 Myr leapfrog step) and only h_dm is
fitted, jointly with every flow parameter.

Per model and per starting guess h_init:

  1. local step = ONE L-BFGS minimisation of h AND all flow parameters together
     (full batch on a fixed 4000-star subsample; h in units of 10 pc);
  2. jump h from the current point by N(0, 45 pc), or uniformly within
     +-180 pc one time in four;
  3. re-minimise jointly, the flow warm-started from the STORED best point;
     greedy acceptance;
  4. stop after `patience` consecutive non-improving hops (or `n_iter` hops);
  5. refine the winner on the FULL sample (same joint L-BFGS).

The best of the starts then gets a profile likelihood placed AROUND its h_hat
(never a pre-chosen range): at each fixed h the flow is re-fitted to
convergence by L-BFGS, warm-started outward from the joint optimum.

Flows: `JointFlow` = learnable diagonal affine (4 params) + K TinyNVP
couplings (4 params each), so K = 0/1/3/7 gives 4/8/16/32 parameters.
`mirror=True` (every driver below) restricts f0 to the z-mirror-symmetric
family f0(z, w) = f0(-z, w), p = [q(z, w) + q(-z, w)] / 2 -- same parameter
count, see `C.JointFlow`.
"""
import math
import os
import pickle
import time

import numpy as np
import torch

from experiments import common as C
from experiments.common import (JointFlow, TinyNVP, H_SCALE, DT_STEP, T_OBS,
                                H_TRUE, sim, torch_back_integrate)

LADDER = (4, 8, 16, 32)                  # total trainable flow parameters
STARTS = (120.0, 200.0, 320.0, 500.0)    # initial guesses for h_dm [pc]
H_BOUNDS = (50.0, 800.0)


def make_flow(n_params, seed=0, mirror=False):
    """JointFlow with (n_params - 4) / 4 zero-init tiny couplings (z-mirror-
    symmetric density if `mirror`)."""
    K = (int(n_params) - 4) // 4
    torch.manual_seed(seed)
    return JointFlow([l.double() for l in TinyNVP(K).layers],
                     mirror=mirror).double()


def _dphi_dz_t(z, h):
    """dPhi/dz with h a (differentiable) torch scalar."""
    out = _FOUR_PI_G * sim.rho_DM * h * torch.tanh(z / h)
    for r, hh in _BARYONS:
        out = out + _FOUR_PI_G * r * hh * torch.tanh(z / hh)
    return out


def s0_roughness(flow, h, n=40, L=3.0):
    """Roughness of df/dt at t=0 (the smoothness prior).

    On a fixed n x n grid covering +-L sd of the back-integrated cloud (the
    flow's reference, detached so it cannot be gamed):
        g  = df/dt|_{t=0} = -w df0/dz + Phi_h'(z) df0/dw      (Boltzmann)
        S0 = <|grad g|^2> / <g^2>                           (standardised units)
    S0 ~ 1/(feature width of g)^2.  A ratio, so the SIZE of df/dt is free --
    no steady-state assumption.  Differentiable in h and every flow param."""
    mu, sig = flow.mu_ref.detach(), flow.sig_ref.detach()
    u = torch.linspace(-L, L, n, dtype=torch.float64)
    U, V = torch.meshgrid(u, u, indexing="ij")
    z = (mu[0] + sig[0] * U).reshape(-1).detach().requires_grad_(True)
    w = (mu[1] + sig[1] * V).reshape(-1).detach().requires_grad_(True)
    f = torch.exp(flow.log_prob(z, w))
    fz, fw = torch.autograd.grad(f.sum(), (z, w), create_graph=True)
    g = -w * fz + _dphi_dz_t(z, h) * fw
    gz, gw = torch.autograd.grad(g.sum(), (z, w), create_graph=True)
    return ((gz * sig[0]) ** 2 + (gw * sig[1]) ** 2).mean() / (g ** 2).mean()


def _cloud(zt, wt, h):
    return torch_back_integrate(zt, wt, T_OBS, h, sim, dt_step_myr=DT_STEP)


def _h_local(zt, wt, h, flow, bounds=H_BOUNDS, max_iter=80, tol=1e-4,
             path=None, counter=None, lam=0.0):
    """ONE L-BFGS minimisation of NLL over (h, all flow params), from h, with
    the flow's couplings warm-started (affine part reset to the starting
    cloud's optimum).  Stops when the NLL and h have both stopped moving for 3
    iterations (with one fresh-history restart).  Returns (h, NLL_total)."""
    hlo, hhi = bounds
    u = torch.nn.Parameter(torch.tensor(float(np.clip(h, hlo, hhi)) / H_SCALE,
                                        dtype=torch.float64))
    with torch.no_grad():
        flow.set_ref(*_cloud(zt, wt, u * H_SCALE))

    def total():
        hh = torch.clamp(u * H_SCALE, hlo, hhi)
        zb, wb = _cloud(zt, wt, hh)
        J = -flow.log_prob(zb, wb).sum()
        if lam > 0:                                  # smooth-df/dt prior
            J = J + lam * zt.numel() * s0_roughness(flow, hh)
        return J

    params = [u] + list(flow.parameters())

    def new_lbfgs():
        return torch.optim.LBFGS(params, max_iter=1, max_eval=30, history_size=30,      # max_eval: torch >= 2.11 caps the
                                 line_search_fn="strong_wolfe")              # line search by it (satellite_nn.lbfgs)
    lb = new_lbfgs()

    def closure():
        if counter is not None:
            counter[0] += 1
        lb.zero_grad()
        J = total()
        J.backward()
        return J

    prev, prev_h, quiet, restarted = None, None, 0, False
    for _ in range(int(max_iter)):
        try:
            J = float(lb.step(closure))
        except Exception:
            break
        hx = float(np.clip(u.item() * H_SCALE, hlo, hhi))
        if path is not None:
            path.append(hx)
        still = (prev is not None and abs(prev - J) < tol
                 and abs(hx - prev_h) < 0.02)
        quiet = quiet + 1 if still else 0
        if quiet >= 3:
            if restarted:
                break
            restarted, quiet = True, 0
            lb = new_lbfgs()
        prev, prev_h = J, hx
    J = float(total().detach())            # grad mode on: the prior needs it
    return float(np.clip(u.item() * H_SCALE, hlo, hhi)), J


def basin_hop_h(z, w, h_init, n_params, seed=0, n_iter=25, patience=8,
                n_sub=4000, h_jump=45.0, bounds=H_BOUNDS, hop_iter=150,
                full_iter=500, lam=0.0, mirror=False):
    """Global MLE of h_dm (+ flow) by basin hopping from h_init.  Returns a dict
    with the hopping result, the full-sample refine, the flow state and the
    hop record."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    idx = np.random.default_rng(0).choice(z.size, size=min(n_sub, z.size),
                                          replace=False)
    zs, ws = torch.tensor(z[idx]), torch.tensor(w[idx])
    flow = make_flow(n_params, seed, mirror)
    keep = {"state": None}
    n_eval, n_full = [0], [0]

    def minimise(h0, path, full=False):
        if keep["state"] is not None:
            flow.load_state_dict(keep["state"])
        zt, wt = (torch.tensor(z), torch.tensor(w)) if full else (zs, ws)
        return _h_local(zt, wt, h0, flow, bounds,
                        max_iter=full_iter if full else hop_iter, path=path,
                        counter=n_full if full else n_eval, lam=lam)

    def remember():
        keep["state"] = {k: v.detach().clone() for k, v in flow.state_dict().items()}

    mp = [float(h_init)]
    h, fx = minimise(h_init, mp)
    remember()
    hops = [dict(kind="init", frm=float(h_init), prop=float(h_init), land=h,
                 nll=fx, accepted=True, mpath=mp)]
    stale = 0
    for _ in range(int(n_iter)):
        dh = (rng.uniform(-1, 1) * 4.0 * h_jump if rng.random() < 0.25
              else rng.normal(0.0, h_jump))
        ch = float(np.clip(h + dh, *bounds))
        mp = [ch]
        nh, nf = minimise(ch, mp)
        acc = nf < fx - 1e-9
        hops.append(dict(kind="hop", frm=h, prop=ch, land=nh, nll=nf,
                         accepted=bool(acc), mpath=mp))
        if acc:
            h, fx = nh, nf
            remember()
            stale = 0
        else:
            stale += 1
            if stale >= int(patience):
                break
    h_hop, nll_hop = h, fx
    mp = [h_hop]
    h_fit, J_full = minimise(h_hop, mp, full=True)
    remember()
    hops.append(dict(kind="refine", frm=h_hop, prop=h_hop, land=h_fit,
                     nll=J_full, accepted=True, mpath=mp))
    return dict(n=int(n_params), h_init=float(h_init), seed=int(seed), lam=float(lam),
                mirror=bool(mirror),
                h_hop=h_hop, nll_hop_sub=nll_hop, h_fit=h_fit, J_full=J_full,
                flow_state=keep["state"], hops=hops, n_hops=len(hops) - 2,
                n_eval_sub=n_eval[0], n_eval_full=n_full[0],
                wall=time.time() - t0)


# ---- profile likelihood around the joint optimum ---------------------------
def _flow_fit(flow, zb, wb, max_iter=1000, lam=0.0, h=None):
    """Converge the flow on a FIXED cloud (fixed h) by L-BFGS.  The affine part
    is reset to the cloud's optimum, the couplings are warm-started."""
    zt, wt = torch.tensor(zb), torch.tensor(wb)
    flow.set_ref(zt, wt)
    params = list(flow.parameters())
    lb = torch.optim.LBFGS(params, max_iter=int(max_iter), history_size=50,
                           tolerance_grad=1e-10, tolerance_change=1e-13,
                           line_search_fn="strong_wolfe")

    def obj():
        J = -flow.log_prob(zt, wt).sum()
        if lam > 0:
            J = J + lam * zt.numel() * s0_roughness(flow, torch.tensor(float(h)))
        return J

    def closure():
        lb.zero_grad()
        J = obj()
        J.backward()
        return J
    for _ in range(2):                      # second call = fresh-history restart
        try:
            lb.step(closure)
        except Exception:
            pass
        lb = torch.optim.LBFGS(params, max_iter=int(max_iter), history_size=50,
                               tolerance_grad=1e-10, tolerance_change=1e-13,
                               line_search_fn="strong_wolfe")
    return float(obj().detach())


def _backint(z, w, h):
    return C.backint(z, w, h, t_obs=T_OBS, dt_step=DT_STEP)


def profile_h(z, w, h_hat, n_params, state, step=3.0, stop=4.5, max_half=150.0,
              lam=0.0, mirror=False):
    """NLL_p(h) = min_flow NLL(h, flow) on a grid AROUND h_hat, walked outward in
    both directions (flow warm-started from the neighbour) until Delta-NLL
    exceeds `stop` or |h - h_hat| > max_half.  Returns (hgrid, nll)."""
    pts = {}
    for sgn in (+1, -1):
        flow = make_flow(n_params, mirror=mirror); flow.load_state_dict(state)
        k = 0 if sgn > 0 else 1
        while True:
            h = h_hat + sgn * k * step
            if h < H_BOUNDS[0] or h > H_BOUNDS[1] or abs(h - h_hat) > max_half:
                break
            pts[round(h, 6)] = _flow_fit(flow, *_backint(z, w, h), lam=lam, h=h)
            if pts[round(h, 6)] - min(pts.values()) > stop and k > 2:
                break
            k += 1
    hs = np.array(sorted(pts))
    return hs, np.array([pts[h] for h in hs])


def _profile_stats(hs, nll):
    """Best h (parabola through the 3 points round the grid min) and the
    Delta-NLL = 0.5 half-width."""
    d = nll - nll.min()
    k = int(d.argmin())
    h_best = float(hs[k])
    if 0 < k < len(hs) - 1:
        a, b, _ = np.polyfit(hs[k - 1:k + 2], d[k - 1:k + 2], 2)
        if a > 0:
            h_best = float(-b / (2 * a))
    lo, hi = C.cross(hs, d, 0.5, -1), C.cross(hs, d, 0.5, +1)
    edge = (d[0] < 0.5) or (d[-1] < 0.5)
    return h_best, 0.5 * (hi - lo), edge


# ---- parallel drivers ------------------------------------------------------
_CTX = {}


def _init(z, w):
    torch.set_num_threads(1)
    _CTX.update(z=z, w=w)


def _hop_job(job):
    n, hi, seed, kw = job
    return basin_hop_h(_CTX["z"], _CTX["w"], hi, n, seed=seed, **kw)


def _prof_job(job):
    n, h_hat, state, lam, mirror = job
    t0 = time.time()
    hs, nll = profile_h(_CTX["z"], _CTX["w"], h_hat, n, state, lam=lam,
                        mirror=mirror)
    return dict(n=n, hs=hs, nll=nll, wall=time.time() - t0)


def run_hop_fits(z, w, ladder=LADDER, starts=STARTS, seed=0, workers=None,
                 verbose=True, hop_kw=None, profiles=True):
    """All (model, start) basin-hopping fits + one profile per model around its
    best start (skipped if not `profiles`).  Returns dict(runs, profiles)."""
    from multiprocessing import get_context
    jobs = [(int(n), float(hi), int(seed), dict(hop_kw or {}))
            for n in ladder for hi in starts]
    nw = workers or max((os.cpu_count() or 2) - 2, 1)
    t0 = time.time()
    if verbose:
        print(f"basin hopping: {len(jobs)} fits on {min(nw, len(jobs))} workers ...",
              flush=True)
    with get_context("spawn").Pool(min(nw, len(jobs)), initializer=_init,
                                   initargs=(z, w)) as p:
        runs = p.map(_hop_job, jobs, chunksize=1)
        if verbose:
            print(f"  fits done in {time.time()-t0:.0f}s", flush=True)
        best = {}
        for r in runs:
            if r["n"] not in best or r["J_full"] < best[r["n"]]["J_full"]:
                best[r["n"]] = r
        pj = [(n, best[n]["h_fit"], best[n]["flow_state"],
               float((hop_kw or {}).get("lam", 0.0)),
               bool((hop_kw or {}).get("mirror", False))) for n in ladder]
        profs = p.map(_prof_job, pj, chunksize=1) if profiles else []
    if verbose:
        print(f"  profiles done in {time.time()-t0:.0f}s total", flush=True)
    return dict(runs=runs, profiles={pr["n"]: pr for pr in profs},
                best={n: best[n] for n in ladder})


# ---- the notebook result (same keys as C.run_profile_comparison) ----------
def run_profile_hop(tid, z, w, true_pdf_z, true_pdf_w, ladder=LADDER,
                    starts=STARTS, seed=0, workers=None, hop_kw=None,
                    mirror=False, **kw):
    """Basin-hopping fit of every model, made self-consistent (joint fit ==
    profile minimum, experiments/reconcile_hop.py), then every downstream view
    from that single fit.  Returns a dict consumed by the notebook's plot_* calls.
    (The per-start profiles of `run_hop_fits` are skipped: reconcile replaces them.)"""
    from experiments.reconcile_hop import reconcile
    hop_kw = dict(hop_kw or {}, mirror=mirror)
    fits = run_hop_fits(z, w, ladder, starts, seed, workers, hop_kw=hop_kw,
                        profiles=False)
    final = reconcile(z, w, fits["runs"], ladder=list(ladder), workers=workers,
                      mirror=mirror)
    return assemble_hop_result(tid, z, w, true_pdf_z, true_pdf_w, fits["runs"],
                               final, starts, seed=seed, mirror=mirror, **kw)


def assemble_hop_result(tid, z, w, true_pdf_z, true_pdf_w, runs, final,
                        starts=STARTS, seed=0, ng=100, pad=0.2, ns_grid=500,
                        n_show=4000, grid_q=1.0, mirror=False, analytic=True,
                        dm="sech2", rho_true=None, t_obs=T_OBS, true2d=None):
    """Build the notebook result dict.  `runs` = the raw basin-hop starts (for
    the init-guess map); `final[n]` = the ONE reconciled fit per model (h_fit,
    J_full, flow_state, profile hs/nll; + rho_fit for the cosh model) that every
    view is drawn from.  `mirror` = the flows are z-mirror-symmetric;
    `analytic=False` leaves out the closed-form analytic linear model; `dm` =
    the DM layer of the potential ("sech2", or "cosh" with free rho -- see `Pot`);
    `t_obs` = the time of the data; `true2d(Z, W)` = the true f0 if it is not the
    product of the two marginals."""
    Pt = Pot(H_TRUE, rho_true, dm, t_obs)
    if true2d is None:
        def true2d(Z, W):
            return true_pdf_z(np.asarray(Z)) * true_pdf_w(np.asarray(W))

    N = z.size
    ladder = sorted(final)

    # shared display grids (as in C.run_profile_comparison)
    rng = np.random.default_rng(seed)
    idx = rng.choice(N, size=n_show, replace=False) if N > n_show else np.arange(N)
    zs, ws = z[idx], w[idx]
    zb0, wb0 = Pt.back_np(z, w)
    zg0, wg0 = C._axis_grid(zb0, pad, ng, grid_q), C._axis_grid(wb0, pad, ng, grid_q)
    zgt, wgt = C._axis_grid(z, pad, ng, grid_q), C._axis_grid(w, pad, ng, grid_q)
    ZG0, WG0 = np.meshgrid(zg0, wg0)
    ZGt, WGt = np.meshgrid(zgt, wgt)
    dz0, dw0 = zg0[1] - zg0[0], wg0[1] - wg0[0]
    dzt, dwt = zgt[1] - zgt[0], wgt[1] - wgt[0]
    true0 = true2d(ZG0, WG0)
    zbt, wbt = Pt.back_np(ZGt.ravel(), WGt.ravel(), ns=ns_grid)
    truet = true2d(zbt, wbt).reshape(ZGt.shape)

    def eval_model(dens0, h, kind, label, npar, dnll, corr, rho=None):
        P = Pot(h, rho, dm, t_obs)
        fit0 = dens0(ZG0.ravel(), WG0.ravel()).reshape(ZG0.shape)
        z0e, w0e = P.back_np(ZGt.ravel(), WGt.ravel(), ns=ns_grid)
        fitt = dens0(z0e, w0e).reshape(ZGt.shape)
        zb, wb = P.back_np(zs, ws)
        return dict(kind=kind, label=label, n=npar, h=h, rho=rho, dnll=dnll, corr=corr,
                    fit0=fit0, fitt=fitt, z0=zb, w0=wb,
                    fit_z0=fit0.sum(0) * dw0, fit_w0=fit0.sum(1) * dz0,
                    fit_zt=fitt.sum(0) * dwt, fit_wt=fitt.sum(1) * dzt)

    curves, models = [], []
    for n in ladder:
        b = final[n]
        h_best, sig, edge = _profile_stats(b["hs"], b["nll"])
        dnll = b["nll"] - b["nll"].min()
        corr = [(r["h_init"], r["h_fit"]) for r in runs if r["n"] == n]
        flow = make_flow(n, mirror=mirror); flow.load_state_dict(b["flow_state"])
        label = ("affine 4p" if n == 4 else f"{n}p") + (" mirror" if mirror else "")
        m = eval_model(C._flow_density_fn(flow), b["h_fit"], "rigid", label, n,
                       dnll, corr, rho=b.get("rho_fit"))
        m.update(featured=True, flow_state=b["flow_state"], J_full=b["J_full"],
                 mirror=bool(mirror))
        models.append(m)
        curves.append(dict(label=label, n=n, hg=b["hs"], dnll=dnll, corr=corr,
                           h_best=h_best, sig=sig, edge=edge, h_joint=b["h_fit"],
                           J_full=b["J_full"], converged=b.get("converged", True),
                           history=b.get("history"),
                           zg=zg0, wg=wg0, mz=m["fit_z0"], mw=m["fit_w0"]))

    # closed-form analytic (diagonal Gaussian) profile, same integrator
    hga = np.arange(180.0, 320.0 + 1e-9, 2.5)
    an = None
    if analytic:
        an = np.array([C._gauss_profile_nll(z, w, h, T_OBS) for h in hga])
        an = an - an.min()
        h_an = float(hga[int(an.argmin())])
        zb, wb = _backint(z, w, h_an)
        m_an = (zb.mean(), zb.std(), wb.mean(), wb.std())
        dens_an = (lambda zz, ww, m=m_an: C.gauss_pdf(np.asarray(zz), m[0], m[1])
                   * C.gauss_pdf(np.asarray(ww), m[2], m[3]))
        am = eval_model(dens_an, h_an, "analytic", "linear 4p", 4, an, None)
        am["featured"] = True
        models.insert(0, am)

    return dict(id=tid, fitter="basin_hop_h", hgrid=hga, mirror=bool(mirror),
                dm=dm, rho_true=Pt.rho if dm == "cosh" else None, t_obs=float(t_obs),
                kinds={"rigid maps": curves}, analytic=an, h_true=H_TRUE,
                corr_inits=list(starts), z0_samples=zb0, w0_samples=wb0,
                zg=zg0, wg=wg0, true_z=true0.sum(0) * dw0, true_w=true0.sum(1) * dz0,
                comp_w=None, runs=runs, models=models,
                zg0=zg0, wg0=wg0, zgt=zgt, wgt=wgt, true0=true0, truet=truet,
                true_z0=true0.sum(0) * dw0, true_w0=true0.sum(1) * dz0,
                true_zt=truet.sum(0) * dwt, true_wt=truet.sum(1) * dzt,
                z0_data=zb0, w0_data=wb0, z_data=z, w_data=w, z_obs=zs, w_obs=ws)


def h_sigma(res, m):
    """(sigma_h, edge) of one model in `res`: the Delta-NLL = 0.5 half-width of
    its h profile (edge=True if the profile never reaches 0.5 on one side, so
    sigma is a lower bound).  (None, False) if no profile is stored.  A model
    that carries its own sig_h (fit_tests.add_to_res) returns that."""
    if m.get("sig_h") is not None:
        return m["sig_h"], False
    if m["kind"] == "analytic":
        if res.get("analytic") is None:
            return None, False
        _, sig, edge = _profile_stats(np.asarray(res["hgrid"]), np.asarray(res["analytic"]))
        return sig, edge
    for curves in res.get("kinds", {}).values():
        for c in curves:
            if c.get("label") == m["label"] and "sig" in c:
                return c["sig"], c["edge"]
    return None, False


def chi2_to_sigma(chi2, dof):
    """The two-sided Gaussian n-sigma with the same p-value as chi2 with dof
    degrees of freedom (dof=1: |pull|)."""
    from scipy.optimize import brentq
    from scipy.special import gammaln
    from scipy.stats import chi2 as _chi2, norm
    if dof == 1:
        return math.sqrt(chi2)
    if dof == 2:
        lp = -0.5 * chi2 + math.log(0.5)               # chi^2_2 tail is exactly e^{-x/2}
    else:                                              # leading asymptotic term if logsf underflows
        lp = _chi2.logsf(chi2, dof)
        if not np.isfinite(lp):
            lp = (0.5 * dof - 1) * math.log(0.5 * chi2) - 0.5 * chi2 - gammaln(0.5 * dof)
        lp += math.log(0.5)                            # log of the one-sided Gaussian tail
    if lp > -700:
        return float(norm.isf(math.exp(lp)))
    # p underflows (> ~37 sigma): asymptotic Gaussian tail log Q(s) = -s^2/2 - ln(s sqrt(2 pi))
    return float(brentq(lambda s: -0.5 * s * s - math.log(s * math.sqrt(2 * math.pi)) - lp, 1.0, 1e5))


def param_pulls(res, m):
    """How far a fit's potential parameters are from the truth, in sigmas.

    pull_h = (h - h_true) / sigma_h with sigma_h the Delta-NLL = 0.5 half-width
    of the h profile (rho and the flow re-fitted).  For the cosh DM, also
    pull_rho with sigma_rho from the rho profile, and -- since h and rho are
    strongly correlated -- the JOINT chi^2 of the truth, d^T C^-1 d with C built
    from (sigma_h, sigma_rho, corr), and its two-sided Gaussian equivalent
    n-sigma (2 dof).  sigma_rho / corr are attached to the model by
    cosh_dm.notebook_result when a rho profile is cached; None otherwise."""
    sig_h, edge = h_sigma(res, m)
    out = dict(sig_h=sig_h, edge=edge,
               pull_h=None if sig_h is None else (m["h"] - res["h_true"]) / sig_h,
               sig_rho=None, pull_rho=None, corr=None, chi2=None, nsig=None)
    if res.get("dm") != "cosh":
        return out
    sr, c = m.get("sig_rho"), m.get("corr_hrho")
    if sr is not None:
        out.update(sig_rho=sr, pull_rho=(m["rho"] - res["rho_true"]) / sr)
    if sig_h is not None and sr is not None and c is not None:
        C = np.array([[sig_h ** 2, c * sig_h * sr], [c * sig_h * sr, sr ** 2]])
        d = np.array([m["h"] - res["h_true"], m["rho"] - res["rho_true"]])
        chi2 = float(d @ np.linalg.solve(C, d))
        out.update(corr=c, chi2=chi2, nsig=chi2_to_sigma(chi2, 2))
    return out


def hop_table(res):
    """One row per (model, start): init -> hopping -> full-sample fit."""
    import pandas as pd
    rows = []
    for r in res["runs"]:
        rows.append(dict(n_params=r["n"], h_init=r["h_init"], h_hop=r["h_hop"],
                         h_fit=r["h_fit"], NLL_full=r["J_full"],
                         hops=r["n_hops"], evals=r["n_eval_sub"] + r["n_eval_full"],
                         wall_s=r["wall"]))
    df = pd.DataFrame(rows)
    df["dNLL_vs_best"] = df["NLL_full"] - df.groupby("n_params")["NLL_full"].transform("min")
    return df


# ---- potential and the Boltzmann time derivative of each fit ---------------
#   Collisionless Boltzmann, dz/dt = w, dw/dt = -dPhi/dz:
#       df/dt = df/dt|_partial + w df/dz - Phi'(z) df/dw = 0
#   =>  df/dt|_partial = -w df/dz + Phi'(z) df/dw .
#   Each fit's f at t_obs is f(z, w) = f0_fit(B_h(z, w)) (B_h = back-integration
#   at the fit's own h, Liouville); its gradients come from autograd through the
#   integrator, and Phi' is the fit's own potential.
_FOUR_PI_G = 4.0 * math.pi * sim.G
_BARYONS = ((sim.rho0_thin, sim.h_thin_pc), (sim.rho0_thick, sim.h_thick_pc),
            (sim.rho0_gas, sim.h_gas_pc))


def potential(z, h):
    """Phi(z) [(km/s)^2] for DM scale height h (3 baryon sheets + DM sheet)."""
    z = np.asarray(z, dtype=float)
    return sum(_FOUR_PI_G * r * hh ** 2 * np.log(np.cosh(z / hh))
               for r, hh in _BARYONS + ((sim.rho_DM, float(h)),))


def _dphi_dz(z, h):
    """dPhi/dz, torch (same analytic force as the integrator)."""
    if isinstance(h, Pot):
        return h.dphi(z)
    return sum(_FOUR_PI_G * r * hh * torch.tanh(z / hh)
               for r, hh in _BARYONS + ((sim.rho_DM, float(h)),))


class Pot:
    """One potential: the DM layer `dm` = "sech2" (rho_dm fixed at sim.rho_DM,
    the standard model) or "cosh" (rho_dm cosh(z/h), rho free; see
    experiments/cosh_dm.py) with parameters (h, rho), + the fixed baryons."""

    def __init__(self, h, rho=None, dm="sech2", t_obs=T_OBS):
        self.h, self.dm, self.t_obs = float(h), dm, float(t_obs)
        self.rho = sim.rho_DM if rho is None else float(rho)

    def back(self, z, w, t_obs=None):
        """Torch back-integration over t_obs (default: this potential's own t_obs,
        the time of the data) with the fit's 0.5 Myr step."""
        t_obs = self.t_obs if t_obs is None else t_obs
        if self.dm == "cosh":
            from experiments import cosh_dm
            return cosh_dm.backint(z, w, self.h, self.rho, t_obs)
        return torch_back_integrate(z, w, t_obs, torch.tensor(self.h), sim,
                                    dt_step_myr=DT_STEP)

    def back_np(self, z, w, ns=None):
        """Numpy back-integration over t_obs (C.backint for sech2)."""
        if self.dm == "cosh":
            from experiments import cosh_dm
            return cosh_dm.backint_np(z, w, self.h, self.rho, self.t_obs)
        return C.backint(z, w, self.h) if ns is None else C.backint(z, w, self.h, ns=ns)

    def dphi(self, z):
        if self.dm == "cosh":
            from experiments import cosh_dm
            return cosh_dm.dphi_dz(z, self.h, self.rho, torch)
        return _dphi_dz(z, self.h)

    def dphi_np(self, z):
        if self.dm == "cosh":
            from experiments import cosh_dm
            return cosh_dm.dphi_dz(np.asarray(z, float), self.h, self.rho, np)
        return _dphi_dz(torch.as_tensor(np.asarray(z, float)), self.h).numpy()

    def phi(self, z):
        if self.dm == "cosh":
            from experiments import cosh_dm
            return cosh_dm.potential(z, self.h, self.rho)
        return potential(z, self.h)


def _as_pot(p):
    return p if isinstance(p, Pot) else Pot(p)


def res_pot(res, m=None):
    """The true potential of a result (m=None) or that of its fitted model m."""
    dm, t_obs = res.get("dm", "sech2"), res.get("t_obs", T_OBS)
    if m is None:
        return Pot(res["h_true"], res.get("rho_true"), dm, t_obs)
    return Pot(m["h"], m.get("rho"), dm, t_obs)


def _gauss_logf0(mz, sz, mw, sw):
    def lp(z, w):
        return (-0.5 * ((z - mz) / sz) ** 2 - 0.5 * ((w - mw) / sw) ** 2
                - math.log(2 * math.pi * sz * sw))
    return lp


def true_logf0(res):
    """Torch log f0(z0, w0) of the TRUE initial distribution of a result."""
    if res.get("truth") == "two_width":        # true f0 of experiments/two_width_hdm.py
        from experiments.two_width_hdm import true_logf0_torch
        return true_logf0_torch
    if res.get("truth") == "gaia_spiral":      # kicked disc of experiments/gaia_spiral.py
        from experiments import gaia_spiral
        return gaia_spiral.logf0_torch()
    return _gauss_logf0(0.0, C.Z0_SIGMA, 0.0, C.W0_SIGMA)


def _model_logf0(res, m):
    """Torch log f0(z0, w0) of one fitted model in `res`."""
    if m.get("logf0") is not None:             # any model family (fit_tests.add_to_res)
        return m["logf0"]
    if m["kind"] == "analytic":
        zb, wb = _backint(res["z_data"], res["w_data"], m["h"])
        return _gauss_logf0(zb.mean(), zb.std(), wb.mean(), wb.std())
    if m.get("model_name"):                    # two-width fits (two_width_hdm.py)
        from experiments import two_width_hdm as TW
        model = TW.make_model(m["model_name"]); model.load_state_dict(m["flow_state"])
        model.eval()
        return model.log_prob
    state = m.get("flow_state")                # the reconciled fit
    if state is None:                          # older caches: best raw start
        state = min((r for r in res["runs"] if r["n"] == m["n"]),
                    key=lambda r: r["J_full"])["flow_state"]
    flow = make_flow(m["n"], mirror=m.get("mirror", False))
    flow.load_state_dict(state); flow.eval()
    return flow.log_prob


def _f_and_grads(logf0, h, Z, W, t_obs=None, chunk=20000):
    """f(z, w, t_obs) and its z / w gradients (pointwise, autograd through the
    integrator) on the points (Z, W); evaluated in chunks to bound memory.
    `h` = a scale height (standard sech^2 model) or a `Pot`; t_obs=None -> the
    Pot's own t_obs."""
    P = _as_pot(h)
    zr, wr = np.asarray(Z, dtype=float).ravel(), np.asarray(W, dtype=float).ravel()
    parts = []
    for a in range(0, zr.size, chunk):
        z = torch.tensor(zr[a:a + chunk], requires_grad=True)
        w = torch.tensor(wr[a:a + chunk], requires_grad=True)
        zb, wb = P.back(z, w, t_obs)
        lp = logf0(zb, wb)
        gz, gw = torch.autograd.grad(lp.sum(), (z, w))
        f = torch.exp(lp).detach()
        parts.append((f, f * gz, f * gw, z.detach(), w.detach()))
    return tuple(torch.cat([p[k] for p in parts]) for k in range(5))


def _f_values(logf0, h, Z, W, t_obs=None, chunk=50000):
    """f(z, w, t_obs) only (no gradients), chunked."""
    P = _as_pot(h)
    zr, wr = np.asarray(Z, dtype=float).ravel(), np.asarray(W, dtype=float).ravel()
    out = []
    with torch.no_grad():
        for a in range(0, zr.size, chunk):
            zb, wb = P.back(torch.tensor(zr[a:a + chunk]), torch.tensor(wr[a:a + chunk]),
                            t_obs)
            out.append(torch.exp(logf0(zb, wb)))
    return torch.cat(out)


# ---- coarse-graining at the inter-star spacing --------------------------------
#   A pdf estimated from N stars carries no information below the spacing between
#   stars, so its derivative is only meaningful at scales >= that spacing.  The
#   coarse-grained field is  f_bar = K_l * f  with K_l a Gaussian whose width l(z, w)
#   is the LOCAL mean inter-star spacing of the observed stars (in data-sd units,
#   l = 1/sqrt(n), n from the k-th neighbour distance); its derivatives are
#   K_l * grad f (convolution commutes with differentiation), evaluated from the
#   exact autograd gradients on a fine padded grid, then resampled.
def spacing_map(z, w, Z, W, k=32):
    """Local mean inter-star spacing l = 1/sqrt(n) at the points (Z, W), in units
    of the data sd (z and w scaled by their own sd).  Returns (l, sd_z, sd_w)."""
    from scipy.spatial import cKDTree
    sz, sw = float(np.std(z)), float(np.std(w))
    d, _ = cKDTree(np.c_[z / sz, w / sw]).query(
        np.c_[np.ravel(Z) / sz, np.ravel(W) / sw], k=k)
    return (d[:, -1] * np.sqrt(np.pi / k)).reshape(np.shape(Z)), sz, sw


def _var_smooth(arrs, sig, sz, sw, dz, dw, n_lev=14):
    """Gaussian smoothing with a per-pixel width sig (data-sd units), arrays on a
    (w, z) grid of spacing (dw, dz): a bank of fixed-width filters, interpolated
    per pixel in log width."""
    from scipy.ndimage import gaussian_filter
    lv = np.geomspace(sig.min(), sig.max() * 1.0001, n_lev)
    x = np.interp(np.log(sig), np.log(lv), np.arange(n_lev))
    i0 = np.clip(np.floor(x).astype(int), 0, n_lev - 2)
    t = x - i0
    out = []
    for a in arrs:
        S = np.stack([gaussian_filter(a, (l * sw / dw, l * sz / dz), mode="nearest")
                      for l in lv])
        lo = np.take_along_axis(S, i0[None], 0)[0]
        hi = np.take_along_axis(S, (i0 + 1)[None], 0)[0]
        out.append((1 - t) * lo + t * hi)
    return out


class _Fields:
    """f, df/dz, df/dw (and f at other times) on the display grid (zg x wg):
    pointwise if smooth is None, else coarse-grained with a Gaussian of width
    smooth x the local inter-star spacing of the observed stars (z_obs, w_obs)."""

    def __init__(self, zg, wg, z_obs, w_obs, smooth=None, pix_frac=2.5, max_n=900):
        self.zg, self.wg, self.smooth = zg, wg, smooth
        Z, W = np.meshgrid(zg, wg)
        self.Z, self.W = Z, W
        if smooth is None:
            return
        ell, sz, sw = spacing_map(z_obs, w_obs, Z, W)
        sig = smooth * ell
        pad_z, pad_w = 3 * sig.max() * sz, 3 * sig.max() * sw
        dz = min(sig.min() * sz / pix_frac, zg[1] - zg[0])
        dw = min(sig.min() * sw / pix_frac, wg[1] - wg[0])
        nz = int(min(np.ceil((zg[-1] - zg[0] + 2 * pad_z) / dz) + 1, max_n))
        nw = int(min(np.ceil((wg[-1] - wg[0] + 2 * pad_w) / dw) + 1, max_n))
        self.zf = np.linspace(zg[0] - pad_z, zg[-1] + pad_z, nz)
        self.wf = np.linspace(wg[0] - pad_w, wg[-1] + pad_w, nw)
        self.Zf, self.Wf = np.meshgrid(self.zf, self.wf)
        ell_f, _, _ = spacing_map(z_obs, w_obs, self.Zf, self.Wf)
        self.sig_f, self.sz, self.sw = smooth * ell_f, sz, sw
        self.ell = ell                                  # display grid, sd units
        ell_s, _, _ = spacing_map(z_obs, w_obs, z_obs, w_obs)   # at the stars
        self.ell_med = (float(np.median(ell_s)) * sz, float(np.median(ell_s)) * sw)
        self.ell_range = (float(ell.min()), float(ell.max()))
        self.fine_shape = (nw, nz)

    def _down(self, arrs):
        from scipy.interpolate import RegularGridInterpolator
        dz, dw = self.zf[1] - self.zf[0], self.wf[1] - self.wf[0]
        sm = _var_smooth([a.reshape(self.Zf.shape) for a in arrs], self.sig_f,
                         self.sz, self.sw, dz, dw)
        pts = np.c_[self.W.ravel(), self.Z.ravel()]
        return [torch.tensor(RegularGridInterpolator((self.wf, self.zf), a)(pts))
                for a in sm]

    def grads(self, logf0, h):
        """(f, f_z, f_w, z, w), flattened over the display grid."""
        return self.grads_ext(logf0, h)[:5]

    def grads_ext(self, logf0, h, extra=()):
        """(f, f_z, f_w, z, w, [g(f_z, f_w, z, w) for g in extra]).  Each extra
        field g (e.g. the Boltzmann df/dt = -w f_z + Phi' f_w) is formed POINTWISE
        and only then coarse-grained: K * g.  Smoothing commutes with d/dt but not
        with the products by w and Phi'(z), so K * (df/dt) is d/dt of the
        coarse-grained f exactly, while -w (K*f_z) + Phi' (K*f_w) is not."""
        if self.smooth is None:
            f, fz, fw, z, w = _f_and_grads(logf0, h, self.Z, self.W)
            return f, fz, fw, z, w, [g(fz, fw, z, w) for g in extra]
        f, fz, fw, z, w = _f_and_grads(logf0, h, self.Zf, self.Wf)
        sm = self._down([a.numpy() for a in [f, fz, fw] + [g(fz, fw, z, w) for g in extra]])
        return (sm[0], sm[1], sm[2], torch.tensor(self.Z.ravel()),
                torch.tensor(self.W.ravel()), sm[3:])

    def dfdt(self, logf0, P, P_phi=None):
        """Coarse-grained Boltzmann df/dt of f = f0(B_P) in the potential P_phi
        (default P), flattened over the display grid."""
        Q = P if P_phi is None else P_phi
        return self.grads_ext(logf0, P, [lambda fz, fw, z, w: _dfdt(fz, fw, z, w, Q)])[5][0]

    def values(self, logf0, h, t_obs):
        """f at time t_obs, flattened over the display grid."""
        if self.smooth is None:
            return _f_values(logf0, h, self.Z, self.W, t_obs)
        return self._down([_f_values(logf0, h, self.Zf, self.Wf, t_obs).numpy()])[0]


def _dfdt(f_z, f_w, z, w, h_phi):
    """Boltzmann df/dt|_partial per Myr, with the potential of scale height h_phi
    (or the `Pot` h_phi)."""
    return ((-w * f_z + _dphi_dz(z, h_phi) * f_w) * sim.MYR_TO_TUNIT)


def dfdt_maps(res, zlim, wlim, ng=160, smooth=None):
    """Potential + Boltzmann df/dt at t_obs for the truth and every model in res,
    on a (zlim x wlim) grid.  Per model:
        dfdt      -- own f, own Phi (what the fit predicts)
        err       -- dfdt - true dfdt
        err_phi   -- (Phi'_fit - Phi'_true) df_fit/dw : the part due to h alone
        err_f     -- own f, TRUE Phi, minus truth     : the part due to f alone
    plus rel_* = ||.|| / ||true dfdt|| over the grid.  Also a finite-difference
    check of the truth: [f(t+1) - f(t-1)] / 2 Myr against the Boltzmann value.

    `smooth` = None: pointwise derivatives.  A number s: every field (truth, fits,
    finite-difference check) is COARSE-GRAINED with a Gaussian of width s x the
    local inter-star spacing of the observed stars before differentiating -- a
    pdf has no meaning below the spacing of the stars it is estimated from
    (see `_Fields`)."""
    key = (tuple(np.round(zlim, 3)), tuple(np.round(wlim, 3)), int(ng),
           None if smooth is None else float(smooth))
    cache = res.setdefault("_dfdt", {})
    if key in cache:
        return cache[key]
    zg = np.linspace(*zlim, ng); wg = np.linspace(*wlim, ng)
    F = _Fields(zg, wg, res["z_data"], res["w_data"], smooth)
    shape = F.Z.shape
    true_lp = true_logf0(res)
    Pt = res_pot(res)                          # the true potential (sech^2 or cosh DM)
    # df/dt and the two Boltzmann terms are formed pointwise, THEN coarse-grained
    f, fz, fw, z, w, (d_true, term_z, term_w) = F.grads_ext(true_lp, Pt, [
        lambda fz, fw, z, w: _dfdt(fz, fw, z, w, Pt),
        lambda fz, fw, z, w: -w * fz * sim.MYR_TO_TUNIT,
        lambda fz, fw, z, w: Pt.dphi(z) * fw * sim.MYR_TO_TUNIT])
    # finite-difference check of the equation (and its sign) on the truth
    t_obs = res.get("t_obs", T_OBS)
    fp = F.values(true_lp, Pt, t_obs + 1.0)
    fm = F.values(true_lp, Pt, t_obs - 1.0)
    d_fd = (fp - fm) / 2.0
    nrm = float(torch.linalg.norm(d_true))
    fd_rel = float(torch.linalg.norm(d_fd - d_true)) / nrm
    fd_rel_flip = float(torch.linalg.norm(d_fd + d_true)) / nrm   # the sign-flipped form
    zp = np.linspace(*zlim, 300)
    # the two Boltzmann terms separately (they nearly cancel: the equilibrium
    # part of f drops out of their sum)
    term_z = term_z.numpy().reshape(shape)
    term_w = term_w.numpy().reshape(shape)
    fz_true, fw_true = fz, fw
    out = dict(zg=zg, wg=wg, true=d_true.numpy().reshape(shape), f_true=f.numpy().reshape(shape),
               fd=d_fd.numpy().reshape(shape), fd_rel=fd_rel, fd_rel_flip=fd_rel_flip,
               fz_true=fz.numpy().reshape(shape), fw_true=fw.numpy().reshape(shape),
               term_z=term_z, term_w=term_w,
               zphi=zp, phi_true=Pt.phi(zp), models=[], smooth=smooth)
    if smooth is not None:
        out.update(ell=F.ell, ell_med=F.ell_med, ell_range=F.ell_range,
                   fine_shape=F.fine_shape)
    for m in res["models"]:
        Pm = res_pot(res, m)
        f, fz, fw, z, w, (d, d_tphi) = F.grads_ext(_model_logf0(res, m), Pm, [
            lambda fz, fw, z, w: _dfdt(fz, fw, z, w, Pm),
            lambda fz, fw, z, w: _dfdt(fz, fw, z, w, Pt)])
        e, e_phi, e_f = d - d_true, d - d_tphi, d_tphi - d_true
        f_true = torch.tensor(out["f_true"].ravel())
        out["models"].append(dict(
            f_rel=float(torch.linalg.norm(f - f_true) / torch.linalg.norm(f_true)),
            f=f.numpy().reshape(shape), label=m["label"], kind=m["kind"], h=m["h"], rho=m.get("rho"),
            dfdt=d.numpy().reshape(shape), err=e.numpy().reshape(shape),
            err_phi=e_phi.numpy().reshape(shape), err_f=e_f.numpy().reshape(shape),
            rel=float(torch.linalg.norm(e)) / nrm,
            rel_phi=float(torch.linalg.norm(e_phi)) / nrm,
            rel_f=float(torch.linalg.norm(e_f)) / nrm,
            fz=fz.numpy().reshape(shape), fw=fw.numpy().reshape(shape),
            fz_rel=float(torch.linalg.norm(fz - fz_true) / torch.linalg.norm(fz_true)),
            fw_rel=float(torch.linalg.norm(fw - fw_true) / torch.linalg.norm(fw_true)),
            slope_ratio=float(torch.maximum(fz.abs().max() / fz_true.abs().max(),
                                            fw.abs().max() / fw_true.abs().max())),
            phi=Pm.phi(zp)))
    cache[key] = out
    return out
