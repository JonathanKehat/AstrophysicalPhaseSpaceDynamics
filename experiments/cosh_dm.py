"""Dark-matter layer rho(z) = rho_dm cosh(z / h_dm) with BOTH rho_dm and h_dm free.

The standard model (`sim`, hop_hdm) has a sech^2 DM sheet with rho_dm FIXED, so
h_dm enters only through the weak anharmonic terms (the midplane curvature
4 pi G rho_dm does not depend on h) and is poorly constrained.  Here the DM
density GROWS away from the midplane on the scale h_dm:

    rho(z) = rho_dm cosh(z/h),   Phi(z) = 4 pi G rho_dm h^2 [cosh(z/h) - 1],
    dPhi/dz = 4 pi G rho_dm h sinh(z/h)

(baryons unchanged).  Fisher test (scratchpad fisher_dm.py, N = 20000,
free-Gaussian f0): sigma_h/h = 2.3 % (sech^2, rho fixed) -> 16 % (sech^2, rho
free, corr -0.99) vs 0.5 % (cosh, rho fixed) -> 1.7 % (cosh, rho free).

Same protocol as hop_hdm.basin_hop_h, with the potential parameters
theta = (h, rho) fitted jointly with every flow parameter:
  * basin hopping jumps h (N(0, 45 pc), or uniform +-180 pc 1 time in 4) AND
    log rho (N(0, 0.3)); local step = ONE L-BFGS over (h, rho, flow) on a
    fixed 4000-star subsample; greedy acceptance; full-sample refine.
  * profile in h around the best start: at each fixed h, (rho, flow) re-fitted
    jointly on the full sample (warm-started outward).
The data are re-simulated in THIS potential (truth rho = 0.01, h = 250 pc),
same f0 (centred Gaussian, sigma_w = 20 km/s, sigma_z = sigma_w / nu; nu is
unchanged since rho(0) = rho_dm) and seeds as NF_hdm_fit__gaussian.
"""
import math
import time

import numpy as np
import torch

from experiments import common as C
from experiments.common import H_SCALE, DT_STEP, T_OBS, sim
from experiments.hop_hdm import make_flow

H_TRUE = 250.0
RHO_TRUE = 0.01
LADDER = (4, 8, 16, 32)
STARTS = ((160.0, 0.020), (200.0, 0.005), (320.0, 0.020), (500.0, 0.005))
H_BOUNDS = (150.0, 800.0)     # below ~150 pc the cosh force at |z|~1.3 kpc is too
RHO_BOUNDS = (1e-3, 0.05)     # stiff for the 0.5 Myr leapfrog step
RHO_SCALE = 0.1               # rho = RHO_TRUE * exp(RHO_SCALE * q)  (q is O(1))
MAX_WORKERS = 4               # default parallel fits (memory: ~2 GB each at N = 20000)

_G4 = 4.0 * math.pi * sim.G
_BARYONS = ((sim.rho0_thin, sim.h_thin_pc), (sim.rho0_thick, sim.h_thick_pc),
            (sim.rho0_gas, sim.h_gas_pc))
_MY = sim.MYR_TO_TUNIT
DM_FORM = "cosh"      # the dark-matter layer: "cosh" = rho cosh(z/h), Phi = 4 pi G rho h^2 [cosh(z/h) - 1] (this
                      # module's model, every cache before 2026-11-19); "lncosh" = a sech^2 sheet rho sech^2(z/h),
                      # Phi = 4 pi G rho h^2 ln cosh(z/h) (set by satellite_nn when SNN_ERRORS = 1); "const" = a halo of
                      # constant density rho, Phi = 2 pi G rho z^2, h unused (satellite_nn, SNN_DM = const)


# ---- potential -------------------------------------------------------------
def dphi_dz(z, h, rho, lib=np):
    """dPhi/dz [(km/s)^2/pc]: 3 sech^2 baryon sheets + the DM layer (DM_FORM)."""
    if DM_FORM == "const":
        out = _G4 * rho * z
    else:
        out = _G4 * rho * h * (lib.tanh(z / h) if DM_FORM == "lncosh" else lib.sinh(z / h))
    for r, hh in _BARYONS:
        out = out + _G4 * r * hh * lib.tanh(z / hh)
    return out


def d2phi_dz2(z, h, rho, lib=np):
    """d2Phi/dz2 = 4 pi G rho_tot(z) [(km/s)^2/pc^2]."""
    if DM_FORM == "const":
        out = _G4 * rho + 0.0 * z
    else:
        out = _G4 * rho * (1.0 / lib.cosh(z / h) ** 2 if DM_FORM == "lncosh" else lib.cosh(z / h))
    for r, hh in _BARYONS:
        out = out + _G4 * r / lib.cosh(z / hh) ** 2
    return out


def force_and_slope(z, h, rho):
    """(dPhi/dz, d2Phi/dz2) as torch tensors, the tanh's shared (sech^2 = 1 - tanh^2): what the tangent map
    of the back-integration needs at every step."""
    if DM_FORM == "const":
        f, s = _G4 * rho * z, _G4 * rho + 0.0 * z
    elif DM_FORM == "lncosh":
        t = torch.tanh(z / h)
        f, s = _G4 * rho * h * t, _G4 * rho * (1.0 - t * t)
    else:
        f, s = _G4 * rho * h * torch.sinh(z / h), _G4 * rho * torch.cosh(z / h)
    for r, hh in _BARYONS:
        t = torch.tanh(z / hh)
        f, s = f + _G4 * r * hh * t, s + _G4 * r * (1.0 - t * t)
    return f, s


def potential(z, h=H_TRUE, rho=RHO_TRUE):
    """Phi(z) [(km/s)^2]."""
    z = np.asarray(z, dtype=float)
    if DM_FORM == "const":
        dm = 0.5 * (z / h) ** 2
    else:
        dm = np.log(np.cosh(z / h)) if DM_FORM == "lncosh" else (np.cosh(z / h) - 1.0)
    return (_G4 * rho * h ** 2 * dm
            + sum(_G4 * r * hh ** 2 * np.log(np.cosh(z / hh)) for r, hh in _BARYONS))


def _leapfrog(z, w, h, rho, t_myr, n, lib):
    """KDK leapfrog over t_myr (negative = backwards) in n steps."""
    dt = t_myr * _MY / n
    w = w - 0.5 * dt * dphi_dz(z, h, rho, lib)
    for i in range(n):
        z = z + dt * w
        w = w - (dt if i < n - 1 else 0.5 * dt) * dphi_dz(z, h, rho, lib)
    return z, w


def make_data(N=20000, seed_sample=3):
    """Centred-Gaussian f0 (as C.make_gaussian_data) evolved 400 Myr in the
    cosh-DM potential at the truth, 12000 steps."""
    z0, w0 = sim.sample_near_midplane(N=N, z_sigma_pc=C.Z0_SIGMA,
                                      w_sigma_kms=C.W0_SIGMA, seed=seed_sample)
    return _leapfrog(z0, w0, H_TRUE, RHO_TRUE, T_OBS, 12000, np)


T_FIT = T_OBS     # back-integration time of the fits [Myr]; set_t_obs() for other data


def set_t_obs(t_obs):
    """Set the time since t=0 of the data being fitted (default T_OBS = 400 Myr;
    the Gaia-like spiral of experiments/gaia_spiral.py uses 700)."""
    global T_FIT
    T_FIT = float(t_obs)


def backint(z, w, h, rho, t_obs=None):
    """Back-integrate to t=0 with the fit's 0.5 Myr step (torch in -> torch out,
    differentiable in h and rho).  t_obs defaults to T_FIT."""
    t_obs = T_FIT if t_obs is None else t_obs
    return _leapfrog(z, w, h, rho, -t_obs, int(round(t_obs / DT_STEP)), torch)


def backint_np(z, w, h, rho, t_obs=None):
    with torch.no_grad():
        zb, wb = backint(torch.as_tensor(np.asarray(z, float)),
                         torch.as_tensor(np.asarray(w, float)), float(h), float(rho), t_obs)
    return zb.numpy(), wb.numpy()


def _rho(q):
    return RHO_TRUE * torch.exp(RHO_SCALE * q)


def _q(rho):
    return math.log(float(rho) / RHO_TRUE) / RHO_SCALE


# ---- local joint minimisation ---------------------------------------------
def _local(zt, wt, h, rho, flow, fix_h=False, max_iter=80, tol=1e-4, counter=None,
           fix_rho=False):
    """ONE L-BFGS minimisation of NLL over (h, rho, all flow params) from
    (h, rho); h (rho) held fixed if `fix_h` (`fix_rho`) (profiles).  Couplings
    warm-started, affine part reset to the starting cloud.  Returns
    (h, rho, NLL_total)."""
    hlo, hhi = H_BOUNDS
    qlo, qhi = _q(RHO_BOUNDS[0]), _q(RHO_BOUNDS[1])
    u = torch.nn.Parameter(torch.tensor(float(np.clip(h, hlo, hhi)) / H_SCALE))
    q = torch.nn.Parameter(torch.tensor(float(np.clip(_q(rho), qlo, qhi))))
    with torch.no_grad():
        flow.set_ref(*backint(zt, wt, u * H_SCALE, _rho(q)))

    def total():
        zb, wb = backint(zt, wt, torch.clamp(u * H_SCALE, hlo, hhi),
                         _rho(torch.clamp(q, qlo, qhi)))
        return -flow.log_prob(zb, wb).sum()

    params = ([] if fix_h else [u]) + ([] if fix_rho else [q]) + list(flow.parameters())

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

    prev, prev_t, quiet, restarted = None, None, 0, False
    for _ in range(int(max_iter)):
        try:
            J = float(lb.step(closure).detach())
        except Exception:
            break
        if not math.isfinite(J):
            break
        th = (u.item() * H_SCALE, q.item())
        still = (prev is not None and abs(prev - J) < tol
                 and abs(th[0] - prev_t[0]) < 0.02 and abs(th[1] - prev_t[1]) < 1e-3)
        quiet = quiet + 1 if still else 0
        if quiet >= 3:
            if restarted:
                break
            restarted, quiet = True, 0
            lb = new_lbfgs()
        prev, prev_t = J, th
    with torch.no_grad():
        J = float(total())
    return (float(np.clip(u.item() * H_SCALE, hlo, hhi)),
            float(_rho(torch.clamp(q, qlo, qhi))), J)


def basin_hop(z, w, h_init, rho_init, n_params, seed=0, n_iter=25, patience=8,
              n_sub=4000, h_jump=45.0, lrho_jump=0.3, hop_iter=150, full_iter=500):
    """Global MLE of (h, rho) + flow by basin hopping from (h_init, rho_init)."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    idx = np.random.default_rng(0).choice(z.size, size=min(n_sub, z.size), replace=False)
    zs, ws = torch.tensor(z[idx]), torch.tensor(w[idx])
    flow = make_flow(n_params, seed)
    keep = {"state": None}
    n_eval = [0]

    def minimise(h0, r0, full=False):
        if keep["state"] is not None:
            flow.load_state_dict(keep["state"])
        zt, wt = (torch.tensor(z), torch.tensor(w)) if full else (zs, ws)
        return _local(zt, wt, h0, r0, flow, max_iter=full_iter if full else hop_iter,
                      counter=n_eval)

    def remember():
        keep["state"] = {k: v.detach().clone() for k, v in flow.state_dict().items()}

    h, rho, fx = minimise(h_init, rho_init)
    remember()
    hops = [dict(kind="init", prop=(h_init, rho_init), land=(h, rho), nll=fx, accepted=True)]
    stale = 0
    for _ in range(int(n_iter)):
        dh = (rng.uniform(-1, 1) * 4.0 * h_jump if rng.random() < 0.25
              else rng.normal(0.0, h_jump))
        ch = float(np.clip(h + dh, *H_BOUNDS))
        cr = float(np.clip(rho * math.exp(rng.normal(0.0, lrho_jump)), *RHO_BOUNDS))
        nh, nr, nf = minimise(ch, cr)
        acc = nf < fx - 1e-9
        hops.append(dict(kind="hop", prop=(ch, cr), land=(nh, nr), nll=nf, accepted=bool(acc)))
        if acc:
            h, rho, fx = nh, nr, nf
            remember()
            stale = 0
        else:
            stale += 1
            if stale >= int(patience):
                break
    h_hop, rho_hop = h, rho
    h_fit, rho_fit, J_full = minimise(h_hop, rho_hop, full=True)
    remember()
    return dict(n=int(n_params), h_init=float(h_init), rho_init=float(rho_init),
                h_hop=h_hop, rho_hop=rho_hop, nll_hop_sub=fx,
                h_fit=h_fit, rho_fit=rho_fit, J_full=J_full,
                flow_state=keep["state"], hops=hops, n_hops=len(hops) - 1,
                n_eval=n_eval[0], wall=time.time() - t0)


def profile_h(z, w, h_hat, rho_hat, n_params, state, step=5.0, stop=4.5,
              max_half=120.0, max_iter=200):
    """NLL_p(h) = min_{rho, flow} NLL on a grid AROUND h_hat, walked outward
    (rho and flow warm-started from the neighbour) until Delta-NLL > `stop`
    (after >= 3 points) or |h - h_hat| > max_half.  Returns (hs, nll, rhos)."""
    zt, wt = torch.tensor(z), torch.tensor(w)
    pts = {}
    for sgn in (+1, -1):
        flow = make_flow(n_params); flow.load_state_dict(state)
        rho, k = rho_hat, 0 if sgn > 0 else 1
        while True:
            h = h_hat + sgn * k * step
            if h < H_BOUNDS[0] or h > H_BOUNDS[1] or abs(h - h_hat) > max_half:
                break
            _, rho, J = _local(zt, wt, h, rho, flow, fix_h=True, max_iter=max_iter)
            pts[round(h, 6)] = (J, rho)
            if J - min(v[0] for v in pts.values()) > stop and k > 2:
                break
            k += 1
    hs = np.array(sorted(pts))
    return hs, np.array([pts[h][0] for h in hs]), np.array([pts[h][1] for h in hs])


def profile_rho(z, w, h_hat, rho_hat, n_params, state, step=0.015, stop=4.5,
                max_half=0.4, max_iter=200):
    """NLL_p(rho) = min_{h, flow} NLL on a grid in log rho AROUND rho_hat (step
    `step` in ln rho), walked outward as profile_h.  Returns (rhos, nll, hs)."""
    zt, wt = torch.tensor(z), torch.tensor(w)
    pts = {}
    for sgn in (+1, -1):
        flow = make_flow(n_params); flow.load_state_dict(state)
        h, k = h_hat, 0 if sgn > 0 else 1
        while True:
            lr = sgn * k * step
            rho = rho_hat * math.exp(lr)
            if rho < RHO_BOUNDS[0] or rho > RHO_BOUNDS[1] or abs(lr) > max_half:
                break
            h, _, J = _local(zt, wt, h, rho, flow, fix_rho=True, max_iter=max_iter)
            pts[rho] = (J, h)
            if J - min(v[0] for v in pts.values()) > stop and k > 2:
                break
            k += 1
    rs = np.array(sorted(pts))
    return rs, np.array([pts[r][0] for r in rs]), np.array([pts[r][1] for r in rs])


def _rho_prof_job(job):
    n, h_hat, rho_hat, state = job
    t0 = time.time()
    rs, nll, hs = profile_rho(_CTX["z"], _CTX["w"], h_hat, rho_hat, n, state)
    return dict(n=n, rhos=rs, nll=nll, hs=hs, wall=time.time() - t0)


def rho_profiles(raw, force=False, workers=None):
    """Profile in rho_dm (h and flow re-fitted at every rho) around each model's
    final fit, cached to results/PGC_N<N>_rho_profile.pkl."""
    import os, pickle
    from multiprocessing import get_context
    from experiments import RESULTS_DIR
    path = os.path.join(RESULTS_DIR, f"{raw.get('id', 'PGC')}_N{raw['N']}_rho_profile.pkl")
    if not force and os.path.exists(path):
        return pickle.load(open(path, "rb"))
    jobs = sorted(((n, b["h_fit"], b["rho_fit"], b["flow_state"]) for n, b in raw["best"].items()),
                  key=lambda j: -j[0])
    out = {}
    with get_context("spawn").Pool(min(workers or len(jobs), len(jobs)), initializer=_init,
                                   initargs=(raw["z_obs"], raw["w_obs"],
                                             raw.get("t_obs", T_OBS))) as p:
        for pr in p.imap_unordered(_rho_prof_job, jobs):
            out[pr["n"]] = pr
            k = int(pr["nll"].argmin())
            print(f"  rho profile {pr['n']:>2}p: {len(pr['rhos'])} pts, min at rho={pr['rhos'][k]:.5f} "
                  f"(NLL {pr['nll'][k]:.2f} vs joint {raw['best'][pr['n']]['J_full']:.2f})  "
                  f"[{pr['wall']:.0f}s]", flush=True)
    pickle.dump(out, open(path, "wb"))
    return out


# ---- parallel driver -------------------------------------------------------
_CTX = {}


def _init(z, w, t_obs=T_OBS):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    set_t_obs(t_obs)
    _CTX.update(z=z, w=w)


def _hop_job(job):
    n, (hi, ri), seed = job
    return basin_hop(_CTX["z"], _CTX["w"], hi, ri, n, seed=seed)


def _prof_job(job):
    n, h_hat, rho_hat, state = job
    t0 = time.time()
    hs, nll, rhos = profile_h(_CTX["z"], _CTX["w"], h_hat, rho_hat, n, state)
    return dict(n=n, hs=hs, nll=nll, rhos=rhos, wall=time.time() - t0)


def run_fits(z, w, ladder=LADDER, starts=STARTS, seed=0, workers=None, verbose=True,
             t_obs=T_OBS):
    """All (model, start) basin-hop fits, then one profile per model around its
    best start.  Profiles whose minimum lies below the joint fit re-centre the
    model on that point (joint fit == profile minimum).  `t_obs` = the (known)
    time since t=0 of the data."""
    from multiprocessing import get_context
    import os
    torch.set_default_dtype(torch.float64)
    set_t_obs(t_obs)
    jobs = [(int(n), s, int(seed)) for n in ladder for s in starts]
    # longest jobs first so the 32p fits are never the tail
    jobs.sort(key=lambda j: -j[0])
    # each worker holds an autograd graph through the integrator (~2 GB at
    # N = 20000): 4 workers by default, more only on a big-memory machine
    nw = min(workers or MAX_WORKERS, len(jobs))
    t0 = time.time()
    if verbose:
        print(f"basin hopping: {len(jobs)} fits on {nw} workers ...", flush=True)
    with get_context("spawn").Pool(nw, initializer=_init, initargs=(z, w, t_obs)) as p:
        runs = []
        for r in p.imap_unordered(_hop_job, jobs):
            runs.append(r)
            if verbose:
                print(f"  {r['n']:>2}p start ({r['h_init']:.0f}, {r['rho_init']:.3f}) -> "
                      f"h={r['h_fit']:.1f} rho={r['rho_fit']:.5f} NLL={r['J_full']:.2f}  "
                      f"[{r['wall']:.0f}s, {time.time()-t0:.0f}s total]", flush=True)
        best = {}
        for r in runs:
            if r["n"] not in best or r["J_full"] < best[r["n"]]["J_full"]:
                best[r["n"]] = r
        pj = [(n, best[n]["h_fit"], best[n]["rho_fit"], best[n]["flow_state"]) for n in ladder]
        profs = {}
        for pr in p.imap_unordered(_prof_job, pj):
            profs[pr["n"]] = pr
            if verbose:
                k = int(pr["nll"].argmin())
                print(f"  profile {pr['n']:>2}p: {len(pr['hs'])} pts, min at h={pr['hs'][k]:.1f} "
                      f"(NLL {pr['nll'][k]:.2f} vs joint {best[pr['n']]['J_full']:.2f})  "
                      f"[{pr['wall']:.0f}s]", flush=True)
    return dict(runs=runs, best=best, profiles=profs, wall=time.time() - t0)


def _profile_stats(hs, nll):
    """Best h (parabola through the 3 points round the grid min) and the
    Delta-NLL = 0.5 half-width (edge=True if the profile never reaches 0.5)."""
    d = nll - nll.min()
    k = int(d.argmin())
    h_best = float(hs[k])
    if 0 < k < len(hs) - 1:
        a, b, _ = np.polyfit(hs[k - 1:k + 2], d[k - 1:k + 2], 2)
        if a > 0:
            h_best = float(-b / (2 * a))
    lo, hi = C.cross(hs, d, 0.5, -1), C.cross(hs, d, 0.5, +1)
    edge = lo is None or hi is None
    sig = None if edge else 0.5 * (hi - lo)
    return h_best, sig, edge


def run(cfg):
    N = cfg.get("N", 20000)
    z, w = make_data(N=N, seed_sample=cfg.get("seed", 3))
    fits = run_fits(z, w, ladder=tuple(cfg.get("ladder", LADDER)), workers=cfg.get("workers"))
    summary = {}
    for n, pr in fits["profiles"].items():
        h_best, sig, edge = _profile_stats(pr["hs"], pr["nll"])
        b = fits["best"][n]
        summary[n] = dict(h_joint=b["h_fit"], rho_joint=b["rho_fit"], J_full=b["J_full"],
                          h_prof=h_best, sig_h=sig, edge=edge,
                          rho_prof=float(np.interp(h_best, pr["hs"], pr["rhos"])),
                          J_prof_min=float(pr["nll"].min()))
    return dict(id="PGC", h_true=H_TRUE, rho_true=RHO_TRUE, N=N, z_obs=z, w_obs=w,
                starts=STARTS, **fits, summary=summary)


# ---- the sensitivity test that motivated this model ------------------------
def _dphi_sech2(z, h, rho, lib):
    out = _G4 * rho * h * lib.tanh(z / h)
    for r, hh in _BARYONS:
        out = out + _G4 * r * hh * lib.tanh(z / hh)
    return out


def fisher_table(N=20000, seed_sample=3, cases=(("sech2", 250.0), ("cosh", 250.0))):
    """Fisher forecast of sigma_h and sigma_rho for each DM shape, with rho FIXED
    and rho FREE (marginalised).  Data simulated in each model at
    (rho = 0.01, h); f0 = Gaussian with free mean and sigma (profiled, = the 4p
    affine fit), so this is the best any f0 model can do on these data."""
    import pandas as pd
    global dphi_dz
    cosh_force, rows = dphi_dz, []
    try:
        for shape, h in cases:
            dphi_dz = cosh_force if shape == "cosh" else _dphi_sech2
            z0, w0 = sim.sample_near_midplane(N=N, z_sigma_pc=C.Z0_SIGMA,
                                              w_sigma_kms=C.W0_SIGMA, seed=seed_sample)
            zo, wo = (torch.tensor(a) for a in _leapfrog(z0, w0, h, RHO_TRUE, T_OBS, 12000, np))

            def nll(th):
                zb, wb = backint(zo, wo, torch.exp(th[1]), torch.exp(th[0]))
                return 0.5 * N * (torch.log(zb.var()) + torch.log(wb.var()))
            th = torch.tensor([math.log(RHO_TRUE), math.log(h)], dtype=torch.float64)
            F = torch.autograd.functional.hessian(nll, th).numpy()
            Cv = np.linalg.inv(F)
            rows.append({"DM density": "rho sech^2(z/h)" if shape == "sech2" else "rho cosh(z/h)",
                         "h_true": h,
                         "sigma_h [pc], rho fixed": h / math.sqrt(F[1, 1]),
                         "sigma_h [pc], rho free": h * math.sqrt(Cv[1, 1]),
                         "sigma_rho [Msun/pc^3], h fixed": RHO_TRUE / math.sqrt(F[0, 0]),
                         "sigma_rho [Msun/pc^3], h free": RHO_TRUE * math.sqrt(Cv[0, 0]),
                         "corr(rho, h)": Cv[0, 1] / math.sqrt(Cv[0, 0] * Cv[1, 1])})
    finally:
        dphi_dz = cosh_force
    return pd.DataFrame(rows)


# ---- fixed-f0-family fits of (h, rho) and their calibration over data seeds --
def minimize_theta(nll, x0, bounds, scale, newton=30):
    """Bounded minimum of a smooth torch nll(th) over a few parameters.

    L-BFGS-B in rescaled variables u = th / scale (so a unit trial step is a
    modest move; non-finite values return a huge NLL so the line search backs
    off instead of aborting), then a Newton polish with backtracking: the
    (h, rho) valley is long and narrow (corr ~ 0.95) and L-BFGS-B alone stops
    several nats short of its floor.  The Hessian is a central finite difference
    of the autograd gradient (one backward pass at a time: an autograd
    double-backward through the 1400-step integrator needs several GB per
    process).  Returns (th, nll, cov = inverse Hessian, Newton decrement
    g H^-1 g at the end: < 1e-6 = converged)."""
    from scipy.optimize import minimize
    sc = np.asarray(scale, float)
    lo, hi = np.array([b[0] for b in bounds]), np.array([b[1] for b in bounds])

    def fg(th):
        t = torch.tensor(th, requires_grad=True)
        J = nll(t)
        if not torch.isfinite(J):
            return 1e30, np.zeros_like(th)
        J.backward()
        g = t.grad.numpy().copy()
        return (float(J.detach()), g) if np.all(np.isfinite(g)) else (1e30, np.zeros_like(th))

    def fg_u(u):
        J, g = fg(u * sc)
        return J, g * sc
    r = minimize(fg_u, np.asarray(x0, float) / sc, jac=True, method="L-BFGS-B",
                 bounds=list(zip(lo / sc, hi / sc)), options=dict(maxiter=3000, gtol=1e-9, ftol=1e-16))
    x = r.x * sc
    f, g = fg(x)

    def hess(x):
        H = np.empty((len(x), len(x)))
        for j, e in enumerate(1e-3 * sc):
            dx = np.zeros(len(x)); dx[j] = e
            H[:, j] = (fg(x + dx)[1] - fg(x - dx)[1]) / (2 * e)
        return 0.5 * (H + H.T)
    # damped Newton (Levenberg-Marquardt): a failed step raises the damping and
    # retries (the step turns into a short gradient step), so a stop short of
    # the minimum -- e.g. on the weakly constrained pre-kick potential of the
    # isothermal f0 -- is walked out of instead of given up on
    lam, I = 0.0, np.eye(len(x))
    for _ in range(int(newton)):
        H = hess(x)
        d0 = 1e-6 * max(np.abs(np.diag(H)).max(), 1.0)
        while True:
            try:
                np.linalg.cholesky(H + lam * I)
                break
            except np.linalg.LinAlgError:
                lam = max(10 * lam, d0)
        moved = False
        for _ in range(12):
            step = -np.linalg.solve(H + lam * I, g)
            if lam == 0.0 and float(-g @ step) < 1e-9:
                break                          # converged at a positive-definite minimum
            xn = np.clip(x + step, lo, hi)
            fn, gn = fg(xn)
            if fn < f:
                x, f, g, moved = xn, fn, gn, True
                lam = 0.0 if lam <= d0 else lam / 10
                break
            lam = max(10 * lam, d0)
        if not moved:
            break
    H = hess(x)
    try:
        np.linalg.cholesky(H)
        cov = np.linalg.inv(H)
        dec = float(g @ cov @ g)
    except np.linalg.LinAlgError:              # not at a minimum: flag it
        cov, dec = np.full_like(H, np.nan), np.inf
    return x, f, cov, dec


def fit_theta(nll, start=(H_TRUE, RHO_TRUE)):
    """Minimise nll(th), th = (ln h, ln rho) torch tensor -> (h, rho, cov of th,
    Newton decrement)."""
    bounds = [tuple(map(math.log, H_BOUNDS)), tuple(map(math.log, RHO_BOUNDS))]
    x, _, cov, dec = minimize_theta(nll, np.log(start), bounds, scale=(0.05, 0.05))
    return math.exp(x[0]), math.exp(x[1]), cov, dec


def gauss4p_nll(z, w, t_obs=None):
    """NLL(ln h, ln rho) of the 4p affine flow (a diagonal Gaussian f0) with its 4
    parameters profiled in closed form: N/2 [ln var z_b + ln var w_b] + const."""
    zt, wt = torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float))

    def nll(th):
        zb, wb = backint(zt, wt, torch.exp(th[0]), torch.exp(th[1]), t_obs)
        return 0.5 * zt.numel() * (torch.log(zb.var(unbiased=False))
                                   + torch.log(wb.var(unbiased=False)))
    return nll


def _ens_job(job):
    data, fitter, seed, N, t_obs = job
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    set_t_obs(t_obs)
    z, w = data(N, seed)
    return seed, fitter(z, w)


def seed_ensemble(tag, data, fitter, seeds, N=20000, t_obs=T_OBS, workers=2, force=False):
    """(h, rho, cov) of `fitter(z, w)` on `data(N, seed)` for every seed, cached to
    results/<tag>_N<N>_seeds.pkl.  `data` and `fitter` must be module-level
    functions (they are sent to spawned workers).  Each worker peaks at ~1.7 GB
    (N = 20000, 1400 steps), so keep `workers` small on a laptop.  Returns dict(seeds, h, rho,
    sig_h, sig_rho, chi2 = chi^2 of the truth with each fit's own covariance)."""
    import os, pickle
    from multiprocessing import get_context
    from experiments import RESULTS_DIR
    path = os.path.join(RESULTS_DIR, f"{tag}_N{N}_seeds.pkl")
    if not force and os.path.exists(path):
        return pickle.load(open(path, "rb"))
    jobs = [(data, fitter, int(s), int(N), float(t_obs)) for s in seeds]
    with get_context("spawn").Pool(min(workers, len(jobs))) as p:
        out = sorted(p.map(_ens_job, jobs))
    tru = np.log([H_TRUE, RHO_TRUE])
    h = np.array([o[1][0] for o in out]); rho = np.array([o[1][1] for o in out])
    covs = [o[1][2] for o in out]
    d = [tru - np.log([a, b]) for a, b in zip(h, rho)]
    ens = dict(tag=tag, N=N, t_obs=t_obs, seeds=np.array([o[0] for o in out]), h=h, rho=rho,
               sig_h=h * np.sqrt([c[0, 0] for c in covs]),
               sig_rho=rho * np.sqrt([c[1, 1] for c in covs]),
               corr=np.array([c[0, 1] / math.sqrt(c[0, 0] * c[1, 1]) for c in covs]),
               chi2=np.array([x @ np.linalg.solve(c, x) for x, c in zip(d, covs)]),
               newton_dec=np.array([o[1][3] if len(o[1]) > 3 else np.nan for o in out]))
    pickle.dump(ens, open(path, "wb"))
    return ens


def gaussian_data(N, seed):
    return make_data(N=N, seed_sample=seed)


def gauss4p_fitter(z, w):
    return fit_theta(gauss4p_nll(z, w))


def gauss4p_fit(z, w):
    """The 4p Gaussian fit as a dict with its f0: the diagonal Gaussian of the cloud
    back-integrated in the fitted potential, th = (ln h, ln rho, mz, sz, mw, sw)."""
    h, rho, cov, dec = gauss4p_fitter(z, w)
    zb, wb = backint_np(z, w, h, rho)
    return dict(h=h, rho=rho, cov=cov, dec=dec,
                th=np.array([math.log(h), math.log(rho), zb.mean(), zb.std(), wb.mean(), wb.std()]))


def true_logf0(z, w):
    """Torch log f0 of the true centred Gaussian."""
    return (-0.5 * (z / C.Z0_SIGMA) ** 2 - 0.5 * (w / C.W0_SIGMA) ** 2
            - math.log(2 * math.pi * C.Z0_SIGMA * C.W0_SIGMA))


def oracle_fit(z, w):
    """(h, rho) with f0 FIXED to the true Gaussian: the best any f0 model can do."""
    zt, wt = torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float))

    def nll(th):
        zb, wb = backint(zt, wt, torch.exp(th[0]), torch.exp(th[1]))
        return -true_logf0(zb, wb).sum()
    h, rho, cov, dec = fit_theta(nll)
    return dict(h=h, rho=rho, cov=cov, dec=dec, th=np.log([h, rho]))


# ---- nested warm start (bigger flow seeded by a smaller one's optimum) -----
def nested_refit(z, w, small, n_big, max_iter=500):
    """Fit an n_big flow starting EXACTLY at a smaller model's optimum `small`
    (a basin_hop result): its coupling layers are copied, the extra couplings
    start at zero (= identity), and (h, rho) start at small's values.  Since the
    models are nested the start is no worse than the small fit, so this fixes a
    big-flow basin hop that failed to reach the small flow's NLL."""
    t0 = time.time()
    flow = make_flow(n_big)
    sd = flow.state_dict()
    sd.update({k: v for k, v in small["flow_state"].items() if k in sd})
    flow.load_state_dict(sd)
    h, rho, J = _local(torch.tensor(z), torch.tensor(w), small["h_fit"], small["rho_fit"],
                       flow, max_iter=max_iter)
    return dict(n=int(n_big), h_init=small["h_fit"], rho_init=small["rho_fit"],
                seeded_from=small["n"], h_hop=h, rho_hop=rho, h_fit=h, rho_fit=rho,
                J_full=J, flow_state={k: v.detach().clone() for k, v in flow.state_dict().items()},
                hops=[], n_hops=0, wall=time.time() - t0)


# ---- the notebook result (same format as the old sech^2 notebook) ----------
def notebook_result(raw):
    """Turn the cached PGC fit (`run`) into the dict that hop_hdm /
    common.plot_* consume (hop_hdm.assemble_hop_result with dm="cosh"), so the
    new notebook draws f, Phi and df/dt exactly as the old one did.  One fit
    per model: the best start (32p: the reconciled, 16p-seeded refit)."""
    from experiments import hop_hdm as H
    final = {n: dict(h_fit=b["h_fit"], rho_fit=b["rho_fit"], J_full=b["J_full"],
                     flow_state=b["flow_state"], hs=raw["profiles"][n]["hs"],
                     nll=raw["profiles"][n]["nll"])
             for n, b in raw["best"].items()}
    res = H.assemble_hop_result(
        "PGC", raw["z_obs"], raw["w_obs"],
        true_pdf_z=lambda g: C.gauss_pdf(g, 0.0, C.Z0_SIGMA),
        true_pdf_w=lambda g: C.gauss_pdf(g, 0.0, C.W0_SIGMA),
        runs=raw["runs"], final=final, starts=[s[0] for s in STARTS],
        analytic=False, dm="cosh", rho_true=RHO_TRUE)
    for m in res["models"]:                   # the rho at each profile point
        pr = raw["profiles"][m["n"]]
        m["prof_rho"] = (pr["hs"], pr["rhos"])
    attach_rho_sigma(res, raw)
    return res


def rho_sigma_corr(hprof, rprof):
    """(sigma_rho, corr(h, rho)) from the two profiles of one fit: sigma_rho =
    Delta-NLL = 0.5 half-width of the rho profile; corr from the slopes of the
    two ridges near their minima, slope(rho_hat on h) x slope(h_hat on rho) =
    corr^2 (sign of either slope)."""
    _, sig_r, edge = _profile_stats(rprof["rhos"], rprof["nll"])
    k1, k2 = hprof["nll"].argsort()[:5], rprof["nll"].argsort()[:5]
    s1 = np.polyfit(hprof["hs"][k1], hprof["rhos"][k1], 1)[0]
    s2 = np.polyfit(rprof["rhos"][k2], rprof["hs"][k2], 1)[0]
    return (None if edge else sig_r), float(np.sign(s1) * math.sqrt(max(s1 * s2, 0.0)))


def attach_rho_sigma(res, raw):
    """Put sigma_rho and corr(h, rho) on every model of a notebook result, from
    the CACHED rho profile (results/<id>_N<N>_rho_profile.pkl); nothing is
    computed if it is missing (then hop_hdm.param_pulls reports h only)."""
    import os, pickle
    from experiments import RESULTS_DIR
    path = os.path.join(RESULTS_DIR, f"{raw.get('id', 'PGC')}_N{raw['N']}_rho_profile.pkl")
    if not os.path.exists(path):
        return
    rprof = pickle.load(open(path, "rb"))
    for m in res["models"]:
        if m["n"] in rprof:
            m["sig_rho"], m["corr_hrho"] = rho_sigma_corr(raw["profiles"][m["n"]], rprof[m["n"]])


def walk_refit(z, w, start, n, h_target, step=5.0, max_iter=500):
    """Carry the fit `start` (a basin_hop-style dict) along the profile to
    h_target -- (rho, flow) re-fitted at fixed h every `step` pc, warm-started
    -- then release h and minimise (h, rho, flow) jointly from there.  Used when
    a profile walk found a lower point than the joint fit (whose flow state the
    profile does not store)."""
    t0 = time.time()
    zt, wt = torch.tensor(z), torch.tensor(w)
    flow = make_flow(n); flow.load_state_dict(start["flow_state"])
    h, rho = start["h_fit"], start["rho_fit"]
    hs = np.arange(h, h_target, step if h_target > h else -step)[1:].tolist() + [h_target]
    for hh in hs:
        _, rho, J = _local(zt, wt, hh, rho, flow, fix_h=True, max_iter=200)
        print(f"  walk h={hh:.1f}: rho={rho:.5f} NLL={J:.2f}", flush=True)
    h, rho, J = _local(zt, wt, h_target, rho, flow, max_iter=max_iter)
    return dict(n=int(n), h_init=start["h_fit"], rho_init=start["rho_fit"],
                seeded_from=f"profile walk to {h_target:.1f}", h_hop=h, rho_hop=rho,
                h_fit=h, rho_fit=rho, J_full=J,
                flow_state={k: v.detach().clone() for k, v in flow.state_dict().items()},
                hops=[], n_hops=0, wall=time.time() - t0)
