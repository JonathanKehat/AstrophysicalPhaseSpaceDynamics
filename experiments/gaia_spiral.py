"""A Gaia-like vertical phase-space spiral (Antoja et al. 2018) in the cosh-DM
potential of experiments/cosh_dm.py.

Recipe (the standard model of the Gaia spiral): an EQUILIBRIUM disc is given an
impulsive vertical velocity kick (e.g. a passage of Sagittarius) and then phase
mixes; the anharmonic potential winds the displaced, angle-coherent part into a
ONE-armed spiral.

    f_eq(z, w) = sum_k a_k exp(-E / s_k^2) / Z_k,   E = w^2/2 + Phi(z)
                 (isothermal thin + thick populations, each in equilibrium)
    f0(z, w)   = f_eq(z, w - dw)      the kicked disc at t = 0 (analytic, known)
    f(t_obs)   = f0 phase-mixed in Phi for t_obs

Defaults matched by eye to Widmark et al. 2021 (A&A 653, A86), Fig. 4 (sample
s = 0, Gaia EDR3): thin s = 14 km/s (70 %), thick s = 30 km/s (30 %), kick
dw = -4 km/s, t_obs = 700 Myr -> a one-armed spiral with ~1.5-2 wraps inside
|Z| < 700 pc, |W| < 40 km/s and a relative-density amplitude of 0.2-0.4, red
(over-dense) arm at W ~ -30 km/s below the midplane.  Binney & Schoenrich / Antoja
estimate 300-900 Myr since the perturbation.  View it as in the paper with
`widmark_view` (20 pc x 1 km/s bins smoothed to 40 pc x 2 km/s, outer mask of
their Eq. 22).
"""
import math

import numpy as np
import torch

from experiments import cosh_dm as D

POPS = ((0.7, 14.0), (0.3, 30.0))      # (fraction, velocity dispersion [km/s])
KICK = -4.0                            # dw [km/s]
T_SPIRAL = 700.0                       # time since the kick [Myr]
_ZG = np.linspace(-4000.0, 4000.0, 40001)


def _rho_z(s, h=D.H_TRUE, rho=D.RHO_TRUE):
    """Normalised vertical density exp(-Phi/s^2) of one isothermal population."""
    p = np.exp(-D.potential(_ZG, h, rho) / s ** 2)
    return p / np.trapz(p, _ZG)


def sample_f0(N, pops=POPS, kick=KICK, seed=3):
    """N stars from the kicked equilibrium disc f0 (t = 0)."""
    rng = np.random.default_rng(seed)
    comp = rng.choice(len(pops), size=N, p=[a for a, _ in pops])
    z, w = np.empty(N), np.empty(N)
    for k, (_, s) in enumerate(pops):
        m = comp == k
        cdf = np.cumsum(_rho_z(s)); cdf /= cdf[-1]
        z[m] = np.interp(rng.random(m.sum()), cdf, _ZG)
        w[m] = rng.normal(0.0, s, m.sum()) + kick
    return z, w


def make_data(N=20000, pops=POPS, kick=KICK, t_obs=T_SPIRAL, seed=3, n_steps=12000):
    """The observed snapshot at t_obs (true potential, fine integration)."""
    z0, w0 = sample_f0(N, pops, kick, seed)
    return D._leapfrog(z0, w0, D.H_TRUE, D.RHO_TRUE, t_obs, n_steps, np)


def logf0_torch(pops=POPS, kick=KICK):
    """Torch log f0(z, w) of the true (kicked) initial disc."""
    lZ = [math.log(np.trapz(np.exp(-D.potential(_ZG) / s ** 2), _ZG)) for _, s in pops]

    def lp(z, w):
        E = 0.5 * (w - kick) ** 2 + _phi_t(z)
        terms = [math.log(a) - E / s ** 2 - lz - 0.5 * math.log(2 * math.pi * s ** 2)
                 for (a, s), lz in zip(pops, lZ)]
        return torch.logsumexp(torch.stack(terms), 0)
    return lp


def run(cfg):
    """The cosh-DM fit (experiments/cosh_dm.py: basin hop in (h, rho) + flow, then
    a profile in h) on the Gaia-like spiral: same protocol and starts as PGC,
    t_obs = T_SPIRAL known (pinned)."""
    N = cfg.get("N", 20000)
    z, w = make_data(N=N, seed=cfg.get("seed", 3))
    fits = D.run_fits(z, w, ladder=tuple(cfg.get("ladder", D.LADDER)),
                      workers=cfg.get("workers"), t_obs=T_SPIRAL)
    summary = {}
    for n, pr in fits["profiles"].items():
        h_best, sig, edge = D._profile_stats(pr["hs"], pr["nll"])
        b = fits["best"][n]
        summary[n] = dict(h_joint=b["h_fit"], rho_joint=b["rho_fit"], J_full=b["J_full"],
                          h_prof=h_best, sig_h=sig, edge=edge,
                          rho_prof=float(np.interp(h_best, pr["hs"], pr["rhos"])),
                          J_prof_min=float(pr["nll"].min()))
    return dict(id="PGS", truth="gaia_spiral", h_true=D.H_TRUE, rho_true=D.RHO_TRUE, N=N,
                t_obs=T_SPIRAL, pops=POPS, kick=KICK, z_obs=z, w_obs=w,
                starts=D.STARTS, **fits, summary=summary)


def oracle_nll(z, w):
    """NLL(ln h, ln rho) with f0 = the TRUE kicked disc, held fixed (0 free f0
    parameters): the best any f0 model can do on these data."""
    zt, wt = torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float))
    lp = logf0_torch()

    def nll(th):
        zb, wb = D.backint(zt, wt, torch.exp(th[0]), torch.exp(th[1]), T_SPIRAL)
        return -lp(zb, wb).sum()
    return nll


def spiral_data(N, seed):
    return make_data(N=N, seed=seed)


# ---- the "right family" f0: kicked isothermal mixture ------------------------
#   f0(z, w) = sum_k a_k exp(-Phi_0(z)/s_k^2)/Z_k  N(w; mu, s_k),  k = thin, thick
#   theta = [ln h, ln rho | logit a, ln s1, ln s2, mu | ln h0, ln rho0]
#   (h, rho) = the potential the stars are back-integrated in; Phi_0 = the potential
#   the disc was isothermal in BEFORE the kick: separate parameters (h0, rho0), or
#   tied to (h, rho) (`tie`: the pre-kick equilibrium assumption, 4 f0 params).
#   Contains the truth (a=0.7, s=14/30, mu=-4, h0=h=250, rho0=rho=0.01).
_ZGt = torch.linspace(-3000.0, 3000.0, 6001, dtype=torch.float64)


def _phi_t_any(z, h, rho):
    out = D._G4 * rho * h ** 2 * (torch.cosh(z / h) - 1.0)
    for r, hh in D._BARYONS:
        out = out + D._G4 * r * hh ** 2 * torch.log(torch.cosh(z / hh))
    return out


def iso_logf0(th, tie=False):
    """Torch log f0(z, w) of the kicked isothermal mixture at parameters th."""
    a = torch.sigmoid(th[2])
    s = torch.exp(th[3:5])
    mu = th[5]
    h0, r0 = (torch.exp(th[0]), torch.exp(th[1])) if tie else (torch.exp(th[6]), torch.exp(th[7]))
    p0 = _phi_t_any(_ZGt, h0, r0)
    lZ = [torch.logsumexp(-p0 / sk ** 2, 0) + math.log(float(_ZGt[1] - _ZGt[0])) for sk in s]

    def lp(z, w):
        pz = _phi_t_any(z, h0, r0)
        terms = [torch.log(ak) - pz / sk ** 2 - lz - 0.5 * ((w - mu) / sk) ** 2
                 - torch.log(sk) - 0.5 * math.log(2 * math.pi)
                 for ak, sk, lz in zip((a, 1 - a), s, lZ)]
        return torch.logsumexp(torch.stack(terms), 0)
    return lp


ISO_TRUE = (math.log(D.H_TRUE), math.log(D.RHO_TRUE), math.log(0.7 / 0.3),
            math.log(14.0), math.log(30.0), -4.0, math.log(D.H_TRUE), math.log(D.RHO_TRUE))


def iso_fit(z, w, start=(200.0, 0.005), tie=False, t_obs=T_SPIRAL):
    """Joint MLE of (h, rho) and the isothermal-mixture f0 (6 params, or 4 if
    `tie`) from (h, rho) = start (D.minimize_theta), f0 started from the cloud
    back-integrated there.  Returns dict(h, rho, cov of (ln h, ln rho)
    marginalised over the f0 params, th, nll, dec = Newton decrement)."""
    zt, wt = torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float))
    k = 6 if tie else 8

    def nll(th):
        zb, wb = D.backint(zt, wt, torch.exp(th[0]), torch.exp(th[1]), t_obs)
        return -iso_logf0(th, tie)(zb, wb).sum()

    zb, wb = D.backint_np(z, w, *start, t_obs)
    x0 = [math.log(start[0]), math.log(start[1]), 0.0, math.log(0.6 * wb.std()),
          math.log(1.5 * wb.std()), float(wb.mean()), math.log(start[0]), math.log(start[1])][:k]
    hb, rb = tuple(map(math.log, D.H_BOUNDS)), tuple(map(math.log, D.RHO_BOUNDS))
    bounds = [hb, rb, (-6.0, 6.0), (math.log(3.0), math.log(80.0)), (math.log(3.0), math.log(80.0)),
              (-20.0, 20.0), hb, rb][:k]

    x, f, cov, dec = D.minimize_theta(nll, x0, bounds,
                                      scale=(0.05, 0.05, 0.5, 0.05, 0.05, 1.0, 0.05, 0.05)[:k])
    return dict(h=math.exp(x[0]), rho=math.exp(x[1]), cov=cov[:2, :2], th=x, nll=f, dec=dec,
                start=start, tie=tie)


def iso_fit_best(z, w, tie=False):
    """The isothermal-mixture fit started at the 4p Gaussian optimum.

    The (h, rho) likelihood of the one-armed spiral has ALIAS basins: a potential
    that winds the spiral half a turn further (rho ~ 2x, Omega ~ +5 %, over
    Omega t ~ 55 rad) with the kick REVERSED (mu ~ +4 instead of -4) looks almost
    like the truth (seed 201: +79 nats, seed 3: +71 nats).  A local fit started in
    one stays there (4 of 12 seeds from the starts (200, 0.005)/(320, 0.02)).  The
    Gaussian ignores the sign of the kick, so its fit lands in the true winding
    basin (12/12 seeds within 7 pc): it locates the basin, the isothermal mixture
    refines it."""
    h4, r4, _, _ = gauss4p_fitter(z, w)
    return iso_fit(z, w, (h4, r4), tie=tie)


def iso_fit_ref(z, w):
    """The isothermal-mixture MLE for the test reference (mock data only): the fit from
    the 4p Gaussian optimum, unless it stopped in the winding alias (kick mu > 0); then
    also the fit from the true (h, rho), and the lower NLL of the two."""
    R = iso_fit_best(z, w)
    if R["th"][5] > 0:
        R2 = iso_fit(z, w, (D.H_TRUE, D.RHO_TRUE))
        if R2["nll"] < R["nll"]:
            R2["note"] = f"4p start stopped in the alias ({R['h']:.1f}, {R['rho']:.4f}), {R['nll'] - R2['nll']:.1f} nats higher"
            return R2
    return R


def iso_fitter(z, w):
    """Separate pre-kick potential (for D.seed_ensemble)."""
    R = iso_fit_best(z, w)
    return R["h"], R["rho"], R["cov"], R["dec"]


def iso_tied_fitter(z, w):
    R = iso_fit_best(z, w, tie=True)
    return R["h"], R["rho"], R["cov"], R["dec"]


def oracle_fitter(z, w):
    return D.fit_theta(oracle_nll(z, w))


def gauss4p_fitter(z, w):
    return D.fit_theta(D.gauss4p_nll(z, w, T_SPIRAL))


def _budget_job(job):
    z, w, n, state = job
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    D.set_t_obs(T_SPIRAL)
    from experiments.hop_hdm import make_flow
    flow = make_flow(n)
    if state is not None:
        flow.load_state_dict(state)
    _, _, J = D._local(torch.tensor(z), torch.tensor(w), D.H_TRUE, D.RHO_TRUE, flow,
                       fix_h=True, fix_rho=True, max_iter=800)
    return n, state is not None, J


def nll_budget(raw, force=False, workers=8):
    """Why the flow fits are biased: the NLL at the TRUE (h, rho) of the oracle
    (true f0) and of every flow refitted there (flow params only; best of a fresh
    and a warm start from its own joint fit), against each flow's NLL at its own
    joint fit.  flow(truth) - oracle(truth) = how badly the flow can represent the
    true f0; flow(truth) - flow(fit) = by how much the flow prefers its wrong
    potential.  Cached to results/PGS_N<N>_budget.pkl (the 32p refit takes ~8 h)."""
    import os, pickle
    from multiprocessing import get_context
    from experiments import RESULTS_DIR
    path = os.path.join(RESULTS_DIR, f"PGS_N{raw['N']}_budget.pkl")
    if not force and os.path.exists(path):
        return pickle.load(open(path, "rb"))
    th = torch.tensor([math.log(D.H_TRUE), math.log(D.RHO_TRUE)])
    J_or = float(oracle_nll(raw["z_obs"], raw["w_obs"])(th))
    jobs = [(raw["z_obs"], raw["w_obs"], n, st) for n, b in raw["best"].items()
            for st in (None, b["flow_state"])]
    with get_context("spawn").Pool(min(workers, len(jobs))) as p:
        out = p.map(_budget_job, jobs)
    at_truth = {}
    for n, warm, J in out:
        at_truth[n] = min(at_truth.get(n, np.inf), J)
    budget = dict(oracle_truth=J_or, flow_truth=at_truth,
                  flow_fit={n: b["J_full"] for n, b in raw["best"].items()},
                  runs=[dict(n=n, warm=warm, J=J) for n, warm, J in out])
    pickle.dump(budget, open(path, "wb"))
    return budget


def f0_np(z, w, pops=POPS, kick=KICK):
    """The true kicked f0(z, w) (numpy): a mixture, NOT a product of marginals."""
    z, w = np.asarray(z, float), np.asarray(w, float)
    return sum(a * np.interp(z, _ZG, _rho_z(s)) * np.exp(-0.5 * ((w - kick) / s) ** 2)
               / (math.sqrt(2 * math.pi) * s) for a, s in pops)


def notebook_result(raw):
    """The cached PGS fit -> the dict hop_hdm / common.plot_* consume (as
    cosh_dm.notebook_result, with t_obs = T_SPIRAL and the kicked-disc truth)."""
    from experiments import hop_hdm as H
    final = {n: dict(h_fit=b["h_fit"], rho_fit=b["rho_fit"], J_full=b["J_full"],
                     flow_state=b["flow_state"], hs=raw["profiles"][n]["hs"],
                     nll=raw["profiles"][n]["nll"])
             for n, b in raw["best"].items()}
    pz = lambda g: sum(a * np.interp(np.asarray(g, float), _ZG, _rho_z(s)) for a, s in POPS)
    pw = lambda g: sum(a * np.exp(-0.5 * ((np.asarray(g, float) - KICK) / s) ** 2)
                       / (math.sqrt(2 * math.pi) * s) for a, s in POPS)
    res = H.assemble_hop_result(
        "PGS", raw["z_obs"], raw["w_obs"], true_pdf_z=pz, true_pdf_w=pw,
        runs=raw["runs"], final=final, starts=[s[0] for s in D.STARTS],
        analytic=False, dm="cosh", rho_true=D.RHO_TRUE, t_obs=raw["t_obs"], true2d=f0_np)
    res["truth"] = "gaia_spiral"
    for m in res["models"]:                   # the rho at each profile point
        pr = raw["profiles"][m["n"]]
        m["prof_rho"] = (pr["hs"], pr["rhos"])
    D.attach_rho_sigma(res, raw)              # only if a rho profile is cached
    return res


def _phi_t(z, h=D.H_TRUE, rho=D.RHO_TRUE):
    out = D._G4 * rho * h ** 2 * (torch.cosh(z / h) - 1.0)
    for r, hh in D._BARYONS:
        out = out + D._G4 * r * hh ** 2 * torch.log(torch.cosh(z / hh))
    return out


def relative_residual(z, w, nb=80, sm=2.5, k=3.0, n_min=25, E_bins=40):
    """(density - steady background) / background on a (z, w) grid: the
    background is the average over shells of E = w^2/2 + Phi(z) (the phase-mixed,
    df/dt = 0 part), so the residual is exactly the non-stationary part.  Counts
    smoothed by `sm` bins; pixels with < n_min stars under the kernel masked."""
    from scipy.ndimage import gaussian_filter
    ez = np.linspace(-k * z.std(), k * z.std(), nb + 1)
    ew = np.linspace(-k * w.std(), k * w.std(), nb + 1) + np.median(w)
    Hs = gaussian_filter(np.histogram2d(z, w, bins=[ez, ew])[0], sm, mode="constant")
    zc, wc = 0.5 * (ez[1:] + ez[:-1]), 0.5 * (ew[1:] + ew[:-1])
    Z, W = np.meshgrid(zc, wc, indexing="ij")
    E = 0.5 * W ** 2 + D.potential(Z)
    eb = np.quantile(E, np.linspace(0, 1, E_bins + 1))
    kk = np.clip(np.digitize(E, eb) - 1, 0, E_bins - 1)
    Em = np.array([E[kk == q].mean() for q in range(E_bins)])
    # shell means interpolated smoothly in E (a step function would draw rings)
    avg = np.exp(np.interp(E, Em, np.log(np.maximum(
        [Hs[kk == q].mean() for q in range(E_bins)], 1e-300))))
    rel = np.where(avg * 4 * np.pi * sm ** 2 >= n_min, Hs / np.maximum(avg, 1e-300) - 1, np.nan)
    return rel, (ez[0], ez[-1], ew[0], ew[-1])


def widmark_view(z, w, ax=None, vmax=0.4, title=None):
    """The relative spiral exactly as Widmark et al. 2021 Fig. 4 display it:
    (counts - bulk) / bulk in 20 pc x 1 km/s bins smoothed to 40 pc x 2 km/s,
    times the outer mask sigm(-10[(Z/700)^2 + (W/40)^2 - 1]).  The bulk is the
    steady background (shell average in E), which plays the role of their
    Gaussian-mixture bulk fit."""
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter
    ez = np.arange(-800, 801, 20.0); ew = np.arange(-60, 61, 1.0)
    Hs = gaussian_filter(np.histogram2d(z, w, bins=[ez, ew])[0], 1.0)
    zc, wc = 0.5 * (ez[1:] + ez[:-1]), 0.5 * (ew[1:] + ew[:-1])
    Z, W = np.meshgrid(zc, wc, indexing="ij")
    E = 0.5 * W ** 2 + D.potential(Z)
    eb = np.quantile(E, np.linspace(0, 1, 61)); k = np.clip(np.digitize(E, eb) - 1, 0, 59)
    Em = np.array([E[k == q].mean() for q in range(60)])
    B = np.exp(np.interp(E, Em, np.log([max(Hs[k == q].mean(), 1e-9) for q in range(60)])))
    M = 1.0 / (1.0 + np.exp(10.0 * ((Z / 700.0) ** 2 + (W / 40.0) ** 2 - 1.0)))
    r = M * (Hs - B) / B
    ax = ax or plt.gca()
    im = ax.imshow(r.T, origin="lower", extent=(ez[0], ez[-1], ew[0], ew[-1]), aspect="auto",
                   cmap="bwr", vmin=-vmax, vmax=vmax)
    ax.set_xlim(-750, 750); ax.set_ylim(-50, 40)
    ax.set_xlabel("Z (pc)"); ax.set_ylabel("W (km/s)")
    if title:
        ax.set_title(title)
    return im
