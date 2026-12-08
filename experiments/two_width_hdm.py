"""h_dm fit on the TWO-WIDTH data (f0 = N(0,259) in z x [0.6 N(0,8) + 0.4 N(0,24)]
in w), Delta t pinned at the truth (400 Myr) -- the two-width analogue of the
NF_hdm_fit__gaussian notebook, with the SAME self-consistent pipeline
(experiments/reconcile_hop.py): reported h = joint (h, f0) fit = profile minimum.

Models (one worker each):
  mix6     -- PARAMETRIC: Gaussian in z x 2-Gaussian mixture in w (shared mean),
              6 params.  The 'right family' analogue of the affine 4p that works
              on the single-Gaussian data.
  affine   -- 4p single Gaussian (control: wrong family, should be biased).
  nvp3     -- 16p tiny-coupling flow (the size that failed on the Gaussian data).
  zw114m   -- ZW(3,4) couplings + affine (118p) restricted to the z-MIRROR-
              symmetric family p = [q(z,w)+q(-z,w)]/2 (physical prior: disk N-S
              symmetric at t=0; see mirror_f0.py).
  zw114u   -- the same flow unrestricted (control for the mirror prior).
  nvp14    -- 60p tiny-coupling flow (14 couplings).
(Mirrored TINY couplings were dropped: their conditioners are linear in z, so
 the mirror symmetrisation cancels them and they stay at the affine NLL.)

Pipeline per model:
  1. coarse h scan, h fixed, f0 converged, warm-started outward both ways from
     250 AND inward from the ends (lower kept per point);
  2. joint L-BFGS polish of (h, f0) from the best scan point;
  3. reconcile: profile around h_joint (each point from neighbour + joint
     state), jump to any lower point, repeat until none.
Each model's result is written as soon as it is done:
results/TW2_<model>.pkl; summary + figure at the end (results/TW2_summary.*).

    /usr/bin/python3 -u -m experiments.two_width_hdm [model ...]
"""
import copy
import math
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn as nn

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)

from experiments import common as C
from experiments import penalized_f0 as PF
from experiments.common import (JointFlow, TinyNVP, H_SCALE, T_OBS, DT_STEP, H_TRUE,
                                sim, torch_back_integrate)

RES = os.path.join(PROJ, "results")
N_STARS = 20000
MODELS = ("zw114m", "zw114u", "mix6", "affine", "nvp3", "nvp14")
HEAVY = ("zw114m", "zw114u", "nvp14")          # slow flows: 3 threads, 2 scan sweeps
SCAN = np.arange(130.0, 450.0 + 1e-9, 20.0)
BOUNDS = (50.0, 800.0)


# ---- models ------------------------------------------------------------------
class MixW(nn.Module):
    """N(z; mz, sz) x [a N(w; mw, s1) + (1-a) N(w; mw, s2)], parameters stored
    relative to a reference cloud (O(1)).  6 params."""
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.tensor([0.0, 0.0, 0.0, math.log(0.5),
                                            math.log(1.5), 0.0], dtype=torch.float64))
        self.register_buffer("ref", torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float64))

    def phys(self):
        mz0, sz0, mw0, sw0 = self.ref
        p = self.p
        return (mz0 + sz0 * p[0], sz0 * torch.exp(p[1]), mw0 + sw0 * p[2],
                sw0 * torch.exp(p[3]), sw0 * torch.exp(p[4]), torch.sigmoid(p[5]))

    def rereference(self, zb, wb):
        with torch.no_grad():
            mz, sz, mw, s1, s2, a = [t.clone() for t in self.phys()]
            self.ref.copy_(torch.stack([zb.mean(), zb.std(), wb.mean(), wb.std()]))
            mz0, sz0, mw0, sw0 = self.ref
            self.p.copy_(torch.stack([(mz - mz0) / sz0, torch.log(sz / sz0),
                                      (mw - mw0) / sw0, torch.log(s1 / sw0),
                                      torch.log(s2 / sw0), torch.logit(a)]))

    def log_prob(self, z, w):
        mz, sz, mw, s1, s2, a = self.phys()
        lz = -0.5 * ((z - mz) / sz) ** 2 - torch.log(sz) - 0.5 * math.log(2 * math.pi)
        l1 = torch.log(a) - 0.5 * ((w - mw) / s1) ** 2 - torch.log(s1)
        l2 = torch.log1p(-a) - 0.5 * ((w - mw) / s2) ** 2 - torch.log(s2)
        return lz + torch.logaddexp(l1, l2) - 0.5 * math.log(2 * math.pi)


def _jf_rereference(flow, zb, wb):
    with torch.no_grad():
        mu, sig = flow.mu.clone(), flow.sig.clone()
        flow.mu_ref = torch.stack([zb.mean(), wb.mean()]).clone()
        flow.sig_ref = torch.stack([zb.std(), wb.std()]).clone()
        flow.m.copy_((mu - flow.mu_ref) / flow.sig_ref)
        flow.s.copy_(torch.log(sig / flow.sig_ref))


JointFlow.rereference = _jf_rereference


def make_model(name, seed=0):
    torch.manual_seed(seed)
    if name == "mix6":
        return MixW()
    if name in ("zw114m", "zw114u"):           # u = unrestricted (not mirrored)
        return C.make_joint_flow("zw114m" if name == "zw114m" else "zw114", seed)
    mirror = name.endswith("m")
    K = {"affine": 0}.get(name, None)
    if K is None:
        K = int(name[3:].rstrip("m"))
    return JointFlow([l.double() for l in TinyNVP(K).layers], mirror=mirror).double()


def _state(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def _cloud(zt, wt, h):
    with torch.no_grad():
        return torch_back_integrate(zt, wt, T_OBS, torch.tensor(float(h)), sim,
                                    dt_step_myr=DT_STEP)


# ---- fits ----------------------------------------------------------------------
def fit_fixed(model, zb, wb, tol=1e-3, rounds=10, it=400):
    """Converge f0 on a FIXED cloud (fixed h).  Returns total NLL."""
    model.rereference(zb, wb)
    params = list(model.parameters())

    def nll():
        with torch.no_grad():
            return float(-model.log_prob(zb, wb).sum())
    best = nll()
    for _ in range(rounds):
        keep = copy.deepcopy(model.state_dict())
        lb = torch.optim.LBFGS(params, max_iter=it, history_size=50,
                               tolerance_grad=1e-11, tolerance_change=1e-14,
                               line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad()
            J = -model.log_prob(zb, wb).sum()
            J.backward()
            return J
        try:
            lb.step(closure)
            J = nll()
        except Exception:
            J = float("nan")
        if not np.isfinite(J) or J > best:
            model.load_state_dict(keep)
            break
        gain, best = best - J, J
        if gain < tol:
            break
    return best


def joint_polish(name, zt, wt, h0, state, tol=1e-3, rounds=12, it=300):
    hlo, hhi = BOUNDS
    model = make_model(name); model.load_state_dict(state)
    model.rereference(*_cloud(zt, wt, h0))
    u = nn.Parameter(torch.tensor(float(h0) / H_SCALE, dtype=torch.float64))
    params = [u] + list(model.parameters())

    def total():
        hh = torch.clamp(u * H_SCALE, hlo, hhi)
        zb, wb = torch_back_integrate(zt, wt, T_OBS, hh, sim, dt_step_myr=DT_STEP)
        return -model.log_prob(zb, wb).sum()
    best = float(total().detach())
    for _ in range(rounds):
        keep = (_state(model), u.detach().clone())
        lb = torch.optim.LBFGS(params, max_iter=it, history_size=50,
                               tolerance_grad=1e-10, tolerance_change=1e-13,
                               line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad()
            J = total()
            J.backward()
            return J
        try:
            lb.step(closure)
            J = float(total().detach())
        except Exception:
            J = float("nan")
        if not np.isfinite(J) or J > best:
            model.load_state_dict(keep[0])
            with torch.no_grad():
                u.copy_(keep[1])
            break
        gain, best = best - J, J
        if gain < tol:
            break
    return float(np.clip(u.item() * H_SCALE, hlo, hhi)), best, _state(model)


def coarse_scan(name, zt, wt, clouds, n_orders=4):
    """Fixed-h scan over SCAN: outward from 250 both ways, then inward from both
    ends; per point the lower NLL is kept."""
    n = len(SCAN); k0 = int(np.argmin(np.abs(SCAN - 250.0)))
    nll = np.full(n, np.inf); states = [None] * n
    orders = [range(k0, n), range(k0, -1, -1), range(n - 1, -1, -1), range(0, n)]
    for o in orders[:n_orders]:
        m = make_model(name)
        for i in o:
            J = fit_fixed(m, *clouds[i])
            if J < nll[i]:
                nll[i], states[i] = J, _state(m)
            else:                       # continue the sweep from the better state
                m.load_state_dict(states[i])
    return nll, states


def profile(name, zt, wt, h_hat, state, step=3.0, stop=4.5, max_half=150.0):
    pts = {}
    for sgn in (+1, -1):
        run = state
        k = 0 if sgn > 0 else 1
        while True:
            h = h_hat + sgn * k * step
            if h < BOUNDS[0] or h > BOUNDS[1] or abs(h - h_hat) > max_half:
                break
            cl = _cloud(zt, wt, h)
            cands = []
            for st in ([run, state] if run is not state else [state]):
                m = make_model(name); m.load_state_dict(st)
                cands.append((fit_fixed(m, *cl), _state(m)))
            J, st = min(cands, key=lambda c: c[0])
            pts[round(h, 6)] = (J, st)
            run = st
            if J - min(v[0] for v in pts.values()) > stop and k > 2:
                break
            k += 1
    hs = np.array(sorted(pts))
    return hs, np.array([pts[h][0] for h in hs]), [pts[h][1] for h in hs]


def run_model(name, tol=None, max_iter=6):
    """tol = how much lower a profile point must be than the joint fit to count
    as a better fit.  0.05 nat for the small models; 1 nat for the 118p/60p
    flows, whose couplings creep ~0.1 nat per 1000 L-BFGS its at FIXED h
    (mirror_f0.py) -- below that the profile 'improves' at the same h forever.
    The result is written after EVERY pass (results/TW2_<name>.pkl)."""
    tol = (1.0 if name in HEAVY else 0.05) if tol is None else tol
    torch.set_num_threads(3 if name in HEAVY else 1)
    t0 = time.time()
    log = open(os.path.join(RES, f"TW2_{name}.log"), "w")

    def say(s):
        log.write(s + "\n"); log.flush()
    z, w = PF.load_data(N_STARS)
    zt, wt = torch.tensor(z), torch.tensor(w)
    clouds = [_cloud(zt, wt, h) for h in SCAN]
    npar = sum(p.numel() for p in make_model(name).parameters())
    scan_nll, scan_states = coarse_scan(name, zt, wt, clouds,
                                         n_orders=2 if name in HEAVY else 4)
    k = int(np.argmin(scan_nll))
    say(f"{name} ({npar}p) scan: best h={SCAN[k]:.0f}  " +
        " ".join(f"{h:.0f}:{v - scan_nll.min():.1f}" for h, v in zip(SCAN, scan_nll))
        + f"  [{time.time()-t0:.0f}s]")
    # f0 quality reference: NLL of the TRUE f0 at the true h
    zb, wb = C.backint(z, w, H_TRUE, t_obs=T_OBS, dt_step=DT_STEP)
    nll_true = float(-PF.true_logf0(zb, wb).sum())
    from experiments.hop_hdm import _profile_stats
    h, state = float(SCAN[k]), scan_states[k]
    hist = []
    for it in range(max_iter):
        hj, Jj, sj = joint_polish(name, zt, wt, h, state)
        hs, nll, sts = profile(name, zt, wt, hj, sj,
                               step=5.0 if name in HEAVY else 3.0)
        kk = int(nll.argmin())
        hist.append(dict(seed_h=h, h_joint=hj, J_joint=Jj, h_prof=float(hs[kk]),
                         J_prof=float(nll[kk])))
        say(f"  iter {it}: joint h={hj:.1f} NLL={Jj:.2f} | profile min h={hs[kk]:.1f} "
            f"NLL={nll[kk]:.2f}  [{time.time()-t0:.0f}s]")
        converged = not (nll[kk] < Jj - tol)
        h_best, sig, edge = _profile_stats(hs, nll)
        out = dict(name=name, npar=npar, N=N_STARS, h_fit=hj, J=Jj, sig=sig, edge=edge,
                   h_prof=h_best, converged=converged, tol=tol, hs=hs, nll=nll,
                   state=sj, scan=SCAN, scan_nll=scan_nll, history=hist,
                   nll_true=nll_true, wall=time.time() - t0)
        with open(os.path.join(RES, f"TW2_{name}.pkl"), "wb") as f:
            pickle.dump(out, f)
        if converged:
            break
        h, state = float(hs[kk]), sts[kk]
    say(f"DONE {name}: h = {hj:.1f} +/- {sig:.1f} (profile min {h_best:.1f})  "
        f"NLL - NLL_true(h=250) = {Jj - nll_true:+.1f}  converged={converged}  "
        f"[{(time.time()-t0)/60:.1f} min]")
    log.close()
    return {k: v for k, v in out.items() if k != "state"}


def true_logf0_torch(z, w):
    """log TRUE f0 of this data, torch (for the df/dt maps)."""
    lz = -0.5 * (z / C.Z0_SIGMA) ** 2 - math.log(math.sqrt(2 * math.pi) * C.Z0_SIGMA)
    lw = torch.logsumexp(torch.stack(
        [math.log(a) - 0.5 * ((w - mu) / s) ** 2 - math.log(math.sqrt(2 * math.pi) * s)
         for a, (mu, s) in zip(PF.WEIGHTS, PF.COMPS)]), 0)
    return lz + lw


def scan_sigma(hs, nll):
    """1-sigma from the parabola through the scan minimum and its two
    neighbours (Delta NLL = 0.5).  None if the minimum is at the scan edge."""
    k = int(np.argmin(nll))
    if not 0 < k < len(hs) - 1:
        return None
    a, _, _ = np.polyfit(hs[k - 1:k + 2], nll[k - 1:k + 2], 2)
    return float(np.sqrt(0.5 / a)) if a > 0 else None


# notebook order, kind, label
NB_MODELS = (("affine", "parametric", "1 Gaussian (4p)"),
             ("mix6", "parametric", "2-Gaussian mixture in w (6p)"),
             ("nvp3", "flow", "tiny couplings (16p)"),
             ("nvp14", "flow", "tiny couplings (60p)"),
             ("zw114u", "flow", "ZW(3,4) (118p)"),
             ("zw114m", "flow", "ZW(3,4) + N-S mirror (118p)"))


def load_result(ng=100, pad=0.2, ns_grid=500, n_show=4000, grid_q=1.0, seed=0):
    """The notebook `res` (same keys as hop_hdm.assemble_hop_result) built from
    every finished results/TW2_<model>.pkl -- one reconciled fit per model.
    Models without a saved fit yet are skipped (listed in res['missing'])."""
    def true2d(Z, W):
        return np.exp(PF.true_logf0(np.asarray(Z), np.asarray(W)))

    z, w = PF.load_data(N_STARS)
    rng = np.random.default_rng(seed)
    idx = rng.choice(z.size, size=n_show, replace=False)
    zs, ws = z[idx], w[idx]
    zb0, wb0 = C.backint(z, w, H_TRUE)
    zg0, wg0 = C._axis_grid(zb0, pad, ng, grid_q), C._axis_grid(wb0, pad, ng, grid_q)
    zgt, wgt = C._axis_grid(z, pad, ng, grid_q), C._axis_grid(w, pad, ng, grid_q)
    ZG0, WG0 = np.meshgrid(zg0, wg0); ZGt, WGt = np.meshgrid(zgt, wgt)
    dz0, dw0 = zg0[1] - zg0[0], wg0[1] - wg0[0]
    dzt, dwt = zgt[1] - zgt[0], wgt[1] - wgt[0]
    true0 = true2d(ZG0, WG0)
    zbt, wbt = C.backint(ZGt.ravel(), WGt.ravel(), H_TRUE, ns=ns_grid)
    truet = true2d(zbt, wbt).reshape(ZGt.shape)

    from experiments.hop_hdm import _profile_stats
    models, kinds, missing = [], {}, []
    for name, kind, label in NB_MODELS:
        p = os.path.join(RES, f"TW2_{name}.pkl")
        if not os.path.exists(p):
            missing.append(name); continue
        r = pickle.load(open(p, "rb"))
        model = make_model(name); model.load_state_dict(r["state"]); model.eval()
        dens = C._flow_density_fn(model)
        h = r["h_fit"]
        fit0 = dens(ZG0.ravel(), WG0.ravel()).reshape(ZG0.shape)
        z0e, w0e = C.backint(ZGt.ravel(), WGt.ravel(), h, ns=ns_grid)
        fitt = dens(z0e, w0e).reshape(ZGt.shape)
        zb, wb = C.backint(zs, ws, h)
        h_best, sig, edge = _profile_stats(r["hs"], r["nll"])
        sig_method = "profile"
        if name in HEAVY:
            # the 60p/118p profile is NOT equal-effort: the joint point got hours
            # of L-BFGS, its neighbours one fit_conv each, so its well is
            # artificially narrow (zw114m: 8 / 0 / 31 / 22 nats at 245-260).
            # The coarse scan gives every h the same effort -> sigma from the
            # parabola through the scan minimum and its two neighbours.
            s_sig = scan_sigma(r["scan"], r["scan_nll"])
            if s_sig is not None:
                sig, edge, sig_method = s_sig, False, "scan curvature"
        dnll = r["nll"] - r["nll"].min()
        models.append(dict(kind=kind, label=label, n=r["npar"], h=h, dnll=dnll, corr=None,
                           fit0=fit0, fitt=fitt, z0=zb, w0=wb, featured=True,
                           model_name=name, flow_state=r["state"], J_full=r["J"],
                           fit_z0=fit0.sum(0) * dw0, fit_w0=fit0.sum(1) * dz0,
                           fit_zt=fitt.sum(0) * dwt, fit_wt=fitt.sum(1) * dzt))
        kinds.setdefault(kind, []).append(dict(
            label=label, n=r["npar"], hg=r["hs"], dnll=dnll, corr=[], h_best=h_best,
            sig=sig, edge=edge, sig_method=sig_method,
            h_joint=h, J_full=r["J"], converged=r["converged"],
            nll_minus_true=r["J"] - r["nll_true"], scan=r["scan"],
            scan_nll=r["scan_nll"] - r["nll_true"]))
    return dict(id="TW2", truth="two_width", hgrid=SCAN, kinds=kinds, analytic=None,
                h_true=H_TRUE, corr_inits=[], z0_samples=zb0, w0_samples=wb0,
                zg=zg0, wg=wg0, true_z=true0.sum(0) * dw0, true_w=true0.sum(1) * dz0,
                comp_w=None, runs=[], models=models, missing=missing,
                zg0=zg0, wg0=wg0, zgt=zgt, wgt=wgt, true0=true0, truet=truet,
                true_z0=true0.sum(0) * dw0, true_w0=true0.sum(1) * dz0,
                true_zt=truet.sum(0) * dwt, true_wt=truet.sum(1) * dzt,
                z0_data=zb0, w0_data=wb0, z_data=z, w_data=w, z_obs=zs, w_obs=ws)


def plot_scan(res):
    """Absolute NLL over the coarse h scan per model, relative to the TRUE f0 at
    the true h: where each model's h minimum is, and how well its f0 fits
    (below 0 = fits the stars better than the true f0, i.e. absorbs noise)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
    for kind, curves in res["kinds"].items():
        for c in curves:
            for a in ax:
                a.plot(c["scan"], c["scan_nll"], "-o", ms=3,
                       label=f"{c['label']}: $h$={c['h_joint']:.0f}")
    for a, (lo, hi), ttl in ((ax[0], (-120, 1800), "full range"),
                             (ax[1], (-120, 250), "zoom near the true-$f_0$ level")):
        a.axvline(res["h_true"], color="k", lw=0.8)
        a.axhline(0, color="0.5", ls=":", lw=1)
        a.set_ylim(lo, hi); a.set_xlabel(r"$h_{\rm dm}$ [pc]")
        a.set_ylabel(r"NLL $-$ NLL(true $f_0$, true $h$) [nats]"); a.set_title(ttl)
    ax[0].legend(fontsize=8)
    fig.suptitle("Coarse $h$ scan, $f_0$ re-fitted at every $h$ ($\\Delta t$ pinned at 400 Myr)")
    fig.tight_layout()
    return fig


def summary():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for nm in MODELS:
        p = os.path.join(RES, f"TW2_{nm}.pkl")
        if os.path.exists(p):
            rows.append(pickle.load(open(p, "rb")))
    lines = [f"Two-width (8+24 km/s) data, N={N_STARS}, Delta t pinned 400 Myr, truth h=250",
             f"{'model':<8}{'#p':>5}{'h_fit':>8}{'1sig':>7}{'prof min':>10}"
             f"{'NLL-NLL_true':>14}  reconciled"]
    for r in rows:
        lines.append(f"{r['name']:<8}{r['npar']:>5}{r['h_fit']:>8.1f}{r['sig']:>7.1f}"
                     f"{r['h_prof']:>10.1f}{r['J'] - r['nll_true']:>14.1f}  {r['converged']}"
                     + ("  (sigma grid-limited)" if r["edge"] else ""))
    txt = "\n".join(lines)
    open(os.path.join(RES, "TW2_summary.txt"), "w").write(txt + "\n")
    print(txt)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    for r in rows:
        ax[0].plot(r["hs"], r["nll"] - r["nll"].min(), "-o", ms=3,
                   label=f"{r['name']} {r['npar']}p: {r['h_fit']:.0f}±{r['sig']:.0f}")
        ax[1].plot(r["scan"], r["scan_nll"] - r["nll_true"], "-o", ms=3, label=r["name"])
    for a in ax:
        a.axvline(H_TRUE, color="k", lw=0.8); a.set_xlabel(r"$h_{\rm dm}$ [pc]"); a.legend(fontsize=8)
    ax[0].axhline(0.5, ls=":", color="grey"); ax[0].set_ylim(0, 6)
    ax[0].set_ylabel(r"profile $\Delta$NLL"); ax[0].set_title("profile around reconciled fit")
    ax[1].set_ylabel(r"NLL $-$ NLL(true $f_0$, true $h$)")
    ax[1].set_title("coarse scan, absolute (f0 quality: closer to 0 = better)")
    ax[1].set_ylim(-60, 400)
    fig.suptitle("Two-width data: h_dm fit, Δt pinned (consistent joint = profile)")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "TW2_summary.png"), dpi=120)


def main(models=MODELS):
    from multiprocessing import get_context
    t0 = time.time()
    with get_context("spawn").Pool(len(models)) as p:
        for r in p.imap_unordered(run_model, models):
            print(f"[{(time.time()-t0)/60:5.1f} min] {r['name']}: h={r['h_fit']:.1f}"
                  f" +/- {r['sig']:.1f}  NLL-true={r['J']-r['nll_true']:+.1f}", flush=True)
    summary()


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or MODELS)      # e.g. ... two_width_hdm zw114m zw114u
