"""Known-Delta t h_dm fit for the regular-Gaussian f0, redone with a proper
minimiser (replaces the Gaussian half of joint_profile_fit.py for the paper).

Why the old ladder was wrong: its 8p/16p/272p fits were minibatch Adam + a short
LBFGS polish, warm-started outward along the grid.  The 8p model CONTAINS the
affine one, yet its best NLL came out 1 nat ABOVE the affine optimum -> the
fits were unconverged, and the 8p profile minimum (231 pc) was optimiser noise.

Here every model is a `JointFlow` = learnable diagonal affine map + zero-init
coupling layers, so the models are NESTED and zero couplings are exactly the
affine optimum:
    affine  4p | +1 TinyCoupling 8p | +3 TinyCouplings 16p | +ZW(3,4) 118p
  1. joint fit of (h, theta) with Delta t PINNED: full-batch joint L-BFGS
     (`C._joint_local`, the minimiser validated in the Delta t study), from
     3 initial h;
  2. profile around the joint optimum: at each h the cloud is fixed and theta is
     refit by full-batch L-BFGS from TWO starts -- warm (neighbouring grid
     point) and fresh (= the affine optimum) -- keeping the lower NLL.  So
     NLL_p(h) <= NLL_affine(h) holds by construction.

Run:  /usr/bin/python3 -m experiments.fixed_dt_ladder   -> results/FDT_pg.pkl
"""
import os, sys, time, copy, math, pickle
import numpy as np
import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
from experiments import common as C
from experiments.common import JointFlow, TinyNVP

DT = C.DT_TRUE
DS = C.DT_STEP
INITS = (180.0, 250.0, 330.0)
OFFS = np.array([-60., -45., -32., -22., -15., -10., -6., -3., 0.,
                 3., 6., 10., 15., 22., 32., 45., 60.])


def make(kind, seed=0):
    torch.manual_seed(seed)
    if kind == "4p":
        layers = []
    elif kind == "8p":
        layers = list(TinyNVP(1).layers)
    elif kind == "16p":
        layers = list(TinyNVP(3).layers)
    elif kind == "118p":
        from fitter import ZWNormalizingFlow
        layers = list(ZWNormalizingFlow(3, 4).layers)
    else:
        raise ValueError(kind)
    return JointFlow([l.double() for l in layers]).double()


def cloud(z, w, h):
    zb, wb = C.backint(z, w, float(h), t_obs=DT, dt_step=DS)
    return torch.tensor(zb), torch.tensor(wb)


def refit_fixed(flow, zb, wb, max_outer=60, tol=1e-6):
    """Converge theta on a fixed cloud: full-batch L-BFGS, restarted until the
    total NLL stops improving by > tol nats.  Returns total NLL."""
    flow.set_ref(zb, wb)
    params = list(flow.parameters())

    def total():
        return -flow.log_prob(zb, wb).sum()
    prev = float(total().detach())
    for _ in range(max_outer):
        lb = torch.optim.LBFGS(params, max_iter=200, history_size=50,
                               tolerance_grad=1e-10, tolerance_change=1e-12,
                               line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad(); J = total(); J.backward(); return J
        try:
            lb.step(closure)
        except Exception:
            break
        J = float(total().detach())
        if prev - J < tol:
            prev = min(prev, J); break
        prev = J
    return prev


def joint_worker(job):
    kind, h0 = job
    torch.set_num_threads(2)
    z, w = DATA
    zt, wt = torch.tensor(z), torch.tensor(w)
    flow = make(kind)
    t0 = time.time()
    h, _, J = C._joint_local(zt, wt, h0, DT, flow, ((50.0, 800.0), (DT, DT)),
                             dt_step=DS, max_iter=400, tol=1e-4)
    # polish theta at the joint h (the joint loop stops on a tolerance)
    J2 = refit_fixed(flow, *cloud(z, w, h))
    print(f"  [{kind}] joint h_init={h0:5.0f} -> h={h:7.2f}  NLL={min(J, J2):.3f}"
          f"  ({time.time()-t0:.0f}s)", flush=True)
    return dict(kind=kind, h_init=h0, h=h, nll=min(J, J2),
                state=copy.deepcopy(flow.state_dict()))


def profile_worker(job):
    """One leg of a profile: mode 'up'/'down' = warm continuation outward from
    the joint optimum, 'fresh' = every point started at the affine optimum."""
    kind, h_hat, state, mode = job
    torch.set_num_threads(2)
    z, w = DATA
    hgrid = h_hat + OFFS
    k0 = int(np.argmin(np.abs(OFFS)))
    nll = np.full(len(hgrid), np.inf)
    states = [None] * len(hgrid)
    if mode == "fresh":
        idx = range(len(hgrid))
    else:
        idx = range(k0, len(hgrid)) if mode == "up" else range(k0, -1, -1)
        f = make(kind); f.load_state_dict(state)
    for i in idx:
        if mode == "fresh":
            f = make(kind)
        nll[i] = refit_fixed(f, *cloud(z, w, hgrid[i]))
        states[i] = copy.deepcopy(f.state_dict())
    print(f"  [{kind}] profile leg '{mode}' done", flush=True)
    return dict(kind=kind, hgrid=hgrid, nll=nll, states=states, mode=mode)


def parab(hs, d):
    """Minimum and sigma (Delta NLL = 0.5) from a quadratic fit to the points
    within 4 nats of the discrete minimum."""
    m = d <= d.min() + 4.0
    if m.sum() < 3:
        m = np.argsort(d)[:3]
    a, b, c = np.polyfit(hs[m], d[m], 2)
    return -b / (2 * a), math.sqrt(0.5 / a)


def _init(data):
    global DATA
    DATA = data


if __name__ == "__main__":
    from multiprocessing import Pool
    t00 = time.time()
    z, w = C.make_gaussian_data(N=20000, seed_sample=3)
    kinds = ("4p", "8p", "16p", "118p")
    with Pool(6, initializer=_init, initargs=((z, w),)) as pool:
        joints = pool.map(joint_worker, [(k, h0) for k in kinds[::-1] for h0 in INITS],
                          chunksize=1)
        best = {k: min((j for j in joints if j["kind"] == k), key=lambda j: j["nll"])
                for k in kinds}
        jobs = [(k, best[k]["h"], best[k]["state"], m)
                for k in kinds[::-1] for m in ("up", "down", "fresh")]
        legs = pool.map(profile_worker, jobs, chunksize=1)
    profs = []
    for k in kinds:                       # merge legs: keep the lowest NLL per h
        mine = [l for l in legs if l["kind"] == k]
        nll = np.min([l["nll"] for l in mine], axis=0)
        win = np.argmin([l["nll"] for l in mine], axis=0)
        states = [mine[win[i]]["states"][i] for i in range(len(nll))]
        profs.append(dict(kind=k, hgrid=mine[0]["hgrid"], nll=nll, states=states,
                          legs={l["mode"]: l["nll"] for l in mine}))
    models = []
    for k, p in zip(kinds, profs):
        d = p["nll"] - p["nll"].min()
        h_min, sig = parab(p["hgrid"], d)
        kb = int(np.argmin(p["nll"]))
        models.append(dict(label=k, npar=sum(q.numel() for q in make(k).parameters()),
                           joints=[dict(h_init=j["h_init"], h=j["h"], nll=j["nll"])
                                   for j in joints if j["kind"] == k],
                           hgrid=p["hgrid"], nll=p["nll"], dnll=d, h_min=h_min,
                           legs=p["legs"],
                           sigma=sig, best_state=p["states"][kb],
                           h_best_grid=float(p["hgrid"][kb])))
        print(f"{k:>5}: h = {h_min:.1f} +/- {sig:.1f}  min NLL = {p['nll'].min():.3f}")
    hg = np.linspace(170.0, 330.0, 41)
    # closed-form affine profile on the same integrator (exact reference)
    nll_aff = []
    for h in hg:
        zb, wb = cloud(z, w, h)
        nll_aff.append(z.size * (math.log(2 * math.pi) + math.log(float(zb.std(unbiased=False)))
                                 + math.log(float(wb.std(unbiased=False))) + 1.0))
    nll_aff = np.array(nll_aff)
    res = dict(z=z, w=w, h_true=C.H_TRUE, dt=DT, models=models,
               affine_curve=dict(hgrid=hg, dnll=nll_aff - nll_aff.min()))
    with open(os.path.join(PROJ, "results", "FDT_pg.pkl"), "wb") as f:
        pickle.dump(res, f)
    print(f"WROTE results/FDT_pg.pkl  [{(time.time()-t00)/60:.1f} min]")
