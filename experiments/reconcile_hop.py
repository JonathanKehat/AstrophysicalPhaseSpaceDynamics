"""Make the basin-hop (PGH) fit SELF-CONSISTENT: joint fit == profile minimum.

Why: the old pipeline reported two numbers per model that came from different
local optima of the multimodal flow fit -- the joint (h, flow) fit of the best
start, and the minimum of a profile walked out from it.  For 16p the joint fit
said h = 168.7 while its own profile found 3.6 nats LOWER at h = 203, i.e. the
"best fit" was not the best fit.

One estimator: h_hat = argmin over (h, flow) of the NLL, the lowest point found
by ANY search.  Per model:

  seed     the lowest-NLL state found anywhere (every basin-hop start, plus the
           converged envelope of experiments/profile_envelope.py if it exists);
  loop     (a) JOINT polish of (h, all flow params) on the full sample, L-BFGS,
               the flow re-referenced WITHOUT changing its density;
           (b) profile NLL_p(h) around that h: at each grid point the flow is
               converged (fit_conv) from its neighbour AND from the joint state,
               the lower kept; walked outward until Delta-NLL > 4.5;
           (c) if any profile point is lower than the joint NLL by > tol, jump
               to it (h and flow) and go back to (a); else STOP.
At the stop the joint fit is a local minimum that no profile point beats, so
the reported h_fit, the profile minimum and every downstream view (fitted f0,
df/dt, 2-D densities) are the SAME fit.

    /usr/bin/python3 -m experiments.reconcile_hop        # updates PGH_N20000.pkl
"""
import copy
import os
import pickle
import shutil
import sys
import time

import numpy as np
import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)

from experiments import hop_hdm as H
from experiments.common import H_SCALE, T_OBS, DT_STEP, sim, torch_back_integrate
from experiments.profile_envelope import fit_conv

SRC = os.path.join(PROJ, "results", "PGH_N20000.pkl")
ENV = os.path.join(PROJ, "results", "PGH_N20000_envelope.pkl")


def _state(flow):
    return {k: v.detach().clone() for k, v in flow.state_dict().items()}


def _cloud(zt, wt, h):
    with torch.no_grad():
        return torch_back_integrate(zt, wt, T_OBS, torch.tensor(float(h)), sim,
                                    dt_step_myr=DT_STEP)


def _rereference(flow, zb, wb):
    """Centre the affine reference on a cloud WITHOUT changing the density."""
    with torch.no_grad():
        mu, sig = flow.mu.clone(), flow.sig.clone()
        flow.mu_ref = torch.stack([zb.mean(), wb.mean()]).clone()
        flow.sig_ref = torch.stack([zb.std(), wb.std()]).clone()
        flow.m.copy_((mu - flow.mu_ref) / flow.sig_ref)
        flow.s.copy_(torch.log(sig / flow.sig_ref))


def joint_polish(zt, wt, h0, n, state, tol=1e-3, rounds=12, it=300,
                 bounds=H.H_BOUNDS, mirror=False):
    """L-BFGS on (h, all flow params) together, from (h0, state), until the
    total NLL moves < tol nats.  A round that fails or goes up is rolled back.
    Returns (h, NLL, state)."""
    hlo, hhi = bounds
    flow = H.make_flow(n, mirror=mirror); flow.load_state_dict(state)
    _rereference(flow, *_cloud(zt, wt, h0))
    u = torch.nn.Parameter(torch.tensor(float(h0) / H_SCALE, dtype=torch.float64))
    params = [u] + list(flow.parameters())

    def total():
        hh = torch.clamp(u * H_SCALE, hlo, hhi)
        zb, wb = torch_back_integrate(zt, wt, T_OBS, hh, sim, dt_step_myr=DT_STEP)
        return -flow.log_prob(zb, wb).sum()

    best = float(total().detach())
    for _ in range(rounds):
        keep = (_state(flow), u.detach().clone())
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
            flow.load_state_dict(keep[0])
            with torch.no_grad():
                u.copy_(keep[1])
            break
        gain, best = best - J, J
        if gain < tol:
            break
    h = float(np.clip(u.item() * H_SCALE, hlo, hhi))
    return h, best, _state(flow)


def profile_two_seed(zt, wt, h_hat, n, state, step=3.0, stop=4.5, max_half=150.0,
                     mirror=False):
    """NLL_p(h) on a grid around h_hat, walked outward both ways.  Each point is
    converged from the running neighbour AND from the joint state; the lower is
    kept and becomes the next neighbour.  Returns (hs, nll, states)."""
    pts = {}
    for sgn in (+1, -1):
        run = state
        k = 0 if sgn > 0 else 1
        while True:
            h = h_hat + sgn * k * step
            if h < H.H_BOUNDS[0] or h > H.H_BOUNDS[1] or abs(h - h_hat) > max_half:
                break
            cl = _cloud(zt, wt, h)
            cands = []
            for st in ([run, state] if run is not state else [state]):
                f = H.make_flow(n, mirror=mirror); f.load_state_dict(st)
                cands.append((fit_conv(f, *cl), _state(f)))
            J, st = min(cands, key=lambda c: c[0])
            pts[round(h, 6)] = (J, st)
            run = st
            if J - min(v[0] for v in pts.values()) > stop and k > 2:
                break
            k += 1
    hs = np.array(sorted(pts))
    return hs, np.array([pts[h][0] for h in hs]), [pts[h][1] for h in hs]


def reconcile_model(z, w, n, seeds, tol=0.05, max_iter=8, verbose=True,
                    mirror=False):
    """seeds = [(h, NLL, state, tag), ...].  Iterate joint polish <-> profile
    until no profile point beats the joint fit.  Returns a dict."""
    torch.set_num_threads(2)
    zt, wt = torch.tensor(z), torch.tensor(w)
    h, J0, state, tag = min(seeds, key=lambda s: s[1])
    hist = []
    t0 = time.time()
    for it in range(max_iter):
        hj, Jj, sj = joint_polish(zt, wt, h, n, state, mirror=mirror)
        hs, nll, sts = profile_two_seed(zt, wt, hj, n, sj, mirror=mirror)
        k = int(nll.argmin())
        hist.append(dict(seed_h=h, h_joint=hj, J_joint=Jj, h_prof=float(hs[k]),
                         J_prof=float(nll[k]), hs=hs, nll=nll))
        if verbose:
            print(f"  {n:>2}p iter {it}: seed h={h:6.1f} -> joint h={hj:6.1f} "
                  f"NLL={Jj:.2f} | profile min h={hs[k]:6.1f} NLL={nll[k]:.2f} "
                  f"(joint - profile = {Jj - nll[k]:+.2f})  [{time.time()-t0:.0f}s]",
                  flush=True)
        if nll[k] < Jj - tol:
            h, state = float(hs[k]), sts[k]
            continue
        return dict(n=n, h_fit=hj, J_full=Jj, flow_state=sj, hs=hs, nll=nll,
                    seed_tag=tag, history=hist, converged=True, wall=time.time() - t0)
    return dict(n=n, h_fit=hj, J_full=Jj, flow_state=sj, hs=hs, nll=nll,
                seed_tag=tag, history=hist, converged=False, wall=time.time() - t0)


def _seeds(runs, env, n):
    s = [(r["h_fit"], r["J_full"], r["flow_state"], f"start {r['h_init']:.0f}")
         for r in runs if r["n"] == n]
    if env is not None and n in env.get("models", {}):
        m = env["models"][n]
        i = int(np.argmin(m["nll"]))
        s.append((float(env["hgrid"][i]), float(m["nll"][i]), m["best_state"], "envelope"))
    return s


def _job(args):
    z, w, n, seeds, mirror = args
    return reconcile_model(z, w, n, seeds, mirror=mirror)


def reconcile(z, w, runs, env=None, ladder=None, workers=None, mirror=False):
    """Reconcile every model in parallel (one process per model)."""
    from multiprocessing import get_context
    ladder = ladder or sorted({r["n"] for r in runs})
    jobs = [(z, w, n, _seeds(runs, env, n), mirror) for n in ladder]
    with get_context("spawn").Pool(workers or len(jobs)) as p:
        out = p.map(_job, jobs, chunksize=1)
    return {o["n"]: o for o in out}


def main():
    t0 = time.time()
    src = pickle.load(open(SRC, "rb"))
    env = pickle.load(open(ENV, "rb")) if os.path.exists(ENV) else None
    z, w, runs = src["z_data"], src["w_data"], src["runs"]
    rec = reconcile(z, w, runs, env)
    backup = SRC.replace(".pkl", "_prereconcile.pkl")
    if not os.path.exists(backup):
        shutil.copy(SRC, backup)
    from experiments import common as C
    res = H.assemble_hop_result(
        "PGH", z, w,
        true_pdf_z=lambda g: C.gauss_pdf(g, 0.0, C.Z0_SIGMA),
        true_pdf_w=lambda g: C.gauss_pdf(g, 0.0, C.W0_SIGMA),
        runs=runs, final=rec, starts=src["corr_inits"])
    with open(SRC, "wb") as f:
        pickle.dump(res, f)
    print(f"\nWROTE {SRC}  (old copy: {os.path.basename(backup)})  "
          f"[{(time.time()-t0)/60:.1f} min]")
    print(C.fitted_h_summary(res))


if __name__ == "__main__":
    main()
