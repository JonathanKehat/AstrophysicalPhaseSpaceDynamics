"""Converged profile likelihood for the basin-hop (PGH) fits: lower ENVELOPE.

Why: the PGH profile (hop_hdm.profile_h) walks outward from ONE start's flow,
warm-starting each grid point from its neighbour, and stops once Delta-NLL >
4.5.  For the coupling flows (16p / 32p) that walk stays in one flow basin, so it
draws a narrow well that is an optimiser artefact: other starts reach equally
low NLL at very different h (32p: 143 / 198 / 228 / 285 pc within ~2 nats), and
re-fitting the 32p "best" flow at h = 250 lands 12 nats BELOW its own minimum.

What this does, per model, on ONE common grid (h_lo..h_hi):
  pass 1  every start's fitted flow sweeps the WHOLE grid, up and down from its
          own h_fit, warm-started from the neighbour, each point converged
          (L-BFGS rounds until the total NLL moves < tol nats);
  pass 2+ relaxation: sweep up and down again, at each point re-fitting from the
          neighbour AND from the best state stored at that point, keeping the
          lower; repeat until no point improves by > tol_pass nats.
NLL_p(h) = pointwise min over everything = a true upper bound on min_flow NLL
that only goes down.  Absolute NLLs are kept so models can be compared
(a nested model must satisfy NLL_32p <= NLL_16p <= ... <= NLL_4p).

    /usr/bin/python3 -m experiments.profile_envelope          # ~15-25 min
writes results/PGH_N20000_envelope.pkl (+ a PNG next to it).
    /usr/bin/python3 -m experiments.profile_envelope mirror   # z-mirror flows
reads results/PGHM_N20000.pkl, writes results/PGHM_N20000_envelope.pkl.
"""
import copy
import math
import os
import pickle
import sys
import time

import numpy as np
import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)

from experiments import hop_hdm as H

SRC = os.path.join(PROJ, "results", "PGH_N20000.pkl")
OUT = os.path.join(PROJ, "results", "PGH_N20000_envelope.pkl")
HGRID = np.arange(120.0, 340.0 + 1e-9, 5.0)


# ---- converged fit at a fixed h --------------------------------------------
def fit_conv(flow, zt, wt, tol=1e-3, rounds=10, it=400):
    """L-BFGS on the flow at a FIXED cloud until the total NLL moves < tol nats.
    The affine reference is re-centred on the cloud ONCE (affine params mapped
    so the density is unchanged), so a warm start keeps its whole state.  A
    round that fails or goes up is rolled back.  Returns the total NLL."""
    with torch.no_grad():                       # re-reference w/o changing the density
        mu, sig = flow.mu.clone(), flow.sig.clone()
        flow.mu_ref = torch.stack([zt.mean(), wt.mean()]).clone()
        flow.sig_ref = torch.stack([zt.std(), wt.std()]).clone()
        flow.m.copy_((mu - flow.mu_ref) / flow.sig_ref)
        flow.s.copy_(torch.log(sig / flow.sig_ref))
    params = list(flow.parameters())

    def nll():
        with torch.no_grad():
            return float(-flow.log_prob(zt, wt).sum())

    best = nll()
    for _ in range(rounds):
        keep = copy.deepcopy(flow.state_dict())
        lb = torch.optim.LBFGS(params, max_iter=it, history_size=50,
                               tolerance_grad=1e-11, tolerance_change=1e-14,
                               line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad()
            J = -flow.log_prob(zt, wt).sum()
            J.backward()
            return J
        try:
            lb.step(closure)
            J = nll()
        except Exception:
            J = float("nan")
        if not np.isfinite(J) or J > best:
            flow.load_state_dict(keep)
            break
        gain, best = best - J, J
        if gain < tol:
            break
    return best


# ---- workers -----------------------------------------------------------------
_CTX = {}


def _init(z, w, hgrid, mirror=False):
    torch.set_num_threads(1)
    clouds = [tuple(torch.tensor(a) for a in H._backint(z, w, float(h))) for h in hgrid]
    _CTX.update(clouds=clouds, hgrid=hgrid, mirror=bool(mirror))


def _flow(n):
    return H.make_flow(n, mirror=_CTX.get("mirror", False))


def _state(flow):
    return {k: v.detach().clone() for k, v in flow.state_dict().items()}


def _sweep_job(job):
    """One start's flow swept over the whole grid from its own h_fit."""
    n, h_fit, state = job
    hg, clouds = _CTX["hgrid"], _CTX["clouds"]
    k0 = int(np.argmin(np.abs(hg - h_fit)))
    nll = np.full(len(hg), np.inf); states = [None] * len(hg)
    t0 = time.time()
    for order in (range(k0, len(hg)), range(k0, -1, -1)):
        flow = _flow(n); flow.load_state_dict(state)
        for i in order:
            J = fit_conv(flow, *clouds[i])
            if J < nll[i]:
                nll[i], states[i] = J, _state(flow)
    return dict(n=n, h_fit=h_fit, nll=nll, states=states, wall=time.time() - t0)


def _relax_job(job):
    """One directional relaxation sweep: at each point fit from the neighbour
    and from the stored best state, keep the lower."""
    n, direction, nll, states = job
    hg, clouds = _CTX["hgrid"], _CTX["clouds"]
    nll = nll.copy(); states = list(states)
    order = range(len(hg)) if direction > 0 else range(len(hg) - 1, -1, -1)
    run = None
    for i in order:
        cands = []
        if run is not None:
            f = _flow(n); f.load_state_dict(run)
            cands.append((fit_conv(f, *clouds[i]), _state(f)))
        f = _flow(n); f.load_state_dict(states[i])
        cands.append((fit_conv(f, *clouds[i]), _state(f)))
        J, st = min(cands, key=lambda c: c[0])
        if J < nll[i]:
            nll[i], states[i] = J, st
        run = states[i]
    return dict(n=n, nll=nll, states=states)


def _stats(hg, nll):
    d = nll - nll.min()
    k = int(d.argmin()); h_best = float(hg[k])
    if 0 < k < len(hg) - 1:
        a, b, _ = np.polyfit(hg[k - 1:k + 2], d[k - 1:k + 2], 2)
        if a > 0:
            h_best = float(-b / (2 * a))
    from experiments import common as C
    lo, hi = C.cross(hg, d, 0.5, -1), C.cross(hg, d, 0.5, +1)
    return h_best, lo, hi, bool(d[0] < 0.5 or d[-1] < 0.5)


def main(workers=10, tol_pass=0.05, max_pass=4, src_path=SRC, out_path=OUT,
         mirror=False):
    from multiprocessing import get_context
    t00 = time.time()
    src = pickle.load(open(src_path, "rb"))
    z, w, runs = src["z_data"], src["w_data"], src["runs"]
    ladder = sorted({r["n"] for r in runs})
    hg = HGRID
    with get_context("spawn").Pool(workers, initializer=_init,
                                 initargs=(z, w, hg, mirror)) as p:
        jobs = [(r["n"], r["h_fit"], r["flow_state"]) for r in runs]
        sweeps = p.map(_sweep_job, jobs, chunksize=1)
        print(f"pass 1 (start sweeps) done  [{time.time()-t00:.0f}s]", flush=True)
        env = {}
        for n in ladder:
            S = [s for s in sweeps if s["n"] == n]
            nll = np.min([s["nll"] for s in S], axis=0)
            arg = np.argmin([s["nll"] for s in S], axis=0)
            env[n] = dict(nll=nll, states=[S[a]["states"][i] for i, a in enumerate(arg)],
                          start_curves={s["h_fit"]: s["nll"] for s in S}, passes=[nll.copy()])
        for ps in range(max_pass):
            out = p.map(_relax_job, [(n, d, env[n]["nll"], env[n]["states"])
                                     for n in ladder for d in (+1, -1)], chunksize=1)
            gain = 0.0
            for n in ladder:
                R = [o for o in out if o["n"] == n]
                new = np.minimum(R[0]["nll"], R[1]["nll"])
                pick = [0 if R[0]["nll"][i] <= R[1]["nll"][i] else 1 for i in range(len(hg))]
                gain = max(gain, float(np.max(env[n]["nll"] - new)))
                env[n]["nll"] = new
                env[n]["states"] = [R[pk]["states"][i] for i, pk in enumerate(pick)]
                env[n]["passes"].append(new.copy())
            print(f"relax pass {ps+1}: max gain {gain:.3f} nats  [{time.time()-t00:.0f}s]",
                  flush=True)
            if gain < tol_pass:
                break

    from experiments import common as C
    an = (None if mirror else
          np.array([C._gauss_profile_nll(z, w, h, H.T_OBS) for h in hg]))
    res = dict(hgrid=hg, analytic=an, h_true=H.H_TRUE, models={}, N=z.size,
               mirror=bool(mirror),
               old_profiles={c["n"]: (c["hg"], c["dnll"]) for c in src["kinds"]["rigid maps"]},
               runs=[{k: r[k] for k in ("n", "h_init", "h_fit", "J_full")} for r in runs])
    print(f"\n=== converged envelope profiles (N={z.size}, grid {hg[0]:.0f}-{hg[-1]:.0f}) ===")
    ref = None
    for n in ladder:
        e = env[n]; hb, lo, hi, edge = _stats(hg, e["nll"])
        ref = e["nll"].min() if ref is None else ref
        res["models"][n] = dict(nll=e["nll"], passes=e["passes"],
                                start_curves=e["start_curves"], h_best=hb, lo=lo, hi=hi,
                                edge=edge, best_state=e["states"][int(e["nll"].argmin())])
        print(f"  {n:>2}p: min NLL = {e['nll'].min():.2f}  (vs {ladder[0]}p {e['nll'].min()-ref:+.2f})"
              f"  h_best = {hb:6.1f}  1sig [{lo:6.1f}, {hi:6.1f}]"
              f"  depth over grid = {e['nll'].max()-e['nll'].min():6.1f}"
              f"{'  EDGE (unresolved)' if edge else ''}")
    with open(out_path, "wb") as f:
        pickle.dump(res, f)
    print(f"WROTE {out_path}  [{(time.time()-t00)/60:.1f} min]")
    plot(res, out_path.replace(".pkl", ".png"))


def plot(res, path=None):
    import matplotlib
    if path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hg = res["hgrid"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
    ref = min(m["nll"].min() for m in res["models"].values())
    cols = {4: "C4", 8: "C0", 16: "C2", 32: "C1"}
    an = res["analytic"]
    for a, rel in ((ax[0], True), (ax[1], False)):
        if rel and an is not None:
            a.plot(hg, an - an.min(), "k--", lw=1.5, label="analytic 4p")
        for n, m in res["models"].items():
            y = m["nll"] - (m["nll"].min() if rel else ref)
            a.plot(hg, y, "-o", ms=3, color=cols.get(n), label=f"{n}p (min {m['h_best']:.0f})")
            if not rel:
                for hf, c in m["start_curves"].items():
                    a.plot(hg, c - ref, ":", lw=0.8, color=cols.get(n), alpha=0.6)
        a.axvline(res["h_true"], color="grey", lw=1)
        a.set_xlabel(r"$h_{\rm dm}$ [pc]")
    ax[0].axhline(0.5, ls=":", color="grey")
    ax[0].set_ylim(0, 12); ax[0].set_ylabel(r"profile $\Delta$NLL (own min) [nats]")
    ax[0].set_title("converged envelope profile, each model vs its own minimum")
    ax[1].set_ylim(-1, 40); ax[1].set_ylabel("NLL $-$ global min [nats]")
    ax[1].set_title("ABSOLUTE profile NLL (dotted = single-start sweeps)")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
        print("WROTE", path)
    return fig


if __name__ == "__main__":
    if sys.argv[1:] == ["mirror"]:
        main(src_path=os.path.join(PROJ, "results", "PGHM_N20000.pkl"),
             out_path=os.path.join(PROJ, "results", "PGHM_N20000_envelope.pkl"),
             mirror=True)
    else:
        main()
