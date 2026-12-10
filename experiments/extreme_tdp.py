"""Task 4 of the error-diagnosis extension: can the time-dependent potential (TDP) carry the WHOLE potential?

    SNN_CASE=<shifted|w10_20> nice /usr/bin/python3 -m experiments.extreme_tdp [smoke|local|full]

The production TDP (satellite_nn.TimeNN) has its time average removed and is capped at 10 % of the fit's own static
potential, so it cannot be used here.  FreeNN below is the same one-hidden-layer network WITHOUT the cap and
WITHOUT the removal of the time average:

    Phi_TD(z, t) = P0 [ s(z, t) - s(0, t) ],     s = sum_j v_j tanh(a_j z / Z_EDGE + b_j t / T_OBS + c_j),

P0 = 1000 (km/s)^2 a fixed unit, |a| <= 40 and |b| <= T_OBS / 2.5 Myr as in production (features >= 30 pc, 2.5 Myr).
The number of hidden units H is the "potential parameterisation": 4 H weights (H = 2 is the production size, 8 and
24 the other sizes the code base uses).

  case A   Phi = Phi_TD                                   no static potential at all (no baryons either)
  case B   Phi = 0.5 Phi_0(z; rho_dm, h) + Phi_TD         half of the static model (baryons included), (rho_dm, h) free
  case S   Phi = Phi_0(z; rho_dm, h)                      the standard static fit from the same start (the yardstick)

THE START IS NOT THE TRUTH: (rho_dm, h) = (0.6, 1.4) x the truth, and the network is pre-fitted (least squares on the
z grid, static: every b_j = 0) to KAPPA = 0.65 times its share of that offset potential, so the total starting
potential is 35 % (A) / 17 % (B) lower than Phi_0 at the offset parameters -- the measured offset from the truth is in
the results ("init" metrics).  The DF is the true family from a generic start (EM on the back-integrated stars).

Per run: the capped joint L-BFGS (diag_common.lbfgs_capped), then the Task 3 metrics of the fitted TOTAL potential at
the time of the snapshot and of its time average, -ln L against the truth, and Phi(z, t) of truth / start / fit.
sigma_Phi for the chi2: a free network has no usable covariance, so the sigma_Phi of the static yardstick fit (case S,
same stars) is used.  Results: results/DIAG_task4_<case>.json + results/DIAG_task4_<case>_<key>.npz (+ .pt states).
"""
import math
import os
import sys
import time

from experiments import diag_common as DC          # first: threads

import numpy as np                                  # noqa: E402
import torch                                        # noqa: E402

from experiments import cosh_dm as D                # noqa: E402
from experiments import potential_metrics as PM    # noqa: E402
from experiments import satellite_nn as S           # noqa: E402
from experiments.common import DT_STEP              # noqa: E402

P0 = 1000.0
A_INIT, H_INIT, KAPPA = 0.6 * S.A_TRUE, 1.4 * S.H_TRUE, 0.65
T_SHOW = np.arange(0.0, S.T_OBS + 1.0, 100.0)
PREFIX = "DIAG_task4"           # results/<PREFIX>_<case>...; experiments.free_nn_potential writes under its own
START_TARGET = None             # the potential on ZGRID the network is pre-fitted to; None = the offset static one (build)
CONFIG = {"local": dict(N=4000, seeds=(7,), sizes=(2, 8), cap=250),
          "full": dict(N=20000, seeds=(122, 3, 7), sizes=(2, 8, 24), cap=1500)}


class FreeNN(torch.nn.Module):
    """Phi_TD(z, t) = P0 [s(z, t) - s(0, t)] on satellite_nn's z grid (module docstring).  The start: units in
    pairs (+a, -a) (even in z), b = 0 (static)."""

    def __init__(self, n_hidden, seed=0, bounds=(40.0, S.T_OBS / 2.5)):
        super().__init__()
        self.bounds = bounds
        g = torch.Generator().manual_seed(int(seed))
        half = (n_hidden + 1) // 2
        a = 0.8 + 3.0 * torch.rand(half, generator=g, dtype=torch.float64)
        c = -(0.5 + 1.5 * torch.rand(half, generator=g, dtype=torch.float64))
        self.a = torch.nn.Parameter(torch.cat([a, -a])[:n_hidden].clone())
        self.c = torch.nn.Parameter(torch.cat([c, c])[:n_hidden].clone())
        self.b = torch.nn.Parameter(torch.zeros(n_hidden, dtype=torch.float64))
        self.v = torch.nn.Parameter(torch.full((n_hidden,), 1.0 / n_hidden, dtype=torch.float64))

    def effective(self):
        am, bm = self.bounds
        return am * torch.tanh(self.a / am), bm * torch.tanh(self.b / bm), self.v

    def phi(self, t_myr, A=None, h=None):
        """(len(t), N_GRID) [(km/s)^2]."""
        a, b, v = self.effective()
        x = b * (t_myr / S.T_OBS)[:, None] + self.c
        s = torch.tanh(a * (S._ZG[:, None] / S.Z_EDGE) + x[:, None, :]) @ v
        return P0 * (s - torch.tanh(x) @ v[:, None])

    def force_table(self, t_myr, A=None, h=None):
        return torch.diff(self.phi(t_myr), dim=1) / S._DZ

    def prefit(self, target, n_iter=400):
        """Least-squares fit of the (static) network to `target` on the z grid, weighted to the data's range."""
        tg = torch.as_tensor(target)
        wgt = torch.exp(-0.5 * (S._ZG / 500.0) ** 2) + 0.05
        ps = [self.a, self.c, self.v]
        opt = torch.optim.LBFGS(ps, max_iter=n_iter, history_size=30, line_search_fn="strong_wolfe")
        t0 = torch.zeros(1, dtype=torch.float64)

        def closure():
            opt.zero_grad()
            J = (wgt * (self.phi(t0)[0] - tg) ** 2).sum() / (wgt * tg ** 2).sum()
            J.backward()
            return J
        opt.step(closure)
        with torch.no_grad():
            return float((wgt * (self.phi(t0)[0] - tg) ** 2).sum() / (wgt * tg ** 2).sum())


def backint_frac(z, w, A, h, nn, frac, t_obs=S.T_OBS, dt=DT_STEP):
    """satellite_nn.backint with the static force multiplied by `frac` (0 = none) plus the network's force."""
    n = int(round(t_obs / dt))
    hs = -t_obs / n * S._MY
    ts = t_obs - torch.arange(n + 1, dtype=torch.float64) * (t_obs / n)
    F = None if nn is None else nn.force_table(ts)

    def force(z, i):
        f = frac * D.dphi_dz(z, h, S._rho(A), torch) if frac > 0 else torch.zeros_like(z)
        return f if F is None else f + S._interp(F[i], z)

    def seg(z, w, i0, i1, *_):
        for i in range(i0, i1):
            if i == 0:
                w = w - 0.5 * hs * force(z, 0)
                continue
            z = z + hs * w
            w = w - (hs if i < n else 0.5 * hs) * force(z, i)
        return z, w
    state = (z, w)
    extra = tuple(p for p in (z, w, A, h, F) if isinstance(p, torch.Tensor) and p.requires_grad)
    if S.CKPT <= 0 or not torch.is_grad_enabled() or not extra:
        return seg(*state, 0, n + 1)
    from torch.utils.checkpoint import checkpoint
    for i0 in range(0, n + 1, S.CKPT):
        state = checkpoint(seg, *state, i0, min(i0 + S.CKPT, n + 1), *extra, use_reentrant=False)
    return state


class ExtremeFit(S.Fit):
    """(A, h) + the true-family f0 + Phi = frac Phi_0(z; A, h) + FreeNN (n_hidden units; None = no network)."""

    def __init__(self, f0, frac, n_hidden, A=A_INIT, h=H_INIT, seed=0):
        super().__init__(f0, "static", A, h)
        self.frac = float(frac)
        self.nn = FreeNN(n_hidden, seed) if n_hidden else None

    def cloud(self, zt, wt, tangent=False):
        return backint_frac(zt, wt, self.A(), self.h(), self.nn, self.frac)

    def phi_total(self, t_myr=T_SHOW):
        """(Phi, K_z = dPhi/dz) of the total potential on ZGRID at the times t_myr: two (len(t), N_GRID) arrays."""
        A, h = self.A().item(), self.h().item()
        t = torch.as_tensor(np.asarray(t_myr, float))
        P = np.repeat(self.frac * S.phi_static(S.ZGRID, A, h)[None], len(t), 0)
        K = np.repeat(self.frac * S.dphi_static(S.ZGRID, A, h)[None], len(t), 0)
        if self.nn is not None:
            with torch.no_grad():
                P = P + self.nn.phi(t).numpy()
                Ft = self.nn.force_table(t)
                K = K + np.stack([S._interp(row, S._ZG).numpy() for row in Ft])
        return P, K


def build(case, H):
    """The model of `case` ("A" | "B" | "S") at the offset start."""
    frac = {"A": 0.0, "B": 0.5, "S": 1.0}[case]
    m = ExtremeFit(S.TRUE_F0, frac, 0 if case == "S" else H)
    resid = None
    if m.nn is not None:
        resid = m.nn.prefit(KAPPA * (1.0 - frac) * S.phi_static(S.ZGRID, A_INIT, H_INIT) if START_TARGET is None else START_TARGET)
    return m, resid


def pot_metrics(P, K, idx, sig_yard):
    z = S.ZGRID[idx]
    return PM.compare(P[idx], S.phi_static(z), K[idx], S.dphi_static(z, S.A_TRUE, S.H_TRUE), None, sig_yard)


def one(case, H, z, w, Sg, cap, key, st, yard=None):
    """One run (resumable through its saved state); returns its summary."""
    prev = st.get(key)
    if prev and (prev["converged"] or prev["n_eval"] >= cap):
        return prev
    zt, wt = DC.tens(z, w)
    m, resid = build(case, H)
    m.set_errors(Sg)
    idx = PM.z_nodes(PM.z_range(z))
    t_all = np.linspace(0.0, S.T_OBS, 81)
    path = f"results/{PREFIX}_{S.CASE}_{key.replace('|', '_')}"
    with torch.no_grad():
        DC.reset_f0(m, *m.cloud(zt, wt), len(zt))
    P_init, K_init = m.phi_total()
    out = dict(prev or dict(n_eval=0, wall=0.0, prefit_resid=resid, nll_init=float(m.nll(zt, wt).detach())))
    out.pop("partial", None)
    if prev and os.path.exists(path + ".pt"):
        m.load_state_dict(torch.load(path + ".pt"))
    fix = ("xA", "xh") if case == "A" else ()
    if case == "S":
        r = DC.fit_with_cov(m, zt, wt)
        r = dict(nll=r["nll"], n_eval=r["info"]["n_eval"], converged=True, wall=r["info"]["wall_fit"], cov=r["cov"], trace=[])
    else:
        n0, w0 = out["n_eval"], out["wall"]

        def ckpt(m_, nev, J, t0=time.time()):        # every 25 evaluations: a killed job resumes from here
            if nev - ckpt.last >= 25:
                ckpt.last = nev
                DC.save_atomic(torch.save, DC.state_of(m_), path + ".pt")
                st.put(key, dict(out, nll=J, n_eval=n0 + nev, converged=False, wall=w0 + time.time() - t0, partial=True))
        ckpt.last = 0
        r = DC.lbfgs_capped(m, zt, wt, fix=fix, max_eval=cap - out["n_eval"], tag=key, on_iter=ckpt)
    DC.save_atomic(torch.save, DC.state_of(m), path + ".pt")
    P, K = m.phi_total()
    Pa, Ka = m.phi_total(t_all)
    cov = r.get("cov")
    sig = PM.sigma_phi(m.A().item(), m.h().item(), cov, idx) if case == "S" else (None if yard is None else np.array(yard["sig_phi"]))
    out.update(case=case, H=H, n_weights=4 * H if case != "S" else 0, N=len(z), nll=r["nll"],
               n_eval=out["n_eval"] + r["n_eval"], converged=r["converged"], wall=out["wall"] + r["wall"],
               A=m.A().item(), h=m.h().item(), z_max=float(S.ZGRID[idx].max()),
               init=pot_metrics(P_init[-1], K_init[-1], idx, sig),
               fit_obs=pot_metrics(P[-1], K[-1], idx, sig),
               fit_mean=pot_metrics(Pa.mean(0), Ka.mean(0), idx, sig),
               time_dep=float(np.abs(Pa[:, idx] - Pa[:, idx].mean(0)).max() / S.phi_static(S.ZGRID[idx]).max()))
    if case == "S":
        out.update(sig_phi=sig, cov=cov, nsig=DC.nsigma(dict(A=out["A"], h=out["h"]), cov))
    DC.save_atomic(lambda d, f: np.savez(f, **d), dict(z=S.ZGRID, t=T_SHOW, phi_true=S.phi_static(S.ZGRID), phi_init=P_init, phi_fit=P,
             phi_fit_mean=Pa.mean(0), kz_true=S.dphi_static(S.ZGRID, S.A_TRUE, S.H_TRUE), kz_fit=K, kz_fit_mean=Ka.mean(0),
             idx=idx, trace=np.array(r["trace"] or [(0, r["nll"])]), z_obs=z), path + ".npz")
    return st.put(key, out)


def run(mode):
    cfg = CONFIG[mode]
    st = DC.Store(f"results/DIAG_task4_{S.CASE}.json")
    for seed in (DC.SEEDS if "DIAG_SEEDS" in os.environ else cfg["seeds"]):
        z, w, info = S.make_data(cfg["N"], seed=seed)
        Sg = info["S"]
        tag = f"N{cfg['N']}|s{seed}"
        if f"{tag}|truth" not in st:
            zt, wt = DC.tens(z, w)
            mt = S.Fit(S.TRUE_F0, "static").set_errors(Sg)
            st.put(f"{tag}|truth", dict(nll_exact=S.nll_of(S.TRUTH_REC, z, w, Sg),
                                        nll_family=DC.profile_at(mt, zt, wt, S.A_TRUE, S.H_TRUE, starts=("reset",))[0]))
        yard = one("S", 0, z, w, Sg, cfg["cap"], f"{tag}|S|H0", st)
        DC.log(f"{tag} S: A {yard['A']:.3f} h {yard['h']:.1f} NLL - truth family {yard['nll'] - st[f'{tag}|truth']['nll_family']:+.2f}")
        for case in os.environ.get("DIAG_T4_CASES", "A,B").split(","):      # DIAG_T4_CASES=A: one case per job
            for H in cfg["sizes"]:
                r = one(case, H, z, w, Sg, cfg["cap"], f"{tag}|{case}|H{H}", st, yard)
                DC.log(f"{tag} case {case} H {H}: NLL - truth family {r['nll'] - st[f'{tag}|truth']['nll_family']:+.2f}, "
                       f"Phi rel rms {r['init']['rel_rms']:.3f} -> {r['fit_obs']['rel_rms']:.3f} (at t_obs), "
                       f"{r['fit_mean']['rel_rms']:.3f} (time mean)  [{r['n_eval']} evals, converged {r['converged']}, "
                       f"{r['wall'] / 60:.0f} min]")


def smoke():
    z, w, info = S.make_data(1500, seed=7)
    st = DC.Store("results/DIAG_smoke_task4.json")
    st.clear()
    t0 = time.time()
    yard = one("S", 0, z, w, info["S"], 0, "smoke|S", st)
    DC.log(f"smoke S: A {yard['A']:.3f} h {yard['h']:.1f} [{time.time() - t0:.0f}s]; start offset of Phi: rel rms {yard['init']['rel_rms']:.3f}")
    for case, H in (("A", 2), ("B", 8)):
        r = one(case, H, z, w, info["S"], 6, f"smoke|{case}|H{H}", st, yard)
        DC.log(f"smoke {case} H{H}: prefit residual {r['prefit_resid']:.2e}, start Phi rel rms {r['init']['rel_rms']:.3f}, "
               f"NLL {r['nll_init']:.1f} -> {r['nll']:.1f} in {r['n_eval']} evals, {r['wall'] / r['n_eval']:.2f} s per evaluation")
    # timing at the local size
    cfg = CONFIG["local"]
    z, w, info = S.make_data(cfg["N"], seed=7)
    zt, wt = DC.tens(z, w)
    m, _ = build("B", 8)
    m.set_errors(info["S"])
    t0 = time.time()
    J = m.nll(zt, wt); J.backward()
    sec = time.time() - t0
    n_fit = 2 * len(cfg["sizes"]) * len(cfg["seeds"])
    DC.log(f"ESTIMATE local batch: {n_fit} fits x <= {cfg['cap']} evaluations x {sec:.1f} s = <= {n_fit * cfg['cap'] * sec / 60:.0f} min "
           f"(N = {cfg['N']}); cluster 'full': {2 * 3 * 3} fits x <= 1500 x ~7 s = <= {18 * 1500 * 7 / 3600:.0f} h")
    for f in os.listdir("results"):
        if f.startswith(f"DIAG_task4_{S.CASE}_smoke"):
            os.remove(os.path.join("results", f))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "local"
    smoke() if mode == "smoke" else run(mode)
