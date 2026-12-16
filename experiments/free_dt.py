"""Static parametric potential with a FREE time of flight Delta t, on data with measurement errors (NEXT_STEPS, Task 2).

    SNN_CASE=<shifted|w10_20|iso> python -m experiments.free_dt [smoke|local|full]          (USER request 2026-12-12)

The mock is the one of the measurement-error notebooks: f0 at t = 0, evolved for T_OBS = 800 Myr in the true static
potential, observed with Gaia-like errors.  Every other fit of this project back-integrates the stars by exactly
800 Myr; here Delta t is a fit parameter, optimised together with (rho_dm, h_dm) and the f0 parameters:

    -ln L(rho_dm, h_dm, Delta t, f0) = -sum_i ln sum_q w_q f0(B_{Delta t}(x_i + L_i xi_q)),

the convolved likelihood of satellite_nn (Fit.nll_conv), B_{Delta t} = N_STEPS leapfrog steps of Delta t / N_STEPS
(N_STEPS = 1600 fixed, so the likelihood is smooth in Delta t; at Delta t = 800 Myr it is satellite_nn.backint to
the last digit).  Delta t enters the optimiser as ln(Delta t / 800 Myr) in units of 0.1 %.

The six fits (KEYS): the true f0 family | NF 8 | NF 16 | NF 32 (static potential), NF 16 | NF 32 + the time- and
z-dependent network potential of satellite_nn (TimeNN, capped at 10 % of the fit's own static potential; it lives on
the normalised time t / Delta t).  NF 16 starts at the NF 8 fit, NF 32 at NF 16, a "+NN" fit at its static fit.

The start knows nothing of the truth: (rho_dm, h_dm) = START (0.006, 350 pc, the start of the no-cap notebooks) and
Delta t from a scan (dt_scan: the errors ignored, a Gaussian f0 profiled in closed form, at the start potential).
-ln L(Delta t) is a comb (a back-integration that is off by one breathing period of the cloud, ~55 Myr, fits almost
as well), so a fit without a WARM source is run from each of the lowest teeth of the scan ("<key>@<Delta t start>")
and the lowest -ln L is kept as "<key>"; every start stays in the results.

Per fit, saved in results/FDT_<case>.json (+ .part-* of the cluster jobs), results/FDT_<case>_<key>.npz | .pt:
  trace     (evaluations, rho_dm / 0.01, h_dm, Delta t, -ln L) of every L-BFGS iterate
  cov       the covariance of (ln rho_dm, ln h_dm, ln Delta t), every other parameter marginalised: the Schur
            complement of the finite-difference Hessian at the minimum (as satellite_nn.marginal_cov)
  grids     ln L over (rho_dm, Delta t), h_dm (and the NN) held at the fit, the f0 parameters re-optimised at every
            point: "wide" covers the whole optimisation path and the truth, "zoom" the fit's neighbourhood
  nll_truth -ln L of the TRUE f0 in the TRUE potential at the TRUE Delta t, on the same stars with the same code
"""
import math
import os
import sys
import time

from experiments import diag_common as DC          # first: threads, device, SNN_ERRORS = 1

import numpy as np                                  # noqa: E402
import torch                                        # noqa: E402

from experiments import cosh_dm as D                # noqa: E402
from experiments import satellite_nn as S           # noqa: E402
from experiments.common import DT_STEP              # noqa: E402

T_TRUE = S.T_OBS
N_STEPS = int(round(S.T_OBS / DT_STEP))             # leapfrog steps of every back-integration, whatever Delta t
T_BOUNDS = (200.0, 2000.0)                          # of Delta t [Myr]
ST = 0.001                                          # ln(Delta t / T_OBS) enters the optimiser in units of 0.1 %
POT = ("xA", "xt") if S.HALO_CONST else ("xA", "xh", "xt")     # the potential's free parameters (no h_dm in a constant halo)
_UNIT = {"xA": S.SA, "xh": S.SH, "xt": ST}          # optimiser units -> ln
KEYS = ("true", "NF8", "NF16", "NF32", "NF16+NN", "NF32+NN")
WARM = {"NF16": "NF8", "NF32": "NF16", "NF16+NN": "NF16", "NF32+NN": "NF32"}      # the fit a fit starts from
START = (0.6, 350.0)                                # (rho_dm / 0.01, h_dm [pc]) of the first fits
SCAN_T = np.arange(600.0, 1000.1, 2.0)              # the Delta t scan that picks the starts [Myr]
# cap = likelihood evaluations per start; grid = n: the wide map has n x (4 n + 1) points in (rho_dm, Delta t), the zoom (2 n + 1)^2
CONFIG = {"smoke": dict(N=1500, seeds=(7,), keys=("true", "NF16", "NF16+NN"), cap=6, grid=3, starts=2),
          "local": dict(N=4000, seeds=(7,), keys=("true", "NF16"), cap=int(os.environ.get("FDT_CAP", 300)), grid=7, starts=3),
          "full": dict(N=20000, seeds=(122, 3, 7), keys=KEYS, cap=int(os.environ.get("FDT_CAP", 4000)), grid=15, starts=3)}
PREFIX = "FDTC" if S.HALO_CONST else "FDT"         # FDTC: the constant-density halo (SNN_DM=const)
_TS = S.T_OBS * (1.0 - torch.arange(N_STEPS + 1, dtype=torch.float64) / N_STEPS)   # the NN's clock: t / Delta t * T_OBS


def spec(key):
    """(f0, pot) of a fit key."""
    f0 = S.TRUE_F0 if key == "true" else int(key[2:].split("+")[0])
    return f0, "nn" if key.endswith("+NN") else "static"


def name(key):
    f0, pot = spec(key)
    return (("true f0 family" if key == "true" else f"NF {f0} p") + " + static potential"
            + (" + NN(z,t) 10 %" if pot == "nn" else ""))


# ---- back-integration by a free Delta t ------------------------------------------------------------------------
def backint(z, w, A, h, T, nn=None):
    """KDK leapfrog from the snapshot back by T [Myr] in N_STEPS steps (torch, differentiable in A, h, T and the
    NN): satellite_nn.backint with the step T / N_STEPS instead of DT_STEP.  The NN force is tabulated at the
    N_STEPS + 1 step times on its own clock (0 at t = 0, T_OBS at the snapshot)."""
    n = N_STEPS
    hs = -T / n * S._MY
    F = None if nn is None else nn.force_table(_TS, A, h)

    def force(z, i):
        f = S._amp(A) * D.dphi_dz(z, h, S._rho(A), torch)
        return f if F is None else f + S._interp(F[i], z)

    def seg(z, w, i0, i1, *_):
        for i in range(i0, i1):
            if i == 0:
                w = w - 0.5 * hs * force(z, 0)
                continue
            z = z + hs * w
            w = w - (hs if i < n else 0.5 * hs) * force(z, i)
        return z, w
    extra = tuple(p for p in (z, w, A, h, hs, F) if isinstance(p, torch.Tensor) and p.requires_grad)
    if S.CKPT <= 0 or not torch.is_grad_enabled() or not extra:
        return seg(z, w, 0, n + 1)
    from torch.utils.checkpoint import checkpoint
    state = (z, w)
    for i0 in range(0, n + 1, S.CKPT):
        state = checkpoint(seg, *state, i0, min(i0 + S.CKPT, n + 1), *extra, use_reentrant=False)
    return state


class FitDt(S.Fit):
    """satellite_nn.Fit with the time of flight free: the parameter xt (registered last, so (xA, xh) stay first)."""

    def __init__(self, f0, pot, A=S.A_TRUE, h=S.H_TRUE, T=T_TRUE, **kw):
        super().__init__(f0, pot, A, h, **kw)
        self.xt = torch.nn.Parameter(torch.tensor(math.log(T / S.T_OBS) / ST))
        if S.HALO_CONST:                             # h_dm is not in the potential: a fixed number, not a parameter
            v = self.xh.detach().clone()
            del self.xh
            self.register_buffer("xh", v)

    def T(self):
        return S.T_OBS * torch.exp(torch.clamp(self.xt * ST, *np.log(np.array(T_BOUNDS) / S.T_OBS)))

    def cloud(self, zt, wt, tangent=False):
        return backint(zt, wt, self.A(), self.h(), self.T(), self.nn)


def set_T(m, T):
    with torch.no_grad():
        m.xt.fill_(math.log(T / S.T_OBS) / ST)
    return m


def make(key, state=None, Sg=None):
    f0, pot = spec(key)
    m = FitDt(f0, pot)
    if state is not None:
        S.warm(m, state)
    return m.set_errors(Sg)


def truth_nll(zt, wt, Sg):
    """-ln L of the true f0 in the true potential at the true Delta t (nothing fitted), with this module's code."""
    with torch.no_grad():
        return float(FitDt("true", "static").set_errors(Sg).nll(zt, wt))


# ---- the start: a scan of Delta t -------------------------------------------------------------------------------
def dt_scan(zt, wt, A, h, Ts=SCAN_T):
    """-ln L(Delta t) of the observed stars with the errors IGNORED and a Gaussian f0 profiled in closed form
    (satellite_nn.gauss_nll), at the potential (A, h): its lowest point is the start of the fits."""
    with torch.no_grad():
        At, ht = torch.tensor(float(A)), torch.tensor(float(h))
        return np.array([float(S.gauss_nll(*backint(zt, wt, At, ht, torch.tensor(float(T))))) for T in Ts])


def teeth(Ts, nll, n):
    """Delta t of the n lowest local minima of the scan, lowest first."""
    Ts, nll = np.asarray(Ts, float), np.asarray(nll, float)
    i = np.array([j for j in range(1, len(Ts) - 1) if nll[j] <= nll[j - 1] and nll[j] < nll[j + 1]])
    return [float(Ts[j]) for j in i[np.argsort(nll[i])][:n]]


# ---- the joint fit, every iterate logged -----------------------------------------------------------------------
def _lbfgs(params, hist=30):
    return torch.optim.LBFGS(params, max_iter=1, max_eval=30, history_size=hist, line_search_fn="strong_wolfe")


def _point(m):
    return [m.A().item(), m.h().item(), m.T().item()]


def minimise(m, zt, wt, cap, tol=1e-4, trace=None, tag="", ckpt=None, log_every=10, every=60):
    """Joint L-BFGS (strong Wolfe) over every parameter of `m`, as satellite_nn.lbfgs: stopped when -ln L and
    (rho_dm, h_dm, Delta t) stand still for 3 iterations, twice (a fresh-history restart in between), and before
    each of the two the potential parameters POT are polished alone (many f0 parameters can stall the joint
    step with the potential off its optimum: satellite_nn._polish_pot).  For the same reason a fresh fit BEGINS
    with such a polish (f0 as it starts: the Gaussian of the start cloud) and repeats it every `every` evaluations
    of the joint optimisation: without them the NF 16 fits of the first local runs (2026-12-12) spent their 250
    evaluations on the flow with (rho_dm, h_dm) still at the start.  At most `cap` likelihood + gradient
    evaluations in total, counted from the last row of `trace` (a continued fit).  `trace` gets one row
    [evaluations, A, h, Delta t, -ln L] per iterate; `ckpt(m, trace)` is called every 25 evaluations.
    Returns (-ln L, converged)."""
    trace = [] if trace is None else trace
    nev = [int(trace[-1][0]) if trace else 0]
    lb = [_lbfgs(list(m.parameters()))]

    def closure():
        nev[0] += 1
        lb[0].zero_grad()
        J = m.nll(zt, wt)
        J.backward()
        return J

    def polish(n_max=30):
        """L-BFGS over POT alone until -ln L stands still: the decrease."""
        joint, lb[0] = lb[0], _lbfgs([p for n, p in m.named_parameters() if n in POT], 10)
        with torch.no_grad():
            J0 = float(m.nll(zt, wt))
        prev, q = J0, 0
        for _ in range(n_max):
            p0, n0 = _point(m), nev[0]
            J = float(lb[0].step(closure).detach())
            trace.append([n0, *p0, J])
            q = q + 1 if abs(prev - J) < tol else 0
            prev = J
            if q >= 2 or not math.isfinite(J) or nev[0] >= cap:
                break
        lb[0] = joint
        with torch.no_grad():
            J1 = float(m.nll(zt, wt))
        return J0 - J1
    good, prev, quiet, restarted, conv, it, t0, last = DC.state_of(m), None, 0, False, False, 0, time.time(), nev[0]
    if not trace:
        d = polish(80)
        DC.log(f"  {tag} potential first: -lnL -{d:.3f}  rho {m.A().item():.4f} h {m.h().item():.1f} dt {m.T().item():.2f} [{nev[0]} evals]")
    good, last_pol = DC.state_of(m), nev[0]
    while nev[0] < cap:
        p0, n0 = _point(m), nev[0]
        try:
            J = float(lb[0].step(closure).detach())          # -ln L at p0 (the step's first evaluation)
        except Exception as e:                               # noqa: BLE001 (line search blew up)
            DC.log(f"  {tag} lbfgs stopped: {e}")
            m.load_state_dict(good)
            break
        with torch.no_grad():
            finite = math.isfinite(J) and all(bool(torch.isfinite(p).all()) for p in m.parameters())
        if not finite:
            DC.log(f"  {tag} non-finite step, back to the last finite state")
            m.load_state_dict(good)
            break
        good = DC.state_of(m)
        trace.append([n0, *p0, J])
        th = [m.xA.item(), m.xh.item(), m.xt.item()]
        still = prev is not None and abs(prev[0] - J) < tol and max(abs(a - b) for a, b in zip(th, prev[1])) < 1e-3
        quiet = quiet + 1 if still else 0
        prev = (J, th)
        if log_every and it % log_every == 0:
            DC.log(f"  {tag} eval {nev[0]}: -lnL {J:.3f}  rho {p0[0]:.4f} h {p0[1]:.1f} dt {p0[2]:.2f} [{time.time() - t0:.0f}s]")
        it += 1
        if ckpt is not None and nev[0] - last >= 25:
            last = nev[0]
            ckpt(m, trace)
        if every and nev[0] - last_pol >= every and quiet < 3:
            moved, last_pol = polish(), nev[0]
            if moved > tol:
                good, prev, lb[0] = DC.state_of(m), None, _lbfgs(list(m.parameters()))
        if quiet >= 3:
            moved, last_pol = polish(), nev[0]
            if moved > tol:                                  # the potential was off its optimum: another joint round
                DC.log(f"  {tag} potential polished: -lnL -{moved:.3f}  rho {m.A().item():.4f} h {m.h().item():.1f} dt {m.T().item():.2f}")
                good, restarted, quiet, prev, lb[0] = DC.state_of(m), False, 0, None, _lbfgs(list(m.parameters()))
                continue
            if restarted:
                conv = True
                break
            restarted, quiet, lb[0] = True, 0, _lbfgs(list(m.parameters()))
    with torch.no_grad():
        J = float(m.nll(zt, wt))
    trace.append([nev[0], *_point(m), J])
    return J, conv


# ---- errors: the Hessian in every parameter, (rho_dm, h_dm, Delta t) marginalised over the rest -------------------
def cov3(m, zt, wt, rel_cut=1e-9):
    """(cov of (ln A, ln h, ln Delta t), info).  The finite-difference Hessian of -ln L in every parameter
    (satellite_nn.hessian), then the inverse of the Schur complement on POT (pseudo-inverse on the positive
    directions of the rest, as satellite_nn.marginal_cov).  A Schur complement that is not positive definite
    gives a NaN covariance; info["H"] is the full Hessian (optimiser units), info["cond"] the covariance with
    every other parameter FIXED."""
    names = []
    for n, p in m.named_parameters():
        names += [n] * p.numel()
    _, g = S._flat_grad(m, zt, wt, list(m.parameters()))
    Hm = S.hessian(m, zt, wt)
    i3 = [names.index(n) for n in POT]
    rest = [i for i in range(len(names)) if i not in i3]
    D3, n3 = np.diag([_UNIT[n] for n in POT]), len(POT)
    info = dict(H=Hm, n_params=len(names), grad_max=float(np.abs(g).max()))
    if not np.all(np.isfinite(Hm)):
        return np.full((n3, n3), np.nan), info
    lam, V = np.linalg.eigh(Hm[np.ix_(rest, rest)]) if rest else (np.zeros(0), np.zeros((0, 0)))
    keep = lam > rel_cut * max(lam.max(initial=0.0), 1.0)
    Hp = (V[:, keep] / lam[keep]) @ V[:, keep].T if keep.any() else np.zeros((len(rest),) * 2)
    Sc = Hm[np.ix_(i3, i3)] - Hm[np.ix_(i3, rest)] @ Hp @ Hm[np.ix_(rest, i3)]
    info.update(n_flat=int((~keep).sum()), n_negative=int((lam < -rel_cut * max(lam.max(initial=0.0), 1.0)).sum()))
    la, Va = np.linalg.eigh(Hm)
    kp = la > rel_cut * la.max()
    info.update(eig_min=float(la.min()), newton_dec=float(((Va[:, kp].T @ g) ** 2 / la[kp]).sum()))

    def inv(M):
        try:
            np.linalg.cholesky(M)
            return D3 @ np.linalg.inv(M) @ D3
        except np.linalg.LinAlgError:
            return np.full((n3, n3), np.nan)
    info["cond"] = inv(Hm[np.ix_(i3, i3)])
    return inv(Sc), info


def sigmas(rec):
    """(sigma of rho_dm / 0.01, of h_dm [pc], of Delta t [Myr]) of a record (NaN without a covariance)."""
    c = np.asarray(rec["cov"], float) if rec.get("cov") is not None else np.full((len(POT),) * 2, np.nan)
    d = dict(zip(POT, np.sqrt(np.where(np.diag(c) > 0, np.diag(c), np.nan))))
    return rec["A"] * d["xA"], rec["h"] * d.get("xh", np.nan), rec["T"] * d["xt"]


# ---- ln L over (rho_dm, Delta t) ---------------------------------------------------------------------------------
def lnl_grid(m, zt, wt, As, Ts, max_iter=60):
    """ln L[i, j] at (Ts[i], As[j]): h_dm and the NN as in `m`, the f0 parameters re-optimised from the fit's at
    every point (on the node cloud back-integrated once, no gradient: diag_common.fit_f0_on_cloud)."""
    base, G = DC.state_of(m), np.empty((len(Ts), len(As)))
    for i, T in enumerate(Ts):
        for j, A in enumerate(As):
            m.load_state_dict(base)
            with torch.no_grad():
                m.xA.fill_(math.log(A) / S.SA)
            zb, wb = DC.cloud_nograd(set_T(m, T), zt, wt)
            G[i, j] = -DC.fit_f0_on_cloud(m, zb, wb, max_iter=max_iter, tol=1e-4)
    m.load_state_dict(base)
    return G


def grid_axes(rec, trace, n):
    """The two (As, Ts) windows of a fit: "wide" = the optimisation path, the truth and the fit with a 10 %
    margin; "zoom" = the fit +- 4 sigma (without a covariance: +- 5 % in rho_dm, +- 3 Myr), widened to hold the
    truth when that is within 12 sigma."""
    tr = np.asarray(trace, float)
    out = {}
    for k, col, true, fit, fall in (("A", 1, S.A_TRUE, rec["A"], 0.05 * rec["A"]), ("T", 3, T_TRUE, rec["T"], 3.0)):
        lo, hi = min(tr[:, col].min(), true, fit), max(tr[:, col].max(), true, fit)
        pad = 0.1 * max(hi - lo, 2 * fall)
        sg = sigmas(rec)[0 if k == "A" else 2]
        sg = sg if math.isfinite(sg) and sg > 0 else fall / 4.0
        half = min(max(4.0 * sg, 1.3 * abs(true - fit)), 12.0 * sg)
        out["wide_" + k] = np.linspace(lo - pad, hi + pad, n if k == "A" else 4 * n + 1)
        out["zoom_" + k] = np.linspace(fit - half, fit + half, 2 * n + 1)
    for k in ("wide_A", "zoom_A"):
        out[k] = np.clip(out[k], 1.02 * S.A_BOUNDS[0], None)
    return out


# ---- one fit ---------------------------------------------------------------------------------------------------
def path(tag, label):
    return f"results/{PREFIX}_{S.CASE}_{tag.replace('|', '_')}_{label.replace('+', '_')}"


def one(key, zt, wt, Sg, cfg, tag, st, start_state, start, label=None, finish=True):
    """Fit `key` on the stars (zt, wt, Sg) from `start_state` (a state dict, or None: f0 re-centred on the cloud
    of the start (A, h, Delta t) = `start`), stored as `label` (default: the key).  Every stage (fit, covariance,
    grids; the last two only with `finish`) is saved when done and skipped when found; an unfinished fit continues
    from its last checkpoint.  Returns (record, state)."""
    label = label or key
    k, base = f"{tag}|{label}", path(tag, label)
    rec = dict(st.get(k) or {})
    m = make(key, start_state, Sg)
    if rec.get("stage") is None:
        trace = []
        if os.path.exists(base + ".pt") and rec.get("trace"):         # continue an unfinished fit
            m.load_state_dict(torch.load(base + ".pt"))
            trace = rec["trace"]
        elif start_state is None:
            DC.set_pot(m, *start[:2])
            set_T(m, start[2]).set_ref(zt, wt)
        rec.setdefault("start", _point(m))
        rec.setdefault("wall", 0.0)
        t0, w0 = time.time(), rec["wall"]

        def ckpt(m_, tr):
            DC.save_atomic(torch.save, DC.state_of(m_), base + ".pt")
            st.put(k, dict(rec, trace=tr, wall=w0 + time.time() - t0))
        J, conv = minimise(m, zt, wt, cfg["cap"], trace=trace, tag=key, ckpt=ckpt)
        DC.save_atomic(torch.save, DC.state_of(m), base + ".pt")
        A, h, T = _point(m)
        rec.update(key=key, f0=str(spec(key)[0]), pot=spec(key)[1], A=A, h=h, T=T, nll=J, converged=conv, trace=trace,
                   n_eval=int(trace[-1][0]), wall=w0 + time.time() - t0, stage="fit",
                   n_f0=sum(p.numel() for p in DC.f0_params(m)), n_nn=sum(p.numel() for p in m.nn.parameters()) if m.nn else 0)
        if m.nn is not None:                                         # max |Phi_NN| / Phi_0 over the grid and time
            with torch.no_grad():
                ph = m.nn.phi(_TS[::8], m.A(), m.h())
                rec["nn_share"] = float((ph.abs() / S._phi0_t(S._ZG, m.A(), m.h()).clamp(min=1e-9))[:, S._ZG.abs() > 50].max())
        st.put(k, rec)
    m.load_state_dict(torch.load(base + ".pt"))
    if not finish:
        return rec, DC.state_of(m)
    if rec["stage"] == "fit":
        t0 = time.time()
        cov, info = cov3(m, zt, wt)
        np.savez(base + "_hess.npz", H=info.pop("H"), cond=info.pop("cond"))
        rec.update(cov=cov, hess=info, wall_hess=time.time() - t0, stage="cov")
        st.put(k, rec)
    if rec["stage"] == "cov":
        t0 = time.time()
        ax = grid_axes(rec, sum((st[f"{tag}|{s}"]["trace"] for s in rec.get("starts", [])), []) + rec["trace"], cfg["grid"])
        G = {w: lnl_grid(m, zt, wt, ax[w + "_A"], ax[w + "_T"]) for w in ("wide", "zoom")}
        np.savez(base + "_grid.npz", h=rec["h"], **ax, **{w + "_lnL": g for w, g in G.items()})
        rec.update(wall_grid=time.time() - t0, stage="done")
        st.put(k, rec)
    return rec, DC.state_of(m)


def run(mode="full"):
    cfg = CONFIG[mode]
    global PREFIX
    PREFIX = ("FDTC" if S.HALO_CONST else "FDT") + ("" if mode != "smoke" else "_smoke")
    st = DC.Store(f"results/{PREFIX}_{S.CASE}.json")
    keys = tuple(os.environ["FDT_KEYS"].split(",")) if "FDT_KEYS" in os.environ else cfg["keys"]
    for seed in (DC.SEEDS if "DIAG_SEEDS" in os.environ else cfg["seeds"]):
        z, w, info = S.make_data(cfg["N"], seed=seed)
        Sg = info["S"]
        zt, wt = DC.tens(z, w)
        tag = f"N{cfg['N']}|s{seed}"
        if f"{tag}|truth" not in st:
            t0 = time.time()
            J = truth_nll(zt, wt, Sg)
            m = FitDt("true", "static").set_errors(Sg)
            J1 = m.nll(zt, wt)
            J1.backward()
            DC.sync()
            t1 = time.time()
            sc = dt_scan(zt, wt, *START)
            st.put(f"{tag}|truth", dict(nll=J, nll_satellite_nn=S.nll_of(S.TRUTH_REC, z, w, Sg), eval_s=t1 - t0,
                                        scan_T=SCAN_T, scan_nll=sc, teeth=teeth(SCAN_T, sc, cfg["starts"])))
            DC.log(f"{tag}: -lnL(truth) {J:.3f} (satellite_nn's code: {st[f'{tag}|truth']['nll_satellite_nn']:.3f}); "
                   f"Delta t scan at the start potential: lowest teeth {st[f'{tag}|truth']['teeth']} Myr [{time.time() - t1:.0f}s]")
        tr = st[f"{tag}|truth"]
        states = {}
        for key in keys:
            src = None if os.environ.get("FDT_COLD") else WARM.get(key)     # FDT_COLD=1: every key from the teeth, no warm start
            if src is not None and src not in states and f"{tag}|{src}" in st and st[f"{tag}|{src}"].get("stage"):
                states[src] = torch.load(path(tag, src) + ".pt")
            t0 = time.time()
            if states.get(src) is None and f"{tag}|{key}" not in st:  # one start per tooth, the lowest -ln L kept
                best = None
                for T0 in tr["teeth"]:
                    lab = f"{key}@{T0:.0f}"
                    r, _ = one(key, zt, wt, Sg, cfg, tag, st, None, (*START, T0), label=lab, finish=False)
                    DC.log(f"{tag} {lab}: rho {r['A']:.4f} h {r['h']:.1f} dt {r['T']:.2f}  lnL - lnL_truth {tr['nll'] - r['nll']:+.2f} "
                           f"[{r['n_eval']} evals, converged {r['converged']}]")
                    best = (r, lab) if best is None or r["nll"] < best[0]["nll"] else best
                DC.save_atomic(torch.save, torch.load(path(tag, best[1]) + ".pt"), path(tag, key) + ".pt")
                st.put(f"{tag}|{key}", dict(best[0], best_start=best[1], starts=[f"{key}@{T0:.0f}" for T0 in tr["teeth"]]))
            r, states[key] = one(key, zt, wt, Sg, cfg, tag, st, states.get(src), None)
            sA, sh, sT = sigmas(r)
            DC.log(f"{tag} {key}: rho_dm {S.RHO_DM * r['A']:.5f} +- {S.RHO_DM * sA:.5f}, h_dm {r['h']:.1f} +- {sh:.1f} pc, "
                   f"Delta t {r['T']:.2f} +- {sT:.2f} Myr (truth 0.01000, 250, 800);  lnL_fit - lnL_truth {tr['nll'] - r['nll']:+.2f}  "
                   f"[{r['n_eval']} evals, converged {r['converged']}, fit {r['wall'] / 60:.1f} min, this session {(time.time() - t0) / 60:.1f} min]")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "full")
