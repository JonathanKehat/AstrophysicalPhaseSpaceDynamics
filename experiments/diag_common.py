"""Shared tools of the error-diagnosis extension (2026-12-08): diag_task1 / diag_task2 / diag_task4 / diag_task5.

Nothing here changes an existing fit or cache: the cached fits (results/<PREFIX>_cmp_s<seed>.pkl) are only read, and
every new number goes to results/DIAG_* (JSON / NPZ, written after every item, so an interrupted run resumes).

IMPORT THIS MODULE FIRST: it caps the threads (half the cores, at most 6) before torch is loaded and switches the
measurement-error mode on (SNN_ERRORS = 1); the case comes from the environment variable SNN_CASE as everywhere.

Contents
  Store                 a JSON dictionary on disk, saved atomically after every put().
  cloud_nograd / fit_f0_on_cloud / profile_at
                        the likelihood PROFILED over the f0 parameters at a FIXED potential.  With (A, h) and the NN
                        held, the back-integrated cubature nodes do not depend on f0, so they are integrated once
                        (no gradient) and f0 is fitted on the fixed cloud: seconds instead of a full fit.
  lbfgs_capped          joint L-BFGS with a cap on the number of NLL + gradient evaluations (and a "converged" flag).
  sigma_variants        every Hessian-based error of (rho_dm, h) one can read from a cached fit record.
"""
import json
import math
import os
import time

_T = str(min(6, max(1, (os.cpu_count() or 2) // 2)))
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, _T)
os.environ.setdefault("SNN_ERRORS", "1")

import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402

THREADS = int(os.environ["OMP_NUM_THREADS"])
torch.set_num_threads(THREADS)
torch.set_default_dtype(torch.float64)

# ---- the device (environment variable DIAG_DEVICE = cpu | cuda; 2026-12-08) ---------------------------------------
# satellite_nn and its helpers build every tensor with torch's factory functions and no device argument, so the
# whole fit moves to the GPU by making cuda torch's DEFAULT device BEFORE those modules are imported.  Three things
# in the existing code assume the CPU, patched here for the GPU mode only (nothing changes with DIAG_DEVICE=cpu):
#   * tensor.numpy() -> copies to the CPU first;
#   * torch.rand(..., generator=<a CPU generator>) (the NN potentials' initial weights) -> drawn on the CPU, so
#     the numbers are the same as in a CPU run, then moved;
#   * saved states are stored as CPU tensors (state_of below), loadable on a machine without a GPU.
# Measured on an L4 (2026-12-08, 20000 stars): 1.1 s per likelihood + gradient against 25 s on one glacier core.
DEVICE = os.environ.get("DIAG_DEVICE", "cpu")
if DEVICE != "cpu":
    if not torch.cuda.is_available():
        raise SystemExit(f"DIAG_DEVICE={DEVICE} but torch.cuda.is_available() is False: stopping (no CPU fallback)")
    _numpy, _rand = torch.Tensor.numpy, torch.rand
    torch.Tensor.numpy = lambda self, *a, **k: _numpy(self.cpu() if self.is_cuda else self, *a, **k)

    def _rand_cpu_gen(*a, generator=None, **k):
        if generator is not None and generator.device.type == "cpu":
            return _rand(*a, generator=generator, device="cpu", **k).to(DEVICE)
        return _rand(*a, generator=generator, **k)
    torch.rand = _rand_cpu_gen
    torch.set_default_device(DEVICE)


def sync():
    """Wait for the GPU (for timings)."""
    if DEVICE != "cpu":
        torch.cuda.synchronize()


from experiments import satellite_nn as S            # noqa: E402
from experiments import satellite_steps as ST        # noqa: E402

assert S.ERRORS, "the diagnosis scripts are written for the measurement-error mode (SNN_ERRORS=1)"
SEEDS = tuple(int(s) for s in os.environ.get("DIAG_SEEDS", "122,3,7").split(","))   # the data sets with cached fits
                                                     # (DIAG_SEEDS=7 restricts a job to one of them: one cluster job per set)
PREFIX = ST.PREFIX


def log(*a):
    print(time.strftime("%H:%M:%S"), f"[{S.CASE}]", *a, flush=True)


def _py(o):
    """numpy / torch -> plain python (for JSON)."""
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, torch.Tensor):
        return _py(o.detach().numpy())
    if isinstance(o, np.ndarray):
        return _py(o.tolist())
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _parts(path):
    import glob
    return sorted(glob.glob(path[:-5] + ".part-*.json"))


class Store(dict):
    """A dict mirrored in a JSON file: put() saves at once (atomic), so a finished item is never repeated.
    With the environment variable DIAG_PART set (one cluster job per data set, several jobs on one store) the job
    READS the base file and every part file but WRITES only its own <name>.part-<DIAG_PART>.json, so concurrent
    jobs never write the same file (no file locks needed on the cluster's file system)."""

    def __init__(self, path):
        super().__init__()
        part = os.environ.get("DIAG_PART")
        self.path = path[:-5] + f".part-{part}.json" if part else path
        self.own = {}
        for p in [path] + _parts(path):
            if os.path.exists(p):
                d = json.load(open(p))
                self.update(d)
                if p == self.path:
                    self.own = d

    def put(self, key, val):
        self[key] = self.own[key] = _py(val)
        tmp = f"{self.path}.{os.getpid()}.tmp"
        json.dump(self.own, open(tmp, "w"), indent=1)
        os.replace(tmp, self.path)
        return self[key]


def save_atomic(writer, obj, path):
    """writer(obj, file) to a temporary file, then an atomic rename: two jobs writing the same file (the static
    yardstick of Task 4 is computed by both of a data set's jobs) can never leave a half-written one."""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        writer(obj, f)
    os.replace(tmp, path)


def load_set(seed):
    """(z, w, Sg, res): the observed stars of data set `seed`, their covariance and the cached fit records
    (read only; the stars come from the cache of satellite_steps.prepare, not regenerated)."""
    import pickle
    res = ST._load(f"results/{PREFIX}_cmp_s{seed}.pkl")
    full, slim = f"results/{PREFIX}_steps_s{seed}_static.pkl", f"results/{PREFIX}_data_s{seed}.npz"
    if not os.path.exists(full):                     # the cluster copy: the same stars without the grid scan
        d = np.load(slim)                            # (cluster/moriah/inputs/, 0.7 MB instead of 2.7 MB)
        return d["z_obs"], d["w_obs"], d["S"], res
    out = pickle.load(open(full, "rb"))
    return out["z_obs"], out["w_obs"], out["err"]["S"], res


def tens(z, w):
    return torch.tensor(np.asarray(z, float)), torch.tensor(np.asarray(w, float))


def set_pot(m, A, h):
    """Move the static potential of a Fit to (A, h) (everything else untouched)."""
    with torch.no_grad():
        m.xA.fill_(math.log(A) / S.SA)
        m.xh.fill_(math.log(h / S.H_TRUE) / S.SH)
    return m


def f0_params(m):
    return [p for n, p in m.named_parameters() if n.split(".")[0] in ("mix", "iso", "flow")]


def state_of(m):
    return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}


# ---- the likelihood profiled over f0 at a fixed potential ---------------------------------------------------
def cloud_nograd(m, zt, wt):
    """The back-integrated cubature nodes of the stars in the model's CURRENT potential (no gradient)."""
    with torch.no_grad():
        zq, wq = S.cub_points(zt, wt, m.L, m.X)
        return m.cloud(zq, wq)


def nll_cloud(m, zb, wb):
    """The convolved NLL from an already back-integrated node cloud (differentiable in the f0 parameters)."""
    lp = m.logf0_t(zb, wb).reshape(len(m.LW), -1)
    return -torch.logsumexp(lp + m.LW[:, None], 0).sum()


def fit_f0_on_cloud(m, zb, wb, max_iter=400, tol=1e-7):
    """L-BFGS over the f0 parameters only, the cloud fixed.  Returns the NLL."""
    ps = f0_params(m)
    if not ps:
        with torch.no_grad():
            return float(nll_cloud(m, zb, wb))
    lb = torch.optim.LBFGS(ps, max_iter=1, max_eval=30, history_size=30, line_search_fn="strong_wolfe")

    def closure():
        lb.zero_grad()
        J = nll_cloud(m, zb, wb)
        J.backward()
        return J
    good, prev, quiet = [p.detach().clone() for p in ps], None, 0
    for _ in range(max_iter):
        try:
            J = float(lb.step(closure).detach())
        except Exception:                             # noqa: BLE001
            J = float("nan")
        with torch.no_grad():
            if not (math.isfinite(J) and all(bool(torch.isfinite(p).all()) for p in ps)):
                for p, g in zip(ps, good):
                    p.copy_(g)
                break
            good = [p.detach().clone() for p in ps]
        quiet = quiet + 1 if prev is not None and abs(prev - J) < tol else 0
        prev = J
        if quiet >= 3:
            break
    with torch.no_grad():
        return float(nll_cloud(m, zb, wb))


def reset_f0(m, zb, wb, n):
    """A generic f0 start on the cloud of the stars themselves (the centre cubature node = the first n points)."""
    with torch.no_grad():
        z0, w0 = zb[:n], wb[:n]
        if m.mix is not None:
            m.mix.em(z0, w0)
        if m.flow is not None:
            m.flow.set_ref(z0, w0)
        if m.iso is not None:
            m.iso.m.copy_(torch.stack([z0.mean() / 10.0, w0.mean()]))
            m.iso.ls.copy_(torch.log(w0.std(unbiased=False)))


def profile_at(m, zt, wt, A=None, h=None, starts=("warm", "reset")):
    """min over the f0 parameters of the NLL with the potential of `m` fixed (moved to (A, h) if given; an NN stays
    as it is).  `starts`: "warm" = the f0 currently in m, "reset" = a generic start (reset_f0); the lower NLL is
    kept and left in m.  Returns (NLL, NLL with the f0 of m unchanged)."""
    if A is not None:
        set_pot(m, A, h)
    zb, wb = cloud_nograd(m, zt, wt)
    with torch.no_grad():
        J_fixed = float(nll_cloud(m, zb, wb))
    warm = state_of(m)
    best, best_state = float("inf"), warm
    for s in starts:
        m.load_state_dict(warm)
        if s == "reset":
            reset_f0(m, zb, wb, len(zt))
        J = fit_f0_on_cloud(m, zb, wb)
        if math.isfinite(J) and J < best:
            best, best_state = J, state_of(m)
    m.load_state_dict(best_state)
    return best, J_fixed


# ---- a capped joint L-BFGS -----------------------------------------------------------------------------------
def lbfgs_capped(m, zt, wt, fix=(), max_eval=80, tol=1e-3, tag="", log_every=20, on_iter=None):
    """Joint L-BFGS (strong Wolfe, as satellite_nn.lbfgs) over every parameter not named in `fix`, stopped after
    `max_eval` NLL + gradient evaluations.  Converged = the NLL moved by less than `tol` for 3 iterations, twice
    (one fresh-history restart in between).  Returns dict(nll, n_eval, converged, trace)."""
    params = [p for n, p in m.named_parameters() if n not in fix]
    nev, t0 = [0], time.time()

    def new():
        return torch.optim.LBFGS(params, max_iter=1, max_eval=30, history_size=30, line_search_fn="strong_wolfe")
    lb = new()

    def closure():
        nev[0] += 1
        lb.zero_grad()
        J = m.nll(zt, wt)
        J.backward()
        return J
    good, prev, quiet, restarted, conv, trace, it = state_of(m), None, 0, False, False, [], 0
    while nev[0] < max_eval:
        try:
            J = float(lb.step(closure).detach())
        except Exception as e:                        # noqa: BLE001
            log(f"  {tag} lbfgs stopped: {e}")
            m.load_state_dict(good)
            break
        with torch.no_grad():
            finite = math.isfinite(J) and all(bool(torch.isfinite(p).all()) for p in m.parameters())
        if not finite:
            log(f"  {tag} non-finite step, back to the last finite state")
            m.load_state_dict(good)
            break
        good = state_of(m)
        trace.append((nev[0], J))
        if on_iter is not None:
            on_iter(m, nev[0], J)
        if log_every and it % log_every == 0:
            log(f"  {tag} eval {nev[0]}: NLL {J:.3f}  A {m.A().item():.4f} h {m.h().item():.1f} [{time.time() - t0:.0f}s]")
        it += 1
        quiet = quiet + 1 if prev is not None and abs(prev - J) < tol else 0
        prev = J
        if quiet >= 3:
            if restarted:
                conv = True
                break
            restarted, quiet, lb = True, 0, new()
    with torch.no_grad():
        J = float(m.nll(zt, wt))
    return dict(nll=J, n_eval=nev[0], converged=conv, trace=trace, wall=time.time() - t0)


def fit_with_cov(m, zt, wt, max_iter=400):
    """satellite_nn's own fitter (lbfgs + finite-difference Hessian + Schur complement) on a ready Fit `m`
    (already at its start; no reset).  Returns a record like satellite_nn.fit_model's."""
    nev, t0 = [0], time.time()
    J = S.lbfgs(m, zt, wt, max_iter, counter=nev, reset=False)
    t1 = time.time()
    cov, info = S.fit_cov(m, zt, wt)
    info.update(n_eval=nev[0], wall_fit=t1 - t0, wall_hess=time.time() - t1)
    return dict(f0=m.f0, pot=m.pot, A=m.A().item(), h=m.h().item(), cov=cov, nll=J, state=state_of(m), info=info)


# ---- every Hessian-based error of a cached record -----------------------------------------------------------
def _sig(cov, rec):
    if cov is None or not np.all(np.isfinite(cov)) or cov[0, 0] <= 0 or cov[1, 1] <= 0:
        return float("nan"), float("nan"), float("nan")
    return (rec["A"] * math.sqrt(cov[0, 0]), rec["h"] * math.sqrt(cov[1, 1]),
            cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1]))


def nsigma(rec, cov):
    """Joint 2-dof n-sigma of the truth with the covariance `cov` of (ln A, ln h)."""
    from experiments.hop_hdm import chi2_to_sigma
    if cov is None or not np.all(np.isfinite(cov)):
        return float("nan")
    d = np.log([S.A_TRUE, S.H_TRUE]) - np.log([rec["A"], rec["h"]])
    try:
        c2 = float(d @ np.linalg.solve(cov, d))
    except np.linalg.LinAlgError:
        return float("nan")
    return float(chi2_to_sigma(c2, 2)) if c2 >= 0 else float("nan")


def sigma_variants(rec):
    """The errors of (rho_dm / 0.01, h) one can build from the cached Hessian info["H"] of a fit (optimiser units,
    parameter order = model.named_parameters(), (xA, xh) first):
      cond_all   everything else FIXED (1 / sqrt(H_ii) of the 2 x 2 block): a conditional error
      nn_fixed   the f0 parameters marginalised, the NN fixed (Schur complement without the NN rows) = cov_cond
      full       every parameter marginalised (Schur complement, pseudo-inverse on the positive directions) = cov
      reported   what the notebooks show: full if it exists, else cov_cond (flag "cond")."""
    info = rec.get("info") or {}
    Hm = info.get("H")
    out = dict(n_params=info.get("n_params"), n_flat=info.get("n_flat"), n_negative=info.get("n_negative"),
               newton_dec=info.get("newton_dec"))
    D2 = np.diag([S.SA, S.SH])
    covs = {"full": rec.get("cov")}
    if Hm is not None and np.all(np.isfinite(Hm)):
        names = []
        for n, p in S.fit_of(rec).named_parameters():
            names += [n] * p.numel()
        lam = np.linalg.eigvalsh(Hm)
        out.update(eig_min=float(lam.min()), eig_max=float(lam.max()))
        try:
            covs["cond_all"] = D2 @ np.linalg.inv(Hm[:2, :2]) @ D2
        except np.linalg.LinAlgError:
            covs["cond_all"] = None
        keep = [i for i, n in enumerate(names) if not n.startswith("nn.")]
        covs["nn_fixed"] = S.marginal_cov(Hm[np.ix_(keep, keep)])[0] if len(keep) < len(names) else rec.get("cov")
    full_ok = rec.get("cov") is not None and np.all(np.isfinite(rec["cov"]))
    covs["reported"] = rec.get("cov") if full_ok else rec.get("cov_cond")
    out["reported_kind"] = "full" if full_ok else ("cond" if rec.get("cov_cond") is not None else "none")
    for k, c in covs.items():
        sA, sh, co = _sig(c, rec)
        out.update({f"sigA_{k}": sA, f"sigh_{k}": sh, f"corr_{k}": co, f"nsig_{k}": nsigma(rec, c)})
    return out, covs
