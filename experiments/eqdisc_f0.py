"""Equilibrium-disc f0 with more than the Gaussian's 4 parameters: a free energy profile and a free
reference potential, NO penalty and no symmetry imposed beyond "f0 is an equilibrium disc".

    log f0(z, w) = -E / s^2 + th . phi(r) - log Z - log(s_z0 s_w0),       r = sqrt(2 E)
    E = v^2 / 2 + chi(u),   u = (z - m_z) / s_z0,   v = (w - m_w) / s_w0
    chi(u) = lam u^2 / 2 + sum_j a_j C_j(u),   chi'' = lam + sum_j a_j (B_j(u) - B_j(0))
    s = S_w / s_w0,   lam = (S_w / s_w0)^2 / (S_z / s_z0)^2,   S_w = s_w0 (s = 1) when K > 0

  * (s_z0, s_w0) = the sd of the stars the fit starts on: FIXED units (as in logspline_f0), so every spline
    sits at a fixed place in (z, w) and E is the energy in units of s_w0^2.  (A first version measured the
    splines in the fitted widths S_z, S_w: those can grow until the data sit in the edge splines, which then
    put a hard wall just outside the outermost star -- one fit did, 12 800 nats worse on new stars.)
  * f0 depends on (z, w) only through E: the energy in the reference potential s_w0^2 chi((z - m_z) / s_z0)
    of a disc moving with velocity m_w -- an equilibrium (Jeans) displaced by (m_z, m_w).  It is NOT the
    potential the stars are back-integrated in (then the data would be an equilibrium too, no spiral).
  * th = the ENERGY PROFILE g(E): K even cubic B-splines in r over [0, L_SPL] (convex in th: Newton).
    th = 0 is the isothermal (Gaussian) disc of dispersion S_w; any completely monotone mixture of
    isothermals -- the true f0 of the multi-width cases -- is a smooth th.  With K > 0 the splines carry
    the dispersion and S_w is fixed at s_w0: inside the spline box a change of S_w is a smooth th (the
    splines span r^2 there), so a free S_w would only set f0 beyond the box, where there are no stars --
    a flat direction along which the fit drifts (it did).
  * a = the SHAPE OF THE REFERENCE POTENTIAL: chi'' (its "density") = lam + n_psi cubic B-splines in u over
    [-L_PSI, L_PSI], each minus its value at u = 0 (chi''(0) = lam: the midplane frequency stays in S_w / S_z),
    integrated twice analytically (chi(0) = chi'(0) = 0: m_z is the potential minimum).  No symmetry in z.
  * Splines (either kind) expected to hold < N_MIN stars under the starting Gaussian are dropped: over an
    empty region the ML coefficient runs off to infinity.
  * (m_z, m_w, S_z, S_w) = the Gaussian's 4 numbers.  K = n_psi = 0 IS the 4-parameter Gaussian; with
    K > 0 the f0 has 3 + K + n_psi numbers (fewer if splines are dropped).

The fit: at fixed (A, h) the stars are back-integrated once and every f0 parameter p = (m_z, m_w, ln S_z,
ln S_w, a, th) is fitted by damped Newton with the exact (autograd) Hessian -- no integrator inside, so this
is cheap and converges quadratically.  (A, h) then minimise the PROFILE P(A, h) = min_p NLL (gradient = the
partial derivative at p*, envelope theorem) with cosh_dm.minimize_theta, whose FD Hessian of P is the
(ln A, ln h) Hessian marginalised over f0.
"""
import math
import os
import pickle
import time

import numpy as np
import torch

from experiments import cosh_dm as D
from experiments import satellite_nn as S
from experiments.logspline_f0 import bspl, true_nll

torch.set_default_dtype(torch.float64)

L_SPL = 5.5           # the energy-profile splines live in r < L_SPL
L_PSI = 5.0           # the reference-potential splines live in |u| < L_PSI
L_GRID = 8.0          # the normalisation grid [-L_GRID, L_GRID]^2 in (u, v) [s_z0, s_w0]
N_NODE = 201
N_MIN = 3             # keep a spline only if >= N_MIN stars are expected in its support
R_EPS = 1e-6          # r = sqrt(2 E + R_EPS): a finite gradient at E = 0 (phi is even in r)
SEEDS = (122, 3, 7)
# (K energy splines, n_psi potential splines): the 4p Gaussian, then the profile alone, then both
LADDER = ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (6, 0), (8, 0), (12, 0),
          (4, 2), (4, 4), (4, 8), (8, 4), (8, 8), (12, 8), (16, 0), (16, 16))


def _card(s, deg):
    """Cardinal B-spline of degree 3 (support [0, 4]) and its 1st / 2nd running integrals (deg = 3, 4, 5)
    at s, by truncated powers (clamped beyond the support, where the integrals are 1 and s - 2)."""
    c = (1.0, -4.0, 6.0, -4.0, 1.0)
    sc = torch.clamp(s, max=4.0)
    out = sum(ck * torch.clamp(sc - k, min=0.0) ** deg for k, ck in enumerate(c)) / math.factorial(deg)
    if deg == 4:
        out = torch.where(s >= 4.0, torch.ones_like(s), out)
    if deg == 5:
        out = torch.where(s >= 4.0, s - 2.0, out)
    return out


def psi_basis(u, n, L=L_PSI):
    """[n, len(u)] C_j(u): the double running integral of (B_j(u) - B_j(0)) with C_j(0) = C_j'(0) = 0, so
    chi'' gets + a_j (B_j - B_j(0)).  B_j = uniform cubic B-splines with knots -L + k d, d = 2 L / (n + 3)."""
    d = 2 * L / (n + 3)
    j = torch.arange(n, dtype=u.dtype)[:, None]
    s, s0 = (u[None, :] + L) / d - j, (torch.zeros(1) + L) / d - j
    B0, I10, I20 = _card(s0, 3), d * _card(s0, 4), d * d * _card(s0, 5)
    return d * d * _card(s, 5) - I20 - u[None, :] * I10 - 0.5 * B0 * u[None, :] ** 2


class EqDiscF0:
    """The equilibrium-disc f0 (module docstring).  p = [m_z, m_w (in s_z0, s_w0), ln S_z / s_z0,
    ln S_w / s_w0 (K = 0 only), a (kept potential splines), th (kept energy splines)]; `ref` = (m_z, s_z0,
    m_w, s_w0) of the stars it starts on."""

    def __init__(self, K, n_psi, ref, N=20000):
        self.K, self.n_psi, self.N = int(K), int(n_psi), int(N)
        self.ref = torch.as_tensor(np.asarray(ref, float))
        g = torch.linspace(-L_GRID, L_GRID, N_NODE)
        U, V = torch.meshgrid(g, g, indexing="ij")
        self.U, self.V = U.reshape(-1), V.reshape(-1)
        self.log_dA = 2 * math.log(float(g[1] - g[0])) + math.log(float(self.ref[1] * self.ref[3]))
        x = torch.linspace(0.0, L_GRID, 4001)                    # expected stars per spline, unit-Gaussian start
        self.keep = []
        if self.K:
            cnt = N * (self._phi_all(x) * x * torch.exp(-0.5 * x ** 2)).sum(1) * float(x[1] - x[0])
            self.keep = [k for k in range(self.K) if cnt[k] >= N_MIN]
        self.keep_psi = []
        if self.n_psi:
            d = 2 * L_PSI / (self.n_psi + 3)
            xs = torch.linspace(-L_GRID, L_GRID, 8001)
            B = _card((xs[None, :] + L_PSI) / d - torch.arange(self.n_psi, dtype=xs.dtype)[:, None], 3)
            cnt = N * (B * torch.exp(-0.5 * xs ** 2)).sum(1) * float(xs[1] - xs[0]) / math.sqrt(2 * math.pi)
            self.keep_psi = [j for j in range(self.n_psi) if cnt[j] >= N_MIN]
        self.n_a, self.n_th = len(self.keep_psi), len(self.keep)
        self.Cg = self.psi(self.U) if self.n_a else None                     # [n_a, grid] (fixed u grid)
        self.i_a = 3 + (self.K == 0)                                          # ln S_w is free only for K = 0
        self.n_y = self.i_a + self.n_a
        self.n_p = self.n_y + self.n_th

    def _phi_all(self, r):
        """[K, len(r)] even splines B_k(r) + B_{2K-1-k}(r) on [-L_SPL, L_SPL] (2K uniform cubic B-splines)."""
        b = bspl(r, 2 * self.K, L_SPL)
        return b[:self.K] + b.flip(0)[:self.K]

    def phi(self, r):
        return self._phi_all(r)[self.keep].T                                  # [len(r), n_th]

    def psi(self, u):
        return psi_basis(u, self.n_psi)[self.keep_psi]                        # [n_a, len(u)]

    def split(self, p):
        """m_z, m_w, S_z, S_w, a, th."""
        rz, sz, rw, sw = self.ref
        return (rz + sz * p[0], rw + sw * p[1], sz * torch.exp(p[2]), sw * torch.exp(self._lsw(p)),
                p[self.i_a:self.n_y], p[self.n_y:])

    def _lsw(self, p):
        return p[3] if self.K == 0 else p.new_zeros(())

    def uv(self, p, z, w):
        rz, sz, rw, sw = self.ref
        return (z - rz) / sz - p[0], (w - rw) / sw - p[1]

    def energy(self, p, u, v, C=None):
        """E [s_w0^2] at (u, v) [s_z0, s_w0 from (m_z, m_w)]."""
        chi = 0.5 * torch.exp(2 * (self._lsw(p) - p[2])) * u ** 2
        if self.n_a:
            chi = chi + p[self.i_a:self.n_y] @ (self.psi(u) if C is None else C)
        return 0.5 * v ** 2 + chi

    def _logf(self, p, E):
        """Unnormalised log density in (u, v): -E / s^2 + th . phi(r)."""
        out = -E * torch.exp(-2 * self._lsw(p))
        if self.n_th:
            r = torch.sqrt(2 * torch.clamp(E, min=0.0) + R_EPS)
            out = out + self.phi(r) @ p[self.n_y:]
        return out

    def log_norm(self, p):
        return torch.logsumexp(self._logf(p, self.energy(p, self.U, self.V, self.Cg)), 0) + self.log_dA

    def log_prob(self, p, z, w):
        return self._logf(p, self.energy(p, *self.uv(p, z, w))) - self.log_norm(p)

    def nll(self, p, z, w):
        return -self._logf(p, self.energy(p, *self.uv(p, z, w))).sum() + z.numel() * self.log_norm(p)

    def ref_potential(self, p, z):
        """The reference potential psi(z) [(km/s)^2] the fitted f0 is an equilibrium of."""
        u, _ = self.uv(p, z, z)
        return self.ref[3] ** 2 * self.energy(p, u, torch.zeros_like(u))

    def p0(self):
        return torch.zeros(self.n_p)

    def grid_density(self, p):
        """(z, w, q) of the normalisation grid: q = probability of each node (sums to 1)."""
        mz, mw, _, _, _, _ = self.split(p)
        E = self.energy(p, self.U, self.V, self.Cg)
        return mz + self.ref[1] * self.U, mw + self.ref[3] * self.V, torch.softmax(self._logf(p, E), 0)

    def shape(self, p):
        """(m_z, m_w, rms s_z, rms s_w, excess kurtosis z, w) of f0 (differentiable in p)."""
        z, w, q = self.grid_density(p)
        out = []
        for x in (z, w):
            m = q @ x
            c2, c4 = q @ (x - m) ** 2, q @ (x - m) ** 4
            out.append((m, c2.sqrt(), c4 / c2 ** 2 - 3))
        return torch.stack([out[0][0], out[1][0], out[0][1], out[1][1], out[0][2], out[1][2]])

    def kl_true(self, p):
        """N x KL(true f0 || fitted f0) [nats for the N stars], by quadrature on the true f0's own grid
        (the expected value for a correct model with k free f0 numbers is ~ k / 2)."""
        with torch.no_grad():
            sz, sw = max(s for _, s in S.MIX) / S.C.NU, max(s for _, s in S.MIX)
            g = torch.linspace(-9.0, 9.0, 361)
            Z, W = torch.meshgrid(g * sz, S.MU_W + g * sw, indexing="ij")
            Z, W = Z.reshape(-1), W.reshape(-1)
            lt = S.true_logf0(Z, W)
            pt = torch.exp(lt) * float(g[1] - g[0]) ** 2 * sz * sw
            return float(self.N * (pt * (lt - self.log_prob(p, Z, W))).sum() / pt.sum())


def newton_p(f0, z, w, p, n_iter=200, tol=1e-12, log=None):
    """Every f0 parameter at the fixed cloud (z, w): damped Newton (Levenberg-Marquardt + backtracking)
    with the exact autograd Hessian, from p.  Returns (p*, NLL, decrement g H^-1 g, H)."""
    z, w = z.detach(), w.detach()

    def J(q):
        return f0.nll(q, z, w)

    def fgH(q):
        q = q.detach().clone().requires_grad_(True)
        Jq = J(q)
        g, = torch.autograd.grad(Jq, q, create_graph=True)
        H = torch.stack([torch.autograd.grad(g[i], q, retain_graph=True)[0] for i in range(len(q))])
        return float(Jq.detach()), g.detach(), 0.5 * (H + H.T).detach()
    p = p.detach().clone()
    f, g, H = fgH(p)
    lam, dec, I = 0.0, float("inf"), torch.eye(len(p))
    for it in range(n_iter):
        d0 = 1e-9 * max(float(torch.diagonal(H).abs().max()), 1.0)
        moved = done = False
        for _ in range(40):
            L, info = torch.linalg.cholesky_ex(H + lam * I)
            if int(info) != 0:                       # not positive definite: damp more
                lam = max(10 * lam, d0)
                continue
            step = torch.cholesky_solve(-g[:, None], L)[:, 0]
            dec = float(-g @ step)
            if lam == 0.0 and dec < tol:
                done = True
                break
            pn = p + step
            with torch.no_grad():
                fn = float(J(pn))
            if math.isfinite(fn) and fn <= f:
                p, moved = pn, True
                f, g, H = fgH(p)
                lam = 0.0 if lam <= d0 else lam / 10
                break
            lam = max(10 * lam, d0)
        if done or not moved:
            break
        if log and it % 10 == 0:
            log(f"      newton it {it}: NLL {f:.4f} dec {dec:.2e} lam {lam:.1e}")
    try:
        L = torch.linalg.cholesky(H)
        dec = float(g @ torch.cholesky_solve(g[:, None], L)[:, 0])
    except Exception:  # noqa: BLE001
        dec = float("inf")
    return p, f, dec, H


def profile_nll(zt, wt, f0, state):
    """Torch P(ln A, ln h) = min_p NLL: the back-integrated cloud, p* by newton_p from the last p*
    (state["p"]), then the NLL at p* (its gradient in (ln A, ln h) = dP: envelope theorem)."""
    def nll(x):
        zb, wb = S.backint(zt, wt, torch.exp(x[0]), torch.exp(x[1]))
        p, f, dec, _ = newton_p(f0, zb, wb, state["p"])
        state["p"], state["dec"] = p, dec
        return f0.nll(p, zb, wb)
    return nll


def full_hessian(zt, wt, f0, x, p, Hp, eps=1e-5):
    """Hessian of the NLL in (ln A, ln h, p): the p block exact (newton_p), the (ln A, ln h) columns by
    central differences of the autograd gradient (p fixed)."""
    def grad(xx):
        t = torch.tensor(xx, requires_grad=True)
        q = p.detach().clone().requires_grad_(True)
        zb, wb = S.backint(zt, wt, torch.exp(t[0]), torch.exp(t[1]))
        f0.nll(q, zb, wb).backward()
        return np.concatenate([t.grad.numpy(), q.grad.numpy()])
    n = len(p)
    H = np.zeros((2 + n, 2 + n))
    H[2:, 2:] = Hp.numpy()
    for j in range(2):
        dx = np.zeros(2); dx[j] = eps
        H[:, j] = (grad(x + dx) - grad(x - dx)) / (2 * eps)
    H[:2, 2:] = H[2:, :2].T
    return 0.5 * (H + H.T)


def shape_sigma(f0, p, H, rel_cut=1e-12):
    """sd of the 6 shape numbers (delta method, every parameter marginalised), the full (ln A, ln h)
    covariance from H, and the number of flat directions dropped."""
    lam, V = np.linalg.eigh(H)
    keep = lam > rel_cut * lam.max()
    C = (V[:, keep] / lam[keep]) @ V[:, keep].T
    Jac = torch.autograd.functional.jacobian(lambda q: f0.shape(q), p.detach().clone()).numpy()
    return np.sqrt(np.einsum("ij,jk,ik->i", Jac, C[2:, 2:], Jac)), C[:2, :2], int((~keep).sum())


def rec_logf0(rec):
    """Torch log f0(z, w) of a fit record (satellite_nn.rec_logf0 dispatches here)."""
    f0, p = EqDiscF0(rec["K"], rec["n_psi"], rec["ref"], rec["N"]), torch.as_tensor(rec["p"])
    return lambda z, w: f0.log_prob(p, z, w)


def nll_frozen(rec, z, w):
    """NLL of the frozen fit (its A, h, p) on the stars (z, w)."""
    f0 = EqDiscF0(rec["K"], rec["n_psi"], rec["ref"], rec["N"])
    with torch.no_grad():
        zb, wb = S.backint(torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float)),
                           torch.tensor(rec["A"]), torch.tensor(rec["h"]))
        return -float(f0.log_prob(torch.as_tensor(rec["p"]), zb, wb).sum())


def fit(z, w, K, n_psi, start=(S.A_TRUE, S.H_TRUE), p_start=None, log=print):
    """Equilibrium-disc f0 (K energy splines, n_psi potential splines) + static potential (A, h).  The f0
    starts as the Gaussian of the cloud back-integrated at `start` (or at p_start: a smaller rung's p*,
    zero-padded).  Returns a fit record."""
    t0 = time.time()
    zt, wt = torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float))
    with torch.no_grad():
        zb, wb = S.backint(zt, wt, torch.tensor(float(start[0])), torch.tensor(float(start[1])))
    ref = (float(zb.mean()), float(zb.std()), float(wb.mean()), float(wb.std()))
    f0 = EqDiscF0(K, n_psi, ref, len(z))
    state = dict(p=f0.p0() if p_start is None else torch.as_tensor(p_start))
    p, f, dec, _ = newton_p(f0, zb, wb, state["p"])                  # the f0 at the start potential
    state["p"] = p
    nev = [0]
    prof = profile_nll(zt, wt, f0, state)

    def counted(x):
        nev[0] += 1
        return prof(x)
    x, J, cov, dec_x = D.minimize_theta(counted, np.log(start), S._TH_BOUNDS, scale=(0.01, 0.01))
    with torch.no_grad():
        zb, wb = S.backint(zt, wt, torch.tensor(math.exp(x[0])), torch.tensor(math.exp(x[1])))
    p, J, dec_p, Hp = newton_p(f0, zb, wb, state["p"])
    t1 = time.time()
    H = full_hessian(zt, wt, f0, x, p, Hp)
    ssd, cov_full, n_flat = shape_sigma(f0, p, H)
    mz, mw, sz, sw, a, th = (v.detach().numpy() for v in f0.split(p))
    rec = dict(f0=f"EQ{K}" + (f"+psi{n_psi}" if n_psi else ""), pot="static", K=K, n_psi=n_psi, n_th=f0.n_th, n_a=f0.n_a,
               ref=ref, N=len(z), A=math.exp(x[0]), h=math.exp(x[1]), cov=cov, cov_full=cov_full, nll=J,
               p=p.detach().numpy().copy(), n_f0=f0.n_p, n_params=2 + f0.n_p, gauss4=(float(mz), float(sz),
               float(mw), float(sw)), a=a.copy(), th=th.copy(), shape=f0.shape(p).detach().numpy(),
               shape_sd=ssd, n_flat=n_flat, newton_dec=dec_x, newton_dec_f0=dec_p, kl_true=f0.kl_true(p),
               n_eval=nev[0], wall_fit=t1 - t0, wall=time.time() - t0, start=tuple(start))
    log(f"  {rec['f0']} ({rec['n_f0']} f0 params): A = {rec['A']:.5f} +- {rec['A'] * math.sqrt(cov[0, 0]):.5f}, "
        f"h = {rec['h']:.2f} +- {rec['h'] * math.sqrt(cov[1, 1]):.2f}, NLL {J:.2f}, N KL(true|fit) "
        f"{rec['kl_true']:.1f}, dec {dec_x:.1e}/{dec_p:.1e}, {nev[0]} evals, {t1 - t0:.0f}s + hess "
        f"{time.time() - t1:.0f}s", flush=True)
    return rec


# ---- the ladder on the 3 data sets ---------------------------------------------------------------
def _path(tag, seed, K, n_psi):
    return f"results/{tag}_s{seed}_K{K}_p{n_psi}.pkl"


def _job(job):
    seed, rungs, tag = job
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    st = pickle.load(open(f"results/W2NN_steps_s{seed}_static.pkl", "rb"))
    z, w = st["z_obs"], st["w_obs"]
    g = next(r for r in st["fits"] if r["f0"] == "gauss")          # the blind start: the Gaussian fit
    t_nll = true_nll(z, w)
    sets = [S.make_data(len(z), seed=s) for s in S.HELDOUT_SEEDS]
    t_sets = [true_nll(*zw) for zw in sets]
    out = []
    for K, n_psi in rungs:
        path = _path(tag, seed, K, n_psi)
        if os.path.exists(path):
            out.append(pickle.load(open(path, "rb")))
            continue
        rec = fit(z, w, K, n_psi, start=(g["A"], g["h"]), log=lambda s, **k: print(f"[s{seed}] {s}", flush=True))
        rec["seed"] = seed
        rec["nll_vs_truth"] = rec["nll"] - t_nll
        rec["heldout"] = np.array([nll_frozen(rec, *zw) - t for zw, t in zip(sets, t_sets)])
        print(f"[s{seed}] {rec['f0']}: NLL - truth {rec['nll_vs_truth']:.2f}, new stars "
              f"{np.round(rec['heldout'], 1)}, {rec['wall'] / 60:.1f} min", flush=True)
        pickle.dump(rec, open(path, "wb"))
        out.append(rec)
    return out


def run(seeds=SEEDS, ladder=LADDER, workers=3, tag="W2EQ2"):
    """Every (seed, rung) fit, one worker per data set (results/<tag>_s<seed>_K<K>_p<n_psi>.pkl, cached)."""
    from multiprocessing import get_context
    jobs = [(s, ladder, tag) for s in seeds]
    with get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        pool.map(_job, jobs, chunksize=1)
    return {(s, K, n): pickle.load(open(_path(tag, s, K, n), "rb")) for s in seeds for K, n in ladder}
