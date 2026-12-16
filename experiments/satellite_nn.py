"""Double-Gaussian f0 kicked by a passing satellite: the static potential (A, h)
fitted alone, and together with a time-dependent neural-network potential.

THE MOCK (one population, one perturbation, everything analytic):

  t = 0        f0(z, w) = N(z; 0, sigma_z) N(w; 0, sigma_w), sigma_w = 20 km/s,
               sigma_z = sigma_w / nu = 259 pc (the "double Gaussian" of
               NF_hdm_fit__gaussian_cosh_dm).
  t = T_SAT    a satellite passes.  Its pull is the same on every star of the
               column (distance >> 1 kpc): a uniform vertical acceleration, a
               Gaussian pulse of width TAU_SAT in time whose integral is the kick
                   a(t) = KICK / (sqrt(2 pi) TAU) exp(-(t - T_SAT)^2 / 2 TAU^2),
                   int a dt = KICK = -4 km/s,
               i.e. the perturbing potential Phi_sat(z, t) = -a(t) z.
  t = T_OBS    the snapshot: the kicked (displaced) part of f has wound into a
               ONE-armed spiral (Antoja et al. 2018).

  The static potential is the cosh-DM model of experiments/cosh_dm.py multiplied
  by an overall scale A:
      Phi_0(z; A, h) = A [ baryons(z) + 4 pi G rho_dm h^2 (cosh(z/h) - 1) ],
  truth A = 1, h = 250 pc, rho_dm = 0.01 Msun/pc^3 (fixed, not fitted).

THE FITS: data -> back-integration to t = 0 in the model potential -> f0 model
(Liouville: log L = sum log f0(B(z_i, w_i))).  Free: A, h, the f0 parameters,
and in the "+NN" fits a time-dependent potential

      Phi_NN(z, t) = cap * tanh(S(z, t)),
      S(z, t) = s(z, t) - s(0, t) - <s(z, .) - s(0, .)>_t ,
      s(z, t) = sum_j v_j tanh(a_j z/Z + b_j t/T + c_j)      (one hidden layer)

  * |Phi_NN| < cap everywhere: cap = ALPHA x the fit's own static Phi_0 at the
    edge of the data (|z| = Z_EDGE), with ALPHA = max |Phi_sat| / Phi_0(Z_EDGE)
    of the truth.  So the NN can be as strong as the satellite and not more.
  * S(0, t) = 0 (potentials are defined up to a function of t) and the time
    average over [0, T_OBS] is removed: a static potential is not
    time-dependent, so the NN cannot impersonate a change of (A, h).
  * a single hidden unit gives (for small z) a uniform force times a bump in time
    of width ~ 1/b_j, which is what a passing satellite does; the first layer is
    initialised as steps spread over [0, T] with widths ~ 3-50 Myr, the output
    layer at zero (the "+NN" fit starts exactly at the static fit).
  * evaluated on a z grid (Z_EDGE / 80 spacing) at every integrator time, the
    force linearly interpolated to the stars (memory as for the static
    integrator; force held constant beyond |z| = Z_EDGE).
  * since 2026-11-24 the weights are bounded (NN_BOUNDS: |a| <= 40, |b| <= T / 2.5 Myr,
    |v| <= 3 through m tanh(x / m)), so no feature of Phi_NN is narrower than 30 pc in z or
    2.5 Myr in t -- what the grid and the 0.5 Myr integrator can represent.  Fits made
    before carry nn_bounds = None in their record and are rebuilt unbounded.

THE CASE (environment variable SNN_CASE, read at import, so spawned workers inherit it):
  "satellite"  (default) the mock above.
  "static"     the same f0, NO satellite: the potential of the data is time-independent.
  "shifted"    f0 with mean w = -4 km/s (N(w; -4, 20)), no satellite: the offset winds up
               from t = 0 in the static potential.
  "w2", "w3"   like "shifted" (mean w = -4 km/s, no satellite: a one-armed snail), but f0 = a
               mixture of 2 / 3 Gaussians with widths s_w = 15, 20 / 12, 17, 22 km/s (equal
               weights), each an equilibrium of the HARMONIC potential NU^2 z^2 / 2 (s_z = s_w / NU),
               not of the true one; the true f0 family is then "mix" (MixF0: K Gaussians, one mean,
               fitted jointly with A and h).
  "w10_20", "w5_15", "w5_20"   like "w2" with widths 10 + 20 / 5 + 15 / 5 + 20 km/s (s_z = s_w / NU =
               65 - 259 pc): how far apart the two widths can be.  (Wider pairs, 15 + 30 / 45 / 60, put the wide
               population's tail inside the steep cosh wall at 1.5 - 3 kpc: stars at 0.2 - 6 x 10^3 km/s that the
               0.5 Myr back-integration cannot follow even at the true potential -- dropped 2026-11-15.)
  "iso"        one ISOTHERMAL population in the TRUE potential, f0 ~ exp(-[(w + 4)^2 / 2 + Phi_0(z)] / ISO_S^2)
               (ISO_S = 20 km/s): a steady state of the true potential (non-Gaussian in z), kicked by
               -4 km/s at t = 0, so the snail comes from the kick alone.  True f0 family "iso".
  Without the satellite the NN cap is LOCAL: |Phi_NN(z, t)| < ALPHA Phi_0(z; A, h) with
  ALPHA = 0.10 at every z and t (10 % of the fit's own static potential), and the reference
  model (ref_fitter, TRUTH_REC) is the static one.

MEASUREMENT ERRORS (environment variable SNN_ERRORS = 1, read at import; 2026-11-19).  Two changes at once:
  * the dark-matter layer is a sech^2 sheet, Phi_dm = 4 pi G rho_dm h^2 ln cosh(z/h) (cosh_dm.DM_FORM =
    "lncosh"; the midplane density rho_dm is unchanged, so nu is unchanged), h_dm still free (H_BOUNDS wider);
  * the snapshot is OBSERVED with Gaia-DR3-like errors (experiments/gaia_errors.py): make_data returns
    (z_obs, w_obs, info) with info["S"] the per-star covariance [var z, var w, cov zw], and every fit
    maximises the likelihood of the OBSERVED stars,
        p_i = int f0(B(x)) N(x_i - x; Sigma_i) d^2x = sum_q w_q f0(B(x_i + L_i xi_q)),
    a CUB-node cubature in observed space, every node back-integrated exactly (see "the convolved
    likelihood" below; the linearised transport of the error through the tangent map J = dB/dx, kept as
    backint(tangent=True) / transport_cov for diagnostics, fails because 800 Myr of phase mixing bends the
    error cloud into an arc).  The "gauss" closed form (gauss_nll) ignores the errors and is only a START in
    this mode (the true family of the one-Gaussian cases is then "mix" with K = 1).  Caches get the PREFIX
    suffix "E" (satellite_steps.PREFIX).
"""
import math
import os
import pickle
import time

import numpy as np
import torch

from experiments import common as C
from experiments import cosh_dm as D
from experiments.common import DT_STEP

A_TRUE = 1.0
H_TRUE = 250.0
RHO_DM = D.RHO_TRUE           # 0.01 Msun/pc^3, the true dark-matter density
SCALE = "rho"                 # what the free scale A multiplies: "rho" = the dark-matter density ONLY,
                              # rho_dm = A RHO_DM with the baryons fixed (since 2026-11-11);  "all" = the whole
                              # static potential (the model of every results/SNN_* cache made before that)
T_SAT = 300.0                 # satellite passage [Myr after t = 0]
TAU_SAT = 5.0                 # width (sigma) of the pulse [Myr]
KICK = -4.0                   # int a dt [km/s]
T_OBS = 800.0                 # the snapshot [Myr after t = 0] = 500 Myr after the kick
Z_EDGE = 1200.0               # edge of the data [pc]; every star has |z| < Z_EDGE
SIGMA_Z, SIGMA_W = C.Z0_SIGMA, C.W0_SIGMA
ERRORS = os.environ.get("SNN_ERRORS", "0") == "1"      # measurement errors + ln cosh DM (module docstring)
if ERRORS:
    D.DM_FORM = "lncosh"
HALO_CONST = os.environ.get("SNN_DM", "") == "const"   # the standard halo: a constant dark-matter density over the
if HALO_CONST:                                         # stars' heights, Phi_dm = 2 pi G rho_dm z^2; h_dm does not exist
    assert ERRORS, "SNN_DM=const is implemented with SNN_ERRORS=1"
    D.DM_FORM = "const"
CKPT = int(os.environ.get("SNN_CKPT", "200" if ERRORS else "0"))   # steps per autograd checkpoint segment of the
                                                       # back-integration (0 = none; the cubature needs it: 5x the points)
A_BOUNDS = (0.05, 10.0)        # of A = rho_dm / RHO_DM (SCALE "rho")
H_BOUNDS = (50.0, 2000.0) if ERRORS else D.H_BOUNDS    # (150, 800) for the cosh layer (stiff below 150 pc)
N_GRID = 161                  # z nodes of the NN potential over [-Z_EDGE, Z_EDGE]
N_HIDDEN = 24                 # hidden units of the NN potential (4 params each)
# Smooth bounds on the NN's weights (2026-11-24): |a| <= A_MAX, |b| <= B_MAX, |v| <= V_MAX through x -> m tanh(x / m),
# so that no feature of Phi_NN is sharper than the model can represent: a tanh unit at least Z_EDGE / A_MAX = 30 pc
# (two grid cells) wide in z and T_OBS / B_MAX = 2.5 Myr (five integrator steps; the satellite's pulse has
# tau = 5 Myr) wide in t, and an output switch tanh(S) no sharper than the units themselves (|S| <= 2 V_MAX per unit).
# Without them the true-family "+NN" fits of the measurement-error notebooks ran to a = 1e2-1e6, b = 1e3-1e7,
# v up to 2e3: a potential switching within a fraction of an integrator step (|dPhi_NN/dt| up to 900 (km/s)^2/Myr
# against 1-5 for the flows' NN), where the likelihood is not smooth, the L-BFGS stops at a non-stationary
# point and the finite-difference Hessian has eigenvalues of -6e5 (hence "no sigma" / "41 sigma*").
# The record of a fit keeps its bounds ("nn_bounds"; None = unbounded, every fit before 2026-11-24), so old
# fits are rebuilt exactly.  SNN_NN_BOUNDS=0 switches the bounds off for new fits.
NN_BOUNDS = None if os.environ.get("SNN_NN_BOUNDS", "1") == "0" else (40.0, T_OBS / 2.5, 3.0)
LADDER = (4, 8, 16, 32)
MAX_WORKERS = 3
_MY = D._MY
CASE = os.environ.get("SNN_CASE", "satellite")      # module docstring
assert CASE in ("satellite", "static", "shifted", "w2", "w3", "w10_20", "w5_15", "w5_20", "iso"), CASE
SAT_IN_DATA = CASE == "satellite"
MU_W = 0.0 if CASE in ("satellite", "static") else -4.0    # mean w of f0 [km/s]
# f0 = sum_k p_k N(z; 0, s_k / NU) N(w; MU_W, s_k): (p_k, s_k [km/s]); every component near equilibrium
MIX = {"w2": ((0.5, 15.0), (0.5, 20.0)),
       "w3": ((1 / 3, 12.0), (1 / 3, 17.0), (1 / 3, 22.0)),
       "w10_20": ((0.5, 10.0), (0.5, 20.0)), "w5_15": ((0.5, 5.0), (0.5, 15.0)),
       "w5_20": ((0.5, 5.0), (0.5, 20.0))}.get(CASE, ((1.0, SIGMA_W),))
K_TRUE = len(MIX)
ISO_S = 20.0                  # the isothermal's velocity dispersion [km/s] (case "iso")
TRUE_F0 = "iso" if CASE == "iso" else ("gauss" if K_TRUE == 1 and not ERRORS else "mix")  # the true model's f0 family


# ---- potential ---------------------------------------------------------------
def _rho(A):
    """The dark-matter density of scale A."""
    return A * RHO_DM if SCALE == "rho" else RHO_DM


def _amp(A):
    """The factor on the whole static potential."""
    return 1.0 if SCALE == "rho" else A


def phi_static(z, A=A_TRUE, h=H_TRUE):
    """Phi_0(z; A, h) [(km/s)^2] (numpy): baryons + the DM layer of density rho_dm = A RHO_DM."""
    return _amp(A) * D.potential(z, h, _rho(A))


def phi_baryons(z):
    """The baryons' potential [(km/s)^2] (numpy; fixed in every fit): sum_i 4 pi G rho_i h_i^2 ln cosh(z/h_i)."""
    z = np.asarray(z, dtype=float)
    return sum(D._G4 * r * hh ** 2 * np.log(np.cosh(z / hh)) for r, hh in D._BARYONS)


def _dm_phi(zz, A, h, lib):
    """The dark-matter layer's potential in the module's form (cosh_dm.DM_FORM), numpy or torch."""
    if D.DM_FORM == "const":
        return 0.5 * D._G4 * _rho(A) * zz ** 2
    if D.DM_FORM == "lncosh":
        return D._G4 * _rho(A) * h ** 2 * lib.log(lib.cosh(zz / h))
    return D._G4 * _rho(A) * h ** 2 * (lib.cosh(zz / h) - 1.0)


def phi_dm(z, A=A_TRUE, h=H_TRUE):
    """The dark-matter part of Phi_0(z; A, h) [(km/s)^2] (numpy): 4 pi G rho_dm h^2 [cosh(z/h) - 1], or
    4 pi G rho_dm h^2 ln cosh(z/h) with SNN_ERRORS."""
    return _amp(A) * _dm_phi(np.asarray(z, dtype=float), A, h, np)


def phi_dm_lncosh(z, A=A_TRUE, h=H_TRUE):
    """The same rho_dm, h in the sech^2 sheet's form 4 pi G rho_dm h^2 ln cosh(z/h) [(km/s)^2] (numpy)."""
    return _amp(A) * D._G4 * _rho(A) * h ** 2 * np.log(np.cosh(np.asarray(z, dtype=float) / h))


def dphi_static(z, A, h, lib=np):
    return _amp(A) * D.dphi_dz(z, h, _rho(A), lib)


def _phi0_edge_t(A, h):
    """Phi_0(Z_EDGE; A, h) as a torch expression (the cap scales with it)."""
    out = _dm_phi(torch.tensor(Z_EDGE, dtype=torch.float64), A, h, torch)
    for r, hh in D._BARYONS:
        out = out + D._G4 * r * hh ** 2 * math.log(math.cosh(Z_EDGE / hh))
    return _amp(A) * out


def _phi0_t(z, A, h):
    """Phi_0(z; A, h) at the torch points z (the local cap)."""
    out = _dm_phi(z, A, h, torch)
    for r, hh in D._BARYONS:
        out = out + D._G4 * r * hh ** 2 * torch.log(torch.cosh(z / hh))
    return _amp(A) * out


def sat_accel(t_myr, kick=None, t_sat=None, tau=None):
    """The satellite's vertical acceleration a(t) [(km/s) per internal time unit],
    the same for every star; int a dt = kick (defaults: the module's KICK, T_SAT, TAU_SAT)."""
    kick = KICK if kick is None else kick
    t_sat = T_SAT if t_sat is None else t_sat
    tau = TAU_SAT if tau is None else tau
    return kick / (math.sqrt(2 * math.pi) * tau * _MY) * np.exp(-0.5 * ((np.asarray(t_myr) - t_sat) / tau) ** 2)


def phi_sat(z, t_myr):
    """Phi_sat(z, t) = -a(t) z [(km/s)^2]."""
    return -sat_accel(t_myr) * np.asarray(z)


if SAT_IN_DATA:
    ALPHA = float(np.abs(sat_accel(T_SAT)) * Z_EDGE / phi_static(Z_EDGE))   # max|Phi_sat| / Phi_0(edge)
    NN_CAP = "edge"           # |Phi_NN| < ALPHA Phi_0(Z_EDGE) everywhere
else:
    ALPHA = 0.10
    NN_CAP = "local"          # |Phi_NN(z, t)| < ALPHA Phi_0(z) at every z and t


# ---- the simulation ------------------------------------------------------------
def initial_draw(N, seed):
    """The N stars (z, w) of data set `seed` at t = 0, drawn from the true f0 (one Gaussian: the
    original draw order, so the caches of the one-Gaussian cases stay valid)."""
    rng = np.random.default_rng(seed)
    if CASE == "iso":                              # z from exp(-Phi_0 / s^2) (inverse CDF), w Gaussian
        zg = np.linspace(-6000.0, 6000.0, 240001)
        cdf = np.cumsum(np.exp(-phi_static(zg) / ISO_S ** 2))
        z = np.interp(rng.random(N) * cdf[-1], cdf, zg)
        return z, rng.normal(MU_W, ISO_S, N)
    if K_TRUE == 1:
        z = rng.normal(0.0, SIGMA_Z, N)
        return z, rng.normal(MU_W, SIGMA_W, N)
    p, s = np.array(MIX).T
    k = rng.choice(K_TRUE, N, p=p)
    return rng.normal(0.0, s[k] / C.NU), rng.normal(MU_W, s[k])


def make_data(N=20000, seed=3, t_obs=None, kick=None, dt=0.05, snaps=(), errors=None):
    """N stars from the true f0 (initial_draw), evolved in the true potential with the satellite
    pulse if the case has one (KDK leapfrog, dt Myr).  Returns (z, w) at t_obs, and also a dict
    {t: (z, w)} if `snaps` (times in Myr) are given.  With `errors` (default: the module's ERRORS) the
    snapshot is observed with Gaia-like errors (gaia_errors.observe, its own seed): returns
    (z_obs, w_obs, info[, snaps]), info["S"] the per-star covariance; the t_obs snapshot in `snaps` is
    the observed one too."""
    t_obs = T_OBS if t_obs is None else t_obs
    errors = ERRORS if errors is None else errors
    kick = (KICK if SAT_IN_DATA else 0.0) if kick is None else kick
    z, w = initial_draw(N, seed)
    n = int(round(t_obs / dt))
    hs = t_obs / n * _MY
    want = {int(round(t / (t_obs / n))): t for t in snaps}
    out = {0.0: (z.copy(), w.copy())} if 0 in want else {}

    def acc(z, i):
        return -dphi_static(z, A_TRUE, H_TRUE) + sat_accel(i * t_obs / n, kick)
    w = w + 0.5 * hs * acc(z, 0)
    for i in range(1, n + 1):
        z = z + hs * w
        a = acc(z, i)
        if i in want:            # synchronise w for the snapshot
            out[want[i]] = (z.copy(), w + 0.5 * hs * a)
        w = w + (hs if i < n else 0.5 * hs) * a
    if errors:
        from experiments import gaia_errors as GE
        z, w, info = GE.observe(z, w, np.random.default_rng(10_000_000 + seed))
        if t_obs in out:
            out[t_obs] = (z, w)
        return (z, w, info, out) if snaps else (z, w, info)
    return (z, w, out) if snaps else (z, w)


def cov_of(S):
    """The (N, 3) per-star covariance [var z, var w, cov zw] as a torch tensor, from make_data's info dict
    or the array itself (None stays None)."""
    if S is None:
        return None
    S = S["S"] if isinstance(S, dict) else S
    return torch.as_tensor(np.asarray(S, float))


def data(N, seed):
    """Module-level data generator (for spawned workers)."""
    return make_data(N=N, seed=seed)


def true_logf0(z, w):
    """Torch log f0 of the true f0: the double Gaussian, the mixture MIX, or the isothermal."""
    if CASE == "iso":
        return -(0.5 * (w - MU_W) ** 2 + _phi0_t(z, A_TRUE, H_TRUE)) / ISO_S ** 2 - _ISO_LOGZ
    if K_TRUE == 1:
        return (-0.5 * (z / SIGMA_Z) ** 2 - 0.5 * ((w - MU_W) / SIGMA_W) ** 2
                - math.log(2 * math.pi * SIGMA_Z * SIGMA_W))
    return torch.logsumexp(torch.stack([math.log(p) - 0.5 * (z * C.NU / s) ** 2 - 0.5 * ((w - MU_W) / s) ** 2
                                        - math.log(2 * math.pi * s * s / C.NU) for p, s in MIX]), 0)



def _iso_logz():
    """log of the isothermal's normaliser: sqrt(2 pi) ISO_S int exp(-Phi_0(z) / ISO_S^2) dz."""
    zg = np.linspace(-6000.0, 6000.0, 240001)
    return math.log(math.sqrt(2 * math.pi) * ISO_S * np.exp(-phi_static(zg) / ISO_S ** 2).sum() * (zg[1] - zg[0]))


_ISO_LOGZ = _iso_logz() if CASE == "iso" else 0.0

# ---- the time-dependent NN potential --------------------------------------------
_ZG = torch.linspace(-Z_EDGE, Z_EDGE, N_GRID, dtype=torch.float64)
_DZ = float(_ZG[1] - _ZG[0])
_ZM0 = -Z_EDGE + 0.5 * _DZ              # first midpoint (where the force lives)
_TREF = torch.linspace(0.0, 1.0, 601, dtype=torch.float64)   # time average over [0, T_OBS]


class TimeNN(torch.nn.Module):
    """Phi_NN(z, t) = cap tanh(S(z, t)) (module docstring).  4 x n_hidden params.  `bounds` = (A_MAX, B_MAX,
    V_MAX) or None: the effective weights are m tanh(x / m) of the stored ones (NN_BOUNDS above); the stored
    parameters are set so that the EFFECTIVE weights are the initial values, so a bounded and an unbounded NN
    start identically."""

    def __init__(self, n_hidden=N_HIDDEN, seed=0, bounds=None):
        super().__init__()
        self.bounds = None if bounds is None else tuple(float(x) for x in bounds)
        g = torch.Generator().manual_seed(int(seed))
        u = lambda: torch.rand(n_hidden, generator=g, dtype=torch.float64)
        sign = torch.where(u() < 0.5, -1.0, 1.0).double()
        width = torch.exp(math.log(3.0) + u() * math.log(50.0 / 3.0)) / T_OBS   # 3-50 Myr
        centre = (torch.arange(n_hidden, dtype=torch.float64) + u()) / n_hidden
        a = sign * (0.5 + 2.5 * u())
        b = 1.0 / width * torch.where(u() < 0.5, -1.0, 1.0).double()
        self.a = torch.nn.Parameter(self._raw(a, 0))
        self.b = torch.nn.Parameter(self._raw(b, 1))
        self.c = torch.nn.Parameter(-b * centre)
        self.v = torch.nn.Parameter(torch.zeros(n_hidden, dtype=torch.float64))

    def _raw(self, x, k):
        """The stored parameter whose effective value is x (atanh within the k-th bound, 0.999 of it at most)."""
        if self.bounds is None:
            return x.detach().clone()
        m = self.bounds[k]
        return m * torch.atanh(torch.clamp(x.detach() / m, -0.999, 0.999))

    def effective(self):
        """(a, b, v) as used: the stored parameters within the bounds."""
        if self.bounds is None:
            return self.a, self.b, self.v
        am, bm, vm = self.bounds
        return am * torch.tanh(self.a / am), bm * torch.tanh(self.b / bm), vm * torch.tanh(self.v / vm)

    @torch.no_grad()
    def set_effective(self, name, idx, value):
        """Set unit `idx` of a / b / v so that its EFFECTIVE value is `value` (c is stored as is)."""
        p = getattr(self, name)
        p[idx] = self._raw(torch.tensor(float(value), dtype=torch.float64), "abv".index(name)) if name != "c" else float(value)

    def _s(self, tn):
        """s(z, t) - s(0, t) on the z grid at normalised times tn: (len(tn), N_GRID)."""
        a, b, v = self.effective()
        x = b * tn[:, None] + self.c                                         # (T, H)
        s = torch.tanh(a * (_ZG[:, None] / Z_EDGE) + x[:, None, :]) @ v     # (T, G)
        return s - torch.tanh(x) @ v[:, None]

    def S(self, t_myr):
        """S(z, t) on the z grid at times t_myr (torch 1-D, Myr)."""
        return self._s(t_myr / T_OBS) - self._s(_TREF).mean(0)

    def phi(self, t_myr, A, h):
        """Phi_NN on the z grid, (len(t), N_GRID) [(km/s)^2]."""
        cap = _phi0_t(_ZG, A, h) if NN_CAP == "local" else _phi0_edge_t(A, h)
        return ALPHA * cap * torch.tanh(self.S(t_myr))

    def force_table(self, t_myr, A, h):
        """dPhi_NN/dz at the grid midpoints, (len(t), N_GRID - 1)."""
        return torch.diff(self.phi(t_myr, A, h), dim=1) / _DZ


def _interp(Frow, z):
    """Frow (at the grid midpoints) linearly interpolated to z; constant beyond."""
    u = (z - _ZM0) / _DZ
    i0 = torch.clamp(torch.floor(u.detach()), 0, N_GRID - 3)
    fr = torch.clamp(u - i0, 0.0, 1.0)
    i0 = i0.long()
    return Frow[i0] * (1.0 - fr) + Frow[i0 + 1] * fr


def _interp_slope(Frow, z):
    """d/dz of _interp(Frow, z): the slope between the two midpoints around z (0 beyond the grid)."""
    u = (z - _ZM0) / _DZ
    i0 = torch.clamp(torch.floor(u.detach()), 0, N_GRID - 3).long()
    inside = ((u.detach() >= 0.0) & (u.detach() <= N_GRID - 2)).to(z.dtype)
    return (Frow[i0 + 1] - Frow[i0]) / _DZ * inside


class UniformNN(torch.nn.Module):
    """A UNIFORM force whose time dependence is a neural network -- the shape of a distant
    satellite's pull, its timing and strength free:
        Phi_NN(z, t) = -a(t) z,   a(t) = a_cap tanh(s(t)),   s(t) = sum_j v_j tanh(b_j t/T + c_j)
    (one hidden layer, 3 x n_hidden params).  |a| < a_cap = cap / Z_EDGE, i.e. |Phi_NN| < cap on
    |z| < Z_EDGE exactly as for TimeNN; at the truth a_cap = the satellite's peak acceleration.
    Same initialisation as TimeNN (steps spread over [0, T], output weights 0)."""

    def __init__(self, n_hidden=8, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        u = lambda: torch.rand(n_hidden, generator=g, dtype=torch.float64)
        width = torch.exp(math.log(3.0) + u() * math.log(50.0 / 3.0)) / T_OBS
        centre = (torch.arange(n_hidden, dtype=torch.float64) + u()) / n_hidden
        self.b = torch.nn.Parameter(1.0 / width * torch.where(u() < 0.5, -1.0, 1.0).double())
        self.c = torch.nn.Parameter(-self.b.detach() * centre)
        self.v = torch.nn.Parameter(torch.zeros(n_hidden, dtype=torch.float64))

    def a(self, t_myr, A, h):
        """a(t) [(km/s) per internal time unit] at times t_myr (torch 1-D)."""
        x = self.b * (t_myr / T_OBS)[:, None] + self.c
        return ALPHA * _phi0_edge_t(A, h) / Z_EDGE * torch.tanh(torch.tanh(x) @ self.v)

    def force_table(self, t_myr, A, h):
        """dPhi_NN/dz = -a(t), the same at every z: shape (len(t),)."""
        return -self.a(t_myr, A, h)

    def phi(self, t_myr, A, h):
        return -self.a(t_myr, A, h)[:, None] * _ZG[None, :]


class Pulse(torch.nn.Module):
    """ONE Gaussian pulse of uniform acceleration (the satellite's own family), 3 params:
        a(t) = kick / (sqrt(2 pi) tau) exp(-(t - t_s)^2 / 2 tau^2),   tau in [1.5, 300] Myr.
    t_s enters in units of 100 Myr."""

    def __init__(self, kick=-1.0, t_s=400.0, tau=10.0):
        super().__init__()
        self.kick = torch.nn.Parameter(torch.tensor(float(kick)))
        self.ts = torch.nn.Parameter(torch.tensor(float(t_s) / 100.0))
        self.ltau = torch.nn.Parameter(torch.tensor(math.log(tau)))

    def a(self, t_myr, A=None, h=None):
        tau = torch.exp(torch.clamp(self.ltau, math.log(1.5), math.log(300.0)))
        return (self.kick / (math.sqrt(2 * math.pi) * tau * _MY)
                * torch.exp(-0.5 * ((t_myr - 100.0 * self.ts) / tau) ** 2))

    def force_table(self, t_myr, A=None, h=None):
        return -self.a(t_myr)

    def phi(self, t_myr, A=None, h=None):
        return -self.a(t_myr)[:, None] * _ZG[None, :]


# ---- back-integration in the model potential ---------------------------------------
def backint(z, w, A, h, nn=None, sat=False, t_obs=T_OBS, dt=DT_STEP, table=None, tangent=False):
    """KDK leapfrog from t_obs back to t = 0 (torch, differentiable in A, h and the
    NN).  Force = A Phi_0'(z; h) [+ the NN force] [+ the true satellite if `sat`].
    `table` = a precomputed (detached) NN force table for these times.
    `tangent`: also integrate the tangent map J = d(z, w)_0 / d(z, w)_obs (variational equations:
    drift dz += hs dw, kick dw -= hs Phi''(z) dz), returned as (Jzz, Jzw, Jwz, Jww).
    With CKPT > 0 and a gradient wanted, the integration is autograd-checkpointed in segments of CKPT
    steps (the saved state shrinks ~5x for ~20 % more compute: what makes the CUB-node likelihood fit)."""
    n = int(round(t_obs / dt))
    hs = -t_obs / n * _MY
    ts = t_obs - torch.arange(n + 1, dtype=torch.float64) * (t_obs / n)
    F = table if table is not None else (None if nn is None else nn.force_table(ts, A, h))
    sa = sat_accel(ts.numpy()) if sat else None

    def force(z, i):
        f = _amp(A) * D.dphi_dz(z, h, _rho(A), torch)
        if F is not None:                       # a 1-D table = a uniform force
            f = f + (F[i] if F.dim() == 1 else _interp(F[i], z))
        if sa is not None:
            f = f - float(sa[i])
        return f

    def force_slope(z, i):
        f, s = D.force_and_slope(z, h, _rho(A))
        f, s = _amp(A) * f, _amp(A) * s
        if F is not None:
            if F.dim() == 1:
                f = f + F[i]
            else:
                f, s = f + _interp(F[i], z), s + _interp_slope(F[i], z)
        if sa is not None:
            f = f - float(sa[i])
        return f, s

    def seg_plain(z, w, i0, i1, *_):
        """Steps i0 .. i1 - 1 (step 0 = the first half kick; the kick of step i uses the force at time i)."""
        for i in range(i0, i1):
            if i == 0:
                w = w - 0.5 * hs * force(z, 0)
                continue
            z = z + hs * w
            w = w - (hs if i < n else 0.5 * hs) * force(z, i)
        return z, w

    def seg_tangent(z, w, Jzz, Jzw, Jwz, Jww, i0, i1, *_):
        for i in range(i0, i1):
            if i == 0:
                f, s = force_slope(z, 0)
                w = w - 0.5 * hs * f
                Jwz, Jww = Jwz - 0.5 * hs * s * Jzz, Jww - 0.5 * hs * s * Jzw
                continue
            z = z + hs * w
            Jzz, Jzw = Jzz + hs * Jwz, Jzw + hs * Jww
            f, s = force_slope(z, i)
            c = hs if i < n else 0.5 * hs
            w = w - c * f
            Jwz, Jww = Jwz - c * s * Jzz, Jww - c * s * Jzw
        return z, w, Jzz, Jzw, Jwz, Jww
    if tangent:
        seg, state = seg_tangent, (z, w, torch.ones_like(z), torch.zeros_like(z), torch.zeros_like(z), torch.ones_like(z))
    else:
        seg, state = seg_plain, (z, w)
    extra = tuple(p for p in (z, w, A, h, F) if isinstance(p, torch.Tensor) and p.requires_grad)
    if CKPT <= 0 or not torch.is_grad_enabled() or not extra:
        state = seg(*state, 0, n + 1)
    else:
        from torch.utils.checkpoint import checkpoint
        for i0 in range(0, n + 1, CKPT):
            state = checkpoint(seg, *state, i0, min(i0 + CKPT, n + 1), *extra, use_reentrant=False)
    if tangent:
        z, w, Jzz, Jzw, Jwz, Jww = state
        return z, w, (Jzz, Jzw, Jwz, Jww)
    return state


def transport_cov(J, S):
    """Sigma_0 = J Sigma J^T per star (the LINEARISED error at t = 0; a diagnostic only -- see cubature below):
    J = (Jzz, Jzw, Jwz, Jww) from backint(tangent=True), S the (N, 3) observed covariance [var z, var w, cov].
    Returns (var z0, var w0, cov z0 w0)."""
    a, b, c, d = J
    vz, vw, cv = S[:, 0], S[:, 1], S[:, 2]
    return (a * a * vz + 2 * a * b * cv + b * b * vw,
            c * c * vz + 2 * c * d * cv + d * d * vw,
            a * c * vz + (a * d + b * c) * cv + b * d * vw)


# ---- the convolved likelihood: cubature in OBSERVED space ----------------------------------------
# p_i = int f0(B(x)) N(x_i - x; Sigma_i) d^2x = sum_q w_q f0(B(x_i + L_i xi_q)),  L_i L_i^T = Sigma_i, with the
# node set CUB of the unit normal in 2-D.  Each node is back-integrated EXACTLY, so the rule holds for any
# shear of the error cloud (800 Myr of phase mixing stretch it 30-300x along the orbit into a curved arc;
# the linearised Gaussian transport J Sigma J^T fails there by ~0.2 nats per star, validated 2026-11-19).
#   "UT5" = the 5-point unscented rule (centre 1/3, +-sqrt(3) e_j 1/6 each), exact to degree 3: matches a
#           4000-draw Monte Carlo to ~1 nat per 300 stars and within 1 nat on the NLL differences between
#           potentials that drive the fit (the exact-star likelihood is off by 36 nats there);
#   "GH3" / "GH5" = 9 / 25 Gauss-Hermite product nodes (GH5: ~3x more accurate per star, 5x the cost).
CUB = os.environ.get("SNN_CUB", "UT5")


def cub_nodes(kind=None):
    """(X [Q, 2], log w [Q]) of the node set `kind` for N(0, I_2) (torch)."""
    kind = CUB if kind is None else kind
    if kind == "UT5":
        X = np.array([[0.0, 0.0], [math.sqrt(3), 0.0], [-math.sqrt(3), 0.0], [0.0, math.sqrt(3)], [0.0, -math.sqrt(3)]])
        W = np.array([1 / 3, 1 / 6, 1 / 6, 1 / 6, 1 / 6])
    else:
        x, wg = np.polynomial.hermite_e.hermegauss(int(kind[2:]))
        wg = wg / wg.sum()
        X1, X2 = np.meshgrid(x, x, indexing="ij")
        X, W = np.c_[X1.ravel(), X2.ravel()], np.outer(wg, wg).ravel()
    return torch.tensor(X), torch.tensor(np.log(W))


def chol_cov(S):
    """Per-star Cholesky factor (l11, l21, l22) of the (N, 3) covariance [var z, var w, cov] (torch)."""
    l11 = torch.sqrt(torch.clamp(S[:, 0], min=1e-12))
    l21 = S[:, 2] / l11
    l22 = torch.sqrt(torch.clamp(S[:, 1] - l21 * l21, min=1e-12))
    return l11, l21, l22


def cub_points(zt, wt, L, X):
    """The Q x N observed-space nodes x_i + L_i xi_q, flattened: (zq, wq) each of length Q N."""
    l11, l21, l22 = L
    zq = zt[None, :] + l11[None, :] * X[:, 0:1]
    wq = wt[None, :] + l21[None, :] * X[:, 0:1] + l22[None, :] * X[:, 1:2]
    return zq.reshape(-1), wq.reshape(-1)


def backint_np(z, w, A, h, nn=None, sat=False, t_obs=T_OBS):
    with torch.no_grad():
        zb, wb = backint(torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float)),
                         torch.tensor(float(A)), torch.tensor(float(h)), nn, sat, t_obs)
    return zb.numpy(), wb.numpy()


# ---- the fit models -------------------------------------------------------------------
#   f0:  "true" (the true f0, fixed) | "gauss" (diagonal Gaussian = two linear maps
#        z0 = mz + sz u, w0 = mw + sw v of a unit normal; its 4 parameters profiled in
#        closed form) | "mix" (MixF0: K Gaussians with one mean, 3K + 1 parameters fitted)
#        | n (a Gaussian-base normalizing flow with n parameters, hop_hdm)
#   pot: "static" (A, h) | "nn" (A, h + the time-dependent NN) | "sat" (A, h + the TRUE
#        satellite, known) | "nnu" (A, h + a uniform force a(t) from an NN of t) | "pulse"
#        (A, h + one Gaussian pulse of uniform force, kick / time / width free)
SA, SH = 0.01, 0.01            # ln A and ln(h / 250) enter the optimiser in units of 1 %


def gauss_nll(zb, wb):
    """-sum log N(z; mean, sd) N(w; mean, sd) at the ML mean/sd of the cloud."""
    n = zb.numel()
    return (0.5 * n * (torch.log(zb.var(unbiased=False)) + torch.log(wb.var(unbiased=False)))
            + n * (1.0 + math.log(2 * math.pi)))


class MixF0(torch.nn.Module):
    """f0 = sum_k p_k N(z; m_z, s_z,k) N(w; m_w, s_w,k): K Gaussians with ONE mean, free widths in z and w and
    free weights (3K + 1 numbers) -- the true family of the multi-width cases ("mix").  In the optimiser's
    units: the means in 1 % of SIGMA_Z / SIGMA_W, the widths as s = S_MIN + exp(0.01 ls) and the weight
    logits (against k = 0) in steps of 0.01.  The smooth floor S_MIN = (50 pc, 4 km/s) removes the mixture
    singularity (a component shrinking onto a few stars at the mean: the likelihood -> infinity); the true
    populations are >= 155 pc, 12 km/s.  em() puts it at the ML mixture of a cloud (the start of a fit)."""
    U = 0.01
    S_MIN = (50.0, 4.0)

    def __init__(self, K):
        super().__init__()
        self.K = K
        self.m = torch.nn.Parameter(torch.zeros(2))
        self.ls = torch.nn.Parameter(torch.zeros(K, 2))
        self.lp = torch.nn.Parameter(torch.zeros(K - 1))
        with torch.no_grad():
            self.ls.copy_(self.to_ls(torch.tensor([[SIGMA_Z, SIGMA_W]] * K)))

    @classmethod
    def widths(cls, ls):
        """[K, 2] widths (s_z, s_w) of the [K, 2] parameters ls (capped at 10x the one-Gaussian widths)."""
        cap = torch.tensor([[math.log(10 * SIGMA_Z), math.log(10 * SIGMA_W)]])
        return torch.tensor([cls.S_MIN]) + torch.exp(torch.minimum(cls.U * ls, cap))

    @classmethod
    def to_ls(cls, s):
        """The parameters ls of the [K, 2] widths s (inverse of widths())."""
        return torch.log(torch.clamp(s - torch.tensor([cls.S_MIN]), min=1e-3)) / cls.U

    def values(self):
        """m_z, m_w, s_z [K], s_w [K], log p [K] (weights >= ~1e-9)."""
        s = self.widths(self.ls)
        lp = torch.log_softmax(torch.cat([torch.zeros(1), torch.clamp(self.U * self.lp, -20.0, 20.0)]), 0)
        return SIGMA_Z * self.U * self.m[0], SIGMA_W * self.U * self.m[1], s[:, 0], s[:, 1], lp

    def log_prob(self, z, w):
        mz, mw, sz, sw, lp = self.values()
        return torch.logsumexp(lp[:, None] - 0.5 * ((z[None] - mz) / sz[:, None]) ** 2
                               - 0.5 * ((w[None] - mw) / sw[:, None]) ** 2
                               - torch.log(2 * math.pi * sz * sw)[:, None], 0)

    @torch.no_grad()
    def em(self, z, w, n_iter=400):
        """ML mixture of the cloud (z, w) by EM (shared mean), from widths spread around its sd."""
        K, n = self.K, z.numel()
        f = torch.linspace(0.75, 1.25, K) if K > 1 else torch.ones(1)
        mz, mw, sz, sw = z.mean(), w.mean(), z.std() * f, w.std() * f
        lp = torch.full((K,), -math.log(K))
        for _ in range(n_iter):
            r = torch.softmax(lp[:, None] - 0.5 * ((z[None] - mz) / sz[:, None]) ** 2
                              - 0.5 * ((w[None] - mw) / sw[:, None]) ** 2 - torch.log(sz * sw)[:, None], 0)
            nk = r.sum(1)
            lp = torch.log(nk / n)
            az, aw = r / sz[:, None] ** 2, r / sw[:, None] ** 2
            mz, mw = (az * z).sum() / az.sum(), (aw * w).sum() / aw.sum()
            sz = torch.clamp(torch.sqrt((r * (z[None] - mz) ** 2).sum(1) / nk), min=1.05 * self.S_MIN[0])
            sw = torch.clamp(torch.sqrt((r * (w[None] - mw) ** 2).sum(1) / nk), min=1.05 * self.S_MIN[1])
        self.m.copy_(torch.stack([mz / (SIGMA_Z * self.U), mw / (SIGMA_W * self.U)]))
        self.ls.copy_(self.to_ls(torch.stack([sz, sw], 1)))
        self.lp.copy_((lp[1:] - lp[0]) / self.U)

    def numbers(self):
        """{m_z, m_w, p [K], s_z [K], s_w [K]} as numpy (components ordered by s_w)."""
        mz, mw, sz, sw, lp = (v.detach().numpy() for v in self.values())
        o = np.argsort(sw)
        return dict(m_z=float(mz), m_w=float(mw), p=np.exp(lp)[o], s_z=sz[o], s_w=sw[o])


_ZI = torch.linspace(-6000.0, 6000.0, 12001, dtype=torch.float64)     # the isothermal's normalisation grid


class IsoF0(torch.nn.Module):
    """f0 = exp(-[(w - m_w)^2 / 2 + Phi_0(z - m_z; A, h)] / s^2) / Z: an isothermal of the fit's OWN static
    potential, displaced by (m_z, m_w) -- 3 numbers, the true family of case "iso" ("iso").  Parameters: m_z / 10
    [pc], m_w [km/s], ln s."""

    def __init__(self):
        super().__init__()
        self.m = torch.nn.Parameter(torch.zeros(2))
        self.ls = torch.nn.Parameter(torch.tensor(math.log(ISO_S)))

    def log_prob(self, z, w, A, h):
        s = torch.exp(self.ls)
        lz = torch.logsumexp(-_phi0_t(_ZI, A, h) / s ** 2, 0) + math.log(float(_ZI[1] - _ZI[0]))
        return (-(0.5 * (w - self.m[1]) ** 2 + _phi0_t(z - 10.0 * self.m[0], A, h)) / s ** 2
                - lz - self.ls - 0.5 * math.log(2 * math.pi))


class Fit(torch.nn.Module):
    """One fit model: (A, h) + the f0 model + the potential model (see above)."""

    def __init__(self, f0, pot, A=A_TRUE, h=H_TRUE, nn_seed=0, n_hidden=N_HIDDEN, n_mix=None, nn_bounds=NN_BOUNDS):
        super().__init__()
        from experiments.hop_hdm import make_flow
        self.f0, self.pot = f0, pot
        self.xA = torch.nn.Parameter(torch.tensor(math.log(A) / SA))
        self.xh = torch.nn.Parameter(torch.tensor(math.log(h / H_TRUE) / SH))
        self.flow = make_flow(f0) if isinstance(f0, int) else None
        self.nn = {"nn": lambda: TimeNN(n_hidden, nn_seed, nn_bounds), "nnu": lambda: UniformNN(n_hidden, nn_seed),
                   "pulse": lambda: Pulse()}.get(pot, lambda: None)()
        self.mix = MixF0(n_mix or K_TRUE) if f0 == "mix" else None
        self.iso = IsoF0() if f0 == "iso" else None
        self.register_buffer("g0", torch.tensor([0.0, SIGMA_Z, 0.0, SIGMA_W]))  # gauss f0 at the fit
        self.S = None                      # the stars' (N, 3) measurement covariance (set_errors); None = exact stars

    def set_errors(self, S, cub=None):
        """Attach the per-star covariance of the stars this model is fitted to (make_data's info or array):
        its Cholesky factors and the cubature nodes (CUB, or `cub`) are kept for nll_conv."""
        self.S = cov_of(S)
        if self.S is not None:
            self.L = chol_cov(self.S)
            self.X, self.LW = cub_nodes(cub)
        return self

    def A(self):
        return torch.exp(torch.clamp(self.xA * SA, *np.log(A_BOUNDS)))

    def h(self):
        return H_TRUE * torch.exp(torch.clamp(self.xh * SH, *np.log(np.array(H_BOUNDS) / H_TRUE)))

    def cloud(self, zt, wt, tangent=False):
        return backint(zt, wt, self.A(), self.h(), self.nn, self.pot == "sat", tangent=tangent)

    def nll(self, zt, wt):
        if self.S is not None:
            return self.nll_conv(zt, wt)
        zb, wb = self.cloud(zt, wt)
        if self.f0 == "gauss":
            return gauss_nll(zb, wb)
        if self.f0 == "true":
            return -true_logf0(zb, wb).sum()
        if self.f0 == "mix":
            return -self.mix.log_prob(zb, wb).sum()
        if self.f0 == "iso":
            return -self.iso.log_prob(zb, wb, self.A(), self.h()).sum()
        return -self.flow.log_prob(zb, wb).sum()

    def logf0_t(self, z, w):
        """log f0 of this model at (z, w) (torch, differentiable in its parameters)."""
        if self.f0 == "true":
            return true_logf0(z, w)
        if self.f0 == "mix":
            return self.mix.log_prob(z, w)
        if self.f0 == "iso":
            return self.iso.log_prob(z, w, self.A(), self.h())
        if self.f0 == "gauss":
            raise ValueError("the closed-form Gaussian profile ignores the errors: use f0 = 'mix' (K = 1)")
        return self.flow.log_prob(z, w)

    def nll_conv(self, zt, wt):
        """-sum_i log sum_q w_q f0(B(x_i + L_i xi_q)): the likelihood of the OBSERVED stars, each star's error
        cloud sampled at the cubature nodes in observed space and every node back-integrated (module
        docstring, MEASUREMENT ERRORS; "the convolved likelihood" above backint_np)."""
        zq, wq = cub_points(zt, wt, self.L, self.X)
        zb, wb = self.cloud(zq, wq)
        lp = self.logf0_t(zb, wb).reshape(len(self.LW), -1)
        return -torch.logsumexp(lp + self.LW[:, None], 0).sum()

    def set_ref(self, zt, wt):
        """Re-centre the f0 model on the current back-integrated cloud (flow affine part
        reset to its optimum; the Gaussian's 4 numbers stored; the mixture by EM)."""
        with torch.no_grad():
            zb, wb = self.cloud(zt, wt)
            self.g0.copy_(torch.stack([zb.mean(), zb.std(unbiased=False), wb.mean(), wb.std(unbiased=False)]))
            if self.flow is not None:
                self.flow.set_ref(zb, wb)
            if self.mix is not None:
                self.mix.em(zb, wb)
            if self.iso is not None:
                self.iso.m.copy_(torch.stack([zb.mean() / 10.0, wb.mean()]))
                self.iso.ls.copy_(torch.log(wb.std(unbiased=False)))

    def logf0(self):
        """Torch log f0(z, w) of this fit (a frozen copy)."""
        if self.f0 == "true":
            return true_logf0
        if self.f0 == "gauss":
            mz, sz, mw, sw = (float(v) for v in self.g0)
            return lambda z, w: (-0.5 * ((z - mz) / sz) ** 2 - 0.5 * ((w - mw) / sw) ** 2
                                 - math.log(2 * math.pi * sz * sw))
        import copy
        if self.f0 == "iso":                                # the f0 of the fitted static potential
            iso, A, h = copy.deepcopy(self.iso).eval(), self.A().detach(), self.h().detach()
            return lambda z, w: iso.log_prob(z, w, A, h)
        fl = copy.deepcopy(self.mix if self.f0 == "mix" else self.flow).eval()
        return fl.log_prob

    def n_f0(self):
        if self.f0 == "mix":
            return 3 * self.mix.K + 1
        return {"true": 0, "gauss": 4, "iso": 3}.get(self.f0, self.f0)


def _polish_pot(model, zt, wt, fix, counter, tol, max_iter=30):
    """L-BFGS over (xA, xh) ALONE (f0 and NN held), until the NLL stops moving: returns the NLL decrease.
    Called by lbfgs() when the joint optimisation stalls: with many f0 parameters the joint L-BFGS can stop
    with (A, h) still off their optimum given f0 -- the NF 8 / 16 / 32 fits of the shifted-Gaussian case with
    measurement errors sat exactly at their start (A, h) for that reason (2026-11-22)."""
    pot = [p for n, p in model.named_parameters() if n in ("xA", "xh") and n not in fix]
    if not pot:
        return 0.0
    lb = torch.optim.LBFGS(pot, max_iter=1, max_eval=30, history_size=10, line_search_fn="strong_wolfe")   # max_eval: see lbfgs()

    def closure():
        if counter is not None:
            counter[0] += 1
        lb.zero_grad()
        J = model.nll(zt, wt)
        J.backward()
        return J
    with torch.no_grad():
        J0 = float(model.nll(zt, wt))
    prev, quiet = J0, 0
    for _ in range(max_iter):
        J = float(lb.step(closure).detach())
        if not math.isfinite(J):
            break
        quiet = quiet + 1 if abs(prev - J) < tol else 0
        prev = J
        if quiet >= 2:
            break
    with torch.no_grad():
        J1 = float(model.nll(zt, wt))
    return J0 - J1


def lbfgs(model, zt, wt, max_iter=500, tol=1e-4, counter=None, log_every=0, fix=(), reset=True, polish=True):
    """Joint L-BFGS (strong Wolfe) over every parameter of `model` (except those named in
    `fix`), with one fresh-history restart when the NLL and (A, h) stop moving for 3
    iterations.  Before that restart (and before giving up) (A, h) are polished alone
    (_polish_pot) unless `polish` is False: if that lowers the NLL by more than `tol` the
    joint optimisation gets another round.  `reset`: first re-centre f0 on the starting cloud
    (a fresh start; a warm start from another fit keeps reset=False so it starts exactly
    there).  Returns the final NLL."""
    if reset:
        model.set_ref(zt, wt)
    params = [p for n, p in model.named_parameters() if n not in fix]

    def new():
        # max_eval: torch >= 2.11 hands the strong-Wolfe search max_ls = max_eval - evals so far; with the default
        # max_eval = max_iter * 5 // 4 = 1 that is ZERO line-search iterations -- the step is kept only if the first
        # trial already lowers the NLL, and every fit "stalls" at its start (found 2026-11-26: the over-fit re-fits
        # did not move).  30 restores the 25 line-search iterations the older torch versions always allowed.
        return torch.optim.LBFGS(params, max_iter=1, max_eval=30, history_size=30, line_search_fn="strong_wolfe")
    lb = new()

    def closure():
        if counter is not None:
            counter[0] += 1
        lb.zero_grad()
        J = model.nll(zt, wt)
        J.backward()
        return J
    prev, prev_t, quiet, restarted, t0 = None, None, 0, False, time.time()
    good = {k: v.detach().clone() for k, v in model.state_dict().items()}      # the last finite state
    for it in range(int(max_iter)):
        try:
            J = float(lb.step(closure).detach())
        except Exception as e:                       # noqa: BLE001 (line search blew up)
            print("  lbfgs stopped:", e, flush=True)
            model.load_state_dict(good)
            break
        with torch.no_grad():
            finite = math.isfinite(J) and all(bool(torch.isfinite(p).all()) for p in model.parameters())
        if not finite:
            print("  lbfgs: non-finite step, back to the last finite state", flush=True)
            model.load_state_dict(good)
            break
        good = {k: v.detach().clone() for k, v in model.state_dict().items()}
        th = (model.xA.item(), model.xh.item())
        still = (prev is not None and abs(prev - J) < tol
                 and abs(th[0] - prev_t[0]) < 1e-3 and abs(th[1] - prev_t[1]) < 1e-3)
        quiet = quiet + 1 if still else 0
        if log_every and it % log_every == 0:
            print(f"    it {it}: NLL {J:.3f}  A {model.A().item():.5f}  h {model.h().item():.2f}"
                  f"  [{time.time() - t0:.0f}s]", flush=True)
        if quiet >= 3:
            moved = _polish_pot(model, zt, wt, fix, counter, tol) if polish else 0.0
            if moved > tol:                          # (A, h) were not at their optimum: another joint round
                good = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if log_every:
                    print(f"    (A, h) polished: NLL -{moved:.3f}  A {model.A().item():.5f}  h {model.h().item():.2f}", flush=True)
                restarted, quiet, prev, prev_t = False, 0, None, None
                lb = new()
                continue
            if restarted:
                break
            restarted, quiet = True, 0
            lb = new()
        prev, prev_t = J, th
    with torch.no_grad():
        if model.f0 == "gauss":               # store the Gaussian's 4 numbers at the optimum
            zb, wb = model.cloud(zt, wt)
            model.g0.copy_(torch.stack([zb.mean(), zb.std(unbiased=False), wb.mean(), wb.std(unbiased=False)]))
        return float(model.nll(zt, wt))


def fit_of(rec):
    """The Fit module of a fit record (its NN size read from the stored state)."""
    st = rec["state"]
    m = Fit(rec["f0"], rec["pot"], n_hidden=len(st["nn.v"]) if "nn.v" in st else N_HIDDEN,
            n_mix=len(st["mix.ls"]) if "mix.ls" in st else None, nn_bounds=rec.get("nn_bounds"))
    m.load_state_dict(st)
    return m


def warm(model, state):
    """Load every entry of `state` (another fit's state_dict) whose name and shape match:
    a bigger flow starts at a smaller one's optimum (extra couplings = identity), a "+NN"
    fit at the static fit (NN output = 0)."""
    sd = model.state_dict()
    sd.update({k: v for k, v in state.items() if k in sd and sd[k].shape == v.shape})
    model.load_state_dict(sd)
    return model


# ---- errors: finite-difference Hessian of the NLL in EVERY parameter --------------------
def _flat_grad(model, zt, wt, params):
    for p in params:
        p.grad = None
    J = model.nll(zt, wt)
    J.backward()
    return float(J.detach()), torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                                         for p in params]).numpy().copy()


def hessian(model, zt, wt, eps=1e-3):
    """Central finite difference of the autograd gradient (one backward pass at a time;
    2 x n_params passes).  Parameters in the optimiser's units (A, h in 1 % steps)."""
    from torch.nn.utils import parameters_to_vector, vector_to_parameters
    params = list(model.parameters())
    x0 = parameters_to_vector(params).detach().clone()
    n = x0.numel()
    Hm = np.empty((n, n))
    for j in range(n):
        cols = []
        for sgn in (1.0, -1.0):
            x = x0.clone(); x[j] += sgn * eps
            vector_to_parameters(x, params)
            cols.append(_flat_grad(model, zt, wt, params)[1])
        Hm[:, j] = (cols[0] - cols[1]) / (2 * eps)
    vector_to_parameters(x0, params)
    return 0.5 * (Hm + Hm.T)


def marginal_cov(Hm, g=None, rel_cut=1e-9):
    """Covariance of (ln A, ln h) marginalised over every other parameter: the inverse of
    the Schur complement H_tt - H_tn H_nn^+ H_nt (H_nn^+ = pseudo-inverse on its positive
    eigen-directions; flat directions -- unused NN units, idle couplings -- carry no
    information on (A, h)).  Also the Newton decrement g H^+ g (< ~1e-2: at the minimum).
    A non-finite Hessian gives a NaN covariance."""
    if not np.all(np.isfinite(Hm)):
        return np.full((2, 2), np.nan), dict(n_params=int(Hm.shape[0]), n_flat=0, n_negative=0, nonfinite=True)
    lam, V = np.linalg.eigh(Hm[2:, 2:]) if Hm.shape[0] > 2 else (np.zeros(0), np.zeros((0, 0)))
    keep = lam > rel_cut * max(lam.max(initial=0.0), 1.0)
    Hp = (V[:, keep] / lam[keep]) @ V[:, keep].T if keep.any() else np.zeros((Hm.shape[0] - 2,) * 2)
    Sc = Hm[:2, :2] - Hm[:2, 2:] @ Hp @ Hm[2:, :2]
    D2 = np.diag([SA, SH])
    try:
        np.linalg.cholesky(Sc)
        cov = D2 @ np.linalg.inv(Sc) @ D2
    except np.linalg.LinAlgError:
        cov = np.full((2, 2), np.nan)
    Di = np.diag([1.0 / SA, 1.0 / SH])
    info = dict(n_params=int(Hm.shape[0]), n_flat=int((~keep).sum()),
                n_negative=int((lam < -rel_cut * max(lam.max(initial=0.0), 1.0)).sum()),
                schur_ln=Di @ Sc @ Di)          # d2 NLL / d(ln A, ln h)^2, the rest re-optimised
    if g is not None:
        la, Va = np.linalg.eigh(Hm)
        kp = la > rel_cut * la.max()
        info["newton_dec"] = float(((Va[:, kp].T @ g) ** 2 / la[kp]).sum())
    return cov, info


def fit_cov(model, zt, wt):
    """(cov of (ln A, ln h), info) of a converged fit; info["H"] = the full Hessian (optimiser units)."""
    _, g = _flat_grad(model, zt, wt, list(model.parameters()))
    Hm = hessian(model, zt, wt)
    cov, info = marginal_cov(Hm, g)
    info["H"] = Hm
    return cov, info


# ---- the 2-parameter fits (f0 fixed or profiled in closed form, no NN) -------------------
def theta_nll(z, w, f0="gauss", sat=False):
    """NLL(ln A, ln h) for the fixed-family fits (torch, th a 2-vector)."""
    zt, wt = torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float))

    def nll(th):
        zb, wb = backint(zt, wt, torch.exp(th[0]), torch.exp(th[1]), None, sat)
        return gauss_nll(zb, wb) if f0 == "gauss" else -true_logf0(zb, wb).sum()
    return nll


_TH_BOUNDS = [tuple(np.log(A_BOUNDS)), tuple(np.log(H_BOUNDS))]


def fit_theta(z, w, f0="gauss", sat=False, start=(A_TRUE, H_TRUE)):
    """(A, h) by scaled L-BFGS-B + damped Newton (cosh_dm.minimize_theta); returns a fit
    record with the inverse-Hessian covariance of (ln A, ln h)."""
    t0 = time.time()
    x, f, cov, dec = D.minimize_theta(theta_nll(z, w, f0, sat), np.log(start), _TH_BOUNDS,
                                      scale=(0.01, 0.01))
    m = Fit(f0, "sat" if sat else "static", math.exp(x[0]), math.exp(x[1]))
    zt, wt = torch.tensor(np.asarray(z, float)), torch.tensor(np.asarray(w, float))
    m.set_ref(zt, wt)                                   # the Gaussian's 4 numbers at the optimum
    return dict(f0=f0, pot=m.pot, A=math.exp(x[0]), h=math.exp(x[1]), cov=cov, nll=float(f),
                state={k: v.clone() for k, v in m.state_dict().items()},
                info=dict(n_params=2 + m.n_f0(), newton_dec=float(dec)), start=tuple(start),
                wall=time.time() - t0)


def ref_fitter(z, w):
    """The reference model (right family: Gaussian f0 + the KNOWN satellite, if the case has one; the
    mixture of the multi-width cases, from the Gaussian fit), for seed_fits."""
    g = fit_theta(z, w, "gauss", SAT_IN_DATA, start=(A_TRUE, H_TRUE))
    if TRUE_F0 == "gauss":
        return g
    return fit_model(z, w, "mix", "static", g["state"], reset=True, tag="ref mix")


# ---- the flow / NN fits --------------------------------------------------------------------
def fit_model(z, w, f0, pot, start_state, max_iter=1500, log_every=0, reset=False, tag="", sat_start=False,
              n_hidden=N_HIDDEN, pulse_init=None, S=None):
    """L-BFGS fit of Fit(f0, pot) warm-started from `start_state` (no affine reset unless
    `reset`: the start is exactly the given fit), then its Hessian errors.  `sat_start`: the
    NN starts as the true satellite (nn_at_satellite; a mock-only diagnostic).  `S`: the stars'
    measurement covariance (make_data's info) -> the convolved likelihood."""
    t0 = time.time()
    zt, wt = torch.tensor(np.asarray(z, float)), torch.tensor(np.asarray(w, float))
    m = warm(Fit(f0, pot, n_hidden=n_hidden), start_state).set_errors(S)
    if sat_start:
        nn_at_satellite(m.nn)
    if pulse_init is not None:                     # (kick, t_s, tau) of a Pulse
        with torch.no_grad():
            m.nn.kick.fill_(pulse_init[0]); m.nn.ts.fill_(pulse_init[1] / 100.0)
            m.nn.ltau.fill_(math.log(pulse_init[2]))
    if reset:
        m.set_ref(zt, wt)
    nev = [0]
    with torch.no_grad():
        J0 = float(m.nll(zt, wt))
    J = lbfgs(m, zt, wt, max_iter, counter=nev, log_every=log_every, reset=False)
    t1 = time.time()
    cov, info = fit_cov(m, zt, wt)
    info.update(n_eval=nev[0], wall_fit=t1 - t0, wall_hess=time.time() - t1, nll_start=J0)
    print(f"  [{tag}] {f0} {pot}: NLL {J0:.2f} -> {J:.2f}, A = {m.A().item():.5f}, h = {m.h().item():.2f}, "
          f"sigma_lnA = {math.sqrt(cov[0, 0]):.2e}, sigma_h = {m.h().item() * math.sqrt(cov[1, 1]):.2f} pc "
          f"[{nev[0]} evals, {t1 - t0:.0f}s + hess {time.time() - t1:.0f}s]", flush=True)
    return dict(f0=f0, pot=pot, A=m.A().item(), h=m.h().item(), cov=cov, nll=J,
                state={k: v.detach().clone() for k, v in m.state_dict().items()}, info=info,
                start="satellite" if sat_start else "static fit",
                nn_bounds=m.nn.bounds if isinstance(m.nn, TimeNN) else None)



# ---- a fitted potential as a hop_hdm.Pot, so fit_tests.Grid draws f, f0 and df/dt ----------
from experiments import hop_hdm as _H


class TDPot(_H.Pot):
    """The potential of one fit: A Phi_0(z; h) [+ its NN] [+ the true satellite]."""

    def __init__(self, A, h, nn_state=None, sat=False, t_obs=T_OBS, nn_bounds=None):
        self.A, self.h, self.sat, self.t_obs = float(A), float(h), bool(sat), float(t_obs)
        self.dm, self.rho = "td", float(_rho(self.A))
        self.nn = None
        if nn_state is not None:
            self.nn = TimeNN(len(nn_state["v"]), bounds=nn_bounds)
            self.nn.load_state_dict(nn_state)
        self._tab = {}

    @classmethod
    def of(cls, rec, t_obs=T_OBS):
        P = cls(rec["A"], rec["h"], None, rec["pot"] == "sat", t_obs)
        if rec["pot"] in ("nn", "nnu", "pulse"):
            P.nn = fit_of(rec).nn
        return P

    def _table(self, t_obs):
        if self.nn is None:
            return None
        if t_obs not in self._tab:
            n = int(round(t_obs / DT_STEP))
            ts = t_obs - torch.arange(n + 1, dtype=torch.float64) * (t_obs / n)
            with torch.no_grad():
                self._tab[t_obs] = self.nn.force_table(ts, torch.tensor(self.A), torch.tensor(self.h))
        return self._tab[t_obs]

    def back(self, z, w, t_obs=None):
        t_obs = self.t_obs if t_obs is None else float(t_obs)
        return backint(z, w, self.A, self.h, None, self.sat, t_obs, table=self._table(t_obs))

    def back_np(self, z, w, ns=None):
        with torch.no_grad():
            zb, wb = self.back(torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float)))
        return zb.numpy(), wb.numpy()

    def nn_force(self, z, t_myr):
        """dPhi_NN/dz at the points z (torch) at one time."""
        if self.nn is None:
            return torch.zeros_like(z)
        with torch.no_grad():
            F = self.nn.force_table(torch.tensor([float(t_myr)]), torch.tensor(self.A), torch.tensor(self.h))
        return F[0] * torch.ones_like(z) if F.dim() == 1 else _interp(F[0], z)

    def dphi(self, z):
        """dPhi/dz at t_obs (torch): what df/dt = -w f_z + Phi' f_w uses."""
        f = _amp(self.A) * D.dphi_dz(z, self.h, _rho(self.A), torch) + self.nn_force(z, self.t_obs)
        return f - float(sat_accel(self.t_obs)) if self.sat else f

    def dphi_np(self, z):
        return self.dphi(torch.as_tensor(np.asarray(z, float))).numpy()

    def phi(self, z):
        """The STATIC part A Phi_0(z; h) (the NN part is drawn separately)."""
        return phi_static(z, self.A, self.h)

    def phi_nn(self, t_myr):
        """Phi_NN on the module z grid at times t_myr: (len(t), N_GRID) numpy (zeros if none)."""
        t = torch.as_tensor(np.atleast_1d(np.asarray(t_myr, float)))
        if self.nn is None:
            return np.zeros((len(t), N_GRID))
        with torch.no_grad():
            return self.nn.phi(t, torch.tensor(self.A), torch.tensor(self.h)).numpy()


ZGRID = _ZG.numpy()


def force_history(P, z_pts=(0.0, 300.0, 600.0), t_myr=None):
    """The force of the time-dependent part of the potential, dPhi_td/dz [km/s per Myr], at
    fixed heights z_pts (rows) and times t (columns).  For the NN this includes the small
    constant force left by removing its time average (it only shifts the midplane by ~1 pc;
    a constant force does not accumulate a velocity on an oscillating star)."""
    t = np.linspace(0.0, T_OBS, 1601) if t_myr is None else np.asarray(t_myr, float)
    zz = torch.tensor(z_pts, dtype=torch.float64)
    if P.sat:
        F = np.repeat(-sat_accel(t)[None, :], len(z_pts), 0)
    elif P.nn is not None:
        with torch.no_grad():
            Tb = P.nn.force_table(torch.tensor(t), torch.tensor(P.A), torch.tensor(P.h))
        F = (np.repeat(Tb.numpy()[None, :], len(z_pts), 0) if Tb.dim() == 1
             else np.stack([_interp(row, zz).numpy() for row in Tb], 1))
    else:
        F = np.zeros((len(z_pts), len(t)))
    return t, F * _MY


def impulse(t, F, t0, half=15.0):
    """The velocity change -int dPhi_td/dz dt over [t0 - half, t0 + half] [km/s], per row of F
    (the time-mean force removed, see force_history)."""
    Fm = F - F.mean(1, keepdims=True)
    k = (t >= t0 - half) & (t <= t0 + half)
    return -np.trapz(Fm[:, k], t[k], axis=1)


def largest_impulse(t, F, half=15.0):
    """(time, kick) of the 30-Myr window with the largest |velocity change| at the first height."""
    Fm = F[0] - F[0].mean()
    dt = t[1] - t[0]
    w = max(int(round(2 * half / dt)), 1)
    c = -np.convolve(Fm, np.ones(w), "same") * dt
    k = int(np.argmax(np.abs(c)))
    return float(t[k]), float(c[k])


# ---- the tests: the potential in sigma, the distributions by EMD -------------------------
def potential_test(rec):
    """Pulls of A and h, and the joint chi^2 of the truth with the fit's covariance of
    (ln A, ln h) -> two-sided Gaussian n-sigma and p (2 dof).  If the full marginal covariance
    does not exist (Hessian not positive-definite: a "+NN" fit), the covariance with the NN
    held fixed is used instead and flagged `conditional` (its sigmas are LOWER bounds)."""
    Cv, cond = rec.get("cov"), False
    if (Cv is None or not np.all(np.isfinite(Cv))) and rec.get("cov_cond") is not None \
            and np.all(np.isfinite(rec["cov_cond"])):
        Cv, cond = rec["cov_cond"], True
    if Cv is None or not np.all(np.isfinite(Cv)):
        return dict(sig_A=None, sig_h=None, corr=None, pull_A=None, pull_h=None, chi2=None, sigma=None, p=None,
                    conditional=False)
    sA, sh = rec["A"] * math.sqrt(Cv[0, 0]), rec["h"] * math.sqrt(Cv[1, 1])
    d = np.log([A_TRUE, H_TRUE]) - np.log([rec["A"], rec["h"]])
    chi2 = float(d @ np.linalg.solve(Cv, d))
    return dict(sig_A=sA, sig_h=sh, corr=Cv[0, 1] / math.sqrt(Cv[0, 0] * Cv[1, 1]),
                pull_A=(rec["A"] - A_TRUE) / sA, pull_h=(rec["h"] - H_TRUE) / sh,
                chi2=chi2, sigma=_H.chi2_to_sigma(chi2, 2), p=math.exp(-0.5 * chi2), conditional=cond)


def rec_logf0(rec):
    """Torch log f0 of a fit record."""
    if callable(rec.get("logf0")):                      # a model outside this module (experiments/overfit_flows.py)
        return rec["logf0"]
    if str(rec["f0"]).startswith("EQ"):                 # an equilibrium-disc f0 (experiments/eqdisc_f0.py)
        from experiments import eqdisc_f0
        return eqdisc_f0.rec_logf0(rec)
    if rec["f0"] == "iso" and "state" not in rec:       # the static isothermal fit of experiments/f0_compare.py
        from experiments import f0_compare
        return f0_compare.iso_logf0(rec)
    return fit_of(rec).logf0()


def evaluate(rec, grid, truth, ref, n_null=100):
    """Every test of one fit (fit_tests: EMD vs truth with p against the reference refits,
    EMD vs the data with p against draws from the fit) + the potential in sigma."""
    from experiments import fit_tests as T
    mp = grid.maps(rec_logf0(rec), TDPot.of(rec))
    acc = {}
    for k in ("f0", "f", "dfdt"):
        dk = grid.kr(mp[k] - truth[k]) if k == "dfdt" else grid.emd(mp[k], truth[k])
        acc[k] = dict(d=dk, **T.ref_pvalue(dk, ref[f"d_{k}"]))
    return dict(name=rec["name"], maps=mp, pot=potential_test(rec), acc=acc, gof=grid.gof(mp["f"], n_null=n_null))


# ---- the reference: the right-family model refitted on independent data sets -------------
def _seed_job(job):
    seed, N = job
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    z, w = data(N, seed)
    r = ref_fitter(z, w)
    r["seed"] = seed
    return r


def seed_fits(seeds, N=20000, workers=MAX_WORKERS, force=False, tag="SNN_ref"):
    """The right-family fit (Gaussian f0 + the KNOWN satellite, A and h free) on data
    sets with independent seeds; cached to results/<tag>_N<N>_seedfits.pkl."""
    from multiprocessing import get_context
    from experiments import RESULTS_DIR
    path = os.path.join(RESULTS_DIR, f"{tag}_N{N}_seedfits.pkl")
    if not force and os.path.exists(path):
        return pickle.load(open(path, "rb"))
    out = []
    with get_context("spawn").Pool(min(workers, len(seeds))) as p:
        for r in p.imap_unordered(_seed_job, [(int(s), int(N)) for s in seeds]):
            out.append(r)
            print(f"  ref seed {r['seed']}: A = {r['A']:.4f}, h = {r['h']:.2f}", flush=True)
    out.sort(key=lambda r: r["seed"])
    pickle.dump(out, open(path, "wb"))
    return out


def reference(grid, truth, fits, force=False, tag="SNN"):
    """Distances to the truth of the reference refits on `grid` (EMD of f0 and f, KR of
    df/dt) and the pixel scatter of each map over the refits; cached to
    results/<tag>_reference.pkl (keyed by the grid)."""
    from experiments import RESULTS_DIR
    path = os.path.join(RESULTS_DIR, f"{tag}_reference.pkl")
    if not force and os.path.exists(path):
        R = pickle.load(open(path, "rb"))
        if R["key"] == grid.key and len(R["seeds"]) == len(fits):
            return R
    d = {k: [] for k in ("f0", "f", "dfdt")}
    s1 = {k: 0.0 for k in d}
    s2 = {k: 0.0 for k in d}
    for r in fits:
        m = grid.maps(rec_logf0(r), TDPot.of(r))
        d["f0"].append(grid.emd(m["f0"], truth["f0"]))
        d["f"].append(grid.emd(m["f"], truth["f"]))
        d["dfdt"].append(grid.kr(m["dfdt"] - truth["dfdt"]))
        for k in d:
            s1[k] = s1[k] + m[k]
            s2[k] = s2[k] + m[k] ** 2
    n = len(fits)
    R = dict(key=grid.key, seeds=[r["seed"] for r in fits], A=np.array([r["A"] for r in fits]),
             h=np.array([r["h"] for r in fits]), **{f"d_{k}": np.array(v) for k, v in d.items()},
             **{f"sd_{k}": np.sqrt(np.maximum(s2[k] / n - (s1[k] / n) ** 2, 0) * n / (n - 1)) for k in d})
    pickle.dump(R, open(path, "wb"))
    return R


def evaluate_all(recs, grid, truth, ref, cache=None, n_null=100):
    """evaluate() every fit record, cached by (name, A, h, NLL, grid) in `cache` (a path)."""
    from experiments import fit_tests as T
    store = pickle.load(open(cache, "rb")) if cache is not None and os.path.exists(cache) else {}
    out, dirty = [], False
    for r in recs:
        key = (r["name"], round(r["A"], 9), round(r["h"], 6), round(r["nll"], 4), grid.key, n_null)
        if key not in store:
            t0 = time.time()
            store[key] = evaluate(r, grid, truth, ref, n_null)
            print(f"  evaluated {r['name']} [{time.time() - t0:.0f}s]", flush=True)
            dirty = True
        ev = store[key]
        ev["pot"] = potential_test(r)
        for k in ("f0", "f", "dfdt"):                 # p-values against the CURRENT reference
            ev["acc"][k].update(T.ref_pvalue(ev["acc"][k]["d"], ref[f"d_{k}"]))
        out.append(ev)
    if dirty and cache is not None:
        pickle.dump(store, open(cache, "wb"))
    return out


# ---- the driver -------------------------------------------------------------------------------
SCAN_A = np.round(np.arange(0.80, 1.2501, 0.01), 4)    # the basin scan of the Gaussian static fit
SCAN_H = np.arange(170.0, 340.1, 5.0)
NAMES = {("true", "sat"): "oracle: true f0 + true satellite",
         ("true", "static"): "true f0, static potential",
         ("gauss", "sat"): "Gaussian + true satellite (reference model)"}


def fit_name(f0, pot):
    if (f0, pot) in NAMES:
        return NAMES[(f0, pot)]
    model = "Gaussian (2 linear maps)" if f0 == "gauss" else f"NF {f0}p"
    return model + (", static" if pot == "static" else " + NN(t)")


_CTX = {}


def _init(z, w):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    _CTX.update(z=z, w=w)


def _job(job):
    f0, pot, state, kw = job
    return fit_model(_CTX["z"], _CTX["w"], f0, pot, state, tag=f"{f0}/{pot}", **kw)


def _cov_job(job):
    rec = job
    zt, wt = torch.tensor(_CTX["z"]), torch.tensor(_CTX["w"])
    m = fit_of(rec)
    t0 = time.time()
    rec["cov"], info = fit_cov(m, zt, wt)
    rec["info"].update(info, wall_hess=time.time() - t0)
    return rec


def scan_theta(z, w, f0="gauss", sat=False, As=SCAN_A, hs=SCAN_H, n_sub=4000):
    """NLL(A, h) of a 2-parameter model on a grid, on a fixed n_sub-star subsample.

    Multiplying the whole potential by A only rescales time (orbits in A Phi are the
    orbits in Phi run sqrt(A) times faster), so with t_obs known A plays the role the
    integration time played before: the likelihood is a COMB of separate basins in A
    (spacing ~0.07 here), which no local optimiser crosses.  Returns dict(As, hs, nll,
    minima = [(A, h, dNLL)] sorted, deepest first)."""
    from scipy.ndimage import minimum_filter
    idx = np.random.default_rng(0).choice(len(z), size=min(n_sub, len(z)), replace=False)
    nll = theta_nll(z[idx], w[idx], f0, sat)
    G = np.empty((len(As), len(hs)))
    with torch.no_grad():
        for i, A in enumerate(As):
            for j, h in enumerate(hs):
                G[i, j] = float(nll(torch.tensor([math.log(A), math.log(h)])))
    loc = (G == minimum_filter(G, size=3, mode="nearest"))
    mins = sorted(((float(As[i]), float(hs[j]), float(G[i, j] - G.min())) for i, j in zip(*np.where(loc))),
                  key=lambda m: m[2])
    return dict(As=As, hs=hs, nll=G, minima=mins, n_sub=len(idx), f0=f0, sat=sat)


def _stage1(z, w, zt, wt, ladder, t_start, log):
    """run_all steps 1-2: the basin scan, the 2-parameter fits, the nested static flows."""
    scan = scan_theta(z, w)
    log(f"  scan: {len(scan['minima'])} local minima, best (A, h) = {scan['minima'][0][:2]}  "
        f"[{time.time() - t_start:.0f}s]")
    recs = []
    cands = [fit_theta(z, w, "gauss", False, start=mn[:2]) for mn in scan["minima"][:3]]
    for c in cands:
        log(f"    refined on all stars from {c['start']}: A = {c['A']:.5f}, h = {c['h']:.2f}, NLL = {c['nll']:.2f}")
    g = min(cands, key=lambda c: c["nll"])
    recs.append(g)
    log(f"  Gaussian static: A = {g['A']:.5f}, h = {g['h']:.2f}  [{time.time() - t_start:.0f}s]")
    for f0, sat in (("true", True), ("true", False), ("gauss", True)):
        r = fit_theta(z, w, f0, sat, start=(g["A"], g["h"]))
        recs.append(r)
        log(f"  {fit_name(f0, r['pot'])}: A = {r['A']:.5f}, h = {r['h']:.2f}  [{time.time() - t_start:.0f}s]")
    prev = g["state"]
    stat = {"gauss": g}
    for n in ladder:
        m = warm(Fit(n, "static"), prev)
        if n == ladder[0]:
            m.set_ref(zt, wt)                     # affine flow = the Gaussian optimum
        J = lbfgs(m, zt, wt, max_iter=1500, reset=False)
        r = dict(f0=n, pot="static", A=m.A().item(), h=m.h().item(), cov=None, nll=J,
                 state={k: v.detach().clone() for k, v in m.state_dict().items()}, info={})
        recs.append(r); stat[n] = r; prev = r["state"]
        log(f"  NF {n}p static: A = {r['A']:.5f}, h = {r['h']:.2f}, NLL = {J:.2f}  [{time.time() - t_start:.0f}s]")
    return recs, stat, scan, cands


def run_all(N=20000, seed=3, workers=MAX_WORKERS, ladder=LADDER, nn_iter=1200, path=None, log=print):
    """Every fit of the notebook on the data set (N, seed); returns (and pickles to `path`)
    dict(z_obs, w_obs, fits = [fit records], starts = the 2-parameter search).

    1. Gaussian, static: its NLL scanned on an (A, h) grid on a 4000-star subsample (the
       likelihood is an alias comb in A, see scan_theta); the 3 deepest local minima refined
       on all stars, the best kept -> the basin.  Then from there: the oracle (true f0 + true
       satellite), the true f0 in the static potential, the Gaussian + true satellite.
    2. NF static: 4p from the Gaussian optimum, then 8p from the 4p optimum, 16p from 8p,
       32p from 16p (nested: each starts exactly at the smaller flow's optimum).
    3. In parallel: every "+NN" fit (Gaussian, 4/8/16/32p), each from its own static fit
       with the NN output at zero; a diagnostic Gaussian "+NN" fit whose NN starts AS the true
       satellite (is the free NN's answer an optimiser failure or what the likelihood
       prefers?); the Hessian errors of the static flows."""
    from multiprocessing import get_context
    t_start = time.time()
    z, w = make_data(N=N, seed=seed)
    zt, wt = torch.tensor(z), torch.tensor(w)
    p1 = None if path is None else path.replace(".pkl", "_stage1.pkl")
    if p1 is not None and os.path.exists(p1):
        recs, stat, scan, cands = pickle.load(open(p1, "rb"))
        log("  stage 1 (scan, 2-parameter fits, static flows) loaded from " + p1)
    else:
        recs, stat, scan, cands = _stage1(z, w, zt, wt, ladder, t_start, log)
        if p1 is not None:
            pickle.dump((recs, stat, scan, cands), open(p1, "wb"))
    jobs = [(f0, "nn", stat[f0]["state"], dict(max_iter=nn_iter)) for f0 in (*ladder[::-1], "gauss")]
    jobs.append(("gauss", "nn", stat["gauss"]["state"], dict(max_iter=nn_iter, sat_start=True)))
    with get_context("spawn").Pool(min(workers, len(jobs)), initializer=_init, initargs=(z, w)) as p:
        nn_res = p.map_async(_job, jobs, chunksize=1)
        cov_res = p.map_async(_cov_job, [stat[n] for n in ladder[::-1]], chunksize=1)
        nn_recs, cov_recs = nn_res.get(), cov_res.get()
    for r in cov_recs:
        for i, q in enumerate(recs):
            if q["f0"] == r["f0"] and q["pot"] == r["pot"]:
                recs[i] = r
    recs += nn_recs
    for r in recs:
        r["name"] = fit_name(r["f0"], r["pot"]) + (", NN started at the satellite" if r.get("start") == "satellite" else "")
        r["n_f0"] = {"true": 0, "gauss": 4}.get(r["f0"], r["f0"])
    out = dict(N=N, seed=seed, z_obs=z, w_obs=w, fits=recs, scan=scan, refine=cands, wall=time.time() - t_start,
               truth=dict(A=A_TRUE, h=H_TRUE, rho_dm=RHO_DM, t_sat=T_SAT, tau=TAU_SAT, kick=KICK,
                          t_obs=T_OBS, z_edge=Z_EDGE, alpha=ALPHA, n_hidden=N_HIDDEN))
    if path is not None:
        pickle.dump(out, open(path, "wb"))
    return out


# ---- the map window shared by the notebook and the pipeline -----------------------------------
DFDT_SCALE = 4.0      # df/dt coarse-grained at 4 x the local inter-star spacing (fit_tests)
Q_CLIP = 97.0         # the 2-D window holds 97 % of the stars in |z| and in |w - median|


def window(z_obs, w_obs):
    zc = np.percentile(np.abs(z_obs - np.median(z_obs)), Q_CLIP)
    wc = np.percentile(np.abs(w_obs - np.median(w_obs)), Q_CLIP)
    return (-zc, zc), (np.median(w_obs) - wc, np.median(w_obs) + wc)


def test_setup(out, n_ref=30, workers=MAX_WORKERS):
    """The comparison grid, the true maps and the reference (right-family refits on n_ref
    data sets, seeds 100...), as used by every test."""
    from experiments import fit_tests as T
    z, w = out["z_obs"], out["w_obs"]
    zlim, wlim = window(z, w)
    grid = T.Grid(z, w, zlim, wlim, DFDT_SCALE, T_OBS)
    truth = grid.maps(true_logf0, TDPot(A_TRUE, H_TRUE, sat=SAT_IN_DATA))
    ref_fits = seed_fits(range(100, 100 + n_ref), N=out["N"], workers=workers)
    ref = reference(grid, truth, ref_fits)
    return grid, truth, ref_fits, ref


def order(recs):
    """The notebook's order: the three references, then per f0 model static and + NN."""
    key = {("true", "sat"): 0, ("gauss", "sat"): 1, ("true", "static"): 2}

    def k(r):
        if (r["f0"], r["pot"]) in key:
            return (key[(r["f0"], r["pot"])], 0, 0)
        return (3, 0 if r["f0"] == "gauss" else int(r["f0"]),
                0 if r["pot"] == "static" else (2 if r.get("start") == "satellite" else 1))
    return sorted(recs, key=k)


def nn_at_satellite(nn, unit=0):
    """Set one hidden unit so that Phi_NN ~ the true satellite (a diagnostic start, mock only):
    v a sech^2(b (t/T - t_sat/T)) z/Z with b = T / (sqrt 2 tau) is a Gaussian pulse of width
    tau times a uniform force; v a = 1 makes S = Phi_sat / cap at the pulse peak.
    A Pulse is set to the truth exactly; a UniformNN by uniform_at_satellite."""
    if isinstance(nn, Pulse):
        with torch.no_grad():
            nn.kick.fill_(KICK); nn.ts.fill_(T_SAT / 100.0); nn.ltau.fill_(math.log(TAU_SAT))
        return nn
    if isinstance(nn, UniformNN):
        return uniform_at_satellite(nn)
    b = T_OBS / (math.sqrt(2.0) * TAU_SAT)
    nn.set_effective("a", unit, 0.2)
    nn.set_effective("b", unit, b)
    nn.set_effective("c", unit, -b * T_SAT / T_OBS)
    nn.set_effective("v", unit, 1.0 / 0.2)             # 5 > V_MAX = 3 when bounded: 2.9 then (a mock-only start)
    return nn


def uniform_at_satellite(nn, tau=TAU_SAT, n_iter=300):
    """Two hidden units of a UniformNN fitted (least squares in a(t)) to one Gaussian pulse with the
    satellite's kick and time and width tau.  At tau = TAU_SAT the peak equals the cap, which tanh
    reaches only at infinite weights; the fit gets within 0.2 % in a(t) (kick -3.98 km/s).
    Start: a bump v [tanh(b (t - t1)/T) - tanh(b (t - t2)/T)] of width t2 - t1 = sqrt(2 pi) tau."""
    t = torch.linspace(0.0, T_OBS, 3201, dtype=torch.float64)
    target = Pulse(KICK, T_SAT, tau).a(t).detach()
    At, ht = torch.tensor(A_TRUE), torch.tensor(H_TRUE)
    a_cap = float(ALPHA * _phi0_edge_t(At, ht) / Z_EDGE)
    half = 0.5 * math.sqrt(2 * math.pi) * tau
    b = T_OBS / (0.3 * tau)
    with torch.no_grad():
        nn.v.zero_()
        nn.b[:2] = b
        nn.c[0], nn.c[1] = -b * (T_SAT - half) / T_OBS, -b * (T_SAT + half) / T_OBS
        v = 0.5 * math.atanh(min(float(target.abs().max()) / a_cap, 0.99))
        nn.v[0], nn.v[1] = math.copysign(v, KICK), -math.copysign(v, KICK)
    ps = [nn.b, nn.c, nn.v]
    opt = torch.optim.LBFGS(ps, max_iter=n_iter, history_size=30, line_search_fn="strong_wolfe")
    keep = torch.zeros_like(nn.v); keep[:2] = 1.0           # the other units stay off

    def closure():
        opt.zero_grad()
        J = ((nn.a(t, At, ht) - target) ** 2).sum() / (target ** 2).sum()
        J.backward()
        for p in ps:
            p.grad.mul_(keep)
        return J
    opt.step(closure)
    return nn


# ---- errors of the "+NN" fits when the full marginal Hessian is not positive-definite ----------
def hessian_sub(model, zt, wt, skip=("nn.",), eps=1e-3):
    """hessian() over the parameters whose names do not start with any of `skip` (the others
    held at their fitted values)."""
    from torch.nn.utils import parameters_to_vector, vector_to_parameters
    named = [(n, p) for n, p in model.named_parameters()]
    act = [p for n, p in named if not n.startswith(tuple(skip))]
    for n, p in named:
        p.requires_grad_(not n.startswith(tuple(skip)))
    x0 = parameters_to_vector(act).detach().clone()
    Hm = np.empty((x0.numel(),) * 2)
    for j in range(x0.numel()):
        cols = []
        for sgn in (1.0, -1.0):
            x = x0.clone(); x[j] += sgn * eps
            vector_to_parameters(x, act)
            cols.append(_flat_grad(model, zt, wt, act)[1])
        Hm[:, j] = (cols[0] - cols[1]) / (2 * eps)
    vector_to_parameters(x0, act)
    for _, p in named:
        p.requires_grad_(True)
    return 0.5 * (Hm + Hm.T)


def nn_diagnostics(rec, z, w, full=False, S=None):
    """For a "+NN" fit: cov_cond = the (ln A, ln h) covariance with the NN FIXED at its fit (f0
    still marginalised: a lower bound on the real error), and if `full` the eigen-analysis of
    the full Hessian: its eigenvalues and the (A, h) share of the softest directions."""
    zt, wt = torch.tensor(np.asarray(z, float)), torch.tensor(np.asarray(w, float))
    m = fit_of(rec).set_errors(S)
    out = {}
    out["cov_cond"], out["info_cond"] = marginal_cov(hessian_sub(m, zt, wt))
    if full:
        Hm = hessian(m, zt, wt)
        lam, V = np.linalg.eigh(Hm)
        out["cov_full"], out["info_full"] = marginal_cov(Hm)
        out.update(eig=lam, eig_A=V[0], eig_h=V[1], H=Hm)
    return out


def _diag_job(job):
    rec, z, w, full = job
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    t0 = time.time()
    d = nn_diagnostics(rec, z, w, full)
    d.update(name=rec["name"], wall=time.time() - t0)
    print(f"  diagnostics of {rec['name']} [{time.time() - t0:.0f}s]", flush=True)
    return d


def nn_diag_all(out, path, workers=2):
    """nn_diagnostics of every "+NN" fit (the full eigen-analysis for the Gaussian ones), cached."""
    from multiprocessing import get_context
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    jobs = [(r, out["z_obs"], out["w_obs"], r["f0"] == "gauss") for r in out["fits"] if r["pot"] == "nn"]
    with get_context("spawn").Pool(min(workers, len(jobs))) as p:
        res = {d["name"]: d for d in p.map(_diag_job, jobs, chunksize=1)}
    pickle.dump(res, open(path, "wb"))
    return res


def attach_nn_diag(fits, diag):
    """Put cov_cond (the covariance with the NN fixed) on every "+NN" fit record."""
    for r in fits:
        if r["name"] in diag:
            r["cov_cond"] = diag[r["name"]]["cov_cond"]
    return fits


_EV = {}


def _ev_init(grid, truth, ref, n_null, threads=4):
    torch.set_num_threads(threads)
    torch.set_default_dtype(torch.float64)
    _EV.update(grid=grid, truth=truth, ref=ref, n_null=n_null)


def _ev_job(rec):
    t0 = time.time()
    ev = evaluate(rec, _EV["grid"], _EV["truth"], _EV["ref"], _EV["n_null"])
    print(f"  evaluated {rec['name']} [{time.time() - t0:.0f}s]", flush=True)
    return ev


def evaluate_parallel(recs, grid, truth, ref, cache, n_null=100, workers=2):
    """evaluate_all's cache filled by `workers` processes (the fits not cached yet)."""
    from multiprocessing import get_context
    store = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    key = lambda r: (r["name"], round(r["A"], 9), round(r["h"], 6), round(r["nll"], 4), grid.key, n_null)
    todo = [r for r in recs if key(r) not in store]
    if todo:
        slim = [{k: v for k, v in r.items() if k != "cov_cond"} for r in todo]
        by_name = {r["name"]: r for r in todo}
        with get_context("spawn").Pool(min(workers, len(todo)), initializer=_ev_init,
                                       initargs=(grid, truth, ref, n_null)) as p:
            for ev in p.imap_unordered(_ev_job, slim, chunksize=1):
                store[key(by_name[ev["name"]])] = ev
                pickle.dump(store, open(cache, "wb"))          # saved after every fit
    return evaluate_all(recs, grid, truth, ref, cache=cache, n_null=n_null)


# ---- held-out likelihood: does a fit describe NEW stars better than the truth? ------------------
TRUTH_REC = dict(name="truth", f0="true", pot="sat" if SAT_IN_DATA else "static", A=A_TRUE, h=H_TRUE,
                 state={"xA": torch.tensor(0.0), "xh": torch.tensor(0.0),
                        "g0": torch.tensor([0.0, SIGMA_Z, MU_W, SIGMA_W])})
HELDOUT_SEEDS = (4, 5, 6)


def nll_of(rec, z, w, S=None):
    """NLL of a FROZEN fit (potential and f0 as fitted) on the stars (z, w); with their measurement
    covariance `S` (make_data's info) the convolved likelihood of the observed stars."""
    zt, wt = torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float))
    with torch.no_grad():
        if S is not None:
            return float(fit_of(rec).set_errors(S).nll(zt, wt))
        zb, wb = TDPot.of(rec).back(zt, wt)
        return -float(rec_logf0(rec)(zb, wb).sum())


def heldout(rec, sets):
    """NLL(fit) - NLL(truth) on each held-out data set in `sets` [(z, w) or (z, w, info)]: overfitting
    shows as a fit that beats the truth on its own stars but loses to it on new ones."""
    return np.array([nll_of(rec, *zw) - nll_of(TRUTH_REC, *zw) for zw in sets])


# ---- the time-dependent-potential variants (what makes the NN find the satellite?) ------------
def pulse_scan(z, w, start, t_grid=np.arange(20.0, 781.0, 10.0), tau=10.0, n_sub=4000):
    """NLL of one pulse at each time t_s (kick fitted, width tau, A and h at the static fit, Gaussian
    f0 profiled) on a subsample: the pulse's NLL in t_s has local minima a vertical period apart."""
    from scipy.optimize import minimize_scalar
    idx = np.random.default_rng(0).choice(len(z), size=min(n_sub, len(z)), replace=False)
    zt, wt = torch.tensor(z[idx]), torch.tensor(w[idx])
    m = warm(Fit("gauss", "pulse"), start)
    out = []
    for ts in t_grid:
        def f(k):
            with torch.no_grad():
                m.nn.kick.fill_(k); m.nn.ts.fill_(ts / 100.0); m.nn.ltau.fill_(math.log(tau))
                return float(m.nll(zt, wt))
        r = minimize_scalar(f, bounds=(-15.0, 15.0), method="bounded", options=dict(xatol=0.05))
        out.append((float(ts), float(r.x), float(r.fun)))
    return np.array(out)


VARIANTS = (("nnu", 2), ("nnu", 4), ("nnu", 8), ("nnu", 24), ("nn", 1), ("nn", 2), ("nn", 4), ("nn", 8),
            ("pulse", 0))


def _variant_job(job):
    pot, nh, start, z, w, max_iter = job
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    t0 = time.time()
    kw = dict(n_hidden=nh or N_HIDDEN)
    scan = None
    if pot == "pulse":
        scan = pulse_scan(z, w, start)
        k = int(scan[:, 2].argmin())
        kw["pulse_init"] = (scan[k, 1], scan[k, 0], 10.0)
    r = fit_model(z, w, "gauss", pot, start, max_iter=max_iter, tag=f"{pot}{nh}", **kw)
    r["n_hidden"], r["pulse_scan"] = nh, scan
    r["name"] = {"nnu": f"Gaussian + uniform-force NN a(t), {nh} units ({3 * nh} params)",
                 "nn": f"Gaussian + NN(z,t), {nh} units ({4 * nh} params)",
                 "pulse": "Gaussian + one pulse (kick, time, width: 3 params)"}[pot]
    r["n_f0"] = 4
    if not np.all(np.isfinite(r["cov"])):          # no marginal error: the one with the NN held fixed
        r["cov_cond"] = nn_diagnostics(r, z, w)["cov_cond"]
    sets = [make_data(len(z), seed=s) for s in HELDOUT_SEEDS]
    r["heldout"] = heldout(r, sets)
    r["nll_vs_truth"] = r["nll"] - nll_of(TRUTH_REC, z, w)
    r["wall"] = time.time() - t0
    print(f"  {r['name']}: A = {r['A']:.4f}, h = {r['h']:.1f}, NLL - truth on its stars {r['nll_vs_truth']:.1f}, "
          f"on new stars {np.round(r['heldout'], 1)}  [{r['wall']:.0f}s]", flush=True)
    return r


def run_variants(out, path, variants=VARIANTS, workers=MAX_WORKERS, max_iter=1200):
    """Every time-dependent variant with the Gaussian f0 from the Gaussian static fit of `out`,
    each with its Hessian errors and the held-out NLL; cached (incrementally) to `path`."""
    from multiprocessing import get_context
    done = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    start = next(r for r in out["fits"] if r["f0"] == "gauss" and r["pot"] == "static")["state"]
    jobs = [(p, nh, start, out["z_obs"], out["w_obs"], max_iter) for p, nh in variants if (p, nh) not in done]
    if jobs:
        with get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            for r in pool.imap_unordered(_variant_job, jobs):
                done[(r["pot"], r["n_hidden"])] = r
                pickle.dump(done, open(path, "wb"))
    return [done[v] for v in variants if v in done]


def _alias_job(job):
    seed, tau, t_grid, N, at_truth = job
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    z, w = make_data(N, seed=seed)
    start = (Fit("gauss", "static").state_dict() if at_truth
             else fit_theta(z, w, "gauss", False, start=(A_TRUE, H_TRUE))["state"])
    sc = pulse_scan(z, w, start, t_grid=t_grid, tau=tau, n_sub=len(z))
    return seed, sc


def alias_scan(path, seeds=(3, 4, 5), tau=TAU_SAT, t_grid=np.arange(230.0, 571.0, 5.0), workers=2, N=20000,
               at_truth=False):
    """On all N stars of several data sets: the NLL of ONE pulse of width tau (= the truth's) as a
    function of its time t_s, kick fitted, A and h at the Gaussian static fit (or at the truth if
    `at_truth`: forward passes only, so N can be large) -- how far apart in likelihood the true kick
    time and its half-period aliases are.  Cached to `path`."""
    from multiprocessing import get_context
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    with get_context("spawn").Pool(min(workers, len(seeds))) as p:
        res = dict(p.map(_alias_job, [(s, tau, t_grid, N, at_truth) for s in seeds]))
    pickle.dump(res, open(path, "wb"))
    return res


# ---- optimiser or likelihood?  Every small family started AT the truth ------------------------------
#   Each family contains (a close copy of) the true satellite: from there, does the fit stay near the
#   satellite and end BELOW the fit from the static start (= the original fit missed it: optimiser), or
#   does it walk to an equally good or better wrong solution (= the 20k-star likelihood prefers it)?
TRUTH_STARTS = (("pulse", 0), ("nnu", 2), ("nnu", 4), ("nn", 1), ("nn", 2), ("nn", 4))
PULSE_TEETH = (300.0, 340.0, 430.0, 470.0, 520.0, 560.0)     # the 6 best teeth of the 4000-star scan


def _start_job(job):
    pot, nh, init, start, z, w, max_iter = job
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    t0 = time.time()
    kw = dict(n_hidden=nh or N_HIDDEN, tag=f"{pot}{nh} from {init}")
    if init == "satellite":
        kw["sat_start"] = True
    else:
        kw["pulse_init"] = init
    r = fit_model(z, w, "gauss", pot, start, max_iter=max_iter, **kw)
    r["n_hidden"], r["init"], r["n_f0"] = nh, init, 4
    r["name"] = {"nnu": f"Gaussian + uniform-force NN a(t), {nh} units ({3 * nh} params)",
                 "nn": f"Gaussian + NN(z,t), {nh} units ({4 * nh} params)",
                 "pulse": "Gaussian + one pulse (kick, time, width: 3 params)"}[pot]
    if not np.all(np.isfinite(r["cov"])):
        r["cov_cond"] = nn_diagnostics(r, z, w)["cov_cond"]
    sets = [make_data(len(z), seed=s) for s in HELDOUT_SEEDS]
    r["heldout"] = heldout(r, sets)
    r["nll_vs_truth"] = r["nll"] - nll_of(TRUTH_REC, z, w)
    r["wall"] = time.time() - t0
    print(f"  {r['name']} from {init}: A = {r['A']:.4f}, h = {r['h']:.1f}, NLL {r['info']['nll_start']:.2f} -> "
          f"{r['nll']:.2f}, on new stars {np.round(r['heldout'], 1)}  [{r['wall']:.0f}s]", flush=True)
    return r


def run_starts(out, path, workers=MAX_WORKERS, max_iter=1200):
    """(1) every family of TRUTH_STARTS started at the true satellite, (A, h, f0) at the reference fit;
    (2) the pulse started at each tooth of PULSE_TEETH (kick fitted on the scan, tau 10 Myr) on all the
    stars, (A, h, f0) at the Gaussian static fit.  Cached (incrementally) to `path`, keyed
    (pot, n_hidden, init)."""
    from multiprocessing import get_context
    done = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    ref = next(r for r in out["fits"] if r["f0"] == "gauss" and r["pot"] == "sat")["state"]
    stat = next(r for r in out["fits"] if r["f0"] == "gauss" and r["pot"] == "static")["state"]
    scan = pickle.load(open(path.replace("truthstart", "variants"), "rb"))[("pulse", 0)]["pulse_scan"]
    jobs = [(p, nh, "satellite", ref) for p, nh in TRUTH_STARTS]
    for ts in PULSE_TEETH:
        kick = float(scan[np.argmin(abs(scan[:, 0] - ts)), 1])
        jobs.append(("pulse", 0, (kick, ts, 10.0), stat))
    jobs = [(p, nh, i, s, out["z_obs"], out["w_obs"], max_iter) for p, nh, i, s in jobs if (p, nh, i) not in done]
    if jobs:
        with get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            for r in pool.imap_unordered(_start_job, jobs):
                done[(r["pot"], r["n_hidden"], r["init"])] = r
                pickle.dump(done, open(path, "wb"))
    return done
