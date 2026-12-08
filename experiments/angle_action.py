"""Angle-action variables (J, theta) for the 1-D vertical problem.

Hamiltonian (per unit mass), z [pc], w [km/s], Phi [(km/s)^2]:
    H(z, w) = w^2/2 + Phi(z),   Phi = sum_k 4 pi G rho_k h_k^2 log cosh(z/h_k)
    (thin, thick, gas sheets + the DM sheet of scale height h)

For a bound orbit of energy E (turning point z_max: Phi(z_max) = E):
    action      J(E)  = (1/2pi) oint w dz = (2/pi) int_0^zmax sqrt(2(E-Phi)) dz
    period      T(E)  = 4 int_0^zmax dz / sqrt(2(E-Phi))
    frequency   Om(E) = 2pi / T(E) = dE/dJ
    angle       theta = Om(E) * (time since the last upward midplane crossing)
                (theta = 0 at z=0, w>0; pi/2 at z=+zmax; pi at z=0, w<0; ...)

Both integrals are made regular at the turning point by z = zmax sin(u):
    dz / sqrt(2(E-Phi(z))) -> zmax cos(u) du / sqrt(2(E-Phi(zmax sin u))),
whose integrand stays finite as u -> pi/2.

Internal time unit is pc/(km/s) (= 1/1.0227 Myr); helpers convert to Myr.
The map is canonical: dz dw = dJ dtheta, so a phase-space DENSITY has the same
value in both coordinate systems (no Jacobian).
"""
import math

import numpy as np

from experiments.common import sim

MYR = sim.MYR_TO_TUNIT                   # internal time units per Myr
_FOUR_PI_G = 4.0 * math.pi * sim.G
_BARYONS = ((sim.rho0_thin, sim.h_thin_pc), (sim.rho0_thick, sim.h_thick_pc),
            (sim.rho0_gas, sim.h_gas_pc))
_U, _WU = np.polynomial.legendre.leggauss(96)   # Gauss-Legendre nodes on [-1, 1]


def phi(z, h):
    """Phi(z) [(km/s)^2] for DM scale height h [pc] (or a hop_hdm.Pot)."""
    z = np.abs(np.asarray(z, dtype=float))
    if hasattr(h, "dm"):
        return h.phi(z)
    return sum(_FOUR_PI_G * r * hh ** 2 * (z / hh + np.log1p(np.exp(-2 * z / hh)) - math.log(2))
               for r, hh in _BARYONS + ((sim.rho_DM, float(h)),))


def dphi(z, h):
    """dPhi/dz [(km/s)^2 / pc]."""
    z = np.asarray(z, dtype=float)
    if hasattr(h, "dm"):
        return h.dphi_np(z)
    return sum(_FOUR_PI_G * r * hh * np.tanh(z / hh)
               for r, hh in _BARYONS + ((sim.rho_DM, float(h)),))


def nu0(h):
    """Midplane (harmonic) frequency sqrt(Phi''(0)) [rad / internal time]."""
    if hasattr(h, "dm"):
        return math.sqrt(float(dphi(1e-3, h)) / 1e-3)
    return math.sqrt(_FOUR_PI_G * sum(r for r, _ in _BARYONS + ((sim.rho_DM, h),)))


def zmax_of_E(E, h, iters=80):
    """Turning point Phi(zmax) = E (vectorised bisection)."""
    E = np.asarray(E, dtype=float)
    lo = np.zeros_like(E)
    hi = np.full_like(E, 1.0)
    while np.any(phi(hi, h) < E):                    # bracket
        hi = np.where(phi(hi, h) < E, 2 * hi, hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        up = phi(mid, h) < E
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return 0.5 * (lo + hi)


def _quad_u(E, zm, h, u_hi, kind):
    """int_0^{u_hi} g(u) du with z = zm sin u; kind 'time' -> dz/w, 'action' -> w dz."""
    E, zm, u_hi = (np.asarray(a, dtype=float)[..., None] for a in (E, zm, u_hi))
    u = 0.5 * u_hi * (_U + 1.0)                     # nodes mapped to [0, u_hi]
    z = zm * np.sin(u)
    w2 = np.maximum(2.0 * (E - phi(z, h)), 0.0)
    dz = zm * np.cos(u)
    if kind == "time":
        # dz / w : finite at u->pi/2 since w ~ cos u there; guard the 0/0
        g = np.where(w2 > 0, dz / np.sqrt(np.where(w2 > 0, w2, 1.0)),
                     1.0 / np.sqrt(np.maximum(dphi(zm, h) * zm, 1e-300)))
    else:
        g = np.sqrt(w2) * dz
    return (0.5 * u_hi[..., 0]) * np.sum(_WU * g, axis=-1)


def J_T_of_E(E, h):
    """Action J [pc km/s], period T [internal], frequency Om [rad/internal] of energy E."""
    E = np.asarray(E, dtype=float)
    zm = zmax_of_E(E, h)
    half = np.full_like(E, 0.5 * math.pi)
    J = (2.0 / math.pi) * _quad_u(E, zm, h, half, "action")
    T = 4.0 * _quad_u(E, zm, h, half, "time")
    return J, T, 2.0 * math.pi / T


class Tables:
    """Monotone E <-> J <-> Om lookup tables for one h (fast interpolation)."""

    def __init__(self, h, E_max=None, n=1500):
        self.h = h if hasattr(h, "dm") else float(h)
        E_max = E_max or float(phi(3000.0, h))
        self.E = np.geomspace(1e-4, E_max, n)
        self.J, self.T, self.Om = J_T_of_E(self.E, h)

    def E_of_J(self, J):
        return np.interp(J, self.J, self.E)

    def Om_of_J(self, J):
        """Om(J) [rad / internal time]; harmonic limit nu0 as J -> 0."""
        return np.interp(J, np.r_[0.0, self.J], np.r_[nu0(self.h), self.Om])

    def Om_myr(self, J):
        """Om(J) in rad / Myr."""
        return self.Om_of_J(J) * MYR


def to_angle_action(z, w, h, tab=None):
    """(z, w) -> dict(E, J, theta, Om, zmax).  theta in [0, 2pi)."""
    z, w = np.asarray(z, dtype=float), np.asarray(w, dtype=float)
    E = 0.5 * w ** 2 + phi(z, h)
    zm = zmax_of_E(E, h)
    J, T, Om = J_T_of_E(E, h)
    u = np.arcsin(np.clip(np.abs(z) / np.maximum(zm, 1e-300), 0.0, 1.0))
    tau = _quad_u(E, zm, h, u, "time")              # time from z=0 to |z|
    q = Om * tau                                    # in [0, pi/2]
    up = w >= 0
    theta = np.where(z >= 0, np.where(up, q, math.pi - q),
                     np.where(up, 2 * math.pi - q, math.pi + q))
    return dict(E=E, J=J, theta=np.mod(theta, 2 * math.pi), Om=Om, zmax=zm)


def from_angle_action(J, theta, h, tab=None, iters=60):
    """(J, theta) -> (z, w): invert theta = Om * tau(z) on the right quarter."""
    tab = tab or Tables(h)
    J, theta = np.broadcast_arrays(np.asarray(J, float), np.mod(np.asarray(theta, float), 2 * math.pi))
    E = tab.E_of_J(J)
    zm = zmax_of_E(E, h)
    _, T, Om = J_T_of_E(E, h)
    quarter = np.floor(theta / (0.5 * math.pi)).astype(int) % 4
    r = theta - quarter * 0.5 * math.pi
    q = np.where(quarter % 2 == 0, r, 0.5 * math.pi - r)   # angle measured from z=0
    target = q / Om
    lo, hi = np.zeros_like(E), np.full_like(E, 0.5 * math.pi)
    for _ in range(iters):                                 # bisection in u
        mid = 0.5 * (lo + hi)
        small = _quad_u(E, zm, h, mid, "time") < target
        lo, hi = np.where(small, mid, lo), np.where(small, hi, mid)
    az = zm * np.sin(0.5 * (lo + hi))
    aw = np.sqrt(np.maximum(2.0 * (E - phi(az, h)), 0.0))
    sz = np.where(quarter < 2, 1.0, -1.0)                  # z>0 for theta in [0, pi)
    sw = np.where((quarter == 0) | (quarter == 3), 1.0, -1.0)
    return sz * az, sw * aw


def leapfrog(z, w, t_myr, h, dt_myr=0.5):
    """Forward KDK leapfrog in the static potential (numpy, for checks)."""
    z, w = np.array(z, float), np.array(w, float)
    n = int(round(t_myr / dt_myr)); dt = t_myr / n * MYR
    for _ in range(n):
        w -= 0.5 * dt * dphi(z, h); z += dt * w; w -= 0.5 * dt * dphi(z, h)
    return z, w


def fourier_in_theta(J, theta, weights=None, J_edges=None, m_max=4):
    """Angle Fourier coefficients of a sample (or weighted grid) in J bins:
    c_m(J) = < e^{-i m theta} > per bin, so |c_m| is the fractional m-th
    harmonic amplitude and arg(c_m) its phase."""
    J_edges = np.quantile(J, np.linspace(0, 1, 21)) if J_edges is None else J_edges
    wts = np.ones_like(J) if weights is None else weights
    k = np.clip(np.digitize(J, J_edges) - 1, 0, len(J_edges) - 2)
    Jc = 0.5 * (J_edges[1:] + J_edges[:-1])
    c = np.zeros((m_max + 1, len(Jc)), complex)
    for b in range(len(Jc)):
        s = k == b
        W = wts[s].sum()
        for m in range(m_max + 1):
            c[m, b] = np.sum(wts[s] * np.exp(-1j * m * theta[s])) / max(W, 1e-300)
    return Jc, c
