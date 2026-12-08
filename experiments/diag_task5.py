"""Task 5 of the error-diagnosis extension: the error of the fitted potential against the quality of the data.

    SNN_CASE=<shifted|w10_20> nice /usr/bin/python3 -m experiments.diag_task5 [smoke|local|full]

The model is the standard one WITHOUT the time-dependent potential: the true DF family + the static potential
(rho_dm, h), the convolved likelihood, satellite_nn's own optimiser and Hessian errors; every fit starts at the true
(rho_dm, h) with a generic DF start (EM on the back-integrated stars).  Three sweeps, SEEDS data sets each:

  "N"      the number of stars, N_LADDER (the N = 20000 points are the cached production fits of the notebooks)
  "scale"  every catalogue uncertainty of the error model (parallax, proper motion, radial velocity) multiplied by
           SCALES before the noise is drawn and before the covariance is built (observe_scaled), N = BASE_N stars
  "zmax"   the spatial coverage: only stars with |z_obs| < z_max are kept, always BASE_N of them (so the sweep
           changes the coverage and not the number of stars).  A cut sample needs the likelihood of a SELECTED
           star, p(x) / P(|z| < z_max): TruncFit adds N ln P_sel, with P_sel = the model's own f(z, w, t_obs) =
           f0(B(z, w)) integrated over the window (Simpson in z, trapezoid in w, back-integrated like the stars).
           The selection is on the observed z, P_sel on the error-free density: at z_max >= 300 pc sigma_z is
           1 - 5 pc and the difference is of order (sigma_z / z_max)^2.

Per fit: (rho_dm, h), the covariance, and the Task 3 metrics (potential_metrics) on a FIXED range |z| <= Z_REF =
600 pc (comparable between points) and on the sample's own range.  Results: results/DIAG_task5_<case>.json.
"""
import math
import os
import sys
import time

from experiments import diag_common as DC          # first: threads

import numpy as np                                  # noqa: E402
import torch                                        # noqa: E402

from experiments import gaia_errors as GE           # noqa: E402
from experiments import potential_metrics as PM    # noqa: E402
from experiments import satellite_nn as S           # noqa: E402

SEEDS = (122, 3, 7)
N_LADDER = (1250, 2500, 5000, 10000, 20000)
BASE_N = 5000
SCALES = (0.5, 1.0, 2.0, 4.0)
ZMAXS = (300.0, 450.0, 600.0, 900.0)             # + "none": the uncut N = BASE_N sample of the N sweep
Z_REF = 600.0
N_GEN = 12000                                        # stars generated for a z_max sample of BASE_N


def observe_scaled(z, w, rng, scale=1.0):
    """gaia_errors.observe (analytic model) with the three catalogue uncertainties multiplied by `scale`; the same
    random draws in the same order, so scale = 1 returns exactly gaia_errors.observe's stars."""
    z, w = np.asarray(z, float), np.asarray(w, float)
    N = len(z)
    r = GE.R_CYL * np.sqrt(rng.random(N))
    d = np.hypot(r, z)
    sinb, cosb = z / d, r / d
    dm = 5.0 * np.log10(d / 10.0) + GE.extinction(d, sinb)
    MG = GE.draw_MG(N, rng)
    for _ in range(200):
        bad = MG + dm - GE.G_MINUS_GRVS > GE.G_RVS_LIM
        if not bad.any():
            break
        MG[bad] = GE.draw_MG(int(bad.sum()), rng)
    G = MG + dm
    s_plx = GE.sigma_plx(G, rng)
    s_mu = GE.PM_OVER_PLX * s_plx
    s_rv = GE.sigma_rv(G - GE.G_MINUS_GRVS, rng)
    s_plx, s_mu, s_rv = scale * s_plx, scale * s_mu, scale * s_rv
    u = rng.normal(0.0, GE.SIG_U, N)
    d_kpc = d / 1000.0
    plx_o = 1.0 / d_kpc + rng.normal(0.0, s_plx)
    vr_o = u * cosb + w * sinb + rng.normal(0.0, s_rv)
    mub_o = (-u * sinb + w * cosb) / (GE.KAPPA * d_kpc) + rng.normal(0.0, s_mu)
    d_o = 1.0 / plx_o
    z_o = 1000.0 * d_o * sinb
    vb_o = GE.KAPPA * mub_o * d_o
    w_o = vr_o * sinb + vb_o * cosb
    f = s_plx / plx_o
    Sg = np.c_[(z_o * f) ** 2, (sinb * s_rv) ** 2 + (GE.KAPPA * d_o * cosb * s_mu) ** 2 + (vb_o * cosb * f) ** 2,
               z_o * vb_o * cosb * f ** 2]
    return z_o, w_o, Sg


def make(N, seed, scale=1.0):
    z, w = S.make_data(N, seed=seed, errors=False)
    return observe_scaled(z, w, np.random.default_rng(10_000_000 + seed), scale)


class TruncFit(S.Fit):
    """satellite_nn.Fit for a sample cut at |z_obs| < z_max (module docstring): nll = Fit.nll + N ln P_sel."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.qz = None

    def set_trunc(self, zmax, dz=7.5, dw=2.0, wmax=140.0):
        nz = 2 * int(round(zmax / dz)) + 1
        zq = np.linspace(-zmax, zmax, nz)
        sz = np.ones(nz); sz[1:-1:2] = 4.0; sz[2:-1:2] = 2.0
        sz *= (zq[1] - zq[0]) / 3.0
        wq = S.MU_W + np.arange(-wmax, wmax + 0.5 * dw, dw)
        sw = np.full(len(wq), dw); sw[[0, -1]] = 0.5 * dw
        Z, W = np.meshgrid(zq, wq, indexing="ij")
        self.qz, self.qw = torch.tensor(Z.ravel()), torch.tensor(W.ravel())
        self.qlw = torch.tensor(np.log(np.outer(sz, sw).ravel()))
        return self

    def log_psel(self):
        zb, wb = self.cloud(self.qz, self.qw)
        return torch.logsumexp(self.logf0_t(zb, wb) + self.qlw, 0)

    def nll(self, zt, wt):
        J = super().nll(zt, wt)
        return J if self.qz is None else J + len(zt) * self.log_psel()


def fit(z, w, Sg, zmax=None):
    """The static true-family fit from the true (rho_dm, h); returns the summary of one point."""
    zt, wt = DC.tens(z, w)
    m = TruncFit(S.TRUE_F0, "static").set_errors(Sg)
    if zmax is not None:
        m.set_trunc(zmax)
    with torch.no_grad():
        DC.reset_f0(m, *m.cloud(zt, wt), len(zt))
    r = DC.fit_with_cov(m, zt, wt)
    return summary(r, z, zmax, r["info"]["n_eval"], r["info"]["wall_fit"] + r["info"]["wall_hess"])


def summary(r, z, zmax=None, n_eval=None, wall=None):
    rec = dict(A=r["A"], h=r["h"], cov=r["cov"], pot="static")
    sA, sh, co = DC._sig(r["cov"], rec)
    own = min(PM.z_range(z), zmax) if zmax is not None else PM.z_range(z)
    return dict(N=len(z), A=r["A"], h=r["h"], sig_A=sA, sig_h=sh, corr=co, nsig=DC.nsigma(rec, r["cov"]), nll=r["nll"],
                n_eval=n_eval, wall=wall, newton_dec=r["info"].get("newton_dec"),
                ref={k[:-7]: v for k, v in PM.metrics(rec, Z_REF).items() if k.endswith("_static")},
                own={k[:-7]: v for k, v in PM.metrics(rec, own).items() if k.endswith("_static")}, own_range=own)


def run(mode):
    st = DC.Store(f"results/DIAG_task5_{S.CASE}.json")
    t0 = time.time()

    def do(key, job):
        if key not in st:
            st.put(key, job())
            r = st[key]
            DC.log(f"{key}: N {r['N']}, A {r['A']:.3f} +- {r['sig_A']:.3f}, h {r['h']:.1f} +- {r['sig_h']:.1f}, "
                   f"Phi rel rms {r['ref']['rel_rms']:.4f}, K_z rel rms {r['ref']['kz_rms']:.4f}  [{(time.time() - t0) / 60:.0f} min]")
    for seed in SEEDS:
        for N in N_LADDER:
            if N == 20000 and os.path.exists(f"results/{DC.PREFIX}_cmp_s{seed}.pkl"):
                z, _, _, res = DC.load_set(seed)
                do(f"N|{N}|s{seed}", lambda: summary(res["1"], z, None, res["1"]["info"]["n_eval"], res["1"]["info"]["wall_fit"]))
            else:
                do(f"N|{N}|s{seed}", lambda: fit(*make(N, seed)))
    for seed in SEEDS:
        for k in SCALES:
            if k == 1.0:
                st.put(f"scale|{k}|s{seed}", st[f"N|{BASE_N}|s{seed}"])
            else:
                do(f"scale|{k}|s{seed}", lambda: fit(*make(BASE_N, seed, k)))
    for seed in SEEDS:
        for zm in ZMAXS:
            def job():
                z, w, Sg = make(N_GEN, seed)
                keep = np.where(np.abs(z) < zm)[0][:BASE_N]
                return fit(z[keep], w[keep], Sg[keep], zm)
            do(f"zmax|{zm}|s{seed}", job)
        st.put(f"zmax|none|s{seed}", st[f"N|{BASE_N}|s{seed}"])


def smoke():
    # 1. scale = 1 is gaia_errors.observe
    z0, w0, info = S.make_data(2000, seed=7)
    z1, w1, S1 = make(2000, 7)
    assert np.array_equal(z0, z1) and np.array_equal(w0, w1) and np.array_equal(info["S"], S1), "observe_scaled != observe"
    _, _, S4 = make(2000, 7, 4.0)
    DC.log(f"smoke: observe_scaled(1) == gaia_errors.observe; median sigma_z, sigma_w x4: "
           f"{np.median(np.sqrt(S4[:, 0] / S1[:, 0])):.2f}, {np.median(np.sqrt(S4[:, 1] / S1[:, 1])):.2f}")
    # 2. the selection integral: converged in the quadrature step?  right against a big sample?
    zb, wb = S.make_data(400000, seed=99, errors=False)
    for zm in (300.0, 600.0, 1200.0):
        row = []
        for A, h in ((1.0, 250.0), (1.3, 200.0)):
            vals = []
            for dz, dw in ((15.0, 4.0), (7.5, 2.0), (3.75, 1.0)):
                m = TruncFit(S.TRUE_F0, "static", A, h).set_trunc(zm, dz, dw)
                with torch.no_grad():
                    m.mix.ls.copy_(m.mix.to_ls(torch.tensor([[S.SIGMA_Z, S.SIGMA_W]])))
                    m.mix.m.copy_(torch.tensor([0.0, S.MU_W / (S.SIGMA_W * m.mix.U)]))
                    vals.append(float(m.log_psel()))
            row.append(vals)
        frac = float(np.mean(np.abs(zb) < zm))
        DC.log(f"smoke: z_max {zm:.0f}: ln P_sel at the truth, steps (15, 4) / (7.5, 2) / (3.75, 1): "
               + " ".join(f"{v:.6f}" for v in row[0]) + f"; ln(fraction of 400000 true stars) {math.log(frac):.6f} +- "
               f"{math.sqrt((1 - frac) / frac / 4e5):.6f};  at (1.3, 200): " + " ".join(f"{v:.6f}" for v in row[1]))
    # 3. timing
    t0 = time.time()
    r = fit(*make(1250, 7))
    t_n = time.time() - t0
    t0 = time.time()
    z, w, Sg = make(3000, 7)
    keep = np.where(np.abs(z) < 450.0)[0][:1250]
    rz = fit(z[keep], w[keep], Sg[keep], 450.0)
    t_z = time.time() - t0
    DC.log(f"smoke: N = 1250 fit {t_n:.0f}s ({r['n_eval']} evals): A {r['A']:.3f} +- {r['sig_A']:.3f}, h {r['h']:.0f} +- {r['sig_h']:.0f}; "
           f"cut at 450 pc {t_z:.0f}s ({rz['n_eval']} evals): A {rz['A']:.3f} +- {rz['sig_A']:.3f}, h {rz['h']:.0f} +- {rz['sig_h']:.0f}")
    # per evaluation ~1 s of overhead + 3.2e-5 s per back-integrated point (5 per star, + the selection grid)
    ev = lambda n_pts: 1.0 + 3.2e-5 * n_pts
    n_ev = max(r["n_eval"], rz["n_eval"]) + 12
    est = 3 * n_ev * (sum(ev(5 * n) for n in N_LADDER[:-1]) + 3 * ev(5 * BASE_N)
                      + sum(ev(5 * BASE_N + (2 * zm / 7.5 + 1) * 141) for zm in ZMAXS)) / 60
    DC.Store("results/DIAG_smoke_task5.json").put(S.CASE, dict(t_fit_1250=t_n, t_fit_cut_1250=t_z, est_local_min=est))
    DC.log(f"ESTIMATE local batch: {est:.0f} min (N ladder + error scales + {len(ZMAXS)} z_max x 3 data sets)")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "local"
    smoke() if mode == "smoke" else run(mode)
