"""Gaia-DR3-like measurement errors for the vertical phase-space mock (satellite_nn, SNN_ERRORS = 1).

The mock is one-dimensional: every star has a height z and a vertical velocity w.  Gaia does not measure
either.  It measures a parallax, two proper motions and a radial velocity, with uncertainties set by the
star's apparent magnitude; z and w are built from them, and so are their errors.  observe() does exactly
that, star by star:

  GEOMETRY.  Each star gets a horizontal offset from the Sun, r, uniform in a disc of radius R_CYL = 250 pc
  (the usual Sun-centred cylinder of the snail papers), so its distance is d = sqrt(r^2 + z^2) and its
  Galactic latitude has sin b = z / d.  Stars in the plane are seen edge-on (b ~ 0), stars high above it
  towards the poles (b ~ 90 deg).  The Sun's own height (20.8 pc) and velocity (7.25 km/s) are known
  corrections, not random errors, and are not drawn.

  MAGNITUDE.  Absolute magnitude M_G from a two-part luminosity function of the stars Gaia measures a
  radial velocity for: 75 % main sequence, dN/dM_G ~ 10^(0.3 M_G) on [-0.5, 6.5], and 25 % red clump /
  giants, N(0.5, 0.4).  Apparent G = M_G + 5 log10(d / 10 pc) + A_G, with the extinction of a dust layer of
  scale height 100 pc and 0.7 mag/kpc in the plane.  Every star of the dynamical sample must have a radial
  velocity (DR3: G_RVS = G - 0.5 <= 14), so M_G is RE-DRAWN for a star that would be too faint at its
  distance: far stars are intrinsically brighter.  This conditions the magnitudes on being in the sample; it
  does NOT remove stars (a magnitude-limited selection function is a separate systematic, not modelled).

  UNCERTAINTIES (Gaia DR3 median values, as functions of magnitude; star-to-star log-normal scatter on top):
    parallax     sigma_plx(G)   = 0.020 mas at G <= 13, 0.030 at 15, 0.071 at 17, 0.50 at 20
                                  (Lindegren et al. 2021), scatter 0.08 dex (scanning law, colour)
    proper motion sigma_mu      = 1.05 sigma_plx  [mas/yr per mas]
    radial velocity sigma_vr(G_RVS) = 0.32 km/s at G_RVS <= 9, 1.3 at 12, 6.4 at 14 (Katz et al. 2023),
                                  scatter 0.15 dex (spectral type: hot stars are worse)
  Nothing in Gaia's error budget depends on the star's velocity itself; the velocity enters only through
  the distance error (below), and through binarity / variability (not modelled).

  OBSERVABLES AND NOISE.  With u the star's horizontal velocity along the line of sight (a nuisance,
  N(0, 35 km/s), needed only because it mixes into the radial velocity and the latitude proper motion):
      parallax    plx = 1000 / d [mas]           -> plx + N(0, sigma_plx)
      radial vel. v_r = u cos b + w sin b         -> v_r + N(0, sigma_vr)
      latitude PM mu_b = (-u sin b + w cos b) / (kappa d)   -> mu_b + N(0, sigma_mu),   kappa = 4.74 km/s per mas/yr kpc
  The observed height and velocity are rebuilt from the noisy observables as a catalogue user would:
      z_obs = sin b / plx_obs,     w_obs = v_r,obs sin b + kappa mu_b,obs cos b / plx_obs.
  So the z error is the distance error (Gaussian in parallax, hence asymmetric in z, growing as z^2 through
  sigma_d = d^2 sigma_plx); the w error is the radial-velocity error at high latitude, the proper-motion
  error (tiny) in the plane, plus the distance error times the tangential velocity v_b: that last term makes
  sigma_w grow with the star's velocity and CORRELATES the z and w errors, since both come from the parallax.

  THE COVARIANCE THE FIT USES.  Per star, the linear propagation at the observed values (what a catalogue
  gives; the fit assumes it Gaussian in (z, w), one of the approximations the mock tests):
      var z   = (z_obs f)^2,                      f = sigma_plx / plx_obs
      var w   = (sin b sigma_vr)^2 + (kappa d cos b sigma_mu)^2 + (v_b cos b f)^2
      cov z w = z_obs v_b cos b f^2.

Typical values this gives (see gaia_errors_plots.error_table): sigma_z from ~1 pc near the plane to ~25 pc
at |z| = 1 kpc; sigma_w ~ 0.1 km/s in the plane (proper-motion limited) rising to 1-4 km/s at |z| ~ 1 kpc
(radial-velocity limited, fainter stars).  The noise therefore sits where the h_dm information is: in
the high-|z| tail.

TWO ERROR MODELS (ERR_MODEL, env SNN_ERR_MODEL; satellite_steps.PREFIX gets "G" for the second so caches never mix):
  "analytic"  (2026-11-19, the model above; every fit of November 2026).
  "catalogue" (2026-11-26, USER: "the errors should be like Gaia's, the trends as well as the scale"): the star's
              magnitude and its three catalogue uncertainties (sigma_plx, sigma_mu_b, sigma_vr) are those of a REAL
              Gaia DR3 star with a radial velocity drawn at random from the ones at the same distance and latitude
              (bins of 25 pc in d and 0.2 in |sin b|; data/gaia_dr3_rvs_cones.csv via gaia_compare.gaia_sample, the
              same cylinder as the mock).  This carries Gaia's actual magnitude distribution at each distance -- the
              analytic model's luminosity function makes the far stars ~3 mag too bright, so its radial-velocity
              errors at |z| > 300 pc are 2-5x too small and fall with height where Gaia's rise -- together with the
              error-magnitude correlations and the sigma_vr scatter with spectral type.  The geometry, the noise draw,
              the rebuilt (z_obs, w_obs) and the covariance are the same as above; the uncertainties still do not
              depend on the star's velocity (Gaia's do not), the velocity enters through the distance error as above.
"""
import math
import os

import numpy as np

ERR_MODEL = os.environ.get("SNN_ERR_MODEL", "analytic")        # "analytic" | "catalogue" (module docstring)
KAPPA = 4.740470                     # km/s per (mas/yr kpc)
R_CYL = 250.0                        # horizontal radius of the sample cylinder around the Sun [pc]
SIG_U = 35.0                         # dispersion of the horizontal velocity along the line of sight [km/s]
G_RVS_LIM = 14.0                     # the DR3 radial-velocity limit [G_RVS]
G_MINUS_GRVS = 0.5                   # G - G_RVS of a typical (red) star
MS_RANGE, MS_SLOPE = (-0.5, 6.5), 0.3        # main sequence: dN/dM_G ~ 10^(MS_SLOPE M_G) on MS_RANGE
F_GIANT, GIANT_MG, GIANT_SD = 0.25, 0.5, 0.4  # red clump / giants: weight, mean and sd of M_G
A_PER_KPC, H_DUST = 0.7, 100.0       # extinction in the plane [mag/kpc], dust scale height [pc]
PLX_G, PLX_LOG = (13.0, 15.0, 17.0, 20.0), (-1.70, -1.52, -1.15, -0.30)     # log10 sigma_plx [mas] vs G
RV_G, RV_LOG = (9.0, 12.0, 14.0), (math.log10(0.32), math.log10(1.3), math.log10(6.4))   # log10 sigma_vr vs G_RVS
PM_OVER_PLX = 1.05                   # sigma_mu [mas/yr] / sigma_plx [mas]
PLX_SCATTER, RV_SCATTER = 0.08, 0.15  # star-to-star scatter about the median relations [dex]


def sigma_plx(G, rng=None):
    """Parallax uncertainty [mas] of stars of apparent magnitude G (DR3 medians, log-normal scatter)."""
    lg = np.interp(G, PLX_G, PLX_LOG)
    if rng is not None:
        lg = lg + rng.normal(0.0, PLX_SCATTER, np.shape(G))
    return 10.0 ** lg


def sigma_rv(G_rvs, rng=None):
    """Radial-velocity uncertainty [km/s] at G_RVS (DR3 medians, log-normal scatter)."""
    lg = np.interp(G_rvs, RV_G, RV_LOG)
    if rng is not None:
        lg = lg + rng.normal(0.0, RV_SCATTER, np.shape(G_rvs))
    return 10.0 ** lg


def extinction(d, sinb):
    """A_G [mag] along a line of sight of length d [pc] at latitude b through a dust layer exp(-|z|/H_DUST),
    A_PER_KPC per kpc in the plane."""
    s = np.maximum(np.abs(sinb), 1e-6)
    return A_PER_KPC / 1000.0 * H_DUST / s * (1.0 - np.exp(-d * s / H_DUST))


def draw_MG(n, rng):
    """Absolute magnitudes from the two-part luminosity function."""
    giant = rng.random(n) < F_GIANT
    lo, hi = MS_RANGE
    u = rng.random(n)
    ms = np.log10(10.0 ** (MS_SLOPE * lo) + u * (10.0 ** (MS_SLOPE * hi) - 10.0 ** (MS_SLOPE * lo))) / MS_SLOPE
    return np.where(giant, rng.normal(GIANT_MG, GIANT_SD, n), ms)


_CAT = {}


def _catalogue():
    """The Gaia DR3 stars of the cylinder (gaia_compare.gaia_sample) grouped by (distance bin, |sin b| bin), loaded once."""
    if not _CAT:
        from experiments import gaia_compare as GC             # (imports this module: keep the import local)
        g = GC.gaia_sample()
        ok = np.isfinite(g["G"]) & np.isfinite(g["sigma_plx"]) & np.isfinite(g["sigma_mub"]) & np.isfinite(g["sigma_vr"])
        key = _cat_bins(g["d"][ok], g["sinb"][ok])
        order = np.argsort(key, kind="stable")
        uniq, first, count = np.unique(key[order], return_index=True, return_counts=True)
        _CAT.update(G=g["G"][ok], s_plx=g["sigma_plx"][ok], s_mu=g["sigma_mub"][ok], s_rv=g["sigma_vr"][ok], d=g["d"][ok],
                    groups={int(k): order[i:i + n] for k, i, n in zip(uniq, first, count)})
    return _CAT


CAT_DBIN, CAT_SBINS = 25.0, 5                   # the (d, |sin b|) bins of the catalogue draw


def _cat_bins(d, sinb):
    return (np.minimum(d // CAT_DBIN, 1300.0 // CAT_DBIN).astype(int) * CAT_SBINS
            + np.minimum((np.abs(sinb) * CAT_SBINS).astype(int), CAT_SBINS - 1))


def catalogue_errors(d, sinb, rng, min_stars=20):
    """(G, sigma_plx, sigma_mu_b, sigma_vr) of a random Gaia DR3 star of the same (d, |sin b|) bin for each mock star;
    a bin with fewer than `min_stars` catalogue stars falls back to the whole distance bin, then to the nearest
    distance bin with enough stars."""
    cat = _catalogue()
    key = _cat_bins(d, sinb)
    pick = np.empty(len(d), int)
    dbins = {}
    for k in np.unique(key):
        members = cat["groups"].get(int(k), np.empty(0, int))
        if len(members) < min_stars:               # whole distance bin
            db = int(k) // CAT_SBINS
            if db not in dbins:
                dbins[db] = np.concatenate([cat["groups"].get(db * CAT_SBINS + j, np.empty(0, int)) for j in range(CAT_SBINS)])
            members = dbins[db]
            step = 0
            while len(members) < min_stars:        # nearest distance bins
                step += 1
                members = np.concatenate([dbins.setdefault(b, np.concatenate([cat["groups"].get(b * CAT_SBINS + j, np.empty(0, int))
                                                                              for j in range(CAT_SBINS)]))
                                          for b in (db - step, db + step) if b >= 0])
        sel = key == k
        pick[sel] = members[rng.integers(0, len(members), int(sel.sum()))]
    return cat["G"][pick], cat["s_plx"][pick], cat["s_mu"][pick], cat["s_rv"][pick]


def observe(z, w, rng, model=None):
    """Gaia-like observation of the stars (z, w) [pc, km/s] (module docstring).  Returns z_obs, w_obs and
    `info`: S = the (N, 3) per-star covariance [var z, var w, cov zw] the fit uses, and the diagnostics
    (d, sinb, G, sigma_plx, sigma_mu, sigma_rv, u, the true z and w).  `model`: ERR_MODEL (module docstring)."""
    model = ERR_MODEL if model is None else model
    z, w = np.asarray(z, float), np.asarray(w, float)
    N = len(z)
    r = R_CYL * np.sqrt(rng.random(N))
    d = np.hypot(r, z)
    sinb, cosb = z / d, r / d
    if model == "catalogue":
        G, s_plx, s_mu, s_rv = catalogue_errors(d, sinb, rng)
        MG = G - 5.0 * np.log10(d / 10.0)
    elif model == "analytic":
        dm = 5.0 * np.log10(d / 10.0) + extinction(d, sinb)
        MG = draw_MG(N, rng)
        for _ in range(200):                         # condition M_G on having a radial velocity at this distance
            bad = MG + dm - G_MINUS_GRVS > G_RVS_LIM
            if not bad.any():
                break
            MG[bad] = draw_MG(int(bad.sum()), rng)
        G = MG + dm
        s_plx = sigma_plx(G, rng)
        s_mu = PM_OVER_PLX * s_plx
        s_rv = sigma_rv(G - G_MINUS_GRVS, rng)
    else:
        raise ValueError(f"unknown error model {model!r}")
    u = rng.normal(0.0, SIG_U, N)
    d_kpc = d / 1000.0
    plx = 1.0 / d_kpc
    vr = u * cosb + w * sinb
    mub = (-u * sinb + w * cosb) / (KAPPA * d_kpc)
    plx_o = plx + rng.normal(0.0, s_plx)
    vr_o = vr + rng.normal(0.0, s_rv)
    mub_o = mub + rng.normal(0.0, s_mu)
    d_o = 1.0 / plx_o                            # kpc
    z_o = 1000.0 * d_o * sinb
    vb_o = KAPPA * mub_o * d_o
    w_o = vr_o * sinb + vb_o * cosb
    f = s_plx / plx_o                            # relative distance error
    var_z = (z_o * f) ** 2
    var_w = (sinb * s_rv) ** 2 + (KAPPA * d_o * cosb * s_mu) ** 2 + (vb_o * cosb * f) ** 2
    cov = z_o * vb_o * cosb * f ** 2
    S = np.c_[var_z, var_w, cov]
    info = dict(S=S, d=d, sinb=sinb, G=G, MG=MG, sigma_plx=s_plx, sigma_mu=s_mu, sigma_rv=s_rv, u=u,
                z_true=z, w_true=w, dz=z_o - z, dw=w_o - w, model=model)
    return z_o, w_o, info


def error_table(info, edges=(0, 200, 400, 600, 800, 1000, 1300)):
    """Median sigma_z, sigma_w, correlation and G in bins of |z_obs| (a pandas table)."""
    import pandas as pd
    S = info["S"]
    za = np.abs(info["z_true"] + info["dz"])
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (za >= lo) & (za < hi)
        if k.sum() < 5:
            continue
        sz, sw = np.sqrt(S[k, 0]), np.sqrt(S[k, 1])
        rows.append({"|z| [pc]": f"{lo}-{hi}", "stars": int(k.sum()),
                     "median G": f"{np.median(info['G'][k]):.1f}",
                     "median σ_z [pc]": f"{np.median(sz):.1f}", "90 % σ_z [pc]": f"{np.percentile(sz, 90):.1f}",
                     "median σ_w [km/s]": f"{np.median(sw):.2f}", "90 % σ_w [km/s]": f"{np.percentile(sw, 90):.2f}",
                     "median corr(z, w)": f"{np.median(S[k, 2] / np.maximum(sz * sw, 1e-12)):+.2f}",
                     "rms true error: z [pc], w [km/s]": f"{np.std(info['dz'][k]):.1f}, {np.std(info['dw'][k]):.2f}"})
    return pd.DataFrame(rows).set_index("|z| [pc]")
