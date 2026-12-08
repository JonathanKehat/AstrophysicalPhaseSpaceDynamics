"""The mock's error model against the real Gaia DR3 catalogue (USER 2026-11-26: "check what the trends are in the
Gaia data before deciding the uncertainty scales; not only the scale but also the trends, e.g. if large velocities
have a higher relative uncertainty").

DATA.  data/gaia_dr3_rvs_cylinder250.csv: a random 10 % (random_index) of the DR3 sources with a radial velocity in
the Sun-centred cylinder R < 250 pc, |z| < 1300 pc (1000 / parallax as the distance), from the ARI Heidelberg TAP
mirror of gaiadr3.gaia_source (scratch script gaia_fetch.py).  Columns: the astrometry with its errors and
correlations, the radial velocity with its error, number of transits and template temperature, G, G_RVS, BP-RP, RUWE.

WHAT IS COMPARED (gaia_sample() builds the same per-star quantities for the catalogue that gaia_errors.observe builds
for the mock, with the same linear propagation):
    sigma_z = d |sin b| sigma_plx / plx                       [pc]
    sigma_w^2 = (sin b sigma_vr)^2 + (kappa d cos b sigma_mub)^2 + (v_b cos b sigma_plx / plx)^2
with sigma_mub the error of the latitude proper motion (the equatorial proper-motion errors rotated to galactic
coordinates, correlation included) and v_b = kappa mu_b d the tangential velocity.  Then, Gaia against the mock:
sigma_plx(G), sigma_mu(G), sigma_vr(G_RVS); sigma_z and sigma_w against |z|; sigma_w against |w| (the velocity trend
the user asked about) and its partial correlation at fixed |z|; the apparent magnitudes against distance; the star
counts against |z| (the selection the mock does not model)."""
import math
import os

import numpy as np

from experiments import gaia_errors as GE

CSV = "data/gaia_dr3_rvs_cones.csv"                # scratch gaia_fetch_cones.py: 14 cones, 20 % of each; cut to the cylinder here
GRID = "#e1e0d9"
C_GAIA, C_MOCK = "#2a78d6", "#eb6834"            # categorical slots 1 and 2


def _pm_b(ra, dec, pmra, pmdec):
    """The galactic-latitude proper motion [mas/yr] and the rotation (c, s) with mu_b = c pmdec - s pmra... computed
    numerically from astropy's frame transform: returns mu_b and the Jacobian (d mu_b / d pmra, d mu_b / d pmdec)."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    def mub(pa, pd):
        c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, pm_ra_cosdec=pa * u.mas / u.yr, pm_dec=pd * u.mas / u.yr,
                     frame="icrs")
        return c.galactic.pm_b.to_value(u.mas / u.yr)
    m0 = mub(pmra, pmdec)
    e = 1.0
    ja = (mub(pmra + e, pmdec) - m0) / e              # the transform is linear in (pmra, pmdec): exact
    jd = (mub(pmra, pmdec + e) - m0) / e
    return m0, ja, jd


def gaia_sample(csv=CSV, cache=None):
    """The catalogue stars with the mock's observables: a dict of arrays (z, w, d, sinb, G, G_RVS, sigma_plx,
    sigma_mub, sigma_vr, sigma_z, sigma_w, corr, the RV template temperature, RUWE).  Cached as a .npz next to the
    CSV."""
    import pandas as pd
    cache = csv.replace(".csv", "_derived.npz") if cache is None else cache
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(csv):
        return dict(np.load(cache))
    df = pd.read_csv(csv)
    df = df[np.isfinite(df["radial_velocity_error"]) & np.isfinite(df["pmdec_error"]) & (df["parallax"] > 0)]
    d_all = 1000.0 / df["parallax"].values
    b_all = np.radians(df["b"].values)
    cyl = (d_all * np.cos(b_all) < GE.R_CYL) & (d_all * np.abs(np.sin(b_all)) < 1300.0)    # the mock's cylinder
    df = df[cyl]
    plx = df["parallax"].values
    d = 1000.0 / plx                                  # pc
    b = np.radians(df["b"].values)
    sinb, cosb = np.sin(b), np.cos(b)
    mub, ja, jd = _pm_b(df["ra"].values if "ra" in df else _ra_dec(df)[0], df["dec"].values if "dec" in df else _ra_dec(df)[1],
                        df["pmra"].values, df["pmdec"].values)
    sa, sd, rho = df["pmra_error"].values, df["pmdec_error"].values, df["pmra_pmdec_corr"].values
    s_mub = np.sqrt((ja * sa) ** 2 + (jd * sd) ** 2 + 2 * ja * jd * rho * sa * sd)
    s_plx, s_vr = df["parallax_error"].values, df["radial_velocity_error"].values
    vr = df["radial_velocity"].values
    d_kpc = d / 1000.0
    vb = GE.KAPPA * mub * d_kpc
    z = d * sinb
    w = vr * sinb + vb * cosb
    f = s_plx / plx
    var_z = (z * f) ** 2
    var_w = (sinb * s_vr) ** 2 + (GE.KAPPA * d_kpc * cosb * s_mub) ** 2 + (vb * cosb * f) ** 2
    cov = z * vb * cosb * f ** 2
    out = dict(z=z, w=w, d=d, sinb=sinb, vr=vr, vb=vb, G=df["phot_g_mean_mag"].values, G_RVS=df["grvs_mag"].values,
               sigma_plx=s_plx, sigma_mub=s_mub, sigma_vr=s_vr, sigma_z=np.sqrt(var_z), sigma_w=np.sqrt(var_w),
               corr=cov / np.sqrt(var_z * var_w), teff=df["rv_template_teff"].values, ruwe=df["ruwe"].values,
               nb_transits=df["rv_nb_transits"].values, bp_rp=df["bp_rp"].values)
    np.savez(cache, **out)
    return out


def _ra_dec(df):
    """(ra, dec) from (l, b) when the CSV has no equatorial columns."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    c = SkyCoord(l=df["l"].values * u.deg, b=df["b"].values * u.deg, frame="galactic").icrs
    return c.ra.deg, c.dec.deg


def mock_sample(out):
    """The same arrays for a mock data set (F.prepare's out: out["err"] = gaia_errors.observe's info)."""
    info = out["err"]
    Sg = info["S"]
    sz, sw = np.sqrt(Sg[:, 0]), np.sqrt(Sg[:, 1])
    return dict(z=out["z_obs"], w=out["w_obs"], d=info["d"], sinb=info["sinb"], G=info["G"],
                G_RVS=info["G"] - GE.G_MINUS_GRVS, sigma_plx=info["sigma_plx"], sigma_mub=info["sigma_mu"],
                sigma_vr=info["sigma_rv"], sigma_z=sz, sigma_w=sw, corr=Sg[:, 2] / np.maximum(sz * sw, 1e-12))


def _binned(x, y, edges, q=(0.5, 0.1, 0.9), nmin=20):
    """Quantiles of y in bins of x: (bin centres, array (len(q), nbins)); NaN where fewer than nmin stars."""
    mid = 0.5 * (edges[1:] + edges[:-1])
    out = np.full((len(q), len(mid)), np.nan)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        k = (x >= lo) & (x < hi) & np.isfinite(y)
        if k.sum() >= nmin:
            out[:, i] = np.quantile(y[k], q)
    return mid, out


def _partial_corr(x, y, z, edges):
    """Spearman correlation of x and y within bins of z, pooled (the velocity trend at fixed height)."""
    from scipy.stats import spearmanr
    rs, ns = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (z >= lo) & (z < hi) & np.isfinite(x) & np.isfinite(y)
        if k.sum() >= 50:
            rs.append(spearmanr(x[k], y[k]).statistic); ns.append(k.sum())
    return float(np.average(rs, weights=ns)) if rs else float("nan")


SINB_MIN = 0.5           # the catalogue cones are at |b| >= 30 deg: both samples are compared at |sin b| >= 0.5


def _cut(s, sinb_min):
    """The sample restricted to |sin b| >= sinb_min (the same lines of sight in Gaia and in the mock)."""
    k = np.abs(s["sinb"]) >= sinb_min
    return {key: (v[k] if isinstance(v, np.ndarray) and v.shape[:1] == k.shape else v) for key, v in s.items()}


def compare_table(g, m, sinb_min=SINB_MIN):
    """Gaia vs mock, medians in bins of |z|: sigma_z, sigma_w, G, sigma_vr; and the velocity trend (Spearman r of
    sigma_w with |w| at fixed |z|) for both.  Both samples at |sin b| >= sinb_min (the catalogue was downloaded in
    cones at |b| >= 30 deg; the Galactic-plane cones time out on the server), so that the geometry of the two
    samples is the same: at low |z| the mock's stars are mostly in the plane, where sigma_w is proper-motion
    limited and small, and the catalogue's are not."""
    import pandas as pd
    g, m = _cut(g, sinb_min), _cut(m, sinb_min)
    edges = np.array([0, 200, 400, 600, 800, 1000, 1300])
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        kg, km = (np.abs(g["z"]) >= lo) & (np.abs(g["z"]) < hi), (np.abs(m["z"]) >= lo) & (np.abs(m["z"]) < hi)
        if kg.sum() < 20 or km.sum() < 20:
            continue
        rows.append({"|z| [pc]": f"{lo}-{hi}", "Gaia stars (20 % of the cones)": int(kg.sum()), "mock stars": int(km.sum()),
                     "median G: Gaia / mock": f"{np.nanmedian(g['G'][kg]):.1f} / {np.nanmedian(m['G'][km]):.1f}",
                     "median σ_plx [mas]": f"{np.median(g['sigma_plx'][kg]):.3f} / {np.median(m['sigma_plx'][km]):.3f}",
                     "median σ_vr [km/s]": f"{np.median(g['sigma_vr'][kg]):.2f} / {np.median(m['sigma_vr'][km]):.2f}",
                     "median σ_z [pc]": f"{np.median(g['sigma_z'][kg]):.1f} / {np.median(m['sigma_z'][km]):.1f}",
                     "90 % σ_z [pc]": f"{np.percentile(g['sigma_z'][kg], 90):.1f} / {np.percentile(m['sigma_z'][km], 90):.1f}",
                     "median σ_w [km/s]": f"{np.median(g['sigma_w'][kg]):.2f} / {np.median(m['sigma_w'][km]):.2f}",
                     "90 % σ_w [km/s]": f"{np.percentile(g['sigma_w'][kg], 90):.2f} / {np.percentile(m['sigma_w'][km], 90):.2f}",
                     "median corr(z, w)": f"{np.median(g['corr'][kg]):+.2f} / {np.median(m['corr'][km]):+.2f}"})
    t = pd.DataFrame(rows).set_index("|z| [pc]")
    ze = np.array([0, 100, 200, 300, 400, 600, 800, 1300])
    text = (f"velocity trend, Spearman r(σ_w, |w|) at fixed |z|: Gaia {_partial_corr(np.abs(g['w']), g['sigma_w'], np.abs(g['z']), ze):+.2f}, "
            f"mock {_partial_corr(np.abs(m['w']), m['sigma_w'], np.abs(m['z']), ze):+.2f};  "
            f"r(σ_vr, |v_r|) at fixed G_RVS: Gaia {_partial_corr(np.abs(g['vr']), g['sigma_vr'], g['G_RVS'], np.arange(5, 15, 1.0)):+.2f}")
    return t, text


def plot_comparison(g, m, fig_name, n_scatter=20000, sinb_min=SINB_MIN):
    """Gaia (blue) vs the mock (orange), both at |sin b| >= sinb_min (compare_table), 3 x 3: (a) sigma_plx vs G,
    (b) sigma_mu,b vs G, (c) sigma_vr vs G_RVS (medians with the 10-90 % band); (d) sigma_z vs |z|, (e) sigma_w vs
    |z|, (f) sigma_w vs |w| (medians, band); (g) G vs distance (medians, band; the RVS limit); (h) the star counts
    per |z| (normalised: the selection the mock does not model); (i) sigma_vr vs the RV template temperature (Gaia
    only: hot stars are worse)."""
    import matplotlib.pyplot as plt
    g, m = _cut(g, sinb_min), _cut(m, sinb_min)
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(3, 3, figsize=(24, 19), layout="constrained")

    def band(a, x, y, edges, c, lab, log=True):
        mid, q = _binned(x, y, edges, nmin=30)
        a.fill_between(mid, q[1], q[2], color=c, alpha=0.18, lw=0)
        a.plot(mid, q[0], color=c, marker="o", ms=5, lw=2.2, label=lab)
        if log:
            a.set_yscale("log")

    def pair(a, key_x, key_y, edges, xl, yl, ttl, absx=False, log=True):
        for s, c, lab in ((g, C_GAIA, "Gaia DR3 (median, 10–90 %)"), (m, C_MOCK, "mock (median, 10–90 %)")):
            x = np.abs(s[key_x]) if absx else s[key_x]
            band(a, x, s[key_y], edges, c, lab, log)
        a.set_xlabel(xl); a.set_ylabel(yl); a.set_title(ttl, fontsize=12); a.grid(True, color=GRID, lw=0.8); a.legend(fontsize=9)
    ge = np.arange(5.0, 15.6, 0.5)
    pair(ax[0, 0], "G", "sigma_plx", ge, "$G$", r"$\sigma_\varpi$ [mas]", "(a) parallax error vs magnitude")
    pair(ax[0, 1], "G", "sigma_mub", ge, "$G$", r"$\sigma_{\mu_b}$ [mas/yr]", "(b) latitude proper-motion error vs magnitude")
    pair(ax[0, 2], "G_RVS", "sigma_vr", np.arange(4.0, 14.6, 0.5), "$G_{\\rm RVS}$", r"$\sigma_{v_r}$ [km/s]", "(c) radial-velocity error vs $G_{\\rm RVS}$")
    ze = np.array([0, 50, 100, 150, 200, 300, 400, 500, 600, 800, 1000, 1300])
    pair(ax[1, 0], "z", "sigma_z", ze, "$|z|$ [pc]", r"$\sigma_z$ [pc]", "(d) the error of $z$ vs height", absx=True)
    pair(ax[1, 1], "z", "sigma_w", ze, "$|z|$ [pc]", r"$\sigma_w$ [km/s]", "(e) the error of $w$ vs height", absx=True)
    we = np.array([0, 2, 4, 6, 8, 10, 15, 20, 25, 30, 40, 50, 70, 100])
    pair(ax[1, 2], "w", "sigma_w", we, "$|w|$ [km/s]", r"$\sigma_w$ [km/s]", "(f) the error of $w$ vs the velocity itself (all heights)", absx=True)
    for s, c, lab in ((g, C_GAIA, "Gaia"), (m, C_MOCK, "mock")):      # (f) at fixed |z| < 200 pc, dashed
        k = np.abs(s["z"]) < 200
        mid, q = _binned(np.abs(s["w"][k]), s["sigma_w"][k], we, nmin=30)
        ax[1, 2].plot(mid, q[0], color=c, ls="--", lw=1.5, label=f"{lab}, |z| < 200 pc only")
    ax[1, 2].legend(fontsize=9)
    de = np.array([0, 100, 200, 300, 400, 500, 600, 800, 1000, 1300])
    pair(ax[2, 0], "d", "G", de, "distance $d$ [pc]", "$G$", "(g) apparent magnitude vs distance", log=False)
    ax[2, 0].axhline(GE.G_RVS_LIM + GE.G_MINUS_GRVS, color="k", ls="--", lw=1.2, label=f"RVS limit, $G$ ≈ {GE.G_RVS_LIM + GE.G_MINUS_GRVS:.1f}")
    ax[2, 0].invert_yaxis(); ax[2, 0].legend(fontsize=9)
    a = ax[2, 1]
    he = np.arange(0, 1301, 50)
    for s, c, lab in ((g, C_GAIA, "Gaia DR3 (RVS sample)"), (m, C_MOCK, "mock (every star)")):
        n, _ = np.histogram(np.abs(s["z"]), he)
        a.step(he[:-1], n / n.sum() / 50.0, where="post", color=c, lw=2, label=lab)
    a.set_yscale("log"); a.set_xlabel("$|z|$ [pc]"); a.set_ylabel("fraction of stars per pc")
    a.set_title("(h) the star counts vs height (normalised; shape only: the catalogue sample is sky cones, not the whole cylinder)\n"
                "the mock keeps every star; Gaia's RVS sample is magnitude-limited", fontsize=12)
    a.grid(True, color=GRID, lw=0.8); a.legend(fontsize=9)
    a = ax[2, 2]
    k = np.isfinite(g["teff"])
    idx = rng.choice(np.flatnonzero(k), min(n_scatter, k.sum()), replace=False)
    sc = a.scatter(g["teff"][idx], g["sigma_vr"][idx], c=g["G_RVS"][idx], s=3, cmap="viridis", alpha=0.6, vmin=6, vmax=14)
    fig.colorbar(sc, ax=a, label="$G_{\\rm RVS}$", fraction=0.04, pad=0.02)
    a.set_yscale("log"); a.set_xlabel("RV template $T_{\\rm eff}$ [K]"); a.set_ylabel(r"$\sigma_{v_r}$ [km/s]")
    a.set_title("(i) Gaia only: the radial-velocity error vs the star's temperature\n(the mock's 0.15 dex scatter stands for this)", fontsize=12)
    a.grid(True, color=GRID, lw=0.8)
    fig.suptitle(fig_name, fontsize=15, fontweight="bold")
    plt.show()
    return fig
