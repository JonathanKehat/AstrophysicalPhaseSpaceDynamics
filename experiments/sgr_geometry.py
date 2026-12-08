"""Where the Sagittarius dwarf (Sgr) is, how it moves, and how a kick turns an
equilibrium disc into a one-armed phase spiral: the figure behind
`Sagittarius dwarf and the phase spiral.md`.

Orbit: Sgr's present position and velocity from Vasiliev & Belokurov 2020
(Sect. 5.1: Galactocentric frame, Sun at X = -8.1 kpc, Galactic rotation along
+Y), integrated BACKWARDS in a static Milky Way (Hernquist bulge +
Miyamoto-Nagai disc + NFW halo, v_c(8.1 kpc) ~ 230 km/s).  No dynamical friction,
mass loss or LMC, so this shows the geometry of the last ~1.5 Gyr, not a fitted
orbit (the real past orbit was somewhat wider).
Phase space: the mock of experiments/gaia_spiral.py (equilibrium thin + thick
disc kicked by -4 km/s) evolved in the cosh-DM potential, in Widmark's
relative-density view, at a few times after the kick.

    /usr/bin/python3 -m experiments.sgr_geometry notes/sagittarius_geometry.png
"""
import math
import sys

import numpy as np

G = 4.30092e-6                     # kpc (km/s)^2 / Msun
TU = 977.79                        # Myr per kpc/(km/s)
BULGE = (5e9, 0.5)                 # Hernquist M, a
DISC = (6.8e10, 3.0, 0.28)         # Miyamoto-Nagai M, a, b
HALO = (5.55e11, 16.0)             # NFW M_s = 4 pi rho_s r_s^3, r_s
X_SUN = -8.1
SGR_X = np.array([17.5, 2.5, -6.5])          # kpc      (Vasiliev & Belokurov 2020)
SGR_V = np.array([237.9, -24.3, 209.0])      # km/s
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#2b2b29", "#8a8a85"


def accel(x):
    """Acceleration [(km/s)^2/kpc] of the static Milky Way at x (..., 3)."""
    r = np.linalg.norm(x, axis=-1, keepdims=True)
    Mb, ab = BULGE
    a = -G * Mb * x / (r * (r + ab) ** 2)
    Ms, rs = HALO
    m = Ms * (np.log1p(r / rs) - (r / rs) / (1 + r / rs))
    a = a - G * m * x / r ** 3
    Md, ad, bd = DISC
    zeta = np.sqrt(x[..., 2:3] ** 2 + bd ** 2)
    D3 = (x[..., 0:1] ** 2 + x[..., 1:2] ** 2 + (ad + zeta) ** 2) ** 1.5
    fac = np.concatenate([np.ones_like(zeta), np.ones_like(zeta), (ad + zeta) / zeta], -1)
    return a - G * Md * x * fac / D3


def v_circ(R):
    x = np.array([[R, 0.0, 0.0]])
    return math.sqrt(-accel(x)[0, 0] * R)


def sgr_orbit(t_back=1500.0, dt=0.1):
    """Leapfrog Sgr backwards from today.  Returns t [Myr, <= 0], x (n, 3), v."""
    n = int(round(t_back / dt))
    h = -dt / TU
    x, v = SGR_X.astype(float).copy(), SGR_V.astype(float).copy()
    xs, vs = [x.copy()], [v.copy()]
    v = v + 0.5 * h * accel(x)
    for i in range(n):
        x = x + h * v
        a = accel(x)
        xs.append(x.copy()); vs.append(v + 0.5 * h * a)
        v = v + h * a
    return -dt * np.arange(n + 1), np.array(xs), np.array(vs)


def events(t, x):
    """Disc crossings (Z = 0) and pericentres of the orbit, linearly interpolated."""
    z, r = x[:, 2], np.linalg.norm(x, axis=1)
    cross = []
    for i in np.where(np.sign(z[1:]) != np.sign(z[:-1]))[0]:
        f = z[i] / (z[i] - z[i + 1])
        xc = x[i] + f * (x[i + 1] - x[i])
        cross.append(dict(t=t[i] + f * (t[i + 1] - t[i]), x=xc, R=math.hypot(xc[0], xc[1]),
                          up=bool(z[i + 1] > z[i]) if t[1] > t[0] else bool(z[i] > z[i + 1])))
    peri = [dict(t=t[i], r=r[i]) for i in range(1, len(r) - 1) if r[i] < r[i - 1] and r[i] < r[i + 1]]
    apo = [dict(t=t[i], r=r[i]) for i in range(1, len(r) - 1) if r[i] > r[i - 1] and r[i] > r[i + 1]]
    return cross, peri, apo


def sun_at(t):
    """Where the stars now around the Sun were at time t (circular rotation,
    clockwise seen from the North Galactic Pole)."""
    om = v_circ(-X_SUN) / -X_SUN / TU              # rad / Myr
    phi = math.pi - om * t                         # t < 0: further back along the circle
    return np.array([-X_SUN * math.cos(phi), -X_SUN * math.sin(phi), 0.0])


def figure(path, N=400000, times=(0, 100, 250, 450, 700)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments import cosh_dm as D, gaia_spiral as G2

    t, x, _ = sgr_orbit()
    cross, peri, apo = events(t, x)
    fig = plt.figure(figsize=(16, 9.6))
    gs = fig.add_gridspec(2, 15, height_ratios=[1.15, 1], hspace=0.38, wspace=1.2)

    # -- edge-on: the orbit in the X-Z plane (it is nearly polar) ------------
    ax = fig.add_subplot(gs[0, 0:6])
    ax.axhspan(-0.3, 0.3, xmin=0, xmax=1, color="#e4e3df", zorder=0)
    ax.plot(x[:, 0], x[:, 2], color=BLUE, lw=1.6, label="Sgr, last 1.5 Gyr (static MW, no friction)")
    ax.plot(*SGR_X[[0, 2]], marker="*", ms=16, color=BLUE, mec="white", zorder=5)
    ax.annotate("", xy=SGR_X[[0, 2]] + 0.025 * SGR_V[[0, 2]], xytext=SGR_X[[0, 2]],
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.8))
    ax.text(SGR_X[0] + 3, SGR_X[2] - 9, "Sgr today\n(moving out & up)", color=INK, fontsize=9)
    ax.plot(0, 0, "o", color=INK, ms=6); ax.text(-2, -6, "Galactic centre", fontsize=9, color=INK, ha="center")
    ax.plot(X_SUN, 0, "o", color=ORANGE, ms=7, mec="white"); ax.text(X_SUN - 3, 2.5, "Sun", fontsize=9, color=INK)
    for c in cross:
        if c["t"] > -1300:
            ax.plot(c["x"][0], 0, "D", color=ORANGE, ms=7, mec="white", zorder=6)
            ax.text(c["x"][0] + (6 if c["x"][0] > 0 else 0), 3.0,
                    f"crossed {-c['t']:.0f} Myr ago\nat R = {c['R']:.0f} kpc", ha="center", fontsize=8, color=INK)
    ax.set_xlim(-70, 45); ax.set_ylim(-45, 70); ax.set_aspect("equal")
    ax.set_xlabel("X [kpc]  (Sun at X = -8.1)"); ax.set_ylabel("Z [kpc]")
    ax.set_title("Side view: Sgr's nearly polar orbit crosses the disc twice per orbit", fontsize=10)
    ax.legend(loc="upper left", fontsize=8, frameon=False)

    # -- face-on: where it crossed vs where OUR stars were then ---------------
    ax = fig.add_subplot(gs[0, 6:10])
    th = np.linspace(0, 2 * np.pi, 200)
    ax.fill(15 * np.cos(th), 15 * np.sin(th), color="#f0efec", zorder=0)
    ax.plot(-X_SUN * np.cos(th), -X_SUN * np.sin(th), ls="--", color=MUTED, lw=1)
    ax.plot(0, 0, "o", color=INK, ms=5)
    ax.plot(X_SUN, 0, "o", color=ORANGE, ms=8, mec="white", zorder=6)
    ax.text(X_SUN, 1.6, "Sun today", fontsize=8, color=INK, ha="center")
    far = []
    for c in cross:
        if c["t"] > -1300:
            s = sun_at(c["t"])
            d = np.linalg.norm(c["x"] - s)
            if c["R"] > 25:                       # off the map: say it in words
                far.append(f"{-c['t']:.0f} Myr ago: crossing at R = {c['R']:.0f} kpc,\n{d:.0f} kpc from our stars (off the map)")
                continue
            ax.plot([c["x"][0], s[0]], [c["x"][1], s[1]], color=MUTED, lw=0.8, ls=":")
            ax.plot(c["x"][0], c["x"][1], "D", color=ORANGE, ms=7, mec="white", zorder=6)
            ax.plot(s[0], s[1], "o", color=BLUE, ms=6, mec="white", zorder=6)
            ax.text(c["x"][0], c["x"][1] + 1.6, f"{-c['t']:.0f} Myr ago:\n{d:.0f} kpc from our stars", fontsize=8,
                    ha="center", color=INK)
    if far:
        ax.text(0.02, 0.98, "\n".join(far), transform=ax.transAxes, va="top", fontsize=7.5, color=INK)
    ax.plot([], [], "D", color=ORANGE, label="Sgr crossing point"); ax.plot([], [], "o", color=BLUE,
                                                                          label="our stars at that time")
    ax.set_xlim(-24, 30); ax.set_ylim(-24, 24); ax.set_aspect("equal")
    ax.set_xlabel("X [kpc]"); ax.set_ylabel("Y [kpc]")
    ax.set_title("Top view: Sgr never comes near the Sun", fontsize=10)
    ax.legend(loc="lower right", fontsize=8, frameon=False)

    # -- distance and height vs time -------------------------------------------
    ax = fig.add_subplot(gs[0, 11:15])
    ax.plot(t, np.linalg.norm(x, axis=1), color=BLUE, lw=1.6, label="distance from the centre, r")
    ax.plot(t, x[:, 2], color=ORANGE, lw=1.6, label="height above the disc Z")
    ax.axhline(0, color=MUTED, lw=0.8)
    for c in cross:
        ax.axvline(c["t"], color="#d8d7d2", lw=0.8, zorder=0)
    for p in peri:
        ax.text(p["t"], p["r"] - 6, f"peri\n{p['r']:.0f} kpc", fontsize=7, ha="center", color=INK)
    ax.set_xlabel("time [Myr]  (0 = today)"); ax.set_ylabel("kpc")
    ax.set_title("Pericentre every ~0.9 Gyr (grey: disc crossings)", fontsize=10)
    ax.legend(loc="lower right", fontsize=8, frameon=False)

    # -- phase space after the kick --------------------------------------------
    z, w = G2.sample_f0(N, seed=11)
    zz, ww, tp = z.copy(), w.copy(), 0.0
    for k, tt in enumerate(times):
        if tt > tp:
            zz, ww = D._leapfrog(zz, ww, D.H_TRUE, D.RHO_TRUE, tt - tp, int(round((tt - tp) / 0.5)), np)
            tp = tt
        ax = fig.add_subplot(gs[1, 3 * k:3 * k + 3])
        im = G2.widmark_view(zz, ww, ax=ax, vmax=0.4)
        ax.set_title("just after the kick" if tt == 0 else f"{tt} Myr later", fontsize=10)
        if k:
            ax.set_ylabel("")
        if tt == 0:
            ZG, WG = np.meshgrid(np.linspace(-750, 750, 300), np.linspace(-50, 40, 300))
            ax.contour(ZG, WG, 0.5 * WG ** 2 + D.potential(ZG), levels=[50, 200, 450, 800], colors=INK,
                       linewidths=0.6, linestyles="--")
            ax.annotate("kick\n-4 km/s", xy=(0, -12), xytext=(0, 4), ha="center", fontsize=8, color=INK,
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4))
    cb = fig.colorbar(im, ax=fig.axes[-5:], shrink=0.8, pad=0.01)
    cb.set_label("(density - steady background) / background")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    return dict(cross=cross, peri=peri, apo=apo, vc=v_circ(-X_SUN))


if __name__ == "__main__":
    out = figure(sys.argv[1] if len(sys.argv) > 1 else "sagittarius_geometry.png")
    print(f"v_c(8.1 kpc) = {out['vc']:.1f} km/s")
    for p in out["peri"]:
        print(f"pericentre {-p['t']:7.0f} Myr ago at r = {p['r']:.1f} kpc")
    for p in out["apo"]:
        print(f"apocentre  {-p['t']:7.0f} Myr ago at r = {p['r']:.1f} kpc")
    for c in out["cross"]:
        s = sun_at(c["t"])
        print(f"disc crossing {-c['t']:7.0f} Myr ago at R = {c['R']:.1f} kpc, "
              f"{'south -> north' if c['up'] else 'north -> south'}; "
              f"{np.linalg.norm(c['x'] - s):.1f} kpc from where the solar-neighbourhood stars were")
