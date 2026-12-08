"""Figures, tables and the loader of the measurement-error notebooks (SNN_ERRORS = 1: with_measurement_errors/).

load_runs(seeds): every data set with a cache, in satellite_steps_plots' `runs` layout {seed: (res, evs)} with
res["1b"] = the true f0 family (static, the yardstick of sigma), res["<key>+NN"] = the fits with the time-dependent
NN, res["NF<n>"] = the static flows they start from; evs[key]["maps"] on each data set's own grid.
plot_errors(out): the error model of one data set.  nn_summary / plot_nn_results: as f0_compare_plots, every data set.
"""
import math
import os

import numpy as np
import torch

from experiments import cosh_dm as D
from experiments import f0_compare as F
from experiments import gaia_errors as GE
from experiments import satellite_nn as S
from experiments import satellite_steps as ST
from experiments import satellite_steps_plots as STP

OLD_SEEDS = (122, 3, 7)        # the notebooks' data sets (3 was picked, in an earlier experiment, as "the worst of 32")
# 2026-11-25: no re-runs on more data sets (USER: too expensive).  The static fits that exist on shifted 11 / 2 / 12
# (true family + NF 8 on all three, NF 16 on 11 / 2, NF 32 on 11; no NN) are the shifted notebook's STATIC comparison
# (USER: "other results should be shown" -- there the true family is nearer the truth in rho_dm than every flow); its
# NN study stays on OLD_SEEDS, the only data sets with NN fits.  Iso 12 / 2 / 10 (true family; NF 8 on 12 / 2) are in
# their caches and the closure table only.
LADDER_SEEDS = {"shifted": (11, 2, 12), "iso": (), "w10_20": ()}
SEEDS = OLD_SEEDS


def ladder_seeds():
    """The data sets this case's notebook shows (LADDER_SEEDS, else the inherited OLD_SEEDS)."""
    return LADDER_SEEDS.get(S.CASE) or OLD_SEEDS


# ---- the fits ------------------------------------------------------------------------------------------
def load_runs(seeds=None, N=20000):
    """(main, outs, runs, sets, static): the data sets of `seeds` (default ladder_seeds()) whose fits exist (main =
    the first), their prepared data (outs), {seed: (res, evs)}, sets = {seed: (grid, true maps, stars at t = 0,
    observed stars)} and static = {seed: {NN key: the same fit without the NN}}.  Maps cached in
    results/<PREFIX>_cmp_maps_s<seed>.pkl."""
    seeds = ladder_seeds() if seeds is None else seeds
    outs, runs, sets, static = {}, {}, {}, {}
    for s in seeds:
        if not os.path.exists(F.path_of(s)):
            continue
        raw = ST._load(F.path_of(s))
        if "1" not in raw:
            continue
        missing = [k for k in F.NN_KEYS if k not in raw]
        if missing:                                   # 2026-11-25: a data set is shown with whatever fits it has
            print(f"data set {s}: without {missing}")
        out = F.prepare(s, N)
        keys = [k for k in F.NN_KEYS if k in raw]
        st = {k: F.best_of(raw, k[:-3]) for k in keys}
        res = {"1b": F.best_of(raw, "1"), **{k: raw[k] for k in keys},
               **{k[:-3]: st[k] for k in keys if k != "1+NN"},
               **{k: F.best_of(raw, k) for k in ("NF8", "NF16", "NF32") if k in raw and k not in st}}
        grid, truth = ST.test_grid(out)
        path = f"results/{ST.PREFIX}_cmp_maps_s{s}.pkl"
        store = ST._load(path)
        evs = {}
        for r in res.values():
            tag = (r["key"], round(r["A"], 9), round(r["h"], 6), round(r["nll"], 4), grid.key)
            if tag not in store:
                store[tag] = dict(name=r["key"], maps=grid.maps(S.rec_logf0(r), S.TDPot.of(r)))
                ST._save(store, path)
            evs[r["key"]] = dict(store[tag], pot=S.potential_test(r))
        outs[s], runs[s], static[s] = out, (res, evs), st
        sets[s] = (grid, truth, STP.initial_stars(N, s), (out["z_obs"], out["w_obs"]))
    if not runs:
        return None, outs, runs, sets, static
    main = next(iter(runs))
    return main, outs, runs, sets, static


def have_keys(runs):
    """The NN keys every loaded data set has."""
    return [k for k in F.NN_KEYS if all(k in res for res, _ in runs.values())]


def have_static(runs):
    """The static keys every loaded data set has: "1" (the true family) and the flows NF 8 / 16 / 32."""
    return ["1"] + [k for k in ("NF8", "NF16", "NF32") if all(k in res for res, _ in runs.values())]


def any_static(runs):
    """The static keys at least one loaded data set has (tables and figures skip the data sets without)."""
    return ["1"] + [k for k in ("NF8", "NF16", "NF32") if any(k in res for res, _ in runs.values())]


def exact_table(runs):
    """The likelihood comparisons re-evaluated with the 49-node Gauss-Hermite rule (within ~1 nat of a Monte
    Carlo; results/<PREFIX>_gh7_s<seed>.pkl, written by the scratch script reeval_gh7.py): NLL(fit) - NLL(truth)
    on the fit's own stars and on the 3 new data sets (mean), production 5-node value -> 49-node value."""
    import pandas as pd
    rows = []
    for s, (res, _) in runs.items():
        store = ST._load(f"results/{ST.PREFIX}_gh7_s{s}.pkl")
        for k, r in res.items():
            e = store.get(k) if store else None
            if e is None:
                continue
            rows.append({"fit": STP.label(r), "data set": s,
                         "NLL − truth, own stars: 5 → 49 nodes": f"{r['nll_vs_truth']:+.1f} → {e['nll_vs_truth']:+.1f}",
                         "NLL − truth, 3 new data sets: 5 → 49 nodes":
                             " ".join(f"{a:+.1f}" for a in r["heldout"]) + " → " + " ".join(f"{a:+.1f}" for a in e["heldout"])})
    if not rows:
        return pd.DataFrame({"fit": [], "data set": []}).set_index(["fit", "data set"])
    return pd.DataFrame(rows).set_index(["fit", "data set"])


def closure_table(ladder=None, old=OLD_SEEDS, heldout=S.HELDOUT_SEEDS):
    """The closure test of the convolved fitter (results/<PREFIX>_closure_s<seed>.pkl, scratch script
    closure_errors.py): on each data set the true family + static potential fitted from the TRUTH to the same
    stars (a) noise-free with the exact likelihood and (b) observed with the convolved likelihood.  The first
    column says what else the data set is used for: "ladder" (the notebook's fits, ladder_seeds()), "inherited"
    (OLD_SEEDS), "new data" (the held-out sets).  Returns (table, summary text)."""
    import glob
    import pandas as pd
    ladder = ladder_seeds() if ladder is None else ladder
    rows = []
    for p in sorted(glob.glob(f"results/{ST.PREFIX}_closure_s*.pkl"), key=lambda s: int(s.split("_s")[-1][:-4])):
        d = ST._load(p)
        a, c = d["nf"], d["conv"]
        pa, pc = S.potential_test(a), S.potential_test(c)
        role = ("ladder" if d["seed"] in ladder else "inherited" if d["seed"] in old else
                "new data" if d["seed"] in heldout else "")
        rows.append({"data set": d["seed"], "used as": role,
                     "noise-free: ρ_dm pull": f"{pa['pull_A']:+.2f}", "h_dm pull": f"{pa['pull_h']:+.2f}",
                     "joint": f"{pa['sigma']:.2f}σ", "NLL − truth": f"{a['nll_vs_truth']:+.1f}",
                     "with errors: ρ_dm pull": f"{pc['pull_A']:+.2f}", "h_dm pull ": f"{pc['pull_h']:+.2f}",
                     "joint ": f"{pc['sigma']:.2f}σ", "NLL − truth ": f"{c['nll_vs_truth']:+.1f}",
                     "h_dm [pc]: noise-free → with errors": f"{a['h']:.1f} → {c['h']:.1f}",
                     "_pA": pa["pull_A"], "_ph": pa["pull_h"], "_jA": pa["sigma"],
                     "_cA": pc["pull_A"], "_ch": pc["pull_h"], "_jc": pc["sigma"],
                     "_dh": (c["h"] - a["h"]) / pc["sig_h"], "_dA": (c["A"] - a["A"]) / pc["sig_A"]})
    if not rows:
        return pd.DataFrame({"data set": []}).set_index("data set"), "no closure test found"
    df = pd.DataFrame(rows)
    n = len(df)
    ms = lambda x: f"{x.mean():+.2f} ± {x.std(ddof=1) / math.sqrt(n):.2f} (rms {math.sqrt((x ** 2).mean()):.2f})"
    text = (f"{n} data sets. Noise-free, exact likelihood: pulls ρ {ms(df._pA)}, h {ms(df._ph)}, mean joint {df._jA.mean():.2f}σ. "
            f"With errors, convolved likelihood: pulls ρ {ms(df._cA)}, h {ms(df._ch)}, mean joint {df._jc.mean():.2f}σ "
            f"(1.25σ expected for 2 dof), {int((df._jc > 1.7).sum())} of {n} beyond 1.7σ ({n * math.exp(-0.5 * 1.7 ** 2):.1f} expected). "
            f"Paired shift with − without errors, in the convolved fit's σ: ρ {ms(df._dA)}, h {ms(df._dh)}.")
    return df.set_index("data set")[[c for c in df.columns if not c.startswith("_") and c != "data set"]], text


def _ns(r):
    pt = S.potential_test(r)
    return "no σ" if pt["sigma"] is None else f"{pt['sigma']:.1f}" + ("*" if pt.get("conditional") else "")


def nn_summary(runs, static):
    """One row per fit: own n-sigma, NN share, NLL against the truth's, f0 distance, without -> with the NN; the
    data sets' values joined by ' / ' (runs order)."""
    import pandas as pd
    rows = []
    for k in have_keys(runs):
        cells = {"fit": STP.label(static[next(iter(runs))][k]).replace(" + static potential", "")}
        for name, f in (("truth from fit, own σ: static → +NN", lambda s_, n_: f"{_ns(s_)} → {_ns(n_)}"),
                        ("true family's σ: static → +NN", lambda s_, n_, res=None: None),
                        ("largest |Φ_NN|/Φ0", lambda s_, n_: f"{100 * n_['nn_share']:.1f} %"),
                        ("NLL − truth, own stars", lambda s_, n_: f"{s_['nll_vs_truth']:+.1f} → {n_['nll_vs_truth']:+.1f}"),
                        ("NLL − truth, new (mean)", lambda s_, n_: f"{np.mean(s_['heldout']):+.1f} → {np.mean(n_['heldout']):+.1f}"),
                        ("f0 distance N·KL", lambda s_, n_: f"{s_['kl_true']:.1f} → {n_['kl_true']:.1f}")):
            vals = []
            for s, (res, _) in runs.items():
                st, nn = static[s][k], res[k]
                if name.startswith("true family"):
                    vals.append(f"{STP.joint_true_cov(st, res):.1f} → {STP.joint_true_cov(nn, res):.1f}")
                else:
                    vals.append(f(st, nn))
            cells[name] = " / ".join(vals)
        rows.append(cells)
    if not rows:
        return pd.DataFrame({"fit": []}).set_index("fit")
    return pd.DataFrame(rows).set_index("fit")


def plot_nn_results(runs, static, fig_name):
    """Per fit, without (blue) and with (orange) the time-dependent NN, one marker per data set: (a) the truth's
    n-sigma with the fit's own sigma (hollow: NN held fixed or no sigma -> the true family's), (b) the largest
    |Phi_NN| / Phi_0 against the 10 % cap, (c) NLL - NLL(truth) on its own stars, (d) on 3 new data sets (mean)."""
    import matplotlib.pyplot as plt
    keys = have_keys(runs)
    x = np.arange(len(keys))
    main = next(iter(runs))
    names = [STP.label(static[main][k]).replace(" + static potential", "").replace(" f0", "\nf0") for k in keys]
    c_s, c_n = "#2a78d6", "#eb6834"
    mark = dict(zip(runs, ("o", "s", "^", "D")))
    fig, ax = plt.subplots(1, 4, figsize=(26, 6.0), layout="constrained")

    def nsig(r, res):
        pt = S.potential_test(r)
        if pt["sigma"] is None:
            return STP.joint_true_cov(r, res), True
        return pt["sigma"], bool(pt.get("conditional"))
    for i, k in enumerate(keys):
        for j, (s, (res, _)) in enumerate(runs.items()):
            off = (j - (len(runs) - 1) / 2) * 0.09
            for dx, r, c in ((-0.18, static[s][k], c_s), (0.18, res[k], c_n)):
                v, hollow = nsig(r, res)
                ax[0].plot(i + dx + off, v, mark[s], ms=9, color=c, mfc="white" if hollow else c, mew=1.8)
                ax[2].plot(i + dx + off, r["nll_vs_truth"], mark[s], ms=9, color=c)
                ax[3].plot(i + dx + off, np.mean(r["heldout"]), mark[s], ms=9, color=c)
            ax[1].plot(i + off, 100 * res[k]["nn_share"], mark[s], ms=9, color=c_n)
    ax[1].axhline(100 * S.ALPHA, color="k", ls="--", lw=1.2, label="the cap (10 %)")
    ax[0].set_yscale("log"); ax[0].set_ylim(0.05, 50); ax[0].axhspan(0.05, 2.0, color="#f1f0ec", zorder=0)
    ax[0].set_yticks([0.1, 0.3, 1, 2, 3, 5, 10, 30]); ax[0].set_yticklabels(["0.1", "0.3", "1", "2", "3", "5", "10", "30"])
    ax[0].set_ylabel("truth from the fit [n-σ, the fit's own σ]")
    ax[0].set_title("(a) the static potential: is the truth inside the valley?\n(hollow: NN held fixed / no own σ)")
    ax[1].set_ylabel("largest |Φ_NN(z,t)| / Φ0,fit(z)  [%]"); ax[1].set_ylim(0, 11)
    ax[1].set_title("(b) how much time-dependent potential the fit uses")
    ax[2].set_ylabel("NLL − NLL(truth) [nats]"); ax[2].set_title("(c) on its own stars")
    ax[3].set_ylabel("NLL − NLL(truth) [nats]"); ax[3].set_title("(d) on 3 new data sets (0 = as good as the truth)")
    for a in ax[2:]:
        a.set_yscale("symlog", linthresh=10); a.axhline(0, color="0.4", lw=0.8)
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(names, fontsize=10); a.grid(True, axis="y", color="#e4e3df", lw=0.8)
        a.set_axisbelow(True)
    ax[0].plot([], [], "o", color=c_s, ms=9, label="static potential only")
    ax[0].plot([], [], "o", color=c_n, ms=9, label="static + time-dependent NN (cap 10 %)")
    for s, m in mark.items():
        ax[0].plot([], [], m, color="0.4", ls="none", label=f"data set {s}")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=2 + len(runs), fontsize=11, frameon=False)
    ax[1].legend(fontsize=10, frameon=False)
    fig.suptitle(fig_name, fontsize=14)
    plt.show()
    return fig


# ---- the error model ------------------------------------------------------------------------------------
def error_table(out):
    return GE.error_table(out["err"])


def plot_errors(out, fig_name, n_scatter=6000, n_arc=6, n_draw=400):
    """The measurement errors of one data set: (a) sigma_z and (b) sigma_w per star against |z_obs|, coloured by
    G, with their medians per |z| bin; (c) the apparent magnitudes against distance with the radial-velocity
    limit; (d) the pulls (true error / quoted sigma) in z and w against N(0, 1); (e) how much the back-
    integration stretches an error ellipse, |J| (largest singular value of dB/dx at the true potential),
    against |z_obs|; (f) the error clouds of `n_arc` stars at t = 800 Myr (dots, x 1) and back-integrated to
    t = 0 over the true f0 (contours): the arcs along the orbits are why the likelihood samples the error
    cloud in observed space and back-integrates every node."""
    import matplotlib.pyplot as plt
    info = out["err"]
    z, w = out["z_obs"], out["w_obs"]
    Sg = info["S"]
    sz, sw = np.sqrt(Sg[:, 0]), np.sqrt(Sg[:, 1])
    za = np.abs(z)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(z), min(n_scatter, len(z)), replace=False)
    fig, ax = plt.subplots(2, 3, figsize=(24, 13), layout="constrained")
    edges = np.array([0, 100, 200, 300, 400, 500, 600, 800, 1000, 1300])
    mid = 0.5 * (edges[1:] + edges[:-1])
    for a, s, ylab, ttl in ((ax[0, 0], sz, r"$\sigma_z$ [pc]", "(a) the quoted error of $z$, per star"),
                            (ax[0, 1], sw, r"$\sigma_w$ [km/s]", "(b) the quoted error of $w$, per star")):
        sc = a.scatter(za[idx], s[idx], c=info["G"][idx], s=4, cmap="viridis", vmin=6, vmax=14.5, alpha=0.7)
        med = [np.median(s[(za >= lo) & (za < hi)]) if ((za >= lo) & (za < hi)).sum() > 5 else np.nan
               for lo, hi in zip(edges[:-1], edges[1:])]
        a.plot(mid, med, "k-", lw=2.5, label="median per |z| bin")
        a.set_yscale("log"); a.set_xlabel("$|z_{\\rm obs}|$ [pc]"); a.set_ylabel(ylab); a.set_title(ttl, fontsize=12)
        a.legend(fontsize=10); a.grid(True, color="#e4e3df", lw=0.8)
    fig.colorbar(sc, ax=ax[0, :2], label="apparent magnitude $G$", fraction=0.03, pad=0.01)
    ax[0, 0].text(0.02, 0.97, "distance error $\\sigma_d=d^2\\sigma_\\varpi$ projected on $z$:\n"
                  "$\\sigma_\\varpi$ = 0.02–0.03 mas → $\\sigma_z\\propto z^2$", transform=ax[0, 0].transAxes, va="top", fontsize=10)
    ax[0, 1].text(0.02, 0.97, "in the plane: proper motion ($\\kappa\\,d\\,\\sigma_\\mu$, tiny)\nhigh $|z|$: radial velocity "
                  "(0.3–6 km/s, fainter stars worse)\n+ distance error × tangential velocity", transform=ax[0, 1].transAxes,
                  va="top", fontsize=10)
    # (c) G vs distance
    a = ax[0, 2]
    a.scatter(info["d"][idx], info["G"][idx], c=np.abs(info["sinb"][idx]), s=4, cmap="coolwarm", alpha=0.7)
    a.axhline(GE.G_RVS_LIM + GE.G_MINUS_GRVS, color="k", ls="--", lw=1.2,
              label=f"radial-velocity limit $G_{{\\rm RVS}}$ = {GE.G_RVS_LIM:.0f} ($G$ ≈ {GE.G_RVS_LIM + GE.G_MINUS_GRVS:.1f})")
    a.set_xlabel("distance $d$ [pc]"); a.set_ylabel("apparent magnitude $G$"); a.invert_yaxis()
    a.set_title("(c) apparent magnitude vs distance (colour: |sin b|, blue = in the plane)\n"
                "luminosity function conditioned on having a radial velocity", fontsize=12)
    a.legend(fontsize=10, loc="lower right"); a.grid(True, color="#e4e3df", lw=0.8)
    # (d) pulls
    a = ax[1, 0]
    g = np.linspace(-5, 5, 201)
    for d_, s_, lab, c in ((info["dz"], sz, "$z$: $(z_{\\rm obs}-z)/\\sigma_z$", "#2a78d6"),
                           (info["dw"], sw, "$w$: $(w_{\\rm obs}-w)/\\sigma_w$", "#eb6834")):
        p = d_ / s_
        a.hist(p, bins=g, density=True, histtype="step", lw=2, color=c,
               label=f"{lab}: mean {p.mean():+.3f}, sd {p.std():.3f}, skew {float(np.mean(((p - p.mean()) / p.std()) ** 3)):+.2f}")
    a.plot(g, np.exp(-0.5 * g ** 2) / math.sqrt(2 * math.pi), "k--", lw=1.2, label="N(0, 1)")
    a.set_xlabel("pull"); a.set_ylabel("density"); a.set_yscale("log"); a.set_ylim(1e-5, 1)
    a.set_title("(d) the true errors over the quoted σ\n(the fit assumes Gaussian; the $z$ error is Gaussian in parallax)",
                fontsize=12)
    a.legend(fontsize=9); a.grid(True, color="#e4e3df", lw=0.8)
    # (e) the stretch of the back-integration
    a = ax[1, 1]
    sub = rng.choice(len(z), 3000, replace=False)
    with torch.no_grad():
        zb, wb, J = S.backint(torch.tensor(z[sub]), torch.tensor(w[sub]), torch.tensor(S.A_TRUE), torch.tensor(S.H_TRUE),
                              tangent=True)
        M = torch.stack([torch.stack([J[0], J[1]], -1), torch.stack([J[2], J[3]], -1)], -2)   # (n, 2, 2)
        M = M @ torch.diag(torch.tensor([1.0, 1.0 / S.C.NU]))                                 # z and w/nu in pc
        M = torch.diag(torch.tensor([1.0, S.C.NU])) @ M
        stretch = torch.linalg.matrix_norm(M, ord=2).numpy()
    sc = a.scatter(za[sub], stretch, c=sw[sub], s=5, cmap="magma", norm=plt.matplotlib.colors.LogNorm(vmin=0.1, vmax=6))
    a.set_yscale("log"); a.set_xlabel("$|z_{\\rm obs}|$ [pc]"); a.set_ylabel("stretch of the error ellipse by 800 Myr of back-integration")
    a.set_title(f"(e) |dB/dx| at the true potential (z and w/ν on the same footing)\nmedian {np.median(stretch):.0f}, "
                f"90 % {np.percentile(stretch, 90):.0f}: the error at t = 0 is an arc along the orbit", fontsize=12)
    fig.colorbar(sc, ax=a, label=r"$\sigma_w$ [km/s]", fraction=0.05, pad=0.02)
    a.grid(True, color="#e4e3df", lw=0.8)
    # (f) error clouds, observed and back-integrated
    a = ax[1, 2]
    pick = []
    for lo, hi in ((0, 150), (150, 300), (300, 450), (450, 600), (600, 800), (800, 1300)):
        k = np.where((za >= lo) & (za < hi) & (sw > np.median(sw[(za >= lo) & (za < hi)]) if ((za >= lo) & (za < hi)).any() else False))[0]
        if len(k):
            pick.append(int(rng.choice(k)))
    pick = pick[:n_arc]
    zg, wg = STP.ZW_WIDE
    Z, W = np.meshgrid(np.linspace(zg[0], zg[-1], 161), np.linspace(wg[0], wg[-1], 161), indexing="ij")
    with torch.no_grad():
        f0 = torch.exp(S.true_logf0(torch.tensor(Z.ravel()), torch.tensor(W.ravel()))).numpy().reshape(Z.shape)
    a.contour(Z, W, f0 / f0.max(), levels=[0.05, 0.2, 0.4, 0.6, 0.8, 0.95], colors="0.6", linewidths=0.9)
    cols = plt.cm.tab10(np.arange(len(pick)))
    for c, i in zip(cols, pick):
        l11, l21 = sz[i], Sg[i, 2] / sz[i]
        l22 = math.sqrt(max(Sg[i, 1] - l21 ** 2, 1e-12))
        xi = rng.normal(size=(n_draw, 2))
        zq, wq = z[i] + l11 * xi[:, 0], w[i] + l21 * xi[:, 0] + l22 * xi[:, 1]
        with torch.no_grad():
            zb, wb = S.backint(torch.tensor(np.r_[z[i], zq]), torch.tensor(np.r_[w[i], wq]), torch.tensor(S.A_TRUE),
                               torch.tensor(S.H_TRUE))
        a.plot(zb[1:].numpy(), wb[1:].numpy(), ".", color=c, ms=2.5, alpha=0.6)
        a.plot(float(zb[0]), float(wb[0]), "o", color=c, ms=8, mec="k",
               label=f"star at z = {z[i]:+.0f} pc, w = {w[i]:+.1f}: σ_z {sz[i]:.1f} pc, σ_w {sw[i]:.2f} km/s")
    a.set_xlim(zg[0], zg[-1]); a.set_ylim(wg[0], wg[-1])
    a.set_xlabel("$z_0$ [pc]"); a.set_ylabel("$w_0$ [km/s]")
    a.set_title(f"(f) {len(pick)} stars' error clouds ({n_draw} draws each) back-integrated to t = 0\n"
                "over the true $f_0$ (grey): the clouds are arcs along the orbits, not ellipses", fontsize=12)
    a.legend(fontsize=8, loc="upper right")
    fig.suptitle(fig_name, fontsize=14)
    plt.show()
    return fig
