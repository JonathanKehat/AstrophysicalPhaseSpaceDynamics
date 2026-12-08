"""Over-parametrised normalizing flows (8 -> 10 000 parameters) on 1000 stars with Gaia-like errors, and the same
flows on an ISOTHERMAL base (USER TEST 2026-11-25; notebook with_measurement_errors/NF_overfit__isothermal_snail__
measurement_errors.ipynb, built by with_measurement_errors/make_overfit_notebook.py).

THE TEST.  Case SNN_CASE (iso), measurement errors on, N = 1000 stars of data set 122, (rho_dm, h_dm) free, convolved
likelihood (5 nodes per star); every fit starts with the flow at the identity (its affine part re-centred on the
back-integrated cloud) and (rho, h) at START (the truth, or (1.3, 320) to see whether the flow measures the potential
at all); L-BFGS <= MAXIT iterations.  Judged against the truth on 3 new 1000-star data sets (seeds 4 / 5 / 6, each
observed with its own errors): NLL(fit) - NLL(truth) on new stars = over-fitting; on its own stars (negative = below
the truth); rho / true, h; N KL(true || fit) and the shape of f0 by quadrature.

THE FLOWS.  JointFlow (learnable affine, 4 params) + couplings:
    tiny<K>  : K TinyNVP couplings (4 params each)            -> 4 + 4K params   (the notebooks' NF 8 / 16 / 32)
    wide<H>  : 4 affine couplings whose conditioner is an MLP 1 -> H -> 2 (tanh), zero-init output -> 4 + 4 (4H + 2)
               H = 8 / 32 / 128 / 312 / 624 -> 140 / 524 / 2060 / 5004 / 9996 params
Base: "gauss" = N(0, I) on the affine-standardised coordinates;  "isobase" = f_iso(u; A, h, s), u = the transformed
point mapped back to (pc, km/s): f0(x) = f_iso(T(x)) |det dT/dx|, one extra parameter s (3-100 km/s; the isothermal
normalised on +-30 kpc: with the usual +-6 kpc grid and a free s a 5-parameter flow gained 2 nats per star through a
truncated, over-normalised profile).

RECORDS.  results/OVERFIT_<PREFIX>_<base>_s<seed>[<tag>][_from<A>-<h>].pkl = {size: record}; the merged table of the
2026-11-25 run is results/OVERFIT_<PREFIX>_summary.csv (SUMMARY) -- that night two processes wrote one pkl and the
later overwrote the earlier, so the states of the small Gaussian-base flows (8 / 16 / 32 / 140 / 524 p from the
truth) and of the small isothermal-base ones were lost; their numbers survive in the CSV, and they were re-fitted on
2026-11-26 into their own files (tag "_rerun", one file per process).

usage: SNN_CASE=iso SNN_ERRORS=1 python -m experiments.overfit_flows <base: gauss|isobase> <size> [<size> ...]
       env OVERFIT_START "A,h" (default 1.0,250), OVERFIT_MAXIT (1500), OVERFIT_TAG ("")."""
import glob
import math
import os
import pickle
import sys
import time

os.environ.setdefault("SNN_CASE", "iso")          # the notebooks set both before importing anything
os.environ.setdefault("SNN_ERRORS", "1")
import numpy as np
import torch
import torch.nn as nn

from experiments import f0_compare as F
from experiments import satellite_nn as S
from experiments import satellite_steps as ST
from experiments.common import JointFlow, TinyNVP

torch.set_default_dtype(torch.float64)

N, SEED = 1000, 122
TRUTH_START = (1.0, 250.0)
WRONG_START = (1.3, 320.0)
S_MIN, S_MAX = 3.0, 100.0
ZI30 = torch.linspace(-30000.0, 30000.0, 60001, dtype=torch.float64)      # the isothermal base's normalisation grid
SUMMARY = f"results/OVERFIT_{ST.PREFIX}_summary.csv"
SERIES = {("gauss", TRUTH_START): "Gaussian base, start at truth",
          ("gauss", WRONG_START): "Gaussian base, start (1.3, 320)",
          ("isobase", TRUTH_START): "isothermal base (fixed), start at truth"}
SERIES_STYLE = {"Gaussian base, start at truth": ("#2a78d6", "o", "-"),            # categorical slots 1-3 (dataviz palette)
                "Gaussian base, start (1.3, 320)": ("#eb6834", "s", "--"),
                "isothermal base (fixed), start at truth": ("#1baf7a", "D", "-")}
GRID = "#e1e0d9"


class BoundedIso(S.IsoF0):
    """IsoF0 with s = S_MIN + (S_MAX - S_MIN) sigmoid(ls') instead of exp(ls), normalised on ZI30."""

    def s_eff(self):
        return S_MIN + (S_MAX - S_MIN) * torch.sigmoid(self.ls)

    def set_s(self, s):
        with torch.no_grad():
            p = min(max((float(s) - S_MIN) / (S_MAX - S_MIN), 1e-4), 1 - 1e-4)
            self.ls.copy_(torch.tensor(math.log(p / (1 - p))))

    def log_prob(self, z, w, A, h):
        s = self.s_eff()
        lz = torch.logsumexp(-S._phi0_t(ZI30, A, h) / s ** 2, 0) + math.log(float(ZI30[1] - ZI30[0]))
        return (-(0.5 * (w - self.m[1]) ** 2 + S._phi0_t(z - 10.0 * self.m[0], A, h)) / s ** 2
                - lz - torch.log(s) - 0.5 * math.log(2 * math.pi))


class WideCoupling(nn.Module):
    """Affine coupling b -> b e^s + t with (s, t) from an MLP 1 -> H -> 2 of the other coordinate; |s| < 3 (tanh);
    zero-init output layer = identity at the start.  Same interface as the tiny couplings: xy -> (xy', log det)."""

    def __init__(self, H, flip, gen):
        super().__init__()
        self.flip = bool(flip)
        self.l1 = nn.Linear(1, H).double()
        self.l2 = nn.Linear(H, 2).double()
        with torch.no_grad():
            self.l1.weight.copy_(torch.randn(H, 1, generator=gen, dtype=torch.float64))
            self.l1.bias.copy_(2.0 * torch.randn(H, generator=gen, dtype=torch.float64))
            self.l2.weight.zero_()
            self.l2.bias.zero_()

    def forward(self, xy):
        a, b = (xy[:, 1], xy[:, 0]) if self.flip else (xy[:, 0], xy[:, 1])
        st = self.l2(torch.tanh(self.l1(a[:, None])))
        s = 3.0 * torch.tanh(st[:, 0] / 3.0)
        b2 = b * torch.exp(s) + st[:, 1]
        out = torch.stack([a, b2], 1) if not self.flip else torch.stack([b2, a], 1)
        return out, s


def layers_of(size, seed=0):
    torch.manual_seed(seed)
    if size.startswith("tiny"):
        return [l.double() for l in TinyNVP(int(size[4:])).layers]
    gen = torch.Generator().manual_seed(seed)
    return [WideCoupling(int(size[4:]), flip=(i % 2 == 1), gen=gen) for i in range(4)]


class IsoFlowFit(S.Fit):
    """f0(x) = f_iso(T(x); A, h, s) |det dT/dx|: a flow on the isothermal of the fit's OWN static potential."""

    def __init__(self, layers):
        super().__init__(8, "static")
        self.flow = JointFlow(layers).double()
        self.iso = BoundedIso()
        self.iso.m.requires_grad_(False)            # the base is centred on the cloud; the affine part moves

    def logf0_t(self, z, w):
        fl = self.flow
        xy = (torch.stack([z, w], 1) - fl.mu) / fl.sig
        ld = xy.new_zeros(xy.shape[0])
        for L in fl.layers:
            xy, d = L(xy)
            ld = ld + d
        u = fl.mu_ref + fl.sig_ref * xy             # back to (pc, km/s): a fixed map
        return (self.iso.log_prob(u[:, 0], u[:, 1], self.A(), self.h()) + ld
                - torch.log(fl.sig).sum() + torch.log(fl.sig_ref).sum())

    def set_ref(self, zt, wt):
        with torch.no_grad():
            zb, wb = self.cloud(zt, wt)
            self.flow.set_ref(zb, wb)
            self.iso.m.copy_(torch.stack([zb.mean() / 10.0, wb.mean()]))
            self.iso.set_s(wb.std(unbiased=False))


def make_model(size, base, start=TRUTH_START):
    layers = layers_of(size)
    if base == "isobase":
        m = IsoFlowFit(layers)
    else:
        m = S.Fit(8, "static")
        m.flow = JointFlow(layers).double()
    with torch.no_grad():                           # the (A, h) start
        m.xA.fill_(math.log(start[0]) / S.SA)
        m.xh.fill_(math.log(start[1] / S.H_TRUE) / S.SH)
    return m


def n_params(m):
    """The f0 parameters (everything but rho_dm and h_dm)."""
    return sum(p.numel() for n_, p in m.named_parameters() if p.requires_grad and n_ not in ("xA", "xh"))


def f0_numbers(m, n=N):
    """N KL(true || fit) and the fit's f0 shape (m_z, m_w, rms s_z, rms s_w, excess kurtosis z, w) by quadrature."""
    Z, W, dA = F._truth_grid()
    with torch.no_grad():
        lt, lf = S.true_logf0(Z, W), m.logf0_t(Z, W)
    pt = torch.exp(lt) * dA
    kl = float(n * (pt * (lt - lf)).sum() / pt.sum())
    q = torch.softmax(lf, 0)
    out = []
    for x in (Z, W):
        mu = q @ x
        c2, c4 = q @ (x - mu) ** 2, q @ (x - mu) ** 4
        out.append((float(mu), float(c2.sqrt()), float(c4 / c2 ** 2 - 3)))
    return kl, np.array([out[0][0], out[1][0], out[0][1], out[1][1], out[0][2], out[1][2]])


def record_path(base, start=TRUTH_START, tag=""):
    fr = "" if tuple(start) == TRUTH_START else f"_from{start[0]:g}-{start[1]:g}"
    return f"results/OVERFIT_{ST.PREFIX}_{base}_s{SEED}{tag}{fr}.pkl"


# ---- the fits --------------------------------------------------------------------------------------------
def run(base, sizes, start=TRUTH_START, maxit=1500, tag="", log=print):
    """Fit `sizes` on the data (resumable: results in record_path(base, start, tag))."""
    path = record_path(base, start, tag)
    z, w, info = S.make_data(N, SEED)
    held = [S.make_data(N, s) for s in S.HELDOUT_SEEDS]
    zt, wt = torch.tensor(z), torch.tensor(w)
    t_nll = S.nll_of(S.TRUTH_REC, z, w, S=info)
    t_held = [S.nll_of(S.TRUTH_REC, zz, ww, S=ii) for zz, ww, ii in held]
    res = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    log(f"=== {S.CASE} base {base}: {N} stars of data set {SEED}, truth NLL {t_nll:.2f}; start (A, h) = {start}; "
        f"sizes {sizes} -> {path}")
    for size in sizes:
        if size in res:
            r = res[size]
            log(f"  [{size}] cached: {r['n_params']} params, NLL - truth {r['nll_vs_truth']:+.1f}, new "
                f"{np.round(r['heldout'], 1)}, A {r['A']:.4f} h {r['h']:.1f}")
            continue
        t0 = time.time()
        m = make_model(size, base, start).set_errors(info)
        m.set_ref(zt, wt)
        n_par = n_params(m)
        nev = [0]
        with torch.no_grad():
            J0 = float(m.nll(zt, wt))
        J = S.lbfgs(m, zt, wt, maxit, counter=nev, log_every=100, reset=False)
        t1 = time.time()
        cov, _ = S.marginal_cov(S.hessian_sub(m, zt, wt, skip=("flow.", "iso.")))     # (A, h) with the f0 held: a lower bound
        ok = np.all(np.isfinite(cov))
        sA = math.sqrt(cov[0, 0]) if ok else float("nan")
        sh = m.h().item() * math.sqrt(cov[1, 1]) if ok else float("nan")
        hv = []
        for zz, ww, ii in held:
            with torch.no_grad():
                hv.append(float(m.set_errors(ii).nll(torch.tensor(zz), torch.tensor(ww))))
        m.set_errors(info)
        kl, shape = f0_numbers(m)
        r = dict(size=size, base=base, start=tuple(start), n_params=int(n_par), A=m.A().item(), h=m.h().item(),
                 sig_A_cond=sA, sig_h_cond=sh, s_iso=(m.iso.s_eff().item() if base == "isobase" else None),
                 nll=J, nll_start=J0, nll_vs_truth=J - t_nll, heldout=np.array(hv) - np.array(t_held), kl_true=kl,
                 shape_q=shape, n_eval=nev[0], wall_fit=t1 - t0, wall_hess=time.time() - t1, maxit=maxit,
                 state={k: v.detach().clone() for k, v in m.state_dict().items()})
        res[size] = r
        pickle.dump(res, open(path, "wb"))
        log(f"  [{size}] {n_par} params: NLL {J0:.2f} -> {J:.2f} (truth {t_nll:.2f}: {J - t_nll:+.1f}), new stars "
            f"{np.round(r['heldout'], 1)}, A {r['A']:.4f} +- {sA:.3f}, h {r['h']:.1f} +- {sh:.1f} (f0 held), N KL "
            f"{kl:.1f}, kurt z {shape[4]:+.2f} w {shape[5]:+.2f}, {nev[0]} evals, {(t1 - t0) / 60:.1f} min + hess "
            f"{(time.time() - t1) / 60:.1f} min")
    log("DONE")
    return res


# ---- the results -----------------------------------------------------------------------------------------
def load_records():
    """Every fit on disk with its state, {(series, size): record}, preferring the newest file of a fit ("_rerun" >
    "_v2" > untagged) and skipping the abandoned +-6 kpc isothermal normalisation (held-out NLL inf)."""
    rank = {"": 0, "_v2": 1, "_rerun": 2}
    out = {}
    head = f"OVERFIT_{ST.PREFIX}_"
    for p in sorted(glob.glob(f"results/{head}*_s{SEED}*.pkl")):
        name = os.path.basename(p)[len(head):-4]
        base, rest = name.split(f"_s{SEED}")
        if base.startswith("truefam") or base == "maps":   # the yardsticks and the maps cache, not flow records
            continue
        start = TRUTH_START
        if "_from" in rest:
            rest, fr = rest.split("_from")
            a, h = fr.split("-")
            start = (float(a), float(h))
        series = SERIES.get((base, start), f"{base}, start {start}")
        try:
            saved = ST._load(p)
        except Exception:                           # a file being written by a running fit
            continue
        for size, r in saved.items():
            if not np.all(np.isfinite(np.asarray(r["heldout"], float))):
                continue
            key = (series, size)
            if key not in out or rank.get(rest, 0) > out[key]["_rank"]:
                out[key] = dict(r, series=series, start=start, _rank=rank.get(rest, 0), path=p)
    return out


def table(records=None):
    """The merged table of every fit (SUMMARY, the 2026-11-25 run) with, where a state exists on disk, the re-fitted
    numbers next to it ("re-fit" columns; the first run's numbers are the ones in the text)."""
    import pandas as pd
    df = pd.read_csv(SUMMARY)
    records = load_records() if records is None else records
    rows = []
    for path, flow, size in ((TRUEFAM_PATH, "the true family (isothermal of the fitted potential)", "(ρ, h) held at the truth"),
                             (TRUEFAM_FREE_PATH, "the true family (isothermal of the fitted potential)", "(ρ, h) free, start at truth")):
        if not os.path.exists(path):                # the yardstick first: the true family on the same 1000 stars
            continue
        y = ST._load(path)
        rows.append({"flow": flow, "size": size,
                     "parameters": int(y["n_f0"]), "NLL − truth, own stars": round(y["nll_vs_truth"], 1),
                     "NLL − truth, 3 new data sets": " ".join(f"{v:+.0f}" for v in y["heldout"]),
                     "new (mean)": round(float(np.mean(y["heldout"]))), "ρ_dm / truth": round(y["A"], 4),
                     "h_dm [pc]": round(y["h"], 1), "N·KL": round(y["kl_true"]), "kurt z (truth 0.69)": round(y["shape_q"][4], 2),
                     "kurt w (0)": round(y["shape_q"][5], 2), "evals": y["info"].get("n_eval", 0),
                     "minutes": round(y["info"].get("wall_fit", 0) / 60, 1),
                     "state on disk": "yes" if np.all(np.isfinite(y["cov"])) else "yes (at the h bound: no Hessian)"})
    for _, d in df.iterrows():
        r = records.get((d["run"], d["size"]))
        rows.append({"flow": d["run"], "size": d["size"], "parameters": int(d["n_params"]),
                     "NLL − truth, own stars": d["train_nll_minus_truth"],
                     "NLL − truth, 3 new data sets": f"{d['new1']:+.0f} {d['new2']:+.0f} {d['new3']:+.0f}",
                     "new (mean)": round(d["new_mean"]), "ρ_dm / truth": d["rho_over_true"], "h_dm [pc]": d["h"],
                     "N·KL": round(d["N_KL"]) if np.isfinite(d["N_KL"]) else d["N_KL"],
                     "kurt z (truth 0.69)": d["kurt_z"], "kurt w (0)": d["kurt_w"], "evals": int(d["evals"]),
                     "minutes": d["minutes"],
                     "state on disk": ("yes" if r is not None and r["_rank"] < 2 else
                                       f"re-fit: new {np.mean(r['heldout']):+.0f}, ρ {r['A']:.3f}, h {r['h']:.0f}"
                                       if r is not None else "lost")})
    return pd.DataFrame(rows).set_index(["flow", "size"])


def model_of(rec):
    """The fitted model rebuilt from a record (its flow at the fitted state)."""
    m = make_model(rec["size"], rec["base"], rec.get("start") or TRUTH_START)
    m.load_state_dict(rec["state"])
    return m


def logf0_grid(m, zg, wg):
    """log f0 of a model on the mesh (zg x wg), shape (len(zg), len(wg))."""
    Z, W = np.meshgrid(zg, wg, indexing="ij")
    with torch.no_grad():
        lf = m.logf0_t(torch.tensor(Z.ravel()), torch.tensor(W.ravel()))
    return lf.numpy().reshape(Z.shape)


def true_logf0_grid(zg, wg):
    Z, W = np.meshgrid(zg, wg, indexing="ij")
    with torch.no_grad():
        return S.true_logf0(torch.tensor(Z.ravel()), torch.tensor(W.ravel())).numpy().reshape(Z.shape)


def plot_curves(fig_name, df=None):
    """The ladder in the number of f0 parameters, one line per series (SERIES_STYLE): (a) NLL - truth on new stars
    (mean of the 3 data sets, bar = their range); (b) on its own stars; (c) rho_dm / truth; (d) h_dm.  Lines mark
    the truth and the wrong start."""
    import matplotlib.pyplot as plt
    import pandas as pd
    df = pd.read_csv(SUMMARY) if df is None else df
    fig, ax = plt.subplots(2, 2, figsize=(16, 11), layout="constrained")
    for series, (c, mk, ls) in SERIES_STYLE.items():
        d = df[df["run"] == series].sort_values("n_params")
        if d.empty:
            continue
        x = d["n_params"].values
        lo = d["new_mean"].values - d[["new1", "new2", "new3"]].min(1).values
        hi = d[["new1", "new2", "new3"]].max(1).values - d["new_mean"].values
        ax[0, 0].errorbar(x, d["new_mean"], yerr=[lo, hi], color=c, marker=mk, ls=ls, lw=2, ms=7, capsize=3, label=series)
        ax[0, 1].plot(x, d["train_nll_minus_truth"], color=c, marker=mk, ls=ls, lw=2, ms=7, label=series)
        ax[1, 0].plot(x, d["rho_over_true"], color=c, marker=mk, ls=ls, lw=2, ms=7, label=series)
        ax[1, 1].plot(x, d["h"], color=c, marker=mk, ls=ls, lw=2, ms=7, label=series)
    a = ax[0, 0]
    a.set_yscale("symlog", linthresh=10.0); a.axhline(0, color="k", lw=1)
    a.axvline(N, color="0.5", lw=1, ls=":"); a.text(N * 1.05, a.get_ylim()[1] * 0.5, "1000 stars = 1000 parameters", fontsize=10, color="0.4")
    a.set_ylabel("NLL(fit) − NLL(truth) on NEW stars [nats per 1000 stars]")
    a.set_title("(a) over-fitting: worse than the truth on new stars (mean of 3 data sets, bar = range)", fontsize=12)
    a = ax[0, 1]
    a.axhline(0, color="k", lw=1); a.set_yscale("symlog", linthresh=10.0)
    a.set_ylabel("NLL(fit) − NLL(truth) on its OWN stars [nats]")
    a.set_title("(b) on its own stars: every flow beats the truth, the big ones by 100+ nats", fontsize=12)
    a = ax[1, 0]
    a.axhline(1.0, color="k", lw=1.2, label="truth"); a.axhline(WRONG_START[0], color="#898781", lw=1.2, ls="--", label="the wrong start")
    a.set_ylabel(r"fitted $\rho_{\rm dm}$ / truth"); a.set_title(r"(c) $\rho_{\rm dm}$: the big flows keep whatever start they were given", fontsize=12)
    a = ax[1, 1]
    a.axhline(S.H_TRUE, color="k", lw=1.2, label="truth"); a.axhline(WRONG_START[1], color="#898781", lw=1.2, ls="--", label="the wrong start")
    a.set_ylabel(r"fitted $h_{\rm dm}$ [pc]"); a.set_title(r"(d) $h_{\rm dm}$", fontsize=12)
    for a in ax.ravel():
        a.set_xscale("log"); a.set_xlabel("number of $f_0$ parameters"); a.grid(True, color=GRID, lw=0.8)
        a.legend(fontsize=9)
    fig.suptitle(fig_name, fontsize=14, fontweight="bold")
    plt.show()
    return fig


def plot_f0(fig_name, picks, records=None, zg=None, wg=None):
    """The fitted f0 of the flows in `picks` = [(series, size), ...] against the true f0: top row the z and w
    marginals (log scale; truth black), one colour per flow (sequential blue ramp in order of size), bottom row one
    2-D panel per flow (truth black, flow red dashed, the same levels) with its numbers in the title."""
    import matplotlib.pyplot as plt
    records = load_records() if records is None else records
    zg = np.linspace(-1300.0, 1300.0, 261) if zg is None else zg
    wg = np.linspace(-90.0, 90.0, 181) if wg is None else wg
    dz, dw = zg[1] - zg[0], wg[1] - wg[0]
    lt = true_logf0_grid(zg, wg)
    ft = np.exp(lt)
    picks = [p for p in picks if p in records]
    n = len(picks)
    ramp = ["#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]      # the sequential blue steps
    fig, ax = plt.subplots(2, max(n, 2), figsize=(4.6 * max(n, 2), 9.5), layout="constrained")
    for a in ax[0, 2:]:
        a.remove()
    az, aw = ax[0, 0], ax[0, 1]
    az.plot(zg, ft.sum(1) * dw, "k", lw=2.5, label="truth")
    aw.plot(wg, ft.sum(0) * dz, "k", lw=2.5, label="truth")
    lev = ft.max() * np.array([0.02, 0.1, 0.3, 0.5, 0.7, 0.9])
    for i, key in enumerate(picks):
        r = records[key]
        lf = logf0_grid(model_of(r), zg, wg)
        f = np.exp(lf)
        c = ramp[min(i * len(ramp) // n, len(ramp) - 1)] if n > 1 else ramp[2]
        lab = f"{r['n_params']} p"
        az.plot(zg, f.sum(1) * dw, color=c, lw=1.6, label=lab)
        aw.plot(wg, f.sum(0) * dz, color=c, lw=1.6, label=lab)
        a = ax[1, i]
        a.contour(zg, wg, ft.T, levels=lev, colors="k", linewidths=1.2)
        a.contour(zg, wg, f.T, levels=lev, colors="#e34948", linewidths=1.2, linestyles="--")
        a.set_xlabel("$z$ [pc]"); a.set_ylabel("$w$ [km/s]")
        a.set_title(f"{r['series'].split(',')[0]}, {r['n_params']} p\nnew stars {np.mean(r['heldout']):+.0f} nats, "
                    f"ρ/truth {r['A']:.2f}, h {r['h']:.0f} pc\nN·KL {r['kl_true']:.0f}, kurt z {r['shape_q'][4]:+.2f}",
                    fontsize=10)
        a.grid(True, color=GRID, lw=0.8)
    for a in ax[1, n:]:
        a.remove()
    for a, xl in ((az, "$z$ [pc]"), (aw, "$w$ [km/s]")):
        a.set_yscale("log"); a.set_ylim(1e-6, None); a.set_xlabel(xl); a.set_ylabel("density")
        a.legend(fontsize=9, ncol=2); a.grid(True, color=GRID, lw=0.8)
    az.set_title("the $z$ marginal of $f_0$ (log scale): the tails are what the iso truth has and a Gaussian base lacks", fontsize=11)
    aw.set_title("the $w$ marginal of $f_0$", fontsize=11)
    fig.suptitle(fig_name, fontsize=14, fontweight="bold")
    plt.show()
    return fig


# ---- the fit-by-fit figures of the other notebooks (satellite_steps_plots.plot_fit: f0, f, df/dt, the potential) --
_DATA = {}
TRUEFAM_PATH = f"results/OVERFIT_{ST.PREFIX}_truefam_s{SEED}.pkl"
MAPS_PATH = f"results/OVERFIT_{ST.PREFIX}_maps_s{SEED}.pkl"


def data():
    """The 1000 stars of data set SEED with their errors (cached in the module)."""
    if "z" not in _DATA:
        z, w, info = S.make_data(N, SEED)
        _DATA.update(z=z, w=w, info=info, zt=torch.tensor(z), wt=torch.tensor(w),
                     t_nll=S.nll_of(S.TRUTH_REC, z, w, S=info))
    return _DATA


TRUEFAM_FREE_PATH = f"results/OVERFIT_{ST.PREFIX}_truefam_free_s{SEED}.pkl"


def _finish(r, key, name, log):
    d = data()
    held = [S.make_data(N, s) for s in S.HELDOUT_SEEDS]
    n_f0 = S.Fit(r["f0"], "static").n_f0()
    kl, shape = F.f0_numbers(r, N)
    r.update(key=key, name=name, n_f0=n_f0, n_params=n_f0, nll_vs_truth=r["nll"] - d["t_nll"],
             heldout=np.array([S.nll_of(r, zz, ww, S=ii) - S.nll_of(S.TRUTH_REC, zz, ww, S=ii) for zz, ww, ii in held]),
             kl_true=kl, shape_q=shape)
    log(f"{name} on the 1000 stars: NLL - truth {r['nll_vs_truth']:+.1f}, new {np.round(r['heldout'], 1)}, A {r['A']:.4f} "
        f"h {r['h']:.1f}, sigma_lnA {math.sqrt(r['cov'][0, 0]) if np.all(np.isfinite(r['cov'])) else float('nan'):.3f}")
    return r


def yardstick_free(log=print):
    """The true f0 family (the isothermal of the fitted potential, 3 p) + the static potential with (rho, h) FREE,
    fitted from the truth to the same 1000 stars with the convolved likelihood (cached in TRUEFAM_FREE_PATH).  On
    1000 stars the likelihood is flat along the (rho, h) valley and this fit runs to the h bound (50 pc, rho 1.56x,
    -7.7 nats on its own stars, +4..+10 on new ones; no Hessian there): a row of the table, not the yardstick."""
    if os.path.exists(TRUEFAM_FREE_PATH):
        return ST._load(TRUEFAM_FREE_PATH)
    d = data()
    r = S.fit_model(d["z"], d["w"], S.TRUE_F0, "static", {}, reset=True, tag="true family, 1000 stars", S=d["info"])
    r = _finish(r, "1free", "the true family, (ρ, h) free", log)
    ST._save(r, TRUEFAM_FREE_PATH)
    return r


def _cond_cov(H):
    """The (ln A, ln h) covariance with the f0 parameters HELD, from the full Hessian in optimiser units (the
    convention of the flows' sigma here): on 1000 stars the marginal one does not exist for the true family --
    the full Hessian has a ~zero eigenvalue along the rho-h valley (sigma >~ 40 % along it) and its Schur
    complement is not positive-definite."""
    D2 = np.diag([S.SA, S.SH])
    H2 = np.asarray(H)[:2, :2]
    try:
        return D2 @ np.linalg.inv(H2) @ D2 if np.all(np.linalg.eigvalsh(H2) > 0) else None
    except np.linalg.LinAlgError:
        return None


def yardstick(log=print):
    """The true family with (rho, h) HELD at the truth and its f0 parameters fitted; its (ln rho, ln h) covariance
    from the full Hessian there is the true model's sigma on these 1000 stars, the yardstick of the figures ("1b";
    cached in TRUEFAM_PATH).  The marginal covariance (cov) is NaN at N = 1000 (_cond_cov), so the conditional one
    (cov_cond, f0 held) is what the figures use.  See yardstick_free for why (rho, h) are held."""
    if os.path.exists(TRUEFAM_PATH):
        return ST._load(TRUEFAM_PATH)
    d = data()
    m = S.Fit(S.TRUE_F0, "static").set_errors(d["info"])
    m.set_ref(d["zt"], d["wt"])
    J = S.lbfgs(m, d["zt"], d["wt"], 500, fix=("xA", "xh"), reset=False)
    cov, info = S.fit_cov(m, d["zt"], d["wt"])
    r = dict(f0=S.TRUE_F0, pot="static", A=m.A().item(), h=m.h().item(), cov=cov, cov_cond=_cond_cov(info["H"]), nll=J,
             info=info, state={k: v.detach().clone() for k, v in m.state_dict().items()}, start="truth; (rho, h) held",
             nn_bounds=None)
    r = _finish(r, "1b", "the true family, (ρ, h) held at the truth", log)
    ST._save(r, TRUEFAM_PATH)
    return r


def _formula(rec):
    K = int(rec["size"][4:])
    tiny = rec["size"].startswith("tiny")
    T = (rf"$T$ = {K} RealNVP coupling{'s' if K != 1 else ''} $\circ$ affine map" if tiny else
         rf"$T$ = 4 affine couplings with MLP conditioners $1\to{K}\to2$ $\circ$ affine map")
    if rec["base"] == "gauss":
        return [rf"$f_{{\rm fit}}(z,w)=\mathcal{{N}}(T(z,w))\,|\det\partial T|$, {T}   (Gaussian base, {rec['n_params']} parameters)"]
    return [rf"$f_{{\rm fit}}(x)=f_{{\rm iso}}(T(x);\rho_{{\rm dm}},h_{{\rm dm}},s)\,|\det\partial T|$, {T}   (isothermal base, {rec['n_params']} parameters)"]


def fit_key(rec):
    return f"{rec['base']}_{rec['size']}" + ("" if tuple(rec["start"]) == TRUTH_START else "_wrong")


def fit_record(rec):
    """A satellite_nn-style record of an over-fit flow for satellite_steps_plots.plot_fit: f0 through the "logf0"
    hook (rec_logf0), the (rho, h) covariance with the f0 held (cov_cond, recomputed: a few seconds), the formula."""
    d = data()
    m = model_of(rec).set_errors(d["info"])
    cov, _ = S.marginal_cov(S.hessian_sub(m, d["zt"], d["wt"], skip=("flow.", "iso.")))
    return dict(f0=rec["n_params"], pot="static", A=rec["A"], h=rec["h"], cov=None, cov_cond=cov, nll=rec["nll"],
                state=rec["state"], key=fit_key(rec), name=f"{rec['series']}, {rec['n_params']} p", n_f0=rec["n_params"],
                logf0=m.logf0_t, formula=_formula(rec), nn_bounds=None, heldout=rec["heldout"],
                nll_vs_truth=rec["nll_vs_truth"], series=rec["series"], size=rec["size"], start=tuple(rec["start"]))


def fit_runs(records=None, log=print):
    """(runs, sets, mt, keys) for satellite_steps_plots.plot_fit on the 1000-star data set: res = the true family
    ("1b") + every flow with a state, evs = their maps on the data set's grid (cached in MAPS_PATH by (key, A, h,
    nll)); keys in the figure order: the Gaussian-base ladder from the truth, the same from the wrong start, the
    isothermal base."""
    from experiments import satellite_steps_plots as STP
    records = load_records() if records is None else records
    d = data()
    out = dict(z_obs=d["z"], w_obs=d["w"])
    grid, truth = ST.test_grid(out)
    res = {"1b": yardstick(log)}
    order = sorted(records.values(), key=lambda r: (list(SERIES.values()).index(r["series"]) if r["series"] in SERIES.values()
                                                   else 9, r["n_params"]))
    for rec in order:
        r = fit_record(rec)
        res[r["key"]] = r
    store = ST._load(MAPS_PATH)
    evs = {}
    for r in res.values():
        tag = (r["key"], round(r["A"], 9), round(r["h"], 6), round(r["nll"], 4), grid.key)
        if tag not in store:
            store[tag] = dict(name=r["key"], maps=grid.maps(S.rec_logf0(r), S.TDPot.of(r)))
            ST._save(store, MAPS_PATH)
        evs[r["key"]] = dict(store[tag], pot=S.potential_test(r))
    sets = {SEED: (grid, truth, STP.initial_stars(N, SEED), (d["z"], d["w"]))}
    keys = [fit_key(rec) for rec in order]
    return {SEED: (res, evs)}, sets, STP.truth_marginals(), keys


if __name__ == "__main__":
    torch.set_num_threads(2)
    base, sizes = sys.argv[1], sys.argv[2:]
    start = tuple(float(x) for x in os.environ.get("OVERFIT_START", "1.0,250").split(","))
    run(base, sizes, start, int(os.environ.get("OVERFIT_MAXIT", "1500")), os.environ.get("OVERFIT_TAG", ""))
