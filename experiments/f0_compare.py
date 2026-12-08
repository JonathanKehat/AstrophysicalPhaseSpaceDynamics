"""Generic f0 models against one truth (SNN_CASE), static potential: the normalizing flows NF 8 / 16 / 32
and the f0(E) spline ladder (experiments/eqdisc_f0.py), each fitted jointly with rho_dm and h on the data
sets SEEDS.  Neither family is the truth's: the true f0 family (the Gaussian mixture of the multi-width
cases, the isothermal of "iso") is fitted only as the YARDSTICK of sigma (key "1").

    SNN_CASE=w5_15 python -m experiments.f0_compare 122       # one data set, resumable
    -> results/<PREFIX>_cmp_s<seed>.pkl  {key: fit record, key + "@truth": the same fit from the true (A, h)}

THE STARTS.  The blind start is the deepest point of the f0(E) K = 4 profile on a coarse (A, h) grid: the
one-Gaussian grid of satellite_steps.prepare can mislead once the two widths differ a lot (on a 15 + 45 km/s
mock its minima sat at the grid's low-A edge).  Every model is also fitted from the true (A, h) ("@truth"): where the two disagree, the lower
NLL is the model's answer and the blind start was stuck in another basin (best_of()).

Per data set: the one-Gaussian grid + its 3 refined minima (satellite_steps' cache, not used as a start any
more); the f0(E) grid; the yardstick
from both starts; the f0(E) ladder from both; NF 8 -> 16 -> 32 nested from each start (NF 32 from the truth
only if that NF 16 is the lower).  Every record: NLL - NLL(truth) on its stars and on 3 new data sets,
N x KL(true f0 || fitted f0) and the f0 shape (mean, rms width, excess kurtosis) by quadrature.
"""
import math
import os
import pickle
import sys
import time

import numpy as np
import torch

from experiments import cosh_dm as D
from experiments import eqdisc_f0 as E
from experiments import satellite_nn as S
from experiments import satellite_steps as ST

torch.set_default_dtype(torch.float64)

SEEDS = (122, 3, 7)
LADDER = ((0, 0), (2, 0), (3, 0), (4, 0), (6, 0), (8, 0), (12, 0), (16, 0),
          (4, 2), (4, 4), (4, 8), (8, 4), (8, 8))      # no 16 + 16: on the isothermal its f0 fit stalls (> 1 h)
NF_SIZES = (8, 16, 32, 64, 128)       # 64 and 128 added 2026-11-15 (10 + 20 only so far)
NF_SIZES_E = (8, 16, 32)              # with measurement errors (S.ERRORS): the NN ladder's sizes only
N_SUB_GRID = 4000                     # S.ERRORS: the one-Gaussian start grid on this many stars


def path_of(seed):
    return f"results/{ST.PREFIX}_cmp_s{seed}.pkl"


def log(seed, msg):
    print(f"[{S.CASE} s{seed}] {msg}", flush=True)


# ---- the static fits of satellite_steps.prepare, grid run serially ------------------------------------
def scan_serial(z, w):
    from scipy.ndimage import minimum_filter
    G = np.array([ST._scan_row((z, w, A, ST.SCAN_H, False)) for A in ST.SCAN_A])
    loc = G == minimum_filter(G, size=3, mode="nearest")
    mins = sorted(((float(ST.SCAN_A[i]), float(ST.SCAN_H[j]), float(G[i, j] - G.min())) for i, j in zip(*np.where(loc))),
                  key=lambda m: m[2])
    return dict(As=ST.SCAN_A, hs=ST.SCAN_H, nll=G, minima=mins, n_sub=len(z))


def prepare(seed, N=20000):
    """The data set, the one-Gaussian (A, h) grid (run serially: no process pool) and its 3 refined minima,
    in satellite_steps.prepare's cache file (which may also hold its mixture and NF fits)."""
    path = f"results/{ST.PREFIX}_steps_s{seed}_static.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    t0 = time.time()
    if S.ERRORS:                 # the observed stars; the Gaussian start grid (exact-star NLL) on a subsample
        z, w, info = S.make_data(N, seed=seed)
        sub = np.random.default_rng(0).choice(N, min(N_SUB_GRID, N), replace=False)
        sc = scan_serial(z[sub], w[sub])
    else:
        z, w, info = *S.make_data(N, seed=seed), None
        sc = scan_serial(z, w)
    torch.set_num_threads(2)                 # _scan_row set 1 thread (it is written for worker processes)
    log(seed, f"grid done [{(time.time() - t0) / 60:.1f} min], minima {[m[:2] for m in sc['minima'][:3]]}")
    cands = [S.fit_theta(z, w, "gauss", False, start=m[:2]) for m in sc["minima"][:3]]
    out = dict(N=N, seed=seed, z_obs=z, w_obs=w, err=info, fits=[min(cands, key=lambda r: r["nll"])], scan_static=sc)
    ST._save(out, path)
    return out


GRID_A = np.round(np.arange(0.5, 1.601, 0.1), 2)      # the f0(E) grid of the blind start
GRID_H = np.arange(170.0, 340.1, 10.0)


def blind_start(z, w):
    """(A, h) of the deepest point of the f0(E) K = 4 profile (f0 re-fitted by Newton at every node) on the
    GRID_A x GRID_H grid, and the grid."""
    zt, wt = torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float))
    P = np.full((len(GRID_A), len(GRID_H)), np.nan)
    p = None                                       # f0 warm-started from the previous node (snake order)
    for i, A in enumerate(GRID_A):
        for j in (range(len(GRID_H)) if i % 2 == 0 else reversed(range(len(GRID_H)))):
            with torch.no_grad():
                zb, wb = S.backint(zt, wt, torch.tensor(float(A)), torch.tensor(float(GRID_H[j])))
            f0 = E.EqDiscF0(4, 0, (float(zb.mean()), float(zb.std()), float(wb.mean()), float(wb.std())), len(z))
            p, P[i, j], _, _ = E.newton_p(f0, zb, wb, f0.p0() if p is None else p, n_iter=40)
    i, j = np.unravel_index(np.nanargmin(P), P.shape)
    return (float(GRID_A[i]), float(GRID_H[j])), dict(As=GRID_A, hs=GRID_H, nll=P)


def state_at(state, A, h):
    """A Fit state with its (A, h) moved to (A, h) (the f0 part is re-centred by the fit's reset)."""
    st = {k: v.clone() for k, v in state.items()}
    st["xA"] = torch.tensor(math.log(A) / S.SA)
    st["xh"] = torch.tensor(math.log(h / S.H_TRUE) / S.SH)
    return st


# ---- the isothermal family (the yardstick of case "iso") ------------------------------------------------
_ZI = torch.linspace(-6000.0, 6000.0, 12001)


def _iso_logp(x, z, w):
    """log f0 = -[(w - m_w)^2 / 2 + Phi_0(z - m_z; A, h)] / s^2 - log Z: an isothermal of the MODEL potential
    displaced by (m_z, m_w).  x = (ln A, ln h, m_z, m_w, ln s)."""
    A, h, s = torch.exp(x[0]), torch.exp(x[1]), torch.exp(x[4])
    lz = torch.logsumexp(-S._phi0_t(_ZI, A, h) / s ** 2, 0) + math.log(float(_ZI[1] - _ZI[0]))
    return (-(0.5 * (w - x[3]) ** 2 + S._phi0_t(z - x[2], A, h)) / s ** 2
            - lz - torch.log(s) - 0.5 * math.log(2 * math.pi))


def iso_logf0(rec):
    x = torch.tensor([math.log(rec["A"]), math.log(rec["h"]), *rec["p"][:2], math.log(rec["p"][2])])
    return lambda z, w: _iso_logp(x, z, w)


def fit_iso(z, w, start):
    """The isothermal family + static potential (5 numbers) by cosh_dm.minimize_theta from (A, h) = start."""
    t0 = time.time()
    zt, wt = torch.as_tensor(np.asarray(z, float)), torch.as_tensor(np.asarray(w, float))
    zb, wb = S.backint_np(z, w, *start)

    def nll(x):
        zb_, wb_ = S.backint(zt, wt, torch.exp(x[0]), torch.exp(x[1]))
        return -_iso_logp(x, zb_, wb_).sum()
    x0 = [math.log(start[0]), math.log(start[1]), float(np.mean(zb)), float(np.mean(wb)), math.log(float(np.std(wb)))]
    bounds = list(S._TH_BOUNDS) + [(-300.0, 300.0), (-30.0, 30.0), (math.log(3.0), math.log(150.0))]
    x, f, cov, dec = D.minimize_theta(nll, x0, bounds, scale=(0.01, 0.01, 5.0, 0.2, 0.01))
    return dict(f0="iso", pot="static", A=math.exp(x[0]), h=math.exp(x[1]), cov=cov[:2, :2], cov_full=cov,
                nll=float(f), p=(float(x[2]), float(x[3]), math.exp(x[4])), n_f0=3, newton_dec=dec,
                wall=time.time() - t0)


# ---- the f0 against the truth, by quadrature --------------------------------------------------------------
def _truth_grid(n=361):
    sz = max(np.std(S.initial_draw(200000, 0)[0]), 1.0)
    sw = max(s for _, s in S.MIX)
    g = torch.linspace(-8.0, 8.0, n)
    Z, W = torch.meshgrid(g * sz, S.MU_W + g * sw, indexing="ij")
    return Z.reshape(-1), W.reshape(-1), float(g[1] - g[0]) ** 2 * sz * sw


def f0_numbers(rec, N=20000):
    """N x KL(true f0 || fitted f0) and the fitted f0's shape (m_z, m_w, rms s_z, rms s_w, excess kurtosis
    z, w), by quadrature on the true f0's support."""
    Z, W, dA = _truth_grid()
    with torch.no_grad():
        lt, lf = S.true_logf0(Z, W), S.rec_logf0(rec)(Z, W)
    pt = torch.exp(lt) * dA
    kl = float(N * (pt * (lt - lf)).sum() / pt.sum())
    q = torch.softmax(lf, 0)
    out = []
    for x in (Z, W):
        m = q @ x
        c2, c4 = q @ (x - m) ** 2, q @ (x - m) ** 4
        out.append((float(m), float(c2.sqrt()), float(c4 / c2 ** 2 - 3)))
    return kl, np.array([out[0][0], out[1][0], out[0][1], out[1][1], out[0][2], out[1][2]])


def true_shape():
    Z, W, dA = _truth_grid()
    with torch.no_grad():
        q = torch.softmax(S.true_logf0(Z, W), 0)
    out = []
    for x in (Z, W):
        m = q @ x
        c2, c4 = q @ (x - m) ** 2, q @ (x - m) ** 4
        out.append((float(m), float(c2.sqrt()), float(c4 / c2 ** 2 - 3)))
    return np.array([out[0][0], out[1][0], out[0][1], out[1][1], out[0][2], out[1][2]])


# ---- one data set ----------------------------------------------------------------------------------------
def _finish(r, key, z, w, sets, t_sets, t_nll, frozen):
    """key, name, NLL against the truth (own stars, the 3 new sets), f0 distance and shape."""
    from experiments import satellite_steps_plots as STP
    r["key"] = key
    r["name"] = STP.label(r)
    r["nll_vs_truth"] = r["nll"] - t_nll
    r["heldout"] = np.array([frozen(r, *zw) - t for zw, t in zip(sets, t_sets)])
    r["kl_true"], r["shape_q"] = f0_numbers(r)
    return r


def _nll_frozen_any(r, z, w, Sg=None):
    return S.nll_of(r, z, w, Sg)


TRUTH_START = (S.A_TRUE, S.H_TRUE)
YARDSTICK_SEED = 122           # the true f0 family is fitted on this data set only


def run(seed):
    torch.set_num_threads(2)
    path = path_of(seed)
    res = ST._load(path)
    t0 = time.time()
    out = prepare(seed)
    z, w = out["z_obs"], out["w_obs"]
    Sg = out.get("err")                                 # the stars' measurement covariance (S.ERRORS), else None
    g = next(r for r in out["fits"] if r["f0"] == "gauss")
    sets = [S.make_data(len(z), seed=s) for s in S.HELDOUT_SEEDS]      # (z, w[, info]) each
    t_sets = [S.nll_of(S.TRUTH_REC, *zw) for zw in sets]
    t_nll = S.nll_of(S.TRUTH_REC, z, w, Sg)

    def save():
        ST._save(res, path)

    def done(key, r, frozen, start):
        r["start"] = tuple(start)
        res[key] = _finish(r, key.split("@")[0], z, w, sets, t_sets, t_nll, frozen)
        save()
        log(seed, f"{key}: A {r['A']:.5f}, h {r['h']:.2f}, NLL - truth {r['nll_vs_truth']:+.1f}, new stars "
                  f"{np.round(r['heldout'], 1)}, N KL {r['kl_true']:.1f} [{(time.time() - t0) / 60:.0f} min]")
    if "grid_eq4" not in res:
        if S.ERRORS:                                    # the start = the one-Gaussian grid fit (no f0(E) grid)
            res["grid_eq4"] = dict(start=(g["A"], g["h"]), note="the Gaussian start fit of prepare (S.ERRORS)")
        else:
            st_, grid = blind_start(z, w)
            res["grid_eq4"] = dict(grid, start=st_)
        save()
        log(seed, f"start {res['grid_eq4']['start']} [{(time.time() - t0) / 60:.0f} min]")
    starts = (("", res["grid_eq4"]["start"]),)        # 2026-11-15: blind start only (no refit from the truth)
    # the yardstick: the true f0 family, once (data set YARDSTICK_SEED; with errors on every data set)
    for sfx, st_ in starts:
        if "1" + sfx in res or (seed != YARDSTICK_SEED and not S.ERRORS):
            continue
        if S.TRUE_F0 == "mix":
            y = S.fit_model(z, w, "mix", "static", state_at(g["state"], *st_), reset=True, tag=f"mix from {st_}", S=Sg)
        elif S.ERRORS:                                  # the isothermal family through Fit (convolved likelihood)
            y = S.fit_model(z, w, "iso", "static", state_at(g["state"], *st_), reset=True, tag=f"iso from {st_}", S=Sg)
        else:
            y = fit_iso(z, w, st_)
        y["n_f0"] = y.get("n_f0", S.Fit(y["f0"], "static").n_f0())     # 3K + 1 for the mixture, 3 for the isothermal
        done("1" + sfx, y, _nll_frozen_any, st_)
    # the f0(E) ladder, from both starts (not with measurement errors: no convolved likelihood for it)
    for K, n in ([] if S.ERRORS else LADDER):
        for sfx, st_ in starts:
            key = "EQ" + str(K) + (f"+psi{n}" if n else "") + sfx
            if key not in res:
                done(key, E.fit(z, w, K, n, start=st_, log=lambda s_, **k: log(seed, s_)), E.nll_frozen, st_)
    # the flows: NF 8 -> 16 -> 32 nested from the start
    for sfx, st_ in starts:
        prev = None
        for n in (NF_SIZES_E if S.ERRORS else NF_SIZES):
            key = f"NF{n}{sfx}"
            if key in res:
                prev = res[key]["state"]
                continue
            if n == 32 and sfx and res["NF16@truth"]["nll"] > res["NF16"]["nll"] - 1.0:
                continue
            r = S.fit_model(z, w, n, "static", prev or state_at(g["state"], *st_), reset=prev is None,
                            tag=f"{S.CASE} s{seed} NF{n}{sfx}", S=Sg)
            r["n_f0"] = n
            done(key, r, _nll_frozen_any, st_)
            prev = r["state"]
    log(seed, f"DONE [{(time.time() - t0) / 60:.0f} min]")
    return res


def best_of(res, key):
    """The lower-NLL fit of `key` (blind start) and `key`@truth, with how they compare: "start" = which one,
    "dnll_start" = NLL(blind) - NLL(truth start) (> 0: the blind start was stuck in another basin)."""
    a, b = res.get(key), res.get(key + "@truth")
    if a is None or b is None:
        r = dict(a or b)
        r["start_used"], r["dnll_start"] = ("blind" if a is not None else "truth"), float("nan")
        return r
    r = dict(a if a["nll"] <= b["nll"] else b)
    r["start_used"] = "blind" if a["nll"] <= b["nll"] else "truth"
    r["dnll_start"] = a["nll"] - b["nll"]
    r["other"] = dict(A=(b if r["start_used"] == "blind" else a)["A"], h=(b if r["start_used"] == "blind" else a)["h"])
    return r


# ---- + the time-dependent NN potential (capped at ALPHA = 10 % of the fit's own static potential) ------------
NN_HIDDEN = 2                  # 8 weights
NN_KEYS = ["1+NN"] + [f"NF{n}+NN" for n in (8, 16, 32)]


def iso_state(rec):
    """A Fit("iso") state at a static fit_iso record (its A, h and f0 numbers)."""
    m = S.Fit("iso", "static", rec["A"], rec["h"])
    with torch.no_grad():
        m.iso.m.copy_(torch.tensor([rec["p"][0] / 10.0, rec["p"][1]]))
        m.iso.ls.copy_(torch.tensor(math.log(rec["p"][2])))
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def nn_share(r):
    """Largest |Phi_NN(z, t)| / Phi_0,fit(z) over |z| > 50 pc and 0 < t < T_OBS (the cap is S.ALPHA)."""
    F = S.TDPot.of(r).phi_nn(np.linspace(0.0, S.T_OBS, 801))
    p0 = S.phi_static(S.ZGRID, r["A"], r["h"])
    ok = np.abs(S.ZGRID) > 50.0
    return float((np.abs(F[:, ok]) / p0[ok]).max())


def run_nn(seed):
    """The true family (once) and NF 8 / 16 / 32, each + the time-dependent NN potential, from its static fit
    with the NN output at zero; key "<static key>+NN" in path_of(seed)."""
    torch.set_num_threads(2)
    path = path_of(seed)
    res = ST._load(path)
    out = prepare(seed)
    z, w = out["z_obs"], out["w_obs"]
    Sg = out.get("err")
    t0 = time.time()
    for key in NN_KEYS:
        if key in res:
            continue
        base = best_of(res, key[:-3])
        f0 = base["f0"]
        start = iso_state(base) if f0 == "iso" and "state" not in base else base["state"]
        r = S.fit_model(z, w, f0, "nn", start, n_hidden=NN_HIDDEN, tag=f"{S.CASE} s{seed} {key}", S=Sg)
        r = ST._finish(r, z, w, key, key, Sg)
        r["n_f0"] = base["n_f0"]
        r["n_hidden"] = NN_HIDDEN
        r["kl_true"], r["shape_q"] = f0_numbers(r)
        r["nn_share"] = nn_share(r)
        r["name"] = None
        res[key] = r
        ST._save(res, path)
        log(seed, f"{key}: A {r['A']:.5f}, h {r['h']:.2f}, NLL - truth {r['nll_vs_truth']:+.1f}, new stars "
                  f"{np.round(r['heldout'], 1)}, N KL {r['kl_true']:.1f}, max |Phi_NN|/Phi_0 {r['nn_share']:.3f} "
                  f"[{(time.time() - t0) / 60:.0f} min]")
    log(seed, f"NN DONE [{(time.time() - t0) / 60:.0f} min]")
    return res


if __name__ == "__main__":
    if sys.argv[1] == "nn":
        run_nn(int(sys.argv[2]))
    else:
        run(int(sys.argv[1]))
