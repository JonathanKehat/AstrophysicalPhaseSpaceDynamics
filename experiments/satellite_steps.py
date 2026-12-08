"""The double-Gaussian + satellite mock, step by step: one fit per question.
(notebook NF_fit__double_gaussian_satellite__step_by_step.ipynb; the machinery is satellite_nn.py)

Data (satellite_nn.make_data, N = 20000, seed 3): f0 = N(z; 0, 259.4 pc) N(w; 0, 20 km/s) at t = 0; potential
Phi_0(z; rho_dm, h) = 3 fixed baryon sheets + the dark-matter layer rho_dm cosh(z/h), rho_dm = 0.01 Msun/pc^3,
h = 250 pc; the satellite = a uniform pull, a Gaussian pulse at t = 300 Myr (width 5 Myr, int a dt = -4 km/s);
observed at t = 800 Myr.

The free potential parameters are rho_dm and h (satellite_nn.SCALE = "rho": the fit parameter "A" is
rho_dm / 0.01, and the baryons are fixed).  Results in results/SNNR_*.

Step 1  THE TRUE MODEL.  f0 = a LINEAR bijection of a unit normal, z0 = mu_z + s_z u, w0 = mu_w + s_w v (4
        numbers; for a given potential their ML values are the mean and sd of the back-integrated stars,
        so they are solved exactly); potential = Phi_0(rho_dm, h) + the TRUE satellite (fixed).  Free: rho_dm, h.
        (1a) the NLL on a (rho_dm, h) grid on ALL the stars -> where the minima are;
        (1b) L-BFGS + Newton from the 3 deepest grid minima, the lowest kept = THE step-1 fit;
        (1c) the same model fitted on 30 independent data sets (seeds 100-129): bias and honest sigma.
Step 2  The satellite replaced by the capped NN(z, t) (satellite_nn.TimeNN) with H = 1, 2, 4, 8 hidden units
        (4H weights); f0 still linear.  Each H fitted twice:
          BLIND  from the static fit (Phi_0 alone, as real data would give it), the NN output 0;
          CHECK  from the step-1 fit, one hidden unit set to a copy of the satellite.
        CHECK ends lower than BLIND -> the blind optimiser missed the minimum;  BLIND ends lower -> the
        data prefer the blind solution to the satellite (not the optimiser).
Step 3  f0 = a NON-LINEAR flow: the linear map + K affine couplings, each (log-scale, shift) of one
        coordinate = Linear(1 -> 2) of tanh(the other), 4 params each (8 params: K = 1, 16: K = 3).
        (3a) with the TRUE satellite, from the step-1 fit (couplings = identity);
        (3b) with the NN of the H chosen in step 2, BLIND (from the flow's static fit) and CHECK (from the
        step-1 fit with the NN at the satellite).
Every fit: L-BFGS 1200 iterations, then the Hessian errors of (rho_dm, h); the NLL on 3 new data sets.

The cases "static" and "shifted" (satellite_nn.CASE, env SNN_CASE; results/STNN_*, results/SHNN_*) have no
satellite, so the true model is the static one and the steps are:
Step 1  linear f0 + Phi_0(rho_dm, h): the grid on all stars, the 3 deepest minima refined (= prepare's fit); the
        30 refits (1c).
Step 2  + NN(z, t) with H = 1, 2, 4, 8 units (|Phi_NN| < 10 % of Phi_0(z) at every z, t), from the step-1 fit
        with the NN output 0 (the only start: there is no satellite to start at).
Step 3  (3a) NF 8 / 16 + Phi_0 (from the nested static flow fits of prepare); (3b) NF 8 / 16 + NN H_CHOSEN.
run_case(): steps 1 on data sets 3 and 7, the 30 refits, then every fit on the MEDIAN data set of the 32 (by
the true model's joint n-sigma) and on 3 and 7.
The cases "w2" and "w3" (results/W2NN_*, W3NN_*) are "shifted" with a 2- / 3-Gaussian f0: the true f0 family
is then the mixture (satellite_nn.MixF0), fitted with rho_dm and h from the linear-f0 fit; steps 1-3 as above
with "linear f0" read as the mixture.
"""
import math
import os
import pickle
import time

import numpy as np
import torch

from experiments import satellite_nn as S

PREFIX = {"satellite": "SNNR",  # results/SNNR_*: rho_dm and h free (satellite_nn.SCALE = "rho"); results/SNN_steps*
          "static": "STNN",       # hold the earlier fits with A on the whole potential
          "shifted": "SHNN", "w2": "W2NN", "w3": "W3NN",
          "w10_20": "W1020NN", "w5_15": "W515NN", "w5_20": "W520NN", "iso": "ISONN"}[S.CASE] \
    + ("E" if S.ERRORS else "")                        # "E": measurement errors + ln cosh DM (satellite_nn.ERRORS)
if S.ERRORS:
    from experiments import gaia_errors as _GE
    PREFIX += {"analytic": "", "catalogue": "G"}[_GE.ERR_MODEL]   # "G": errors drawn from the Gaia DR3 catalogue (gaia_errors)
F0_NAME = {"gauss": "linear f0", "iso": "isothermal f0"}.get(S.TRUE_F0, f"{S.K_TRUE}-Gaussian f0")   # the true family
NN_SIZES = (1, 2, 4, 8)
WORKERS = int(os.environ.get("SNN_WORKERS", 4))    # fit processes (~2-4.5 GB each)
SCAN_A = np.round(np.arange(0.50, 1.6001, 0.02), 4)    # the grid of rho_dm / 0.01
SCAN_H = np.arange(170.0, 340.1, 5.0)
NF_SIZES = (8, 16)
H_CHOSEN = 2                   # from step 2 (the notebook shows why)
MAX_ITER = 1200


def _load(path):
    return pickle.load(open(path, "rb")) if os.path.exists(path) else {}


def _save(res, path):
    pickle.dump(res, open(path, "wb"))


def _finish(r, z, w, key, label, Sg=None):
    """Name, held-out NLL, NLL against the truth, and (if the full marginal one does not exist) the
    (A, h) covariance with the NN held fixed.  `Sg`: the stars' measurement covariance (SNN_ERRORS)."""
    r["key"], r["name"] = key, label
    r["n_f0"] = r.get("n_f0", S.Fit(r["f0"], "static").n_f0())
    if "cov_cond" not in r and not np.all(np.isfinite(r["cov"])):
        r["cov_cond"] = S.nn_diagnostics(r, z, w, S=Sg)["cov_cond"]
    if "heldout" not in r:
        r["heldout"] = S.heldout(r, [S.make_data(len(z), seed=s) for s in S.HELDOUT_SEEDS])
    r["nll_vs_truth"] = r["nll"] - S.nll_of(S.TRUTH_REC, z, w, Sg)
    return r


# ---- the data sets ------------------------------------------------------------------------------------
SEEDS = (3, 7, 8)              # the notebook's data set + 2 more (4, 5, 6 are the held-out sets)


def path_of(seed):
    return f"results/{PREFIX}_steps_s{seed}.pkl"


PATH = path_of(3)


def _scan_row(job):
    z, w, A, hs, sat = job
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    nll = S.theta_nll(z, w, "gauss", sat)
    with torch.no_grad():
        return [float(nll(torch.tensor([math.log(A), math.log(h)]))) for h in hs]


def scan(z, w, sat, workers=WORKERS):
    """The linear-f0 NLL on the (A, h) grid satellite_nn.SCAN_A x SCAN_H on ALL the stars, with the true
    satellite (`sat`) or a static potential; its local minima, deepest first."""
    from multiprocessing import get_context
    from scipy.ndimage import minimum_filter
    with get_context("spawn").Pool(workers) as p:
        G = np.array(p.map(_scan_row, [(z, w, A, SCAN_H, sat) for A in SCAN_A]))
    loc = G == minimum_filter(G, size=3, mode="nearest")
    mins = sorted(((float(SCAN_A[i]), float(SCAN_H[j]), float(G[i, j] - G.min())) for i, j in zip(*np.where(loc))),
                  key=lambda m: m[2])
    return dict(As=SCAN_A, hs=SCAN_H, nll=G, minima=mins, n_sub=len(z))


def prepare(seed, N=20000, workers=WORKERS):
    """A data set and its STATIC fits (the BLIND starts of steps 2-3): the linear f0 in a static potential
    (grid on all stars, 3 deepest minima refined), [the mixture f0 of the multi-width cases, from each of
    the 3 refined minima, the lowest kept], then NF 4p -> 8p -> 16p static, nested."""
    path = f"results/{PREFIX}_steps_s{seed}_static.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    torch.set_default_dtype(torch.float64)
    z, w = S.make_data(N, seed=seed)
    zt, wt = torch.tensor(z), torch.tensor(w)
    sc = scan(z, w, False, workers)
    cands = [S.fit_theta(z, w, "gauss", False, start=m[:2]) for m in sc["minima"][:3]]
    g = min(cands, key=lambda r: r["nll"])
    recs, prev = [g], g["state"]
    if S.TRUE_F0 == "mix":
        recs.append(min((S.fit_model(z, w, "mix", "static", c["state"], reset=True, tag=f"mix from {c['start']}")
                         for c in cands), key=lambda r: r["nll"]))
    for n in (4, 8, 16):
        m = S.warm(S.Fit(n, "static"), prev)
        if n == 4:
            m.set_ref(zt, wt)
        J = S.lbfgs(m, zt, wt, max_iter=1500, reset=False)
        recs.append(dict(f0=n, pot="static", A=m.A().item(), h=m.h().item(), cov=None, nll=J,
                         state={k: v.detach().clone() for k, v in m.state_dict().items()}, info={}))
        prev = recs[-1]["state"]
    out = dict(N=N, seed=seed, z_obs=z, w_obs=w, fits=recs, scan_static=sc)
    _save(out, path)
    return out


# ---- step 1 -------------------------------------------------------------------------------------------
def step1(out, path=PATH, workers=WORKERS):
    """(1a) the true model's NLL on the (A, h) grid of satellite_nn.SCAN_A x SCAN_H, all stars;
    (1b) fit_theta from its 3 deepest local minima, the lowest = the step-1 fit; (1c) the 30 refits."""
    res = _load(path)
    z, w = out["z_obs"], out["w_obs"]
    if not S.SAT_IN_DATA and "1b" not in res:       # the true model is the static one: prepare's fit
        res["1a"] = out["scan_static"]
        true = next(r for r in out["fits"] if r["f0"] == S.TRUE_F0 and r["pot"] == "static")
        res["1b"] = _finish(dict(true), z, w, "1", f"1: {F0_NAME} + static potential")
        _save(res, path)
    if "1a" not in res:
        res["1a"] = scan(z, w, True, workers)
        _save(res, path)
    if "1b" not in res:
        cands = [S.fit_theta(z, w, "gauss", True, start=m[:2]) for m in res["1a"]["minima"][:3]]
        best = min(cands, key=lambda r: r["nll"])
        res["1b_starts"] = [dict(start=r["start"], A=r["A"], h=r["h"], nll=r["nll"]) for r in cands]
        res["1b"] = _finish(best, z, w, "1", "1: linear f0 + true satellite")
        _save(res, path)
    if "1c" not in res:
        res["1c"] = S.seed_fits(range(100, 130), N=out["N"], workers=workers, tag=f"{PREFIX}_ref")
        _save(res, path)
    return res


def _truth_nll_job(seed):
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    z, w = S.make_data(20000, seed=seed)
    return seed, S.nll_of(S.TRUTH_REC, z, w)


def step1c_truth_nll(seedfits, path="results/SNN_steps_1c.pkl", workers=S.MAX_WORKERS):
    """NLL(truth) on each of the 30 data sets of 1c (to compare with each fit's NLL); cached."""
    from multiprocessing import get_context
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    with get_context("spawn").Pool(workers) as p:
        out = dict(p.map(_truth_nll_job, [int(r["seed"]) for r in seedfits]))
    _save(out, path)
    return out


# ---- steps 2 and 3 ------------------------------------------------------------------------------------
def _fit_job(job):
    key, label, f0, pot, nh, start, sat_start, reset, z, w = job
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    t0 = time.time()
    r = S.fit_model(z, w, f0, pot, start, max_iter=MAX_ITER, tag=label, sat_start=sat_start, reset=reset,
                    n_hidden=nh or S.N_HIDDEN)
    r["n_hidden"] = nh
    r = _finish(r, z, w, key, label)
    r["wall"] = time.time() - t0
    print(f"  [{label}] A = {r['A']:.4f}, h = {r['h']:.1f}, NLL - truth {r['nll_vs_truth']:.2f}, "
          f"new stars {np.round(r['heldout'], 1)}  [{r['wall'] / 60:.0f} min]", flush=True)
    return r


def _reuse(src, key, label, z, w):
    """A fit already run (2026-11-09/10) by satellite_nn.run_variants / run_starts: the same model, data,
    start and optimiser as its step here; copied under the step's name."""
    r = dict(src)
    r.pop("name", None)
    r["reused_from"] = src["name"] + (" [from the satellite]" if src.get("start") == "satellite" else "")
    return _finish(r, z, w, key, label)


def jobs_2_3(out, res):
    """The fits of steps 2 and 3: reused where satellite_nn already ran the same fit, else a job."""
    z, w = out["z_obs"], out["w_obs"]
    stat = {r["f0"]: r["state"] for r in out["fits"] if r["pot"] == "static"}
    one = res["1b"]["state"]
    seed3 = out["seed"] == 3 and S.SCALE == "all"     # fits from satellite_nn to reuse: old model only
    var = _load("results/SNN_N20000_variants.pkl") if seed3 else {}
    tst = _load("results/SNN_N20000_truthstart.pkl") if seed3 else {}
    reuse, jobs = {}, []
    if not S.SAT_IN_DATA:                           # no satellite: one start, the static fit (NN output 0)
        for nh in NN_SIZES:
            jobs.append((f"2 H={nh}", f"2: {F0_NAME} + NN(z,t) {nh} unit{'s' * (nh > 1)} ({4 * nh} params)",
                         S.TRUE_F0, "nn", nh, one, False, False))
        for k in NF_SIZES:
            jobs.append((f"3a NF{k}", f"3a: NF {k}p + static potential", k, "static", 0, stat[k], False, False))
            jobs.append((f"3b NF{k}", f"3b: NF {k}p + NN(z,t) {H_CHOSEN} units ({4 * H_CHOSEN} params)",
                         k, "nn", H_CHOSEN, stat[k], False, False))
        return reuse, jobs
    for nh in NN_SIZES:
        for start in ("blind", "check"):
            key = f"2-{start} H={nh}"
            label = f"2-{start}: linear f0 + NN(z,t) {nh} unit{'s' * (nh > 1)} ({4 * nh} params)"
            src = var.get(("nn", nh)) if start == "blind" else tst.get(("nn", nh, "satellite"))
            if src is not None:
                reuse[key] = (src, label)
            else:
                jobs.append((key, label, "gauss", "nn", nh, stat["gauss"] if start == "blind" else one,
                             start == "check", False))
    for k in NF_SIZES:
        jobs.append((f"3a NF{k}", f"3a: NF {k}p + true satellite", k, "sat", 0, one, False, True))
        for start in ("blind", "check"):
            jobs.append((f"3b-{start} NF{k}", f"3b-{start}: NF {k}p + NN(z,t) {H_CHOSEN} units ({4 * H_CHOSEN} params)",
                         k, "nn", H_CHOSEN, stat[k] if start == "blind" else one, start == "check", start == "check"))
    return reuse, jobs


def steps_2_3(out, path=PATH, workers=WORKERS):
    from multiprocessing import get_context
    res = _load(path)
    z, w = out["z_obs"], out["w_obs"]
    reuse, jobs = jobs_2_3(out, res)
    for key, (src, label) in reuse.items():
        if key not in res:
            res[key] = _reuse(src, key, label, z, w)
    _save(res, path)
    todo = [j + (z, w) for j in jobs if j[0] not in res]
    if todo:
        with get_context("spawn").Pool(min(workers, len(todo))) as pool:
            for r in pool.imap_unordered(_fit_job, todo):
                res[r["key"]] = r
                _save(res, path)
    return res


def records(res, step):
    """The fit records of one step ("2", "3a", "3b"), in the notebook's order."""
    starts = ("blind", "check") if S.SAT_IN_DATA else ("",)
    pre = lambda st: f"-{st}" if st else ""
    keys = {"2": [f"2{pre(s)} H={h}" for h in NN_SIZES for s in starts],
            "3a": [f"3a NF{k}" for k in NF_SIZES],
            "3b": ([f"3b{pre(s)} NF{k}" for k in NF_SIZES for s in starts] if S.SAT_IN_DATA else
                   [nf_key(k, h) + x for k in NF_SIZES for h in NN_SIZES for x in ("", FROM_NN)])}[step]
    return [res[k] for k in keys if k in res]


# ---- step 3b with every NN size (cases without a satellite) ----------------------------------------------
FROM_NN = " from NN"           # key suffix: the refit started at the linear-f0 fit's NN


def nf_key(k, nh):
    """Key of NF k p + NN with nh units; H_CHOSEN keeps the key of the original step-3b fit."""
    return f"3b NF{k}" if nh == H_CHOSEN else f"3b NF{k} H={nh}"


def nn_share(r):
    """Largest |Phi_NN(z, t)| / Phi_0,fit(z) of a fit over the (t, z) grid (0 without an NN)."""
    if r["pot"] != "nn":
        return 0.0
    pn = S.TDPot.of(r).phi_nn(np.linspace(0.0, S.T_OBS, 801))
    p0 = S.phi_static(S.ZGRID, r["A"], r["h"])[None, :]
    return float(np.divide(np.abs(pn), p0, out=np.zeros_like(pn), where=p0 > 0).max())


def _seed_fit_job(job):
    return job[0], _fit_job(job[1])


def _run_jobs(jobs, workers):
    """[(seed, step-2/3 job)] in a pool; each fit saved into its data set's results file as it ends."""
    from multiprocessing import get_context
    if not jobs:
        return
    z_w = {s: (lambda o: (o["z_obs"], o["w_obs"]))(prepare(s)) for s in {s for s, _ in jobs}}
    with get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        for s, r in pool.imap_unordered(_seed_fit_job, [(s, j + z_w[s]) for s, j in jobs]):
            res = _load(path_of(s))
            res[r["key"]] = r
            _save(res, path_of(s))


def nf_ladder(seeds, workers=WORKERS):
    """NF 8 / 16 + NN with H = 1, 2, 4, 8 units (step 2's sizes), from the flow's static fit with the NN
    output 0, like step 2.  Then every NF + NN fit whose NN stayed below 1 % of Phi_0 is refitted from the NN
    of the linear-f0 fit with the same H (key + FROM_NN): an empty NN is then the data's choice, not an
    optimiser that never moved from 0.  Longest fits first."""
    def label(k, nh, x=""):
        return f"3b: NF {k}p + NN(z,t) {nh} unit{'s' * (nh > 1)} ({4 * nh} params){x}"
    sizes = [(k, nh) for k in sorted(NF_SIZES, reverse=True) for nh in sorted(NN_SIZES, reverse=True)]
    stat = {s: {r["f0"]: r["state"] for r in prepare(s)["fits"] if r["pot"] == "static"} for s in seeds}
    _run_jobs([(s, (nf_key(k, nh), label(k, nh), k, "nn", nh, stat[s][k], False, False))
               for k, nh in sizes for s in seeds if nf_key(k, nh) not in _load(path_of(s))], workers)
    jobs = []
    for k, nh in sizes:
        for s in seeds:
            res = _load(path_of(s))
            if nn_share(res[nf_key(k, nh)]) < 0.01 and nf_key(k, nh) + FROM_NN not in res:
                nn = {n: v for n, v in res[f"2 H={nh}"]["state"].items() if n.startswith("nn.")}
                jobs.append((s, (nf_key(k, nh) + FROM_NN, label(k, nh, ", NN started at the linear-f0 fit's"),
                                 k, "nn", nh, {**stat[s][k], **nn}, False, False)))
    _run_jobs(jobs, workers)


def test_grid(out):
    """The comparison grid (the data set's own window and stars) and the true maps on it."""
    from experiments import fit_tests as T
    z, w = out["z_obs"], out["w_obs"]
    zlim, wlim = S.window(z, w)
    grid = T.Grid(z, w, zlim, wlim, S.DFDT_SCALE, S.T_OBS)
    return grid, grid.maps(S.true_logf0, S.TDPot(S.A_TRUE, S.H_TRUE, sat=S.SAT_IN_DATA))


def test_setup(out):
    """test_grid, and the reference: the 30 refits of 1c measured on THIS grid (cached per data set).  A data
    set that is itself one of the 30 (seeds 100-129) is left out of its own reference (29 refits)."""
    grid, truth = test_grid(out)
    fits = [r for r in S.seed_fits(range(100, 130), N=out["N"], tag=f"{PREFIX}_ref") if r["seed"] != out["seed"]]
    ref = S.reference(grid, truth, fits, tag=f"{PREFIX}_s{out['seed']}")
    return grid, truth, ref


def evaluate(out, res, workers=min(3, WORKERS)):
    """The EMD tests of every step fit (satellite_nn.evaluate; cached in results/<PREFIX>_steps_s<seed>_tests.pkl)."""
    grid, truth, ref = test_setup(out)
    recs = [res["1b"]] + records(res, "2") + records(res, "3a") + records(res, "3b")
    cache = f"results/{PREFIX}_steps_s{out['seed']}_tests.pkl"
    evs = S.evaluate_parallel(recs, grid, truth, ref, cache, workers=workers)
    return grid, truth, ref, {r["key"]: e for r, e in zip(recs, evs)}


def run_seed(seed, emd=True):
    t0 = time.time()
    out = prepare(seed)
    print(f"seed {seed}: static fits done [{(time.time() - t0) / 60:.0f} min]", flush=True)
    step1(out, path_of(seed))
    print(f"seed {seed}: step 1 done [{(time.time() - t0) / 60:.0f} min]", flush=True)
    steps_2_3(out, path_of(seed))
    print(f"seed {seed}: steps 2-3 fitted [{(time.time() - t0) / 60:.0f} min]", flush=True)
    if emd:
        evaluate(out, _load(path_of(seed)))
    print(f"seed {seed}: ALL DONE{'' if emd else ' (no EMD tests)'} [{(time.time() - t0) / 60:.0f} min]", flush=True)


def fit_maps(out, res):
    """What the figures draw when the EMD tests are not run: the grid, the true maps, and per fit its f0,
    f(t_obs) and df/dt on the grid + its potential test, keyed like evaluate(); cached in
    results/<PREFIX>_steps_s<seed>_maps.pkl."""
    grid, truth = test_grid(out)
    recs = [res["1b"]] + records(res, "2") + records(res, "3a") + records(res, "3b")
    path = f"results/{PREFIX}_steps_s{out['seed']}_maps.pkl"
    store = _load(path)
    tag = lambda r: (r["key"], round(r["A"], 9), round(r["h"], 6), round(r["nll"], 4), grid.key)
    for r in recs:
        if tag(r) not in store:
            store[tag(r)] = dict(name=r["name"], maps=grid.maps(S.rec_logf0(r), S.TDPot.of(r)))
            _save(store, path)
    return grid, truth, {r["key"]: dict(store[tag(r)], pot=S.potential_test(r)) for r in recs}


# ---- which data sets: the median one of 32 (shown) + 3 and 7 -------------------------------------------
def true_model_sigmas(seeds=(3, 7)):
    """[(seed, joint n-sigma of (rho_dm, h))] of the true model on every data set it was fitted on (the 30
    refits of 1c and step 1 of `seeds`), smallest first."""
    out = {int(r["seed"]): S.potential_test(r)["sigma"] for r in S.seed_fits(range(100, 130), tag=f"{PREFIX}_ref")}
    for s in seeds:
        res = _load(path_of(s))
        if "1b" in res:
            out[s] = S.potential_test(res["1b"])["sigma"]
    return sorted(out.items(), key=lambda kv: kv[1])


def plan_path():
    return f"results/{PREFIX}_plan.pkl"


def run_case(first=(3, 7), emd=False):
    """Static fits + step 1 on `first` (this also runs the 30 refits), the median data set of the 32 by the
    true model's joint n-sigma (the one the notebook shows; if it is in `first`, the next one in rank is the
    third data set), then every fit on it and on `first` (+ the EMD tests if `emd`).  The choice is saved in
    plan_path()."""
    t0 = time.time()
    for s in first:
        step1(prepare(s), path_of(s))
        print(f"{S.CASE}: seed {s} static fits + step 1 done [{(time.time() - t0) / 60:.0f} min]", flush=True)
    ranked = true_model_sigmas(first)
    i = (len(ranked) - 1) // 2
    show = ranked[i][0]
    third = show if show not in first else next(s for s, _ in ranked[i + 1:] if s not in first)
    plan = dict(show=show, rank=i + 1, n=len(ranked), seeds=(third,) + tuple(first), ranked=ranked)
    _save(plan, plan_path())
    print(f"{S.CASE}: median data set {show} (rank {i + 1} of {len(ranked)}, {ranked[i][1]:.2f} sigma); "
          f"data sets {plan['seeds']}", flush=True)
    for s in plan["seeds"]:
        run_seed(s, emd)
    print(f"{S.CASE}: CASE DONE [{(time.time() - t0) / 60:.0f} min]", flush=True)


if __name__ == "__main__":
    import sys
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if sys.argv[1:2] == ["case"]:                  # `case [emd]`: the EMD tests only if asked
        run_case(emd="emd" in sys.argv[2:])
    elif sys.argv[1:2] == ["nf_ladder"]:           # `nf_ladder`: on the plan's data sets
        nf_ladder(_load(plan_path())["seeds"])
        print(f"{S.CASE}: NF x NN ladder DONE", flush=True)
    else:
        for s in (sys.argv[1:] or ["3"]):
            run_seed(int(s))
