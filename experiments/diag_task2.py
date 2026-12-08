"""Task 2 of the error-diagnosis extension: how the errors of (rho_dm, h) are estimated, and why they come out small.

    SNN_CASE=<shifted|w10_20|iso> [DIAG_SEEDS=7] python -m experiments.diag_task2 [smoke|sigmas|closure|local|full]

  sigmas  (no likelihood evaluation) every Hessian-based error of every cached fit (diag_common.sigma_variants) ->
          results/DIAG_task2_sigmas_<case>.csv; the coverage of the static true family from the 13-data-set closure
          caches (results/<PREFIX>_closure_s*.pkl, where they exist) -> results/DIAG_task2_<case>.json["coverage"].
  local   on data set GRID_SEED (the median of 122 / 3 / 7 by fitted rho_dm), true DF family:
          * the 2-D surface -ln L(rho_dm, h), the DF re-optimised at every node, (i) static model and (ii) with the
            NN of the "+NN" fit FROZEN (3 s per node)                     -> results/DIAG_task2_<case>_s<seed>_grid_<mode>.npz
          * 1-D cuts through each fit's minimum along rho_dm and along h: everything else fixed ("fixed") and the DF
            re-optimised ("prof")                                          -> ..._cuts_<mode>.npz
          * multi-start: the static true-family fit from MS_STARTS (30 - 45 % off the truth)   -> json["multistart"]
  full    also the 2-D surface with the NN RE-OPTIMISED at every node (a capped fit per node).
  closure the 13-data-set coverage test of the static true family (for the mock that has none: 10 + 20).
"""
import glob
import math
import os
import sys
import time

from experiments import diag_common as DC          # first: threads

import numpy as np                                  # noqa: E402
import torch                                        # noqa: E402

from experiments import satellite_nn as S           # noqa: E402

GRID_SEEDS = DC.SEEDS if "DIAG_SEEDS" in os.environ else (7,)     # default: the median data set by fitted rho_dm
GRID_A = np.round(np.arange(0.70, 1.501, 0.05), 3)
GRID_H = np.arange(170.0, 340.1, 10.0)
CUT = np.linspace(-0.30, 0.30, 31)                  # ln steps of the 1-D cuts
MS_STARTS = ((0.60, 340.0), (1.45, 175.0))
NNP_A, NNP_H = np.round(np.arange(0.80, 1.401, 0.10), 3), np.arange(190.0, 310.1, 20.0)   # "full": NN re-optimised
NNP_CAP = 150
CLOSURE_SEEDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 122)


def store():
    return DC.Store(f"results/DIAG_task2_{S.CASE}.json")


# ---- the Hessian-based errors of every cached fit, and the coverage of the closure test -------------------
def sigmas():
    import pandas as pd
    rows = []
    for seed in DC.SEEDS:
        _, _, _, res = DC.load_set(seed)
        yard = res["1"]
        for key, r in res.items():
            if not (isinstance(r, dict) and "A" in r) or "@" in key:
                continue
            v, _ = DC.sigma_variants(r)
            sy = DC._sig(yard["cov"], yard)
            rows.append(dict(case=S.CASE, seed=seed, fit=key, rho0=r["A"] * S.RHO_DM, h=r["h"],
                             d_rho_in_static_sigma=(r["A"] - yard["A"]) / sy[0], d_h_in_static_sigma=(r["h"] - yard["h"]) / sy[1],
                             nsig_with_static_sigma=DC.nsigma(r, yard["cov"]), nn_share=r.get("nn_share"),
                             **{k: (x * S.RHO_DM if k.startswith("sigA") else x) for k, x in v.items()}))
    df = pd.DataFrame(rows).rename(columns=lambda c: c.replace("sigA_", "sig_rho0_"))
    df.to_csv(f"results/DIAG_task2_sigmas_{S.CASE}.csv", index=False)
    cols = ["seed", "fit", "rho0", "h", "reported_kind", "sig_rho0_cond_all", "sig_rho0_nn_fixed", "sig_rho0_full",
            "sigh_cond_all", "sigh_nn_fixed", "sigh_full", "nsig_cond_all", "nsig_nn_fixed", "nsig_full",
            "nsig_with_static_sigma", "n_negative"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3g}".format):
        print(df[cols].to_string(index=False))
    # coverage: scatter of the best fits over independent data sets against the mean reported sigma
    files = sorted(glob.glob(f"results/{DC.PREFIX}_closure_s*.pkl"))
    if files:
        recs = [DC.ST._load(p)["conv"] for p in files]
        A, h = np.array([r["A"] for r in recs]), np.array([r["h"] for r in recs])
        sg = np.array([DC._sig(r["cov"], r)[:2] for r in recs])
        cov = dict(n_sets=len(recs), mean_A=A.mean(), mean_h=h.mean(), scatter_A=A.std(ddof=1), scatter_h=h.std(ddof=1),
                   mean_sigma_A=sg[:, 0].mean(), mean_sigma_h=sg[:, 1].mean(),
                   rms_pull_A=float(np.sqrt(np.mean(((A - S.A_TRUE) / sg[:, 0]) ** 2))),
                   rms_pull_h=float(np.sqrt(np.mean(((h - S.H_TRUE) / sg[:, 1]) ** 2))),
                   nsig=[DC.nsigma(r, r["cov"]) for r in recs])
        store().put("coverage", cov)
        DC.log(f"coverage ({len(recs)} data sets, static true family): scatter of rho/0.01 {cov['scatter_A']:.4f} vs mean "
               f"sigma {cov['mean_sigma_A']:.4f}; h {cov['scatter_h']:.1f} vs {cov['mean_sigma_h']:.1f} pc; rms pulls "
               f"{cov['rms_pull_A']:.2f} / {cov['rms_pull_h']:.2f}")
    return df


# ---- the likelihood surface ----------------------------------------------------------------------------------
def _model(rec, Sg):
    return S.fit_of(rec).set_errors(Sg)


def grid(rec, zt, wt, Sg, path, As=GRID_A, hs=GRID_H, nn_refit=False, cap=NNP_CAP):
    """-ln L on the (A, h) grid, the DF re-optimised at every node; an NN is FROZEN at the record's, or with
    `nn_refit` re-optimised jointly with the DF from the record's NN (a capped fit per node).  Resumable (saved
    after every row)."""
    G = np.load(path)["nll"] if os.path.exists(path) else np.full((len(As), len(hs)), np.nan)
    if G.shape != (len(As), len(hs)):
        G = np.full((len(As), len(hs)), np.nan)
    t0 = time.time()
    for i, A in enumerate(As):
        if np.all(np.isfinite(G[i])):
            continue
        for j, h in enumerate(hs):
            m = _model(rec, Sg)
            J, _ = DC.profile_at(m, zt, wt, float(A), float(h), starts=("warm",))
            if not math.isfinite(J):
                J, _ = DC.profile_at(_model(rec, Sg), zt, wt, float(A), float(h), starts=("reset",))
            if nn_refit:
                J = DC.lbfgs_capped(m, zt, wt, fix=("xA", "xh"), max_eval=cap, log_every=0)["nll"]
            G[i, j] = J
        np.savez(path, As=As, hs=hs, nll=G, A_fit=rec["A"], h_fit=rec["h"], nll_fit=rec["nll"])
        DC.log(f"  grid row {i + 1}/{len(As)} of {os.path.basename(path)} [{(time.time() - t0) / 60:.1f} min]")
    return G


def cuts(rec, zt, wt, Sg, path):
    """1-D cuts through the record's minimum along ln A and along ln h: "fixed" = every other parameter held (the
    plain 1-D Delta(-ln L) scan), "prof" = the DF re-optimised (an NN stays frozen)."""
    if os.path.exists(path):
        return
    out = dict(t=CUT, A_fit=rec["A"], h_fit=rec["h"], nll_fit=rec["nll"])
    for name in ("A", "h"):
        fx, pr = [], []
        for t in CUT:
            A = rec["A"] * math.exp(t) if name == "A" else rec["A"]
            h = rec["h"] * math.exp(t) if name == "h" else rec["h"]
            J, Jf = DC.profile_at(_model(rec, Sg), zt, wt, A, h, starts=("warm",))
            fx.append(Jf); pr.append(J)
        out[f"{name}_fixed"], out[f"{name}_prof"] = np.array(fx), np.array(pr)
    np.savez(path, **out)


def multistart(res, z, w, Sg, st, seed):
    from experiments import f0_compare as F
    done = st.get(f"multistart_s{seed}", {})
    for A0, h0 in MS_STARTS:
        k = f"{A0}|{h0}"
        if k in done:
            continue
        r = S.fit_model(z, w, res["1"]["f0"], "static", F.state_at(res["1"]["state"], A0, h0), reset=True,
                        tag=f"multistart from ({A0}, {h0})", S=Sg)
        sA, sh, _ = DC._sig(r["cov"], r)
        done[k] = dict(A=r["A"], h=r["h"], nll=r["nll"], sig_A=sA, sig_h=sh, n_eval=r["info"]["n_eval"],
                       wall=r["info"]["wall_fit"] + r["info"]["wall_hess"])
        st.put(f"multistart_s{seed}", done)
    st.put(f"multistart_ref_s{seed}", dict(A=res["1"]["A"], h=res["1"]["h"], nll=res["1"]["nll"], seed=seed))


def closure(seeds=CLOSURE_SEEDS):
    """(cluster) The static true family fitted from the truth on independent data sets, as the existing closure
    caches of the shifted and isothermal cases -> results/DIAG_closure_<case>.json."""
    from experiments import f0_compare as F
    st = DC.Store(f"results/DIAG_closure_{S.CASE}.json")
    for seed in seeds:
        if str(seed) in st:
            continue
        z, w, info = S.make_data(20000, seed=seed)
        f0 = S.TRUE_F0
        r = S.fit_model(z, w, f0, "static", F.state_at(S.Fit(f0, "static").state_dict(), S.A_TRUE, S.H_TRUE),
                        reset=True, tag=f"closure s{seed}", S=info)
        sA, sh, co = DC._sig(r["cov"], r)
        st.put(str(seed), dict(A=r["A"], h=r["h"], nll=r["nll"], sig_A=sA, sig_h=sh, corr=co, nsig=DC.nsigma(r, r["cov"]),
                               nll_vs_truth=r["nll"] - S.nll_of(S.TRUTH_REC, z, w, info)))


def run(mode):
    if "DIAG_PART" not in os.environ:               # one job per data set: the tables are made at collection
        sigmas()
    st = store()
    for seed in GRID_SEEDS:
        z, w, Sg, res = DC.load_set(seed)
        zt, wt = DC.tens(z, w)
        base = f"results/DIAG_task2_{S.CASE}_s{seed}"
        for name, key in (("static", "1"), ("nnfrozen", "1+NN")):
            cuts(res[key], zt, wt, Sg, f"{base}_cuts_{name}.npz")
            DC.log(f"s{seed} cuts {name} done")
            grid(res[key], zt, wt, Sg, f"{base}_grid_{name}.npz")
        multistart(res, z, w, Sg, st, seed)
        if mode == "full":
            grid(res["1+NN"], zt, wt, Sg, f"{base}_grid_nnprofiled.npz", NNP_A, NNP_H, nn_refit=True)


def smoke():
    z, w, Sg, res = DC.load_set(GRID_SEEDS[0])
    zt, wt = DC.tens(z, w)
    t0 = time.time()
    for key in ("1", "1+NN"):
        J, Jf = DC.profile_at(_model(res[key], Sg), zt, wt, res[key]["A"] * 1.05, res[key]["h"], starts=("warm",))
        DC.log(f"smoke {key}: at 1.05 A_fit NLL - fit = {J - res[key]['nll']:+.2f} (DF re-optimised), {Jf - res[key]['nll']:+.2f} (fixed)")
    t_node = (time.time() - t0) / 2
    k = np.random.default_rng(0).choice(len(z), 1500, replace=False)
    t0 = time.time()
    grid(res["1+NN"], zt[k], wt[k], Sg[k], "results/DIAG_smoke_task2_nnp.npz", NNP_A[:1], NNP_H[:1], nn_refit=True, cap=3)
    os.remove("results/DIAG_smoke_task2_nnp.npz")
    n_nodes = 2 * (GRID_A.size * GRID_H.size + 2 * CUT.size)
    est = n_nodes * t_node / 60 + len(MS_STARTS) * 7
    DC.Store("results/DIAG_smoke_task2.json").put(S.CASE, dict(sec_per_node=t_node, n_nodes=n_nodes, est_local_min=est))
    DC.log(f"ESTIMATE local batch of this case: {est:.0f} min ({n_nodes} nodes x {t_node:.1f} s + {len(MS_STARTS)} fits x ~7 min); "
           f"NN-re-optimised grid (cluster): {NNP_A.size * NNP_H.size} fits x <= {NNP_CAP} evaluations x 7 s = "
           f"<= {NNP_A.size * NNP_H.size * NNP_CAP * 7 / 3600:.0f} h")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "local"
    {"smoke": smoke, "sigmas": sigmas, "closure": closure}.get(mode, lambda: run(mode))()
