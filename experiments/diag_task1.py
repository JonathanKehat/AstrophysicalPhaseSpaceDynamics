"""Task 1 (+ Task 3) of the error-diagnosis extension: the likelihood of every cached fit against the truth.

    SNN_CASE=<shifted|w10_20|iso> nice /usr/bin/python3 -m experiments.diag_task1 [smoke|local|full|table]
    /usr/bin/python3 -m experiments.diag_task1 merge          (joins the per-case tables)

Per data set (122, 3, 7) and DF model ("1" = the true family, NF 8 / 16 / 32), four -ln L:
  (a) the cached fit WITH the time-dependent NN potential (TDP)              key "<DF>+NN" of <PREFIX>_cmp_s<seed>.pkl
  (b) the cached fit WITHOUT it                                              key "<DF>"
  (c) the TRUE (rho_dm, h), no TDP, the DF parameters re-optimised           (new; seconds: diag_common.profile_at)
      and `truth_exact`: the true DF itself at the true potential (cached: nll - nll_vs_truth)
  (d) the TRUE (rho_dm, h) held, the TDP and the DF re-optimised jointly     (new; a real fit: 7 s per evaluation)
      d0 = its start: the NN of fit (a) frozen, the DF re-optimised (seconds)
      mode "local": the true family only, from the NN of fit (a), at most D_CAP evaluations (flag d_converged);
      mode "full" (cluster): every DF, to convergence, and also from a bounded NN at zero ("dz").
If (c) < (b) or (d) < (a) the truth has the LOWER -ln L: the fit sits in a local minimum.
Results: results/DIAG_task1_<case>.json (resumable), the states of (d) in results/DIAG_task1_<case>_s<seed>_<DF>_d*.pt,
tables results/DIAG_task1_<case>.csv and (merge) results/DIAG_task1_table.csv.
"""
import math
import os
import sys
import time

from experiments import diag_common as DC          # first: threads

import numpy as np                                  # noqa: E402
import torch                                        # noqa: E402

from experiments import potential_metrics as PM    # noqa: E402
from experiments import satellite_nn as S           # noqa: E402

DFS = ("1", "NF8", "NF16", "NF32")
LOCAL_D = {"shifted": ("1",), "w10_20": ("1",), "iso": ()}     # which DFs get column (d) on the laptop
D_CAP = 70                                           # evaluations of a local (d) fit (~9 min)
FULL_CAP = 1500
CASES = ("shifted", "w10_20", "iso")   # merge(): whichever per-case tables exist


def store():
    return DC.Store(f"results/DIAG_task1_{S.CASE}.json")


def col_c(rec, zt, wt, Sg):
    m = S.fit_of(rec).set_errors(Sg)
    t0 = time.time()
    J, J_fixed = DC.profile_at(m, zt, wt, S.A_TRUE, S.H_TRUE)
    return dict(nll=J, nll_fit_f0=J_fixed, wall=time.time() - t0)


def col_d(rec_a, zt, wt, Sg, cap, path, prev=None, zero=False, static=None, save=None):
    """Column (d).  `zero`: instead of the NN of fit (a), a fresh BOUNDED NN at zero on the static record's DF."""
    if zero:
        m = S.warm(S.Fit(static["f0"], "nn", n_hidden=len(rec_a["state"]["nn.v"]),
                         n_mix=len(static["state"]["mix.ls"]) if "mix.ls" in static["state"] else None),
                   static["state"]).set_errors(Sg)
    else:
        m = S.fit_of(rec_a).set_errors(Sg)
    DC.set_pot(m, S.A_TRUE, S.H_TRUE)
    out = dict(prev or {})
    if prev and os.path.exists(path):                # continue an unfinished run
        m.load_state_dict(torch.load(path))
    else:
        out["d0"], _ = DC.profile_at(m, zt, wt)      # NN as it is, DF re-optimised
        out["n_eval"], out["wall"] = 0, 0.0
    n0, w0 = out["n_eval"], out["wall"]

    def ckpt(m_, nev, J, t0=time.time()):            # every 25 evaluations: a killed job resumes from here
        if save is not None and nev - ckpt.last >= 25:
            ckpt.last = nev
            DC.save_atomic(torch.save, DC.state_of(m_), path)
            save(dict(out, nll=J, n_eval=n0 + nev, converged=False, wall=w0 + time.time() - t0))
    ckpt.last = 0
    r = DC.lbfgs_capped(m, zt, wt, fix=("xA", "xh"), max_eval=cap - out["n_eval"], tag="(d)", on_iter=ckpt)
    DC.save_atomic(torch.save, DC.state_of(m), path)
    out.update(nll=r["nll"], n_eval=out["n_eval"] + r["n_eval"], converged=r["converged"], wall=out["wall"] + r["wall"])
    return out


def run(mode):
    st = store()
    full = mode == "full"
    cap = FULL_CAP if full else D_CAP
    dfs = [d for d in DFS if d in os.environ.get("DIAG_DFS", ",".join(DFS)).split(",")]   # DIAG_DFS=NF8: one DF per job
    for seed in DC.SEEDS:
        z, w, Sg, res = DC.load_set(seed)
        zt, wt = DC.tens(z, w)
        for df in dfs:
            if df not in res:
                continue
            k = f"{seed}|{df}|c"
            if k not in st:
                st.put(k, col_c(res[df], zt, wt, Sg))
                DC.log(f"s{seed} {df} (c): NLL {st[k]['nll']:.2f}  (b) {res[df]['nll']:.2f}  [{st[k]['wall']:.0f}s]")
        for df in (dfs if full else LOCAL_D[S.CASE]):
            if df + "+NN" not in res:
                continue
            for sfx in (("d", "dz") if full else ("d",)):
                k = f"{seed}|{df}|{sfx}"
                prev = st.get(k)
                if prev and (prev["converged"] or prev["n_eval"] >= cap):
                    continue
                path = f"results/DIAG_task1_{S.CASE}_s{seed}_{df}_{sfx}.pt"
                r = col_d(res[df + "+NN"], zt, wt, Sg, cap, path, prev, zero=sfx == "dz", static=res[df],
                          save=lambda v, k=k: st.put(k, v))
                st.put(k, r)
                DC.log(f"s{seed} {df} ({sfx}): d0 {r['d0']:.2f} -> {r['nll']:.2f}  (a) {res[df + '+NN']['nll']:.2f}  "
                       f"[{r['n_eval']} evals, converged {r['converged']}, {r['wall'] / 60:.0f} min]")
    if "DIAG_PART" not in os.environ:               # cluster jobs: the table is made at collection
        table()


def _ns(dnll):
    from experiments.hop_hdm import chi2_to_sigma
    return float(chi2_to_sigma(2.0 * dnll, 2)) if dnll is not None and math.isfinite(dnll) and dnll > 0 else 0.0 if dnll is not None and math.isfinite(dnll) else float("nan")


def table():
    """The per-case table (Tasks 1 and 3) from the caches and the store."""
    import pandas as pd
    st = store()
    rows = []
    for seed in (122, 3, 7):
        z, w, Sg, res = DC.load_set(seed)
        zmax = PM.z_range(z)
        yard = res["1"]
        for df in DFS:
            if df not in res:
                continue
            b, a = res[df], res.get(df + "+NN")
            c, d = st.get(f"{seed}|{df}|c"), st.get(f"{seed}|{df}|d")
            dz = st.get(f"{seed}|{df}|dz")
            row = dict(case=S.CASE, seed=seed, DF=df, n_stars=len(z), z_max_pc=round(zmax, 1),
                       nll_truth_exact=b["nll"] - b["nll_vs_truth"],
                       nll_a=a["nll"] if a else np.nan, rho0_a=a["A"] * S.RHO_DM if a else np.nan, h_a=a["h"] if a else np.nan,
                       nn_share_a=a.get("nn_share", np.nan) if a else np.nan,
                       nll_b=b["nll"], rho0_b=b["A"] * S.RHO_DM, h_b=b["h"],
                       nll_c=c["nll"] if c else np.nan,
                       nll_d0=d["d0"] if d else np.nan, nll_d=d["nll"] if d else np.nan,
                       d_n_eval=d["n_eval"] if d else np.nan, d_converged=d["converged"] if d else None,
                       nll_dz=dz["nll"] if dz else np.nan)
            row["a_minus_b"] = row["nll_a"] - row["nll_b"]
            row["c_minus_b"] = row["nll_c"] - row["nll_b"]
            row["d_minus_a"] = row["nll_d"] - row["nll_a"]
            row["d_minus_c"] = row["nll_d"] - row["nll_c"]
            row["truth_below_static_fit"] = bool(row["c_minus_b"] < -0.05) if c else None
            row["truth_below_tdp_fit"] = bool(row["d_minus_a"] < -0.05) if d else None
            # n-sigma of the truth: likelihood ratio (2 dof) and the Hessian numbers of the notebooks
            row["nsig_LR_static"] = _ns(row["c_minus_b"]) if c else np.nan
            row["nsig_LR_tdp"] = _ns(row["d_minus_a"]) if d else np.nan
            vb = DC.sigma_variants(b)[0]
            row.update(nsig_hess_b=vb["nsig_reported"], sig_rho0_b=vb["sigA_reported"] * S.RHO_DM, sig_h_b=vb["sigh_reported"])
            if a:
                va = DC.sigma_variants(a)[0]
                row.update(nsig_hess_a=va["nsig_reported"], sig_kind_a=va["reported_kind"],
                           sig_rho0_a=va["sigA_reported"] * S.RHO_DM, sig_h_a=va["sigh_reported"],
                           nsig_a_static_sigma=DC.nsigma(a, yard["cov"]))
            # Task 3
            mb = PM.metrics(b, zmax, cov_yard=yard["cov"], yard=(yard["A"], yard["h"]))
            row.update({f"b_{k}": v for k, v in mb.items() if k != "z_max"})
            if a:
                ma = PM.metrics(a, zmax, cov_yard=yard["cov"], yard=(yard["A"], yard["h"]))
                row.update({f"a_{k}": v for k, v in ma.items() if k != "z_max"})
            rows.append(row)
    df_ = pd.DataFrame(rows)
    df_.to_csv(f"results/DIAG_task1_{S.CASE}.csv", index=False)
    show = ["seed", "DF", "nll_a", "nll_b", "nll_c", "nll_d", "a_minus_b", "c_minus_b", "d_minus_a",
            "truth_below_static_fit", "truth_below_tdp_fit", "nsig_LR_static", "nsig_hess_b", "nsig_LR_tdp", "nsig_hess_a"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.2f}".format):
        print(df_[[c for c in show if c in df_]].to_string(index=False))
    return df_


def merge():
    import pandas as pd
    parts = [pd.read_csv(f"results/DIAG_task1_{c}.csv") for c in CASES if os.path.exists(f"results/DIAG_task1_{c}.csv")]
    df_ = pd.concat(parts, ignore_index=True)
    df_.to_csv("results/DIAG_task1_table.csv", index=False)
    with pd.option_context("display.width", 280, "display.max_columns", 60, "display.max_rows", 200,
                           "display.float_format", "{:.3g}".format):
        print(df_.to_string(index=False))


def smoke():
    """Small sample, few iterations: does every piece run, how long will the batch take?"""
    st = DC.Store("results/DIAG_smoke_task1.json")
    z, w, Sg, res = DC.load_set(122)
    zt, wt = DC.tens(z, w)
    t0 = time.time()
    c = col_c(res["1"], zt, wt, Sg)
    t_c1 = time.time() - t0
    t0 = time.time()
    c8 = col_c(res["NF8"], zt, wt, Sg)
    t_c8 = time.time() - t0
    k = np.random.default_rng(0).choice(len(z), 2000, replace=False)
    t0 = time.time()
    d = col_d(res["1+NN"], zt[k], wt[k], Sg[k], 4, "results/DIAG_smoke_task1_d.pt")
    t_small = (time.time() - t0)
    m = S.fit_of(res["1+NN"]).set_errors(Sg)
    t0 = time.time()
    J = m.nll(zt, wt); J.backward()
    t_ev = time.time() - t0
    n_rows = sum(len(LOCAL_D[S.CASE]) for _ in DC.SEEDS)
    est = dict(c_true_family_s=t_c1, c_nf8_s=t_c8, nll_c=c["nll"], nll_b=res["1"]["nll"], nll_c_nf8=c8["nll"],
               nll_b_nf8=res["NF8"]["nll"], small_d_s=t_small, small_d=d, eval_nn_full_s=t_ev,
               est_local_min=(3 * (t_c1 + 3 * t_c8) + n_rows * D_CAP * t_ev) / 60)
    st.put(S.CASE, est)
    DC.log(f"smoke: (c) true family {t_c1:.0f}s (NLL {c['nll']:.2f} vs fit {res['1']['nll']:.2f}), NF8 {t_c8:.0f}s "
           f"(NLL {c8['nll']:.2f} vs fit {res['NF8']['nll']:.2f}); one NN evaluation on all stars {t_ev:.1f}s")
    DC.log(f"ESTIMATE local batch of this case: {est['est_local_min']:.0f} min "
           f"((c) for 4 DFs x 3 data sets + (d) {n_rows} fits x <= {D_CAP} evaluations)")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "local"
    {"smoke": smoke, "table": table, "merge": merge}.get(mode, lambda: run(mode))()
