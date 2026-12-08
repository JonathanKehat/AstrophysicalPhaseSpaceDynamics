"""Smoke test + runtime estimate for the error-diagnosis extension (2026-12-05), shifted-Gaussian case.

    SNN_ERRORS=1 SNN_CASE=shifted OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 nice /usr/bin/python3 -m experiments.diag_smoke

Reads the cached fits (results/SHNNE_cmp_s122.pkl, never written), times one NLL + gradient of each fit
configuration on the full data set, runs a few L-BFGS iterations on a small sample, and prints the estimated
runtime of every planned batch.  Everything goes to results/DIAG_smoke.json.
"""
import json
import math
import pickle
import time

import numpy as np
import torch

THREADS = 6
torch.set_num_threads(THREADS)

from experiments import satellite_nn as S          # noqa: E402

SEED, N_SMALL, OUT = 122, 2000, "results/DIAG_smoke.json"
# planned NLL + gradient evaluations per batch: (label, evaluations, stars, "static" | "nn", f0 key)
PLAN = (("Task 1 (c): truth DF at the true potential, 3 seeds", 3 * 60, 20000, "static", "1"),
        ("Task 1 (c): NF8 at the true potential, 3 seeds", 3 * 300, 20000, "static", "NF8"),
        ("Task 1 (d): truth DF + NN at the true potential, 2 starts x 3 seeds", 6 * 150, 20000, "nn", "1+NN"),
        ("Task 1 (d): NF8 + NN at the true potential, 2 starts x 3 seeds", 6 * 150, 20000, "nn", "NF8+NN"),
        ("Task 2: Hessian step check + multi-start, static truth DF", 50 + 5 * 60, 20000, "static", "1"),
        ("Task 2: 5x5 (rho, h) scan, DF profiled", 25 * 15, 20000, "static", "1"),
        ("Task 2: 5x5 (rho, h) scan, DF + NN profiled", 25 * 100, 20000, "nn", "1+NN"),
        ("Task 4: extreme TDP, 6 fits x 400 evaluations on 5000 stars", 6 * 400, 5000, "nn", "1+NN"),
        ("Task 5: N ladder (1250..20000) x 3 seeds, static truth DF", 3 * 60 * 38750 // 20000, 20000, "static", "1"),
        ("Task 5: error scale (0.5, 2, 4) x 3 seeds", 9 * 60, 20000, "static", "1"),
        ("Task 5: third axis, 4 values x 3 seeds", 12 * 60, 20000, "static", "1"))


def time_grad(m, zt, wt, n=3):
    """Seconds per NLL + backward (median of n) and the NLL."""
    ts = []
    for _ in range(n):
        t0 = time.time()
        for p in m.parameters():
            p.grad = None
        J = m.nll(zt, wt)
        J.backward()
        ts.append(time.time() - t0)
    return float(np.median(ts)), float(J.detach())


def main():
    out = dict(threads=THREADS, torch=torch.__version__, case=S.CASE, seed=SEED)
    t0 = time.time()
    z, w, info = S.make_data(20000, SEED)
    out["t_make_data"] = time.time() - t0
    zt, wt = torch.tensor(z), torch.tensor(w)
    Sg = info["S"]
    print(f"data: {len(z)} stars in {out['t_make_data']:.0f} s; |z| 1-99 %: "
          f"{np.percentile(np.abs(z), [50, 90, 99]).round(0)} pc (50 / 90 / 99 %)", flush=True)
    res = pickle.load(open(f"results/SHNNE_cmp_s{SEED}.pkl", "rb"))

    # 1. one NLL + gradient per fit configuration, full data set; the cached NLL must come back
    out["eval"] = {}
    for key in ("1", "NF8", "1+NN", "NF8+NN"):
        r = res[key]
        m = S.fit_of(r).set_errors(Sg)
        dt, J = time_grad(m, zt, wt)
        out["eval"][key] = dict(sec=dt, nll=J, nll_cached=r["nll"], n_eval_cached=r["info"].get("n_eval"),
                                wall_cached=r["info"].get("wall_fit"))
        print(f"  {key:8s} {dt:5.1f} s per NLL + grad;  NLL {J:.3f} (cached {r['nll']:.3f}, diff {J - r['nll']:+.1e});"
              f"  cached fit: {r['info'].get('n_eval')} evals, {r['info'].get('wall_fit', 0) / 60:.0f} min", flush=True)
    # scaling with the number of stars
    k = np.random.default_rng(0).choice(len(z), 5000, replace=False)
    m = S.fit_of(res["1+NN"]).set_errors(Sg[k])
    out["sec_5000_nn"] = time_grad(m, zt[k], wt[k])[0]
    print(f"  1+NN on 5000 stars: {out['sec_5000_nn']:.1f} s per NLL + grad", flush=True)

    # 2. a few iterations on a small sample, from an offset start (does the whole chain run?)
    k = np.random.default_rng(1).choice(len(z), N_SMALL, replace=False)
    out["small"] = {}
    for pot in ("static", "nn"):
        m = S.Fit("mix", pot, A=1.4, h=175.0, n_hidden=2).set_errors(Sg[k])
        nev, t1 = [0], time.time()
        with torch.no_grad():
            m.set_ref(zt[k], wt[k])
            J0 = float(m.nll(zt[k], wt[k]))
        J = S.lbfgs(m, zt[k], wt[k], max_iter=8, counter=nev, reset=False)
        out["small"][pot] = dict(nll0=J0, nll=J, A=m.A().item(), h=m.h().item(), n_eval=nev[0], sec=time.time() - t1)
        print(f"  small fit ({N_SMALL} stars, 8 iterations, mix + {pot}, start A 1.4 h 175): NLL {J0:.2f} -> {J:.2f}, "
              f"A {m.A().item():.3f}, h {m.h().item():.1f}  [{nev[0]} evals, {time.time() - t1:.0f} s]", flush=True)

    # 3. the estimate
    print("\nESTIMATED RUNTIME (shifted Gaussian only, one job at a time):")
    out["plan"], total = [], 0.0
    for label, n_eval, n_star, kind, key in PLAN:
        sec = out["eval"][key]["sec"] * n_star / 20000
        if n_star == 5000:
            sec = out["sec_5000_nn"]
        hrs = n_eval * sec / 3600
        total += hrs
        out["plan"].append(dict(batch=label, n_eval=n_eval, sec_per_eval=sec, hours=hrs))
        print(f"  {hrs:5.2f} h  {label}  ({n_eval} evals x {sec:.1f} s)")
    out["total_hours"] = total
    out["t_smoke"] = time.time() - t0
    print(f"  {total:5.2f} h  TOTAL   (smoke test itself: {out['t_smoke']:.0f} s)")
    json.dump(out, open(OUT, "w"), indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
