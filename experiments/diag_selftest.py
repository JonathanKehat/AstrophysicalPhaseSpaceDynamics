"""A small end-to-end test of every kind of job of the error-diagnosis runs, on the device DIAG_DEVICE (cpu | cuda):

    DIAG_DEVICE=cuda python -m experiments.diag_selftest          writes results/DIAG_selftest_<case>_<device>.json
    python -m experiments.diag_selftest compare                   CPU against GPU, from the two files

Each step is one production code path on a small sample (N_SMALL stars, a few optimiser steps): Task 1 columns (c)
and (d), a Task 2 grid node with the NN re-optimised, a static fit with its Hessian errors, the Task 4 cases, the
Task 5 fits with and without the |z| cut, the potential metrics.  A step that fails is reported with its error and
the test goes on, so one run shows every problem.  On the GPU it also times one likelihood + gradient on all 20000
stars.  "first" numbers (before any optimiser step) must agree between devices to rounding; numbers after a few
L-BFGS steps may differ slightly (the line searches amplify rounding).
"""
import json
import os
import sys
import time
import traceback

N_SMALL = int(os.environ.get("DIAG_SELFTEST_N", 1200))


def run():
    from experiments import diag_common as DC
    import numpy as np
    import torch
    from experiments import diag_task1 as T1, diag_task2 as T2, diag_task5 as T5, extreme_tdp as X
    from experiments import f0_compare as F, potential_metrics as PM, satellite_nn as S
    out = dict(device=DC.DEVICE, case=S.CASE, n_small=N_SMALL, torch=torch.__version__, steps={},
               gpu=torch.cuda.get_device_name(0) if DC.DEVICE != "cpu" else None)
    tmp = f"results/DIAG_selftest_tmp_{S.CASE}_{DC.DEVICE}"
    z, w, Sg, res = DC.load_set(7)
    k = np.random.default_rng(0).choice(len(z), N_SMALL, replace=False)
    zs, ws, Ss = z[k], w[k], Sg[k]
    zt, wt = DC.tens(zs, ws)

    def step(name, fn):
        t0 = time.time()
        try:
            val = fn()
            DC.sync()
            out["steps"][name] = dict(ok=True, seconds=time.time() - t0, **val)
            print(f"  ok   {name:28s} {time.time() - t0:6.1f} s  " + "  ".join(f"{a}={b:.6g}" for a, b in val.items()), flush=True)
        except Exception as e:                       # noqa: BLE001
            out["steps"][name] = dict(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc())
            print(f"  FAIL {name:28s} {type(e).__name__}: {str(e)[:200]}", flush=True)
            traceback.print_exc()

    for df in T1.DFS:
        step(f"task1 (c) {df}", lambda: dict(first=T1.col_c(res[df], zt, wt, Ss)["nll"]))
    def d(df, zero):
        p = f"{tmp}_{df}_{zero}.pt"
        r = T1.col_d(res[df + "+NN"], zt, wt, Ss, 8, p, None, zero=zero, static=res[df])
        r2 = T1.col_d(res[df + "+NN"], zt, wt, Ss, 12, p, r, zero=zero, static=res[df])      # resume from the file
        os.remove(p)
        return dict(first=r["d0"], after=r2["nll"], n_eval=r2["n_eval"])
    step("task1 (d) true DF", lambda: d("1", False))
    step("task1 (dz) NF8", lambda: d("NF8", True))
    step("task1 (d) NF32", lambda: d("NF32", False))
    def g():
        p = f"{tmp}_grid.npz"
        G = T2.grid(res["1+NN"], zt, wt, Ss, p, T2.NNP_A[:2], T2.NNP_H[:1], nn_refit=True, cap=4)
        os.remove(p)
        return dict(after=float(G[0, 0]), after2=float(G[1, 0]))
    step("task2 grid, NN re-optimised", g)
    step("task2 node, NN frozen", lambda: dict(first=DC.profile_at(S.fit_of(res["1+NN"]).set_errors(Ss), zt, wt, 1.1, 230.0, starts=("warm",))[0]))
    n5 = min(500, N_SMALL)
    def ms():
        r = S.fit_model(zs[:n5], ws[:n5], res["1"]["f0"], "static", F.state_at(res["1"]["state"], 0.8, 300.0), reset=True, tag="selftest", S=Ss[:n5])
        return dict(after=r["nll"], A=r["A"], h=r["h"], sig_lnA=float(np.sqrt(r["cov"][0, 0])), n_eval=r["info"]["n_eval"])
    step("static fit + Hessian errors", ms)
    st = DC.Store(f"{tmp}_store.json")
    z4, w4, info = S.make_data(n5, seed=7)
    def t4(case, H, cap):
        r = X.one(case, H, z4, w4, info["S"], cap, f"t|{case}|H{H}", st, st.get("t|S|H0"))
        if case != "S":
            r = X.one(case, H, z4, w4, info["S"], cap + 4, f"t|{case}|H{H}", st, st.get("t|S|H0"))  # resume
        return dict(first=r["nll_init"], after=r["nll"], rel_rms=r["fit_obs"]["rel_rms"], n_eval=r["n_eval"])
    step("task4 static yardstick", lambda: t4("S", 0, 0))
    step("task4 case A, 24 units", lambda: t4("A", 24, 6))
    step("task4 case B, 2 units", lambda: t4("B", 2, 6))
    def t5(zmax):
        zz, ww, SS = T5.make(3 * n5 if zmax else n5, 7)
        keep = np.where(np.abs(zz) < (zmax or 1e9))[0][:n5]
        r = T5.fit(zz[keep], ww[keep], SS[keep], zmax)
        return dict(after=r["nll"], A=r["A"], h=r["h"], sig_A=r["sig_A"], kz_rms=r["ref"]["kz_rms"], n_eval=r["n_eval"])
    step("task5 fit", lambda: t5(None))
    step("task5 fit, |z| < 450 pc", lambda: t5(450.0))
    def pm():
        m = PM.metrics(res["1+NN"], PM.z_range(z), cov_yard=res["1"]["cov"], yard=(res["1"]["A"], res["1"]["h"]))
        return dict(rel_rms_total=m["rel_rms_total"], kz_rms_total=m["kz_rms_total"], chi2_yard=m["chi2_yard_total"])
    step("task3 metrics, NN potential", pm)
    if DC.DEVICE != "cpu" or os.environ.get("DIAG_SELFTEST_FULL"):
        Zt, Wt = DC.tens(z, w)
        for key in ("1", "1+NN", "NF32+NN"):
            def tm():
                m = S.fit_of(res[key]).set_errors(Sg)
                best = 1e9
                for _ in range(3):
                    for p in m.parameters():
                        p.grad = None
                    DC.sync(); t0 = time.time()
                    J = m.nll(Zt, Wt); J.backward()
                    DC.sync(); best = min(best, time.time() - t0)
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if DC.DEVICE != "cpu" else 0.0
                return dict(first=float(J.detach()), sec_per_eval=best, gpu_mem_GiB=mem)
            step(f"20000 stars, {key}", tm)
    for f in os.listdir("results"):
        if f.startswith(os.path.basename(tmp)) or (f.startswith(f"DIAG_task4_{S.CASE}_t_") ):
            os.remove(os.path.join("results", f))
    n_bad = sum(not s["ok"] for s in out["steps"].values())
    json.dump(DC._py(out), open(f"results/DIAG_selftest_{S.CASE}_{DC.DEVICE}.json", "w"), indent=1)
    print(f"SELFTEST {S.CASE} on {DC.DEVICE}: {len(out['steps']) - n_bad} of {len(out['steps'])} steps ok", flush=True)


def compare():
    worst_first, bad = 0.0, 0
    for case in ("shifted", "w10_20"):
        try:
            a, b = (json.load(open(f"results/DIAG_selftest_{case}_{d}.json")) for d in ("cpu", "cuda"))
        except OSError:
            continue
        print(f"--- {case}: CPU against {b['gpu']}   ({a['n_small']} stars)")
        print(f"{'step':30s} {'CPU s':>7s} {'GPU s':>7s}   first: GPU - CPU    after a few steps: GPU - CPU")
        for name, sb in b["steps"].items():
            sa = a["steps"].get(name)
            if not sb["ok"] or (sa is not None and not sa["ok"]):
                bad += 1
                print(f"{name:30s} FAILED on {'GPU' if not sb['ok'] else 'CPU'}: {(sb if not sb['ok'] else sa)['error'][:150]}")
                continue
            if sa is None:
                print(f"{name:30s} {'':>7s} {sb['seconds']:7.1f}   {sb.get('sec_per_eval', float('nan')):.2f} s per likelihood + gradient, "
                      f"{sb.get('gpu_mem_GiB', 0):.1f} GiB")
                continue
            df = sb["first"] - sa["first"] if "first" in sb else None
            da = sb["after"] - sa["after"] if "after" in sb else None
            if df is not None:
                worst_first = max(worst_first, abs(df))
            print(f"{name:30s} {sa['seconds']:7.1f} {sb['seconds']:7.1f}   " + (f"{df:+.2e}" if df is not None else " " * 9)
                  + "             " + (f"{da:+.2e}" if da is not None else ""))
    ok = bad == 0 and worst_first < 1e-5
    print(f"GPU SELFTEST {'PASSED' if ok else 'NOT PASSED'}: {bad} failed step(s), largest |GPU - CPU| before optimisation {worst_first:.1e} nats")


if __name__ == "__main__":
    compare() if sys.argv[1:] == ["compare"] else run()
