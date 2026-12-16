"""The valley test on the constant-density halo: which minimum of the free-Delta t likelihood do NEW stars prefer?

    SNN_CASE=<shifted|w10_20|iso> SNN_DM=const VAL_KEY=<true|NF8|NF16|NF32> [FDT_MIRROR=z] DIAG_SEEDS=<seed> \
        python -m experiments.valley_test run [full|smoke]                       (USER request 2026-12-16)

One job = one mock x one data set x one f0 model (FDT_MIRROR=z: the flow restricted to f0(z, w) = f0(-z, w)).

  1. scan    -ln L(Delta t) of a Gaussian f0 at each starting density of A0S (free_dt.dt_scan): its lowest teeth are
             the starts, "<key>@<Delta t>x<rho_dm / 0.01>".  One more start AT the truth (REF): the reference that
             shows whether the model has a minimum there and how deep; it is not a blind start.
  2. fits    experiments.free_dt_split from every start on the N fitted stars (outer Newton on (rho_dm, Delta t),
             inner f0 fit with basin hopping), each to its own minimum.
  3. new stars   at every minimum, and at the true (rho_dm, Delta t), the potential is held and the f0 parameters are
             refitted on NBIG stars the fit never saw (seed BIG_SEED): ln L - ln L(truth) per N stars.  The many-stars
             limit of each valley: the over-fit of N stars is gone, what is left is how well the MODEL can describe
             the data there.  The true valley must come out on top.

The pieces run as separate processes, VAL_PROCS at a time (default: the job's cores).  On a GPU they share the one
card: a single fit of 4000 stars keeps it idle most of the time (the 1600 leapfrog steps are bound by the Python
loop, not by the card).  Done pieces are skipped when the job is run again.

Output: results/VAL_<case>_s<seed>_<key>[_zm].json, one row per start; the fits themselves in
results/FDTC_<case>_N<N>_s<seed>_<label>[_zm]_split.{pt,json}; logs in results/valley_logs/.

    python -m experiments.valley_test time       unit costs on this device (DIAG_DEVICE), for the pilot
"""
import json
import os
import subprocess
import sys
import time

A0S = (0.6, 1.2)                                    # starting rho_dm / 0.01 of the blind starts
REF = (800.0, 1.0)                                  # the reference start: the true (Delta t, rho_dm / 0.01)
BIG_SEED = 2001                                     # the new stars
CONFIG = {"full": dict(N=4000, nbig=60000, teeth=3, wall=90, hops=12, a0s=A0S),
          "smoke": dict(N=1500, nbig=6000, teeth=1, wall=2, hops=2, a0s=A0S[:1])}
CASE, KEY = os.environ.get("SNN_CASE", ""), os.environ.get("VAL_KEY", "NF16")
ZM = "_zm" if os.environ.get("FDT_MIRROR") == "z" else ""


def _base(N, seed, label):
    return f"results/FDTC_{CASE}_N{N}_s{seed}_{label.replace('+', '_')}{ZM}"


def _dump(obj, path):
    tmp = f"{path}.{os.getpid()}.tmp"
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def _load(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


# ---- the pieces (each its own process: the heavy imports are inside) ---------------------------------------------
def scan(N, seed, n_teeth, out):
    from experiments import diag_common as DC
    from experiments import free_dt as FD, satellite_nn as S
    z, w, info = S.make_data(N, seed=seed)
    zt, wt = DC.tens(z, w)
    rec = dict(nll_truth=FD.truth_nll(zt, wt, info["S"]), teeth={})
    for A0 in A0S:
        sc = FD.dt_scan(zt, wt, A0, FD.START[1])
        rec["teeth"][str(A0)] = FD.teeth(FD.SCAN_T, sc, n_teeth)
        DC.log(f"N{N}|s{seed}: Delta t scan at rho_dm {S.RHO_DM * A0:.4f}: lowest teeth {rec['teeth'][str(A0)]} Myr")
    _dump(rec, out)


def big(label, at, N, seed, nbig, hops, out):
    """The f0 of fit `label` refitted on nbig new stars at a fixed potential: at = "fit" (its own minimum) | "truth"."""
    import numpy as np
    import torch
    from experiments import diag_common as DC
    from experiments import free_dt as FD, free_dt_split as SP, satellite_nn as S
    t0 = time.time()
    r = json.load(open(_base(N, seed, label) + "_split.json"))
    A, T = (r["A"], r["T"]) if at == "fit" else (S.A_TRUE, FD.T_TRUE)
    z, w, info = S.make_data(nbig, seed=BIG_SEED)
    zt, wt = DC.tens(z, w)
    Jt = FD.truth_nll(zt, wt, info["S"])
    m = FD.make(r["key"], None, info["S"])
    if SP.MIRROR:
        m.flow.mirror = True
    m.load_state_dict(torch.load(_base(N, seed, label) + "_split.pt"))
    DC.set_pot(m, A, r["h"])
    FD.set_T(m, T)
    zb, wb = DC.cloud_nograd(m, zt, wt)
    with torch.no_grad():
        J0 = float(DC.nll_cloud(m, zb, wb))
    won = 0
    if DC.f0_params(m):
        J = SP.inner_min(m, zb, wb)[0]
        J, won = SP.hop(m, zb, wb, hops, np.random.default_rng(seed), f"{label} {at}")
    else:
        J = J0
    rec = dict(label=label, at=at, A=A, T=T, as_fitted=(Jt - J0) * N / nbig, refit=(Jt - J) * N / nbig, hops_won=won,
               minutes=(time.time() - t0) / 60)
    DC.log(f"N{N}|s{seed} {label}{ZM} at {at}: rho_dm {S.RHO_DM * A:.5f} Delta t {T:.2f}; on {nbig} new stars, per {N}: "
           f"lnL - lnL_truth {rec['as_fitted']:+.2f} with the f0 as fitted, {rec['refit']:+.2f} refitted (hops won {won}) "
           f"[{rec['minutes']:.1f} min]")
    _dump(rec, out)


def unit_costs():
    """Seconds per call of the three things a job does, on this device (the pilot runs it on the CPU and on the GPU)."""
    import torch
    from experiments import diag_common as DC
    from experiments import free_dt as FD, free_dt_split as SP, satellite_nn as S

    def clock(f, n=3):
        f()
        DC.sync()
        t0 = time.time()
        for _ in range(n):
            f()
        DC.sync()
        return (time.time() - t0) / n
    for N in (4000, 60000):
        z, w, info = S.make_data(N, seed=7)
        zt, wt = DC.tens(z, w)
        for key in ("NF8", "NF32"):
            m = FD.make(key, None, info["S"])
            m.set_ref(zt, wt)
            O = SP.Outer(m, zt, wt)
            zb, wb = O.cloud(O.x())
            ps = DC.f0_params(m)
            grad = clock(lambda: S._flat_grad(m, zt, wt, O.pot)) if N <= 4000 else float("nan")     # the fits: N = 4000 only
            DC.log(f"UNIT {DC.DEVICE} {DC.THREADS} thread(s) N {N} {key}: back-integration {clock(lambda: O.cloud(O.x())):.3f} s, "
                   f"-lnL + potential gradient {grad:.3f} s, f0 -lnL + gradient on the cloud {clock(lambda: SP._inner_fg(m, zb, wb, ps), 10):.4f} s")


# ---- the job ------------------------------------------------------------------------------------------------------
def _pool(cmds, procs, threads):
    """Run [(name, argv, output file)] `procs` at a time; a piece whose output exists is skipped.  Returns the failures."""
    os.makedirs("results/valley_logs", exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    todo, run, bad = [c for c in cmds if not os.path.exists(c[2])], [], []
    while todo or run:
        while todo and len(run) < procs:
            name, argv, out = todo.pop(0)
            log = open(f"results/valley_logs/{CASE}_{name}.log", "a")
            run.append((name, subprocess.Popen([sys.executable, "-m", *argv], stdout=log, stderr=subprocess.STDOUT, env=env), time.time(), out))
            print(f"{time.strftime('%H:%M:%S')} started {name}", flush=True)
        time.sleep(2)
        for p in list(run):
            if p[1].poll() is not None:
                run.remove(p)
                ok = p[1].returncode == 0 and os.path.exists(p[3])
                bad += [] if ok else [p[0]]
                print(f"{time.strftime('%H:%M:%S')} {'done  ' if ok else 'FAILED'} {p[0]} [{(time.time() - p[2]) / 60:.1f} min]", flush=True)
    return bad


def run(mode="full"):
    import numpy as np
    cfg = CONFIG[mode]
    N, seed = cfg["N"], int(os.environ.get("DIAG_SEEDS", "7").split(",")[0])
    assert os.environ.get("SNN_DM") == "const" and CASE, "the valley test is defined for SNN_DM=const and an SNN_CASE"
    cores = int(os.environ.get("SLURM_CPUS_PER_TASK", 2))
    procs = int(os.environ.get("VAL_PROCS", cores))
    threads = max(1, cores // procs)
    me, name = "experiments.valley_test", f"N{N}_s{seed}_{KEY}{ZM}"
    f_scan = f"results/VAL_{CASE}_N{N}_s{seed}_scan.json"
    bad = _pool([(f"N{N}_s{seed}_scan", [me, "scan", str(N), str(seed), str(cfg["teeth"]), f_scan], f_scan)], 1, cores)
    if bad:
        sys.exit(f"FAILED: {bad}")
    sc = _load(f_scan)
    starts = [(T, A0) for A0 in cfg["a0s"] for T in sc["teeth"][str(A0)]] + [REF]
    labels = [f"{KEY}@{T:.0f}x{A0}" for T, A0 in starts]
    fit = lambda lab: _base(N, seed, lab) + "_split.json"                   # noqa: E731
    # a fit is complete when its record has the joint check (free_dt_split writes the record twice)
    for lab in labels:
        if os.path.exists(fit(lab)) and "joint" not in (_load(fit(lab)) or {}):
            os.remove(fit(lab))
    bad = _pool([(f"{name}_{lab}", ["experiments.free_dt_split", lab, str(N), str(seed), str(cfg["wall"])], fit(lab)) for lab in labels],
                procs, threads)
    recs = {lab: _load(fit(lab)) for lab in labels}
    bad += [f"{lab}: no joint check" for lab, r in recs.items() if r is not None and "joint" not in r]
    recs = {lab: r for lab, r in recs.items() if r is not None and "joint" in r}
    if not recs:
        sys.exit(f"FAILED: {bad}")
    # the new stars: every minimum, and the truth from the two best candidates for it (deepest fit, nearest fit)
    near = min(recs, key=lambda q: abs(np.log(recs[q]["T"] / REF[0])) + 0.1 * abs(np.log(recs[q]["A"] / REF[1])))
    deep = min(recs, key=lambda q: recs[q]["nll"])
    f_big = lambda lab, at: f"{_base(N, seed, lab)}_big_{at}.json"         # noqa: E731
    jobs = [(lab, "fit") for lab in recs] + [(lab, "truth") for lab in dict.fromkeys((near, deep))]
    bad += _pool([(f"{name}_{lab}_big_{at}", [me, "big", lab, at, str(N), str(seed), str(cfg["nbig"]), str(cfg["hops"]), f_big(lab, at)],
                   f_big(lab, at)) for lab, at in jobs], procs, threads)
    rows = []
    for (T0, A0), lab in zip(starts, labels):
        r, b = recs.get(lab), _load(f_big(lab, "fit")) or {}
        if r is None:
            continue
        c = np.asarray(r["cov"], float)
        sg = np.sqrt(np.where(np.diag(c) > 0, np.diag(c), np.nan))
        rows.append(dict(label=lab, start_T=T0, start_A=A0, reference=(T0, A0) == REF, A=r["A"], T=r["T"], sigma_A=r["A"] * sg[0],
                         sigma_T=r["T"] * sg[-1], converged=r["converged"], n_negative=r["joint"].get("n_negative"),
                         eig_min=r["joint"].get("eig_min"), fitted=r["nll_truth"] - r["nll"], new_as_fitted=b.get("as_fitted"),
                         new_refit=b.get("refit"), hops_won=b.get("hops_won")))
    tr = [b for b in (_load(f_big(lab, "truth")) for lab in dict.fromkeys((near, deep))) if b]
    out = dict(case=CASE, key=KEY, mirror=bool(ZM), N=N, seed=seed, nbig=cfg["nbig"], teeth=sc["teeth"], rows=rows,
               truth_refit=max((b["refit"] for b in tr), default=None), failed=bad)
    _dump(out, f"results/VAL_{CASE}_s{seed}_{KEY}{ZM}{'' if mode == 'full' else '_' + mode}.json")
    print(f"\n{CASE} set {seed} {KEY}{ZM}: lnL - lnL(truth) per {N} stars   (truth: Delta t 800, rho_dm 0.0100)")
    print(f"{'start':18s} {'Delta t':>16s} {'rho_dm':>18s}  {'fitted':>8s} {'new stars':>10s}  minimum")
    for q in rows:
        clean = q["converged"] and not q["n_negative"]
        print(f"{q['label'] + (' (ref)' if q['reference'] else ''):18s} {q['T']:8.2f} +- {q['sigma_T']:5.2f} {0.01 * q['A']:9.5f} +- {0.01 * q['sigma_A']:.5f}"
              f"  {q['fitted']:+8.2f} {q['new_refit'] if q['new_refit'] is not None else float('nan'):+10.2f}  {'clean' if clean else 'NOT clean'}")
    print(f"{'at the truth':18s} {800.0:8.2f}          {0.01:9.5f}             {'':8s} {out['truth_refit'] if tr else float('nan'):+10.2f}", flush=True)
    if bad:
        sys.exit(f"FAILED pieces (the job is not complete; run it again): {bad}")


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else "run"), sys.argv[2:]
    if cmd == "run":
        run(*a)
    elif cmd == "scan":
        scan(int(a[0]), int(a[1]), int(a[2]), a[3])
    elif cmd == "big":
        big(a[0], a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5]), a[6])
    elif cmd == "time":
        unit_costs()
    else:
        sys.exit(__doc__)
