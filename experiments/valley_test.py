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

    python -m experiments.valley_test run_best   the blind fit at high statistics: (rho_dm, Delta t, f0) fitted together
                                                 on NBIG stars of data set <seed> from the best of many starts, the
                                                 deepest minimum is the answer (see run_best);
                                                 output results/VALBEST_<case>_s<seed>_<key>[_zm].json
    python -m experiments.valley_test time [N,..] [key,..]   unit costs on this device (DIAG_DEVICE), for the pilots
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
# the blind fit on nbig stars (run_best): starting densities (the true 1.0 is not one of them), teeth per density,
# basin hops of a start, full fits kept, their time limit [min] and basin hops (free_dt_split.HOPS)
BEST = {"full": dict(nbig=60000, a0s=tuple(round(0.55 + 0.1 * i, 2) for i in range(10)), teeth=5, screen_hops=3, keep=7, wall=240, hops="10,2"),
        "smoke": dict(nbig=6000, a0s=(0.75, 1.25), teeth=2, screen_hops=1, keep=2, wall=2, hops="2,1")}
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


def unit_costs(Ns=(4000, 60000), keys=("NF8", "NF32")):
    """Seconds per call of the pieces a fit is made of, on this device (the pilots run it on the CPU and on the GPU,
    alone and several processes at once on the one card).  With FDT_MIRROR=z: the z-mirror flows."""
    import numpy as np
    import torch
    from torch.nn.utils import parameters_to_vector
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
    for N in Ns:
        z, w, info = S.make_data(N, seed=7)
        zt, wt = DC.tens(z, w)
        for key in keys:
            m = FD.make(key, None, info["S"])
            m.set_ref(zt, wt)
            if SP.MIRROR:
                m.flow.mirror = True
            O = SP.Outer(m, zt, wt)
            zb, wb = O.cloud(O.x())
            ps = DC.f0_params(m)
            if DC.DEVICE != "cpu":
                torch.cuda.reset_peak_memory_stats()
            back, grad = clock(lambda: O.cloud(O.x())), clock(lambda: S._flat_grad(m, zt, wt, O.pot))
            gib = torch.cuda.max_memory_allocated() / 2 ** 30 if DC.DEVICE != "cpu" else float("nan")
            f0 = clock(lambda: SP._inner_fg(m, zb, wb, ps), 10)
            t0 = time.time()
            SP.inner_min(m, zb, wb)                  # the f0 fit from scratch: L-BFGS + Newton
            fit = time.time() - t0
            x = parameters_to_vector(ps).detach().numpy().copy()
            hess = clock(lambda: SP._inner_hess(m, zb, wb, ps, x), 1)
            t0 = time.time()
            SP.hop(m, zb, wb, 2, np.random.default_rng(7))
            DC.log(f"UNIT {DC.DEVICE} {DC.THREADS} thread(s) N {N} {key}{ZM}: back-integration {back:.3f} s, -lnL + potential gradient "
                   f"{grad:.3f} s (peak GPU memory {gib:.2f} GiB), f0 -lnL + gradient on the cloud {f0:.4f} s, f0 Hessian {hess:.2f} s, "
                   f"f0 fit from scratch {fit:.1f} s, one basin hop {(time.time() - t0) / 2:.1f} s")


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


def screen(A0, nbig, seed, n_teeth, hops, out):
    """The starts at one starting density: the teeth of the Delta t scan there, and at every tooth the f0 fitted on the
    nbig stars with the potential and Delta t HELD (seconds to minutes, against hours for a full fit).  The state of
    each is saved: the full fit of the tooth starts from it."""
    import numpy as np
    import torch
    from experiments import diag_common as DC
    from experiments import free_dt as FD, free_dt_split as SP, satellite_nn as S
    N = CONFIG["full"]["N"]
    z, w, info = S.make_data(nbig, seed=seed)
    zt, wt = DC.tens(z, w)
    Jt = FD.truth_nll(zt, wt, info["S"])
    Ts = FD.teeth(FD.SCAN_T, FD.dt_scan(zt[:N], wt[:N], A0, FD.START[1]), n_teeth)     # the teeth: N stars are enough
    rng, rows = np.random.default_rng(seed), []
    for T in Ts:
        t0, label = time.time(), f"{KEY}@{T:.0f}x{A0}"
        m = FD.make(KEY, None, info["S"])
        DC.set_pot(m, A0, FD.START[1])
        FD.set_T(m, T)
        m.set_ref(zt, wt)
        if SP.MIRROR:
            m.flow.mirror = True
        zb, wb = DC.cloud_nograd(m, zt, wt)
        J = SP.inner_min(m, zb, wb)[0]
        J, _ = SP.hop(m, zb, wb, hops, rng, label)
        DC.save_atomic(torch.save, DC.state_of(m), _base(nbig, seed, label) + "_screen.pt")
        _dump(dict(key=KEY, nll=J), _base(nbig, seed, label) + "_screen.json")
        rows.append(dict(label=label, T=T, A=A0, lnL=(Jt - J) * N / nbig))
        DC.log(f"N{nbig}|s{seed} {label}{ZM} start: f0 fitted at rho_dm {S.RHO_DM * A0:.4f}, Delta t {T:.0f}: "
               f"lnL - lnL_truth {rows[-1]['lnL']:+.2f} per {N} stars [{(time.time() - t0) / 60:.1f} min]")
    _dump(dict(A0=A0, rows=rows), out)


def check(labels, nbig, seed, out):
    """Every fit of `labels` as fitted, nothing refitted, on nbig stars no fit has seen (seed BIG_SEED)."""
    import torch
    from experiments import diag_common as DC
    from experiments import free_dt as FD, free_dt_split as SP, satellite_nn as S
    N = CONFIG["full"]["N"]
    z, w, info = S.make_data(nbig, seed=BIG_SEED)
    zt, wt = DC.tens(z, w)
    Jt, rec = FD.truth_nll(zt, wt, info["S"]), {}
    for label in labels:
        r = json.load(open(_base(nbig, seed, label) + "_split.json"))
        m = FD.make(r["key"], None, info["S"])
        if SP.MIRROR:
            m.flow.mirror = True
        m.load_state_dict(torch.load(_base(nbig, seed, label) + "_split.pt"))
        with torch.no_grad():
            rec[label] = (Jt - float(m.nll(zt, wt))) * N / nbig
        DC.log(f"N{nbig}|s{seed} {label}{ZM}: on {nbig} new stars, as fitted, lnL - lnL_truth {rec[label]:+.2f} per {N}")
    _dump(rec, out)


def run_best(mode="full"):
    """The blind fit at high statistics (USER 2026-12-17): many starts, every parameter fitted on the nbig stars, the
    DEEPEST minimum is the answer -- it must be the truth, within its errors.

      1. starts  the teeth of the Delta t scan at every starting density of a0s (none of them the true one); at each
                 the f0 alone is fitted on the nbig stars (`screen`)
      2. fits    experiments.free_dt_split on the nbig stars from the `keep` best starts, and from the truth (the
                 reference: it is not a candidate for the answer)
      3. answer  the deepest blind minimum; it and every other fit as fitted on nbig stars no fit has seen (`check`)
    """
    import numpy as np
    cfg = BEST[mode]
    N, nbig, seed = CONFIG["full"]["N"], cfg["nbig"], int(os.environ.get("DIAG_SEEDS", "7").split(",")[0])
    assert os.environ.get("SNN_DM") == "const" and CASE, "the valley test is defined for SNN_DM=const and an SNN_CASE"
    cores = int(os.environ.get("SLURM_CPUS_PER_TASK", 2))
    procs = int(os.environ.get("VAL_PROCS", cores))
    threads = max(1, cores // procs)
    me, name, sfx = "experiments.valley_test", f"N{nbig}_s{seed}_{KEY}{ZM}", "" if mode == "full" else "_" + mode
    f_scr = lambda A0: f"results/VALBEST_{CASE}_N{nbig}_s{seed}_{KEY}{ZM}_screen{A0}.json"    # noqa: E731
    bad = _pool([(f"{name}_screen{A0}", [me, "screen", str(A0), str(nbig), str(seed), str(cfg["teeth"]), str(cfg["screen_hops"]), f_scr(A0)],
                  f_scr(A0)) for A0 in cfg["a0s"]], procs, threads)
    starts = sorted((q for A0 in cfg["a0s"] for q in (_load(f_scr(A0)) or {}).get("rows", [])), key=lambda q: -q["lnL"])
    if not starts:
        sys.exit(f"FAILED: {bad}")
    ref = f"{KEY}@{REF[0]:.0f}x{REF[1]}"
    labels = [q["label"] for q in starts[:cfg["keep"]]] + [ref]
    os.environ.update(FDT_START=f"{ZM}_screen", FDT_HOPS=cfg["hops"])
    fit = lambda lab: _base(nbig, seed, lab) + "_split.json"                # noqa: E731
    for lab in labels:
        if os.path.exists(fit(lab)) and "joint" not in (_load(fit(lab)) or {}):
            os.remove(fit(lab))
    bad += _pool([(f"{name}_{lab}", ["experiments.free_dt_split", lab, str(nbig), str(seed), str(cfg["wall"])], fit(lab)) for lab in labels],
                 procs, threads)
    recs = {lab: r for lab, r in ((lab, _load(fit(lab))) for lab in labels) if r is not None and "joint" in r}
    bad += [f"{lab}: not complete" for lab in labels if lab not in recs]
    if not recs:
        sys.exit(f"FAILED: {bad}")
    f_chk = f"results/VALBEST_{CASE}_N{nbig}_s{seed}_{KEY}{ZM}_check.json"
    if not bad:                                     # the check is written once, for the complete set of fits
        bad += _pool([(f"{name}_check", [me, "check", ",".join(recs), str(nbig), str(seed), f_chk], f_chk)], 1, cores)
    new, scr, rows = _load(f_chk) or {}, {q["label"]: q for q in starts}, []
    for lab, r in recs.items():
        c = np.asarray(r["cov"], float)
        sg = np.sqrt(np.where(np.diag(c) > 0, np.diag(c), np.nan))
        q = scr.get(lab, dict(T=REF[0], A=REF[1], lnL=None))
        rows.append(dict(label=lab, reference=lab == ref, start_T=q["T"], start_A=q["A"], start_lnL=q["lnL"], A=r["A"], T=r["T"],
                         sigma_A=r["A"] * sg[0], sigma_T=r["T"] * sg[-1], converged=r["converged"], n_negative=r["joint"].get("n_negative"),
                         lnL=(r["nll_truth"] - r["nll"]) * N / nbig, new=new.get(lab)))
    blind = [q for q in rows if not q["reference"]]
    best = max(blind, key=lambda q: q["lnL"])["label"] if blind else None
    _dump(dict(case=CASE, key=KEY, mirror=bool(ZM), N=N, seed=seed, nbig=nbig, starts=starts, rows=rows, best=best, failed=bad),
          f"results/VALBEST_{CASE}_s{seed}_{KEY}{ZM}{sfx}.json")
    print(f"\n{CASE} set {seed} {KEY}{ZM}, every parameter fitted on {nbig} stars, the {len(blind)} best of {len(starts)} starts: "
          f"lnL - lnL(truth) per {N} stars   (truth: Delta t 800, rho_dm 0.0100)")
    print(f"{'start':>20s}   {'Delta t':>16s} {'rho_dm':>20s}  {'pulls':>11s}  {'fitted':>8s} {'new stars':>10s}  minimum")
    for q in sorted(rows, key=lambda q: -q["lnL"]):
        ok = q["converged"] and not q["n_negative"]
        tag = " <- the answer" if q["label"] == best else " (reference: started at the truth)" if q["reference"] else ""
        print(f"{q['start_T']:9.0f} Myr, {0.01 * q['start_A']:.4f}   {q['T']:8.2f} +- {q['sigma_T']:5.2f} {0.01 * q['A']:9.5f} +- {0.01 * q['sigma_A']:.5f}"
              f"  {(q['T'] - REF[0]) / q['sigma_T']:+5.1f} {(q['A'] - REF[1]) / q['sigma_A']:+5.1f}  {q['lnL']:+8.2f} "
              f"{q['new'] if q['new'] is not None else float('nan'):+10.2f}  {'clean' if ok else 'NOT clean'}{tag}", flush=True)
    if bad:
        sys.exit(f"FAILED pieces (the job is not complete; run it again): {bad}")


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else "run"), sys.argv[2:]
    if cmd == "run":
        run(*a)
    elif cmd == "run_best":
        run_best(*a)
    elif cmd == "screen":
        screen(float(a[0]), int(a[1]), int(a[2]), int(a[3]), int(a[4]), a[5])
    elif cmd == "check":
        check(a[0].split(","), int(a[1]), int(a[2]), a[3])
    elif cmd == "scan":
        scan(int(a[0]), int(a[1]), int(a[2]), a[3])
    elif cmd == "big":
        big(a[0], a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5]), a[6])
    elif cmd == "time":                              # time [N,N,...] [key,key,...]
        unit_costs(*([tuple(int(v) for v in a[0].split(","))] if a else []), *([tuple(a[1].split(","))] if len(a) > 1 else []))
    else:
        sys.exit(__doc__)
