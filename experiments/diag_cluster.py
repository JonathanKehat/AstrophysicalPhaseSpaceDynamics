"""The cluster front end of the error-diagnosis extension: one deterministic index per job.

    python -m experiments.diag_cluster list                 the grid: index, name, what it runs
    python -m experiments.diag_cluster todo [prefix]        the indices without a completion marker (for submit.sh);
                                                            with a prefix: only the jobs whose name starts with it
    python -m experiments.diag_cluster status               done / not done per index
    python -m experiments.diag_cluster run --index 7        one job (on an allocated node)
    python -m experiments.diag_cluster pilot                environment check + the timing test (~2 min, on a node)

Run from the OUTPUT directory (its results/ holds the cached fits the jobs read and receives results/DIAG_*).
A job is complete only when results/DIAG_done/<index>_<name>.json exists; it is written (atomically) after the
job's function has returned, with the configuration, the git commit, the node and the elapsed time.  A job
killed by the time limit leaves no marker and continues from its saved state when the index is run again.
`list`, `todo` and `status` import nothing heavy (safe on a login node).
"""
import json
import os
import sys
import time

SEEDS = (122, 3, 7)
DONE_DIR = os.path.join("results", "DIAG_done")


CASES = ("shifted", "w10_20")          # the two mocks of the request (the isothermal one is not in the grid)
DFS = ("1", "NF8", "NF16", "NF32")


def grid():
    """[(name, case, module, function, argument, extra environment)] -- the order is the index; never reorder
    once jobs have run.  One job = one mock x one data set x one DF model (Task 1) or one case (Task 4)."""
    g = []
    for c in CASES:
        for s in SEEDS:
            g += [(f"task1_{c}_s{s}_{d}", c, "diag_task1", "run", "full",
                   dict(DIAG_SEEDS=str(s), DIAG_DFS=d, DIAG_PART=f"s{s}-{d}")) for d in DFS]
    for c in CASES:
        g += [(f"task2_{c}_s{s}", c, "diag_task2", "run", "full", dict(DIAG_SEEDS=str(s), DIAG_PART=f"s{s}")) for s in SEEDS]
    g.append(("task2_closure_w10_20", "w10_20", "diag_task2", "closure", None, {}))
    for c in CASES:
        for s in SEEDS:
            g += [(f"task4_{c}_s{s}_{k}", c, "extreme_tdp", "run", "full",
                   dict(DIAG_SEEDS=str(s), DIAG_T4_CASES=k, DIAG_PART=f"s{s}-{k}")) for k in ("A", "B")]
    g += [(f"task5_{c}", c, "diag_task5", "run", "local", {}) for c in CASES]
    # 2026-12-10: the free network potential from a harmonic start (experiments.free_nn_potential), smallest first
    for H in (8, 24, 38, 250):
        for c in CASES:
            g += [(f"free_{c}_s{s}_w{4 * H}", c, "free_nn_potential", "run", "full",
                   dict(DIAG_SEEDS=str(s), DIAG_FREE_H=str(H), DIAG_PART=f"s{s}-H{H}")) for s in SEEDS]
    # 2026-12-12: the static potential with a free Delta t (experiments.free_dt): the six fits of one mock and data set
    for c in ("shifted", "w10_20", "iso"):
        g += [(f"freedt_{c}_s{s}", c, "free_dt", "run", "full", dict(DIAG_SEEDS=str(s), DIAG_PART=f"s{s}")) for s in SEEDS]
    # 2026-12-16: the valley test on the constant-density halo (experiments.valley_test): one mock x data set x f0 model,
    # the true family and NF 8 / 16 / 32, the flows free and z-mirror symmetric
    for c in ("shifted", "w10_20", "iso"):
        for s in SEEDS:
            g += [(f"valley_{c}_s{s}_{k}{'_zm' if zm else ''}", c, "valley_test", "run", "full",
                   dict(SNN_DM="const", VAL_KEY=k, DIAG_SEEDS=str(s), **({"FDT_MIRROR": "z"} if zm else {})))
                  for k, zm in (("true", 0), ("NF8", 0), ("NF16", 0), ("NF32", 0), ("NF8", 1), ("NF16", 1), ("NF32", 1))]
    # 2026-12-17: the blind fit at high statistics, every parameter fitted on 60 000 stars from the best of many starts
    # (experiments.valley_test.run_best); the true family and the z-mirror flows, the cheapest model first
    for k, zm in (("true", 0), ("NF16", 1), ("NF32", 1)):
        for c in ("shifted", "w10_20", "iso"):
            g += [(f"valleybest_{c}_s{s}_{k}{'_zm' if zm else ''}", c, "valley_test", "run_best", "full",
                   dict(SNN_DM="const", VAL_KEY=k, DIAG_SEEDS=str(s), **({"FDT_MIRROR": "z"} if zm else {}))) for s in SEEDS]
    return g


def marker(i):
    return os.path.join(DONE_DIR, f"{i:02d}_{grid()[i][0]}.json")


def is_done(i):
    try:
        return json.load(open(marker(i))).get("complete") is True
    except (OSError, ValueError):
        return False


def _meta():
    import platform
    import numpy
    import torch
    m = dict(host=platform.node(), python=platform.python_version(), torch=torch.__version__, numpy=numpy.__version__,
             threads=torch.get_num_threads(), device=os.environ.get("DIAG_DEVICE", "cpu"),
             gpu=torch.cuda.get_device_name(0) if os.environ.get("DIAG_DEVICE", "cpu") != "cpu" else None, slurm_job=os.environ.get("SLURM_JOB_ID"),
             slurm_array=os.environ.get("SLURM_ARRAY_JOB_ID"), slurm_task=os.environ.get("SLURM_ARRAY_TASK_ID"))
    code = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        import subprocess
        git = lambda *a: subprocess.run(["git", "-C", code, *a], capture_output=True, text=True, timeout=30).stdout.strip()
        m["git_commit"], m["git_dirty"] = git("rev-parse", "HEAD") or None, bool(git("status", "--porcelain", "-uno"))
    except Exception:                                # noqa: BLE001
        m["git_commit"] = None
    return m


def run(i):
    name, case, module, func, arg, env = grid()[i]
    if is_done(i):
        print(f"index {i} ({name}) is already complete: nothing to do")
        return
    os.environ.update(SNN_CASE=case, SNN_ERRORS="1", **env)
    import importlib
    t0 = time.time()
    mod = importlib.import_module(f"experiments.{module}")
    print(f"index {i}: {name}  [{module}.{func}({arg or ''})]  {json.dumps(_meta())}", flush=True)
    getattr(mod, func)(*([arg] if arg else []))
    os.makedirs(DONE_DIR, exist_ok=True)
    rec = dict(complete=True, index=i, name=name, case=case, env=env, module=module, function=func, argument=arg,
               elapsed_hours=(time.time() - t0) / 3600, finished=time.strftime("%Y-%m-%d %H:%M:%S"), **_meta())
    tmp = marker(i) + ".tmp"
    json.dump(rec, open(tmp, "w"), indent=1)
    os.replace(tmp, marker(i))
    print(f"index {i} ({name}) COMPLETE in {rec['elapsed_hours']:.2f} h", flush=True)


def pilot():
    """On an allocated node: are the packages there, do the cached fits load, how fast is the likelihood?"""
    import importlib
    import subprocess
    bad = []
    for pkg in ("numpy", "torch", "scipy", "pandas", "matplotlib", "sklearn"):
        try:
            print(f"  {pkg:11s} {importlib.import_module(pkg).__version__}")
        except Exception as e:                       # noqa: BLE001
            bad.append(pkg)
            print(f"  {pkg:11s} MISSING ({type(e).__name__}: {e})")
    try:
        print(subprocess.run("lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|MHz'; nproc; free -g | head -2", shell=True,
                             capture_output=True, text=True).stdout)
    except Exception:                                # noqa: BLE001
        pass
    if bad:
        sys.exit(f"PILOT FAILED: missing packages {bad} (see cluster/moriah/README.md, 'missing packages')")
    os.environ.update(SNN_CASE="shifted", SNN_ERRORS="1")
    from experiments import diag_task1
    print(json.dumps(_meta()), flush=True)
    diag_task1.smoke()
    t = json.load(open("results/DIAG_smoke_task1.json"))["shifted"]["eval_nn_full_s"]
    import torch
    lap = {1: 11.0, 2: 8.6, 6: 6.5}.get(torch.get_num_threads())       # measured on the laptop, 2026-12-08
    print(f"PILOT OK: one TDP likelihood + gradient on 20000 stars = {t:.1f} s on {torch.get_num_threads()} thread(s)"
          + (f"  (laptop: {lap} s -> scale factor {t / lap:.2f})" if lap else ""))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    G = grid()
    if cmd == "list":
        for i, g in enumerate(G):
            print(f"{i:2d}  {g[0]:31s} {g[2]}.{g[3]}({g[4] or ''})")
        print(f"{len(G)} jobs")
    elif cmd == "todo":
        pre = sys.argv[2] if len(sys.argv) > 2 else ""
        print(",".join(str(i) for i in range(len(G)) if G[i][0].startswith(pre) and not is_done(i)))
    elif cmd == "status":
        for i, g in enumerate(G):
            print(f"{i:2d}  {g[0]:31s} {'done' if is_done(i) else '-'}")
        print(f"{sum(is_done(i) for i in range(len(G)))} of {len(G)} complete")
    elif cmd == "run":
        run(int(sys.argv[sys.argv.index("--index") + 1]))
    elif cmd == "pilot":
        pilot()
    else:
        sys.exit(__doc__)
