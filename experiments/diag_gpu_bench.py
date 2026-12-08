"""Is the likelihood faster on a GPU?  A benchmark only: no fit is run, no existing result is touched.

    python -m experiments.diag_gpu_bench [--device cuda] [--n 20000] [--reps 1,4,16]

For three models of data set 7 of the shifted mock (true DF static, true DF + TDP, NF 32 + TDP) it
  1. evaluates -ln L and its gradient on the CPU (the node's cores) and on the device, and compares the VALUES
     (the GPU must reproduce the CPU number to rounding, in float64);
  2. times likelihood + gradient on both;
  3. times it on the device with the stars repeated `reps` times.  This is the number that decides: one batched
     integration of k fits costs what k-times-the-stars costs, so if the time stays flat up to k = 16, sixteen
     fits (or grid nodes) can share one GPU at the price of one.
satellite_nn builds its tensors on the CPU, so the models are built there, moved with .to(device), the module-level
grids are moved, and torch's default device is switched for the tensors created inside the likelihood.  With
--device cuda and no usable GPU the script stops with an error (it never falls back to the CPU silently).
Writes results/DIAG_gpu_bench.json.
"""
import argparse
import json
import os
import sys
import time
import traceback

os.environ.setdefault("SNN_CASE", "shifted")
from experiments import diag_common as DC          # threads, SNN_ERRORS

import numpy as np                                  # noqa: E402
import torch                                        # noqa: E402

from experiments import satellite_nn as S           # noqa: E402

MODELS = (("true DF, static", "1"), ("true DF + TDP", "1+NN"), ("NF 32 + TDP", "NF32+NN"))


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def to_device(dev):
    """Module-level grids of satellite_nn and the default device for tensors made inside the likelihood."""
    S._ZG, S._TREF, S._ZI = S._ZG.to(dev), S._TREF.to(dev), S._ZI.to(dev)
    torch.set_default_device(dev)


def build(rec, Sg, dev):
    m = S.fit_of(rec).set_errors(Sg)                # built on the CPU (its random generator lives there)
    m.to(dev)
    m.L, m.X, m.LW = tuple(x.to(dev) for x in m.L), m.X.to(dev), m.LW.to(dev)
    return m


def timed(m, zt, wt, dev, n=2):
    """(NLL, gradient norm, best seconds for likelihood + gradient of n tries)."""
    best = float("inf")
    for _ in range(n):
        for p in m.parameters():
            p.grad = None
        sync(dev)
        t0 = time.time()
        J = m.nll(zt, wt)
        J.backward()
        sync(dev)
        best = min(best, time.time() - t0)
    g = torch.sqrt(sum((p.grad ** 2).sum() for p in m.parameters() if p.grad is not None))
    return float(J.detach().cpu()), float(g.cpu()), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--reps", default="1,4,16")
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        sys.exit("FAILED: --device cuda but torch.cuda.is_available() is False (no CPU fallback)")
    dev = torch.device(a.device)
    out = dict(device=a.device, torch=torch.__version__, cpu_threads=torch.get_num_threads(), n_stars=a.n,
               gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None, models={})
    print(json.dumps({k: v for k, v in out.items() if k != "models"}), flush=True)
    z, w, Sg, res = DC.load_set(7)
    k = np.random.default_rng(0).choice(len(z), min(a.n, len(z)), replace=False)
    z, w, Sg = z[k], w[k], Sg[k]
    cpu = torch.device("cpu")
    ref = {}
    for name, key in MODELS:                        # 1. the CPU reference (before the default device changes)
        zt, wt = DC.tens(z, w)
        ref[key] = timed(build(res[key], Sg, cpu), zt, wt, cpu, n=1)
        print(f"CPU  {name:18s} NLL {ref[key][0]:.4f}  {ref[key][2]:.2f} s per likelihood + gradient", flush=True)
    if dev.type != "cpu":
        to_device(dev)
    for name, key in MODELS:
        r = dict(cpu_nll=ref[key][0], cpu_grad=ref[key][1], cpu_s=ref[key][2], dev_s={})
        for rep in (int(x) for x in a.reps.split(",")):
            try:
                zt = torch.as_tensor(np.tile(z, rep)).to(dev)
                wt = torch.as_tensor(np.tile(w, rep)).to(dev)
                m = build(res[key], np.tile(Sg, (rep, 1)), dev)
                if rep == 1:
                    timed(m, zt, wt, dev, n=1)      # warm-up (CUDA start-up is not part of the cost of a fit)
                J, g, t = timed(m, zt, wt, dev)
                r["dev_s"][rep] = t
                if rep == 1:
                    r.update(dev_nll=J, dev_grad=g, nll_diff=J - ref[key][0], grad_rel_diff=abs(g - ref[key][1]) / ref[key][1])
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else float("nan")
                print(f"{a.device.upper():4s} {name:18s} x{rep:<3d} stars: {t:.2f} s  ({t / rep:.3f} s per fit-equivalent, "
                      f"CPU {ref[key][2]:.2f} s -> {ref[key][2] * rep / t:.1f}x)"
                      + (f"  NLL - CPU {J - ref[key][0]:+.2e}" if rep == 1 else "") + f"  peak GPU memory {mem:.1f} GiB", flush=True)
            except Exception as e:                  # noqa: BLE001  (out of memory at a large rep, or a CPU-only code path)
                r["dev_s"][rep] = None
                r.setdefault("errors", {})[rep] = f"{type(e).__name__}: {e}"
                print(f"{a.device.upper():4s} {name:18s} x{rep} FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
                if rep == 1:
                    traceback.print_exc()
                break
        out["models"][key] = r
    torch.set_default_device("cpu")
    json.dump(DC._py(out), open("results/DIAG_gpu_bench.json", "w"), indent=1)
    ok = all(m.get("nll_diff") is not None and abs(m["nll_diff"]) < 1e-3 for m in out["models"].values())
    print("GPU BENCH DONE:", "values agree with the CPU" if ok else "VALUES DIFFER OR A MODEL FAILED -- see above")


if __name__ == "__main__":
    main()
