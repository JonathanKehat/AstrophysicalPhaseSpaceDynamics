"""Second 32p reconcile for PGC: the first-pass 32p profile reached NLL
227689.74 at h = 261.8, below both the first-pass joint fit (227715.30) and the
16p-seeded refit (227698.00).  Walk the first-pass fit to that h along the
profile, release (h, rho), re-profile, and keep it if it is the lowest."""
import os, pickle, time
import numpy as np
import torch
from experiments import RESULTS_DIR
from experiments import cosh_dm as D

torch.set_default_dtype(torch.float64)
torch.set_num_threads(8)
path = os.path.join(RESULTS_DIR, "PGC_N20000.pkl")
res = pickle.load(open(path, "rb"))
z, w = res["z_obs"], res["w_obs"]
t0 = time.time()
fp = res["profile_32_first_pass"]
h_t = float(fp["hs"][int(fp["nll"].argmin())])
r = D.walk_refit(z, w, res["best_32_first_pass"], 32, h_t)
print(f"walk+refit: h={r['h_fit']:.2f} rho={r['rho_fit']:.5f} NLL={r['J_full']:.2f} "
      f"(current best {res['best'][32]['J_full']:.2f})  [{time.time()-t0:.0f}s]", flush=True)
res["runs"].append(r)
if r["J_full"] < res["best"][32]["J_full"]:
    hs, nll, rhos = D.profile_h(z, w, r["h_fit"], r["rho_fit"], 32, r["flow_state"])
    k = int(nll.argmin())
    print(f"re-profile 32p: {len(hs)} pts, min at h={hs[k]:.1f} NLL={nll[k]:.2f} "
          f"(joint {r['J_full']:.2f})  [{time.time()-t0:.0f}s]", flush=True)
    res["best"][32] = r
    res["profiles"][32] = dict(n=32, hs=hs, nll=nll, rhos=rhos, wall=time.time() - t0)
    h_best, sig, edge = D._profile_stats(hs, nll)
    res["summary"][32] = dict(h_joint=r["h_fit"], rho_joint=r["rho_fit"], J_full=r["J_full"],
                              h_prof=h_best, sig_h=sig, edge=edge,
                              rho_prof=float(np.interp(h_best, hs, rhos)),
                              J_prof_min=float(nll.min()))
pickle.dump(res, open(path, "wb"))
print("DONE", res["summary"][32], flush=True)
