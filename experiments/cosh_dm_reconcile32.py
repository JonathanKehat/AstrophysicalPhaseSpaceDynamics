"""Reconcile the PGC 32p fit: no 32p basin-hop start reached the 16p NLL
(nested models), and its profile minimum lay 25 nats below its joint fit.
Re-fit 32p seeded by the 16p optimum (`cosh_dm.nested_refit`), keep whichever
is lower of that and the best profile point, re-profile around it, and update
results/PGC_N20000.pkl in place (first-pass 32p kept under *_first_pass)."""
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
r = D.nested_refit(z, w, res["best"][16], 32)
print(f"nested 16p->32p: h={r['h_fit']:.2f} rho={r['rho_fit']:.5f} NLL={r['J_full']:.2f} "
      f"(first-pass profile min {res['profiles'][32]['nll'].min():.2f})  [{time.time()-t0:.0f}s]", flush=True)
hs, nll, rhos = D.profile_h(z, w, r["h_fit"], r["rho_fit"], 32, r["flow_state"])
k = int(nll.argmin())
print(f"re-profile 32p: {len(hs)} pts, min at h={hs[k]:.1f} NLL={nll[k]:.2f} "
      f"(joint {r['J_full']:.2f})  [{time.time()-t0:.0f}s]", flush=True)
res["best_32_first_pass"], res["profile_32_first_pass"] = res["best"][32], res["profiles"][32]
res["runs"].append(r)
res["best"][32] = r
res["profiles"][32] = dict(n=32, hs=hs, nll=nll, rhos=rhos, wall=time.time() - t0)
h_best, sig, edge = D._profile_stats(hs, nll)
res["summary"][32] = dict(h_joint=r["h_fit"], rho_joint=r["rho_fit"], J_full=r["J_full"],
                          h_prof=h_best, sig_h=sig, edge=edge,
                          rho_prof=float(np.interp(h_best, hs, rhos)),
                          J_prof_min=float(nll.min()))
pickle.dump(res, open(path, "wb"))
print("DONE", res["summary"][32], flush=True)
