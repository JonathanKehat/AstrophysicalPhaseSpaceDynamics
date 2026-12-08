"""Regular-Gaussian notebook, basin-hopping fitter WITH the z-mirror constraint.

Same data, starts, basin hopping and reconcile as PGH (exp_prof_gaussian_hop.py),
but the fitted f0 is restricted to f0(z, w, t=0) = f0(-z, w, t=0):
p = [q(z, w) + q(-z, w)] / 2 (`C.JointFlow(mirror=True)`, same parameter count).
Only the flows that failed unconstrained (16p, 32p) are fitted; no analytic model.
Question: does the constraint let the 16p/32p flows find the h_dm minimum?
"""
from experiments import common as C
from experiments import hop_hdm as H

LADDER = (16, 32)


def run(cfg):
    z, w = C.make_gaussian_data(N=cfg.get("N", 20000), seed_sample=cfg.get("seed", 3))
    return H.run_profile_hop(
        "PGHM", z, w,
        true_pdf_z=lambda g: C.gauss_pdf(g, 0.0, C.Z0_SIGMA),
        true_pdf_w=lambda g: C.gauss_pdf(g, 0.0, C.W0_SIGMA),
        ladder=LADDER, mirror=True, analytic=False)


def plot(res):
    return C.plot_profiles(res, title="Regular Gaussian $f_0$, z-mirror-symmetric "
                                      "flows — profile likelihood by #parameters")
