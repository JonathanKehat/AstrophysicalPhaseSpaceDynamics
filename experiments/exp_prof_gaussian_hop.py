"""Regular-Gaussian notebook, basin-hopping fitter (experiments/hop_hdm.py).

True f0 = centred 2-D Gaussian.  Every rigid model up to 32 flow parameters
(affine 4p + 1/3/7 tiny couplings = 8/16/32p) is fitted by basin hopping in h_dm
jointly with all flow parameters, from several starting guesses, then profiled
around its best h.  Same result keys as `C.run_profile_comparison`.
"""
from experiments import common as C
from experiments import hop_hdm as H


def run(cfg):
    z, w = C.make_gaussian_data(N=cfg.get("N", 20000), seed_sample=cfg.get("seed", 3))
    return H.run_profile_hop(
        "PGH", z, w,
        true_pdf_z=lambda g: C.gauss_pdf(g, 0.0, C.Z0_SIGMA),
        true_pdf_w=lambda g: C.gauss_pdf(g, 0.0, C.W0_SIGMA))


def plot(res):
    return C.plot_profiles(res, title="Regular Gaussian $f_0$ — basin-hopping fit, "
                                      "profile likelihood by #parameters")
