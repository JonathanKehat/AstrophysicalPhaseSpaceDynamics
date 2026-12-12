"""Builds and executes error_diagnosis_results.ipynb: every result of the error-diagnosis extension (Tasks 1 - 5) drawn
from the saved cluster results (results/DIAG_*, Moriah array 47187751 of 2026-12-08, NVIDIA L4):

    /usr/bin/python3 -m experiments.diag_make_results_notebook

The notebook only loads and plots (experiments/diag_plots.py); no likelihood is evaluated.
"""
import nbformat as nbf

from experiments.diag_make_notebooks import SETUP, build

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

INTRO = """# Error diagnosis: results of the cluster runs

Everything below is drawn from the saved results of the 45 jobs run on Moriah on 2026-12-08 (`results/DIAG_*`);
no fit is run here. Two mocks, 20000 stars each with Gaia-like errors, three data sets each (122, 3, 7):
the **shifted Gaussian** and the **double Gaussian (10 + 20 km/s)**. Truth: $\\rho_{dm}$ = 0.01 M$_\\odot$ pc$^{-3}$, $h$ = 250 pc.

| section | question | runs |
|---|---|---|
| 1 | Is the truth compatible with each fit? ($-\\ln L$ at the true potential against the fit) | Task 1 |
| 2 | How wrong is the fitted potential itself? | Task 3 |
| 3 | Which error estimate is right, and why are the reported errors too small? | Task 2 |
| 4 | Can the time-dependent potential (TDP) carry all or half of the potential? | Task 4 |
| 5 | How does the potential error depend on the data? | Task 5 |

Figures that show one data set show **data set 7**, the median of the three by fitted $\\rho_{dm}$ for both mocks.
The full table of sections 1 – 2 is `results/DIAG_task1_table.csv`."""

S1 = """## 1. The likelihood at the true potential against the fit (Task 1)

For every fit: (a) $-\\ln L$ of the fit with the TDP, (b) of the static fit, (c) at the **true** potential with TDP = 0 and
(d) at the true potential with the TDP network re-optimised; the DF is re-optimised in (c) and (d).
Plotted: (c) − (b) and (d) − (a). A value of 1.15 / 3.09 / 5.91 nats is 1σ / 2σ / 3σ for two parameters.
**Below zero** the truth has a higher likelihood than the "best fit": that fit is not at its minimum."""

S1N = """### Reported errors against the likelihood ratio

The same statement in σ: horizontally the n-σ of the truth from the likelihood ratio of the figure above, vertically
the n-σ from the errors the notebooks report (Hessian). On the line the two agree."""

C1 = """**What section 1 shows**

- **True DF family, static** (all 6 data sets): the truth is 1.3 – 3.1 nats above the fit, i.e. 1.1 – 2.0σ, and the
  Hessian n-σ is the same number to within 0.04σ. The static errors are right.
- **True DF family with the TDP**: the truth is 0.2 – 5.2 nats above the fit (0.2 – 2.8σ). The reported numbers for
  the same fits are 23σ and 41σ (shifted Gaussian, sets 122 and 7): those are the errors with the network held fixed,
  not the error of $(\\rho_{dm}, h)$. Two fits have no error at all (shifted set 3, double Gaussian set 7); the two
  double-Gaussian fits with a full Hessian agree with the likelihood ratio (0.4σ and 1.3σ against 0.4σ and 1.4σ).
- **The TDP gains** 3.5 – 10.7 nats over the static fit with 8 network weights, on mocks with no time dependence.
- **Flows on the shifted Gaussian**: compatible with the truth (≤ 1.9σ), but on data set 7 the cached static NF 16 and
  NF 32 fits lie 3.7 and 13.8 nats **above** the value at the true potential: those fits had stalled.
- **Flows on the double Gaussian**: NF 8 and NF 16 are 8 – 93 nats from the truth (3.5 – 13σ) on every data set, and
  their $-\\ln L$ is 230 – 800 nats worse than the true family: a DF-model failure, not an error-bar problem.
  NF 32 is fine on sets 122 and 7 (≤ 2.6σ) and on set 3 sits in a local minimum 73 nats above the true potential."""

S2 = """## 2. The error of the fitted potential (Task 3)

On the $|z|$ range holding 95 % of the stars: the relative RMS error of $\\Phi$ and of $K_z$, and $\\chi^2_\\Phi$ per grid
node with the $\\sigma_\\Phi$ of the static true-family fit of the same data set. Circles: the static fit. Diamonds: the fit
with the TDP, static part + network at the time of observation."""

C2 = """**What section 2 shows**

- The total potential is recovered to **0.06 – 1 %** by every fit that is compatible with the truth, although
  $\\rho_{dm}$ is off by up to 14 %: the baryons are fixed, and $\\rho_{dm}$ and $h$ compensate each other.
- Switching the TDP on changes the potential error by a factor 0.5 – 1.75: no systematic gain or loss.
- The flows that fail on the double Gaussian (NF 8, NF 16) are at 0.5 – 2.5 %, with $\\chi^2_\\Phi$ per node of 7 – 100."""

S3 = """## 3. The error estimates (Task 2)

True DF family. The surface $-\\ln L(\\rho_{dm}, h)$ with the DF re-optimised at every node, for the static model, with
the network of the TDP fit frozen, and with the network re-optimised at every node (7 × 7 nodes, at most 150
evaluations each). Blue: likelihood-ratio contours measured from the lowest point of the surface. Orange: the reported
error ellipse."""

S3E = """### The same error from every estimate

All three data sets. "Profile likelihood": the half-width of $\\Delta(-\\ln L) \\le 0.5$ after minimising over the other
parameter; "posterior sd": the standard deviation of $e^{-\\Delta}$ on the grid."""

S3C = "### 1-D scans through each fit's minimum"
S3M = """### Multi-start and coverage

The static true-family fit restarted 40 – 45 % away from the truth, and the 13-data-set closure test (scatter of the
best fits over independent data sets against the reported error)."""

C3 = """**What section 3 shows**

- **Static fit**: Hessian, profile likelihood and grid posterior agree to 3 % on all 6 data sets, and both restarts
  return the cached minimum to better than $10^{-4}$σ: one minimum, correctly measured.
- **Coverage**: over 13 data sets the scatter of $\\rho_{dm}$ is 1.24 × the mean reported error for the shifted Gaussian
  (rms pulls 1.12 and 1.25) and 0.92 × for the double Gaussian (0.91 and 1.01). At most a 25 % under-estimate.
- **With the TDP** the likelihood surface is as wide as the static one (profile σ within a factor ≈ 1.5), while for
  the shifted Gaussian the reported ellipse is 2 and 4 times smaller (sets 122 and 7; set 3 has none). That reported
  error is the curvature with the network held fixed: a narrow dip of 0.1 – 1.6 nats at the fit that the 2-D grids
  do not resolve. For the double Gaussian the two full Hessians agree with the static error to 12 %.
- The grid with the network re-optimised is too coarse for its own valley (node spacing 0.001 M$_\\odot$ pc$^{-3}$ and
  20 pc): its profile widths scatter by a factor 2.7 between the shifted-Gaussian data sets and are not a measurement.
- **Recommendation**: quote the profile-likelihood (likelihood-ratio) error with the network re-optimised; where that
  is too expensive, the static-fit error is the closest cheap estimate. Never the network-fixed Hessian."""

S4 = """## 4. Extreme time-dependent potential (Task 4)

The 10 % cap is removed. **S**: the standard static fit (yardstick). **A**: the network is the whole potential (no static
part, no baryons). **B**: 50 % of the static potential + the network. Networks of 8, 32 and 96 weights. Every fit
starts from $\\rho_{dm}$ = 0.6 ×, $h$ = 1.4 × truth with the network at 65 % of its share: 37 – 43 % (A) and 20 – 23 % (B)
from the true potential. True DF family, 20000 stars, at most 1500 evaluations."""

S4P = """### The potentials of data set 7

Top: $\\Phi(z)$. Bottom: the fit minus the truth at nine times between 0 and 800 Myr (orange, light to dark) and its
time average (blue dashed)."""

C4 = """**What section 4 shows**

- **The potential at the time of observation is recovered, its history is not.** From a 20 – 43 % start the 32- and
  96-weight networks end 0.5 – 16 % from the true $\\Phi$ at $t_{obs}$, while the time-averaged potential stays 20 – 120 %
  off: in the figures of data set 7 the fit keeps a different potential in the past and reaches the true one only at the end.
- **8 weights are not enough**: those fits converge 230 – 1000 nats above the true potential.
- **With 32 or 96 weights the likelihood reaches that of the true potential** (−12 to +110 nats, against 570 – 1350 at
  the start) for the shifted Gaussian; for the double Gaussian they stop 1 – 65 nats above it. 19 of these 24 fits
  stopped at the 1500-evaluation cap, so their numbers are upper limits.
- **Against the static fit**: the static yardstick has 0.07 – 0.8 % error; the best extreme fits (case B, 32 weights)
  have 0.5 – 4 %, and $\\chi^2_\\Phi$ per node of 5 – 230. A free TDP costs a factor 1.6 – 8.5 in the potential error for the
  shifted Gaussian and 4 – 57 for the double Gaussian.
- Half a static potential (B) is on average better than none (A) at every network size."""

S5 = """## 5. Potential error against the quality of the data (Task 5)

Static potential + true DF family, three data sets per point. Metrics on $|z| \\le 600$ pc for every point: $\\chi^2_\\Phi$
per node with the fit's own $\\sigma_\\Phi$ (≈ 1 if the reported errors are right), relative RMS of $\\Phi$, relative RMS of
$K_z$ (= of the surface density). Fourth panel: the reported relative errors of $\\rho_{dm}$ and $h$.
The sweeps in error scale and in $|z|$ range use 5000 stars."""

C5 = """**What section 5 shows**

- **Number of stars**: the error of $\\Phi$ falls from 1 – 2.5 % at 1250 stars to 0.2 % at 10000, and the reported
  errors of $\\rho_{dm}$ fall as $N^{-0.5}$ (double Gaussian) to $N^{-0.7}$ (shifted Gaussian). The 20000-star points of the shifted Gaussian (0.6 %) are the three
  production data sets, which all sit 1.6 – 2σ high.
- **Measurement errors**: no visible effect between 0.5 × and 2 × the Gaia-like errors; at 4 × the potential error
  rises to 1.4 – 1.5 % and the truth is 1.7σ (shifted) and 3.7σ (double Gaussian) away: there the reported errors are too small.
- **Range in |z|**: with the number of stars fixed, cutting the sample at 300 – 900 pc changes the potential error
  by less than the scatter between data sets (0.2 – 0.9 %).
- With three data sets per point, differences below a factor ≈ 2 between neighbouring points are not significant."""


def cells():
    c = [md(INTRO), code(SETUP), md(S1)]
    for case in ("shifted", "w10_20"):
        c += [code(f'fig = P.task1_figure("{case}")'), code(f'P.task1_view("{case}")')]
    c += [md(S1N), code("fig = P.task1_nsigma()"), md(C1), md(S2)]
    c += [code(f'fig = P.task3_figure("{case}")') for case in ("shifted", "w10_20")]
    c += [md(C2), md(S3)]
    c += [code(f'fig = P.task2_surface3("{case}", seed=7)') for case in ("shifted", "w10_20")]
    c += [md(S3E)] + [code(f'fig = P.task2_errors_figure("{case}")') for case in ("shifted", "w10_20")]
    c += [md(S3C)] + [code(f'fig, _ = P.task2_cuts("{case}", seed=7)') for case in ("shifted", "w10_20")]
    c += [md(S3M), code('pd.concat({P.CASE_NAME[c]: P.task2_multistart(c) for c in ("shifted", "w10_20")})'), code("P.coverage()"), md(C3), md(S4)]
    c += [code(f'fig = P.task4_summary("{case}")') for case in ("shifted", "w10_20")]
    c += [code('T4 = pd.concat({P.CASE_NAME[c]: P.task4_table(c) for c in ("shifted", "w10_20")})\nT4.to_csv("results/DIAG_task4_summary.csv")\nT4')]
    c += [md(S4P)] + [code(f'fig = P.task4_potentials("{case}", seed=7)') for case in ("shifted", "w10_20")]
    c += [md("### The likelihood along the optimisation (data set 7)\n\n$-\\ln L$ minus its value at the true potential with the DF re-optimised.")]
    c += [code(f'fig = P.task4_traces("{case}", seed=7)') for case in ("shifted", "w10_20")]
    c += [md(C4), md(S5)]
    for sweep, xl, logx in (("N", "number of stars", True), ("scale", "error scale (× nominal Gaia-like errors)", True),
                            ("zmax", "maximum |z| of the sample [pc]  (1200 = no cut)", False)):
        for case in ("shifted", "w10_20"):
            c += [code(f'fig = P.task5_figure("{case}", "{sweep}", "{xl}", logx={logx})')]
        c += [code(f'pd.concat({{P.CASE_NAME[c]: P.task5_table(c, "{sweep}") for c in ("shifted", "w10_20")}})')]
    c += [md(C5)]
    return c


if __name__ == "__main__":
    build("error_diagnosis_results.ipynb", cells())
