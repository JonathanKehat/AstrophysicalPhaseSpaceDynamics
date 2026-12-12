# Next steps — vertical potential fit

## Task 1: Truth likelihood for every existing fit
For each existing fit, compute `lnL_truth` on the same data with the same likelihood code, using the true potential, true f₀ and true Δt (all at their true parameter values). Report `lnL_fit`, `lnL_truth` and `ΔlnL = lnL_fit − lnL_truth` on each fit's plots and in one summary table. Make sure normalizations match (NF log-det vs. analytic f₀ pdf).

## Task 2: Static parametric potential with free Δt
Create a folder `free_dt_with_errors/` with 3 notebooks. Each notebook generates mock data from the truth potential with a different f₀. In each notebook, run 6 fits, all with free Δt. The static potential's free parameters are ρ_dm and h_dm.

1. True f₀ (analytic form) + static potential
2. NF (8 params) + static potential
3. NF (16 params) + static potential
4. NF (32 params) + static potential
5. NF (16 params) + static potential + time- and z-dependent NN potential δΦ(z,t), capped at 10% of the total potential
6. NF (32 params) + static potential + δΦ(z,t), as in fit 5

For each fit:
- Log (ρ_dm, h_dm, Δt, lnL) along the minimization.
- Plot a heatmap of lnL over (ρ_dm, Δt), with the optimization trajectory, the truth (★) and the final point overlaid.
- Make a corner plot of the errors and covariance of ρ_dm, h_dm and Δt, from the Hessian at the minimum, with the truth marked.
- Report ΔlnL vs. truth.

Finish each notebook with a summary table of all 6 fits. Save the figures to `free_dt_with_errors/figures/`.

## Later
- Quantify the error on the potential shape and on Δt as a function of the number of stars and the measurement error.
- Free the potential fully (option A).
- Run on real data.
