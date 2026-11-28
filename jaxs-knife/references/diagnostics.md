# Convergence Diagnostics

If any check fails, do **not** interpret results.

## Before the first draw

Sampling that never starts is not a geometry problem. CmdStan `Initialization failed`, `Scale parameter is 0`, `Log probability evaluates to log(0)`, or a NaN JAX log-density at the init are data, bound, or precision bugs. Fix the declaration, the dtype, or the init; enable `jax_enable_x64`. Do not raise `adapt_delta` first.

```bash
python scripts/diagnose_model.py --idata <slug>/inference_data.nc --output <slug>/diagnostics.json
```

When the fit is CmdStan, also run `fit.diagnose()` / `cmdstan diagnose` for energy and treedepth. Those are first-class, not optional plots.

## Rank-normalized split R-hat (Vehtari et al. 2021)

| R-hat | Action |
|---|---|
| ≤ 1.01 | Proceed |
| 1.01–1.05 | Investigate first (pairs, init, multimodality, identification); more draws only if slow but unimodal |
| > 1.05 | Do not use the posterior |

## ESS

Bulk (means) and tail (intervals) both matter.
If tail-ESS ≪ bulk-ESS, that means a tail problem.

| ESS | Action |
|---|---|
| ≥ 100 × n_chains | Sufficient for most summaries |
| Below that | More draws or reparameterize |

Gate ESS on the interval you print (tail ESS for a 94% HDI), not only a global check. Report Monte Carlo standard error next to every printed posterior number (BDA3 §10.5).

## Divergences

Even a few can bias the posterior. Refuse to interpret. Non-centered; constrained declaration; `adapt_delta` / `target_accept` 0.95–0.99 only if divergences are ≲1%. Above that, fix geometry.

## Energy (E-BFMI) and treedepth

E-BFMI < 0.3: indicates poor momentum exploration — usually a funnel or heavy tails. Treedepth saturation: the integrator is hitting the cap; fix geometry before raising `max_treedepth`.

## Visuals

`az.plot_trace` / `az.plot_rank` with explicit `var_names`. Pair plots near ±1 → identifiability, not "interesting correlation."

## Identifiability

If two components always appear together in the likelihood, only their sum is identified. Merge them or restructure the data. Discrete latents and mixtures: [mixtures.md](mixtures.md). Label switching is not cured by more draws.
Huge intercept SD, abundant data, and no warnings: Stan `sum_to_zero_vector` (no multiplier); JAX equivalent constrained transform.

## Approximation quality (Pathfinder, Laplace, VI)

This gate is not the NUTS block above, and it is not PSIS-LOO Pareto-k on observations.

Pathfinder, Laplace, and mean-field VI used only to initialize NUTS are not the posterior. Set `inference_role` to `init` (attribute or `diagnose_model.py --role init`) and diagnose the NUTS fit. A file of init draws never reports "ready for interpretation". The chain floor and the divergence flag in `diagnose_model.py` do not apply to these methods because they are not Hamiltonian chains. That waiver is not a quality bill.

When the saved InferenceData is the reported posterior (`inference_role` `final`, the default for a saved approximation):

- Store draw-wise log importance ratios `log p(θ|y) − log q(θ)` as `sample_stats.log_importance_ratio`. `q` is the Pathfinder, Laplace, or variational density. This is not `log_likelihood`, and LOO Pareto-k does not clear the approximation. R-hat among approximation draws does not clear it. Optimizer convergence does not clear it.
- The two densities must be on the same coordinates. If `q` is a Gaussian on unconstrained parameters, `log p` is the unconstrained log density, log-Jacobian included. Normalizing constants cancel. Compute the ratios on draws from `q` before any importance resampling; ratios on a resampled set are not the weights of `q`. The code cannot check this pairing.
- PSIS on one vector of ratios, relative efficiency 1 because the draws are independent draws from `q`. The threshold is sample-size dependent, `min(1 − 1/log10 S, 0.7)` (Vehtari et al. 2024; arviz-stats uses the same expression for LOO). k above it fails. Above 0.5 and within it, investigate; that band only exists for S > 100. At S = 1000 the threshold is 0.67. Fewer than 25 ratios cannot be fit in arviz-stats 1.3 and do not pass. A non-finite ratio or k fails. Identical ratios on at least 25 draws pass (`q ∝ p` on those draws).
- If the ratios cannot be formed, the check is missing and the approximation is not cleared. A NUTS fit that passed its own gates is then the posterior to report. Comparing it with the approximation (`estimand_reference_agreement`: mean and 94% endpoint shifts in reference SD, SD ratio) is descriptive and does not clear the gate. Overlapping intervals miss the usual VI failure: same mean, variance far too small.
- When a reference sample of the same model is available, Pareto-k at or below 0.5 does not clear `q`. The clearance is quantile distance and the correlation gap against that reference sample. A small k with a bad location is not a cleared posterior. Pareto-k clears the approximation only when that reference comparison cannot be made.
