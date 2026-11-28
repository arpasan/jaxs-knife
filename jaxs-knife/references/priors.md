# Prior Selection

## Philosophy

Priors encode domain knowledge. The goal is not to be "non-informative." Every prior needs a justification in `report.md`. If you cannot say why a prior is reasonable, it is not a good prior.

Weakly informative is the default: rule out nonsense, do not strongly favor one reasonable value.

Never `normal(0, 1000)` or `cauchy(0, 100)`. Those are not "flat"; they put mass on implausible scales and can destabilize HMC.

## Defaults (Stan syntax; JAX uses the same families)

| Parameter | Prior | Notes |
|---|---|---|
| Unbounded location | `normal(0, 2.5)` after standardizing predictors | Raw scale: `sigma ≈ range / 4` |
| Intercept | `normal(mean(y), 2 * sd(y))` | Complete-data scale only. Do not use on a selected or truncated slice. |
| Scale / SD | `exponential(1)` or `gamma(2, 2)` | Avoid HalfCauchy / HalfFlat on hierarchical scales |
| Proportion | `beta(2, 2)` | Or `logistic` on unconstrained |
| Correlation | `lkj_corr_cholesky(2)` | Varying intercepts and slopes: `cholesky_factor_corr` + `diag_pre_multiply`. Do not put independent `tau`s on each slope. `eta=1` is uniform on correlations; `eta=2` pulls toward identity |
| Count rate | `gamma` or `lognormal` | Positive |
| Student-t ν | `gamma(2, 0.1)` | Keeps ν out of the degenerate tail |
| Ordered cutpoints | `ordered` vector + normal | Identifiability |

With many predictors, independent `normal(0, 2.5)` implies extreme p; use joint or shrinkage priors (Sparsity §).

## Prior predictive (mandatory, before MCMC)

Prefer a `prior_only` data flag in the **same** program so the prior predictive cannot drift from the fitted model. Stan: `generated quantities` with `*_rng` and no conditioning on `y` when `prior_only` is set. JAX: `vmap` the observation model over prior draws of unconstrained parameters (after `constrain`).

If prior predictive values are impossible (negative blood pressure, billion-dollar daily spend), fix priors first.

A uniform prior on a bounded parameter is informative on any nonlinear
function of it. Check the prior predictive of the quantity you will
report, not only of the sampled coordinate.

When the user states quantiles and a bound, those *are* the prior. A
named family that cannot hit them is the wrong model of the knowledge.
Sample through the inverse CDF of a distribution that honors the stated
support (Johnson QPD or metalog when you need a closed form on a bound;
do not paste an unmaintained include), then prior-predict on the
outcome scale. Keep `exponential` / `normal(0, 2.5)` when nobody
elicited quantiles.

## Selected or truncated samples

`normal(mean(y), 2 * sd(y))` on the intercept is a complete-data default.
It is the wrong center when rows were kept because of `y` or a correlate
of `y`. The retained-sample mean is a biased slice; putting a tight
prior there can make the interval prior-determined and hide the
selection. Prefer a weakly informative location that does not treat the
observed mean as the process mean (`normal(0, 2.5)` after a stated
scale, or a domain center that does not come from the kept rows).

The same warning applies to empirical scales taken from the kept slice
and then reused as if they described the ambient process. See
[observation.md](observation.md).

## Hierarchical scales

Flat or half-Cauchy scales create the Neal funnel. Half-Cauchy, half-normal, exponential, and half-flat all have positive density at 0. They are not zero-avoiding.

A scale prior is zero-avoiding when its density goes to 0 as the scale goes to 0. `gamma(shape, rate)` with shape > 1 does this. `gamma(2, 2)` in the table is that family on the unit scale. The rate has to match the plausible between-group range. Shape 2 on the wrong scale is a tight prior, not a default.

When there are only a few groups, the groups are believed to differ, and τ = 0 is not itself a hypothesis of interest, use a zero-avoiding prior as the default. Five or fewer is the sketch (`few_group_scale_regime`). It is not a switch that flips at six, and eight schools is still a small hierarchy. Above the sketch, look at whether the posterior of τ moves off the prior. If it does not, the prior is still doing the work.

Assumptions you have to mean:

- The groups are exchangeable enough that one τ is the scale.
- The scientific model allows the groups to differ. A zero-avoiding prior puts essentially no mass on exact complete pooling. If τ = 0 is a live hypothesis, this prior answers a different question. Say so.

Risks. This is not a cure and it is not tuned to a hidden τ.

- It does not repair non-exchangeable groups, a wrong likelihood, or a bad centered vs. non-centered choice ([hierarchical.md](hierarchical.md)).
- A rate taken from the observed group SDs, or from a known true τ, tunes the prior to the answer. Set the rate from the plausible range of between-group variation, then check the prior predictive of the group means.
- With many groups the likelihood can identify τ. Forcing the density off 0 can fight real homogeneity. Do not apply the few-group default there out of habit.
- The horseshoe's half-Cauchy on a local scale is a different parameter. Mass near zero is the sparsity. Do not "fix" those local scales with a zero-avoiding gamma.

Centered vs. non-centered follows the variance comparison in [hierarchical.md](hierarchical.md), not the number of groups.

## Sparsity

Independent `normal(0, 2.5)` slopes on standardized predictors give a linear predictor whose prior SD is `2.5 √p` at a row with coordinates of order 1 (`independent_slope_prior_scale`). At 10 slopes that SD is about 7.9. On a logit or probit scale the prior predictive piles up near 0 and 1. The marginal of each coefficient still looks weakly informative. The joint does not.

Ten predictors is a case large enough to check. It is not a threshold. Fewer slopes can already be extreme. A structured design can stay sane above ten. The check is the prior predictive of the mean, and of the probability for a GLM, not the integer.

Two joint priors cover the usual cases. Pick from the scientific claim, not from the count.

- **Regularized horseshoe** when a few slopes should be large and the rest near zero (Piironen and Vehtari 2017). The global scale uses a prior guess p₀ of how many slopes are relevant, not a value fit to `y`:

  τ₀ = (p₀ / (p − p₀)) · σ / √n

  `regularized_horseshoe_tau0` evaluates that. For a Gaussian outcome σ is a prior guess of the residual scale. For a logit likelihood use the pseudo-scale 1/√(μ(1−μ)) at a prior base rate μ, which is 2 at μ = 0.5. Do not insert a residual SD computed from the same binary outcome. Local scales are half-Cauchy or half-t. The slab keeps large signals from being shrunk to nothing; set it from coefficient sizes you would call a signal on the standardized scale, not from the largest fitted slope. p₀ near p means the problem is dense. A huge τ₀ is the wrong repair. Use the shared scale below.

- **Shared hierarchical scale**, β_j ~ normal(0, τ) with one prior on τ, when many small signals are expected rather than sparsity. One τ stops the √p blow-up. A horseshoe would over-shrink the middle of that problem.

Horseshoe geometry is hard. Non-center the coefficients (`β = z · τ · λ̃`, `z ~ std_normal()`), expect to raise `adapt_delta` only while divergences are ≲1%, and do not interpret a diverging fit. Do not also put `normal(0, 2.5)` on the same coefficients.

If the question after the joint prior is which subset to report, use projection predictive selection from that posterior. It is not itself a prior, and a stack of independent inclusion indicators is not a substitute. Correlated predictors share credit under either joint prior. Report that. The prior does not fix collinearity.
