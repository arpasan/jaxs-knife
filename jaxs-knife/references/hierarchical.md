# Hierarchical Models

Use when observations nest in interchangeable groups (students in schools, patients in hospitals). Time series are **not** hierarchical — timestamps are ordered. Dependence in time belongs in an observation model with a lag, an AR term, or a state: a group index on the clock does not create partial pooling, and it ignores order.

Partial pooling is the default: small groups shrink; large groups keep their estimate. Complete pooling reports a shared mean and has no group-level scale. No pooling reports each group mean and does not shrink. If the estimand is a group mean or a group-level scale, those two shortcuts are different models, not the same model with a wider interval.

Prediction for a group that is not in the data draws from the
hyperprior in generated quantities (`theta_new ~ normal(mu, tau)`).
Using `mu` alone drops between-group variance. Reusing a fitted
`theta[j]` invents membership.

## Centered vs. non-centered

This is a geometry choice. It is not a standing non-centered default, and it is not an observation count.

Compare, for each group:

- **Within-group variance** of the group parameter from that group's observations alone. For a normal mean this is σ²/n_j, the no-pooling posterior variance. Do not use the hierarchical posterior variance of θ_j. Shrinkage has already mixed the two scales.
- **Between-group variance** τ².

| Comparison | Parameterization |
|---|---|
| Within-group variance larger than τ² (data weak relative to the hierarchical scale) | Non-centered |
| Within-group variance smaller than τ² (data strong) | Centered |
| Equal | Either. A near-tie is still a side from the function; divergences in the centered form (τ near 0) point to non-centered, and poor ESS in the non-centered form when groups are tightly estimated points to centered |

`scripts/workflow_guidance.py` `parameterization_preference` returns that direction. A ratio near 1 is still a side. The sampler settles a near-tie. Headcounts are not the criterion: fifty noisy observations can be weak, and five precise ones can be strong.

Unbalanced designs can want both forms at once. One parameterization is then a compromise. Prefer the form whose failures you can see, and say so.

If τ is still unknown, a short centered run and a short non-centered run are the comparison. The classic funnel (τ near 0, weak groups) is the non-centered case because the variances say so.

**Centered:**

```stan
vector[J] theta;
theta ~ normal(mu, tau);
```

**Non-centered:**

```stan
vector[J] theta_raw;
theta_raw ~ std_normal();
vector[J] theta = mu + tau * theta_raw;
```

Within-group centering of covariates (`u^wgc`) when a group-level slope would otherwise collinear with the intercept. That centering is not this parameterization choice.

## JAX equivalent

Non-centered: sample `theta_raw ~ N(0, 1)` unconstrained and set `theta = mu + tau * theta_raw` in `constrain`. Centered: put `theta ~ normal(mu, tau)` on the constrained value. Do not put a HalfCauchy on `tau`. Which one you write follows the variance comparison above.

## WGC and QR

Collinear `X`: QR reparameterization from the Stan User’s Guide. Hierarchical slopes: center predictors **within group** so the intercept remains interpretable.

Varying intercepts and slopes need a joint covariance: Cholesky factor
of an LKJ correlation (`lkj_corr_cholesky`) and `diag_pre_multiply`,
not a stack of independent `tau`s. See [priors.md](priors.md).
