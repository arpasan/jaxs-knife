# Prior Sensitivity

## When to run it

Run a sensitivity check in two cases.

1. The prior is informative. It was built to compete with the likelihood: stated quantiles, an expert distribution, or a scale that is tight relative to the sampling variance of the estimand. The weakly informative defaults in [priors.md](priors.md) (`normal(0, 2.5)` after standardization, `exponential(1)` on a unit scale) are not this case.
2. A conclusion you will report would change under another prior that still rules out nonsense.

Matching the words "elicited" or "decision-relevant" in a prompt is not the test. `scripts/check_diagnostics.py --informative-prior` is how a run records case 1. The flag does not detect the prior from the draws. You set it from the definition above.

## Prior–likelihood conflict

A posterior can mix, clear R-hat and ESS, and show no divergences while the prior and the likelihood disagree. The sampler reports the compromise. It does not warn. `convergence.all_ok` is not evidence that the prior and the data agree.

Run at least one of these. Report what it found. A low score is a finding. A missing score is not.

- Power-scaling (`psense_summary`), which needs `log_likelihood` and `log_prior`. Read both columns below. Prior CJS and likelihood CJS both above 0.05 is the conflict cell.
- A refit under a weaker prior that still rules out nonsense, same estimand, same observation model. This is the comparison to report when either column flags, and when an elicited prior sits next to a close decision.

The prior predictive is the same conflict seen before conditioning: the data sit in its tails. It does not replace the posterior comparison, and the posterior comparison does not replace it.

If the informative prior is the knowledge you mean to use, keep it and say the data disagree. Do not loosen an elicited prior only to shrink a CJS flag. A widened run is a different analysis. Both belong in the report when the estimand moves.

Power-scaling (Kallioinen et al. 2024) asks whether conclusions move when the prior (or likelihood) is mildly strengthened or weakened, without a full refit. It needs `log_likelihood` **and** `log_prior` on the InferenceData.

Stan: store both in `generated quantities` (or compute `log_prior` from the prior densities on the draws). JAX: `vmap` the prior log-density on constrained parameters.

```python
from arviz_stats import psense_summary
summary = psense_summary(idata)
```

CJS > 0.05 flags sensitivity. The reported value is a derivative: the CJS distance at power-scaling α = 0.99 and 1.01, divided by |log₂ α|. For a normal posterior, 0.05 is about a 0.3 SD shift of the mean if the prior or likelihood were doubled or halved in strength, extrapolated linearly. That is a **flag to document**, not a command to loosen the prior.

| Prior CJS | Likelihood CJS | Meaning |
|---|---|---|
| < 0.05 | < 0.05 | Robust |
| > 0.05 | < 0.05 | Prior-driven. If the prior is the knowledge you mean, keep it and report a weaker-prior refit beside it |
| < 0.05 | > 0.05 | Likelihood-driven; usually fine |
| > 0.05 | > 0.05 | Potential prior–likelihood conflict (the `psense_summary` diagnosis). A regular posterior does not clear it. Report both priors |
| missing or non-finite | either | Unknown, not robust. Recompute or refit under a weaker prior |

If a flagged prior is genuine domain knowledge, keep it and say so in `report.md`. If the substantive conclusion moves under a weaker prior, report both runs. The weaker run does not replace the elicited one.
