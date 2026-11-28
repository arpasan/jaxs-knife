# Model Comparison

Compare genuinely different assumptions, not for stepwise variable selection. LOO is not a test of “effect ≠ 0” ([CV-FAQ](https://users.aalto.fi/~ave/CV-FAQ.html)).

Prefer **PSIS-LOO** over WAIC. Match the CV partition to the predictive task (LOO vs. leave-one-group-out vs. leave-future-out). That partition is the **structure of `log_lik`**: leave-one-group-out needs one summed entry per group, not one per row. Keep the heading honest.

For a lagged or time-ordered outcome, row-wise PSIS-LOO conditions on both neighbors of a left-out time. That is not the forecast. Leave-future-out scores the observations after a time origin using only the past. `arviz_stats.lfo_cv` does this when the InferenceData has a time dimension and you supply a sampling wrapper that can refit: `method="exact"` refits at every origin, `method="approx"` carries the posterior with PSIS and refits when Pareto-k exceeds the threshold (default 0.7). A high Pareto-k on that approximation means refit. It is not a trusted ELPD. Do not report row-wise LOO as the time-series score. The posterior predictive check of the series is a different object ([model-criticism.md](model-criticism.md)).

```python
comparison = az.compare({"m1": idata_1, "m2": idata_2})
```

Each InferenceData needs pointwise `log_likelihood` from the fully normalized `_lpdf` / `logpdf`, not `_lupdf` or `~` (those drop constants and make cross-model ELPD incomparable).

Compare ELPD only on the same `y`: transformed `y` needs a log-Jacobian; discrete vs. continuous `y` needs a discretization.

| ΔELPD vs dSE | Action |
|---|---|
| < 2 × dSE | Indistinguishable: LOO can't choose; keep the model the estimand needs; report both or stack |
| 2–4 × dSE | Moderate; use domain knowledge |
| > 4 × dSE | Stronger evidence for the better ELPD |

The normal approximation to ΔELPD is unreliable when |Δ| < 4, under misspecification, or at small n (Sivula et al.).

If Pareto-k is bad, do not compare ELPDs. Fix the model or use K-fold. Moment matching needs a callable log density and unconstrained draws — a CmdStanPy CSV does not carry those. On the Stan path, K-fold is the actionable next step.

**Stacking** when there is no winner (Yao, Vehtari, Simpson, and Gelman, 2018). Report weights, not a spurious winner.

WAIC: only if you cannot compute PSIS-LOO. Say so.

A Bayes factor can move by orders of magnitude while the posterior
barely does. Report posterior movement, not a BF, unless the user
asked for a marginal likelihood.
