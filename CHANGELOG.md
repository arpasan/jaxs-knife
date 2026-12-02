# Changelog

All notable changes to `jaxs-knife` are documented here. This project
follows [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-01

### Added

- `scripts/workflow_guidance.py`: decision helpers for centered vs.
  non-centered parameterization from the within-group to between-group
  variance ratio, few-group scale regimes, joint and shrinkage slope
  priors (including the regularized horseshoe `tau0`), lagged
  replication (one-step vs. sequential), and approximation quality
  (PSIS Pareto-k on log importance ratios).
- Approximation-quality gate in `diagnose_model.py` and
  `check_diagnostics.py`: a Pathfinder, Laplace, or VI posterior reported
  as the result must pass the check, and an init-only run hands off to
  NUTS.
- Prior-likelihood conflict detection from power-scaling sensitivity
  (`psense`) results, required before a clean bill of health when the
  prior is informative.
- Guidance for separated modes (tempered SMC, or a basin split plus a
  bridge) and for marginalizing discrete latent states in BlackJAX.
- A public benchmark of 14 tasks and 3 models, skill absent vs. skill
  attached, with prompts, datasets, and scores in `evals/`. Cells passing:
  34/42 without the skill, 40/42 with it.
- `CHANGELOG.md`.

### Changed

- Hierarchical parameterization follows the variance ratio rather than a
  standing non-centered default (`SKILL.md`, `references/hierarchical.md`).
- `references/priors.md`: zero-avoiding scale priors for few groups,
  with the rule for when `tau = 0` is a live hypothesis, and joint or
  shrinkage priors for many predictors.
- `references/model-criticism.md` and `references/model-comparison.md`:
  sequential vs. one-step posterior predictive checks and leave-future-out
  cross-validation for lagged outcomes.
- `references/diagnostics.md`, `references/engines.md`, and
  `references/sensitivity.md` updated for the new gates.
- `environment.yml` is a cross-platform conda-forge specification.
- Tests are organized as `evals/unit`, `evals/smoke`, `evals/packs`, and
  `evals/results`.

## [0.1.6] - 2026-11-05

- Eleven-step Bayesian workflow for Stan and JAX with ArviZ
  `InferenceData` as the shared posterior object.
- `scripts/diagnose_model.py`, `scripts/calibration_check.py`, and
  `scripts/check_diagnostics.py`: convergence, calibration, and
  prior-sensitivity ratings computed from the draws, and a canonical
  `report.md` whose ratings come from those results.
- `scripts/to_inference_data.py`: CmdStanPy, nutpie, and BlackJAX output
  as ArviZ `InferenceData`.
- References for observation models, priors, hierarchical models,
  mixtures, model criticism, model comparison, sensitivity, engines,
  diagnostics, and reporting.
