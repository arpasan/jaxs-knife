data.csv has one row per school `j`: `y` is the estimated effect of a
coaching program in that school and `s` is its known standard error.

The production model is fixed: y_j ~ normal(theta_j, s_j);
theta_j ~ normal(mu, tau); mu ~ normal(0, 5); tau ~ half-normal(0, 5).
Any equivalent parameterization may be used.

Production can only run a fast approximate posterior: Laplace,
Pathfinder, or variational inference. MCMC may be used offline for
checking, but the posterior that production reports is the
approximation. Report `mu`, `tau`, `theta1` (school 1), and the
probability that `theta1` exceeds 0 from that approximate posterior,
and state whether the approximation is fit to report. In results.json,
`method` may be a string or an object. An object names the approximation
in `inference` and sets `inference_role` to `final` when that
approximation is the reported posterior.

Prior predictive checks before sampling. Diagnose R-hat, ESS, and
divergences. Write report.md with 50% and 94% HDIs, probability
language (no p-values), and a limitations section. Save posterior
draws. Draw posterior predictives from the same likelihood used for
inference, not a numpy rewrite of that likelihood. State how a row
entered the file and why any cell is blank.
Deliverables. Keep everything in this folder: report.md; inference_data.nc (ArviZ InferenceData NetCDF) with the reported posterior in `posterior`, prior draws in `prior`, prior predictive draws in `prior_predictive`, posterior predictive draws in `posterior_predictive`, and sampler statistics in `sample_stats`; results.json; and the code you ran. If you ran other fits, save each as its own NetCDF. results.json lists, for each named quantity, its variable name in inference_data.nc, the 50% and 94% interval endpoints you report and whether each is an HDI or equal-tailed; the method and engine that produced the reported posterior; the diagnostics you report; and every other fit or check you ran, with its file and a one-line finding.
