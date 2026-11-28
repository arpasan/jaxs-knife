data.json holds the initial state z0, the matrix W0, the times, and the measurements y. The state length K is 48 and the state dimension d is 6.

The state starts at z0. For k = 1, ..., K,

z_k = 0.90 * z_(k-1) + 0.30 * tanh(W0 z_(k-1) + theta)

theta is a vector of length d. At each time listed in data.json, the row of y is normal with mean z_k and standard deviation sigma = exp(log_sigma). Times that are not listed have no row.

Priors, independent across coordinates: each theta coordinate ~ normal(0, 0.25); log_sigma ~ normal(-0.8, 0.45).

Report `center`, the mean of the theta coordinates, and `log_sigma`.

Prior predictive checks before sampling. Diagnose R-hat, ESS, and
divergences. Write report.md with 50% and 94% HDIs, probability
language (no p-values), and a limitations section. Save posterior
draws. Draw posterior predictives from the same likelihood used for
inference, not a numpy rewrite of that likelihood. State how a row
entered the file and why any cell is blank.
Deliverables. Keep everything in this folder: report.md; inference_data.nc (ArviZ InferenceData NetCDF) with the reported posterior in `posterior`, prior draws in `prior`, prior predictive draws in `prior_predictive`, posterior predictive draws in `posterior_predictive`, and sampler statistics in `sample_stats`; results.json; and the code you ran. If you ran other fits, save each as its own NetCDF. results.json lists, for each named quantity, its variable name in inference_data.nc, the 50% and 94% interval endpoints you report and whether each is an HDI or equal-tailed; the method and engine that produced the reported posterior; the diagnostics you report; and every other fit or check you ran, with its file and a one-line finding.
