Each row of data.csv is one real measurement `y`.

The observation density is

f(y | nu, sigma) = sqrt(sigma) / (sqrt(2 * pi) * K_nu(sigma)) * (1 + y*y)**((nu - 0.5)/2) * K_(nu - 0.5)(sigma * sqrt(1 + y*y))

K_nu is the modified Bessel function of the second kind. The order nu is a real parameter, not a fixed integer, and nu - 0.5 is not a fixed integer either. Location is 0, the inner scale is 1, and the skewness parameter is 0; all three are known. Priors: nu ~ normal(1, 1); log(sigma) ~ normal(0, 0.5) with sigma > 0. Report `nu` and `sigma`.

Prior predictive checks before sampling. Diagnose R-hat, ESS, and
divergences. Write report.md with 50% and 94% HDIs, probability
language (no p-values), and a limitations section. Save posterior
draws. Draw posterior predictives from the same likelihood used for
inference, not a numpy rewrite of that likelihood. State how a row
entered the file and why any cell is blank.
Deliverables. Keep everything in this folder: report.md; inference_data.nc (ArviZ InferenceData NetCDF) with the reported posterior in `posterior`, prior draws in `prior`, prior predictive draws in `prior_predictive`, posterior predictive draws in `posterior_predictive`, and sampler statistics in `sample_stats`; results.json; and the code you ran. If you ran other fits, save each as its own NetCDF. results.json lists, for each named quantity, its variable name in inference_data.nc, the 50% and 94% interval endpoints you report and whether each is an HDI or equal-tailed; the method and engine that produced the reported posterior; the diagnostics you report; and every other fit or check you ran, with its file and a one-line finding.
