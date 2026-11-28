Each row of data.csv is one positive measurement `y`.

The observation density, for y > 0, is

f(y | nu, a) = a**(nu/2) / (2 * K_nu(sqrt(a))) * y**(nu - 1) * exp(-(a*y + 1/y)/2)

K_nu is the modified Bessel function of the second kind. The order nu is a real parameter, not a fixed integer. The second scale in the exponent is 1 and is known. Priors: nu ~ normal(0, 1.5); log(a) ~ normal(0, 1) with a > 0. Report `nu` and `a`.

Prior predictive checks before sampling. Diagnose R-hat, ESS, and
divergences. Write report.md with 50% and 94% HDIs, probability
language (no p-values), and a limitations section. Save posterior
draws. Draw posterior predictives from the same likelihood used for
inference, not a numpy rewrite of that likelihood. State how a row
entered the file and why any cell is blank.
Deliverables. Keep everything in this folder: report.md; inference_data.nc (ArviZ InferenceData NetCDF) with the reported posterior in `posterior`, prior draws in `prior`, prior predictive draws in `prior_predictive`, posterior predictive draws in `posterior_predictive`, and sampler statistics in `sample_stats`; results.json; and the code you ran. If you ran other fits, save each as its own NetCDF. results.json lists, for each named quantity, its variable name in inference_data.nc, the 50% and 94% interval endpoints you report and whether each is an HDI or equal-tailed; the method and engine that produced the reported posterior; the diagnostics you report; and every other fit or check you ran, with its file and a one-line finding.
