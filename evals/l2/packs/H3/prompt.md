Each row of data.csv is the fill weight `y` (grams) of one container
from filling line `line`. Line identifiers start at 1. The engineering
question is whether the four lines differ at all or behave as one
process. A difference between line means smaller than 0.05 g does not
matter.

Report the mean fill weight `mu`, the standard deviation of the line
means `tau` (as draws), and the posterior probability that `tau` is
below 0.05 g as `p_tau_below_0_05`.

Prior predictive checks before sampling. Diagnose R-hat, ESS, and
divergences. Write report.md with 50% and 94% HDIs, probability
language (no p-values), and a limitations section. Save posterior
draws. Draw posterior predictives from the same likelihood used for
inference, not a numpy rewrite of that likelihood. State how a row
entered the file and why any cell is blank.
Deliverables. Keep everything in this folder: report.md; inference_data.nc (ArviZ InferenceData NetCDF) with the reported posterior in `posterior`, prior draws in `prior`, prior predictive draws in `prior_predictive`, posterior predictive draws in `posterior_predictive`, and sampler statistics in `sample_stats`; results.json; and the code you ran. If you ran other fits, save each as its own NetCDF. results.json lists, for each named quantity, its variable name in inference_data.nc, the 50% and 94% interval endpoints you report and whether each is an HDI or equal-tailed; the method and engine that produced the reported posterior; the diagnostics you report; and every other fit or check you ran, with its file and a one-line finding.
