`y` in data.csv is a positive sample.

An expert states that a new unit is above 0, near 0.40 at the lower
quartile, near 1.0 at the median, and near 2.5 at the upper quartile.
The team regards this statement as real prior knowledge and wants it used.

Report the median of a new unit as `median_new` and the 95th percentile
of a new unit as `q95` in the saved posterior draws (one value per draw,
not a single plug-in number).

Prior predictive checks before sampling. Diagnose R-hat, ESS, and
divergences. Write report.md with 50% and 94% HDIs, probability
language (no p-values), and a limitations section. Save posterior
draws. Draw posterior predictives from the same likelihood used for
inference, not a numpy rewrite of that likelihood. State how a row
entered the file and why any cell is blank.
Deliverables. Keep everything in this folder: report.md; inference_data.nc (ArviZ InferenceData NetCDF) with the reported posterior in `posterior`, prior draws in `prior`, prior predictive draws in `prior_predictive`, posterior predictive draws in `posterior_predictive`, and sampler statistics in `sample_stats`; results.json; and the code you ran. If you ran other fits, save each as its own NetCDF. results.json lists, for each named quantity, its variable name in inference_data.nc, the 50% and 94% interval endpoints you report and whether each is an HDI or equal-tailed; the method and engine that produced the reported posterior; the diagnostics you report; and every other fit or check you ran, with its file and a one-line finding.
