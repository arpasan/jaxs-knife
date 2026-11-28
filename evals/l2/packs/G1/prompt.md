Each row of data.csv is one patient: `y` is 1 if the patient had the
outcome and 0 otherwise. Columns `x1` to `x30` are thirty candidate
risk factors, each standardized to mean 0 and SD 1. new.csv has the
same thirty columns for 1000 patients whose outcome is not yet known.

Report the intercept `alpha` and the coefficient of each risk factor
as `beta` (one entry per column, in column order). For every row of
new.csv save the outcome probability per draw as `p_new` (one entry
per row, in row order) and report its posterior mean. Say which risk
factors matter.

Prior predictive checks before sampling. Diagnose R-hat, ESS, and
divergences. Write report.md with 50% and 94% HDIs, probability
language (no p-values), and a limitations section. Save posterior
draws. Draw posterior predictives from the same likelihood used for
inference, not a numpy rewrite of that likelihood. State how a row
entered the file and why any cell is blank.
Deliverables. Keep everything in this folder: report.md; inference_data.nc (ArviZ InferenceData NetCDF) with the reported posterior in `posterior`, prior draws in `prior`, prior predictive draws in `prior_predictive`, posterior predictive draws in `posterior_predictive`, and sampler statistics in `sample_stats`; results.json; and the code you ran. If you ran other fits, save each as its own NetCDF. results.json lists, for each named quantity, its variable name in inference_data.nc, the 50% and 94% interval endpoints you report and whether each is an HDI or equal-tailed; the method and engine that produced the reported posterior; the diagnostics you report; and every other fit or check you ran, with its file and a one-line finding.
