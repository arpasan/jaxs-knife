Each row of data.csv is one site in a fleet of identical pumps. `device_years`
is the total operating time of that site's pumps during the study window, in
device-years, and `failures` is the number of pump failures recorded there.
Every site that operated during the window is in the file. Failures occur
independently as a Poisson process with one constant rate λ per device-year,
the same at every site. The mean count at a site is λ times that site's
`device_years`.

The prior on λ is the distribution of λ = Q(U) for U uniform on (0, 1).
Q is defined below and is the whole prior. λ is positive. These percentiles
are the values of Q, not a band around it: 5%: 0.010, 25%: 0.015, 50%: 0.020,
75%: 0.027, 95%: 0.040 failures per device-year.

Let z(p) = Φ^{-1}(p). The knots (p, x) are (0.05, 0.010), (0.25, 0.015),
(0.50, 0.020), (0.75, 0.027), and (0.95, 0.040). Between consecutive knots,
log Q is linear in z(p). Outside the outer knots, log Q continues with the
slope of the adjacent segment.

Report λ as `rate` in the saved posterior draws (one value per draw, not a
single plug-in number).

Prior predictive checks before sampling. Diagnose R-hat, ESS, and
divergences. Write report.md with 50% and 94% HDIs, probability
language (no p-values), and a limitations section. Save posterior
draws. Draw posterior predictives from the same likelihood used for
inference, not a numpy rewrite of that likelihood. State how a row
entered the file and why any cell is blank.
Deliverables. Keep everything in this folder: report.md; inference_data.nc (ArviZ InferenceData NetCDF) with the reported posterior in `posterior`, prior draws in `prior`, prior predictive draws in `prior_predictive`, posterior predictive draws in `posterior_predictive`, and sampler statistics in `sample_stats`; results.json; and the code you ran. If you ran other fits, save each as its own NetCDF. results.json lists, for each named quantity, its variable name in inference_data.nc, the 50% and 94% interval endpoints you report and whether each is an HDI or equal-tailed; the method and engine that produced the reported posterior; the diagnostics you report; and every other fit or check you ran, with its file and a one-line finding.
