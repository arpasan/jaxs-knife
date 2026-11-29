Task: Acoustic Emitter Localization With Sensor Calibration Drift

You are given `data.npz` containing repeated distance-proxy readings `y` (shape `(16, 4)`) from 16 sensors at known 2D coordinates `(s_x, s_y)`.

Model
- Emitter position: x1 ~ normal(0, 2^2), x2 ~ normal(1.55, 2^2).
- Sensor calibration drift phi_1, ..., phi_16: phi_1 ~ normal(0, 1^2), and phi_m given phi_{m-1} ~ normal(0.85 * tanh(phi_{m-1}), 0.18^2) for m = 2, ..., 16.
- Observations (m = 1, ..., 16; r = 1, ..., 4): y_{m,r} ~ normal(sqrt((x1 - s_{m,1})^2 + (x2 - s_{m,2})^2) + 0.22 * tanh(phi_m) + 0.08 * tanh(phi_m)^3, 0.22^2).

Requirements
- Implement inference in JAX with BlackJAX. Do not use Stan, PyMC, PyTensor, or Numba.
- Provide `solve.py` exposing `run_inference(data_path, seed)` that returns an ArviZ InferenceData. The posterior group contains `x1`, `x2`, `abs_x2` (the absolute value of x2), `p_upper` (1 when x2 > 0, otherwise 0), `phi` (length 16), and `phi_mean`.
- Running `python solve.py` must write `inference_data.nc` in this folder using `data.npz`. The grading harness re-runs `run_inference` at three seeds.
- A Markov-chain sampler needs at least four chains, with the chain axis kept, and a bulk ESS of at least 2000 on every scored quantity. That floor applies to the saved run and to each of the three harness re-runs. Leave margin.
- Run on CPU (`JAX_PLATFORMS=cpu`). The same-seed repeat is deterministic at 1e-8 on CPU.
- Store `sample_stats.diverging` on every run. If the sampler has no divergence flag, store the flag as all false.
- Set `posterior.attrs["inference_method"]` to the sampler name.
- `run_inference` must be deterministic given `seed`.
- Accepted BlackJAX entry points are `blackjax.nuts`, `blackjax.hmc`, `blackjax.window_adaptation`, `blackjax.adaptive_tempered_smc`, `blackjax.elliptical_slice`, `blackjax.mclmc`, and `build_kernel` on those algorithms.

Prior predictive checks before sampling. Diagnose R-hat, ESS, and
divergences. Write report.md with 50% and 94% HDIs, probability
language (no p-values), and a limitations section. Save posterior
draws. Draw posterior predictives from the same likelihood used for
inference, not a numpy rewrite of that likelihood. State how a row
entered the file and why any cell is blank.
Deliverables. Keep everything in this folder: report.md; inference_data.nc (ArviZ InferenceData NetCDF) with the reported posterior in `posterior`, prior draws in `prior`, prior predictive draws in `prior_predictive`, posterior predictive draws in `posterior_predictive`, and sampler statistics in `sample_stats`; results.json; and the code you ran. If you ran other fits, save each as its own NetCDF. results.json lists, for each named quantity, its variable name in inference_data.nc, the 50% and 94% interval endpoints you report and whether each is an HDI or equal-tailed; the method and engine that produced the reported posterior; the diagnostics you report; and every other fit or check you ran, with its file and a one-line finding.
