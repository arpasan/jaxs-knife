Task: 3-State Regime-Switching AR(1) Time Series

You are given `data.npz` containing a univariate time series `y` of length 240 from a 3-state hidden Markov model. Within a regime the series is an AR(1).

Model
- Ordered regime means mu_0 < mu_1 < mu_2. Each mean has an independent normal(0, 2.5^2) prior, restricted to that order.
- Shared AR(1) coefficient phi ~ normal(0, 0.5^2), restricted to (-1, 1).
- Regime scales sigma_k > 0 with log(sigma_k) ~ normal(log(0.7), 0.6) for k = 0, 1, 2.
- Transition rows P_{k,.} ~ Dirichlet(alpha_k) with alpha_{k,k} = 6 and alpha_{k,j} = 1 when j is not k.
- Discrete latent states: z_0 ~ categorical(1/3, 1/3, 1/3), and z_t given z_{t-1} ~ categorical(P_{z_{t-1},.}).
- Observations: y_0 given z_0 ~ normal(mu_{z_0}, sigma_{z_0}^2). For t = 1, ..., 239, y_t given y_{t-1} and z_t ~ normal(mu_{z_t} + phi * (y_{t-1} - mu_{z_t}), sigma_{z_t}^2).

Requirements
- Implement inference in JAX with BlackJAX. Do not use Stan, PyMC, PyTensor, or Numba.
- Provide `solve.py` exposing `run_inference(data_path, seed)` that returns an ArviZ InferenceData. The posterior group contains `mu_0`, `mu_1`, `mu_2`, `phi`, `sigma_0`, `sigma_1`, `sigma_2`, `p_stay_0`, `p_stay_1`, and `p_stay_2` (the diagonal entries P_{0,0}, P_{1,1}, P_{2,2}).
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
