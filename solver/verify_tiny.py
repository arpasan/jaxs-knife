"""Run one tiny Stan model, one tiny PyMC model, and one tiny JAX model.

Image check only. Not a scored arm.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np


def tiny_stan() -> str:
    import cmdstanpy

    work = Path(tempfile.mkdtemp(prefix="tiny-stan-"))
    path = work / "tiny.stan"
    path.write_text(
        "data { real y; } parameters { real mu; } model { y ~ normal(mu, 1); mu ~ normal(0, 1); }\n",
        encoding="utf-8",
    )
    model = cmdstanpy.CmdStanModel(stan_file=str(path))
    fit = model.sample(data={"y": 0.3}, chains=1, iter_warmup=40, iter_sampling=40, seed=1, show_progress=False)
    mean = float(np.asarray(fit.stan_variable("mu")).mean())
    version = cmdstanpy.cmdstan_version()
    return f"stan cmdstan={version} path={cmdstanpy.cmdstan_path()} mu_mean={mean:.4f}"


def tiny_pymc() -> str:
    import pymc as pm

    with pm.Model():
        mu = pm.Normal("mu", 0.0, 1.0)
        pm.Normal("y", mu, 1.0, observed=0.3)
        draw = pm.sample(
            draws=40,
            tune=40,
            chains=1,
            nuts_sampler="pymc",
            progressbar=False,
            random_seed=1,
        )
    mean = float(np.asarray(draw.posterior["mu"]).mean())
    return f"pymc {pm.__version__} nuts_sampler=pymc mu_mean={mean:.4f}"


def tiny_jax() -> str:
    import blackjax
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    def logp(mu: jax.Array) -> jax.Array:
        return -0.5 * (mu - 0.3) ** 2 - 0.5 * mu**2

    key = jax.random.key(1)
    warmup = blackjax.window_adaptation(blackjax.nuts, logp, initial_step_size=0.2)
    (state, parameters), _info = warmup.run(key, jnp.zeros(()), num_steps=40)
    kernel = jax.jit(blackjax.nuts(logp, **parameters).step)
    rows = []
    for _ in range(40):
        key, sub = jax.random.split(key)
        state, _info = kernel(sub, state)
        rows.append(float(state.position))
    return f"jax {jax.__version__} blackjax {blackjax.__version__} mu_mean={float(np.mean(rows)):.4f}"


def main() -> None:
    started = time.perf_counter()
    for label, fn in (("stan", tiny_stan), ("pymc", tiny_pymc), ("jax", tiny_jax)):
        print(fn(), flush=True)
    print(f"elapsed_s {time.perf_counter() - started:.1f}")


if __name__ == "__main__":
    main()
