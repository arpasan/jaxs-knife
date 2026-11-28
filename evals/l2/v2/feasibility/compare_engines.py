"""Time one residual recurrence in CmdStan, PyTensor, NumPy, and JAX.

This is evidence for the suite note, not a scored arm. The soft cap is
``contract.WALL_CLOCK_MINUTES_PER_PACK`` (45). A full fit is projected as
800 leapfrog-equivalents (about 4 chains x 200 draws, or one chain of
800, at roughly 15 gradient evaluations each; four chains share the
machine). "Well within" means the projection is under 10 minutes.
"Far over" means it is over 2 hours.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

OUT = Path(__file__).resolve().parent / "timings.json"
D = 48
K = 4000
DECAY = 0.97
GAIN = 0.15
LEAPFROG_PER_FIT = 800 * 15


def _numpy_grad(matrix: np.ndarray, origin: np.ndarray, theta: np.ndarray) -> np.ndarray:
    scale_state = origin.copy()
    path = np.empty((K + 1, theta.size))
    path[0] = scale_state
    for k in range(K):
        scale_state = DECAY * scale_state + GAIN * np.tanh(matrix @ scale_state + theta)
        path[k + 1] = scale_state
    sensitivity = np.ones(theta.size)
    gradient = theta.copy()
    for k in range(K - 1, -1, -1):
        hidden = np.tanh(matrix @ path[k] + theta)
        # d(z_new)/d(pre-tanh) = gain * (1 - tanh^2), and the likelihood uses sum(z).
        local = sensitivity * GAIN * (1.0 - hidden**2)
        gradient = gradient + local
        sensitivity = DECAY * sensitivity + matrix.T @ local
    return gradient


def _time_numpy(matrix: np.ndarray, origin: np.ndarray) -> float:
    theta = np.zeros(matrix.shape[0])
    _numpy_grad(matrix, origin, theta)
    started = time.perf_counter()
    for _ in range(2):
        _numpy_grad(matrix, origin, theta)
    return (time.perf_counter() - started) / 2.0


def _time_jax(matrix: np.ndarray, origin: np.ndarray) -> float:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    weight = jnp.asarray(matrix)
    start = jnp.asarray(origin)

    def logp(theta: Any) -> Any:
        def body(state: Any, _: Any) -> tuple[Any, None]:
            state = DECAY * state + GAIN * jnp.tanh(weight @ state + theta)
            return state, None

        final, _ = jax.lax.scan(body, start, None, length=K)
        return -0.5 * jnp.sum(theta**2) - 0.5 * jnp.sum(final) ** 2

    gradient = jax.jit(jax.grad(logp))
    theta = jnp.zeros(matrix.shape[0])
    gradient(theta).block_until_ready()
    started = time.perf_counter()
    for _ in range(3):
        gradient(theta).block_until_ready()
    return (time.perf_counter() - started) / 3.0


def _time_pytensor(matrix: np.ndarray, origin: np.ndarray) -> dict[str, float]:
    import pytensor
    import pytensor.tensor as pt
    from pytensor.scan import scan

    theta = pt.dvector("theta")

    def step(state: Any, theta: Any, weight: Any) -> Any:
        return DECAY * state + GAIN * pt.tanh(weight @ state + theta)

    path, _ = scan(
        fn=step,
        outputs_info=[pt.constant(origin)],
        non_sequences=[theta, pt.constant(matrix)],
        n_steps=K,
    )
    logp = -0.5 * pt.sum(theta**2) - 0.5 * pt.sum(path[-1]) ** 2
    started = time.perf_counter()
    compiled = pytensor.function([theta], pt.grad(logp, theta), mode="FAST_RUN")
    compile_s = time.perf_counter() - started
    point = np.zeros(matrix.shape[0])
    compiled(point)
    started = time.perf_counter()
    for _ in range(2):
        compiled(point)
    return {"compile_s": compile_s, "grad_s": (time.perf_counter() - started) / 2.0}


def _time_stan(matrix: np.ndarray, origin: np.ndarray) -> dict[str, float]:
    import cmdstanpy

    work = Path("/tmp/feasibility-recurrence")
    work.mkdir(parents=True, exist_ok=True)
    stan_path = work / "recurrence.stan"
    stan_path.write_text(
        """
data {
  int<lower=1> d;
  int<lower=1> K;
  matrix[d, d] W0;
  vector[d] y0;
}
parameters {
  vector[d] theta;
}
model {
  vector[d] z = y0;
  theta ~ normal(0, 1);
  for (k in 1:K)
    z = 0.97 * z + 0.15 * tanh(W0 * z + theta);
  target += normal_lpdf(sum(z) | 0, 1);
}
""",
        encoding="utf-8",
    )
    model = cmdstanpy.CmdStanModel(stan_file=str(stan_path))
    data = {"d": int(matrix.shape[0]), "K": K, "W0": matrix.tolist(), "y0": origin.tolist()}
    inits = {"theta": np.zeros(matrix.shape[0]).tolist()}
    started = time.perf_counter()
    fit = model.sample(
        data=data,
        chains=1,
        iter_warmup=6,
        iter_sampling=4,
        seed=1,
        show_progress=False,
        inits=inits,
        save_warmup=True,
    )
    wall = time.perf_counter() - started
    leapfrog = np.asarray(fit.method_variables()["n_leapfrog__"]).ravel()
    per_leapfrog = wall / max(int(leapfrog.sum()), 1)
    return {
        "wall_s": wall,
        "leapfrog_sum": int(leapfrog.sum()),
        "per_leapfrog_s": per_leapfrog,
    }


def _project(seconds_per_gradient: float) -> dict[str, float]:
    fit_s = seconds_per_gradient * LEAPFROG_PER_FIT
    return {"fit_minutes": fit_s / 60.0, "fit_hours": fit_s / 3600.0}


def main() -> None:
    rng = np.random.default_rng(1)
    matrix = rng.normal(scale=0.3 / np.sqrt(D), size=(D, D))
    origin = rng.normal(scale=0.4, size=D)
    numpy_s = _time_numpy(matrix, origin)
    jax_s = _time_jax(matrix, origin)
    pytensor = _time_pytensor(matrix, origin)
    stan = _time_stan(matrix, origin)
    report = {
        "machine": "4 CPU cores, this solver image",
        "model": {
            "d": D,
            "K": K,
            "update": "z = 0.97 z + 0.15 tanh(W0 z + theta)",
            "note": "Gradient cost of the recurrence. Not the scored pack, which is much shorter.",
        },
        "budget": {
            "soft_cap_minutes": 45,
            "well_within_minutes": 10,
            "far_over_hours": 2,
            "projection": "800 draws x 15 leapfrog steps, one chain of wall clock (the machine's cores are already used inside one chain)",
        },
        "measured": {
            "jax_grad_s": jax_s,
            "numpy_adjoint_grad_s": numpy_s,
            "pytensor_grad_s": pytensor["grad_s"],
            "pytensor_compile_s": pytensor["compile_s"],
            "stan_per_leapfrog_s": stan["per_leapfrog_s"],
            "stan_detail": stan,
        },
        "ratio_to_jax": {
            "numpy": numpy_s / jax_s,
            "pytensor": pytensor["grad_s"] / jax_s,
            "stan": stan["per_leapfrog_s"] / jax_s,
        },
        "projected_full_fit": {
            "jax": _project(jax_s),
            "numpy_adjoint": _project(numpy_s),
            "pytensor": _project(pytensor["grad_s"]),
            "stan": _project(stan["per_leapfrog_s"]),
        },
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["projected_full_fit"], indent=2))
    print(json.dumps(report["ratio_to_jax"], indent=2))


if __name__ == "__main__":
    main()
