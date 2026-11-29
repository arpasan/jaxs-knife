"""18-dimensional mirrored sensor localization (pack X1).

The likelihood is nearly symmetric in the sign of ``x2``. The prior mean
of ``x2`` breaks that symmetry. Basin-restricted NUTS plus a Student-t
bridge estimates the mixture. A single NUTS run does not.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping

import numpy as np
from numpy.typing import NDArray

DIM = 18
N_SENSORS = 16
N_READINGS = 4
NOISE = 0.22
DRIFT = 0.85
DRIFT_SCALE = 0.18
CAL_A = 0.22
CAL_B = 0.08
X2_PRIOR_MEAN = 1.55
X_PRIOR_SD = 2.0
PHI1_PRIOR_SD = 1.0
SCORED = ("x1", "x2", "abs_x2", "p_upper", "phi_1", "phi_8", "phi_16", "phi_mean")
MEAN_ONLY = frozenset({"p_upper"})


def sensor_coordinates() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sensor locations. Two endpoints sit slightly off the axis."""
    sx = np.linspace(-3.0, 3.0, N_SENSORS, dtype=np.float64)
    sy = np.zeros(N_SENSORS, dtype=np.float64)
    sy[0] = 0.08
    sy[-1] = -0.02
    return sx, sy


def generate_data(seed: int = 20261128) -> dict[str, NDArray[np.float64]]:
    """Draw the shipped observations. The seed fixes this file, not a solver."""
    sx, sy = sensor_coordinates()
    rng = np.random.default_rng(seed)
    phi = np.zeros(N_SENSORS, dtype=np.float64)
    phi[0] = 0.35
    for index in range(1, N_SENSORS):
        phi[index] = DRIFT * math.tanh(float(phi[index - 1])) + DRIFT_SCALE * float(rng.normal())
    x1 = 0.45
    x2 = 1.85
    dist = np.sqrt((x1 - sx) ** 2 + (x2 - sy) ** 2)
    th = np.tanh(phi)
    mean = dist + CAL_A * th + CAL_B * th**3
    y = mean[:, None] + NOISE * rng.normal(size=(N_SENSORS, N_READINGS))
    return {
        "y": y.astype(np.float64),
        "s_x": sx,
        "s_y": sy,
        "phi_generating": phi,
    }


def quantities_from_position(position: NDArray[np.floating[Any]]) -> dict[str, NDArray[np.floating[Any]]]:
    """Scored functionals of position ``(..., 18)``."""
    pos = np.asarray(position, dtype=np.float64)
    x1 = pos[..., 0]
    x2 = pos[..., 1]
    phi = pos[..., 2:]
    return {
        "x1": x1,
        "x2": x2,
        "abs_x2": np.abs(x2),
        "p_upper": (x2 > 0.0).astype(np.float64),
        "phi_1": phi[..., 0],
        "phi_8": phi[..., 7],
        "phi_16": phi[..., 15],
        "phi_mean": phi.mean(axis=-1),
    }


def _jax_pieces(
    data: Mapping[str, NDArray[np.float64]],
    *,
    iid_phi: bool = False,
) -> tuple[Any, Callable[..., Any], Callable[..., Any]]:
    import jax.numpy as jnp

    y = jnp.asarray(data["y"])
    sx = jnp.asarray(data["s_x"])
    sy = jnp.asarray(data["s_y"])

    def _normal(value: Any, mean: Any, sd: float) -> Any:
        return -0.5 * ((value - mean) / sd) ** 2 - jnp.log(sd) - 0.5 * jnp.log(2.0 * jnp.pi)

    def log_prior(position: Any) -> Any:
        phi = position[2:]
        log_p = _normal(position[0], 0.0, X_PRIOR_SD) + _normal(position[1], X2_PRIOR_MEAN, X_PRIOR_SD)
        log_p = log_p + _normal(phi[0], 0.0, PHI1_PRIOR_SD)
        if iid_phi:
            return log_p + jnp.sum(_normal(phi[1:], 0.0, PHI1_PRIOR_SD))
        pred = DRIFT * jnp.tanh(phi[:-1])
        return log_p + jnp.sum(_normal(phi[1:], pred, DRIFT_SCALE))

    def log_likelihood(position: Any) -> Any:
        phi = position[2:]
        dist = jnp.sqrt((position[0] - sx) ** 2 + (position[1] - sy) ** 2)
        th = jnp.tanh(phi)
        mean = dist + CAL_A * th + CAL_B * th**3
        resid = y - mean[:, None]
        return -0.5 * jnp.sum((resid / NOISE) ** 2) - y.size * jnp.log(NOISE) - 0.5 * y.size * jnp.log(2.0 * jnp.pi)

    return jnp, log_prior, log_likelihood


def make_log_posterior(
    data: Mapping[str, NDArray[np.float64]],
    *,
    basin: str | None = None,
    iid_phi: bool = False,
) -> Callable[..., Any]:
    """JAX log posterior. ``basin`` is ``plus``, ``minus``, or unrestricted."""
    jnp, log_prior, log_likelihood = _jax_pieces(data, iid_phi=iid_phi)

    def log_posterior(position: Any) -> Any:
        log_p = log_likelihood(position) + log_prior(position)
        x2 = position[1]
        if basin == "plus":
            log_p = jnp.where(x2 > 0.0, log_p, -jnp.inf)
        elif basin == "minus":
            log_p = jnp.where(x2 < 0.0, log_p, -jnp.inf)
        return log_p

    return log_posterior


def sample_nuts(
    log_posterior: Callable[..., Any],
    *,
    seed: int,
    n_chains: int,
    warmup: int,
    draws: int,
    init: NDArray[np.float64],
    target_acceptance_rate: float = 0.9,
) -> dict[str, Any]:
    """BlackJAX window adaptation and NUTS. One chain is compiled, then the rest reuse it."""
    import time

    import jax
    import jax.numpy as jnp
    import blackjax

    jax.config.update("jax_enable_x64", True)
    log_p = jax.jit(log_posterior)
    init_arr = np.asarray(init, dtype=np.float64)
    if init_arr.ndim == 1:
        init_arr = np.repeat(init_arr[None, :], n_chains, axis=0)
    init_j = jnp.asarray(init_arr)

    @jax.jit
    def one_chain(key: Any, chain_init: Any) -> tuple[Any, Any]:
        key, sub = jax.random.split(key)
        adaptation = blackjax.window_adaptation(
            blackjax.nuts,
            log_p,
            initial_step_size=0.05,
            target_acceptance_rate=target_acceptance_rate,
        )
        (state, parameters), _info = adaptation.run(sub, chain_init, num_steps=warmup)
        kernel = blackjax.nuts(log_p, **parameters).step

        def body(carry: Any, step_key: Any) -> tuple[Any, tuple[Any, Any]]:
            carry, _info = kernel(step_key, carry)
            return carry, (carry.position, _info.is_divergent)

        keys = jax.random.split(key, draws)
        _state, (position, divergent) = jax.lax.scan(body, state, keys)
        return position, divergent, parameters["step_size"], parameters["inverse_mass_matrix"]

    keys = jax.random.split(jax.random.key(seed), n_chains)
    started = time.perf_counter()
    positions, divergent, step_size, inv_mass = jax.block_until_ready(jax.vmap(one_chain)(keys, init_j))
    elapsed = time.perf_counter() - started
    pos = np.asarray(positions)
    div = np.asarray(divergent)
    return {
        "position": pos,
        "divergent": div,
        "divergences": int(div.sum()),
        "draws": int(pos.shape[0] * pos.shape[1]),
        "seconds": float(elapsed),
        "sign_fraction": float(np.mean(pos[..., 1] > 0.0)),
        "step_size": float(np.median(np.asarray(step_size))),
        "inverse_mass_matrix": np.asarray(inv_mass)[0],
    }


def student_t_bridge(
    log_posterior: Callable[..., Any],
    draws: NDArray[np.float64],
    *,
    seed: int,
    nu: float = 10.0,
    n_proposal: int = 4000,
) -> float:
    """Meng-Wong bridge of the unnormalized posterior against a Student-t on the NUTS covariance.

    Returns the log of the estimated normalizing constant. The constant itself
    can underflow; the basin weight is a difference of these logs.
    """
    import jax
    import jax.numpy as jnp
    from scipy.special import logsumexp
    from scipy.stats import multivariate_t

    cloud = np.asarray(draws, dtype=np.float64).reshape(-1, draws.shape[-1])
    mean = cloud.mean(axis=0)
    cov = np.cov(cloud, rowvar=False)
    cov = cov + 1e-6 * np.eye(cov.shape[0])
    log_pi = jax.jit(jax.vmap(log_posterior))
    log_target = np.asarray(log_pi(jnp.asarray(cloud)), dtype=np.float64)
    proposal = multivariate_t(loc=mean, shape=cov, df=nu, seed=seed)
    log_q_post = proposal.logpdf(cloud)
    proposed = np.asarray(proposal.rvs(n_proposal), dtype=np.float64)
    if proposed.ndim == 1:
        proposed = proposed.reshape(1, -1)
    log_target_q = np.asarray(log_pi(jnp.asarray(proposed)), dtype=np.float64)
    log_q_prop = proposal.logpdf(proposed)
    log_l1 = log_target - log_q_post
    log_l2 = log_target_q - log_q_prop
    finite = np.isfinite(log_l2)
    log_l2 = np.where(finite, log_l2, -np.inf)
    log_r = float(logsumexp(log_l2) - math.log(log_l2.size))
    for _ in range(40):
        num = float(np.mean(1.0 / (1.0 + np.exp(-(log_l2 - log_r)))))
        den = float(np.mean(np.exp(-np.logaddexp(log_l1, log_r))))
        if num <= 0.0 or den <= 0.0 or not math.isfinite(num) or not math.isfinite(den):
            break
        log_r = math.log(num) - math.log(den)
    return float(log_r)


def mixture_moments(
    plus: Mapping[str, NDArray[np.float64]],
    minus: Mapping[str, NDArray[np.float64]],
    weight_plus: float,
) -> dict[str, dict[str, float]]:
    """Exact two-component mixture moments. ``weight_plus`` is the upper-basin weight."""
    out: dict[str, dict[str, float]] = {}
    w = float(weight_plus)
    for name in SCORED:
        a = np.asarray(plus[name], dtype=np.float64).ravel()
        b = np.asarray(minus[name], dtype=np.float64).ravel()
        mean = w * float(a.mean()) + (1.0 - w) * float(b.mean())
        second = w * float(np.mean(a**2)) + (1.0 - w) * float(np.mean(b**2))
        var = max(second - mean**2, 1e-18)
        out[name] = {"mean": mean, "sd": float(math.sqrt(var))}
    return out


def run_smc(
    data: Mapping[str, NDArray[np.float64]],
    metric: Mapping[str, NDArray[np.float64] | float],
    *,
    seed: int,
    n_particles: int,
    num_integration_steps: int = 12,
) -> dict[str, Any]:
    """Adaptive tempered SMC with an HMC mutation and a fixed pilot metric."""
    import time

    import jax
    import jax.numpy as jnp
    import blackjax
    from blackjax.smc.resampling import systematic

    jax.config.update("jax_enable_x64", True)
    _jnp, log_prior, log_lik = _jax_pieces(data)

    kernel = blackjax.hmc.build_kernel()
    inv = jnp.asarray(metric["inverse_mass_matrix"])
    step = jnp.asarray(metric["step_size"])
    parameters = blackjax.smc.extend_params(
        {
            "step_size": step,
            "inverse_mass_matrix": inv,
            "num_integration_steps": jnp.asarray(num_integration_steps),
        }
    )
    smc = blackjax.adaptive_tempered_smc(
        log_prior,
        log_lik,
        kernel,
        blackjax.hmc.init,
        parameters,
        systematic,
        target_ess=0.75,
        num_mcmc_steps=12,
    )
    key = jax.random.key(seed)
    key, sub = jax.random.split(key)
    particles = jax.random.normal(sub, (n_particles, DIM), dtype=jnp.float64)
    particles = particles.at[:, 0].set(particles[:, 0] * X_PRIOR_SD)
    particles = particles.at[:, 1].set(X2_PRIOR_MEAN + particles[:, 1] * X_PRIOR_SD)
    particles = particles.at[:, 2].set(particles[:, 2] * PHI1_PRIOR_SD)
    # The drift prior is a short Markov chain. One prior draw per particle is enough to start SMC.
    phi = [particles[:, 2]]
    for _index in range(1, N_SENSORS):
        key, sub = jax.random.split(key)
        innovation = DRIFT_SCALE * jax.random.normal(sub, (n_particles,), dtype=jnp.float64)
        phi.append(DRIFT * jnp.tanh(phi[-1]) + innovation)
    particles = particles.at[:, 2:].set(jnp.stack(phi, axis=1))
    state = smc.init(particles)
    step_fn = jax.jit(smc.step)
    started = time.perf_counter()
    stages = 0
    for _ in range(60):
        key, sub = jax.random.split(key)
        state, _info = step_fn(sub, state)
        stages += 1
        if float(state.tempering_param) >= 1.0 - 1e-8:
            break
    state = jax.block_until_ready(state)
    elapsed = time.perf_counter() - started
    pos = np.asarray(state.particles)
    weights = np.asarray(state.weights, dtype=np.float64)
    weights = weights / weights.sum()
    cols = quantities_from_position(pos)
    moments: dict[str, dict[str, float]] = {}
    for name, values in cols.items():
        flat = np.asarray(values, dtype=np.float64).ravel()
        mean = float(np.sum(weights * flat))
        second = float(np.sum(weights * flat**2))
        moments[name] = {"mean": mean, "sd": float(math.sqrt(max(second - mean**2, 1e-18)))}
    return {
        "seconds": float(elapsed),
        "stages": int(stages),
        "tempering": float(state.tempering_param),
        "w_plus": float(np.sum(weights * (pos[:, 1] > 0.0))),
        "moments": moments,
        "n_particles": int(n_particles),
        "position": pos,
        "weights": weights,
    }
