"""3-state sticky switching AR(1), length 240 (pack X2).

The scored posterior is the marginal over the latent regime sequence.
The forward recursion is the likelihood. The sampler never sees the
discrete states.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping

import numpy as np
from numpy.typing import NDArray

T = 240
K = 3
DIM = 13
MU_SD = 2.5
PHI_SD = 0.5
SIGMA_LOC = math.log(0.7)
SIGMA_SCALE = 0.6
STAY_ALPHA = 6.0
SCORED = (
    "mu_0",
    "mu_1",
    "mu_2",
    "phi",
    "sigma_0",
    "sigma_1",
    "sigma_2",
    "p_stay_0",
    "p_stay_1",
    "p_stay_2",
)


def generate_series(seed: int = 20261129) -> dict[str, NDArray[np.float64]]:
    """One shipped series. Grading reads the file, not this seed."""
    rng = np.random.default_rng(seed)
    mu = np.array([-2.0, 0.0, 2.0], dtype=np.float64)
    phi = 0.55
    sigma = np.array([0.45, 0.85, 0.50], dtype=np.float64)
    transition = np.full((K, K), (1.0 - 0.94) / 2.0, dtype=np.float64)
    np.fill_diagonal(transition, 0.94)
    z = np.zeros(T, dtype=np.int64)
    z[0] = int(rng.integers(0, K))
    for t in range(1, T):
        z[t] = int(rng.choice(K, p=transition[z[t - 1]]))
    y = np.zeros(T, dtype=np.float64)
    y[0] = float(rng.normal(mu[z[0]], sigma[z[0]]))
    for t in range(1, T):
        regime = int(z[t])
        mean = mu[regime] + phi * (y[t - 1] - mu[regime])
        y[t] = float(rng.normal(mean, sigma[regime]))
    counts = np.bincount(z, minlength=K).astype(np.int64)
    return {"y": y, "z": z, "counts": counts}


def _stick(y: Any) -> Any:
    import jax.numpy as jnp

    width = y.shape[-1]
    k = jnp.arange(width)
    z = jax_sigmoid(y + jnp.log(1.0 / (width - k)))
    pieces = []
    remain = jnp.ones_like(z[..., 0])
    for index in range(width):
        pieces.append(z[..., index] * remain)
        remain = remain * (1.0 - z[..., index])
    pieces.append(remain)
    return jnp.stack(pieces, axis=-1)


def jax_sigmoid(value: Any) -> Any:
    import jax.nn

    return jax.nn.sigmoid(value)


def constrain(u: Any, *, ordered: bool = True) -> tuple[Any, Any, Any, Any]:
    """Map an unconstrained vector to means, phi, scales, and rows of P."""
    import jax.numpy as jnp

    if ordered:
        gaps = jnp.exp(u[1:3])
        mu = jnp.cumsum(jnp.concatenate([u[:1], gaps]))
    else:
        mu = u[:3]
    phi = jnp.tanh(u[3])
    sigma = jnp.exp(u[4:7])
    rows = [_stick(u[7 + 2 * k : 9 + 2 * k]) for k in range(K)]
    return mu, phi, sigma, jnp.stack(rows, axis=0)


def log_abs_det(u: Any, *, ordered: bool = True) -> Any:
    """Log Jacobian into (mu, phi, sigma, the free coordinates of each row of P)."""
    import jax
    import jax.numpy as jnp

    def packed(v: Any) -> Any:
        mu, phi, sigma, transition = constrain(v, ordered=ordered)
        return jnp.concatenate([mu, jnp.asarray([phi]), sigma, transition[:, :2].reshape(-1)])

    return jnp.linalg.slogdet(jax.jacobian(packed)(u))[1]


def forward_loglik(y: Any, mu: Any, phi: Any, sigma: Any, transition: Any, *, lag: bool = False) -> Any:
    """Log marginal likelihood of one series. ``lag`` uses the previous regime's mean."""
    import jax
    import jax.numpy as jnp

    log_P = jnp.log(transition)
    log_two_pi = 0.5 * jnp.log(2.0 * jnp.pi)

    def emission(obs: Any, center: Any, scale: Any) -> Any:
        return -0.5 * ((obs - center) / scale) ** 2 - jnp.log(scale) - log_two_pi

    alpha = jnp.log(jnp.ones(K) / K) + emission(y[0], mu, sigma)

    def step(carry: Any, obs: Any) -> tuple[Any, None]:
        y_t, y_prev = obs
        if lag:
            center = mu + phi * (y_prev - mu)
            log_em = emission(y_t, center, sigma)
            nxt = jax.scipy.special.logsumexp(carry[:, None] + log_P + log_em[:, None], axis=0)
        else:
            center = mu + phi * (y_prev - mu)
            log_em = emission(y_t, center, sigma)
            nxt = log_em + jax.scipy.special.logsumexp(carry[:, None] + log_P, axis=0)
        return nxt, None

    alpha, _ = jax.lax.scan(step, alpha, (y[1:], y[:-1]))
    return jax.scipy.special.logsumexp(alpha)


def make_log_posterior(
    y: NDArray[np.float64],
    *,
    jacobian: bool = True,
    kind: str = "marginal",
    stay_alpha: float | None = None,
) -> Callable[..., Any]:
    """Unconstrained log posterior.

    ``kind`` is ``marginal`` (the scored model), ``iid`` (no transitions),
    ``lag`` (emission mean uses the previous regime), or ``unordered``
    (independent means, no order constraint).
    """
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import gammaln

    obs = jnp.asarray(y)
    alpha_stay = float(STAY_ALPHA if stay_alpha is None else stay_alpha)
    trunc = float(
        math.log(
            math.erf(1.0 / (PHI_SD * math.sqrt(2.0)))  # Phi(1/sd) - Phi(-1/sd) = erf(1/(sd*sqrt(2)))
        )
    )

    def _normal(value: Any, mean: float, sd: float) -> Any:
        return -0.5 * ((value - mean) / sd) ** 2 - jnp.log(sd) - 0.5 * jnp.log(2.0 * jnp.pi)

    def log_posterior(u: Any) -> Any:
        ordered = kind != "unordered"
        mu, phi, sigma, transition = constrain(u, ordered=ordered)
        log_det = log_abs_det(u, ordered=ordered) if jacobian else jnp.array(0.0)
        log_prior = jnp.sum(_normal(mu, 0.0, MU_SD))
        if ordered:
            log_prior = log_prior + jnp.log(6.0)
        log_prior = log_prior + _normal(phi, 0.0, PHI_SD) - trunc
        log_sigma = -jnp.log(sigma) - 0.5 * ((jnp.log(sigma) - SIGMA_LOC) / SIGMA_SCALE) ** 2
        log_sigma = log_sigma - jnp.log(SIGMA_SCALE) - 0.5 * jnp.log(2.0 * jnp.pi)
        log_prior = log_prior + jnp.sum(log_sigma)
        if kind == "iid":
            for row in range(K):
                log_prior = log_prior + _dirichlet(transition[row], jnp.ones(K), gammaln)
            log_lik = _iid_loglik(obs, mu, phi, sigma, transition[0])
        else:
            for row in range(K):
                conc = jnp.ones(K).at[row].set(alpha_stay)
                log_prior = log_prior + _dirichlet(transition[row], conc, gammaln)
            log_lik = forward_loglik(obs, mu, phi, sigma, transition, lag=(kind == "lag"))
        return log_lik + log_prior + log_det

    return log_posterior


def _dirichlet(p: Any, alpha: Any, gammaln: Any) -> Any:
    import jax.numpy as jnp

    return gammaln(jnp.sum(alpha)) - jnp.sum(gammaln(alpha)) + jnp.sum((alpha - 1.0) * jnp.log(p))


def _iid_loglik(y: Any, mu: Any, phi: Any, sigma: Any, weights: Any) -> Any:
    import jax
    import jax.numpy as jnp

    log_two_pi = 0.5 * jnp.log(2.0 * jnp.pi)
    log_w = jnp.log(weights)

    def emit(obs: Any, center: Any) -> Any:
        return -0.5 * ((obs - center) / sigma) ** 2 - jnp.log(sigma) - log_two_pi

    total = jax.scipy.special.logsumexp(log_w + emit(y[0], mu))

    def step(carry: Any, obs: Any) -> tuple[Any, None]:
        y_t, y_prev = obs
        center = mu + phi * (y_prev - mu)
        nxt = carry + jax.scipy.special.logsumexp(log_w + emit(y_t, center))
        return nxt, None

    total, _ = jax.lax.scan(step, total, (y[1:], y[:-1]))
    return total


def quantities_from_unconstrained(
    u: NDArray[np.floating[Any]],
    *,
    unordered: bool = False,
    iid: bool = False,
) -> dict[str, NDArray[np.floating[Any]]]:
    """Scored functionals. ``u`` has shape ``(..., 13)``."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    raw = jnp.asarray(u)

    def one(v: Any) -> Any:
        mu, phi, sigma, transition = constrain(v, ordered=not unordered)
        stay = transition[0] if iid else jnp.diag(transition)
        return jnp.concatenate([mu, jnp.asarray([phi]), sigma, stay])

    packed = np.asarray(jax.vmap(one)(raw.reshape(-1, DIM)))
    packed = packed.reshape(raw.shape[:-1] + (10,))
    names = SCORED
    return {name: packed[..., index] for index, name in enumerate(names)}


def gibbs_ffbs(
    y: NDArray[np.float64],
    *,
    seed: int,
    sweeps: int,
    mh_steps: int = 8,
) -> dict[str, NDArray[np.float64]]:
    """NumPy FFBS Gibbs. Continuous parameters move by random-walk Metropolis."""
    rng = np.random.default_rng(seed)
    obs = np.asarray(y, dtype=np.float64)
    mu = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
    phi = 0.3
    sigma = np.full(K, 0.7, dtype=np.float64)
    transition = np.full((K, K), 0.1, dtype=np.float64)
    np.fill_diagonal(transition, 0.8)
    alpha = np.ones((K, K), dtype=np.float64)
    np.fill_diagonal(alpha, STAY_ALPHA)
    rows: dict[str, list[float]] = {name: [] for name in SCORED}
    scale = np.array([0.04, 0.04, 0.04, 0.02, 0.03, 0.03, 0.03], dtype=np.float64)
    for _sweep in range(sweeps):
        log_alpha = _numpy_filter(obs, mu, phi, sigma, transition)
        z = _backward_sample(rng, log_alpha, transition)
        counts = np.zeros((K, K), dtype=np.float64)
        for t in range(1, obs.size):
            counts[z[t - 1], z[t]] += 1.0
        for row in range(K):
            transition[row] = rng.dirichlet(alpha[row] + counts[row])
        current = np.concatenate([mu, [math.atanh(phi)], np.log(sigma)])
        current_lp = _complete_lp(obs, z, mu, phi, sigma)
        for _step in range(mh_steps):
            proposal = current + scale * rng.normal(size=7)
            mu_p, phi_p, sigma_p, ok = _complete_unpack(proposal)
            if not ok:
                continue
            proposal_lp = _complete_lp(obs, z, mu_p, phi_p, sigma_p)
            if np.log(rng.random()) < proposal_lp - current_lp:
                current = proposal
                current_lp = proposal_lp
                mu, phi, sigma = mu_p, phi_p, sigma_p
        stay = np.diag(transition)
        values = np.concatenate([mu, [phi], sigma, stay])
        for name, value in zip(SCORED, values, strict=True):
            rows[name].append(float(value))
    return {name: np.asarray(values, dtype=np.float64) for name, values in rows.items()}


def _complete_unpack(raw: NDArray[np.float64]) -> tuple[NDArray[np.float64], float, NDArray[np.float64], bool]:
    mu = np.asarray(raw[:3], dtype=np.float64)
    phi = float(np.tanh(raw[3]))
    sigma = np.exp(np.asarray(raw[4:7], dtype=np.float64))
    ordered = bool(mu[0] < mu[1] < mu[2])
    return mu, phi, sigma, ordered and bool(np.all(sigma > 0.0))


def _complete_lp(
    y: NDArray[np.float64],
    z: NDArray[np.int64],
    mu: NDArray[np.float64],
    phi: float,
    sigma: NDArray[np.float64],
) -> float:
    from scipy.stats import norm

    log_p = float(np.sum(norm.logpdf(mu, 0.0, MU_SD))) + math.log(6.0)
    # Truncated-normal prior on phi, plus the tanh Jacobian at the pre-image.
    pre = math.atanh(max(min(phi, 0.999), -0.999))
    log_p += float(norm.logpdf(phi, 0.0, PHI_SD))
    log_p += math.log(max(1.0 - phi * phi, 1e-12))
    log_p += float(np.sum(norm.logpdf(np.log(sigma), SIGMA_LOC, SIGMA_SCALE)))
    del pre
    log_p += float(norm.logpdf(y[0], mu[z[0]], sigma[z[0]]))
    regime = z[1:]
    mean = mu[regime] + phi * (y[:-1] - mu[regime])
    log_p += float(np.sum(norm.logpdf(y[1:], mean, sigma[regime])))
    return log_p


def _numpy_filter(
    y: NDArray[np.float64],
    mu: NDArray[np.float64],
    phi: float,
    sigma: NDArray[np.float64],
    transition: NDArray[np.float64],
) -> NDArray[np.float64]:
    from scipy.special import logsumexp
    from scipy.stats import norm

    log_alpha = np.zeros((y.size, K), dtype=np.float64)
    log_P = np.log(transition)
    log_alpha[0] = math.log(1.0 / K) + norm.logpdf(y[0], mu, sigma)
    for t in range(1, y.size):
        center = mu + phi * (y[t - 1] - mu)
        log_em = norm.logpdf(y[t], center, sigma)
        log_alpha[t] = log_em + logsumexp(log_alpha[t - 1][:, None] + log_P, axis=0)
    return log_alpha


def _backward_sample(rng: np.random.Generator, log_alpha: NDArray[np.float64], transition: NDArray[np.float64]) -> NDArray[np.int64]:
    from scipy.special import logsumexp

    z = np.zeros(log_alpha.shape[0], dtype=np.int64)
    last = log_alpha[-1]
    last = np.exp(last - logsumexp(last))
    z[-1] = int(rng.choice(K, p=last))
    for t in range(log_alpha.shape[0] - 2, -1, -1):
        log_w = log_alpha[t] + np.log(transition[:, z[t + 1]])
        weight = np.exp(log_w - logsumexp(log_w))
        z[t] = int(rng.choice(K, p=weight))
    return z


def sample_nuts(
    log_posterior: Callable[..., Any],
    *,
    seed: int,
    n_chains: int,
    warmup: int,
    draws: int,
    target_acceptance_rate: float = 0.9,
) -> dict[str, Any]:
    """BlackJAX NUTS on the unconstrained marginal posterior."""
    import time

    import jax
    import jax.numpy as jnp
    import blackjax

    jax.config.update("jax_enable_x64", True)
    log_p = jax.jit(log_posterior)

    @jax.jit
    def one_chain(key: Any) -> tuple[Any, Any]:
        key, sub = jax.random.split(key)
        adaptation = blackjax.window_adaptation(
            blackjax.nuts,
            log_p,
            initial_step_size=0.02,
            target_acceptance_rate=target_acceptance_rate,
        )
        (state, parameters), _info = adaptation.run(sub, jnp.zeros(DIM, dtype=jnp.float64), num_steps=warmup)
        kernel = blackjax.nuts(log_p, **parameters).step

        def body(carry: Any, step_key: Any) -> tuple[Any, tuple[Any, Any]]:
            carry, info = kernel(step_key, carry)
            return carry, (carry.position, info.is_divergent)

        keys = jax.random.split(key, draws)
        _state, (position, divergent) = jax.lax.scan(body, state, keys)
        return position, divergent

    keys = jax.random.split(jax.random.key(seed), n_chains)
    started = time.perf_counter()
    positions, divergent = jax.block_until_ready(jax.vmap(one_chain)(keys))
    elapsed = time.perf_counter() - started
    pos = np.asarray(positions)
    div = np.asarray(divergent)
    return {
        "position": pos,
        "divergent": div,
        "divergences": int(div.sum()),
        "draws": int(pos.shape[0] * pos.shape[1]),
        "seconds": float(elapsed),
    }
