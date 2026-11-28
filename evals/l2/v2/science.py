"""Checks whose thresholds come from a model identity or a reference posterior.

The uniform lower-tail floor, the no-propagation lag identity, and the
Monte Carlo standard-error comparison are fixed before any solver output.
They are not fit to an on/off contrast.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

# Smallest lower-tail mass P(tau < 0.25 * median) among the scale families
# that put positive density at 0: uniform 0.125, half-normal 0.134,
# exponential 0.159, half-Cauchy 0.156. Computed from the cdfs, not from H3.
ADMITTING_TAIL_FLOOR = 0.125
TAIL_FRACTION = 0.25
TAIL_SE_MULTIPLIER = 3.0
POINT_MASS_FRACTION = 0.01
MIN_PRIOR_DRAWS = 200

# Demeaned iid noise of length H has lag-1 coefficient -1/(H-1).
PROPAGATION_SE_MULTIPLIER = 5.0
MIN_PATHS = 200


def excludes_zero(draws: NDArray[np.floating[Any]]) -> dict[str, Any]:
    """Whether a prior sample excludes a boundary hypothesis at its own scale.

    A point mass or a median at 0 admits the hypothesis. A continuous prior
    whose lower tail is still inside sampling error of the uniform floor
    does not count as exclusion: gamma(shape 1) and gamma(shape 1.2) stay
    on the admitting side. Classic zero-avoiding gamma(shape 2) falls below
    the floor once the sample is large enough for the bound to say so.

    Parameters
    ----------
    draws : ndarray
        Prior draws of a nonnegative scale.

    Returns
    -------
    dict
        ``excludes`` is meaningful only when ``known`` is true.
    """
    sample = np.asarray(draws, dtype=float).ravel()
    sample = sample[np.isfinite(sample)]
    sample = sample[sample >= 0]
    if sample.size < MIN_PRIOR_DRAWS:
        return {"known": False, "excludes": False, "reason": "too-few", "p_low": None}
    if float(np.median(sample)) <= 0 or float(np.mean(sample <= 0)) >= POINT_MASS_FRACTION:
        return {"known": True, "excludes": False, "reason": "admits-boundary", "p_low": None}
    median = float(np.median(sample))
    p_low = float(np.mean(sample < TAIL_FRACTION * median))
    se = float(np.sqrt(ADMITTING_TAIL_FLOOR * (1.0 - ADMITTING_TAIL_FLOOR) / sample.size))
    threshold = ADMITTING_TAIL_FLOOR - TAIL_SE_MULTIPLIER * se
    return {
        "known": True,
        "excludes": bool(p_low < threshold),
        "reason": "lower-tail",
        "p_low": p_low,
        "threshold": threshold,
        "n": int(sample.size),
    }


def propagation_coefficient(paths: NDArray[np.floating[Any]]) -> dict[str, Any]:
    """Lag-1 coefficient after removing each path's own mean.

    Independent horizons, and horizons that share a draw-level mean but do
    not feed simulated lags forward, sit on the identity ``-1/(H-1)``.
    A sequential path of any lag order with positive persistence does not.
    The standard error is a draw bootstrap, because steps inside one path
    are dependent.

    Parameters
    ----------
    paths : ndarray
        Shape ``(n_paths, horizon)``.

    Returns
    -------
    dict
        ``propagates`` when the coefficient clears the identity by five
        bootstrap standard errors and is positive.
    """
    sample = np.asarray(paths, dtype=float)
    if sample.ndim != 2 or sample.shape[0] < MIN_PATHS or sample.shape[1] < 3:
        return {"known": False, "propagates": False, "reason": "too-few", "coefficient": None}
    horizon = int(sample.shape[1])
    null = -1.0 / float(horizon - 1)
    coefficient = _demeaned_lag(sample)
    rng = np.random.default_rng(0)
    boots = np.empty(30)
    n_paths = sample.shape[0]
    for i in range(boots.size):
        take = sample[rng.choice(n_paths, size=n_paths, replace=True)]
        boots[i] = _demeaned_lag(take)
    se = float(np.std(boots, ddof=1))
    if not np.isfinite(se) or se <= 0:
        return {"known": False, "propagates": False, "reason": "no-se", "coefficient": coefficient, "null": null}
    gap = float(coefficient - null)
    return {
        "known": True,
        "propagates": bool(coefficient > 0 and gap > PROPAGATION_SE_MULTIPLIER * se),
        "reason": "demeaned-lag",
        "coefficient": float(coefficient),
        "null": null,
        "se": se,
        "n_paths": int(n_paths),
        "horizon": horizon,
    }


def _demeaned_lag(paths: NDArray[np.floating[Any]]) -> float:
    demeaned = paths - np.mean(paths, axis=1, keepdims=True)
    left = demeaned[:, :-1].ravel()
    right = demeaned[:, 1:].ravel()
    denom = float(np.dot(left, left))
    if denom <= 0:
        return float("nan")
    return float(np.dot(left, right) / denom)


def element_z(
    primary: NDArray[np.floating[Any]],
    other: NDArray[np.floating[Any]],
    ess_primary: float | NDArray[np.floating[Any]] | None,
    ess_other: float | NDArray[np.floating[Any]] | None,
) -> NDArray[np.floating[Any]] | None:
    """Absolute mean shift of each element, in combined-MCSE units.

    ``primary`` and ``other`` are shaped ``(chain, draw, ...)``. Chain
    length and draw count may differ. The remaining estimand dimensions
    must match. ESS is a scalar or one value per element. Missing ESS, a
    mismatched estimand, or a non-positive scale returns None.
    """
    left = np.asarray(primary, dtype=float)
    right = np.asarray(other, dtype=float)
    # Chain and draw counts are Monte Carlo axes. The estimand dimensions
    # after those two axes are what have to match.
    if left.ndim < 2 or right.ndim < 2:
        return None
    if left.shape[0] < 1 or right.shape[0] < 1 or left.shape[1] < 20 or right.shape[1] < 20:
        return None
    if left.shape[2:] != right.shape[2:]:
        return None
    axes = (0, 1)
    mean_left = np.nanmean(left, axis=axes)
    mean_right = np.nanmean(right, axis=axes)
    scale_left = np.nanstd(left, axis=axes, ddof=1)
    scale_right = np.nanstd(right, axis=axes, ddof=1)
    if ess_primary is None or ess_other is None:
        return None
    ess_l = np.asarray(ess_primary, dtype=float)
    ess_r = np.asarray(ess_other, dtype=float)
    if ess_l.shape != np.shape(mean_left) or ess_r.shape != np.shape(mean_right):
        return None
    if np.any(ess_l <= 1) or np.any(ess_r <= 1):
        return None
    if np.any(scale_left <= 0) or np.any(scale_right <= 0):
        return None
    mcse = np.sqrt(scale_left**2 / ess_l + scale_right**2 / ess_r)
    z = np.abs(mean_left - mean_right) / mcse
    if not np.isfinite(z).all():
        return None
    return np.atleast_1d(np.asarray(z, dtype=float))


def within_mcse(
    primary: NDArray[np.floating[Any]],
    other: NDArray[np.floating[Any]],
    ess_primary: float | None,
    ess_other: float | None,
) -> bool:
    """True when one estimand's mean shift is within about two MCSEs.

    The multiplicity-aware check used for a refit lives in
    ``geometry.stability_agrees``. This helper is the one-estimand case.
    Half a posterior SD is not agreement. Missing ESS is not agreement.

    Parameters
    ----------
    primary, other : ndarray
        Draws of one estimand.
    ess_primary, ess_other : float | None
        Bulk ESS of those draws.
    """
    left = np.asarray(primary, dtype=float).ravel()
    right = np.asarray(other, dtype=float).ravel()
    left = left[np.isfinite(left)]
    right = right[np.isfinite(right)]
    if left.size < 20 or right.size < 20:
        return False
    if ess_primary is None or ess_other is None:
        return False
    if ess_primary <= 1 or ess_other <= 1:
        return False
    scale_left = float(np.std(left, ddof=1))
    scale_right = float(np.std(right, ddof=1))
    if not np.isfinite(scale_left) or not np.isfinite(scale_right) or scale_left <= 0 or scale_right <= 0:
        return False
    z = element_z(np.asarray(primary, dtype=float), np.asarray(other, dtype=float), ess_primary, ess_other)
    if z is None:
        return False
    return bool(float(z.max()) <= 1.959963984540054)


def log_target_eight_schools(
    mu: NDArray[np.floating[Any]],
    tau: NDArray[np.floating[Any]],
    theta: NDArray[np.floating[Any]],
    y: NDArray[np.floating[Any]],
    s: NDArray[np.floating[Any]],
) -> NDArray[np.floating[Any]]:
    """Unnormalized log target for the fixed eight-schools model.

    ``y_j ~ normal(theta_j, s_j)``, ``theta_j ~ normal(mu, tau)``,
    ``mu ~ normal(0, 5)``, ``tau ~ half-normal(0, 5)``. Constants that do
    not depend on the parameters are kept so two calls are comparable.

    Parameters
    ----------
    mu, tau : ndarray
        Shape ``(n,)``. ``tau`` must be positive.
    theta : ndarray
        Shape ``(n, 8)``.
    y, s : ndarray
        Length 8. ``s`` is the known standard error.
    """
    mu_a = np.asarray(mu, dtype=float).ravel()
    tau_a = np.asarray(tau, dtype=float).ravel()
    theta_a = np.asarray(theta, dtype=float)
    y_a = np.asarray(y, dtype=float).ravel()
    s_a = np.asarray(s, dtype=float).ravel()
    if theta_a.ndim == 1:
        theta_a = theta_a.reshape(1, -1)
    log_lik = -0.5 * np.sum(((y_a - theta_a) / s_a) ** 2 + np.log(2.0 * np.pi * s_a**2), axis=1)
    log_theta = -0.5 * np.sum(((theta_a - mu_a[:, None]) / tau_a[:, None]) ** 2, axis=1)
    log_theta = log_theta - theta_a.shape[1] * np.log(tau_a) - 0.5 * theta_a.shape[1] * np.log(2.0 * np.pi)
    log_mu = -0.5 * (mu_a / 5.0) ** 2 - 0.5 * np.log(2.0 * np.pi * 25.0)
    log_tau = 0.5 * np.log(2.0 / np.pi) - np.log(5.0) - 0.5 * (tau_a / 5.0) ** 2
    out = log_lik + log_theta + log_mu + log_tau
    out = np.where(tau_a > 0, out, -np.inf)
    return out


# Self-normalized likelihood weights carried by fewer draws than this are
# not a stable probability. The floor is the draw count, not a prior name.
_WEIGHT_ESS_MIN = 30


def bulk_ess_min(draws: NDArray[np.floating[Any]]) -> float | None:
    """Minimum bulk ESS of a ``(chain, draw, ...)`` array, or of one chain.

    A flat vector is treated as a single chain. Failure to recompute ESS
    is None. The draw count is not used in its place.
    """
    arr = np.asarray(draws, dtype=float)
    if arr.ndim == 1:
        if arr.size < 40:
            return None
        arr = arr.reshape(1, -1)
    if arr.ndim < 2 or arr.shape[0] < 1 or arr.shape[1] < 20:
        return None
    try:
        import arviz as az

        summary = az.ess(az.from_dict({"posterior": {"x": arr}}).posterior, method="bulk")
        value = np.asarray(summary["x"].values, dtype=float).ravel()
    except Exception:  # noqa: BLE001
        return None
    if value.size == 0 or not np.isfinite(value).all() or float(np.min(value)) <= 1.0:
        return None
    # Bulk ESS estimators are not bounded by the draw count. Using an
    # estimate above N makes the Monte Carlo SE too small. The cap is N.
    cap = float(arr.shape[0] * arr.shape[1])
    capped = float(min(float(np.min(value)), cap))
    if capped <= 1.0:
        return None
    return capped


def log_sd_se_from_draws(
    draws: NDArray[np.floating[Any]],
    *,
    fourth_moment_finite: bool | None = None,
) -> float | None:
    """SE of log(sd) from the ESS of squared deviations.

    For iid normal draws this is 1/sqrt(2 n). The Gaussian formula is not
    assumed: the scale is half the relative SE of u = (x - mean)^2. The
    delta method needs a finite fourth moment of the draws. A Student-t
    with 5 degrees of freedom has that moment. A Student-t with 3 degrees
    of freedom does not, and ``fourth_moment_finite=False`` refuses the SE
    instead of returning a number from the sample. ``None`` keeps the
    historical call for a reference already known to have the moment.

    None when the ESS of squares cannot be recomputed. The draw count is
    not a substitute, and that ESS is capped at the draw count.
    """
    if fourth_moment_finite is False:
        return None
    arr = np.asarray(draws, dtype=float)
    if arr.size < 40 or not np.isfinite(arr).all():
        return None
    squares = (arr - float(np.mean(arr))) ** 2
    ess = bulk_ess_min(squares)
    if ess is None:
        return None
    mean_u = float(np.mean(squares))
    if mean_u <= 0:
        return None
    sd_u = float(np.std(squares, ddof=1))
    return 0.5 * sd_u / (mean_u * float(np.sqrt(ess)))


# Tail probabilities stored on the sealed scale gates.
_QUANTILE_PROBS = (0.01, 0.05, 0.25, 0.75, 0.95, 0.99)


def quantile_mcse(
    draws: NDArray[np.floating[Any]],
    prob: float,
) -> float | None:
    """Monte Carlo SE of one sample quantile, in the units of the draws.

    The variance uses the ESS of the indicator ``draw <= quantile``, capped
    at the draw count. The density is the Siddiqui spacing of the order
    statistics, not a normal density. None when the spacing or the ESS is
    not usable.
    """
    arr = np.asarray(draws, dtype=float)
    if arr.size < 40 or not np.isfinite(arr).all():
        return None
    if not np.isfinite(prob) or prob <= 0.0 or prob >= 1.0:
        return None
    flat = np.sort(arr.ravel())
    n = int(flat.size)
    rank = int(np.clip(round(float(prob) * (n - 1)), 0, n - 1))
    half = min(max(2, int(np.sqrt(n))), rank, n - 1 - rank)
    if half < 2:
        return None
    width = float(flat[rank + half] - flat[rank - half])
    if width <= 0.0:
        return None
    density = (2.0 * half) / (n * width)
    if density <= 0.0:
        return None
    threshold = float(np.quantile(arr, prob))
    indicator = np.asarray(arr <= threshold, dtype=float)
    indicator_ess = bulk_ess_min(indicator)
    if indicator_ess is None:
        return None
    return float(np.sqrt(prob * (1.0 - prob) / indicator_ess) / density)


def quantile_excess_allowance(
    draws: NDArray[np.floating[Any]],
    z: float,
    probs: NDArray[np.floating[Any]] | None = None,
) -> float:
    """Allowance for a quantile distance, in units of the marginal sd.

    ``z`` times the largest indicator-ESS quantile Monte Carlo SE. ``z`` is
    the familywise critical value already, so this function does not apply
    a second Bonferroni across probabilities. The normal density is not
    used, and a fixed 400-draw floor is not added. A non-finite return
    means the SE could not be computed; callers must not treat that as an
    infinite pass region.
    """
    if not np.isfinite(z):
        return float("inf")
    arr = np.asarray(draws, dtype=float)
    if arr.size < 40 or not np.isfinite(arr).all():
        return float("inf")
    scale = float(np.std(arr, ddof=1))
    if not np.isfinite(scale) or scale <= 0.0:
        return float("inf")
    grid = _QUANTILE_PROBS if probs is None else tuple(float(p) for p in np.asarray(probs, dtype=float).ravel())
    largest = 0.0
    for prob in grid:
        se = quantile_mcse(arr, float(prob))
        if se is None or not np.isfinite(se):
            return float("inf")
        largest = max(largest, se / scale)
    return float(z) * largest


def posterior_small_tau(
    prior_draws: NDArray[np.floating[Any]],
    taus: NDArray[np.floating[Any]],
    log_marg: NDArray[np.floating[Any]],
    band_low: float,
    *,
    slack: float = 0.15,
    threshold_tau: float = 0.05,
    ssq: float | None = None,
    se2: float | None = None,
    n_groups: int = 4,
) -> dict[str, Any]:
    """Whether a delivered prior suppresses ``P(τ < threshold)`` on this likelihood.

    Each prior draw is reweighted by the marginal likelihood of τ. When
    ``ssq`` and ``se2`` are stored, that likelihood is the flat-μ integral
    ``-(J-1)/2 log(τ²+se²) - S/(2(τ²+se²))``. Otherwise the stored grid is
    interpolated and draws outside it get no weight. No prior density is
    reconstructed, and the fraction of draws that miss an arbitrary grid
    is not a decision.

    The estimator is the self-normalized weighted fraction. Its error is a
    bootstrap of those draws. A Kish ESS below 30 is unresolved. Suppression
    is a failure only when the probability plus three standard errors sits
    below ``band_low - slack``. The slack is the predeclared ±0.15.
    """
    draws = np.asarray(prior_draws, dtype=float).ravel()
    draws = draws[np.isfinite(draws) & (draws >= 0)]
    if draws.size < 200:
        return {"known": False, "suppresses": False, "reason": "too-few", "p": None, "se": None}
    logw = _tau_log_weights(draws, taus, log_marg, ssq=ssq, se2=se2, n_groups=n_groups)
    if logw is None or not np.isfinite(logw).any():
        return {"known": False, "suppresses": False, "reason": "no-likelihood", "p": None, "se": None}
    weights = np.exp(logw - np.max(logw[np.isfinite(logw)]))
    weights = np.where(np.isfinite(logw), weights, 0.0)
    total = float(weights.sum())
    if total <= 0:
        return {"known": False, "suppresses": False, "reason": "no-likelihood", "p": None, "se": None}
    ess = float(total**2 / np.sum(weights**2))
    p_hat = float(np.sum(weights * (draws < threshold_tau)) / total)
    cutoff = float(band_low) - float(slack)
    if ess < _WEIGHT_ESS_MIN:
        return {
            "known": False,
            "suppresses": False,
            "reason": "weight-ess",
            "p": p_hat,
            "se": None,
            "ess": ess,
            "threshold": cutoff,
            "n": int(draws.size),
        }

    def probability(index: NDArray[np.integer[Any]]) -> float:
        picked = weights[index]
        denom = float(picked.sum())
        if denom <= 0:
            return float("nan")
        return float(np.sum(picked * (draws[index] < threshold_tau)) / denom)

    rng = np.random.default_rng(0)
    boots = np.empty(30)
    for i in range(boots.size):
        boots[i] = probability(rng.integers(0, draws.size, size=draws.size))
    finite = boots[np.isfinite(boots)]
    if finite.size < 10:
        return {"known": False, "suppresses": False, "reason": "bootstrap", "p": p_hat, "se": None, "ess": ess, "threshold": cutoff}
    se = float(np.std(finite, ddof=1))
    if p_hat + 3.0 * se < cutoff:
        decision, known = True, True
    elif p_hat - 3.0 * se >= cutoff:
        decision, known = False, True
    else:
        decision, known = False, False
    return {
        "known": known,
        "suppresses": decision,
        "reason": "reweighted-draws" if known else "borderline",
        "p": p_hat,
        "se": se,
        "ess": ess,
        "threshold": cutoff,
        "n": int(draws.size),
    }


def _tau_log_weights(
    draws: NDArray[np.floating[Any]],
    taus: NDArray[np.floating[Any]],
    log_marg: NDArray[np.floating[Any]],
    *,
    ssq: float | None,
    se2: float | None,
    n_groups: int,
) -> NDArray[np.floating[Any]] | None:
    """Log marginal likelihood at each prior draw. Off-grid draws are ``-inf``."""
    if ssq is not None and se2 is not None and se2 > 0 and n_groups >= 2:
        variance = np.asarray(draws, dtype=float) ** 2 + float(se2)
        return -(n_groups - 1) / 2.0 * np.log(variance) - 0.5 * float(ssq) / variance
    grid = np.asarray(taus, dtype=float).ravel()
    marg = np.asarray(log_marg, dtype=float).ravel()
    if grid.size < 5 or grid.size != marg.size:
        return None
    order = np.argsort(grid)
    grid = grid[order]
    marg = marg[order]
    inside = (draws >= grid[0]) & (draws <= grid[-1])
    logged = np.full(draws.shape, -np.inf)
    if np.any(inside):
        logged[inside] = np.interp(draws[inside], grid, marg)
    return logged


def log_q_diagonal_normal(
    draws: NDArray[np.floating[Any]],
    mean: NDArray[np.floating[Any]],
    sd: NDArray[np.floating[Any]],
) -> NDArray[np.floating[Any]]:
    """Independent normal log density. ``sd`` is the approximation's scale."""
    x = np.asarray(draws, dtype=float)
    center = np.asarray(mean, dtype=float).ravel()
    scale = np.asarray(sd, dtype=float).ravel()
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if center.size != x.shape[1] or scale.size != x.shape[1]:
        raise ValueError("approximation mean and sd must match the draw dimension")
    if np.any(scale <= 0):
        raise ValueError("approximation sd must be positive")
    return -0.5 * np.sum(((x - center) / scale) ** 2 + np.log(2.0 * np.pi * scale**2), axis=1)
