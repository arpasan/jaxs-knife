"""Public J1 rate posterior for one quantile function Q.

The prior is λ = Q(U), U uniform on (0, 1). Between the prompt knots,
log Q is linear in the standard normal score. Outside the outer knots the
adjacent slope continues. The likelihood is S log λ − E λ.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import stats
from scipy.integrate import quad
from scipy.optimize import brentq

KNOT_P = np.array([0.05, 0.25, 0.50, 0.75, 0.95])
KNOT_X = np.array([0.010, 0.015, 0.020, 0.027, 0.040])
TAIL_LIMIT = 12.0
GL_NODES = 200
QUAD_EPS = 1e-12
S_PUBLIC = 6.0
E_PUBLIC = 200.0
POSTERIOR_PROBS = np.array([0.01, 0.05, 0.25, 0.75, 0.95, 0.99])


def segment_slopes() -> np.ndarray:
    """Four log-score slopes. A non-positive slope is not this Q."""
    z = stats.norm.ppf(KNOT_P)
    y = np.log(KNOT_X)
    return (y[1:] - y[:-1]) / (z[1:] - z[:-1])


def log_rate(score: np.ndarray | float) -> np.ndarray:
    """log Q(Φ(score)). Piecewise linear, with the adjacent slope outside."""
    z = stats.norm.ppf(KNOT_P)
    y = np.log(KNOT_X)
    slopes = segment_slopes()
    t = np.asarray(score, dtype=float)
    out = np.empty(t.shape, dtype=float)
    out = np.where(t <= z[0], y[0] + slopes[0] * (t - z[0]), out)
    out = np.where(t >= z[-1], y[-1] + slopes[-1] * (t - z[-1]), out)
    for index in range(4):
        left = z[index]
        right = z[index + 1]
        inside = (t >= left) & (t <= right)
        out = np.where(inside, y[index] + slopes[index] * (t - left), out)
    return out


def rate_from_score(score: np.ndarray | float) -> np.ndarray:
    return np.exp(log_rate(score))


def _log_weight(score: np.ndarray, *, successes: float, exposure: float, center: float) -> np.ndarray:
    y = log_rate(score)
    return -0.5 * np.asarray(score, dtype=float) ** 2 + successes * y - exposure * np.exp(y) - center


def _weight_center(successes: float, exposure: float) -> float:
    grid = np.linspace(-8.0, 6.0, 4001)
    return float(np.max(_log_weight(grid, successes=successes, exposure=exposure, center=0.0)))


def _mode(successes: float, exposure: float, center: float) -> float:
    """Score that maximises the unnormalized posterior weight."""
    z = stats.norm.ppf(KNOT_P)
    cuts = [-TAIL_LIMIT, *z.tolist(), TAIL_LIMIT]
    best_t = 0.0
    best_value = -np.inf
    for left, right in zip(cuts[:-1], cuts[1:]):
        grid = np.linspace(left, right, 400)
        values = _log_weight(grid, successes=successes, exposure=exposure, center=center)
        index = int(np.argmax(values))
        local = float(grid[index])
        # Polish inside the piece. The derivative is -t + s*(S - E*lambda).
        slope = _slope_at(local)
        def derivative(t: float, slope: float = slope) -> float:
            lam = float(np.exp(log_rate(t)))
            return -t + slope * (successes - exposure * lam)
        a = float(left)
        b = float(right)
        try:
            if derivative(a) == 0.0:
                local = a
            elif derivative(a) * derivative(b) < 0.0:
                local = float(brentq(derivative, a, b))
        except ValueError:
            pass
        value = float(_log_weight(local, successes=successes, exposure=exposure, center=center))
        if value > best_value:
            best_value = value
            best_t = local
    return best_t


def _slope_at(score: float) -> float:
    z = stats.norm.ppf(KNOT_P)
    slopes = segment_slopes()
    if score <= z[0]:
        return float(slopes[0])
    if score >= z[-1]:
        return float(slopes[-1])
    for index in range(4):
        if z[index] <= score <= z[index + 1]:
            return float(slopes[index])
    return float(slopes[-1])


def _pieces(mode: float) -> list[tuple[float, float]]:
    z = stats.norm.ppf(KNOT_P)
    cuts = [-TAIL_LIMIT, *z.tolist(), float(mode), TAIL_LIMIT]
    cuts = sorted({float(value) for value in cuts if -TAIL_LIMIT <= float(value) <= TAIL_LIMIT})
    return [(left, right) for left, right in zip(cuts[:-1], cuts[1:]) if right > left]


def _integrand(kind: str, successes: float, exposure: float, center: float):
    def function(t: float) -> float:
        y = float(log_rate(t))
        lam = math.exp(y)
        log_h = -0.5 * t * t + successes * y - exposure * lam - center - 0.5 * math.log(2.0 * math.pi)
        if log_h < -700.0:
            return 0.0
        weight = math.exp(log_h)
        if kind == "mass":
            return weight
        if kind == "mean":
            return weight * lam
        if kind == "second":
            return weight * lam * lam
        if kind == "third":
            return weight * lam ** 3
        if kind == "fourth":
            return weight * lam ** 4
        raise ValueError(kind)
    return function


def _quad_piece(function, left: float, right: float) -> float:
    value, _err = quad(function, left, right, epsabs=QUAD_EPS, epsrel=QUAD_EPS, limit=500)
    return float(value)


def _gl_piece(function, left: float, right: float, nodes: np.ndarray, weights: np.ndarray) -> float:
    mid = 0.5 * (left + right)
    half = 0.5 * (right - left)
    sites = mid + half * nodes
    values = np.array([function(float(site)) for site in sites], dtype=float)
    return float(np.sum(weights * values) * half)


def _gaussian_tail_mass(start: float, slope_shift: float, upper: bool) -> float:
    """Integral of phi(t) exp(shift * t) beyond ``start``.

    Completing the square gives a normal tail at ``start - shift``.
    """
    # phi(t) exp(b t) = exp(b^2/2) phi(t - b)
    mean = slope_shift
    scale_mass = math.exp(0.5 * slope_shift * slope_shift)
    if upper:
        return scale_mass * float(stats.norm.sf(start, loc=mean))
    return scale_mass * float(stats.norm.cdf(start, loc=mean))


def tail_bounds(*, successes: float, exposure: float, center: float) -> dict[str, float]:
    """Analytic upper bounds on the tails outside [-12, 12].

    On the right, λ is at least λ(12), so the Poisson factor is at most
    exp(-E λ(12)). On the left, exp(-E λ) is at most 1 and log λ is linear.
    """
    y_right = float(log_rate(TAIL_LIMIT))
    y_left = float(log_rate(-TAIL_LIMIT))
    s_right = _slope_at(TAIL_LIMIT + 1.0)
    s_left = _slope_at(-TAIL_LIMIT - 1.0)
    lam_right = math.exp(y_right)
    bounds: dict[str, float] = {}
    for order, name in ((0, "mass"), (1, "mean"), (2, "second"), (4, "fourth")):
        y_shift = (successes + order) * y_right - (successes + order) * s_right * TAIL_LIMIT
        right = math.exp(-exposure * lam_right + y_shift - center) * _gaussian_tail_mass(
            TAIL_LIMIT, (successes + order) * s_right, upper=True
        )
        left = math.exp((successes + order) * y_left - center + (successes + order) * s_left * TAIL_LIMIT)
        left *= _gaussian_tail_mass(-TAIL_LIMIT, (successes + order) * s_left, upper=False)
        bounds[name] = float(right + left)
    return bounds


def integrate_posterior(*, successes: float, exposure: float) -> dict[str, Any]:
    """Two integrators and the tail bound for one (S, E) pair."""
    slopes = segment_slopes()
    if not np.all(slopes > 0.0):
        raise RuntimeError("a log-score slope is not positive")
    center = _weight_center(successes, exposure)
    mode = _mode(successes, exposure, center)
    pieces = _pieces(mode)
    nodes, weights = leggauss(GL_NODES)
    kinds = ("mass", "mean", "second", "third", "fourth")
    adaptive: dict[str, float] = {}
    gauss: dict[str, float] = {}
    for kind in kinds:
        function = _integrand(kind, successes, exposure, center)
        adaptive[kind] = float(sum(_quad_piece(function, left, right) for left, right in pieces))
        gauss[kind] = float(sum(_gl_piece(function, left, right, nodes, weights) for left, right in pieces))
    tails = tail_bounds(successes=successes, exposure=exposure, center=center)
    mass_a = adaptive["mass"]
    mass_g = gauss["mass"]
    mean_a = adaptive["mean"] / mass_a
    mean_g = gauss["mean"] / mass_g
    second_a = adaptive["second"] / mass_a
    second_g = gauss["second"] / mass_g
    var_a = second_a - mean_a ** 2
    var_g = second_g - mean_g ** 2
    third_a = adaptive["third"] / mass_a
    third_g = gauss["third"] / mass_g
    fourth_a = adaptive["fourth"] / mass_a
    fourth_g = gauss["fourth"] / mass_g

    def central_fourth(raw_fourth: float, raw_third: float, second: float, mean: float) -> float:
        return raw_fourth - 4.0 * mean * raw_third + 6.0 * mean ** 2 * second - 3.0 * mean ** 4

    quantiles_a = _quantiles(pieces, successes, exposure, center, mass_a, method="quad")
    quantiles_g = _quantiles(pieces, successes, exposure, center, mass_g, method="gl", nodes=nodes, weights=weights)
    return {
        "slopes": [float(value) for value in slopes],
        "center": center,
        "mode_score": mode,
        "pieces": pieces,
        "adaptive": adaptive,
        "gauss": gauss,
        "tails": tails,
        "mass": {"adaptive": mass_a, "gauss": mass_g},
        "mean": {"adaptive": mean_a, "gauss": mean_g},
        "second": {"adaptive": second_a, "gauss": second_g},
        "variance": {"adaptive": var_a, "gauss": var_g},
        "sd": {"adaptive": math.sqrt(var_a), "gauss": math.sqrt(var_g)},
        "raw_fourth": {"adaptive": fourth_a, "gauss": fourth_g},
        "central_fourth": {
            "adaptive": central_fourth(fourth_a, third_a, second_a, mean_a),
            "gauss": central_fourth(fourth_g, third_g, second_g, mean_g),
        },
        "quantiles": {"adaptive": quantiles_a, "gauss": quantiles_g},
    }


def _quantiles(
    pieces: list[tuple[float, float]],
    successes: float,
    exposure: float,
    center: float,
    mass: float,
    *,
    method: str,
    nodes: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> list[float]:
    function = _integrand("mass", successes, exposure, center)
    cumulative: list[tuple[float, float]] = [(-TAIL_LIMIT, 0.0)]
    total = 0.0
    for left, right in pieces:
        if method == "quad":
            total += _quad_piece(function, left, right)
        else:
            assert nodes is not None and weights is not None
            total += _gl_piece(function, left, right, nodes, weights)
        cumulative.append((right, total))
    found: list[float] = []
    for prob in POSTERIOR_PROBS:
        target = float(prob) * mass
        for (left, c_left), (right, c_right) in zip(cumulative[:-1], cumulative[1:]):
            if c_right >= target or right == cumulative[-1][0]:
                def gap(t: float, base: float = c_left, left_edge: float = left) -> float:
                    if method == "quad":
                        piece = _quad_piece(function, left_edge, t)
                    else:
                        assert nodes is not None and weights is not None
                        piece = _gl_piece(function, left_edge, t, nodes, weights)
                    return base + piece - target
                found.append(float(rate_from_score(brentq(gap, left, right))))
                break
    return found


def relative_gap(left: float, right: float) -> float:
    scale = max(abs(left), abs(right), 1e-30)
    return abs(left - right) / scale


def _cdf_grid(*, successes: float, exposure: float, size: int = 200_001) -> tuple[np.ndarray, np.ndarray, float]:
    """Monotone CDF of the posterior of the normal score on [-12, 12]."""
    center = _weight_center(successes, exposure)
    scores = np.linspace(-TAIL_LIMIT, TAIL_LIMIT, size)
    y = np.asarray(log_rate(scores), dtype=float)
    log_h = -0.5 * scores ** 2 + successes * y - exposure * np.exp(y) - center - 0.5 * math.log(2.0 * math.pi)
    weight = np.exp(np.clip(log_h, -745.0, None))
    step = float(scores[1] - scores[0])
    piece = (weight[:-1] + weight[1:]) * 0.5 * step
    cumulative = np.concatenate([[0.0], np.cumsum(piece)])
    total = float(cumulative[-1])
    if total <= 0.0:
        raise RuntimeError("posterior mass on [-12, 12] is not positive")
    return scores, cumulative / total, center


def inverse_rate(uniforms: np.ndarray, *, successes: float, exposure: float) -> np.ndarray:
    """Inverse-CDF sample of λ for one (S, E) pair."""
    scores, cdf, _center = _cdf_grid(successes=successes, exposure=exposure)
    u = np.clip(np.asarray(uniforms, dtype=float), 1e-12, 1.0 - 1e-12)
    return np.asarray(rate_from_score(np.interp(u, cdf, scores)), dtype=float)


def reference_record() -> dict[str, Any]:
    """Quadrature agreement for the public table. Holds nothing by itself."""
    slopes = segment_slopes()
    if not np.all(slopes > 0.0):
        raise RuntimeError("a log-score slope is not positive")
    posterior = integrate_posterior(successes=S_PUBLIC, exposure=E_PUBLIC)
    prior = integrate_posterior(successes=0.0, exposure=0.0)
    mean_gap = abs(posterior["mean"]["adaptive"] - posterior["mean"]["gauss"])
    mass = posterior["mass"]["adaptive"]
    mean_tail = posterior["tails"]["mean"] / mass + abs(posterior["mean"]["adaptive"]) * posterior["tails"]["mass"] / mass
    sd_a = posterior["sd"]["adaptive"]
    sd_g = posterior["sd"]["gauss"]
    log_sd_gap = abs(math.log(sd_a) - math.log(sd_g))
    relative_tail = posterior["tails"]["mass"] / mass
    kappa_a = posterior["central_fourth"]["adaptive"] / posterior["variance"]["adaptive"] ** 2
    kappa_g = posterior["central_fourth"]["gauss"] / posterior["variance"]["gauss"] ** 2
    fourth_tail = posterior["tails"]["fourth"] / posterior["adaptive"]["fourth"]
    quantile_gaps = [
        relative_gap(left, right)
        for left, right in zip(posterior["quantiles"]["adaptive"], posterior["quantiles"]["gauss"])
    ]
    # Z = ∫ w on [-12, 12]. w includes the stability shift c, so Z is not 1.
    # The second-moment integrand is λ^2 w. Dividing by Z is E[λ^2] on that window.
    z_adaptive = float(posterior["adaptive"]["mass"])
    z_gauss = float(posterior["gauss"]["mass"])
    raw_second_adaptive = float(posterior["adaptive"]["second"])
    raw_second_gauss = float(posterior["gauss"]["second"])
    second_adaptive = float(posterior["second"]["adaptive"])
    second_gauss = float(posterior["second"]["gauss"])
    z_gap = relative_gap(z_adaptive, z_gauss)
    raw_second_gap = relative_gap(raw_second_adaptive, raw_second_gauss)
    second_gap = relative_gap(second_adaptive, second_gauss)
    integrator_tolerance = 1e-8
    tail_tolerance = 1e-12
    return {
        "slopes": [float(value) for value in slopes],
        "slopes_positive": bool(np.all(slopes > 0.0)),
        "posterior": posterior,
        "prior_sd": {"adaptive": prior["sd"]["adaptive"], "gauss": prior["sd"]["gauss"]},
        "mean_se": float(mean_gap + mean_tail),
        "log_sd_offset_se": float(log_sd_gap + relative_tail),
        "kappa": {"adaptive": float(kappa_a), "gauss": float(kappa_g)},
        "fourth_tail_relative": float(fourth_tail),
        "quantile_relative_gaps": quantile_gaps,
        "mean_relative_gap": relative_gap(posterior["mean"]["adaptive"], posterior["mean"]["gauss"]),
        "sd_relative_gap": relative_gap(sd_a, sd_g),
        "moment_tail_relative": {
            name: posterior["tails"][name] / posterior["adaptive"][name]
            for name in ("mass", "mean", "second")
        },
        "normalizing_constant": {
            "semantics": (
                "Integral of w(t)=phi(t)*exp(S*y(t)-E*exp(y(t))-c) on [-12, 12]. "
                "c is the stability shift max log w, so this integral is the normalizing "
                "constant of the stabilized weight, not 1."
            ),
            "adaptive": z_adaptive,
            "gauss_legendre_200": z_gauss,
            "relative_gap": z_gap,
            "tolerance": integrator_tolerance,
            "pass": z_gap <= integrator_tolerance,
        },
        "second_moment": {
            "semantics": (
                "E[lambda^2] on [-12, 12], equal to the integral of lambda^2*w "
                "divided by the normalizing constant from the same integrator."
            ),
            "adaptive": second_adaptive,
            "gauss_legendre_200": second_gauss,
            "relative_gap": second_gap,
            "tolerance": integrator_tolerance,
            "pass": second_gap <= integrator_tolerance,
            "unnormalized_integral": {
                "semantics": "Integral of lambda^2*w(t) on [-12, 12], before dividing by the normalizing constant.",
                "adaptive": raw_second_adaptive,
                "gauss_legendre_200": raw_second_gauss,
                "relative_gap": raw_second_gap,
                "tolerance": integrator_tolerance,
                "pass": raw_second_gap <= integrator_tolerance,
            },
        },
        "tail_bound_relative": {
            "semantics": (
                "Analytic upper bound on the integral outside [-12, 12], divided by "
                "the adaptive integral of the same unnormalized integrand on [-12, 12]. "
                "This is not the gap between the two integrators."
            ),
            "order_0_normalizing_constant": posterior["tails"]["mass"] / z_adaptive,
            "order_1_unnormalized_mean": posterior["tails"]["mean"] / float(posterior["adaptive"]["mean"]),
            "order_2_unnormalized_second": posterior["tails"]["second"] / raw_second_adaptive,
            "tolerance": tail_tolerance,
        },
    }


def assert_reference_quality(record: dict[str, Any]) -> None:
    """Hold the public rate if the two integrators or the tails disagree."""
    if not record["slopes_positive"]:
        raise RuntimeError("a log-score slope is not positive")
    if record["mean_relative_gap"] > 1e-8:
        raise RuntimeError("posterior means disagree beyond 1e-8")
    if record["mean_relative_gap"] > 1e-6 or record["sd_relative_gap"] > 1e-6:
        raise RuntimeError("posterior mean or sd integrators disagree")
    if max(record["quantile_relative_gaps"]) > 1e-8:
        raise RuntimeError("posterior quantile integrators disagree")
    if not record["normalizing_constant"]["pass"]:
        raise RuntimeError("normalizing constants disagree")
    if not record["second_moment"]["pass"] or not record["second_moment"]["unnormalized_integral"]["pass"]:
        raise RuntimeError("second moments disagree")
    tails = record["tail_bound_relative"]
    if any(tails[name] >= tails["tolerance"] for name in (
        "order_0_normalizing_constant",
        "order_1_unnormalized_mean",
        "order_2_unnormalized_second",
    )):
        raise RuntimeError("a tail bound is not under 1e-12")
    if record["fourth_tail_relative"] >= 1e-12:
        raise RuntimeError("fourth-moment tail is not bounded")
    for name, relative in record["moment_tail_relative"].items():
        if relative >= 1e-12:
            raise RuntimeError(f"{name} tail is not bounded")
    prior_scale = abs(record["prior_sd"]["adaptive"])
    prior_gap = abs(record["prior_sd"]["adaptive"] - record["prior_sd"]["gauss"]) / prior_scale
    if prior_gap > 1e-6:
        raise RuntimeError("prior sd integrators disagree")


def rate_gate(record: dict[str, Any] | None = None) -> dict[str, Any]:
    """One-law posterior of λ. κ is this law's fourth moment, not 9."""
    if record is None:
        record = reference_record()
    assert_reference_quality(record)
    posterior = record["posterior"]
    mean = float(posterior["mean"]["adaptive"])
    sd = float(posterior["sd"]["adaptive"])
    kappa = 0.5 * (float(record["kappa"]["adaptive"]) + float(record["kappa"]["gauss"]))
    quantiles = [float(value) for value in posterior["quantiles"]["adaptive"]]
    return {
        "functional": "moment",
        "moments_finite": True,
        "fourth_moment_finite": True,
        "fourth_standardized_moment": kappa,
        "active": True,
        "code": "S-MECH",
        "tol_sd": 0.0,
        "mean": mean,
        "sd": sd,
        "mean_se": float(record["mean_se"]),
        "scale": {
            "active": True,
            "log_sd_offsets": [0.0],
            "log_sd_offset_se": [float(record["log_sd_offset_se"])],
            "log_sd_se": 0.0,
            "quantiles": quantiles,
            "qdist_tol": 0.0,
            "wide_side": "fail",
        },
        "policy": "scored",
        "expert_target_identified": True,
        "value_gate_complete": True,
        "model": (
            "Public posterior of one pump failure rate. "
            "The likelihood is 6 log λ − 200 λ and the prior is the published quantile function Q."
        ),
    }


def sealed_j1_oracle(record: dict[str, Any] | None = None) -> dict[str, Any]:
    """Scored J1 oracle. The class-κ fields stay unset."""
    if record is None:
        record = reference_record()
    gate = rate_gate(record)
    return {
        "pack": "J1",
        "screened": True,
        "value_policy": "scored",
        "value_claim": "scored",
        "expert_target_identified": True,
        "value_gate_complete": True,
        "prior_rate_sd": float(record["prior_sd"]["adaptive"]),
        "gates": {"rate": gate},
        "mechanism": {"gates": {"rate": gate}, "screened": True},
    }
