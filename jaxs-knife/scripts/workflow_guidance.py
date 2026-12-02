"""Decision helpers for model diagnostics, approximation checks, and workflow gates.

Pure functions. No prints. Pareto-k imports arviz-stats only when called.
The numeric sketches (5 groups, 10 predictors, 100 ratios) are labeled
in the docstrings. They are not universal thresholds.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from numpy.typing import NDArray


# ==================================================
# Shared PSIS bands
# ==================================================

# Same cutoffs as ``check_diagnostics`` LOO ratings. Not a new policy.
PSIS_K_INVESTIGATE: float = 0.5
PSIS_K_FAIL: float = 0.7

# arviz-stats 1.3 psislw at r_eff=1 uses a tail of floor(n/5) and rejects
# a tail shorter than 5, so n < 25 cannot be fit. That is an API floor.
PSIS_MIN_RATIOS_TO_FIT: int = 25


def psis_good_k(n_draws: int) -> float:
    """Sample-size-dependent PSIS threshold ``min(1 − 1/log10 S, 0.7)``.

    Vehtari et al. (2024, JMLR 25(72)); the same expression as
    ``arviz_stats.loo.loo_helper._warn_pareto_k`` in arviz-stats 1.3.
    """
    if n_draws <= 1:
        return PSIS_K_FAIL
    return min(1.0 - 1.0 / math.log10(n_draws), PSIS_K_FAIL)


# Equal-tailed 94% matches the reporting range. Descriptive only.
REFERENCE_ETI_MASS: float = 0.94
REFERENCE_MIN_DRAWS: int = 20

FEW_GROUP_SKETCH: int = 5
MANY_PREDICTOR_SKETCH: int = 10

_APPROX_METHODS = frozenset({"pathfinder", "laplace", "vi"})
_FLAT_LOG_RATIO_SPAN: float = 1e-8


# ==================================================
# Variances and scales
# ==================================================


def _finite_float(name: str, value: float) -> float:
    """Coerce ``value`` to a finite float or raise ValueError."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def parameterization_preference(
    within_group_variance: float,
    between_group_variance: float,
    *,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """Choose centered vs. non-centered from data informativeness.

    ``within_group_variance`` is the variance of the group parameter from
    that group's observations alone (for a normal mean, σ²/n). It is not
    the hierarchical posterior variance of θ, which is already shrunk.
    ``between_group_variance`` is τ².

    Within-group variance larger than τ² means the data are weak relative
    to the hierarchical scale: non-centered. The opposite: centered.
    Exact ties return ``either``. A ratio near 1 is still a side; the
    sampler (divergences vs. ESS), not an observation count, settles a
    near-tie.

    Parameters
    ----------
    within_group_variance : float
        Unpooled variance of the group parameter. Finite and ≥ 0.
    between_group_variance : float
        Hierarchical scale variance τ². Finite and ≥ 0.
    logger : logging.Logger, optional
        Injected logger.

    Returns
    -------
    dict
        ``preference`` is ``non-centered``, ``centered``, or ``either``.
        ``variance_ratio`` is within/between, or None when τ² is 0.
    """
    within = _finite_float("within_group_variance", within_group_variance)
    between = _finite_float("between_group_variance", between_group_variance)
    if within < 0.0 or between < 0.0:
        raise ValueError("variances must be >= 0")
    if within == 0.0 and between == 0.0:
        raise ValueError("both variances are 0; there is no scale to compare")
    if between == 0.0 or within > between:
        preference = "non-centered"
    elif within < between:
        preference = "centered"
    else:
        preference = "either"
    ratio: Optional[float] = None if between == 0.0 else within / between
    if logger is not None:
        logger.info(
            "parameterization preference=%s variance_ratio=%s",
            preference,
            ratio,
        )
    return {
        "preference": preference,
        "within_group_variance": within,
        "between_group_variance": between,
        "variance_ratio": ratio,
    }


def parameterization_by_group(
    within_group_variances: Sequence[float],
    between_group_variance: float,
    *,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """One parameterization comparison per group.

    Mixed ``centered`` and ``non-centered`` results mean a single
    parameterization is a compromise. ``either`` does not by itself
    make the design mixed.

    Parameters
    ----------
    within_group_variances : sequence of float
        Unpooled variance of each group's parameter.
    between_group_variance : float
        Shared τ².
    logger : logging.Logger, optional
        Injected logger.

    Returns
    -------
    dict
        ``preferences`` aligned with the input, and ``mixed``.
    """
    if len(within_group_variances) == 0:
        raise ValueError("within_group_variances is empty")
    preferences: List[str] = []
    for variance in within_group_variances:
        choice = parameterization_preference(
            variance,
            between_group_variance,
            logger=logger,
        )
        preferences.append(str(choice["preference"]))
    sides = set(preferences)
    mixed = "centered" in sides and "non-centered" in sides
    return {
        "preferences": preferences,
        "mixed": mixed,
        "between_group_variance": float(between_group_variance),
    }


def few_group_scale_regime(
    n_groups: int,
    *,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """Classify the few-group sketch for a hierarchical scale.

    ``n_groups <= 5`` (and at least 2) is a sketch, not a switch.
    Inside the sketch, a zero-avoiding prior is the default only when
    the groups are believed to differ and tau = 0 is not itself the
    hypothesis. If tau = 0 is the question, the prior needs mass at 0.
    One group is not a hierarchical scale. More than 5 groups is
    outside the sketch: that is not a veto of a zero-avoiding prior.
    Assumptions and risks stay in priors.md.

    Parameters
    ----------
    n_groups : int
        Number of exchangeable groups. ≥ 1.
    logger : logging.Logger, optional
        Injected logger.

    Returns
    -------
    dict
        ``in_few_group_sketch`` and a one-line ``note``.
    """
    if isinstance(n_groups, bool) or not isinstance(n_groups, int):
        raise ValueError("n_groups must be an int")
    if n_groups < 1:
        raise ValueError("n_groups must be >= 1")
    in_sketch = 2 <= n_groups <= FEW_GROUP_SKETCH
    if n_groups == 1:
        note = "One group is not a hierarchical scale."
    elif in_sketch:
        note = (
            "Few-group sketch only: zero-avoiding is the default when "
            "groups are believed to differ and tau = 0 is not the "
            "hypothesis. If tau = 0 is the question, use a prior with "
            "mass at 0. See priors.md."
        )
    else:
        note = (
            "Outside the few-group sketch. That is not a veto of a "
            "zero-avoiding prior; see whether the data inform the scale."
        )
    if logger is not None:
        logger.info("few-group sketch n_groups=%s in_sketch=%s", n_groups, in_sketch)
    return {
        "n_groups": n_groups,
        "sketch": FEW_GROUP_SKETCH,
        "in_few_group_sketch": in_sketch,
        "note": note,
    }


def independent_slope_prior_scale(
    n_predictors: int,
    coefficient_sd: float = 2.5,
    *,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """Prior SD of a standardized linear predictor under independent normals.

    Assumes predictors with SD 1 and a row whose coordinates are order 1,
    so ``Var(x·β) ≈ n_predictors * coefficient_sd²``. The intercept is
    not included; pass the slope count. The scientific warning is this
    SD (and the prior predictive it induces). ``n_predictors >= 10``
    only marks a case large enough to check.

    Parameters
    ----------
    n_predictors : int
        Number of slope coefficients. ≥ 1.
    coefficient_sd : float, optional
        Marginal prior SD of each slope. Default 2.5. Must be > 0.
    logger : logging.Logger, optional
        Injected logger.

    Returns
    -------
    dict
        ``linear_predictor_sd`` and ``meets_count_sketch``. No key tells
        the caller to adopt a particular shrinkage family.
    """
    if isinstance(n_predictors, bool) or not isinstance(n_predictors, int):
        raise ValueError("n_predictors must be an int")
    if n_predictors < 1:
        raise ValueError("n_predictors must be >= 1")
    scale = _finite_float("coefficient_sd", coefficient_sd)
    if scale <= 0.0:
        raise ValueError("coefficient_sd must be > 0")
    linear_sd = scale * math.sqrt(n_predictors)
    meets = n_predictors >= MANY_PREDICTOR_SKETCH
    if logger is not None:
        logger.info(
            "independent slope prior linear_predictor_sd=%s n=%s",
            linear_sd,
            n_predictors,
        )
    return {
        "n_predictors": n_predictors,
        "coefficient_sd": scale,
        "linear_predictor_sd": linear_sd,
        "count_sketch": MANY_PREDICTOR_SKETCH,
        "meets_count_sketch": meets,
    }


def regularized_horseshoe_tau0(
    n_obs: int,
    n_predictors: int,
    n_relevant: float,
    residual_scale: float,
    *,
    logger: Optional[logging.Logger] = None,
) -> float:
    """Global-scale guess τ₀ for the regularized horseshoe.

    τ₀ = (p₀ / (p − p₀)) · σ / √n, from Piironen and Vehtari (2017).
    ``n_relevant`` is a prior guess of how many slopes are far from zero,
    not a value fit to ``y``. For a Gaussian outcome ``residual_scale``
    is a prior guess of σ. For a logit likelihood pass the pseudo-scale
    1/√(μ(1−μ)) at a prior base rate μ (2 at μ = 0.5); do not plug in a
    residual SD computed from the same binary ``y``. ``p₀`` near ``p``
    means the problem is dense: use a
    shared hierarchical scale instead of inflating τ₀.

    Parameters
    ----------
    n_obs : int
        Number of observations. ≥ 1.
    n_predictors : int
        Number of slopes the horseshoe covers. ≥ 2.
    n_relevant : float
        Prior guess p₀. Strictly between 0 and ``n_predictors``.
    residual_scale : float
        σ, or the logit pseudo-scale. > 0.
    logger : logging.Logger, optional
        Injected logger.

    Returns
    -------
    float
        τ₀ on the scale of the standardized coefficients.
    """
    if isinstance(n_obs, bool) or not isinstance(n_obs, int) or n_obs < 1:
        raise ValueError("n_obs must be an int >= 1")
    if isinstance(n_predictors, bool) or not isinstance(n_predictors, int):
        raise ValueError("n_predictors must be an int")
    if n_predictors < 2:
        raise ValueError("n_predictors must be >= 2")
    relevant = _finite_float("n_relevant", n_relevant)
    if not 0.0 < relevant < float(n_predictors):
        raise ValueError("n_relevant must lie strictly between 0 and n_predictors")
    sigma = _finite_float("residual_scale", residual_scale)
    if sigma <= 0.0:
        raise ValueError("residual_scale must be > 0")
    tau0 = (relevant / (float(n_predictors) - relevant)) * sigma / math.sqrt(n_obs)
    if logger is not None:
        logger.info("regularized horseshoe tau0=%s", tau0)
    return tau0


# ==================================================
# Lagged-outcome replication
# ==================================================


def lagged_replication_kind(
    *,
    conditions_on_observed_lags: bool,
    resimulates_own_lags: bool,
    logger: Optional[logging.Logger] = None,
) -> str:
    """Name which PPC a lagged-outcome replicate actually is.

    Parameters
    ----------
    conditions_on_observed_lags : bool
        Each step conditions on the observed history.
    resimulates_own_lags : bool
        Replicated lags are fed forward.
    logger : logging.Logger, optional
        Injected logger.

    Returns
    -------
    str
        ``one-step``, ``sequential``, ``marginal``, or ``ambiguous``.
        ``marginal`` never uses a lag. ``ambiguous`` claims both.
    """
    if not isinstance(conditions_on_observed_lags, bool) or not isinstance(
        resimulates_own_lags, bool
    ):
        raise ValueError("lag flags must be bool")
    if conditions_on_observed_lags and resimulates_own_lags:
        kind = "ambiguous"
    elif conditions_on_observed_lags:
        kind = "one-step"
    elif resimulates_own_lags:
        kind = "sequential"
    else:
        kind = "marginal"
    if logger is not None:
        logger.info("lagged replication kind=%s", kind)
    return kind


# ==================================================
# Approximation quality
# ==================================================


def estimand_reference_agreement(
    approximation: NDArray[np.floating[Any]],
    reference: NDArray[np.floating[Any]],
    *,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """Describe how one estimand differs between an approximation and NUTS.

    Descriptive only. ``ok`` is always False. A finite comparison of two
    samples needs a tolerance, and no source gives one. If a NUTS fit that
    passed its own gates exists, that fit is the posterior to report.
    Overlapping intervals are not evidence the approximation is right:
    an approximation with 1/10 of the reference SD and the same mean
    overlaps on every mean-in-interval test.

    Parameters
    ----------
    approximation : ndarray
        Draws of the estimand from the approximation.
    reference : ndarray
        Draws of the same estimand from a NUTS fit that passed its own gates.
    logger : logging.Logger, optional
        Injected logger.

    Returns
    -------
    dict
        Mean shift and 94% equal-tailed endpoint shifts in reference SD
        units, and the SD ratio. ``ok`` is False.
    """
    approx = np.asarray(approximation, dtype=float).ravel()
    nuts = np.asarray(reference, dtype=float).ravel()
    approx = approx[np.isfinite(approx)]
    nuts = nuts[np.isfinite(nuts)]
    tail = (1.0 - REFERENCE_ETI_MASS) / 2.0
    if approx.size < REFERENCE_MIN_DRAWS or nuts.size < REFERENCE_MIN_DRAWS:
        result: Dict[str, Any] = {
            "ok": False,
            "diagnostic": "nuts-reference",
            "note": (
                f"Need at least {REFERENCE_MIN_DRAWS} finite draws on each side "
                "to describe the difference."
            ),
        }
        if logger is not None:
            logger.info("estimand reference agreement skipped: too few draws")
        return result
    approx_lo, approx_hi = (float(v) for v in np.quantile(approx, [tail, 1.0 - tail]))
    nuts_lo, nuts_hi = (float(v) for v in np.quantile(nuts, [tail, 1.0 - tail]))
    approx_mean = float(np.mean(approx))
    nuts_mean = float(np.mean(nuts))
    approx_sd = float(np.std(approx, ddof=1))
    nuts_sd = float(np.std(nuts, ddof=1))
    scale = nuts_sd if nuts_sd > 0.0 else float("nan")
    if logger is not None:
        logger.info("estimand reference comparison computed (descriptive)")
    return {
        "ok": False,
        "diagnostic": "nuts-reference",
        "approximation_mean": approx_mean,
        "reference_mean": nuts_mean,
        "mean_shift_in_reference_sd": (approx_mean - nuts_mean) / scale,
        "sd_ratio": approx_sd / scale,
        "eti94_lower_shift_in_reference_sd": (approx_lo - nuts_lo) / scale,
        "eti94_upper_shift_in_reference_sd": (approx_hi - nuts_hi) / scale,
        "approximation_eti94": [approx_lo, approx_hi],
        "reference_eti94": [nuts_lo, nuts_hi],
        "note": (
            "Descriptive comparison only; it does not clear the approximation. "
            "Report the NUTS fit, or form importance ratios and use Pareto-k."
        ),
    }


def _pareto_block(
    *,
    max_k: Optional[float],
    n_bad: int,
    n_marginal: int,
    n_nonfinite: int,
    ok: bool,
) -> Dict[str, Any]:
    """Serializable Pareto-k sub-block. One k, not one k per observation."""
    return {
        "max": max_k,
        "n_bad": n_bad,
        "n_marginal": n_marginal,
        "n_nonfinite": n_nonfinite,
        "ok": ok,
    }


def pareto_k_from_log_ratios(
    log_ratios: NDArray[np.floating[Any]],
    *,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """PSIS Pareto-k for importance log-ratios ``log p(θ|y) − log q(θ)``.

    This is not LOO Pareto-k. ``arviz_stats`` ``psislw`` negates its input
    before fitting the right tail, so the call passes ``-(log p − log q)``
    and the fitted tail is the heavy importance weights. Checked against
    arviz-stats 1.3. Relative efficiency is 1 because the draws come from
    ``q``, not from an MCMC chain.

    The ratios must be paired per draw, on the same coordinates for ``p``
    and ``q``, from draws of ``q`` before any importance resampling.
    Normalizing constants cancel. The code cannot check any of that.

    Fewer than 25 ratios cannot be fit and do not pass. Identical ratios
    on at least 25 draws pass (``q ∝ p`` on those draws). A non-finite
    ratio or k fails. k above ``psis_good_k(S)`` fails. 0.5 < k ≤ good_k
    is ``investigate``, which only exists when S > 100.

    Parameters
    ----------
    log_ratios : ndarray
        One log importance ratio per draw.
    logger : logging.Logger, optional
        Injected logger.

    Returns
    -------
    dict
        ``ok``, ``investigate``, ``diagnostic``, ``pareto_k``, ``note``.
    """
    try:
        ratios = np.asarray(log_ratios, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise ValueError("log_ratios must be a numeric array") from exc
    n_nonfinite = int(ratios.size - np.isfinite(ratios).sum())
    if ratios.size == 0 or n_nonfinite:
        note = "Importance ratios are missing or non-finite."
        if logger is not None:
            logger.info("pareto-k importance ratios unusable: %s", note)
        return {
            "ok": False,
            "investigate": False,
            "diagnostic": "pareto-k",
            "flat_weights": False,
            "pareto_k": _pareto_block(
                max_k=None, n_bad=0, n_marginal=0, n_nonfinite=n_nonfinite, ok=False
            ),
            "note": note,
        }
    finite = ratios[np.isfinite(ratios)]
    if int(finite.size) < PSIS_MIN_RATIOS_TO_FIT:
        note = (
            f"{int(finite.size)} finite importance ratios cannot be fit "
            f"(this arviz-stats build needs at least {PSIS_MIN_RATIOS_TO_FIT}). "
            "The approximation is not cleared."
        )
        if logger is not None:
            logger.info("pareto-k skipped: too few ratios")
        return {
            "ok": False,
            "investigate": False,
            "diagnostic": "too-few-draws",
            "flat_weights": False,
            "pareto_k": _pareto_block(
                max_k=None, n_bad=0, n_marginal=0, n_nonfinite=0, ok=False
            ),
            "note": note,
        }
    if float(np.ptp(finite)) <= _FLAT_LOG_RATIO_SPAN:
        if logger is not None:
            logger.info("importance ratios have no tail; treating as flat")
        return {
            "ok": True,
            "investigate": False,
            "diagnostic": "pareto-k",
            "flat_weights": True,
            "good_k": psis_good_k(int(finite.size)),
            "pareto_k": _pareto_block(
                max_k=None, n_bad=0, n_marginal=0, n_nonfinite=0, ok=True
            ),
            "note": (
                "Importance ratios have no tail on these draws, so PSIS has "
                "nothing to fit. That is a pass, not a missing check."
            ),
        }
    try:
        import xarray as xr
        import arviz_stats  # noqa: F401  # registers DataArray.azstats
    except ImportError:
        if logger is not None:
            logger.warning("arviz_stats is not importable; Pareto-k unavailable")
        return {
            "ok": False,
            "investigate": False,
            "diagnostic": "unavailable",
            "flat_weights": False,
            "pareto_k": _pareto_block(
                max_k=None, n_bad=0, n_marginal=0, n_nonfinite=0, ok=False
            ),
            "note": "arviz-stats is required to compute Pareto-k on importance ratios.",
        }
    weights = xr.DataArray(-finite, dims=["draw"])
    try:
        _smoothed, khat = weights.azstats.psislw(dim="draw", r_eff=1.0)
        k_value = float(np.asarray(khat))
    except ValueError as exc:
        message = str(exc)
        if "tail values are the same" in message:
            return {
                "ok": True,
                "investigate": False,
                "diagnostic": "pareto-k",
                "flat_weights": True,
                "pareto_k": _pareto_block(
                    max_k=None, n_bad=0, n_marginal=0, n_nonfinite=0, ok=True
                ),
                "note": (
                    "PSIS reported a degenerate tail. The ratios do not show "
                    "a discrepancy on these draws."
                ),
            }
        if logger is not None:
            logger.exception("psislw failed")
        return {
            "ok": False,
            "investigate": False,
            "diagnostic": "unavailable",
            "flat_weights": False,
            "pareto_k": _pareto_block(
                max_k=None, n_bad=0, n_marginal=0, n_nonfinite=0, ok=False
            ),
            "note": f"PSIS failed: {message}",
        }
    if not math.isfinite(k_value):
        if logger is not None:
            logger.info("importance-ratio Pareto-k is non-finite")
        return {
            "ok": False,
            "investigate": False,
            "diagnostic": "pareto-k",
            "flat_weights": False,
            "pareto_k": _pareto_block(
                max_k=None, n_bad=0, n_marginal=0, n_nonfinite=1, ok=False
            ),
            "note": "Pareto-k on the importance ratios is non-finite. Do not pass the approximation.",
        }
    good_k = psis_good_k(int(finite.size))
    n_bad = int(k_value > good_k)
    n_marginal = int(PSIS_K_INVESTIGATE < k_value <= good_k)
    ok = n_bad == 0
    investigate = bool(n_marginal)
    if n_bad:
        note = (
            f"Importance-ratio Pareto-k {k_value:.2f} is above "
            f"min(1 - 1/log10 S, 0.7) = {good_k:.2f} at S = {int(finite.size)}. "
            "Do not report the approximation as the posterior."
        )
    elif investigate:
        note = (
            f"Importance-ratio Pareto-k is between 0.5 and {good_k:.2f}. "
            "Investigate before treating the approximation as the posterior."
        )
    else:
        note = f"Importance-ratio Pareto-k is at or below {min(good_k, PSIS_K_INVESTIGATE):.2f}."
    if logger is not None:
        logger.info("importance-ratio Pareto-k=%s good_k=%s ok=%s", k_value, good_k, ok)
    return {
        "ok": ok,
        "investigate": investigate,
        "diagnostic": "pareto-k",
        "flat_weights": False,
        "good_k": good_k,
        "pareto_k": _pareto_block(
            max_k=k_value,
            n_bad=n_bad,
            n_marginal=n_marginal,
            n_nonfinite=0,
            ok=ok,
        ),
        "note": note,
    }


def assess_approximation(
    method: str,
    *,
    role: str,
    log_ratios: Optional[NDArray[np.floating[Any]]] = None,
    approximation_draws: Optional[NDArray[np.floating[Any]]] = None,
    reference_draws: Optional[NDArray[np.floating[Any]]] = None,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """Quality gate for Pathfinder, Laplace, or VI used as the posterior.

    NUTS, and any approximation used only as an init, are not required to
    carry this check. The NUTS chain floor is a different gate and stays
    waived for these methods. A final approximation needs Pareto-k on the
    importance ratios. A NUTS reference is reported descriptively and
    never clears the gate.

    Parameters
    ----------
    method : str
        Canonical label: ``nuts``, ``pathfinder``, ``laplace``, or ``vi``.
    role : str
        ``init`` or ``final``.
    log_ratios : ndarray, optional
        ``log p(θ|y) − log q(θ)`` per draw.
    approximation_draws : ndarray, optional
        Named-estimand draws from the approximation.
    reference_draws : ndarray, optional
        Named-estimand draws from a passing NUTS fit.
    logger : logging.Logger, optional
        Injected logger.

    Returns
    -------
    dict
        ``required``, ``ok``, ``role``, ``inference_method``, ``diagnostic``.
    """
    label = str(method).strip().lower()
    use_role = "init" if str(role).strip().lower() == "init" else "final"
    if label not in _APPROX_METHODS or use_role == "init":
        note = (
            "Init-only approximation. Diagnose the NUTS fit. This waiver is "
            "not a quality bill for a reported approximation."
            if label in _APPROX_METHODS
            else "NUTS uses the convergence gates, not the approximation-quality check."
        )
        if logger is not None:
            logger.info("approximation quality not required method=%s role=%s", label, use_role)
        return {
            "required": False,
            "ok": True,
            "role": use_role,
            "inference_method": label,
            "diagnostic": "not-required",
            "investigate": False,
            "note": note,
        }
    if log_ratios is not None:
        fitted = pareto_k_from_log_ratios(log_ratios, logger=logger)
        fitted["required"] = True
        fitted["role"] = use_role
        fitted["inference_method"] = label
        return fitted
    if approximation_draws is not None and reference_draws is not None:
        agreement = estimand_reference_agreement(
            approximation_draws,
            reference_draws,
            logger=logger,
        )
        if logger is not None:
            logger.info("approximation quality: nuts-reference is descriptive only")
        return {
            "required": True,
            "ok": False,
            "role": use_role,
            "inference_method": label,
            "diagnostic": "nuts-reference",
            "investigate": False,
            "reference": agreement,
            "note": str(agreement.get("note", "")),
        }
    if logger is not None:
        logger.info("final approximation missing quality diagnostic method=%s", label)
    return {
        "required": True,
        "ok": False,
        "role": use_role,
        "inference_method": label,
        "diagnostic": "missing",
        "investigate": False,
        "note": (
            "Pathfinder, Laplace, or VI is the reported posterior and has no "
            "importance-ratio Pareto-k. The chain-floor exemption does not "
            "clear it."
        ),
    }
