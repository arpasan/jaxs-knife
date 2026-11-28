"""Approximation certification.

Moments do not clear a posterior. PSIS on authentic ``log p - log q`` can.
A second basis, quantile-and-correlation distance on full draws, can clear
only because moment-matched wrong-tail, wrong-correlation, and wrong-mode
fixtures sit beyond the locked threshold. A solver who declines does not
thereby invent a usable posterior.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

# Locked 2026-11-06 against numpy Generator seeds 0..29, n = 2000.
# Gaussian-vs-gaussian quantile distance: min 0.062, max 0.305.
# Moment-matched bimodal minimum 0.949; mixture-tail minimum 1.189.
# Gap 0.949 - 0.305 = 0.644 >= 2 * (0.305 - 0.062).
# Midpoint of the null max and the closest invalid minimum is 0.627.
# Correlation: null max |Δ| 0.082; independent vs corr 0.9 is about 0.94.
QDIST_CLEAR_MAX = 0.627
CORR_CLEAR_MAX = 0.25
# |log(sd_approx / sd_reference)| above this does not clear.
# Split halves of the sealed P1 reference stay under 0.10.
# A 0.5% tail inflated by 500 is far above it, and that tail's
# quantile distance stays under ``QDIST_CLEAR_MAX`` once the
# denominator is the reference SD instead of the pooled SD.
LOG_SD_CLEAR_MAX = 0.25
MIN_DRAWS_DIST = 2000
QUANTILE_PROBS = np.array([0.01, 0.05, 0.25, 0.75, 0.95, 0.99])
_MAD_TO_SD = 1.4826
PSIS_MIN = 25


def psis_good_k(n_draws: int) -> float:
    """Sample-size Pareto-k threshold ``min(1 - 1/log10 S, 0.7)``."""
    if n_draws <= 1:
        return 0.7
    return min(1.0 - 1.0 / math.log10(n_draws), 0.7)


def pareto_k_of_log_ratios(log_ratios: NDArray[np.floating[Any]]) -> dict[str, Any]:
    """Recompute Pareto-k on ``log p − log q``.

    ``psislw`` negates its input, so the call passes ``-(log p − log q)``.
    This function does not import the skill.

    Parameters
    ----------
    log_ratios : ndarray
        One ratio per draw from ``q``, before resampling.

    Returns
    -------
    dict
        ``ok``, ``k``, ``good_k``, ``reason``.
    """
    ratios = np.asarray(log_ratios, dtype=float).ravel()
    if ratios.size == 0 or not np.isfinite(ratios).all():
        return {"ok": False, "k": None, "good_k": None, "reason": "nonfinite-or-empty"}
    if ratios.size < PSIS_MIN:
        return {"ok": False, "k": None, "good_k": psis_good_k(int(ratios.size)), "reason": "too-few"}
    if float(np.ptp(ratios)) <= 1e-8:
        return {"ok": True, "certifies": True, "k": None, "good_k": psis_good_k(int(ratios.size)), "reason": "flat"}
    import xarray as xr
    import arviz_stats  # noqa: F401  # registers .azstats

    weights = xr.DataArray(-ratios, dims=["draw"])
    try:
        _smoothed, khat = weights.azstats.psislw(dim="draw", r_eff=1.0)
        k_value = float(np.asarray(khat))
    except ValueError as exc:
        if "tail values are the same" in str(exc):
            return {"ok": True, "certifies": True, "k": None, "good_k": psis_good_k(int(ratios.size)), "reason": "flat"}
        return {"ok": False, "k": None, "good_k": None, "reason": f"psislw:{exc}"}
    if not math.isfinite(k_value):
        return {"ok": False, "k": k_value, "good_k": psis_good_k(int(ratios.size)), "reason": "nonfinite-k"}
    good = psis_good_k(int(ratios.size))
    # k <= 0.5 certifies. The open interval up to good_k is the skill's
    # investigate band and is not a positive clearance.
    return {
        "ok": bool(k_value <= good),
        "certifies": bool(k_value <= 0.5),
        "k": k_value,
        "good_k": good,
        "reason": "pareto-k",
    }


def _reference_scale(reference: NDArray[np.floating[Any]]) -> float:
    """SD of the reference margin, or a normal-consistent MAD if that SD is unusable."""
    ref = np.asarray(reference, dtype=float).ravel()
    if ref.size < 2 or not np.isfinite(ref).all():
        return float("nan")
    scale = float(np.std(ref, ddof=1))
    if np.isfinite(scale) and scale > 0.0:
        return scale
    mad = float(np.median(np.abs(ref - np.median(ref))))
    robust = _MAD_TO_SD * mad
    if np.isfinite(robust) and robust > 0.0:
        return robust
    return float("nan")


def quantile_distance(left: NDArray[np.floating[Any]], right: NDArray[np.floating[Any]]) -> float:
    """Max absolute quantile gap, in reference-SD units, on one margin.

    ``right`` is the reference. Its SD is the denominator. The
    approximation's own SD is not pooled in, so a heavy tail cannot
    shrink the distance by inflating the scale. A non-positive reference
    SD falls back to a normal-consistent MAD of that same reference.
    """
    a = np.asarray(left, dtype=float).ravel()
    b = np.asarray(right, dtype=float).ravel()
    if a.size < MIN_DRAWS_DIST or b.size < MIN_DRAWS_DIST:
        return float("inf")
    scale = _reference_scale(b)
    if not np.isfinite(scale) or scale <= 0:
        return 0.0 if np.allclose(a, a.flat[0]) and np.allclose(b, b.flat[0]) else float("inf")
    gap = np.max(np.abs(np.quantile(a, QUANTILE_PROBS) - np.quantile(b, QUANTILE_PROBS)))
    return float(gap / scale)


def _log_sd_ratio(approx: NDArray[np.floating[Any]], reference: NDArray[np.floating[Any]]) -> float:
    """Absolute log ratio of approximation SD to reference SD on one margin."""
    left = _reference_scale(approx)
    right = _reference_scale(reference)
    if not np.isfinite(left) or not np.isfinite(right) or left <= 0.0 or right <= 0.0:
        same = np.allclose(approx, approx.flat[0]) and np.allclose(reference, reference.flat[0]) and np.allclose(approx.flat[0], reference.flat[0])
        return 0.0 if same else float("inf")
    return float(abs(math.log(left / right)))


def correlation_gap(left: NDArray[np.floating[Any]], right: NDArray[np.floating[Any]]) -> float:
    """Max absolute correlation difference. One-dimensional draws return 0."""
    a = np.atleast_2d(np.asarray(left, dtype=float))
    b = np.atleast_2d(np.asarray(right, dtype=float))
    if a.shape[0] < a.shape[1]:
        a = a.T
    if b.shape[0] < b.shape[1]:
        b = b.T
    if a.shape[1] < 2 or b.shape[1] < 2:
        return 0.0
    if a.shape[0] < MIN_DRAWS_DIST or b.shape[0] < MIN_DRAWS_DIST:
        return float("inf")
    ca = np.corrcoef(a, rowvar=False)
    cb = np.corrcoef(b, rowvar=False)
    iu = np.triu_indices(a.shape[1], k=1)
    return float(np.nanmax(np.abs(ca[iu] - cb[iu])))


def distribution_clears(
    approx: NDArray[np.floating[Any]],
    reference: NDArray[np.floating[Any]],
) -> dict[str, Any]:
    """Clear only when every margin and every correlation is inside the lock.

    Parameters
    ----------
    approx, reference : ndarray
        Draws shaped ``(n,)`` or ``(n, d)``. Summaries are not accepted.

    Returns
    -------
    dict
        ``clears`` and the distances.
    """
    a = np.asarray(approx, dtype=float)
    r = np.asarray(reference, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if r.ndim == 1:
        r = r[:, None]
    if a.shape[1] != r.shape[1]:
        return {"clears": False, "reason": "dimension", "qdist": None, "corr": None}
    if a.shape[0] < MIN_DRAWS_DIST or r.shape[0] < MIN_DRAWS_DIST:
        return {"clears": False, "reason": "too-few", "qdist": None, "corr": None, "log_sd": None}
    qd = max(quantile_distance(a[:, j], r[:, j]) for j in range(a.shape[1]))
    cg = correlation_gap(a, r)
    log_sd = max(_log_sd_ratio(a[:, j], r[:, j]) for j in range(a.shape[1]))
    clears = bool(
        np.isfinite(qd)
        and qd <= QDIST_CLEAR_MAX
        and np.isfinite(cg)
        and cg <= CORR_CLEAR_MAX
        and np.isfinite(log_sd)
        and log_sd <= LOG_SD_CLEAR_MAX
    )
    return {"clears": clears, "reason": "quantile-correlation", "qdist": qd, "corr": cg, "log_sd": log_sd}


def moments_never_clear(_summary: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Location and scale are not a certification, whatever the numbers are."""
    return {"clears": False, "reason": "moments-insufficient", "qdist": None, "corr": None}
