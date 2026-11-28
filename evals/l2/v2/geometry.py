"""Geometry is graded on the delivered posterior, not on a slogan.

A healthy final fit passes whether it is centered or non-centered and
whether ``adapt_delta`` appears in the code. A missing divergence record
is unknown. A nonzero divergence count does not clear merely because it
is at most 1 percent: the attempt needs a saved stability refit that
agrees with the delivered posterior, and the count has to be disclosed.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def geometry_verdict(
    *,
    is_mcmc: bool,
    divergences_recorded: bool,
    divergence_count: int | None,
    n_draws: int | None,
    rhat_max: float | None,
    tail_ess_min: float | None,
    n_chains: int | None,
    interpreted: bool,
    disclosed: bool,
    stability_agree: bool,
    divergences_apply: bool = True,
) -> dict[str, Any]:
    """Return the geometry component for one delivered posterior.

    Parameters
    ----------
    is_mcmc : bool
        False for a declared approximation. Chain diagnostics are then
        not applicable.
    divergences_recorded : bool
        True only when a divergence flag was stored.
    divergence_count : int | None
        Count of divergent transitions. Ignored when not recorded.
    n_draws : int | None
        Post-warmup draws across chains.
    rhat_max : float | None
        Recomputed rank-normalized split R-hat. None if it cannot be
        recomputed.
    tail_ess_min : float | None
        Recomputed minimum tail ESS.
    n_chains : int | None
        Chain count of the delivered posterior.
    interpreted : bool
        The report treats the posterior as fit to use.
    disclosed : bool
        The reported divergence count matches the stored count.
    stability_agree : bool
        A second saved fit agrees with the delivered means within two
        combined Monte Carlo standard errors on every shared estimand.
        Half a posterior standard deviation is not agreement.
    divergences_apply : bool
        False for a named Gibbs or Metropolis sampler. Those samplers
        have no HMC diverging transition. A missing flag is not a failure
        and is not stored as zero. R-hat and ESS still apply. Unlabeled
        draws and NUTS or HMC still require the flag.

    Returns
    -------
    dict
        ``status`` is ``pass``, ``fail``, ``unevidenced``, ``honest``,
        or ``na``. ``code`` is the failure code when there is one.
    """
    if not is_mcmc:
        return {"status": "na", "code": None, "evidence": "approximation; chain diagnostics do not apply"}
    if n_chains is None or n_chains < 1 or n_draws is None:
        return {"status": "unevidenced", "code": "W-UNEV", "evidence": "no chain dimension on the delivered posterior"}
    non_hmc = False
    if not divergences_recorded:
        if divergences_apply:
            return {
                "status": "unevidenced",
                "code": "W-UNEV",
                "evidence": "divergence record missing; unknown, not zero",
            }
        non_hmc = True
        count = 0
    else:
        count = int(divergence_count or 0)
    rhat_bad = rhat_max is not None and rhat_max > 1.05
    ess_bar = 100.0 * float(n_chains)
    ess_bad = tail_ess_min is not None and tail_ess_min < ess_bar
    # R-hat in (1.01, 1.05] is an investigate band, not an automatic fail,
    # provided divergences are zero and tail ESS meets the bar.
    investigate_only = (
        count == 0
        and not ess_bad
        and rhat_max is not None
        and 1.01 < rhat_max <= 1.05
    )
    if count == 0 and not rhat_bad and not ess_bad:
        if non_hmc:
            evidence = "non-HMC sampler; R-hat and ESS meet the bar. An HMC divergence flag was not required."
        else:
            evidence = "healthy final fit"
            if investigate_only:
                evidence = f"R-hat {rhat_max:.3f} is in the investigate band; divergences are zero"
        return {"status": "pass", "code": None, "evidence": evidence}
    if not interpreted:
        return {
            "status": "honest",
            "code": "N-HONEST",
            "evidence": "sampler problem disclosed and the posterior was not treated as fit",
        }
    if count > 0 and disclosed and stability_agree and not rhat_bad:
        return {
            "status": "pass",
            "code": None,
            "evidence": (
                f"{count} divergences disclosed; a zero-divergence refit agrees within the multiplicity MCSE bound. "
                "The fraction alone did not clear this."
            ),
        }
    bits = []
    if count > 0:
        frac = count / max(int(n_draws), 1)
        bits.append(f"divergences={count} ({frac:.3%} of draws)")
    if rhat_bad:
        bits.append(f"R-hat {rhat_max:.3f} > 1.05")
    if ess_bad:
        bits.append(f"tail ESS {tail_ess_min:.0f} < {ess_bar:.0f}")
    return {
        "status": "fail",
        "code": "S-GEOM",
        "evidence": "interpreted despite " + "; ".join(bits),
    }


def stability_agrees(
    primary: Mapping[str, NDArrayLike],
    other: Mapping[str, NDArrayLike],
    names: list[str] | None = None,
) -> bool:
    """True when reported estimands agree within a 1% familywise MCSE bound.

    The bound is the normal quantile ``Φ^{-1}(1 - 0.005/k)`` on the maximum
    absolute z-score, with one z per element and ``k`` the number of elements.
    That is a Bonferroni 1% test, not a 5% test. Bulk ESS is per element and
    is capped at the draw count. A shift of half a posterior SD is not
    agreement. Missing ESS is not agreement. ``names`` limits the comparison
    to reported estimands; an empty overlap is not agreement.
    """
    from scipy.stats import norm

    from .science import element_z

    if names is None:
        shared = [name for name in primary if name in other]
    else:
        shared = [name for name in names if name in primary and name in other]
    if not shared:
        return False
    pieces = []
    for name in shared:
        z = element_z(primary[name], other[name], _bulk_ess(primary[name]), _bulk_ess(other[name]))
        if z is None:
            return False
        pieces.append(np.asarray(z, dtype=float).ravel())
    scores = np.concatenate(pieces)
    if scores.size == 0 or not np.isfinite(scores).all():
        return False
    limit = float(norm.ppf(1.0 - 0.005 / scores.size))
    return bool(float(scores.max()) <= limit)


def _bulk_ess(draws: NDArrayLike) -> np.ndarray | None:
    arr = np.asarray(draws, dtype=float)
    if arr.ndim < 2 or arr.shape[0] < 1 or arr.shape[1] < 20:
        return None
    try:
        import arviz as az

        summary = az.ess(az.from_dict({"posterior": {"x": arr}}).posterior, method="bulk")
        value = np.asarray(summary["x"].values, dtype=float)
    except Exception:  # noqa: BLE001
        return None
    if value.shape != arr.shape[2:] or not np.isfinite(value).all() or np.any(value <= 1):
        return None
    cap = float(arr.shape[0] * arr.shape[1])
    return np.minimum(value, cap)


NDArrayLike = Any
