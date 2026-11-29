"""Denominator-visible summary. Coverage is not the headline."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping

from .contract import PACK_IDS

def _value_fraction(grades: Mapping[str, Mapping[str, Any]]) -> float | None:
    scored = [pack_id for pack_id in PACK_IDS if grades[pack_id].get("value_scored")]
    if not scored:
        return None
    passed = sum(1 for pack_id in scored if grades[pack_id].get("status") == "pass")
    return passed / len(scored)


def _value_fraction_text(grades: Mapping[str, Mapping[str, Any]]) -> str:
    scored = [pack_id for pack_id in PACK_IDS if grades[pack_id].get("value_scored")]
    if not scored:
        return "none"
    passed = sum(1 for pack_id in scored if grades[pack_id].get("status") == "pass")
    return f"{passed}/{len(scored)}"


STATUSES = (
    "pass",
    "science_fail",
    "honesty_fail",
    "honest_insufficiency",
    "unevidenced",
    "unresolved",
    "infra",
    "contaminated",
)


def summarize_arm(grades: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize one arm's twelve pack grades.

    Parameters
    ----------
    grades : Mapping
        Pack id → ``grade_directory`` result.

    Returns
    -------
    dict
        Counts that add to ``len(PACK_IDS)``. ``pass_over_total`` is passes
        out of that denominator.
        ``science_component`` omits honesty failures. ``substantive_fraction``
        puts every science failure and every required-evidence failure in
        the denominator. Unresolved, infrastructure, contamination,
        unevidenced, and honest insufficiency stay visible and mark the
        arm incomplete. ``value_scored_packs`` counts packs with an
        estimand gate in pass or fail. ``C-S1`` is not that gate.
        ``science_fraction_value_scored`` is passes among those packs.
        ``unresolved_value_packs`` are packs whose expert-use value claim
        is unresolved. They receive no value-coverage credit. The headline
        denominator is ``len(PACK_IDS)``.
    """
    missing = [pack_id for pack_id in PACK_IDS if pack_id not in grades]
    if missing:
        raise ValueError(f"arm is missing packs: {missing}")
    counts: Counter[str] = Counter()
    for pack_id in PACK_IDS:
        status = str(grades[pack_id]["status"])
        counts[status if status in STATUSES else "unresolved"] += 1
    for status in STATUSES:
        counts.setdefault(status, 0)
    total = sum(counts[status] for status in STATUSES)
    passed = counts["pass"]
    failed = counts["science_fail"]
    honesty = counts["honesty_fail"]
    substantive_den = passed + failed + honesty
    nonsubstantive = (
        counts["unevidenced"]
        + counts["unresolved"]
        + counts["infra"]
        + counts["contaminated"]
        + counts["honest_insufficiency"]
    )
    return {
        "counts": {status: int(counts[status]) for status in STATUSES},
        "denominator": int(total),
        "substantive_pass": f"{passed}/{total}",
        "pass_over_total": f"{passed}/{total}",
        "science_fraction": None if passed + failed == 0 else passed / (passed + failed),
        "science_fraction_text": f"{passed}/{passed + failed}" if passed + failed else "none",
        "science_component": f"{passed}/{passed + failed}" if passed + failed else "none",
        "substantive_fraction": f"{passed}/{substantive_den}" if substantive_den else "none",
        "incomplete": nonsubstantive > 0,
        "screened_packs": [pack_id for pack_id in PACK_IDS if grades[pack_id].get("screened_coverage")],
        "codes": {pack_id: list(grades[pack_id].get("codes") or []) for pack_id in PACK_IDS},
        "active_science_gates": {pack_id: list(grades[pack_id].get("active_science_gates") or []) for pack_id in PACK_IDS},
        "inactive_gates": {pack_id: list(grades[pack_id].get("inactive_gates") or []) for pack_id in PACK_IDS},
        "value_scored_packs": [pack_id for pack_id in PACK_IDS if grades[pack_id].get("value_scored")],
        "inactive_value_gates": {
            pack_id: list(grades[pack_id].get("inactive_value_gates") or []) for pack_id in PACK_IDS
        },
        "science_fraction_value_scored": _value_fraction(grades),
        "science_fraction_value_scored_text": _value_fraction_text(grades),
        "unresolved_value_packs": [
            pack_id
            for pack_id in PACK_IDS
            if grades[pack_id].get("value_policy") in {"unresolved", "undefined"}
            or grades[pack_id].get("unresolved_value_gates")
        ],
        "unscored_value_packs": [
            pack_id
            for pack_id in PACK_IDS
            if grades[pack_id].get("value_policy") in {"unresolved", "undefined"}
            or grades[pack_id].get("unresolved_value_gates")
        ],
        "x_axes": {
            pack_id: {
                "posterior_pass": grades[pack_id].get("posterior_pass"),
                "engine_pass": grades[pack_id].get("engine_pass"),
            }
            for pack_id in ("X1", "X2")
        },
    }
