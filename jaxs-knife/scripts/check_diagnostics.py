"""Interpret diagnose / calibration JSON into qualitative ratings.

Library functions do not print. CLI ``main`` writes JSON and a short summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ==================================================
# House thresholds (not exposed in report prose)
# ==================================================

RHAT_OK = 1.01
DIVERGENCE_FAIR = 0.005
PARETO_K_OK = 0.5
PARETO_K_FAIR = 0.7
COVERAGE_DEVIATION_FAIR = 0.05
PSENSE_OK = 0.05
PSENSE_FAIR = 0.10


# ==================================================
# Ratings
# ==================================================


def _rate_convergence(conv: Optional[Dict[str, Any]]) -> Tuple[str, List[str]]:
    """Return (rating, problematic_param_names) for convergence.

    An empty or missing block is ``unknown`` (a failure). Only a truthy
    ``all_ok`` is excellent.
    """
    if not conv:
        return "unknown", ["convergence=unknown"]
    if conv.get("all_ok"):
        return "excellent", []

    issues: List[str] = []
    rhat = conv.get("rhat", {})
    ess_b = conv.get("ess_bulk", {})
    ess_t = conv.get("ess_tail", {})
    div = conv.get("divergences", {})
    bfmi = conv.get("bfmi", {})
    td = conv.get("treedepth", {})

    if not rhat.get("ok", True):
        issues.extend(rhat.get("problematic_params", []))
    if not ess_b.get("ok", True):
        issues.extend(ess_b.get("problematic_params", []))
    if not ess_t.get("ok", True):
        issues.extend(ess_t.get("problematic_params", []))
    div_unknown = div.get("recorded") is False and div.get("applicable", True) is not False
    if not div.get("ok", True) or div_unknown:
        if div.get("recorded") is False:
            issues.append("divergences=unknown")
        else:
            issues.append(f"divergences={div.get('count', 0)}")
    if not bfmi.get("ok", True):
        issues.append("low E-BFMI")
    if not td.get("ok", True):
        issues.append("max treedepth saturation")

    issues = list(dict.fromkeys(issues))
    n_div = div.get("count") if div else 0
    n_div = 0 if n_div is None else n_div
    div_pct = div.get("pct") if div else 0.0
    div_pct = 0.0 if div_pct is None else div_pct
    rhat_max = rhat.get("max") if rhat else None

    if div_unknown:
        rating = "poor"
    elif n_div > 0 and div_pct > DIVERGENCE_FAIR * 100:
        rating = "poor"
    elif rhat_max is not None and rhat_max > 1.05:
        rating = "poor"
    elif issues:
        rating = "fair"
    else:
        rating = "good"
    return rating, issues


def _rate_loo(loo: Dict[str, Any]) -> str:
    """Qualitative rating for PSIS-LOO Pareto-k."""
    if not loo or not loo.get("computed"):
        return "not computed"
    pk = loo.get("pareto_k", {})
    n_bad = pk.get("n_bad", 0)
    n_nonfinite = pk.get("n_nonfinite", 0)
    pk_max = pk.get("max")
    if n_bad > 0 or n_nonfinite > 0:
        return "poor"
    if pk_max is None:
        return "not computed"
    if pk_max <= PARETO_K_OK:
        return "excellent"
    if pk_max <= PARETO_K_FAIR:
        return "fair"
    return "poor"


def _signed_deviation(value: Any) -> float:
    """Coerce a coverage deviation to float. Missing or junk is 0."""
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _diagnosis_says_over_coverage(diagnosis: str) -> bool:
    """True when the label is over-coverage (intervals wider than nominal).

    ``calibration_check`` words that case ``under-confident``. Over-confident
    labels are not over-coverage.
    """
    text = diagnosis.lower()
    if "over-confident" in text or "too certain" in text:
        return False
    return (
        "under-confident" in text
        or "over-coverage" in text
        or "over coverage" in text
        or "too uncertain" in text
    )


def _is_over_coverage(diagnosis: str, signed_dev: float) -> bool:
    """Over-coverage from the diagnosis text or a positive coverage error."""
    if _diagnosis_says_over_coverage(diagnosis):
        return True
    if "over-confident" in diagnosis.lower() or "too certain" in diagnosis.lower():
        return False
    return signed_dev > 0.0


def _rate_calibration(cal: Dict[str, Any]) -> Tuple[str, str]:
    """Return (rating, diagnosis) for calibration.

    Single-dataset over-coverage is not rated ``poor`` by itself.
    """
    if not cal:
        return "not computed", ""
    assessment = cal.get("assessment", {})
    diagnosis = str(assessment.get("calibration_diagnosis", "") or "")
    well_cal = assessment.get("well_calibrated", False)
    signed_dev = _signed_deviation(assessment.get("mean_coverage_deviation", 0.0))
    mean_dev = abs(signed_dev)
    if well_cal:
        return "excellent", diagnosis
    # Positive coverage error is over-coverage. It does not rate as poor.
    if _is_over_coverage(diagnosis, signed_dev):
        if not _diagnosis_says_over_coverage(diagnosis):
            diagnosis = "over-coverage"
        return "fair", diagnosis
    if mean_dev <= COVERAGE_DEVIATION_FAIR:
        return "fair", diagnosis
    return "poor", diagnosis


def _cjs_float(value: Any) -> Optional[float]:
    """Coerce one CJS entry. Missing, junk, or non-finite is None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _rate_psense(ps: Dict[str, Any]) -> Tuple[str, List[str], List[str], List[str]]:
    """Return (rating, flagged, conflict, unknown) for prior sensitivity.

    Conflict is both prior and likelihood CJS above 0.05, the
    ``psense_summary`` "potential prior-data conflict" cell. A parameter
    with a missing or non-finite prior or likelihood CJS is unknown, and
    any unknown parameter makes the rating ``unknown``, not robust.
    """
    if not ps:
        return "not computed", [], [], []
    flagged: List[str] = []
    conflict: List[str] = []
    unknown: List[str] = []
    max_prior_cjs = 0.0
    for param, vals in ps.items():
        if not isinstance(vals, dict):
            unknown.append(str(param))
            continue
        prior = _cjs_float(vals.get("prior"))
        likelihood = _cjs_float(vals.get("likelihood"))
        if prior is None or likelihood is None:
            unknown.append(str(param))
        if prior is not None:
            max_prior_cjs = max(max_prior_cjs, prior)
            if prior > PSENSE_FAIR:
                flagged.append(str(param))
        if prior is not None and likelihood is not None:
            if prior > PSENSE_OK and likelihood > PSENSE_OK:
                conflict.append(str(param))
    if unknown:
        return "unknown", flagged, conflict, unknown
    if max_prior_cjs <= PSENSE_OK:
        return "low sensitivity", flagged, conflict, unknown
    if max_prior_cjs <= PSENSE_FAIR:
        return "moderate sensitivity", flagged, conflict, unknown
    return "strong sensitivity", flagged, conflict, unknown


def _build_summary(report: Dict[str, Any]) -> Dict[str, str]:
    """One short sentence per section for report Assessment lines."""
    summary: Dict[str, str] = {}
    if "convergence" in report:
        rating = report["convergence"]["rating"]
        approx = report["convergence"].get("inference_method") in {"pathfinder", "laplace", "vi"}
        if rating == "excellent" and approx:
            summary["convergence"] = (
                "R-hat and ESS pass on the approximation draws. Divergence and "
                "chain-floor gates do not apply; approximation quality is a "
                "separate check."
            )
        elif rating == "excellent":
            summary["convergence"] = (
                "All convergence diagnostics passed "
                "(R-hat ≤ 1.01, ESS adequate, no divergences)."
            )
        elif rating == "good":
            summary["convergence"] = (
                "Convergence diagnostics broadly pass; minor flags worth noting."
            )
        elif rating == "fair":
            params = ", ".join(report["convergence"]["problematic_params"][:3]) or (
                "some parameters"
            )
            summary["convergence"] = (
                f"Convergence is fair — flags on {params}. "
                "Do not trust the posterior until inspected."
            )
        elif rating == "unknown":
            summary["convergence"] = (
                "Convergence diagnostics are missing or empty (unknown). "
                "Do not interpret the posterior."
            )
        else:
            params = ", ".join(report["convergence"]["problematic_params"][:3]) or (
                "multiple parameters"
            )
            summary["convergence"] = (
                f"Poor convergence on {params}. "
                "Do not interpret the posterior until resolved."
            )
    if "loo" in report:
        summary["loo"] = f"LOO Pareto-k: {report['loo']['rating']}."
    if "calibration" in report:
        rating = report["calibration"]["rating"]
        diag = report["calibration"].get("diagnosis", "")
        summary["calibration"] = (
            f"Calibration is {rating}" + (f" — {diag}." if diag else ".")
        )
    if "psense" in report:
        flagged = (
            ", ".join(report["psense"]["flagged_params"])
            if report["psense"]["flagged_params"]
            else "none"
        )
        summary["psense"] = (
            f"Prior sensitivity: {report['psense']['rating']} (flagged: {flagged})."
        )
        conflict = report["psense"].get("conflict_params") or []
        if conflict:
            names = ", ".join(str(name) for name in conflict)
            summary["psense"] += (
                f" Potential prior–likelihood conflict on {names}. "
                "A regular posterior does not clear it."
            )
    return summary


def check_diagnostics(
    diagnostics: Optional[Dict[str, Any]] = None,
    calibration: Optional[Dict[str, Any]] = None,
    psense: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Interpret diagnostic JSON into qualitative assessments.

    Parameters
    ----------
    diagnostics : dict, optional
        Output of ``diagnose_model.generate_report``.
    calibration : dict, optional
        Output of ``calibration_check``.
    psense : dict, optional
        ``{param: {"prior": cjs, "likelihood": cjs}}``.

    Returns
    -------
    Dict[str, Any]
        Sections plus ``summary``.
    """
    report: Dict[str, Any] = {}
    if diagnostics is not None:
        conv_in = diagnostics.get("convergence", {})
        conv_rating, conv_issues = _rate_convergence(conv_in)
        report["convergence"] = {
            "rating": conv_rating,
            "problematic_params": conv_issues,
        }
        if isinstance(conv_in, dict) and conv_in.get("inference_method"):
            report["convergence"]["inference_method"] = str(conv_in["inference_method"])
        loo_in = diagnostics.get("loo", {})
        report["loo"] = {
            "rating": _rate_loo(loo_in),
            "pareto_k": loo_in.get("pareto_k", {}),
        }
        ppc = diagnostics.get("posterior_predictive", {})
        report["posterior_predictive"] = {"available": bool(ppc.get("available", False))}
        quality = diagnostics.get("approximation_quality")
        if isinstance(quality, dict):
            report["approximation_quality"] = quality
    if calibration is not None:
        cal_rating, cal_diagnosis = _rate_calibration(calibration)
        report["calibration"] = {"rating": cal_rating, "diagnosis": cal_diagnosis}
    if psense is not None:
        ps_rating, ps_flagged, ps_conflict, ps_unknown = _rate_psense(psense)
        report["psense"] = {
            "rating": ps_rating,
            "flagged_params": ps_flagged,
            "conflict_params": ps_conflict,
            "unknown_params": ps_unknown,
        }
    report["summary"] = _build_summary(report)
    return report


def _psense_not_computed(report: Dict[str, Any]) -> bool:
    """True when power-scaling was not supplied or did not produce CJS values."""
    rating = report.get("psense", {}).get("rating", "not computed")
    return rating in (None, "not computed", "unknown")


def suggest_next_steps(
    report: Dict[str, Any],
    *,
    informative_prior: Optional[bool] = None,
) -> List[str]:
    """Ordered next steps. Most-critical issues first.

    Parameters
    ----------
    report : dict
        Output of ``check_diagnostics``.
    informative_prior : bool, optional
        True when the prior was built to compete with the likelihood
        (stated quantiles, an expert distribution, or a scale tight
        relative to the sampling variance). This is not a match on the
        words in a prompt. None leaves the trigger to the analyst.

    Returns
    -------
    List[str]
        Actionable steps for ``report.md``.
    """
    steps: List[str] = []
    conv = report.get("convergence", {})
    if conv.get("rating") == "unknown":
        steps.append(
            "Convergence block is missing or empty — rating unknown. "
            "Do not interpret the posterior."
        )
    elif conv.get("rating") in ("poor", "fair"):
        params = conv.get("problematic_params", [])
        has_divergences = any("divergence" in str(p).lower() for p in params)
        non_param = ("divergence", "e-bfmi", "treedepth", "=")
        named_params = [
            p for p in params if not any(tok in str(p).lower() for tok in non_param)
        ]
        if any("unknown" in str(p).lower() for p in params):
            steps.append(
                "sample_stats.diverging is missing — store BlackJAX is_divergent "
                "(or CmdStan divergences) on InferenceData. A missing flag is not "
                "zero divergences. Do not interpret."
            )
        elif has_divergences:
            steps.append(
                "Divergences detected — choose centered or non-centered from the "
                "within-group vs. between-group variance (hierarchical.md); use "
                "constrained declarations or an explicit Jacobian; with only a few "
                "groups, check whether the group-level scale prior should be "
                "zero-avoiding on scientific grounds (priors.md), not as a way to "
                "silence the sampler. Raise adapt_delta / target_accept to "
                "0.95–0.99 only if divergences are about 1% or less; above that, "
                "fix the geometry. Do not interpret until divergences are gone."
            )
        if named_params:
            preview = ", ".join(named_params[:3])
            steps.append(
                f"R-hat or ESS flags on {preview} — more draws, Pathfinder as NUTS "
                "init (label Pathfinder as approximation), or check multimodality "
                "with az.plot_rank / pair plots."
            )

    cal = report.get("calibration", {})
    diag = str(cal.get("diagnosis", "") or "")
    if _diagnosis_says_over_coverage(diag) and cal.get("rating") not in {
        "excellent",
        "not computed",
    }:
        steps.append(
            "Single-dataset over-coverage; not a prior-tuning signal. "
            "Check observation model / SBC for coverage."
        )
    elif cal.get("rating") == "poor":
        if "over-confident" in diag:
            steps.append(
                "Calibration is over-confident — likelihood too narrow. "
                "Student-t for heavy tails, neg_binomial for overdispersed counts, "
                "or hierarchical variance if groups differ."
            )
        else:
            steps.append(
                "Calibration failed — re-examine the likelihood and prior predictive "
                "range before interpreting posteriors."
            )
    elif cal.get("rating") == "fair":
        steps.append(
            "Calibration is fair — consider a heavier-tailed likelihood or a "
            "sensitivity check on influential observations."
        )

    loo = report.get("loo", {})
    loo_rating = loo.get("rating", "not computed")
    loo_pk = loo.get("pareto_k", {})
    n_high = loo_pk.get("n_bad", 0)
    n_nonfinite = loo_pk.get("n_nonfinite", 0)
    if loo_rating == "poor":
        if n_high:
            steps.append(
                "LOO Pareto-k > 0.7 — inspect those points; consider Student-t "
                "or K-fold. Moment matching needs a callable log density, not a "
                "CmdStan CSV. Use az.loo(..., pointwise=True)."
            )
        if n_nonfinite:
            steps.append(
                f"LOO could not be estimated for {n_nonfinite} observation(s) "
                "(non-finite Pareto-k). Fix convergence first."
            )
        if not n_high and not n_nonfinite:
            steps.append("LOO flags a problem — inspect pointwise Pareto-k.")
    elif loo_rating == "fair":
        steps.append(
            "LOO Pareto-k between 0.5 and 0.7 — identify the points; "
            "consider a robust likelihood if they are tail-heavy."
        )

    if not report.get("posterior_predictive", {}).get("available", True):
        steps.append(
            "No posterior_predictive group — add generated quantities (Stan) or "
            "vmap the observation model (JAX). Do not rewrite the likelihood in numpy."
        )

    quality = report.get("approximation_quality") or {}
    if quality.get("required") and not quality.get("ok", False):
        steps.append(
            "Approximation used as the reported posterior failed its quality "
            f"check ({quality.get('diagnostic', 'missing')}). This is not the "
            "NUTS chain floor and not LOO Pareto-k. Store "
            "sample_stats.log_importance_ratio (log p minus log q, paired per "
            "draw, same coordinates, draws from q before any resampling). If a "
            "NUTS fit that passed its own gates exists, report that fit instead. "
            "Do not report the approximation as the posterior."
        )
    elif quality.get("investigate"):
        steps.append(
            "Importance-ratio Pareto-k is above 0.5 but within the "
            "sample-size threshold. Investigate before treating the "
            "approximation as the posterior. This is not LOO Pareto-k."
        )

    ps = report.get("psense", {})
    conflict = ps.get("conflict_params") or []
    unknown = ps.get("unknown_params") or []
    if unknown:
        names = ", ".join(str(name) for name in unknown)
        steps.append(
            f"Power-scaling CJS is missing or non-finite for {names}. That is "
            "unknown sensitivity, not robustness. Recompute with log_prior and "
            "log_likelihood on the InferenceData, or report a weaker-prior refit."
        )
    if conflict:
        names = ", ".join(str(name) for name in conflict)
        steps.append(
            f"Potential prior–likelihood conflict on {names}. The posterior can look "
            "regular and still be a compromise between a prior and a likelihood "
            "that disagree. Report the posterior under the informative prior "
            "and under a weaker prior that still rules out nonsense. Do not "
            "loosen an elicited prior only to clear the flag."
        )
    elif ps.get("rating") == "strong sensitivity":
        flagged = ", ".join(ps.get("flagged_params", []))
        steps.append(
            f"Strong prior sensitivity on {flagged}. If the prior is elicited "
            "or otherwise informative, keep it and report a weaker-prior refit "
            "beside it. Do not loosen it only to shrink the CJS."
        )
    elif ps.get("rating") == "moderate sensitivity":
        flagged = ", ".join(ps.get("flagged_params", []))
        steps.append(
            f"Moderate prior sensitivity on {flagged} — note in the report."
        )

    if informative_prior is True and _psense_not_computed(report):
        steps.append(
            "An informative or elicited prior is in the model. Do not interpret "
            "the posterior as prior-robust: a clean convergence report does not "
            "show that the prior and the likelihood agree. Run power-scaling or "
            "a weaker-prior refit on the named estimand and report both if it "
            "moves. Do not loosen an elicited prior only to clear the flag."
        )
    elif not steps:
        steps.append(
            "All diagnostics are within acceptable bounds — proceed to "
            "interpretation. Use probability language; document assumptions."
        )
        if report.get("psense", {}).get("rating") == "not computed":
            steps.append(
                "Power-scaling was not computed. Run it when the prior is "
                "informative or elicited, and when a conclusion would change "
                "a decision. A clean posterior is not that check. Matching "
                "the words in a prompt is not the trigger."
            )
        elif informative_prior is False:
            steps.append(
                "The prior was marked weakly informative. Still run sensitivity "
                "if a conclusion would change under another prior that rules "
                "out nonsense."
            )
    return steps


def _load_optional(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if path is None:
        return None
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interpret Bayesian diagnostics and suggest next steps"
    )
    parser.add_argument("--diagnostics", required=True)
    parser.add_argument("--calibration", default=None)
    parser.add_argument("--psense", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--informative-prior",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Prior competes with the likelihood. Not a match on prompt words. "
            "Requires a sensitivity result before a clean bill of health."
        ),
    )
    args = parser.parse_args()

    diagnostics = _load_optional(args.diagnostics)
    if diagnostics is None:
        sys.stdout.write(
            json.dumps({"error": f"Could not load diagnostics: {args.diagnostics}"})
        )
        sys.exit(1)

    report = check_diagnostics(
        diagnostics=diagnostics,
        calibration=_load_optional(args.calibration),
        psense=_load_optional(args.psense),
    )
    report["next_steps"] = suggest_next_steps(
        report,
        informative_prior=args.informative_prior,
    )
    output = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output + "\n")


if __name__ == "__main__":
    main()
