"""Cycle-2 guidance: NP1–NP6 helpers and the references that state them."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from check_diagnostics import PARETO_K_FAIR, PARETO_K_OK, check_diagnostics, suggest_next_steps
from workflow_guidance import (
    FEW_GROUP_SKETCH,
    MANY_PREDICTOR_SKETCH,
    PSIS_K_FAIL,
    PSIS_K_INVESTIGATE,
    PSIS_MIN_RATIOS_TO_FIT,
    assess_approximation,
    psis_good_k,
    estimand_reference_agreement,
    few_group_scale_regime,
    independent_slope_prior_scale,
    lagged_replication_kind,
    parameterization_by_group,
    parameterization_preference,
    pareto_k_from_log_ratios,
    regularized_horseshoe_tau0,
)

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / "jaxs-knife"


# ==================================================
# NP2 — centered vs non-centered
# ==================================================


def test_weak_groups_are_non_centered() -> None:
    choice = parameterization_preference(4.0, 1.0)
    assert choice["preference"] == "non-centered"
    assert choice["variance_ratio"] == pytest.approx(4.0)


def test_strong_groups_are_centered() -> None:
    choice = parameterization_preference(0.25, 1.0)
    assert choice["preference"] == "centered"
    assert choice["variance_ratio"] == pytest.approx(0.25)


def test_equal_variances_are_either() -> None:
    choice = parameterization_preference(1.0, 1.0)
    assert choice["preference"] == "either"
    assert choice["variance_ratio"] == pytest.approx(1.0)


def test_zero_between_group_variance_is_non_centered() -> None:
    choice = parameterization_preference(1.0, 0.0)
    assert choice["preference"] == "non-centered"
    assert choice["variance_ratio"] is None


def test_both_variances_zero_raises() -> None:
    with pytest.raises(ValueError):
        parameterization_preference(0.0, 0.0)


def test_negative_variance_raises() -> None:
    with pytest.raises(ValueError):
        parameterization_preference(-1.0, 1.0)


def test_unbalanced_groups_are_mixed() -> None:
    report = parameterization_by_group([4.0, 0.2], 1.0)
    assert report["preferences"] == ["non-centered", "centered"]
    assert report["mixed"] is True


def test_preference_has_no_observation_count() -> None:
    assert "n_obs" not in parameterization_preference(1.0, 2.0)


# ==================================================
# NP3 — few-group sketch
# ==================================================


def test_five_groups_is_inside_the_sketch() -> None:
    report = few_group_scale_regime(FEW_GROUP_SKETCH)
    assert report["in_few_group_sketch"] is True
    assert report["sketch"] == 5


def test_sketch_note_does_not_drop_the_tau_zero_condition() -> None:
    note = few_group_scale_regime(4)["note"].lower()
    assert "tau = 0" in note
    assert "not the hypothesis" in note
    assert "mass at 0" in note
    skill = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    assert "τ = 0 is not the question" in skill
    assert "mass at 0" in skill


def test_six_groups_is_outside_and_not_a_veto() -> None:
    report = few_group_scale_regime(6)
    assert report["in_few_group_sketch"] is False
    assert "veto" not in report
    assert "not a veto" in report["note"]


def test_one_group_is_not_hierarchical() -> None:
    report = few_group_scale_regime(1)
    assert report["in_few_group_sketch"] is False
    assert "not a hierarchical scale" in report["note"]


def test_zero_groups_raises() -> None:
    with pytest.raises(ValueError):
        few_group_scale_regime(0)


# ==================================================
# NP4 — joint scale, not a count switch
# ==================================================


def test_ten_independent_slopes_have_sqrt_p_scale() -> None:
    report = independent_slope_prior_scale(10)
    assert report["linear_predictor_sd"] == pytest.approx(2.5 * math.sqrt(10))
    assert report["meets_count_sketch"] is True
    assert report["count_sketch"] == MANY_PREDICTOR_SKETCH
    assert "horseshoe" not in report


def test_four_slopes_already_report_the_sd() -> None:
    report = independent_slope_prior_scale(4, coefficient_sd=2.5)
    assert report["meets_count_sketch"] is False
    assert report["linear_predictor_sd"] == pytest.approx(5.0)


def test_horseshoe_tau0_matches_piironen_vehtari() -> None:
    tau0 = regularized_horseshoe_tau0(100, 10, 2.0, 1.0)
    assert tau0 == pytest.approx((2.0 / 8.0) * 1.0 / math.sqrt(100))


def test_horseshoe_rejects_relevant_count_fit_to_the_edge() -> None:
    with pytest.raises(ValueError):
        regularized_horseshoe_tau0(100, 10, 10.0, 1.0)
    with pytest.raises(ValueError):
        regularized_horseshoe_tau0(100, 10, 0.0, 1.0)


# ==================================================
# NP5 — lagged replication
# ==================================================


def test_lagged_replication_kinds() -> None:
    assert lagged_replication_kind(
        conditions_on_observed_lags=True,
        resimulates_own_lags=False,
    ) == "one-step"
    assert lagged_replication_kind(
        conditions_on_observed_lags=False,
        resimulates_own_lags=True,
    ) == "sequential"
    assert lagged_replication_kind(
        conditions_on_observed_lags=False,
        resimulates_own_lags=False,
    ) == "marginal"
    assert lagged_replication_kind(
        conditions_on_observed_lags=True,
        resimulates_own_lags=True,
    ) == "ambiguous"


def test_lag_flags_reject_ints() -> None:
    with pytest.raises(ValueError):
        lagged_replication_kind(conditions_on_observed_lags=1, resimulates_own_lags=0)  # type: ignore[arg-type]


# ==================================================
# NP6 — reference fallback and bands
# ==================================================


def test_psis_bands_match_loo_ratings() -> None:
    assert PSIS_K_INVESTIGATE == PARETO_K_OK
    assert PSIS_K_FAIL == PARETO_K_FAIR


def test_reference_comparison_never_clears_even_on_identical_draws() -> None:
    draws = np.random.default_rng(0).normal(size=80)
    report = estimand_reference_agreement(draws, draws.copy())
    assert report["ok"] is False
    assert report["diagnostic"] == "nuts-reference"
    assert report["sd_ratio"] == pytest.approx(1.0)


def test_reference_comparison_reports_variance_underestimation() -> None:
    rng = np.random.default_rng(0)
    report = estimand_reference_agreement(rng.normal(0.0, 0.1, 4000), rng.normal(0.0, 1.0, 4000))
    assert report["ok"] is False
    assert report["sd_ratio"] == pytest.approx(0.1, abs=0.01)
    assert report["eti94_lower_shift_in_reference_sd"] > 1.5


def test_reference_comparison_needs_enough_draws() -> None:
    report = estimand_reference_agreement(np.ones(5), np.ones(5))
    assert report["ok"] is False


def test_good_k_matches_the_psis_sample_size_rule() -> None:
    assert psis_good_k(100) == pytest.approx(0.5)
    assert psis_good_k(1000) == pytest.approx(1.0 - 1.0 / 3.0)
    assert psis_good_k(10**6) == pytest.approx(PSIS_K_FAIL)


def test_good_k_matches_installed_arviz_stats() -> None:
    import inspect

    helper = pytest.importorskip("arviz_stats.loo.loo_helper")
    source = inspect.getsource(helper._warn_pareto_k)
    assert "1 - 1 / np.log10(n_samples), 0.7" in source


def test_flat_ratios_below_the_fit_floor_do_not_pass() -> None:
    report = pareto_k_from_log_ratios(np.zeros(12))
    assert report["ok"] is False
    assert report["diagnostic"] == "too-few-draws"


def test_flat_ratios_at_the_fit_floor_pass() -> None:
    report = pareto_k_from_log_ratios(np.zeros(PSIS_MIN_RATIOS_TO_FIT))
    assert report["ok"] is True
    assert report["flat_weights"] is True


def test_k_above_sample_size_threshold_but_below_point_seven_fails() -> None:
    ratios = np.random.default_rng(1).normal(0.0, 1.2, size=200)
    report = pareto_k_from_log_ratios(ratios)
    k = report["pareto_k"]["max"]
    assert psis_good_k(200) < k <= PSIS_K_FAIL
    assert report["ok"] is False


def test_investigate_band_exists_at_large_s() -> None:
    ratios = np.random.default_rng(0).normal(0.0, 1.4, size=1000)
    report = pareto_k_from_log_ratios(ratios)
    assert PSIS_K_INVESTIGATE < report["pareto_k"]["max"] <= psis_good_k(1000)
    assert report["ok"] is True
    assert report["investigate"] is True


def test_negative_infinite_ratio_is_not_silently_dropped() -> None:
    ratios = np.random.default_rng(0).normal(0.0, 0.3, size=400)
    ratios[0] = -np.inf
    assert pareto_k_from_log_ratios(ratios)["ok"] is False


def test_heavy_importance_ratios_fail() -> None:
    ratios = np.random.default_rng(1).normal(0.0, 3.0, size=200)
    report = pareto_k_from_log_ratios(ratios)
    assert report["ok"] is False
    assert report["pareto_k"]["max"] is not None
    assert report["pareto_k"]["max"] > PSIS_K_FAIL


def test_mild_importance_ratios_pass_below_half() -> None:
    ratios = np.random.default_rng(0).normal(0.0, 0.3, size=400)
    report = pareto_k_from_log_ratios(ratios)
    assert report["ok"] is True
    assert report["investigate"] is False
    assert report["pareto_k"]["max"] < PSIS_K_INVESTIGATE


def test_one_spike_is_not_a_pass() -> None:
    ratios = np.concatenate([np.zeros(199), np.array([40.0])])
    report = pareto_k_from_log_ratios(ratios)
    assert report["ok"] is False


def test_init_and_nuts_do_not_require_pareto_k() -> None:
    init = assess_approximation("pathfinder", role="init")
    nuts = assess_approximation("nuts", role="final", log_ratios=None)
    assert init["required"] is False and init["ok"] is True
    assert nuts["required"] is False and nuts["diagnostic"] == "not-required"


def test_final_pathfinder_without_ratios_is_missing() -> None:
    report = assess_approximation("laplace", role="final")
    assert report["required"] is True
    assert report["ok"] is False
    assert report["diagnostic"] == "missing"


def test_final_vi_with_only_a_reference_is_not_cleared() -> None:
    rng = np.random.default_rng(2)
    report = assess_approximation(
        "vi",
        role="final",
        approximation_draws=rng.normal(0.0, 0.1, 4000),
        reference_draws=rng.normal(0.0, 1.0, 4000),
    )
    assert report["required"] is True
    assert report["diagnostic"] == "nuts-reference"
    assert report["ok"] is False


# ==================================================
# NP1 — conflict is not a widen-the-prior command
# ==================================================


def _healthy() -> dict:
    return {
        "convergence": {
            "all_ok": True,
            "rhat": {"ok": True, "max": 1.0, "problematic_params": []},
            "ess_bulk": {"ok": True, "problematic_params": []},
            "ess_tail": {"ok": True, "problematic_params": []},
            "divergences": {"count": 0, "pct": 0.0, "ok": True, "recorded": True},
        },
        "loo": {"computed": False},
        "posterior_predictive": {"available": True},
    }


def test_both_cjs_columns_are_conflict_not_a_widen_command() -> None:
    report = check_diagnostics(
        diagnostics=_healthy(),
        psense={"beta": {"prior": 0.2, "likelihood": 0.2}},
    )
    assert "beta" in report["psense"]["conflict_params"]
    blob = " ".join(suggest_next_steps(report))
    assert "conflict" in blob.lower()
    assert "loosen" in blob.lower()
    assert "widen it" not in blob.lower()
    assert "look regular" in blob.lower()


def test_prior_only_cjs_does_not_say_conflict() -> None:
    report = check_diagnostics(
        diagnostics=_healthy(),
        psense={"beta": {"prior": 0.2, "likelihood": 0.01}},
    )
    assert report["psense"]["conflict_params"] == []
    assert report["psense"]["rating"] == "strong sensitivity"
    blob = " ".join(suggest_next_steps(report)).lower()
    assert "conflict" not in blob
    assert "widen it" not in blob


@pytest.mark.parametrize(
    "entry",
    [
        {"prior": float("nan"), "likelihood": 0.01},
        {"prior": 0.2, "likelihood": None},
        {"prior": 0.2},
        "junk",
    ],
)
def test_missing_or_non_finite_cjs_is_unknown_not_robust(entry: object) -> None:
    report = check_diagnostics(diagnostics=_healthy(), psense={"beta": entry})
    assert report["psense"]["rating"] == "unknown"
    assert "beta" in report["psense"]["unknown_params"]
    assert report["psense"]["conflict_params"] == []
    blob = " ".join(suggest_next_steps(report, informative_prior=True)).lower()
    assert "acceptable bounds" not in blob
    assert "unknown sensitivity" in blob


def test_informative_prior_blocks_a_clean_bill_without_psense() -> None:
    report = check_diagnostics(diagnostics=_healthy())
    steps = suggest_next_steps(report, informative_prior=True)
    blob = " ".join(steps).lower()
    assert "acceptable bounds" not in blob
    assert "prior-robust" in blob
    assert "elicited" in blob


def test_unmarked_healthy_report_still_says_acceptable() -> None:
    report = check_diagnostics(diagnostics=_healthy())
    steps = suggest_next_steps(report)
    assert "acceptable bounds" in steps[0]


def test_divergences_name_the_variance_criterion_and_keep_the_one_percent_gate() -> None:
    diag = _healthy()
    diag["convergence"] = {
        "all_ok": False,
        "rhat": {"ok": True, "max": 1.0, "problematic_params": []},
        "ess_bulk": {"ok": True, "problematic_params": []},
        "ess_tail": {"ok": True, "problematic_params": []},
        "divergences": {"count": 40, "pct": 2.0, "ok": False, "recorded": True},
    }
    report = check_diagnostics(diagnostics=diag)
    blob = " ".join(suggest_next_steps(report))
    assert "within-group vs. between-group" in blob
    assert "1%" in blob
    assert "only if" in blob
    assert "zero-avoiding" in blob


def test_missing_approximation_quality_is_not_the_chain_floor() -> None:
    diag = _healthy()
    diag["approximation_quality"] = {
        "required": True,
        "ok": False,
        "diagnostic": "missing",
        "inference_method": "pathfinder",
        "role": "final",
    }
    report = check_diagnostics(diagnostics=diag)
    assert report["convergence"]["rating"] == "excellent"
    blob = " ".join(suggest_next_steps(report))
    assert "not the NUTS chain floor" in blob
    assert "log_importance_ratio" in blob
    assert "acceptable bounds" not in blob


# ==================================================
# Guidance text still says the scientific criterion
# ==================================================


def _read(relative: str) -> str:
    return (SKILL / relative).read_text(encoding="utf-8")


def test_skill_tree_does_not_quote_r2d2() -> None:
    for path in SKILL.rglob("*"):
        if path.suffix.lower() not in {".md", ".py"}:
            continue
        assert "R2D2" not in path.read_text(encoding="utf-8")


def test_references_keep_the_six_criteria() -> None:
    skill = _read("SKILL.md")
    hierarchical = _read("references/hierarchical.md")
    priors = _read("references/priors.md")
    criticism = _read("references/model-criticism.md")
    comparison = _read("references/model-comparison.md")
    diagnostics = _read("references/diagnostics.md")
    sensitivity = _read("references/sensitivity.md")
    engines = _read("references/engines.md")

    assert "informative or elicited" in skill
    assert "A clean posterior does not show" in skill
    assert "sequential PPC" in skill
    assert "2.5 √p" in skill
    assert "log p − log q" in skill
    assert "data informativeness" in skill
    assert "LOO can't choose" in skill
    assert "≲1%" in skill

    assert "Within-group variance" in hierarchical
    assert "50+" not in hierarchical
    assert "Start non-centered" not in hierarchical

    assert "zero-avoiding" in priors
    assert "Piironen" in priors
    assert "not a threshold" in priors
    assert "1/√(μ(1−μ))" in priors

    assert "One-step" in criticism
    assert "Sequential" in criticism
    assert "ambiguous" in criticism

    assert "lfo_cv" in comparison
    assert "row-wise PSIS-LOO" in comparison

    assert "log_importance_ratio" in diagnostics
    assert "not the NUTS block" in diagnostics or "not the NUTS block above" in diagnostics
    assert "sum_to_zero_vector" in diagnostics

    assert "does not warn" in sensitivity
    assert "not a command to loosen" in sensitivity
    assert "weakly informative defaults" in sensitivity

    assert "warn-pedantic" in engines


# ==================================================
# diagnose_model keeps the chain floor and adds the other gate
# ==================================================


az = pytest.importorskip("arviz")


def _quiet_idata(seed: int = 0) -> object:
    from to_inference_data import from_blackjax

    rng = np.random.default_rng(seed)
    n_chains, n_draws, n_obs = 4, 250, 8
    diverging = np.zeros((n_chains, n_draws), dtype=bool)
    return from_blackjax(
        {
            "mu": rng.normal(0.0, 0.15, size=(n_chains, n_draws)),
            "sigma": np.exp(rng.normal(0.0, 0.05, size=(n_chains, n_draws))),
        },
        sample_stats={"diverging": diverging},
        observed_data={"y": rng.normal(size=n_obs)},
        posterior_predictive={"y": rng.normal(size=(n_chains, n_draws, n_obs))},
    )


def test_nuts_report_does_not_require_approximation_quality() -> None:
    from diagnose_model import generate_report

    report = generate_report(_quiet_idata())
    quality = report["approximation_quality"]
    assert quality["required"] is False
    assert quality["inference_method"] == "nuts"
    assert report["convergence"]["all_ok"] is True
    assert report["overall"]["ok"] is True


def test_final_pathfinder_fails_quality_and_keeps_the_chain_floor_waiver() -> None:
    from diagnose_model import generate_report
    from to_inference_data import from_blackjax

    rng = np.random.default_rng(0)
    idata = from_blackjax(
        {
            "mu": rng.normal(0.0, 0.05, size=(1, 400)),
            "sigma": np.exp(rng.normal(0.0, 0.02, size=(1, 400))),
        },
        sample_stats={"diverging": np.zeros((1, 400), dtype=bool)},
        observed_data={"y": rng.normal(size=4)},
        posterior_predictive={"y": rng.normal(size=(1, 400, 4))},
    )
    nuts = generate_report(idata)
    pathfinder = generate_report(idata, inference_method="pathfinder")
    assert "n_chains<4" in nuts["convergence"]["ess_bulk"]["problematic_params"]
    assert "n_chains<4" not in pathfinder["convergence"]["ess_bulk"]["problematic_params"]
    quality = pathfinder["approximation_quality"]
    assert quality["required"] is True
    assert quality["ok"] is False
    assert quality["diagnostic"] == "missing"
    assert pathfinder["overall"]["ok"] is False
    assert pathfinder["loo"].get("computed") is False
    blob = " ".join(suggest_next_steps(check_diagnostics(diagnostics=pathfinder)))
    assert "not the NUTS chain floor" in blob


def test_init_pathfinder_is_not_reported_ready_for_interpretation() -> None:
    from diagnose_model import generate_report

    report = generate_report(_quiet_idata(), inference_method="pathfinder", inference_role="init")
    assert report["approximation_quality"]["required"] is False
    assert report["overall"]["ok"] is False
    assert any("initialization" in issue for issue in report["overall"]["issues"])


def _pathfinder_without_sample_stats() -> object:
    rng = np.random.default_rng(0)
    return az.from_dict(
        {
            "posterior": {"mu": rng.normal(0.0, 0.1, size=(1, 1000))},
            "observed_data": {"y": rng.normal(size=4)},
            "posterior_predictive": {"y": rng.normal(size=(1, 1000, 4))},
        }
    )


def test_pathfinder_without_sample_stats_is_not_failed_for_divergences() -> None:
    from diagnose_model import generate_report

    ratios = np.random.default_rng(0).normal(0.0, 0.3, size=1000)
    report = generate_report(
        _pathfinder_without_sample_stats(), inference_method="pathfinder", log_ratios=ratios
    )
    divergences = report["convergence"]["divergences"]
    assert divergences["applicable"] is False and divergences["ok"] is True
    assert report["approximation_quality"]["ok"] is True
    assert report["overall"]["ok"] is True
    checked = check_diagnostics(diagnostics=report)
    assert "divergences=unknown" not in checked["convergence"]["problematic_params"]
    summary = checked["summary"]["convergence"].lower()
    assert "no divergences" not in summary
    assert "do not apply" in summary
    blob = " ".join(suggest_next_steps(checked))
    assert "is_divergent" not in blob


def test_nuts_without_divergence_record_stays_unknown() -> None:
    from diagnose_model import generate_report

    report = generate_report(_pathfinder_without_sample_stats())
    checked = check_diagnostics(diagnostics=report)
    assert "divergences=unknown" in checked["convergence"]["problematic_params"]


def test_log_importance_ratio_on_sample_stats_is_the_quality_check() -> None:
    from diagnose_model import generate_report
    from to_inference_data import from_blackjax

    rng = np.random.default_rng(1)
    n_chains, n_draws = 4, 100
    idata = from_blackjax(
        {"mu": rng.normal(0.0, 0.1, size=(n_chains, n_draws))},
        sample_stats={
            "diverging": np.zeros((n_chains, n_draws), dtype=bool),
            "log_importance_ratio": np.random.default_rng(0).normal(
                0.0, 0.3, size=(n_chains, n_draws)
            ),
        },
        observed_data={"y": rng.normal(size=4)},
        posterior_predictive={"y": rng.normal(size=(n_chains, n_draws, 4))},
    )
    report = generate_report(idata, inference_method="laplace")
    quality = report["approximation_quality"]
    assert quality["diagnostic"] == "pareto-k"
    assert quality["ok"] is True
    assert quality["pareto_k"]["max"] < PSIS_K_INVESTIGATE


def test_heavy_ratios_fail_without_touching_loo() -> None:
    from diagnose_model import generate_report

    ratios = np.random.default_rng(1).normal(0.0, 3.0, size=200)
    report = generate_report(_quiet_idata(), inference_method="pathfinder", log_ratios=ratios)
    assert report["approximation_quality"]["ok"] is False
    assert report["loo"].get("computed") is False
    assert report["overall"]["ok"] is False
