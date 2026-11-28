"""Owned checks for the log-sd SE mode. Not a 400-replicate calibration."""

from __future__ import annotations

import numpy as np

from scipy import stats

from v2.calibrate import _spec, _target, fourth_standardized_moment
from v2.grade_v2 import _mean_scale_decision, absolute_comparison_z, log_sd_se_mode


def test_absolute_comparison_spends_half_the_supplied_tail() -> None:
    z = float(stats.norm.ppf(1.0 - 0.025 / 3))
    z_abs = absolute_comparison_z(z)
    assert z_abs > z
    assert abs(2.0 * float(stats.norm.sf(z_abs)) - float(stats.norm.sf(z))) < 1e-12


def test_sealed_shaped_spec_stays_on_the_plugin_path() -> None:
    spec = _spec(_target("normal"), wide_side="unevidenced", reference_moment=False)
    assert "fourth_standardized_moment" not in spec
    assert "studentize_mean_at_reference_sd" not in spec
    assert log_sd_se_mode(spec) == "screen_class_kappa_9"
    draws = np.random.default_rng(1).normal(size=(4, 250))
    detail: dict = {}
    status, _text, _code = _mean_scale_decision(draws, spec, 2.0, detail=detail)
    assert status in {"pass", "fail"}
    assert detail["se_mode"] == "screen_class_kappa_9"
    assert detail["scale_size_claim"] == "screen_class_kappa_le_9_only"
    assert detail["kappa_screen"] == 9.0
    assert abs(detail["se_log"] - (8.0 ** 0.5) / (2.0 * detail["ess_squares"] ** 0.5)) < 1e-12
    assert detail["log_z"] == 2.0
    assert detail["mean_z"] > detail["log_z"]
    sample_se = float(np.std(draws, ddof=1) / np.sqrt(detail["mean_ess"]) / spec["sd"])
    assert abs(detail["mean_se"] - sample_se) < 1e-12
    assert detail["mean_se_units"] == "sample_sd_over_reference_sd"
    flagged: dict = {}
    spec_flag = dict(spec)
    spec_flag["studentize_mean_at_reference_sd"] = True
    _mean_scale_decision(draws, spec_flag, 2.0, detail=flagged)
    assert flagged["mean_se"] == detail["mean_se"]
    assert flagged["mean_z"] == detail["mean_z"]


def test_wide_side_statuses_match_the_production_rule() -> None:
    draws = np.random.default_rng(2).normal(size=(4, 400))
    draws = (draws - draws.mean()) / draws.std(ddof=1)
    narrow = _spec(_target("normal"), wide_side="unevidenced")
    wide = _spec(_target("normal"), wide_side="unevidenced")
    both = _spec(_target("normal"), wide_side="fail")
    narrow_status, _text, narrow_code = _mean_scale_decision(0.7 * draws, narrow, 2.4)
    wide_status, wide_text, _code = _mean_scale_decision(1.8 * draws, wide, 2.4)
    both_status, _text, both_code = _mean_scale_decision(1.8 * draws, both, 2.4)
    assert narrow_status == "fail" and narrow_code == "S-MECH"
    assert wide_status == "unevidenced" and "wider" in wide_text
    assert both_status == "fail" and both_code == "S-MECH"


def test_indicator_helper_is_scored_sd_over_mean_ess_and_not_the_0468_seal() -> None:
    """Test-local regression. The 0468 exit 0 is source e92a2135, not this helper."""
    from v2.grade_v2 import _ess_mean_capped

    scale = 0.08523052378022994
    hull_lo = 0.20482272485284092
    n = 2000
    mean = hull_lo - 0.08 * scale
    ones = int(round(mean * n))
    flat = np.zeros(n)
    flat[np.linspace(0, n, ones, endpoint=False).astype(int)] = 1.0
    draws = flat.reshape(4, n // 4)
    spec = {
        "functional": "moment",
        "moments_finite": True,
        "mean": 0.21268203125,
        "sd": scale,
        "mean_se": 0.0,
        "mean_lo": hull_lo,
        "mean_hi": 0.217225390625,
        "tol_sd": 0.0,
        "scale": {"active": False},
        "studentize_mean_at_reference_sd": True,
    }
    detail: dict = {}
    status, evidence, _code = _mean_scale_decision(draws, spec, float(stats.norm.ppf(1.0 - 0.025 / 10)), detail=detail)
    sample_sd = float(np.std(draws, ddof=1))
    mean_ess = _ess_mean_capped(draws)
    assert mean_ess is not None
    expected = sample_sd / (scale * np.sqrt(mean_ess))
    assert abs(detail["mean_se"] - expected) < 1e-12
    assert abs(detail["mean_ess"] - mean_ess) < 1e-9
    assert detail["mean_se"] > 4.0 / np.sqrt(mean_ess)
    assert status == "pass", evidence
    assert detail["mean_excess"] > float(stats.norm.ppf(1.0 - 0.025 / 20)) / np.sqrt(mean_ess)


def test_exceedance_mean_se_keeps_the_indicator_variance() -> None:
    """The stored conditional-probability sd normalizes the mean. It is not the draw sd."""
    reference_sd = 0.08523052378022994
    draws = (np.random.default_rng(4).random((4, 500)) < 0.21).astype(float)
    spec = {
        "functional": "moment",
        "moments_finite": True,
        "mean": 0.21268203125,
        "sd": reference_sd,
        "mean_se": 0.0002557528598579823,
        "mean_lo": 0.20482272485284092,
        "mean_hi": 0.217225390625,
        "tol_sd": 0.0,
        "scale": {"active": False, "wide_side": "unevidenced"},
    }
    detail: dict = {}
    _mean_scale_decision(draws, spec, 2.8, detail=detail)
    sample_sd = float(np.std(draws, ddof=1))
    assert sample_sd > 3.0 * reference_sd
    assert abs(detail["mean_se"] - sample_sd / np.sqrt(detail["mean_ess"]) / reference_sd) < 1e-12
    assert detail["mean_se"] > 3.0 / np.sqrt(detail["mean_ess"])


def test_reference_moment_uses_the_analytic_kappa_and_not_a_sealed_default() -> None:
    spec = _spec(_target("t5"), wide_side="unevidenced", reference_moment=True)
    assert spec["fourth_standardized_moment"] == 9.0
    assert log_sd_se_mode(spec) == "reference_fourth_moment"
    assert fourth_standardized_moment("normal") == 3.0
    assert fourth_standardized_moment("lognormal") > 3.0


def test_infinite_fourth_moment_and_raw_moments_stay_unevidenced() -> None:
    draws = np.random.default_rng(2).normal(size=(4, 250))
    refused, evidence, code = _mean_scale_decision(
        draws,
        {
            "functional": "moment",
            "moments_finite": True,
            "fourth_moment_finite": False,
            "fourth_standardized_moment": 9.0,
            "mean": 0.0,
            "sd": 1.0,
            "tol_sd": 5.0,
            "code": "S-MECH",
            "scale": {"active": True, "log_sd_tol": 5.0, "log_sd_se": 0.0},
        },
        1.96,
    )
    assert refused == "unevidenced"
    assert code == "W-UNEV"
    assert log_sd_se_mode({"moments_finite": False, "fourth_standardized_moment": 3.0}) == "scale_block_inactive"
    assert (
        log_sd_se_mode(
            {
                "moments_finite": False,
                "fourth_standardized_moment": 3.0,
                "scale": {"active": True, "log_sd_tol": 0.0},
            }
        )
        == "refused_raw_moments_not_finite"
    )
    raw, raw_evidence, raw_code = _mean_scale_decision(
        np.exp(draws),
        {"functional": "moment", "moments_finite": False, "fourth_standardized_moment": 3.0, "mean": 1.0, "sd": 1.0},
        1.96,
    )
    assert raw == "unevidenced"
    assert raw_code == "W-UNEV"
    assert "raw moments" in raw_evidence
    bad, _text, bad_code = _mean_scale_decision(
        draws,
        {
            "functional": "moment",
            "moments_finite": True,
            "fourth_standardized_moment": float("nan"),
            "mean": 0.0,
            "sd": 1.0,
            "tol_sd": 5.0,
            "scale": {"active": True, "log_sd_tol": 5.0},
        },
        1.96,
    )
    assert bad == "unevidenced"
    assert bad_code == "W-UNEV"
    assert evidence


def test_one_kappa_is_not_applied_to_an_offset_hull() -> None:
    """A single fourth moment is one law. An offset list with width is not."""
    draws = np.random.default_rng(5).normal(size=(4, 250))
    hull = {
        "functional": "moment",
        "moments_finite": True,
        "fourth_standardized_moment": 9.0,
        "mean": 0.0,
        "sd": 1.0,
        "mean_se": 0.0,
        "tol_sd": 0.0,
        "code": "S-MECH",
        "scale": {
            "active": True,
            "log_sd_offsets": [0.0, 0.02],
            "log_sd_offset_se": [0.0, 0.0],
            "log_sd_se": 0.0,
            "wide_side": "fail",
        },
    }
    plain = dict(hull)
    plain.pop("fourth_standardized_moment")
    assert log_sd_se_mode(hull) == "screen_class_kappa_9"
    assert log_sd_se_mode(plain) == "screen_class_kappa_9"
    one_law = dict(hull)
    one_law["scale"] = {"active": True, "log_sd_tol": 0.0, "log_sd_se": 0.0, "wide_side": "fail"}
    assert log_sd_se_mode(one_law) == "reference_fourth_moment"
    hull_detail: dict = {}
    plain_detail: dict = {}
    law_detail: dict = {}
    _mean_scale_decision(draws, hull, 2.4, detail=hull_detail)
    _mean_scale_decision(draws, plain, 2.4, detail=plain_detail)
    _mean_scale_decision(draws, one_law, 2.4, detail=law_detail)
    assert hull_detail["se_mode"] == "screen_class_kappa_9"
    assert hull_detail["kappa_screen"] == 9.0
    assert hull_detail["kappa_skipped"] == "offset hull is not one law"
    assert hull_detail["se_log"] == plain_detail["se_log"]
    assert hull_detail["mean_se"] == plain_detail["mean_se"]
    assert "kappa_skipped" not in plain_detail
    assert law_detail["se_mode"] == "reference_fourth_moment"
    assert abs(law_detail["se_log"] - hull_detail["se_log"]) < 1e-12
    milder = dict(one_law)
    milder["fourth_standardized_moment"] = 3.0
    mild_detail: dict = {}
    _mean_scale_decision(draws, milder, 2.4, detail=mild_detail)
    assert mild_detail["se_mode"] == "reference_fourth_moment"
    assert abs(mild_detail["se_log"] - 0.5 * hull_detail["se_log"]) < 1e-12


def test_no_kappa_replay_spec_keeps_the_scored_sd_mean_se() -> None:
    """The screen specs have no kappa and mean_se 0. The mean SE is unchanged.

    JSON 07d490b0 measured the historical plug-in and does not adopt this SE.
    """
    draws = np.random.default_rng(6).normal(size=(4, 250))
    spec = _spec(_target("normal"), wide_side="unevidenced", reference_moment=False)
    assert spec["mean_se"] == 0.0
    assert "fourth_standardized_moment" not in spec
    assert "log_sd_offsets" not in spec["scale"]
    detail: dict = {}
    _mean_scale_decision(draws, spec, 2.3939797998185104, detail=detail)
    scored = float(np.std(draws, ddof=1))
    assert detail["se_mode"] == "screen_class_kappa_9"
    assert abs(detail["mean_se"] - scored / (float(spec["sd"]) * np.sqrt(detail["mean_ess"]))) < 1e-12
    assert detail["mean_z"] == absolute_comparison_z(2.3939797998185104)


def test_endpoint_se_and_zero_scale_follow_the_screen_contract() -> None:
    """C9 and C10. A non-finite endpoint is unevidenced. A zero scale is a fail."""
    draws = np.random.default_rng(7).normal(size=(4, 400))
    draws = 0.2 * (draws - draws.mean()) / draws.std(ddof=1)
    base = {
        "functional": "moment",
        "moments_finite": True,
        "mean": 0.0,
        "sd": 1.0,
        "mean_se": 0.0,
        "tol_sd": 0.0,
        "code": "S-MECH",
        "scale": {
            "active": True,
            "log_sd_offsets": [0.0, 0.01],
            "log_sd_offset_se": [0.0, 0.0],
            "wide_side": "fail",
        },
    }
    zero_detail: dict = {}
    pos_detail: dict = {}
    bad_detail: dict = {}
    zero = dict(base)
    positive = dict(base)
    positive["scale"] = dict(base["scale"])
    positive["scale"]["log_sd_offset_se"] = [0.05, 0.05]
    bad = dict(base)
    bad["scale"] = dict(base["scale"])
    bad["scale"]["log_sd_offset_se"] = [float("nan"), float("nan")]
    _mean_scale_decision(draws, zero, 2.4, detail=zero_detail)
    _mean_scale_decision(draws, positive, 2.4, detail=pos_detail)
    status, _text, code = _mean_scale_decision(draws, bad, 2.4, detail=bad_detail)
    assert zero_detail["log_side"] == "narrow"
    assert pos_detail["log_allowance"] > zero_detail["log_allowance"]
    assert status == "unevidenced" and code == "W-UNEV"
    flat = np.zeros((4, 80))
    flat[:, :40] = 1.0
    zero_scale, evidence, _code = _mean_scale_decision(np.zeros((4, 80)), {"functional": "moment", "moments_finite": True, "mean": 0.0, "sd": 1.0, "scale": {"active": True, "log_sd_tol": 0.0}}, 2.4)
    assert zero_scale == "fail" and "not positive" in evidence
    two_point = np.array([0.0, 1.0] * 40, dtype=float).reshape(4, 20)
    # Constant squared deviations: sd(u) is 0 and the sample sd is positive.
    repeated = np.resize(np.array([0.0, 1.0]), (4, 80))
    detail_repeat: dict = {}
    _mean_scale_decision(
        repeated,
        {"functional": "moment", "moments_finite": True, "mean": 0.5, "sd": 1.0, "tol_sd": 0.0, "scale": {"active": True, "log_sd_tol": 5.0, "log_sd_se": 0.0, "wide_side": "fail"}},
        2.4,
        detail=detail_repeat,
    )
    assert detail_repeat["se_mode"] == "screen_class_kappa_9"
    assert detail_repeat["se_log"] > 0.0
    del flat, two_point


def test_zero_se_wrong_scale_four_copies_fail_the_scale_leg() -> None:
    """C9. Four copies of one series, scaled by 0.2, quantiles removed.

    The seed is not the calibration seed. The series is lengthened until
    ``z_log * sqrt(2 / ESS_u) < |log(0.2)|``. The required status is fail
    on the scale leg.
    """
    import math

    from v2.calibrate import CALIBRATION_SEED, COMPARISONS, FAMILYWISE_ALPHA
    from v2.grade_v2 import screen_class_log_sd_se

    seed = 20261107
    assert seed != CALIBRATION_SEED
    z = float(stats.norm.ppf(1.0 - FAMILYWISE_ALPHA / COMPARISONS))
    z_log = absolute_comparison_z(z)
    nominal = abs(math.log(0.2))
    length = 40
    draws = None
    ess = None
    while length <= 200_000:
        series = np.random.default_rng(seed).normal(size=length)
        candidate = np.vstack([series, series, series, series])
        candidate = candidate - float(candidate.mean())
        candidate = 0.2 * candidate / float(candidate.std(ddof=1))
        _se, ess_u = screen_class_log_sd_se(candidate)
        if ess_u is not None and ess_u > 1.0 and z_log * math.sqrt(2.0 / ess_u) < nominal:
            draws = candidate
            ess = float(ess_u)
            break
        length *= 2
    assert draws is not None and ess is not None
    spec = {
        "functional": "moment",
        "moments_finite": True,
        "mean": 0.0,
        "sd": 1.0,
        "mean_se": 0.0,
        "tol_sd": 0.0,
        "code": "S-MECH",
        "scale": {
            "active": True,
            "log_sd_offsets": [0.0],
            "log_sd_offset_se": [0.0],
            "wide_side": "fail",
        },
    }
    assert "quantiles" not in spec["scale"]
    detail: dict = {}
    status, evidence, code = _mean_scale_decision(draws, spec, z, detail=detail)
    assert detail["se_mode"] == "screen_class_kappa_9"
    assert detail["se_log"] > 0.0
    assert detail["log_fail"] is True
    assert detail["mean_fail"] is False
    assert detail["quantile_fail"] is False
    assert status == "fail" and code == "S-MECH"
    assert evidence.startswith("scale log-ratio")
    assert z_log * math.sqrt(2.0 / ess) < nominal
