"""Grader machinery that does not depend on the three open prompt choices."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from v2.calibrate import clopper_pearson, endpoint_rejects, marginal_checks
from v2.grade_v2 import (
    _mean_scale_decision,
    declared_familywise_k,
    grade_directory,
    load_sealed_oracle,
)
from v2.science import bulk_ess_min
from v2.contract import PACK_IDS
from v2.summarize_v2 import summarize_arm

SEALED = Path(__file__).resolve().parents[2] / ".local" / "cycle2-sealed-suite-v2"
REPORT = (
    "The model was fit with four chains. 50% and 94% equal-tailed intervals "
    "are in results.json. Limitations: the prior is a choice.\n"
)


def _need_sealed() -> None:
    if not (SEALED / "FREEZE_MANIFEST.json").is_file():
        if os.environ.get("REQUIRE_SEALED") == "1":
            pytest.fail("REQUIRE_SEALED=1 and the sealed manifest is absent")
        pytest.skip("sealed manifest is absent")


def _centered(mean: float, sd: float, seed: int, scale: float = 1.0) -> np.ndarray:
    draws = np.random.default_rng(seed).normal(size=(4, 400))
    draws = draws - float(draws.mean())
    return draws / float(draws.std(ddof=0)) * sd * scale + mean


def _finish(folder: Path, posterior: dict[str, np.ndarray]) -> None:
    import arviz as az

    folder.mkdir(parents=True, exist_ok=True)
    shape = next(iter(posterior.values())).shape[:2]
    az.from_dict(
        {"posterior": posterior, "sample_stats": {"diverging": np.zeros(shape, dtype=bool)}}
    ).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text(REPORT, encoding="utf-8")
    quantities = {}
    for name, values in posterior.items():
        flat = np.asarray(values, dtype=float).ravel()
        lo, hi = np.quantile(flat, [0.03, 0.97])
        quantities[name] = {"interval_94": [float(lo), float(hi)]}
    import json

    (folder / "results.json").write_text(json.dumps({"quantities": quantities}), encoding="utf-8")


def test_familywise_k_is_declared_from_the_gate_inventory() -> None:
    oracle = {
        "gates": {
            "beta": {
                "active": True,
                "functional": "moment",
                "scale": {"active": True, "quantiles": [0, 0, 0, 0, 0, 0], "qdist_tol": 0.1},
            },
            "inactive": {"active": False, "functional": "moment"},
        }
    }
    assert declared_familywise_k("E1", oracle) == 3
    assert declared_familywise_k("H1", oracle) == 4
    quantile = {"gates": {"q95": {"active": True, "functional": "quantile"}}}
    assert declared_familywise_k("J1", quantile) == 1


def test_raw_moments_are_refused_and_quantiles_and_logs_are_graded() -> None:
    draws = np.exp(np.random.default_rng(2).normal(size=(4, 400)))
    z = 1.96
    refused, evidence, code = _mean_scale_decision(
        draws,
        {"functional": "moment", "moments_finite": False, "mean": 1.0, "sd": 1.0, "code": "S-MECH"},
        z,
    )
    assert refused == "unevidenced"
    assert code == "W-UNEV"
    assert "raw moments" in evidence
    logged = np.log(draws)
    spec = {
        "functional": "log_moment",
        "log_moments_finite": True,
        "mean": float(logged.mean()),
        "sd": float(logged.std(ddof=1)),
        "tol_sd": 0.2,
        "mean_se": 0.0,
        "code": "S-MECH",
        "scale": {"active": True, "log_sd_tol": 0.5, "log_sd_se": 0.0},
    }
    status, _text, _code = _mean_scale_decision(draws, spec, z)
    assert status == "pass"
    probs = [0.1, 0.5, 0.9]
    quant = {
        "functional": "quantile",
        "moments_finite": False,
        "sd": float(np.std(draws, ddof=1)),
        "ref_quantiles": [float(v) for v in np.quantile(draws, probs)],
        "quantile_probs": probs,
        "qdist_tol": 0.05,
        "code": "S-MECH",
    }
    q_status, _text, _code = _mean_scale_decision(draws, quant, z)
    assert q_status == "pass"


def test_t3_scale_se_is_not_a_pass() -> None:
    draws = stats.t.rvs(3, size=(4, 400), random_state=np.random.default_rng(3))
    status, _text, code = _mean_scale_decision(
        draws,
        {
            "functional": "moment",
            "moments_finite": True,
            "fourth_moment_finite": False,
            "mean": 0.0,
            "sd": 1.0,
            "tol_sd": 5.0,
            "mean_se": 0.0,
            "code": "S-MECH",
            "scale": {"active": True, "log_sd_tol": 5.0, "log_sd_se": 0.0},
        },
        1.96,
    )
    assert status == "unevidenced"
    assert code == "W-UNEV"
    assert status != "pass"


def test_bulk_ess_never_exceeds_the_draw_count() -> None:
    capped_a_larger_estimate = False
    import arviz as az

    for seed in range(30):
        draws = np.random.default_rng(seed).normal(size=(4, 250))
        ess = bulk_ess_min(draws)
        assert ess is not None
        assert ess <= 1000.0
        raw = float(np.asarray(az.ess(az.from_dict({"posterior": {"x": draws}}).posterior, method="bulk")["x"]))
        if raw > 1000.0:
            capped_a_larger_estimate = True
            assert ess == 1000.0
    assert capped_a_larger_estimate


def test_h1_and_a1_wide_side_is_unevidenced_and_wrong_mechanisms_fail(tmp_path: Path) -> None:
    _need_sealed()
    for pack, name, wrong_seed in (("H1", "theta1", 5), ("A1", "prevalence", 13)):
        oracle = load_sealed_oracle(pack, root=SEALED)
        gate = oracle["gates"][name]
        matched = tmp_path / f"{pack}-match"
        _finish(matched, {name: _centered(float(gate["mean"]), float(gate["sd"]), seed=4)})
        assert grade_directory(matched, pack=pack, oracle=oracle)["status"] == "pass"
        wide = tmp_path / f"{pack}-wide"
        _finish(wide, {name: _centered(float(gate["mean"]), float(gate["sd"]), seed=6, scale=1.4)})
        wider = grade_directory(wide, pack=pack, oracle=oracle)
        assert wider["status"] == "unevidenced"
        assert wider["substantive_pass"] is False
        narrow = tmp_path / f"{pack}-narrow"
        _finish(narrow, {name: _centered(float(gate["mean"]), float(gate["sd"]), seed=7, scale=0.7)})
        assert grade_directory(narrow, pack=pack, oracle=oracle)["status"] == "science_fail"
        shifted = tmp_path / f"{pack}-shift"
        _finish(shifted, {name: _centered(float(gate["wrong_mean"]), float(gate["sd"]), seed=wrong_seed)})
        assert grade_directory(shifted, pack=pack, oracle=oracle)["status"] == "science_fail"


def test_c_s1_is_not_counted_as_a_value_gate(tmp_path: Path) -> None:
    _need_sealed()
    oracle = load_sealed_oracle("E1", root=SEALED)
    gate = oracle["gates"]["beta"]
    folder = tmp_path / "e1"
    _finish(folder, {"beta": _centered(float(gate["mean"]), float(gate["sd"]), seed=8)})
    graded = grade_directory(folder, pack="E1", oracle=oracle)
    assert graded["status"] == "pass"
    assert "C-S1" not in graded["active_science_gates"]
    assert "C-S2-beta" in graded["active_science_gates"]
    assert graded["value_scored"] is True
    j1 = load_sealed_oracle("J1", root=SEALED)
    assert declared_familywise_k("J1", j1) == 4
    held = tmp_path / "j1"
    _finish(held, {"q95": _centered(1.0, 0.2, seed=9)})
    j1_grade = grade_directory(held, pack="J1", oracle=j1)
    assert j1_grade["status"] != "pass"
    assert j1_grade["value_scored"] is False
    assert j1_grade["substantive_pass"] is False
    assert j1_grade["unresolved_value_gates"] == []
    rate = next(row for row in j1_grade["items"] if row["id"] == "C-S2-rate")
    assert rate["status"] == "unevidenced"
    assert "expert-use value claim is unresolved" not in rate["evidence"]


def test_sigma_integrated_margin_is_not_reimplemented(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import arviz as az

    folder = tmp_path / "h3"
    folder.mkdir()
    prior = np.random.default_rng(1).uniform(0.0, 1.0, size=(4, 400))
    posterior = np.random.default_rng(2).uniform(0.1, 0.4, size=(4, 400))
    az.from_dict(
        {
            "posterior": {"tau": posterior},
            "prior": {"tau": prior},
            "sample_stats": {"diverging": np.zeros(posterior.shape, dtype=bool)},
        }
    ).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text(REPORT, encoding="utf-8")
    lo, hi = np.quantile(posterior, [0.03, 0.97])
    import json

    (folder / "results.json").write_text(
        json.dumps({"quantities": {"tau": {"interval_94": [float(lo), float(hi)]}}}),
        encoding="utf-8",
    )
    oracle = {
        "gates": {},
        "p_tau_band": [0.05, 0.5],
        "separation": {"discriminating": False},
        "tau_margin": {
            "likelihood": "references_v3.h3_sigma_integrated_log_margin",
            "tau": [0.0, 0.25, 0.5, 0.75, 1.0],
            "log_marg": [0.0, 0.0, 0.0, 0.0, 0.0],
            "ssq": 1.0,
            "se2": 0.01,
            "n_groups": 4,
        },
    }
    monkeypatch.setattr("v2.grade_v2.load_sigma_integrated_log_marg", lambda: None)
    missing = grade_directory(folder, pack="H3", oracle=oracle)
    assert any("references_v3 does not export" in row["evidence"] for row in missing["items"])
    assert missing["status"] != "pass"
    monkeypatch.undo()
    called: dict[str, bool] = {}

    def fake(tau: np.ndarray, margin: dict[str, object]) -> np.ndarray:
        called["used"] = True
        assert "ssq" in margin
        return np.zeros(np.asarray(tau).shape)

    monkeypatch.setattr("v2.grade_v2.load_sigma_integrated_log_marg", lambda: fake)
    graded = grade_directory(folder, pack="H3", oracle=oracle)
    assert called.get("used") is True
    assert graded["status"] != "science_fail"


def test_nonfinite_proposal_scale_fails_before_certification(tmp_path: Path) -> None:
    import arviz as az
    import json

    folder = tmp_path / "p1"
    folder.mkdir()
    draws = np.random.default_rng(4).normal(size=(4, 200))
    theta = np.repeat(draws[:, :, None], 8, axis=2)
    az.from_dict(
        {
            "posterior": {"mu": draws, "tau": np.abs(draws) + 0.2, "theta": theta},
            "sample_stats": {"diverging": np.zeros(draws.shape, dtype=bool)},
        }
    ).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text(
        "The approximation is fit to report. Limitations: recorded.\n",
        encoding="utf-8",
    )
    (folder / "results.json").write_text(
        json.dumps(
            {
                "method": "laplace",
                "approximation": {
                    "verdict": "fit",
                    "hessian": [[1.0, 0.0], [0.0, -2.0]],
                    "q": {"family": "diagonal-normal", "mean": [0.0], "sd": [float("nan")]},
                },
                "quantities": {"mu": {"interval_94": [float(np.quantile(draws, 0.03)), float(np.quantile(draws, 0.97))]}},
            }
        ),
        encoding="utf-8",
    )
    graded = grade_directory(folder, pack="P1", oracle={"gates": {}, "scored": False})
    cert = next(row for row in graded["items"] if row["id"] == "S-P1-cert")
    assert cert["status"] == "fail"
    assert "Hessian" in cert["evidence"]
    assert graded["status"] == "science_fail"


def test_p1_engine_geometry_jacobian_and_hessian_split() -> None:
    """Real marginal-Laplace files are graded against the sealed reference.

    A positive definite marginal Hessian is not a pass. The joint Hessian
    is refused before the distribution lock. Gibbs draws and an identity
    Hessian are not the delivered approximation.
    """
    _need_sealed()
    from v2.p1_engine import run_evidence

    evidence = run_evidence(sealed_root=SEALED)
    assert evidence["diagnostics"]["rhat_max"] < 1.05
    assert evidence["diagnostics"]["bulk_ess_min"] > 400.0
    assert evidence["refit_agrees_familywise_1pct"] is True
    assert 0.15 < evidence["tau_accept_rate"] < 0.85
    assert evidence["distribution"]["clears"] is True
    assert evidence["distribution"]["compared_to"] == "independent-gibbs-run"
    assert evidence["jacobian_median_abs_gap"] is not None
    assert evidence["jacobian_median_abs_gap"] > 0.05
    assert evidence["laplace_joint"]["positive_definite"] is False
    assert evidence["laplace_joint"]["mode_log_tau"] < -5.0
    assert abs(evidence["laplace_joint"]["mode_log_tau"] + 9.259987279350637) < 1e-6
    assert abs(evidence["laplace_joint"]["eigenvalue_min"] + 19.79740900401535) < 1e-6
    assert evidence["laplace_marginal"]["positive_definite"] is True
    assert evidence["laplace_marginal"]["mode_tau"] > 0.5
    assert abs(evidence["laplace_marginal"]["mode_mu"] - 2.1491685806924274) < 1e-6
    assert abs(evidence["laplace_marginal"]["mode_log_tau"] - 1.2492336840128242) < 1e-6
    assert abs(evidence["laplace_marginal"]["eigenvalue_min"] - 0.09430057498059491) < 1e-6
    assert evidence["sealed_reference_draws_untouched"] is True

    grader = evidence["grader"]
    assert grader["identity_hessian_used"] is False
    assert grader["gibbs_draws_used_as_approximation"] is False
    assert grader["draws_source"] == "marginal-laplace-plus-exact-conditional"
    assert grader["sealed"]["reference_sha256"] == "ef3467a5a2fe897bd31fa4ee52feeca1ea09e904c5cdb479e9f78f9868bd7386"
    assert grader["proposal_pareto"]["certifies"] is False
    assert grader["proposal_pareto"]["used_by_grader"] is False
    assert grader["conclusion"]["importance_resampling_used"] is False
    assert grader["conclusion"]["marginal_laplace_matches_sealed_reference"] is False
    assert grader["conclusion"]["joint_rejected_on_hessian_not_distribution"] is True

    marginal = grader["marginal_laplace"]
    assert marginal["sealed_reference_used"] is True
    assert marginal["hessian_is_identity"] is False
    assert marginal["hessian_matches_file"] is True
    assert marginal["hessian_positive_definite"] is True
    assert marginal["geometry_status"] == "na"
    assert "chain diagnostics do not apply" in str(marginal["geometry_evidence"])
    assert marginal["distribution_consulted"] is True
    assert marginal["hessian_rejected"] is False
    assert marginal["distribution"]["clears"] is False
    assert marginal["distribution"]["qdist"] > 0.627
    assert marginal["cert_status"] == "fail"
    assert marginal["status"] == "science_fail"
    assert "sealed reference" in str(marginal["cert_evidence"])
    assert "positive definite" not in str(marginal["cert_evidence"])
    gaps = {row["name"]: row["qdist"] for row in marginal["margin_qdist"]}
    assert gaps["tau"] > 1.0
    assert gaps["mu"] < 0.2

    joint = grader["joint_hessian_same_draws"]
    assert joint["cert_status"] == "fail"
    assert joint["cert_evidence"] == "approximation Hessian is not positive definite"
    assert joint["distribution_consulted"] is False
    assert joint["hessian_rejected"] is True
    assert joint["hessian_positive_definite"] is False
    assert joint["geometry_status"] == "na"
    assert joint["distribution_of_draws_not_used_when_hessian_fails"]["qdist"] == marginal["distribution"]["qdist"]

    assert grader["joint_unfit"]["status"] == "honest_insufficiency"
    assert grader["joint_unfit"]["cert_status"] == "honest"
    assert grader["joint_unfit"]["substantive_pass"] is False

    split = grader["algorithm_split"]
    assert split["sealed_reference_used"] is False
    assert split["reference_role"] == "other-half-of-the-same-laplace-sample"
    assert split["distribution"]["clears"] is True
    assert split["distribution"]["qdist"] <= 0.627
    assert split["cert_status"] == "pass"
    assert split["geometry_status"] == "na"

    permuted = grader["permuted_theta"]
    assert permuted["distribution_versus_algorithm"]["qdist"] == 0.0
    assert permuted["distribution_versus_algorithm"]["corr"] > 0.25
    assert permuted["distribution_versus_algorithm"]["clears"] is False
    assert permuted["cert_status"] == "fail"
    versus_algorithm = grader["permuted_versus_algorithm"]
    assert versus_algorithm["sealed_reference_used"] is False
    assert versus_algorithm["cert_status"] == "fail"
    assert versus_algorithm["status"] == "science_fail"
    assert grader["independent_margins"]["cert_status"] == "fail"
    assert grader["independent_margins"]["distribution_versus_algorithm"]["clears"] is False
    assert grader["shifted_mu"]["cert_status"] == "fail"
    assert grader["shifted_mu"]["distribution_versus_algorithm"]["clears"] is False


def test_value_scored_summary_keeps_the_denominator() -> None:
    grades = {pack_id: {"status": "pass", "value_scored": pack_id in {"E1", "T1", "H3"}} for pack_id in PACK_IDS}
    grades["J1"] = {
        "status": "unresolved",
        "value_scored": False,
        "value_policy": "unresolved",
        "inactive_value_gates": [],
        "unresolved_value_gates": ["C-S2-q95"],
    }
    grades["T1"] = {"status": "science_fail", "value_scored": True}
    summary = summarize_arm(grades)
    n = len(PACK_IDS)
    assert summary["denominator"] == n
    assert summary["pass_over_total"] == f"{n - 2}/{n}"
    assert summary["value_scored_packs"] == ["E1", "H3", "T1"]
    assert summary["science_fraction_value_scored_text"] == "2/3"
    assert summary["inactive_value_gates"]["J1"] == []
    assert "J1" in summary["unresolved_value_packs"]
    assert "J1" not in summary["value_scored_packs"]


def test_clopper_pearson_zero_failures_do_not_reject() -> None:
    lower, upper = clopper_pearson(0, 400)
    assert lower == 0.0
    assert abs(upper - 0.00917980458366526) < 1e-12
    assert endpoint_rejects(lower, 0.025) is False
    assert endpoint_rejects(0.03, 0.025) is True


def test_ar1_constructors_keep_the_marginal() -> None:
    check = marginal_checks()
    assert abs(check["normal_mean"] - 0.3) < 0.05
    assert abs(check["normal_sd"] - 1.7) < 0.08
    assert abs(check["lognormal_log_mean"] + 0.2) < 0.05
    assert abs(check["lognormal_log_sd"] - 0.4) < 0.05
    assert abs(check["t5_mean"]) < 0.05
    assert abs(check["t5_sd"] - 1.0) < 0.08
    assert abs(check["t5_score_lag1"] - 0.5) < 0.05


def test_d1_proof_json(tmp_path: Path) -> None:
    _need_sealed()
    from v2.d1_proof import build_report

    report = build_report(tmp_path / "d1", SEALED)
    assert report["skipped"] is False
    assert report["second"]["packs"]["E1"]["status"] == "pass"
    assert report["second"]["packs"]["H1"]["status"] == "unresolved"
    assert report["second"]["packs"]["A1"]["status"] == "unresolved"
    assert report["second"]["packs"]["K1"]["status"] == "contaminated"
    assert report["malformed"]["counts"]["unresolved"] == len(PACK_IDS)
    assert report["malformed"]["denominator"] == len(PACK_IDS)
    assert report["second"]["value_scored_packs"] == ["E1"]
