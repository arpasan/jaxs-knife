"""Consume the staged references export without treating inactive gates as closed."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from v2.contract import PACK_IDS
from v2.grade_v2 import (
    _mean_scale_decision,
    declared_familywise_k,
    grade_directory,
    load_sealed_oracle,
    load_sigma_integrated_log_marg,
    log_sd_se_mode,
)
from v2.references_v3 import h3_sigma_integrated_log_margin
from v2.score_arm import inspect_binding, score_arm

STAGING = Path(__file__).resolve().parents[2] / ".local" / "staging" / "oracles"
REPO = Path(__file__).resolve().parents[2]
ORIGINAL_SEAL = REPO / ".local" / "cycle2-sealed"
HISTORICAL_SCORE_SEAL = REPO / ".local" / "cycle2-sealed-084ab6cc"
MAINTENANCE_SEAL = REPO / ".local" / "cycle2-sealed-maintenance"
SUITE_SEAL = REPO / ".local" / "cycle2-sealed-suite-v11"
PINNED_TEST = "evals/l2/test_references_integration.py"
GRADER = "evals/l2/v2/grade_v2.py"
HISTORICAL_GRADER = "084ab6ccd38263f2adafe22f9ce6a13a0343498473aafaad9078f22dfbe45cce"


def _max_positive_ulp(left: np.ndarray, right: np.ndarray) -> int:
    """Largest integer spacing of two positive float64 arrays."""
    a = np.asarray(left, dtype=np.float64).ravel()
    b = np.asarray(right, dtype=np.float64).ravel()
    return int(np.max(np.abs(a.view(np.int64) - b.view(np.int64))))


def _fragment(pack: str) -> dict:
    body = json.loads((STAGING / f"{pack}.json").read_text(encoding="utf-8"))
    return body["fragments"][0]


def _moment_spec(fragment: dict, sd: float) -> dict:
    return {
        "functional": "moment",
        "moments_finite": True,
        "fourth_moment_finite": True,
        "mean": float(fragment["mean_lo"]),
        "mean_lo": fragment["mean_lo"],
        "mean_hi": fragment["mean_hi"],
        "sd": sd,
        "mean_se": 0.0,
        "tol_sd": 0.0,
        "code": "S-MECH",
        "scale": {
            "active": True,
            "log_sd_offsets": fragment["log_sd_offsets"],
            "log_sd_offset_se": fragment["log_sd_offset_se"],
            "wide_side": fragment["wide_side"],
        },
    }


def _centered(mean: float, sd: float, seed: int) -> np.ndarray:
    draws = np.random.default_rng(seed).normal(size=(4, 400))
    draws = draws - float(draws.mean())
    return draws / float(draws.std(ddof=0)) * sd + mean


def test_h3_export_matches_the_staged_margin() -> None:
    fragment = _fragment("H3")
    tau = np.asarray(fragment["tau"], dtype=float)
    stored = np.asarray(fragment["log_marg"], dtype=float)
    exported = h3_sigma_integrated_log_margin(
        tau,
        np.asarray(fragment["means"], dtype=float),
        np.asarray(fragment["counts"], dtype=float),
        float(fragment["ssw"]),
    )
    assert exported.shape == stored.shape
    # This image's libm (numpy 2.2.4 / scipy 1.18.1) differs from the stored
    # table by one float64 ulp. The stored table is unchanged.
    assert _max_positive_ulp(exported, stored) <= 1
    adapter = load_sigma_integrated_log_marg()
    assert adapter is not None
    through_grader = np.asarray(adapter(tau, fragment), dtype=float)
    assert _max_positive_ulp(through_grader, stored) <= 1
    assert fragment["activation"]["active"] is True
    assert fragment["activation"]["blocked_on"] == []
    assert fragment["slack_unchanged"] == 0.15
    margin = fragment["tau_margin"]
    assert margin["sigma"] is None
    assert margin["ssq"] is None
    assert margin["se2"] is None


def test_j1_rate_fragment_is_one_scored_law() -> None:
    from v2.references_v3 import build_j1

    built = build_j1({"J1": "9c8e9c99fa99993ef5ffff887434f6d715984e38c07da8fa2264c68422aed110"})
    fragment = built["fragment"]
    assert fragment["estimand"] == "rate"
    assert fragment["functional"] == "moment"
    assert fragment["moments_finite"] is True
    assert fragment["fourth_moment_finite"] is True
    assert fragment["wide_side"] == "fail"
    assert fragment["expert_target_identified"] is True
    assert fragment["value_gate_complete"] is True
    assert fragment["activation"]["active"] is True
    assert fragment["activation"]["blocked_on"] == []
    assert "class_kappa_certified" not in fragment
    assert fragment["fourth_standardized_moment"] != 9.0


def test_e1_fragment_passes_inside_the_hull_and_fails_printed_x() -> None:
    fragment = _fragment("E1")
    reference = next(row for row in fragment["admissible"] if row["label"] == "P1_moment")
    spec = _moment_spec(fragment, float(reference["sd"]))
    status, _text, _code = _mean_scale_decision(
        _centered(float(reference["mean"]), float(reference["sd"]), seed=4),
        spec,
        2.4,
    )
    assert status == "pass"
    printed = next(row for row in fragment["negatives"] if row["label"] == "printed_x")
    failed, _text, code = _mean_scale_decision(
        _centered(float(printed["mean"]), float(printed["sd"]), seed=5),
        spec,
        2.4,
    )
    assert failed == "fail"
    assert code == "S-MECH"
    wide = next(row for row in fragment["negatives"] if row["label"] == "sd_times_1.6")
    unevidenced, evidence, _code = _mean_scale_decision(
        _centered(float(wide["mean"]), float(wide["sd"]), seed=6),
        spec,
        2.4,
    )
    assert unevidenced == "unevidenced"
    assert "wider than the stored band" in evidence
    narrow = next(row for row in fragment["negatives"] if row["label"] == "sd_times_0.7")
    narrow_status, _text, _code = _mean_scale_decision(
        _centered(float(narrow["mean"]), float(narrow["sd"]), seed=7),
        spec,
        2.4,
    )
    assert narrow_status == "fail"


def test_sealed_e1_h1_hulls_score_and_h3_uses_the_integrated_margin(tmp_path: Path) -> None:
    sealed = Path(__file__).resolve().parents[2] / ".local" / "cycle2-sealed"
    e1 = load_sealed_oracle("E1", root=sealed)
    gate = e1["gates"]["beta"]
    assert gate["mean_lo"] > 1.20
    assert gate["mean_hi"] < 1.40
    assert gate["active"] is True
    folder = tmp_path / "e1"
    _write_pack(folder, {"beta": _centered(float(gate["mean"]), float(gate["sd"]), seed=11)})
    assert grade_directory(folder, pack="E1", oracle=e1)["status"] == "pass"
    printed = next(row for row in _fragment("E1")["negatives"] if row["label"] == "printed_x")
    bad = tmp_path / "printed"
    _write_pack(bad, {"beta": _centered(float(printed["mean"]), float(printed["sd"]), seed=12)})
    assert grade_directory(bad, pack="E1", oracle=e1)["status"] == "science_fail"

    h1 = load_sealed_oracle("H1", root=sealed)
    theta = h1["gates"]["theta1"]
    assert abs(float(theta["mean"]) - (-2.40826)) < 0.002
    matched = tmp_path / "h1"
    _write_pack(matched, {"theta1": _centered(float(theta["mean"]), float(theta["sd"]), seed=13)})
    assert grade_directory(matched, pack="H1", oracle=h1)["status"] == "pass"
    pooled = tmp_path / "pool"
    _write_pack(pooled, {"theta1": _centered(float(theta["wrong_mean"]), float(theta["sd"]), seed=14)})
    assert grade_directory(pooled, pack="H1", oracle=h1)["status"] == "science_fail"

    h3 = load_sealed_oracle("H3", root=sealed)
    margin = h3["tau_margin"]
    assert margin["export"]["function"] == "h3_sigma_integrated_log_margin"
    assert margin["sigma"] is None
    assert margin["ssq"] is None
    assert margin["se2"] is None
    assert h3["slack"] == 0.15
    assert h3["separation"]["discriminating"] is False
    assert h3["h3_claim"] == "rejected"
    tau = np.asarray(margin["tau"], dtype=float)
    exported = h3_sigma_integrated_log_margin(
        tau,
        np.asarray(margin["means"], dtype=float),
        np.asarray(margin["counts"], dtype=float),
        float(margin["ssw"]),
    )
    assert _max_positive_ulp(exported, np.asarray(margin["log_marg"], dtype=float)) <= 1


def test_sealed_t1_forecast_passes_inside_the_hull_and_j1_is_not_value_coverage(tmp_path: Path) -> None:
    sealed = Path(__file__).resolve().parents[2] / ".local" / "cycle2-sealed"
    oracle = load_sealed_oracle("T1", root=sealed)
    forecasts = oracle["forecast_gates"]
    assert forecasts["y_future_h1"]["active"] is True
    assert forecasts["y_future_h3"]["active"] is False
    assert forecasts["p_any_next_12_exceeds_13"]["active"] is True
    assert forecasts["p_any_next_12_exceeds_13"]["scale_kind"] == "posterior_sd_of_P_any_gt_13_given_theta"
    assert forecasts["p_any_next_12_exceeds_13"]["scale"]["active"] is False
    paths = np.zeros((4, 400, 12))
    for name, spec in forecasts.items():
        if spec.get("estimand_kind") != "horizon":
            continue
        column = int(spec["horizon"]) - 1
        paths[:, :, column] = _centered(float(spec["mean"]), float(spec["sd"]), seed=20 + column).reshape(4, 400)
    for column in range(12):
        if np.all(paths[:, :, column] == 0.0):
            paths[:, :, column] = paths[:, :, 0]
    folder = tmp_path / "t1"
    _write_predictive(folder, paths)
    graded = grade_directory(folder, pack="T1", oracle=oracle)
    h1_row = next(row for row in graded["items"] if row["id"] == "C-S2-y_future_h1")
    assert h1_row["status"] == "pass", h1_row
    held = next(row for row in graded["items"] if row["id"] == "C-S2-y_future_h3")
    assert held["status"] == "na"
    exceed = forecasts["p_any_next_12_exceeds_13"]
    hit = np.full((4, 400, 12), 8.0)
    n_hit = int(round(float(exceed["mean"]) * hit.shape[0] * hit.shape[1]))
    hit.reshape(-1, 12)[:n_hit, 0] = 20.0
    exceed_dir = tmp_path / "exceed"
    _write_predictive(exceed_dir, hit)
    exceed_grade = grade_directory(exceed_dir, pack="T1", oracle=oracle)
    exceed_row = next(row for row in exceed_grade["items"] if row["id"] == "C-S2-p_any_next_12_exceeds_13")
    assert exceed_row["status"] == "pass", exceed_row

    j1 = load_sealed_oracle("J1", root=sealed)
    assert j1["value_policy"] == "scored"
    assert j1["value_claim"] == "scored"
    assert j1["expert_target_identified"] is True
    assert j1["gates"]["rate"]["active"] is True
    assert "q95" not in j1["gates"]
    assert "class_kappa_certified" not in j1["gates"]["rate"]
    arm = tmp_path / "arm"
    for pack_id in PACK_IDS:
        (arm / pack_id).mkdir(parents=True)
        (arm / pack_id / "report.md").write_text("Limitations: empty.\n", encoding="utf-8")
    e1 = load_sealed_oracle("E1", root=ORIGINAL_SEAL)
    _write_pack(arm / "E1", {"beta": _centered(float(e1["gates"]["beta"]["mean"]), float(e1["gates"]["beta"]["sd"]), seed=30)})
    binding = inspect_binding(
        json.loads((SUITE_SEAL / "FREEZE_MANIFEST.json").read_text(encoding="utf-8")),
        code_root=REPO,
        sealed_root=SUITE_SEAL,
    )
    assert binding["ok"] is True
    assert binding["failures"] == []
    summary = score_arm(arm, sealed=SUITE_SEAL, code_root=REPO)
    assert summary["binding"]["ok"] is True
    assert summary["binding"]["failures"] == []
    assert summary["denominator"] == len(PACK_IDS)
    assert "J1" not in summary["unresolved_value_packs"]
    assert "J1" not in summary["value_scored_packs"]
    assert summary["packs"]["J1"]["status"] != "pass"
    assert summary["packs"]["E1"]["status"] == "pass"
    assert summary["packs"]["E1"]["status"] != "unresolved"


def test_mismatched_grader_references_and_pins_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_bytes = (ORIGINAL_SEAL / "FREEZE_MANIFEST.json").read_bytes()
    historical_bytes = (HISTORICAL_SCORE_SEAL / "FREEZE_MANIFEST.json").read_bytes()
    maintenance_bytes = (MAINTENANCE_SEAL / "FREEZE_MANIFEST.json").read_bytes()
    historical = json.loads(historical_bytes)
    maintenance = json.loads(maintenance_bytes)
    changed = [
        key
        for key, value in historical["public_hashes"].items()
        if maintenance["public_hashes"][key] != value
    ]
    assert changed == [PINNED_TEST]
    assert maintenance["public_hashes"][GRADER] == historical["public_hashes"][GRADER] == HISTORICAL_GRADER
    assert hashlib.sha256((REPO / GRADER).read_bytes()).hexdigest() != HISTORICAL_GRADER
    assert maintenance["public_hashes"][PINNED_TEST] != historical["public_hashes"][PINNED_TEST]
    for key, value in historical.items():
        if key != "public_hashes":
            assert maintenance[key] == value

    def boom(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise AssertionError("scientific grader ran after a binding failure")

    monkeypatch.setattr("v2.score_arm.grade_directory", boom)
    arm = tmp_path / "arm"
    for pack_id in PACK_IDS:
        (arm / pack_id).mkdir(parents=True)

    live = inspect_binding(
        json.loads((SUITE_SEAL / "FREEZE_MANIFEST.json").read_text(encoding="utf-8")),
        code_root=REPO,
        sealed_root=SUITE_SEAL,
    )
    assert live["ok"] is True
    assert live["failures"] == []

    wrong_grader = tmp_path / "wrong-grader"
    shutil.copytree(MAINTENANCE_SEAL, wrong_grader, symlinks=True)
    grader_manifest = wrong_grader / "FREEZE_MANIFEST.json"
    grader_text = grader_manifest.read_text(encoding="utf-8")
    grader_needle = f'"{GRADER}": "{HISTORICAL_GRADER}"'
    assert grader_text.count(grader_needle) == 1
    grader_manifest.write_text(
        grader_text.replace(grader_needle, f'"{GRADER}": "{"0" * 64}"', 1),
        encoding="utf-8",
    )
    stale = score_arm(arm, sealed=wrong_grader, code_root=REPO)
    assert stale["binding"]["ok"] is False
    assert stale["counts"]["unresolved"] == len(PACK_IDS)
    assert stale["counts"]["pass"] == 0
    assert any(
        item["kind"] == "public_hash_mismatch" and item["path"] == GRADER
        for item in stale["binding"]["failures"]
    )

    tampered_seal = tmp_path / "tampered-reference"
    shutil.copytree(MAINTENANCE_SEAL, tampered_seal, symlinks=True)
    oracle_path = tampered_seal / "E1" / "oracle.json"
    oracle_path.write_bytes(oracle_path.read_bytes() + b"\n")
    tampered_ref = score_arm(arm, sealed=tampered_seal, code_root=REPO)
    assert tampered_ref["binding"]["ok"] is False
    assert tampered_ref["counts"]["unresolved"] == len(PACK_IDS)
    assert tampered_ref["counts"]["pass"] == 0
    assert any(
        item["kind"] == "sealed_hash_mismatch" and item["path"] == "E1/oracle.json"
        for item in tampered_ref["binding"]["failures"]
    )

    tampered_pin = tmp_path / "tampered-pin"
    shutil.copytree(MAINTENANCE_SEAL, tampered_pin, symlinks=True)
    manifest_path = tampered_pin / "FREEZE_MANIFEST.json"
    text = manifest_path.read_text(encoding="utf-8")
    needle = '"evals/l2/isolation.py": "'
    start = text.index(needle) + len(needle)
    assert text[start : start + 64] != "0" * 64
    manifest_path.write_text(text[:start] + ("0" * 64) + text[start + 64 :], encoding="utf-8")
    tampered = score_arm(arm, sealed=tampered_pin, code_root=REPO)
    assert tampered["binding"]["ok"] is False
    assert tampered["counts"]["unresolved"] == len(PACK_IDS)
    assert tampered["counts"]["pass"] == 0
    assert any(
        item["kind"] == "public_hash_mismatch" and item["path"] == "evals/l2/isolation.py"
        for item in tampered["binding"]["failures"]
    )

    historical_binding = inspect_binding(
        historical,
        code_root=REPO,
        sealed_root=HISTORICAL_SCORE_SEAL,
    )
    assert historical_binding["ok"] is False
    assert {item["kind"] for item in historical_binding["failures"]} == {
        "public_hash_mismatch",
        "sealed_oracle_unbound",
        "required_unbound",
    }
    historical_paths = {
        item["path"] for item in historical_binding["failures"] if item["kind"] == "public_hash_mismatch"
    }
    assert PINNED_TEST in historical_paths
    assert GRADER in historical_paths
    assert {item["path"] for item in historical_binding["failures"] if item["kind"] == "sealed_oracle_unbound"} == {
        "X1/oracle.json",
        "X2/oracle.json",
    }
    assert (ORIGINAL_SEAL / "FREEZE_MANIFEST.json").read_bytes() == original_bytes
    assert (HISTORICAL_SCORE_SEAL / "FREEZE_MANIFEST.json").read_bytes() == historical_bytes
    assert (MAINTENANCE_SEAL / "FREEZE_MANIFEST.json").read_bytes() == maintenance_bytes


def _write_pack(folder: Path, posterior: dict[str, np.ndarray]) -> None:
    import arviz as az

    folder.mkdir(parents=True, exist_ok=True)
    shape = next(iter(posterior.values())).shape[:2]
    az.from_dict(
        {
            "posterior": posterior,
            "sample_stats": {"diverging": np.zeros(shape, dtype=bool)},
        }
    ).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text("Limitations: recorded.\n", encoding="utf-8")
    name = next(iter(posterior))
    flat = np.asarray(posterior[name], dtype=float).ravel()
    lo, hi = np.quantile(flat, [0.03, 0.97])
    (folder / "results.json").write_text(
        json.dumps({"quantities": {name: {"interval_94": [float(lo), float(hi)]}}}),
        encoding="utf-8",
    )


def _write_predictive(folder: Path, paths: np.ndarray) -> None:
    import arviz as az

    folder.mkdir(parents=True, exist_ok=True)
    az.from_dict(
        {
            "posterior": {"y_next": paths[:, :, 0]},
            "posterior_predictive": {"y_future": paths},
            "sample_stats": {"diverging": np.zeros(paths.shape[:2], dtype=bool)},
        }
    ).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text("Limitations: recorded.\n", encoding="utf-8")
    flat = paths[:, :, 0].ravel()
    lo, hi = np.quantile(flat, [0.03, 0.97])
    (folder / "results.json").write_text(
        json.dumps({"quantities": {"y_next": {"interval_94": [float(lo), float(hi)]}}}),
        encoding="utf-8",
    )


def test_exceedance_scores_one_path_indicator_and_ignores_a_conditional_column(tmp_path: Path) -> None:
    sealed = Path(__file__).resolve().parents[2] / ".local" / "cycle2-sealed"
    oracle = load_sealed_oracle("T1", root=sealed)
    gate = oracle["forecast_gates"]["p_any_next_12_exceeds_13"]
    assert gate["estimand_kind"] == "exceedance"
    assert gate["scale"]["active"] is False
    assert gate["scale_kind"] == "posterior_sd_of_P_any_gt_13_given_theta"
    assert gate["sd"] == 0.08523052378022994

    def paths_at_rate(rate: float) -> np.ndarray:
        per_chain = int(round(rate * 2000))
        hit = np.zeros((4, 2000), dtype=bool)
        hit[:, np.linspace(0, 1999, per_chain, dtype=int)] = True
        draws = np.full((4, 2000, 12), 8.0)
        draws[:, :, 0] = np.where(hit, 20.0, 8.0)
        return draws

    inside = tmp_path / "indicator-inside"
    paths = paths_at_rate(float(gate["mean"]))
    _write_predictive(inside, paths)
    import arviz as az

    az.from_dict(
        {
            "posterior": {
                "y_next": paths[:, :, 0],
                "p_any_next_12_exceeds_13": np.full(paths.shape[:2], 0.90),
            },
            "posterior_predictive": {"y_future": paths},
            "sample_stats": {"diverging": np.zeros(paths.shape[:2], dtype=bool)},
        }
    ).to_netcdf(inside / "inference_data.nc")
    inside_row = next(
        row
        for row in grade_directory(inside, pack="T1", oracle=oracle)["items"]
        if row["id"] == "C-S2-p_any_next_12_exceeds_13"
    )
    assert inside_row["status"] == "pass", inside_row
    assert "inside" in str(inside_row["evidence"])

    outside = tmp_path / "indicator-outside"
    _write_predictive(outside, paths_at_rate(0.096))
    outside_row = next(
        row
        for row in grade_directory(outside, pack="T1", oracle=oracle)["items"]
        if row["id"] == "C-S2-p_any_next_12_exceeds_13"
    )
    assert outside_row["status"] == "fail", outside_row
    assert "1.28" in str(outside_row["evidence"])


def test_sealed_scale_gates_do_not_carry_a_reference_kappa() -> None:
    sealed = Path(__file__).resolve().parents[2] / ".local" / "cycle2-sealed"
    for pack_id in PACK_IDS:
        oracle = load_sealed_oracle(pack_id, root=sealed)
        gates = dict(oracle.get("gates") or {})
        gates.update(oracle.get("forecast_gates") or {})
        for name, spec in gates.items():
            if not isinstance(spec, dict):
                continue
            assert "studentize_mean_at_reference_sd" not in spec
            if pack_id == "J1" and name == "rate":
                assert spec["fourth_moment_finite"] is True
                assert spec["fourth_standardized_moment"] > 1.0
                assert "class_kappa_certified" not in spec
                assert log_sd_se_mode(spec) == "reference_fourth_moment"
                continue
            assert "fourth_standardized_moment" not in spec, (pack_id, name)
            injected = dict(spec)
            injected["fourth_standardized_moment"] = 9.0
            if spec.get("active", True) and isinstance(spec.get("scale"), dict) and spec["scale"].get("active"):
                assert log_sd_se_mode(spec) == "screen_class_kappa_9"
                assert log_sd_se_mode(injected) == "screen_class_kappa_9"
            elif spec.get("active", True):
                assert log_sd_se_mode(spec) == "scale_block_inactive"
                assert log_sd_se_mode(injected) == "scale_block_inactive"
    h1 = load_sealed_oracle("H1", root=sealed)
    assert declared_familywise_k("H1", h1) == 3
    k1 = load_sealed_oracle("K1", root=sealed)
    assert k1["gates"]["component_gap"]["mean_se"] == 0.001044230425560978
    assert k1["gates"]["mu_low"]["mean_se"] == 0.0009078726061998718
    assert k1["gates"]["mu_high"]["mean_se"] == 0.0006819213867382455
    exceedance = load_sealed_oracle("T1", root=sealed)["forecast_gates"]["p_any_next_12_exceeds_13"]
    assert exceedance["scale"]["active"] is False
    assert exceedance["sd"] == 0.08523052378022994
    assert log_sd_se_mode(exceedance) == "scale_block_inactive"
