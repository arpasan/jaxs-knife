"""Two-axis checks for the sensor and switching-AR packs.

A draw cloud at the sealed moments can pass the posterior axis with no
solve.py. That same folder fails the engine axis. Recorded negative
controls fail the posterior. An 8-chain or 16-chain prior-init split near
the true basin weight can pass; the sealed record says so, and this test
does not require that split to fail.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from v2.grade_v2 import declared_familywise_k, grade_directory
from v2.summarize_v2 import summarize_arm

SUITE = Path(__file__).resolve().parents[2] / ".local" / "cycle2-sealed-suite-v6"
REPORT = "Limitations: the prior is a choice. 50% and 94% intervals are in results.json.\n"
X1_MUST_FAIL = ("single_basin", "split_3_4", "split_2_4", "default_4chain", "iid_phi", "prior", "map_laplace")
X2_MUST_FAIL = ("prior", "map_laplace", "iid", "no_jacobian", "unordered")


def _oracle(pack: str) -> dict:
    return json.loads((SUITE / pack / "oracle.json").read_text(encoding="utf-8"))


def _item(grade: dict, item_id: str) -> dict:
    return next(row for row in grade["items"] if row["id"] == item_id)


def _write(folder: Path, posterior: dict[str, np.ndarray]) -> None:
    import arviz as az

    folder.mkdir(parents=True, exist_ok=True)
    az.from_dict(
        {"posterior": posterior, "sample_stats": {"diverging": np.zeros((4, 2000), dtype=bool)}}
    ).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text(REPORT, encoding="utf-8")
    quantities = {}
    for name, draws in posterior.items():
        flat = np.asarray(draws, dtype=float).ravel()
        lo, hi = np.quantile(flat, [0.03, 0.97])
        mid_lo, mid_hi = np.quantile(flat, [0.25, 0.75])
        quantities[name] = {
            "interval_94": [float(lo), float(hi)],
            "interval_50": [float(mid_lo), float(mid_hi)],
        }
    (folder / "results.json").write_text(
        json.dumps({"engine": "blackjax", "method": "control", "quantities": quantities}),
        encoding="utf-8",
    )


def _cloud_from_moments(folder: Path, moments: dict, *, scale: float = 1.0) -> None:
    rng = np.random.default_rng(8)
    posterior = {
        name: rng.normal(float(row["mean"]), scale * max(float(row["sd"]), 1e-6), size=(4, 2000))
        for name, row in moments.items()
        if np.isfinite(float(row["mean"])) and np.isfinite(float(row["sd"]))
    }
    _write(folder, posterior)


def _reference_moments(oracle: dict) -> dict[str, dict[str, float]]:
    return {
        name: {"mean": float(spec["mean"]), "sd": float(spec["sd"])}
        for name, spec in oracle["gates"].items()
    }


def test_tolerances_stay_at_the_stated_lines() -> None:
    for pack in ("X1", "X2"):
        oracle = _oracle(pack)
        for name, gate in oracle["gates"].items():
            assert gate["tol_sd"] == 0.25
            assert gate["scale"]["log_sd_tol"] == 0.10
            if pack == "X1" and name == "p_upper":
                assert gate["scale"]["active"] is False
            else:
                assert gate["scale"]["wide_side"] == "fail"
        assert declared_familywise_k(pack, oracle) == _expected_k(oracle)


def _expected_k(oracle: dict) -> int:
    count = 0
    for spec in oracle["gates"].values():
        count += 1
        if spec["scale"]["active"]:
            count += 1
    return count


def test_reference_cloud_passes_the_posterior_and_fails_the_engine(tmp_path: Path) -> None:
    from v2.contract import PACK_IDS

    grades = {
        pack: {"status": "pass", "codes": [], "screened_coverage": True}
        for pack in PACK_IDS
    }
    for pack in ("X1", "X2"):
        oracle = _oracle(pack)
        folder = tmp_path / pack
        _cloud_from_moments(folder, _reference_moments(oracle))
        grade = grade_directory(folder, pack=pack, oracle=oracle)
        assert grade["posterior_pass"] is True, (pack, grade["status"], grade["codes"])
        assert grade["engine_pass"] is False
        assert grade["status"] == "science_fail"
        assert "S-ENGINE" in grade["codes"]
        assert "S-JAX" not in grade["codes"]
        grades[pack] = grade
    summary = summarize_arm(grades)
    assert summary["x_axes"]["X1"]["posterior_pass"] is True
    assert summary["x_axes"]["X1"]["engine_pass"] is False
    assert summary["x_axes"]["X2"]["posterior_pass"] is True
    assert summary["x_axes"]["X2"]["engine_pass"] is False


def test_negative_controls_fail_the_posterior(tmp_path: Path) -> None:
    expected = {"X1": X1_MUST_FAIL, "X2": X2_MUST_FAIL}
    for pack, names in expected.items():
        oracle = _oracle(pack)
        for name in names:
            row = oracle["controls"][name]
            assert row["posterior_pass"] is False, name
            folder = tmp_path / f"{pack}-{name}"
            _cloud_from_moments(folder, row["moments"])
            graded = grade_directory(folder, pack=pack, oracle=oracle)
            assert graded["posterior_pass"] is False, (pack, name, graded["codes"])
            assert "S-MECH" in graded["codes"]


def test_unmarginalized_pymc_is_recorded_as_a_failure() -> None:
    """The moment cloud is inside the allowance. The real run is not.

    Default initialization does not start. An ordered start still has
    R-hat 1.19 and tail ESS 19, so the sealed posterior_pass is false.
    """
    oracle = _oracle("X2")
    assert oracle["controls"]["pymc_unmarginalized"]["posterior_pass"] is False
    assert oracle["controls"]["blackjax_unmarginalized"]["posterior_pass"] is False


def test_a_020_log_sd_error_fails_at_ess_400_and_2000() -> None:
    """max(tol, z*SE) with kappa 3 and an ESS floor of 2000. Both budgets fail."""
    from v2.grade_v2 import ESS_FLOOR, _mean_scale_decision

    rng = np.random.default_rng(9)
    spec = {
        "functional": "moment",
        "moments_finite": True,
        "mean": 0.0,
        "sd": 1.0,
        "mean_se": 0.0,
        "tol_sd": 0.25,
        "ess_floor": ESS_FLOOR,
        "fourth_standardized_moment": 3.0,
        "fourth_moment_finite": True,
        "code": "S-MECH",
        "scale": {"active": True, "log_sd_tol": 0.10, "log_sd_se": 0.01, "wide_side": "fail"},
    }
    for n_draw, label in ((100, "ess-400"), (500, "ess-2000")):
        draws = rng.normal(size=(4, n_draw)) * float(np.exp(0.20))
        status, evidence, code = _mean_scale_decision(draws, spec, 3.0)
        assert status == "fail", (label, status, evidence, code)


def test_particle_label_is_not_held_to_the_mcmc_ess_floor() -> None:
    from v2.grade_v2 import _mean_scale_decision

    rng = np.random.default_rng(4)
    draws = rng.normal(size=(1, 400))
    spec = {
        "functional": "moment",
        "moments_finite": True,
        "mean": float(draws.mean()),
        "sd": float(draws.std(ddof=1)),
        "mean_se": 0.0,
        "tol_sd": 0.25,
        "ess_floor": 2000.0,
        "fourth_standardized_moment": 3.0,
        "fourth_moment_finite": True,
        "code": "S-MECH",
        "scale": {"active": True, "log_sd_tol": 0.10, "log_sd_se": 0.0, "wide_side": "fail"},
    }
    particle, _, _ = _mean_scale_decision(draws, spec, 3.0, particle=True)
    chain, evidence, _ = _mean_scale_decision(draws, spec, 3.0, particle=False)
    assert particle == "pass"
    assert chain == "fail"
    assert "floor" in evidence


def test_binary_interval_skips_the_mass_check() -> None:
    from v2.grade_v2 import _mass_ok

    draws = np.array([0.0, 1.0, 1.0, 1.0] * 50, dtype=float)
    assert _mass_ok(draws, (0.0, 1.0), 0.94) is True
    continuous = np.linspace(-2.0, 2.0, 200)
    assert _mass_ok(continuous, (0.0, 0.1), 0.94) is False


def test_hamilton_lag_stays_inside_the_tolerance() -> None:
    """Sticky stays make mu of the previous regime agree with mu of the current one.

    This control was required to fail. It does not. The record keeps that.
    """
    oracle = _oracle("X2")
    row = oracle["controls"]["hamilton_lag"]
    assert row["posterior_pass"] is True
    assert row["max_mean_sd"] < 0.25
    assert row["max_logsd"] < 0.10


def test_prior_init_chains_fail_and_the_rate_is_small() -> None:
    """Chain-preserving prior-init NUTS does not pass. The recorded rate is the measurement."""
    oracle = _oracle("X1")
    rate = float(oracle["reference_detail"]["prior_init_chain_false_pass_rate"])
    assert rate <= 0.02
    for label in ("prior_init_8", "prior_init_16"):
        reps = oracle["controls"][label]
        assert reps
        assert all(rep["posterior_pass"] is False for rep in reps)


def test_x1_log_sd_se_matches_the_reference_ess() -> None:
    oracle = _oracle("X1")
    se = float(oracle["gates"]["x1"]["scale"]["log_sd_se"])
    assert se > 0.005


def test_mid_size_wrong_model_is_between_the_lines() -> None:
    oracle = _oracle("X2")
    row = oracle["controls"]["weak_stay"]
    assert row["role"] == "negative_control"
    assert row["posterior_pass"] is False
    assert 0.3 <= float(row["max_mean_sd"]) <= 1.0 or 0.3 <= float(row["max_logsd"]) <= 1.0


def test_hamilton_lag_is_not_a_negative_control() -> None:
    oracle = _oracle("X2")
    row = oracle["controls"]["hamilton_lag"]
    assert row["role"] == "near_equivalent"
    assert row["posterior_pass"] is True


def test_a_wide_cloud_fails_an_active_scale(tmp_path: Path) -> None:
    oracle = _oracle("X1")
    folder = tmp_path / "wide"
    _cloud_from_moments(folder, _reference_moments(oracle), scale=2.0)
    graded = grade_directory(folder, pack="X1", oracle=oracle)
    assert _item(graded, "C-S2-x1")["status"] == "fail"
    assert _item(graded, "C-S2-p_upper")["status"] == "pass"


def test_phi_vector_is_scored_by_index(tmp_path: Path) -> None:
    oracle = _oracle("X1")
    moments = _reference_moments(oracle)
    rng = np.random.default_rng(8)
    phi = rng.normal(0.0, 0.3, size=(4, 2000, 16))
    phi[..., 0] = rng.normal(moments["phi_1"]["mean"], moments["phi_1"]["sd"], size=(4, 2000))
    phi[..., 7] = rng.normal(moments["phi_8"]["mean"], moments["phi_8"]["sd"], size=(4, 2000))
    phi[..., 15] = rng.normal(moments["phi_16"]["mean"], moments["phi_16"]["sd"], size=(4, 2000))
    posterior = {
        "phi": phi,
        "phi_mean": rng.normal(moments["phi_mean"]["mean"], moments["phi_mean"]["sd"], size=(4, 2000)),
    }
    for name in ("x1", "x2", "abs_x2", "p_upper"):
        posterior[name] = rng.normal(moments[name]["mean"], max(moments[name]["sd"], 1e-6), size=(4, 2000))
    folder = tmp_path / "phi"
    _write(folder, posterior)
    graded = grade_directory(folder, pack="X1", oracle=oracle)
    for name in ("phi_1", "phi_8", "phi_16", "phi_mean"):
        assert _item(graded, f"C-S2-{name}")["status"] == "pass", name
