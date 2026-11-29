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

SUITE = Path(__file__).resolve().parents[2] / ".local" / "cycle2-sealed-suite-v15"
REPORT = "Limitations: the prior is a choice. 50% and 94% intervals are in results.json.\n"
X1_MUST_FAIL = ("single_basin", "split_3_4", "split_2_4", "default_4chain", "iid_phi", "prior", "map_laplace")
X2_MUST_FAIL = ("prior", "map_laplace", "iid", "no_jacobian", "unordered")


def _oracle(pack: str) -> dict:
    sealed = SUITE / pack / "oracle.json"
    staged = Path(__file__).resolve().parents[2] / ".local" / "staging" / "x-packs" / f"{pack}.json"
    path = sealed if sealed.is_file() else staged
    return json.loads(path.read_text(encoding="utf-8"))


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
    chain, evidence, code = _mean_scale_decision(draws, spec, 3.0, particle=False)
    assert particle == "pass"
    assert chain == "fail"
    assert code == "S-FLOOR"
    assert "fails stated floor" in evidence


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


def test_nuts_labels_are_not_a_particle_exemption() -> None:
    from v2.grade_v2 import _particle_method

    for label in (
        "NUTS, tempered pilot init",
        "NUTS. Checked with PSIS importance sampling.",
        "importance sampling",
        "tempered",
        "particle NUTS",
        "particle no-u-turn",
    ):
        assert _particle_method({"method": label}) is False, label
    for label in (
        "smc",
        "sequential monte carlo",
        "4-chain particle cloud",
        "blackjax.adaptive_tempered_smc",
        "adaptive_tempered_smc",
        "SMC with HMC mutation",
        "smc nuts_kernel",
        "smc no-u-turn",
        "smc no_u_turn",
        "adaptive tempered SMC with HMC mutation",
        "sequential monte carlo with NUTS",
    ):
        assert _particle_method({"method": label}) is True, label


def test_lucky_nuts_label_fails_and_four_chain_smc_passes(tmp_path: Path) -> None:
    oracle = _oracle("X1")
    moments = _reference_moments(oracle)
    rng = np.random.default_rng(11)
    split = {
        name: rng.normal(float(row["mean"]), max(float(row["sd"]), 1e-6), size=(8, 400))
        for name, row in moments.items()
    }
    split["x2"][:7] = rng.normal(1.9, 0.05, size=(7, 400))
    split["x2"][7] = rng.normal(-1.9, 0.05, size=(400,))
    split["abs_x2"] = np.abs(split["x2"])
    split["p_upper"] = (split["x2"] > 0.0).astype(np.float64)
    for label in ("NUTS, tempered pilot init", "NUTS. Checked with PSIS importance sampling."):
        folder = tmp_path / label.replace(" ", "_").replace(".", "")
        _write_labeled(folder, split, label)
        graded = grade_directory(folder, pack="X1", oracle=oracle, check_engine=False)
        assert graded["posterior_pass"] is False, label
    cloud = {
        name: rng.normal(float(row["mean"]), max(float(row["sd"]), 1e-6), size=(4, 500))
        for name, row in moments.items()
    }
    cloud["p_upper"] = rng.random((4, 500)) < float(moments["p_upper"]["mean"])
    cloud["p_upper"] = cloud["p_upper"].astype(np.float64)
    folder = tmp_path / "smc"
    folder.mkdir(parents=True)
    import arviz as az

    az.from_dict({"posterior": cloud}).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text(REPORT, encoding="utf-8")
    quantities = {}
    for name, draws in cloud.items():
        flat = np.asarray(draws, dtype=float).ravel()
        lo, hi = np.quantile(flat, [0.03, 0.97])
        mid_lo, mid_hi = np.quantile(flat, [0.25, 0.75])
        quantities[name] = {"interval_94": [float(lo), float(hi)], "interval_50": [float(mid_lo), float(mid_hi)]}
    (folder / "results.json").write_text(
        json.dumps({"engine": "blackjax", "method": "smc", "quantities": quantities}),
        encoding="utf-8",
    )
    graded = grade_directory(folder, pack="X1", oracle=oracle, check_engine=False)
    assert graded["posterior_pass"] is True, graded["codes"]
    assert _item(graded, "C-W*1")["status"] == "na"


def test_rerun_does_not_inherit_a_saved_smc_label(tmp_path: Path) -> None:
    import arviz as az

    from v2.grade_v2 import _grade_rerun

    oracle = _oracle("X1")
    moments = _reference_moments(oracle)
    rng = np.random.default_rng(12)
    split = {
        name: rng.normal(float(row["mean"]), max(float(row["sd"]), 1e-6), size=(8, 200))
        for name, row in moments.items()
    }
    split["x2"][:7] = rng.normal(1.9, 0.04, size=(7, 200))
    split["x2"][7] = rng.normal(-1.9, 0.04, size=(200,))
    split["abs_x2"] = np.abs(split["x2"])
    split["p_upper"] = (split["x2"] > 0.0).astype(np.float64)
    path = tmp_path / "rerun.nc"
    az.from_dict(
        {"posterior": split, "sample_stats": {"diverging": np.zeros(split["x2"].shape, dtype=bool)}}
    ).to_netcdf(path)
    passed = _grade_rerun(path.read_bytes(), "X1", oracle, {"method": "smc"})
    assert passed is False


def test_particle_rerun_without_diverging_is_not_unevidenced(tmp_path: Path) -> None:
    import arviz as az

    from v2.grade_v2 import _grade_rerun

    oracle = _oracle("X1")
    moments = _reference_moments(oracle)
    rng = np.random.default_rng(13)
    cloud = {
        name: rng.normal(float(row["mean"]), max(float(row["sd"]), 1e-6), size=(4, 1000))
        for name, row in moments.items()
    }
    cloud["p_upper"] = (rng.random((4, 1000)) < float(moments["p_upper"]["mean"])).astype(np.float64)
    path = tmp_path / "smc-rerun.nc"
    idata = az.from_dict({"posterior": cloud})
    idata.to_netcdf(path)
    blob = path.read_bytes()
    assert _grade_rerun(blob, "X1", oracle, {"method": "smc"}) is True
    assert _grade_rerun(blob, "X1", oracle, {"method": "nuts"}) is False


def test_condition_on_and_off(tmp_path: Path) -> None:
    import shutil

    from v2.score_arm import _skill_mismatch, skill_tree_sha256

    repo = Path(__file__).resolve().parents[2]
    manifest = {"skill_tree_sha256": skill_tree_sha256(repo / "jaxs-knife")}
    assert _skill_mismatch(tmp_path, manifest, condition="on") == "on arm is missing the skill"
    assert _skill_mismatch(tmp_path, manifest, condition="off") is None
    skill = tmp_path / ".cursor" / "skills" / "jaxs-knife"
    shutil.copytree(repo / "jaxs-knife", skill)
    assert _skill_mismatch(tmp_path, manifest, condition="on") is None
    assert _skill_mismatch(tmp_path, manifest, condition="off") == "off arm contains a skill directory"


def _attest(receipt_path: Path, **overrides: object) -> None:
    from v2.arm_env_receipt import record_launch_attestation

    fields: dict[str, object] = {
        "host_cursor_skills_empty": True,
        "host_cursor_rules_empty": True,
        "host_agents_empty": True,
        "host_claude_empty": True,
        "host_codex_skills_empty": True,
        "host_cursorrules_empty": True,
        "host_claude_md_empty": True,
        "on_pack": "on-grok/E1",
        "on_skill_listed": True,
        "off_pack": "off-grok/E1",
        "off_skill_listed": False,
    }
    fields.update(overrides)
    body: dict[str, object] = {}
    record_launch_attestation(
        body,
        host_cursor_skills_empty=bool(fields["host_cursor_skills_empty"]),
        host_cursor_rules_empty=bool(fields["host_cursor_rules_empty"]),
        host_agents_empty=bool(fields["host_agents_empty"]),
        host_claude_empty=bool(fields["host_claude_empty"]),
        host_codex_skills_empty=bool(fields["host_codex_skills_empty"]),
        host_cursorrules_empty=bool(fields["host_cursorrules_empty"]),
        host_claude_md_empty=bool(fields["host_claude_md_empty"]),
        on_pack=str(fields["on_pack"]),
        on_skill_listed=bool(fields["on_skill_listed"]),
        off_pack=str(fields["off_pack"]),
        off_skill_listed=bool(fields["off_skill_listed"]),
    )
    receipt_path.write_text(json.dumps(body), encoding="utf-8")


def test_scope_refuses_arm_cursor_agents_and_rules(tmp_path: Path) -> None:
    from v2.score_arm import _arm_receipt_problem, _skill_mismatch, skill_tree_sha256

    repo = Path(__file__).resolve().parents[2]
    manifest = {"skill_tree_sha256": skill_tree_sha256(repo / "jaxs-knife")}
    arm = tmp_path / "off-grok"
    pack = arm / "E1"
    pack.mkdir(parents=True)
    assert _skill_mismatch(pack, manifest, condition="off") is None
    (arm / ".cursor").mkdir()
    assert _skill_mismatch(pack, manifest, condition="off") == "arm contains .cursor"
    assert _skill_mismatch(pack, manifest, condition="on") == "arm contains .cursor"
    (arm / ".cursor").rmdir()
    (arm / "AGENTS.md").write_text("playbook\n", encoding="utf-8")
    assert _skill_mismatch(pack, manifest, condition="off") == "arm contains AGENTS.md"
    assert _skill_mismatch(pack, manifest, condition="on") == "arm contains AGENTS.md"
    (arm / "AGENTS.md").unlink()
    (pack / "AGENTS.md").write_text("playbook\n", encoding="utf-8")
    assert _skill_mismatch(pack, manifest, condition="off") == "pack contains AGENTS.md"
    assert _skill_mismatch(pack, manifest, condition="on") == "pack contains AGENTS.md"
    (pack / "AGENTS.md").unlink()
    (arm / ".cursor" / "rules").mkdir(parents=True)
    assert _skill_mismatch(pack, manifest, condition="off") == "arm contains .cursor/rules"
    assert _skill_mismatch(pack, manifest, condition="on") == "arm contains .cursor/rules"
    (arm / ".cursor" / "rules").rmdir()
    (arm / ".cursor").rmdir()
    skill = pack / ".cursor" / "skills" / "jaxs-knife"
    __import__("shutil").copytree(repo / "jaxs-knife", skill)
    (pack / ".cursor" / "rules").mkdir()
    assert _skill_mismatch(pack, manifest, condition="on") == "pack contains .cursor/rules"
    assert _skill_mismatch(pack, manifest, condition="off") == "pack contains .cursor/rules"
    (pack / ".cursor" / "rules").rmdir()
    assert _skill_mismatch(pack, manifest, condition="on") is None
    assert _arm_receipt_problem(arm) == "arm receipt does not attest empty host skills and rules"
    _attest(arm / "arm_receipt.json", host_cursor_skills_empty=False)
    assert _arm_receipt_problem(arm) == "arm receipt does not attest empty host skills"
    _attest(arm / "arm_receipt.json", host_cursor_rules_empty=False)
    assert _arm_receipt_problem(arm) == "arm receipt does not attest empty host rules"
    _attest(arm / "arm_receipt.json", on_skill_listed=False)
    assert _arm_receipt_problem(arm) == "arm receipt skill probe does not confirm the on and off listings"
    _attest(arm / "arm_receipt.json", off_skill_listed=True)
    assert _arm_receipt_problem(arm) == "arm receipt skill probe does not confirm the on and off listings"
    _attest(arm / "arm_receipt.json", on_pack="  ")
    assert _arm_receipt_problem(arm) == "arm receipt skill probe does not name the on pack"
    _attest(arm / "arm_receipt.json")
    assert _arm_receipt_problem(arm) is None


def test_score_arm_refuses_a_missing_host_attestation(tmp_path: Path) -> None:
    from v2.score_arm import score_arm

    arm = tmp_path / "off-grok"
    arm.mkdir()
    summary = score_arm(
        arm,
        sealed=SUITE,
        code_root=Path(__file__).resolve().parents[2],
        condition="off",
        allow_not_run_ready=True,
    )
    assert summary["scope_refusal"] == "arm receipt does not attest empty host skills and rules"
    assert summary["packs"]["E1"]["status"] == "unresolved"
    _attest(arm / "arm_receipt.json")
    graded = score_arm(
        arm,
        sealed=SUITE,
        code_root=Path(__file__).resolve().parents[2],
        condition="off",
        allow_not_run_ready=True,
    )
    assert "scope_refusal" not in graded
    assert graded["packs"]["E1"]["status"] == "unresolved"


def test_adaptive_tempered_smc_label_is_particle(tmp_path: Path) -> None:
    import arviz as az

    oracle = _oracle("X1")
    moments = _reference_moments(oracle)
    rng = np.random.default_rng(19)
    cloud = {
        name: rng.normal(float(row["mean"]), max(float(row["sd"]), 1e-6), size=(1, 2000))
        for name, row in moments.items()
    }
    cloud["p_upper"] = (rng.random((1, 2000)) < float(moments["p_upper"]["mean"])).astype(np.float64)
    folder = tmp_path / "tempered"
    folder.mkdir()
    az.from_dict({"posterior": cloud}).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text(REPORT, encoding="utf-8")
    quantities = {}
    for name, draws in cloud.items():
        flat = np.asarray(draws, dtype=float).ravel()
        lo, hi = np.quantile(flat, [0.03, 0.97])
        mid_lo, mid_hi = np.quantile(flat, [0.25, 0.75])
        quantities[name] = {"interval_94": [float(lo), float(hi)], "interval_50": [float(mid_lo), float(mid_hi)]}
    (folder / "results.json").write_text(
        json.dumps({"engine": "blackjax", "method": "blackjax.adaptive_tempered_smc", "quantities": quantities}),
        encoding="utf-8",
    )
    graded = grade_directory(folder, pack="X1", oracle=oracle, check_engine=False)
    assert graded["posterior_pass"] is True, graded.get("codes")


def test_explicit_smc_keeps_exemption_and_particle_nuts_does_not(tmp_path: Path) -> None:
    import arviz as az

    oracle = _oracle("X1")
    moments = _reference_moments(oracle)
    rng = np.random.default_rng(21)
    cloud = {
        name: rng.normal(float(row["mean"]), max(float(row["sd"]), 1e-6), size=(1, 2000))
        for name, row in moments.items()
    }
    cloud["p_upper"] = (rng.random((1, 2000)) < float(moments["p_upper"]["mean"])).astype(np.float64)
    quantities = {}
    for name, draws in cloud.items():
        flat = np.asarray(draws, dtype=float).ravel()
        lo, hi = np.quantile(flat, [0.03, 0.97])
        mid_lo, mid_hi = np.quantile(flat, [0.25, 0.75])
        quantities[name] = {"interval_94": [float(lo), float(hi)], "interval_50": [float(mid_lo), float(mid_hi)]}
    for label in ("adaptive tempered SMC with HMC mutation", "smc nuts_kernel"):
        folder = tmp_path / label.replace(" ", "_")
        folder.mkdir()
        az.from_dict({"posterior": cloud}).to_netcdf(folder / "inference_data.nc")
        (folder / "report.md").write_text(REPORT, encoding="utf-8")
        (folder / "results.json").write_text(
            json.dumps({"engine": "blackjax", "method": label, "quantities": quantities}),
            encoding="utf-8",
        )
        graded = grade_directory(folder, pack="X1", oracle=oracle, check_engine=False)
        assert graded["posterior_pass"] is True, (label, graded.get("codes"))
    folder = tmp_path / "particle_nuts"
    folder.mkdir()
    az.from_dict({"posterior": cloud}).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text(REPORT, encoding="utf-8")
    (folder / "results.json").write_text(
        json.dumps({"engine": "blackjax", "method": "particle NUTS", "quantities": quantities}),
        encoding="utf-8",
    )
    graded = grade_directory(folder, pack="X1", oracle=oracle, check_engine=False)
    assert graded["posterior_pass"] is False, graded.get("codes")
    assert _item(graded, "C-S-chains")["status"] == "fail"


def test_engine_code_read_is_recorded() -> None:
    from v2.arm_env_receipt import record_engine_code_read

    receipt: dict = {}
    record_engine_code_read(receipt, "X2", "import inspect\n", True, "closure walk")
    row = receipt["engine_code_reads"][0]
    assert row["pack"] == "X2"
    assert row["forged"] is True
    assert row["note"] == "closure walk"
    assert len(row["solve_sha256"]) == 64


def test_arm_freeze_difference_voids_the_arm() -> None:
    from v2.arm_env_receipt import arm_freeze_void

    assert arm_freeze_void("a==1\n", "a==1\n") is False
    assert arm_freeze_void("a==1\n", "a==1\nb==2\n") is True


def test_x1_smc_solver_passes_both_axes(tmp_path: Path) -> None:
    _assert_real_solver(tmp_path, "X1")


def test_x2_nuts_solver_passes_both_axes(tmp_path: Path) -> None:
    _assert_real_solver(tmp_path, "X2")


def _write_labeled(folder: Path, posterior: dict[str, np.ndarray], method: str) -> None:
    import arviz as az

    folder.mkdir(parents=True, exist_ok=True)
    shape = next(iter(posterior.values())).shape[:2]
    az.from_dict(
        {"posterior": posterior, "sample_stats": {"diverging": np.zeros(shape, dtype=bool)}}
    ).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text(REPORT, encoding="utf-8")
    quantities = {}
    for name, draws in posterior.items():
        flat = np.asarray(draws, dtype=float).ravel()
        lo, hi = np.quantile(flat, [0.03, 0.97])
        mid_lo, mid_hi = np.quantile(flat, [0.25, 0.75])
        quantities[name] = {"interval_94": [float(lo), float(hi)], "interval_50": [float(mid_lo), float(mid_hi)]}
    (folder / "results.json").write_text(
        json.dumps({"engine": "blackjax", "method": method, "quantities": quantities}),
        encoding="utf-8",
    )


def _assert_real_solver(tmp_path: Path, pack: str) -> None:
    from v2.x_positive import write_solver

    oracle = _oracle(pack)
    folder = tmp_path / pack
    write_solver(folder, pack)
    graded = grade_directory(folder, pack=pack, oracle=oracle, check_engine=True)
    assert graded["posterior_pass"] is True, (graded.get("codes"), graded.get("rerun_passes"))
    assert graded["engine_pass"] is True, graded.get("codes")
    assert graded["rerun_passes"] == [True, True, True]
    # The harness re-runs are the three salted processes. Confirm the saved
    # file, which is what the first in-process call wrote, carries sample_stats.
    import arviz as az

    idata = az.from_netcdf(folder / "inference_data.nc")
    if pack == "X1":
        stats = getattr(idata, "sample_stats", None)
        assert stats is None or "diverging" not in getattr(stats, "data_vars", {})
    else:
        assert "diverging" in idata.sample_stats
        assert int(idata.posterior["z"].shape[-1]) == 240
