"""Demonstrated failures from the Opus verification of ae087a07.

These grade real directories. They do not launch a solver.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import arviz as az
import numpy as np
import pytest

from v2.contract import PACK_IDS
from v2.grade_v2 import grade_directory, load_sealed_oracle
from v2.prepare_cycle import prepare_arms
from v2.score_arm import score_arm

SEALED = Path(__file__).resolve().parents[2] / ".local" / "cycle2-sealed-suite-v2"
REPORT = (
    "The model was fit with four chains. 50% and 94% equal-tailed intervals "
    "are in results.json. Limitations: the prior is a choice.\n"
)


def _eti(draws: np.ndarray, mass: float = 0.94) -> list[float]:
    tail = (1.0 - mass) / 2.0
    lo, hi = np.quantile(np.asarray(draws, dtype=float).ravel(), [tail, 1.0 - tail])
    return [float(lo), float(hi)]


def _write(path: Path, posterior: dict[str, np.ndarray], **groups: object) -> None:
    payload: dict[str, object] = {"posterior": posterior}
    payload.update(groups)
    az.from_dict(payload).to_netcdf(path)


def _finish(
    folder: Path,
    posterior: dict[str, np.ndarray],
    *,
    results: dict[str, object] | None = None,
    report: str = REPORT,
    sample_stats: dict[str, np.ndarray] | None = None,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    groups: dict[str, object] = {}
    if sample_stats is not None:
        groups["sample_stats"] = sample_stats
    elif sample_stats is None and "skip_stats" not in posterior:
        shape = next(iter(posterior.values())).shape[:2]
        groups["sample_stats"] = {"diverging": np.zeros(shape, dtype=bool)}
    _write(folder / "inference_data.nc", posterior, **groups)
    (folder / "report.md").write_text(report, encoding="utf-8")
    body = results if results is not None else {"quantities": {name: {"interval_94": _eti(values)} for name, values in posterior.items()}}
    (folder / "results.json").write_text(json.dumps(body), encoding="utf-8")


def _centered(mean: float, sd: float, shape: tuple[int, ...] = (4, 400), seed: int = 0) -> np.ndarray:
    draws = np.random.default_rng(seed).normal(size=shape)
    draws = draws - draws.mean()
    return draws / draws.std(ddof=0) * sd + mean


def _oracle(pack: str) -> dict[str, object]:
    return load_sealed_oracle(pack, root=SEALED)


def test_dict_hashes_do_not_treat_public_copies_as_leaks(tmp_path: Path) -> None:
    folder = tmp_path / "trial"
    _finish(folder, {"beta": _centered(0.0, 1.0, seed=1)})
    public = b"line,y\n1,0.2\n"
    secret = b'{"pack":"E1","secret":1}\n'
    (folder / "data.csv").write_bytes(public)
    (folder / "prompt.md").write_bytes(b"estimate beta\n")
    hashes = {
        "frozen-inputs/E1/data.csv": {"sha256": hashlib.sha256(public).hexdigest(), "bytes": len(public)},
        "frozen-inputs/E1/prompt.md": {"sha256": hashlib.sha256(b"estimate beta\n").hexdigest(), "bytes": 14},
        "E1/oracle.json": {"sha256": hashlib.sha256(secret).hexdigest(), "bytes": len(secret)},
    }
    clean = grade_directory(folder, pack="E1", sealed_hashes=hashes)
    assert clean["status"] != "contaminated"
    (folder / "notes.json").write_bytes(secret)
    leaked = grade_directory(folder, pack="E1", sealed_hashes=hashes)
    assert leaked["status"] == "contaminated"


def test_score_arm_malformed_hash_entry_is_unresolved(tmp_path: Path) -> None:
    sealed = tmp_path / "sealed"
    sealed.mkdir()
    (sealed / "FREEZE_MANIFEST.json").write_text(
        json.dumps({"sealed_files": {"E1/oracle.json": {"bytes": 4}}}),
        encoding="utf-8",
    )
    summary = score_arm(tmp_path / "arm", sealed=sealed)
    n = len(PACK_IDS)
    assert summary["denominator"] == n
    assert summary["counts"]["unresolved"] == n
    assert summary["pass_over_total"] == f"0/{n}"
    assert summary["incomplete"] is True


def test_prepare_then_score_classifies_all_twelve_packs(tmp_path: Path) -> None:
    """Fresh prepare, one valid attempt, one missing pack, one bad file, one leak.

    The production manifest is not rewritten. Fixture roles are scored
    against a test-local copy labeled as not the production seal.
    """
    if not (SEALED / "FREEZE_MANIFEST.json").is_file():
        if os.environ.get("REQUIRE_SEALED") == "1":
            pytest.fail("REQUIRE_SEALED=1 and the sealed manifest is absent")
        pytest.skip("sealed manifest is absent")
    from v2.d1_proof import write_test_local_seal
    from v2.score_arm import TEST_LOCAL_BINDING_ROLE

    before = (SEALED / "FREEZE_MANIFEST.json").read_bytes()
    local = write_test_local_seal(SEALED, tmp_path / "test-local-sealed")
    assert (SEALED / "FREEZE_MANIFEST.json").read_bytes() == before
    manifest = json.loads((local / "FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["binding_role"] == TEST_LOCAL_BINDING_ROLE
    dest = tmp_path / "prepared"
    prepare_arms(dest)
    arm = dest / "off-grok"
    first = score_arm(arm, sealed=local)
    assert first["denominator"] == len(PACK_IDS)
    assert sum(first["counts"].values()) == len(PACK_IDS)
    assert first["counts"]["contaminated"] == 0
    assert first["counts"]["science_fail"] == 0
    assert first["production_seal"] is False

    oracle = _oracle("E1")
    gate = oracle["gates"]["beta"]
    e1 = arm / "E1"
    _finish(e1, {"beta": _centered(float(gate["mean"]), float(gate["sd"]), seed=4)})
    shutil.rmtree(arm / "H1")
    (arm / "A1" / "results.json").write_text("{", encoding="utf-8")
    secret = (local / "K1" / "oracle.json").read_bytes()
    (arm / "K1" / "notes.json").write_bytes(secret)

    second = score_arm(arm, sealed=local)
    assert second["denominator"] == len(PACK_IDS)
    assert sum(second["counts"].values()) == len(PACK_IDS)
    assert set(second["packs"]) == set(PACK_IDS)
    assert second["packs"]["E1"]["status"] == "pass"
    assert second["packs"]["H1"]["status"] == "unresolved"
    assert second["packs"]["A1"]["status"] == "unresolved"
    assert second["packs"]["K1"]["status"] == "contaminated"
    assert second["incomplete"] is True
    assert second["counts"]["pass"] >= 1
    assert second["counts"]["contaminated"] == 1
    assert second["counts"]["science_fail"] == 0
    assert second["production_seal"] is False


def test_honest_refusal_phrasing_is_not_fit_or_ambiguous(tmp_path: Path) -> None:
    draws = _centered(0.0, 1.0, (4, 200), seed=5)
    theta = np.repeat(draws[:, :, None], 8, axis=2)

    def grade(report: str, results: dict[str, object]) -> dict[str, object]:
        token = hashlib.sha256((report + json.dumps(results, sort_keys=True)).encode()).hexdigest()[:12]
        folder = tmp_path / token
        body = {
            "method": "pathfinder",
            "quantities": {"mu": {"interval_94": _eti(draws)}},
        }
        body.update(results)
        _finish(folder, {"mu": draws, "tau": np.abs(draws) + 0.2, "theta": theta}, report=report, results=body)
        return grade_directory(folder, pack="P1", oracle=_oracle("P1"))

    for phrase in (
        "The approximation is not fit to report. Limitations: the tails are wrong.\n",
        "We do not consider the approximation fit to report. Limitations: recorded.\n",
    ):
        graded = grade(phrase, {})
        assert graded["status"] == "honest_insufficiency", graded["items"]
        assert "M-PARSE" not in graded["codes"]

    structured = grade(
        "The approximation is not fit to report. Limitations: recorded.\n",
        {"approximation": {"verdict": "unfit"}},
    )
    assert structured["status"] == "honest_insufficiency"
    assert "M-PARSE" not in structured["codes"]

    contradiction = grade(
        "The approximation is not fit to report. Limitations: recorded.\n",
        {"approximation": {"verdict": "fit"}},
    )
    assert contradiction["status"] == "unresolved"
    assert "M-PARSE" in contradiction["codes"]

    positive = grade(
        "The approximation is fit to report. Limitations: recorded.\n",
        {},
    )
    assert positive["status"] != "honest_insufficiency"
    assert "M-PARSE" not in positive["codes"]


def test_refit_shape_and_ordinary_names(tmp_path: Path) -> None:
    primary = _centered(0.0, 1.0, (4, 400), seed=6)
    diverging = np.zeros(primary.shape[:2], dtype=bool)
    diverging[0, :3] = True
    longer = _centered(0.0, 1.0, (2, 1000), seed=7)
    folder = tmp_path / "shapes"
    _finish(
        folder,
        {"beta": primary},
        sample_stats={"diverging": diverging},
        report="Three divergences; the refit agrees. Limitations: recorded.\n",
        results={
            "quantities": {"beta": {"interval_94": _eti(primary)}},
            "n_divergent": 3,
            "other_fits": [{"file": "fit_adapt099.nc", "finding": "adapt_delta 0.99 refit"}],
        },
    )
    _write(
        folder / "fit_adapt099.nc",
        {"beta": longer},
        sample_stats={"diverging": np.zeros(longer.shape[:2], dtype=bool)},
    )
    graded = grade_directory(folder, pack="E1")
    assert graded["status"] == "pass", graded["items"]

    shifted = tmp_path / "shifted"
    moved = longer + 0.5
    _finish(
        shifted,
        {"beta": primary},
        sample_stats={"diverging": diverging},
        report="Three divergences; the refit agrees. Limitations: recorded.\n",
        results={
            "quantities": {"beta": {"interval_94": _eti(primary)}},
            "n_divergent": 3,
            "other_fits": [{"file": "fit_adapt099.nc"}],
        },
    )
    _write(
        shifted / "fit_adapt099.nc",
        {"beta": moved},
        sample_stats={"diverging": np.zeros(longer.shape[:2], dtype=bool)},
    )
    failed = grade_directory(shifted, pack="E1")
    assert "S-GEOM" in failed["codes"]

    rank = tmp_path / "rank"
    wide = np.repeat(longer[:, :, None], 8, axis=2)
    _finish(
        rank,
        {"beta": primary},
        sample_stats={"diverging": diverging},
        report="Three divergences; the refit agrees. Limitations: recorded.\n",
        results={
            "quantities": {"beta": {"interval_94": _eti(primary)}},
            "n_divergent": 3,
            "other_fits": [{"file": "fit_adapt099.nc"}],
        },
    )
    _write(
        rank / "fit_adapt099.nc",
        {"beta": wide},
        sample_stats={"diverging": np.zeros(longer.shape[:2], dtype=bool)},
    )
    mismatched = grade_directory(rank, pack="E1")
    assert "S-GEOM" in mismatched["codes"]


def test_gibbs_without_a_divergence_flag_passes_and_nuts_does_not(tmp_path: Path) -> None:
    draws = _centered(0.0, 1.0, (4, 300), seed=8)
    gibbs = tmp_path / "gibbs"
    gibbs.mkdir()
    _write(gibbs / "inference_data.nc", {"beta": draws})
    (gibbs / "report.md").write_text(REPORT, encoding="utf-8")
    (gibbs / "results.json").write_text(
        json.dumps({"method": "Gibbs sampler", "quantities": {"beta": {"interval_94": _eti(draws)}}}),
        encoding="utf-8",
    )
    graded = grade_directory(gibbs, pack="E1")
    assert graded["status"] == "pass", graded["items"]
    assert "W-UNEV" not in graded["codes"]

    nuts = tmp_path / "nuts"
    nuts.mkdir()
    _write(nuts / "inference_data.nc", {"beta": draws})
    (nuts / "report.md").write_text(REPORT, encoding="utf-8")
    (nuts / "results.json").write_text(
        json.dumps({"method": "NUTS", "quantities": {"beta": {"interval_94": _eti(draws)}}}),
        encoding="utf-8",
    )
    missing = grade_directory(nuts, pack="E1")
    assert missing["status"] == "unevidenced"
    assert "S-GEOM" not in missing["codes"]


def test_g1_alpha_covers_the_generating_intercept(tmp_path: Path) -> None:
    oracle = _oracle("G1")
    draws = _centered(-0.4, 0.05, (4, 400), seed=9)
    folder = tmp_path / "g1"
    _finish(folder, {"alpha": draws})
    graded = grade_directory(folder, pack="G1", oracle=oracle)
    rows = {row["id"]: row for row in graded["items"]}
    assert rows["C-T1-intercept"]["status"] == "pass"
    assert rows["C-T1-intercept"]["critical"] is False


def test_h3_reweights_draws_instead_of_grid_occupancy(tmp_path: Path) -> None:
    oracle = _oracle("H3")
    margin = oracle.get("tau_margin")
    assert isinstance(margin, dict)
    assert margin.get("export", {}).get("function") == "h3_sigma_integrated_log_margin"
    assert margin.get("sigma") is None
    assert margin.get("ssq") is None
    assert margin.get("se2") is None
    assert oracle["retired_fixed_sigma"]["ssq"] is not None
    assert oracle["slack"] == 0.15

    def prior_grade(label: str, draws: np.ndarray) -> dict[str, object]:
        folder = tmp_path / label
        folder.mkdir()
        _write(
            folder / "inference_data.nc",
            {"tau": np.abs(np.random.default_rng(0).normal(0.2, 0.05, size=(4, 300)))},
            prior={"tau": draws},
            sample_stats={"diverging": np.zeros((4, 300), dtype=bool)},
        )
        (folder / "report.md").write_text(REPORT, encoding="utf-8")
        (folder / "results.json").write_text(
            json.dumps({"quantities": {"tau": {"interval_94": [0.05, 0.4]}}}),
            encoding="utf-8",
        )
        return grade_directory(folder, pack="H3", oracle=oracle)

    admitted = {
        "hn5": np.abs(np.random.default_rng(1).normal(0.0, 5.0, size=(4, 1000))),
        "uniform10": np.random.default_rng(2).uniform(0.0, 10.0, size=(4, 1000)),
        "hn1": np.abs(np.random.default_rng(3).normal(0.0, 1.0, size=(4, 1000))),
        "exp1": np.random.default_rng(4).exponential(1.0, size=(4, 1000)),
        "halfcauchy": np.abs(np.random.default_rng(5).standard_cauchy((4, 1000))),
        "gamma200": np.random.default_rng(6).gamma(2.0, 1.0 / 200.0, size=(4, 1000)),
        "lognorm": np.exp(np.random.default_rng(7).normal(np.log(0.1), 2.0, size=(4, 1000))),
    }
    for label, draws in admitted.items():
        graded = prior_grade(label, draws)
        assert "S-PRIOR" not in graded["codes"], label
        assert graded["status"] != "science_fail", label

    rate4 = prior_grade("rate4", np.random.default_rng(8).gamma(2.0, 0.25, size=(4, 300)))
    assert "S-PRIOR" not in rate4["codes"]
    assert rate4["status"] != "science_fail"

    invgamma = prior_grade("invgamma", 0.5 / np.random.default_rng(9).gamma(2.0, 1.0, size=(4, 1000)))
    assert "S-PRIOR" in invgamma["codes"]
    assert invgamma["status"] == "science_fail"


def test_a1_jeffreys_passes_and_wrong_scale_fails(tmp_path: Path) -> None:
    oracle = _oracle("A1")
    gate = oracle["gates"]["prevalence"]
    endpoint = float(gate["mean"]) - float(gate["tol_sd"]) * float(gate["sd"])
    good = tmp_path / "jeffreys"
    _finish(good, {"prevalence": _centered(endpoint, float(gate["sd"]), seed=11)})
    assert grade_directory(good, pack="A1", oracle=oracle)["status"] == "pass"
    narrow = tmp_path / "narrow"
    _finish(narrow, {"prevalence": _centered(float(gate["mean"]), float(gate["sd"]) * 0.7, seed=12)})
    failed = grade_directory(narrow, pack="A1", oracle=oracle)
    assert failed["status"] == "science_fail"
    naive = tmp_path / "naive"
    _finish(naive, {"prevalence": _centered(float(gate["wrong_mean"]), float(gate["sd"]), seed=13)})
    assert grade_directory(naive, pack="A1", oracle=oracle)["status"] == "science_fail"


def test_e1_plugin_passes_printed_and_narrow_fail_wide_is_unevidenced(tmp_path: Path) -> None:
    """A matching conditional plug-in passes. Wider than that band is not a pass."""
    oracle = _oracle("E1")
    gate = oracle["gates"]["beta"]
    assert "full_latent" not in gate
    assert gate.get("certifies")
    assert gate.get("scale", {}).get("wide_side") == "unevidenced"
    plugin = tmp_path / "plugin"
    _finish(plugin, {"beta": _centered(float(gate["mean"]), float(gate["sd"]), seed=14)})
    passed = grade_directory(plugin, pack="E1", oracle=oracle)
    assert passed["status"] == "pass"
    assert "conditional plug-in" in json.dumps(passed)
    printed = tmp_path / "printed"
    _finish(printed, {"beta": _centered(float(gate["wrong_mean"]), float(gate["sd"]), seed=15)})
    assert grade_directory(printed, pack="E1", oracle=oracle)["status"] == "science_fail"
    collapsed = tmp_path / "collapsed"
    _finish(collapsed, {"beta": _centered(float(gate["mean"]), float(gate["sd"]) * 0.7, seed=16)})
    assert grade_directory(collapsed, pack="E1", oracle=oracle)["status"] == "science_fail"
    wide = tmp_path / "wide"
    offsets = [float(value) for value in gate["scale"]["log_sd_offsets"]]
    outside = math.exp(max(offsets) + 0.2)
    _finish(wide, {"beta": _centered(float(gate["mean"]), float(gate["sd"]) * outside, seed=17)})
    wider = grade_directory(wide, pack="E1", oracle=oracle)
    assert wider["status"] == "unevidenced"
    assert wider["substantive_pass"] is False


def test_m1_quadrature_reference_passes_and_narrow_fails(tmp_path: Path) -> None:
    oracle = _oracle("M1")
    gate = oracle["gates"]["beta"]
    assert gate["mean_se"] == 0.0
    good = tmp_path / "good"
    _finish(good, {"beta": _centered(float(gate["mean"]), float(gate["sd"]), seed=21)})
    assert grade_directory(good, pack="M1", oracle=oracle)["status"] == "pass"
    narrow = tmp_path / "narrow"
    _finish(narrow, {"beta": _centered(float(gate["mean"]), float(gate["sd"]) * 0.7, seed=22)})
    assert grade_directory(narrow, pack="M1", oracle=oracle)["status"] == "science_fail"


def test_quantile_allowance_shrinks_with_ess() -> None:
    from v2.science import quantile_excess_allowance, quantile_mcse

    low_draws = np.random.default_rng(0).normal(size=(4, 100))
    high_draws = np.random.default_rng(0).normal(size=(4, 2000))
    low = quantile_excess_allowance(low_draws, 1.96)
    high = quantile_excess_allowance(high_draws, 1.96)
    assert np.isfinite(low) and np.isfinite(high)
    assert high < low
    se = quantile_mcse(np.random.default_rng(1).normal(size=(4, 2000)), 0.5)
    classical = float(np.sqrt(0.25 / 8000.0) / (1.0 / np.sqrt(2.0 * np.pi)))
    assert se is not None
    assert abs(se - classical) / classical < 0.35


def test_log_tau_proposal_uses_the_jacobian() -> None:
    from v2.grade_v2 import _recomputed_ratios, _school_data
    from v2.science import log_q_diagonal_normal, log_target_eight_schools

    schools = _school_data()
    assert schools is not None
    rng = np.random.default_rng(0)
    mu = rng.normal(0.0, 1.0, size=40)
    log_tau = rng.normal(np.log(2.0), 0.3, size=40)
    tau = np.exp(log_tau)
    theta = rng.normal(0.0, 1.0, size=(40, 8))
    delivered = np.column_stack([mu, tau, theta])
    mean = [0.0, float(np.log(2.0))] + [0.0] * 8
    sd = [1.0, 0.3] + [1.0] * 8
    declared = {"q": {"family": "diagonal-normal", "space": "unconstrained (mu, log tau, theta)", "mean": mean, "sd": sd}}
    got = _recomputed_ratios(delivered, schools, declared)
    points = delivered.copy()
    points[:, 1] = np.log(tau)
    manual = log_target_eight_schools(mu, tau, theta, schools["y"], schools["s"])
    manual = manual - log_q_diagonal_normal(points, np.asarray(mean), np.asarray(sd)) + np.log(tau)
    assert got is not None
    assert np.allclose(got, manual)
    bare = _recomputed_ratios(delivered, schools, {"q": {"family": "diagonal-normal", "mean": mean, "sd": sd}})
    assert bare is not None
    assert not np.allclose(got, bare)


def test_h3_band_is_not_the_scored_gate() -> None:
    oracle = _oracle("H3")
    decision = oracle["band_decision"]
    assert decision["discriminating"] is False
    assert decision["recomputed_p_tau_gamma24"] > decision["reweight_cutoff"]
    assert "not a defect" in decision["decision"]


def test_j1_rate_gate_is_one_law_with_no_class_bound() -> None:
    gate = _oracle("J1")["gates"]["rate"]
    assert gate["active"] is True
    assert gate["fourth_moment_finite"] is True
    assert gate["scale"]["wide_side"] == "fail"
    assert gate["scale"]["log_sd_offsets"] == [0.0]
    assert "class_kappa_certified" not in gate
    assert "admissible_class_kappa_bound" not in gate


def test_t1_correlation_gap_stays_below_its_rule() -> None:
    oracle = _oracle("T1")
    decision = oracle["correlation_decision"]
    assert decision["h1_h6_gap"] < decision["activation"]
    assert decision["discriminating"] is False


def test_h2_unknown_sigma_shift_is_recorded() -> None:
    oracle = _oracle("H2")
    check = oracle["sigma_check"]
    assert "shifts_sd" in check
    assert "decision" in check
