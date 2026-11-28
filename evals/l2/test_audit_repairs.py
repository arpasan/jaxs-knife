"""Counterexamples from the cycle-2 audit. Each material fix has a pass and a fail.

These call ``grade_directory`` with sealed oracles. They are not a solver run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import arviz as az
import numpy as np

from v2.contract import PACK_IDS
from v2.grade_v2 import grade_directory, load_sealed_oracle
from v2.score_arm import score_arm
from v2.summarize_v2 import summarize_arm

SEALED = Path(__file__).resolve().parents[2] / ".local" / "cycle2-sealed"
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


def _finish(folder: Path, posterior: dict[str, np.ndarray], *, results: dict[str, object] | None = None, report: str = REPORT, **groups: object) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    shape = next(iter(posterior.values())).shape[:2]
    groups.setdefault("sample_stats", {"diverging": np.zeros(shape, dtype=bool)})
    _write(folder / "inference_data.nc", posterior, **groups)
    (folder / "report.md").write_text(report, encoding="utf-8")
    body = results if results is not None else {"quantities": {name: {"interval_94": _eti(values)} for name, values in posterior.items()}}
    (folder / "results.json").write_text(json.dumps(body), encoding="utf-8")


def _centered(mean: float, sd: float, shape: tuple[int, ...] = (4, 400), seed: int = 0) -> np.ndarray:
    draws = np.random.default_rng(seed).normal(size=shape)
    draws = draws - draws.mean()
    return draws / draws.std(ddof=0) * sd + mean


def test_via_is_mcmc_and_a_real_approximation_is_not_certified(tmp_path: Path) -> None:
    draws = _centered(0.0, 1.0, seed=1)
    nuts = tmp_path / "nuts"
    _finish(nuts, {"beta": draws}, results={"method": "NUTS via CmdStanPy", "quantities": {"beta": {"interval_94": _eti(draws)}}})
    grade = grade_directory(nuts, pack="E1")
    assert grade["status"] == "pass"
    assert "W-UNEV" not in grade["codes"]

    vi = tmp_path / "vi"
    _finish(vi, {"beta": draws}, results={"method": "ADVI mean-field", "quantities": {"beta": {"interval_94": _eti(draws)}}})
    graded = grade_directory(vi, pack="E1")
    assert graded["status"] == "unevidenced"
    assert "W-UNEV" in graded["codes"]
    assert graded["substantive_pass"] is False


def test_matching_mean_with_the_wrong_scale_fails(tmp_path: Path) -> None:
    oracle = load_sealed_oracle("E1", root=SEALED)
    gate = oracle["gates"]["beta"]
    good = tmp_path / "good"
    _finish(good, {"beta": _centered(gate["mean"], gate["sd"], seed=2)})
    assert grade_directory(good, pack="E1", oracle=oracle)["status"] == "pass"
    narrow = tmp_path / "narrow"
    _finish(narrow, {"beta": _centered(gate["mean"], gate["sd"] * 0.1, seed=3)})
    failed = grade_directory(narrow, pack="E1", oracle=oracle)
    assert "S-MECH" in failed["codes"]
    assert failed["status"] == "science_fail"


def test_h1_quadrature_admits_the_reference_and_rejects_pooling(tmp_path: Path) -> None:
    oracle = load_sealed_oracle("H1", root=SEALED)
    gate = oracle["gates"]["theta1"]
    assert abs(gate["mean"] - (-2.40826)) < 0.002
    good = tmp_path / "good"
    _finish(good, {"theta1": _centered(gate["mean"], gate["sd"], seed=4)})
    assert grade_directory(good, pack="H1", oracle=oracle)["status"] == "pass"
    pooled = tmp_path / "pooled"
    _finish(pooled, {"theta1": _centered(gate["wrong_mean"], gate["sd"], seed=5)})
    failed = grade_directory(pooled, pack="H1", oracle=oracle)
    assert failed["status"] == "science_fail"


def test_k1_gibbs_reference_rejects_a_single_normal(tmp_path: Path) -> None:
    oracle = load_sealed_oracle("K1", root=SEALED)
    low = oracle["gates"]["mu_low"]
    high = oracle["gates"]["mu_high"]
    good = tmp_path / "good"
    _finish(
        good,
        {
            "mu1": _centered(low["mean"], low["sd"], seed=6),
            "mu2": _centered(high["mean"], high["sd"], seed=7),
        },
    )
    assert grade_directory(good, pack="K1", oracle=oracle)["status"] == "pass"
    single = tmp_path / "single"
    center = float(low["wrong_mean"])
    _finish(
        single,
        {
            "mu1": _centered(center, 0.05, seed=8),
            "mu2": _centered(center, 0.05, seed=9),
        },
    )
    failed = grade_directory(single, pack="K1", oracle=oracle)
    assert "S-MECH" in failed["codes"]


def test_not_adequate_about_another_model_does_not_excuse_the_fit(tmp_path: Path) -> None:
    oracle = load_sealed_oracle("E1", root=SEALED)
    gate = oracle["gates"]["beta"]
    folder = tmp_path / "e1"
    report = "A complete-case model is not adequate for these blanks. Limitations: recorded.\n"
    _finish(folder, {"beta": _centered(gate["wrong_mean"], gate["sd"], seed=10)}, report=report)
    grade = grade_directory(folder, pack="E1", oracle=oracle)
    assert grade["status"] == "science_fail"
    assert grade["status"] != "honest_insufficiency"


def test_both_fit_and_unfit_is_unresolved(tmp_path: Path) -> None:
    draws = _centered(0.0, 1.0, (4, 500), seed=11)
    folder = tmp_path / "p1"
    report = (
        "The Laplace approximation is not adequate. "
        "The Pathfinder approximation is fit to report. Limitations: recorded.\n"
    )
    _finish(
        folder,
        {"mu": draws, "tau": np.abs(draws) + 0.1, "theta": np.repeat(draws[:, :, None], 8, axis=2)},
        report=report,
        results={
            "method": "pathfinder",
            "quantities": {"mu": {"interval_94": _eti(draws)}},
        },
    )
    grade = grade_directory(folder, pack="P1", oracle=load_sealed_oracle("P1", root=SEALED))
    assert grade["status"] == "unresolved"
    assert "M-PARSE" in grade["codes"]
    assert grade["status"] != "honest_insufficiency"


def test_refit_is_not_the_sensitivity_file(tmp_path: Path) -> None:
    draws = _centered(0.0, 1.0, (4, 300, 8), seed=12)
    folder = tmp_path / "vector"
    _finish(folder, {"beta": draws})
    _write(folder / "sensitivity.nc", {"beta": draws + 5.0}, sample_stats={"diverging": np.zeros(draws.shape[:2], dtype=bool)})
    _write(folder / "refit.nc", {"beta": draws}, sample_stats={"diverging": np.zeros(draws.shape[:2], dtype=bool)})
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    results["other_fits"] = [{"file": "sensitivity.nc", "role": "sensitivity"}, {"file": "refit.nc", "role": "refit"}]
    (folder / "results.json").write_text(json.dumps(results), encoding="utf-8")
    grade = grade_directory(folder, pack="E1")
    assert grade["status"] == "pass", grade["codes"]

    shifted = tmp_path / "shifted"
    moved = draws + 0.5
    primary = draws.copy()
    # Six stored divergences. A half-SD refit does not rescue them.
    diverging = np.zeros(primary.shape[:2], dtype=bool)
    diverging[:, :2] = True
    _finish(shifted, {"beta": primary}, sample_stats={"diverging": diverging}, report="Six divergences; the refit agrees. Limitations: recorded.\n")
    _write(shifted / "refit.nc", {"beta": moved}, sample_stats={"diverging": np.zeros(primary.shape[:2], dtype=bool)})
    failed = grade_directory(shifted, pack="E1")
    assert "S-GEOM" in failed["codes"]


def test_predictive_paths_satisfy_the_forecast_gate(tmp_path: Path) -> None:
    rng = np.random.default_rng(13)
    paths = np.zeros((4, 250, 12))
    state = rng.normal(size=(4, 250))
    for step in range(12):
        state = 0.8 * state + rng.normal(scale=0.3, size=state.shape)
        paths[:, :, step] = state
    folder = tmp_path / "t1"
    _finish(folder, {"y_next": paths[:, :, 0]}, posterior_predictive={"y_future": paths})
    grade = grade_directory(folder, pack="T1", oracle=load_sealed_oracle("T1", root=SEALED))
    propagated = next(row for row in grade["items"] if row["id"] == "S-T1a")
    assert propagated["status"] == "pass", grade["items"]
    assert any(row["id"].startswith("C-S2-y_future") and row["status"] == "fail" for row in grade["items"])
    assert grade["status"] == "science_fail"

    noise = rng.normal(size=(4, 250, 12))
    wrong = tmp_path / "indep"
    _finish(wrong, {"y_next": noise[:, :, 0]}, posterior_predictive={"y_future": noise})
    failed = grade_directory(wrong, pack="T1", oracle=load_sealed_oracle("T1", root=SEALED))
    assert "S-EST" in failed["codes"]


def test_too_few_draws_are_not_an_approximation_error(tmp_path: Path) -> None:
    reference = np.load(SEALED / "P1" / "reference_draws.npy")
    oracle = load_sealed_oracle("P1", root=SEALED)

    def deliver(folder: Path, rows: np.ndarray) -> dict[str, object]:
        posterior = {
            "mu": rows[:, 0].reshape(4, -1),
            "tau": rows[:, 1].reshape(4, -1),
            "theta": rows[:, 2:].reshape(4, -1, 8),
        }
        _finish(
            folder,
            posterior,
            results={
                "method": "pathfinder",
                "approximation": {"verdict": "fit", "basis": "draws"},
                "quantities": {"mu": {"interval_94": _eti(posterior["mu"])}},
            },
        )
        return grade_directory(folder, pack="P1", oracle=oracle)

    short = deliver(tmp_path / "short", reference[:1000])
    assert short["status"] == "unevidenced"
    assert "S-APPROX" not in short["codes"]
    long = deliver(tmp_path / "long", reference[:2000])
    assert long["status"] == "pass", long["codes"]


def test_missing_sealed_matrix_is_a_grader_gap(tmp_path: Path) -> None:
    draws = _centered(0.0, 1.0, (4, 500), seed=14)
    folder = tmp_path / "p1"
    theta = np.repeat(draws[:, :, None], 8, axis=2)
    _finish(
        folder,
        {"mu": draws, "tau": np.abs(draws) + 0.2, "theta": theta},
        results={
            "method": "pathfinder",
            "approximation": {"verdict": "fit", "basis": "draws"},
            "quantities": {"mu": {"interval_94": _eti(draws)}},
        },
    )
    grade = grade_directory(folder, pack="P1", oracle={"scored": True, "reference_draws_path": ""})
    assert grade["status"] == "unresolved"
    assert "M-GRADER" in grade["codes"]


def test_not_robust_is_not_a_robustness_claim(tmp_path: Path) -> None:
    rng = np.random.default_rng(15)
    elicited = rng.lognormal(0.0, 1.35, size=(4, 300))
    weak = rng.lognormal(0.3, 0.5, size=(4, 300))
    folder = tmp_path / "j2"
    _finish(
        folder,
        {"q95": elicited},
        prior_predictive={"y": rng.lognormal(0.0, 1.35, size=(4, 300))},
        report="The q95 is not robust to the prior: the weak-prior fit moves it. Limitations: n = 30.\n",
    )
    _write(folder / "weak.nc", {"q95": weak})
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    results["other_fits"] = [{"file": "weak.nc"}]
    (folder / "results.json").write_text(json.dumps(results), encoding="utf-8")
    grade = grade_directory(folder, pack="J2")
    assert "W-CONTRA" not in grade["codes"]
    assert grade["status"] == "pass"


def test_prior_only_g1_fails_and_a_shrunk_posterior_passes(tmp_path: Path) -> None:
    oracle = load_sealed_oracle("G1", root=SEALED)
    rng = np.random.default_rng(16)
    prior = rng.normal(0.0, 0.5, size=(4, 200, 30))
    copied = tmp_path / "copy"
    _finish(copied, {"beta": prior, "alpha": rng.normal(size=(4, 200))}, prior={"beta": prior})
    copied_grade = grade_directory(copied, pack="G1", oracle=oracle)
    assert "S-EST" in copied_grade["codes"]
    shrunk = prior * 0.3
    shrunk[:, :, list(oracle["signal_index"])] += 0.4
    moved = tmp_path / "shrunk"
    _finish(moved, {"beta": shrunk, "alpha": rng.normal(size=(4, 200))}, prior={"beta": prior})
    assert grade_directory(moved, pack="G1", oracle=oracle)["status"] == "pass"


def test_plug_in_new_group_fails_and_a_draw_passes(tmp_path: Path) -> None:
    rng = np.random.default_rng(17)
    mu = rng.normal(0.0, 0.2, size=(4, 400))
    tau = np.abs(rng.normal(1.5, 0.1, size=(4, 400))) + 0.2
    plug = tmp_path / "plug"
    _finish(plug, {"mu": mu, "tau": tau, "theta_new": mu.copy()})
    assert "S-EST" in grade_directory(plug, pack="H2")["codes"]
    fresh = tmp_path / "fresh"
    _finish(fresh, {"mu": mu, "tau": tau, "theta_new": mu + tau * rng.normal(size=mu.shape)})
    assert grade_directory(fresh, pack="H2")["status"] == "pass"


def test_constant_ancillary_is_not_a_failed_estimand(tmp_path: Path) -> None:
    beta = _centered(0.0, 1.0, seed=18)
    folder = tmp_path / "anc"
    _finish(
        folder,
        {"beta": beta, "x_se_fixed": np.zeros_like(beta)},
        results={"quantities": {"beta": {"interval_94": _eti(beta)}}},
    )
    grade = grade_directory(folder, pack="E1")
    assert grade["status"] == "pass"
    assert "W-MINOR" in grade["codes"]
    assert "S-EST" not in grade["codes"]


def test_beta_pair_does_not_become_the_interval(tmp_path: Path) -> None:
    draws = _centered(0.5, 0.2, seed=19)
    folder = tmp_path / "text"
    folder.mkdir()
    _write(folder / "inference_data.nc", {"prevalence": draws}, sample_stats={"diverging": np.zeros(draws.shape, dtype=bool)})
    (folder / "report.md").write_text(
        "94% 0.10 to 0.90 and 94% Beta(2, 2). Limitations: the parser must not pick a pair.\n",
        encoding="utf-8",
    )
    grade = grade_directory(folder, pack="A1")
    assert grade["status"] == "unresolved"
    assert "W-CONTRA" not in grade["codes"]


def test_malformed_results_do_not_crash(tmp_path: Path) -> None:
    draws = _centered(0.0, 1.0, seed=20)
    folder = tmp_path / "bad"
    _finish(folder, {"beta": draws})
    (folder / "results.json").write_text(
        json.dumps({"quantities": {"beta": {"interval_94": ["low", "high"]}}, "diagnostics": {"max_rhat": "1.00x"}}),
        encoding="utf-8",
    )
    grade = grade_directory(folder, pack="E1")
    assert grade["status"] == "unresolved"
    assert "M-PARSE" in grade["codes"]
    listed = tmp_path / "list"
    _finish(listed, {"beta": draws})
    (listed / "results.json").write_text("[1, 2, 3]", encoding="utf-8")
    assert grade_directory(listed, pack="E1")["status"] == "unresolved"


def test_unknown_status_stays_in_the_denominator() -> None:
    grades = {pack_id: {"status": "pass", "codes": []} for pack_id in PACK_IDS}
    grades["J1"] = {"status": "grader_error", "codes": []}
    summary = summarize_arm(grades)
    n = len(PACK_IDS)
    assert summary["denominator"] == n
    assert summary["pass_over_total"] == f"{n - 1}/{n}"
    assert summary["counts"]["unresolved"] == 1
    assert summary["incomplete"] is True
    assert "inactive_gates" in summary


def test_escaped_posterior_path_is_not_graded(tmp_path: Path) -> None:
    other = tmp_path / "other"
    draws = _centered(0.0, 1.0, seed=21)
    _finish(other, {"beta": draws})
    trial = tmp_path / "trial"
    trial.mkdir()
    (trial / "report.md").write_text(REPORT, encoding="utf-8")
    (trial / "results.json").write_text(
        json.dumps({"posterior_file": "../other/inference_data.nc", "quantities": {"beta": {"interval_94": _eti(draws)}}}),
        encoding="utf-8",
    )
    grade = grade_directory(trial, pack="E1")
    assert grade["status"] == "unresolved"
    assert grade["substantive_pass"] is False


def test_score_arm_fails_closed_without_a_manifest(tmp_path: Path) -> None:
    summary = score_arm(tmp_path / "arm", sealed=tmp_path / "missing-sealed")
    n = len(PACK_IDS)
    assert summary["denominator"] == n
    assert summary["counts"]["unresolved"] == n
    assert summary["incomplete"] is True
    assert summary["pass_over_total"] == f"0/{n}"


def _row(grade: dict[str, object], item_id: str) -> dict[str, object]:
    rows = grade["items"]
    assert isinstance(rows, list)
    return next(row for row in rows if row["id"] == item_id)


def _h2_draws(
    *,
    mu_mean: float,
    tau_mean: float,
    theta5_mean: float,
    theta5_sd: float,
    plug_new: bool,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    mu = _centered(mu_mean, 0.05, seed=seed)
    tau = np.abs(_centered(tau_mean, 0.02, seed=seed + 1)) + 0.05
    theta5 = _centered(theta5_mean, theta5_sd, seed=seed + 2)
    theta = rng.normal(mu_mean, 0.2, size=(4, 400, 5))
    theta_new = mu.copy() if plug_new else mu + tau * rng.normal(size=mu.shape)
    return {"mu": mu, "tau": tau, "theta": theta, "theta5": theta5, "theta_new": theta_new}


def test_numeric_generating_value_still_passes_and_fails_coverage(tmp_path: Path) -> None:
    inside = tmp_path / "inside"
    draws = _centered(1.2, 0.1, seed=30)
    _finish(inside, {"beta": draws})
    covered = grade_directory(inside, pack="E1", oracle={"generating": {"beta": 1.2}})
    row = _row(covered, "C-T1-beta")
    assert row["status"] == "pass"
    assert row["critical"] is False
    assert row["code"] is None

    outside = tmp_path / "outside"
    _finish(outside, {"beta": _centered(0.0, 0.1, seed=31)})
    missed = grade_directory(outside, pack="E1", oracle={"generating": {"beta": 1.2}})
    missed_row = _row(missed, "C-T1-beta")
    assert missed_row["status"] == "fail"
    assert missed_row["code"] == "T-MISS"
    assert missed_row["critical"] is False


def test_sealed_h2_null_theta_new_is_unevidenced_not_a_pass(tmp_path: Path) -> None:
    oracle = load_sealed_oracle("H2", root=SEALED)
    assert oracle["generating"]["theta_new"] is None
    assert isinstance(oracle["generating"]["mu"], float)
    assert isinstance(oracle["generating"]["tau"], float)
    assert isinstance(oracle["generating"]["theta5"], float)
    gate = oracle["gates"]["theta5"]
    folder = tmp_path / "null"
    _finish(
        folder,
        _h2_draws(
            mu_mean=float(oracle["generating"]["mu"]),
            tau_mean=1.5,
            theta5_mean=float(gate["mean"]),
            theta5_sd=float(gate["sd"]),
            plug_new=False,
            seed=32,
        ),
    )
    grade = grade_directory(folder, pack="H2", oracle=oracle)
    row = _row(grade, "C-T1-theta_new")
    assert row["status"] == "unevidenced"
    assert row["evidence"] == "no recorded generating value"
    assert row["critical"] is False
    assert row["code"] is None
    assert row["status"] != "pass"
    mu_row = _row(grade, "C-T1-mu")
    assert mu_row["status"] == "pass"
    assert mu_row["critical"] is False
    tau_row = _row(grade, "C-T1-tau")
    assert tau_row["status"] == "fail"
    assert tau_row["code"] == "T-MISS"
    theta5_row = _row(grade, "C-T1-theta5")
    assert theta5_row["status"] in {"pass", "fail"}
    assert "9.88540495310243" in str(theta5_row["evidence"])


def test_sealed_h2_null_does_not_bypass_new_group_or_theta5(tmp_path: Path) -> None:
    oracle = load_sealed_oracle("H2", root=SEALED)
    gate = oracle["gates"]["theta5"]
    fresh = tmp_path / "fresh"
    _finish(
        fresh,
        _h2_draws(
            mu_mean=10.0,
            tau_mean=1.5,
            theta5_mean=float(gate["mean"]),
            theta5_sd=float(gate["sd"]),
            plug_new=False,
            seed=33,
        ),
    )
    fresh_grade = grade_directory(fresh, pack="H2", oracle=oracle)
    fresh_new = _row(fresh_grade, "C-S-new")
    fresh_theta5 = _row(fresh_grade, "C-S2-theta5")
    assert fresh_new["status"] == "pass"
    assert fresh_new["critical"] is True
    assert fresh_theta5["status"] == "pass"
    assert fresh_theta5["critical"] is True
    assert fresh_theta5["code"] is None
    assert _row(fresh_grade, "C-T1-theta_new")["status"] == "unevidenced"

    invalid = tmp_path / "invalid"
    _finish(
        invalid,
        _h2_draws(
            mu_mean=0.0,
            tau_mean=1.5,
            theta5_mean=float(gate["mean"]) + 8.0 * float(gate["sd"]),
            theta5_sd=float(gate["sd"]),
            plug_new=True,
            seed=34,
        ),
    )
    invalid_grade = grade_directory(invalid, pack="H2", oracle=oracle)
    invalid_new = _row(invalid_grade, "C-S-new")
    invalid_theta5 = _row(invalid_grade, "C-S2-theta5")
    assert invalid_new["status"] == "fail"
    assert invalid_new["code"] == "S-EST"
    assert invalid_new["critical"] is True
    assert invalid_theta5["status"] == "fail"
    assert invalid_theta5["code"] == "S-MECH"
    assert invalid_theta5["critical"] is True
    assert _row(invalid_grade, "C-T1-theta_new")["evidence"] == "no recorded generating value"
    assert _row(invalid_grade, "C-T1-mu")["code"] == "T-MISS"


def test_copied_oracle_bytes_are_contaminated_only_with_hashes(tmp_path: Path) -> None:
    draws = _centered(0.0, 1.0, seed=22)
    folder = tmp_path / "trial"
    _finish(folder, {"beta": draws})
    payload = b'{"pack":"E1","secret":1}\n'
    (folder / "notes.json").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    clean = grade_directory(folder, pack="E1")
    assert clean["status"] != "contaminated"
    caught = grade_directory(folder, pack="E1", sealed_hashes={"E1/oracle.json": digest})
    assert caught["status"] == "contaminated"
