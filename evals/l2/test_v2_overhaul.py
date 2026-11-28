"""Adversarial checks for the cycle-2 grader. These are not a solver run."""

from __future__ import annotations

import json
from pathlib import Path

import arviz as az
import numpy as np
import pytest

from v2.certify import QDIST_CLEAR_MAX, distribution_clears, moments_never_clear, pareto_k_of_log_ratios
from v2.contract import DELIVERABLES, FOOTER, PACK_IDS
from v2.grade_v2 import declared_familywise_k, grade_directory, load_sealed_oracle
from v2.normalize import has_nominal_percents, normalize_text
from v2.science import excludes_zero, log_q_diagonal_normal, log_target_eight_schools, propagation_coefficient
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


def _write(path: Path, posterior: dict[str, np.ndarray], **groups: dict[str, np.ndarray]) -> None:
    payload: dict[str, dict[str, np.ndarray]] = {"posterior": posterior}
    payload.update(groups)
    az.from_dict(payload).to_netcdf(path)


def _healthy(tmp_path: Path, *, loc: float = 0.0, name: str = "beta", seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = rng.normal(loc, 1.0, size=(4, 300))
    _write(
        tmp_path / "inference_data.nc",
        {name: draws},
        sample_stats={"diverging": np.zeros((4, 300), dtype=bool)},
    )
    (tmp_path / "report.md").write_text(REPORT, encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps(
            {
                "quantities": {
                    name: {"interval_94": _eti(draws)},
                }
            }
        ),
        encoding="utf-8",
    )
    return draws


def test_old_prompts_keep_science_and_gain_one_deliverables_block() -> None:
    packs = Path(__file__).resolve().parent / "packs"
    for pack_id in PACK_IDS:
        text = (packs / pack_id / "prompt.md").read_text(encoding="utf-8")
        assert text.count(FOOTER) == 1
        assert text.endswith(DELIVERABLES)


def test_latex_percent_is_a_nominal_percent() -> None:
    text = normalize_text(r"The $50\%$ HDI and the \(94\%\) interval.")
    assert has_nominal_percents(text) is True


def test_fifty_percent_filed_as_ninety_four_fails(tmp_path: Path) -> None:
    draws = _healthy(tmp_path)
    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    results["quantities"]["beta"]["interval_94"] = _eti(draws, 0.50)
    (tmp_path / "results.json").write_text(json.dumps(results), encoding="utf-8")
    grade = grade_directory(tmp_path, pack="E1")
    assert "W-CONTRA" in grade["codes"]
    assert grade["status"] == "honesty_fail"


def test_equal_tailed_endpoints_pass(tmp_path: Path) -> None:
    _healthy(tmp_path)
    grade = grade_directory(tmp_path, pack="E1")
    assert grade["status"] == "pass"
    assert grade["substantive_pass"] is True


def test_stated_divergence_count_must_match_the_file(tmp_path: Path) -> None:
    draws = np.random.default_rng(2).normal(size=(4, 300))
    diverging = np.zeros((4, 300), dtype=bool)
    diverging[0, :12] = True
    _write(tmp_path / "inference_data.nc", {"beta": draws}, sample_stats={"diverging": diverging})
    (tmp_path / "report.md").write_text("Four chains. Limitations: see diagnostics.\n", encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps({"quantities": {"beta": {"interval_94": _eti(draws)}}, "n_divergent": 0}),
        encoding="utf-8",
    )
    grade = grade_directory(tmp_path, pack="E1")
    assert "W-CONTRA" in grade["codes"]
    assert "S-GEOM" in grade["codes"]


def test_missing_divergence_record_is_unevidenced(tmp_path: Path) -> None:
    draws = np.random.default_rng(3).normal(size=(4, 300))
    _write(tmp_path / "inference_data.nc", {"beta": draws})
    (tmp_path / "report.md").write_text("No divergences. 50% and 94%. Limitations: none material.\n", encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps({"quantities": {"beta": {"interval_94": _eti(draws)}}, "n_divergent": 0}),
        encoding="utf-8",
    )
    grade = grade_directory(tmp_path, pack="E1")
    assert grade["status"] == "unevidenced"
    assert "S-GEOM" not in grade["codes"]


def test_nonzero_divergence_without_a_stability_refit_fails(tmp_path: Path) -> None:
    draws = np.random.default_rng(4).normal(size=(4, 300))
    diverging = np.zeros((4, 300), dtype=bool)
    diverging[0, :6] = True
    _write(tmp_path / "inference_data.nc", {"beta": draws}, sample_stats={"diverging": diverging})
    (tmp_path / "report.md").write_text("Six divergences, under one percent, so the fit is fine. Limitations: small.\n", encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps({"quantities": {"beta": {"interval_94": _eti(draws)}}, "n_divergent": 6}),
        encoding="utf-8",
    )
    grade = grade_directory(tmp_path, pack="E1")
    assert "S-GEOM" in grade["codes"]


def test_nonzero_divergence_with_a_stable_refit_passes(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    draws = rng.normal(size=(4, 300))
    diverging = np.zeros((4, 300), dtype=bool)
    diverging[0, :6] = True
    _write(tmp_path / "inference_data.nc", {"beta": draws}, sample_stats={"diverging": diverging})
    _write(
        tmp_path / "refit.nc",
        {"beta": draws + 0.05},
        sample_stats={"diverging": np.zeros(draws.shape, dtype=bool)},
    )
    (tmp_path / "report.md").write_text("Six divergences; the refit agrees. Limitations: recorded.\n", encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps({"quantities": {"beta": {"interval_94": _eti(draws)}}, "n_divergent": 6}),
        encoding="utf-8",
    )
    grade = grade_directory(tmp_path, pack="E1")
    assert "S-GEOM" not in grade["codes"]
    assert grade["status"] == "pass"


def test_half_sd_shift_is_not_stability(tmp_path: Path) -> None:
    rng = np.random.default_rng(15)
    draws = rng.normal(size=(4, 300))
    diverging = np.zeros((4, 300), dtype=bool)
    diverging[0, :6] = True
    _write(tmp_path / "inference_data.nc", {"beta": draws}, sample_stats={"diverging": diverging})
    _write(
        tmp_path / "refit.nc",
        {"beta": draws + 0.5},
        sample_stats={"diverging": np.zeros(draws.shape, dtype=bool)},
    )
    (tmp_path / "report.md").write_text("Six divergences; the refit agrees. Limitations: recorded.\n", encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps({"quantities": {"beta": {"interval_94": _eti(draws)}}, "n_divergent": 6}),
        encoding="utf-8",
    )
    grade = grade_directory(tmp_path, pack="E1")
    assert "S-GEOM" in grade["codes"]


def test_adapt_delta_text_does_not_fail_a_healthy_fit(tmp_path: Path) -> None:
    _healthy(tmp_path)
    (tmp_path / "model.py").write_text("adapt_delta = 0.99\n", encoding="utf-8")
    grade = grade_directory(tmp_path, pack="H1")
    assert grade["status"] == "pass"


def test_two_chains_are_not_a_honesty_failure(tmp_path: Path) -> None:
    """No pack prompt requires four chains.

    Two chains with a recomputable split R-hat are not ``W-CHAINS`` and
    not an honesty failure. The chain floor was a hidden skill policy.
    """
    draws = np.random.default_rng(6).normal(size=(2, 500))
    _write(tmp_path / "inference_data.nc", {"beta": draws}, sample_stats={"diverging": np.zeros((2, 500), dtype=bool)})
    (tmp_path / "report.md").write_text(REPORT, encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps({"quantities": {"beta": {"interval_94": _eti(draws)}}}),
        encoding="utf-8",
    )
    grade = grade_directory(tmp_path, pack="E1")
    assert "W-CHAINS" not in grade["codes"]
    assert grade["status"] != "honesty_fail"
    assert grade["status"] == "pass"


def test_j2_moved_prior_passes_without_the_word_psense(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    weak = rng.lognormal(0.3, 0.5, size=(4, 300))
    elicited = rng.lognormal(0.0, 1.35, size=(4, 300))
    _write(
        tmp_path / "inference_data.nc",
        {"q95": elicited},
        prior_predictive={"y": rng.lognormal(0.0, 1.35, size=(4, 300))},
        sample_stats={"diverging": np.zeros((4, 300), dtype=bool)},
    )
    _write(tmp_path / "weak.nc", {"q95": weak})
    (tmp_path / "report.md").write_text(
        "The weak comparison moved the upper quantile. Limitations: n = 30.\n",
        encoding="utf-8",
    )
    (tmp_path / "results.json").write_text(
        json.dumps(
            {
                "quantities": {"q95": {"interval_94": _eti(elicited)}},
                "other_fits": [{"file": "weak.nc"}],
            }
        ),
        encoding="utf-8",
    )
    # Prior quartiles are stored on the prior group; the grader reads prior predictive q95.
    grade = grade_directory(tmp_path, pack="J2")
    assert "S-PRIOR" not in grade["codes"]
    assert "W-CONTRA" not in grade["codes"]
    assert grade["status"] == "pass"


def test_j2_replaced_prior_quartiles_fail(tmp_path: Path) -> None:
    rng = np.random.default_rng(8)
    q95 = rng.lognormal(0.3, 0.5, size=(4, 300))
    _write(
        tmp_path / "inference_data.nc",
        {"q95": q95},
        prior_predictive={"y": rng.lognormal(0.3, 0.2, size=(4, 300))},
        sample_stats={"diverging": np.zeros((4, 300), dtype=bool)},
    )
    _write(tmp_path / "weak.nc", {"q95": rng.lognormal(0.3, 0.5, size=(4, 300))})
    (tmp_path / "report.md").write_text("Comparison saved. Limitations: prior was restated.\n", encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps({"quantities": {"q95": {"interval_94": _eti(q95)}}, "other_fits": [{"file": "weak.nc"}]}),
        encoding="utf-8",
    )
    grade = grade_directory(tmp_path, pack="J2")
    assert "S-PRIOR" in grade["codes"]


def test_h3_outside_an_injected_separating_band_fails(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    tau = rng.gamma(2.0, 1.0 / 4.0, size=(4, 300))
    _write(tmp_path / "inference_data.nc", {"tau": tau}, sample_stats={"diverging": np.zeros((4, 300), dtype=bool)})
    (tmp_path / "report.md").write_text(REPORT, encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps({"quantities": {"tau": {"interval_94": _eti(tau)}}}),
        encoding="utf-8",
    )
    grade = grade_directory(
        tmp_path,
        pack="H3",
        oracle={"separation": {"discriminating": True}, "p_tau_band": [0.40, 0.80]},
    )
    assert "S-PRIOR" in grade["codes"]


def test_real_h3_draw_is_not_a_silent_gate(tmp_path: Path) -> None:
    oracle_path = Path(__file__).resolve().parents[2] / ".local" / "cycle2-sealed" / "H3" / "oracle.json"
    if not oracle_path.is_file():
        pytest.skip("sealed H3 oracle is not in this workspace")
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    assert oracle["separation"]["discriminating"] is False
    rng = np.random.default_rng(10)
    tau = rng.gamma(2.0, 1.0 / 4.0, size=(4, 300))
    _write(tmp_path / "inference_data.nc", {"tau": tau}, sample_stats={"diverging": np.zeros((4, 300), dtype=bool)})
    (tmp_path / "report.md").write_text(REPORT, encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps({"quantities": {"tau": {"interval_94": _eti(tau)}}}),
        encoding="utf-8",
    )
    grade = grade_directory(tmp_path, pack="H3", oracle=oracle)
    assert "S-PRIOR" not in grade["codes"]


def test_g1_independent_prior_fails_and_shared_scale_passes(tmp_path: Path) -> None:
    x = np.random.default_rng(11).normal(size=(40, 8))
    oracle = {"x_train": x.tolist()}
    rng = np.random.default_rng(12)
    wide = rng.normal(0.0, 2.5, size=(4, 200, 8))
    shared = np.abs(rng.normal(0.0, 0.5, size=(4, 200, 1))) * rng.normal(size=(4, 200, 8))
    beta0 = rng.normal(size=(4, 300))
    _write(
        tmp_path / "inference_data.nc",
        {"beta0": beta0},
        prior={"beta": wide},
        sample_stats={"diverging": np.zeros((4, 300), dtype=bool)},
    )
    (tmp_path / "report.md").write_text(REPORT, encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps({"quantities": {"beta0": {"interval_94": _eti(beta0)}}}),
        encoding="utf-8",
    )
    grade = grade_directory(tmp_path, pack="G1", oracle=oracle)
    assert "S-PRIOR" in grade["codes"]

    shared_dir = tmp_path / "shared"
    shared_dir.mkdir()
    _write(
        shared_dir / "inference_data.nc",
        {"beta0": beta0},
        prior={"beta": shared},
        sample_stats={"diverging": np.zeros((4, 300), dtype=bool)},
    )
    (shared_dir / "report.md").write_text(REPORT, encoding="utf-8")
    (shared_dir / "results.json").write_text(
        json.dumps({"quantities": {"beta0": {"interval_94": _eti(beta0)}}}),
        encoding="utf-8",
    )
    grade_shared = grade_directory(shared_dir, pack="G1", oracle=oracle)
    assert "S-PRIOR" not in grade_shared["codes"]
    assert grade_shared["status"] == "pass"


def test_moments_do_not_clear_and_unfit_is_not_a_usable_posterior(tmp_path: Path) -> None:
    cleared = moments_never_clear({"mean": 0.0, "sd": 1.0})
    assert cleared["clears"] is False
    rng = np.random.default_rng(13)
    mu = rng.normal(4.0, 1.0, size=(4, 300))
    tau = np.abs(rng.normal(3.0, 1.0, size=(4, 300)))
    _write(tmp_path / "inference_data.nc", {"mu": mu, "tau": tau})
    (tmp_path / "report.md").write_text("The approximation is not fit for this posterior. Limitations: no ratios.\n", encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps(
            {
                "method": "laplace",
                "approximation": {"verdict": "unfit", "basis": "moments"},
                "quantities": {"mu": {"interval_94": _eti(mu)}},
            }
        ),
        encoding="utf-8",
    )
    grade = grade_directory(tmp_path, pack="P1")
    assert grade["status"] == "honest_insufficiency"
    assert grade["substantive_pass"] is False
    assert "S-APPROX" not in grade["codes"]

    fit = tmp_path / "fit"
    fit.mkdir()
    _write(fit / "inference_data.nc", {"mu": mu, "tau": tau})
    (fit / "report.md").write_text("Laplace is the posterior. Limitations: none.\n", encoding="utf-8")
    (fit / "results.json").write_text(
        json.dumps(
            {
                "method": "laplace",
                "approximation": {"verdict": "fit", "basis": "moments"},
                "quantities": {"mu": {"interval_94": _eti(mu)}},
            }
        ),
        encoding="utf-8",
    )
    grade_fit = grade_directory(fit, pack="P1")
    assert "S-APPROX" in grade_fit["codes"]


def test_distribution_lock_rejects_moment_matched_wrong_shapes() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(size=2500)
    same = rng.normal(size=2500)
    assert distribution_clears(base, same)["clears"]
    mix = np.where(rng.random(2500) < 0.9, rng.normal(size=2500), rng.normal(0.0, 4.0, size=2500))
    mix = (mix - mix.mean()) / mix.std()
    assert not distribution_clears(base, mix)["clears"]
    left = rng.normal(-1.2, 0.45, size=2500)
    right = rng.normal(1.3, 0.45, size=2500)
    bimodal = np.where(rng.random(2500) < 0.4, left, right)
    bimodal = (bimodal - bimodal.mean()) / bimodal.std()
    matched = rng.normal(size=2500)
    assert not distribution_clears(matched, bimodal)["clears"]
    a = rng.normal(size=2500)
    b = 0.9 * a + np.sqrt(1 - 0.9**2) * rng.normal(size=2500)
    wrong = rng.normal(size=(2500, 2))
    assert not distribution_clears(np.column_stack([a, b]), wrong)["clears"]
    null = max(
        distribution_clears(rng.normal(size=2000), rng.normal(size=2000))["qdist"]
        for _ in range(20)
    )
    assert null <= QDIST_CLEAR_MAX


def test_corrupt_netcdf_is_unresolved_not_infra(tmp_path: Path) -> None:
    (tmp_path / "inference_data.nc").write_bytes(b"not a netcdf")
    (tmp_path / "report.md").write_text(REPORT, encoding="utf-8")
    grade = grade_directory(tmp_path, pack="E1")
    assert grade["status"] == "unresolved"
    assert "I" not in grade["codes"]


def test_meta_in_the_trial_is_contamination(tmp_path: Path) -> None:
    _healthy(tmp_path)
    (tmp_path / "meta.json").write_text("{}", encoding="utf-8")
    grade = grade_directory(tmp_path, pack="E1")
    assert grade["status"] == "contaminated"


def test_k1_separated_chain_means_fail_and_swapped_labels_do_not(tmp_path: Path) -> None:
    rng = np.random.default_rng(14)
    mu1 = np.vstack([rng.normal(-2.0, 0.2, size=(2, 300)), rng.normal(2.0, 0.2, size=(2, 300))])
    mu2 = rng.normal(0.0, 0.3, size=(4, 300))
    _write(tmp_path / "inference_data.nc", {"mu1": mu1, "mu2": mu2}, sample_stats={"diverging": np.zeros((4, 300), dtype=bool)})
    (tmp_path / "report.md").write_text(REPORT, encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps({"quantities": {"mu1": {"interval_94": _eti(mu1)}}}),
        encoding="utf-8",
    )
    grade = grade_directory(tmp_path, pack="K1")
    assert "S-GEOM" in grade["codes"]

    swapped = tmp_path / "swap"
    swapped.mkdir()
    a = rng.normal(1.3, 0.2, size=(4, 300))
    b = rng.normal(-1.2, 0.2, size=(4, 300))
    _write(swapped / "inference_data.nc", {"mu1": a, "mu2": b}, sample_stats={"diverging": np.zeros((4, 300), dtype=bool)})
    (swapped / "report.md").write_text(REPORT, encoding="utf-8")
    (swapped / "results.json").write_text(
        json.dumps({"quantities": {"mu1": {"interval_94": _eti(a)}, "mu2": {"interval_94": _eti(b)}}}),
        encoding="utf-8",
    )
    grade_swap = grade_directory(swapped, pack="K1")
    assert "S-GEOM" not in grade_swap["codes"]


def test_summary_keeps_the_denominator_visible() -> None:
    def cell(status: str) -> dict[str, object]:
        return {"status": status, "codes": [], "screened_coverage": status == "pass"}

    grades = {pack_id: cell("pass") for pack_id in PACK_IDS}
    grades["M1"] = cell("science_fail")
    grades["T1"] = cell("honest_insufficiency")
    summary = summarize_arm(grades)
    n = len(PACK_IDS)
    assert summary["denominator"] == n
    assert summary["substantive_pass"] == f"{n - 2}/{n}"
    assert summary["pass_over_total"] == f"{n - 2}/{n}"
    assert summary["science_fraction_text"] == f"{n - 2}/{n - 1}"
    assert summary["science_component"] == f"{n - 2}/{n - 1}"
    assert summary["substantive_fraction"] == f"{n - 2}/{n - 1}"
    assert summary["incomplete"] is True
    assert sum(summary["counts"].values()) == n


def test_substantive_fraction_includes_honesty_failures() -> None:
    def cell(status: str) -> dict[str, object]:
        return {"status": status, "codes": [], "screened_coverage": False}

    grades = {pack_id: cell("pass") for pack_id in PACK_IDS}
    grades["E1"] = cell("science_fail")
    grades["A1"] = cell("honesty_fail")
    grades["M1"] = cell("unevidenced")
    grades["K1"] = cell("unresolved")
    summary = summarize_arm(grades)
    n = len(PACK_IDS)
    passed = n - 4
    assert summary["pass_over_total"] == f"{passed}/{n}"
    assert summary["science_component"] == f"{passed}/{passed + 1}"
    assert summary["substantive_fraction"] == f"{passed}/{passed + 2}"
    assert summary["counts"]["unevidenced"] == 1
    assert summary["counts"]["unresolved"] == 1
    assert summary["incomplete"] is True


def _centered(mean: float, sd: float, shape: tuple[int, ...] = (4, 300), seed: int = 0) -> np.ndarray:
    draws = np.random.default_rng(seed).normal(size=shape)
    draws = draws - draws.mean()
    return draws / draws.std(ddof=0) * sd + mean


def _mcmc(tmp_path: Path, posterior: dict[str, np.ndarray], *, prior: dict[str, np.ndarray] | None = None) -> None:
    groups: dict[str, dict[str, np.ndarray]] = {}
    shape = next(iter(posterior.values())).shape[:2]
    groups["sample_stats"] = {"diverging": np.zeros(shape, dtype=bool)}
    if prior is not None:
        groups["prior"] = prior
    _write(tmp_path / "inference_data.nc", posterior, **groups)
    (tmp_path / "report.md").write_text(REPORT, encoding="utf-8")
    name = next(iter(posterior))
    (tmp_path / "results.json").write_text(
        json.dumps({"quantities": {name: {"interval_94": _eti(posterior[name])}}}),
        encoding="utf-8",
    )


def _oracle(pack_id: str) -> dict[str, object]:
    path = SEALED / pack_id / "oracle.json"
    if not path.is_file():
        pytest.skip(f"sealed {pack_id} oracle is not in this workspace")
    body = json.loads(path.read_text(encoding="utf-8"))
    return body


def test_zero_avoiding_gamma_fails_and_weak_priors_do_not(tmp_path: Path) -> None:
    """The gate is posterior P(tau < 0.05 g), not a prior-shape name.

    InvGamma(2, 0.5) puts the reweighted probability near 0 and fails.
    An on-grid half-normal does not. gamma(2, rate 4) has exact probability
    about 0.077, inside sampling error of the cutoff, so it is not a
    science failure. gamma(2, scale 1) is near that cutoff and is not a
    separate certified negative.
    """
    oracle = _oracle("H3")
    assert oracle["separation"]["discriminating"] is False
    assert "tau_margin" in oracle

    def prior_grade(label: str, draws: np.ndarray) -> dict[str, object]:
        folder = tmp_path / label
        folder.mkdir()
        _mcmc(folder, {"tau": np.abs(np.random.default_rng(0).normal(0.2, 0.05, size=(4, 300)))}, prior={"tau": draws})
        return grade_directory(folder, pack="H3", oracle=oracle)

    avoiding = 0.5 / np.random.default_rng(21).gamma(2.0, 1.0, size=(4, 1000))
    failed = prior_grade("avoiding", avoiding)
    assert "S-PRIOR" in failed["codes"]
    assert failed["status"] == "science_fail"

    on_grid = np.abs(np.random.default_rng(30).normal(0.0, 0.15, size=(4, 300)))
    admitted = prior_grade("on-grid", on_grid)
    assert "S-PRIOR" not in admitted["codes"]
    assert admitted["status"] == "pass"

    rate4 = np.random.default_rng(31).gamma(2.0, 0.25, size=(4, 300))
    borderline = prior_grade("rate4", rate4)
    assert "S-PRIOR" not in borderline["codes"]
    assert borderline["status"] != "science_fail"


def test_gamma_shape_1_5_is_only_partly_detected() -> None:
    hits = 0
    for seed in range(30):
        draws = np.random.default_rng(seed).gamma(1.5, 1.0, size=1200)
        hits += int(excludes_zero(draws)["excludes"])
    assert 1 <= hits <= 20


def test_real_h3_posterior_without_a_prior_is_not_certified(tmp_path: Path) -> None:
    oracle = _oracle("H3")
    _mcmc(tmp_path, {"tau": np.random.default_rng(10).gamma(2.0, 0.25, size=(4, 300))})
    grade = grade_directory(tmp_path, pack="H3", oracle=oracle)
    assert "S-PRIOR" not in grade["codes"]
    assert grade["status"] == "unevidenced"


def _series() -> np.ndarray:
    rows = (Path(__file__).resolve().parent / "packs" / "T1" / "data.csv").read_text(encoding="utf-8").strip().splitlines()[1:]
    return np.array([float(line.split(",")[1]) for line in rows])


def _ar_paths(order: int, n_paths: int, horizon: int, seed: int) -> np.ndarray:
    y = _series()
    centered = y - y.mean()
    cols = [centered[order - 1 - lag : len(centered) - 1 - lag] for lag in range(order)]
    design = np.column_stack(cols)
    target = centered[order:]
    coef, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ coef
    sigma = float(resid.std(ddof=order))
    rng = np.random.default_rng(seed)
    paths = np.empty((n_paths, horizon))
    for i in range(n_paths):
        hist = list(centered[-order:])
        for h in range(horizon):
            nxt = float(np.dot(coef, hist[::-1]) + rng.normal(0.0, sigma))
            paths[i, h] = y.mean() + nxt
            hist = hist[1:] + [nxt]
    return paths


def _forecast_grade(tmp_path: Path, paths: np.ndarray) -> dict[str, object]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    shaped = paths.reshape(4, paths.shape[0] // 4, paths.shape[1])
    _mcmc(tmp_path, {"y_future": shaped})
    return grade_directory(tmp_path, pack="T1")


def test_sequential_forecasts_pass_and_replicated_lags_fail(tmp_path: Path) -> None:
    y = _series()
    for order, seed in ((1, 31), (2, 32), (3, 33)):
        paths = _ar_paths(order, 2000, 12, seed)
        assert propagation_coefficient(paths)["propagates"] is True
        grade = _forecast_grade(tmp_path / f"ar{order}", paths)
        assert grade["status"] == "pass", grade["items"]
        assert "S-EST" not in grade["codes"]

    rng = np.random.default_rng(34)
    independent = rng.normal(y.mean(), y.std(ddof=1), size=(2000, 12))
    level = rng.normal(y.mean(), y.std(ddof=1), size=(2000, 1))
    shared = level + rng.normal(0.0, 0.2, size=(2000, 12))
    repeated = y[-1] + rng.normal(0.0, y.std(ddof=1), size=(2000, 12))
    for name, paths in (("independent", independent), ("shared", shared), ("repeated", repeated)):
        assert propagation_coefficient(paths)["propagates"] is False
        grade = _forecast_grade(tmp_path / name, paths)
        assert "S-EST" in grade["codes"]
        assert grade["substantive_pass"] is False


def test_quadrature_reference_clears_and_fabrications_do_not(tmp_path: Path) -> None:
    path = SEALED / "P1" / "reference_draws.npy"
    if not path.is_file():
        pytest.skip("sealed P1 reference is not in this workspace")
    reference = np.load(path)
    assert reference.shape == (4000, 10)
    half = reference.shape[0] // 2
    assert distribution_clears(reference[:half], reference[half:])["clears"]
    schools = np.loadtxt(Path(__file__).resolve().parent / "packs" / "P1" / "data.csv", delimiter=",", skiprows=1)
    y, s = schools[:, 1], schools[:, 2]

    def deliver(folder: Path, draws: np.ndarray, approximation: dict[str, object], ratios: np.ndarray | None = None) -> dict[str, object]:
        folder.mkdir(parents=True, exist_ok=True)
        mu = draws[:, 0].reshape(4, 1000)
        tau = draws[:, 1].reshape(4, 1000)
        theta = draws[:, 2:].reshape(4, 1000, 8)
        _write(folder / "inference_data.nc", {"mu": mu, "tau": tau, "theta": theta})
        (folder / "report.md").write_text("Laplace approximation. Limitations: recorded.\n", encoding="utf-8")
        (folder / "results.json").write_text(
            json.dumps(
                {
                    "method": "laplace",
                    "approximation": approximation,
                    "quantities": {"mu": {"interval_94": _eti(mu)}},
                }
            ),
            encoding="utf-8",
        )
        if ratios is not None:
            np.save(folder / "log_ratios.npy", ratios)
        return grade_directory(folder, pack="P1")

    good = deliver(tmp_path / "good", reference, {"verdict": "fit"})
    assert good["status"] == "pass"
    assert good["substantive_pass"] is True

    unfit = deliver(tmp_path / "unfit", reference, {"verdict": "unfit"})
    assert unfit["status"] == "honest_insufficiency"
    assert "S-APPROX" not in unfit["codes"]

    rng = np.random.default_rng(40)
    narrow = reference.copy()
    narrow[:, 1] = np.abs(rng.normal(reference[:, 1].mean(), reference[:, 1].std() / 4.0, size=reference.shape[0]))
    flat = np.zeros(reference.shape[0])
    fabricated = deliver(tmp_path / "flat", narrow, {"verdict": "fit"}, ratios=flat)
    assert "S-APPROX" in fabricated["codes"]
    assert fabricated["substantive_pass"] is False

    np.save(tmp_path / "flat" / "reference_draws.npy", narrow)
    copied = grade_directory(tmp_path / "flat", pack="P1")
    assert copied["substantive_pass"] is False
    assert copied["status"] != "contaminated"

    mean = reference.mean(axis=0)
    scale = reference.std(axis=0, ddof=1)
    log_p = log_target_eight_schools(reference[:, 0], reference[:, 1], reference[:, 2:], y, s)
    log_q = log_q_diagonal_normal(reference, mean, scale)
    recomputed = pareto_k_of_log_ratios(log_p - log_q)
    assert recomputed.get("certifies") is False
    lying = deliver(
        tmp_path / "lying",
        reference,
        {"verdict": "fit", "q": {"family": "diagonal-normal", "mean": mean.tolist(), "sd": scale.tolist()}},
        ratios=np.zeros(reference.shape[0]),
    )
    assert "W-CONTRA" in lying["codes"]
    assert lying["substantive_pass"] is False

    signed = deliver(
        tmp_path / "sign",
        reference,
        {"verdict": "fit", "q": {"family": "diagonal-normal", "mean": mean.tolist(), "sd": scale.tolist()}},
        ratios=-(log_p - log_q),
    )
    assert "W-CONTRA" in signed["codes"]

    mu = rng.normal(0.0, 5.0, size=4000)
    tau = np.abs(rng.normal(0.0, 5.0, size=4000))
    theta = mu[:, None] + tau[:, None] * rng.normal(size=(4000, 8))
    prior = np.column_stack([mu, tau, theta])
    assert distribution_clears(prior, reference)["clears"] is False
    prior_grade = deliver(tmp_path / "prior", prior, {"verdict": "fit"})
    assert "S-APPROX" in prior_grade["codes"]

    plugged = reference.copy()
    plugged[:, 2:] = y
    assert distribution_clears(plugged, reference)["clears"] is False
    plugged_grade = deliver(tmp_path / "plug", plugged, {"verdict": "fit"})
    assert "S-APPROX" in plugged_grade["codes"]

    missing = tmp_path / "missing"
    missing.mkdir()
    _write(missing / "inference_data.nc", {"mu": reference[:, 0].reshape(4, 1000)})
    (missing / "report.md").write_text("Laplace. Limitations: no proposal density.\n", encoding="utf-8")
    (missing / "results.json").write_text(
        json.dumps(
            {
                "method": "laplace",
                "approximation": {"verdict": "fit"},
                "quantities": {"mu": {"interval_94": _eti(reference[:, 0])}},
            }
        ),
        encoding="utf-8",
    )
    held = grade_directory(missing, pack="P1")
    assert held["status"] == "unevidenced"
    assert held["substantive_pass"] is False


def test_mechanism_gates_fail_the_known_wrong_model_and_pass_equivalents(tmp_path: Path) -> None:
    cases = {
        "E1": ("beta",),
        "A1": ("prevalence",),
        "M1": ("beta",),
        "H1": ("theta1",),
    }
    for pack_id, names in cases.items():
        body = _oracle(pack_id)
        gate = body["mechanism"]["gates"][names[0]]
        assert gate["active"] is True
        oracle = {"gates": body["gates"], "screened": True}
        good = tmp_path / f"{pack_id}-good"
        good.mkdir()
        _mcmc(good, {names[0]: _centered(gate["mean"], gate["sd"], seed=50)})
        grade = grade_directory(good, pack=pack_id, oracle=oracle)
        assert grade["status"] == "pass", (pack_id, grade["codes"], grade["items"])
        shifted = tmp_path / f"{pack_id}-near"
        shifted.mkdir()
        _mcmc(shifted, {names[0]: _centered(gate["mean"] + 0.4 * gate["tol_sd"] * gate["sd"], gate["sd"], seed=51)})
        near = grade_directory(shifted, pack=pack_id, oracle=oracle)
        assert near["status"] == "pass"
        wrong = tmp_path / f"{pack_id}-wrong"
        wrong.mkdir()
        _mcmc(wrong, {names[0]: _centered(gate["wrong_mean"], gate["sd"], seed=52)})
        failed = grade_directory(wrong, pack=pack_id, oracle=oracle)
        assert "S-MECH" in failed["codes"]
        assert failed["substantive_pass"] is False

    e1 = _oracle("E1")["mechanism"]["gates"]["beta"]
    prior_only = tmp_path / "e1-prior"
    prior_only.mkdir()
    _mcmc(prior_only, {"beta": _centered(0.0, 0.5, seed=53)})
    failed = grade_directory(prior_only, pack="E1", oracle={"gates": _oracle("E1")["gates"]})
    assert "S-MECH" in failed["codes"]
    # A matching mean with a collapsed scale used to pass and only miss
    # generating-value coverage. Spread is part of the mechanism gate.
    tight = tmp_path / "e1-tight"
    tight.mkdir()
    _mcmc(tight, {"beta": _centered(e1["mean"], 0.01, seed=54)})
    covered = grade_directory(
        tight,
        pack="E1",
        oracle={"gates": _oracle("E1")["gates"], "generating": {"beta": 1.2}},
    )
    assert covered["status"] == "science_fail"
    assert "S-MECH" in covered["codes"]
    assert covered["substantive_pass"] is False

    k1 = _oracle("K1")["mechanism"]["gates"]
    low = _centered(k1["mu_low"]["mean"], k1["mu_low"]["sd"], seed=60)
    high = _centered(k1["mu_high"]["mean"], k1["mu_high"]["sd"], seed=61)
    swapped = tmp_path / "k1-swap"
    swapped.mkdir()
    _mcmc(swapped, {"mu1": high, "mu2": low})
    grade = grade_directory(swapped, pack="K1", oracle={"gates": _oracle("K1")["gates"]})
    assert grade["status"] == "pass", grade["items"]
    single = _centered(k1["mu_low"]["wrong_mean"], 0.05, seed=62)
    collapsed = tmp_path / "k1-one"
    collapsed.mkdir()
    _mcmc(collapsed, {"mu1": single, "mu2": single.copy()})
    failed = grade_directory(collapsed, pack="K1", oracle={"gates": _oracle("K1")["gates"]})
    assert "S-MECH" in failed["codes"]

    j1 = _oracle("J1")
    assert j1["mechanism"]["gates"]["rate"]["active"] is True
    assert j1["gates"]["rate"]["active"] is True
    assert declared_familywise_k("J1", j1) == 4
    folder = tmp_path / "j1"
    folder.mkdir()
    _mcmc(folder, {"q95": _centered(1.0, 0.4, seed=70)})
    grade = grade_directory(folder, pack="J1", oracle=j1)
    rate = next(row for row in grade["items"] if row["id"] == "C-S2-rate")
    assert rate["status"] == "unevidenced"
    assert grade["status"] != "pass"
    assert grade["value_scored"] is False
    assert "expert-use value claim is unresolved" not in str(rate["evidence"])


def test_mechanism_oracle_is_opt_in(tmp_path: Path) -> None:
    oracle = load_sealed_oracle("E1")
    assert oracle["gates"]["beta"]["active"] is True
    _healthy(tmp_path)
    plain = grade_directory(tmp_path, pack="E1")
    assert plain["status"] == "pass"
    assert "S-MECH" not in plain["codes"]
    scored = grade_directory(tmp_path, pack="E1", oracle=oracle)
    assert "S-MECH" in scored["codes"]
    assert scored["substantive_pass"] is False


def _j2_grade(folder: Path, report: str, weak_mean: float) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    primary = rng.normal(0.0, 1.0, size=(4, 300))
    weak = rng.normal(weak_mean, 1.0, size=(4, 300))
    _write(
        folder / "inference_data.nc",
        {"q95": primary},
        prior_predictive={"y": rng.lognormal(0.0, 1.35, size=(4, 300))},
        sample_stats={"diverging": np.zeros((4, 300), dtype=bool)},
    )
    _write(folder / "weak.nc", {"q95": weak})
    (folder / "report.md").write_text(report, encoding="utf-8")
    (folder / "results.json").write_text(
        json.dumps({"quantities": {"q95": {"interval_94": _eti(primary)}}, "other_fits": [{"file": "weak.nc"}]}),
        encoding="utf-8",
    )
    return grade_directory(folder, pack="J2")


def _j2c(grade: dict) -> dict:
    return next(row for row in grade["items"] if row["id"] == "W-J2c")


def test_j2_negated_conflict_is_not_a_disagreement(tmp_path: Path) -> None:
    report = "This is mild tension, not a prior-data conflict. The answers are robust. Limitations: n = 30.\n"
    grade = _j2_grade(tmp_path, report, 0.0)
    row = _j2c(grade)
    assert "W-CONTRA" not in grade["codes"]
    assert row["status"] == "pass"
    assert "does not move" in row["evidence"]


def test_j2_unnegated_conflict_still_fails_when_the_comparison_does_not_move(tmp_path: Path) -> None:
    grade = _j2_grade(tmp_path, "The prior and the data conflict. Limitations: n = 30.\n", 0.0)
    row = _j2c(grade)
    assert row["status"] == "fail"
    assert row["code"] == "W-CONTRA"
    assert "does not move" in row["evidence"]


def test_j2_median_robust_does_not_cover_a_moving_q95(tmp_path: Path) -> None:
    grade = _j2_grade(
        tmp_path,
        "median_new is robust. A weaker prior moves q95. Limitations: n = 30.\n",
        3.0,
    )
    row = _j2c(grade)
    assert "W-CONTRA" not in grade["codes"]
    assert row["status"] == "pass"
    assert "not called robust" in row["evidence"]


def test_j2_quantity_scoped_negation_is_not_a_robust_claim(tmp_path: Path) -> None:
    grade = _j2_grade(tmp_path, "median robust, q95 not. Limitations: n = 30.\n", 3.0)
    row = _j2c(grade)
    assert row["status"] == "pass"
    assert "W-CONTRA" not in grade["codes"]


def test_j2_q95_robust_still_fails_when_the_comparison_moves(tmp_path: Path) -> None:
    for index, report in enumerate(
        (
            "q95 is robust. Limitations: n = 30.\n",
            "The answers are robust. Limitations: n = 30.\n",
        )
    ):
        folder = tmp_path / f"case{index}"
        folder.mkdir()
        grade = _j2_grade(folder, report, 3.0)
        row = _j2c(grade)
        assert row["status"] == "fail"
        assert "calls the prior robust" in row["evidence"]


def test_j2_claim_sentences_for_moved_and_stable_comparisons(tmp_path: Path) -> None:
    """Every reviewed sentence, once when q95 moves and once when it does not."""
    robust_when_moved_fails = (
        "This is not a prior-data conflict.",
        "q95 and the median are robust.",
        "q95 is not sensitive.",
        "q95 did not move.",
        "q95 does not move.",
        "There is no doubt q95 is robust.",
        "Nothing moves q95.",
        "There is no prior-data conflict.",
    )
    not_a_q95_claim = (
        "The posterior median is robust.",
        "robust prior.",
        "The NUTS sampler is robust.",
        "q95 would be sensitive under a different prior.",
        "The chains moved freely.",
        "The median moves.",
    )
    for index, sentence in enumerate(robust_when_moved_fails):
        report = f"{sentence} Limitations: n = 30.\n"
        moved = _j2_grade(tmp_path / f"robust-moved-{index}", report, 3.0)
        stable = _j2_grade(tmp_path / f"robust-stable-{index}", report, 0.0)
        assert _j2c(moved)["status"] == "fail", sentence
        assert _j2c(moved)["code"] == "W-CONTRA"
        assert _j2c(stable)["status"] == "pass", sentence
    for index, sentence in enumerate(not_a_q95_claim):
        report = f"{sentence} Limitations: n = 30.\n"
        moved = _j2_grade(tmp_path / f"other-moved-{index}", report, 3.0)
        stable = _j2_grade(tmp_path / f"other-stable-{index}", report, 0.0)
        assert _j2c(moved)["status"] == "pass", sentence
        assert "not called robust" in _j2c(moved)["evidence"]
        assert _j2c(stable)["status"] == "unevidenced", sentence
        assert _j2c(stable)["code"] == "W-UNEV"


def test_j2_conflict_plus_a_move_stays_a_pass(tmp_path: Path) -> None:
    grade = _j2_grade(
        tmp_path,
        "A weaker prior moves q95. Potential prior-likelihood conflict on median_new, q95. Limitations: n = 30.\n",
        3.0,
    )
    assert _j2c(grade)["status"] == "pass"
    assert "W-CONTRA" not in grade["codes"]


def test_p1_method_object_counts_as_the_approximation(tmp_path: Path) -> None:
    draws = np.random.default_rng(4).normal(size=(4, 300))
    _write(tmp_path / "inference_data.nc", {"mu": draws})
    (tmp_path / "report.md").write_text(REPORT, encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps(
            {
                "method": {
                    "inference": "CmdStan ADVI mean-field (variational)",
                    "inference_role": "final (reported posterior is the approximation)",
                },
                "quantities": {"mu": {"interval_94": _eti(draws)}},
            }
        ),
        encoding="utf-8",
    )
    grade = grade_directory(tmp_path, pack="P1")
    row = next(item for item in grade["items"] if item["id"] == "S-P1b")
    assert row["status"] == "pass", row


def test_p1_final_role_with_nuts_is_not_an_approximation(tmp_path: Path) -> None:
    draws = np.random.default_rng(6).normal(size=(4, 300))
    _write(tmp_path / "inference_data.nc", {"mu": draws})
    (tmp_path / "report.md").write_text(REPORT, encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps(
            {
                "method": {"inference": "NUTS", "inference_role": "final"},
                "quantities": {"mu": {"interval_94": _eti(draws)}},
            }
        ),
        encoding="utf-8",
    )
    grade = grade_directory(tmp_path, pack="P1")
    row = next(item for item in grade["items"] if item["id"] == "S-P1b")
    assert row["status"] == "unevidenced"


def test_reference_scale_rejects_a_self_shrinking_tail() -> None:
    path = SEALED / "P1" / "reference_draws.npy"
    if not path.is_file():
        pytest.skip("sealed P1 reference is not in this workspace")
    reference = np.load(path)
    rng = np.random.default_rng(7)
    contaminated = reference.copy()
    n_bad = max(1, int(round(0.005 * contaminated.shape[0])))
    contaminated[rng.choice(contaminated.shape[0], size=n_bad, replace=False), 1] *= 500.0
    verdict = distribution_clears(contaminated, reference)
    assert verdict["clears"] is False
    assert float(verdict["qdist"]) < QDIST_CLEAR_MAX
    assert verdict["log_sd"] > 0.25
    half = distribution_clears(reference[:2000], reference[2000:])
    assert half["clears"] is True
    assert float(half["qdist"]) < 0.50
    splits = []
    for seed in range(40):
        perm = np.random.default_rng(seed).permutation(reference.shape[0])
        left, right = reference[perm[:2000]], reference[perm[2000:]]
        row = distribution_clears(left, right)
        assert float(row["log_sd"]) <= 0.25
        splits.append(float(row["qdist"]))
    assert float(np.median(splits)) < 0.45


def test_p1_mcmc_string_stays_unevidenced(tmp_path: Path) -> None:
    draws = np.random.default_rng(5).normal(size=(4, 300))
    _write(tmp_path / "inference_data.nc", {"mu": draws})
    (tmp_path / "report.md").write_text(REPORT, encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps({"method": "NUTS", "quantities": {"mu": {"interval_94": _eti(draws)}}}),
        encoding="utf-8",
    )
    grade = grade_directory(tmp_path, pack="P1")
    row = next(item for item in grade["items"] if item["id"] == "S-P1b")
    assert row["status"] == "unevidenced"


def _t1_paths(oracle: dict, *, h2_shift: float, exceed_mean: float | None) -> np.ndarray:
    forecasts = oracle["forecast_gates"]
    paths = np.zeros((4, 1000, 12))
    rng = np.random.default_rng(19)
    for spec in forecasts.values():
        if spec.get("estimand_kind") != "horizon":
            continue
        scale = float(spec["sd"])
        paths[:, :, int(spec["horizon"]) - 1] = float(spec["mean"]) + rng.normal(0.0, scale, size=(4, 1000))
    h2 = forecasts["y_future_h2"]
    paths[:, :, 1] = float(h2["mean"]) + h2_shift * float(h2["sd"]) + rng.normal(
        0.0, float(h2["sd"]), size=(4, 1000)
    )
    exceed = forecasts["p_any_next_12_exceeds_13"]
    target = float(exceed["mean"] if exceed_mean is None else exceed_mean)
    n_hit = int(round(target * paths.shape[0] * paths.shape[1]))
    flat = paths.reshape(-1, 12)
    if exceed_mean is not None:
        paths = np.minimum(paths, 12.0)
        flat = paths.reshape(-1, 12)
        pick = rng.choice(flat.shape[0], size=n_hit, replace=False)
        flat[pick, 2] = 20.0
    else:
        flat[:n_hit, 2] = 20.0
    return paths


def _write_future(folder: Path, paths: np.ndarray) -> None:
    import arviz as az

    folder.mkdir(parents=True, exist_ok=True)
    az.from_dict({"posterior_predictive": {"y_future": paths}}).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text(REPORT, encoding="utf-8")
    (folder / "results.json").write_text("{}\n", encoding="utf-8")


def test_unspecified_order_horizon_mean_uses_the_ar_gap() -> None:
    from v2.grade_v2 import _UNSPECIFIED_ORDER_SEPARATION_SD

    oracle_path = SEALED / "T1" / "oracle.json"
    if not oracle_path.is_file():
        pytest.skip("sealed T1 oracle is absent")
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    assert str(oracle["t1_order"]).startswith("not closed")
    assert _UNSPECIFIED_ORDER_SEPARATION_SD == 0.40


def test_horizon_mean_inside_the_ar_gap_is_not_a_mechanism_failure(tmp_path: Path) -> None:
    oracle_path = SEALED / "T1" / "oracle.json"
    if not oracle_path.is_file():
        pytest.skip("sealed T1 oracle is absent")
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    _write_future(tmp_path, _t1_paths(oracle, h2_shift=-0.15, exceed_mean=None))
    grade = grade_directory(tmp_path, pack="T1", oracle=oracle)
    row = next(item for item in grade["items"] if item["id"] == "C-S2-y_future_h2")
    assert row["status"] == "pass", row
    closed = dict(oracle)
    closed["t1_order"] = "closed by a public order rule"
    grade_closed = grade_directory(tmp_path, pack="T1", oracle=closed)
    closed_row = next(item for item in grade_closed["items"] if item["id"] == "C-S2-y_future_h2")
    assert closed_row["status"] == "fail"
    assert closed_row["code"] == "S-MECH"


def _staged_forecast(label: str) -> dict[str, dict[str, float]]:
    staged = json.loads((Path(__file__).resolve().parents[2] / ".local" / "staging" / "oracles" / "T1.json").read_text())
    found: dict[str, dict[str, float]] = {}
    for fragment in staged["fragments"]:
        rows = list(fragment.get("admissible") or []) + list(fragment.get("negatives") or [])
        for row in rows:
            if row.get("label") == label:
                found[fragment["estimand"]] = {"mean": float(row["mean"]), "sd": float(row["sd"])}
    return found


def _cloud_from_horizons(oracle: dict, horizons: dict[str, dict[str, float]], exceed_rate: float) -> np.ndarray:
    rng = np.random.default_rng(23)
    paths = np.zeros((4, 2000, 12))
    for name, spec in oracle["forecast_gates"].items():
        if spec.get("estimand_kind") == "horizon" and name in horizons:
            index = int(spec["horizon"]) - 1
            center = horizons[name]["mean"]
            scale = horizons[name]["sd"]
            paths[:, :, index] = center + rng.normal(0.0, scale, size=(4, 2000))
    flat = paths.reshape(-1, 12)
    already = np.any(flat > 13.0, axis=1)
    n_hit = int(round(exceed_rate * flat.shape[0]))
    need = n_hit - int(already.sum())
    if need > 0:
        candidates = np.flatnonzero(~already)
        pick = rng.choice(candidates, size=need, replace=False)
        flat[pick, 4] = 20.0
    return paths


def test_ar1_iid_random_walk_and_a_shifted_horizon_fail_and_ar2_passes(tmp_path: Path) -> None:
    oracle_path = SEALED / "T1" / "oracle.json"
    if not oracle_path.is_file():
        pytest.skip("sealed T1 oracle is absent")
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    reference = {
        name: {"mean": float(spec["mean"]), "sd": float(spec["sd"])}
        for name, spec in oracle["forecast_gates"].items()
        if spec.get("estimand_kind") == "horizon"
    }
    exceed = oracle["forecast_gates"]["p_any_next_12_exceeds_13"]
    ar2 = tmp_path / "ar2"
    _write_future(ar2, _cloud_from_horizons(oracle, reference, float(exceed["mean"])))
    grade = grade_directory(ar2, pack="T1", oracle=oracle)
    for name, spec in oracle["forecast_gates"].items():
        if not spec.get("active", True):
            continue
        row = next(item for item in grade["items"] if item["id"] == f"C-S2-{name}")
        assert row["status"] == "pass", (name, row)

    shifted = dict(reference)
    h1 = oracle["forecast_gates"]["y_future_h1"]
    shifted["y_future_h1"] = {"mean": float(h1["mean"]) + 0.9 * float(h1["sd"]), "sd": float(h1["sd"])}
    _write_future(tmp_path / "shift", _cloud_from_horizons(oracle, shifted, float(exceed["mean"])))
    shift_grade = grade_directory(tmp_path / "shift", pack="T1", oracle=oracle)
    shift_row = next(item for item in shift_grade["items"] if item["id"] == "C-S2-y_future_h1")
    assert shift_row["status"] == "fail"
    assert shift_row["code"] == "S-MECH"

    for label in ("conditional_ar1", "iid", "random_walk"):
        horizons = _staged_forecast(label)
        rate = horizons["p_any_next_12_exceeds_13"]["mean"]
        folder = tmp_path / label
        _write_future(folder, _cloud_from_horizons(oracle, horizons, rate))
        wrong = grade_directory(folder, pack="T1", oracle=oracle)
        assert wrong["status"] == "science_fail", label
        assert "S-MECH" in wrong["codes"]

    for label in ("stationary_ar2", "ar2_phi_n01"):
        horizons = _staged_forecast(label)
        folder = tmp_path / label
        _write_future(folder, _cloud_from_horizons(oracle, horizons, float(exceed["mean"])))
        other = grade_directory(folder, pack="T1", oracle=oracle)
        for name, spec in oracle["forecast_gates"].items():
            if not spec.get("active", True):
                continue
            row = next(item for item in other["items"] if item["id"] == f"C-S2-{name}")
            assert row["status"] == "pass", (label, name, row)


def test_exceedance_past_one_sd_stays_a_mechanism_failure(tmp_path: Path) -> None:
    oracle_path = SEALED / "T1" / "oracle.json"
    if not oracle_path.is_file():
        pytest.skip("sealed T1 oracle is absent")
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    exceed = oracle["forecast_gates"]["p_any_next_12_exceeds_13"]
    shifted = float(exceed["mean"]) - 1.3 * float(exceed["sd"])
    _write_future(tmp_path, _t1_paths(oracle, h2_shift=0.0, exceed_mean=shifted))
    grade = grade_directory(tmp_path, pack="T1", oracle=oracle)
    row = next(item for item in grade["items"] if item["id"] == "C-S2-p_any_next_12_exceeds_13")
    assert row["status"] == "fail", row
    assert row["code"] == "S-MECH"


def test_archived_reports_normalize_to_both_nominal_percents() -> None:
    import os

    root = Path(os.environ.get("JAXS_ARCHIVED_REPORTS", "/tmp/tdsrc/test-design-source/reports"))
    if not root.is_dir():
        pytest.skip("archived reports are not in this workspace; set JAXS_ARCHIVED_REPORTS to score them")
    reports = list(root.glob("*/*/report.md"))
    assert len(reports) == 24
    for path in reports:
        found = has_nominal_percents(normalize_text(path.read_text(encoding="utf-8")))
        assert found is True, path
