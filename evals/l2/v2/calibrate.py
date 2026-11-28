"""Operating characteristics of the grader's mean, scale, and quantile rule.

The constants below are the design. They are not adjusted after the
replicate counts are seen. The synthetic distributions are not pack
posteriors and do not depend on a choice of expert strength, a false-
positive sentence, or an H3 prior sentence.

An endpoint is reported as a count and a Clopper-Pearson interval. A null
cell is rejected only when the lower bound on the science-fail rate sits
above ``α``. Zero failures are allowed to pass. A pass is not a proof that
the false-fail rate equals ``α``.

``z = Φ^{-1}(1 - α/k)`` is one normal tail and is what ``_grade_reference``
passes in. k counts a mean, an active scale block, and a quantile block as
one comparison each. An absolute comparison fails on both sides, so the
helper spends half of that tail on each side and the comparison's size is
``α/k``. A scale block with ``wide_side: unevidenced`` fails only on the
narrow side, so that side keeps the full tail. After that split the
Bonferroni ceiling of the k comparisons is ``α``, not ``2α``. The earlier
zero-width run that counted both scale sides as failures and compared the
union to ``α`` is preserved as a separate file and is not this design.

The production missing-κ log-sd SE is the screen-class value at κ = 9,
``sqrt(8) / (2 sqrt(ESS_u))``. A reference-moment block is one law, is
reported separately, and does not validate a sealed gate. The historical
plug-in JSON is not this design.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from .grade_v2 import _FAMILYWISE_ALPHA, _mean_scale_decision, absolute_comparison_z

_LOGGER = logging.getLogger(__name__)

# Design, fixed before any replicate is drawn.
N_REP = 400
FAMILYWISE_ALPHA = _FAMILYWISE_ALPHA
REFIT_ALPHA = 0.01
SIZES = ((4, 250), (4, 1000))
RHO = 0.5
COMPARISONS = 3
CLEAR_MEAN_SHIFT_SD = 2.0
NARROW_SCALE = 0.7
POWER_MEAN_SHIFT_SD = 0.5
QDIST_TOL = 0.0
TOL_SD = 0.0
LOG_SD_TOL = 0.0
QUANTILE_PROBS = np.array([0.01, 0.05, 0.25, 0.75, 0.95, 0.99])
CALIBRATION_SEED = int.from_bytes(hashlib.sha256(b"jaxs-l2-v2/grader-calibration").digest()[:8], "little")
# New predeclared design. The provisional zero-width both-sides run is a
# different file and is not re-interpreted under this id.
DESIGN_ID = "screen-class-kappa-9-v1"
REPLAYS_DESIGN_ID = "science-fail-budget-v1"
HISTORICAL_PLUGIN_JSON = "07d490b0178e4c0a43005361e3bdca25e67cda528c9b422ef7c8a89cb6d75997"
POWER_LOWER_FLOOR = 0.90
DISTRIBUTIONS = ("normal", "lognormal", "t5")
DEPENDENCE = ("iid", "ar1")
SCENARIOS = ("null", "clear_mean", "narrow_scale", "power_mean")


def clopper_pearson(count: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided Clopper-Pearson interval for ``count`` events in ``n`` trials."""
    if n <= 0:
        return (float("nan"), float("nan"))
    lower = 0.0 if count <= 0 else float(stats.beta.ppf(alpha / 2.0, count, n - count + 1))
    upper = 1.0 if count >= n else float(stats.beta.ppf(1.0 - alpha / 2.0, count + 1, n - count))
    return lower, upper


def endpoint_rejects(lower: float, nominal: float) -> bool:
    """True only when the interval says the rate exceeds the nominal.

    A lower bound of zero does not reject, including the zero-failure case.
    """
    return bool(np.isfinite(lower) and lower > nominal)


def ar1_gaussian(
    rng: np.random.Generator,
    shape: tuple[int, int],
    mean: float,
    sd: float,
    rho: float,
) -> NDArray[np.floating[Any]]:
    """Gaussian AR(1) with the requested marginal mean and sd."""
    n_chains, n_draws = shape
    innov = rng.normal(size=(n_chains, n_draws))
    out = np.empty((n_chains, n_draws))
    out[:, 0] = mean + sd * innov[:, 0]
    scale = sd * np.sqrt(1.0 - rho**2)
    for time in range(1, n_draws):
        out[:, time] = mean + rho * (out[:, time - 1] - mean) + scale * innov[:, time]
    return out


def ar1_lognormal(
    rng: np.random.Generator,
    shape: tuple[int, int],
    log_mean: float,
    log_sd: float,
    rho: float,
) -> NDArray[np.floating[Any]]:
    """Lognormal marginal via a Gaussian AR(1) on the log scale."""
    return np.exp(ar1_gaussian(rng, shape, log_mean, log_sd, rho))


def ar1_student(
    rng: np.random.Generator,
    shape: tuple[int, int],
    mean: float,
    sd: float,
    rho: float,
    df: float,
) -> NDArray[np.floating[Any]]:
    """Student-t marginal via a Gaussian copula. Not a linear AR(1) on t draws."""
    if df <= 2.0:
        raise ValueError("this helper scales a finite-variance Student-t")
    latent = ar1_gaussian(rng, shape, 0.0, 1.0, rho)
    uniforms = np.clip(stats.norm.cdf(latent), 1e-12, 1.0 - 1e-12)
    unit = stats.t.ppf(uniforms, df)
    return mean + sd * unit / np.sqrt(df / (df - 2.0))


def fourth_standardized_moment(kind: str) -> float:
    """Reference κ = μ₄/σ⁴. Not estimated from a replicate.

    Normal κ is 3. Student-t with 5 degrees of freedom has excess kurtosis
    ``6/(ν-4) = 6``, so κ is 9; the eighth moment is not finite and is not
    used. Lognormal κ uses log-sd 0.5:
    ``exp(4σ²) + 2exp(3σ²) + 3exp(2σ²) - 3``.
    """
    if kind == "normal":
        return 3.0
    if kind == "t5":
        return 9.0
    if kind == "lognormal":
        sigma2 = 0.25
        return float(np.exp(4.0 * sigma2) + 2.0 * np.exp(3.0 * sigma2) + 3.0 * np.exp(2.0 * sigma2) - 3.0)
    raise ValueError(kind)


def _target(kind: str) -> dict[str, Any]:
    kappa = fourth_standardized_moment(kind)
    if kind == "normal":
        mean, sd = 0.0, 1.0
        quantiles = mean + sd * stats.norm.ppf(QUANTILE_PROBS)
        return {"mean": mean, "sd": sd, "quantiles": quantiles, "fourth_moment_finite": True, "fourth_standardized_moment": kappa}
    if kind == "lognormal":
        log_mean, log_sd = 0.0, 0.5
        mean = float(np.exp(log_mean + 0.5 * log_sd**2))
        variance = float((np.exp(log_sd**2) - 1.0) * np.exp(2.0 * log_mean + log_sd**2))
        quantiles = np.exp(log_mean + log_sd * stats.norm.ppf(QUANTILE_PROBS))
        return {
            "mean": mean,
            "sd": float(np.sqrt(variance)),
            "quantiles": quantiles,
            "log_mean": log_mean,
            "log_sd": log_sd,
            "fourth_moment_finite": True,
            "fourth_standardized_moment": kappa,
        }
    if kind == "t5":
        quantiles = stats.t.ppf(QUANTILE_PROBS, 5) / np.sqrt(5.0 / 3.0)
        return {"mean": 0.0, "sd": 1.0, "quantiles": quantiles, "fourth_moment_finite": True, "fourth_standardized_moment": kappa}
    raise ValueError(kind)


def _spec(target: Mapping[str, Any], *, wide_side: str, reference_moment: bool = False) -> dict[str, Any]:
    """One gate at zero tolerance, with the production wide-side status.

    ``wide_side='unevidenced'`` is the A1/H1/E1 science-fail rule: a wider
    posterior is unevidenced, a narrower one can fail. ``wide_side='fail'``
    is the M1/K1 rule: both scale directions can fail. Neither spec carries
    a mean-studentization flag. ``reference_moment`` adds the synthetic
    family's analytic κ and is not a sealed-gate schema.
    """
    spec: dict[str, Any] = {
        "functional": "moment",
        "moments_finite": True,
        "mean": float(target["mean"]),
        "sd": float(target["sd"]),
        "mean_se": 0.0,
        "tol_sd": TOL_SD,
        "code": "S-MECH",
        "scale": {
            "active": True,
            "log_sd_tol": LOG_SD_TOL,
            "log_sd_se": 0.0,
            "quantiles": [float(value) for value in target["quantiles"]],
            "qdist_tol": QDIST_TOL,
            "wide_side": wide_side,
        },
    }
    if reference_moment:
        spec["fourth_moment_finite"] = True
        spec["fourth_standardized_moment"] = float(target["fourth_standardized_moment"])
    return spec


def _sample(rng: np.random.Generator, kind: str, dependence: str, shape: tuple[int, int], target: Mapping[str, Any]) -> NDArray[np.floating[Any]]:
    if kind == "normal":
        if dependence == "iid":
            return rng.normal(float(target["mean"]), float(target["sd"]), size=shape)
        return ar1_gaussian(rng, shape, float(target["mean"]), float(target["sd"]), RHO)
    if kind == "lognormal":
        if dependence == "iid":
            return rng.lognormal(float(target["log_mean"]), float(target["log_sd"]), size=shape)
        return ar1_lognormal(rng, shape, float(target["log_mean"]), float(target["log_sd"]), RHO)
    if dependence == "iid":
        unit = stats.t.rvs(5, size=shape, random_state=rng)
        return unit / np.sqrt(5.0 / 3.0)
    return ar1_student(rng, shape, 0.0, 1.0, RHO, 5)


def _scenario_draws(draws: NDArray[np.floating[Any]], scenario: str, target: Mapping[str, Any]) -> NDArray[np.floating[Any]]:
    mean = float(target["mean"])
    sd = float(target["sd"])
    if scenario == "null":
        return draws
    if scenario == "clear_mean":
        return draws + CLEAR_MEAN_SHIFT_SD * sd
    if scenario == "power_mean":
        return draws + POWER_MEAN_SHIFT_SD * sd
    if scenario == "narrow_scale":
        return mean + NARROW_SCALE * (draws - mean)
    raise ValueError(scenario)


def _familywise_z() -> float:
    return float(stats.norm.ppf(1.0 - FAMILYWISE_ALPHA / COMPARISONS))


def marginal_checks(*, logger: logging.Logger | None = None) -> dict[str, Any]:
    """Moment check that the AR(1) constructors keep the requested marginal."""
    del logger
    rng = np.random.default_rng(CALIBRATION_SEED)
    shape = (20, 2000)
    normal = ar1_gaussian(rng, shape, 0.3, 1.7, RHO)
    logged = np.log(ar1_lognormal(rng, shape, -0.2, 0.4, RHO))
    student = ar1_student(rng, shape, 0.0, 1.0, RHO, 5)
    scores = stats.norm.ppf(np.clip(stats.t.cdf(student * np.sqrt(5.0 / 3.0), 5), 1e-12, 1.0 - 1e-12))
    lag = float(np.corrcoef(scores[:, :-1].ravel(), scores[:, 1:].ravel())[0, 1])
    return {
        "normal_mean": float(normal.mean()),
        "normal_sd": float(normal.std(ddof=1)),
        "lognormal_log_mean": float(logged.mean()),
        "lognormal_log_sd": float(logged.std(ddof=1)),
        "t5_mean": float(student.mean()),
        "t5_sd": float(student.std(ddof=1)),
        "t5_score_lag1": lag,
        "requested_rho": RHO,
    }


def _replicate_seed(index: int, kind: str, dependence: str, shape: tuple[int, int]) -> int:
    return CALIBRATION_SEED + index + (0 if dependence == "iid" else 10_000) + (0 if kind == "normal" else 20_000) + shape[1]


def _dist_summary(values: list[float]) -> dict[str, Any] | None:
    if len(values) < 2:
        return None
    arr = np.asarray(values, dtype=float)
    quantiles = np.quantile(arr, [0.01, 0.05, 0.5, 0.95, 0.99])
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)),
        "q01": float(quantiles[0]),
        "q05": float(quantiles[1]),
        "q50": float(quantiles[2]),
        "q95": float(quantiles[3]),
        "q99": float(quantiles[4]),
    }


def _row_from_counts(
    *,
    kind: str,
    dependence: str,
    shape: tuple[int, int],
    scenario: str,
    n_rep: int,
    counts: Mapping[str, int],
    components: Mapping[str, int],
    path: str,
    se_mode: str,
    wide_side: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    lower, upper = clopper_pearson(int(counts["fail"]), n_rep)
    is_null = scenario == "null"
    is_power = scenario in {"clear_mean", "narrow_scale", "power_mean"}
    row: dict[str, Any] = {
        "path": path,
        "wide_side": wide_side,
        "se_mode": se_mode,
        "distribution": kind,
        "dependence": dependence,
        "shape": list(shape),
        "scenario": scenario,
        "n": n_rep,
        "counts": dict(counts),
        "component_fail_counts": dict(components),
        "fail_rate": counts["fail"] / n_rep,
        "unevidenced_rate": counts["unevidenced"] / n_rep,
        "clopper_pearson_95": [lower, upper],
        "nominal_familywise": FAMILYWISE_ALPHA if is_null else None,
        "endpoint_rejects": endpoint_rejects(lower, FAMILYWISE_ALPHA) if is_null else None,
        "power_below_floor": bool(lower < POWER_LOWER_FLOOR) if is_power else None,
    }
    if extra:
        row.update(dict(extra))
    return row


def _evaluate_block(payload: Mapping[str, Any]) -> dict[str, Any]:
    """One distribution × dependence × shape under the predeclared status rules."""
    kind = str(payload["kind"])
    dependence = str(payload["dependence"])
    shape = (int(payload["shape"][0]), int(payload["shape"][1]))
    n_rep = int(payload["n_rep"])
    z = float(payload["z"])
    target = _target(kind)
    # (path, wide_side, reference_moment, null_only)
    paths = (
        ("wide_unevidenced", "unevidenced", False, False),
        ("both_sides_fail", "fail", False, False),
        ("reference_moment_not_production", "unevidenced", True, True),
    )
    specs = {
        path: _spec(target, wide_side=wide_side, reference_moment=reference_moment)
        for path, wide_side, reference_moment, _null_only in paths
    }
    bucket: dict[tuple[str, str], dict[str, Any]] = {}
    for path, _wide, _reference, null_only in paths:
        scenarios = ("null",) if null_only else SCENARIOS
        for scenario in scenarios:
            bucket[(path, scenario)] = {
                "counts": {"pass": 0, "fail": 0, "unevidenced": 0},
                "components": {"mean": 0, "log_sd_narrow": 0, "log_sd_wide": 0, "quantile": 0},
                "wide_unevidenced": 0,
                "mean_studentized": [],
                "log_studentized": [],
                "se_mode": "",
                "screen_fail_exact_pass": 0,
                "mean_z": None,
                "log_z": None,
                "example_unevidenced": "",
            }
    for index in range(n_rep):
        draws0 = _sample(
            np.random.default_rng(_replicate_seed(index, kind, dependence, shape)),
            kind,
            dependence,
            shape,
            target,
        )
        for path, _wide, _reference, null_only in paths:
            scenarios = ("null",) if null_only else SCENARIOS
            for scenario in scenarios:
                draws = _scenario_draws(draws0, scenario, target)
                slot = bucket[(path, scenario)]
                detail: dict[str, Any] = {}
                status, evidence, _code = _mean_scale_decision(draws, specs[path], z, detail=detail)
                slot["counts"][status] = slot["counts"].get(status, 0) + 1
                slot["se_mode"] = str(detail.get("se_mode") or slot["se_mode"])
                if detail.get("mean_z") is not None:
                    slot["mean_z"] = float(detail["mean_z"])
                if detail.get("log_z") is not None:
                    slot["log_z"] = float(detail["log_z"])
                if status == "unevidenced" and not slot["example_unevidenced"]:
                    slot["example_unevidenced"] = evidence
                if status == "unevidenced" and detail.get("log_side") == "wide":
                    slot["wide_unevidenced"] += 1
                if status == "fail":
                    if detail.get("mean_fail"):
                        slot["components"]["mean"] += 1
                    if detail.get("log_fail") and detail.get("log_side") == "narrow":
                        slot["components"]["log_sd_narrow"] += 1
                    if detail.get("log_fail") and detail.get("log_side") == "wide":
                        slot["components"]["log_sd_wide"] += 1
                    if detail.get("quantile_fail"):
                        slot["components"]["quantile"] += 1
                if path == "wide_unevidenced" and scenario == "null":
                    exact_status, _exact_evidence, _exact_code = _mean_scale_decision(
                        draws, specs["reference_moment_not_production"], z
                    )
                    if status == "fail" and exact_status != "fail":
                        slot["screen_fail_exact_pass"] += 1
                if scenario == "null" and detail.get("mean_studentized") is not None:
                    slot["mean_studentized"].append(float(detail["mean_studentized"]))
                if scenario == "null" and detail.get("se_log") not in (None, 0) and detail.get("log_ratio") is not None:
                    slot["log_studentized"].append(float(detail["log_ratio"]) / float(detail["se_log"]))
    rows = []
    for path, wide_side, _reference, null_only in paths:
        scenarios = ("null",) if null_only else SCENARIOS
        for scenario in scenarios:
            slot = bucket[(path, scenario)]
            extra: dict[str, Any] = {
                "mean_z": slot["mean_z"],
                "log_z": slot["log_z"],
                "wide_unevidenced_count": int(slot["wide_unevidenced"]),
                "screen_fail_exact_pass": int(slot["screen_fail_exact_pass"]),
            }
            if scenario == "null":
                extra["studentized_mean"] = _dist_summary(slot["mean_studentized"])
                extra["studentized_log_sd"] = _dist_summary(slot["log_studentized"])
                if slot["example_unevidenced"]:
                    extra["example_unevidenced"] = slot["example_unevidenced"]
            rows.append(
                _row_from_counts(
                    kind=kind,
                    dependence=dependence,
                    shape=shape,
                    scenario=scenario,
                    n_rep=n_rep,
                    counts=slot["counts"],
                    components=slot["components"],
                    path=path,
                    se_mode=str(slot["se_mode"]),
                    wide_side=wide_side,
                    extra=extra,
                )
            )
    return {"rows": rows}


def _sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    path_order = {"wide_unevidenced": 0, "both_sides_fail": 1, "reference_moment_not_production": 2}
    scenario_order = {name: index for index, name in enumerate(SCENARIOS)}
    cell_order = {
        (kind, dependence, shape): index
        for index, (kind, dependence, shape) in enumerate(
            (kind, dependence, shape) for kind in DISTRIBUTIONS for dependence in DEPENDENCE for shape in SIZES
        )
    }

    def _key(row: Mapping[str, Any]) -> tuple[int, int, int]:
        return (
            path_order.get(str(row["path"]), 9),
            cell_order[(row["distribution"], row["dependence"], tuple(row["shape"]))],
            scenario_order.get(str(row["scenario"]), 9),
        )

    return sorted(rows, key=_key)


def _rejected_nulls(rows: list[dict[str, Any]]) -> int:
    return sum(1 for row in rows if row["scenario"] == "null" and row["endpoint_rejects"])


def run_calibration(n_rep: int = N_REP, *, logger: logging.Logger | None = None, workers: int | None = None) -> dict[str, Any]:
    """Science-fail operating characteristics at the written familywise alpha.

    Two production status rules are acceptance paths. The reference-moment
    rows are not. ``n_rep`` defaults to 400.
    """
    del logger
    z = _familywise_z()
    z_absolute = absolute_comparison_z(z)
    tail = float(stats.norm.sf(z))
    payloads = [
        {"kind": kind, "dependence": dependence, "shape": list(shape), "n_rep": n_rep, "z": z}
        for kind in DISTRIBUTIONS
        for dependence in DEPENDENCE
        for shape in SIZES
    ]
    if workers is None:
        workers = 1 if n_rep < 40 else min(4, len(payloads))
    if workers <= 1:
        blocks = [_evaluate_block(payload) for payload in payloads]
    else:
        import multiprocessing as mp

        context = mp.get_context("spawn")
        with context.Pool(processes=workers) as pool:
            blocks = pool.map(_evaluate_block, payloads)
    rows = _sort_rows([row for block in blocks for row in block["rows"]])
    wide_rows = [row for row in rows if row["path"] == "wide_unevidenced"]
    both_rows = [row for row in rows if row["path"] == "both_sides_fail"]
    reference_rows = [row for row in rows if row["path"] == "reference_moment_not_production"]
    t3 = _t3_block(n_rep, z)
    refit = refit_checks(n_rep)
    return {
        "design_id": DESIGN_ID,
        "replays_design_id": REPLAYS_DESIGN_ID,
        "seed": CALIBRATION_SEED,
        "n_rep": n_rep,
        "familywise_alpha": FAMILYWISE_ALPHA,
        "comparisons": COMPARISONS,
        "z_one_tail": z,
        "z_absolute_comparison": z_absolute,
        "one_comparison_tail": tail,
        "design": {
            "id": DESIGN_ID,
            "tol_sd": TOL_SD,
            "log_sd_tol": LOG_SD_TOL,
            "qdist_tol": QDIST_TOL,
            "clear_mean_shift_sd": CLEAR_MEAN_SHIFT_SD,
            "narrow_scale": NARROW_SCALE,
            "power_mean_shift_sd": POWER_MEAN_SHIFT_SD,
            "power_lower_floor": POWER_LOWER_FLOOR,
            "rho": RHO,
            "k": COMPARISONS,
            "z_supplied": "Φ^{-1}(1 - α/k), the value _grade_reference passes",
            "absolute_comparison": "Φ^{-1}(1 - α/(2k)) on the mean and on a scale block whose both sides fail",
            "narrow_science_fail": "supplied z, one tail, when wide_side is unevidenced",
            "quantile_z": "supplied z, unchanged; science.quantile_excess_allowance is not edited",
            "mean_se": "sd(scored draws) / (spec['sd'] * sqrt(mean ESS)); 1/sqrt(ESS) only when those sds are equal",
            "preserved_reference_sd_json": "c57411ad0c0961caaf880ffd2fde628867b5926d82ac6969623f8042e2f6406a",
            "historical_plugin_json": HISTORICAL_PLUGIN_JSON,
            "historical_plugin_validates_production_gates": False,
            "log_sd_se": "screen_class_kappa_9: sqrt(8)/(2 sqrt(ESS_u)) when κ is missing or the offset list has positive width",
            "single_law_se": "sqrt(kappa-1)/(2 sqrt(ESS_u)) on reference_fourth_moment only",
            "screen_class_kappa": 9.0,
            "acceptance": "a null cell fails when the Clopper-Pearson lower bound on status=fail exceeds α",
            "acceptance_nominal": FAMILYWISE_ALPHA,
            "nominal_is_the_bonferroni_ceiling_after_the_half_tail_split": True,
            "zero_failure_upper_95": clopper_pearson(0, n_rep)[1],
            "covers_numerically": "A1 and M1 at their k=3. H1's declared familywise k is 3 and uses the same wide-side rule. E1 uses it at k=2 with a wide tolerance and no quantile block. K1 uses both-sides fail at k=10. The 400 mean_se is 0; K1 stores a nonzero reference mean SE.",
            "does_not_cover": "positive production tolerances are wider than this zero-width stress test; this run does not refit those radii",
            "provisional_design": "zero-width both-sides fail compared with α, preserved and not regraded",
        },
        "marginal_checks": marginal_checks(),
        "wide_unevidenced": {
            "validates": "science-fail status for A1, and the same wide-side rule H1 and E1 use",
            "null_cells_rejected_at_alpha": _rejected_nulls(wide_rows),
            "null_cells": sum(1 for row in wide_rows if row["scenario"] == "null"),
            "power_cells_below_floor": sum(1 for row in wide_rows if row["power_below_floor"]),
            "rows": wide_rows,
        },
        "both_sides_fail": {
            "validates": "science-fail status for M1, and the same both-sides rule K1 uses",
            "null_cells_rejected_at_alpha": _rejected_nulls(both_rows),
            "null_cells": sum(1 for row in both_rows if row["scenario"] == "null"),
            "power_cells_below_floor": sum(1 for row in both_rows if row["power_below_floor"]),
            "rows": both_rows,
        },
        "reference_moment_control": {
            "validates_production_gates": False,
            "reason": "null replicates only, wide_unevidenced status, analytic κ of the synthetic family. Sealed gates do not carry κ.",
            "null_cells_rejected_at_alpha": _rejected_nulls(reference_rows),
            "rows": reference_rows,
        },
        "t3_fourth_moment": t3,
        "refit": refit,
        "depends_on_prompt_choices": False,
    }


def _sample_bank(
    kind: str,
    dependence: str,
    shape: tuple[int, int],
    target: Mapping[str, Any],
    n_rep: int,
) -> list[NDArray[np.floating[Any]]]:
    bank = []
    for index in range(n_rep):
        rng = np.random.default_rng(CALIBRATION_SEED + index + (0 if dependence == "iid" else 10_000) + (0 if kind == "normal" else 20_000) + shape[1])
        bank.append(_sample(rng, kind, dependence, shape, target))
    return bank


def _t3_block(n_rep: int, z: float) -> dict[str, Any]:
    """t3 is outside the fourth-moment claim. A pass would be a grader error."""
    spec = {
        "functional": "moment",
        "moments_finite": True,
        "fourth_moment_finite": False,
        "mean": 0.0,
        "sd": 1.0,
        "mean_se": 0.0,
        "tol_sd": 0.0,
        "code": "S-MECH",
        "scale": {"active": True, "log_sd_tol": 0.0, "log_sd_se": 0.0, "wide_side": "fail"},
    }
    passes = 0
    for index in range(n_rep):
        rng = np.random.default_rng(CALIBRATION_SEED + 50_000 + index)
        draws = stats.t.rvs(3, size=(4, 250), random_state=rng)
        status, _evidence, _code = _mean_scale_decision(draws, spec, z)
        if status == "pass":
            passes += 1
    raw = dict(spec)
    raw["moments_finite"] = False
    raw["fourth_moment_finite"] = True
    raw_status, raw_evidence, _code = _mean_scale_decision(np.exp(np.random.default_rng(0).normal(size=(4, 200))), raw, z)
    return {
        "passes": passes,
        "n": n_rep,
        "fourth_moment_finite": False,
        "raw_moment_of_flagged_infinite_tail": {"status": raw_status, "evidence": raw_evidence},
    }


def refit_checks(n_rep: int, *, logger: logging.Logger | None = None) -> dict[str, Any]:
    """False-rejection and power of the 1% familywise refit rule."""
    del logger
    from .geometry import stability_agrees

    rows = []
    for dependence in DEPENDENCE:
        for shift in (0.0, POWER_MEAN_SHIFT_SD):
            false_or_detect = 0
            for index in range(n_rep):
                rng = np.random.default_rng(CALIBRATION_SEED + 80_000 + index + int(1000 * shift) + (0 if dependence == "iid" else 5000))
                if dependence == "iid":
                    primary = rng.normal(size=(4, 400))
                    other = rng.normal(size=(4, 400)) + shift
                else:
                    primary = ar1_gaussian(rng, (4, 400), 0.0, 1.0, RHO)
                    other = ar1_gaussian(rng, (4, 400), shift, 1.0, RHO)
                agrees = stability_agrees({"beta": primary}, {"beta": other}, ["beta"])
                if shift == 0.0 and not agrees:
                    false_or_detect += 1
                if shift != 0.0 and not agrees:
                    false_or_detect += 1
            lower, upper = clopper_pearson(false_or_detect, n_rep)
            nominal = REFIT_ALPHA if shift == 0.0 else None
            rows.append(
                {
                    "dependence": dependence,
                    "shift_sd": shift,
                    "n": n_rep,
                    "events": false_or_detect,
                    "rate": false_or_detect / n_rep,
                    "clopper_pearson_95": [lower, upper],
                    "nominal": nominal,
                    "endpoint_rejects": endpoint_rejects(lower, REFIT_ALPHA) if shift == 0.0 else None,
                    "event": "false_rejection" if shift == 0.0 else "power_at_half_sd",
                }
            )
    return {"alpha": REFIT_ALPHA, "critical_value": "Phi^{-1}(1 - 0.005/k)", "rows": rows}


def main() -> None:
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description="Write grader calibration JSON.")
    parser.add_argument("--n-rep", type=int, default=N_REP)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()
    report = run_calibration(args.n_rep)
    text = json.dumps(report)
    if args.out:
        from pathlib import Path

        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
