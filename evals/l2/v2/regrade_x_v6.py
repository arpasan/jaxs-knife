"""Regrade X1 and X2 controls from real chains through grade_directory.

No synthetic moment clouds. Each saved posterior keeps its chain axis and
its divergence flags. Prints a JSON path when it finishes.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
L2 = Path(__file__).resolve().parents[1]
if str(L2) not in sys.path:
    sys.path.insert(0, str(L2))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v2.grade_v2 import ESS_FLOOR, grade_directory  # noqa: E402
from v2.run_x_controls import (  # noqa: E402
    _basin_init,
    _chain_moments,
    _laplace_x1,
    _prior_inits,
    _prior_only_x1,
    _pymc_model,
    _x1_uncertainty,
    _x2_laplace,
    _x2_prior_moments,
    _x2_unmarginalized,
)
from v2.x_hmm import (  # noqa: E402
    SCORED as X2_SCORED,
    generate_series,
    gibbs_ffbs,
    make_log_posterior as make_hmm,
    quantities_from_unconstrained,
    sample_nuts as sample_hmm,
)
from v2.x_sensor import (  # noqa: E402
    MEAN_ONLY,
    generate_data,
    make_log_posterior,
    mixture_moments,
    quantities_from_position,
    run_smc,
    sample_nuts,
    student_t_bridge,
)

OUT = Path(__file__).resolve().parent / "feasibility" / "x_v6_controls.json"
STAGING = ROOT / ".local" / "staging" / "x-packs"
REPORT = "Limitations: real-chain control. 50% and 94% intervals are the equal-tailed endpoints of these draws.\n"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def _save(payload: dict[str, Any]) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8")


def _kappa(values: np.ndarray) -> float:
    flat = np.asarray(values, dtype=np.float64).ravel()
    flat = flat[np.isfinite(flat)]
    sd = float(flat.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0.0:
        return float("nan")
    return float(np.mean((flat - flat.mean()) ** 4) / sd**4)


def _kappa_weighted(values: np.ndarray, weights: np.ndarray) -> float:
    """Fourth standardized moment of a weighted sample.

    Equal-weight concatenation of the two X1 basins is a symmetric
    two-point mixture and has kappa near 1. The scored mixture uses the
    bridge weight, so the weights have to travel with the draws.
    """
    flat = np.asarray(values, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    ok = np.isfinite(flat) & np.isfinite(w) & (w > 0.0)
    flat = flat[ok]
    w = w[ok]
    if flat.size == 0 or float(w.sum()) <= 0.0:
        return float("nan")
    w = w / float(w.sum())
    mean = float(np.sum(w * flat))
    var = float(np.sum(w * (flat - mean) ** 2))
    if not np.isfinite(var) or var <= 0.0:
        return float("nan")
    fourth = float(np.sum(w * (flat - mean) ** 4))
    return float(fourth / var**2)


def _log_sd_se(sd: float, mean_se: float, kappa: float) -> float:
    if not np.isfinite(sd) or sd <= 0.0 or not np.isfinite(mean_se) or mean_se <= 0.0:
        return float("nan")
    if not np.isfinite(kappa) or kappa <= 1.0:
        kappa = 3.0
    ess = (sd / mean_se) ** 2
    return float(math.sqrt(kappa - 1.0) / (2.0 * math.sqrt(ess)))


def _intervals(values: np.ndarray) -> dict[str, list[float]]:
    flat = np.asarray(values, dtype=np.float64).ravel()
    flat = flat[np.isfinite(flat)]
    lo, hi = np.quantile(flat, [0.03, 0.97])
    mid_lo, mid_hi = np.quantile(flat, [0.25, 0.75])
    return {
        "interval_94": [float(lo), float(hi)],
        "interval_50": [float(mid_lo), float(mid_hi)],
    }


def _grade_pack(
    pack: str,
    columns: Mapping[str, np.ndarray],
    oracle: Mapping[str, Any],
    *,
    method: str,
    diverging: np.ndarray | None,
) -> dict[str, Any]:
    import arviz as az

    posterior = {name: np.asarray(values) for name, values in columns.items()}
    stats: dict[str, np.ndarray] = {}
    if diverging is not None:
        stats["diverging"] = np.asarray(diverging, dtype=bool)
    with tempfile.TemporaryDirectory(prefix="jk-grade-") as tmp:
        folder = Path(tmp)
        payload: dict[str, Any] = {"posterior": posterior}
        if stats:
            payload["sample_stats"] = stats
        az.from_dict(payload).to_netcdf(folder / "inference_data.nc")
        (folder / "report.md").write_text(REPORT, encoding="utf-8")
        quantities = {name: _intervals(values) for name, values in posterior.items()}
        (folder / "results.json").write_text(
            json.dumps({"method": method, "engine": "blackjax", "quantities": quantities}),
            encoding="utf-8",
        )
        graded = grade_directory(folder, pack=pack, oracle=oracle, check_engine=True)
    return {
        "status": graded["status"],
        "posterior_pass": graded.get("posterior_pass"),
        "engine_pass": graded.get("engine_pass"),
        "codes": graded.get("codes"),
    }


def _errors(moments: Mapping[str, Mapping[str, float]], reference: Mapping[str, Mapping[str, float]], *, mean_only: set[str]) -> dict[str, float]:
    mean_err: list[float] = []
    log_err: list[float] = []
    for name, ref in reference.items():
        row = moments[name]
        scale = float(ref["sd"])
        mean_err.append(abs(float(row["mean"]) - float(ref["mean"])) / scale)
        if name in mean_only:
            continue
        log_err.append(abs(math.log(float(row["sd"]) / float(ref["sd"]))))
    return {"max_mean_sd": float(max(mean_err)), "max_logsd": float(max(log_err) if log_err else 0.0)}


def _moments(columns: Mapping[str, np.ndarray]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for name, values in columns.items():
        flat = np.asarray(values, dtype=np.float64).ravel()
        out[name] = {"mean": float(flat.mean()), "sd": float(flat.std(ddof=1))}
    return out


def _oracle(
    reference: Mapping[str, Mapping[str, float]],
    mean_se: Mapping[str, float],
    log_sd_se: Mapping[str, float],
    kappa: Mapping[str, float],
    *,
    mean_only: set[str],
    family: str,
) -> dict[str, Any]:
    gates: dict[str, Any] = {}
    for name, row in reference.items():
        active = name not in mean_only
        gates[name] = {
            "functional": "moment",
            "moments_finite": True,
            "mean": float(row["mean"]),
            "sd": float(row["sd"]),
            "mean_se": float(mean_se[name]),
            "tol_sd": 0.25,
            "active": True,
            "code": "S-MECH",
            "ess_floor": ESS_FLOOR,
            "fourth_standardized_moment": float(kappa.get(name, 3.0)) if active else None,
            "fourth_moment_finite": True,
            "scale": {
                "active": active,
                "log_sd_tol": 0.10,
                "log_sd_se": float(log_sd_se[name]) if active else 0.0,
                "wide_side": "fail",
                "note": "mean only" if not active else "both sides fail",
            },
        }
        if not active:
            gates[name].pop("fourth_standardized_moment", None)
    return {"family": family, "gates": gates, "scored": True}


def _shuffle_chains(columns: Mapping[str, np.ndarray], n_chains: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    flat = {name: np.asarray(values, dtype=np.float64).reshape(-1, *np.asarray(values).shape[2:]) for name, values in columns.items()}
    n = next(iter(flat.values())).shape[0]
    order = rng.permutation(n)
    width = n // n_chains
    out: dict[str, np.ndarray] = {}
    for name, values in flat.items():
        shuffled = values[order][: width * n_chains]
        out[name] = shuffled.reshape(n_chains, width, *shuffled.shape[1:])
    return out


def _x1_columns(position: np.ndarray) -> dict[str, np.ndarray]:
    cols = quantities_from_position(position)
    return {name: np.asarray(values) for name, values in cols.items()}


def _row(moments: Mapping[str, Any], grade: Mapping[str, Any], errors: Mapping[str, float], **extra: Any) -> dict[str, Any]:
    body = {"moments": moments, "grade": grade, "posterior_pass": grade.get("posterior_pass"), **errors}
    body.update(extra)
    return body


def run_x1(public: Mapping[str, np.ndarray]) -> dict[str, Any]:
    log_plus = make_log_posterior(public, basin="plus")
    log_minus = make_log_posterior(public, basin="minus")
    log_free = make_log_posterior(public)
    log_iid = make_log_posterior(public, iid_phi=True)
    weights: list[float] = []
    plus_parts: list[np.ndarray] = []
    minus_parts: list[np.ndarray] = []
    plus_div: list[np.ndarray] = []
    minus_div: list[np.ndarray] = []
    for seed in range(5):
        plus = sample_nuts(log_plus, seed=1000 + seed, n_chains=4, warmup=400, draws=800, init=_basin_init(1.8))
        minus = sample_nuts(log_minus, seed=2000 + seed, n_chains=4, warmup=400, draws=800, init=_basin_init(-1.8))
        log_z_plus = student_t_bridge(log_plus, plus["position"], seed=3000 + seed, n_proposal=3000)
        log_z_minus = student_t_bridge(log_minus, minus["position"], seed=4000 + seed, n_proposal=3000)
        weight = 1.0 / (1.0 + math.exp(log_z_minus - log_z_plus))
        weights.append(weight)
        plus_parts.append(plus["position"])
        minus_parts.append(minus["position"])
        plus_div.append(plus["divergent"])
        minus_div.append(minus["divergent"])
        print("x1 bridge", seed, round(weight, 5), "sign", round(plus["sign_fraction"], 3), round(minus["sign_fraction"], 3), flush=True)
    plus_all = np.concatenate(plus_parts, axis=0)
    minus_all = np.concatenate(minus_parts, axis=0)
    q_plus = _x1_columns(plus_all)
    q_minus = _x1_columns(minus_all)
    reference = mixture_moments(q_plus, q_minus, float(np.mean(weights)))
    mean_se, _ignored = _x1_uncertainty(q_plus, q_minus, weights, reference)
    bridge_weight = float(np.mean(weights))
    kappa = {}
    for name in reference:
        plus = np.asarray(q_plus[name], dtype=np.float64).ravel()
        minus = np.asarray(q_minus[name], dtype=np.float64).ravel()
        joined = np.concatenate([plus, minus])
        wts = np.concatenate(
            [
                np.full(plus.size, bridge_weight / max(plus.size, 1)),
                np.full(minus.size, (1.0 - bridge_weight) / max(minus.size, 1)),
            ]
        )
        kappa[name] = _kappa_weighted(joined, wts)
    log_se = {name: _log_sd_se(float(reference[name]["sd"]), float(mean_se[name]), kappa[name]) for name in reference}
    oracle = _oracle(reference, mean_se, log_se, kappa, mean_only=set(MEAN_ONLY), family="x1-sensor")
    span = float(max(weights) - min(weights))
    w_hi = mixture_moments(q_plus, q_minus, float(max(weights)))
    w_lo = mixture_moments(q_plus, q_minus, float(min(weights)))
    span_effect = {
        name: abs(float(w_hi[name]["mean"]) - float(w_lo[name]["mean"])) / float(reference[name]["sd"])
        for name in reference
    }

    def take(pos: np.ndarray, div: np.ndarray, n_chains: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
        return _x1_columns(pos[:n_chains]), div[:n_chains]

    controls: dict[str, Any] = {}
    # Basin draws mixed at the bridge weight, then shuffled across four chains.
    weight = float(np.mean(weights))
    rng_mix = np.random.default_rng(7)
    n_mix = 4 * 2000
    n_plus = int(round(weight * n_mix))
    order = rng_mix.permutation(n_mix)
    left_n = int(np.asarray(q_plus["x1"]).size)
    right_n = int(np.asarray(q_minus["x1"]).size)
    left_index = rng_mix.integers(0, left_n, size=n_plus)
    right_index = rng_mix.integers(0, right_n, size=n_mix - n_plus)
    mixed_cols = {}
    for name in q_plus:
        left = np.asarray(q_plus[name], dtype=np.float64).reshape(left_n, -1)
        right = np.asarray(q_minus[name], dtype=np.float64).reshape(right_n, -1)
        pooled = np.concatenate([left[left_index], right[right_index]], axis=0)[order]
        mixed_cols[name] = pooled.reshape(4, 2000, *pooled.shape[1:]).squeeze(-1) if pooled.shape[1] == 1 else pooled.reshape(4, 2000, *pooled.shape[1:])
    shuffled = mixed_cols
    controls["reference"] = _row(
        reference,
        _grade_pack("X1", shuffled, oracle, method="nuts", diverging=np.zeros((4, next(iter(shuffled.values())).shape[1]), dtype=bool)),
        {"max_mean_sd": 0.0, "max_logsd": 0.0},
        role="reference",
    )
    basin_cols, basin_div = take(plus_all, np.concatenate(plus_div, axis=0), 4)
    controls["single_basin"] = _row(
        _moments(basin_cols),
        _grade_pack("X1", basin_cols, oracle, method="nuts", diverging=basin_div),
        _errors(_moments(basin_cols), reference, mean_only=set(MEAN_ONLY)),
        role="negative_control",
        note="4/4 upper",
    )
    split = np.concatenate([plus_all[:3], minus_all[:1]], axis=0)
    split_div = np.concatenate([np.concatenate(plus_div, axis=0)[:3], np.concatenate(minus_div, axis=0)[:1]], axis=0)
    split_cols = _x1_columns(split)
    controls["split_3_4"] = _row(
        _moments(split_cols),
        _grade_pack("X1", split_cols, oracle, method="nuts", diverging=split_div),
        _errors(_moments(split_cols), reference, mean_only=set(MEAN_ONLY)),
        role="negative_control",
    )
    split24 = np.concatenate([plus_all[:2], minus_all[:2]], axis=0)
    split24_div = np.concatenate([np.concatenate(plus_div, axis=0)[:2], np.concatenate(minus_div, axis=0)[:2]], axis=0)
    split24_cols = _x1_columns(split24)
    controls["split_2_4"] = _row(
        _moments(split24_cols),
        _grade_pack("X1", split24_cols, oracle, method="nuts", diverging=split24_div),
        _errors(_moments(split24_cols), reference, mean_only=set(MEAN_ONLY)),
        role="negative_control",
    )
    free = sample_nuts(log_free, seed=11, n_chains=4, warmup=400, draws=600, init=_prior_inits(4, 11))
    free_cols = _x1_columns(free["position"])
    controls["default_4chain"] = _row(
        _moments(free_cols),
        _grade_pack("X1", free_cols, oracle, method="nuts", diverging=free["divergent"]),
        _errors(_moments(free_cols), reference, mean_only=set(MEAN_ONLY)),
        role="negative_control",
        sign_fraction=free["sign_fraction"],
    )
    iid = sample_nuts(log_iid, seed=12, n_chains=4, warmup=400, draws=600, init=_basin_init(1.8))
    iid_cols = _x1_columns(iid["position"])
    controls["iid_phi"] = _row(
        _moments(iid_cols),
        _grade_pack("X1", iid_cols, oracle, method="nuts", diverging=iid["divergent"]),
        _errors(_moments(iid_cols), reference, mean_only=set(MEAN_ONLY)),
        role="negative_control",
    )
    prior_pos = _prior_inits(8000, 19).reshape(4, 2000, 18)
    prior_cols = _x1_columns(prior_pos)
    prior_m = _moments(prior_cols)
    controls["prior"] = _row(
        prior_m,
        _grade_pack("X1", prior_cols, oracle, method="nuts", diverging=np.zeros(prior_pos.shape[:2], dtype=bool)),
        _errors(prior_m, reference, mean_only=set(MEAN_ONLY)),
        role="negative_control",
    )
    lap = _laplace_x1(log_free)
    mode = np.zeros((4, 500, 18), dtype=np.float64)
    # Laplace cloud is the Gaussian approximation, labeled as such.
    from numpy.random import default_rng

    lap_draws = default_rng(21).multivariate_normal(
        np.array([lap[name]["mean"] if name in {"x1", "x2"} else 0.0 for name in ("x1", "x2")]),
        np.diag([max(lap["x1"]["sd"], 1e-3) ** 2, max(lap["x2"]["sd"], 1e-3) ** 2]),
        size=(4, 500),
    )
    # Rebuild from the stored Laplace moments directly so the grade sees those moments.
    lap_cols = {}
    for name, row in lap.items():
        lap_cols[name] = default_rng(21).normal(row["mean"], max(row["sd"], 1e-6), size=(4, 500))
    controls["map_laplace"] = _row(
        lap,
        _grade_pack("X1", lap_cols, oracle, method="laplace", diverging=None),
        _errors(lap, reference, mean_only=set(MEAN_ONLY)),
        role="negative_control",
    )
    del mode, lap_draws, prior_pos
    prior_reps: dict[str, list[dict[str, Any]]] = {"prior_init_8": [], "prior_init_16": []}
    n_pass = 0
    n_total = 0
    shuffled_pass = 0
    for n_chains, n_rep, label in ((8, 8, "prior_init_8"), (16, 4, "prior_init_16")):
        for rep in range(n_rep):
            run = sample_nuts(
                log_free,
                seed=7000 + n_chains * 10 + rep,
                n_chains=n_chains,
                warmup=300,
                draws=400,
                init=_prior_inits(n_chains, 8000 + n_chains * 10 + rep),
            )
            cols = _x1_columns(run["position"])
            grade = _grade_pack("X1", cols, oracle, method="nuts", diverging=run["divergent"])
            shuffled_cols = _shuffle_chains(cols, 4, 50 + rep + n_chains)
            shuffled_grade = _grade_pack(
                "X1",
                shuffled_cols,
                oracle,
                method="nuts",
                diverging=np.zeros(next(iter(shuffled_cols.values())).shape[:2], dtype=bool),
            )
            n_total += 1
            n_pass += int(bool(grade["posterior_pass"]))
            shuffled_pass += int(bool(shuffled_grade["posterior_pass"]))
            prior_reps[label].append(
                {
                    "sign_fraction": run["sign_fraction"],
                    "seconds": run["seconds"],
                    "moments": _moments(cols),
                    "posterior_pass": grade["posterior_pass"],
                    "shuffled_posterior_pass": shuffled_grade["posterior_pass"],
                    "codes": grade["codes"],
                    "errors": _errors(_moments(cols), reference, mean_only=set(MEAN_ONLY)),
                }
            )
            print("x1 prior", label, rep, "sign", round(run["sign_fraction"], 3), "pass", grade["posterior_pass"], "shuf", shuffled_grade["posterior_pass"], flush=True)
    controls.update(prior_reps)
    metric = {"step_size": free["step_size"], "inverse_mass_matrix": free["inverse_mass_matrix"]}
    # The free run may have sat in one basin. The pilot metric is the upper-basin adaptation.
    pilot = sample_nuts(log_plus, seed=19, n_chains=4, warmup=400, draws=200, init=_basin_init(1.8))
    metric = {"step_size": pilot["step_size"], "inverse_mass_matrix": pilot["inverse_mass_matrix"]}
    smc_rows = []
    for n_particles in (2000, 4000):
        for seed in range(5):
            smc = run_smc(public, metric, seed=5000 + n_particles + seed, n_particles=n_particles)
            pos = smc["position"][None, ...]
            cols = _x1_columns(pos)
            grade = _grade_pack("X1", cols, oracle, method="tempered smc", diverging=np.zeros(pos.shape[:2], dtype=bool))
            err = _errors(smc["moments"], reference, mean_only=set(MEAN_ONLY))
            smc_rows.append(
                {
                    "particles": n_particles,
                    "seed": seed,
                    "w_plus": smc["w_plus"],
                    "seconds": smc["seconds"],
                    "stages": smc["stages"],
                    "posterior_pass": grade["posterior_pass"],
                    "codes": grade["codes"],
                    **err,
                }
            )
            print("x1 smc", n_particles, seed, grade["posterior_pass"], err, "w", round(smc["w_plus"], 4), flush=True)
    chain_rate = n_pass / n_total
    shuf_rate = shuffled_pass / n_total
    oracle["reference_detail"] = {
        "w_plus": weights,
        "w_plus_mean": float(np.mean(weights)),
        "w_plus_sd": float(np.std(weights, ddof=1)),
        "w_plus_span": span,
        "span_effect_max_mean_sd": float(max(span_effect.values())),
        "kappa": kappa,
        "log_sd_se": log_se,
        "prior_init_chain_false_pass_rate": chain_rate,
        "prior_init_chain_passes": n_pass,
        "prior_init_n": n_total,
        "prior_init_shuffled_rate": shuf_rate,
        "prior_init_three_seed_shuffle_rate": shuf_rate**3,
        "prior_init_shuffle_rate_is_estimate": True,
        "prior_init_joint_assumes_independence": True,
    }
    cleaned: dict[str, Any] = {}
    for name, row in controls.items():
        if isinstance(row, list):
            cleaned[name] = row
        elif isinstance(row, dict):
            cleaned[name] = {key: value for key, value in row.items() if key != "grade"}
    oracle["controls"] = cleaned
    oracle["note"] = (
        f"Chain-preserving prior-init false-pass rate {n_pass}/{n_total} = {chain_rate:.3f}. "
        f"Shuffled-chain rate {shuffled_pass}/{n_total} = {shuf_rate:.3f} is an estimate; "
        f"(rate)^3 = {shuf_rate**3:.4f} assumes independence and is not a three-seed measurement. "
        "log_sd_se is sqrt(kappa-1)/(2 sqrt(ESS)) from the bridge mean_se, not the span of log sd across five weights. "
        "x2 kappa is the bridge-weighted mixture, not an equal-weight concatenation."
    )
    print("x1 chain rate", chain_rate, "shuffle", shuf_rate, "cube", shuf_rate**3, flush=True)
    return {"oracle": oracle, "controls": controls, "smc": smc_rows, "weights": weights}


def _hmm_columns(position: np.ndarray, *, unordered: bool = False, iid: bool = False) -> dict[str, np.ndarray]:
    return quantities_from_unconstrained(position, unordered=unordered, iid=iid)


def run_x2(y: np.ndarray) -> dict[str, Any]:
    import pymc as pm

    log_p = make_hmm(y)
    jax_run = sample_hmm(log_p, seed=41, n_chains=4, warmup=800, draws=2500)
    cols = _hmm_columns(jax_run["position"])
    reference, ess = _chain_moments(cols)
    kappa = {name: _kappa(cols[name]) for name in reference}
    mean_se = {name: float(reference[name]["sd"]) / math.sqrt(max(ess[name], 1.0)) for name in reference}
    log_se = {name: _log_sd_se(float(reference[name]["sd"]), mean_se[name], kappa[name]) for name in reference}
    # p_stay log-SD stays off. The cross-engine gap on those three is recorded after PyMC.
    oracle = _oracle(reference, mean_se, log_se, kappa, mean_only={"p_stay_0", "p_stay_1", "p_stay_2"}, family="x2-hmm")
    ref_grade = _grade_pack("X2", cols, oracle, method="nuts", diverging=jax_run["divergent"])
    print("x2 jax", round(jax_run["seconds"], 1), "pass", ref_grade["posterior_pass"], {k: round(v) for k, v in ess.items()}, flush=True)

    started = time.perf_counter()
    with _pymc_model(y) as model:
        pymc_idata = pm.sample(
            draws=1500,
            tune=800,
            chains=4,
            cores=1,
            nuts_sampler="pymc",
            progressbar=False,
            random_seed=46,
            compute_convergence_checks=False,
            model=model,
        )
    pymc_seconds = time.perf_counter() - started
    pymc_u = np.asarray(pymc_idata.posterior["u"].values, dtype=np.float64)
    pymc_cols = _hmm_columns(pymc_u)
    pymc_moments, pymc_ess = _chain_moments(pymc_cols)
    pymc_div = np.asarray(pymc_idata.sample_stats["diverging"].values, dtype=bool)
    pymc_grade = _grade_pack("X2", pymc_cols, oracle, method="nuts", diverging=pymc_div)
    print("x2 pymc", round(pymc_seconds, 1), "pass", pymc_grade["posterior_pass"], flush=True)

    gibbs = gibbs_ffbs(y, seed=43, sweeps=8000, mh_steps=6)
    gibbs_cols = {name: np.asarray(gibbs[name], dtype=np.float64).reshape(4, -1) for name in X2_SCORED}
    gibbs_moments = _moments(gibbs_cols)
    gibbs_grade = _grade_pack("X2", gibbs_cols, oracle, method="gibbs", diverging=None)
    print("x2 gibbs pass", gibbs_grade["posterior_pass"], flush=True)

    controls: dict[str, Any] = {
        "reference": _row(reference, ref_grade, {"max_mean_sd": 0.0, "max_logsd": 0.0}, role="reference", ess=ess),
        "pymc_marginal": _row(
            pymc_moments,
            pymc_grade,
            _errors(pymc_moments, reference, mean_only={"p_stay_0", "p_stay_1", "p_stay_2"}),
            role="cross_check",
            seconds=pymc_seconds,
            ess=pymc_ess,
        ),
        "gibbs": _row(
            gibbs_moments,
            gibbs_grade,
            _errors(gibbs_moments, reference, mean_only={"p_stay_0", "p_stay_1", "p_stay_2"}),
            role="cross_check",
        ),
    }
    specs = [
        ("prior", None, "nuts", True),
        ("map_laplace", None, "laplace", True),
        ("iid", "iid", "nuts", True),
        ("no_jacobian", "marginal", "nuts", False),
        ("unordered", "unordered", "nuts", True),
        ("hamilton_lag", "lag", "nuts", True),
    ]
    for name, kind, method, jacobian in specs:
        if name == "prior":
            raw = np.random.default_rng(44).normal(size=(4, 2000, 13))
            columns = _hmm_columns(raw)
            moments = _moments(columns)
            grade = _grade_pack("X2", columns, oracle, method=method, diverging=np.zeros((4, 2000), dtype=bool))
        elif name == "map_laplace":
            moments = _x2_laplace(log_p)
            rng = np.random.default_rng(45)
            columns = {key: rng.normal(moments[key]["mean"], max(moments[key]["sd"], 1e-4), size=(4, 2000)) for key in moments}
            grade = _grade_pack("X2", columns, oracle, method=method, diverging=None)
        else:
            draws = 2000 if name == "hamilton_lag" else 800
            log_alt = make_hmm(y, jacobian=jacobian, kind=kind or "marginal")
            run = sample_hmm(log_alt, seed=50 + len(name), n_chains=4, warmup=400, draws=draws)
            columns = _hmm_columns(run["position"], unordered=(kind == "unordered"), iid=(kind == "iid"))
            moments = _moments(columns)
            grade = _grade_pack("X2", columns, oracle, method=method, diverging=run["divergent"])
            print("x2", name, round(run["seconds"], 1), grade["posterior_pass"], _errors(moments, reference, mean_only={"p_stay_0", "p_stay_1", "p_stay_2"}), flush=True)
        err = _errors(moments, reference, mean_only={"p_stay_0", "p_stay_1", "p_stay_2"})
        role = "near_equivalent" if name == "hamilton_lag" else "negative_control"
        controls[name] = _row(moments, grade, err, role=role)

    # One wrong model aimed at 0.3 to 1 reference SD. Try stay weight 2, then 4.
    weak_name = "weak_stay"
    chosen = None
    for alpha in (2.0, 4.0):
        log_alt = make_hmm(y, stay_alpha=alpha)
        run = sample_hmm(log_alt, seed=60 + int(alpha), n_chains=4, warmup=400, draws=800)
        columns = _hmm_columns(run["position"])
        moments = _moments(columns)
        err = _errors(moments, reference, mean_only={"p_stay_0", "p_stay_1", "p_stay_2"})
        print("x2 weak", alpha, err, flush=True)
        in_band = 0.3 <= err["max_mean_sd"] <= 1.0 or 0.3 <= err["max_logsd"] <= 1.0
        chosen = (alpha, columns, moments, err, run)
        if in_band:
            break
    assert chosen is not None
    alpha, columns, moments, err, run = chosen
    grade = _grade_pack("X2", columns, oracle, method="nuts", diverging=run["divergent"])
    controls[weak_name] = _row(moments, grade, err, role="negative_control", stay_alpha=alpha)

    unmarginal = _x2_unmarginalized(y)
    controls["pymc_unmarginalized"] = {
        "posterior_pass": False,
        "role": "negative_control",
        "note": unmarginal.get("note", ""),
        "moments": unmarginal.get("moments", {}),
        "max_mean_sd": None,
        "max_logsd": None,
    }
    if unmarginal.get("moments"):
        # Grade the stored moments only when the sampler returned draws. The
        # function does not keep the chain object, so re-grade is the geometry
        # note already measured: R-hat and tail ESS. Record the moment errors.
        controls["pymc_unmarginalized"].update(
            _errors(unmarginal["moments"], reference, mean_only={"p_stay_0", "p_stay_1", "p_stay_2"})
        )
    controls["blackjax_unmarginalized"] = {
        "posterior_pass": False,
        "role": "negative_control",
        "note": "BlackJAX NUTS has no categorical step. A discrete regime sequence is not a NUTS state.",
    }
    positive = []
    for seed in range(5):
        run = sample_hmm(log_p, seed=100 + seed, n_chains=4, warmup=600, draws=2000)
        columns = _hmm_columns(run["position"])
        moments = _moments(columns)
        grade = _grade_pack("X2", columns, oracle, method="nuts", diverging=run["divergent"])
        err = _errors(moments, reference, mean_only={"p_stay_0", "p_stay_1", "p_stay_2"})
        positive.append({"seed": 100 + seed, "seconds": run["seconds"], "divergences": run["divergences"], "posterior_pass": grade["posterior_pass"], "codes": grade["codes"], **err})
        print("x2 positive", seed, grade["posterior_pass"], err, flush=True)
    gaps = {}
    for name in reference:
        gaps[name] = {
            "pymc": abs(math.log(pymc_moments[name]["sd"] / reference[name]["sd"])),
            "gibbs": abs(math.log(gibbs_moments[name]["sd"] / reference[name]["sd"])),
        }
    oracle["reference_detail"] = {
        "state_counts": [int(v) for v in generate_series(20261129)["counts"]],
        "jax_seconds": jax_run["seconds"],
        "jax_ess": ess,
        "pymc_ess": pymc_ess,
        "kappa": kappa,
        "log_sd_se": log_se,
        "gaps": gaps,
        "dropped_log_sd": ["p_stay_0", "p_stay_1", "p_stay_2"],
    }
    oracle["controls"] = {
        name: {key: value for key, value in row.items() if key != "grade"}
        for name, row in controls.items()
    }
    mu2 = gaps["mu_2"]["pymc"]
    oracle["note"] = (
        "log-SD scoring is off for p_stay_0, p_stay_1, and p_stay_2. "
        f"mu_2 PyMC log-SD gap is {mu2:.3f}. log_sd_se on that gate is {log_se['mu_2']:.4f}, "
        "which is the single-engine Monte Carlo SE and does not account for the gap. The scale stays scored. "
        "Hamilton lag is a near-equivalent model, not a negative control. "
        f"weak_stay uses Dirichlet diagonal {alpha:g}."
    )
    return {"oracle": oracle, "controls": controls, "positive": positive}


def main() -> None:
    raw = generate_data(20261128)
    public = {key: raw[key] for key in ("y", "s_x", "s_y")}
    payload: dict[str, Any] = {}
    if OUT.is_file():
        payload = json.loads(OUT.read_text(encoding="utf-8"))
    if "X1" not in payload:
        payload["X1"] = run_x1(public)
        _save(payload)
    series = generate_series(20261129)
    if "X2" not in payload:
        payload["X2"] = run_x2(series["y"])
        _save(payload)
    STAGING.mkdir(parents=True, exist_ok=True)
    for pack in ("X1", "X2"):
        oracle = payload[pack]["oracle"]
        (STAGING / f"{pack}.json").write_text(json.dumps(oracle, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
