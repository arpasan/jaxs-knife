"""Measure X1 and X2 references and every required control.

This is not a scored solver arm. It writes the shipped data, the staged
oracles, and evals/l2/v2/feasibility/x_v5_controls.json.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PACKS = ROOT / "evals" / "l2" / "packs"
STAGING = ROOT / ".local" / "staging" / "x-packs"
OUT = ROOT / "evals" / "l2" / "v2" / "feasibility" / "x_v5_controls.json"


def _ess(draws: np.ndarray) -> float:
    import arviz as az

    arr = np.asarray(draws, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return float(az.ess(arr, method="mean"))


def _cloud(folder: Path, moments: Mapping[str, Mapping[str, float]]) -> None:
    import arviz as az

    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(8)
    posterior = {
        name: rng.normal(float(row["mean"]), max(float(row["sd"]), 1e-6), size=(4, 2000))
        for name, row in moments.items()
    }
    az.from_dict(
        {"posterior": posterior, "sample_stats": {"diverging": np.zeros((4, 2000), dtype=bool)}}
    ).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text(
        "Limitations: the prior is a choice. 50% and 94% intervals are in results.json.\n",
        encoding="utf-8",
    )
    quantities = {}
    for name, draws in posterior.items():
        flat = draws.ravel()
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


def _grade(pack: str, moments: Mapping[str, Mapping[str, float]], oracle: Mapping[str, Any]) -> dict[str, Any]:
    import sys
    import tempfile

    l2 = Path(__file__).resolve().parents[1]
    if str(l2) not in sys.path:
        sys.path.insert(0, str(l2))
    from v2.grade_v2 import grade_directory

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / pack
        _cloud(folder, moments)
        graded = grade_directory(folder, pack=pack, oracle=oracle)
    return {
        "status": graded["status"],
        "posterior_pass": graded.get("posterior_pass"),
        "engine_pass": graded.get("engine_pass"),
        "codes": graded["codes"],
    }


def _errors(moments: Mapping[str, Mapping[str, float]], reference: Mapping[str, Mapping[str, float]], *, mean_only: set[str]) -> dict[str, float]:
    mean_err = []
    logsd_err = []
    for name, ref in reference.items():
        got = moments[name]
        mean_err.append(abs(float(got["mean"]) - float(ref["mean"])) / float(ref["sd"]))
        if name in mean_only:
            continue
        logsd_err.append(abs(math.log(float(got["sd"]) / float(ref["sd"]))))
    return {"max_mean_sd": float(max(mean_err)), "max_logsd": float(max(logsd_err) if logsd_err else 0.0)}


def _save(payload: dict[str, Any]) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_x1() -> dict[str, Any]:
    from evals.l2.v2.x_sensor import (
        DIM,
        MEAN_ONLY,
        SCORED,
        generate_data,
        make_log_posterior,
        mixture_moments,
        quantities_from_position,
        run_smc,
        sample_nuts,
        student_t_bridge,
    )

    raw = generate_data()
    public = {key: raw[key] for key in ("y", "s_x", "s_y")}
    pack_dir = PACKS / "X1"
    pack_dir.mkdir(parents=True, exist_ok=True)
    np.savez(pack_dir / "data.npz", **public)
    log_plus = make_log_posterior(public, basin="plus")
    log_minus = make_log_posterior(public, basin="minus")
    log_free = make_log_posterior(public, basin=None)
    log_iid = make_log_posterior(public, basin=None, iid_phi=True)
    weights: list[float] = []
    plus_pos = []
    minus_pos = []
    bridge_rows = []
    for seed in range(5):
        started = time.perf_counter()
        plus = sample_nuts(log_plus, seed=1000 + seed, n_chains=4, warmup=400, draws=800, init=_basin_init(1.8))
        minus = sample_nuts(log_minus, seed=2000 + seed, n_chains=4, warmup=400, draws=800, init=_basin_init(-1.8))
        log_z_plus = student_t_bridge(log_plus, plus["position"], seed=3000 + seed, n_proposal=3000)
        log_z_minus = student_t_bridge(log_minus, minus["position"], seed=4000 + seed, n_proposal=3000)
        weight = 1.0 / (1.0 + math.exp(log_z_minus - log_z_plus))
        weights.append(float(weight))
        plus_pos.append(plus["position"])
        minus_pos.append(minus["position"])
        bridge_rows.append(
            {
                "seed": seed,
                "w_plus": float(weight),
                "log_z_plus": log_z_plus,
                "log_z_minus": log_z_minus,
                "plus_sign": plus["sign_fraction"],
                "minus_sign": minus["sign_fraction"],
                "plus_divergences": plus["divergences"],
                "minus_divergences": minus["divergences"],
                "seconds": time.perf_counter() - started,
            }
        )
        print("x1 bridge", seed, "w", round(weight, 5), "sec", round(bridge_rows[-1]["seconds"], 1), flush=True)
    plus_all = np.concatenate(plus_pos, axis=0)
    minus_all = np.concatenate(minus_pos, axis=0)
    q_plus = quantities_from_position(plus_all)
    q_minus = quantities_from_position(minus_all)
    w_mean = float(np.mean(weights))
    reference = mixture_moments(q_plus, q_minus, w_mean)
    span = float(max(weights) - min(weights))
    edge = {}
    for edge_w in (min(weights), max(weights)):
        edge[edge_w] = mixture_moments(q_plus, q_minus, edge_w)
    span_effect = {}
    for name in SCORED:
        shift = abs(edge[min(weights)][name]["mean"] - edge[max(weights)][name]["mean"]) / reference[name]["sd"]
        logsd = abs(math.log(edge[min(weights)][name]["sd"] / edge[max(weights)][name]["sd"]))
        span_effect[name] = {"mean_sd": float(shift), "logsd": float(logsd)}
    mean_se, log_sd_se = _x1_uncertainty(q_plus, q_minus, weights, reference)
    # Pilot metric from the upper-basin cloud.
    flat = plus_all.reshape(-1, DIM)
    metric = {"inverse_mass_matrix": np.maximum(flat.var(axis=0), 1e-4), "step_size": 0.08}
    smc_rows = []
    for n_particles in (2000, 4000):
        for seed in range(5):
            smc = run_smc(public, metric, seed=5000 + n_particles + seed, n_particles=n_particles)
            err = _errors(smc["moments"], reference, mean_only=set(MEAN_ONLY))
            smc_rows.append({"particles": n_particles, "seed": seed, "w_plus": smc["w_plus"], "seconds": smc["seconds"], "stages": smc["stages"], "moments": smc["moments"], **err})
            print("x1 smc", n_particles, seed, err, "w", round(smc["w_plus"], 4), "s", round(smc["seconds"], 2), flush=True)
    controls = _x1_controls(public, log_free, log_iid, plus_all, minus_all, reference, q_plus, q_minus)
    oracle = _oracle("X1", reference, mean_se, log_sd_se, mean_only=set(MEAN_ONLY), family="sensor localization")
    oracle["reference_detail"] = {
        "w_plus": weights,
        "w_plus_mean": w_mean,
        "w_plus_sd": float(np.std(weights, ddof=1)),
        "w_plus_span": span,
        "span_effect": span_effect,
        "bridges": bridge_rows,
    }
    _save({"X1_partial": _jsonable({"oracle": oracle, "smc": smc_rows, "controls": controls})})
    graded = {name: {**row, "grade": _grade("X1", row["moments"], oracle)} for name, row in _named_moments(reference, controls).items()}
    for label in ("prior_init_8", "prior_init_16"):
        for rep in controls[label]:
            rep["grade"] = _grade("X1", rep["moments"], oracle)
            rep["errors"] = _errors(rep["moments"], reference, mean_only=set(MEAN_ONLY))
    for row in smc_rows:
        row["grade"] = _grade("X1", row["moments"], oracle)
    return {"oracle": oracle, "graded": graded, "smc": smc_rows, "controls": controls}


def _basin_init(x2: float) -> np.ndarray:
    init = np.zeros(18, dtype=np.float64)
    init[0] = 0.4
    init[1] = x2
    return init


def _x1_uncertainty(q_plus: Mapping[str, np.ndarray], q_minus: Mapping[str, np.ndarray], weights: list[float], reference: Mapping[str, Mapping[str, float]]) -> tuple[dict[str, float], dict[str, float]]:
    from evals.l2.v2.x_sensor import mixture_moments

    w = float(np.mean(weights))
    se_w = float(np.std(weights, ddof=1) / math.sqrt(len(weights)))
    mean_se: dict[str, float] = {}
    log_sd_se: dict[str, float] = {}
    per_w = [mixture_moments(q_plus, q_minus, weight) for weight in weights]
    for name in reference:
        a = np.asarray(q_plus[name], dtype=np.float64)
        b = np.asarray(q_minus[name], dtype=np.float64)
        ess_a = max(_ess(a.reshape(a.shape[0], -1) if a.ndim > 1 else a), 1.0)
        ess_b = max(_ess(b.reshape(b.shape[0], -1) if b.ndim > 1 else b), 1.0)
        # quantities_from_position keeps chain axes. Flatten ESS treats chains as one matrix when 2d.
        if a.ndim == 1:
            ess_a = max(_ess(a), 1.0)
            ess_b = max(_ess(b), 1.0)
        var = w**2 * float(np.var(a)) / ess_a + (1.0 - w) ** 2 * float(np.var(b)) / ess_b
        var += (float(np.mean(a)) - float(np.mean(b))) ** 2 * se_w**2
        mean_se[name] = float(math.sqrt(max(var, 0.0)))
        logs = [math.log(row[name]["sd"]) for row in per_w]
        log_sd_se[name] = float(np.std(logs, ddof=1) / math.sqrt(len(logs)))
    return mean_se, log_sd_se


def _prior_inits(n_chains: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos = np.zeros((n_chains, 18), dtype=np.float64)
    pos[:, 0] = rng.normal(0.0, 2.0, size=n_chains)
    pos[:, 1] = rng.normal(1.55, 2.0, size=n_chains)
    pos[:, 2] = rng.normal(0.0, 1.0, size=n_chains)
    for index in range(1, 16):
        pos[:, 2 + index] = 0.85 * np.tanh(pos[:, 1 + index]) + 0.18 * rng.normal(size=n_chains)
    return pos


def _moments_of(position: np.ndarray, *, iid_phi: bool = False) -> dict[str, dict[str, float]]:
    from evals.l2.v2.x_sensor import quantities_from_position

    cols = quantities_from_position(position)
    out = {}
    for name, values in cols.items():
        flat = np.asarray(values, dtype=np.float64).ravel()
        out[name] = {"mean": float(flat.mean()), "sd": float(flat.std(ddof=1))}
    return out


def _x1_controls(public: Mapping[str, np.ndarray], log_free: Callable[..., Any], log_iid: Callable[..., Any], plus_all: np.ndarray, minus_all: np.ndarray, reference: Mapping[str, Any], q_plus: Mapping[str, np.ndarray], q_minus: Mapping[str, np.ndarray]) -> dict[str, Any]:
    from evals.l2.v2.x_sensor import MEAN_ONLY, make_log_posterior, quantities_from_position, sample_nuts

    del q_plus, q_minus
    controls: dict[str, Any] = {}
    # Constructed chain splits from the basin clouds.
    def _take(pos: np.ndarray, n_chains: int) -> np.ndarray:
        return pos[:n_chains]

    controls["single_basin"] = {"moments": _moments_of(_take(plus_all, 4)), "note": "4/4 upper"}
    controls["split_3_4"] = {"moments": _moments_of(np.concatenate([_take(plus_all, 3), _take(minus_all, 1)], axis=0)), "note": "3 upper, 1 lower"}
    controls["split_2_4"] = {"moments": _moments_of(np.concatenate([_take(plus_all, 2), _take(minus_all, 2)], axis=0)), "note": "2 and 2"}
    free = sample_nuts(log_free, seed=11, n_chains=4, warmup=400, draws=600, init=_prior_inits(4, 11))
    controls["default_4chain"] = {"moments": _moments_of(free["position"]), "sign_fraction": free["sign_fraction"], "seconds": free["seconds"], "divergences": free["divergences"]}
    iid = sample_nuts(log_iid, seed=12, n_chains=4, warmup=400, draws=600, init=_basin_init(1.8))
    controls["iid_phi"] = {"moments": _moments_of(iid["position"]), "seconds": iid["seconds"]}
    controls["prior"] = {"moments": _prior_only_x1(public)}
    controls["map_laplace"] = {"moments": _laplace_x1(log_free)}
    chain_reps = []
    for n_chains, n_rep, label in ((8, 8, "prior_init_8"), (16, 4, "prior_init_16")):
        reps = []
        for rep in range(n_rep):
            draw = sample_nuts(
                log_free,
                seed=7000 + n_chains * 10 + rep,
                n_chains=n_chains,
                warmup=300,
                draws=400,
                init=_prior_inits(n_chains, 8000 + n_chains * 10 + rep),
            )
            moments = _moments_of(draw["position"])
            reps.append({"sign_fraction": draw["sign_fraction"], "seconds": draw["seconds"], "moments": moments, "divergences": draw["divergences"]})
            print(label, rep, "sign", round(draw["sign_fraction"], 3), flush=True)
        controls[label] = reps
    controls["errors_vs_reference"] = {
        name: _errors(row["moments"], reference, mean_only=set(MEAN_ONLY))
        for name, row in controls.items()
        if isinstance(row, dict) and "moments" in row
    }
    return controls


def _prior_only_x1(public: Mapping[str, np.ndarray]) -> dict[str, dict[str, float]]:
    from evals.l2.v2.x_sensor import quantities_from_position

    pos = _prior_inits(4000, 19)
    # Prior inits are one draw per chain. Reshape to a cloud.
    cols = quantities_from_position(pos)
    return {name: {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))} for name, values in cols.items()}


def _laplace_x1(log_free: Callable[..., Any]) -> dict[str, dict[str, float]]:
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize

    from evals.l2.v2.x_sensor import quantities_from_position

    jax.config.update("jax_enable_x64", True)
    log_p = jax.jit(log_free)
    grad = jax.jit(jax.grad(log_p))

    def objective(x: np.ndarray) -> float:
        return float(-log_p(jnp.asarray(x)))

    def jacobian(x: np.ndarray) -> np.ndarray:
        return -np.asarray(grad(jnp.asarray(x)), dtype=np.float64)

    start = _basin_init(1.8)
    fitted = minimize(objective, start, jac=jacobian, method="BFGS")
    mode = np.asarray(fitted.x, dtype=np.float64)
    hess = np.asarray(jax.hessian(log_p)(jnp.asarray(mode)), dtype=np.float64)
    cov = np.linalg.pinv(-hess)
    cov = 0.5 * (cov + cov.T)
    eig = np.linalg.eigvalsh(cov)
    if float(eig.min()) <= 1e-8:
        cov = cov + (1e-6 - float(min(eig.min(), 0.0))) * np.eye(cov.shape[0])
    draws = np.random.default_rng(21).multivariate_normal(mode, cov, size=4000)
    cols = quantities_from_position(draws)
    return {name: {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))} for name, values in cols.items()}


def _named_moments(reference: Mapping[str, Any], controls: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    named = {"reference": {"moments": reference}}
    for name, row in controls.items():
        if isinstance(row, dict) and "moments" in row:
            named[name] = row
    return named


def _oracle(pack: str, reference: Mapping[str, Mapping[str, float]], mean_se: Mapping[str, float], log_sd_se: Mapping[str, float], *, mean_only: set[str], family: str) -> dict[str, Any]:
    gates = {}
    for name, row in reference.items():
        active_scale = name not in mean_only
        gates[name] = {
            "functional": "moment",
            "moments_finite": True,
            "mean": float(row["mean"]),
            "sd": float(row["sd"]),
            "mean_se": float(mean_se[name]),
            "tol_sd": 0.25,
            "active": True,
            "code": "S-MECH",
            "scale": {
                "active": active_scale,
                "log_sd_tol": 0.10,
                "log_sd_se": float(log_sd_se[name]) if active_scale else 0.0,
                "wide_side": "fail",
                "note": "mean only" if not active_scale else "both sides fail",
            },
        }
    return {"family": family, "gates": gates, "scored": True}


def _grade_saved_x1(partial: Mapping[str, Any]) -> dict[str, Any]:
    """Grade an already measured X1 run. Does not draw again."""
    from evals.l2.v2.x_sensor import MEAN_ONLY

    oracle = partial["oracle"]
    reference = {
        name: {"mean": float(spec["mean"]), "sd": float(spec["sd"])}
        for name, spec in oracle["gates"].items()
    }
    controls = partial["controls"]
    graded = {
        name: {**row, "grade": _grade("X1", row["moments"], oracle)}
        for name, row in controls.items()
        if isinstance(row, dict) and "moments" in row
    }
    graded["reference"] = {"moments": reference, "grade": _grade("X1", reference, oracle)}
    for label in ("prior_init_8", "prior_init_16"):
        for rep in controls[label]:
            rep["grade"] = _grade("X1", rep["moments"], oracle)
            rep["errors"] = _errors(rep["moments"], reference, mean_only=set(MEAN_ONLY))
            print(label, "sign", round(rep["sign_fraction"], 3), rep["errors"], rep["grade"]["posterior_pass"], flush=True)
    for row in partial["smc"]:
        row["grade"] = _grade("X1", row["moments"], oracle)
    return {"oracle": oracle, "graded": graded, "smc": partial["smc"], "controls": controls}


def main() -> None:
    payload: dict[str, Any] = {}
    if OUT.is_file():
        payload = json.loads(OUT.read_text(encoding="utf-8"))
    if "X1" not in payload:
        if "X1_partial" in payload:
            print("grading saved X1", flush=True)
            x1 = _grade_saved_x1(payload["X1_partial"])
        else:
            print("running X1", flush=True)
            x1 = run_x1()
        payload["X1"] = _jsonable(x1)
        _save(payload)
        STAGING.mkdir(parents=True, exist_ok=True)
        (STAGING / "X1.json").write_text(json.dumps(_oracle_for_disk(x1), indent=2) + "\n", encoding="utf-8")
        print("X1 staged", flush=True)
    print("running X2", flush=True)
    x2 = run_x2()
    payload["X2"] = _jsonable(x2)
    _save(payload)
    (STAGING / "X2.json").write_text(json.dumps(_oracle_for_disk(x2), indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT, flush=True)


def _oracle_for_disk(result: Mapping[str, Any]) -> dict[str, Any]:
    oracle = dict(result["oracle"])
    oracle["controls"] = {}
    for name, row in result["graded"].items():
        if name == "reference":
            continue
        oracle["controls"][name] = {
            "moments": row["moments"],
            "grade_status": row["grade"]["status"],
            "posterior_pass": row["grade"]["posterior_pass"],
        }
    oracle["positive"] = result.get("smc") or result.get("positive")
    return oracle


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def run_x2() -> dict[str, Any]:
    from evals.l2.v2.x_hmm import (
        SCORED,
        forward_loglik,
        generate_series,
        gibbs_ffbs,
        make_log_posterior,
        quantities_from_unconstrained,
        sample_nuts,
    )

    series = generate_series()
    y = series["y"]
    pack_dir = PACKS / "X2"
    pack_dir.mkdir(parents=True, exist_ok=True)
    np.savez(pack_dir / "data.npz", y=y)
    _check_forward(y)
    log_p = make_log_posterior(y)
    jax_run = sample_nuts(log_p, seed=41, n_chains=4, warmup=800, draws=2500)
    print("x2 jax", round(jax_run["seconds"], 1), "div", jax_run["divergences"], flush=True)
    jax_q = quantities_from_unconstrained(jax_run["position"])
    jax_moments, jax_ess = _chain_moments(jax_q)
    pymc_moments, pymc_ess, pymc_seconds = _pymc_marginal(y)
    gibbs = gibbs_ffbs(y, seed=43, sweeps=8000, mh_steps=6)
    gibbs_moments = {name: {"mean": float(np.mean(gibbs[name][500:])), "sd": float(np.std(gibbs[name][500:], ddof=1))} for name in SCORED}
    gibbs_ess = {name: _ess(gibbs[name][500:]) for name in SCORED}
    reference = jax_moments
    # Cross-engine log-sd gaps. Drop log-sd scoring on a quantity only if the gap stays above 0.03.
    gaps = {}
    drop_scale: list[str] = []
    for name in SCORED:
        gap_pm = abs(math.log(pymc_moments[name]["sd"] / jax_moments[name]["sd"]))
        gap_g = abs(math.log(gibbs_moments[name]["sd"] / jax_moments[name]["sd"]))
        gaps[name] = {"pymc": float(gap_pm), "gibbs": float(gap_g), "jax_ess": jax_ess[name], "pymc_ess": pymc_ess[name], "gibbs_ess": gibbs_ess[name]}
        if name.startswith("p_stay_") and max(gap_pm, gap_g) > 0.03:
            drop_scale.append(name)
    mean_only = set(drop_scale)
    mean_se = {}
    log_sd_se = {}
    for name in SCORED:
        mean_se[name] = float(jax_moments[name]["sd"] / math.sqrt(max(jax_ess[name], 1.0)))
        logs = [math.log(jax_moments[name]["sd"]), math.log(pymc_moments[name]["sd"]), math.log(gibbs_moments[name]["sd"])]
        log_sd_se[name] = float(np.std(logs, ddof=1) / math.sqrt(len(logs)))
    oracle = _oracle("X2", reference, mean_se, log_sd_se, mean_only=mean_only, family="sticky switching AR(1)")
    oracle["reference_detail"] = {
        "state_counts": series["counts"].tolist(),
        "jax_seconds": jax_run["seconds"],
        "jax_divergences": jax_run["divergences"],
        "pymc_seconds": pymc_seconds,
        "gaps": gaps,
        "dropped_log_sd": drop_scale,
        "jax_ess": jax_ess,
        "pymc_ess": pymc_ess,
        "gibbs_ess": gibbs_ess,
    }
    controls: dict[str, Any] = {}
    controls["pymc_marginal"] = {"moments": pymc_moments}
    controls["gibbs"] = {"moments": gibbs_moments}
    controls["prior"] = {"moments": _x2_prior_moments()}
    controls["map_laplace"] = {"moments": _x2_laplace(log_p)}
    controls["iid"] = {"moments": _x2_kind(y, "iid")}
    controls["no_jacobian"] = {"moments": _x2_kind(y, "marginal", jacobian=False)}
    controls["unordered"] = {"moments": _x2_kind(y, "unordered")}
    controls["hamilton_lag"] = {"moments": _x2_kind(y, "lag")}
    controls["pymc_unmarginalized"] = _x2_unmarginalized(y)
    controls["blackjax_unmarginalized"] = {
        "moments": {name: {"mean": float("nan"), "sd": float("nan")} for name in SCORED},
        "note": "BlackJAX NUTS has no categorical Gibbs step. A discrete regime sequence is not a NUTS state. Not run.",
    }
    positive = []
    for seed in range(5):
        run = sample_nuts(log_p, seed=100 + seed, n_chains=4, warmup=600, draws=2000, target_acceptance_rate=0.9)
        moments, _ess_map = _chain_moments(quantities_from_unconstrained(run["position"]))
        err = _errors(moments, reference, mean_only=mean_only)
        positive.append({"seed": 100 + seed, "seconds": run["seconds"], "divergences": run["divergences"], **err})
        print("x2 positive", seed, err, "s", round(run["seconds"], 1), flush=True)
    graded_input = {
        "reference": {"moments": reference},
        "pymc_marginal": controls["pymc_marginal"],
        "gibbs": controls["gibbs"],
        "prior": controls["prior"],
        "map_laplace": controls["map_laplace"],
        "iid": controls["iid"],
        "no_jacobian": controls["no_jacobian"],
        "unordered": controls["unordered"],
        "hamilton_lag": controls["hamilton_lag"],
    }
    graded = {name: {**row, "grade": _grade("X2", row["moments"], oracle)} for name, row in graded_input.items()}
    return {"oracle": oracle, "graded": graded, "positive": positive, "controls": controls, "smc": None}


def _chain_moments(columns: Mapping[str, np.ndarray]) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    moments = {}
    ess = {}
    for name, values in columns.items():
        arr = np.asarray(values, dtype=np.float64)
        flat = arr.ravel()
        moments[name] = {"mean": float(flat.mean()), "sd": float(flat.std(ddof=1))}
        ess[name] = _ess(arr if arr.ndim >= 2 else flat)
    return moments, ess


def _check_forward(y: np.ndarray) -> None:
    import itertools

    import jax
    import jax.numpy as jnp

    from evals.l2.v2.x_hmm import forward_loglik

    jax.config.update("jax_enable_x64", True)
    short = jnp.asarray(y[:4])
    mu = jnp.array([-2.0, 0.0, 2.0])
    phi = jnp.array(0.55)
    sigma = jnp.array([0.45, 0.85, 0.50])
    transition = jnp.array([[0.94, 0.03, 0.03], [0.03, 0.94, 0.03], [0.03, 0.03, 0.94]])
    got = float(forward_loglik(short, mu, phi, sigma, transition))
    total = []
    for path in itertools.product(range(3), repeat=4):
        log_p = math.log(1.0 / 3.0)
        log_p += _gauss(float(short[0]), float(mu[path[0]]), float(sigma[path[0]]))
        for t in range(1, 4):
            log_p += math.log(float(transition[path[t - 1], path[t]]))
            center = float(mu[path[t]]) + 0.55 * (float(short[t - 1]) - float(mu[path[t]]))
            log_p += _gauss(float(short[t]), center, float(sigma[path[t]]))
        total.append(log_p)
    from scipy.special import logsumexp

    brute = float(logsumexp(total))
    if abs(got - brute) > 1e-6:
        raise RuntimeError(f"forward filter {got} != brute {brute}")
    print("forward filter matches brute force", flush=True)


def _gauss(obs: float, mean: float, sd: float) -> float:
    return -0.5 * ((obs - mean) / sd) ** 2 - math.log(sd) - 0.5 * math.log(2.0 * math.pi)


def _x2_kind(y: np.ndarray, kind: str, *, jacobian: bool = True) -> dict[str, dict[str, float]]:
    from evals.l2.v2.x_hmm import make_log_posterior, quantities_from_unconstrained, sample_nuts

    seeds = {"iid": 51, "marginal": 52, "unordered": 53, "lag": 54}
    log_p = make_log_posterior(y, jacobian=jacobian, kind=kind)
    run = sample_nuts(log_p, seed=seeds[kind] + (0 if jacobian else 7), n_chains=4, warmup=400, draws=800)
    moments, _ess_map = _chain_moments(quantities_from_unconstrained(run["position"], unordered=(kind == "unordered"), iid=(kind == "iid")))
    print("x2", kind, "jacobian" if jacobian else "no-jacobian", round(run["seconds"], 1), flush=True)
    return moments


def _x2_prior_moments() -> dict[str, dict[str, float]]:
    from evals.l2.v2.x_hmm import quantities_from_unconstrained

    rng = np.random.default_rng(44)
    raw = rng.normal(size=(4000, 13))
    columns = quantities_from_unconstrained(raw)
    return {name: {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))} for name, values in columns.items()}


def _x2_laplace(log_p: Callable[..., Any]) -> dict[str, dict[str, float]]:
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize

    from evals.l2.v2.x_hmm import quantities_from_unconstrained

    jax.config.update("jax_enable_x64", True)
    compiled = jax.jit(log_p)
    grad = jax.jit(jax.grad(compiled))

    def objective(x: np.ndarray) -> float:
        return float(-compiled(jnp.asarray(x)))

    def jacobian(x: np.ndarray) -> np.ndarray:
        return -np.asarray(grad(jnp.asarray(x)), dtype=np.float64)

    fitted = minimize(objective, np.zeros(13), jac=jacobian, method="BFGS")
    mode = np.asarray(fitted.x, dtype=np.float64)
    hess = np.asarray(jax.hessian(compiled)(jnp.asarray(mode)), dtype=np.float64)
    cov = np.linalg.pinv(-hess)
    cov = 0.5 * (cov + cov.T) + 1e-6 * np.eye(13)
    draws = np.random.default_rng(45).multivariate_normal(mode, cov, size=4000)
    columns = quantities_from_unconstrained(draws)
    return {name: {"mean": float(np.mean(values)), "sd": float(np.std(np.asarray(values), ddof=1))} for name, values in columns.items()}


def _pymc_marginal(y: np.ndarray) -> tuple[dict[str, dict[str, float]], dict[str, float], float]:
    import pymc as pm

    from evals.l2.v2.x_hmm import DIM, SCORED, quantities_from_unconstrained

    _assert_pymc_matches_jax(y)
    started = time.perf_counter()
    with _pymc_model(y) as model:
        idata = pm.sample(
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
    elapsed = time.perf_counter() - started
    draws = np.asarray(idata.posterior["u"].values, dtype=np.float64)
    moments, ess = _chain_moments(quantities_from_unconstrained(draws))
    print("x2 pymc", round(elapsed, 1), {name: round(ess[name], 1) for name in SCORED}, flush=True)
    return moments, ess, float(elapsed)


def _pymc_model(y: np.ndarray) -> Any:
    import pymc as pm
    import pytensor.tensor as pt

    from evals.l2.v2.x_hmm import DIM, K, MU_SD, PHI_SD, SIGMA_LOC, SIGMA_SCALE, STAY_ALPHA

    obs = pt.as_tensor_variable(np.asarray(y, dtype=np.float64))
    model = pm.Model()
    with model:
        u = pm.Normal("u", 0.0, 1.0, shape=DIM)
        mu0 = u[0]
        mu1 = mu0 + pt.exp(u[1])
        mu2 = mu1 + pt.exp(u[2])
        mu = pt.stack([mu0, mu1, mu2])
        phi = pt.tanh(u[3])
        sigma = pt.exp(u[4:7])
        transition = pt.stack([_pt_stick(u[7 + 2 * row : 9 + 2 * row]) for row in range(K)], axis=0)
        log_det = u[1] + u[2] + pt.log(1.0 - phi**2) + pt.sum(u[4:7]) + _pt_stick_logdet(u)
        log_prior = pt.sum(pm.logp(pm.Normal.dist(0.0, MU_SD), mu)) + pt.log(6.0)
        log_prior = log_prior + pm.logp(pm.Normal.dist(0.0, PHI_SD), phi)
        log_prior = log_prior + pt.sum(pm.logp(pm.LogNormal.dist(SIGMA_LOC, SIGMA_SCALE), sigma))
        for row in range(K):
            conc = np.ones(K)
            conc[row] = STAY_ALPHA
            log_prior = log_prior + pm.logp(pm.Dirichlet.dist(conc), transition[row])
        log_lik = _pt_forward(obs, mu, phi, sigma, transition)
        base = pt.sum(pm.logp(pm.Normal.dist(0.0, 1.0), u))
        pm.Potential("target", log_lik + log_prior + log_det - base)
    return model


def _assert_pymc_matches_jax(y: np.ndarray) -> None:
    """The two engines must differ by a constant (the phi truncation term) only."""
    import jax
    import pymc as pm

    from evals.l2.v2.x_hmm import make_log_posterior

    jax.config.update("jax_enable_x64", True)
    log_jax = jax.jit(make_log_posterior(y))
    model = _pymc_model(y)
    point_logp = model.compile_logp(jacobian=False)
    gaps = []
    rng = np.random.default_rng(9)
    for _ in range(4):
        raw = rng.normal(size=13)
        jax_value = float(log_jax(raw))
        pymc_value = float(point_logp({"u": raw}))
        gaps.append(jax_value - pymc_value)
    spread = float(max(gaps) - min(gaps))
    print("jax-pymc logp gap", [round(g, 6) for g in gaps], "spread", spread, flush=True)
    if spread > 1e-4 or not all(math.isfinite(g) for g in gaps):
        raise RuntimeError(f"PyMC log-density does not match JAX; gaps {gaps}")
    del pm


def _pt_stick(y: Any) -> Any:
    import pytensor.tensor as pt

    z0 = pm_sigmoid(y[0] + pt.log(1.0 / 2.0))
    z1 = pm_sigmoid(y[1] + pt.log(1.0 / 1.0))
    rem = 1.0 - z0
    return pt.stack([z0, z1 * rem, rem * (1.0 - z1)])


def pm_sigmoid(value: Any) -> Any:
    import pytensor.tensor as pt

    return 1.0 / (1.0 + pt.exp(-value))


def _pt_stick_logdet(u: Any) -> Any:
    """Log determinant of the stick-breaking map into the first two simplex coordinates.

    This is the same expression the JAX Jacobian evaluates, checked before sampling.
    """
    total = 0.0
    for row in range(3):
        free = u[7 + 2 * row : 9 + 2 * row]
        z0 = pm_sigmoid(free[0] + math.log(0.5))
        z1 = pm_sigmoid(free[1])
        import pytensor.tensor as pt

        total = total + pt.log(z0) + 2.0 * pt.log(1.0 - z0) + pt.log(z1) + pt.log(1.0 - z1)
    return total


def _pt_forward(y: Any, mu: Any, phi: Any, sigma: Any, transition: Any) -> Any:
    import pytensor
    import pytensor.tensor as pt

    log_P = pt.log(transition)
    log_two_pi = 0.5 * np.log(2.0 * np.pi)
    alpha0 = pt.log(pt.ones(3) / 3.0) + (
        -0.5 * ((y[0] - mu) / sigma) ** 2 - pt.log(sigma) - log_two_pi
    )

    def step(y_t: Any, y_prev: Any, alpha: Any, mu: Any, phi: Any, sigma: Any, log_P: Any) -> Any:
        center = mu + phi * (y_prev - mu)
        log_em = -0.5 * ((y_t - center) / sigma) ** 2 - pt.log(sigma) - log_two_pi
        return log_em + pt.logsumexp(alpha[:, None] + log_P, axis=0)

    alphas, _updates = pytensor.scan(
        fn=step,
        sequences=[y[1:], y[:-1]],
        outputs_info=[alpha0],
        non_sequences=[mu, phi, sigma, log_P],
    )
    return pt.logsumexp(alphas[-1])


def _x2_unmarginalized(y: np.ndarray) -> dict[str, Any]:
    try:
        import pymc as pm
        import pytensor.tensor as pt
    except ImportError as exc:
        return {"note": f"import failed: {exc}", "moments": {}}
    started = time.perf_counter()
    try:
        with pm.Model():
            mu = pm.Normal("mu", 0.0, 2.5, shape=3, transform=pm.distributions.transforms.ordered)
            phi = pm.TruncatedNormal("phi", 0.0, 0.5, lower=-1.0, upper=1.0)
            sigma = pm.LogNormal("sigma", np.log(0.7), 0.6, shape=3)
            transition = pm.Dirichlet(
                "P",
                a=np.array([[6.0, 1.0, 1.0], [1.0, 6.0, 1.0], [1.0, 1.0, 6.0]]),
                shape=(3, 3),
            )
            z = pm.Categorical("z", p=np.ones(3) / 3.0, shape=y.shape[0])
            stay = pt.stack([transition[0, 0], transition[1, 1], transition[2, 2]])
            center = mu[z[1:]] + phi * (pt.as_tensor_variable(y[:-1]) - mu[z[1:]])
            pm.Potential("y0", pm.logp(pm.Normal.dist(mu[z[0]], sigma[z[0]]), y[0]))
            pm.Potential("yt", pt.sum(pm.logp(pm.Normal.dist(center, sigma[z[1:]]), pt.as_tensor_variable(y[1:]))))
            log_trans = pt.log(transition[z[:-1], z[1:]])
            pm.Potential("markov", pt.sum(log_trans))
            pm.Deterministic("p_stay", stay)
            idata = pm.sample(
                draws=200,
                tune=200,
                chains=2,
                cores=1,
                nuts_sampler="pymc",
                progressbar=False,
                random_seed=47,
                compute_convergence_checks=False,
            )
        elapsed = time.perf_counter() - started
        post = idata.posterior
        moments = {
            "mu_0": _scalar_moment(post["mu"].values[..., 0]),
            "mu_1": _scalar_moment(post["mu"].values[..., 1]),
            "mu_2": _scalar_moment(post["mu"].values[..., 2]),
            "phi": _scalar_moment(post["phi"].values),
            "sigma_0": _scalar_moment(post["sigma"].values[..., 0]),
            "sigma_1": _scalar_moment(post["sigma"].values[..., 1]),
            "sigma_2": _scalar_moment(post["sigma"].values[..., 2]),
            "p_stay_0": _scalar_moment(post["p_stay"].values[..., 0]),
            "p_stay_1": _scalar_moment(post["p_stay"].values[..., 1]),
            "p_stay_2": _scalar_moment(post["p_stay"].values[..., 2]),
        }
        return {"moments": moments, "seconds": elapsed}
    except Exception as exc:  # noqa: BLE001 — record the failure mode of the default discrete sampler
        return {"note": f"{type(exc).__name__}: {exc}", "seconds": time.perf_counter() - started, "moments": {}}


def _scalar_moment(values: np.ndarray) -> dict[str, float]:
    flat = np.asarray(values, dtype=np.float64).ravel()
    return {"mean": float(np.mean(flat)), "sd": float(np.std(flat, ddof=1))}


if __name__ == "__main__":
    main()
