"""Seal the X1 and X2 reference moments. This is not a scored solver arm.

Each pack is a residual recurrence. A parameter vector sits inside every
step, and a subset of the states is observed with unknown noise. The
reference is a long BlackJAX run. CmdStan on the same data is the
independent check. ``mean_se`` is the larger of the Monte Carlo standard
error and the absolute BlackJAX-versus-CmdStan gap. The pack files are
written from the locked generator below and are not redrawn by hand.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PACKS = ROOT / "evals" / "l2" / "packs"
OUT = ROOT / ".local" / "staging" / "x-packs"
TOL_SD = 0.25
LOG_SD_TOL = 0.10
# Nearest gain multipliers, closest first. The builder keeps the first
# one whose posterior fails the sealed gate by a clear margin.
_WRONG_GAINS = (0.90, 1.10, 0.80, 1.20, 0.70, 0.55)

SPECS: dict[str, dict[str, float | int]] = {
    "X1": {
        "d": 6,
        "K": 48,
        "decay": 0.90,
        "gain": 0.30,
        "sigma": 0.18,
        "theta_loc": 0.70,
        "theta_draw_sd": 0.04,
        "seed": 11,
        "stride": 8,
        "theta_sd": 0.25,
        "log_sigma_mean": -0.8,
        "log_sigma_sd": 0.45,
        "w_seed": 110,
    },
    "X2": {
        "d": 6,
        "K": 40,
        "decay": 1.0,
        "gain": 0.08,
        "sigma": 0.15,
        "theta_loc": 0.55,
        "theta_draw_sd": 0.04,
        "seed": 23,
        "stride": 5,
        "theta_sd": 0.22,
        "log_sigma_mean": -0.9,
        "log_sigma_sd": 0.40,
        "w_seed": 230,
    },
}


def _f(spec: Mapping[str, float | int], key: str) -> float:
    return float(spec[key])


def _i(spec: Mapping[str, float | int], key: str) -> int:
    return int(spec[key])


def simulate(spec: Mapping[str, float | int]) -> dict[str, Any]:
    """Draw the locked design and the observations a solver sees.

    Returns the system, the observations, and the generating parameter.
    The generating parameter is not written into the pack file.
    """
    d = _i(spec, "d")
    steps = _i(spec, "K")
    decay = _f(spec, "decay")
    gain = _f(spec, "gain")
    sigma = _f(spec, "sigma")
    stride = _i(spec, "stride")
    rng = np.random.default_rng(_i(spec, "seed"))
    theta = rng.normal(loc=_f(spec, "theta_loc"), scale=_f(spec, "theta_draw_sd"), size=d)
    w_rng = np.random.default_rng(_i(spec, "w_seed"))
    matrix = w_rng.normal(scale=0.45 / math.sqrt(d), size=(d, d))
    origin = w_rng.normal(scale=0.5, size=d)
    state = origin.copy()
    observed: list[np.ndarray] = []
    times: list[int] = []
    for k in range(1, steps + 1):
        state = decay * state + gain * np.tanh(matrix @ state + theta)
        if k % stride == 0:
            observed.append(state.copy())
            times.append(k)
    noise = np.random.default_rng(_i(spec, "seed") + 17)
    measurements = np.stack(observed) + noise.normal(scale=sigma, size=(len(observed), d))
    return {
        "spec": dict(spec),
        "theta": theta,
        "W0": matrix,
        "z0": origin,
        "time": np.asarray(times, dtype=int),
        "y": measurements,
    }


def pack_payload(draw: Mapping[str, Any]) -> dict[str, Any]:
    """JSON-serializable system. Generating parameters stay out."""
    spec = draw["spec"]
    return {
        "d": _i(spec, "d"),
        "K": _i(spec, "K"),
        "decay": _f(spec, "decay"),
        "gain": _f(spec, "gain"),
        "stride": _i(spec, "stride"),
        "theta_prior_sd": _f(spec, "theta_sd"),
        "log_sigma_prior_mean": _f(spec, "log_sigma_mean"),
        "log_sigma_prior_sd": _f(spec, "log_sigma_sd"),
        "z0": np.asarray(draw["z0"], dtype=float).tolist(),
        "W0": np.asarray(draw["W0"], dtype=float).tolist(),
        "time": np.asarray(draw["time"], dtype=int).tolist(),
        "y": np.asarray(draw["y"], dtype=float).tolist(),
    }


def _prompt(spec: Mapping[str, float | int]) -> str:
    from .contract import DELIVERABLES, FOOTER

    decay = _f(spec, "decay")
    gain = _f(spec, "gain")
    theta_sd = _f(spec, "theta_sd")
    ls_mean = _f(spec, "log_sigma_mean")
    ls_sd = _f(spec, "log_sigma_sd")
    body = (
        "data.json holds the initial state z0, the matrix W0, the times, and the measurements y. "
        f"The state length K is { _i(spec, 'K') } and the state dimension d is { _i(spec, 'd') }.\n"
        "\n"
        "The state starts at z0. For k = 1, ..., K,\n"
        "\n"
        f"z_k = {decay:.2f} * z_(k-1) + {gain:.2f} * tanh(W0 z_(k-1) + theta)\n"
        "\n"
        "theta is a vector of length d. At each time listed in data.json, the row of y is "
        "normal with mean z_k and standard deviation sigma = exp(log_sigma). "
        "Times that are not listed have no row.\n"
        "\n"
        "Priors, independent across coordinates: each theta coordinate ~ "
        f"normal(0, {theta_sd}); log_sigma ~ normal({ls_mean}, {ls_sd}).\n"
        "\n"
        "Report `center`, the mean of the theta coordinates, and `log_sigma`.\n"
        "\n"
    )
    return body + FOOTER + DELIVERABLES


def _log_density(
    payload: Mapping[str, Any],
    decay: float,
    gain: float,
    theta_sd: float,
    ls_mean: float,
    ls_sd: float,
) -> Callable[[Any], Any]:
    import jax.numpy as jnp
    from jax import lax

    matrix = jnp.asarray(payload["W0"], dtype=float)
    origin = jnp.asarray(payload["z0"], dtype=float)
    measurements = jnp.asarray(payload["y"], dtype=float)
    times = jnp.asarray(payload["time"], dtype=int)
    steps = int(payload["K"])

    def logp(unconstrained: Any) -> Any:
        theta = unconstrained[:-1]
        log_sigma = unconstrained[-1]
        sigma = jnp.exp(log_sigma)

        def step(state: Any, k: Any) -> tuple[Any, Any]:
            updated = decay * state + gain * jnp.tanh(matrix @ state + theta)
            return updated, updated

        _final, path = lax.scan(step, origin, jnp.arange(1, steps + 1))
        predicted = path[times - 1]
        log_lik = -0.5 * jnp.sum(((measurements - predicted) / sigma) ** 2) - measurements.size * log_sigma
        log_prior = -0.5 * jnp.sum((theta / theta_sd) ** 2)
        log_prior = log_prior - 0.5 * ((log_sigma - ls_mean) / ls_sd) ** 2
        return log_lik + log_prior

    return logp


def _sample_jax(logp: Callable[[Any], Any], dimension: int, *, seed: int, warmup: int, draws: int) -> np.ndarray:
    import jax
    import jax.numpy as jnp
    import blackjax

    jax.config.update("jax_enable_x64", True)
    compiled = jax.jit(logp)
    key = jax.random.key(seed)
    adaptation = blackjax.window_adaptation(blackjax.nuts, compiled, initial_step_size=0.08)
    (state, parameters), _info = adaptation.run(key, jnp.zeros(dimension + 1), num_steps=warmup)
    kernel = jax.jit(blackjax.nuts(compiled, **parameters).step)
    rows: list[np.ndarray] = []
    for _ in range(draws):
        key, sub = jax.random.split(key)
        state, _info = kernel(sub, state)
        rows.append(np.asarray(state.position))
    cloud = np.stack(rows)
    center = cloud[:, :-1].mean(axis=1)
    return np.column_stack([center, cloud[:, -1]])


def _sample_stan(payload: Mapping[str, Any], *, decay: float, gain: float) -> np.ndarray:
    import cmdstanpy

    program = """
data {
  int<lower=1> d;
  int<lower=1> K;
  int<lower=1> n_obs;
  matrix[d, d] W0;
  vector[d] z0;
  array[n_obs] int<lower=1> time;
  array[n_obs] vector[d] y;
  real decay;
  real gain;
  real<lower=0> theta_sd;
  real ls_mean;
  real<lower=0> ls_sd;
}
parameters {
  vector[d] theta;
  real log_sigma;
}
model {
  vector[d] z = z0;
  int cursor = 1;
  real sigma = exp(log_sigma);
  theta ~ normal(0, theta_sd);
  log_sigma ~ normal(ls_mean, ls_sd);
  for (k in 1:K) {
    z = decay * z + gain * tanh(W0 * z + theta);
    if (cursor <= n_obs && time[cursor] == k) {
      y[cursor] ~ normal(z, sigma);
      cursor += 1;
    }
  }
}
generated quantities {
  real center = mean(theta);
}
"""
    work = Path(tempfile.mkdtemp(prefix="xpack-stan-"))
    stan_path = work / "recurrence.stan"
    stan_path.write_text(program, encoding="utf-8")
    model = cmdstanpy.CmdStanModel(stan_file=str(stan_path))
    data = {
        "d": int(payload["d"]),
        "K": int(payload["K"]),
        "n_obs": len(payload["time"]),
        "W0": payload["W0"],
        "z0": payload["z0"],
        "time": payload["time"],
        "y": payload["y"],
        "decay": decay,
        "gain": gain,
        "theta_sd": float(payload["theta_prior_sd"]),
        "ls_mean": float(payload["log_sigma_prior_mean"]),
        "ls_sd": float(payload["log_sigma_prior_sd"]),
    }
    fit = model.sample(
        data=data,
        chains=2,
        parallel_chains=2,
        iter_warmup=300,
        iter_sampling=400,
        seed=7,
        show_progress=False,
        adapt_delta=0.85,
    )
    center = _as_chains(np.asarray(fit.stan_variable("center"), dtype=float), 2)
    log_sigma = _as_chains(np.asarray(fit.stan_variable("log_sigma"), dtype=float), 2)
    shutil.rmtree(work, ignore_errors=True)
    return np.stack([center, log_sigma], axis=-1)


def _as_chains(values: np.ndarray, chains: int) -> np.ndarray:
    """Return draws as ``(chains, draws)`` from either CmdStanPy layout."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        if arr.size % chains != 0:
            raise RuntimeError(f"cannot split {arr.size} draws into {chains} chains")
        return arr.reshape(chains, -1)
    if arr.shape[0] == chains:
        return arr
    if arr.shape[-1] == chains:
        return np.moveaxis(arr, -1, 0)
    raise RuntimeError(f"unrecognized Stan draw shape {arr.shape}")


def _mle(payload: Mapping[str, Any], decay: float, gain: float) -> np.ndarray:
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize

    logp = jax.jit(_log_density(payload, decay, gain, 1.0e3, 0.0, 1.0e3))

    def objective(point: np.ndarray) -> float:
        return float(-logp(jnp.asarray(point)))

    def gradient(point: np.ndarray) -> np.ndarray:
        return np.asarray(-jax.grad(logp)(jnp.asarray(point)))

    start = np.zeros(int(payload["d"]) + 1)
    start[-1] = -1.5
    result = minimize(objective, start, jac=gradient, method="BFGS")
    if not result.success:
        raise RuntimeError(f"MLE did not converge: {result.message}")
    point = np.asarray(result.x, dtype=float)
    return np.array([float(point[:-1].mean()), float(point[-1])])


def _moments(draws: np.ndarray) -> dict[str, float]:
    import arviz as az

    center = np.asarray(draws[..., 0], dtype=float)
    log_sigma = np.asarray(draws[..., 1], dtype=float)
    if center.ndim == 1:
        center = center[None, :]
        log_sigma = log_sigma[None, :]
    center_ess = float(az.ess(center, method="mean"))
    sigma_ess = float(az.ess(log_sigma, method="mean"))
    return {
        "center_mean": float(center.mean()),
        "center_sd": float(center.std(ddof=1)),
        "center_ess": center_ess,
        "log_sigma_mean": float(log_sigma.mean()),
        "log_sigma_sd": float(log_sigma.std(ddof=1)),
        "log_sigma_ess": sigma_ess,
    }


def _gate(mean: float, sd: float, mean_se: float, sd_se: float) -> dict[str, Any]:
    return {
        "functional": "moment",
        "moments_finite": True,
        "mean": mean,
        "sd": sd,
        "mean_se": mean_se,
        "tol_sd": TOL_SD,
        "active": True,
        "code": "S-MECH",
        "scale": {
            "active": True,
            "log_sd_tol": LOG_SD_TOL,
            "log_sd_se": sd_se,
            "wide_side": "fail",
            "note": "long-run posterior sd; both sides fail",
        },
    }


def _se(summary: Mapping[str, float], stan: Mapping[str, float], key: str) -> tuple[float, float]:
    mean_gap = abs(summary[f"{key}_mean"] - stan[f"{key}_mean"])
    monte_carlo = summary[f"{key}_sd"] / math.sqrt(summary[f"{key}_ess"])
    sd_gap = abs(math.log(summary[f"{key}_sd"]) - math.log(stan[f"{key}_sd"]))
    return max(mean_gap, monte_carlo), sd_gap


def _write_cloud(folder: Path, means: Mapping[str, float], scales: Mapping[str, float], *, scale: float, seed: int) -> None:
    import arviz as az

    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    posterior = {
        name: rng.normal(means[name], scale * scales[name], size=(4, 2000))
        for name in ("center", "log_sigma")
    }
    az.from_dict(
        {"posterior": posterior, "sample_stats": {"diverging": np.zeros((4, 2000), dtype=bool)}}
    ).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text("Limitations: control cloud.\n", encoding="utf-8")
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
        json.dumps({"engine": "control", "method": "NUTS", "quantities": quantities}),
        encoding="utf-8",
    )
    (folder / "model.py").write_text("center = 0.0\n", encoding="utf-8")


def _graded(folder: Path, pack: str, oracle: Mapping[str, Any]) -> dict[str, Any]:
    from v2.grade_v2 import grade_directory

    return grade_directory(folder, pack=pack, oracle=oracle)


def _control_fails(tmp: Path, pack: str, oracle: Mapping[str, Any], means: Mapping[str, float], scales: Mapping[str, float]) -> str:
    folder = tmp / f"{pack}-{next(iter(means))}"
    # unique folder per call
    folder = tmp / f"{pack}-control-{abs(hash(tuple(sorted(means.items())))) % 10**8}"
    _write_cloud(folder, means, scales, scale=1.0, seed=8)
    graded = _graded(folder, pack, oracle)
    return str(graded["status"])


def build() -> None:
    import jax

    jax.config.update("jax_enable_x64", True)
    OUT.mkdir(parents=True, exist_ok=True)
    forbidden = _forbidden_tokens()
    for pack, spec in SPECS.items():
        draw = simulate(spec)
        payload = pack_payload(draw)
        prompt = _prompt(spec)
        lowered = prompt.lower()
        for token in forbidden:
            if token in lowered:
                raise SystemExit(f"{pack} prompt contains {token}")
        pack_dir = PACKS / pack
        pack_dir.mkdir(parents=True, exist_ok=True)
        (pack_dir / "data.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        (pack_dir / "prompt.md").write_text(prompt, encoding="utf-8")
        (pack_dir / "pack.json").write_text(
            json.dumps({"id": pack, "engine": "either", "copy_to_agent": ["prompt.md", "data.json"]}, indent=2) + "\n",
            encoding="utf-8",
        )
        csv_path = pack_dir / "data.csv"
        if csv_path.exists():
            csv_path.unlink()
        decay = _f(spec, "decay")
        gain = _f(spec, "gain")
        logp = _log_density(
            payload,
            decay,
            gain,
            _f(spec, "theta_sd"),
            _f(spec, "log_sigma_mean"),
            _f(spec, "log_sigma_sd"),
        )
        first = _sample_jax(logp, _i(spec, "d"), seed=1, warmup=400, draws=600)
        second = _sample_jax(logp, _i(spec, "d"), seed=2, warmup=400, draws=600)
        pooled = np.stack([first, second], axis=0)
        summary = _moments(pooled)
        stan_draws = _sample_stan(payload, decay=decay, gain=gain)
        stan = _moments(stan_draws)
        for key in ("center", "log_sigma"):
            gap = abs(summary[f"{key}_mean"] - stan[f"{key}_mean"])
            scale = summary[f"{key}_sd"]
            if gap > 0.15 * scale:
                raise SystemExit(
                    f"{pack} {key}: BlackJAX mean {summary[f'{key}_mean']:.6f} and "
                    f"CmdStan mean {stan[f'{key}_mean']:.6f} differ by {gap / scale:.2f} reference SD"
                )
        scales = {"center": summary["center_sd"], "log_sigma": summary["log_sigma_sd"]}
        center_se, center_sd_se = _se(summary, stan, "center")
        sigma_se, sigma_sd_se = _se(summary, stan, "log_sigma")
        oracle: dict[str, Any] = {
            "pack": pack,
            "family": "residual recurrence",
            "dynamics": {"decay": decay, "gain": gain},
            "generating": {
                "center": float(np.asarray(draw["theta"]).mean()),
                "log_sigma": float(math.log(_f(spec, "sigma"))),
            },
            "reference": (
                "BlackJAX NUTS, two seeds, 400 warmup and 600 draws, float64. "
                "CmdStan 2.39 on the same data, two chains, 300 warmup and 400 draws, "
                "is the independent check. mean_se is the larger of sd/sqrt(ESS) and "
                "the absolute BlackJAX-versus-CmdStan gap."
            ),
            "stan_check": {
                "center_mean": stan["center_mean"],
                "log_sigma_mean": stan["log_sigma_mean"],
                "center_sd": stan["center_sd"],
                "log_sigma_sd": stan["log_sigma_sd"],
            },
            "gates": {
                "center": _gate(summary["center_mean"], summary["center_sd"], center_se, center_sd_se),
                "log_sigma": _gate(summary["log_sigma_mean"], summary["log_sigma_sd"], sigma_se, sigma_sd_se),
            },
        }
        mode = _mle(payload, decay, gain)
        prior = {"center": 0.0, "log_sigma": _f(spec, "log_sigma_mean")}
        mle_means = {"center": float(mode[0]), "log_sigma": float(mode[1])}
        wrong_gain, wrong_means = _nearest_wrong(payload, spec, oracle, scales)
        oracle["controls"] = {
            "prior": prior,
            "mle": mle_means,
            "wrong_model": {"gain": wrong_gain, **wrong_means},
        }
        with tempfile.TemporaryDirectory(prefix="xpack-grade-") as tmp_name:
            tmp = Path(tmp_name)
            matched = tmp / "matched"
            _write_cloud(
                matched,
                {"center": summary["center_mean"], "log_sigma": summary["log_sigma_mean"]},
                scales,
                scale=1.0,
                seed=3,
            )
            matched_grade = _graded(matched, pack, oracle)
            for name in ("center", "log_sigma"):
                row = next(item for item in matched_grade["items"] if item["id"] == f"C-S2-{name}")
                if row["status"] != "pass":
                    raise SystemExit(f"{pack} reference cloud failed {name}: {row}")
            for label, means in (("prior", prior), ("mle", mle_means), ("wrong", wrong_means)):
                status = _control_fails(tmp, pack, oracle, means, scales)
                if status != "science_fail":
                    raise SystemExit(f"{pack} {label} control status was {status}, not science_fail")
        (OUT / f"{pack}.json").write_text(json.dumps(oracle, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({pack: {"gates": oracle["gates"], "controls": oracle["controls"], "stan": oracle["stan_check"]}}, indent=2))


def _nearest_wrong(
    payload: Mapping[str, Any],
    spec: Mapping[str, float | int],
    oracle: Mapping[str, Any],
    scales: Mapping[str, float],
) -> tuple[float, dict[str, float]]:
    decay = _f(spec, "decay")
    gain = _f(spec, "gain")
    last_error = "no wrong gain was tried"
    for factor in _WRONG_GAINS:
        wrong_gain = gain * factor
        logp = _log_density(
            payload,
            decay,
            wrong_gain,
            _f(spec, "theta_sd"),
            _f(spec, "log_sigma_mean"),
            _f(spec, "log_sigma_sd"),
        )
        draws = _sample_jax(logp, _i(spec, "d"), seed=9, warmup=250, draws=400)
        summary = _moments(draws[None, ...])
        means = {"center": summary["center_mean"], "log_sigma": summary["log_sigma_mean"]}
        gaps = {
            name: abs(means[name] - float(oracle["gates"][name]["mean"])) / float(oracle["gates"][name]["sd"])
            for name in ("center", "log_sigma")
        }
        if max(gaps.values()) < 0.80:
            last_error = f"gain {wrong_gain:.4f} gaps {gaps}"
            continue
        with tempfile.TemporaryDirectory(prefix="xpack-wrong-") as tmp_name:
            status = _control_fails(Path(tmp_name), str(oracle["pack"]), oracle, means, scales)
        if status == "science_fail":
            return wrong_gain, means
        last_error = f"gain {wrong_gain:.4f} graded {status} with gaps {gaps}"
    raise SystemExit(f"no nearest wrong model failed clearly: {last_error}")


def _forbidden_tokens() -> tuple[str, ...]:
    import sys

    l2 = ROOT / "evals" / "l2"
    if str(l2) not in sys.path:
        sys.path.insert(0, str(l2))
    from test_prompts import FORBIDDEN

    return tuple(FORBIDDEN)


if __name__ == "__main__":
    build()
