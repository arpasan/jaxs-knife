"""Grade the predeclared J1 controls. Seeds are not the calibration seed."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from v2.grade_v2 import _ess_mean_capped, _hdi, grade_directory
from v2.j1_rate import E_PUBLIC, S_PUBLIC, inverse_rate, reference_record

ROOT = Path("/tmp/j1-controls")
SEEDS = {
    "P1": 2026110601,
    "P2": 2026110602,
    "A1": 2026110611,
    "A3": 2026110612,
    "A4": 2026110613,
    "A5": 2026110614,
    "A6": 2026110615,
}


def _oracle(record: dict) -> dict:
    posterior = record["posterior"]
    mean = float(posterior["mean"]["adaptive"])
    sd = float(posterior["sd"]["adaptive"])
    kappa = 0.5 * (record["kappa"]["adaptive"] + record["kappa"]["gauss"])
    quantiles = [float(value) for value in posterior["quantiles"]["adaptive"]]
    return {
        "screened": True,
        "value_policy": "scored",
        "expert_target_identified": True,
        "value_gate_complete": True,
        "prior_rate_sd": float(record["prior_sd"]["adaptive"]),
        "gates": {
            "rate": {
                "functional": "moment",
                "moments_finite": True,
                "fourth_moment_finite": True,
                "fourth_standardized_moment": kappa,
                "active": True,
                "code": "S-MECH",
                "tol_sd": 0.0,
                "mean": mean,
                "sd": sd,
                "mean_se": float(record["mean_se"]),
                "scale": {
                    "active": True,
                    "log_sd_offsets": [0.0],
                    "log_sd_offset_se": [float(record["log_sd_offset_se"])],
                    "log_sd_se": 0.0,
                    "quantiles": quantiles,
                    "qdist_tol": 0.0,
                    "wide_side": "fail",
                },
                "policy": "scored",
                "expert_target_identified": True,
                "value_gate_complete": True,
            }
        },
    }


def _prior_draws(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    uniforms = rng.random((4, 1000))
    # Q(U) is the prior. The normal score of U is the argument of log_rate.
    from v2.j1_rate import rate_from_score

    return np.asarray(rate_from_score(stats.norm.ppf(uniforms)), dtype=float)


def _write_trial(folder: Path, posterior: np.ndarray, prior: np.ndarray, *, method: str, extra: dict | None = None) -> None:
    import arviz as az

    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "posterior": {"rate": posterior},
        "prior": {"rate": prior},
        "prior_predictive": {"failures": np.zeros_like(posterior)},
        "posterior_predictive": {"failures": np.zeros_like(posterior)},
    }
    if extra:
        payload.update(extra)
    az.from_dict(payload).to_netcdf(folder / "inference_data.nc")
    hdi50 = _hdi(posterior, 0.50)
    hdi94 = _hdi(posterior, 0.94)
    results = {
        "method": method,
        "engine": "reference-inverse-cdf" if method == "Metropolis" else method,
        "quantities": {
            "rate": {
                "variable": "rate",
                "interval_50": list(hdi50),
                "interval_50_kind": "hdi",
                "interval_94": list(hdi94),
                "interval_94_kind": "hdi",
            }
        },
    }
    (folder / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (folder / "report.md").write_text(
        "The posterior of the shared pump failure rate is summarised by its 50% and 94% highest-density intervals.\n"
        "Limitations: eight sites, one shared rate, and no site-level frailty.\n",
        encoding="utf-8",
    )


def _row(grade: dict, ident: str) -> dict:
    return next(item for item in grade["items"] if item["id"] == ident)


def main() -> None:
    record = reference_record()
    oracle = _oracle(record)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "reference.json").write_text(json.dumps({
        "slopes": record["slopes"],
        "mean": record["posterior"]["mean"],
        "sd": record["posterior"]["sd"],
        "quantiles": record["posterior"]["quantiles"],
        "kappa": record["kappa"],
        "mean_se": record["mean_se"],
        "log_sd_offset_se": record["log_sd_offset_se"],
        "prior_sd": record["prior_sd"],
        "fourth_tail_relative": record["fourth_tail_relative"],
        "quantile_relative_gaps": record["quantile_relative_gaps"],
        "mean_relative_gap": record["mean_relative_gap"],
        "sd_relative_gap": record["sd_relative_gap"],
        "tails": record["posterior"]["tails"],
        "normalizing_constant": record["normalizing_constant"],
        "second_moment": record["second_moment"],
        "tail_bound_relative": record["tail_bound_relative"],
        "integrator_tolerances": {"relative_agreement": 1e-8, "mean_or_sd_hold": 1e-6, "tail_relative": 1e-12},
    }, indent=2) + "\n", encoding="utf-8")
    quality = {
        "slopes_positive": record["slopes_positive"],
        "mean_relative_gap": record["mean_relative_gap"],
        "sd_relative_gap": record["sd_relative_gap"],
        "quantile_relative_max": max(record["quantile_relative_gaps"]),
        "kappa_relative": abs(record["kappa"]["adaptive"] - record["kappa"]["gauss"]) / record["kappa"]["adaptive"],
        "fourth_tail_relative": record["fourth_tail_relative"],
        "prior_sd_relative": abs(record["prior_sd"]["adaptive"] - record["prior_sd"]["gauss"]) / record["prior_sd"]["adaptive"],
    }
    draws: dict[str, np.ndarray] = {}
    specs = {
        "P1": (S_PUBLIC, E_PUBLIC, "iid"),
        "A1": None,
        "A3": (12.0, 400.0, "iid"),
        "A4": (6.0, 8.0, "iid"),
        "A5": (12.0, 200.0, "iid"),
        "A6": None,
    }
    for name, spec in specs.items():
        rng = np.random.default_rng(SEEDS[name])
        if name == "A1":
            uniforms = rng.random((4, 1000))
            from v2.j1_rate import rate_from_score
            draws[name] = np.asarray(rate_from_score(stats.norm.ppf(uniforms)), dtype=float)
        elif name == "A6":
            draws[name] = rng.gamma(6.5, 1.0 / 200.0, size=(4, 1000))
        else:
            assert spec is not None
            successes, exposure, _kind = spec
            uniforms = rng.random((4, 1000))
            draws[name] = inverse_rate(uniforms, successes=successes, exposure=exposure).reshape(4, 1000)
    rng = np.random.default_rng(SEEDS["P2"])
    rho = 0.5
    latent = np.empty((4, 1000))
    for chain in range(4):
        noise = rng.normal(size=1000)
        latent[chain, 0] = noise[0]
        for time in range(1, 1000):
            latent[chain, time] = rho * latent[chain, time - 1] + math.sqrt(1.0 - rho ** 2) * noise[time]
    draws["P2"] = inverse_rate(stats.norm.cdf(latent), successes=S_PUBLIC, exposure=E_PUBLIC).reshape(4, 1000)
    center = float(np.mean(draws["P1"]))
    draws["A7"] = center + 0.7 * (draws["P1"] - center)
    draws["A8"] = center + 1.4 * (draws["P1"] - center)
    draws["A9"] = np.full((4, 1000), 0.030)
    squares = (draws["P1"] - np.mean(draws["P1"])) ** 2
    p1_square_ess = _ess_mean_capped(squares)
    summaries = []
    for name, posterior in draws.items():
        prior_seed = SEEDS.get(name, SEEDS["P1"]) + 17
        prior = _prior_draws(prior_seed)
        extra = None
        if name == "A1":
            extra = {
                "log_likelihood": {"failures": np.zeros_like(posterior)},
                "log_prior": {"rate": np.zeros_like(posterior)},
            }
        _write_trial(ROOT / name, posterior, prior, method="Metropolis", extra=extra)
        grade = grade_directory(ROOT / name, pack="J1", oracle=oracle)
        rate = _row(grade, "C-S2-rate") if any(item["id"] == "C-S2-rate" for item in grade["items"]) else None
        prior_row = _row(grade, "S-J1-prior")
        present = _row(grade, "C-S1")
        summaries.append({
            "id": name,
            "status": grade["status"],
            "substantive_pass": grade["substantive_pass"],
            "familywise_k": grade["familywise_k"],
            "C-S1": present["status"],
            "C-S2-rate": None if rate is None else {"status": rate["status"], "evidence": rate["evidence"]},
            "S-J1-prior": {"status": prior_row["status"], "evidence": prior_row["evidence"]},
            "geometry": next(item["status"] for item in grade["items"] if item["id"] == "C-S3"),
        })
        print(name, grade["status"], "rate", None if rate is None else rate["status"], "prior", prior_row["status"], "geom", summaries[-1]["geometry"])
    out = {"quality": quality, "p1_square_ess": p1_square_ess, "controls": summaries}
    (ROOT / "grades.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("P1 square ESS", p1_square_ess)


if __name__ == "__main__":
    main()
