"""Seal the X1 and X2 reference moments. This is not a scored solver arm.

X1 is a generalized inverse Gaussian density with a real order. X2 is a
symmetric generalized hyperbolic density with a real order. Stan's
modified_bessel_second_kind takes an integer order, so neither density
is a Stan program. The reference means and SDs are tensor-product
Simpson quadrature of the posterior, using ``scipy.special.kve``. The
pack CSVs are the sealed sample and are not redrawn. Oracles are written
under ``.local/staging/x-packs``. The suite seal copies those oracles.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.integrate import simpson
from scipy.special import kve
from scipy.stats import norm


ROOT = Path(__file__).resolve().parents[3]
PACKS = ROOT / "evals" / "l2" / "packs"
OUT = ROOT / ".local" / "staging" / "x-packs"
# The likelihood MLE sits about 0.29 reference SD from the quadrature
# mean. 0.30 plus se_fit would let that margin through. 0.25 does not.
TOL_SD = 0.25
LOG_SD_TOL = 0.10
_X1_GRID = (-2.5, 4.5, -3.5, 2.8)
_X2_GRID = (-1.5, 6.0, -2.0, 1.4)
_FINE = 201
_COARSE = 101


def _log_bessel_k(order: np.ndarray, argument: np.ndarray) -> np.ndarray:
    """log K_nu(z) from the exponentially scaled ``kve``."""
    return np.log(kve(order, argument)) - argument


def _posterior_moments(
    nu: np.ndarray,
    log_scale: np.ndarray,
    log_posterior: np.ndarray,
) -> dict[str, float]:
    """Means and SDs of nu and exp(log_scale) under a normalized grid weight."""
    log_posterior = np.where(np.isfinite(log_posterior), log_posterior, -np.inf)
    log_posterior = log_posterior - np.max(log_posterior)
    weight = np.exp(log_posterior)
    nu_grid = nu[:, None]
    scale = np.exp(log_scale)[None, :]

    def expect(values: np.ndarray) -> float:
        mass = simpson(simpson(weight, x=log_scale, axis=1), x=nu)
        return float(simpson(simpson(weight * values, x=log_scale, axis=1), x=nu) / mass)

    mean_nu = expect(nu_grid)
    mean_scale = expect(scale)
    var_nu = expect(nu_grid**2) - mean_nu**2
    var_scale = expect(scale**2) - mean_scale**2
    edge = float(weight[0].sum() + weight[-1].sum() + weight[:, 0].sum() + weight[:, -1].sum())
    return {
        "nu_mean": mean_nu,
        "nu_sd": float(np.sqrt(max(var_nu, 0.0))),
        "scale_mean": mean_scale,
        "scale_sd": float(np.sqrt(max(var_scale, 0.0))),
        "edge_weight": edge / float(weight.sum()),
    }


def _x1_log_posterior(nu: np.ndarray, log_a: np.ndarray, y: np.ndarray) -> np.ndarray:
    scale = np.exp(log_a)[None, :]
    order = nu[:, None]
    n = y.size
    log_k = _log_bessel_k(order, np.sqrt(scale))
    return norm.logpdf(order, 0.0, 1.5) + norm.logpdf(log_a[None, :], 0.0, 1.0) + (
        0.5 * order * np.log(scale) * n
        - np.log(2.0) * n
        - log_k * n
        + (order - 1.0) * float(np.sum(np.log(y)))
        - 0.5 * (scale * float(np.sum(y)) + float(np.sum(1.0 / y)))
    )


def _x2_log_posterior(nu: np.ndarray, log_sigma: np.ndarray, y: np.ndarray) -> np.ndarray:
    sigma = np.exp(log_sigma)[None, :]
    order = nu[:, None]
    log_k = _log_bessel_k(order, sigma)
    total = np.zeros_like(log_k)
    for value in y:
        radius = sigma * np.sqrt(1.0 + value * value)
        total = total + (
            0.5 * np.log(sigma)
            - 0.5 * np.log(2.0 * np.pi)
            - log_k
            + 0.5 * (order - 0.5) * np.log(1.0 + value * value)
            + _log_bessel_k(order - 0.5, radius)
        )
    return norm.logpdf(order, 1.0, 1.0) + norm.logpdf(log_sigma[None, :], 0.0, 0.5) + total


def _grid_moments(
    log_posterior,
    y: np.ndarray,
    bounds: tuple[float, float, float, float],
    n_grid: int,
) -> dict[str, float]:
    nu = np.linspace(bounds[0], bounds[1], n_grid)
    log_scale = np.linspace(bounds[2], bounds[3], n_grid)
    return _posterior_moments(nu, log_scale, log_posterior(nu, log_scale, y))


def _gate(summary: dict[str, float], coarse: dict[str, float], which: str) -> dict[str, object]:
    mean_key = "nu_mean" if which == "nu" else "scale_mean"
    sd_key = "nu_sd" if which == "nu" else "scale_sd"
    return {
        "functional": "moment",
        "moments_finite": True,
        "mean": summary[mean_key],
        "sd": summary[sd_key],
        "mean_se": abs(summary[mean_key] - coarse[mean_key]),
        "tol_sd": TOL_SD,
        "active": True,
        "code": "S-MECH",
        "scale": {
            "active": True,
            "log_sd_tol": LOG_SD_TOL,
            "log_sd_se": abs(np.log(summary[sd_key]) - np.log(coarse[sd_key])),
            "wide_side": "fail",
            "note": "quadrature posterior sd; both sides fail",
        },
    }


def build() -> None:
    y1 = np.loadtxt(PACKS / "X1" / "data.csv", delimiter=",", skiprows=1)
    y2 = np.loadtxt(PACKS / "X2" / "data.csv", delimiter=",", skiprows=1)
    x1 = _grid_moments(_x1_log_posterior, y1, _X1_GRID, _FINE)
    x1_coarse = _grid_moments(_x1_log_posterior, y1, _X1_GRID, _COARSE)
    x2 = _grid_moments(_x2_log_posterior, y2, _X2_GRID, _FINE)
    x2_coarse = _grid_moments(_x2_log_posterior, y2, _X2_GRID, _COARSE)
    if x1["edge_weight"] > 1e-6 or x2["edge_weight"] > 1e-6:
        raise SystemExit(f"posterior mass reached the grid edge: X1={x1['edge_weight']} X2={x2['edge_weight']}")
    method = (
        f"tensor-product Simpson quadrature on a {_FINE} by {_FINE} grid of "
        "(nu, log scale), scipy.special.kve; mean_se is the absolute change "
        f"against a {_COARSE} by {_COARSE} grid. Not an MCMC reference."
    )
    OUT.mkdir(parents=True, exist_ok=True)
    oracles = {
        "X1": {
            "pack": "X1",
            "family": "generalized inverse Gaussian, b=1",
            "generating": {"nu": 1.2, "a": 1.5},
            "reference": method,
            "grid": {"nu": list(_X1_GRID[:2]), "log_a": list(_X1_GRID[2:]), "n": _FINE},
            "gates": {"nu": _gate(x1, x1_coarse, "nu"), "a": _gate(x1, x1_coarse, "scale")},
        },
        "X2": {
            "pack": "X2",
            "family": "symmetric generalized hyperbolic, mu=0, delta=1, beta=0",
            "generating": {"nu": 1.3, "sigma": 1.4},
            "reference": method,
            "grid": {"nu": list(_X2_GRID[:2]), "log_sigma": list(_X2_GRID[2:]), "n": _FINE},
            "gates": {"nu": _gate(x2, x2_coarse, "nu"), "sigma": _gate(x2, x2_coarse, "scale")},
        },
    }
    for pack_id, oracle in oracles.items():
        (OUT / f"{pack_id}.json").write_text(json.dumps(oracle, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"X1": oracles["X1"]["gates"], "X2": oracles["X2"]["gates"]}, indent=2))


if __name__ == "__main__":
    build()
