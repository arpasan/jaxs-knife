"""Live NUTS: CmdStanPy and BlackJAX must both sample. No skips."""

from __future__ import annotations

from typing import Any, Dict, Mapping

import numpy as np

from live_nuts import ARTIFACTS, fit_blackjax, fit_stan, simulate_data, write_run

TRUTH = {"mu": 0.3, "sigma": 1.0}


def _assert_healthy(report: dict, engine: str) -> None:
    conv = report["convergence"]["rating"]
    assert conv in {"excellent", "good"}, f"{engine} convergence={conv}"
    n_div = report["diagnostics"]["convergence"]["divergences"]["count"]
    assert n_div == 0, f"{engine} divergences={n_div}"
    assert report["posterior_predictive"]["available"] is True


def _hdi(draws: np.ndarray, prob: float) -> tuple[float, float]:
    """Lowest-width interval containing ``prob`` of ``draws``."""
    x = np.sort(np.asarray(draws, dtype=float).ravel())
    n_in = max(int(np.ceil(prob * x.size)), 1)
    widths = x[n_in - 1 :] - x[: x.size - n_in + 1]
    i = int(np.argmin(widths))
    return float(x[i]), float(x[i + n_in - 1])


def _recovery(idata: Any, truth: Mapping[str, float], nominal: float = 0.94) -> Dict[str, Any]:
    """Check that each true value lies in the nominal HDI of its posterior."""
    rows: Dict[str, Any] = {}
    for name, value in truth.items():
        draws = np.asarray(idata.posterior[name].values, dtype=float).ravel()
        lo, hi = _hdi(draws, nominal)
        rows[name] = {"truth": value, "hdi": [lo, hi], "ok": lo <= value <= hi}
    return {"parameters": rows, "passed": all(r["ok"] for r in rows.values())}


def _assert_recovers(idata: object, engine: str) -> None:
    rec = _recovery(idata, TRUTH, nominal=0.94)
    assert rec["passed"] is True, f"{engine} coverage {rec}"


def test_live_cmdstan_nuts() -> None:
    y = simulate_data()
    idata, report = fit_stan(y)
    write_run("stan", idata, report)
    _assert_healthy(report, "stan")
    _assert_recovers(idata, "stan")
    assert (ARTIFACTS / "stan" / "inference_data.nc").exists()


def test_live_blackjax_nuts() -> None:
    y = simulate_data()
    idata, report = fit_blackjax(y)
    write_run("jax", idata, report)
    _assert_healthy(report, "jax")
    _assert_recovers(idata, "jax")
    assert (ARTIFACTS / "jax" / "inference_data.nc").exists()
