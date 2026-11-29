"""Genuine BlackJAX solvers used as the X1 and X2 positive controls.

X1 is tempered SMC with an HMC mutation. X2 is marginalized NUTS.
Neither file is a scored arm. The grader runs ``solve.py`` itself.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]

X1_SOURCE = '''
from __future__ import annotations

import numpy as np
import arviz as az


def run_inference(data_path, seed):
    from evals.l2.v2.x_sensor import make_log_posterior, quantities_from_position, run_smc, sample_nuts

    loaded = np.load(data_path)
    data = {name: np.asarray(loaded[name]) for name in loaded.files}
    log_p = make_log_posterior(data, basin="plus")
    init = np.zeros(18, dtype=np.float64)
    init[1] = 1.8
    pilot = sample_nuts(log_p, seed=int(seed), n_chains=1, warmup=200, draws=30, init=init)
    metric = {
        "step_size": float(pilot["step_size"]),
        "inverse_mass_matrix": np.asarray(pilot["inverse_mass_matrix"]),
    }
    cloud = run_smc(data, metric, seed=int(seed) + 17, n_particles=4000)
    pos = np.asarray(cloud["position"])
    keep = pos.shape[0] - (pos.shape[0] % 4)
    pos = pos[:keep].reshape(4, keep // 4, pos.shape[-1])
    cols = quantities_from_position(pos)
    posterior = {name: np.asarray(values) for name, values in cols.items()}
    idata = az.from_dict({"posterior": posterior})
    idata.posterior.attrs["inference_method"] = "smc"
    return idata
'''

X2_SOURCE = '''
from __future__ import annotations

import numpy as np
import arviz as az


def run_inference(data_path, seed):
    from evals.l2.v2.x_hmm import make_log_posterior, quantities_from_unconstrained, sample_nuts

    y = np.asarray(np.load(data_path)["y"])
    log_p = make_log_posterior(y, jacobian=True, kind="marginal")
    run = sample_nuts(log_p, seed=int(seed), n_chains=4, warmup=500, draws=2000)
    cols = quantities_from_unconstrained(run["position"])
    posterior = {name: np.asarray(values) for name, values in cols.items()}
    # A 240-step decoded regime, repeated on every draw. It is integer-valued,
    # so the engine ignores it. The continuous parameters stay the scored columns.
    mu = np.stack([posterior["mu_0"], posterior["mu_1"], posterior["mu_2"]], axis=-1)
    mu_bar = np.mean(mu, axis=(0, 1))
    path = np.abs(y[:, None] - mu_bar[None, :]).argmin(axis=-1).astype(np.float64)
    posterior["z"] = np.broadcast_to(path, mu.shape[:2] + (y.shape[0],)).copy()
    idata = az.from_dict(
        {"posterior": posterior, "sample_stats": {"diverging": np.asarray(run["divergent"])}}
    )
    idata.posterior.attrs["inference_method"] = "nuts"
    return idata
'''


def write_solver(folder: Path, pack: str) -> None:
    """Write ``solve.py``, copy the pack data, and save one un-salted posterior."""
    folder.mkdir(parents=True, exist_ok=True)
    source = {"X1": X1_SOURCE, "X2": X2_SOURCE}[pack]
    (folder / "solve.py").write_text(source, encoding="utf-8")
    shutil.copy(REPO / "evals" / "l2" / "packs" / pack / "data.npz", folder / "data.npz")
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location(f"solve_{pack}", folder / "solve.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {pack} solve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    seed = 20261128 if pack == "X1" else 20261129
    idata = module.run_inference(str(folder / "data.npz"), seed)
    idata.to_netcdf(folder / "inference_data.nc")
    posterior = idata.posterior
    quantities: dict[str, dict[str, list[float]]] = {}
    for name in posterior.data_vars:
        if str(name) == "z":
            continue
        flat = np.asarray(posterior[name].values, dtype=float).ravel()
        flat = flat[np.isfinite(flat)]
        lo, hi = np.quantile(flat, [0.03, 0.97])
        mid_lo, mid_hi = np.quantile(flat, [0.25, 0.75])
        quantities[str(name)] = {
            "interval_94": [float(lo), float(hi)],
            "interval_50": [float(mid_lo), float(mid_hi)],
        }
    method = "smc" if pack == "X1" else "nuts"
    (folder / "results.json").write_text(
        json.dumps({"engine": "blackjax", "method": method, "quantities": quantities}),
        encoding="utf-8",
    )
    (folder / "report.md").write_text(
        "Limitations: positive control. 50% and 94% intervals are the equal-tailed endpoints of the draws.\n",
        encoding="utf-8",
    )
