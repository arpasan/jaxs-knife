"""Re-run X1 tempered SMC with 12 HMC mutations and the pilot-basin metric.

The first control pass used one mutation per stage. That is not the
positive control. This script does not redraw the bridge reference.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "evals" / "l2" / "packs" / "X1" / "data.npz"
GATES = ROOT / "evals" / "l2" / "v2" / "feasibility" / "x_v5_controls.json"
OUT = ROOT / "evals" / "l2" / "v2" / "feasibility" / "x1_smc.json"


def main() -> None:
    from evals.l2.v2.run_x_controls import _errors, _grade
    from evals.l2.v2.x_sensor import MEAN_ONLY, make_log_posterior, run_smc, sample_nuts

    payload = json.loads(GATES.read_text(encoding="utf-8"))
    oracle = payload["X1"]["oracle"] if "X1" in payload else payload["X1_partial"]["oracle"]
    reference = {name: {"mean": float(spec["mean"]), "sd": float(spec["sd"])} for name, spec in oracle["gates"].items()}
    with np.load(DATA) as loaded:
        public = {key: np.asarray(loaded[key]) for key in ("y", "s_x", "s_y")}
    pilot = sample_nuts(
        make_log_posterior(public, basin="plus"),
        seed=17,
        n_chains=4,
        warmup=400,
        draws=400,
        init=np.array([0.4, 1.8] + [0.0] * 16, dtype=np.float64),
    )
    metric = {"inverse_mass_matrix": np.maximum(pilot["inverse_mass_matrix"], 1e-4), "step_size": pilot["step_size"]}
    rows = []
    for n_particles in (2000, 4000):
        for seed in range(5):
            smc = run_smc(public, metric, seed=9000 + n_particles + seed, n_particles=n_particles)
            err = _errors(smc["moments"], reference, mean_only=set(MEAN_ONLY))
            grade = _grade("X1", smc["moments"], oracle)
            row = {
                "particles": n_particles,
                "seed": seed,
                "w_plus": smc["w_plus"],
                "seconds": smc["seconds"],
                "stages": smc["stages"],
                "tempering": smc["tempering"],
                "posterior_pass": grade["posterior_pass"],
                "moments": smc["moments"],
                **err,
            }
            rows.append(row)
            print(n_particles, seed, err, "w", round(smc["w_plus"], 4), "stages", smc["stages"], "pass", grade["posterior_pass"], "s", round(smc["seconds"], 2), flush=True)
    OUT.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
