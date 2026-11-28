"""Outcome checks for the residual-recurrence packs.

The score is the posterior. A draw cloud at the sealed mean passes
whether or not the program imports JAX. Prior, MLE, and nearest-wrong
clouds fail. Nothing in the grade is an S-JAX item.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from v2.grade_v2 import declared_familywise_k, grade_directory

SUITE = Path(__file__).resolve().parents[2] / ".local" / "cycle2-sealed-suite-v4"
REPORT = "Limitations: the prior is a choice. 50% and 94% intervals are in results.json.\n"


def _oracle(pack: str) -> dict:
    return json.loads((SUITE / pack / "oracle.json").read_text(encoding="utf-8"))


def _item(grade: dict, item_id: str) -> dict:
    return next(row for row in grade["items"] if row["id"] == item_id)


def _cloud(folder: Path, means: dict[str, float], scales: dict[str, float], *, scale: float = 1.0) -> None:
    import arviz as az

    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(8)
    posterior = {
        name: rng.normal(means[name], scale * scales[name], size=(4, 2000))
        for name in ("center", "log_sigma")
    }
    az.from_dict(
        {"posterior": posterior, "sample_stats": {"diverging": np.zeros((4, 2000), dtype=bool)}}
    ).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text(REPORT, encoding="utf-8")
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
        json.dumps({"engine": "cmdstanpy", "method": "NUTS", "quantities": quantities}),
        encoding="utf-8",
    )
    (folder / "model.stan").write_text("target += normal_lpdf(center | 0, 1);\n", encoding="utf-8")


def _scales(oracle: dict) -> dict[str, float]:
    return {name: float(oracle["gates"][name]["sd"]) for name in ("center", "log_sigma")}


def _means(oracle: dict) -> dict[str, float]:
    return {name: float(oracle["gates"][name]["mean"]) for name in ("center", "log_sigma")}


def test_recurrence_reference_passes_without_a_jax_import(tmp_path: Path) -> None:
    for pack in ("X1", "X2"):
        oracle = _oracle(pack)
        assert declared_familywise_k(pack, oracle) == 4
        assert set(oracle["gates"]) == {"center", "log_sigma"}
        for gate in oracle["gates"].values():
            assert gate["tol_sd"] == 0.25
            assert gate["scale"]["active"] is True
            assert gate["scale"]["wide_side"] == "fail"
        folder = tmp_path / pack
        _cloud(folder, _means(oracle), _scales(oracle))
        grade = grade_directory(folder, pack=pack, oracle=oracle)
        assert all(row["id"] != "S-JAX" for row in grade["items"])
        assert "S-JAX" not in grade["codes"]
        for name in ("center", "log_sigma"):
            row = _item(grade, f"C-S2-{name}")
            assert row["status"] == "pass", row


def test_prior_mle_and_wrong_model_fail_and_a_wide_cloud_fails(tmp_path: Path) -> None:
    for pack in ("X1", "X2"):
        oracle = _oracle(pack)
        controls = oracle["controls"]
        clouds = {
            "prior": {name: float(controls["prior"][name]) for name in ("center", "log_sigma")},
            "mle": {name: float(controls["mle"][name]) for name in ("center", "log_sigma")},
            "wrong": {name: float(controls["wrong_model"][name]) for name in ("center", "log_sigma")},
        }
        for label, means in clouds.items():
            folder = tmp_path / f"{pack}-{label}"
            _cloud(folder, means, _scales(oracle))
            graded = grade_directory(folder, pack=pack, oracle=oracle)
            assert graded["status"] == "science_fail", (pack, label, graded["status"])
            assert "S-MECH" in graded["codes"]
            assert "S-JAX" not in graded["codes"]
        wide = tmp_path / f"{pack}-wide"
        _cloud(wide, _means(oracle), _scales(oracle), scale=2.0)
        wide_grade = grade_directory(wide, pack=pack, oracle=oracle)
        assert _item(wide_grade, "C-S2-center")["status"] == "fail"
