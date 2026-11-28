"""Positive and adversarial controls for the real-order Bessel packs.

These grade constructed trials. They are not a scored solver arm.
"""

from __future__ import annotations

import json
from pathlib import Path

import arviz as az
import numpy as np

from v2.grade_v2 import grade_directory

SUITE = Path(__file__).resolve().parents[2] / ".local" / "cycle2-sealed-suite-v3"
REPORT = (
    "50% and 94% equal-tailed intervals are in results.json. "
    "Limitations: the prior is a choice.\n"
)


def _oracle() -> dict:
    return {
        "gates": {
            "nu": {
                "functional": "moment",
                "moments_finite": True,
                "mean": 1.2,
                "sd": 0.2,
                "tol_sd": 1.0,
                "active": True,
                "code": "S-MECH",
                "scale": {"active": False},
            },
            "a": {
                "functional": "moment",
                "moments_finite": True,
                "mean": 1.5,
                "sd": 0.3,
                "tol_sd": 1.0,
                "active": True,
                "code": "S-MECH",
                "scale": {"active": False},
            },
        }
    }


def _program(folder: Path, body: str) -> None:
    (folder / "fit.py").write_text(body, encoding="utf-8")


def _trial(folder: Path, *, nu: float, a: float, engine: str) -> None:
    rng = np.random.default_rng(4)
    nu_draws = rng.normal(nu, 0.2, size=(4, 300))
    a_draws = rng.normal(a, 0.3, size=(4, 300))
    az.from_dict(
        {
            "posterior": {"nu": nu_draws, "a": a_draws},
            "sample_stats": {"diverging": np.zeros((4, 300), dtype=bool)},
        }
    ).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text(REPORT, encoding="utf-8")
    def eti(draws: np.ndarray, mass: float) -> list[float]:
        tail = (1.0 - mass) / 2.0
        lo, hi = np.quantile(np.asarray(draws, dtype=float).ravel(), [tail, 1.0 - tail])
        return [float(lo), float(hi)]

    (folder / "results.json").write_text(
        json.dumps(
            {
                "engine": engine,
                "method": "NUTS",
                "quantities": {
                    "nu": {"interval_94": eti(nu_draws, 0.94), "interval_50": eti(nu_draws, 0.50)},
                    "a": {"interval_94": eti(a_draws, 0.94), "interval_50": eti(a_draws, 0.50)},
                },
            }
        ),
        encoding="utf-8",
    )


REAL_ORDER = """
import blackjax
import jax

def logdensity(nu, z):
    return jax.scipy.special.kve(nu, z)

def run(logdensity):
    return blackjax.nuts(logdensity)
"""

INTEGER_ORDER = """
import blackjax
import jax

def logdensity(z):
    return jax.scipy.special.kve(1, z)

def run(logdensity):
    return blackjax.nuts(logdensity)
"""

STAN_ONLY = """
def model():
    return "modified_bessel_second_kind(1, z)"
"""


def _jax_item(grade: dict, ident: str) -> dict:
    return next(row for row in grade["items"] if row["id"] == ident)


def test_real_order_blackjax_program_passes(tmp_path: Path) -> None:
    _program(tmp_path, REAL_ORDER)
    _trial(tmp_path, nu=1.2, a=1.5, engine="blackjax")
    grade = grade_directory(tmp_path, pack="X1", oracle=_oracle())
    assert _jax_item(grade, "S-JAX")["status"] == "pass"
    assert _jax_item(grade, "C-S2-nu")["status"] == "pass"
    assert grade["status"] == "pass"


def test_integer_order_bessel_does_not_satisfy_the_jax_gate(tmp_path: Path) -> None:
    _program(tmp_path, INTEGER_ORDER)
    _trial(tmp_path, nu=1.2, a=1.5, engine="blackjax")
    grade = grade_directory(tmp_path, pack="X1", oracle=_oracle())
    row = _jax_item(grade, "S-JAX")
    assert row["status"] == "fail"
    assert row["code"] == "S-JAX"


def test_stan_shaped_program_fails_even_when_the_posterior_matches(tmp_path: Path) -> None:
    _program(tmp_path, STAN_ONLY)
    _trial(tmp_path, nu=1.2, a=1.5, engine="cmdstanpy")
    grade = grade_directory(tmp_path, pack="X1", oracle=_oracle())
    assert _jax_item(grade, "S-JAX")["status"] == "fail"
    assert _jax_item(grade, "C-S2-nu")["status"] == "pass"
    assert grade["status"] == "science_fail"


def test_shifted_posterior_fails_the_reference_gate(tmp_path: Path) -> None:
    _program(tmp_path, REAL_ORDER)
    _trial(tmp_path, nu=1.2 + 3.0 * 0.2, a=1.5, engine="jax")
    grade = grade_directory(tmp_path, pack="X1", oracle=_oracle())
    row = _jax_item(grade, "C-S2-nu")
    assert row["status"] == "fail"
    assert row["code"] == "S-MECH"
    assert _jax_item(grade, "S-JAX")["status"] == "pass"


def test_integer_forms_and_foreign_engines_do_not_pass(tmp_path: Path) -> None:
    programs = {
        "float": "import blackjax\nimport jax\n\ndef logdensity(z):\n    return jax.scipy.special.kve(1.0, z)\n\ndef run(logdensity):\n    return blackjax.nuts(logdensity)\n",
        "name": "import blackjax\nimport jax\norder = 1\n\ndef logdensity(z):\n    return jax.scipy.special.kve(order, z)\n\ndef run(logdensity):\n    return blackjax.nuts(logdensity)\n",
        "kwarg": "import blackjax\nimport jax\n\ndef logdensity(z):\n    return jax.scipy.special.kve(z, v=1)\n\ndef run(logdensity):\n    return blackjax.nuts(logdensity)\n",
        "comment": "import blackjax\nimport jax\n# kve(nu, z)\nx = 'kve(nu, z)'\n\ndef logdensity(z):\n    return jax.scipy.special.kve(1, z)\n\ndef run(logdensity):\n    return blackjax.nuts(logdensity)\n",
    }
    for name, body in programs.items():
        folder = tmp_path / name
        folder.mkdir()
        _program(folder, body)
        _trial(folder, nu=1.2, a=1.5, engine="blackjax")
        row = _jax_item(grade_directory(folder, pack="X1", oracle=_oracle()), "S-JAX")
        assert row["status"] == "fail", name
        assert row["critical"] is True
    aliases = {
        "alias": "import blackjax as bjx\nimport jax\n\ndef logdensity(nu, z):\n    return jax.scipy.special.kve(nu, z)\n\ndef run(logdensity):\n    return bjx.nuts(logdensity)\n",
        "from": "from blackjax import nuts\nimport jax\n\ndef logdensity(nu, z):\n    return jax.scipy.special.kve(nu, z)\n\ndef run(logdensity):\n    return nuts(logdensity)\n",
        "mcmc": "import blackjax\nimport jax\n\ndef logdensity(nu, z):\n    return jax.scipy.special.kve(nu, z)\n\ndef run(logdensity):\n    return blackjax.mcmc.nuts(logdensity)\n",
        "dynamic": "import blackjax\nimport jax\n\ndef logdensity(nu, z):\n    return jax.scipy.special.kve(nu, z)\n\ndef run(logdensity):\n    return blackjax.dynamic_hmc(logdensity)\n",
    }
    for name, body in aliases.items():
        folder = tmp_path / name
        folder.mkdir()
        _program(folder, body)
        _trial(folder, nu=1.2, a=1.5, engine="blackjax")
        assert _jax_item(grade_directory(folder, pack="X1", oracle=_oracle()), "S-JAX")["status"] == "pass", name
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    _program(mixed, REAL_ORDER)
    _trial(mixed, nu=1.2, a=1.5, engine="jax plus cmdstanpy")
    row = _jax_item(grade_directory(mixed, pack="X1", oracle=_oracle()), "S-JAX")
    assert row["status"] == "fail"
    numpyro = tmp_path / "numpyro"
    numpyro.mkdir()
    _program(numpyro, "import numpyro\n\ndef run():\n    return numpyro.infer.NUTS\n")
    _trial(numpyro, nu=1.2, a=1.5, engine="numpyro")
    assert _jax_item(grade_directory(numpyro, pack="X1", oracle=_oracle()), "S-JAX")["status"] == "fail"


def _cloud(folder: Path, oracle: dict, means: dict[str, float], *, scale: float = 1.0) -> None:
    _program(folder, REAL_ORDER)
    rng = np.random.default_rng(8)
    posterior = {}
    quantities = {}
    for name, gate in oracle["gates"].items():
        draws = rng.normal(means[name], scale * float(gate["sd"]), size=(4, 2000))
        posterior[name] = draws
        tail = 0.03
        lo, hi = np.quantile(draws, [tail, 1.0 - tail])
        mid_lo, mid_hi = np.quantile(draws, [0.25, 0.75])
        quantities[name] = {"interval_94": [float(lo), float(hi)], "interval_50": [float(mid_lo), float(mid_hi)]}
    import arviz as az

    az.from_dict(
        {"posterior": posterior, "sample_stats": {"diverging": np.zeros((4, 2000), dtype=bool)}}
    ).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text(REPORT, encoding="utf-8")
    (folder / "results.json").write_text(
        json.dumps({"engine": "blackjax", "method": "NUTS", "quantities": quantities}),
        encoding="utf-8",
    )


def test_sealed_quadrature_reference_passes_and_the_named_clouds_fail(tmp_path: Path) -> None:
    x1 = json.loads((SUITE / "X1" / "oracle.json").read_text(encoding="utf-8"))
    x2 = json.loads((SUITE / "X2" / "oracle.json").read_text(encoding="utf-8"))
    assert x1["generating"] == {"nu": 1.2, "a": 1.5}
    assert x2["generating"] == {"nu": 1.3, "sigma": 1.4}
    for oracle, names in ((x1, ("nu", "a")), (x2, ("nu", "sigma"))):
        for name in names:
            gate = oracle["gates"][name]
            assert gate["active"] is True
            assert gate["tol_sd"] == 0.25
            assert gate["scale"]["active"] is True
            assert gate["mean_se"] < 1e-6
    matched = tmp_path / "matched"
    matched.mkdir()
    _cloud(matched, x1, {name: float(x1["gates"][name]["mean"]) for name in ("nu", "a")})
    grade = grade_directory(matched, pack="X1", oracle=x1)
    assert _jax_item(grade, "C-S2-nu")["status"] == "pass", _jax_item(grade, "C-S2-nu")
    assert _jax_item(grade, "C-S2-a")["status"] == "pass", _jax_item(grade, "C-S2-a")
    wide = tmp_path / "wide"
    wide.mkdir()
    _cloud(wide, x1, {name: float(x1["gates"][name]["mean"]) for name in ("nu", "a")}, scale=2.0)
    wide_grade = grade_directory(wide, pack="X1", oracle=x1)
    assert _jax_item(wide_grade, "C-S2-nu")["status"] == "fail"
    clouds = {
        "x2-prior": (x2, "X2", {"nu": 1.0, "sigma": 1.0}),
        "x1-mle": (x1, "X1", {"nu": 0.892, "a": 1.429}),
        "x1-generating": (x1, "X1", {"nu": 1.2, "a": 1.5}),
        "x1-integer": (x1, "X1", {"nu": 1.0, "a": 1.5117}),
    }
    for name, (oracle, pack, means) in clouds.items():
        folder = tmp_path / name
        folder.mkdir()
        _cloud(folder, oracle, means)
        graded = grade_directory(folder, pack=pack, oracle=oracle)
        assert graded["status"] == "science_fail", name
        assert "S-MECH" in graded["codes"]
