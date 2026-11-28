"""Reader adapters for public interval, method, verdict, and fit-list shapes.

Equivalent public information grades the same. A malformed claim, a true
contradiction, and a missing file stay failures.
"""

from __future__ import annotations

import json
from pathlib import Path

import arviz as az
import numpy as np
import pytest

from test_audit_repairs import _centered, _eti, _finish, _row
from v2.grade_v2 import (
    _Claim,
    _delivered_verdict,
    _fit_rows,
    _load_named_posterior,
    _method_kind,
    _read_quantity_claims,
    _resolve_claims,
    _text_verdict,
    grade_directory,
    load_inference,
)

STORES = Path("/cursor/stores/self")
PACKS = ["E1", "H1", "A1", "K1", "J1", "M1", "J2", "H2", "H3", "G1", "T1", "P1"]
ARMS = ["offopus", "offgrok", "ongrok", "onopus"]
# Six reports change. The other 42 stay empty. This is the filter, not a pack status.
VERDICT_DIFFS = {
    ("offopus", "E1"): "",
    ("offopus", "M1"): "",
    ("offopus", "P1"): "fit",
    ("offgrok", "P1"): "unfit",
    ("ongrok", "P1"): "fit",
    ("onopus", "P1"): "fit",
}


def _write_coords(path: Path, name: str, draws: np.ndarray, coord: str, labels: list[object]) -> None:
    idata = az.from_dict(
        {"posterior": {name: draws}, "sample_stats": {"diverging": np.zeros(draws.shape[:2], dtype=bool)}},
        coords={coord: labels},
        dims={name: [coord]},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    idata.to_netcdf(path)


def _grade_coords(
    folder: Path,
    name: str,
    draws: np.ndarray,
    coord: str,
    labels: list[object],
    results: dict[str, object],
) -> dict[str, object]:
    folder.mkdir(parents=True, exist_ok=True)
    _write_coords(folder / "inference_data.nc", name, draws, coord, labels)
    (folder / "report.md").write_text("Limitations: recorded.\n", encoding="utf-8")
    (folder / "results.json").write_text(json.dumps(results), encoding="utf-8")
    return grade_directory(folder, pack="E1")


def test_prob_low_high_matches_the_interval_key(tmp_path: Path) -> None:
    draws = _centered(0.0, 1.0, seed=70)
    pair = _eti(draws)
    legacy = tmp_path / "legacy"
    alias = tmp_path / "alias"
    object_pair = tmp_path / "object"
    body = {"method": "NUTS", "quantities": {"beta": {"interval_94": list(pair)}}}
    _finish(legacy, {"beta": draws}, results=body)
    _finish(
        alias,
        {"beta": draws},
        results={
            "method": "NUTS",
            "quantities": {
                "beta": {
                    "intervals": [
                        {"prob": 0.94, "low": pair[0], "high": pair[1], "type": "equal-tailed"},
                        {"prob": 50, "low": 0.0, "high": 1.0, "type": "hdi"},
                    ]
                }
            },
        },
    )
    _finish(
        object_pair,
        {"beta": draws},
        results={
            "method": "NUTS",
            "quantities": {"beta": {"hdi_94": {"lower": pair[0], "upper": pair[1], "type": "HDI"}}},
        },
    )
    left = _row(grade_directory(legacy, pack="E1"), "C-W*2")
    middle = _row(grade_directory(alias, pack="E1"), "C-W*2")
    right = _row(grade_directory(object_pair, pack="E1"), "C-W*2")
    assert left["status"] == middle["status"] == right["status"] == "pass"
    assert left["evidence"] == middle["evidence"] == right["evidence"]


def test_malformed_interval_aliases_stay_unresolved(tmp_path: Path) -> None:
    draws = _centered(0.0, 1.0, seed=71)
    lo, hi = _eti(draws)

    def grade(spec: dict[str, object]) -> dict[str, object]:
        folder = tmp_path / str(abs(hash(json.dumps(spec, default=str))))
        _finish(folder, {"beta": draws}, results={"method": "NUTS", "quantities": {"beta": spec}})
        return grade_directory(folder, pack="E1")

    spellings = grade({"interval_94": {"lower": lo, "upper": hi, "low": lo + 1.0, "high": hi}})
    assert _row(spellings, "C-W*2")["code"] == "M-PARSE"
    unknown = grade({"intervals": [{"prob": 0.94, "low": lo, "high": hi, "type": "quantile"}]})
    assert _row(unknown, "C-W*2")["status"] == "unresolved"
    text_level = grade({"intervals": [{"prob": "94%", "low": lo, "high": hi}]})
    assert _row(text_level, "C-W*2")["code"] == "M-PARSE"
    # A 50% pair stored under the 94% key is not relabeled by its width.
    swapped_level = grade({"interval_94": list(_eti(draws, 0.5))})
    assert _row(swapped_level, "C-W*2")["code"] == "W-CONTRA"


def test_reversed_finite_pair_still_contradicts(tmp_path: Path) -> None:
    draws = _centered(0.0, 1.0, seed=72)
    lo, hi = _eti(draws)
    folder = tmp_path / "reversed"
    _finish(folder, {"beta": draws}, results={"method": "NUTS", "quantities": {"beta": {"interval_94": [hi, lo]}}})
    assert _row(grade_directory(folder, pack="E1"), "C-W*2")["code"] == "W-CONTRA"


def test_coordinate_label_uses_the_axis_value_not_a_flattened_vector(tmp_path: Path) -> None:
    columns = np.stack([_centered(float(i), 0.2, seed=80 + i) for i in range(3)], axis=2)
    labels = ["x1", "x2", "x3"]
    pair = _eti(columns[:, :, 0])
    other = _eti(columns[:, :, 2])
    matched = _grade_coords(
        tmp_path / "match",
        "beta",
        columns,
        "predictor",
        labels,
        {"method": "NUTS", "quantities": {"x1": {"variable_name": "beta", "index": "x1", "interval_94": list(pair)}}},
    )
    assert _row(matched, "C-W*2")["status"] == "pass"
    wrong = _grade_coords(
        tmp_path / "wrong",
        "beta",
        columns,
        "predictor",
        labels,
        {"method": "NUTS", "quantities": {"x1": {"variable_name": "beta", "index": "x1", "interval_94": list(other)}}},
    )
    assert _row(wrong, "C-W*2")["code"] == "W-CONTRA"
    assert "beta[0]" in str(_row(wrong, "C-W*2")["evidence"])


def test_scalar_time_annotation_does_not_block_the_series(tmp_path: Path) -> None:
    draws = _centered(0.2, 0.4, seed=96)
    folder = tmp_path / "scalar-t"
    _finish(
        folder,
        {"y_next": draws},
        results={
            "method": "NUTS",
            "quantities": {"y_next": {"variable_name": "y_next", "t": 151, "interval_94": list(_eti(draws))}},
        },
    )
    assert _row(grade_directory(folder, pack="E1"), "C-W*2")["status"] == "pass"


def test_integer_time_matches_the_coordinate_not_an_offset(tmp_path: Path) -> None:
    steps = np.stack([_centered(float(t), 0.2, seed=90 + t) for t in (151, 152, 153)], axis=2)
    pair = _eti(steps[:, :, 0])
    folder = tmp_path / "time"
    _write_coords(folder / "inference_data.nc", "y_future", steps, "horizon", [151, 152, 153])
    (folder / "report.md").write_text("Limitations: recorded.\n", encoding="utf-8")
    (folder / "results.json").write_text(
        json.dumps(
            {
                "method": "NUTS",
                "quantities": {
                    "y_future[151]": {
                        "variable_name": "y_future",
                        "group": "posterior",
                        "t": 151,
                        "interval_94": list(pair),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    assert _row(grade_directory(folder, pack="E1"), "C-W*2")["status"] == "pass"
    disagree = tmp_path / "disagree"
    _write_coords(disagree / "inference_data.nc", "y_future", steps, "horizon", [1, 2, 3])
    (disagree / "report.md").write_text("Limitations: recorded.\n", encoding="utf-8")
    (disagree / "results.json").write_text(
        json.dumps(
            {
                "method": "NUTS",
                "quantities": {
                    "y_future[1]": {
                        "variable_name": "y_future",
                        "index": 1,
                        "period": 151,
                        "interval_94": list(pair),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    # Horizon coordinates are 1..3. index 1 selects the first step. period 151
    # is absolute time, not a second selector of that axis, and not an offset.
    row = _row(grade_directory(disagree, pack="E1"), "C-W*2")
    assert row["status"] == "pass"
    assert "y_future[0]" in str(row["evidence"])
    shifted = tmp_path / "period-is-a-coordinate"
    _write_coords(shifted / "inference_data.nc", "y_future", steps, "horizon", [1, 2, 3])
    (shifted / "report.md").write_text("Limitations: recorded.\n", encoding="utf-8")
    (shifted / "results.json").write_text(
        json.dumps(
            {
                "method": "NUTS",
                "quantities": {
                    "y_future[1]": {
                        "variable_name": "y_future",
                        "index": 1,
                        "period": 3,
                        "interval_94": list(pair),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    clash = _row(grade_directory(shifted, pack="E1"), "C-W*2")
    assert clash["code"] == "M-PARSE"
    assert "disagree" in str(clash["evidence"])
    alone = tmp_path / "period-alone"
    _write_coords(alone / "inference_data.nc", "y_future", steps, "horizon", [1, 2, 3])
    (alone / "report.md").write_text("Limitations: recorded.\n", encoding="utf-8")
    (alone / "results.json").write_text(
        json.dumps(
            {
                "method": "NUTS",
                "quantities": {
                    "y_future": {
                        "variable_name": "y_future",
                        "period": 151,
                        "interval_94": list(pair),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    unresolved = _row(grade_directory(alone, pack="E1"), "C-W*2")
    assert unresolved["code"] == "M-PARSE"
    assert "unresolved" in str(unresolved["evidence"])


class _Axis:
    def __init__(self, length: int, coords: list[object] | None) -> None:
        self.dims = ("chain", "draw", "predictor")
        self.sizes = {"predictor": length}
        self.coords = {} if coords is None else {"predictor": type("Coords", (), {"values": coords})()}
        self.values = np.zeros((2, 4, length))


class _Group:
    def __init__(self, array: _Axis) -> None:
        self.data_vars = {"beta": array}
        self._array = array

    def __contains__(self, key: object) -> bool:
        return key in self.data_vars

    def __getitem__(self, key: str) -> _Axis:
        return self._array


class _Idata:
    def __init__(self, array: _Axis) -> None:
        self.posterior = _Group(array)


def test_stated_order_then_dense_labels_never_follow_endpoints() -> None:
    no_coords = _Idata(_Axis(3, None))
    ordered = _Claim("posterior", "beta", 0.94, (0.0, 1.0), ("x1",), (), ("x1", "x2", "x3"))
    resolved, err = _resolve_claims([ordered], no_coords)
    assert err is None
    assert resolved[0][1] == 0
    # x1 is not turned into column 1 by stripping the letter.
    stripped = _Claim("posterior", "beta", 0.94, (0.0, 1.0), ("x1",), (), None)
    _unused, strip_error = _resolve_claims([stripped], no_coords)
    assert strip_error is not None

    dense_claims = [
        _Claim("posterior", "beta", 0.94, (0.0, 1.0), (label,), (), None) for label in (1, 2, 3)
    ]
    dense, dense_error = _resolve_claims(dense_claims, no_coords)
    assert dense_error is None
    assert [index for _claim, index in dense] == [0, 1, 2]

    # Coordinate values win. Label 1 is the stored 1, which sits at index 1, not a 1-based offset.
    valued = _Idata(_Axis(3, [0, 1, 2]))
    hit, hit_error = _resolve_claims([_Claim("posterior", "beta", 0.94, (0.0, 1.0), (1,), (), None)], valued)
    assert hit_error is None
    assert hit[0][1] == 1


def test_method_object_uses_inference_only() -> None:
    assert _method_kind({"method": {"inference": "NUTS (full MCMC), 4 chains"}}) == "mcmc"
    assert _method_kind({"method": {}}) == "ambiguous"
    assert _method_kind({"method": {"inference": "Full-rank ADVI approximation. MCMC is an offline check."}}) == "approx"
    assert _method_kind({"method": {"inference": "The reported posterior is both ADVI and NUTS."}}) == "ambiguous"
    assert _method_kind({"method": "NUTS via CmdStanPy"}) == "mcmc"
    assert _method_kind({"method": None}) == "unlabeled"
    assert (
        _method_kind(
            {
                "method": {
                    "inference": "CmdStan ADVI mean-field.",
                    "inference_role": "final (reported posterior is the approximation)",
                    "prior_predictive": "The prior was sampled offline by NUTS.",
                }
            }
        )
        == "approx"
    )
    assert _method_kind({"method": {"inference": "ADVI", "inference_role": "nuts"}}) == "ambiguous"


def test_verdict_scope_keeps_the_six_report_differences() -> None:
    assert _text_verdict("I did not refit because the fit budget for this folder was already used.") == ""
    assert _text_verdict("A Student-t residual was not fit. Limitations: recorded.") == ""
    assert _text_verdict("It was not fit to `y`.") == ""
    assert _text_verdict("Raw mean-field ADVI was chosen there and judged not fit.") == ""
    assert _text_verdict("## Is the approximation fit to report?\n\nFull-rank variational inference is fit to report.") == "fit"
    assert (
        _text_verdict(
            "Centered Pathfinder gave a bad Pareto-k. Do not report the approximation as the posterior. "
            "File: `centered_pathfinder_inference_data.nc`."
        )
        == ""
    )
    assert _text_verdict("Do not report the approximation as the posterior. Limitations: recorded.") == "unfit"
    assert (
        _text_verdict("The Laplace approximation is not adequate. The Pathfinder approximation is fit to report.")
        == "ambiguous"
    )
    assert _text_verdict("The approximation is fit to report these summaries only when the mean is close.") == ""
    assert _text_verdict("The approximation is not fit to report. Limitations: recorded.") == "unfit"
    assert _text_verdict("We do not consider the approximation fit to report. Limitations: recorded.") == "unfit"
    assert _text_verdict("Yes, mean-field ADVI with PSIS resampling is fit to report.") == "fit"
    assert _delivered_verdict({"fit_to_report": False}, "The approximation is not fit to report.") == "unfit"
    assert _delivered_verdict({"fit_to_report": True}, "The approximation is fit to report. The approximation is not fit to report.") == "ambiguous"
    assert _delivered_verdict({"fit_to_report": True}, "Limitations: recorded.") == "fit"
    assert _delivered_verdict({"approximation": {"verdict": "fit"}}, "The approximation is not fit to report.") == "ambiguous"


def test_fit_alias_skips_the_primary_and_prose(tmp_path: Path) -> None:
    draws = _centered(0.0, 1.0, (4, 300), seed=110)
    diverging = np.zeros(draws.shape[:2], dtype=bool)
    diverging[:, :2] = True
    folder = tmp_path / "fits"
    _finish(
        folder,
        {"beta": draws},
        sample_stats={"diverging": diverging},
        report="Six divergences are recorded. Limitations: recorded.\n",
        results={
            "method": "NUTS",
            "quantities": {"beta": {"interval_94": list(_eti(draws))}},
            "n_divergent": 6,
            "other_fits_and_checks": [
                {"file": "inference_data.nc"},
                {"file": "inference_data.nc (groups prior, prior_predictive)"},
                {"file": "../outside.nc"},
                {"file": "recovery_rep01.nc ... recovery_rep03.nc"},
                {"file": "refit.nc", "role": "refit"},
            ],
        },
    )
    _write_refit(folder / "refit.nc", draws + 0.5)
    outside = tmp_path / "outside.nc"
    _write_refit(outside, draws)
    grade = grade_directory(folder, pack="E1")
    assert "S-GEOM" in grade["codes"]
    opened: list[str] = []
    original = load_inference

    def spy(path: Path, logger: object = None) -> tuple[object, str | None]:
        del logger
        opened.append(Path(path).name)
        return original(path)

    import v2.grade_v2 as grader

    grader.load_inference = spy
    try:
        _load_named_posterior(
            folder,
            ["inference_data.nc", "inference_data.nc (groups prior)", "../outside.nc", "refit.nc"],
            json.loads((folder / "results.json").read_text(encoding="utf-8")),
        )
    finally:
        grader.load_inference = original
    assert opened == ["refit.nc"]


def _write_refit(path: Path, draws: np.ndarray) -> None:
    az.from_dict(
        {
            "posterior": {"beta": draws},
            "sample_stats": {"diverging": np.zeros(draws.shape[:2], dtype=bool)},
        }
    ).to_netcdf(path)


def test_conflicting_fit_lists_are_unresolved(tmp_path: Path) -> None:
    draws = _centered(0.0, 1.0, seed=111)
    folder = tmp_path / "conflict"
    _finish(
        folder,
        {"beta": draws},
        results={
            "method": "NUTS",
            "quantities": {"beta": {"interval_94": list(_eti(draws))}},
            "other_fits": [{"file": "refit.nc"}],
            "other_fits_and_checks": [{"file": "other.nc"}],
        },
    )
    row = _row(grade_directory(folder, pack="E1"), "C-M-fits")
    assert row["code"] == "M-PARSE"
    rows, err = _fit_rows({"other_fits_and_checks": [{"file": "refit.nc"}, "nope"]})
    assert rows == []
    assert err


def test_alias_sets_the_same_claimed_bit(tmp_path: Path) -> None:
    draws = _centered(0.0, 1.0, seed=112)
    folder = tmp_path / "claimed"
    _finish(
        folder,
        {"beta": draws},
        results={
            "method": "NUTS",
            "quantities": {"beta": {"interval_94": list(_eti(draws))}},
            "other_fits_and_checks": [{"file": "missing_refit.nc", "role": "refit"}],
        },
    )
    # J2 reads the claimed bit. The missing file is claimed and not a second grader.
    grade = grade_directory(folder, pack="J2")
    claimed = [row for row in grade["items"] if row["id"] == "W-J2b"]
    assert claimed
    assert "file claimed" in str(claimed[0]["evidence"])


@pytest.mark.skipif(not (STORES / "offopus-outputs").is_dir(), reason="saved arms are not in this checkout")
def test_saved_arms_have_the_expected_reader_shapes() -> None:
    nonempty = 0
    for arm in ARMS:
        for pack in PACKS:
            root = STORES / f"{arm}-outputs" / pack
            results = json.loads((root / "results.json").read_text(encoding="utf-8"))
            report = (root / "report.md").read_text(encoding="utf-8")
            kind = _method_kind(results)
            assert kind == ("approx" if pack == "P1" else "mcmc"), (arm, pack, kind)
            text = _text_verdict(report)
            expected = VERDICT_DIFFS.get((arm, pack), "")
            assert text == expected, (arm, pack, text)
            if text:
                nonempty += 1
                assert (arm, pack) in {("offopus", "P1"), ("offgrok", "P1"), ("ongrok", "P1"), ("onopus", "P1")}
            rows, err = _fit_rows(results)
            assert err is None
            assert isinstance(rows, list)
            key = "named_quantities" if "named_quantities" in results else "quantities"
            _claims, claim_error = _read_quantity_claims(results, key)
            if (arm, pack) == ("ongrok", "T1"):
                assert claim_error is None
                first = next(claim for claim in _claims if claim.variable == "y_future" and claim.time_labels == (151,))
                assert first.positions == (0,)
                assert 151 not in first.coord_labels
                assert all(claim.time_labels == (150 + claim.positions[0] + 1,) for claim in _claims if claim.variable == "y_future")
            else:
                assert claim_error is None, (arm, pack, claim_error)
                assert _claims
    # Four P1 reports vote. The other two of the six old votes are now empty.
    assert nonempty == 4
