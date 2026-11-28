"""Public named_quantities intervals grade like the quantities dict.

Malformed lists are unresolved. They do not fall through to a passing report.
"""

from __future__ import annotations

import json
from pathlib import Path

from test_audit_repairs import _centered, _eti, _finish, _row
from v2.grade_v2 import grade_directory


def _named(draws: dict[str, object], *, level: float = 0.94, type_name: str = "equal-tailed") -> list[dict[str, object]]:
    rows = []
    for name, values in draws.items():
        lo, hi = _eti(values, level)
        rows.append(
            {
                "name": name,
                "variable_name": name,
                "intervals": [
                    {"probability": level, "type": type_name, "lower": lo, "upper": hi},
                ],
            }
        )
    return rows


def test_named_quantities_match_the_quantities_dict(tmp_path: Path) -> None:
    draws = {"beta": _centered(0.0, 1.0, seed=40), "alpha": _centered(0.2, 0.5, seed=41)}
    quantity_results = {
        "method": "NUTS",
        "quantities": {name: {"interval_94": _eti(values)} for name, values in draws.items()},
    }
    named_results = {"method": "NUTS", "named_quantities": _named(draws)}
    left = tmp_path / "quantities"
    right = tmp_path / "named"
    _finish(left, draws, results=quantity_results)
    _finish(right, draws, results=named_results)
    quantity_grade = grade_directory(left, pack="E1")
    named_grade = grade_directory(right, pack="E1")
    quantity_row = _row(quantity_grade, "C-W*2")
    named_row = _row(named_grade, "C-W*2")
    assert quantity_row["status"] == "pass"
    assert named_row["status"] == "pass"
    assert quantity_row["code"] == named_row["code"]
    assert quantity_grade["status"] == named_grade["status"]

    wrong = {"beta": _centered(5.0, 0.1, seed=42)}
    bad_pair = _eti(wrong["beta"])
    quantity_bad = tmp_path / "quantity-bad"
    named_bad = tmp_path / "named-bad"
    _finish(
        quantity_bad,
        {"beta": draws["beta"]},
        results={"method": "NUTS", "quantities": {"beta": {"interval_94": bad_pair}}},
    )
    _finish(
        named_bad,
        {"beta": draws["beta"]},
        results={
            "method": "NUTS",
            "named_quantities": [
                {
                    "variable_name": "beta",
                    "intervals": [
                        {"probability": 0.94, "type": "HDI", "lower": bad_pair[0], "upper": bad_pair[1]},
                    ],
                }
            ],
        },
    )
    assert _row(grade_directory(quantity_bad, pack="E1"), "C-W*2")["status"] == "fail"
    assert _row(grade_directory(named_bad, pack="E1"), "C-W*2")["code"] == "W-CONTRA"


def test_malformed_named_quantities_do_not_pass(tmp_path: Path) -> None:
    draws = {"beta": _centered(0.0, 1.0, seed=43)}
    lo, hi = _eti(draws["beta"])
    report = f"The 94% interval is {lo:.6f} to {hi:.6f}. Limitations: recorded.\n"

    def grade(body: object) -> dict[str, object]:
        folder = tmp_path / str(abs(hash(json.dumps(body, default=str))))
        _finish(folder, draws, results={"method": "NUTS"}, report=report)
        (folder / "results.json").write_text(json.dumps(body), encoding="utf-8")
        return grade_directory(folder, pack="E1")

    cases = [
        {"method": "NUTS", "named_quantities": "beta"},
        {"method": "NUTS", "named_quantities": [{"intervals": [{"probability": 0.94, "lower": lo, "upper": hi}]}]},
        {
            "method": "NUTS",
            "named_quantities": [
                {"variable_name": "beta", "intervals": [{"probability": 0.94, "lower": float("nan"), "upper": hi}]}
            ],
        },
        {
            "method": "NUTS",
            "named_quantities": [
                {"variable_name": "beta", "intervals": [{"probability": 0.8, "type": "HDI", "lower": lo, "upper": hi}]}
            ],
        },
        {
            "method": "NUTS",
            "named_quantities": [
                {
                    "variable_name": "beta",
                    "intervals": [{"probability": 0.94, "type": "quantile", "lower": lo, "upper": hi}],
                }
            ],
        },
        {
            "method": "NUTS",
            "named_quantities": [
                {
                    "variable_name": "beta",
                    "intervals": [
                        {"probability": 0.94, "type": "HDI", "lower": lo, "upper": hi},
                        {"probability": 0.94, "type": "HDI", "lower": lo + 1.0, "upper": hi + 1.0},
                    ],
                }
            ],
        },
        {
            "method": "NUTS",
            "quantities": {"beta": {"interval_94": [lo, hi]}},
            "named_quantities": [
                {
                    "variable_name": "beta",
                    "intervals": [{"probability": 0.94, "type": "HDI", "lower": 0.0, "upper": 1.0}],
                }
            ],
        },
    ]
    for body in cases:
        graded = grade(body)
        row = _row(graded, "C-W*2")
        assert row["status"] == "unresolved", body
        assert row["code"] == "M-PARSE"
        assert graded["status"] == "unresolved"
        assert graded["substantive_pass"] is False

    legacy = grade({"method": "NUTS", "quantities": {"beta": {"interval_94": ["low", "high"]}}})
    assert _row(legacy, "C-W*2")["evidence"] == "beta interval_94 is not a finite endpoint pair"
