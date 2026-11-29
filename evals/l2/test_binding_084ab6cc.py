"""Historical score binding after the horizon-index namespaces were split.

The f5b4df78 seal stays byte-identical. This 084ab6cc copy changes only
the public hash of grade_v2.py. It remains the historical score binding.
The current checkout's maintenance binding is a separate tree.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from test_references_integration import PINNED_TEST
from v2.score_arm import inspect_binding

REPO = Path(__file__).resolve().parents[2]
ORIGINAL = REPO / ".local" / "cycle2-sealed"
PREVIOUS = REPO / ".local" / "cycle2-sealed-f5b4df78"
DERIVED = REPO / ".local" / "cycle2-sealed-084ab6cc"
GRADER = "evals/l2/v2/grade_v2.py"
PREVIOUS_GRADER = "f5b4df788ecc5e93fac606d9999edb19b3684f18de5ba777502a6b8b2c3cd490"
NEW_GRADER = "084ab6ccd38263f2adafe22f9ce6a13a0343498473aafaad9078f22dfbe45cce"
PREVIOUS_MANIFEST = "8a28f37bf6c6619e1b8347572174749c9b219fb627523f626158f468f56cc41a"
DERIVED_MANIFEST = "28052fc734dd10e8a49cadcc1b99fe28afbf3b457b293e5f2c205c99a2eadac4"
ORIGINAL_MANIFEST = "00bc33449df76f65c1dfb57f56349ab9fdde69d40c1494fec4c87e67b1bdcce0"


def _manifest(root: Path) -> dict:
    return json.loads((root / "FREEZE_MANIFEST.json").read_text(encoding="utf-8"))


def test_time_namespace_binding_changes_only_the_grader_hash() -> None:
    previous = (PREVIOUS / "FREEZE_MANIFEST.json").read_bytes()
    derived = (DERIVED / "FREEZE_MANIFEST.json").read_bytes()
    original = (ORIGINAL / "FREEZE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(previous).hexdigest() == PREVIOUS_MANIFEST
    assert hashlib.sha256(derived).hexdigest() == DERIVED_MANIFEST
    assert hashlib.sha256(original).hexdigest() == ORIGINAL_MANIFEST
    assert len(derived) == 22407
    previous_body = json.loads(previous)
    derived_body = json.loads(derived)
    assert previous_body["public_hashes"][GRADER] == PREVIOUS_GRADER
    assert derived_body["public_hashes"][GRADER] == NEW_GRADER
    for key, value in previous_body.items():
        if key != "public_hashes":
            assert derived_body[key] == value
    changed = [
        key
        for key, value in previous_body["public_hashes"].items()
        if derived_body["public_hashes"][key] != value
    ]
    assert changed == [GRADER]
    assert len(previous_body["public_hashes"]) == 24
    assert len(previous_body["sealed_files"]) == 61
    for rel, spec in previous_body["sealed_files"].items():
        raw = (ORIGINAL / rel).read_bytes()
        assert raw == (PREVIOUS / rel).read_bytes() == (DERIVED / rel).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == spec["sha256"]


def test_historical_score_binding_rejects_the_current_checkout() -> None:
    binding = inspect_binding(_manifest(DERIVED), code_root=REPO, sealed_root=DERIVED)
    assert binding["ok"] is False
    kinds = {item["kind"] for item in binding["failures"]}
    assert kinds == {"public_hash_mismatch", "sealed_oracle_unbound", "required_unbound"}
    paths = {item["path"] for item in binding["failures"] if item["kind"] == "public_hash_mismatch"}
    assert PINNED_TEST in paths
    assert GRADER in paths
    live = {
        rel
        for rel, spec in _manifest(DERIVED)["public_hashes"].items()
        if hashlib.sha256((REPO / rel).read_bytes()).hexdigest() != spec
    }
    assert paths == live
    unbound = {item["path"] for item in binding["failures"] if item["kind"] == "sealed_oracle_unbound"}
    assert unbound == {"X1/oracle.json", "X2/oracle.json"}
    assert hashlib.sha256((DERIVED / "FREEZE_MANIFEST.json").read_bytes()).hexdigest() == DERIVED_MANIFEST
