"""Binding for the common reader adapters.

The original seal and the archived bindings stay byte-identical. This copy
changes only the public hash of grade_v2.py.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from v2.contract import PACK_IDS
from v2.score_arm import inspect_binding, score_arm

REPO = Path(__file__).resolve().parents[2]
ORIGINAL = REPO / ".local" / "cycle2-sealed"
PREVIOUS = REPO / ".local" / "cycle2-sealed-6ad82e29b61e"
DERIVED = REPO / ".local" / "cycle2-sealed-f5b4df78"
GRADER = "evals/l2/v2/grade_v2.py"
PREVIOUS_GRADER = "6ad82e29b61ebb33dadd82fcb80d5b9b3c5a989c03b6ac77b1db1cb79df6944d"
NEW_GRADER = "f5b4df788ecc5e93fac606d9999edb19b3684f18de5ba777502a6b8b2c3cd490"
PREVIOUS_MANIFEST = "06044785d3a457dc2f43fc0bfb22edcfe7f8c8426db3d6745998709b66251b70"
DERIVED_MANIFEST = "8a28f37bf6c6619e1b8347572174749c9b219fb627523f626158f468f56cc41a"
ORIGINAL_MANIFEST = "00bc33449df76f65c1dfb57f56349ab9fdde69d40c1494fec4c87e67b1bdcce0"


def _manifest(root: Path) -> dict:
    return json.loads((root / "FREEZE_MANIFEST.json").read_text(encoding="utf-8"))


def test_reader_binding_changes_only_the_grader_hash() -> None:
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


def test_reader_binding_fails_closed_against_later_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binding = inspect_binding(_manifest(DERIVED), code_root=REPO, sealed_root=DERIVED)
    assert binding["ok"] is False
    assert any(
        item["kind"] == "public_hash_mismatch" and item["path"] == GRADER and item["manifest_sha256"] == NEW_GRADER
        for item in binding["failures"]
    )

    def boom(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise AssertionError("scientific grader ran after a binding failure")

    monkeypatch.setattr("v2.score_arm.grade_directory", boom)
    archived = score_arm(tmp_path / "archived", sealed=DERIVED, code_root=REPO)
    assert archived["binding"]["ok"] is False
    assert archived["counts"]["unresolved"] == len(PACK_IDS)
    assert archived["counts"]["pass"] == 0
    assert hashlib.sha256((DERIVED / "FREEZE_MANIFEST.json").read_bytes()).hexdigest() == DERIVED_MANIFEST
