"""Binding for the authorized grade_v2.py replacement.

The production seal stays byte-identical. Scoring uses a separate copy
whose only manifest difference is the public hash of grade_v2.py.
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
DERIVED = REPO / ".local" / "cycle2-sealed-75af493"
GRADER = "evals/l2/v2/grade_v2.py"
OLD_GRADER = "2908b1e1506c78ef938f73d8263866c9944463dc370afd69e5590ee87fc34d00"
NEW_GRADER = "ee666a92822d63f8d1428dab559d0701b84c5bab98ebdc0016ddd9a5369a249f"
ORIGINAL_MANIFEST = "00bc33449df76f65c1dfb57f56349ab9fdde69d40c1494fec4c87e67b1bdcce0"
DERIVED_MANIFEST = "8686721bbba1599f531c371f161c85d81e7a606ee9ca3717dc02cff6aa7b3f87"


def _manifest(root: Path) -> dict:
    return json.loads((root / "FREEZE_MANIFEST.json").read_text(encoding="utf-8"))


def test_derived_binding_changes_only_the_grader_hash() -> None:
    original_bytes = (ORIGINAL / "FREEZE_MANIFEST.json").read_bytes()
    derived_bytes = (DERIVED / "FREEZE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(original_bytes).hexdigest() == ORIGINAL_MANIFEST
    assert hashlib.sha256(derived_bytes).hexdigest() == DERIVED_MANIFEST
    original = json.loads(original_bytes)
    derived = json.loads(derived_bytes)
    assert original["public_hashes"][GRADER] == OLD_GRADER
    assert derived["public_hashes"][GRADER] == NEW_GRADER
    for key, value in original.items():
        if key != "public_hashes":
            assert derived[key] == value
    assert set(derived["public_hashes"]) == set(original["public_hashes"])
    changed = [
        key
        for key, value in original["public_hashes"].items()
        if derived["public_hashes"][key] != value
    ]
    assert changed == [GRADER]
    assert len(original["sealed_files"]) == 61
    for rel, spec in original["sealed_files"].items():
        raw = (ORIGINAL / rel).read_bytes()
        assert raw == (DERIVED / rel).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == spec["sha256"]
        assert len(raw) == spec["bytes"]


def test_archived_binding_fails_closed_against_later_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    derived = inspect_binding(_manifest(DERIVED), code_root=REPO, sealed_root=DERIVED)
    assert derived["ok"] is False
    assert any(
        item["kind"] == "public_hash_mismatch" and item["path"] == GRADER and item["manifest_sha256"] == NEW_GRADER
        for item in derived["failures"]
    )

    def boom(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise AssertionError("scientific grader ran after a binding failure")

    monkeypatch.setattr("v2.score_arm.grade_directory", boom)
    stale = score_arm(tmp_path / "original-seal", sealed=ORIGINAL, code_root=REPO)
    assert stale["binding"]["ok"] is False
    assert stale["counts"]["unresolved"] == len(PACK_IDS)
    assert stale["counts"]["pass"] == 0
    assert stale["counts"]["science_fail"] == 0
    assert any(
        item["kind"] == "public_hash_mismatch" and item["path"] == GRADER and item["manifest_sha256"] == OLD_GRADER
        for item in stale["binding"]["failures"]
    )

    flipped_root = tmp_path / "flipped-seal"
    shutil.copytree(DERIVED, flipped_root, symlinks=True)
    manifest_path = flipped_root / "FREEZE_MANIFEST.json"
    text = manifest_path.read_text(encoding="utf-8")
    needle = f'"{GRADER}": "{NEW_GRADER}"'
    assert text.count(needle) == 1
    manifest_path.write_text(text.replace(needle, f'"{GRADER}": "{"f" * 64}"', 1), encoding="utf-8")
    flipped = score_arm(tmp_path / "flipped-arm", sealed=flipped_root, code_root=REPO)
    assert flipped["binding"]["ok"] is False
    assert flipped["counts"]["unresolved"] == len(PACK_IDS)
    assert flipped["counts"]["pass"] == 0
    assert any(
        item["kind"] == "public_hash_mismatch" and item["path"] == GRADER
        for item in flipped["binding"]["failures"]
    )
    assert hashlib.sha256((ORIGINAL / "FREEZE_MANIFEST.json").read_bytes()).hexdigest() == ORIGINAL_MANIFEST
    assert hashlib.sha256((DERIVED / "FREEZE_MANIFEST.json").read_bytes()).hexdigest() == DERIVED_MANIFEST


def test_archived_binding_does_not_grade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise AssertionError("scientific grader ran on the archived binding")

    monkeypatch.setattr("v2.score_arm.grade_directory", boom)
    summary = score_arm(tmp_path / "archived", sealed=DERIVED, code_root=REPO)
    assert summary["binding"]["ok"] is False
    assert summary["counts"]["unresolved"] == len(PACK_IDS)
    assert summary["counts"]["pass"] == 0
    assert summary["counts"]["science_fail"] == 0
