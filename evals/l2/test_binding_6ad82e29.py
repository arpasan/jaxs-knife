"""Binding for the named_quantities interval reader.

The original seal and the 75af493 binding stay byte-identical. This copy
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
PREVIOUS = REPO / ".local" / "cycle2-sealed-75af493"
DERIVED = REPO / ".local" / "cycle2-sealed-6ad82e29b61e"
GRADER = "evals/l2/v2/grade_v2.py"
PREVIOUS_GRADER = "ee666a92822d63f8d1428dab559d0701b84c5bab98ebdc0016ddd9a5369a249f"
NEW_GRADER = "6ad82e29b61ebb33dadd82fcb80d5b9b3c5a989c03b6ac77b1db1cb79df6944d"
PREVIOUS_MANIFEST = "8686721bbba1599f531c371f161c85d81e7a606ee9ca3717dc02cff6aa7b3f87"
DERIVED_MANIFEST = "06044785d3a457dc2f43fc0bfb22edcfe7f8c8426db3d6745998709b66251b70"
ORIGINAL_MANIFEST = "00bc33449df76f65c1dfb57f56349ab9fdde69d40c1494fec4c87e67b1bdcce0"


def _manifest(root: Path) -> dict:
    return json.loads((root / "FREEZE_MANIFEST.json").read_text(encoding="utf-8"))


def test_interval_binding_changes_only_the_new_grader_hash() -> None:
    previous = (PREVIOUS / "FREEZE_MANIFEST.json").read_bytes()
    derived = (DERIVED / "FREEZE_MANIFEST.json").read_bytes()
    original = (ORIGINAL / "FREEZE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(previous).hexdigest() == PREVIOUS_MANIFEST
    assert hashlib.sha256(derived).hexdigest() == DERIVED_MANIFEST
    assert hashlib.sha256(original).hexdigest() == ORIGINAL_MANIFEST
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
    assert len(previous_body["sealed_files"]) == 61
    for rel, spec in previous_body["sealed_files"].items():
        raw = (ORIGINAL / rel).read_bytes()
        assert raw == (PREVIOUS / rel).read_bytes() == (DERIVED / rel).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == spec["sha256"]


def test_interval_binding_fails_closed_against_later_code(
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
    flipped_root = tmp_path / "flipped"
    shutil.copytree(DERIVED, flipped_root, symlinks=True)
    manifest_path = flipped_root / "FREEZE_MANIFEST.json"
    text = manifest_path.read_text(encoding="utf-8")
    needle = f'"{GRADER}": "{NEW_GRADER}"'
    assert text.count(needle) == 1
    manifest_path.write_text(text.replace(needle, f'"{GRADER}": "{"0" * 64}"', 1), encoding="utf-8")
    flipped = score_arm(tmp_path / "arm", sealed=flipped_root, code_root=REPO)
    assert flipped["binding"]["ok"] is False
    assert flipped["counts"]["unresolved"] == len(PACK_IDS)
    assert flipped["counts"]["pass"] == 0
    archived = score_arm(tmp_path / "archived", sealed=DERIVED, code_root=REPO)
    assert archived["binding"]["ok"] is False
    assert archived["counts"]["unresolved"] == len(PACK_IDS)
    assert archived["counts"]["pass"] == 0
    assert hashlib.sha256((DERIVED / "FREEZE_MANIFEST.json").read_bytes()).hexdigest() == DERIVED_MANIFEST
