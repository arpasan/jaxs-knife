"""Maintenance binding for the authorized integration-test edit.

This is not the historical score binding. Manifest 28052fc7 stays the
record of the 084ab6cc grades. This tree updates only the public pin of
the integration test. The digest below is safe to name here because this
file is not one of the public pins.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from test_references_integration import PINNED_TEST
from v2.contract import PACK_IDS
from v2.score_arm import inspect_binding, score_arm

REPO = Path(__file__).resolve().parents[2]
ORIGINAL = REPO / ".local" / "cycle2-sealed"
HISTORICAL = REPO / ".local" / "cycle2-sealed-084ab6cc"
MAINTENANCE = REPO / ".local" / "cycle2-sealed-maintenance"
GRADER = "evals/l2/v2/grade_v2.py"
GRADER_HASH = "084ab6ccd38263f2adafe22f9ce6a13a0343498473aafaad9078f22dfbe45cce"
HISTORICAL_MANIFEST = "28052fc734dd10e8a49cadcc1b99fe28afbf3b457b293e5f2c205c99a2eadac4"
MAINTENANCE_MANIFEST = "0f53ab2d4142687c98fce3dd88ef0f92322c2accf02e3cd220601b09e78c024a"
HISTORICAL_TEST_PIN = "5fdc78ecec219f4b27570010a274fdab5dc1fef0040a5b60a7987d485039be48"
MAINTENANCE_TEST_PIN = "a77d76c6b9676744e24d65310ac26d4a6579c597a46acfab9c9ebc2029068738"
HISTORICAL_COMMIT = "1529616ae8407df0a558f4130d14c7df2d74c77f"


def _manifest(root: Path) -> dict:
    return json.loads((root / "FREEZE_MANIFEST.json").read_text(encoding="utf-8"))


def _historical_code_root(dest: Path) -> Path:
    """Public-pin bytes at the maintenance commit. Not the revised checkout."""
    for rel in _manifest(MAINTENANCE)["public_hashes"]:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        blob = subprocess.check_output(["git", "show", f"{HISTORICAL_COMMIT}:{rel}"], cwd=REPO)
        target.write_bytes(blob)
    return dest


def test_maintenance_manifest_changes_only_the_authorized_test_pin() -> None:
    historical_bytes = (HISTORICAL / "FREEZE_MANIFEST.json").read_bytes()
    maintenance_bytes = (MAINTENANCE / "FREEZE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(historical_bytes).hexdigest() == HISTORICAL_MANIFEST
    assert hashlib.sha256(maintenance_bytes).hexdigest() == MAINTENANCE_MANIFEST
    assert len(historical_bytes) == len(maintenance_bytes) == 22407
    assert MAINTENANCE_MANIFEST.encode() not in maintenance_bytes
    historical = json.loads(historical_bytes)
    maintenance = json.loads(maintenance_bytes)
    assert maintenance["public_hashes"][GRADER] == historical["public_hashes"][GRADER] == GRADER_HASH
    assert hashlib.sha256((REPO / GRADER).read_bytes()).hexdigest() != GRADER_HASH
    assert historical["public_hashes"][PINNED_TEST] == HISTORICAL_TEST_PIN
    assert maintenance["public_hashes"][PINNED_TEST] == MAINTENANCE_TEST_PIN
    assert maintenance["public_hashes"][PINNED_TEST] != HISTORICAL_TEST_PIN
    changed = [
        key
        for key, value in historical["public_hashes"].items()
        if maintenance["public_hashes"][key] != value
    ]
    assert changed == [PINNED_TEST]
    for key, value in historical.items():
        if key != "public_hashes":
            assert maintenance[key] == value
    assert len(maintenance["sealed_files"]) == 61
    for rel, spec in maintenance["sealed_files"].items():
        raw = (ORIGINAL / rel).read_bytes()
        assert raw == (HISTORICAL / rel).read_bytes() == (MAINTENANCE / rel).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == spec["sha256"]


def test_current_checkout_does_not_bind_to_the_maintenance_seal() -> None:
    """The maintenance seal stays the 1529616 record. The revised grader does not match it."""
    binding = inspect_binding(_manifest(MAINTENANCE), code_root=REPO, sealed_root=MAINTENANCE)
    assert binding["ok"] is False
    mismatched = {item["path"] for item in binding["failures"] if item["kind"] == "public_hash_mismatch"}
    assert GRADER in mismatched
    assert PINNED_TEST in mismatched


def _historical_commit_present() -> bool:
    completed = subprocess.run(
        ["git", "cat-file", "-e", HISTORICAL_COMMIT],
        cwd=REPO,
        check=False,
        capture_output=True,
    )
    return completed.returncode == 0


def test_maintenance_tamper_fails_closed_before_grading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _historical_commit_present():
        pytest.skip("git object 1529616ae8407df0a558f4130d14c7df2d74c77f is absent")
    maintenance_bytes = (MAINTENANCE / "FREEZE_MANIFEST.json").read_bytes()

    def boom(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise AssertionError("scientific grader ran after a binding failure")

    monkeypatch.setattr("v2.score_arm.grade_directory", boom)
    code_root = _historical_code_root(tmp_path / "code-1529616")
    arm = tmp_path / "arm"
    for pack_id in PACK_IDS:
        (arm / pack_id).mkdir(parents=True)

    wrong_grader = tmp_path / "wrong-grader"
    shutil.copytree(MAINTENANCE, wrong_grader, symlinks=True)
    grader_manifest = wrong_grader / "FREEZE_MANIFEST.json"
    grader_text = grader_manifest.read_text(encoding="utf-8")
    needle = f'"{GRADER}": "{GRADER_HASH}"'
    assert grader_text.count(needle) == 1
    grader_manifest.write_text(grader_text.replace(needle, f'"{GRADER}": "{"0" * 64}"', 1), encoding="utf-8")
    stale = score_arm(arm, sealed=wrong_grader, code_root=code_root)
    assert stale["binding"]["ok"] is False
    assert stale["counts"]["unresolved"] == len(PACK_IDS)
    assert stale["counts"]["pass"] == 0
    assert {(item["kind"], item["path"]) for item in stale["binding"]["failures"]} == {
        ("public_hash_mismatch", GRADER),
        ("sealed_oracle_unbound", "X1/oracle.json"),
        ("sealed_oracle_unbound", "X2/oracle.json"),
    }

    tampered_seal = tmp_path / "tampered-reference"
    shutil.copytree(MAINTENANCE, tampered_seal, symlinks=True)
    oracle_path = tampered_seal / "E1" / "oracle.json"
    oracle_path.write_bytes(oracle_path.read_bytes() + b"\n")
    tampered_ref = score_arm(arm, sealed=tampered_seal, code_root=code_root)
    assert tampered_ref["binding"]["ok"] is False
    assert tampered_ref["counts"]["unresolved"] == len(PACK_IDS)
    assert {(item["kind"], item["path"]) for item in tampered_ref["binding"]["failures"]} == {
        ("sealed_hash_mismatch", "E1/oracle.json"),
        ("sealed_oracle_unbound", "X1/oracle.json"),
        ("sealed_oracle_unbound", "X2/oracle.json"),
    }

    tampered_pin = tmp_path / "tampered-pin"
    shutil.copytree(MAINTENANCE, tampered_pin, symlinks=True)
    pin_manifest = tampered_pin / "FREEZE_MANIFEST.json"
    text = pin_manifest.read_text(encoding="utf-8")
    pin_needle = '"evals/l2/isolation.py": "'
    start = text.index(pin_needle) + len(pin_needle)
    pin_manifest.write_text(text[:start] + ("0" * 64) + text[start + 64 :], encoding="utf-8")
    tampered = score_arm(arm, sealed=tampered_pin, code_root=code_root)
    assert tampered["binding"]["ok"] is False
    assert tampered["counts"]["unresolved"] == len(PACK_IDS)
    assert {(item["kind"], item["path"]) for item in tampered["binding"]["failures"]} == {
        ("public_hash_mismatch", "evals/l2/isolation.py"),
        ("sealed_oracle_unbound", "X1/oracle.json"),
        ("sealed_oracle_unbound", "X2/oracle.json"),
    }
    assert (MAINTENANCE / "FREEZE_MANIFEST.json").read_bytes() == maintenance_bytes
    assert hashlib.sha256((HISTORICAL / "FREEZE_MANIFEST.json").read_bytes()).hexdigest() == HISTORICAL_MANIFEST
