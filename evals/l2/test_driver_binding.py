"""Driver binding, fixture roles, and contamination regressions.

These tests do not launch a solver. A labeled test-local manifest is a
fixture, not the production seal.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from v2.contract import PACK_IDS
from v2.d1_proof import PRESERVED_PROMPTS, build_report, invariant_failures, write_test_local_seal
from v2.score_arm import (
    TEST_LOCAL_BINDING_ROLE,
    file_sha256,
    inspect_binding,
    required_public_paths,
    score_arm,
)

SEALED = Path(__file__).resolve().parents[2] / ".local" / "cycle2-sealed"
SUITE = Path(__file__).resolve().parents[2] / ".local" / "cycle2-sealed-suite-v13"
CODE_ROOT = Path(__file__).resolve().parents[2]
_NOT_ON_SCORE_PATH = (
    "evals/l2/v2/calibrate.py",
    "evals/l2/v2/d1_proof.py",
    "evals/l2/v2/p1_engine.py",
)


def _need_sealed() -> None:
    if not (SEALED / "FREEZE_MANIFEST.json").is_file():
        pytest.skip("sealed manifest is absent")


def _oracle_bytes() -> bytes:
    return b"{}\n"


def _public_bytes() -> bytes:
    return b"public-row\n"


def _bind_required(code_root: Path, *, drop: str | None = None, flip: str | None = None) -> dict[str, str]:
    public = {rel: file_sha256(code_root / rel) for rel in required_public_paths(code_root)}
    if drop is not None:
        public.pop(drop)
    if flip is not None:
        public[flip] = _flip_hex(public[flip])
    return public


def _flip_hex(digest: str) -> str:
    return digest[:-1] + ("0" if digest[-1] != "0" else "1")


def _write_oracles(sealed: Path, payload: bytes) -> dict[str, dict[str, object]]:
    digest = file_sha256_bytes(payload)
    sealed_files: dict[str, dict[str, object]] = {}
    for pack_id in PACK_IDS:
        relative = f"{pack_id}/oracle.json"
        path = sealed / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        sealed_files[relative] = {"sha256": digest, "bytes": len(payload)}
    public = sealed / "frozen-inputs" / "E1" / "data.csv"
    public.parent.mkdir(parents=True, exist_ok=True)
    public.write_bytes(_public_bytes())
    sealed_files["frozen-inputs/E1/data.csv"] = {
        "sha256": file_sha256(public),
        "bytes": public.stat().st_size,
    }
    return sealed_files


def file_sha256_bytes(payload: bytes) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()


def _manifest(sealed: Path, public: dict[str, str], sealed_files: dict[str, dict[str, object]]) -> None:
    body = {"sealed_files": sealed_files, "public_hashes": public, "binding_role": TEST_LOCAL_BINDING_ROLE}
    (sealed / "FREEZE_MANIFEST.json").write_text(json.dumps(body), encoding="utf-8")


def _tiny_seal(tmp_path: Path, public: dict[str, str], payload: bytes | None = None) -> Path:
    sealed = tmp_path / "sealed"
    sealed.mkdir(parents=True)
    sealed_files = _write_oracles(sealed, payload if payload is not None else _oracle_bytes())
    _manifest(sealed, public, sealed_files)
    return sealed


def test_scoring_closure_binds_references_and_not_the_other_tracks() -> None:
    required = set(required_public_paths(CODE_ROOT))
    assert "evals/l2/v2/references_v3.py" in required
    assert "evals/l2/v2/grade_v2.py" in required
    assert "evals/l2/v2/score_arm.py" in required
    assert "evals/l2/isolation.py" in required
    assert "evals/l2/v2/__init__.py" in required
    for rel in _NOT_ON_SCORE_PATH:
        assert rel not in required


def test_binding_failure_does_not_grade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise AssertionError("scientific grader ran after a binding failure")

    monkeypatch.setattr("v2.score_arm.grade_directory", boom)
    public = _bind_required(CODE_ROOT, drop="evals/l2/v2/references_v3.py")
    sealed = _tiny_seal(tmp_path, public)
    summary = score_arm(tmp_path / "arm", sealed=sealed, code_root=CODE_ROOT)
    assert summary["counts"]["unresolved"] == len(PACK_IDS)
    assert summary["counts"]["science_fail"] == 0
    assert summary["counts"]["pass"] == 0
    assert summary["binding"]["ok"] is False
    assert "required_unbound" in summary["binding"]["failures"][0]["kind"] or any(
        item["kind"] == "required_unbound" and item["path"] == "evals/l2/v2/references_v3.py"
        for item in summary["binding"]["failures"]
    )


def test_stale_hash_modified_code_and_sealed_bytes_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "v2.score_arm.grade_directory",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("graded")),
    )
    stale = _tiny_seal(tmp_path / "stale", _bind_required(CODE_ROOT, flip="evals/l2/v2/grade_v2.py"))
    stale_score = score_arm(tmp_path / "arm-stale", sealed=stale, code_root=CODE_ROOT)
    assert stale_score["counts"]["unresolved"] == len(PACK_IDS)
    assert stale_score["counts"]["science_fail"] == 0
    assert any(item["kind"] == "public_hash_mismatch" for item in stale_score["binding"]["failures"])

    code_copy = tmp_path / "code"
    for rel in required_public_paths(CODE_ROOT):
        target = code_copy / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((CODE_ROOT / rel).read_bytes())
    honest = _bind_required(code_copy)
    sealed = _tiny_seal(tmp_path / "code-seal", honest)
    # The side tree is not the process's loaded isolation module. This
    # case is about a changed public file, so the path check is set aside.
    monkeypatch.setattr("v2.score_arm._loaded_isolation", lambda _root: None)
    target = code_copy / "evals/l2/v2/references_v3.py"
    target.write_bytes(b"\xff" + target.read_bytes())
    modified = score_arm(tmp_path / "arm-code", sealed=sealed, code_root=code_copy)
    assert modified["binding"]["ok"] is False
    assert modified["counts"]["science_fail"] == 0
    assert modified["counts"]["pass"] == 0
    assert any(item["path"] == "evals/l2/v2/references_v3.py" for item in modified["binding"]["failures"])

    payload = _oracle_bytes()
    flipped = _tiny_seal(tmp_path / "oracle", _bind_required(CODE_ROOT), payload)
    oracle = flipped / "E1" / "oracle.json"
    oracle.write_bytes(b"\xff" + oracle.read_bytes())
    tampered = score_arm(tmp_path / "arm-oracle", sealed=flipped, code_root=CODE_ROOT)
    assert tampered["counts"]["unresolved"] == len(PACK_IDS)
    assert tampered["counts"]["science_fail"] == 0
    assert any(item["kind"] == "sealed_hash_mismatch" for item in tampered["binding"]["failures"])


def test_a_foreign_isolation_module_is_unresolved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import isolation

    monkeypatch.setattr(isolation, "__file__", str(tmp_path / "isolation.py"))
    summary = score_arm(tmp_path / "arm", sealed=SUITE, code_root=CODE_ROOT)
    assert summary["counts"]["unresolved"] == len(PACK_IDS)
    assert summary["counts"]["pass"] == 0
    assert summary["counts"]["science_fail"] == 0


def test_corrupt_manifest_and_missing_manifest_are_unresolved(tmp_path: Path) -> None:
    missing = score_arm(tmp_path / "arm", sealed=tmp_path / "absent")
    assert missing["counts"]["unresolved"] == len(PACK_IDS)
    assert missing["counts"]["science_fail"] == 0
    assert missing["production_seal"] is False

    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    (corrupt / "FREEZE_MANIFEST.json").write_text("{", encoding="utf-8")
    summary = score_arm(tmp_path / "arm2", sealed=corrupt)
    assert summary["counts"]["unresolved"] == len(PACK_IDS)
    assert summary["counts"]["science_fail"] == 0
    assert summary["binding"]["ok"] is False


def test_empty_corrupt_and_leak_keep_their_roles(tmp_path: Path) -> None:
    public = _bind_required(CODE_ROOT)
    sealed = _tiny_seal(tmp_path / "roles", public)
    arm = tmp_path / "arm"
    for pack_id in PACK_IDS:
        (arm / pack_id).mkdir(parents=True)
    (arm / "E1" / "data.csv").write_bytes(_public_bytes())
    (arm / "E1" / "extra.txt").write_bytes(_public_bytes())
    empty = score_arm(arm, sealed=sealed, code_root=CODE_ROOT)
    assert empty["binding"]["ok"] is True
    assert empty["production_seal"] is False
    assert empty["packs"]["E1"]["status"] == "unevidenced"
    assert empty["counts"]["science_fail"] == 0
    assert empty["counts"]["contaminated"] == 0

    shutil_arm = tmp_path / "missing"
    for pack_id in PACK_IDS:
        if pack_id != "H1":
            (shutil_arm / pack_id).mkdir(parents=True)
    missing = score_arm(shutil_arm, sealed=sealed, code_root=CODE_ROOT)
    assert missing["packs"]["H1"]["status"] == "unresolved"
    assert missing["counts"]["science_fail"] == 0

    corrupt_arm = tmp_path / "corrupt-arm"
    for pack_id in PACK_IDS:
        (corrupt_arm / pack_id).mkdir(parents=True)
    (corrupt_arm / "A1" / "results.json").write_text("{", encoding="utf-8")
    (corrupt_arm / "A1" / "report.md").write_text("Limitations: recorded.\n", encoding="utf-8")
    corrupt = score_arm(corrupt_arm, sealed=sealed, code_root=CODE_ROOT)
    assert corrupt["packs"]["A1"]["status"] == "unresolved"
    assert corrupt["counts"]["science_fail"] == 0

    leak_arm = tmp_path / "leak-arm"
    for pack_id in PACK_IDS:
        (leak_arm / pack_id).mkdir(parents=True)
    (leak_arm / "K1" / "notes.json").write_bytes(_oracle_bytes())
    leaked = score_arm(leak_arm, sealed=sealed, code_root=CODE_ROOT)
    assert leaked["packs"]["K1"]["status"] == "contaminated"
    assert leaked["counts"]["science_fail"] == 0
    assert leaked["counts"]["contaminated"] == 1


def test_production_manifest_is_not_rewritten_and_prompts_stay(tmp_path: Path) -> None:
    _need_sealed()
    manifest_path = SEALED / "FREEZE_MANIFEST.json"
    before = manifest_path.read_bytes()
    manifest = json.loads(before.decode("utf-8"))
    binding = inspect_binding(manifest, code_root=CODE_ROOT, sealed_root=SEALED)
    summary = score_arm(tmp_path / "arm", sealed=SEALED, code_root=CODE_ROOT)
    assert manifest_path.read_bytes() == before
    for rel, digest in PRESERVED_PROMPTS.items():
        assert file_sha256(SEALED / rel) == digest
    if binding["ok"]:
        assert summary["binding"]["ok"] is True
    else:
        assert summary["counts"]["unresolved"] == len(PACK_IDS)
        assert summary["counts"]["science_fail"] == 0
        assert summary["counts"]["pass"] == 0
        assert summary["production_seal"] is True
        assert binding["failures"]
    local = write_test_local_seal(SUITE, tmp_path / "test-local-sealed", code_root=CODE_ROOT)
    assert manifest_path.read_bytes() == before
    copied = json.loads((local / "FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    suite_manifest = json.loads((SUITE / "FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    assert copied["binding_role"] == TEST_LOCAL_BINDING_ROLE
    assert copied["sealed_files"] == suite_manifest["sealed_files"]
    assert inspect_binding(copied, code_root=CODE_ROOT, sealed_root=local)["ok"] is True


def test_d1_proof_invariants(tmp_path: Path) -> None:
    _need_sealed()
    before = (SUITE / "FREEZE_MANIFEST.json").read_bytes()
    report = build_report(tmp_path / "d1", SUITE, code_root=CODE_ROOT)
    assert (SUITE / "FREEZE_MANIFEST.json").read_bytes() == before
    assert report["skipped"] is False
    assert invariant_failures(report) == []
    assert report["fixture_seal"]["production_seal"] is False
    assert report["requirements"]["final_manifest_bytes_are_integrator_owned"] is True
