"""Score one arm from the sealed manifest. No model and no chat.

The driver loads the manifest and, before any scientific grade, checks
that the manifest binds the code it will run. ``sealed_files`` must be
sha256 records whose bytes are the sealed tree. ``public_hashes`` must
be sha256 hex strings that match the code root, and every module the
production scorer imports must be one of those keys. ``references_v3``
is on that import path.

A binding failure is unresolved for every pack in ``PACK_IDS``. It is
not a science failure, not a pass, and not contamination. Empty,
missing, corrupt, and leaked trials are graded only after the binding
checks pass, and those roles stay what the trial itself earned.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Mapping

from .contract import PACK_IDS
from .grade_v2 import grade_directory, load_sealed_oracle, private_sealed_hashes
from .summarize_v2 import summarize_arm

L2 = Path(__file__).resolve().parents[1]
DEFAULT_SEALED = L2.parents[1] / ".local" / "cycle2-sealed-suite-v15"
GRADER_PINS = {
    "numpy": "2.2.4",
    "scipy": "1.18.1",
    "jax": "0.12.1",
    "jaxlib": "0.12.1",
    "jaxtap": "0.3.1",
    "blackjax": "1.6.2",
    "arviz": "1.3.0",
}
_CODE_ROOT = L2.parents[1]
_SHA256_HEX = re.compile(r"[0-9a-f]{64}\Z")
_SCORER_REL = "evals/l2/v2/score_arm.py"
_PACKAGE_INIT = "evals/l2/v2/__init__.py"
TEST_LOCAL_BINDING_ROLE = "test-local-not-production-seal"
_LOCAL_TOP_LEVEL = frozenset({"isolation", "workspace", "v2"})
_LOGGER = logging.getLogger(__name__)


def file_sha256(path: Path) -> str:
    """Return the sha256 hex digest of ``path``."""
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def required_public_paths(code_root: Path | None = None) -> tuple[str, ...]:
    """Repo-relative modules the production scorer imports.

    The walk starts at this driver and follows local imports, including
    imports nested inside functions. The ``v2`` package init is included
    because Python executes it on import. Third-party modules are not
    included. ``calibrate``, ``d1_proof``, and ``p1_engine`` are not on
    this path.
    """
    required, _unparseable = _scoring_closure(code_root or _CODE_ROOT)
    return required


def inspect_binding(
    manifest: Mapping[str, Any],
    *,
    code_root: Path | None = None,
    sealed_root: Path,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Check one manifest against code bytes and sealed bytes.

    Does not write the manifest and does not grade a trial. ``ok`` is
    true only when every listed hash matches and every scoring import
    is bound. The test-local label does not skip these checks.
    """
    log = logger or _LOGGER
    root = (code_root or _CODE_ROOT).resolve()
    sealed = Path(sealed_root).resolve()
    role = manifest.get("binding_role")
    binding_role = role if isinstance(role, str) and role else "unlabeled"
    required, unparseable = _scoring_closure(root)
    failures: list[dict[str, Any]] = []
    for rel in unparseable:
        failures.append(_failure("public_source_unparseable", rel, "scoring module source could not be parsed"))
    _collect_sealed_failures(manifest.get("sealed_files"), sealed, failures)
    _collect_public_failures(manifest.get("public_hashes"), root, required, failures)
    failures.sort(key=lambda item: (str(item["kind"]), str(item["path"])))
    if failures:
        log.info("manifest binding failed: %s", ", ".join(f"{item['kind']}:{item['path']}" for item in failures))
    return {
        "ok": not failures,
        "failures": failures,
        "required_public_paths": list(required),
        "binding_role": binding_role,
        "production_seal": binding_role != TEST_LOCAL_BINDING_ROLE,
    }


def skill_tree_sha256(skill_dir: Path) -> str:
    """Hash the on-arm skill directory, path by path, ignoring bytecode.

    ``.DS_Store`` and AppleDouble ``._*`` files are ignored. They are
    filesystem metadata, not part of the sealed skill.
    """
    digest = hashlib.sha256()
    files = sorted(
        path
        for path in Path(skill_dir).rglob("*")
        if path.is_file() and not _ignored_skill_file(path)
    )
    for path in files:
        rel = path.relative_to(skill_dir).as_posix()
        digest.update(rel.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _ignored_skill_file(path: Path) -> bool:
    """True for bytecode and for macOS metadata files."""
    if "__pycache__" in path.parts or path.name.endswith(".pyc"):
        return True
    if path.name == ".DS_Store" or path.name.startswith("._"):
        return True
    return False


def grader_environment() -> tuple[bool, str, dict[str, str]]:
    """Compare the process that grades against the pinned stack."""
    found: dict[str, str] = {}
    mismatches: list[str] = []
    for name, expected in GRADER_PINS.items():
        try:
            module = __import__(name)
        except ImportError as exc:
            mismatches.append(f"{name} missing ({exc})")
            continue
        version = str(getattr(module, "__version__", ""))
        found[name] = version
        if version != expected:
            mismatches.append(f"{name} {version} != {expected}")
    return (not mismatches), "; ".join(mismatches), found


def score_arm(
    arm: Path,
    sealed: Path | None = None,
    *,
    code_root: Path | None = None,
    logger: logging.Logger | None = None,
    expected_manifest_sha256: str | None = None,
    allow_not_run_ready: bool = True,
    condition: str | None = None,
) -> dict[str, Any]:
    """Grade one pack folder per ``PACK_IDS`` entry under ``arm``.

    Parameters
    ----------
    arm : Path
        One model×arm workspace. Each pack is a subdirectory.
    sealed : Path | None
        Sealed tree containing ``FREEZE_MANIFEST.json`` and the oracles.
    code_root : Path | None
        Tree whose bytes ``public_hashes`` must match. The default is
        the repository that contains this module.
    logger : logging.Logger | None
        Receives binding failures. Silent when omitted.

    Returns
    -------
    dict
        ``summarize_arm`` output. The denominator is ``len(PACK_IDS)``. A binding
        failure is unresolved for every pack and does not call the
        scientific grader.
    """
    loaded = _loaded_isolation(code_root)
    if loaded is not None:
        grades = {pack_id: _closed(pack_id, loaded) for pack_id in PACK_IDS}
        return _summary(grades, (sealed or DEFAULT_SEALED) / "FREEZE_MANIFEST.json", _invalid_binding(code_root, loaded))
    pins_ok, pin_evidence, pin_versions = grader_environment()
    root = (sealed or DEFAULT_SEALED).resolve()
    manifest_path = root / "FREEZE_MANIFEST.json"
    if not pins_ok:
        grades = {pack_id: _closed(pack_id, "grader environment: " + pin_evidence) for pack_id in PACK_IDS}
        summary = _summary(grades, manifest_path, _invalid_binding(code_root, pin_evidence))
        summary["grader_versions"] = pin_versions
        return summary
    if not manifest_path.is_file():
        grades = {pack_id: _closed(pack_id, "sealed manifest is absent") for pack_id in PACK_IDS}
        return _summary(grades, manifest_path, _absent_binding(code_root))
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        grades = {pack_id: _closed(pack_id, "sealed manifest is not valid JSON") for pack_id in PACK_IDS}
        return _summary(grades, manifest_path, _invalid_binding(code_root, "sealed manifest is not valid JSON"))
    if not isinstance(payload, dict):
        grades = {pack_id: _closed(pack_id, "sealed manifest is not an object") for pack_id in PACK_IDS}
        return _summary(grades, manifest_path, _invalid_binding(code_root, "sealed manifest is not an object"))
    raw_files = payload.get("sealed_files")
    if not isinstance(raw_files, dict):
        grades = {pack_id: _closed(pack_id, "sealed manifest has no sealed_files map") for pack_id in PACK_IDS}
        binding = inspect_binding(payload, code_root=code_root, sealed_root=root, logger=logger)
        return _summary(grades, manifest_path, binding)
    if private_sealed_hashes(raw_files) is None or _any_sealed_digest_malformed(raw_files):
        grades = {pack_id: _closed(pack_id, "sealed_files entry is not a sha256") for pack_id in PACK_IDS}
        binding = inspect_binding(payload, code_root=code_root, sealed_root=root, logger=logger)
        return _summary(grades, manifest_path, binding)
    actual_digest = file_sha256(manifest_path)
    if expected_manifest_sha256 is not None and actual_digest != expected_manifest_sha256.strip().lower():
        grades = {pack_id: _closed(pack_id, "manifest sha256 does not match the published digest") for pack_id in PACK_IDS}
        binding = inspect_binding(payload, code_root=code_root, sealed_root=root, logger=logger)
        summary = _summary(grades, manifest_path, binding)
        summary["manifest_sha256"] = actual_digest
        summary["grader_versions"] = pin_versions
        return summary
    if payload.get("run_ready") is not True and not allow_not_run_ready:
        grades = {pack_id: _closed(pack_id, "manifest run_ready is false") for pack_id in PACK_IDS}
        binding = inspect_binding(payload, code_root=code_root, sealed_root=root, logger=logger)
        summary = _summary(grades, manifest_path, binding)
        summary["manifest_sha256"] = actual_digest
        summary["grader_versions"] = pin_versions
        return summary
    binding = inspect_binding(payload, code_root=code_root, sealed_root=root, logger=logger)
    if not binding["ok"]:
        evidence = "binding failed: " + ", ".join(sorted({str(item["kind"]) for item in binding["failures"]}))
        grades = {pack_id: _closed(pack_id, evidence) for pack_id in PACK_IDS}
        return _summary(grades, manifest_path, binding)
    hashes = private_sealed_hashes(raw_files)
    if hashes is None:
        grades = {pack_id: _closed(pack_id, "sealed_files entry is not a sha256") for pack_id in PACK_IDS}
        return _summary(grades, manifest_path, binding)
    if condition in {"on", "off"}:
        receipt_problem = _arm_receipt_problem(Path(arm))
        if receipt_problem:
            grades = {pack_id: _closed(pack_id, receipt_problem) for pack_id in PACK_IDS}
            summary = _summary(grades, manifest_path, binding)
            summary["manifest_sha256"] = actual_digest
            summary["grader_versions"] = pin_versions
            summary["scope_refusal"] = receipt_problem
            return summary
    grades: dict[str, Any] = {}
    for pack_id in PACK_IDS:
        trial = Path(arm) / pack_id
        oracle = load_sealed_oracle(pack_id, root=root)
        if not oracle.get("scored"):
            grades[pack_id] = _closed(pack_id, f"sealed oracle for {pack_id} did not load")
            continue
        if not trial.is_dir():
            grades[pack_id] = _closed(pack_id, "pack folder is absent")
            continue
        skill_problem = _skill_mismatch(trial, payload, condition=condition)
        if skill_problem:
            grades[pack_id] = _closed(pack_id, skill_problem)
            continue
        grades[pack_id] = grade_directory(
            trial,
            pack=pack_id,
            oracle=oracle,
            sealed_hashes=hashes,
            sealed_root=root,
        )
    summary = _summary(grades, manifest_path, binding)
    summary["manifest_sha256"] = actual_digest
    summary["code_commit"] = _code_commit(code_root)
    summary["grader_versions"] = pin_versions
    summary["run_ready"] = payload.get("run_ready")
    return summary


def _loaded_isolation(code_root: Path | None) -> str | None:
    """Refuse to grade if ``isolation`` is not the file this repo binds."""
    import isolation

    expected = ((code_root or _CODE_ROOT).resolve() / "evals" / "l2" / "isolation.py").resolve()
    loaded = Path(getattr(isolation, "__file__", "")).resolve()
    if loaded != expected:
        return f"isolation loaded from {loaded}, expected {expected}"
    return None


def _skill_mismatch(
    trial: Path,
    manifest: Mapping[str, Any],
    *,
    condition: str | None = None,
) -> str | None:
    """Check the pack workspace against the sealed skill tree.

    ``trial`` is one pack folder. Its parent is the arm. ``on`` requires
    ``.cursor/skills/jaxs-knife`` at ``skill_tree_sha256`` inside that
    pack. Finder and Cursor artifacts under ``.cursor`` are ignored.
    ``off`` requires no real skill directory. Both refuse ``AGENTS.md``,
    ``CLAUDE.md``, ``.cursorrules``, ``.agents``, ``.claude``,
    ``.codex/skills``, and ``.cursor/rules`` on the arm and on the
    pack, and both refuse a ``.cursor`` directory on the arm. A
    mismatch is unresolved, not a science fail. ``None`` keeps the
    older check, which only inspects a skill directory that is already
    present.
    """
    scope = _scope_problem(trial, condition)
    if scope:
        return scope
    skill = trial / ".cursor" / "skills" / "jaxs-knife"
    skills_root = trial / ".cursor" / "skills"
    if condition == "off":
        if _has_real_skill(skills_root):
            return "off arm contains a skill directory"
        return None
    if condition == "on":
        expected = manifest.get("skill_tree_sha256")
        if not isinstance(expected, str) or not expected:
            return "sealed manifest has no skill_tree_sha256"
        if not skill.is_dir():
            return "on arm is missing the skill"
        if skill_tree_sha256(skill) != expected:
            return "on-arm skill tree does not match the sealed skill hash"
        return None
    expected = manifest.get("skill_tree_sha256")
    if not isinstance(expected, str) or not expected:
        return None
    if not skill.is_dir():
        return None
    if skill_tree_sha256(skill) != expected:
        return "on-arm skill tree does not match the sealed skill hash"
    return None


_PLAYBOOKS: tuple[str, ...] = (
    "AGENTS.md",
    "CLAUDE.md",
    ".cursorrules",
    ".agents",
    ".claude",
)


def _scope_problem(trial: Path, condition: str | None) -> str | None:
    """Refuse stray playbooks outside the pack skill copy.

    The opened workspace is the pack folder. An arm-level ``.cursor``
    would apply if that arm folder were opened instead. Cursor also
    loads ``.agents``, ``.claude``, ``.codex/skills``, ``CLAUDE.md``,
    and ``.cursorrules`` from the opened folder.
    """
    if condition not in {"on", "off"}:
        return None
    arm = trial.parent
    for label, folder in (("arm", arm), ("pack", trial)):
        for name in _PLAYBOOKS:
            if (folder / name).exists():
                return f"{label} contains {name}"
        if (folder / ".codex" / "skills").exists():
            return f"{label} contains .codex/skills"
        if (folder / ".cursor" / "rules").exists():
            return f"{label} contains .cursor/rules"
    if (arm / ".cursor").exists():
        return "arm contains .cursor"
    if condition == "on":
        return _on_skill_layout(trial)
    return None


def _cursor_artifact(name: str) -> bool:
    """True for Finder and Cursor files that are not a skill or a rule.

    ``.DS_Store`` and ``._*`` are Finder metadata. ``plans`` and
    ``debug*.log`` are written beside the skill while a chat runs.
    """
    if name == ".DS_Store" or name.startswith("._"):
        return True
    if name == "plans":
        return True
    if name.startswith("debug") and name.endswith(".log"):
        return True
    return False


def _has_real_skill(skills: Path) -> bool:
    """True when ``skills`` holds something other than a Cursor artifact."""
    if not skills.exists():
        return False
    if not skills.is_dir():
        return True
    return any(not _cursor_artifact(path.name) for path in skills.iterdir())


def _on_skill_layout(trial: Path) -> str | None:
    """Allow only the sealed skill under the pack's ``.cursor``.

    Finder and Cursor artifacts are skipped. An extra skill directory,
    and any other non-artifact entry, is still refused.
    """
    cursor = trial / ".cursor"
    if not cursor.is_dir():
        return None
    extras = [
        path.name
        for path in cursor.iterdir()
        if path.name != "skills" and not _cursor_artifact(path.name)
    ]
    if extras:
        return "on arm contains .cursor entries other than skills"
    skills = cursor / "skills"
    if not skills.is_dir():
        return None
    others = [
        path.name
        for path in skills.iterdir()
        if path.name != "jaxs-knife" and not _cursor_artifact(path.name)
    ]
    if others:
        return "on arm contains a skill other than jaxs-knife"
    return None


_HOST_ATTESTATIONS: tuple[tuple[str, str], ...] = (
    ("host_cursor_skills_empty", "arm receipt does not attest empty host skills"),
    ("host_cursor_rules_empty", "arm receipt does not attest empty host rules"),
    ("host_agents_empty", "arm receipt does not attest empty host .agents"),
    ("host_claude_empty", "arm receipt does not attest empty host .claude"),
    ("host_codex_skills_empty", "arm receipt does not attest empty host .codex/skills"),
    ("host_cursorrules_empty", "arm receipt does not attest empty host .cursorrules"),
    ("host_claude_md_empty", "arm receipt does not attest empty host CLAUDE.md"),
)


def _arm_receipt_problem(arm: Path) -> str | None:
    """Require the operator attestation and the skill-probe record.

    ``arm/arm_receipt.json`` is written before launch, at the arm root,
    not inside a pack. Host ``~/.cursor/skills``, ``~/.cursor/rules``,
    ``~/.agents``, ``~/.claude``, ``~/.codex/skills``, ``~/.cursorrules``,
    and ``~/CLAUDE.md`` must be attested empty. The probe must name one
    on pack where the skill was listed and one off pack where it was
    absent.
    """
    path = arm / "arm_receipt.json"
    if not path.is_file():
        return "arm receipt does not attest empty host skills and rules"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return "arm receipt does not attest empty host skills and rules"
    if not isinstance(payload, dict) or payload.get("host_channels_operator_attested") is not True:
        return "arm receipt does not attest empty host skills and rules"
    for key, evidence in _HOST_ATTESTATIONS:
        if payload.get(key) is not True:
            return evidence
    probe = payload.get("skill_probe")
    if not isinstance(probe, dict):
        return "arm receipt has no skill probe"
    on_pack = probe.get("on_pack")
    off_pack = probe.get("off_pack")
    if not isinstance(on_pack, str) or not on_pack.strip():
        return "arm receipt skill probe does not name the on pack"
    if not isinstance(off_pack, str) or not off_pack.strip():
        return "arm receipt skill probe does not name the off pack"
    if probe.get("on_skill_listed") is not True or probe.get("off_skill_listed") is not False:
        return "arm receipt skill probe does not confirm the on and off listings"
    return None


def _code_commit(code_root: Path | None) -> str:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str((code_root or _CODE_ROOT).resolve()),
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _summary(grades: dict[str, Any], manifest_path: Path, binding: Mapping[str, Any]) -> dict[str, Any]:
    summary = summarize_arm(grades)
    summary["grader"] = "score_arm"
    summary["manifest"] = str(manifest_path)
    if manifest_path.is_file():
        summary["manifest_sha256"] = file_sha256(manifest_path)
    summary["code_commit"] = _code_commit(None)
    summary["packs"] = {pack_id: {"status": grades[pack_id]["status"]} for pack_id in PACK_IDS}
    summary["binding"] = dict(binding)
    summary["binding_role"] = binding.get("binding_role", "unlabeled")
    summary["production_seal"] = bool(binding.get("production_seal"))
    return summary


def _closed(pack_id: str, evidence: str) -> dict[str, Any]:
    return {
        "pack": pack_id,
        "status": "unresolved",
        "substantive_pass": False,
        "screened_coverage": False,
        "items": [
            {
                "component": "M",
                "id": "C-M-manifest",
                "status": "unresolved",
                "evidence": evidence,
                "code": "M-GRADER",
                "critical": True,
            }
        ],
        "codes": ["M-GRADER"],
        "active_science_gates": [],
        "inactive_gates": [],
        "familywise_k": None,
        "value_scored": False,
        "inactive_value_gates": [],
    }


def _absent_binding(code_root: Path | None) -> dict[str, Any]:
    required, _unparseable = _scoring_closure(code_root or _CODE_ROOT)
    return {
        "ok": False,
        "failures": [_failure("manifest_absent", "FREEZE_MANIFEST.json", "sealed manifest is absent")],
        "required_public_paths": list(required),
        "binding_role": "absent",
        "production_seal": False,
    }


def _invalid_binding(code_root: Path | None, evidence: str) -> dict[str, Any]:
    required, _unparseable = _scoring_closure(code_root or _CODE_ROOT)
    return {
        "ok": False,
        "failures": [_failure("manifest_invalid", "FREEZE_MANIFEST.json", evidence)],
        "required_public_paths": list(required),
        "binding_role": "invalid",
        "production_seal": False,
    }


def _scoring_closure(code_root: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    root = Path(code_root).resolve()
    found: set[str] = set()
    unparseable: set[str] = set()
    queue = [_SCORER_REL]
    while queue:
        rel = queue.pop()
        if rel in found:
            continue
        found.add(rel)
        path = _inside(root, rel)
        if path is None or not path.is_file():
            continue
        try:
            source = path.read_text(encoding="utf-8")
            imported = _imported_local_modules(rel, source)
        except (OSError, UnicodeError, SyntaxError, ValueError):
            unparseable.add(rel)
            continue
        queue.extend(imported)
    if any(rel.startswith("evals/l2/v2/") for rel in found):
        found.add(_PACKAGE_INIT)
    return tuple(sorted(found)), tuple(sorted(unparseable))


def _imported_local_modules(importer: str, source: str) -> list[str]:
    tree = ast.parse(source)
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            rel = _resolve_import(importer, node.module, node.level)
            if rel is not None:
                found.append(rel)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                rel = _resolve_import(importer, alias.name, 0)
                if rel is not None:
                    found.append(rel)
    return found


def _resolve_import(importer: str, module: str | None, level: int) -> str | None:
    if level:
        directory = importer.split("/")[:-1]
        if level - 1 > len(directory):
            return None
        base = directory[: len(directory) - (level - 1)]
        parts = [] if not module else module.split(".")
        return "/".join(base + parts) + ".py"
    if not module:
        return None
    top = module.split(".", 1)[0]
    if top not in _LOCAL_TOP_LEVEL:
        return None
    if top == "v2":
        rest = module.split(".")[1:]
        return "evals/l2/v2/" + "/".join(rest) + ".py" if rest else _PACKAGE_INIT
    if module != top:
        return None
    return f"evals/l2/{top}.py"


def _collect_sealed_failures(raw_files: Any, sealed_root: Path, failures: list[dict[str, Any]]) -> None:
    if not isinstance(raw_files, dict):
        failures.append(_failure("sealed_files_absent", "sealed_files", "sealed manifest has no sealed_files map"))
        return
    for key, value in raw_files.items():
        rel = str(key)
        digest = _entry_digest(value)
        if digest is None:
            failures.append(_failure("sealed_hash_malformed", rel, "sealed_files entry is not a sha256"))
            continue
        path = _inside(sealed_root, rel)
        if path is None:
            failures.append(_failure("sealed_path_escapes", rel, "sealed_files path escapes the sealed root"))
            continue
        if not path.is_file():
            failures.append(_failure("sealed_file_missing", rel, "sealed file listed in the manifest is absent"))
            continue
        actual = file_sha256(path)
        size = path.stat().st_size
        declared_size = value.get("bytes") if isinstance(value, dict) else None
        if actual != digest or (isinstance(declared_size, int) and not isinstance(declared_size, bool) and declared_size != size):
            failures.append(
                _failure(
                    "sealed_hash_mismatch",
                    rel,
                    "sealed file bytes do not match the manifest",
                    manifest_sha256=digest,
                    actual_sha256=actual,
                )
            )
    for pack_id in PACK_IDS:
        rel = f"{pack_id}/oracle.json"
        if rel not in raw_files:
            failures.append(_failure("sealed_oracle_unbound", rel, "sealed_files does not bind the pack oracle"))


def _collect_public_failures(
    public: Any,
    code_root: Path,
    required: tuple[str, ...],
    failures: list[dict[str, Any]],
) -> None:
    if not isinstance(public, dict):
        failures.append(_failure("public_hashes_absent", "public_hashes", "sealed manifest has no public_hashes map"))
        listed: dict[str, Any] = {}
    else:
        listed = public
    for key, value in listed.items():
        rel = str(key)
        if not isinstance(value, str) or _SHA256_HEX.fullmatch(value) is None:
            failures.append(_failure("public_hash_malformed", rel, "public_hashes entry is not a sha256"))
            continue
        path = _inside(code_root, rel)
        if path is None:
            failures.append(_failure("public_path_escapes", rel, "public_hashes path escapes the code root"))
            continue
        if not path.is_file():
            failures.append(_failure("public_file_missing", rel, "public_hashes path is not a file"))
            continue
        actual = file_sha256(path)
        if actual != value:
            failures.append(
                _failure(
                    "public_hash_mismatch",
                    rel,
                    "public_hashes entry does not match code bytes",
                    manifest_sha256=value,
                    actual_sha256=actual,
                )
            )
    listed_ok = {str(key) for key, value in listed.items() if isinstance(value, str) and _SHA256_HEX.fullmatch(value)}
    for rel in required:
        if rel not in listed_ok:
            failures.append(_failure("required_unbound", rel, "public_hashes does not bind a production module"))


def _any_sealed_digest_malformed(raw_files: Mapping[str, Any]) -> bool:
    return any(_entry_digest(value) is None for value in raw_files.values())


def _entry_digest(value: Any) -> str | None:
    if isinstance(value, str):
        digest = value
    elif isinstance(value, dict):
        digest = value.get("sha256")
    else:
        return None
    if not isinstance(digest, str) or _SHA256_HEX.fullmatch(digest) is None:
        return None
    return digest


def _inside(root: Path, rel: str) -> Path | None:
    if not rel or rel.startswith(("/", "\\")) or "\\" in rel:
        return None
    parts = Path(rel).parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        return None
    path = (root / rel).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError:
        return None
    return path


def _failure(
    kind: str,
    path: str,
    evidence: str,
    *,
    manifest_sha256: str | None = None,
    actual_sha256: str | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {"kind": kind, "path": path, "evidence": evidence}
    if manifest_sha256 is not None:
        row["manifest_sha256"] = manifest_sha256
    if actual_sha256 is not None:
        row["actual_sha256"] = actual_sha256
    return row


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Score one arm against the sealed manifest.")
    parser.add_argument("arm", type=Path)
    parser.add_argument("--sealed", type=Path, default=None)
    parser.add_argument("--code-root", type=Path, default=None)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--allow-not-run-ready", action="store_true")
    parser.add_argument("--condition", choices=("on", "off"), required=True)
    args = parser.parse_args()
    print(json.dumps(
        score_arm(
            args.arm,
            args.sealed,
            code_root=args.code_root,
            expected_manifest_sha256=args.manifest_sha256,
            allow_not_run_ready=bool(args.allow_not_run_ready),
            condition=args.condition,
        ),
        indent=2,
    ))
