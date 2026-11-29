"""Run-path hygiene: stray catalogs, an arms root outside the clone, skill metadata."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import date
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def test_skill_hash_ignores_ds_store_and_appledouble(tmp_path: Path) -> None:
    from v2.score_arm import skill_tree_sha256

    dest = tmp_path / "jaxs-knife"
    shutil.copytree(REPO / "jaxs-knife", dest)
    plain = skill_tree_sha256(dest)
    assert plain == skill_tree_sha256(REPO / "jaxs-knife")
    (dest / ".DS_Store").write_bytes(b"junk")
    (dest / "._SKILL.md").write_bytes(b"junk")
    (dest / "references" / ".DS_Store").write_bytes(b"junk")
    assert skill_tree_sha256(dest) == plain
    (dest / "references" / "extra.md").write_text("not the skill\n", encoding="utf-8")
    assert skill_tree_sha256(dest) != plain


def test_on_pack_ignores_cursor_and_finder_artifacts(tmp_path: Path) -> None:
    from v2.score_arm import _skill_mismatch, skill_tree_sha256

    manifest = {"skill_tree_sha256": skill_tree_sha256(REPO / "jaxs-knife")}
    arm = tmp_path / "on-grok"
    pack = arm / "E1"
    pack.mkdir(parents=True)
    shutil.copytree(REPO / "jaxs-knife", pack / ".cursor" / "skills" / "jaxs-knife")
    cursor = pack / ".cursor"
    (cursor / ".DS_Store").write_bytes(b"finder")
    (cursor / "._skills").write_bytes(b"apple")
    (cursor / "plans").mkdir()
    (cursor / "plans" / "note.md").write_text("plan\n", encoding="utf-8")
    (cursor / "debug.log").write_text("log\n", encoding="utf-8")
    (cursor / "debug-9f.log").write_text("log\n", encoding="utf-8")
    skills = cursor / "skills"
    (skills / ".DS_Store").write_bytes(b"finder")
    (skills / "._jaxs-knife").write_bytes(b"apple")
    (skills / "plans").mkdir()
    (skills / "debug.log").write_text("log\n", encoding="utf-8")
    assert _skill_mismatch(pack, manifest, condition="on") is None
    off = tmp_path / "off-grok" / "E1"
    off.mkdir(parents=True)
    (off / ".cursor" / "skills").mkdir(parents=True)
    (off / ".cursor" / "skills" / ".DS_Store").write_bytes(b"finder")
    (off / ".cursor" / "plans").mkdir()
    (off / ".cursor" / "debug.log").write_text("log\n", encoding="utf-8")
    assert _skill_mismatch(off, manifest, condition="off") is None
    (skills / "other-skill").mkdir()
    assert _skill_mismatch(pack, manifest, condition="on") == "on arm contains a skill other than jaxs-knife"
    (skills / "other-skill").rmdir()
    (cursor / "rules").mkdir()
    assert _skill_mismatch(pack, manifest, condition="on") == "pack contains .cursor/rules"


def test_scope_refuses_other_skill_and_rule_dirs(tmp_path: Path) -> None:
    from v2.score_arm import _skill_mismatch, skill_tree_sha256

    manifest = {"skill_tree_sha256": skill_tree_sha256(REPO / "jaxs-knife")}
    arm = tmp_path / "on-grok"
    pack = arm / "E1"
    pack.mkdir(parents=True)
    shutil.copytree(REPO / "jaxs-knife", pack / ".cursor" / "skills" / "jaxs-knife")
    cases = (
        ("CLAUDE.md", "CLAUDE.md", "file"),
        (".cursorrules", ".cursorrules", "file"),
        (".agents", ".agents", "dir"),
        (".claude", ".claude", "dir"),
        (".codex/skills", ".codex/skills", "dir"),
    )
    for relative, token, kind in cases:
        for label, folder in (("arm", arm), ("pack", pack)):
            target = folder / relative
            if kind == "dir":
                target.mkdir(parents=True)
            else:
                target.write_text("playbook\n", encoding="utf-8")
            for condition in ("on", "off"):
                assert _skill_mismatch(pack, manifest, condition=condition) == f"{label} contains {token}"
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
            parent = target.parent
            if parent != folder and parent.exists() and not any(parent.iterdir()):
                parent.rmdir()
    assert _skill_mismatch(pack, manifest, condition="on") is None
    other = pack / ".cursor" / "skills" / "other-skill"
    other.mkdir()
    assert _skill_mismatch(pack, manifest, condition="on") == "on arm contains a skill other than jaxs-knife"
    other.rmdir()
    (pack / ".cursor" / "commands").mkdir()
    assert _skill_mismatch(pack, manifest, condition="on") == "on arm contains .cursor entries other than skills"


def test_host_attestation_requires_every_catalog(tmp_path: Path) -> None:
    from v2.arm_env_receipt import record_launch_attestation
    from v2.score_arm import _arm_receipt_problem

    arm = tmp_path / "off-grok"
    arm.mkdir()
    fields = {
        "host_cursor_skills_empty": True,
        "host_cursor_rules_empty": True,
        "host_agents_empty": True,
        "host_claude_empty": True,
        "host_codex_skills_empty": True,
        "host_cursorrules_empty": True,
        "host_claude_md_empty": True,
        "on_pack": "on-grok/E1",
        "on_skill_listed": True,
        "off_pack": "off-grok/E1",
        "off_skill_listed": False,
    }
    expected = {
        "host_agents_empty": "arm receipt does not attest empty host .agents",
        "host_claude_empty": "arm receipt does not attest empty host .claude",
        "host_codex_skills_empty": "arm receipt does not attest empty host .codex/skills",
        "host_cursorrules_empty": "arm receipt does not attest empty host .cursorrules",
        "host_claude_md_empty": "arm receipt does not attest empty host CLAUDE.md",
    }
    path = arm / "arm_receipt.json"
    for key, message in expected.items():
        body: dict[str, object] = {}
        record_launch_attestation(body, **{**fields, key: False})  # type: ignore[arg-type]
        path.write_text(json.dumps(body), encoding="utf-8")
        assert _arm_receipt_problem(arm) == message
    body = {}
    record_launch_attestation(body, **fields)  # type: ignore[arg-type]
    path.write_text(json.dumps(body), encoding="utf-8")
    assert _arm_receipt_problem(arm) is None


def test_arms_root_defaults_outside_the_clone_and_refuses_playbook_ancestors(tmp_path: Path) -> None:
    from v2.prepare_cycle import ArmsRootError, arms_root_problem, default_arms_root, prepare_arms

    today = date.today().isoformat()
    default = default_arms_root(today)
    assert default == Path.home() / f"jaxs-arms-{today}"
    assert arms_root_problem(default) is None
    inside = REPO / ".local" / "cycle2-dry-v14-refused"
    with pytest.raises(ArmsRootError, match="inside the repository"):
        prepare_arms(inside)
    assert not inside.exists()
    for marker, kind in (
        ("AGENTS.md", "file"),
        (".cursor", "dir"),
        ("CLAUDE.md", "file"),
        (".cursorrules", "file"),
    ):
        base = tmp_path / marker.replace(".", "")
        base.mkdir()
        target = base / marker
        if kind == "dir":
            target.mkdir()
        else:
            target.write_text("playbook\n", encoding="utf-8")
        with pytest.raises(ArmsRootError, match=marker):
            prepare_arms(base / "arms")
        assert not (base / "arms").exists()
    receipt = prepare_arms(tmp_path / "clean-arms")
    assert receipt["arms_root_outside_clone"] is True
    assert receipt["openings"] == 84
    assert Path(str(receipt["root"])).resolve() == (tmp_path / "clean-arms").resolve()


def test_install_sh_fails_clearly_without_python312(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["PY"] = "python3.12-not-installed"
    env["VENV"] = str(tmp_path / "venv")
    completed = subprocess.run(
        ["bash", str(REPO / "solver" / "install.sh")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert completed.returncode != 0
    assert "python3.12" in completed.stderr
    assert "not found" in completed.stderr
    assert not (tmp_path / "venv").exists()
