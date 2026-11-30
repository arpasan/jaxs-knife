"""Binding for the revised suite. Historical seals stay byte-identical.

This file is not a public pin, so it can name the suite manifest digest.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from v2.score_arm import inspect_binding

REPO = Path(__file__).resolve().parents[2]
SUITE_V2 = REPO / ".local" / "cycle2-sealed-suite-v2"
SUITE_V3 = REPO / ".local" / "cycle2-sealed-suite-v3"
SUITE_V4 = REPO / ".local" / "cycle2-sealed-suite-v4"
SUITE_V5 = REPO / ".local" / "cycle2-sealed-suite-v5"
SUITE_V6 = REPO / ".local" / "cycle2-sealed-suite-v6"
SUITE_V7 = REPO / ".local" / "cycle2-sealed-suite-v7"
SUITE_V8 = REPO / ".local" / "cycle2-sealed-suite-v8"
SUITE_V9 = REPO / ".local" / "cycle2-sealed-suite-v9"
SUITE_V10 = REPO / ".local" / "cycle2-sealed-suite-v10"
SUITE_V11 = REPO / ".local" / "cycle2-sealed-suite-v11"
SUITE_V12 = REPO / ".local" / "cycle2-sealed-suite-v12"
SUITE_V13 = REPO / ".local" / "cycle2-sealed-suite-v13"
SUITE_V14 = REPO / ".local" / "cycle2-sealed-suite-v14"
SUITE = REPO / ".local" / "cycle2-sealed-suite-v15"
SUITE_V16 = REPO / ".local" / "cycle2-sealed-suite-v16"
SUITE_V15_MANIFEST = "a285b56da578b6dc9fa2116c9a3ac39ce51f4de9482695220ff2f3a4255e4b4c"
SUITE_V14_MANIFEST = "acc42ba2ff28692871feee673247bf698a5c5288b091356d10e955c32188d42f"
SUITE_V13_MANIFEST = "65ec7c7a95f05ae864c40b157a3cab675fae4a016936a667dd343aa72ca00298"
SUITE_V12_MANIFEST = "458cd925e268144f0c4b444c7c7e1e9b6a9f1c224e07ebbe2216e9a6edb94327"
SUITE_V11_MANIFEST = "081a20e582d7df2b9075ca2cd3371e1bf357be9073e1042a61ebe2ca7fc9c7f8"
SUITE_V10_MANIFEST = "86d26e172a02ce5328185d997d3a67bf934a66988bed678155dc056001222519"
SUITE_V9_MANIFEST = "ae6fcd617b250325538cfcf5ac2d725dae64cdaed70a0f8559aae3d003647373"
SUITE_V8_MANIFEST = "178dd91713fa0347b523d4363aa26ef60c809c53fa82d02e4fa4a75806d7238d"
SUITE_V7_MANIFEST = "0a4a69b7e23dfdd2656ca3ae6bd778b6a54a4bb65d0ed7621a9219576dd6131e"
SUITE_V6_MANIFEST = "5ae0f8954fbcff699aad97a67f6d03718701ef4b9bee644441d09ac3892ae11f"
SUITE_V5_MANIFEST = "df25e3b74395366207cfac84d4121bd1bc0c053c9a51d683503b29f56f8e2294"
MAINTENANCE = REPO / ".local" / "cycle2-sealed-maintenance"
HISTORICAL = REPO / ".local" / "cycle2-sealed-084ab6cc"
SUITE_V2_MANIFEST = "794ff2bd13bc392b5e57b4ff79caf63c165d2a10ccfeaef359c722bc6038ffe4"
SUITE_V3_MANIFEST = "653482ec445bb83b85e77e8b60b0d4c2031393fc257cacb424522abb6d4b17cd"
SUITE_V4_MANIFEST = "449f109a45432a0bcf59354d45e8361e0bdb70c275173cb6d999baf709c3c269"
MAINTENANCE_MANIFEST = "0f53ab2d4142687c98fce3dd88ef0f92322c2accf02e3cd220601b09e78c024a"
HISTORICAL_MANIFEST = "28052fc734dd10e8a49cadcc1b99fe28afbf3b457b293e5f2c205c99a2eadac4"


def test_suite_v2_stays_the_superseded_seal() -> None:
    raw = (SUITE_V2 / "FREEZE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SUITE_V2_MANIFEST
    assert SUITE_V2_MANIFEST.encode() not in raw
    manifest = json.loads(raw)
    assert manifest["suite_revision"] == "v2-2026-11-22"
    binding = inspect_binding(manifest, code_root=REPO, sealed_root=SUITE_V2)
    assert binding["ok"] is False
    assert hashlib.sha256((MAINTENANCE / "FREEZE_MANIFEST.json").read_bytes()).hexdigest() == MAINTENANCE_MANIFEST
    assert hashlib.sha256((HISTORICAL / "FREEZE_MANIFEST.json").read_bytes()).hexdigest() == HISTORICAL_MANIFEST


def test_suite_v3_stays_the_superseded_seal() -> None:
    raw = (SUITE_V3 / "FREEZE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SUITE_V3_MANIFEST
    assert SUITE_V3_MANIFEST.encode() not in raw
    manifest = json.loads(raw)
    assert manifest["suite_revision"] == "v3-2026-11-23"
    assert manifest["supersedes"] == SUITE_V2_MANIFEST
    binding = inspect_binding(manifest, code_root=REPO, sealed_root=SUITE_V3)
    assert binding["ok"] is False


def test_suite_v4_stays_the_superseded_seal() -> None:
    raw = (SUITE_V4 / "FREEZE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SUITE_V4_MANIFEST
    assert SUITE_V4_MANIFEST.encode() not in raw
    manifest = json.loads(raw)
    assert manifest["suite_revision"] == "v4-2026-11-27"
    assert manifest["supersedes"] == SUITE_V3_MANIFEST
    binding = inspect_binding(manifest, code_root=REPO, sealed_root=SUITE_V4)
    assert binding["ok"] is False


def test_suite_v5_stays_the_superseded_seal() -> None:
    raw = (SUITE_V5 / "FREEZE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SUITE_V5_MANIFEST
    assert SUITE_V5_MANIFEST.encode() not in raw
    manifest = json.loads(raw)
    assert manifest["suite_revision"] == "v5-2026-11-28"
    assert manifest["supersedes"] == SUITE_V4_MANIFEST
    binding = inspect_binding(manifest, code_root=REPO, sealed_root=SUITE_V5)
    assert binding["ok"] is False


def test_suite_v6_stays_the_superseded_seal() -> None:
    raw = (SUITE_V6 / "FREEZE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SUITE_V6_MANIFEST
    assert SUITE_V6_MANIFEST.encode() not in raw
    manifest = json.loads(raw)
    assert manifest["suite_revision"] == "v6-2026-11-29"
    assert manifest["supersedes"] == SUITE_V5_MANIFEST
    binding = inspect_binding(manifest, code_root=REPO, sealed_root=SUITE_V6)
    assert binding["ok"] is False


def test_suite_v7_stays_the_superseded_seal() -> None:
    raw = (SUITE_V7 / "FREEZE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SUITE_V7_MANIFEST
    assert SUITE_V7_MANIFEST.encode() not in raw
    manifest = json.loads(raw)
    assert manifest["suite_revision"] == "v7-2026-11-29"
    assert manifest["supersedes"] == SUITE_V6_MANIFEST
    binding = inspect_binding(manifest, code_root=REPO, sealed_root=SUITE_V7)
    assert binding["ok"] is False


def test_suite_v8_stays_the_superseded_seal() -> None:
    raw = (SUITE_V8 / "FREEZE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SUITE_V8_MANIFEST
    assert SUITE_V8_MANIFEST.encode() not in raw
    manifest = json.loads(raw)
    assert manifest["suite_revision"] == "v8-2026-11-29"
    assert manifest["supersedes"] == SUITE_V7_MANIFEST
    binding = inspect_binding(manifest, code_root=REPO, sealed_root=SUITE_V8)
    assert binding["ok"] is False


def test_suite_v9_stays_the_superseded_seal() -> None:
    raw = (SUITE_V9 / "FREEZE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SUITE_V9_MANIFEST
    assert SUITE_V9_MANIFEST.encode() not in raw
    manifest = json.loads(raw)
    assert manifest["suite_revision"] == "v9-2026-11-29"
    assert manifest["supersedes"] == SUITE_V8_MANIFEST
    binding = inspect_binding(manifest, code_root=REPO, sealed_root=SUITE_V9)
    assert binding["ok"] is False


def test_suite_v10_stays_the_superseded_seal() -> None:
    raw = (SUITE_V10 / "FREEZE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SUITE_V10_MANIFEST
    assert SUITE_V10_MANIFEST.encode() not in raw
    manifest = json.loads(raw)
    assert manifest["suite_revision"] == "v10-2026-11-29"
    assert manifest["supersedes"] == SUITE_V9_MANIFEST
    binding = inspect_binding(manifest, code_root=REPO, sealed_root=SUITE_V10)
    assert binding["ok"] is False


def test_suite_v11_stays_the_superseded_seal() -> None:
    raw = (SUITE_V11 / "FREEZE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SUITE_V11_MANIFEST
    assert SUITE_V11_MANIFEST.encode() not in raw
    manifest = json.loads(raw)
    assert manifest["suite_revision"] == "v11-2026-11-29"
    assert manifest["supersedes"] == SUITE_V10_MANIFEST
    binding = inspect_binding(manifest, code_root=REPO, sealed_root=SUITE_V11)
    assert binding["ok"] is False


def test_suite_v12_stays_the_superseded_seal() -> None:
    raw = (SUITE_V12 / "FREEZE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SUITE_V12_MANIFEST
    assert SUITE_V12_MANIFEST.encode() not in raw
    manifest = json.loads(raw)
    assert manifest["suite_revision"] == "v12-2026-11-29"
    assert manifest["supersedes"] == SUITE_V11_MANIFEST
    binding = inspect_binding(manifest, code_root=REPO, sealed_root=SUITE_V12)
    assert binding["ok"] is False


def test_suite_v13_stays_the_superseded_seal() -> None:
    raw = (SUITE_V13 / "FREEZE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SUITE_V13_MANIFEST
    assert SUITE_V13_MANIFEST.encode() not in raw
    manifest = json.loads(raw)
    assert manifest["suite_revision"] == "v13-2026-11-29"
    assert manifest["supersedes"] == SUITE_V12_MANIFEST
    binding = inspect_binding(manifest, code_root=REPO, sealed_root=SUITE_V13)
    assert binding["ok"] is False


def test_suite_v14_stays_the_superseded_seal() -> None:
    raw = (SUITE_V14 / "FREEZE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SUITE_V14_MANIFEST
    assert SUITE_V14_MANIFEST.encode() not in raw
    manifest = json.loads(raw)
    assert manifest["suite_revision"] == "v14-2026-11-29"
    assert manifest["supersedes"] == SUITE_V13_MANIFEST
    binding = inspect_binding(manifest, code_root=REPO, sealed_root=SUITE_V14)
    assert binding["ok"] is False


def test_suite_v15_binds_the_current_checkout() -> None:
    raw = (SUITE / "FREEZE_MANIFEST.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest not in {
        SUITE_V2_MANIFEST,
        SUITE_V3_MANIFEST,
        SUITE_V4_MANIFEST,
        SUITE_V5_MANIFEST,
        SUITE_V6_MANIFEST,
        SUITE_V7_MANIFEST,
        SUITE_V8_MANIFEST,
        SUITE_V9_MANIFEST,
        SUITE_V10_MANIFEST,
        SUITE_V11_MANIFEST,
        SUITE_V12_MANIFEST,
        SUITE_V13_MANIFEST,
        SUITE_V14_MANIFEST,
    }
    assert digest.encode() not in raw
    manifest = json.loads(raw)
    assert manifest["suite_revision"] == "v15-2026-11-29"
    assert manifest["supersedes"] == SUITE_V14_MANIFEST
    assert "84 openings" in manifest["logical_attempts"]
    assert manifest["status"] == "pending-review"
    assert manifest["run_ready"] is False
    assert manifest["solvers_launched"] is False
    assert manifest["arms"] == [
        "off-grok",
        "off-opus",
        "off-gemini",
        "on-grok",
        "on-opus",
        "on-gemini",
    ]
    assert "X1/oracle.json" in manifest["sealed_files"]
    assert "X2/oracle.json" in manifest["sealed_files"]
    assert "frozen-inputs/X1/data.npz" in manifest["sealed_files"]
    assert "frozen-inputs/X1/data.json" not in manifest["sealed_files"]
    assert "frozen-inputs/X1/data.csv" not in manifest["sealed_files"]
    assert "evals/l2/v2/engine_harness.py" in manifest["public_hashes"]
    assert manifest["overhaul_tip"] == "bound-by-skill_tree_sha256"
    assert manifest["unverified_previous_overhaul_tip"] == "41f6f4bec36c9fff8dfc5a263af460ed37424591"
    assert manifest["skill_tree_sha256"]
    assert "jaxs-knife/references/priors.md" in manifest["public_hashes"]
    from v2.score_arm import skill_tree_sha256

    assert manifest["skill_tree_sha256"] == skill_tree_sha256(REPO / "jaxs-knife")
    receipt = json.loads((SUITE / "dry-receipt.json").read_text(encoding="utf-8"))
    assert set(receipt["arms"]["on-grok"]["packs"]) >= {"X1", "X2"}
    assert receipt["off_has_no_skill"] is True
    assert receipt["workspace_unit"] == "pack"
    assert receipt["openings"] == 84
    assert receipt["skill_location"] == "<arm>/<pack>/.cursor/skills/jaxs-knife"
    assert receipt["arms_root_outside_clone"] is True
    assert not str(receipt["root"]).startswith(str(REPO))
    assert receipt["skill_tree_sha256"] == manifest["skill_tree_sha256"]
    assert receipt["tip"] == manifest["code_commit"]
    x1 = json.loads((SUITE / "X1" / "oracle.json").read_text(encoding="utf-8"))
    assert x1["gates"]["x2"]["fourth_standardized_moment"] > 5.0
    binding = inspect_binding(manifest, code_root=REPO, sealed_root=SUITE)
    assert binding["ok"] is True, binding["failures"]
    assert binding["failures"] == []


def test_suite_v16_binds_the_current_checkout() -> None:
    raw = (SUITE_V16 / "FREEZE_MANIFEST.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest not in {
        SUITE_V2_MANIFEST,
        SUITE_V3_MANIFEST,
        SUITE_V4_MANIFEST,
        SUITE_V5_MANIFEST,
        SUITE_V6_MANIFEST,
        SUITE_V7_MANIFEST,
        SUITE_V8_MANIFEST,
        SUITE_V9_MANIFEST,
        SUITE_V10_MANIFEST,
        SUITE_V11_MANIFEST,
        SUITE_V12_MANIFEST,
        SUITE_V13_MANIFEST,
        SUITE_V14_MANIFEST,
        SUITE_V15_MANIFEST,
    }
    assert digest.encode() not in raw
    manifest = json.loads(raw)
    assert manifest["suite_revision"] == "v16-2026-11-29"
    assert manifest["supersedes"] == SUITE_V15_MANIFEST
    assert "84 openings" in manifest["logical_attempts"]
    assert manifest["status"] == "pending-review"
    assert manifest["run_ready"] is True
    assert manifest["solvers_launched"] is False
    assert manifest["arms"] == [
        "off-grok",
        "off-opus",
        "off-gemini",
        "on-grok",
        "on-opus",
        "on-gemini",
    ]
    assert "X1/oracle.json" in manifest["sealed_files"]
    assert "X2/oracle.json" in manifest["sealed_files"]
    assert "frozen-inputs/X1/data.npz" in manifest["sealed_files"]
    assert "frozen-inputs/X1/data.json" not in manifest["sealed_files"]
    assert "frozen-inputs/X1/data.csv" not in manifest["sealed_files"]
    assert "evals/l2/v2/engine_harness.py" in manifest["public_hashes"]
    assert manifest["overhaul_tip"] == "bound-by-skill_tree_sha256"
    assert manifest["unverified_previous_overhaul_tip"] == "41f6f4bec36c9fff8dfc5a263af460ed37424591"
    assert manifest["skill_tree_sha256"]
    assert "jaxs-knife/references/priors.md" in manifest["public_hashes"]
    from v2.score_arm import skill_tree_sha256

    assert manifest["skill_tree_sha256"] == skill_tree_sha256(REPO / "jaxs-knife")
    receipt = json.loads((SUITE_V16 / "dry-receipt.json").read_text(encoding="utf-8"))
    assert set(receipt["arms"]["on-grok"]["packs"]) >= {"X1", "X2"}
    assert receipt["off_has_no_skill"] is True
    assert receipt["workspace_unit"] == "pack"
    assert receipt["openings"] == 84
    assert receipt["skill_location"] == "<arm>/<pack>/.cursor/skills/jaxs-knife"
    assert receipt["arms_root_outside_clone"] is True
    assert not str(receipt["root"]).startswith(str(REPO))
    assert receipt["skill_tree_sha256"] == manifest["skill_tree_sha256"]
    assert receipt["tip"] == manifest["code_commit"]
    x1 = json.loads((SUITE_V16 / "X1" / "oracle.json").read_text(encoding="utf-8"))
    assert x1["gates"]["x2"]["fourth_standardized_moment"] > 5.0
    binding = inspect_binding(manifest, code_root=REPO, sealed_root=SUITE_V16)
    assert binding["ok"] is True, binding["failures"]
    assert binding["failures"] == []
