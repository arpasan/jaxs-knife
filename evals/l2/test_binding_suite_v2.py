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
SUITE = REPO / ".local" / "cycle2-sealed-suite-v3"
MAINTENANCE = REPO / ".local" / "cycle2-sealed-maintenance"
HISTORICAL = REPO / ".local" / "cycle2-sealed-084ab6cc"
SUITE_V2_MANIFEST = "794ff2bd13bc392b5e57b4ff79caf63c165d2a10ccfeaef359c722bc6038ffe4"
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


def test_suite_v3_binds_the_current_checkout() -> None:
    raw = (SUITE / "FREEZE_MANIFEST.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest != SUITE_V2_MANIFEST
    assert digest.encode() not in raw
    manifest = json.loads(raw)
    assert manifest["suite_revision"] == "v3-2026-11-23"
    assert manifest["supersedes"] == SUITE_V2_MANIFEST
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
    binding = inspect_binding(manifest, code_root=REPO, sealed_root=SUITE)
    assert binding["ok"] is True
    assert binding["failures"] == []
