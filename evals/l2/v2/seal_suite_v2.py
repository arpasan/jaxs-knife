"""Write the suite-v3 seal without touching historical seals.

The tree starts as a copy of suite v2 (manifest 794ff2bd), which is left
in place as the superseded seal. Public pins are rehashed from the
current checkout. Working-tree PROTOCOL.md and OPERATOR.md replace the
copies inherited from the maintenance seal. X1 and X2 oracles are the
grid-quadrature references. This does not launch a solver.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / ".local" / "cycle2-sealed-suite-v2"
DEST = ROOT / ".local" / "cycle2-sealed-suite-v3"
PACKS = ROOT / "evals" / "l2" / "packs"
STAGING = ROOT / ".local" / "staging" / "x-packs"
SUPERSEDED = "794ff2bd13bc392b5e57b4ff79caf63c165d2a10ccfeaef359c722bc6038ffe4"
DOCS = ("PROTOCOL.md", "OPERATOR.md")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _seal_entry(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def main() -> None:
    source_manifest = SOURCE / "FREEZE_MANIFEST.json"
    if not source_manifest.is_file():
        raise SystemExit(f"suite v2 seal is absent: {SOURCE}")
    source_bytes = source_manifest.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != SUPERSEDED:
        raise SystemExit("suite v2 manifest is not the superseded seal")
    if DEST.exists():
        shutil.rmtree(DEST)
    shutil.copytree(SOURCE, DEST)
    if source_manifest.read_bytes() != source_bytes:
        raise SystemExit("copying the new seal changed the superseded manifest")
    for name in DOCS:
        shutil.copy2(ROOT / "evals" / "l2" / name, DEST / name)
    for pack_id in ("X1", "X2", "J2", "P1"):
        frozen = DEST / "frozen-inputs" / pack_id
        frozen.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PACKS / pack_id / "prompt.md", frozen / "prompt.md")
    for pack_id in ("X1", "X2"):
        oracle_src = STAGING / f"{pack_id}.json"
        if not oracle_src.is_file():
            raise SystemExit(f"missing staged oracle {oracle_src}")
        target = DEST / pack_id
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(oracle_src, target / "oracle.json")
        frozen = DEST / "frozen-inputs" / pack_id
        for name in ("data.csv", "pack.json"):
            shutil.copy2(PACKS / pack_id / name, frozen / name)
    manifest_path = DEST / "FREEZE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel in manifest["public_hashes"]:
        manifest["public_hashes"][rel] = _sha256(ROOT / rel)
    sealed = manifest["sealed_files"]
    for name in DOCS:
        sealed[name] = _seal_entry(DEST / name)
    for pack_id in ("P1", "J2"):
        rel = f"frozen-inputs/{pack_id}/prompt.md"
        sealed[rel] = _seal_entry(DEST / rel)
    for pack_id in ("X1", "X2"):
        for rel in (
            f"{pack_id}/oracle.json",
            f"frozen-inputs/{pack_id}/prompt.md",
            f"frozen-inputs/{pack_id}/data.csv",
            f"frozen-inputs/{pack_id}/pack.json",
        ):
            sealed[rel] = _seal_entry(DEST / rel)
    manifest["models"] = [
        "Grok 4.7 (High Fast)",
        "Opus 5.5 (Medium)",
        "Gemini 4 Neon (High)",
    ]
    manifest["arms"] = ["off-grok", "off-opus", "off-gemini", "on-grok", "on-opus", "on-gemini"]
    manifest["logical_attempts"] = (
        "6 workspaces x 14 packs = 84 logical scored attempts, not 84 launches"
    )
    manifest["suite_revision"] = "v3-2026-11-23"
    manifest["status"] = "suite-v3-pending-review"
    manifest["supersedes"] = SUPERSEDED
    manifest["run_ready"] = False
    manifest["solvers_launched"] = False
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    digest = _sha256(manifest_path)
    text = manifest_path.read_text(encoding="utf-8")
    if digest in text:
        raise SystemExit("manifest embeds its own digest")
    print(digest)


if __name__ == "__main__":
    main()
