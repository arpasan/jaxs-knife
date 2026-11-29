"""Write the suite-v6 seal without touching historical seals.

The tree starts as a copy of suite v5 (manifest df25e3b7), which is left
in place. Public pins are rehashed from the current checkout. Every file
in the inner skill directory is pinned, and ``skill_tree_sha256`` is the
hash of that directory. Working-tree PROTOCOL.md and OPERATOR.md replace
the copies inherited from v5. X1 and X2 prompts, data, and staged oracles
replace the v5 packs. This does not launch a solver.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from evals.l2.v2.score_arm import skill_tree_sha256

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / ".local" / "cycle2-sealed-suite-v5"
DEST = ROOT / ".local" / "cycle2-sealed-suite-v6"
PACKS = ROOT / "evals" / "l2" / "packs"
STAGING = ROOT / ".local" / "staging" / "x-packs"
SUPERSEDED = "df25e3b74395366207cfac84d4121bd1bc0c053c9a51d683503b29f56f8e2294"
DOCS = ("PROTOCOL.md", "OPERATOR.md")
UNVERIFIED_TIP = "41f6f4bec36c9fff8dfc5a263af460ed37424591"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _seal_entry(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def _skill_rels() -> list[str]:
    rels: list[str] = []
    for path in (ROOT / "jaxs-knife").rglob("*"):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        rels.append(path.relative_to(ROOT).as_posix())
    return sorted(rels)


def main() -> None:
    source_manifest = SOURCE / "FREEZE_MANIFEST.json"
    if not source_manifest.is_file():
        raise SystemExit(f"suite v5 seal is absent: {SOURCE}")
    source_bytes = source_manifest.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != SUPERSEDED:
        raise SystemExit("suite v5 manifest is not the superseded seal")
    if DEST.exists():
        shutil.rmtree(DEST)
    shutil.copytree(SOURCE, DEST)
    if source_manifest.read_bytes() != source_bytes:
        raise SystemExit("copying the new seal changed the superseded manifest")
    for name in DOCS:
        shutil.copy2(ROOT / "evals" / "l2" / name, DEST / name)
    for pack_id in ("X1", "X2"):
        oracle_src = STAGING / f"{pack_id}.json"
        if not oracle_src.is_file():
            raise SystemExit(f"missing staged oracle {oracle_src}")
        target = DEST / pack_id
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(oracle_src, target / "oracle.json")
        frozen = DEST / "frozen-inputs" / pack_id
        frozen.mkdir(parents=True, exist_ok=True)
        for name in ("prompt.md", "data.npz", "pack.json"):
            shutil.copy2(PACKS / pack_id / name, frozen / name)
        for stale_name in ("data.json", "data.csv"):
            stale = frozen / stale_name
            if stale.exists():
                stale.unlink()
    manifest_path = DEST / "FREEZE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel in list(manifest["public_hashes"]):
        manifest["public_hashes"][rel] = _sha256(ROOT / rel)
    for rel in _skill_rels():
        manifest["public_hashes"][rel] = _sha256(ROOT / rel)
    sealed = manifest["sealed_files"]
    for name in DOCS:
        sealed[name] = _seal_entry(DEST / name)
    for pack_id in ("X1", "X2"):
        sealed.pop(f"frozen-inputs/{pack_id}/data.json", None)
        sealed.pop(f"frozen-inputs/{pack_id}/data.csv", None)
        for rel in (
            f"{pack_id}/oracle.json",
            f"frozen-inputs/{pack_id}/prompt.md",
            f"frozen-inputs/{pack_id}/data.npz",
            f"frozen-inputs/{pack_id}/pack.json",
        ):
            sealed[rel] = _seal_entry(DEST / rel)
    manifest["suite_revision"] = "v6-2026-11-29"
    manifest["status"] = "pending-review"
    manifest["supersedes"] = SUPERSEDED
    manifest["run_ready"] = False
    manifest["solvers_launched"] = False
    manifest["unverified_previous_overhaul_tip"] = UNVERIFIED_TIP
    manifest["overhaul_tip"] = "bound-by-skill_tree_sha256"
    manifest["overhaul_tip_note"] = (
        f"{UNVERIFIED_TIP} is the label on the v5 manifest. It is not in this "
        "clone's history and is not the tree this seal binds. The binding is "
        "skill_tree_sha256 plus one public hash per file in jaxs-knife/."
    )
    manifest["on_arm_skill"] = (
        "<workspace>/.cursor/skills/jaxs-knife, a copy of the inner jaxs-knife/ directory"
    )
    manifest["skill_tree_sha256"] = skill_tree_sha256(ROOT / "jaxs-knife")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    manifest["code_commit"] = commit.stdout.strip()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    digest = _sha256(manifest_path)
    text = manifest_path.read_text(encoding="utf-8")
    if digest in text:
        raise SystemExit("manifest embeds its own digest")
    if source_manifest.read_bytes() != source_bytes:
        raise SystemExit("sealing v6 changed the v5 manifest")
    print(digest)


if __name__ == "__main__":
    main()
