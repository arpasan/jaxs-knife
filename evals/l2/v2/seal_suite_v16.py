"""Write the suite-v16 seal without touching historical seals.

The tree starts as a copy of suite v15 so the frozen oracles stay. The X1
and X2 oracles come from that v15 seal. The dry receipt is regenerated from
this checkout, outside the clone. It is not copied from v15. Public pins are
rehashed. ``run_ready`` is true.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from evals.l2.v2.score_arm import skill_tree_sha256

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / ".local" / "cycle2-sealed-suite-v15"
DEST = ROOT / ".local" / "cycle2-sealed-suite-v16"
PACKS = ROOT / "evals" / "l2" / "packs"
STAGING = SOURCE
SUPERSEDED = "a285b56da578b6dc9fa2116c9a3ac39ce51f4de9482695220ff2f3a4255e4b4c"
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
        if path.name == ".DS_Store" or path.name.startswith("._"):
            continue
        rels.append(path.relative_to(ROOT).as_posix())
    return sorted(rels)


def _regenerate_receipt() -> dict[str, object]:
    l2 = str(ROOT / "evals" / "l2")
    if l2 not in sys.path:
        sys.path.insert(0, l2)
    from v2.prepare_cycle import default_arms_root, write_receipt

    arms = default_arms_root()
    print(f"arms root {arms}", file=sys.stderr)
    path = write_receipt(arms)
    receipt = json.loads(path.read_text(encoding="utf-8"))
    packs = receipt["arms"]["on-grok"]["packs"]
    if "X1" not in packs or "X2" not in packs or len(packs) != 14:
        raise SystemExit(f"dry receipt is not the 14-pack tree: {sorted(packs)}")
    if receipt.get("off_has_no_skill") is not True:
        raise SystemExit("off arms contain a skill")
    expected = skill_tree_sha256(ROOT / "jaxs-knife")
    if receipt.get("skill_tree_sha256") != expected:
        raise SystemExit("dry receipt skill hash is not this tree")
    if not receipt.get("tip"):
        raise SystemExit("dry receipt has no git tip")
    if receipt.get("workspace_unit") != "pack" or receipt.get("openings") != 84:
        raise SystemExit("dry receipt is not 84 pack openings")
    if receipt.get("skill_location") != "<arm>/<pack>/.cursor/skills/jaxs-knife":
        raise SystemExit("dry receipt skill location is not the pack folder")
    if receipt.get("arms_root_outside_clone") is not True:
        raise SystemExit("dry receipt arms root is not outside the clone")
    arms_root = Path(str(receipt.get("root", ""))).resolve()
    try:
        arms_root.relative_to(ROOT.resolve())
    except ValueError:
        pass
    else:
        raise SystemExit("dry receipt arms root is inside the clone")
    return receipt


def main() -> None:
    source_manifest = SOURCE / "FREEZE_MANIFEST.json"
    if not source_manifest.is_file():
        raise SystemExit(f"suite v15 seal is absent: {SOURCE}")
    source_bytes = source_manifest.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != SUPERSEDED:
        raise SystemExit("suite v15 manifest is not the superseded seal")
    receipt = _regenerate_receipt()
    if DEST.exists():
        shutil.rmtree(DEST)
    shutil.copytree(SOURCE, DEST)
    if source_manifest.read_bytes() != source_bytes:
        raise SystemExit("copying the new seal changed the superseded manifest")
    for name in DOCS:
        shutil.copy2(ROOT / "evals" / "l2" / name, DEST / name)
    for pack_id in ("X1", "X2"):
        oracle_src = STAGING / pack_id / "oracle.json"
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
    receipt_path = DEST / "dry-receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if "2026-11-06" in receipt_path.read_text(encoding="utf-8"):
        raise SystemExit("dry receipt is still the November 6 file")
    manifest_path = DEST / "FREEZE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel in list(manifest["public_hashes"]):
        manifest["public_hashes"][rel] = _sha256(ROOT / rel)
    for rel in _skill_rels():
        manifest["public_hashes"][rel] = _sha256(ROOT / rel)
    sealed = manifest["sealed_files"]
    for name in DOCS:
        sealed[name] = _seal_entry(DEST / name)
    sealed["dry-receipt.json"] = _seal_entry(receipt_path)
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
    manifest["suite_revision"] = "v16-2026-11-29"
    manifest["status"] = "pending-review"
    manifest["supersedes"] = SUPERSEDED
    manifest["run_ready"] = True
    manifest["solvers_launched"] = False
    manifest["unverified_previous_overhaul_tip"] = UNVERIFIED_TIP
    manifest["overhaul_tip"] = "bound-by-skill_tree_sha256"
    manifest["overhaul_tip_note"] = (
        f"{UNVERIFIED_TIP} is the label on the v5 manifest. It is not in this "
        "clone's history and is not the tree this seal binds. The binding is "
        "skill_tree_sha256 plus one public hash per file in jaxs-knife/."
    )
    manifest["on_arm_skill"] = (
        "<workspace>/.cursor/skills/jaxs-knife, a copy of the inner jaxs-knife/ directory; "
        "<workspace> is the pack folder"
    )
    manifest["logical_attempts"] = (
        "6 arms x 14 pack folders = 84 openings; each pack folder is its own workspace"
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
    if manifest["code_commit"] != receipt.get("tip"):
        raise SystemExit("dry receipt tip is not HEAD")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    digest = _sha256(manifest_path)
    text = manifest_path.read_text(encoding="utf-8")
    if digest in text:
        raise SystemExit("manifest embeds its own digest")
    if source_manifest.read_bytes() != source_bytes:
        raise SystemExit("sealing v16 changed the v15 manifest")
    print(digest)


if __name__ == "__main__":
    main()
