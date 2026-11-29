"""Dry-prepare the six arm trees. Does not launch a model."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from isolation import contamination
from workspace import prepare_workspace

from .contract import ARMS, ON_ARMS, PACK_IDS

L2 = Path(__file__).resolve().parents[1]
DEFAULT_DEST = L2.parents[1] / ".local" / "cycle2-dry"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def prepare_arms(dest: Path | None = None) -> dict[str, Any]:
    """Build one folder per pack in each of the six arms.

    Parameters
    ----------
    dest : Path | None
        Root that will contain ``off-grok`` and the other arms.
        Existing trees are replaced.

    Returns
    -------
    dict
        Receipt: file lists, skill hash, contamination hits.
    """
    import shutil

    root = (dest or DEFAULT_DEST).resolve()
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    skill_hashes: dict[str, str] = {}
    receipt: dict[str, Any] = {"root": str(root), "arms": {}}
    for arm in ARMS:
        arm_info: dict[str, Any] = {"packs": {}, "has_cursor": arm in ON_ARMS}
        for pack_id in PACK_IDS:
            trial = root / arm / pack_id
            prepare_workspace(
                pack_id,
                trial,
                condition="with" if arm in ON_ARMS else "without",
            )
            names = sorted(p.name for p in trial.iterdir() if p.name != ".cursor")
            hits = contamination(trial)
            skill = trial / ".cursor" / "skills" / "jaxs-knife" / "SKILL.md"
            if arm in ON_ARMS:
                skill_hashes.setdefault(arm, file_sha256(skill))
            arm_info["packs"][pack_id] = {
                "visible": names,
                "contamination": hits,
                "skill_present": skill.is_file(),
            }
        receipt["arms"][arm] = arm_info
    hashes = set(skill_hashes.values())
    receipt["on_skill_sha256"] = sorted(hashes)
    receipt["skill_hashes_match"] = len(hashes) == 1
    from v2.score_arm import skill_tree_sha256

    receipt["skill_tree_sha256"] = skill_tree_sha256(L2.parents[1] / "jaxs-knife")
    receipt["pack_count"] = len(PACK_IDS)
    receipt["off_skill_count"] = sum(
        1 for arm in ARMS if arm not in ON_ARMS for _ in (root / arm).rglob("SKILL.md")
    )
    receipt["off_has_no_skill"] = receipt["off_skill_count"] == 0
    receipt["workspace_unit"] = "pack"
    receipt["openings"] = len(ARMS) * len(PACK_IDS)
    receipt["skill_location"] = "<arm>/<pack>/.cursor/skills/jaxs-knife"
    return receipt


def write_receipt(dest: Path | None = None) -> Path:
    """Prepare the arms and write ``receipt.json`` next to them.

    The receipt names the git tip and an America/Los_Angeles timestamp
    so a later freeze can show which tree was dry-prepared.
    """
    import subprocess
    from datetime import datetime
    from zoneinfo import ZoneInfo

    root = (dest or DEFAULT_DEST).resolve()
    receipt = prepare_arms(root)
    try:
        tip = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=L2.parents[1], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        tip = ""
    receipt["tip"] = tip
    receipt["prepared_at"] = datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(timespec="seconds")
    path = root / "receipt.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    print(write_receipt())
