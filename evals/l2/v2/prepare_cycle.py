"""Dry-prepare the six arm trees. Does not launch a model."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

from isolation import contamination
from workspace import prepare_workspace

from .contract import ARMS, ON_ARMS, PACK_IDS

L2 = Path(__file__).resolve().parents[1]
REPO = L2.parents[1]
_ANCESTOR_MARKERS: tuple[str, ...] = ("AGENTS.md", ".cursor", "CLAUDE.md", ".cursorrules")


class ArmsRootError(ValueError):
    """The arms root would sit under a playbook or inside the clone."""


def default_arms_root(day: str | None = None) -> Path:
    """Return ``~/jaxs-arms-<date>``, outside the clone.

    Parameters
    ----------
    day : str | None
        ISO date. The default is today's date.
    """
    stamp = day if day is not None else date.today().isoformat()
    return Path.home() / f"jaxs-arms-{stamp}"


def arms_root_problem(dest: Path, repo: Path | None = None) -> str | None:
    """Return why ``dest`` cannot hold the six arm trees.

    A root inside the repository is refused. So is a root whose
    ancestor, walking up to ``$HOME`` and not including ``$HOME``,
    contains ``AGENTS.md``, ``.cursor``, ``CLAUDE.md``, or
    ``.cursorrules``. ``None`` means the root is allowed.
    """
    root = dest.resolve()
    repo_root = (repo if repo is not None else REPO).resolve()
    try:
        root.relative_to(repo_root)
    except ValueError:
        pass
    else:
        return f"arms root is inside the repository: {root}"
    home = Path.home().resolve()
    current = root.parent
    while current != current.parent and current != home:
        for marker in _ANCESTOR_MARKERS:
            if (current / marker).exists():
                return f"arms root has ancestor {marker}: {current}"
        current = current.parent
    return None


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
        Existing trees are replaced. The default is
        ``~/jaxs-arms-<date>``, outside this clone. A root inside the
        repository, or under an ancestor playbook up to ``$HOME``,
        raises ``ArmsRootError``.

    Returns
    -------
    dict
        Receipt: file lists, skill hash, contamination hits.
    """
    import shutil

    root = (dest if dest is not None else default_arms_root()).resolve()
    problem = arms_root_problem(root)
    if problem:
        raise ArmsRootError(problem)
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

    receipt["skill_tree_sha256"] = skill_tree_sha256(REPO / "jaxs-knife")
    receipt["pack_count"] = len(PACK_IDS)
    receipt["off_skill_count"] = sum(
        1 for arm in ARMS if arm not in ON_ARMS for _ in (root / arm).rglob("SKILL.md")
    )
    receipt["off_has_no_skill"] = receipt["off_skill_count"] == 0
    receipt["workspace_unit"] = "pack"
    receipt["openings"] = len(ARMS) * len(PACK_IDS)
    receipt["skill_location"] = "<arm>/<pack>/.cursor/skills/jaxs-knife"
    receipt["arms_root_outside_clone"] = True
    return receipt


def write_receipt(dest: Path | None = None) -> Path:
    """Prepare the arms and write ``receipt.json`` next to them.

    The receipt names the git tip and an America/Los_Angeles timestamp
    so a later freeze can show which tree was dry-prepared.
    """
    import subprocess
    from datetime import datetime
    from zoneinfo import ZoneInfo

    root = (dest if dest is not None else default_arms_root()).resolve()
    receipt = prepare_arms(root)
    try:
        tip = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        tip = ""
    receipt["tip"] = tip
    receipt["prepared_at"] = datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(timespec="seconds")
    path = root / "receipt.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    receipt_path = write_receipt()
    print(receipt_path.parent)
    print(receipt_path)
