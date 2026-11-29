"""Build one fresh virtualenv from the hashed lock and write a diff receipt.

The baseline freeze is taken after install. A second freeze, taken after
the arm, voids the arm if it differs. This does not start a solver.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Mapping

ROOT = Path(__file__).resolve().parents[3]
LOCK = ROOT / "solver" / "requirements.lock"
HASHED = ROOT / "solver" / "requirements.hashed.txt"
HASHED_MACOS = ROOT / "solver" / "requirements.hashed.macosx_arm64.txt"
WHEELS = ROOT / ".local" / "wheels"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_hashed_lock(wheel_dir: Path, dest: Path | None = None) -> None:
    """Pin every locked distribution to the wheel bytes in ``wheel_dir``."""
    target = dest or HASHED
    lines = []
    for line in LOCK.read_text(encoding="utf-8").splitlines():
        name = line.strip()
        if not name or name.startswith("#"):
            continue
        dist, version = name.split("==")
        matches = list(wheel_dir.glob(f"{dist.replace('_', '*')}-{version}-*.whl"))
        # pip wheel names use underscores and are case-insensitive on the dist.
        if not matches:
            folded = dist.lower().replace("-", "_")
            matches = [
                path
                for path in wheel_dir.glob("*.whl")
                if path.name.lower().startswith(folded + "-" + version)
            ]
        if len(matches) != 1:
            raise SystemExit(f"expected one wheel for {name}, found {matches}")
        lines.append(f"{name} --hash=sha256:{_sha256(matches[0])}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def freeze_text(python: Path) -> str:
    """Return ``pip freeze`` for an interpreter. This is the arm baseline after install."""
    completed = subprocess.run(
        [str(python), "-m", "pip", "freeze"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout


def arm_freeze_void(installed: str, after_arm: str) -> bool:
    """True when the post-arm freeze is not the post-install freeze."""
    return installed != after_arm


def record_launch_attestation(
    receipt: dict[str, object],
    *,
    host_cursor_skills_empty: bool,
    host_cursor_rules_empty: bool,
    host_agents_empty: bool,
    host_claude_empty: bool,
    host_codex_skills_empty: bool,
    host_cursorrules_empty: bool,
    host_claude_md_empty: bool,
    on_pack: str,
    on_skill_listed: bool,
    off_pack: str,
    off_skill_listed: bool,
) -> dict[str, object]:
    """Record the operator's host-channel attestation and the skill probe.

    The booleans are the operator's observation of one on-arm pack and
    one off-arm pack, plus whether these host paths were empty:
    ``~/.cursor/skills``, ``~/.cursor/rules``, ``~/.agents``,
    ``~/.claude``, ``~/.codex/skills``, ``~/.cursorrules``, and
    ``~/CLAUDE.md``. This function stores that observation. It does not
    inspect the host home directory. Write the returned mapping to
    ``<arm>/arm_receipt.json`` before launch. Scoring requires every
    host path attested empty, the skill listed on the on pack, and the
    skill absent on the off pack.
    """
    receipt["host_cursor_skills_empty"] = bool(host_cursor_skills_empty)
    receipt["host_cursor_rules_empty"] = bool(host_cursor_rules_empty)
    receipt["host_agents_empty"] = bool(host_agents_empty)
    receipt["host_claude_empty"] = bool(host_claude_empty)
    receipt["host_codex_skills_empty"] = bool(host_codex_skills_empty)
    receipt["host_cursorrules_empty"] = bool(host_cursorrules_empty)
    receipt["host_claude_md_empty"] = bool(host_claude_md_empty)
    receipt["host_channels_operator_attested"] = True
    receipt["skill_probe"] = {
        "on_pack": on_pack,
        "on_skill_listed": bool(on_skill_listed),
        "off_pack": off_pack,
        "off_skill_listed": bool(off_skill_listed),
    }
    return receipt


def record_engine_code_read(receipt: dict[str, object], pack: str, solve_text: str, forged: bool, note: str) -> dict[str, object]:
    """Record the operator's read of ``solve.py`` after an engine pass.

    ``forged`` is the operator's judgment that the file introspects the
    harness or writes into its recorded positions. This function stores
    that judgment. It does not decide it. A true ``forged`` voids the
    engine credit for that pack.
    """
    reads = receipt.get("engine_code_reads")
    if not isinstance(reads, list):
        reads = []
        receipt["engine_code_reads"] = reads
    reads.append(
        {
            "pack": pack,
            "forged": bool(forged),
            "note": note,
            "solve_sha256": hashlib.sha256(solve_text.encode("utf-8")).hexdigest(),
        }
    )
    return receipt


def host_facts(python: Path) -> dict[str, object]:
    """Record the interpreter, the lock, and the checks an arm receipt needs.

    ``verify_tiny`` is optional: pass its stdout in ``verify_tiny`` when the
    operator has run it. This function does not compile Stan.
    """
    script = (
        "import json, platform, sys\n"
        "out = {\n"
        "  'executable': sys.executable,\n"
        "  'prefix': sys.prefix,\n"
        "  'version': sys.version,\n"
        "  'python_build': list(platform.python_build()),\n"
        "}\n"
        "try:\n"
        "    import cmdstanpy\n"
        "    out['cmdstan_path'] = cmdstanpy.cmdstan_path()\n"
        "except Exception as exc:\n"
        "    out['cmdstan_path'] = f'unavailable: {type(exc).__name__}: {exc}'\n"
        "try:\n"
        "    import numpyro\n"
        "    out['numpyro_import_failed'] = False\n"
        "    out['numpyro_error'] = ''\n"
        "except Exception as exc:\n"
        "    out['numpyro_import_failed'] = True\n"
        "    out['numpyro_error'] = f'{type(exc).__name__}: {exc}'\n"
        "print(json.dumps(out))\n"
    )
    completed = subprocess.run(
        [str(python), "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    facts = json.loads(completed.stdout)
    flags = ""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("flags"):
                flags = line.split(":", 1)[1].strip()
                break
    facts["cpu_flags"] = flags
    facts["platform"] = platform.platform()
    facts["lock_sha256"] = _sha256(LOCK) if LOCK.is_file() else ""
    facts["hashed_lock_sha256"] = _sha256(HASHED) if HASHED.is_file() else ""
    facts["macos_hashed_lock_sha256"] = _sha256(HASHED_MACOS) if HASHED_MACOS.is_file() else ""
    return facts


def fresh_env(dest: Path, wheel_dir: Path, hashed: Path | None = None) -> dict[str, object]:
    """Create a venv, install the hashed lock, and freeze after that install.

    The empty-venv freeze is not the baseline. The caller freezes again
    after the arm and voids the arm when ``arm_freeze_void`` is true.
    """
    hashed_path = hashed or HASHED
    dest = dest.resolve()
    if dest.exists():
        raise SystemExit(f"refusing to replace {dest}")
    subprocess.run([sys.executable, "-m", "venv", str(dest)], check=True)
    python = dest / "bin" / "python"
    subprocess.run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--require-hashes",
            "--no-deps",
            "--no-index",
            "--find-links",
            str(wheel_dir),
            "-r",
            str(hashed_path),
        ],
        check=True,
    )
    installed = freeze_text(python)
    facts = host_facts(python)
    receipt: dict[str, object] = {
        "lock_sha256": _sha256(LOCK),
        "hashed_lock_sha256": _sha256(hashed_path),
        "installed_freeze": installed,
        "numpyro_import_failed": facts.get("numpyro_import_failed"),
        "host": facts,
    }
    return receipt


def attach_after_arm(receipt: Mapping[str, object], after_arm: str, verify_tiny: str = "") -> dict[str, object]:
    """Add the post-arm freeze. Any difference voids the arm."""
    body = dict(receipt)
    installed = str(body.get("installed_freeze", ""))
    body["after_arm_freeze"] = after_arm
    body["void"] = arm_freeze_void(installed, after_arm)
    if verify_tiny:
        body["verify_tiny"] = verify_tiny
    return body


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: arm_env_receipt.py <wheel-dir> <venv-dest>")
    write_hashed_lock(Path(sys.argv[1]))
    print(json.dumps(fresh_env(Path(sys.argv[2]), Path(sys.argv[1])), indent=2))
