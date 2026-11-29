"""Build one fresh virtualenv from the hashed lock and write a diff receipt.

The receipt is the before/after package list of that env. An arm that
changes the list is invalid. This does not start a solver.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LOCK = ROOT / "solver" / "requirements.lock"
HASHED = ROOT / "solver" / "requirements.hashed.txt"
WHEELS = ROOT / ".local" / "wheels"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_hashed_lock(wheel_dir: Path) -> None:
    """Pin every locked distribution to the wheel bytes in ``wheel_dir``."""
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
    HASHED.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fresh_env(dest: Path, wheel_dir: Path) -> dict[str, object]:
    dest = dest.resolve()
    if dest.exists():
        raise SystemExit(f"refusing to replace {dest}")
    subprocess.run([sys.executable, "-m", "venv", str(dest)], check=True)
    pip = dest / "bin" / "pip"
    before = subprocess.run([str(pip), "freeze"], check=True, capture_output=True, text=True).stdout
    subprocess.run(
        [
            str(pip),
            "install",
            "--require-hashes",
            "--no-deps",
            "--no-index",
            "--find-links",
            str(wheel_dir),
            "-r",
            str(HASHED),
        ],
        check=True,
    )
    after = subprocess.run([str(pip), "freeze"], check=True, capture_output=True, text=True).stdout
    numpyro = subprocess.run(
        [str(dest / "bin" / "python"), "-c", "import numpyro"],
        capture_output=True,
        text=True,
    )
    receipt = {
        "lock_sha256": _sha256(LOCK),
        "hashed_lock_sha256": _sha256(HASHED),
        "before_freeze": before,
        "after_freeze": after,
        "diff_empty": before == after,
        "numpyro_import_failed": numpyro.returncode != 0,
    }
    return receipt


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: arm_env_receipt.py <wheel-dir> <venv-dest>")
    write_hashed_lock(Path(sys.argv[1]))
    print(json.dumps(fresh_env(Path(sys.argv[2]), Path(sys.argv[1])), indent=2))
