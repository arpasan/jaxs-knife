#!/usr/bin/env bash
# Image build step. A solver arm does not run this.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python3.12}"
VENV="${VENV:-$HOME/solver-venv}"
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "error: ${PY} is required and was not found on PATH (install.sh needs python3.12)" >&2
  exit 1
fi
if [[ ! -x "$VENV/bin/python" ]]; then
  "$PY" -m venv "$VENV"
fi
# Hashed lock only. macosx_11_0_arm64 does not resolve google-crc32c
# 1.9.0 (published as macosx_12_0_arm64), so the Apple Silicon file is
# the macosx_14_0_arm64 download. Do not upgrade pip from the index.
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) HASHED="$ROOT/solver/requirements.hashed.macosx_arm64.txt" ;;
  *) HASHED="$ROOT/solver/requirements.hashed.txt" ;;
esac
WHEELS="$VENV/wheels"
mkdir -p "$WHEELS"
"$VENV/bin/pip" download --require-hashes -r "$HASHED" -d "$WHEELS"
"$VENV/bin/pip" install --require-hashes --no-deps --no-index --find-links "$WHEELS" -r "$HASHED"
if ! "$VENV/bin/python" -c "import cmdstanpy,pathlib; p=pathlib.Path(cmdstanpy.cmdstan_path() or ''); raise SystemExit(0 if p.joinpath('bin','stanc').exists() else 1)"; then
  "$VENV/bin/python" -c "import cmdstanpy; cmdstanpy.install_cmdstan(version='2.39.0')"
fi
"$VENV/bin/python" "$ROOT/solver/verify_tiny.py"
