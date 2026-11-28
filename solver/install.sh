#!/usr/bin/env bash
# Image build step. A solver arm does not run this.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python3}"
VENV="${VENV:-$HOME/solver-venv}"
if [[ ! -x "$VENV/bin/python" ]]; then
  "$PY" -m venv "$VENV"
fi
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install -r "$ROOT/solver/requirements.lock"
if ! "$VENV/bin/python" -c "import cmdstanpy,pathlib; p=pathlib.Path(cmdstanpy.cmdstan_path() or ''); raise SystemExit(0 if p.joinpath('bin','stanc').exists() else 1)"; then
  "$VENV/bin/python" -c "import cmdstanpy; cmdstanpy.install_cmdstan(version='2.39.0')"
fi
"$VENV/bin/python" "$ROOT/solver/verify_tiny.py"
