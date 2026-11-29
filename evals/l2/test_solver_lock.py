"""NumPyro 0.18 does not import against the pinned JAX, so the lock omits it."""

from __future__ import annotations

from pathlib import Path


def test_lock_does_not_require_numpyro() -> None:
    lock = Path(__file__).resolve().parents[2] / "solver" / "requirements.lock"
    lines = [line.strip().lower() for line in lock.read_text(encoding="utf-8").splitlines()]
    assert all(not line.startswith("numpyro") for line in lines)
    try:
        import numpyro  # noqa: F401
    except ImportError:
        return
    raise AssertionError("numpyro imports; the pinned image is supposed to leave it absent")
