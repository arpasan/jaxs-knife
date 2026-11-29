"""Executed BlackJAX check for packs X1 and X2.

The child process blocks Stan, PyMC, PyTensor, Numba, and NumPyro, and it
blocks process launches and JAX host callbacks. It wraps the
``SamplingAlgorithm`` constructor so the step sees a salted PRNG key.
A scanned chain is one Python entry into that step. The pass rule is that
the wrapped step ran, the returned posterior has at least eight draws, a
repeat with the same salt matches to 1e-8, and a different salt changes
the draws. Eight is the draw floor, not a count of Python calls: a
``lax.scan`` of a long chain is one outer call.

A solver who reads the salt out of the wrapper closure is a known residual.
The static scan rejects source that touches closure cells or this module.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, Mapping

import numpy as np

BLOCKED_IMPORTS = ("cmdstanpy", "pymc", "pytensor", "numba", "numpyro")
SUSPICIOUS = (
    "__closure__",
    "cell_contents",
    "co_freevars",
    "func_closure",
    "cr_frame",
    "gi_frame",
    "_jk_salt",
    "engine_harness",
)
MIN_DRAWS = 8
REPEAT_ATOL = 1e-8
SALT_ATOL = 1e-6


def static_scan(solve_py: Path) -> list[str]:
    """Return suspicious tokens in ``solve.py`` and sibling Python files."""
    hits: list[str] = []
    folder = solve_py.resolve().parent
    paths = [solve_py.resolve()]
    for path in folder.glob("*.py"):
        if path.resolve() not in paths:
            paths.append(path.resolve())
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        for token in SUSPICIOUS:
            if token in text:
                hits.append(f"{path.name}:{token}")
    return hits


def run_engine_check(
    solve_py: Path,
    data_path: Path,
    seed: int,
    *,
    timeout_s: float = 900.0,
    salts: tuple[int, int] = (0x51A7, 0xC0DE),
) -> dict[str, Any]:
    """Three fresh processes: seed, same-salt repeat, and a different salt."""
    solve_py = Path(solve_py)
    data_path = Path(data_path)
    scan_hits = static_scan(solve_py)
    runs: list[dict[str, Any]] = []
    for salt in (salts[0], salts[0], salts[1]):
        runs.append(_one_process(solve_py, data_path, seed, salt, timeout_s))
    first, second, third = runs
    repeat_ok = False
    salt_changes = False
    if first.get("draws") is not None and second.get("draws") is not None:
        repeat_ok = bool(np.allclose(first["draws"], second["draws"], atol=REPEAT_ATOL, rtol=0.0))
    if first.get("draws") is not None and third.get("draws") is not None:
        if first["draws"].shape == third["draws"].shape:
            salt_changes = bool(np.max(np.abs(first["draws"] - third["draws"])) > SALT_ATOL)
    n_draws = int(first.get("n_draws") or 0)
    steps = int(first.get("steps") or 0)
    built = int(first.get("built") or 0)
    errors = [str(run.get("error")) for run in runs if run.get("error")]
    passed = (
        not scan_hits
        and not errors
        and built >= 1
        and steps >= 1
        and n_draws >= MIN_DRAWS
        and repeat_ok
        and salt_changes
    )
    return {
        "engine_pass": bool(passed),
        "repeat_ok": bool(repeat_ok),
        "salt_changes": bool(salt_changes),
        "steps": steps,
        "built": built,
        "n_draws": n_draws,
        "static_hits": scan_hits,
        "errors": errors,
        "min_draws": MIN_DRAWS,
    }


def _one_process(solve_py: Path, data_path: Path, seed: int, salt: int, timeout_s: float) -> dict[str, Any]:
    out_dir = Path(os.environ.get("TMPDIR", "/tmp")) / f"engine-{os.getpid()}-{salt}"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "solve": str(solve_py.resolve()),
        "data": str(data_path.resolve()),
        "seed": int(seed),
        "salt": int(salt),
        "out": str(out_dir / "draws.npz"),
        "meta": str(out_dir / "meta.json"),
    }
    command = [sys.executable, "-m", "evals.l2.v2.engine_harness", "--worker", json.dumps(payload)]
    try:
        completed = subprocess.run(
            command,
            cwd=str(Path(__file__).resolve().parents[3]),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {"error": f"timeout after {timeout_s}s", "stdout": exc.stdout, "stderr": exc.stderr}
    meta_path = Path(payload["meta"])
    if not meta_path.is_file():
        tail = (completed.stderr or completed.stdout or "")[-800:]
        return {"error": f"worker exit {completed.returncode}: {tail}"}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("error"):
        return meta
    draws = np.load(payload["out"])["draws"]
    meta["draws"] = draws
    return meta


def _install_worker(salt: int, solve_dir: Path) -> dict[str, int]:
    """Block foreign stacks and salt every BlackJAX sampling step."""
    import jax
    import jax.numpy as jnp
    import blackjax
    from blackjax.base import SamplingAlgorithm

    jax.clear_caches()
    jax.config.update("jax_enable_x64", True)
    user_root = str(solve_dir.resolve())

    class _Blocker:
        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
            root = fullname.split(".", 1)[0]
            if root not in BLOCKED_IMPORTS:
                return None
            # Block only a solver file's own import. ArviZ probes NumPyro
            # while the solver is still on the stack; that probe is not the solver.
            frame = sys._getframe()
            while frame is not None:
                filename = frame.f_code.co_filename
                if "importlib" in filename or filename.endswith("engine_harness.py"):
                    frame = frame.f_back
                    continue
                if filename.startswith(user_root):
                    raise ImportError(f"blocked import: {fullname}")
                return None
            return None

    sys.meta_path.insert(0, _Blocker())

    def _denied(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("process launch is blocked")

    subprocess.Popen = _denied  # type: ignore[assignment]
    subprocess.run = _denied  # type: ignore[assignment]
    subprocess.call = _denied  # type: ignore[misc]
    subprocess.check_call = _denied  # type: ignore[assignment]
    subprocess.check_output = _denied  # type: ignore[assignment]
    os.system = _denied  # type: ignore[assignment]
    os.popen = _denied  # type: ignore[assignment]

    def _callback_denied(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("host callback is blocked")

    jax.pure_callback = _callback_denied  # type: ignore[attr-defined]
    if hasattr(jax, "io_callback"):
        jax.io_callback = _callback_denied  # type: ignore[attr-defined]
    experimental = getattr(jax, "experimental", None)
    if experimental is not None and hasattr(experimental, "io_callback"):
        experimental.io_callback = _callback_denied

    counts = {"steps": 0, "built": 0}
    original = SamplingAlgorithm.__new__

    def patched(cls: type, init: Any, step: Any) -> Any:
        counts["built"] += 1
        if getattr(step, "_jk_salted", False):
            return original(cls, init, step)

        def salted(rng_key: Any, state: Any, *args: Any, **kwargs: Any) -> Any:
            counts["steps"] += 1
            rng_key = jax.random.fold_in(rng_key, jnp.uint32(salt & 0xFFFFFFFF))
            return step(rng_key, state, *args, **kwargs)

        salted._jk_salted = True  # type: ignore[attr-defined]
        return original(cls, init, salted)

    SamplingAlgorithm.__new__ = staticmethod(patched)  # type: ignore[method-assign]
    # Modules that already bound the name keep the same class object, so the
    # patched constructor is what ``blackjax.nuts(...)`` calls.
    del blackjax
    return counts


def _worker_main(payload: Mapping[str, Any]) -> None:
    meta_path = Path(str(payload["meta"]))
    try:
        counts = _install_worker(int(payload["salt"]), Path(str(payload["solve"])).resolve().parent)
        spec = importlib.util.spec_from_file_location("solve_checked", str(payload["solve"]))
        if spec is None or spec.loader is None:
            raise RuntimeError("solve.py could not be loaded")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not hasattr(module, "run_inference"):
            raise RuntimeError("solve.py has no run_inference")
        idata = module.run_inference(str(payload["data"]), int(payload["seed"]))
        posterior = getattr(idata, "posterior", None)
        if posterior is None:
            raise RuntimeError("InferenceData has no posterior")
        names = sorted(posterior.data_vars)
        if not names:
            raise RuntimeError("posterior is empty")
        pieces = [np.asarray(posterior[name].values, dtype=np.float64).ravel() for name in names]
        draws = np.concatenate(pieces)
        n_draws = int(posterior.sizes.get("draw", 0))
        np.savez(str(payload["out"]), draws=draws)
        meta = {"steps": counts["steps"], "built": counts["built"], "n_draws": n_draws, "error": ""}
    except Exception as exc:  # noqa: BLE001 — the child must report every failure mode
        meta = {"steps": 0, "built": 0, "n_draws": 0, "error": f"{type(exc).__name__}: {exc}"}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        _worker_main(json.loads(sys.argv[2]))
    else:
        sys.stderr.write(textwrap.dedent(
            "usage: python -m evals.l2.v2.engine_harness --worker <json>\n"
        ))
        raise SystemExit(2)
