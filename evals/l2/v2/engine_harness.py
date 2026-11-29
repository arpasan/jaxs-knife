"""Executed BlackJAX check for packs X1 and X2.

The child process blocks Stan, PyMC, PyTensor, Numba, and NumPyro, and it
blocks process launches and JAX host callbacks. It wraps the
``SamplingAlgorithm`` constructor. The wrapper folds a fixed salt into the
step key and, when the step returns a concrete array, records that position.

Three processes call ``run_inference`` with three different seeds. The seed
argument itself changes. A scanned chain is one Python entry into the step.
The pass rule is that a BlackJAX ``SamplingAlgorithm`` was built, its step
ran, no banned engine ran, each posterior has at least eight draws, the
three seeds do not return the same draws, and an unsalted re-run at the
first seed changes at least 90% of the raw positions (or of the returned
draws when no returned column is a recorded position). Eight is the draw
floor, not a count of Python calls. Position coverage is a flag, not a
pass condition.

The static scan rejects source that touches closure cells or this module.
It does not stop ``inspect.getclosurevars`` or a split token. A jitted
``lax.scan`` does not yield concrete positions to the wrapper, so a traced
run is marked ``traced_only``. The salt difference is what ties those
draws to the BlackJAX key. A hand-written sampler that calls one
BlackJAX step and returns something else fails that difference.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import traceback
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
DRAW_ATOL = 1e-6
# Fixed fold. Independence of the three grades is the seed, not this salt.
FIXED_SALT = 0x51A7
SEED_OFFSETS = (0, 104729, 224737)
_STACK = ("jax", "jaxlib", "blackjax", "arviz", "numpy")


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
    salts: tuple[int, int] = (FIXED_SALT, FIXED_SALT),
) -> dict[str, Any]:
    """Three fresh processes with three seeds. ``salts`` is ignored.

    The second argument remains so older callers still import. The salt
    inside the wrapper is ``FIXED_SALT`` on every run.
    """
    del salts
    solve_py = Path(solve_py)
    data_path = Path(data_path)
    scan_hits = static_scan(solve_py)
    work = Path(tempfile.mkdtemp(prefix="jk-engine-"))
    runs: list[dict[str, Any]] = []
    unsalted: dict[str, Any] = {}
    try:
        for offset in SEED_OFFSETS:
            run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=work))
            runs.append(
                _one_process(solve_py, data_path, int(seed) + int(offset), timeout_s, run_dir, salt=FIXED_SALT)
            )
        # Same seed as the first process, with the fold skipped. fold_in(key, 0)
        # is not the unsalted key, so this process passes no salt at all.
        unsalted_dir = Path(tempfile.mkdtemp(prefix="unsalted-", dir=work))
        unsalted = _one_process(solve_py, data_path, int(seed), timeout_s, unsalted_dir, salt=None)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    errors = [str(run.get("error")) for run in runs if run.get("error")]
    if unsalted.get("error"):
        errors.append(str(unsalted.get("error")))
    infra = any(bool(run.get("infra")) for run in runs) or bool(unsalted.get("infra"))
    draws = [run.get("draws") for run in runs]
    seeds_differ = _seeds_differ(draws)
    positions_accounted = all(bool(run.get("positions_accounted", False)) for run in runs) and bool(runs)
    traced_only = any(bool(run.get("traced_only")) for run in runs)
    salt_changes, salt_on = _salt_changes(runs[0] if runs else {}, unsalted)
    n_draws = int(runs[0].get("n_draws") or 0) if runs else 0
    steps = int(runs[0].get("steps") or 0) if runs else 0
    built = int(runs[0].get("built") or 0) if runs else 0
    passed = (
        not scan_hits
        and not errors
        and not infra
        and built >= 1
        and steps >= 1
        and n_draws >= MIN_DRAWS
        and seeds_differ
        and salt_changes
    )
    return {
        "engine_pass": bool(passed),
        "seeds_differ": bool(seeds_differ),
        "positions_accounted": bool(positions_accounted),
        "salt_changes": bool(salt_changes),
        "salt_on": salt_on,
        "traced_only": bool(traced_only),
        "steps": steps,
        "built": built,
        "n_draws": n_draws,
        "static_hits": scan_hits,
        "errors": errors,
        "infra": bool(infra),
        "min_draws": MIN_DRAWS,
        "rerun_netcdf": [run.get("nc_bytes") for run in runs if isinstance(run.get("nc_bytes"), (bytes, bytearray))],
        "seeds": [int(seed) + int(offset) for offset in SEED_OFFSETS],
    }


def _seeds_differ(draws: list[Any]) -> bool:
    arrays = [np.asarray(item, dtype=np.float64) for item in draws if item is not None]
    if len(arrays) < 3:
        return False
    for left, right in ((arrays[0], arrays[1]), (arrays[0], arrays[2]), (arrays[1], arrays[2])):
        if left.shape != right.shape:
            return True
        if float(np.max(np.abs(left - right))) <= DRAW_ATOL:
            return False
    return True


def _one_process(
    solve_py: Path,
    data_path: Path,
    seed: int,
    timeout_s: float,
    out_dir: Path,
    *,
    salt: int | None,
) -> dict[str, Any]:
    payload = {
        "solve": str(solve_py.resolve()),
        "data": str(data_path.resolve()),
        "seed": int(seed),
        "salt": None if salt is None else int(salt),
        "out": str(out_dir / "draws.npz"),
        "nc": str(out_dir / "inference_data.nc"),
        "meta": str(out_dir / "meta.json"),
        "recorded": str(out_dir / "recorded.npy"),
    }
    command = [sys.executable, "-m", "evals.l2.v2.engine_harness", "--worker", json.dumps(payload)]
    repo = str(Path(__file__).resolve().parents[3])
    env = os.environ.copy()
    previous = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = repo if not previous else repo + os.pathsep + previous
    try:
        completed = subprocess.run(
            command,
            cwd=str(solve_py.resolve().parent),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {"error": f"timeout after {timeout_s}s", "infra": True, "stdout": exc.stdout, "stderr": exc.stderr}
    meta_path = Path(payload["meta"])
    if completed.returncode != 0 or not meta_path.is_file():
        # A process that dies without our handler must not be read as a pass,
        # and it is not a scientific miss. A solver exception is written to
        # meta and exits 0.
        tail = (completed.stderr or completed.stdout or "")[-800:]
        return {"error": f"worker exit {completed.returncode}: {tail}", "infra": True}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("error"):
        return meta
    loaded = np.load(payload["out"])
    draws = loaded["draws"]
    raw = loaded["raw"] if "raw" in loaded.files else draws
    recorded_path = Path(payload["recorded"])
    recorded = np.load(recorded_path) if recorded_path.is_file() else np.array([], dtype=np.float64)
    meta["draws"] = draws
    meta["raw"] = raw
    # The worker's flag is coverage of raw position columns only. The old
    # all-value 90% match stays available as a diagnostic and is not the pass.
    meta["positions_accounted"] = bool(meta.get("positions_accounted"))
    meta["traced_only"] = int(np.asarray(recorded).size) == 0
    nc_path = Path(payload["nc"])
    if nc_path.is_file():
        meta["nc_bytes"] = nc_path.read_bytes()
    else:
        meta["error"] = "worker wrote no InferenceData"
        meta["positions_accounted"] = False
    return meta


def _column_coverage(values: np.ndarray, recorded: np.ndarray) -> float:
    """Share of a returned column that appears in the recorded position pool."""
    values = np.asarray(values, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    recorded = np.asarray(recorded, dtype=np.float64).ravel()
    recorded = recorded[np.isfinite(recorded)]
    if values.size == 0 or recorded.size == 0:
        return 0.0
    pool = np.unique(np.round(recorded, 5))
    return float(np.mean(np.isin(np.round(values, 5), pool)))


def _salt_changes(salted: Mapping[str, Any], unsalted: Mapping[str, Any]) -> tuple[bool, str]:
    """True when at least 90% of the compared elements move by more than 1e-6.

    Prefer raw position columns. When the solver returns only transformed
    quantities, those columns are not in the position pool, and the check
    uses the returned draws instead.
    """
    left_raw = salted.get("raw")
    right_raw = unsalted.get("raw")
    if (
        left_raw is not None
        and right_raw is not None
        and np.asarray(left_raw).size
        and np.asarray(right_raw).size
    ):
        return _bulk_differs(left_raw, right_raw), "raw_positions"
    return _bulk_differs(salted.get("draws"), unsalted.get("draws")), "returned_draws"


def _bulk_differs(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return False
    a = np.asarray(left, dtype=np.float64).ravel()
    b = np.asarray(right, dtype=np.float64).ravel()
    if a.shape != b.shape or a.size == 0:
        return False
    finite = np.isfinite(a) & np.isfinite(b)
    if int(finite.sum()) == 0:
        return False
    differ = np.abs(a[finite] - b[finite]) > DRAW_ATOL
    return bool(float(np.mean(differ)) >= 0.90)


def _install_worker(salt: int | None, solve_dir: Path) -> dict[str, int]:
    """Block foreign stacks and salt every BlackJAX sampling step."""
    # h5py's first import asks the platform for the processor through
    # subprocess. Do that before process launches are blocked.
    import h5py  # noqa: F401
    import h5netcdf  # noqa: F401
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

    counts: dict[str, Any] = {"steps": 0, "built": 0, "positions": []}
    original = SamplingAlgorithm.__new__

    def _remember(state: Any) -> None:
        for attr in ("position", "particles"):
            value = getattr(state, attr, None)
            if value is None:
                continue
            try:
                array = np.asarray(value, dtype=np.float64)
            except Exception:  # noqa: BLE001 — tracers are not concrete
                continue
            if array.size and np.issubdtype(array.dtype, np.floating) and np.isfinite(array).any():
                counts["positions"].append(np.asarray(array, dtype=np.float64).ravel())

    def patched(cls: type, init: Any, step: Any) -> Any:
        counts["built"] += 1
        if getattr(step, "_jk_salted", False):
            return original(cls, init, step)

        def salted(rng_key: Any, state: Any, *args: Any, **kwargs: Any) -> Any:
            counts["steps"] += 1
            if salt is not None:
                rng_key = jax.random.fold_in(rng_key, jnp.uint32(int(salt) & 0xFFFFFFFF))
            out = step(rng_key, state, *args, **kwargs)
            _remember(out[0] if isinstance(out, tuple) and out else out)
            return out

        salted._jk_salted = True  # type: ignore[attr-defined]
        return original(cls, init, salted)

    SamplingAlgorithm.__new__ = staticmethod(patched)  # type: ignore[method-assign]
    # Modules that already bound the name keep the same class object, so the
    # patched constructor is what ``blackjax.nuts(...)`` calls.
    del blackjax
    return counts


def _stack_missing(exc: BaseException) -> bool:
    """True only when the missing module's top-level name is the grader stack.

    ``No module named 'numpyro'`` contains the letters of ``numpy``. Matching
    the exception text would call that an infrastructure failure. The check
    uses ``exc.name`` and an exact top-level match.
    """
    if not isinstance(exc, (ImportError, ModuleNotFoundError)):
        return False
    name = getattr(exc, "name", None)
    if not isinstance(name, str) or not name:
        return False
    root = name.split(".", 1)[0]
    return root in _STACK


def _worker_main(payload: Mapping[str, Any]) -> None:
    meta_path = Path(str(payload["meta"]))
    solve_dir = Path(str(payload["solve"])).resolve().parent
    os.chdir(solve_dir)
    if str(solve_dir) not in sys.path:
        sys.path.insert(0, str(solve_dir))
    try:
        raw_salt = payload.get("salt")
        salt = None if raw_salt is None else int(raw_salt)
        counts = _install_worker(salt, solve_dir)
        spec = importlib.util.spec_from_file_location("solve_checked", str(payload["solve"]))
        if spec is None or spec.loader is None:
            raise RuntimeError("solve.py could not be loaded")
        module = importlib.util.module_from_spec(spec)
        sys.modules["solve_checked"] = module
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
        recorded_parts = counts["positions"]
        recorded = np.concatenate(recorded_parts) if recorded_parts else np.array([], dtype=np.float64)
        raw_pieces: list[np.ndarray] = []
        coverages: list[float] = []
        for values in pieces:
            coverage = _column_coverage(values, recorded)
            coverages.append(coverage)
            # A traced scan records nothing. Every returned column is then
            # the position the sampler produced, including after a transform
            # that happened inside the scan.
            if recorded.size == 0 or coverage >= 0.9:
                raw_pieces.append(values)
        raw = np.concatenate(raw_pieces) if raw_pieces else np.array([], dtype=np.float64)
        n_draws = int(posterior.sizes.get("draw", draws.size))
        np.savez(str(payload["out"]), draws=draws, raw=raw)
        if recorded.size:
            np.save(str(payload["recorded"]), recorded)
        idata.to_netcdf(str(payload["nc"]))
        # Flag: at least one returned column is a raw position, or nothing
        # concrete was recorded (a jitted scan). Derived columns do not vote.
        positions_accounted = recorded.size == 0 or any(item >= 0.9 for item in coverages)
        meta = {
            "steps": counts["steps"],
            "built": counts["built"],
            "n_draws": n_draws,
            "error": "",
            "infra": False,
            "positions_accounted": bool(positions_accounted),
        }
    except BaseException as exc:  # noqa: BLE001 — SystemExit and ImportError must be reported
        meta = {
            "steps": 0,
            "built": 0,
            "n_draws": 0,
            "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            "infra": _stack_missing(exc),
        }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        _worker_main(json.loads(sys.argv[2]))
    else:
        sys.stderr.write(textwrap.dedent(
            "usage: python -m evals.l2.v2.engine_harness --worker <json>\n"
        ))
        raise SystemExit(2)
