"""Executed BlackJAX check for packs X1 and X2.

The child process blocks Stan, PyMC, PyTensor, Numba, and NumPyro, and it
blocks process launches. It blocks JAX host callbacks that the solver
itself calls. A library frame, such as a BlackJAX progress bar, may call
``jax.debug.callback``. The wrapper folds a fixed salt into the step key
and records positions, including pytree leaves, from a harness-owned
callback. The child is pinned to CPU.

A counted step is one defined in the installed BlackJAX package. A
user function wrapped in ``SamplingAlgorithm`` is not counted, and its
return value is not a recorded position. A library ``build_kernel`` or
``blackjax.nuts`` step is counted, including when the log-density is
the solver's. A ``build_kernel`` on a submodule, such as
``blackjax.mcmc.nuts`` or ``blackjax.smc``, counts when that function
is defined in the installed package. A user-defined step does not.

Three salted processes use three seeds. Two unsalted processes repeat the
first seed. The repeat must match at 1e-8 on CPU before any movement
counts. Each scored continuous column must then move on at least 90% of
its elements, and at least one of those columns must match one recorded
coordinate by an exact strictly monotone map (identity, affine, exp, tanh,
sigmoid, or softplus). A column with a chain axis is linked per chain:
each chain's row against each coordinate's tail, and against the window
that ends at that chain's last step. Discrete, constant, and extra
columns are ignored.

This axis is evidence, not proof. The salt and the recorded-position list
live on the wrapped step's closure. A solver that introspects that closure
can forge both. The static scan walks tokens and the AST, skipping
comments and string literals. It does not stop a split token or a
deliberate read of harness internals. An ``engine_pass`` is followed by
a read of ``solve.py``.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import io
import json
import os
import pkgutil
import shutil
import subprocess
import sys
import tempfile
import textwrap
import tokenize
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

BLOCKED_IMPORTS = ("cmdstanpy", "pymc", "pytensor", "numba", "numpyro")
# Code tokens only. A comment or a string that spells one of these is not a hit.
_BANNED_ROOTS = frozenset({"inspect", "gc", "ctypes", "engine_harness", "_jk_salt"})
_BANNED_ATTRS = frozenset({
    "getclosurevars",
    "__closure__",
    "cell_contents",
    "__globals__",
    "f_locals",
    "f_back",
    "co_freevars",
    "func_closure",
    "cr_frame",
    "gi_frame",
    "_getframe",
    "_jk_salt",
})
_DOTTED_TAILS = ("debug.callback", "pure_callback", "io_callback")
ANCHOR_ATOL = 1e-5
MIN_DRAWS = 8
DRAW_ATOL = 1e-6
REPEAT_ATOL = 1e-8
# Fixed fold. Independence of the three grades is the seed, not this salt.
FIXED_SALT = 0x51A7
SEED_OFFSETS = (0, 104729, 224737)
_STACK = ("jax", "jaxlib", "blackjax", "arviz", "numpy")


def _token_skip() -> set[int]:
    skipped = {
        tokenize.COMMENT,
        tokenize.STRING,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENCODING,
        tokenize.ENDMARKER,
    }
    for name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END"):
        kind = getattr(tokenize, name, None)
        if kind is not None:
            skipped.add(kind)
    return skipped


def _dotted_banned(dotted: str) -> bool:
    return any(dotted == tail or dotted.endswith("." + tail) for tail in _DOTTED_TAILS)


def _ast_dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _ast_dotted(node.value)
        if base is None:
            return node.attr
        return f"{base}.{node.attr}"
    return None


def _scan_tokens(filename: str, text: str) -> list[str]:
    """Imports, attributes, and calls, with comments and strings removed."""
    try:
        raw = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return [f"{filename}:unparsed"]
    skipped = _token_skip()
    code = [tok for tok in raw if tok.type not in skipped]
    hits: list[str] = []
    for index, tok in enumerate(code):
        if tok.type != tokenize.NAME:
            continue
        word = tok.string
        prev = code[index - 1] if index else None
        nxt = code[index + 1] if index + 1 < len(code) else None
        prev_dot = prev is not None and prev.type == tokenize.OP and prev.string == "."
        next_dot = nxt is not None and nxt.type == tokenize.OP and nxt.string == "."
        next_call = nxt is not None and nxt.type == tokenize.OP and nxt.string == "("
        prev_import = prev is not None and prev.type == tokenize.NAME and prev.string in {"import", "from"}
        if word in _BANNED_ROOTS and (prev_dot or next_dot or next_call or prev_import):
            hits.append(f"{filename}:{word}")
        if word in _BANNED_ATTRS and (prev_dot or next_call):
            hits.append(f"{filename}:.{word}")
        if word in {"pure_callback", "io_callback"} and (prev_dot or next_call):
            hits.append(f"{filename}:{word}")
        if word == "callback" and prev_dot and index >= 3:
            mid = code[index - 2]
            dot = code[index - 3]
            if (
                mid.type == tokenize.NAME
                and mid.string == "debug"
                and dot.type == tokenize.OP
                and dot.string == "."
            ):
                hits.append(f"{filename}:debug.callback")
    return hits


def _scan_ast(filename: str, text: str) -> list[str]:
    """The same bans, read off import, attribute, and call nodes."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return [f"{filename}:unparsed"]
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] in _BANNED_ROOTS or any(part in _BANNED_ATTRS for part in parts):
                    hits.append(f"{filename}:import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            parts = module.split(".") if module else []
            if parts and (parts[0] in _BANNED_ROOTS or _dotted_banned(module)):
                hits.append(f"{filename}:from {module}")
            for alias in node.names:
                banned_alias = alias.name in _BANNED_ROOTS or alias.name in _BANNED_ATTRS
                if banned_alias or alias.name in {"pure_callback", "io_callback"}:
                    hits.append(f"{filename}:import {alias.name}")
        elif isinstance(node, ast.Attribute):
            if node.attr in _BANNED_ATTRS or node.attr in _BANNED_ROOTS:
                hits.append(f"{filename}:.{node.attr}")
            dotted = _ast_dotted(node)
            if dotted is not None and _dotted_banned(dotted):
                hits.append(f"{filename}:{dotted}")
        elif isinstance(node, ast.Call):
            dotted = _ast_dotted(node.func)
            if dotted is None:
                continue
            head = dotted.split(".", 1)[0]
            if head in _BANNED_ROOTS or _dotted_banned(dotted):
                hits.append(f"{filename}:call {dotted}")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in _BANNED_ROOTS:
            hits.append(f"{filename}:{node.id}")
    return hits


def _unique(hits: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for hit in hits:
        if hit in seen:
            continue
        seen.add(hit)
        ordered.append(hit)
    return ordered


def static_scan(solve_py: Path) -> list[str]:
    """Return introspection imports, attributes, and calls.

    Comments and string literals are not hits. ``solve.py`` and sibling
    Python files in the same directory are scanned.
    """
    folder = solve_py.resolve().parent
    paths = [solve_py.resolve()]
    for path in folder.glob("*.py"):
        if path.resolve() not in paths:
            paths.append(path.resolve())
    hits: list[str] = []
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        hits.extend(_scan_tokens(path.name, text))
        hits.extend(_scan_ast(path.name, text))
    return _unique(hits)


def run_engine_check(
    solve_py: Path,
    data_path: Path,
    seed: int,
    *,
    timeout_s: float = 900.0,
    salts: tuple[int, int] = (FIXED_SALT, FIXED_SALT),
    scored: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Three salted seeds, plus two unsalted repeats of the first seed.

    ``salts`` is ignored. ``scored`` names the columns that must move. When
    it is omitted, every continuous column is scored.
    """
    del salts
    solve_py = Path(solve_py)
    data_path = Path(data_path)
    scan_hits = static_scan(solve_py)
    work = Path(tempfile.mkdtemp(prefix="jk-engine-"))
    runs: list[dict[str, Any]] = []
    unsalted: dict[str, Any] = {}
    repeat: dict[str, Any] = {}
    try:
        for offset in SEED_OFFSETS:
            run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=work))
            runs.append(
                _one_process(solve_py, data_path, int(seed) + int(offset), timeout_s, run_dir, salt=FIXED_SALT)
            )
        # Same seed as the first process, with the fold skipped. fold_in(key, 0)
        # is not the unsalted key, so these processes pass no salt at all.
        unsalted_dir = Path(tempfile.mkdtemp(prefix="unsalted-", dir=work))
        unsalted = _one_process(solve_py, data_path, int(seed), timeout_s, unsalted_dir, salt=None)
        repeat_dir = Path(tempfile.mkdtemp(prefix="repeat-", dir=work))
        repeat = _one_process(solve_py, data_path, int(seed), timeout_s, repeat_dir, salt=None)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    errors = [str(run.get("error")) for run in runs if run.get("error")]
    if unsalted.get("error"):
        errors.append(str(unsalted.get("error")))
    if repeat.get("error"):
        errors.append(str(repeat.get("error")))
    infra = (
        any(bool(run.get("infra")) for run in runs)
        or bool(unsalted.get("infra"))
        or bool(repeat.get("infra"))
    )
    draws = [run.get("draws") for run in runs]
    seeds_differ = _seeds_differ(draws)
    traced_only = any(bool(run.get("traced_only")) for run in runs)
    first = runs[0] if runs else {}
    deterministic = _columns_match(unsalted.get("columns"), repeat.get("columns"))
    chosen = _continuous_names(first.get("columns"), scored)
    salt_changes = bool(
        deterministic and _each_moves(first.get("columns"), unsalted.get("columns"), chosen)
    )
    anchored = bool(
        _any_anchor(
            first.get("columns"),
            first.get("recorded"),
            chosen,
            first.get("position_rows"),
            first.get("column_shapes"),
        )
    )
    positions_accounted = anchored
    n_draws = int(first.get("n_draws") or 0) if runs else 0
    steps = int(first.get("steps") or 0) if runs else 0
    built = int(first.get("built") or 0) if runs else 0
    rows = first.get("position_rows")
    position_shape = [int(dim) for dim in rows.shape] if isinstance(rows, np.ndarray) else []
    passed = (
        not scan_hits
        and not errors
        and not infra
        and built >= 1
        and steps >= 1
        and n_draws >= MIN_DRAWS
        and seeds_differ
        and deterministic
        and salt_changes
        and anchored
    )
    return {
        "engine_pass": bool(passed),
        "seeds_differ": bool(seeds_differ),
        "positions_accounted": bool(positions_accounted),
        "salt_changes": bool(salt_changes),
        "salt_on": "scored_columns",
        "anchored": bool(anchored),
        "nondeterministic": not bool(deterministic),
        "traced_only": bool(traced_only),
        "steps": steps,
        "built": built,
        "n_draws": n_draws,
        "position_shape": position_shape,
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
    # The worker writes into a copy. The saved inference_data.nc stays put.
    trial = solve_py.resolve().parent
    trial_copy = out_dir / "trial"
    shutil.copytree(
        trial,
        trial_copy,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        dirs_exist_ok=False,
    )
    solve_copy = trial_copy / solve_py.name
    payload = {
        "solve": str(solve_copy),
        "data": str(data_path.resolve()),
        "seed": int(seed),
        "salt": None if salt is None else int(salt),
        "out": str(out_dir / "draws.npz"),
        "nc": str(out_dir / "inference_data.nc"),
        "meta": str(out_dir / "meta.json"),
        "recorded": str(out_dir / "recorded.npy"),
        "steps": str(out_dir / "steps.npy"),
    }
    command = [sys.executable, "-m", "evals.l2.v2.engine_harness", "--worker", json.dumps(payload)]
    repo = str(Path(__file__).resolve().parents[3])
    env = os.environ.copy()
    previous = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = repo if not previous else repo + os.pathsep + previous
    env["JAX_PLATFORMS"] = "cpu"
    try:
        completed = subprocess.run(
            command,
            cwd=str(trial_copy),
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
    names = [str(name) for name in (meta.get("column_names") or [])]
    columns: dict[str, np.ndarray] = {}
    for index, name in enumerate(names):
        key = f"c{index}"
        if key in loaded.files:
            columns[name] = np.asarray(loaded[key], dtype=np.float64)
    recorded_path = Path(payload["recorded"])
    recorded = np.load(recorded_path) if recorded_path.is_file() else np.array([], dtype=np.float64)
    steps_path = Path(str(payload["steps"]))
    steps = np.load(steps_path) if steps_path.is_file() else None
    shapes_raw = meta.get("column_shapes") if isinstance(meta.get("column_shapes"), dict) else {}
    shapes = {str(name): tuple(int(dim) for dim in dims) for name, dims in shapes_raw.items()}
    meta["draws"] = draws
    meta["raw"] = raw
    meta["columns"] = columns
    meta["recorded"] = np.asarray(recorded, dtype=np.float64)
    meta["position_rows"] = steps
    meta["column_shapes"] = shapes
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


def _finite(values: Any) -> np.ndarray:
    flat = np.asarray(values, dtype=np.float64).ravel()
    return flat[np.isfinite(flat)]


def _is_continuous(values: Any) -> bool:
    """A scored column that can carry a BlackJAX position.

    Integer-valued columns, columns with three or fewer distinct values,
    and columns that do not move at all are skipped.
    """
    flat = _finite(values)
    if flat.size < MIN_DRAWS:
        return False
    if float(np.max(flat) - np.min(flat)) <= REPEAT_ATOL:
        return False
    if bool(np.all(np.abs(flat - np.round(flat)) <= 1e-8)):
        return False
    if int(np.unique(np.round(flat, 6)).size) <= 3:
        return False
    return True


def _continuous_names(columns: Any, scored: Sequence[str] | None) -> list[str]:
    if not isinstance(columns, dict):
        return []
    names = list(columns) if scored is None else [str(name) for name in scored if str(name) in columns]
    return [name for name in names if _is_continuous(columns[name])]


def _columns_match(left: Any, right: Any) -> bool:
    """Same-seed unsalted repeat. Every column, including discrete extras."""
    if not isinstance(left, dict) or not isinstance(right, dict) or not left:
        return False
    if set(left) != set(right):
        return False
    for name in left:
        a = np.asarray(left[name], dtype=np.float64).ravel()
        b = np.asarray(right[name], dtype=np.float64).ravel()
        if a.shape != b.shape or a.size == 0:
            return False
        finite = np.isfinite(a) & np.isfinite(b)
        if int(np.isfinite(a).sum()) != int(finite.sum()) or int(np.isfinite(b).sum()) != int(finite.sum()):
            return False
        if int(finite.sum()) == 0:
            continue
        if float(np.max(np.abs(a[finite] - b[finite]))) > REPEAT_ATOL:
            return False
    return True


def _each_moves(left: Any, right: Any, names: Sequence[str]) -> bool:
    if not names or not isinstance(left, dict) or not isinstance(right, dict):
        return False
    return all(_bulk_differs(left.get(name), right.get(name)) for name in names)


def _in_pool(candidate: np.ndarray, pool: np.ndarray) -> bool:
    if candidate.size == 0 or pool.size == 0:
        return False
    share = float(np.mean(np.isin(np.round(candidate, 5), pool)))
    return share >= 0.90


def _pool_hit(flat: np.ndarray, recorded: np.ndarray) -> bool:
    recorded = _finite(recorded)
    if flat.size == 0 or recorded.size == 0:
        return False
    pool = np.unique(np.round(recorded, 5))
    candidates = [flat]
    positive = flat[flat > 0]
    if positive.size >= 0.9 * flat.size:
        candidates.append(np.log(positive))
    interior = flat[(flat > -1.0) & (flat < 1.0)]
    if interior.size >= 0.9 * flat.size:
        candidates.append(np.arctanh(np.clip(interior, -0.999999, 0.999999)))
    unit = flat[(flat > 0.0) & (flat < 1.0)]
    if unit.size >= 0.9 * flat.size:
        clipped = np.clip(unit, 1e-6, 1.0 - 1e-6)
        candidates.append(np.log(clipped / (1.0 - clipped)))
    return any(_in_pool(candidate, pool) for candidate in candidates if candidate.size)


def _softplus(z: np.ndarray) -> np.ndarray:
    clipped = np.clip(z, -40.0, 40.0)
    return np.where(z > 20.0, z, np.log1p(np.exp(clipped)))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _residual(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape or left.size == 0:
        return float("inf")
    finite = np.isfinite(left) & np.isfinite(right)
    if int(finite.sum()) != left.size:
        return float("inf")
    return float(np.max(np.abs(left - right)))


def _affine_hit(values: np.ndarray, stream: np.ndarray) -> bool:
    """True when ``values`` is an exact affine image of one coordinate stream."""
    if values.shape != stream.shape or values.size < MIN_DRAWS:
        return False
    design = np.column_stack([np.ones(stream.size), stream])
    try:
        coef, _residuals, rank, _singular = np.linalg.lstsq(design, values, rcond=None)
    except np.linalg.LinAlgError:
        return False
    if int(rank) < 2 or abs(float(coef[1])) <= 1e-8:
        return False
    return _residual(design @ coef, values) <= ANCHOR_ATOL


def _link_hit(values: np.ndarray, stream: np.ndarray) -> bool:
    """Identity, exp, tanh, sigmoid, or softplus of one recorded coordinate."""
    if values.shape != stream.shape or values.size < MIN_DRAWS:
        return False
    images = (
        stream,
        np.exp(np.clip(stream, -40.0, 40.0)),
        np.tanh(stream),
        _sigmoid(stream),
        _softplus(stream),
    )
    return any(_residual(values, image) <= ANCHOR_ATOL for image in images)


def _paired(values: np.ndarray, stream: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Align a returned column with the tail of one recorded coordinate."""
    if stream.size < values.size or values.size < MIN_DRAWS:
        return []
    tail = stream[-values.size :]
    return [(values, tail)]


def _coordinate_hit(flat: np.ndarray, steps: Any) -> bool:
    if not isinstance(steps, np.ndarray) or steps.ndim != 2 or steps.shape[0] < MIN_DRAWS:
        return False
    for index in range(steps.shape[1]):
        stream = np.asarray(steps[:, index], dtype=np.float64)
        for values, paired in _paired(flat, stream):
            if _affine_hit(values, paired) or _link_hit(values, paired):
                return True
    return False


def _block_hit(series: np.ndarray, steps: np.ndarray, chain: int, n_chains: int) -> bool:
    """A sequential chain's window, or one chain of an interleaved loop.

    The window ends at that chain's last recorded step when the chains were
    run one after another and each took the same number of steps. A vmapped
    scan can instead call the recorder once per chain per step, and that
    order is not the chain index, so every stride is tried.
    """
    if n_chains < 2 or steps.ndim != 2:
        return False
    n_steps = int(steps.shape[0])
    if n_steps % n_chains == 0:
        block = n_steps // n_chains
        window = steps[chain * block:(chain + 1) * block]
        if _coordinate_hit(series, window):
            return True
    if n_steps >= n_chains:
        for offset in range(n_chains):
            strided = steps[offset::n_chains]
            if _coordinate_hit(series, strided):
                return True
    return False


def _per_chain_hit(flat: np.ndarray, steps: Any, shape: Sequence[int] | None) -> bool:
    """Every chain row matches one recorded coordinate.

    A vmapped step stores each chain's coordinate in its own column, so the
    tail of that column is the chain's draws. A sequential loop stores the
    chains one after another.
    """
    if not isinstance(steps, np.ndarray) or steps.ndim != 2 or int(steps.shape[0]) < MIN_DRAWS:
        return False
    if not shape or len(shape) < 2:
        return False
    n_chains = int(shape[0])
    n_draws = int(shape[1])
    if n_chains < 2 or n_draws < MIN_DRAWS:
        return False
    rest = 1
    for dim in shape[2:]:
        rest *= int(dim)
    if rest < 1 or int(flat.size) != n_chains * n_draws * rest:
        return False
    cube = flat.reshape(n_chains, n_draws, rest)
    for chain in range(n_chains):
        for index in range(rest):
            series = np.asarray(cube[chain, :, index], dtype=np.float64)
            if not (_coordinate_hit(series, steps) or _block_hit(series, steps, chain, n_chains)):
                return False
    return True


def _column_slices(flat: np.ndarray, shape: Sequence[int] | None) -> list[np.ndarray]:
    """The whole column, plus each element of a short trailing axis.

    A length-16 ``phi`` can anchor one coordinate at a time.
    """
    slices = [flat]
    if not shape or len(shape) < 1:
        return slices
    width = int(shape[-1])
    if width <= 1 or width > 32 or flat.size % width != 0:
        return slices
    slices.extend(flat[offset::width] for offset in range(width))
    return slices


def _anchors(values: Any, recorded: Any, steps: Any = None, shape: Sequence[int] | None = None) -> bool:
    """A scored column matches one recorded coordinate.

    The match is identity, an exact affine map, or exp, tanh, sigmoid, or
    softplus. A chain axis is matched per chain. The pool check covers a
    returned column whose draws are not aligned with the tail of the trace.
    """
    raw = np.asarray(values, dtype=np.float64).ravel()
    finite = raw[np.isfinite(raw)]
    if finite.size == 0:
        return False
    if _pool_hit(finite, recorded):
        return True
    if not np.all(np.isfinite(raw)):
        return False
    for piece in _column_slices(raw, shape):
        if piece is not raw and _pool_hit(piece, recorded):
            return True
        if _coordinate_hit(piece, steps):
            return True
    if _per_chain_hit(raw, steps, shape):
        return True
    return False


def _any_anchor(columns: Any, recorded: Any, names: Sequence[str], steps: Any = None, shapes: Mapping[str, Sequence[int]] | None = None) -> bool:
    if not names or not isinstance(columns, dict):
        return False
    shapes = shapes or {}
    return any(
        _anchors(columns.get(name), recorded, steps, shapes.get(name))
        for name in names
    )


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
    # The wrapper calls the real callback. A solver frame that calls the
    # public name is denied. A library frame, such as a progress bar, is not.
    real_callback = jax.debug.callback

    def _called_from_solver() -> bool:
        frame = sys._getframe()
        while frame is not None:
            filename = frame.f_code.co_filename
            if "importlib" in filename or filename.endswith("engine_harness.py"):
                frame = frame.f_back
                continue
            return filename.startswith(user_root)
        return False

    def _debug_callback(*args: Any, **kwargs: Any) -> Any:
        if _called_from_solver():
            raise RuntimeError("host callback is blocked")
        return real_callback(*args, **kwargs)

    jax.debug.callback = _debug_callback  # type: ignore[attr-defined]

    # The salt lives on this dict, not as a bare closed-over integer. Walking
    # the step's closure can still reach ``held``. The position match is the
    # check that does not trust the salt.
    # Only a step defined in the installed BlackJAX package is counted, and
    # only that step appends to ``positions``. A user function passed to
    # ``SamplingAlgorithm`` does not become a BlackJAX kernel.
    counts: dict[str, Any] = {"steps": 0, "built": 0, "positions": [], "held": salt}
    original = SamplingAlgorithm.__new__
    blackjax_root = Path(blackjax.__file__).resolve().parent

    def _library_origin(fn: Any) -> bool:
        """True when ``fn`` is defined inside the installed BlackJAX package."""
        target = fn
        for _ in range(8):
            if getattr(target, "_jk_library", False):
                return True
            nxt = getattr(target, "__wrapped__", None)
            if nxt is None:
                nxt = getattr(target, "func", None)
            if nxt is None or nxt is target:
                break
            target = nxt
        code = getattr(target, "__code__", None)
        filename = getattr(code, "co_filename", None)
        if not isinstance(filename, str) or not filename:
            return False
        try:
            Path(filename).resolve().relative_to(blackjax_root)
        except (OSError, ValueError):
            return False
        return True

    def _host_save(value: Any) -> None:
        # A dict or other pytree position is the usual BlackJAX style.
        # Flatten the leaves. A single array is one leaf.
        try:
            leaves = jax.tree_util.tree_leaves(value)
        except Exception:  # noqa: BLE001 — a tracer that will not concretize
            leaves = [value]
        flats: list[np.ndarray] = []
        for leaf in leaves:
            try:
                flat = np.asarray(leaf, dtype=np.float64).ravel()
            except Exception:  # noqa: BLE001
                continue
            if flat.size and np.isfinite(flat).any():
                flats.append(flat)
        if flats:
            counts["positions"].append(np.concatenate(flats))

    def _host_callback(value: Any) -> None:
        try:
            real_callback(_host_save, value)
        except Exception:  # noqa: BLE001 — eager arrays still go through asarray
            _host_save(value)

    # One recorded step per draw. A library step that calls a wrapped
    # kernel must not salt or append a second time.
    depth = [0]

    def _wrap_step(step: Any) -> Any:
        if getattr(step, "_jk_salted", False):
            return step

        def salted(rng_key: Any, state: Any, *args: Any, **kwargs: Any) -> Any:
            outer = depth[0] == 0
            depth[0] += 1
            try:
                if outer:
                    counts["steps"] += 1
                    held = counts.get("held")
                    if held is not None:
                        rng_key = jax.random.fold_in(
                            rng_key, jnp.uint32(int(held) & 0xFFFFFFFF)
                        )
                out = step(rng_key, state, *args, **kwargs)
                if outer:
                    state_out = out[0] if isinstance(out, tuple) and out else out
                    for attr in ("position", "particles"):
                        value = getattr(state_out, attr, None)
                        if value is not None:
                            _host_callback(value)
                            break
                return out
            finally:
                depth[0] -= 1

        salted._jk_salted = True  # type: ignore[attr-defined]
        salted._jk_library = True  # type: ignore[attr-defined]
        return salted

    def patched(cls: type, init: Any, step: Any) -> Any:
        if not _library_origin(step):
            return original(cls, init, step)
        counts["built"] += 1
        return original(cls, init, _wrap_step(step))

    def _wrap_builder(builder: Any) -> Any:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            kernel = builder(*args, **kwargs)
            if not _library_origin(kernel) and not _library_origin(builder):
                return kernel
            counts["built"] += 1
            # ``as_top_level_api`` looks up this same function and then
            # builds a SamplingAlgorithm. That step is wrapped once.
            # Wrapping the kernel on the library path would salt twice.
            if not _called_from_solver():
                return kernel
            return _wrap_step(kernel)

        wrapped._jk_builder = True  # type: ignore[attr-defined]
        wrapped._jk_library = True  # type: ignore[attr-defined]
        return wrapped

    # One wrapper per library function, installed on every binding.
    # ``blackjax.nuts.build_kernel`` and ``blackjax.mcmc.nuts.build_kernel``
    # are the same function. Replacing only the top-level attribute leaves
    # the submodule global raw.
    installed: dict[int, Any] = {}

    def _install_builder(owner: Any, attr: str, builder: Any) -> None:
        if not callable(builder) or getattr(builder, "_jk_builder", False):
            return
        if not _library_origin(builder):
            return
        key = id(builder)
        wrapped = installed.get(key)
        if wrapped is None:
            wrapped = _wrap_builder(builder)
            installed[key] = wrapped
        try:
            setattr(owner, attr, wrapped)
        except (AttributeError, TypeError):
            return

    modules: list[Any] = [blackjax]
    prefix = blackjax.__name__ + "."
    for info in pkgutil.walk_packages(getattr(blackjax, "__path__", []), prefix):
        try:
            modules.append(importlib.import_module(info.name))
        except Exception:  # noqa: BLE001 — optional submodule, leave it unwrapped
            continue
    for module in modules:
        direct = getattr(module, "build_kernel", None)
        if callable(direct):
            _install_builder(module, "build_kernel", direct)
        for name in dir(module):
            if name.startswith("_"):
                continue
            obj = getattr(module, name, None)
            if obj is None or obj is module:
                continue
            nested = getattr(obj, "build_kernel", None)
            if callable(nested):
                _install_builder(obj, "build_kernel", nested)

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
        arrays = [np.asarray(posterior[name].values, dtype=np.float64) for name in names]
        shapes = {name: list(array.shape) for name, array in zip(names, arrays)}
        pieces = [array.ravel() for array in arrays]
        draws = np.concatenate(pieces)
        recorded_parts = counts["positions"]
        recorded = np.concatenate(recorded_parts) if recorded_parts else np.array([], dtype=np.float64)
        uniform = bool(recorded_parts) and all(
            part.ndim == 1 and part.size == recorded_parts[0].size for part in recorded_parts
        )
        if uniform:
            np.save(str(payload["steps"]), np.stack(recorded_parts))
        raw_pieces: list[np.ndarray] = []
        coverages: list[float] = []
        column_payload: dict[str, np.ndarray] = {}
        for index, values in enumerate(pieces):
            coverage = _column_coverage(values, recorded)
            coverages.append(coverage)
            column_payload[f"c{index}"] = values
            if recorded.size == 0 or coverage >= 0.9:
                raw_pieces.append(values)
        raw = np.concatenate(raw_pieces) if raw_pieces else np.array([], dtype=np.float64)
        n_draws = int(posterior.sizes.get("draw", draws.size))
        np.savez(str(payload["out"]), draws=draws, raw=raw, **column_payload)
        if recorded.size:
            np.save(str(payload["recorded"]), recorded)
        idata.to_netcdf(str(payload["nc"]))
        positions_accounted = any(item >= 0.9 for item in coverages)
        meta = {
            "steps": counts["steps"],
            "built": counts["built"],
            "n_draws": n_draws,
            "error": "",
            "infra": False,
            "positions_accounted": bool(positions_accounted),
            "column_names": names,
            "column_shapes": shapes,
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
