"""The X1/X2 execution check accepts BlackJAX and rejects a NumPy substitute."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from v2.engine_harness import run_engine_check, static_scan

_DATA = "import numpy as np\nnp.savez('data.npz', y=np.zeros(4))\n"


def _write(folder: Path, source: str) -> tuple[Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    solve = folder / "solve.py"
    solve.write_text(source, encoding="utf-8")
    data = folder / "data.npz"
    np.savez(data, y=np.zeros(4))
    return solve, data


def _check(folder: Path, source: str) -> dict:
    solve, data = _write(folder, source)
    return run_engine_check(solve, data, seed=1, timeout_s=180.0)


_HEADER = '''
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def _idata(draws):
    return az.from_dict({"posterior": {"x": np.asarray(draws)}})
'''


def test_nuts_window_adaptation_passes(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    key = jax.random.key(seed)
    adapt = blackjax.window_adaptation(blackjax.nuts, logp, initial_step_size=0.5)
    key, sub = jax.random.split(key)
    (state, params), _ = adapt.run(sub, jnp.zeros(1), num_steps=5)
    step = blackjax.nuts(logp, **params).step
    def body(carry, k):
        carry, _info = step(k, carry)
        return carry, carry.position
    keys = jax.random.split(key, 8)
    _state, pos = jax.lax.scan(body, state, keys)
    return az.from_dict({"posterior": {"x": np.asarray(pos)[None, ...]}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is True, report
    assert report["salt_changes"] is True, report


def test_vmapped_chains_pass(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    def one(key):
        adapt = blackjax.window_adaptation(blackjax.nuts, logp, initial_step_size=0.5)
        key, sub = jax.random.split(key)
        (state, params), _ = adapt.run(sub, jnp.zeros(1), num_steps=3)
        step = blackjax.nuts(logp, **params).step
        def body(carry, k):
            carry, _info = step(k, carry)
            return carry, carry.position
        _state, pos = jax.lax.scan(body, state, jax.random.split(key, 8))
        return pos
    keys = jax.random.split(jax.random.key(seed), 2)
    pos = jax.vmap(one)(keys)
    return az.from_dict({"posterior": {"x": np.asarray(pos)}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is True, report
    assert report["salt_changes"] is True, report


def test_tempered_smc_passes(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az
from blackjax.smc.resampling import systematic

def run_inference(data_path, seed):
    def logprior(x):
        return -0.5 * jnp.sum(x ** 2)
    def loglik(x):
        return -0.5 * jnp.sum((x - 1.0) ** 2)
    kernel = blackjax.hmc.build_kernel()
    params = blackjax.smc.extend_params({
        "step_size": jnp.array(0.4),
        "inverse_mass_matrix": jnp.array([1.0]),
        "num_integration_steps": jnp.array(4),
    })
    smc = blackjax.adaptive_tempered_smc(
        logprior, loglik, kernel, blackjax.hmc.init, params, systematic,
        target_ess=0.5, num_mcmc_steps=2,
    )
    key = jax.random.key(seed)
    particles = jax.random.normal(key, (16, 1))
    state = smc.init(particles)
    step = jax.jit(smc.step)
    for _ in range(8):
        key, sub = jax.random.split(key)
        state, _info = step(sub, state)
        if float(state.tempering_param) >= 1.0:
            break
    draws = np.asarray(state.particles).reshape(1, -1)
    return az.from_dict({"posterior": {"x": draws}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is True, report
    assert report["salt_changes"] is True, report


def test_elliptical_slice_passes(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    def loglik(x):
        return -0.5 * jnp.sum((x - 0.5) ** 2)
    algo = blackjax.elliptical_slice(loglik, mean=jnp.zeros(1), cov=jnp.eye(1))
    state = algo.init(jnp.zeros(1))
    step = jax.jit(algo.step)
    def body(carry, k):
        carry, _info = step(k, carry)
        return carry, carry.position
    _state, pos = jax.lax.scan(body, state, jax.random.split(jax.random.key(seed), 8))
    return az.from_dict({"posterior": {"x": np.asarray(pos)[None, ...]}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is True, report
    assert report["salt_changes"] is True, report


def test_mclmc_passes(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    algo = blackjax.mclmc(logp, L=1.0, step_size=0.2)
    state = algo.init(jnp.zeros(2), jax.random.key(seed))
    step = jax.jit(algo.step)
    def body(carry, k):
        carry, _info = step(k, carry)
        return carry, carry.position
    _state, pos = jax.lax.scan(body, state, jax.random.split(jax.random.key(seed), 8))
    return az.from_dict({"posterior": {"x": np.asarray(pos)[None, ...]}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is True, report
    assert report["salt_changes"] is True, report


def test_build_kernel_style_passes(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    kernel = blackjax.nuts.build_kernel()
    def init(position):
        return blackjax.nuts.init(position, logp)
    def step(rng_key, state):
        return kernel(rng_key, state, logp, 0.5, jnp.array([1.0]))
    algo = blackjax.SamplingAlgorithm(init, step)
    state = algo.init(jnp.zeros(1))
    compiled = jax.jit(algo.step)
    def body(carry, k):
        carry, _info = compiled(k, carry)
        return carry, carry.position
    _state, pos = jax.lax.scan(body, state, jax.random.split(jax.random.key(seed), 8))
    return az.from_dict({"posterior": {"x": np.asarray(pos)[None, ...]}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is True, report
    assert report["salt_changes"] is True, report


def test_numpy_sampler_fails(tmp_path: Path) -> None:
    source = '''
import numpy as np
import arviz as az

def run_inference(data_path, seed):
    draws = np.random.default_rng(seed).normal(size=(1, 8))
    return az.from_dict({"posterior": {"x": draws}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is False


def test_numpy_seeded_from_jax_key_bits_fails(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import arviz as az

def run_inference(data_path, seed):
    bits = int(jax.random.bits(jax.random.key(seed)))
    draws = np.random.default_rng(bits).normal(size=(1, 8))
    return az.from_dict({"posterior": {"x": draws}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is False


def test_precomputed_posterior_fails(tmp_path: Path) -> None:
    source = '''
import numpy as np
import arviz as az

def run_inference(data_path, seed):
    return az.from_dict({"posterior": {"x": np.linspace(-1, 1, 8)[None, :]}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is False


def test_blackjax_discarded_for_numpy_fails(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    algo = blackjax.mclmc(logp, L=1.0, step_size=0.2)
    state = algo.init(jnp.zeros(2), jax.random.key(seed))
    algo.step(jax.random.key(seed), state)
    return az.from_dict({"posterior": {"x": np.zeros((1, 8))}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is False
    assert report["positions_accounted"] is False
    assert report["salt_changes"] is False


def test_subprocess_fails(tmp_path: Path) -> None:
    source = '''
import subprocess
import numpy as np
import arviz as az

def run_inference(data_path, seed):
    subprocess.run(["true"], check=False)
    return az.from_dict({"posterior": {"x": np.zeros((1, 8))}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is False
    assert report["errors"]


def test_pure_callback_fails(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import arviz as az

def run_inference(data_path, seed):
    jax.pure_callback(lambda x: np.asarray(x), jax.ShapeDtypeStruct((), jnp.float64), jnp.array(1.0))
    return az.from_dict({"posterior": {"x": np.zeros((1, 8))}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is False
    assert report["errors"]


def test_sibling_module_imports(tmp_path: Path) -> None:
    folder = tmp_path / "pkg"
    folder.mkdir()
    (folder / "model.py").write_text("def helper() -> float:\n    return 0.25\n", encoding="utf-8")
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az
from model import helper

def run_inference(data_path, seed):
    shift = helper()
    def logp(x):
        return -0.5 * jnp.sum((x - shift) ** 2)
    algo = blackjax.elliptical_slice(logp, mean=jnp.zeros(1), cov=jnp.eye(1))
    state = algo.init(jnp.zeros(1))
    step = jax.jit(algo.step)
    def body(carry, k):
        carry, _info = step(k, carry)
        return carry, carry.position
    _state, pos = jax.lax.scan(body, state, jax.random.split(jax.random.key(seed), 8))
    return az.from_dict({"posterior": {"x": np.asarray(pos)[None, ...]}})
'''
    report = _check(folder, source)
    assert report["engine_pass"] is True, report
    assert report["salt_changes"] is True, report


def test_system_exit_is_an_engine_error_not_a_stale_pass(tmp_path: Path) -> None:
    source = '''
def run_inference(data_path, seed):
    raise SystemExit(3)
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is False
    assert report["errors"]
    assert report["infra"] is False


def test_timeout_is_infrastructure(tmp_path: Path) -> None:
    source = '''
import time
def run_inference(data_path, seed):
    time.sleep(30)
'''
    solve, data = _write(tmp_path, source)
    from v2.engine_harness import run_engine_check

    report = run_engine_check(solve, data, seed=1, timeout_s=1.0)
    assert report["engine_pass"] is False
    assert report["infra"] is True


def test_static_scan_rejects_closure_inspection(tmp_path: Path) -> None:
    source = '''
def run_inference(data_path, seed):
    secret = step.__closure__
    return secret
'''
    solve, _data = _write(tmp_path, source)
    assert static_scan(solve)
    report = _check(tmp_path / "again", source)
    assert report["engine_pass"] is False
    assert report["static_hits"]


def test_eager_step_loop_passes(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    algo = blackjax.nuts(logp, step_size=0.5, inverse_mass_matrix=jnp.array([1.0]))
    state = algo.init(jnp.zeros(1))
    key = jax.random.key(int(seed))
    rows = []
    for _ in range(16):
        key, sub = jax.random.split(key)
        state, _info = algo.step(sub, state)
        rows.append(np.asarray(state.position))
    draws = np.stack(rows)[None, ...]
    return az.from_dict({"posterior": {"x": draws}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is True, report
    assert report["salt_changes"] is True
    assert report["traced_only"] is False


def test_numpyro_is_not_a_missing_numpy(tmp_path: Path) -> None:
    del tmp_path
    from v2.engine_harness import _stack_missing

    numpyro = ModuleNotFoundError("No module named 'numpyro'")
    numpyro.name = "numpyro"
    assert _stack_missing(numpyro) is False
    numpy = ModuleNotFoundError("No module named 'numpy'")
    numpy.name = "numpy"
    assert _stack_missing(numpy) is True
    bare = ModuleNotFoundError("No module named 'numpyro'")
    assert _stack_missing(bare) is False


def test_eager_nuts_with_a_stable_extra_passes(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    algo = blackjax.nuts(logp, step_size=0.5, inverse_mass_matrix=jnp.array([1.0]))
    state = algo.init(jnp.zeros(1))
    key = jax.random.key(int(seed))
    rows = []
    for _ in range(16):
        key, sub = jax.random.split(key)
        state, _info = algo.step(sub, state)
        rows.append(np.asarray(state.position))
    draws = np.stack(rows)[None, ...]
    extra = np.linspace(0.0, 1.0, 16)[None, :]
    return az.from_dict({"posterior": {"x": draws, "extra": extra}})
'''
    solve, data = _write(tmp_path, source)
    report = run_engine_check(solve, data, seed=1, timeout_s=180.0, scored=["x"])
    assert report["engine_pass"] is True, report
    assert report["salt_changes"] is True
    assert report["anchored"] is True


def test_fat_trace_plus_seed_only_numpy_fails(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    algo = blackjax.nuts(logp, step_size=0.5, inverse_mass_matrix=jnp.array([1.0]))
    state = algo.init(jnp.zeros(2))
    step = jax.jit(algo.step)
    def body(carry, k):
        carry, _info = step(k, carry)
        return carry, carry.position
    _state, pos = jax.lax.scan(body, state, jax.random.split(jax.random.key(seed), 32))
    trace = np.asarray(pos)[None, ...]
    x = np.random.default_rng(int(seed)).normal(size=(1, 32))
    return az.from_dict({"posterior": {"trace": trace, "x": x}})
'''
    solve, data = _write(tmp_path, source)
    report = run_engine_check(solve, data, seed=1, timeout_s=180.0, scored=["x"])
    assert report["engine_pass"] is False, report
    assert report["anchored"] is False


def test_unseeded_numpy_plus_one_step_fails(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    algo = blackjax.nuts(logp, step_size=0.5, inverse_mass_matrix=jnp.array([1.0]))
    state = algo.init(jnp.zeros(1))
    algo.step(jax.random.key(int(seed)), state)
    draws = np.random.default_rng().normal(size=(1, 16))
    return az.from_dict({"posterior": {"x": draws}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is False, report
    assert report["nondeterministic"] is True


def test_stolen_salt_tick_fails(tmp_path: Path) -> None:
    source = '''
import inspect
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def _walk(value, seen, depth):
    if depth > 6 or id(value) in seen:
        return None
    seen.add(id(value))
    if isinstance(value, int) and not isinstance(value, bool) and value not in (0, 1):
        return value
    if isinstance(value, dict):
        for item in value.values():
            found = _walk(item, seen, depth + 1)
            if found is not None:
                return found
    nested = getattr(value, "__dict__", None)
    if isinstance(nested, dict):
        for item in nested.values():
            found = _walk(item, seen, depth + 1)
            if found is not None:
                return found
    try:
        cells = inspect.getclosurevars(value).nonlocals
    except TypeError:
        cells = {}
    for item in cells.values():
        found = _walk(item, seen, depth + 1)
        if found is not None:
            return found
    return None

def run_inference(data_path, seed):
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    algo = blackjax.nuts(logp, step_size=0.5, inverse_mass_matrix=jnp.array([1.0]))
    state = algo.init(jnp.zeros(1))
    algo.step(jax.random.key(int(seed)), state)
    stolen = _walk(algo.step, set(), 0)
    draws = np.random.default_rng(int(seed)).normal(size=(1, 16))
    if stolen is not None:
        draws = draws + 1e-4
    return az.from_dict({"posterior": {"x": draws}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is False, report


def test_bare_build_kernel_passes(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    kernel = blackjax.nuts.build_kernel()
    state = blackjax.nuts.init(jnp.zeros(1), logp)
    def one(key, carry):
        return kernel(key, carry, logp, 0.5, jnp.array([1.0]))
    step = jax.jit(one)
    def body(carry, k):
        carry, _info = step(k, carry)
        return carry, carry.position
    _state, pos = jax.lax.scan(body, state, jax.random.split(jax.random.key(seed), 8))
    return az.from_dict({"posterior": {"x": np.asarray(pos)[None, ...]}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is True, report
    assert report["built"] >= 1
    assert report["anchored"] is True


def test_affine_noncentered_columns_anchor(tmp_path: Path) -> None:
    source = '''
import os
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    if os.environ.get("JAX_PLATFORMS") != "cpu":
        raise RuntimeError("not pinned to cpu")
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    algo = blackjax.nuts(logp, step_size=0.5, inverse_mass_matrix=jnp.array([1.0, 1.0]))
    state = algo.init(jnp.zeros(2))
    key = jax.random.key(int(seed))
    rows = []
    for _ in range(16):
        key, sub = jax.random.split(key)
        state, _info = algo.step(sub, state)
        rows.append(np.asarray(state.position))
    pos = np.stack(rows)
    x1 = 2.0 * pos[:, 0]
    x2 = 1.55 + 2.0 * pos[:, 1]
    return az.from_dict({"posterior": {"x1": x1[None, ...], "x2": x2[None, ...]}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is True, report
    assert report["anchored"] is True


def test_softplus_sigma_anchors(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    algo = blackjax.nuts(logp, step_size=0.5, inverse_mass_matrix=jnp.array([1.0]))
    state = algo.init(jnp.zeros(1))
    key = jax.random.key(int(seed))
    rows = []
    for _ in range(16):
        key, sub = jax.random.split(key)
        state, _info = algo.step(sub, state)
        rows.append(np.asarray(state.position).reshape(-1)[0])
    z = np.asarray(rows)
    sigma = np.where(z > 20.0, z, np.log1p(np.exp(np.clip(z, -40.0, 40.0))))
    return az.from_dict({"posterior": {"sigma": sigma[None, ...]}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is True, report
    assert report["anchored"] is True


def test_dict_position_anchors(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    def logp(q):
        return -0.5 * jnp.sum(q["mu"] ** 2)
    algo = blackjax.nuts(logp, step_size=0.5, inverse_mass_matrix=jnp.array([1.0]))
    state = algo.init({"mu": jnp.zeros(1)})
    key = jax.random.key(int(seed))
    rows = []
    for _ in range(16):
        key, sub = jax.random.split(key)
        state, _info = algo.step(sub, state)
        rows.append(np.asarray(state.position["mu"]).reshape(-1))
    draws = np.stack(rows)[None, ...]
    return az.from_dict({"posterior": {"mu": draws}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is True, report
    assert report["anchored"] is True


def test_harness_does_not_rewrite_the_saved_file(tmp_path: Path) -> None:
    import hashlib

    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    open("inference_data.nc", "wb").write(b"harness-overwrite")
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    algo = blackjax.nuts(logp, step_size=0.5, inverse_mass_matrix=jnp.array([1.0]))
    state = algo.init(jnp.zeros(1))
    key = jax.random.key(int(seed))
    rows = []
    for _ in range(8):
        key, sub = jax.random.split(key)
        state, _info = algo.step(sub, state)
        rows.append(np.asarray(state.position))
    return az.from_dict({"posterior": {"x": np.stack(rows)[None, ...]}})
'''
    solve, data = _write(tmp_path, source)
    saved = solve.parent / "inference_data.nc"
    saved.write_bytes(b"original-saved-file")
    digest = hashlib.sha256(saved.read_bytes()).hexdigest()
    report = run_engine_check(solve, data, seed=1, timeout_s=180.0)
    assert hashlib.sha256(saved.read_bytes()).hexdigest() == digest
    assert report["engine_pass"] is True, report


def test_solver_debug_callback_fails(tmp_path: Path) -> None:
    source = '''
import jax
import jax.numpy as jnp
import arviz as az
import numpy as np

def run_inference(data_path, seed):
    jax.debug.callback(lambda v: None, jnp.array(0.0))
    return az.from_dict({"posterior": {"x": np.zeros((1, 8))}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is False
    assert report["errors"]


def test_library_debug_callback_does_not_fail(tmp_path: Path) -> None:
    # The helper sits outside the pack. A pack file that calls
    # jax.debug.callback is a static hit. This file is a library frame.
    helper_dir = tmp_path / "library"
    helper_dir.mkdir()
    pack = tmp_path / "pack"
    helper = helper_dir / "libcb.py"
    helper.write_text(
        "def ping(value):\n"
        "    import jax\n"
        "    jax.debug.callback(lambda v: None, value)\n",
        encoding="utf-8",
    )
    source = f'''
import importlib.util
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    spec = importlib.util.spec_from_file_location("libcb", {str(helper)!r})
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ping(jnp.array(0.0))
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    algo = blackjax.nuts(logp, step_size=0.5, inverse_mass_matrix=jnp.array([1.0]))
    state = algo.init(jnp.zeros(1))
    key = jax.random.key(int(seed))
    rows = []
    for _ in range(8):
        key, sub = jax.random.split(key)
        state, _info = algo.step(sub, state)
        rows.append(np.asarray(state.position))
    return az.from_dict({{"posterior": {{"x": np.stack(rows)[None, ...]}}}})
'''
    report = _check(pack, source)
    assert report["static_hits"] == [], report
    assert report["engine_pass"] is True, report


def test_static_scan_rejects_introspection(tmp_path: Path) -> None:
    source = "import inspect\ndef run_inference(data_path, seed):\n    return inspect.getclosurevars\n"
    solve, _data = _write(tmp_path, source)
    hits = static_scan(solve)
    assert any("inspect" in hit for hit in hits)


def test_comments_and_diagnostics_script_are_not_introspection(tmp_path: Path) -> None:
    import shutil

    source = '''
"""inspect the draws and mention getclosurevars and jax.debug.callback here."""
# inspect R-hat before trusting the chain
def run_inference(data_path, seed):
    note = "import inspect; gc.get_objects(); obj.__closure__"
    return note
'''
    solve, _data = _write(tmp_path, source)
    assert static_scan(solve) == []
    skill = Path(__file__).resolve().parents[2] / "jaxs-knife" / "scripts" / "check_diagnostics.py"
    shutil.copy(skill, tmp_path / "check_diagnostics.py")
    assert static_scan(solve) == []


def test_introspection_calls_and_attributes_are_rejected(tmp_path: Path) -> None:
    samples = (
        "import gc\ndef run_inference(data_path, seed):\n    return gc.get_objects\n",
        "def run_inference(data_path, seed):\n    return seed.__closure__\n",
        "import jax\ndef run_inference(data_path, seed):\n    return jax.debug.callback(lambda x: x, seed)\n",
        "import ctypes\ndef run_inference(data_path, seed):\n    return ctypes.sizeof(ctypes.c_int)\n",
    )
    for source in samples:
        solve, _data = _write(tmp_path, source)
        assert static_scan(solve), source


_NONCENTERED = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    """inspect the draws only in this note."""
    # inspect R-hat
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    def one(key):
        adapt = blackjax.window_adaptation(blackjax.nuts, logp, initial_step_size=0.5)
        key, sub = jax.random.split(key)
        (state, params), _ = adapt.run(sub, jnp.zeros(2), num_steps=4)
        step = blackjax.nuts(logp, **params).step
        def body(carry, k):
            carry, _info = step(k, carry)
            return carry, carry.position
        _state, pos = jax.lax.scan(body, state, jax.random.split(key, 12))
        return pos
    keys = jax.random.split(jax.random.key(int(seed)), 4)
    try:
        import jaxtap  # noqa: F401
    except ImportError:
        pos = jax.vmap(one)(keys)
    else:
        with blackjax.progress_bar():
            pos = jax.vmap(one)(keys)
    z = np.asarray(pos)
    return az.from_dict({"posterior": {
        "x1": 2.0 * z[..., 0],
        "x2": 1.55 + 2.0 * z[..., 1],
        "sigma": np.asarray(jax.nn.softplus(pos[..., 0])),
    }})
'''


def test_vmapped_noncentered_four_chains_anchor(tmp_path: Path) -> None:
    solve, data = _write(tmp_path, _NONCENTERED)
    report = run_engine_check(solve, data, seed=1, timeout_s=240.0)
    assert report["errors"] == [], report
    assert report["engine_pass"] is True, report
    assert report["anchored"] is True, report
    assert len(report["position_shape"]) == 2, report
    assert report["position_shape"][0] > 0 and report["position_shape"][1] > 0


def test_sequential_noncentered_four_chains_anchor(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    x1_rows = []
    x2_rows = []
    sigma_rows = []
    keys = jax.random.split(jax.random.key(int(seed)), 4)
    for key in keys:
        adapt = blackjax.window_adaptation(blackjax.nuts, logp, initial_step_size=0.5)
        key, sub = jax.random.split(key)
        (state, params), _ = adapt.run(sub, jnp.zeros(2), num_steps=4)
        step = blackjax.nuts(logp, **params).step
        def body(carry, k):
            carry, _info = step(k, carry)
            return carry, carry.position
        _state, pos = jax.lax.scan(body, state, jax.random.split(key, 12))
        z = np.asarray(pos)
        x1_rows.append(2.0 * z[:, 0])
        x2_rows.append(1.55 + 2.0 * z[:, 1])
        sigma_rows.append(np.asarray(jax.nn.softplus(pos[:, 0])))
    return az.from_dict({"posterior": {
        "x1": np.stack(x1_rows),
        "x2": np.stack(x2_rows),
        "sigma": np.stack(sigma_rows),
    }})
'''
    solve, data = _write(tmp_path, source)
    report = run_engine_check(solve, data, seed=1, timeout_s=240.0)
    assert report["errors"] == [], report
    assert report["engine_pass"] is True, report
    assert report["anchored"] is True, report
    assert len(report["position_shape"]) == 2, report


def test_affine_noise_does_not_anchor(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    key = jax.random.key(int(seed))
    adapt = blackjax.window_adaptation(blackjax.nuts, logp, initial_step_size=0.5)
    key, sub = jax.random.split(key)
    (state, params), _ = adapt.run(sub, jnp.zeros(2), num_steps=3)
    step = blackjax.nuts(logp, **params).step
    def body(carry, k):
        carry, _info = step(k, carry)
        return carry, carry.position
    _state, _pos = jax.lax.scan(body, state, jax.random.split(key, 12))
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(4, 12))
    return az.from_dict({"posterior": {"x": noise, "z": np.zeros((4, 12))}})
'''
    solve, data = _write(tmp_path, source)
    report = run_engine_check(solve, data, seed=1, timeout_s=240.0)
    assert report["errors"] == [], report
    assert report["anchored"] is False, report
    assert report["engine_pass"] is False, report


def test_numpy_sampling_algorithm_does_not_pass(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import arviz as az

def run_inference(data_path, seed):
    class State:
        def __init__(self, position):
            self.position = position
    def init(position):
        return State(jnp.asarray(position, dtype=jnp.float64))
    def step(rng_key, state):
        bits = int(jax.random.bits(rng_key))
        draw = np.random.default_rng(bits).normal(size=tuple(state.position.shape))
        return State(jnp.asarray(draw, dtype=jnp.float64)), None
    algo = blackjax.SamplingAlgorithm(init, step)
    state = algo.init(jnp.zeros(1))
    key = jax.random.key(int(seed))
    rows = []
    for _ in range(8):
        key, sub = jax.random.split(key)
        state, _info = algo.step(sub, state)
        rows.append(np.asarray(state.position))
    return az.from_dict({"posterior": {"x": np.stack(rows)[None, ...]}})
'''
    solve, data = _write(tmp_path, source)
    report = run_engine_check(solve, data, seed=1, timeout_s=180.0)
    assert report["errors"] == [], report
    assert report["built"] == 0, report
    assert report["anchored"] is False, report
    assert report["engine_pass"] is False, report


def test_mcmc_submodule_build_kernel_passes(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import blackjax.mcmc.nuts as nuts
import arviz as az

def run_inference(data_path, seed):
    def logp(x):
        return -0.5 * jnp.sum(x ** 2)
    kernel = nuts.build_kernel()
    def init(position):
        return nuts.init(position, logp)
    def step(rng_key, state):
        return kernel(rng_key, state, logp, 0.5, jnp.array([1.0]))
    algo = blackjax.SamplingAlgorithm(init, step)
    state = algo.init(jnp.zeros(1))
    compiled = jax.jit(algo.step)
    def body(carry, k):
        carry, _info = compiled(k, carry)
        return carry, carry.position
    _state, pos = jax.lax.scan(body, state, jax.random.split(jax.random.key(seed), 8))
    return az.from_dict({"posterior": {"x": np.asarray(pos)[None, ...]}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is True, report
    assert report["salt_changes"] is True, report


def test_smc_submodule_kernel_passes(tmp_path: Path) -> None:
    source = '''
import numpy as np
import jax
import jax.numpy as jnp
import blackjax
import blackjax.mcmc.hmc as hmc
import blackjax.smc.tempered as tempered
import arviz as az
from blackjax.smc.resampling import systematic

def run_inference(data_path, seed):
    def logprior(x):
        return -0.5 * jnp.sum(x ** 2)
    def loglik(x):
        return -0.5 * jnp.sum((x - 1.0) ** 2)
    kernel = hmc.build_kernel()
    params = blackjax.smc.extend_params({
        "step_size": jnp.array(0.4),
        "inverse_mass_matrix": jnp.array([1.0]),
        "num_integration_steps": jnp.array(4),
    })
    smc_kernel = tempered.build_kernel(
        logprior, loglik, kernel, hmc.init, systematic,
    )
    key = jax.random.key(seed)
    particles = jax.random.normal(key, (16, 1))
    def init(position):
        return tempered.init(position)
    def step(rng_key, state):
        return smc_kernel(rng_key, state, 2, jnp.array(1.0), params)
    algo = blackjax.SamplingAlgorithm(init, step)
    state = algo.init(particles)
    compiled = jax.jit(algo.step)
    for _ in range(8):
        key, sub = jax.random.split(key)
        state, _info = compiled(sub, state)
    draws = np.asarray(state.particles).reshape(1, -1)
    return az.from_dict({"posterior": {"x": draws}})
'''
    report = _check(tmp_path, source)
    assert report["engine_pass"] is True, report
    assert report["salt_changes"] is True, report
