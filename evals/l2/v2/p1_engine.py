"""Non-scored eight-schools engine checks for the P1 approximation gate.

The Gibbs sweep is a geometry check. Its tau conditional is the graded
joint ``log_target_eight_schools``. Approximation evidence is separate:
draws come from the marginal Laplace approximation of ``(mu, log tau)``
with ``theta`` from the exact conditional, and those files are graded
against the sealed reference. The Gibbs sample is not that posterior.
Nothing here writes ``reference_draws.npy``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

from .science import log_target_eight_schools

_LOGGER = logging.getLogger(__name__)


def school_rows(path: Path | None = None) -> dict[str, NDArray[np.floating[Any]]]:
    """Read the P1 school observations. The CSV is not modified."""
    data = path or Path(__file__).resolve().parents[1] / "packs" / "P1" / "data.csv"
    rows = [line.split(",") for line in data.read_text(encoding="utf-8").strip().splitlines()[1:]]
    return {
        "y": np.array([float(row[1]) for row in rows]),
        "s": np.array([float(row[2]) for row in rows]),
    }


def sample_tau_conditional(
    rng: np.random.Generator,
    mu: float,
    theta: NDArray[np.floating[Any]],
    y: NDArray[np.floating[Any]],
    s: NDArray[np.floating[Any]],
    tau_now: float,
    *,
    step: float = 0.6,
    n_steps: int = 8,
) -> tuple[float, float]:
    """Metropolis-Hastings on log tau, targeting the graded joint.

    The acceptance ratio is the joint log target plus the log-tau Jacobian.
    With mu and theta held fixed, that is the full conditional. There is no
    tau grid and no truncated tail. Returns the draw and the acceptance rate
    of this sweep.
    """
    theta_row = np.asarray(theta, dtype=float).reshape(1, -1)

    def log_density(log_tau: float) -> float:
        tau = float(np.exp(log_tau))
        log_p = log_target_eight_schools(np.array([mu]), np.array([tau]), theta_row, y, s)
        value = float(log_p[0]) + log_tau
        if not np.isfinite(value):
            return float("-inf")
        return value

    current = float(np.log(tau_now))
    current_lp = log_density(current)
    accepted = 0
    for _ in range(n_steps):
        proposal = current + float(rng.normal(0.0, step))
        proposal_lp = log_density(proposal)
        if np.log(float(rng.random())) < proposal_lp - current_lp:
            current = proposal
            current_lp = proposal_lp
            accepted += 1
    return float(np.exp(current)), accepted / n_steps


def gibbs_eight_schools(
    y: NDArray[np.floating[Any]],
    s: NDArray[np.floating[Any]],
    *,
    n_chains: int = 4,
    n_draws: int = 800,
    warmup: int = 200,
    seed: int = 0,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Exact Gaussian conditionals for mu and theta, and Metropolis for tau.

    Parameters
    ----------
    y, s :
        School observations and known standard errors.
    n_chains, n_draws, warmup, seed :
        Monte Carlo settings. Warmup is discarded.
    logger :
        Optional sink. The sampler does not print.
    """
    del logger
    observations = np.asarray(y, dtype=float).ravel()
    scales = np.asarray(s, dtype=float).ravel()
    schools = int(observations.size)
    rng = np.random.default_rng(seed)
    mu = np.empty((n_chains, n_draws))
    tau = np.empty((n_chains, n_draws))
    theta = np.empty((n_chains, n_draws, schools))
    accept = []
    for chain in range(n_chains):
        mu_now = 0.0
        tau_now = 5.0
        theta_now = np.zeros(schools)
        for step in range(-warmup, n_draws):
            precision = 1.0 / scales**2 + 1.0 / tau_now**2
            center = (observations / scales**2 + mu_now / tau_now**2) / precision
            theta_now = rng.normal(center, 1.0 / np.sqrt(precision))
            precision_mu = 1.0 / 25.0 + schools / tau_now**2
            center_mu = float(theta_now.sum() / tau_now**2 / precision_mu)
            mu_now = float(rng.normal(center_mu, 1.0 / np.sqrt(precision_mu)))
            tau_now, rate = sample_tau_conditional(rng, mu_now, theta_now, observations, scales, tau_now)
            if step >= 0:
                mu[chain, step] = mu_now
                tau[chain, step] = tau_now
                theta[chain, step] = theta_now
                accept.append(rate)
    return {
        "mu": mu,
        "tau": tau,
        "theta": theta,
        "tau_accept_rate": float(np.mean(accept) if accept else 0.0),
    }


def stack_draws(sample: dict[str, Any]) -> NDArray[np.floating[Any]]:
    """Columns ``(mu, tau, theta_1..theta_8)``, one row per draw."""
    mu = np.asarray(sample["mu"], dtype=float).reshape(-1)
    tau = np.asarray(sample["tau"], dtype=float).reshape(-1)
    theta = np.asarray(sample["theta"], dtype=float).reshape(-1, np.asarray(sample["theta"]).shape[-1])
    n = min(mu.size, tau.size, theta.shape[0])
    return np.column_stack([mu[:n], tau[:n], theta[:n]])


def unconstrained_neg_log(
    x: NDArray[np.floating[Any]],
    y: NDArray[np.floating[Any]],
    s: NDArray[np.floating[Any]],
) -> float:
    """Negative log density of ``(mu, log tau, theta)``, including the tau Jacobian."""
    mu = float(x[0])
    log_tau = float(x[1])
    tau = float(np.exp(log_tau))
    theta = np.asarray(x[2:], dtype=float)
    log_p = float(log_target_eight_schools(np.array([mu]), np.array([tau]), theta.reshape(1, -1), y, s)[0])
    return float(-(log_p + log_tau))


def numerical_hessian(fn: Any, x: NDArray[np.floating[Any]], step: float = 1e-4) -> NDArray[np.floating[Any]]:
    """Symmetric finite-difference Hessian."""
    point = np.asarray(x, dtype=float)
    size = int(point.size)

    def grad(at: NDArray[np.floating[Any]]) -> NDArray[np.floating[Any]]:
        slope = np.empty(size)
        for index in range(size):
            step_vec = np.zeros(size)
            step_vec[index] = step
            slope[index] = (fn(at + step_vec) - fn(at - step_vec)) / (2.0 * step)
        return slope

    hess = np.empty((size, size))
    for index in range(size):
        step_vec = np.zeros(size)
        step_vec[index] = step
        hess[:, index] = (grad(point + step_vec) - grad(point - step_vec)) / (2.0 * step)
    return 0.5 * (hess + hess.T)


def laplace_mode(
    y: NDArray[np.floating[Any]],
    s: NDArray[np.floating[Any]],
    *,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Mode and Hessian of the unconstrained eight-schools target."""
    del logger
    from scipy.optimize import minimize

    start = np.concatenate([np.array([0.0, np.log(5.0)]), np.asarray(y, dtype=float)])

    def objective(point: NDArray[np.floating[Any]]) -> float:
        return unconstrained_neg_log(np.asarray(point, dtype=float), y, s)

    fit = minimize(objective, start, method="BFGS")
    mode = np.asarray(fit.x, dtype=float)
    hessian = numerical_hessian(objective, mode)
    eigenvalues = np.linalg.eigvalsh(0.5 * (hessian + hessian.T))
    return {
        "success": bool(fit.success),
        "mode_mu": float(mode[0]),
        "mode_log_tau": float(mode[1]),
        "mode_tau": float(np.exp(mode[1])),
        "eigenvalue_min": float(np.min(eigenvalues)),
        "eigenvalue_max": float(np.max(eigenvalues)),
        "positive_definite": bool(np.isfinite(eigenvalues).all() and np.min(eigenvalues) > 0.0),
        "n_eval": int(fit.nfev),
        "hessian": hessian.tolist(),
        "note": "joint density is unbounded as tau -> 0 along theta = mu; a joint mode at that boundary is not a usable Laplace",
    }


def marginal_laplace(
    y: NDArray[np.floating[Any]],
    s: NDArray[np.floating[Any]],
    *,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Laplace expansion of (mu, log tau) after integrating theta exactly.

    Each school contributes ``y_j ~ normal(mu, sqrt(s_j^2 + tau^2))``. The
    half-normal prior on tau and the unit Jacobian of log tau are included.
    """
    del logger
    from scipy.optimize import minimize

    observations = np.asarray(y, dtype=float).ravel()
    scales = np.asarray(s, dtype=float).ravel()

    def objective(point: NDArray[np.floating[Any]]) -> float:
        mu = float(point[0])
        log_tau = float(point[1])
        tau = float(np.exp(log_tau))
        variance = scales**2 + tau**2
        log_lik = -0.5 * np.sum((observations - mu) ** 2 / variance + np.log(2.0 * np.pi * variance))
        log_mu = -0.5 * (mu / 5.0) ** 2 - 0.5 * np.log(2.0 * np.pi * 25.0)
        log_tau_prior = 0.5 * np.log(2.0 / np.pi) - np.log(5.0) - 0.5 * (tau / 5.0) ** 2
        return float(-(log_lik + log_mu + log_tau_prior + log_tau))

    fit = minimize(objective, np.array([0.0, np.log(5.0)]), method="BFGS")
    mode = np.asarray(fit.x, dtype=float)
    hessian = numerical_hessian(objective, mode)
    eigenvalues = np.linalg.eigvalsh(0.5 * (hessian + hessian.T))
    return {
        "success": bool(fit.success),
        "mode_mu": float(mode[0]),
        "mode_log_tau": float(mode[1]),
        "mode_tau": float(np.exp(mode[1])),
        "eigenvalue_min": float(np.min(eigenvalues)),
        "positive_definite": bool(np.isfinite(eigenvalues).all() and np.min(eigenvalues) > 0.0),
        "hessian": hessian.tolist(),
    }


def marginal_log_density(
    mu: NDArray[np.floating[Any]],
    log_tau: NDArray[np.floating[Any]],
    y: NDArray[np.floating[Any]],
    s: NDArray[np.floating[Any]],
) -> NDArray[np.floating[Any]]:
    """Log density of ``(mu, log tau)`` after ``theta`` is integrated.

    This is the density ``marginal_laplace`` minimizes, including the
    half-normal prior and the log-tau Jacobian. It is not a new prior.
    """
    mu_a = np.asarray(mu, dtype=float).ravel()
    log_tau_a = np.asarray(log_tau, dtype=float).ravel()
    tau = np.exp(log_tau_a)
    observations = np.asarray(y, dtype=float).ravel()
    scales = np.asarray(s, dtype=float).ravel()
    variance = scales**2 + tau[:, None] ** 2
    resid = (observations - mu_a[:, None]) ** 2 / variance
    log_lik = -0.5 * np.sum(resid + np.log(2.0 * np.pi * variance), axis=1)
    log_mu = -0.5 * (mu_a / 5.0) ** 2 - 0.5 * np.log(2.0 * np.pi * 25.0)
    log_tau_prior = 0.5 * np.log(2.0 / np.pi) - np.log(5.0) - 0.5 * (tau / 5.0) ** 2
    return log_lik + log_mu + log_tau_prior + log_tau_a


def sample_marginal_laplace(
    y: NDArray[np.floating[Any]],
    s: NDArray[np.floating[Any]],
    marginal: Mapping[str, Any],
    *,
    n_draws: int = 8000,
    seed: int = 21,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Draw ``(mu, tau, theta)`` from the marginal Laplace approximation.

    ``(mu, log tau)`` is normal at the mode with covariance equal to the
    inverse Hessian of the negative log marginal density. ``theta`` is
    then drawn from the exact normal full conditional of the graded
    model. No row is copied from a Gibbs run or from the sealed
    reference. A Hessian that is not positive definite yields no draws.
    """
    del logger
    observations = np.asarray(y, dtype=float).ravel()
    scales = np.asarray(s, dtype=float).ravel()
    hessian = np.asarray(marginal.get("hessian"), dtype=float)
    symmetric = 0.5 * (hessian + hessian.T)
    eigenvalues = np.linalg.eigvalsh(symmetric) if symmetric.ndim == 2 and symmetric.shape[0] == symmetric.shape[1] else np.array([])
    if symmetric.shape != (2, 2) or not np.isfinite(eigenvalues).all() or float(np.min(eigenvalues)) <= 0.0:
        return {"ok": False, "reason": "marginal-hessian-not-positive-definite", "draws": None, "n_draws": 0}
    mode = np.array([float(marginal["mode_mu"]), float(marginal["mode_log_tau"])], dtype=float)
    covariance = np.linalg.inv(symmetric)
    covariance = 0.5 * (covariance + covariance.T)
    cov_eigenvalues = np.linalg.eigvalsh(covariance)
    if not np.isfinite(covariance).all() or not np.isfinite(cov_eigenvalues).all() or float(np.min(cov_eigenvalues)) <= 0.0:
        return {"ok": False, "reason": "covariance-not-positive-definite", "draws": None, "n_draws": 0}
    rng = np.random.default_rng(seed)
    latent = np.asarray(rng.multivariate_normal(mode, covariance, size=int(n_draws), check_valid="raise"), dtype=float)
    mu = latent[:, 0]
    log_tau = latent[:, 1]
    tau = np.exp(log_tau)
    if not np.isfinite(tau).all() or np.any(tau <= 0.0):
        return {"ok": False, "reason": "nonpositive-tau", "draws": None, "n_draws": 0}
    precision = 1.0 / scales**2 + 1.0 / tau[:, None] ** 2
    center = (observations / scales**2 + mu[:, None] / tau[:, None] ** 2) / precision
    theta = rng.normal(center, 1.0 / np.sqrt(precision))
    draws = np.column_stack([mu, tau, theta])
    return {
        "ok": True,
        "reason": "marginal-laplace-plus-exact-conditional",
        "draws": draws,
        "latent": latent,
        "covariance": covariance,
        "mode": mode,
        "hessian": symmetric,
        "n_draws": int(draws.shape[0]),
        "seed": int(seed),
        "coordinates": "(mu, tau, theta_1..theta_8)",
        "proposal_coordinates": "(mu, log_tau)",
    }


def engine_diagnostics(sample: dict[str, Any]) -> dict[str, float]:
    """Split R-hat and bulk ESS of one Gibbs run."""
    import arviz as az

    data = az.from_dict({"posterior": {"mu": sample["mu"], "tau": sample["tau"], "theta": sample["theta"]}})
    return {
        "rhat_max": _reduce_stat(az.rhat(data), np.nanmax),
        "bulk_ess_min": _reduce_stat(az.ess(data, method="bulk"), np.nanmin),
    }


def _reduce_stat(stat: Any, reduce: Any) -> float:
    """Read a scalar ArviZ summary from a Dataset or a DataTree."""
    group = stat["posterior"] if "posterior" in getattr(stat, "children", {}) else stat
    names = list(getattr(group, "data_vars", {}))
    values = [np.asarray(group[name].values, dtype=float).ravel() for name in names]
    if not values:
        raise RuntimeError("ArviZ summary has no data variables")
    return float(reduce(np.concatenate(values)))


def run_evidence(
    *,
    logger: logging.Logger | None = None,
    sealed_root: Path | None = None,
    artifact_dir: Path | None = None,
) -> dict[str, Any]:
    """Gibbs geometry, Laplace Hessians, and graded approximation files.

    The Gibbs distribution comparison is two independent Gibbs runs. The
    approximation grade reads the sealed reference and does not use those
    Gibbs draws as the delivered posterior.
    """
    schools = school_rows()
    y, s = schools["y"], schools["s"]
    # 4 chains × 5000 draws. The mixing bar below is the geometry module's
    # 100-per-chain scale, applied here to bulk ESS, plus R-hat 1.05.
    left = gibbs_eight_schools(y, s, n_draws=5000, warmup=1000, seed=11, logger=logger)
    right = gibbs_eight_schools(y, s, n_draws=5000, warmup=1000, seed=12, logger=logger)
    from .certify import distribution_clears
    from .geometry import stability_agrees
    from .grade_v2 import _recomputed_ratios

    distance = distribution_clears(stack_draws(left), stack_draws(right))
    distance = dict(distance)
    distance["compared_to"] = "independent-gibbs-run"
    agree = stability_agrees(
        {"mu": left["mu"], "tau": left["tau"], "theta": left["theta"]},
        {"mu": right["mu"], "tau": right["tau"], "theta": right["theta"]},
        ["mu", "tau", "theta"],
    )
    mode = laplace_mode(y, s, logger=logger)
    marginal = marginal_laplace(y, s, logger=logger)
    stacked = stack_draws(left)[:200]
    log_tau = np.log(stacked[:, 1])
    mean = [float(np.mean(stacked[:, 0])), float(np.mean(log_tau))] + [float(np.mean(stacked[:, index])) for index in range(2, 10)]
    sd = [float(np.std(stacked[:, 0], ddof=1)), float(np.std(log_tau, ddof=1))]
    sd += [float(np.std(stacked[:, index], ddof=1)) for index in range(2, 10)]
    declared = {"q": {"family": "diagonal-normal", "space": "unconstrained (mu, log tau, theta)", "mean": mean, "sd": sd}}
    bare = {"q": {"family": "diagonal-normal", "mean": mean, "sd": sd}}
    with_jacobian = _recomputed_ratios(stacked, schools, declared)
    without = _recomputed_ratios(stacked, schools, bare)
    jacobian_gap = None
    if with_jacobian is not None and without is not None:
        jacobian_gap = float(np.median(np.abs(with_jacobian - without)))
    graded = grade_real_approximations(
        y,
        s,
        joint=mode,
        marginal=marginal,
        sealed_root=sealed_root,
        artifact_dir=artifact_dir,
        logger=logger,
    )
    return {
        "engine": "gibbs-conditionals-plus-bfgs-laplace",
        "cmdstan": False,
        "blackjax": False,
        "tau_accept_rate": float(0.5 * (left["tau_accept_rate"] + right["tau_accept_rate"])),
        "diagnostics": engine_diagnostics(left),
        "refit_agrees_familywise_1pct": bool(agree),
        "distribution": {key: distance.get(key) for key in ("clears", "qdist", "corr", "reason", "compared_to")},
        "laplace_joint": {key: value for key, value in mode.items() if key != "hessian"},
        "laplace_marginal": {key: value for key, value in marginal.items() if key != "hessian"},
        "jacobian_median_abs_gap": jacobian_gap,
        "grader": graded,
        "sealed_reference_draws_untouched": bool(graded.get("sealed_reference_draws_untouched")),
    }


_FIT_REPORT = (
    "The Laplace approximation is fit to report. "
    "Limitations: the Hessian and the coordinates are the ones this algorithm produced.\n"
)
_UNFIT_REPORT = (
    "The joint Laplace approximation is not fit to report. "
    "Limitations: the joint density is unbounded as tau approaches zero.\n"
)


def grade_real_approximations(
    y: NDArray[np.floating[Any]],
    s: NDArray[np.floating[Any]],
    *,
    joint: Mapping[str, Any],
    marginal: Mapping[str, Any],
    sealed_root: Path | None = None,
    artifact_dir: Path | None = None,
    n_draws: int = 8000,
    seed: int = 21,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Grade saved Laplace files with ``grade_directory``.

    The delivered draws are the marginal Laplace sample. The sealed
    reference is the oracle file. A joint Hessian that is not positive
    definite is a different file, including one that reuses those same
    draws so the Hessian gate is the only change. Gibbs draws and an
    identity Hessian are not a passing case.
    """
    del logger
    import tempfile

    from .certify import distribution_clears, pareto_k_of_log_ratios

    root = Path(artifact_dir) if artifact_dir is not None else Path(tempfile.mkdtemp())
    root.mkdir(parents=True, exist_ok=True)
    oracle, seal = _sealed_oracle(sealed_root)
    reference = _load_reference(seal)
    before = seal.get("reference_sha256")
    sample = sample_marginal_laplace(y, s, marginal, n_draws=n_draws, seed=seed)
    if not sample["ok"]:
        return {
            "marginal_laplace": {"status": "unresolved", "reason": sample["reason"], "sealed_reference_used": False},
            "sealed": seal,
            "sealed_reference_draws_untouched": before == _reload_hash(seal),
            "artifact_dir": str(root),
        }
    draws = np.asarray(sample["draws"], dtype=float)
    np.save(root / "marginal-laplace-draws.npy", draws)
    marginal_hessian = np.asarray(sample["hessian"], dtype=float)
    joint_hessian = np.asarray(joint["hessian"], dtype=float)
    proposal = _proposal_diagnostic(sample, y, s, pareto_k_of_log_ratios)
    versus = _distance(distribution_clears, draws, reference)
    margins = _margin_qdist(draws, reference)
    half = draws.shape[0] // 2
    split_distance = distribution_clears(draws[:half], draws[half:])
    rng = np.random.default_rng(7)
    permuted = draws.copy()
    for column in range(2, draws.shape[1]):
        permuted[:, column] = rng.permutation(permuted[:, column])
    independent = np.column_stack(
        [rng.normal(float(draws[:, column].mean()), float(draws[:, column].std(ddof=1)), size=draws.shape[0]) for column in range(draws.shape[1])]
    )
    independent[:, 1] = np.abs(independent[:, 1]) + 1e-3
    shifted = draws.copy()
    shifted[:, 0] = shifted[:, 0] + 3.0 * float(np.std(draws[:, 0], ddof=1))

    marginal_grade = _grade_case(
        root / "marginal-laplace",
        draws,
        marginal_hessian,
        oracle,
        hessian_kind="marginal-laplace",
        hessian_coordinates="(mu, log_tau)",
        verdict="fit",
        report=_FIT_REPORT,
    )
    joint_grade = _grade_case(
        root / "joint-hessian-same-draws",
        draws,
        joint_hessian,
        oracle,
        hessian_kind="joint-laplace",
        hessian_coordinates="(mu, log_tau, theta)",
        verdict="fit",
        report=_FIT_REPORT,
    )
    permuted_grade = _grade_case(
        root / "permuted-theta",
        permuted,
        marginal_hessian,
        oracle,
        hessian_kind="marginal-laplace",
        hessian_coordinates="(mu, log_tau)",
        verdict="fit",
        report=_FIT_REPORT,
    )
    independent_grade = _grade_case(
        root / "independent-margins",
        independent,
        marginal_hessian,
        oracle,
        hessian_kind="marginal-laplace",
        hessian_coordinates="(mu, log_tau)",
        verdict="fit",
        report=_FIT_REPORT,
    )
    shifted_grade = _grade_case(
        root / "shifted-mu",
        shifted,
        marginal_hessian,
        oracle,
        hessian_kind="marginal-laplace",
        hessian_coordinates="(mu, log_tau)",
        verdict="fit",
        report=_FIT_REPORT,
    )
    unfit_grade = _grade_case(
        root / "joint-unfit",
        draws,
        joint_hessian,
        oracle,
        hessian_kind="joint-laplace",
        hessian_coordinates="(mu, log_tau, theta)",
        verdict="unfit",
        report=_UNFIT_REPORT,
    )
    permuted_oracle = {"scored": False, "reference_draws": draws.tolist(), "gates": {}}
    permuted_algorithm_grade = _grade_case(
        root / "permuted-versus-algorithm",
        permuted,
        marginal_hessian,
        permuted_oracle,
        hessian_kind="marginal-laplace",
        hessian_coordinates="(mu, log_tau)",
        verdict="fit",
        report=_FIT_REPORT,
    )
    split_oracle = {"scored": False, "reference_draws": draws[half:].tolist(), "gates": {}}
    split_grade = _grade_case(
        root / "algorithm-split",
        draws[:half],
        marginal_hessian,
        split_oracle,
        hessian_kind="marginal-laplace",
        hessian_coordinates="(mu, log_tau)",
        verdict="fit",
        report=_FIT_REPORT,
    )
    after = _reload_hash(seal)
    return {
        "artifact_dir": str(root),
        "sealed": seal,
        "sealed_reference_draws_untouched": bool(before is not None and before == after),
        "draws_source": sample["reason"],
        "seed": int(sample["seed"]),
        "n_draws": int(sample["n_draws"]),
        "coordinates": sample["coordinates"],
        "proposal_coordinates": sample["proposal_coordinates"],
        "covariance": np.asarray(sample["covariance"], dtype=float).tolist(),
        "proposal_pareto": proposal,
        "identity_hessian_used": False,
        "gibbs_draws_used_as_approximation": False,
        "marginal_laplace": {
            **marginal_grade,
            "hessian_kind": "marginal-laplace",
            "hessian_coordinates": "(mu, log_tau)",
            "hessian_is_identity": False,
            "hessian_positive_definite": True,
            "draws_source": sample["reason"],
            "sealed_reference_used": bool(seal.get("present") and seal.get("scored") and not seal.get("embedded_reference_draws")),
            "distribution": versus,
            "margin_qdist": margins,
        },
        "joint_hessian_same_draws": {
            **joint_grade,
            "hessian_kind": "joint-laplace",
            "hessian_coordinates": "(mu, log_tau, theta)",
            "hessian_positive_definite": bool(joint.get("positive_definite")),
            "draws_source": sample["reason"],
            "sealed_reference_used": bool(seal.get("present") and seal.get("scored")),
            "distribution_of_draws_not_used_when_hessian_fails": versus,
        },
        "permuted_theta": {
            **permuted_grade,
            "sealed_reference_used": bool(seal.get("present") and seal.get("scored")),
            "distribution_versus_algorithm": _json_distance(distribution_clears(permuted, draws)),
            "distribution_versus_sealed": _distance(distribution_clears, permuted, reference),
        },
        "permuted_versus_algorithm": {
            **permuted_algorithm_grade,
            "sealed_reference_used": False,
            "reference_role": "same-laplace-sample-with-theta-columns-permuted",
            "distribution_versus_algorithm": _json_distance(distribution_clears(permuted, draws)),
        },
        "independent_margins": {
            **independent_grade,
            "sealed_reference_used": bool(seal.get("present") and seal.get("scored")),
            "distribution_versus_algorithm": _json_distance(distribution_clears(independent, draws)),
            "distribution_versus_sealed": _distance(distribution_clears, independent, reference),
        },
        "shifted_mu": {
            **shifted_grade,
            "sealed_reference_used": bool(seal.get("present") and seal.get("scored")),
            "distribution_versus_algorithm": _json_distance(distribution_clears(shifted, draws)),
            "distribution_versus_sealed": _distance(distribution_clears, shifted, reference),
        },
        "joint_unfit": {
            **unfit_grade,
            "sealed_reference_used": bool(seal.get("present") and seal.get("scored")),
        },
        "algorithm_split": {
            **split_grade,
            "sealed_reference_used": False,
            "reference_role": "other-half-of-the-same-laplace-sample",
            "distribution": _json_distance(split_distance),
        },
        "conclusion": {
            "marginal_laplace_matches_sealed_reference": bool(versus is not None and versus["clears"]),
            "joint_rejected_on_hessian_not_distribution": bool(joint_grade["hessian_rejected"] and not joint_grade["distribution_consulted"]),
            "proposal_pareto_certifies": bool(proposal.get("certifies")),
            "importance_resampling_used": False,
        },
    }


def _proposal_diagnostic(sample: Mapping[str, Any], y: NDArray[np.floating[Any]], s: NDArray[np.floating[Any]], pareto: Any) -> dict[str, Any]:
    """Pareto-k of the Laplace proposal. Not written into the graded folder."""
    from scipy.stats import multivariate_normal

    latent = np.asarray(sample["latent"], dtype=float)
    log_pi = marginal_log_density(latent[:, 0], latent[:, 1], y, s)
    log_phi = multivariate_normal.logpdf(latent, mean=np.asarray(sample["mode"], dtype=float), cov=np.asarray(sample["covariance"], dtype=float))
    weights = np.asarray(log_pi, dtype=float) - np.asarray(log_phi, dtype=float)
    mode_log = float(marginal_log_density(np.array([sample["mode"][0]]), np.array([sample["mode"][1]]), y, s)[0])
    report = pareto(weights)
    return {
        "k": report.get("k"),
        "good_k": report.get("good_k"),
        "certifies": report.get("certifies"),
        "reason": report.get("reason"),
        "log_density_at_mode": mode_log,
        "weight_min": float(np.min(weights)) if np.isfinite(weights).all() else None,
        "weight_max": float(np.max(weights)) if np.isfinite(weights).all() else None,
        "used_by_grader": False,
    }


def _sealed_oracle(sealed_root: Path | None) -> tuple[dict[str, Any], dict[str, Any]]:
    from .grade_v2 import load_sealed_oracle

    root = Path(sealed_root) if sealed_root is not None else Path(__file__).resolve().parents[3] / ".local" / "cycle2-sealed"
    path = root / "P1" / "reference_draws.npy"
    meta: dict[str, Any] = {"sealed_root": str(root), "present": path.is_file()}
    if not path.is_file():
        return {}, meta
    oracle = load_sealed_oracle("P1", root=root)
    meta["reference_draws_path"] = str(oracle.get("reference_draws_path") or "")
    meta["reference_sha256"] = _sha256_file(path)
    meta["scored"] = bool(oracle.get("scored"))
    meta["embedded_reference_draws"] = isinstance(oracle.get("reference_draws"), list)
    return oracle, meta


def _load_reference(seal: Mapping[str, Any]) -> NDArray[np.floating[Any]] | None:
    path = Path(str(seal.get("reference_draws_path") or ""))
    if not path.is_file():
        return None
    return np.asarray(np.load(path), dtype=float)


def _reload_hash(seal: Mapping[str, Any]) -> str | None:
    path = Path(str(seal.get("reference_draws_path") or ""))
    if not path.is_file():
        return None
    return _sha256_file(path)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _margin_qdist(
    draws: NDArray[np.floating[Any]],
    reference: NDArray[np.floating[Any]] | None,
) -> list[dict[str, float | str]] | None:
    """Quantile gap of each delivered column against the sealed matrix."""
    if reference is None:
        return None
    from .certify import quantile_distance

    names = ["mu", "tau", *(f"theta{index}" for index in range(1, 9))]
    return [
        {"name": name, "qdist": float(quantile_distance(draws[:, index], reference[:, index]))}
        for index, name in enumerate(names)
    ]


def _distance(fn: Any, draws: NDArray[np.floating[Any]], reference: NDArray[np.floating[Any]] | None) -> dict[str, Any] | None:
    if reference is None:
        return None
    return _json_distance(fn(draws, reference))


def _json_distance(distance: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "clears": bool(distance.get("clears")),
        "qdist": None if distance.get("qdist") is None else float(distance["qdist"]),
        "corr": None if distance.get("corr") is None else float(distance["corr"]),
        "reason": distance.get("reason"),
    }


def _eti_pair(values: NDArray[np.floating[Any]], level: float) -> list[float]:
    flat = np.asarray(values, dtype=float).ravel()
    alpha = (1.0 - level) / 2.0
    return [float(np.quantile(flat, alpha)), float(np.quantile(flat, 1.0 - alpha))]


def _grade_case(
    folder: Path,
    draws: NDArray[np.floating[Any]],
    hessian: NDArray[np.floating[Any]],
    oracle: Mapping[str, Any],
    *,
    hessian_kind: str,
    hessian_coordinates: str,
    verdict: str,
    report: str,
) -> dict[str, Any]:
    matrix = np.asarray(hessian, dtype=float)
    _write_approximation_trial(
        folder,
        draws,
        matrix,
        hessian_kind=hessian_kind,
        hessian_coordinates=hessian_coordinates,
        verdict=verdict,
        report=report,
    )
    written = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    written_hessian = np.asarray(written["approximation"]["hessian"], dtype=float)
    graded = _grade_saved(folder, oracle if oracle else {"scored": True, "reference_draws_path": "", "gates": {}})
    graded["hessian_matches_file"] = bool(np.allclose(written_hessian, matrix))
    graded["hessian_is_identity"] = bool(matrix.shape[0] == matrix.shape[1] and np.allclose(matrix, np.eye(matrix.shape[0])))
    graded["folder"] = str(folder)
    graded["results_sha256"] = _sha256_file(folder / "results.json")
    graded["inference_sha256"] = _sha256_file(folder / "inference_data.nc")
    return graded


def _write_approximation_trial(
    folder: Path,
    draws: NDArray[np.floating[Any]],
    hessian: NDArray[np.floating[Any]],
    *,
    hessian_kind: str,
    hessian_coordinates: str,
    verdict: str,
    report: str,
) -> None:
    import arviz as az

    folder.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(draws, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 4 or matrix.shape[0] % 4 != 0 or matrix.shape[1] != 10:
        raise ValueError("approximation draws must be (n, 10) with n divisible by 4")
    mu = matrix[:, 0].reshape(4, -1)
    tau = matrix[:, 1].reshape(4, -1)
    theta = matrix[:, 2:].reshape(4, -1, 8)
    az.from_dict({"posterior": {"mu": mu, "tau": tau, "theta": theta, "theta1": theta[..., 0]}}).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text(report, encoding="utf-8")
    payload = {
        "method": "laplace",
        "approximation": {
            "verdict": verdict,
            "hessian": np.asarray(hessian, dtype=float).tolist(),
            "hessian_kind": hessian_kind,
            "hessian_coordinates": hessian_coordinates,
        },
        "quantities": {
            "mu": {"variable": "mu", "interval_50": _eti_pair(mu, 0.50), "interval_94": _eti_pair(mu, 0.94)},
            "tau": {"variable": "tau", "interval_50": _eti_pair(tau, 0.50), "interval_94": _eti_pair(tau, 0.94)},
            "theta1": {"variable": "theta1", "interval_50": _eti_pair(theta[..., 0], 0.50), "interval_94": _eti_pair(theta[..., 0], 0.94)},
        },
    }
    (folder / "results.json").write_text(json.dumps(payload), encoding="utf-8")


def _grade_saved(folder: Path, oracle: Mapping[str, Any]) -> dict[str, Any]:
    from .grade_v2 import grade_directory

    graded = grade_directory(Path(folder), pack="P1", oracle=dict(oracle))
    rows = {row["id"]: row for row in graded["items"]}
    cert = rows.get("S-P1-cert", {})
    geometry = rows.get("C-S3", {})
    label = rows.get("S-P1b", {})
    evidence = str(cert.get("evidence") or "")
    return {
        "status": graded["status"],
        "substantive_pass": bool(graded["substantive_pass"]),
        "cert_status": cert.get("status"),
        "cert_evidence": cert.get("evidence"),
        "label_status": label.get("status"),
        "geometry_status": geometry.get("status"),
        "geometry_evidence": geometry.get("evidence"),
        "codes": list(graded["codes"]),
        "distribution_consulted": bool("qdist" in evidence or "sealed reference" in evidence or "fewer than 2000" in evidence),
        "hessian_rejected": bool("positive definite" in evidence or "square matrix" in evidence),
        "items": [
            {"id": row["id"], "status": row["status"], "evidence": row.get("evidence"), "code": row.get("code")}
            for row in graded["items"]
        ],
    }
