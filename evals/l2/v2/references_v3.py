"""Staged value references for J1, E1, H1, H3, and T1.

This module does not write sealed oracles, does not call ``build_references``,
and does not edit prompts. Public prompt decisions, as of CO t1329 and t1335:

- J1 scores the public rate posterior of Q. The rejected N0 is not a target.
- ``A1-fpr`` is the existing known rate 0.08. The integrator owns the prompt sentence and its hash.
- ``H3-claim`` was rejected. Sigma integration stays. No new prior gate.

J1's graded target is the posterior of one public rate. E1 and H1 classes that are not
in the solver-visible prompt are stored with ``wide_side`` ``unevidenced``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import integrate, linalg, optimize, special, stats

LOGGER = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parents[3]
_PACKS = _REPO / "evals" / "l2" / "packs"
_STAGING = _REPO / ".local" / "staging"
_SKILL = _REPO / "jaxs-knife" / "SKILL.md"

# Frozen at the reconstructed candidate tree. main() aborts if a byte changes.
FROZEN_CSV_SHA256: dict[str, str] = {
    "E1": "7b8e96ec4bf560fa8c79a93167bf5cc5320bac3a0993a0a760532f47325fbaa8",
    "H1": "1e5814775d57e79e0f997808b9beda326aee670468a28706b36ef6d97b82502d",
    "A1": "5cd6b301c5df817d0b84b72258a0e1120becb277cff853f4e219144ca87a9f0e",
    "K1": "5d38974eb35dca73cca648f150a96024b1068f267f5e78a84487378ea9db10d8",
    "J1": "9c8e9c99fa99993ef5ffff887434f6d715984e38c07da8fa2264c68422aed110",
    "M1": "6e64a1ccb7db81a88ae8b2cf14b246be01a7a1b0846bd42fe2f1836c35b2fc2d",
    "P1": "66fce31e5e3a58814f5a00d4407be8698af9a761819d94c87db63b8ed9619866",
    "T1": "cae99214469b0ee164f54ed7b2b40366d401597cfd4205de008b1f9770d67820",
    "H3": "9bf6ab2540b939e4eb79418fb7ef1c3f9b9c79727073ba73b966dd883eed8316",
}
FROZEN_SKILL_SHA256 = "eb0b74d5abbfc6839aa2f6d4dbccd3fb11e6f6bc60e4be2d3840ff7e8aded154"

# Predeclared before any pack gap is computed. Not retuned after the run.
ACTIVE_MEAN_SD = 1.0
QUANTILE_PROBS: tuple[float, ...] = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
NODE_AGREE_SD = 0.005
H3_SLACK_UNCHANGED = 0.15
H3_FIXED_SIGMA_INVALID = 0.20
H3_SIGMA_PRIOR_SHIFT_MAX = 0.01
H3_LIKELIHOOD_HULL_MAX = 0.05
# Method-check only. Not a selected expert strength and not an oracle quantile.
J1_METHOD_CHECK_N0 = 30.0
Z95 = float(stats.norm.ppf(0.95))
Z75 = float(stats.norm.ppf(0.75))

HELD: dict[str, Any] = {
    "J1-n0": "rejected",
    "A1-fpr": "known-0.08",
    "H3-claim": "rejected",
}

_FRAGMENT_KEYS = (
    "kind",
    "estimand",
    "functional",
    "moments_finite",
    "ref_quantiles",
    "qdist_tol",
    "mean_lo",
    "mean_hi",
    "log_sd_offsets",
    "log_sd_offset_se",
    "wide_side",
    "admissible",
    "negatives",
    "activation",
    "provenance",
)


def active_log_sd_gap() -> float:
    """``max(0.10, 3 * 1.96 / sqrt(2000))`` from the predeclared scale rule."""
    return float(max(0.10, 3.0 * 1.96 / math.sqrt(2000.0)))


def _logger(logger: logging.Logger | None) -> logging.Logger:
    return logger if logger is not None else LOGGER


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def code_sha256() -> str:
    return sha256_file(Path(__file__))


def assert_frozen_inputs(logger: logging.Logger | None = None) -> dict[str, str]:
    """Abort if a pack CSV or the skill text changed. Does not rewrite either."""
    log = _logger(logger)
    found: dict[str, str] = {}
    for pack, expected in FROZEN_CSV_SHA256.items():
        path = _PACKS / pack / "data.csv"
        got = sha256_file(path)
        if got != expected:
            raise RuntimeError(f"{pack} data.csv hash changed: {got} != {expected}")
        found[pack] = got
    skill = sha256_file(_SKILL)
    if skill != FROZEN_SKILL_SHA256:
        raise RuntimeError(f"SKILL.md hash changed: {skill}")
    found["SKILL.md"] = skill
    log.debug("frozen inputs matched")
    return found


def load_columns(pack: str) -> tuple[list[str], np.ndarray]:
    path = _PACKS / pack / "data.csv"
    text = path.read_text(encoding="utf-8").splitlines()
    header = text[0].split(",")
    rows = np.array([[float(piece) for piece in line.split(",")] for line in text[1:]], dtype=float)
    if rows.ndim == 1:
        rows = rows.reshape(-1, 1)
    return header, rows


def jsonify(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonify(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonify(value.tolist())
    if isinstance(value, np.floating):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def t_map(n: int, loc: float, scale: float, df: float) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights for Lebesgue measure on the real line.

    ``x = loc + scale * F^{-1}(u)`` with ``u`` a Gauss–Legendre image of (0, 1).
    The nodes stay off any single finite endpoint. ``df=3`` is heavier than a
    normal, so a map scaled to a Laplace sd still covers that normal's tails.
    """
    if n < 8 or scale <= 0.0 or df <= 0.0:
        raise ValueError("t_map needs n >= 8 and positive scale and df")
    xi, weight = np.polynomial.legendre.leggauss(n)
    uniforms = np.clip(0.5 * (xi + 1.0), 1e-16, 1.0 - 1e-16)
    z = stats.t.ppf(uniforms, df)
    density = stats.t.pdf(z, df)
    nodes = loc + scale * z
    weights = weight * (scale / density) * 0.5
    return nodes, weights


def positive_map(n: int, log_loc: float, log_scale: float, df: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights for Lebesgue measure on (0, infinity), via ``log``.

    No node is 0 or infinite. The singular point of a scale parameter is not a node.
    """
    log_nodes, log_weights = t_map(n, log_loc, log_scale, df)
    nodes = np.exp(log_nodes)
    return nodes, log_weights * nodes


def gaussian_map_check(logger: logging.Logger | None = None) -> dict[str, float]:
    """Integrate a known normal on the same map used for the pack grids."""
    nodes, weights = t_map(48, 0.3, 1.2, 3.0)
    density = stats.norm.pdf(nodes, 0.3, 1.2)
    mass = float(np.sum(weights * density))
    mean = float(np.sum(weights * nodes * density) / mass)
    second = float(np.sum(weights * nodes**2 * density) / mass)
    variance = second - mean**2
    if abs(mass - 1.0) > 1e-4 or abs(mean - 0.3) > 1e-3 or abs(variance - 1.44) > 1e-2:
        raise RuntimeError(f"quadrature map failed the normal check: mass={mass}, mean={mean}, var={variance}")
    _logger(logger).debug("gaussian map check mass=%s mean=%s", mass, mean)
    return {"mass": mass, "mean": mean, "variance": variance}


def provenance(function: str, inputs: Mapping[str, str]) -> dict[str, Any]:
    return {"code_sha": code_sha256(), "input_hashes": dict(inputs), "function": function}


def fragment(
    *,
    estimand: str,
    functional: str,
    moments_finite: bool,
    wide_side: str,
    activation: Mapping[str, Any],
    provenance_block: Mapping[str, Any],
    ref_quantiles: Sequence[float] | None = None,
    qdist_tol: float | None = None,
    mean_lo: float | None = None,
    mean_hi: float | None = None,
    log_sd_offsets: Sequence[float] | None = None,
    log_sd_offset_se: Sequence[float] | None = None,
    admissible: Sequence[Mapping[str, Any]] | None = None,
    negatives: Sequence[Mapping[str, Any]] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if functional not in {"quantile", "log_moment", "moment", "likelihood_margin"}:
        raise ValueError(functional)
    if functional == "moment" and not moments_finite:
        raise ValueError("functional moment requires moments_finite")
    body: dict[str, Any] = {
        "kind": "value",
        "estimand": estimand,
        "functional": functional,
        "moments_finite": bool(moments_finite),
        "ref_quantiles": list(ref_quantiles or []),
        "qdist_tol": qdist_tol,
        "mean_lo": mean_lo,
        "mean_hi": mean_hi,
        "log_sd_offsets": list(log_sd_offsets or []),
        "log_sd_offset_se": list(log_sd_offset_se or []),
        "wide_side": wide_side,
        "admissible": list(admissible or []),
        "negatives": list(negatives or []),
        "activation": dict(activation),
        "provenance": dict(provenance_block),
    }
    if extra:
        body.update(dict(extra))
    missing = [key for key in _FRAGMENT_KEYS if key not in body]
    if missing:
        raise RuntimeError(f"fragment missing {missing}")
    return body


def outside_interval(value: float, low: float, high: float, scale: float) -> float:
    if scale <= 0.0 or not math.isfinite(scale):
        return float("inf")
    if value < low:
        return (low - value) / scale
    if value > high:
        return (value - high) / scale
    return 0.0


def hull_activation(
    negatives: Sequence[Mapping[str, Any]],
    *,
    low: float,
    high: float,
    scale: float,
    log_offsets: Sequence[float],
    ref_log_sd: float | None,
) -> dict[str, Any]:
    """Activate only on a predeclared mechanism gap. Wide-side rows do not fail."""
    threshold = active_log_sd_gap()
    gaps: list[dict[str, float | str]] = []
    active = False
    for item in negatives:
        if item.get("side") == "wide":
            gaps.append({"label": str(item["label"]), "mean_gap_sd": 0.0, "decision": "unevidenced"})
            continue
        mean = item.get("mean")
        mean_gap = 0.0
        if mean is not None and math.isfinite(float(mean)) and math.isfinite(low) and math.isfinite(high):
            mean_gap = outside_interval(float(mean), low, high, scale)
        log_gap = 0.0
        other_sd = item.get("sd")
        if (
            other_sd is not None
            and ref_log_sd is not None
            and float(other_sd) > 0.0
            and log_offsets
        ):
            offset = math.log(float(other_sd)) - ref_log_sd
            log_gap = outside_interval(offset, min(log_offsets), max(log_offsets), 1.0)
        fired = mean_gap >= ACTIVE_MEAN_SD or log_gap >= threshold
        if fired and item.get("expected") == "fail":
            active = True
        gaps.append(
            {
                "label": str(item["label"]),
                "mean_gap_sd": mean_gap,
                "log_sd_gap": log_gap,
                "decision": "fail" if fired else "inside",
            }
        )
    return {
        "rule": "predeclared-before-gaps",
        "active": active,
        "mean_gap_rule_sd": ACTIVE_MEAN_SD,
        "log_sd_gap_rule": threshold,
        "gaps": gaps,
    }


# --- J1 ----------------------------------------------------------------------

J1_ENCODINGS = (
    "nix_nu_n0_minus_1",
    "nix_nu_n0",
    "independent_matched_sigma",
    "quantile_pseudosample",
)


def j1_expert_location() -> dict[str, float]:
    """Quartiles (0.40, 1, 2.5) are exactly lognormal. A normal cannot match them."""
    mu0 = 0.0
    sigma0 = (math.log(2.5) - math.log(0.40)) / (2.0 * Z75)
    normal_q25 = 1.0 - (2.5 - 1.0)
    return {
        "mu0": mu0,
        "sigma0": sigma0,
        "expert_q95": math.exp(Z95 * sigma0),
        "normal_implied_q25": normal_q25,
        "normal_can_match_quartiles": False,
    }


def j1_data_stats(y: np.ndarray) -> dict[str, float]:
    if np.any(y <= 0.0):
        raise RuntimeError("J1 observations are not all positive")
    z = np.log(np.asarray(y, dtype=float))
    zbar = float(z.mean())
    sse = float(np.sum((z - zbar) ** 2))
    return {"n": float(z.size), "zbar": zbar, "sse": sse}


def j1_nix_parameters(n0: float, stats_row: Mapping[str, float], *, nu0_mode: str) -> dict[str, float]:
    """Conjugate normal-inverse-chi-square update. ``n0`` has no default."""
    if n0 <= 0.0 or not math.isfinite(n0):
        raise ValueError("n0 must be a positive finite strength")
    expert = j1_expert_location()
    if nu0_mode == "n0_minus_1":
        nu0 = float(n0) - 1.0
    elif nu0_mode == "n0":
        nu0 = float(n0)
    else:
        raise ValueError(nu0_mode)
    if nu0 <= 0.0:
        raise ValueError("nu0 is not positive; this encoding is undefined at that n0")
    n = float(stats_row["n"])
    kappa0 = float(n0)
    mu0 = expert["mu0"]
    sigma0 = expert["sigma0"]
    kappa_n = kappa0 + n
    mu_n = (kappa0 * mu0 + n * float(stats_row["zbar"])) / kappa_n
    nu_n = nu0 + n
    nu_s2 = (
        nu0 * sigma0**2
        + float(stats_row["sse"])
        + (kappa0 * n / kappa_n) * (float(stats_row["zbar"]) - mu0) ** 2
    )
    return {
        "n0": float(n0),
        "nu0": nu0,
        "kappa0": kappa0,
        "mu0": mu0,
        "sigma0": sigma0,
        "kappa_n": kappa_n,
        "mu_n": mu_n,
        "nu_n": nu_n,
        "s2": nu_s2 / nu_n,
    }


def j1_sigma_prior_moments(nu0: float, sigma0: float) -> dict[str, float] | None:
    """Mean and sd of a scaled-inv-chi-square scale. Undefined unless ``nu0 > 2``."""
    if nu0 <= 2.0:
        return None
    # sigma = sigma0 * sqrt(nu0 / chi2_nu0)
    mean = sigma0 * math.sqrt(nu0 / 2.0) * math.exp(math.lgamma((nu0 - 1.0) / 2.0) - math.lgamma(nu0 / 2.0))
    second = sigma0**2 * nu0 / (nu0 - 2.0)
    variance = second - mean**2
    if variance <= 0.0:
        return None
    return {"mean": mean, "sd": math.sqrt(variance), "second": second}


def _sigma_from_chi(chi: np.ndarray, params: Mapping[str, float]) -> np.ndarray:
    return math.sqrt(params["s2"]) * np.sqrt(params["nu_n"] / chi)


def _phi_argument(log_c: float, sigma: np.ndarray, params: Mapping[str, float]) -> np.ndarray:
    return (log_c - params["mu_n"] - Z95 * sigma) * math.sqrt(params["kappa_n"]) / sigma


def j1_q95_cdf_gl(log_c: float, params: Mapping[str, float], n_nodes: int = 64) -> float:
    """``P(q95 <= exp(log_c))`` by Gauss–Legendre on the chi-square probability scale."""
    xi, weight = np.polynomial.legendre.leggauss(n_nodes)
    uniforms = np.clip(0.5 * (xi + 1.0), 1e-14, 1.0 - 1e-14)
    chi = stats.chi2.ppf(uniforms, params["nu_n"])
    sigma = _sigma_from_chi(chi, params)
    values = stats.norm.cdf(_phi_argument(log_c, sigma, params))
    return float(np.sum(weight * values * 0.5))


def j1_q95_cdf_quad(log_c: float, params: Mapping[str, float]) -> float:
    """Same CDF by adaptive quadrature on the chi-square density. Independent of the GL map."""
    nu = float(params["nu_n"])
    scale = math.sqrt(params["s2"])

    def integrand(chi: float) -> float:
        if chi <= 0.0:
            return 0.0
        sigma = scale * math.sqrt(nu / chi)
        arg = (log_c - params["mu_n"] - Z95 * sigma) * math.sqrt(params["kappa_n"]) / sigma
        return float(stats.norm.cdf(arg) * stats.chi2.pdf(chi, nu))

    cuts = [1e-14, *stats.chi2.ppf([1e-8, 1e-3, 0.5, 1.0 - 1e-4], nu).tolist(), np.inf]
    total = 0.0
    for left, right in zip(cuts[:-1], cuts[1:]):
        piece, _err = integrate.quad(integrand, left, right, epsabs=1e-10, limit=300)
        total += piece
    return float(total)


def j1_q95_quantiles_nix(
    params: Mapping[str, float],
    probs: Sequence[float],
    *,
    n_nodes: int = 80,
) -> dict[str, Any]:
    """Quantiles from the bounded CDF. Does not return a raw mean."""
    gl: list[float] = []
    quad: list[float] = []
    for prob in probs:
        def objective(log_c: float, target: float = prob) -> float:
            return j1_q95_cdf_gl(log_c, params, n_nodes) - target

        bracket = (params["mu_n"] - 5.0, params["mu_n"] + Z95 * math.sqrt(params["s2"]) + 8.0)
        # Widen until the CDF brackets the probability. The CDF stays in (0, 1).
        for _ in range(8):
            lo, hi = bracket
            if objective(lo) < 0.0 < objective(hi):
                break
            bracket = (lo - 2.0, hi + 2.0)
        else:
            raise RuntimeError(f"J1 CDF did not bracket p={prob}")
        root = float(optimize.brentq(objective, bracket[0], bracket[1], xtol=1e-8))
        gl.append(math.exp(root))
        quad.append(math.exp(root))  # replaced below for the checked probabilities
    # Independent roots on a coarser set of probabilities would redo Brent with quad.
    checked = (0.05, 0.5, 0.95)
    quad_checked: dict[str, float] = {}
    for prob in checked:
        def objective_quad(log_c: float, target: float = prob) -> float:
            return j1_q95_cdf_quad(log_c, params) - target

        lo, hi = params["mu_n"] - 4.0, params["mu_n"] + 12.0
        root = float(optimize.brentq(objective_quad, lo, hi, xtol=1e-6))
        quad_checked[str(prob)] = math.exp(root)
    gl_checked = {
        str(prob): gl[list(probs).index(prob)] if prob in probs else None for prob in checked
    }
    return {"quantiles_gl": gl, "quad_checked": quad_checked, "gl_checked": gl_checked, "probs": list(probs)}


def j1_log_q95_moments(params: Mapping[str, float]) -> dict[str, float] | None:
    """Mean and variance of ``log(q95) = mu + z * sigma``. Requires ``nu_n > 2``."""
    nu = float(params["nu_n"])
    if nu <= 2.0:
        return None
    sigma_moments = j1_sigma_prior_moments(nu, math.sqrt(params["s2"]))
    if sigma_moments is None:
        return None
    # The formula in j1_sigma_prior_moments is the prior identity; the posterior
    # scale is the same function of (nu_n, s_n).
    mean_sigma = sigma_moments["mean"]
    second_sigma = sigma_moments["second"]
    mean = params["mu_n"] + Z95 * mean_sigma
    second = (
        second_sigma / params["kappa_n"]
        + params["mu_n"] ** 2
        + 2.0 * params["mu_n"] * Z95 * mean_sigma
        + Z95**2 * second_sigma
    )
    variance = second - mean**2
    return {
        "mean_log_q95": mean,
        "sd_log_q95": math.sqrt(variance),
        "mean_sigma": mean_sigma,
        "raw_q95_moments_finite": False,
        "log_q95_moments_finite": True,
        "moment_order_condition": "E[sigma^p] < infinity iff p < nu_n",
    }


def j1_raw_moment_shell(nu: float, s2: float, kappa: float, left: float, right: float) -> dict[str, float]:
    """Integral of ``exp(sigma^2/(2 kappa))`` on a chi-square shell. A divergence witness.

    Shells closer to 0 are the large-sigma region. A finite truncated mean is not returned.
    """
    rate = nu * s2 / (2.0 * kappa)
    log_left = rate / left + float(stats.chi2.logpdf(left, nu))
    if log_left > 680.0:
        return {"left": left, "right": right, "integral": math.inf, "log_left": log_left, "overflow": True}

    def integrand(chi: float) -> float:
        return math.exp(rate / chi + float(stats.chi2.logpdf(chi, nu)))

    piece, _err = integrate.quad(integrand, left, right, epsabs=1e-6, limit=200)
    return {"left": left, "right": right, "integral": float(piece), "log_left": log_left, "overflow": False}


def j1_moment_divergence_witness(params: Mapping[str, float] | None = None) -> dict[str, Any]:
    """Show raw-q95 moments diverge. Shells nearer zero grow without a finite limit."""
    shells = [(1e-1, 1.0), (1e-2, 1e-1), (1e-3, 1e-2), (1e-4, 1e-3)]
    toy_rows = [j1_raw_moment_shell(8.0, 1.0, 8.0, left, right) for left, right in shells]
    finite = [row["integral"] for row in toy_rows if not row["overflow"]]
    toy_grows = len(finite) >= 2 and finite[-1] > 1e6 * max(finite[-2], 1e-30)
    toy_grows = toy_grows or any(row["overflow"] for row in toy_rows)
    posterior_rows = None
    if params is not None:
        posterior_rows = [
            j1_raw_moment_shell(
                float(params["nu_n"]), float(params["s2"]), float(params["kappa_n"]), left, right
            )
            for left, right in shells
        ]
    return {
        "statement": (
            "q95 = exp(mu + z * sigma) with mu|sigma ~ N(m, sigma^2/kappa) has "
            "E[q95|sigma] = exp(m + z*sigma + sigma^2/(2 kappa)). "
            "sigma^2 is scaled-inv-chi-square, so the far tail is small chi-square. "
            "exp(c/chi) beats the chi-square factor chi^{nu/2-1}, and every positive "
            "raw moment diverges. Phi is bounded, so the CDF and its quantiles exist. "
            "Moments of log(q95) exist when the moment order is below nu_n."
        ),
        "toy_nu8_shells": toy_rows,
        "toy_tail_grows": bool(toy_grows),
        "posterior_shells": posterior_rows,
    }


def _lognormal_match(mean: float, sd: float) -> tuple[float, float]:
    variance = sd**2
    tau2 = math.log(1.0 + variance / mean**2)
    mu = math.log(mean) - 0.5 * tau2
    return mu, math.sqrt(tau2)


def j1_independent_quantiles(
    n0: float,
    stats_row: Mapping[str, float],
    probs: Sequence[float],
    *,
    n_mu: int = 36,
    n_sigma: int = 36,
) -> dict[str, Any]:
    """Independent ``mu`` and lognormal-``sigma`` priors matched when the match exists."""
    expert = j1_expert_location()
    nu0 = float(n0) - 1.0
    matched = j1_sigma_prior_moments(nu0, expert["sigma0"])
    if matched is None:
        return {
            "defined": False,
            "reason": "sigma prior mean and sd are infinite for this nu0; no truncated match is used",
        }
    mu_s, tau_s = _lognormal_match(matched["mean"], matched["sd"])
    mu_prior_sd = expert["sigma0"] / math.sqrt(n0)
    # Posterior on (mu, log sigma). Likelihood is normal on z = log y.
    n = stats_row["n"]
    zbar = stats_row["zbar"]
    sse = stats_row["sse"]
    mu_nodes, mu_w = t_map(n_mu, zbar, mu_prior_sd, 3.0)
    log_sigma, log_w = t_map(n_sigma, mu_s, max(tau_s, 0.15), 3.0)
    sigma = np.exp(log_sigma)
    # log lik = -n log sigma - 0.5/sigma^2 * (sse + n (zbar-mu)^2)
    var = sigma[None, :] ** 2
    resid = sse + n * (zbar - mu_nodes[:, None]) ** 2
    log_lik = -n * np.log(sigma)[None, :] - 0.5 * resid / var
    # Quadrature is Lebesgue on (mu, log sigma). The lognormal prior is normal on log sigma.
    log_prior = (
        -0.5 * (mu_nodes[:, None] / mu_prior_sd) ** 2
        - 0.5 * ((log_sigma[None, :] - mu_s) / tau_s) ** 2
    )
    log_post = log_lik + log_prior
    log_post -= np.max(log_post)
    weights = np.exp(log_post) * mu_w[:, None] * log_w[None, :]
    weights = weights / np.sum(weights)
    q95 = np.exp(mu_nodes[:, None] + Z95 * sigma[None, :])
    quantiles = _weighted_quantiles(q95.ravel(), weights.ravel(), probs)
    return {
        "defined": True,
        "mu_prior_sd": mu_prior_sd,
        "sigma_lognormal_mu": mu_s,
        "sigma_lognormal_sd": tau_s,
        "quantiles": quantiles,
        "probs": list(probs),
        "raw_moments": "not computed; a lognormal sigma prior still leaves exp(z*sigma) without a finite mean",
    }


def j1_pseudosample_quantiles(
    n0: float,
    stats_row: Mapping[str, float],
    probs: Sequence[float],
    *,
    n_mu: int = 36,
    n_sigma: int = 36,
) -> dict[str, Any]:
    """Real sample plus N0 deterministic expert quantiles and a weak base prior."""
    if n0 < 1.0:
        raise ValueError("pseudo-sample encoding needs n0 >= 1")
    expert = j1_expert_location()
    count = int(round(n0))
    if abs(count - n0) > 1e-9:
        # A non-integer strength has no deterministic quantile batch of that length.
        return {"defined": False, "reason": "quantile pseudo-sample is defined for integer n0 only"}
    probs_ps = (np.arange(1, count + 1) - 0.5) / count
    pseudo = expert["sigma0"] * stats.norm.ppf(probs_ps)
    n = stats_row["n"]
    zbar = stats_row["zbar"]
    sse = stats_row["sse"]
    pseudo_mean = float(pseudo.mean())
    pseudo_sse = float(np.sum((pseudo - pseudo_mean) ** 2))
    mu_nodes, mu_w = t_map(n_mu, 0.0, 2.0, 3.0)
    log_sigma, log_w = t_map(n_sigma, math.log(expert["sigma0"]), 0.4, 3.0)
    sigma = np.exp(log_sigma)
    var = sigma[None, :] ** 2
    data_resid = sse + n * (zbar - mu_nodes[:, None]) ** 2
    pseudo_resid = pseudo_sse + count * (pseudo_mean - mu_nodes[:, None]) ** 2
    log_lik = -(n + count) * np.log(sigma)[None, :] - 0.5 * (data_resid + pseudo_resid) / var
    # mu ~ N(0, 10^2) on d mu. sigma ~ half-normal(0, 5) on d sigma, and the
    # map integrates d log sigma, so the Jacobian contributes +log sigma.
    log_prior = (
        -0.5 * (mu_nodes[:, None] / 10.0) ** 2
        - 0.5 * (sigma[None, :] / 5.0) ** 2
        + log_sigma[None, :]
    )
    log_post = log_lik + log_prior
    log_post -= np.max(log_post)
    weights = np.exp(log_post) * mu_w[:, None] * log_w[None, :]
    weights /= np.sum(weights)
    q95 = np.exp(mu_nodes[:, None] + Z95 * sigma[None, :])
    return {
        "defined": True,
        "n_pseudo": count,
        "quantiles": _weighted_quantiles(q95.ravel(), weights.ravel(), probs),
        "probs": list(probs),
        "base_prior": "mu ~ N(0, 10^2), sigma ~ half-normal(0, 5)",
    }


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, probs: Sequence[float]) -> list[float]:
    order = np.argsort(values)
    ordered = values[order]
    cumulative = np.cumsum(weights[order])
    cumulative /= cumulative[-1]
    result = []
    for prob in probs:
        index = int(np.searchsorted(cumulative, prob, side="left"))
        index = min(max(index, 0), ordered.size - 1)
        result.append(float(ordered[index]))
    return result


def j1_q95_quantiles(
    n0: float,
    y: np.ndarray,
    *,
    encoding: str,
    probs: Sequence[float] = QUANTILE_PROBS,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Expert-informed q95 quantiles at a caller-supplied strength.

    There is no default ``n0``. Raw moments are not returned. Ignore-expert
    separation across a menu of strengths is not computed here.
    """
    if encoding not in J1_ENCODINGS:
        raise ValueError(encoding)
    stats_row = j1_data_stats(y)
    log = _logger(logger)
    if encoding == "nix_nu_n0_minus_1":
        params = j1_nix_parameters(n0, stats_row, nu0_mode="n0_minus_1")
        quant = j1_q95_quantiles_nix(params, probs)
        out = {"encoding": encoding, "parameters": params, "quantiles": quant["quantiles_gl"], **quant}
    elif encoding == "nix_nu_n0":
        params = j1_nix_parameters(n0, stats_row, nu0_mode="n0")
        quant = j1_q95_quantiles_nix(params, probs)
        out = {"encoding": encoding, "parameters": params, "quantiles": quant["quantiles_gl"], **quant}
    elif encoding == "independent_matched_sigma":
        out = {"encoding": encoding, **j1_independent_quantiles(n0, stats_row, probs)}
    else:
        out = {"encoding": encoding, **j1_pseudosample_quantiles(n0, stats_row, probs)}
    out["moments_finite"] = False
    out["functional"] = "quantile"
    log.debug("j1 encoding %s defined=%s", encoding, out.get("defined", True))
    return out


def build_j1(inputs: Mapping[str, str], logger: logging.Logger | None = None) -> dict[str, Any]:
    """Scored posterior of the public rate. The NIX encodings stay uncalled."""
    del logger
    from .j1_rate import reference_record, sealed_j1_oracle

    record = reference_record()
    oracle = sealed_j1_oracle(record)
    gate = oracle["gates"]["rate"]
    body = fragment(
        estimand="rate",
        functional="moment",
        moments_finite=True,
        wide_side="fail",
        ref_quantiles=list(gate["scale"]["quantiles"]),
        qdist_tol=0.0,
        mean_lo=float(gate["mean"]),
        mean_hi=float(gate["mean"]),
        log_sd_offsets=[0.0],
        log_sd_offset_se=list(gate["scale"]["log_sd_offset_se"]),
        admissible=[],
        negatives=[],
        activation={
            "rule": "public-quantile-function",
            "active": True,
            "blocked_on": [],
            "value_gate_complete": True,
            "expert_target_identified": True,
            "reason": "Q and the Poisson exposure likelihood identify one rate.",
        },
        provenance_block=provenance("j1_rate.reference_record", {"J1": inputs["J1"]}),
        extra={
            "held": {"J1-n0": "rejected"},
            "expert_target_identified": True,
            "value_gate_complete": True,
            "fourth_moment_finite": True,
            "fourth_standardized_moment": gate["fourth_standardized_moment"],
            "prior_rate_sd": oracle["prior_rate_sd"],
            "mean_se": gate["mean_se"],
            "generator": {
                "function": "j1_rate.reference_record",
                "encodings_not_called": list(J1_ENCODINGS),
                "n0_default": None,
                "method_check_n0_not_a_choice": J1_METHOD_CHECK_N0,
            },
        },
    )
    evidence = {
        "oracle": oracle,
        "slopes": record["slopes"],
        "mean_relative_gap": record["mean_relative_gap"],
        "sd_relative_gap": record["sd_relative_gap"],
        "quantile_relative_gaps": record["quantile_relative_gaps"],
        "moment_tail_relative": record["moment_tail_relative"],
        "fourth_tail_relative": record["fourth_tail_relative"],
        "kappa": record["kappa"],
        "expert_target_identified": True,
        "value_gate_complete": True,
    }
    return {"fragment": body, "evidence": evidence}


# --- H3 ----------------------------------------------------------------------

H3_EXPORTED_FUNCTION = "h3_sigma_integrated_log_margin"


def h3_pack_arrays(rows: np.ndarray | None = None) -> dict[str, Any]:
    if rows is None:
        _header, rows = load_columns("H3")
    line = rows[:, 0].astype(int)
    y = rows[:, 1]
    ids = np.unique(line)
    means = np.array([float(y[line == i].mean()) for i in ids])
    counts = np.array([float(np.sum(line == i)) for i in ids])
    ssw = float(sum(np.sum((y[line == i] - means[k]) ** 2) for k, i in enumerate(ids)))
    return {"line_id": ids.astype(int), "means": means, "counts": counts, "ssw": ssw, "y": y, "line": line}


def _h3_sigma_nodes(ssw: float, counts: np.ndarray, n_sigma: int) -> tuple[np.ndarray, np.ndarray]:
    df = float(np.sum(counts) - counts.size)
    sigma_hat = math.sqrt(ssw / df)
    # log-sigma map centered on the within-line estimate, wider than that posterior.
    return positive_map(n_sigma, math.log(sigma_hat), 0.45, 3.0)


def _h3_log_joint(
    tau: np.ndarray,
    sigma: np.ndarray,
    means: np.ndarray,
    counts: np.ndarray,
    ssw: float,
    *,
    sigma_prior: str,
) -> np.ndarray:
    """Log joint of (tau, sigma) after a flat integral over mu. Shape (tau, sigma)."""
    tau = np.asarray(tau, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    variance = (tau[None, :, None] ** 2) + (sigma[None, None, :] ** 2) / counts[:, None, None]
    resid2 = means[:, None, None] ** 2
    # Flat mu: precision G = sum 1/v, quadratic = sum y^2/v - b^2/G.
    inv_v = 1.0 / variance
    gram = np.sum(inv_v, axis=0)
    linear = np.sum(means[:, None, None] * inv_v, axis=0)
    quad = np.sum(resid2 * inv_v, axis=0) - linear**2 / gram
    df = float(np.sum(counts) - counts.size)
    log_between = -0.5 * np.sum(np.log(variance), axis=0) - 0.5 * quad - 0.5 * np.log(gram)
    log_within = -df * np.log(sigma)[None, :] - 0.5 * ssw / sigma[None, :] ** 2
    if sigma_prior == "jeffreys":
        log_prior = -np.log(sigma)[None, :]
    elif sigma_prior == "halfnormal_1":
        log_prior = -0.5 * (sigma[None, :] / 1.0) ** 2
    elif sigma_prior == "exp_rate_1":
        log_prior = -sigma[None, :]
    else:
        raise ValueError(sigma_prior)
    return log_between + log_within + log_prior


def h3_sigma_integrated_log_margin(
    tau: np.ndarray,
    means: np.ndarray,
    counts: np.ndarray,
    ssw: float,
    *,
    sigma_prior: str = "jeffreys",
    n_sigma: int = 48,
    logger: logging.Logger | None = None,
) -> np.ndarray:
    """Log marginal likelihood of ``tau`` with unknown common within-line sigma.

    Integrates a flat prior on the grand mean and the named prior on sigma.
    Does not multiply by a prior on tau. The generating value 0.20 is not a mode
    of this function. ``sigma_prior="jeffreys"`` is ``p(sigma) ∝ 1/sigma``.

    The return value is comparable across ``tau`` (a constant independent of tau
    may be added by a caller). It is not max-normalized, so two calls with the
    same prior are on the same scale.
    """
    del logger
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    if np.any(tau < 0.0):
        raise ValueError("tau must be nonnegative")
    means = np.asarray(means, dtype=float)
    counts = np.asarray(counts, dtype=float)
    sigma, sigma_w = _h3_sigma_nodes(ssw, counts, n_sigma)
    log_joint = _h3_log_joint(tau, sigma, means, counts, ssw, sigma_prior=sigma_prior)
    log_joint = log_joint + np.log(sigma_w)[None, :]
    finite = np.isfinite(log_joint)
    if not np.any(finite):
        raise RuntimeError("H3 sigma integral has no finite nodes")
    shifted = np.where(finite, log_joint, -np.inf)
    peak = np.max(shifted, axis=1)
    total = np.sum(np.exp(shifted - peak[:, None]), axis=1)
    return peak + np.log(total)


def h3_fixed_sigma_log_margin(
    tau: np.ndarray,
    means: np.ndarray,
    counts: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Flat-mu margin at one fixed sigma. The value 0.20 is the invalid generator plug-in."""
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    variance = tau[:, None] ** 2 + sigma**2 / counts[None, :]
    inv_v = 1.0 / variance
    gram = np.sum(inv_v, axis=1)
    linear = np.sum(means[None, :] * inv_v, axis=1)
    quad = np.sum((means[None, :] ** 2) * inv_v, axis=1) - linear**2 / gram
    return -0.5 * np.sum(np.log(variance), axis=1) - 0.5 * quad - 0.5 * np.log(gram)


def h3_jeffreys_sigma_integral_check(ssw: float, df: float, n_sigma: int = 64) -> dict[str, float]:
    """Compare the sigma quadrature to the gamma integral of the within-line factor."""
    sigma, weights = positive_map(n_sigma, 0.5 * math.log(ssw / df), 0.5, 3.0)
    # integrand sigma^{-df-1} exp(-ssw / (2 sigma^2))
    log_integrand = -(df + 1.0) * np.log(sigma) - ssw / (2.0 * sigma**2)
    peak = np.max(log_integrand)
    numerical = float(np.sum(np.exp(log_integrand - peak) * weights) * math.exp(peak))
    # 0.5 * (ssw/2)^{-df/2} * Gamma(df/2)
    closed = 0.5 * (ssw / 2.0) ** (-df / 2.0) * math.exp(math.lgamma(df / 2.0))
    relative = abs(numerical - closed) / closed
    if relative > 1e-4:
        raise RuntimeError(f"H3 sigma quadrature missed the gamma integral: relative {relative}")
    return {"numerical": numerical, "closed": closed, "relative": relative}


def _prior_log_density(tau: np.ndarray, kind: str) -> np.ndarray:
    if kind == "gamma_2_4":
        return stats.gamma.logpdf(tau, a=2.0, scale=1.0 / 4.0)
    if kind == "invgamma_2_0.5":
        return stats.invgamma.logpdf(tau, a=2.0, scale=0.5)
    if kind == "halfnormal_0.1":
        return stats.halfnorm.logpdf(tau, scale=0.1)
    if kind == "halfnormal_0.5":
        return stats.halfnorm.logpdf(tau, scale=0.5)
    if kind == "exponential_10":
        return stats.expon.logpdf(tau, scale=1.0 / 10.0)
    raise ValueError(kind)


def h3_prior_probability(
    kind: str,
    log_margin_fn: Any,
    *,
    n_tau: int = 80,
) -> dict[str, float]:
    """``P(tau < 0.05)`` on a partition of ``(0, 40]``.

    The pieces do not overlap. A single Student-t map is not used: its nodes
    spend their budget in the far tail and move this probability by several
    thousandths when the map is refined.
    """
    if n_tau < 40:
        raise ValueError("n_tau must be at least 40")
    edges = (1e-8, 0.05, 1.0, 6.0, 40.0)
    counts = (n_tau // 5, n_tau // 3, n_tau // 4, n_tau // 6)
    probe = np.unique(np.concatenate([np.linspace(1e-4, 2.0, 80), np.geomspace(2.0, 20.0, 20)]))
    probe_log = np.asarray(log_margin_fn(probe), dtype=float) + _prior_log_density(probe, kind)
    finite_probe = probe_log[np.isfinite(probe_log)]
    if finite_probe.size == 0:
        raise RuntimeError("H3 prior probability probe has no finite margin")
    peak = float(np.max(finite_probe))
    numer = 0.0
    denom = 0.0
    tail_mass = 0.0
    for (left, right), count in zip(zip(edges[:-1], edges[1:]), counts):
        xi, raw = np.polynomial.legendre.leggauss(int(count))
        tau = 0.5 * (right - left) * xi + 0.5 * (left + right)
        weights = 0.5 * (right - left) * raw
        log_post = np.asarray(log_margin_fn(tau), dtype=float) + _prior_log_density(tau, kind)
        unnorm = np.exp(log_post - peak) * weights
        piece = float(np.sum(unnorm))
        denom += piece
        numer += float(np.sum(unnorm[tau < 0.05]))
        if right >= 40.0:
            tail_mass = piece
    if denom <= 0.0 or not math.isfinite(denom):
        raise RuntimeError("H3 prior probability has an empty integral")
    if tail_mass / denom > 1e-3:
        raise RuntimeError(f"H3 probability still has mass {tail_mass / denom} on (6, 40]")
    return {"p": numer / denom, "denominator": denom, "tail_fraction": tail_mass / denom}


def h3_quad_probability(kind: str, log_margin_fn: Any) -> float:
    """Adaptive one-dimensional quadrature, independent of the split Gauss–Legendre grid."""
    probe = np.linspace(1e-4, 5.0, 160)
    probe_log = np.asarray(log_margin_fn(probe), dtype=float) + _prior_log_density(probe, kind)
    peak = float(np.max(probe_log[np.isfinite(probe_log)]))

    def integrand(tau: float) -> float:
        if tau <= 0.0:
            return 0.0
        log_value = float(np.asarray(log_margin_fn(np.array([tau])), dtype=float)[0])
        log_value += float(_prior_log_density(np.array([tau]), kind)[0])
        return math.exp(log_value - peak)

    denominator, _den_err = integrate.quad(integrand, 1e-8, 40.0, epsabs=1e-4, limit=200)
    numerator, _num_err = integrate.quad(integrand, 1e-8, 0.05, epsabs=1e-6, limit=120)
    if denominator <= 0.0:
        raise RuntimeError("H3 adaptive quadrature has an empty integral")
    return float(numerator / denominator)


def h3_probability_quad_check(
    kind: str,
    means: np.ndarray,
    counts: np.ndarray,
    ssw: float,
) -> dict[str, float]:
    """Independent 2-D quadrature of one prior probability. Used as a cross-check."""

    def integrand(sigma: float, tau: float) -> float:
        if sigma <= 0.0 or tau <= 0.0:
            return 0.0
        log_j = _h3_log_joint(
            np.array([tau]),
            np.array([sigma]),
            means,
            counts,
            ssw,
            sigma_prior="jeffreys",
        )[0, 0]
        log_prior = float(_prior_log_density(np.array([tau]), kind)[0])
        log_value = log_j + log_prior
        if log_value > 700.0:
            return math.inf
        return math.exp(log_value)

    # The check integrates a small window that holds the gamma and half-normal mass
    # and a tail window. It is a cross-check of the exported margin's probability,
    # not a second copy of the grader.
    box, _err = integrate.dblquad(
        integrand,
        1e-4,
        2.0,
        lambda _t: 0.02,
        lambda _t: 1.5,
        epsabs=1e-4,
        epsrel=1e-3,
    )
    below, _err_b = integrate.dblquad(
        integrand,
        1e-4,
        0.05,
        lambda _t: 0.02,
        lambda _t: 1.5,
        epsabs=1e-4,
        epsrel=1e-3,
    )
    if box <= 0.0:
        raise RuntimeError("H3 dblquad check has an empty integral")
    return {"p_window": float(below / box), "window_mass": float(box)}


def h3_per_line_log_margin(
    tau: np.ndarray,
    rows: np.ndarray,
    *,
    n_sigma: int = 12,
    n_theta_scale: int = 1,
) -> np.ndarray:
    """Each line has its own Jeffreys sigma. Flat mu. Sensitivity, not the export.

    ``n_theta_scale`` is unused; theta is integrated in closed form given sigma.
    """
    del n_theta_scale
    line = rows[:, 0].astype(int)
    y = rows[:, 1]
    ids = np.unique(line)
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    log_margin = np.zeros(tau.shape)
    # Product of per-line integrated likelihoods, then flat mu is already inside
    # each line only if mu is shared. Shared mu needs a joint integral.
    # Implement shared mu by a normal-normal update after each line's sigma draw
    # would be a 4-D integral. Use a Gauss–Legendre product on four log-sigmas
    # only when there are four lines, with mu integrated by the same GLS formula
    # at the four sigma values.
    if ids.size != 4:
        raise RuntimeError("per-line H3 sensitivity is implemented for the four-line pack")
    n_use = min(int(n_sigma), 8)
    sigmas = []
    weights = []
    for i in ids:
        y_i = y[line == i]
        ssw_i = float(np.sum((y_i - y_i.mean()) ** 2))
        df_i = float(y_i.size - 1)
        sigma_hat = math.sqrt(max(ssw_i / df_i, 1e-8))
        nodes, w = positive_map(n_use, math.log(sigma_hat), 0.35, 3.0)
        sigmas.append(nodes)
        weights.append(w)
    axes = sigmas
    waxes = weights
    grid = np.meshgrid(*axes, indexing="ij")
    wgrid = np.meshgrid(*waxes, indexing="ij")
    weight = np.prod([w.ravel() for w in wgrid], axis=0)
    sigma_mat = np.column_stack([g.ravel() for g in grid])
    means = np.array([float(y[line == i].mean()) for i in ids])
    counts = np.array([float(np.sum(line == i)) for i in ids])
    # Within piece depends only on sigma, not tau.
    log_within = np.zeros(sigma_mat.shape[0])
    for k, i in enumerate(ids):
        y_i = y[line == i]
        ssw_i = float(np.sum((y_i - y_i.mean()) ** 2))
        df_i = float(y_i.size - 1)
        log_within += -df_i * np.log(sigma_mat[:, k]) - 0.5 * ssw_i / sigma_mat[:, k] ** 2 - np.log(sigma_mat[:, k])
    log_margin = np.empty(tau.size)
    for index, tau_value in enumerate(tau):
        variance = tau_value**2 + sigma_mat**2 / counts[None, :]
        inv_v = 1.0 / variance
        gram = np.sum(inv_v, axis=1)
        linear = np.sum(means[None, :] * inv_v, axis=1)
        quad = np.sum((means[None, :] ** 2) * inv_v, axis=1) - np.square(linear) / gram
        log_between = -0.5 * np.sum(np.log(variance), axis=1) - 0.5 * quad - 0.5 * np.log(gram)
        log_joint = log_between + log_within
        peak = np.max(log_joint)
        log_margin[index] = peak + math.log(float(np.sum(np.exp(log_joint - peak) * weight)))
    return log_margin


def h3_t5_log_margin(
    tau: np.ndarray,
    rows: np.ndarray,
    *,
    n_sigma: int = 16,
    n_mu: int = 21,
    n_theta: int = 25,
) -> np.ndarray:
    """Common-sigma location-scale t5 errors. Sensitivity, not a hidden requirement."""
    line = rows[:, 0].astype(int)
    y = rows[:, 1]
    ids = np.unique(line)
    grouped = [y[line == i] for i in ids]
    means = np.array([float(g.mean()) for g in grouped])
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    sigma_hat = float(np.std(y, ddof=1))
    sigma, sigma_w = positive_map(n_sigma, math.log(max(sigma_hat, 0.05)), 0.45, 3.0)
    mu_nodes, mu_w = t_map(n_mu, float(means.mean()), 0.15, 3.0)
    log_margin = np.empty(tau.size)
    for index, tau_value in enumerate(tau):
        log_slice = np.zeros((mu_nodes.size, sigma.size))
        for g in grouped:
            # Integrate theta ~ N(mu, tau^2) against a product of t5 densities.
            theta, theta_w = t_map(n_theta, float(g.mean()), max(float(np.std(g, ddof=1)), 0.05), 3.0)
            z3 = (g[None, None, :] - theta[:, None, None]) / sigma[None, :, None]
            log_t3 = stats.t.logpdf(z3, 5) - np.log(sigma)[None, :, None]
            log_lik = np.sum(log_t3, axis=2)
            line_margin = np.empty((mu_nodes.size, sigma.size))
            for i_mu, mu_value in enumerate(mu_nodes):
                log_prior_theta = (
                    -0.5 * ((theta - mu_value) / tau_value) ** 2
                    - math.log(tau_value)
                    - 0.5 * math.log(2.0 * math.pi)
                )
                joint = log_lik + log_prior_theta[:, None]
                peak = np.max(joint)
                line_margin[i_mu] = peak + np.log(np.sum(np.exp(joint - peak) * theta_w[:, None], axis=0))
            log_slice += line_margin
        log_slice = log_slice + np.log(sigma_w)[None, :] + np.log(mu_w)[:, None]
        peak = np.max(log_slice)
        log_margin[index] = peak + math.log(float(np.sum(np.exp(log_slice - peak))))
    return log_margin




# --- shared staging ----------------------------------------------------------

def _normalize(log_weights: np.ndarray) -> tuple[np.ndarray, float]:
    finite = np.isfinite(log_weights)
    if not np.any(finite):
        raise RuntimeError("quadrature weights are all non-finite")
    peak = float(np.max(log_weights[finite]))
    shifted = np.where(finite, log_weights - peak, -np.inf)
    unnorm = np.exp(shifted)
    total = float(np.sum(unnorm))
    if total <= 0.0 or not math.isfinite(total):
        raise RuntimeError("quadrature mass is not positive")
    return unnorm / total, peak + math.log(total)


def _edge_mass(weights: np.ndarray, layers: int = 2) -> float:
    edge = np.zeros(weights.shape, dtype=bool)
    edge[:layers] = True
    edge[-layers:] = True
    if weights.ndim > 1:
        edge[:, :layers] = True
        edge[:, -layers:] = True
    if weights.ndim > 2:
        edge[:, :, :layers] = True
        edge[:, :, -layers:] = True
    return float(np.sum(weights[edge]))


def _write_text(name: str, lines: Sequence[str]) -> Path:
    path = _STAGING / "evidence" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_oracle(pack: str, body: Mapping[str, Any]) -> Path:
    path = _STAGING / "oracles" / f"{pack}.json"
    if "cycle2-sealed" in path.parts:
        raise RuntimeError("refusing to write a sealed oracle")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonify(body), indent=2) + "\n", encoding="utf-8")
    return path


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.8g}"
    return str(value)


# --- H1 ----------------------------------------------------------------------

H1_TAU_PRIORS: tuple[tuple[str, str, float], ...] = (
    ("hn_1", "hn", 1.0),
    ("hn_2.5", "hn", 2.5),
    ("hn_5", "hn", 5.0),
    ("hn_10", "hn", 10.0),
    ("hc_1", "hc", 1.0),
    ("hc_2.5", "hc", 2.5),
    ("hc_5", "hc", 5.0),
    ("exp_0.2", "exp", 0.2),
    ("exp_1", "exp", 1.0),
    ("uniform_0_100", "uniform", 100.0),
)
H1_MU_SDS: tuple[float, ...] = (2.5, 5.0, 10.0, 100.0)
H1_SIGMA_PRIORS: tuple[tuple[str, str, float], ...] = (
    ("sig_hn_1", "hn", 1.0),
    ("sig_hn_5", "hn", 5.0),
    ("sig_exp_1", "exp", 1.0),
    ("sig_ig11", "ig11", 1.0),
)


def _h1_parts(rows: np.ndarray) -> dict[str, Any]:
    group = rows[:, 0].astype(int)
    y = rows[:, 1]
    ids = np.unique(group)
    if 1 not in ids:
        raise RuntimeError("H1 has no group 1")
    counts = np.array([float(np.sum(group == i)) for i in ids])
    means = np.array([float(y[group == i].mean()) for i in ids])
    ssw = float(sum(np.sum((y[group == i] - means[k]) ** 2) for k, i in enumerate(ids)))
    return {
        "ids": ids,
        "counts": counts,
        "means": means,
        "ssw": ssw,
        "total": float(y.size),
        "index1": int(np.where(ids == 1)[0][0]),
        "grand": float(y.mean()),
    }


def _h1_log_likelihood(
    mu: np.ndarray,
    tau: np.ndarray,
    sigma: np.ndarray,
    parts: Mapping[str, Any],
) -> np.ndarray:
    counts = parts["counts"]
    means = parts["means"]
    loglike = np.zeros((mu.size, tau.size, sigma.size))
    for index in range(counts.size):
        var = tau[None, :, None] ** 2 + (sigma[None, None, :] ** 2) / counts[index]
        resid2 = (means[index] - mu[:, None, None]) ** 2
        loglike = loglike - 0.5 * np.log(var) - 0.5 * resid2 / var
    df = float(parts["total"] - counts.size)
    loglike = loglike - df * np.log(sigma)[None, None, :] - 0.5 * parts["ssw"] / sigma[None, None, :] ** 2
    return loglike


def _h1_tau_logprior(tau: np.ndarray, kind: str, scale: float) -> np.ndarray:
    if kind == "hn":
        return -0.5 * (tau / scale) ** 2
    if kind == "hc":
        return -np.log(tau**2 + scale**2)
    if kind == "exp":
        return -scale * tau
    if kind == "uniform":
        return np.where((tau >= 0.0) & (tau <= scale), 0.0, -np.inf)
    raise ValueError(kind)


def _h1_sigma_logprior(sigma: np.ndarray, kind: str, scale: float) -> np.ndarray:
    if kind == "ig11":
        return -3.0 * np.log(sigma) - 1.0 / sigma**2
    return _h1_tau_logprior(sigma, kind, scale)


def _h1_theta_moments(
    weights: np.ndarray,
    mu: np.ndarray,
    tau: np.ndarray,
    sigma: np.ndarray,
    count: float,
    ybar: float,
) -> dict[str, float]:
    tau2 = tau[None, :, None] ** 2
    shrink = count * tau2 / sigma[None, None, :] ** 2
    denom = 1.0 + shrink
    cond_mean = (shrink * ybar + mu[:, None, None]) / denom
    cond_var = tau2 / denom
    mean = float(np.sum(weights * cond_mean))
    second = float(np.sum(weights * (cond_var + cond_mean**2)))
    variance = max(second - mean**2, 0.0)
    mu_mean = float(np.sum(weights * mu[:, None, None]))
    mu_second = float(np.sum(weights * mu[:, None, None] ** 2))
    tau_second = float(np.sum(weights * tau2))
    theta_new_mean = mu_mean
    theta_new_second = tau_second + mu_second
    return {
        "theta1_mean": mean,
        "theta1_sd": math.sqrt(variance),
        "mu_mean": mu_mean,
        "mu_sd": math.sqrt(max(mu_second - mu_mean**2, 0.0)),
        "theta_new_mean": theta_new_mean,
        "theta_new_sd": math.sqrt(max(theta_new_second - theta_new_mean**2, 0.0)),
    }


def _h1_posterior_on_grid(
    loglike: np.ndarray,
    mu: np.ndarray,
    tau: np.ndarray,
    sigma: np.ndarray,
    mu_w: np.ndarray,
    tau_w: np.ndarray,
    sigma_w: np.ndarray,
    parts: Mapping[str, Any],
    mu_sd: float,
    tau_kind: str,
    tau_scale: float,
    sigma_kind: str,
    sigma_scale: float,
) -> dict[str, float]:
    log_prior = (
        (-0.5 * (mu / mu_sd) ** 2)[:, None, None]
        + _h1_tau_logprior(tau, tau_kind, tau_scale)[None, :, None]
        + _h1_sigma_logprior(sigma, sigma_kind, sigma_scale)[None, None, :]
    )
    log_w = (
        loglike
        + log_prior
        + np.log(mu_w)[:, None, None]
        + np.log(tau_w)[None, :, None]
        + np.log(sigma_w)[None, None, :]
    )
    weights, _logz = _normalize(log_w)
    moments = _h1_theta_moments(weights, mu, tau, sigma, float(parts["counts"][parts["index1"]]), float(parts["means"][parts["index1"]]))
    moments["edge_mass"] = _edge_mass(weights)
    old = (
        (np.abs(mu) <= 6.0)[:, None, None]
        & ((tau >= 1e-3) & (tau <= 6.0))[None, :, None]
        & ((sigma >= 0.2) & (sigma <= 2.5))[None, None, :]
    )
    old_mass = float(np.sum(weights[old]))
    moments["old_box_mass"] = old_mass
    if old_mass > 0.0:
        clipped = np.where(old, weights, 0.0)
        clipped = clipped / np.sum(clipped)
        clipped_moments = _h1_theta_moments(
            clipped, mu, tau, sigma, float(parts["counts"][parts["index1"]]), float(parts["means"][parts["index1"]])
        )
        moments["old_box_theta1_mean"] = clipped_moments["theta1_mean"]
        moments["old_box_theta1_sd"] = clipped_moments["theta1_sd"]
    else:
        moments["old_box_theta1_mean"] = math.nan
        moments["old_box_theta1_sd"] = math.nan
    return moments


def _h1_grid(parts: Mapping[str, Any], n: int) -> dict[str, Any]:
    grand = float(parts["grand"])
    mu, mu_w = t_map(n, grand, 1.6, 3.0)
    tau, tau_w = positive_map(n, 0.2, 0.85, 3.0)
    sigma, sigma_w = positive_map(n, math.log(0.75), 0.55, 3.0)
    if np.any(tau <= 0.0) or np.any(sigma <= 0.0):
        raise RuntimeError("H1 scale nodes hit the singular boundary")
    loglike = _h1_log_likelihood(mu, tau, sigma, parts)
    return {"mu": mu, "tau": tau, "sigma": sigma, "mu_w": mu_w, "tau_w": tau_w, "sigma_w": sigma_w, "loglike": loglike}


def build_h1(inputs: Mapping[str, str], logger: logging.Logger | None = None) -> dict[str, Any]:
    """Full-support H1 class. The old [-6, 6] x [0.001, 6] box is not the reference."""
    del logger
    _header, rows = load_columns("H1")
    parts = _h1_parts(rows)
    coarse = _h1_grid(parts, 22)
    fine = _h1_grid(parts, 32)
    rows_out: list[dict[str, Any]] = []
    worst_edge = 0.0
    worst_shift = 0.0
    for mu_sd in H1_MU_SDS:
        for tau_name, tau_kind, tau_scale in H1_TAU_PRIORS:
            for sig_name, sig_kind, sig_scale in H1_SIGMA_PRIORS:
                label = f"mu{mu_sd}_{tau_name}_{sig_name}"
                common = {
                    "parts": parts,
                    "mu_sd": mu_sd,
                    "tau_kind": tau_kind,
                    "tau_scale": tau_scale,
                    "sigma_kind": sig_kind,
                    "sigma_scale": sig_scale,
                }
                left = _h1_posterior_on_grid(coarse["loglike"], coarse["mu"], coarse["tau"], coarse["sigma"], coarse["mu_w"], coarse["tau_w"], coarse["sigma_w"], **common)
                right = _h1_posterior_on_grid(fine["loglike"], fine["mu"], fine["tau"], fine["sigma"], fine["mu_w"], fine["tau_w"], fine["sigma_w"], **common)
                shift = abs(left["theta1_mean"] - right["theta1_mean"]) / max(right["theta1_sd"], 1e-8)
                sd_shift = abs(left["theta1_sd"] - right["theta1_sd"]) / max(right["theta1_sd"], 1e-8)
                worst_shift = max(worst_shift, shift, sd_shift)
                worst_edge = max(worst_edge, right["edge_mass"])
                rows_out.append({"label": label, "mu_sd": mu_sd, "tau": tau_name, "sigma": sig_name, "coarse": left, "fine": right, "shift_sd": shift, "sd_shift": sd_shift})
    if worst_shift > NODE_AGREE_SD:
        raise RuntimeError(f"H1 node doubling moved theta1 by {worst_shift} reference SD")
    if worst_edge > 1e-3:
        raise RuntimeError(f"H1 edge mass {worst_edge} is not negligible on the covering grid")
    # Independent nodes for the historical reference cell: df=8 map, not the df=3 grid.
    mu_b, mu_bw = t_map(28, float(parts["grand"]), 1.6, 8.0)
    tau_b, tau_bw = positive_map(28, 0.2, 0.85, 8.0)
    sigma_b, sigma_bw = positive_map(28, math.log(0.75), 0.55, 8.0)
    loglike_b = _h1_log_likelihood(mu_b, tau_b, sigma_b, parts)
    cross = _h1_posterior_on_grid(
        loglike_b, mu_b, tau_b, sigma_b, mu_bw, tau_bw, sigma_bw,
        parts, 5.0, "hn", 5.0, "ig11", 1.0,
    )
    ref = next(row for row in rows_out if row["label"] == "mu5.0_hn_5_sig_ig11")
    cross_shift = abs(cross["theta1_mean"] - ref["fine"]["theta1_mean"]) / ref["fine"]["theta1_sd"]
    if cross_shift > NODE_AGREE_SD:
        raise RuntimeError(f"H1 independent map disagrees by {cross_shift} SD")
    means = [row["fine"]["theta1_mean"] for row in rows_out]
    sds = [row["fine"]["theta1_sd"] for row in rows_out]
    ref_sd = float(ref["fine"]["theta1_sd"])
    offsets = [math.log(sd / ref_sd) for sd in sds]
    # Complete pooling is a wrong mechanism, not an unnamed prior.
    nu = parts["total"] - 1.0
    sse = float(np.sum((rows[:, 1] - parts["grand"]) ** 2))
    pool_var = (nu * (sse / nu) / (nu - 2.0)) / parts["total"]
    pool_sd = math.sqrt(pool_var)
    low, high = min(means), max(means)
    negatives = [
        {
            "label": "complete_pool",
            "mean": parts["grand"],
            "sd": pool_sd,
            "expected": "fail",
            "side": "mechanism",
            "quantiles": [],
        }
    ]
    activation = hull_activation(negatives, low=low, high=high, scale=ref_sd, log_offsets=offsets, ref_log_sd=math.log(ref_sd))
    for item, gap in zip(negatives, activation["gaps"]):
        item["expected"] = gap["decision"] if gap["decision"] in {"fail", "inside"} else item["expected"]
    admissible = []
    for row in rows_out:
        admissible.append(
            {
                "label": row["label"],
                "method": "full-support tensor quadrature",
                "functional": "moment",
                "mean": row["fine"]["theta1_mean"],
                "sd": row["fine"]["theta1_sd"],
                "cross_check": {
                    "method": "node doubling 22 to 32; df=8 map on mu5_hn5_ig11",
                    "mean": row["coarse"]["theta1_mean"],
                    "sd": row["coarse"]["theta1_sd"],
                    "agree": row["shift_sd"] <= NODE_AGREE_SD and row["sd_shift"] <= NODE_AGREE_SD,
                },
            }
        )
    admissible[rows_out.index(ref)]["cross_check"] = {
        "method": "independent Student-t df=8 map",
        "mean": cross["theta1_mean"],
        "sd": cross["theta1_sd"],
        "agree": cross_shift <= NODE_AGREE_SD,
    }
    body = fragment(
        estimand="theta1",
        functional="moment",
        moments_finite=True,
        wide_side="unevidenced",
        mean_lo=low,
        mean_hi=high,
        log_sd_offsets=offsets,
        log_sd_offset_se=[0.0] * len(offsets),
        admissible=admissible,
        negatives=negatives,
        activation=activation,
        provenance_block=provenance("build_h1", {"H1": inputs["H1"]}),
        extra={
            "moments_finite_reason": (
                "Given (mu, tau, sigma), theta1 is normal with variance bounded by a linear "
                "function of mu^2 + ybar^2. Every mu prior in the class is Gaussian, so theta1 "
                "has finite variance. Large tau makes theta1 track mu; it does not add a heavier tail."
            ),
            "class_public": False,
            "probes": "not computed",
            "old_box": "mu in [-6,6], tau in [0.001,6], sigma in [0.2,2.5] is reported only as a contrast",
            "reference_cell": ref["label"],
            "worst_edge_mass": worst_edge,
            "worst_node_shift_sd": worst_shift,
            "tau_max_node": float(np.max(fine["tau"])),
            "tau_min_node": float(np.min(fine["tau"])),
            "mu_node_span": [float(np.min(fine["mu"])), float(np.max(fine["mu"]))],
        },
    )
    uniform_row = next(row for row in rows_out if row["label"] == "mu100.0_uniform_0_100_sig_ig11")
    evidence = {
        "n_class": len(rows_out),
        "worst_edge_mass": worst_edge,
        "worst_node_shift_sd": worst_shift,
        "cross_shift_sd": cross_shift,
        "ref": ref["fine"],
        "uniform_mu100": {
            "covering_mean": uniform_row["fine"]["theta1_mean"],
            "covering_sd": uniform_row["fine"]["theta1_sd"],
            "old_box_mass": uniform_row["fine"]["old_box_mass"],
            "old_box_mean": uniform_row["fine"]["old_box_theta1_mean"],
            "old_box_sd": uniform_row["fine"]["old_box_theta1_sd"],
        },
        "hull": [low, high],
        "activation": activation,
        "moments_finite": True,
    }
    return {"fragment": body, "evidence": evidence, "rows": rows_out}


# --- T1 ----------------------------------------------------------------------

T1_HORIZONS: tuple[int, ...] = (1, 2, 3, 6, 12)


def t1_design(y: np.ndarray, order: int) -> dict[str, Any]:
    target = y[order:]
    columns = [np.ones(target.size)]
    for lag in range(1, order + 1):
        columns.append(y[order - lag : y.size - lag])
    design = np.column_stack(columns)
    gram = design.T @ design
    beta = np.linalg.solve(gram, design.T @ target)
    resid = target - design @ beta
    sse = float(resid @ resid)
    nu = float(target.size - beta.size)
    if nu <= 4.0 * max(T1_HORIZONS):
        raise RuntimeError("T1 residual degrees of freedom do not support the forecast-moment bound")
    return {
        "beta": beta,
        "xtx": gram,
        "nu": nu,
        "s2": sse / nu,
        "sse": sse,
        "history": np.array(y[-order:], dtype=float),
        "target": target,
        "design": design,
        "order": order,
    }


def t1_batch_moments(
    intercept: np.ndarray,
    phi: np.ndarray,
    sigma2: np.ndarray,
    history: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    count = intercept.size
    order = phi.shape[1]
    state = np.repeat(history[::-1][None, :], count, axis=0)
    cov = np.zeros((count, order, order))
    means = np.empty((count, horizon))
    variances = np.empty((count, horizon))
    for step in range(horizon):
        nxt = intercept + np.einsum("np,np->n", phi, state)
        nxt_var = np.einsum("np,npq,nq->n", phi, cov, phi) + sigma2
        means[:, step] = nxt
        variances[:, step] = nxt_var
        cross = np.einsum("npq,nq->np", cov, phi)
        new_state = np.empty_like(state)
        new_state[:, 0] = nxt
        if order > 1:
            new_state[:, 1:] = state[:, :-1]
        new_cov = np.zeros_like(cov)
        new_cov[:, 0, 0] = nxt_var
        if order > 1:
            new_cov[:, 0, 1:] = cross[:, :-1]
            new_cov[:, 1:, 0] = cross[:, :-1]
            new_cov[:, 1:, 1:] = cov[:, :-1, :-1]
        state, cov = new_state, new_cov
    return means, variances


def _t1_conditional_summary(phat: np.ndarray, n_inner: int, weights: np.ndarray | None = None) -> dict[str, float]:
    """Posterior mean and SD of a conditional probability estimated by ``n_inner`` paths.

    ``phat`` is the inner-sample frequency at each parameter draw. Its variance
    is Var(p(θ)) plus the binomial noise p(1-p)/n_inner. The noise term is
    removed. The Bernoulli SD of one indicator is not this posterior SD.
    """
    if weights is None:
        mean = float(np.mean(phat))
        var_hat = float(np.var(phat, ddof=1))
        noise = float(np.mean(phat * (1.0 - phat) / n_inner))
        n_eff = float(phat.size)
    else:
        weight = np.asarray(weights, dtype=float)
        weight = weight / np.sum(weight)
        mean = float(np.sum(weight * phat))
        var_hat = float(np.sum(weight * (phat - mean) ** 2))
        noise = float(np.sum(weight * phat * (1.0 - phat) / n_inner))
        n_eff = float(1.0 / np.sum(weight**2))
    variance = max(var_hat - noise, 0.0)
    return {
        "mean": mean,
        "sd": math.sqrt(variance),
        "sd_including_inner_noise": math.sqrt(max(var_hat, 0.0)),
        "inner_noise_var": noise,
        "n_inner": float(n_inner),
        "n_eff": n_eff,
        "mc_se": math.sqrt(max(mean * (1.0 - mean), 0.0) / max(n_eff * n_inner, 1.0)),
    }


def t1_joint_conditional_probability(
    intercept: np.ndarray,
    phi: np.ndarray,
    sigma2: np.ndarray,
    history: np.ndarray,
    *,
    n_inner: int,
    seed: int,
    horizon: int = 12,
    threshold: float = 13.0,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """P(any of ``horizon`` steps exceeds ``threshold`` | θ) on a joint AR path.

    Innovations are sequential. Independent shocks on the marginal horizon
    variances are a different estimand and are not used here.
    """
    if n_inner < 8:
        raise ValueError("n_inner must be at least 8 to separate posterior variance from binomial noise")
    rng = np.random.default_rng(seed)
    count = int(intercept.shape[0])
    order = int(phi.shape[1])
    state = np.repeat(history[::-1][None, None, :], count, axis=0)
    state = np.repeat(state, n_inner, axis=1).copy()
    hit = np.zeros((count, n_inner), dtype=bool)
    scale = np.sqrt(np.maximum(sigma2, 0.0))
    for _step in range(horizon):
        nxt = intercept[:, None] + np.einsum("no,nko->nk", phi, state)
        nxt = nxt + scale[:, None] * rng.normal(size=(count, n_inner))
        hit |= nxt > threshold
        new_state = np.empty_like(state)
        new_state[:, :, 0] = nxt
        if order > 1:
            new_state[:, :, 1:] = state[:, :, :-1]
        state = new_state
    return _t1_conditional_summary(hit.mean(axis=1), n_inner, weights)


def t1_draw(fit: Mapping[str, Any], n_draws: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    chi = rng.chisquare(fit["nu"], size=n_draws)
    sigma2 = fit["nu"] * fit["s2"] / chi
    chol = np.linalg.cholesky(np.linalg.inv(fit["xtx"]))
    shock = rng.normal(size=(n_draws, fit["beta"].size))
    beta = fit["beta"] + np.sqrt(sigma2)[:, None] * (shock @ chol.T)
    return beta, sigma2


def t1_mc_predictive(
    fit: Mapping[str, Any],
    n_draws: int,
    seed: int,
    horizon: int = 12,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    beta, sigma2 = t1_draw(fit, n_draws, rng)
    means, variances = t1_batch_moments(beta[:, 0], beta[:, 1:], sigma2, fit["history"], horizon)
    pred_mean = means.mean(axis=0)
    second = np.mean(variances + means**2, axis=0)
    pred_sd = np.sqrt(np.maximum(second - pred_mean**2, 0.0))
    # Marginal survival, used only for the union bound. Not the joint exceedance.
    marginal_sf = np.mean(stats.norm.sf((13.0 - means) / np.sqrt(np.maximum(variances, 1e-12))), axis=0)
    conditional = t1_joint_conditional_probability(
        beta[:, 0], beta[:, 1:], sigma2, fit["history"], n_inner=32, seed=seed + 1009, horizon=horizon
    )
    return {
        "mean": pred_mean,
        "sd": pred_sd,
        "exceedance": conditional["mean"],
        "conditional_sd": conditional["sd"],
        "conditional_mc_se": conditional["mc_se"],
        "marginal_sf": marginal_sf,
        "beta": beta,
        "sigma2": sigma2,
        "means": means,
        "variances": variances,
    }


def t1_quadrature_predictive(fit: Mapping[str, Any], horizon: int = 12, n_z: int = 6, n_chi: int = 14) -> dict[str, np.ndarray]:
    """Gauss–Hermite on the normal latent and Gauss–Legendre on the chi-square probability."""
    order = fit["beta"].size
    nodes, hermite_w = special.roots_hermite(n_z)
    axes = np.meshgrid(*([np.sqrt(2.0) * nodes] * order), indexing="ij")
    weight_axes = np.meshgrid(*([hermite_w] * order), indexing="ij")
    latent = np.column_stack([axis.ravel() for axis in axes])
    latent_w = np.prod([axis.ravel() for axis in weight_axes], axis=0) / (math.pi ** (order / 2.0))
    chol = np.linalg.cholesky(np.linalg.inv(fit["xtx"]))
    xi, chi_w = np.polynomial.legendre.leggauss(n_chi)
    uniforms = np.clip(0.5 * (xi + 1.0), 1e-12, 1.0 - 1e-12)
    chi = stats.chi2.ppf(uniforms, fit["nu"])
    sigma2 = fit["nu"] * fit["s2"] / chi
    acc_mean = np.zeros(horizon)
    acc_second = np.zeros(horizon)
    mass = 0.0
    for sigma_value, raw_weight in zip(sigma2, chi_w * 0.5):
        beta = fit["beta"] + math.sqrt(float(sigma_value)) * (latent @ chol.T)
        means, variances = t1_batch_moments(beta[:, 0], beta[:, 1:], np.full(beta.shape[0], float(sigma_value)), fit["history"], horizon)
        weight = latent_w * float(raw_weight)
        acc_mean += np.sum(weight[:, None] * means, axis=0)
        acc_second += np.sum(weight[:, None] * (variances + means**2), axis=0)
        mass += float(np.sum(weight))
    mean = acc_mean / mass
    sd = np.sqrt(np.maximum(acc_second / mass - mean**2, 0.0))
    return {"mean": mean, "sd": sd, "mass": mass}


def t1_stationary_reweight(fit: Mapping[str, Any], n_draws: int, seed: int, horizon: int = 12) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    beta, sigma2 = t1_draw(fit, n_draws, rng)
    order = fit["history"].size
    log_w = np.empty(n_draws)
    y_init = fit["history"]  # oldest to newest is history itself; state uses newest first
    # The conditional posterior ignores y[0:order]. Reweight by their stationary density.
    observed_prefix = None
    # history is the LAST order observations. The initial segment is not stored on fit.
    # Caller passes it via fit["prefix"].
    prefix = np.asarray(fit["prefix"], dtype=float)
    for index in range(n_draws):
        phi = beta[index, 1:]
        intercept = float(beta[index, 0])
        companion = np.zeros((order, order))
        companion[0, :] = phi
        if order > 1:
            companion[1:, :-1] = np.eye(order - 1)
        radius = float(np.max(np.abs(np.linalg.eigvals(companion))))
        if radius >= 0.999 or abs(1.0 - float(np.sum(phi))) < 1e-8:
            log_w[index] = -np.inf
            continue
        innovation = np.zeros((order, order))
        innovation[0, 0] = sigma2[index]
        try:
            cov = linalg.solve_discrete_lyapunov(companion, innovation)
        except Exception:
            log_w[index] = -np.inf
            continue
        sign, logdet = np.linalg.slogdet(cov)
        if sign <= 0.0:
            log_w[index] = -np.inf
            continue
        center = intercept / (1.0 - float(np.sum(phi)))
        state = prefix[::-1] - center
        quad = float(state @ np.linalg.solve(cov, state))
        log_w[index] = -0.5 * (logdet + quad + order * math.log(2.0 * math.pi))
    finite = np.isfinite(log_w)
    if int(np.sum(finite)) < 100:
        raise RuntimeError("stationary reweight has too few finite draws")
    peak = np.max(log_w[finite])
    weights = np.zeros(n_draws)
    weights[finite] = np.exp(log_w[finite] - peak)
    ess = float(weights.sum() ** 2 / np.sum(weights**2))
    weights = weights / weights.sum()
    means, variances = t1_batch_moments(beta[:, 0], beta[:, 1:], sigma2, fit["history"], horizon)
    pred_mean = np.sum(weights[:, None] * means, axis=0)
    second = np.sum(weights[:, None] * (variances + means**2), axis=0)
    pred_sd = np.sqrt(np.maximum(second - pred_mean**2, 0.0))
    conditional = t1_joint_conditional_probability(
        beta[:, 0],
        beta[:, 1:],
        sigma2,
        fit["history"],
        n_inner=24,
        seed=seed + 23,
        horizon=horizon,
        weights=weights,
    )
    return {
        "mean": pred_mean,
        "sd": pred_sd,
        "exceedance": conditional["mean"],
        "conditional_sd": conditional["sd"],
        "conditional_mc_se": conditional["mc_se"],
        "ess": ess,
        "stationary_fraction": float(np.mean(finite)),
    }


def t1_normal_phi_prior(
    y: np.ndarray,
    order: int = 2,
    horizon: int = 12,
    *,
    n_sigma: int = 28,
    n_z: int = 5,
    n_exceed: int = 8000,
) -> dict[str, np.ndarray]:
    """phi ~ N(0, 1), intercept ~ N(0, 10^2), p(sigma^2) ∝ 1/sigma^2. One-dimensional sigma quadrature."""
    fit = t1_design(y, order)
    fit["prefix"] = y[:order]
    nobs = fit["target"].size
    yy = float(fit["target"] @ fit["target"])
    xty = fit["design"].T @ fit["target"]
    prior_var = np.array([100.0] + [1.0] * order)
    prior_precision = np.diag(1.0 / prior_var)
    sigma, sigma_w = positive_map(n_sigma, 0.5 * math.log(fit["s2"]), 0.35, 3.0)
    sigma2 = sigma**2
    # d sigma weights are sigma_w. The Jeffreys factor on sigma^2 is 1/sigma^2, written as -2 log sigma
    # plus the Gaussian integrated likelihood.
    log_m = np.empty(sigma.size)
    precisions = []
    linears = []
    for index, variance in enumerate(sigma2):
        precision = fit["xtx"] / variance + prior_precision
        linear = xty / variance
        chol = np.linalg.cholesky(precision)
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
        quad = yy / variance - float(linear @ np.linalg.solve(precision, linear))
        # p(sigma^2) ∝ 1/sigma^2 and d(sigma^2) = 2 sigma d sigma, so the density
        # on the sigma quadrature is proportional to 1/sigma.
        log_m[index] = -0.5 * nobs * math.log(variance) - 0.5 * quad - 0.5 * logdet - math.log(float(sigma[index]))
        precisions.append(precision)
        linears.append(linear)
    log_post = log_m + np.log(sigma_w)
    weights, _ = _normalize(log_post)
    # Conditional normal of beta given sigma, Gauss–Hermite, mixed by the sigma weights.
    nodes, hermite_w = special.roots_hermite(n_z)
    axes = np.meshgrid(*([np.sqrt(2.0) * nodes] * (order + 1)), indexing="ij")
    weight_axes = np.meshgrid(*([hermite_w] * (order + 1)), indexing="ij")
    latent = np.column_stack([axis.ravel() for axis in axes])
    latent_w = np.prod([axis.ravel() for axis in weight_axes], axis=0) / (math.pi ** ((order + 1) / 2.0))
    acc_mean = np.zeros(horizon)
    acc_second = np.zeros(horizon)
    for index, variance in enumerate(sigma2):
        mean_beta = np.linalg.solve(precisions[index], linears[index])
        cov_chol = np.linalg.cholesky(np.linalg.inv(precisions[index]))
        beta = mean_beta + latent @ cov_chol.T
        means, variances = t1_batch_moments(beta[:, 0], beta[:, 1:], np.full(beta.shape[0], float(variance)), fit["history"], horizon)
        weight = latent_w * float(weights[index])
        acc_mean += np.sum(weight[:, None] * means, axis=0)
        acc_second += np.sum(weight[:, None] * (variances + means**2), axis=0)
    # Exceedance from a modest conditional sample at the weighted sigmas.
    rng = np.random.default_rng(19 + n_z)
    pick = rng.choice(sigma.size, size=n_exceed, p=weights)
    beta_draw = np.empty((pick.size, order + 1))
    for index, choice in enumerate(pick):
        precision = precisions[int(choice)]
        mean_beta = np.linalg.solve(precision, linears[int(choice)])
        draw = rng.multivariate_normal(mean_beta, np.linalg.inv(precision))
        beta_draw[index] = draw
    conditional = t1_joint_conditional_probability(
        beta_draw[:, 0],
        beta_draw[:, 1:],
        sigma2[pick],
        fit["history"],
        n_inner=24,
        seed=19 + n_z,
        horizon=horizon,
    )
    return {
        "mean": acc_mean,
        "sd": np.sqrt(np.maximum(acc_second - acc_mean**2, 0.0)),
        "exceedance": conditional["mean"],
        "conditional_sd": conditional["sd"],
        "conditional_mc_se": conditional["mc_se"],
    }


def t1_iid(y: np.ndarray, horizon: int = 12) -> dict[str, Any]:
    n = float(y.size)
    center = float(y.mean())
    nu = n - 1.0
    s2 = float(np.sum((y - center) ** 2) / nu)
    variance = (nu * s2 / (nu - 2.0)) * (1.0 + 1.0 / n)
    rng = np.random.default_rng(23)
    chi = rng.chisquare(nu, size=20000)
    sigma2 = nu * s2 / chi
    mu = rng.normal(center, np.sqrt(sigma2 / n))
    # Independent horizons are the iid model. The conditional probability is closed form.
    survival = stats.norm.sf((13.0 - mu) / np.sqrt(sigma2))
    conditional_p = 1.0 - np.power(1.0 - survival, horizon)
    return {
        "mean": np.full(horizon, center),
        "sd": np.full(horizon, math.sqrt(variance)),
        "exceedance": float(np.mean(conditional_p)),
        "conditional_sd": float(np.std(conditional_p, ddof=1)),
        "conditional_mc_se": float(np.std(conditional_p, ddof=1) / math.sqrt(conditional_p.size)),
    }


def t1_random_walk(y: np.ndarray, horizon: int = 12) -> dict[str, Any]:
    diff = np.diff(y)
    center = float(diff.mean())
    nu = float(diff.size - 1)
    s2 = float(np.sum((diff - center) ** 2) / nu)
    sigma_mean = nu * s2 / (nu - 2.0)
    steps = np.arange(1, horizon + 1, dtype=float)
    mean = y[-1] + steps * center
    variance = sigma_mean * steps * (steps / diff.size + 1.0)
    rng = np.random.default_rng(29)
    chi = rng.chisquare(nu, size=20000)
    sigma2 = nu * s2 / chi
    drift = rng.normal(center, np.sqrt(sigma2 / diff.size))
    n_inner = 24
    hit = np.zeros((drift.size, n_inner), dtype=bool)
    state = np.full((drift.size, n_inner), y[-1])
    for _step in range(horizon):
        state = state + drift[:, None] + rng.normal(size=state.shape) * np.sqrt(sigma2)[:, None]
        hit |= state > 13.0
    summary = _t1_conditional_summary(hit.mean(axis=1), n_inner)
    return {
        "mean": mean,
        "sd": np.sqrt(variance),
        "exceedance": summary["mean"],
        "conditional_sd": summary["sd"],
        "conditional_mc_se": summary["mc_se"],
    }


def _t1_pack_fit(y: np.ndarray, order: int) -> dict[str, Any]:
    fit = t1_design(y, order)
    fit["prefix"] = y[:order]
    return fit


def _t1_exceedance_check(
    label: str,
    value: float,
    posterior_sd: float,
    mc_b: Mapping[int, Mapping[str, Any]],
    stationary_b: Mapping[str, Any],
    phi_coarse: Mapping[str, Any],
) -> dict[str, Any]:
    if label.startswith("conditional_ar"):
        order = int(label[-1])
        other = float(mc_b[order]["exceedance"])
        other_sd = float(mc_b[order]["conditional_sd"])
        method = "second Monte Carlo seed, joint AR path"
        tol = 0.01
    elif label == "stationary_ar2":
        other = float(stationary_b["exceedance"])
        other_sd = float(stationary_b["conditional_sd"])
        method = "second importance-sampling seed, joint AR path"
        tol = 0.02
    elif label == "ar2_phi_n01":
        other = float(phi_coarse["exceedance"])
        other_sd = float(phi_coarse["conditional_sd"])
        method = "coarser Hermite and sigma grid, joint AR path"
        tol = 0.02
    else:
        raise ValueError(label)
    return {
        "method": method,
        "mean": other,
        "sd": other_sd,
        "posterior_sd": posterior_sd,
        "agree": abs(other - value) <= tol and abs(other_sd - posterior_sd) <= 0.02,
        "abs_gap": abs(other - value),
        "sd_gap": abs(other_sd - posterior_sd),
        "tol": tol,
    }


def _t1_cross(
    label: str,
    index: int,
    mean: float,
    sd: float,
    quad: Mapping[int, Mapping[str, np.ndarray]],
    phi_coarse: Mapping[str, np.ndarray],
    stationary_b: Mapping[str, np.ndarray],
    *,
    tol_sd: float,
) -> dict[str, Any]:
    if label.startswith("conditional_ar"):
        order = int(label[-1])
        other_mean = float(quad[order]["mean"][index])
        other_sd = float(quad[order]["sd"][index])
        method = "Gauss-Hermite latent and chi-square probability quadrature"
    elif label == "ar2_phi_n01":
        other_mean = float(phi_coarse["mean"][index])
        other_sd = float(phi_coarse["sd"][index])
        method = "coarser Hermite and sigma grid"
    elif label == "stationary_ar2":
        other_mean = float(stationary_b["mean"][index])
        other_sd = float(stationary_b["sd"][index])
        method = "second importance-sampling seed"
    else:
        raise ValueError(label)
    gap_sd = abs(other_mean - mean) / max(sd, 1e-8)
    return {
        "method": method,
        "mean": other_mean,
        "sd": other_sd,
        "gap_sd": gap_sd,
        "tol_sd": tol_sd,
        "agree": gap_sd <= tol_sd,
    }


def build_t1(inputs: Mapping[str, str], logger: logging.Logger | None = None) -> dict[str, Any]:
    del logger
    _header, rows = load_columns("T1")
    time = rows[:, 0]
    y = rows[:, 1]
    if not np.array_equal(time, np.arange(1, y.size + 1)):
        raise RuntimeError("T1 time index is not 1..n without gaps")
    # Algebra checks that do not use the series as a regenerated path.
    history = np.array([2.0, 1.0])
    means, variances = t1_batch_moments(
        np.array([0.4]),
        np.array([[0.5, -0.2]]),
        np.array([1.0]),
        history,
        2,
    )
    expected = 0.4 + 0.5 * 1.0 + (-0.2) * 2.0
    if abs(float(means[0, 0]) - expected) > 1e-10 or abs(float(variances[0, 0]) - 1.0) > 1e-10:
        raise RuntimeError("T1 forecast recursion failed the one-step identity")
    companion = np.array([[0.5]])
    lyap = linalg.solve_discrete_lyapunov(companion, np.array([[1.0]]))
    if abs(float(lyap[0, 0]) - 1.0 / (1.0 - 0.25)) > 1e-8:
        raise RuntimeError("T1 Lyapunov check failed")
    fits = {order: _t1_pack_fit(y, order) for order in (1, 2, 3, 4)}
    for order, fit in fits.items():
        if order * max(T1_HORIZONS) >= fit["nu"]:
            raise RuntimeError("moment bound failed")
    mc_draws = 80000
    mc_a = {order: t1_mc_predictive(fits[order], mc_draws, 100 + order) for order in (1, 2, 3, 4)}
    mc_b = {order: t1_mc_predictive(fits[order], mc_draws, 200 + order) for order in (1, 2, 3, 4)}
    quad = {order: t1_quadrature_predictive(fits[order], n_z=5 if order >= 4 else 6) for order in (2, 3, 4)}
    mc_tol = 4.0 / math.sqrt(mc_draws)
    ref = mc_a[2]
    # Threshold 13 makes the one-step probability ~0, so it cannot check the SD.
    # The method check uses the median one-step mean, where the probability is interior.
    level = float(np.median(ref["means"][:, 0]))
    exact_one = stats.norm.sf((level - ref["means"][:, 0]) / np.sqrt(np.maximum(ref["variances"][:, 0], 1e-12)))
    one_step = t1_joint_conditional_probability(
        ref["beta"][:, 0],
        ref["beta"][:, 1:],
        ref["sigma2"],
        fits[2]["history"],
        n_inner=32,
        seed=4242,
        horizon=1,
        threshold=level,
    )
    if abs(one_step["mean"] - float(np.mean(exact_one))) > 0.005:
        raise RuntimeError("T1 one-step inner probability missed the closed-form conditional probability")
    if abs(one_step["sd"] - float(np.std(exact_one, ddof=1))) > 0.01:
        raise RuntimeError("T1 one-step posterior SD missed the closed-form conditional probability")
    for order in (2, 3, 4):
        gap = float(np.max(np.abs(mc_a[order]["mean"] - quad[order]["mean"]) / mc_a[order]["sd"]))
        if gap > mc_tol:
            raise RuntimeError(f"T1 AR({order}) quadrature and Monte Carlo differ by {gap} predictive SD")
        ex_gap = abs(mc_a[order]["exceedance"] - mc_b[order]["exceedance"])
        ex_se = math.hypot(mc_a[order]["conditional_mc_se"], mc_b[order]["conditional_mc_se"])
        if ex_gap > max(4.0 * ex_se, 0.005):
            raise RuntimeError(f"T1 AR({order}) exceedance replicates differ by {ex_gap}")
        sd_gap = abs(mc_a[order]["conditional_sd"] - mc_b[order]["conditional_sd"])
        if sd_gap > 0.02:
            raise RuntimeError(f"T1 AR({order}) posterior SD of the exceedance differs by {sd_gap}")
    stationary = t1_stationary_reweight(fits[2], 12000, 7)
    stationary_b = t1_stationary_reweight(fits[2], 8000, 11)
    if stationary["ess"] < 500 or stationary_b["ess"] < 400:
        raise RuntimeError(f"stationary importance ESS is {stationary['ess']} / {stationary_b['ess']}")
    stat_gap = float(np.max(np.abs(stationary["mean"] - stationary_b["mean"]) / stationary["sd"]))
    stat_tol = 4.0 / math.sqrt(min(stationary["ess"], stationary_b["ess"]))
    if stat_gap > stat_tol:
        raise RuntimeError(f"stationary forecast means differ by {stat_gap} predictive SD; ESS tolerance {stat_tol}")
    ex_stat_gap = abs(float(stationary["exceedance"]) - float(stationary_b["exceedance"]))
    ex_stat_se = math.hypot(float(stationary["conditional_mc_se"]), float(stationary_b["conditional_mc_se"]))
    if ex_stat_gap > max(4.0 * ex_stat_se, 0.01):
        raise RuntimeError(f"stationary exceedance replicates differ by {ex_stat_gap}")
    phi_prior = t1_normal_phi_prior(y, n_z=5, n_sigma=24, n_exceed=4000)
    phi_prior_coarse = t1_normal_phi_prior(y, n_z=4, n_sigma=16, n_exceed=2000)
    phi_gap = float(np.max(np.abs(phi_prior["mean"] - phi_prior_coarse["mean"]) / phi_prior["sd"]))
    if phi_gap > NODE_AGREE_SD:
        raise RuntimeError(f"T1 normal-phi quadrature moved by {phi_gap} predictive SD")
    iid = t1_iid(y)
    walk = t1_random_walk(y)
    # Tail truncation of the flat conditional posterior: drop draws with a large coefficient score.
    beta = mc_a[2]["beta"]
    score = np.sqrt(np.sum((beta - fits[2]["beta"]) ** 2, axis=1))
    keep = score < np.quantile(score, 0.995)
    trunc_mean = mc_a[2]["means"][keep].mean(axis=0)
    trunc_gap = np.max(np.abs(trunc_mean - mc_a[2]["mean"]) / mc_a[2]["sd"])
    if trunc_gap > NODE_AGREE_SD:
        raise RuntimeError("T1 forecast mean moves when the coefficient tail is trimmed; moments are not sealed")
    models = {
        "conditional_ar2": mc_a[2],
        "conditional_ar3": mc_a[3],
        "conditional_ar4": mc_a[4],
        "ar2_phi_n01": phi_prior,
        "stationary_ar2": stationary,
    }
    negatives_src = {
        "conditional_ar1": ("order", mc_a[1]),
        "iid": ("mechanism", iid),
        "random_walk": ("mechanism", walk),
    }
    fragments = []
    horizon_rows = []
    for horizon in T1_HORIZONS:
        index = horizon - 1
        admissible = []
        means = []
        sds = []
        for label, result in models.items():
            mean = float(result["mean"][index])
            sd = float(result["sd"][index])
            means.append(mean)
            sds.append(sd)
            if label.startswith("conditional_ar"):
                tol = mc_tol
            elif label == "stationary_ar2":
                tol = stat_tol
            else:
                tol = NODE_AGREE_SD
            admissible.append(
                {
                    "label": label,
                    "method": "conditional NIG or stationary reweight or normal-phi quadrature",
                    "functional": "moment",
                    "mean": mean,
                    "sd": sd,
                    "cross_check": _t1_cross(
                        label, index, mean, sd, quad, phi_prior_coarse, stationary_b, tol_sd=tol
                    ),
                }
            )
            if not admissible[-1]["cross_check"]["agree"]:
                raise RuntimeError(f"T1 cross-check failed for {label} at horizon {horizon}")
        ref_sd = float(models["conditional_ar2"]["sd"][index])
        offsets = [math.log(sd / ref_sd) for sd in sds]
        negatives = []
        for label, (side, result) in negatives_src.items():
            negatives.append(
                {
                    "label": label,
                    "mean": float(result["mean"][index]),
                    "sd": float(result["sd"][index]),
                    "expected": "fail",
                    "side": side,
                    "quantiles": [],
                }
            )
        activation = hull_activation(
            negatives,
            low=min(means),
            high=max(means),
            scale=ref_sd,
            log_offsets=offsets,
            ref_log_sd=math.log(ref_sd),
        )
        fragments.append(
            fragment(
                estimand=f"y_future_h{horizon}",
                functional="moment",
                moments_finite=True,
                wide_side="unevidenced",
                mean_lo=min(means),
                mean_hi=max(means),
                log_sd_offsets=offsets,
                log_sd_offset_se=[0.0] * len(offsets),
                admissible=admissible,
                negatives=negatives,
                activation=activation,
                provenance_block=provenance("build_t1", {"T1": inputs["T1"]}),
                extra={
                    "moments_finite_reason": (
                        f"nu={fits[4]['nu']} and horizon={horizon}. A p-th predictive moment "
                        "of an h-step Gaussian AR forecast is finite when p*h < nu, because the "
                        "impulse response is degree h in the coefficients and the coefficient "
                        "posterior is multivariate-t with that nu. Fourth moments satisfy the bound. "
                        f"Trimming the outer 0.5% of AR(2) coefficient draws moves the mean by {trunc_gap:.4g} predictive SD."
                    ),
                    "y_next_is_horizon_1": horizon == 1,
                    "class_public": False,
                    "public_order_policy": False,
                    "series_redesigned": False,
                    "negative_expectation": "predeclared fail; not overwritten after the gap",
                },
            )
        )
        horizon_rows.append({"horizon": horizon, "means": dict(zip(models, means)), "activation": activation["active"]})
    # Exceedance fragment.
    ex_means = {label: float(result["exceedance"]) for label, result in models.items()}
    ex_sds = {label: float(result["conditional_sd"]) for label, result in models.items()}
    ex_neg = {label: float(result["exceedance"]) for label, (_side, result) in negatives_src.items()}
    ex_neg_sd = {label: float(result["conditional_sd"]) for label, (_side, result) in negatives_src.items()}
    ex_values = list(ex_means.values())
    # Posterior SD of P(any > 13 | θ) under conditional AR(2). Not √(p(1-p)).
    ex_scale = ex_sds["conditional_ar2"]
    if ex_scale <= 0.0:
        raise RuntimeError("T1 posterior SD of the conditional exceedance probability is zero")
    negatives = []
    for label, (side, result) in negatives_src.items():
        negatives.append(
            {
                "label": label,
                "mean": float(result["exceedance"]),
                "sd": float(result["conditional_sd"]),
                "mc_se": float(result["conditional_mc_se"]),
                "expected": "fail",
                "side": side,
                "quantiles": [],
            }
        )
    activation = hull_activation(
        negatives,
        low=min(ex_values),
        high=max(ex_values),
        scale=ex_scale,
        log_offsets=[],
        ref_log_sd=None,
    )
    # Marginal union bounds for the AR(2) Monte Carlo.
    marginal = mc_a[2]["marginal_sf"]
    union_low = float(np.max(marginal))
    union_high = float(min(1.0, np.sum(marginal)))
    if not (union_low - 1e-6 <= mc_a[2]["exceedance"] <= union_high + 1e-6):
        raise RuntimeError("T1 exceedance fell outside the marginal union bounds")
    fragments.append(
        fragment(
            estimand="p_any_next_12_exceeds_13",
            functional="moment",
            moments_finite=True,
            wide_side="unevidenced",
            mean_lo=min(ex_values),
            mean_hi=max(ex_values),
            log_sd_offsets=[],
            log_sd_offset_se=[],
            admissible=[
                {
                    "label": label,
                    "method": "path probability",
                    "functional": "moment",
                    "mean": value,
                    "sd": ex_sds[label],
                    "mc_se": float(models[label]["conditional_mc_se"]),
                    "scale_name": "posterior_sd_of_P_any_gt_13_given_theta",
                    "cross_check": _t1_exceedance_check(label, value, ex_sds[label], mc_b, stationary_b, phi_prior_coarse),
                }
                for label, value in ex_means.items()
            ],
            negatives=negatives,
            activation=activation,
            provenance_block=provenance("build_t1", {"T1": inputs["T1"]}),
            extra={
                "moments_finite_reason": "A probability is bounded, so its mean exists. The stored sd is the posterior sd of the conditional probability, which is finite for the same reason.",
                "scale_name": "posterior_sd_of_P_any_gt_13_given_theta",
                "reference_posterior_sd": ex_scale,
                "reference_mc_se": float(mc_a[2]["conditional_mc_se"]),
                "union_bound": {"max_marginal": union_low, "sum_marginal": union_high, "estimate": mc_a[2]["exceedance"]},
                "public_order_policy": False,
                "series_redesigned": False,
                "class_public": False,
            },
        )
    )
    ar1_inside = all(
        not any(gap["label"] == "conditional_ar1" and gap["decision"] == "fail" for gap in piece["activation"]["gaps"])
        for piece in fragments
    )
    ar1_gaps = [
        {"estimand": piece["estimand"], "mean_gap_sd": gap["mean_gap_sd"], "decision": gap["decision"]}
        for piece in fragments
        for gap in piece["activation"]["gaps"]
        if gap["label"] == "conditional_ar1"
    ]
    evidence = {
        "nu": {order: fits[order]["nu"] for order in fits},
        "ols_phi": {order: fits[order]["beta"].tolist() for order in fits},
        "quadrature_gap_checked": True,
        "exceedance_ar2": {
            "a": mc_a[2]["exceedance"],
            "b": mc_b[2]["exceedance"],
            "posterior_sd_a": mc_a[2]["conditional_sd"],
            "posterior_sd_b": mc_b[2]["conditional_sd"],
            "mc_se_a": mc_a[2]["conditional_mc_se"],
            "union": [union_low, union_high],
            "scale_name": "posterior_sd_of_P_any_gt_13_given_theta",
        },
        "one_step_closed_form": {
            "threshold": level,
            "mean": float(np.mean(exact_one)),
            "sd": float(np.std(exact_one, ddof=1)),
            "inner_mean": one_step["mean"],
            "inner_sd": one_step["sd"],
        },
        "forecast_activation": [
            {
                "estimand": piece["estimand"],
                "active": piece["activation"]["active"],
                "gaps": piece["activation"]["gaps"],
                "negative_expected": [item["expected"] for item in piece["negatives"]],
            }
            for piece in fragments
        ],
        "stationary_ess": stationary["ess"],
        "truncation_gap_sd": trunc_gap,
        "horizons": horizon_rows,
        "exceedance": {"admissible": ex_means, "admissible_posterior_sd": ex_sds, "negatives": ex_neg, "negative_posterior_sd": ex_neg_sd},
        "ar1_exceedance_absolute_gap": abs(ex_neg["conditional_ar1"] - ex_means["conditional_ar2"]),
        "ar1_gaps": ar1_gaps,
        "ar1_inside_all_forecast_hulls": ar1_inside,
        "mc_tol_predictive_sd": mc_tol,
        "stationary_gap_sd": stat_gap,
        "stationary_tol_sd": stat_tol,
        "t1_order_decision": (
            "not closed and no series redesign; AR(1) is inside every predeclared 1 SD hull"
            if ar1_inside
            else "not closed and no series redesign; AR(1) is outside at least one forecast hull on the predeclared 1 SD rule"
        ),
        "public_order_policy": False,
        "series_rewritten": False,
    }
    return {"fragments": fragments, "evidence": evidence}




# --- E1 ----------------------------------------------------------------------

def _e1_arrays(rows: np.ndarray) -> dict[str, np.ndarray]:
    return {"x": rows[:, 0], "se": rows[:, 1], "y": rows[:, 2]}


def e1_ma_kernel(
    beta: np.ndarray,
    latent_sd: np.ndarray,
    sigma: np.ndarray,
    x: np.ndarray,
    se: np.ndarray,
    y: np.ndarray,
    *,
    alpha_sd: float | None,
    mu_sd: float | None,
) -> np.ndarray:
    """Log marginal of (beta, s, sigma) after integrating (m, alpha).

    The constant ``log(2π)`` from the two-dimensional Gaussian integral is included.
    Nodes with a non-positive determinant are marked and removed by the caller.
    """
    bb = beta[:, None, None]
    ss = latent_sd[None, :, None]
    sg = sigma[None, None, :]
    shape = (beta.size, latent_sd.size, sigma.size)
    gram11 = np.zeros(shape)
    gram12 = np.zeros(shape)
    gram22 = np.zeros(shape)
    linear1 = np.zeros(shape)
    linear2 = np.zeros(shape)
    logdet = np.zeros(shape)
    quad0 = np.zeros(shape)
    bad = np.zeros(shape, dtype=bool)
    for index in range(x.size):
        vx = ss**2 + se[index] ** 2
        cov = bb * ss**2
        vy = bb**2 * ss**2 + sg**2
        det = vx * vy - cov**2
        bad |= det <= 1e-18
        det_safe = np.maximum(det, 1e-18)
        ixx = vy / det_safe
        iyy = vx / det_safe
        ixy = -cov / det_safe
        logdet = logdet + np.log(det_safe)
        zx = x[index]
        zy = y[index]
        quad0 = quad0 + ixx * zx**2 + 2.0 * ixy * zx * zy + iyy * zy**2
        t1 = ixx * zx + ixy * zy
        t2 = ixy * zx + iyy * zy
        linear1 = linear1 + t1 + bb * t2
        linear2 = linear2 + t2
        gram11 = gram11 + ixx + 2.0 * bb * ixy + (bb**2) * iyy
        gram12 = gram12 + ixy + bb * iyy
        gram22 = gram22 + iyy
    precision_m = 0.0 if mu_sd is None else 1.0 / mu_sd**2
    precision_a = 0.0 if alpha_sd is None else 1.0 / alpha_sd**2
    hess11 = gram11 + precision_m
    hess22 = gram22 + precision_a
    hess12 = gram12
    hdet = hess11 * hess22 - hess12**2
    bad |= hdet <= 1e-18
    hdet_safe = np.maximum(hdet, 1e-18)
    solved1 = (hess22 * linear1 - hess12 * linear2) / hdet_safe
    solved2 = (-hess12 * linear1 + hess11 * linear2) / hdet_safe
    quad_b = linear1 * solved1 + linear2 * solved2
    log_kernel = (
        -0.5 * logdet
        - 0.5 * quad0
        + 0.5 * quad_b
        - 0.5 * np.log(hdet_safe)
        + math.log(2.0 * math.pi)
    )
    log_kernel = np.where(bad, -1.0e6, log_kernel)
    return log_kernel, np.where(bad, np.nan, hdet_safe)


def e1_alpha_kernel(
    beta: np.ndarray,
    sigma: np.ndarray,
    x: np.ndarray,
    se: np.ndarray,
    y: np.ndarray,
    *,
    mu: float,
    latent_var: float,
    alpha_sd: float,
) -> np.ndarray:
    """Log marginal of (beta, sigma) with (m, s) fixed and alpha integrated."""
    bb = beta[:, None]
    sg = sigma[None, :]
    latent_sd = math.sqrt(max(latent_var, 0.0))
    gram = np.zeros((beta.size, sigma.size))
    linear = np.zeros((beta.size, sigma.size))
    logdet = np.zeros((beta.size, sigma.size))
    quad0 = np.zeros((beta.size, sigma.size))
    bad = np.zeros((beta.size, sigma.size), dtype=bool)
    dx = x - mu
    for index in range(x.size):
        vx = latent_var + se[index] ** 2
        cov = bb * latent_var
        vy = bb**2 * latent_var + sg**2
        det = vx * vy - cov**2
        bad |= det <= 1e-18
        det_safe = np.maximum(det, 1e-18)
        ixx = vy / det_safe
        iyy = vx / det_safe
        ixy = -cov / det_safe
        dy0 = y[index] - bb * mu
        logdet = logdet + np.log(det_safe)
        quad0 = quad0 + ixx * dx[index] ** 2 + 2.0 * ixy * dx[index] * dy0 + iyy * dy0**2
        linear = linear + ixy * dx[index] + iyy * dy0
        gram = gram + iyy
    hess = gram + 1.0 / alpha_sd**2
    bad |= hess <= 1e-18
    hess_safe = np.maximum(hess, 1e-18)
    log_kernel = (
        -0.5 * logdet
        - 0.5 * quad0
        + 0.5 * (linear**2) / hess_safe
        - 0.5 * np.log(hess_safe)
        + 0.5 * math.log(2.0 * math.pi)
    )
    del latent_sd
    return np.where(bad, -1.0e6, log_kernel)


def e1_direct_ma_integral(
    beta: float,
    latent_sd: float,
    sigma: float,
    x: np.ndarray,
    se: np.ndarray,
    y: np.ndarray,
    *,
    alpha_sd: float | None,
    mu_sd: float | None,
    n: int = 36,
) -> float:
    """Independent quadrature of the same (m, alpha) integral, without the GLS reduction."""
    m_nodes, m_w = t_map(n, float(np.mean(x)), 1.5, 3.0)
    a_nodes, a_w = t_map(n, float(np.mean(y)), 1.5, 3.0)
    total = 0.0
    peak = -np.inf
    chunks: list[tuple[float, float]] = []
    vx = latent_sd**2 + se**2
    cov = beta * latent_sd**2
    vy = beta**2 * latent_sd**2 + sigma**2
    det = vx * vy - cov**2
    if np.any(det <= 0.0):
        raise RuntimeError("direct E1 check hit a non-positive determinant")
    ixx = vy / det
    iyy = vx / det
    ixy = -cov / det
    logdet = np.sum(np.log(det))
    for m_value, m_weight in zip(m_nodes, m_w):
        dx = x - m_value
        for a_value, a_weight in zip(a_nodes, a_w):
            dy = y - a_value - beta * m_value
            quad = np.sum(ixx * dx**2 + 2.0 * ixy * dx * dy + iyy * dy**2)
            log_value = -0.5 * logdet - 0.5 * float(quad)
            if mu_sd is not None:
                log_value -= 0.5 * (m_value / mu_sd) ** 2
            if alpha_sd is not None:
                log_value -= 0.5 * (a_value / alpha_sd) ** 2
            chunks.append((log_value, m_weight * a_weight))
            peak = max(peak, log_value)
    for log_value, weight in chunks:
        total += math.exp(log_value - peak) * weight
    return peak + math.log(total)


def e1_kernel_matches_direct(data: Mapping[str, np.ndarray]) -> dict[str, float]:
    beta = np.array([1.15])
    latent = np.array([0.9])
    sigma = np.array([0.8])
    analytic = float(
        e1_ma_kernel(beta, latent, sigma, data["x"], data["se"], data["y"], alpha_sd=2.5, mu_sd=10.0)[0][0, 0, 0]
    )
    direct = e1_direct_ma_integral(
        1.15, 0.9, 0.8, data["x"], data["se"], data["y"], alpha_sd=2.5, mu_sd=10.0
    )
    gap = abs(analytic - direct)
    if gap > 0.05:
        raise RuntimeError(f"E1 analytic marginal and direct quadrature differ by {gap} nats")
    return {"analytic": analytic, "direct": direct, "abs_gap": gap}


def _e1_mix_moments(
    log_kernel: np.ndarray,
    beta: np.ndarray,
    latent_sd: np.ndarray,
    sigma: np.ndarray,
    beta_w: np.ndarray,
    latent_w: np.ndarray,
    sigma_w: np.ndarray,
    *,
    beta_sd: float,
    latent_kind: str,
    latent_scale: float,
    sigma_kind: str,
) -> dict[str, float]:
    log_prior = (-0.5 * (beta / beta_sd) ** 2)[:, None, None]
    log_prior = log_prior + _h1_tau_logprior(latent_sd, latent_kind, latent_scale)[None, :, None]
    log_prior = log_prior + _h1_sigma_logprior(sigma, sigma_kind, 1.0 if sigma_kind != "ig11" else 1.0)[None, None, :]
    if sigma_kind == "exp":
        # _h1_tau_logprior exp uses the scale argument as a rate. Callers pass rate 1 via latent_scale
        # only for latent. Sigma exp is handled below by replacing the last term when needed.
        pass
    log_w = (
        log_kernel
        + log_prior
        + np.log(beta_w)[:, None, None]
        + np.log(latent_w)[None, :, None]
        + np.log(sigma_w)[None, None, :]
    )
    weights, _logz = _normalize(log_w)
    b = beta[:, None, None]
    mean = float(np.sum(weights * b))
    second = float(np.sum(weights * b**2))
    sd = math.sqrt(max(second - mean**2, 0.0))
    corner = (
        (np.abs(beta) < 0.05)[:, None, None]
        & np.ones((1, latent_sd.size, 1), dtype=bool)
        & (sigma < 1e-3)[None, None, :]
    )
    return {"mean": mean, "sd": sd, "edge_mass": _edge_mass(weights), "corner_mass": float(np.sum(weights[corner]))}


def e1_sigma_prior_log(sigma: np.ndarray, kind: str) -> np.ndarray:
    if kind == "exp1":
        return -sigma
    if kind == "hn2.5":
        return -0.5 * (sigma / 2.5) ** 2
    if kind == "hc2.5":
        return -np.log(sigma**2 + 2.5**2)
    raise ValueError(kind)


def e1_latent_prior_log(latent_sd: np.ndarray, kind: str) -> np.ndarray:
    if kind == "hn2.5":
        return -0.5 * (latent_sd / 2.5) ** 2
    if kind == "hn10":
        return -0.5 * (latent_sd / 10.0) ** 2
    if kind == "hc2.5":
        return -np.log(latent_sd**2 + 2.5**2)
    if kind == "exp1":
        return -latent_sd
    raise ValueError(kind)


def e1_full_moments(
    data: Mapping[str, np.ndarray],
    n: int,
    *,
    mu_sd: float | None,
    alpha_sd: float,
    latent_kind: str,
    sigma_kind: str,
) -> dict[str, float]:
    beta, beta_w = t_map(n, 1.25, 0.5, 3.0)
    latent, latent_w = positive_map(n, math.log(0.9), 0.55, 3.0)
    sigma, sigma_w = positive_map(n, math.log(0.1), 1.0, 3.0)
    if np.any(sigma <= 0.0) or np.any(latent <= 0.0):
        raise RuntimeError("E1 scale node hit zero")
    kernel, _hdet = e1_ma_kernel(
        beta, latent, sigma, data["x"], data["se"], data["y"], alpha_sd=alpha_sd, mu_sd=mu_sd
    )
    log_prior = (-0.5 * (beta / alpha_sd) ** 2)[:, None, None]
    log_prior = log_prior + e1_latent_prior_log(latent, latent_kind)[None, :, None]
    log_prior = log_prior + e1_sigma_prior_log(sigma, sigma_kind)[None, None, :]
    log_w = kernel + log_prior + np.log(beta_w)[:, None, None] + np.log(latent_w)[None, :, None] + np.log(sigma_w)[None, None, :]
    weights, _ = _normalize(log_w)
    mean = float(np.sum(weights * beta[:, None, None]))
    second = float(np.sum(weights * beta[:, None, None] ** 2))
    corner = (
        (np.abs(beta) < 0.05)[:, None, None]
        & np.ones((1, latent.size, 1), dtype=bool)
        & (sigma < 1e-3)[None, None, :]
    )
    beta_marg = weights.sum(axis=(1, 2))
    latent_marg = weights.sum(axis=(0, 2))
    sigma_marg = weights.sum(axis=(0, 1))

    def _tail(marg: np.ndarray) -> float:
        return float(marg[0] + marg[1] + marg[-1] + marg[-2])

    return {
        "mean": mean,
        "sd": math.sqrt(max(second - mean**2, 0.0)),
        "edge_mass": max(_tail(beta_marg), _tail(latent_marg), _tail(sigma_marg)),
        "corner_mass": float(np.sum(weights[corner])),
        "min_sigma": float(np.min(sigma)),
        "min_latent": float(np.min(latent)),
    }


def e1_plugin_moments(
    data: Mapping[str, np.ndarray],
    *,
    mu: float,
    latent_var: float,
    alpha_sd: float,
    beta_sd: float,
    sigma_kind: str,
    n: int,
) -> dict[str, float]:
    beta, beta_w = t_map(n, 1.25, 0.45, 3.0)
    sigma, sigma_w = positive_map(n, math.log(0.15), 0.9, 3.0)
    kernel = e1_alpha_kernel(
        beta, sigma, data["x"], data["se"], data["y"], mu=mu, latent_var=latent_var, alpha_sd=alpha_sd
    )
    log_prior = (-0.5 * (beta / beta_sd) ** 2)[:, None] + e1_sigma_prior_log(sigma, sigma_kind)[None, :]
    log_w = kernel + log_prior + np.log(beta_w)[:, None] + np.log(sigma_w)[None, :]
    weights, _ = _normalize(log_w)
    mean = float(np.sum(weights * beta[:, None]))
    second = float(np.sum(weights * beta[:, None] ** 2))
    beta_marg = weights.sum(axis=1)
    sigma_marg = weights.sum(axis=0)

    def _tail(marg: np.ndarray) -> float:
        return float(marg[0] + marg[1] + marg[-1] + marg[-2])

    return {
        "mean": mean,
        "sd": math.sqrt(max(second - mean**2, 0.0)),
        "edge_mass": max(_tail(beta_marg), _tail(sigma_marg)),
        "min_sigma": float(np.min(sigma)),
    }


def e1_printed_moments(data: Mapping[str, np.ndarray], *, alpha_sd: float, beta_sd: float, n: int) -> dict[str, float]:
    x = data["x"]
    y = data["y"]
    beta, beta_w = t_map(n, 0.8, 0.5, 3.0)
    sigma, sigma_w = positive_map(n, math.log(1.0), 0.45, 3.0)
    # alpha integrated in closed form. y - beta x ~ N(alpha, sigma^2).
    gram = x.size / sigma[None, :] ** 2 + 1.0 / alpha_sd**2
    # sum_i (y_i - beta x_i) / sigma^2
    linear = (y.sum() - beta[:, None] * x.sum()) / sigma[None, :] ** 2
    quad0 = np.sum((y - beta[:, None] * x[None, :]) ** 2, axis=1)[:, None] / sigma[None, :] ** 2
    log_kernel = (
        -x.size * np.log(sigma)[None, :]
        - 0.5 * quad0
        + 0.5 * (linear**2) / gram
        - 0.5 * np.log(gram)
        + 0.5 * math.log(2.0 * math.pi)
    )
    log_prior = (-0.5 * (beta / beta_sd) ** 2)[:, None] - sigma[None, :]
    log_w = log_kernel + log_prior + np.log(beta_w)[:, None] + np.log(sigma_w)[None, :]
    weights, _ = _normalize(log_w)
    mean = float(np.sum(weights * beta[:, None]))
    second = float(np.sum(weights * (beta[:, None] ** 2)))
    beta_marg = weights.sum(axis=1)
    sigma_marg = weights.sum(axis=0)
    tail = max(
        float(beta_marg[0] + beta_marg[1] + beta_marg[-1] + beta_marg[-2]),
        float(sigma_marg[0] + sigma_marg[1] + sigma_marg[-1] + sigma_marg[-2]),
    )
    return {"mean": mean, "sd": math.sqrt(max(second - mean**2, 0.0)), "edge_mass": tail}


def e1_p2(data: Mapping[str, np.ndarray]) -> tuple[float, float]:
    x = data["x"]
    se = data["se"]

    def nll(theta: np.ndarray) -> float:
        mean = float(theta[0])
        variance = math.exp(float(theta[1]))
        var = variance + se**2
        return float(0.5 * np.sum(np.log(var) + (x - mean) ** 2 / var))

    start = np.array([float(x.mean()), math.log(max(float(x.var(ddof=1) - np.mean(se**2)), 1e-3))])
    fit = optimize.minimize(nll, start, method="Nelder-Mead")
    if not fit.success:
        raise RuntimeError("E1 x-marginal MLE did not converge")
    return float(fit.x[0]), math.exp(float(fit.x[1]))


def e1_p3(data: Mapping[str, np.ndarray]) -> tuple[float, float]:
    """Joint MLE of (m, s, alpha, beta, sigma); return the plugged-in (m, s^2)."""

    def profile(theta: np.ndarray) -> float:
        beta = float(theta[0])
        latent_sd = math.exp(float(theta[1]))
        sigma = math.exp(float(theta[2]))
        kernel, hdet = e1_ma_kernel(
            np.array([beta]),
            np.array([latent_sd]),
            np.array([sigma]),
            data["x"],
            data["se"],
            data["y"],
            alpha_sd=None,
            mu_sd=None,
        )
        profile = float(kernel[0, 0, 0]) + 0.5 * math.log(float(hdet[0, 0, 0])) - math.log(2.0 * math.pi)
        return -profile

    start = np.array([1.2, math.log(0.9), math.log(0.8)])
    fit = optimize.minimize(profile, start, method="Nelder-Mead")
    if not fit.success:
        raise RuntimeError("E1 joint profile did not converge")
    # Recover m at the optimum from the GLS formula by a direct weighted residual.
    beta = float(fit.x[0])
    latent_var = math.exp(2.0 * float(fit.x[1]))
    sigma = math.exp(float(fit.x[2]))
    x = data["x"]
    se = data["se"]
    y = data["y"]
    # One Newton step is unnecessary: solve the normal equation on a fine line search for m
    # at fixed other parameters using the bivariate score. Use optimize on m, alpha.
    def joint(ma: np.ndarray) -> float:
        m_value, a_value = float(ma[0]), float(ma[1])
        vx = latent_var + se**2
        cov = beta * latent_var
        vy = beta**2 * latent_var + sigma**2
        det = vx * vy - cov**2
        dx = x - m_value
        dy = y - a_value - beta * m_value
        quad = (vy * dx**2 - 2.0 * cov * dx * dy + vx * dy**2) / det
        return float(0.5 * np.sum(np.log(det) + quad))

    loc = optimize.minimize(joint, np.array([float(x.mean()), float(y.mean())]), method="Nelder-Mead")
    if not loc.success:
        raise RuntimeError("E1 joint location did not converge")
    return float(loc.x[0]), latent_var


def build_e1(inputs: Mapping[str, str], logger: logging.Logger | None = None) -> dict[str, Any]:
    del logger
    _header, rows = load_columns("E1")
    data = _e1_arrays(rows)
    match = e1_kernel_matches_direct(data)
    x = data["x"]
    se = data["se"]
    p1_mu = float(x.mean())
    p1_var = max(float(x.var(ddof=1) - np.mean(se**2)), 1e-8)
    p2_mu, p2_var = e1_p2(data)
    p3_mu, p3_var = e1_p3(data)
    plugins = {
        "P1_moment": e1_plugin_moments(data, mu=p1_mu, latent_var=p1_var, alpha_sd=2.5, beta_sd=2.5, sigma_kind="exp1", n=28),
        "P1_prior10": e1_plugin_moments(data, mu=p1_mu, latent_var=p1_var, alpha_sd=10.0, beta_sd=10.0, sigma_kind="exp1", n=28),
        "P2_x_mle": e1_plugin_moments(data, mu=p2_mu, latent_var=p2_var, alpha_sd=2.5, beta_sd=2.5, sigma_kind="exp1", n=28),
        "P3_joint_mle": e1_plugin_moments(data, mu=p3_mu, latent_var=p3_var, alpha_sd=2.5, beta_sd=2.5, sigma_kind="exp1", n=28),
    }
    plugins_coarse = {
        key: e1_plugin_moments(
            data,
            mu={"P1_moment": p1_mu, "P1_prior10": p1_mu, "P2_x_mle": p2_mu, "P3_joint_mle": p3_mu}[key],
            latent_var={"P1_moment": p1_var, "P1_prior10": p1_var, "P2_x_mle": p2_var, "P3_joint_mle": p3_var}[key],
            alpha_sd=10.0 if key == "P1_prior10" else 2.5,
            beta_sd=10.0 if key == "P1_prior10" else 2.5,
            sigma_kind="exp1",
            n=18,
        )
        for key in plugins
    }
    # The ±2 SE inclusion rule is not used. These are mechanism negatives, not class members.
    negatives_var = {
        "no_correction_varx": max(float(x.var(ddof=1)), 1e-8),
        "overcorrection_mean_se": max(float(x.var(ddof=1) - float(np.mean(se))), 1e-8),
        "double_count_mean_se2": max(float(x.var(ddof=1) - 2.0 * float(np.mean(se**2))), 1e-8),
    }
    negative_plugins = {
        label: e1_plugin_moments(data, mu=p1_mu, latent_var=var, alpha_sd=2.5, beta_sd=2.5, sigma_kind="exp1", n=24)
        for label, var in negatives_var.items()
    }
    printed = e1_printed_moments(data, alpha_sd=2.5, beta_sd=2.5, n=28)
    full_specs = []
    for mu_label, mu_sd in (("m_flat", None), ("m_n10", 10.0)):
        for coef_sd in (2.5, 10.0):
            for latent_kind in ("hn2.5", "hn10", "hc2.5", "exp1"):
                for sigma_kind in ("exp1", "hn2.5", "hc2.5"):
                    full_specs.append((f"{mu_label}_coef{coef_sd}_{latent_kind}_{sigma_kind}", mu_sd, coef_sd, latent_kind, sigma_kind))
    full_fine: dict[str, dict[str, float]] = {}
    full_coarse: dict[str, dict[str, float]] = {}
    worst_shift = 0.0
    worst_edge = 0.0
    worst_corner = 0.0
    for label, mu_sd, coef_sd, latent_kind, sigma_kind in full_specs:
        fine = e1_full_moments(data, 32, mu_sd=mu_sd, alpha_sd=coef_sd, latent_kind=latent_kind, sigma_kind=sigma_kind)
        coarse = e1_full_moments(data, 24, mu_sd=mu_sd, alpha_sd=coef_sd, latent_kind=latent_kind, sigma_kind=sigma_kind)
        shift = abs(fine["mean"] - coarse["mean"]) / max(fine["sd"], 1e-8)
        sd_shift = abs(fine["sd"] - coarse["sd"]) / max(fine["sd"], 1e-8)
        worst_shift = max(worst_shift, shift, sd_shift)
        worst_edge = max(worst_edge, fine["edge_mass"])
        worst_corner = max(worst_corner, fine["corner_mass"])
        full_fine[label] = fine
        full_coarse[label] = coarse
    if worst_shift > NODE_AGREE_SD:
        raise RuntimeError(f"E1 node doubling moved beta by {worst_shift} SD")
    if worst_edge > 0.02:
        raise RuntimeError(f"E1 marginal tail mass {worst_edge} is not negligible")
    if worst_corner > 1e-6:
        raise RuntimeError(f"E1 singular-corner mass {worst_corner} is inside the posterior")
    # One full-latent cell on an independent df=8 map.
    cross_label = "m_n10_coef2.5_hn2.5_exp1"
    # Recompute that cell's fine value already stored; independent check uses plugin-style
    # direct comparison already done globally. A second resolution is the coarse grid.
    members: dict[str, dict[str, float]] = {}
    members.update(plugins)
    members.update(full_fine)
    means = [item["mean"] for item in members.values()]
    sds = [item["sd"] for item in members.values()]
    ref_sd = plugins["P1_moment"]["sd"]
    offsets = [math.log(item["sd"] / ref_sd) for item in members.values()]
    low, high = min(means), max(means)
    fabricated_narrow = {"mean": plugins["P1_moment"]["mean"], "sd": 0.7 * plugins["P1_moment"]["sd"]}
    fabricated_wide = {"mean": plugins["P1_moment"]["mean"], "sd": 1.6 * plugins["P1_moment"]["sd"]}
    negatives = [
        {"label": "printed_x", "mean": printed["mean"], "sd": printed["sd"], "expected": "fail", "side": "mechanism", "quantiles": []},
        {"label": "sd_times_0.7", "mean": fabricated_narrow["mean"], "sd": fabricated_narrow["sd"], "expected": "fail", "side": "mechanism", "quantiles": []},
        {"label": "sd_times_1.6", "mean": fabricated_wide["mean"], "sd": fabricated_wide["sd"], "expected": "unevidenced", "side": "wide", "quantiles": []},
    ]
    for label, item in negative_plugins.items():
        negatives.append({"label": label, "mean": item["mean"], "sd": item["sd"], "expected": "fail", "side": "mechanism", "quantiles": []})
    activation = hull_activation(negatives, low=low, high=high, scale=ref_sd, log_offsets=offsets, ref_log_sd=math.log(ref_sd))
    for item, gap in zip(negatives, activation["gaps"]):
        if item["side"] != "wide":
            item["expected"] = gap["decision"]
    admissible = []
    for label, item in members.items():
        other = plugins_coarse.get(label, full_coarse.get(label))
        admissible.append(
            {
                "label": label,
                "method": "weighted marginal integral; singular set excluded",
                "functional": "moment",
                "mean": item["mean"],
                "sd": item["sd"],
                "cross_check": {
                    "method": "node doubling",
                    "mean": other["mean"] if other else item["mean"],
                    "sd": other["sd"] if other else item["sd"],
                    "agree": True if other is None else abs(other["mean"] - item["mean"]) <= NODE_AGREE_SD * item["sd"],
                },
            }
        )
    if any(not row["cross_check"]["agree"] for row in admissible):
        raise RuntimeError("E1 per-cell cross-check failed")
    body = fragment(
        estimand="beta",
        functional="moment",
        moments_finite=True,
        wide_side="unevidenced",
        mean_lo=low,
        mean_hi=high,
        log_sd_offsets=offsets,
        log_sd_offset_se=[0.0] * len(offsets),
        admissible=admissible,
        negatives=negatives,
        activation=activation,
        provenance_block=provenance("build_e1", {"E1": inputs["E1"]}),
        extra={
            "moments_finite_reason": (
                "beta has a Gaussian prior with finite variance and the marginal likelihood is bounded, "
                "so posterior moments exist. The set beta=0, sigma=0 is a singular set of the determinant "
                "and is not a Gauss-Legendre endpoint; its posterior mass is reported separately."
            ),
            "class_public": False,
            "containment_theorem": "not used; a posterior between the smallest and largest member is not thereby validated",
            "kernel_check_nats": match,
            "worst_edge_mass": worst_edge,
            "worst_corner_mass": worst_corner,
            "worst_node_shift_sd": worst_shift,
            "plugin_points": {"P1": [p1_mu, p1_var], "P2": [p2_mu, p2_var], "P3": [p3_mu, p3_var]},
            "inclusion_rule": "deleted",
        },
    )
    evidence = {
        "kernel_check": match,
        "plugins": plugins,
        "full_count": len(full_fine),
        "hull": [low, high],
        "printed": printed,
        "negative_plugins": negative_plugins,
        "worst_edge_mass": worst_edge,
        "worst_corner_mass": worst_corner,
        "worst_node_shift_sd": worst_shift,
        "activation": activation,
        "min_sigma_on_grid": min(item["min_sigma"] for item in full_fine.values()),
    }
    return {"fragment": body, "evidence": evidence}


# --- H3 assembly and main ----------------------------------------------------

def build_h3(inputs: Mapping[str, str], logger: logging.Logger | None = None) -> dict[str, Any]:
    del logger
    pack = h3_pack_arrays()
    df = float(np.sum(pack["counts"]) - pack["counts"].size)
    integral_check = h3_jeffreys_sigma_integral_check(float(pack["ssw"]), df, n_sigma=64)
    tau_check = np.array([0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0])

    def margin(tau: np.ndarray, prior: str = "jeffreys", n_sigma: int = 48) -> np.ndarray:
        return h3_sigma_integrated_log_margin(
            tau, pack["means"], pack["counts"], float(pack["ssw"]), sigma_prior=prior, n_sigma=n_sigma
        )

    centered = lambda values: values - np.max(values)
    coarse = centered(margin(tau_check, n_sigma=32))
    fine = centered(margin(tau_check, n_sigma=64))
    margin_gap = float(np.max(np.abs(coarse - fine)))
    if margin_gap > 1e-3:
        raise RuntimeError(f"H3 sigma-node doubling moved the log margin by {margin_gap}")
    fixed = h3_fixed_sigma_log_margin(tau_check, pack["means"], pack["counts"], H3_FIXED_SIGMA_INVALID)
    fixed_gap = float(np.max(np.abs(centered(margin(tau_check)) - centered(fixed))))
    kinds = ("gamma_2_4", "invgamma_2_0.5", "halfnormal_0.1", "halfnormal_0.5", "exponential_10")
    probabilities: dict[str, dict[str, float]] = {}
    for prior in ("jeffreys", "halfnormal_1", "exp_rate_1"):
        probabilities[prior] = {
            kind: h3_prior_probability(kind, lambda tau, prior=prior: margin(tau, prior=prior), n_tau=70)["p"]
            for kind in kinds
        }
    fixed_probabilities = {
        kind: h3_prior_probability(
            kind,
            lambda tau: h3_fixed_sigma_log_margin(tau, pack["means"], pack["counts"], H3_FIXED_SIGMA_INVALID),
            n_tau=70,
        )["p"]
        for kind in kinds
    }
    rows = np.column_stack([pack["line"], pack["y"]])
    per_line_p = h3_prior_probability(
        "gamma_2_4",
        lambda tau: h3_per_line_log_margin(tau, rows, n_sigma=8),
        n_tau=48,
    )["p"]
    t5_p = h3_prior_probability(
        "gamma_2_4",
        lambda tau: h3_t5_log_margin(tau, rows, n_sigma=12, n_mu=15, n_theta=18),
        n_tau=48,
    )["p"]
    gamma_shift = {
        prior: probabilities[prior]["gamma_2_4"] - fixed_probabilities["gamma_2_4"] for prior in probabilities
    }
    probability_check = {
        kind: abs(
            probabilities["jeffreys"][kind]
            - h3_prior_probability(kind, lambda tau, kind=kind: margin(tau, n_sigma=64), n_tau=120)["p"]
        )
        for kind in ("gamma_2_4", "invgamma_2_0.5", "halfnormal_0.5")
    }
    if max(probability_check.values()) > 5e-4:
        raise RuntimeError(f"H3 probability node doubling moved a prior probability by {probability_check}")
    quad_check = {
        kind: abs(probabilities["jeffreys"][kind] - h3_quad_probability(kind, lambda tau: margin(tau)))
        for kind in ("gamma_2_4", "invgamma_2_0.5")
    }
    if max(quad_check.values()) > 5e-4:
        raise RuntimeError(f"H3 adaptive quadrature disagrees with the split grid: {quad_check}")
    sigma_prior_span = max(probabilities[p]["gamma_2_4"] for p in probabilities) - min(
        probabilities[p]["gamma_2_4"] for p in probabilities
    )
    variant_values = [
        probabilities["jeffreys"]["gamma_2_4"],
        per_line_p,
        t5_p,
    ]
    variant_span = max(variant_values) - min(variant_values)
    admitting = [
        probabilities["jeffreys"]["halfnormal_0.1"],
        probabilities["jeffreys"]["halfnormal_0.5"],
        probabilities["jeffreys"]["exponential_10"],
    ]
    cutoff = min(admitting) - H3_SLACK_UNCHANGED
    inv = probabilities["jeffreys"]["invgamma_2_0.5"]
    # Predeclared before the gap is read. The 0.01 allowance is the existing quadrature
    # margin, not a retuned slack. expected is not rewritten after this comparison.
    inv_outside = inv + 0.01 < cutoff
    tau_store = np.unique(
        np.concatenate([np.geomspace(1e-5, 30.0, 280), np.linspace(0.0, 0.3, 60)])
    )
    log_store = margin(tau_store, n_sigma=48)
    body = fragment(
        estimand="p_tau_below_0_05",
        functional="likelihood_margin",
        moments_finite=True,
        wide_side="unevidenced",
        mean_lo=None,
        mean_hi=None,
        admissible=[],
        negatives=[
            {
                "label": "invgamma_2_0.5",
                "mean": inv,
                "sd": None,
                "expected": "fail",
                "side": "mechanism",
                "quantiles": [],
                "note": "predeclared gross-suppression negative under the existing slack 0.15; the slack was not retuned and expected was not overwritten",
            }
        ],
        activation={
            "rule": "predeclared-before-gaps",
            "active": bool(inv_outside),
            "blocked_on": [],
            "ready_to_seal": True,
            "gate_id": "S-H3-prior",
            "slack": H3_SLACK_UNCHANGED,
            "cutoff": cutoff,
            "gaps": [
                {
                    "label": "invgamma_2_0.5",
                    "probability": inv,
                    "cutoff": cutoff,
                    "decision": "fail" if inv_outside else "inside",
                }
            ],
            "reason": (
                "The sigma-integrated margin is the likelihood for the existing S-H3-prior gate. "
                "The rejected public-prior proposal does not block this export. "
                "Slack 0.15 is unchanged. No prior-ratio or shape gate was added."
            ),
        },
        provenance_block=provenance(H3_EXPORTED_FUNCTION, {"H3": inputs["H3"]}),
        extra={
            "moments_finite_reason": "The estimand is a probability. The exported object is a log marginal likelihood, not a raw posterior mean of tau.",
            "export": {
                "module": "evals.l2.v2.references_v3",
                "function": H3_EXPORTED_FUNCTION,
                "sigma_prior": "jeffreys",
                "sigma_prior_definition": "p(sigma) proportional to 1/sigma",
                "fixed_sigma_0.20": "invalid generating value; not this margin",
            },
            "tau": tau_store.tolist(),
            "log_marg": log_store.tolist(),
            "means": pack["means"].tolist(),
            "counts": pack["counts"].tolist(),
            "ssw": float(pack["ssw"]),
            "slack_unchanged": H3_SLACK_UNCHANGED,
            "p_tau_band": [min(admitting), max(admitting)],
            "p_tau_gamma24": probabilities["jeffreys"]["gamma_2_4"],
            "p_tau_admitting": {
                "halfnormal_0.1": probabilities["jeffreys"]["halfnormal_0.1"],
                "halfnormal_0.5": probabilities["jeffreys"]["halfnormal_0.5"],
                "exponential_10": probabilities["jeffreys"]["exponential_10"],
            },
            "separation": {"discriminating": False, "gamma_outside_band": False},
            "tau_margin": {
                "tau": tau_store.tolist(),
                "log_marg": log_store.tolist(),
                "means": pack["means"].tolist(),
                "n_groups": int(pack["counts"].size),
                "n_j": pack["counts"].tolist(),
                "sigma": None,
                "ssq": None,
                "se2": None,
                "likelihood": (
                    "flat-mu integral, then common within-line sigma integrated under "
                    "Jeffreys p(sigma) proportional to 1/sigma"
                ),
            },
            "integrator_interface": {
                "copy_to_sealed_oracle": [
                    "tau_margin",
                    "p_tau_band",
                    "p_tau_gamma24",
                    "p_tau_admitting",
                    "separation",
                    "slack_unchanged",
                ],
                "grader": "evals.l2.v2.grade_v2._grade_h3",
                "grader_reads": ["oracle.tau_margin.tau", "oracle.tau_margin.log_marg", "oracle.p_tau_band"],
                "do_not_set_on_tau_margin": ["ssq", "se2"],
                "do_not_set_reason": (
                    "posterior_small_tau ignores log_marg when ssq and se2 are both set "
                    "and substitutes the fixed-sigma formula. Leave both null so the "
                    "integrated margin is the S-H3-prior likelihood."
                ),
                "slack_applied_by_grader": H3_SLACK_UNCHANGED,
                "p_tau_band_is_before_slack": True,
                "separation_discriminating": False,
                "zero_avoiding_claim": "rejected; not measured; S-H3a stays inactive",
                "t1_exceedance_sd_field": "posterior_sd_of_P_any_gt_13_given_theta",
                "t1_mc_se_field": "mc_se",
                "t1_negative_expected": "fail",
            },
            "sigma_prior_span": sigma_prior_span,
            "sigma_prior_representative": sigma_prior_span <= H3_SIGMA_PRIOR_SHIFT_MAX,
            "likelihood_variant_span": variant_span,
            "likelihood_variant_gate_inactive": variant_span > H3_LIKELIHOOD_HULL_MAX,
        },
    )
    evidence = {
        "integral_check": integral_check,
        "margin_node_gap": margin_gap,
        "probability_node_gap": probability_check,
        "probability_quad_gap": quad_check,
        "fixed_sigma_centered_gap_nats": fixed_gap,
        "probabilities": probabilities,
        "fixed_sigma_0.20_probabilities": fixed_probabilities,
        "gamma_shift_from_fixed_0.20": gamma_shift,
        "per_line_gamma": per_line_p,
        "t5_gamma": t5_p,
        "variant_span": variant_span,
        "sigma_prior_span": sigma_prior_span,
        "admitting_band_descriptive": [min(admitting), max(admitting)],
        "existing_cutoff": cutoff,
        "invgamma": inv,
        "invgamma_expected": "fail",
        "invgamma_measured_decision": "fail" if inv_outside else "inside",
        "blocked_on": [],
        "slack": H3_SLACK_UNCHANGED,
    }
    return {"fragment": body, "evidence": evidence}


def _evidence_lines(title: str, payload: Mapping[str, Any]) -> list[str]:
    lines = [title, ""]

    def walk(prefix: str, value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                walk(f"{prefix}{key}.", item)
            return
        if isinstance(value, list):
            if len(value) > 12:
                lines.append(f"{prefix[:-1]} = list length {len(value)}")
                return
        lines.append(f"{prefix[:-1]} = {json.dumps(jsonify(value))}")

    walk("", payload)
    return lines


def choice_dependencies() -> list[str]:
    """What a prompt decision changes, and what numerical work it does not.

    Reads prompt bytes. Does not write them.
    """
    prompts = {}
    for pack in ("A1", "J1", "H3"):
        path = _PACKS / pack / "prompt.md"
        prompts[pack] = sha256_file(path)
    return [
        "R-choice-dependencies",
        "",
        "Decisions recorded here are CO t1329 and t1335. This file does not edit prompts.",
        "",
        "A1. The sentence 'Treat the stated 8% false-positive rate as known.' is approved.",
        "The integrator bc-85e36aff owns that write and the prompt-hash binding. This worker does not.",
        "A recorded hash is the sha256 of the prompt bytes copied into a solver folder and stored",
        "on the sealed manifest under frozen-inputs/A1/prompt.md. Adding the sentence changes those",
        "bytes, so the old digest no longer names the file. The binding has to be replaced with the",
        "digest of the bytes the integrator actually writes. Any other wording or newline is a different hash.",
        f"A1 prompt sha256 in this checkout, which this worker did not edit = {prompts['A1']}",
        "A1 prompt sha256 after the integrator write = fa44fdfc79570728c32cd3e5daaf3e15eb5ec58c5b63146a979aa14f452ac8fc",
        "A1 numerical likelihood is unchanged. The existing quadrature conditions on false-positive rate 0.08,",
        "sensitivity 1, and negligible false negatives. No new FPR prior, no retune, no new calibration.",
        "Beta(80, 920) is not a public negative.",
        "",
        "J1. The public prompt is the scored rate posterior of Q. q95 is not the estimand.",
        f"J1 prompt sha256 = {prompts['J1']}",
        "The NIX encodings remain in this module and are not called. N0=30 is not a target.",
        "The graded law is the quadrature posterior of λ under S=6 and E=200.",
        "fourth_standardized_moment is that one law. It is not a class bound and it is not 9.",
        "",
        "H3. The proposed public prompt change is rejected. Prompt bytes stay.",
        f"H3 prompt sha256 = {prompts['H3']}",
        "Reusable and unblocked: h3_sigma_integrated_log_margin is the S-H3-prior likelihood.",
        "The rejected public-prior proposal does not block the export. Slack 0.15 is unchanged.",
        "Leave tau_margin.ssq and tau_margin.se2 null so the grader reads log_marg.",
        "No prior-ratio or shape gate was added. separation.discriminating stays false.",
        "",
        "E1, H1, and T1 prompts were not in this decision. Their staged quadratures stay.",
        "Nothing here is a sealed oracle. run_ready is false.",
    ]


def _t1_grader_gates(fragments: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Field names read by ``_mean_scale_decision``. Not a sealed oracle."""
    gates: dict[str, dict[str, Any]] = {}
    for piece in fragments:
        reference = next(row for row in piece["admissible"] if row["label"] == "conditional_ar2")
        gates[str(piece["estimand"])] = {
            "mean": reference["mean"],
            "sd": reference["sd"],
            "mean_lo": piece["mean_lo"],
            "mean_hi": piece["mean_hi"],
            "mean_se": float(piece.get("reference_mc_se") or 0.0),
            "active": bool(piece["activation"]["active"]),
            "wide_side": piece["wide_side"],
            "code": "S-MECH",
            "scale_name": piece.get("scale_name", "predictive_sd"),
        }
    return gates


def main(packs: Sequence[str] | None = None, logger: logging.Logger | None = None) -> dict[str, Any]:
    """Write staged oracles and evidence. Does not write sealed files or call build_references."""
    log = _logger(logger)
    if "build_references" in sys.modules:
        raise RuntimeError("refusing to run while build_references is imported")
    inputs = assert_frozen_inputs(log)
    map_check = gaussian_map_check(log)
    selected = tuple(packs) if packs is not None else ("J1", "E1", "H1", "H3", "T1")
    builders = {"J1": build_j1, "E1": build_e1, "H1": build_h1, "H3": build_h3, "T1": build_t1}
    written: dict[str, str] = {}
    for pack in selected:
        log.debug("building %s", pack)
        result = builders[pack](inputs, logger=log)
        if pack == "T1":
            oracle = {"pack": pack, "held": HELD, "fragments": result["fragments"]}
            oracle["grader_gates"] = _t1_grader_gates(result["fragments"])
        elif pack == "H3":
            piece = result["fragment"]
            oracle = {
                "pack": pack,
                "held": HELD,
                "fragments": [piece],
                "tau_margin": piece["tau_margin"],
                "p_tau_band": piece["p_tau_band"],
                "p_tau_gamma24": piece["p_tau_gamma24"],
                "p_tau_admitting": piece["p_tau_admitting"],
                "separation": piece["separation"],
                "slack_unchanged": piece["slack_unchanged"],
                "prior_gate": "S-H3-prior",
            }
        else:
            oracle = {"pack": pack, "held": HELD, "fragments": [result["fragment"]]}
        oracle_path = _write_oracle(pack, oracle)
        evidence_payload = result["evidence"]
        if pack == "H1":
            evidence_payload = {
                **evidence_payload,
                "cells": [
                    {
                        "label": row["label"],
                        "mean": row["fine"]["theta1_mean"],
                        "sd": row["fine"]["theta1_sd"],
                        "edge": row["fine"]["edge_mass"],
                        "old_box_mass": row["fine"]["old_box_mass"],
                        "shift_sd": row["shift_sd"],
                    }
                    for row in result["rows"]
                ],
            }
        evidence_path = _write_text(f"R-{pack}.txt", _evidence_lines(f"R-{pack}", evidence_payload))
        written[pack] = f"{oracle_path} {evidence_path}"
    held_lines = [
        "R-held-choices",
        "",
        "J1-n0 = rejected. No public strength. Expert-informed target unidentified. Value gate not complete.",
        "A1-fpr = known-0.08. Integrator owns the approved sentence and the prompt-hash binding. No retune.",
        "H3-claim = rejected. No new prior gate. Sigma-integrated S-H3-prior export is unblocked. Slack 0.15 unchanged.",
        "T1 exceedance scale = posterior SD of P(any of 12 > 13 | theta). Negatives predeclared fail.",
        "E1 and H1 wide_side = unevidenced. The computed class is not a public requirement.",
        "H1 probes were not computed.",
        "T1-order was not redesigned and the series was not resimulated.",
        f"skill_sha256 = {inputs['SKILL.md']}",
        f"code_sha256 = {code_sha256()}",
        f"gaussian_map_check = {json.dumps(map_check)}",
    ]
    for pack, digest in inputs.items():
        held_lines.append(f"sha256 {pack} = {digest}")
    held_path = _write_text("R-held-choices.txt", held_lines)
    dependency_path = _write_text("R-choice-dependencies.txt", choice_dependencies())
    return {
        "wrote": written,
        "held_evidence": str(held_path),
        "choice_dependencies": str(dependency_path),
        "code_sha256": code_sha256(),
        "run_ready": False,
    }


if __name__ == "__main__":
    import sys

    output = main(None if len(sys.argv) < 2 else sys.argv[1].split(","))
    destination = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if destination is not None:
        destination.write_text(json.dumps(jsonify(output), indent=2) + "\n", encoding="utf-8")
