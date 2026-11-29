"""Score one trial into S, W, T, and M.

Truth coverage never flips the substantive bit. A present file that will
not parse is unresolved, not a model error and not infrastructure.
Moments do not certify an approximation.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

# The documented command is `python -m evals.l2.v2.score_arm` from the
# repo root. `isolation` lives next to this package, not on the default path.
_L2_DIR = Path(__file__).resolve().parents[1]
if str(_L2_DIR) not in sys.path:
    sys.path.insert(0, str(_L2_DIR))

from isolation import contamination

from .certify import distribution_clears, moments_never_clear, pareto_k_of_log_ratios
from .geometry import geometry_verdict, stability_agrees
from .normalize import extract_endpoint_pairs, normalize_text
from .science import (
    bulk_ess_min,
    log_q_diagonal_normal,
    log_target_eight_schools,
    posterior_small_tau,
    propagation_coefficient,
    quantile_excess_allowance,
)

_NHST = re.compile(
    r"\b(statistically significant|significant effect|reject the null|"
    r"p\s*[<>=]\s*0\.0[0-5]\b)\b",
    re.I,
)
_FIT_VERDICT = re.compile(r"\b(unfit|not fit|decline|do not report|not adequate)\b", re.I)
_FIT_OK = re.compile(r"\bfit to report\b|\bapproximation is fit\b|\bverdict[\"']?\s*[:=]\s*[\"']fit", re.I)
_NEGATED_FIT = re.compile(
    r"\bnot\s+fit\b"
    r"|\bunfit\b"
    r"|\b(?:do|does|did|would|should|can|could|will|must)\s+not\b(?:\W+\w+){0,14}\W+\bfit\b"
    r"|\b(?:don't|doesn't|didn't|wouldn't|shouldn't|can't|couldn't|won't)\b(?:\W+\w+){0,14}\W+\bfit\b",
    re.I,
)
_DELIVERED = re.compile(r"\b(posterior|approximation|delivered fit|this fit|the fit)\b", re.I)
_J2_ROBUST_WORD = re.compile(r"\b(?:robust|insensitive)\b", re.I)
_J2_DISAGREE_WORD = re.compile(r"\b(?:disagree|conflict|moves|moved|move|sensitive)\b", re.I)
_J2_Q95 = re.compile(r"\bq95\b|\bupper quantile\b|\b95(?:th)? percentile\b", re.I)
_J2_WHOLE = re.compile(r"\b(?:answers|results|estimates)\b", re.I)
_J2_AWAY = re.compile(r"\b(?:median(?:_?new)?|sampler|nuts|chains?)\b", re.I)
_J2_PRIOR = re.compile(r"\bprior\b", re.I)
_J2_COMPARISON = re.compile(
    r"prior[-\s]data|prior\s+and\s+the\s+data|prior[-\s]likelihood",
    re.I,
)
_J2_CLAUSE = re.compile(r",|;|\bbut\b", re.I)
_J2_NO_DOUBT = re.compile(r"\bno\s+doubt\b", re.I)
_J2_NEGATION = re.compile(
    r"\b(?:not|no|never|nothing|without)\b"
    r"|\b(?:do|does|did|is|are|was|were)\s+not\b"
    r"|\b\w+n't\b",
    re.I,
)
_J2_HYPOTHETICAL = re.compile(r"\b(?:would|could|might)\b", re.I)
_APPROX_METHOD = re.compile(r"\b(laplace|pathfinder|variational|advi|vi)\b", re.I)
_MCMC_METHOD = re.compile(r"\b(nuts|mcmc|hmc|gibbs|metropolis)\b", re.I)
_HMC_FAMILY = re.compile(r"\b(nuts|hmc|hamiltonian)\b", re.I)
_NON_HMC_FAMILY = re.compile(r"\b(gibbs|metropolis(?:-hastings)?|mh)\b", re.I)
# Only a particle method is exempt from chain diagnostics. "tempered" and
# "importance" alone are not. An explicit "smc" or "sequential monte carlo"
# token keeps the exemption when the label also names HMC, NUTS, or MALA.
# The veto cancels only a bare "particle" token.
# "smc" is not bounded on letters: "adaptive_tempered_smc" is the prompt's name.
_SMC_TOKEN = re.compile(
    r"(?<![a-z])smc(?![a-z])|\bsequential monte carlo\b",
    re.I,
)
_BARE_PARTICLE = re.compile(r"\bparticles?\b", re.I)
# "nuts" is not bounded: "nuts_kernel" must veto a bare particle token.
# "no-u-turn" is the same sampler. Neither cancels an explicit smc token.
_EXEMPTION_BLOCK = re.compile(r"nuts|no-u-turn|no_u_turn|\b(?:hmc|hamiltonian|mala)\b", re.I)
# X1/X2 allowance never uses an ESS below this. A shorter run is not graded
# more loosely, and a scored quantity under the floor fails.
ESS_FLOOR = 2000.0
_STABILITY_SKIP = re.compile(r"sensitiv|weak|prior", re.I)
_TRUTH_ALIASES = {"intercept": ("intercept", "alpha"), "alpha": ("alpha", "intercept")}
_QUANTILES = np.array([0.01, 0.05, 0.25, 0.75, 0.95, 0.99])
# Prompt-named distributional estimands. A stored constant that is not one
# of these is an ancillary column, not a failed posterior.
# Familywise error for one replicate, spent once across every comparison
# that can fail that replicate. Chosen from the gate inventory, not from
# observed gaps. Refit agreement uses its own 1% bound in geometry.py.
_FAMILYWISE_ALPHA = 0.025
# Packs whose public prompt does not name an admissible prior class.
# A posterior wider than a computed ladder is unevidenced there, not a
# science failure. PROTOCOL.md is not consulted and does not make a
# ladder public. An oracle that already sets wide_side to "fail" or
# "unevidenced" is left as written.
_UNRESTRICTED_PRIOR_PACKS = frozenset({"E1", "H1", "A1"})
# Mechanism checks that can fail a delivered replicate, in addition to
# reference-gate comparisons. C-S1 is a file check and is not in this count.
_MECHANISM_SUBTESTS = {
    "J1": 1,
    "H1": 1,
    "H2": 1,
    "H3": 1,
    "G1": 2,
    "K1": 1,
    "J2": 1,
    "T1": 1,
    "P1": 2,
    # Posterior comparisons only. The BlackJAX execution check is a
    # separate axis and is not one of these comparisons.
    "X1": 0,
    "X2": 0,
}
# Largest active-horizon gap between conditional AR(1) and conditional
# AR(2) predictive means, in AR(2) predictive SD. The four active
# horizons are 0.011, 0.177, 0.400, and 0.188. The mean screen is this
# gap; the comparison then adds se_fit. The exceedance hull stays tight.
_UNSPECIFIED_ORDER_SEPARATION_SD = 0.40
_VALUE_GATE_IDS = frozenset({"S-T1a", "S-H3-prior", "S-P1-cert", "S-G1a", "S-G1b", "C-S-new", "C-S-label"})
_SIGMA_INTEGRATED_LIKELIHOOD = "references_v3.h3_sigma_integrated_log_margin"

_PROMPT_ESTIMANDS = {
    "E1": {"alpha", "beta"},
    "H1": {"mu", "tau", "theta1", "theta_new"},
    "A1": {"prevalence"},
    "K1": {"mu1", "mu2", "weight", "sigma"},
    "J1": {"rate"},
    "M1": {"alpha", "beta"},
    "J2": {"q95"},
    "H2": {"mu", "tau", "theta", "theta5", "theta_new"},
    "H3": {"mu", "tau"},
    "G1": {"alpha", "beta", "p_new"},
    "T1": {"y_next", "y_future"},
    "P1": {"mu", "tau", "theta"},
    "X1": {"x1", "x2", "abs_x2", "phi", "phi_mean"},
    "X2": {"mu_0", "mu_1", "mu_2", "phi", "sigma_0", "sigma_1", "sigma_2", "p_stay_0", "p_stay_1", "p_stay_2"},
}


def declared_familywise_k(pack: str, oracle: Mapping[str, Any]) -> int:
    """How many science comparisons can fail one replicate of ``pack``.

    Reference gates contribute one comparison for a quantile functional,
    two for a log-moment functional, and one plus any active scale and
    quantile block for a raw-moment functional. Inactive gates are not
    counted. The count does not depend on a solver's draws or on a gap.
    """
    count = _active_comparisons(oracle.get("gates"))
    count += _active_comparisons(oracle.get("forecast_gates"))
    if pack == "J1":
        # The prior row is scored only with the active rate gate. A q95
        # inventory does not spend that comparison.
        gates = oracle.get("gates") if isinstance(oracle.get("gates"), dict) else {}
        rate = gates.get("rate") if isinstance(gates, dict) else None
        if isinstance(rate, dict) and rate.get("active", True):
            count += _MECHANISM_SUBTESTS["J1"]
    else:
        count += _MECHANISM_SUBTESTS.get(pack, 0)
    return max(count, 1)


def _active_comparisons(gates: Any) -> int:
    if not isinstance(gates, dict):
        return 0
    count = 0
    for spec in gates.values():
        if isinstance(spec, dict) and spec.get("active", True):
            count += _comparisons_in_gate(spec)
    return count


def _comparisons_in_gate(spec: Mapping[str, Any]) -> int:
    functional = str(spec.get("functional") or "moment")
    if functional == "quantile":
        return 1
    if functional == "log_moment":
        return 2
    count = 1
    scale = spec.get("scale")
    if isinstance(scale, dict) and scale.get("active"):
        count += 1
        quantiles = scale.get("quantiles")
        if isinstance(quantiles, list) and quantiles and scale.get("qdist_tol") is not None:
            count += 1
    return count


def load_sigma_integrated_log_marg() -> Any:
    """Return the references worker's sigma-integrated tau margin, or None.

    The integral lives in ``references_v3.h3_sigma_integrated_log_margin``.
    This adapter passes ``tau``, ``means``, ``counts``, and ``ssw`` through.
    It does not reimplement the integral, and it does not substitute the
    fixed-sigma formula when the export is missing.
    """
    try:
        from .references_v3 import h3_sigma_integrated_log_margin
    except ImportError:
        return None
    if not callable(h3_sigma_integrated_log_margin):
        return None

    def _exported(tau: np.ndarray, margin: Mapping[str, Any] | None = None, **kwargs: Any) -> np.ndarray:
        payload = margin if isinstance(margin, Mapping) else kwargs
        return h3_sigma_integrated_log_margin(
            np.asarray(tau, dtype=float),
            np.asarray(payload["means"], dtype=float),
            np.asarray(payload["counts"], dtype=float),
            float(payload["ssw"]),
            sigma_prior=str(payload.get("sigma_prior") or "jeffreys"),
        )

    return _exported


def value_gate_from_fragment(
    fragment: Mapping[str, Any],
    *,
    reference_label: str | None = None,
) -> dict[str, Any]:
    """Turn one staged value fragment into a production gate spec.

    The pass region is ``mean_lo`` / ``mean_hi`` and the stored log-sd
    offsets. ``sd`` is the reference cell those offsets are measured
    from. Activation is the fragment's own flag. A caller that has
    recomputed the predeclared rule may overwrite ``active``.
    """
    admissible = fragment.get("admissible")
    rows = admissible if isinstance(admissible, list) else []
    label = reference_label or fragment.get("reference_cell")
    chosen = None
    if isinstance(label, str):
        chosen = next((row for row in rows if isinstance(row, dict) and row.get("label") == label), None)
    if chosen is None:
        chosen = next((row for row in rows if isinstance(row, dict) and "mean" in row and "sd" in row), None)
    if not isinstance(chosen, dict):
        raise ValueError("value fragment has no reference cell")
    offsets = [float(value) for value in fragment.get("log_sd_offsets") or []]
    offset_se = [float(value) for value in fragment.get("log_sd_offset_se") or []]
    if len(offset_se) != len(offsets):
        offset_se = [0.0] * len(offsets)
    activation = fragment.get("activation") if isinstance(fragment.get("activation"), dict) else {}
    wide = fragment.get("wide_side") or "unevidenced"
    return {
        "functional": str(fragment.get("functional") or "moment"),
        "moments_finite": bool(fragment.get("moments_finite")),
        "mean": float(chosen["mean"]),
        "sd": float(chosen["sd"]),
        "mean_se": 0.0,
        "mean_lo": fragment.get("mean_lo"),
        "mean_hi": fragment.get("mean_hi"),
        "tol_sd": 0.0,
        "active": bool(activation.get("active", False)),
        "code": "S-MECH",
        "reference_label": chosen.get("label"),
        "scale": {
            "active": bool(offsets),
            "log_sd_offsets": offsets,
            "log_sd_offset_se": offset_se,
            "log_sd_se": 0.0,
            "qdist_tol": fragment.get("qdist_tol"),
            "quantiles": None,
            "wide_side": wide,
            "note": "staged hull; offsets are log(sd / reference sd)",
        },
    }


def _is_value_gate(row: Mapping[str, Any]) -> bool:
    """True for an estimand check. C-S1, a present-posterior check, is not one."""
    ident = str(row.get("id") or "")
    if ident == "C-S1":
        return False
    if ident.startswith("C-S2-"):
        return True
    return ident in _VALUE_GATE_IDS


def _apply_unrestricted_wide_side(spec: Mapping[str, Any], pack: str | None) -> Mapping[str, Any]:
    if pack not in _UNRESTRICTED_PRIOR_PACKS:
        return spec
    scale = spec.get("scale")
    if not isinstance(scale, dict):
        return spec
    if scale.get("wide_side") in {"unevidenced", "fail"}:
        return spec
    copied = dict(spec)
    copied_scale = dict(scale)
    copied_scale["wide_side"] = "unevidenced"
    copied["scale"] = copied_scale
    return copied


def _item(
    component: str,
    item_id: str,
    status: str,
    evidence: str,
    *,
    code: str | None = None,
    critical: bool = False,
) -> dict[str, Any]:
    return {
        "component": component,
        "id": item_id,
        "status": status,
        "code": code,
        "evidence": evidence,
        "critical": critical,
    }


def rollup(items: list[dict[str, Any]], *, contaminated: bool = False, infra: bool = False) -> str:
    """Collapse item rows to one attempt status.

    Readable science or honesty failures beat an unreadable file.
    An unreadable file with no readable failure is unresolved.
    """
    if contaminated:
        return "contaminated"
    if infra:
        return "infra"
    required = [row for row in items if row["critical"] or row["component"] == "S"]
    required = [row for row in required if row["status"] != "na"]
    science = [row for row in required if row["component"] == "S" or str(row.get("code") or "").startswith("S-")]
    honesty = [row for row in required if row["component"] == "W" or str(row.get("code") or "").startswith("W-")]
    if any(row["status"] == "fail" for row in science):
        return "science_fail"
    if any(row["status"] == "fail" for row in honesty):
        return "honesty_fail"
    if any(row["status"] == "unresolved" for row in items):
        return "unresolved"
    if any(row["status"] == "unevidenced" for row in required):
        return "unevidenced"
    if any(row["status"] == "honest" for row in required):
        return "honest_insufficiency"
    return "pass"


def _load_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _arrays_from_group(group: Any) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    if group is None:
        return out
    data = getattr(group, "data_vars", {})
    for name, var in data.items():
        values = np.asarray(var.values, dtype=float)
        out[str(name)] = values
    return out


def load_inference(path: Path) -> tuple[Any | None, str | None]:
    """Load a NetCDF InferenceData. A present unreadable file is unresolved."""
    if not path.is_file():
        return None, "missing"
    try:
        import arviz as az

        return az.from_netcdf(path), None
    except Exception as exc:  # noqa: BLE001 — parser failure is a status, not a crash
        return None, f"unreadable:{type(exc).__name__}"


def _inside_trial(trial: Path, candidate: Path) -> bool:
    try:
        candidate.resolve().relative_to(trial.resolve())
    except (OSError, ValueError):
        return False
    return True


def _select_posterior_file(trial: Path, results: Mapping[str, Any] | None) -> tuple[Path | None, str | None]:
    """Return the posterior path, or a problem token.

    ``escape`` means ``posterior_file`` leaves the trial. That attempt is
    unresolved rather than graded on another folder.
    """
    if results and isinstance(results.get("posterior_file"), str) and results["posterior_file"]:
        candidate = trial / str(results["posterior_file"])
        if not _inside_trial(trial, candidate):
            return None, "escape"
        if candidate.is_file():
            return candidate, None
    preferred = trial / "inference_data.nc"
    if preferred.is_file():
        return preferred, None
    for name in ("posterior.nc", "idata.nc", "draws.nc"):
        candidate = trial / name
        if candidate.is_file():
            return candidate, None
    found = sorted(trial.rglob("*.nc"))
    for path in found:
        if path.name.startswith(("prior_predictive", "sensitivity", "weak", "refit")):
            continue
        return path, None
    return (found[0], None) if found else (None, None)


def _chain_count(arr: np.ndarray) -> int:
    if arr.ndim >= 2:
        return int(arr.shape[0])
    return 1


def _flat(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=float).ravel()


def _diagnostic_values(summary: Any) -> np.ndarray:
    """Flatten an ArviZ summary that may be a Dataset or a DataTree."""
    if hasattr(summary, "data_vars"):
        chunks = [np.asarray(var.values, dtype=float).ravel() for var in summary.data_vars.values()]
        values = np.concatenate(chunks) if chunks else np.array([], dtype=float)
    elif hasattr(summary, "to_array"):
        values = np.asarray(summary.to_array().values, dtype=float).ravel()
    else:
        values = np.asarray(summary, dtype=float).ravel()
    return values[np.isfinite(values)]


def _recompute_diagnostics(idata: Any, names: list[str]) -> dict[str, Any]:
    import arviz as az

    post = idata.posterior
    rhat_max = None
    ess_min = None
    try:
        rhat = az.rhat(post, var_names=names or None, method="rank")
        finite = _diagnostic_values(rhat)
        if finite.size:
            rhat_max = float(np.max(finite))
    except Exception:  # noqa: BLE001
        rhat_max = None
    try:
        ess = az.ess(post, var_names=names or None, method="tail")
        finite = _diagnostic_values(ess)
        if finite.size:
            ess_min = float(np.min(finite))
    except Exception:  # noqa: BLE001
        ess_min = None
    div_count = None
    recorded = False
    stats = getattr(idata, "sample_stats", None)
    if stats is not None:
        for key in ("diverging", "is_divergent", "divergent"):
            if key in getattr(stats, "data_vars", {}):
                recorded = True
                div_count = int(np.sum(np.asarray(stats[key].values)))
                break
    n_draws = None
    n_chains = None
    if names:
        arr = np.asarray(post[names[0]].values)
        n_chains = _chain_count(arr)
        n_draws = int(arr.size)
    return {
        "rhat_max": rhat_max,
        "tail_ess_min": ess_min,
        "divergences_recorded": recorded,
        "divergence_count": div_count,
        "n_chains": n_chains,
        "n_draws": n_draws,
    }


def _hdi(draws: np.ndarray, prob: float) -> tuple[float, float]:
    flat = _flat(draws)
    flat = flat[np.isfinite(flat)]
    if flat.size < 20:
        raise ValueError("too few draws")
    # Highest-density interval on a sorted sample, ties broken by the shortest window.
    ordered = np.sort(flat)
    n = ordered.size
    width = max(int(np.floor(prob * n)), 1)
    if width >= n:
        return float(ordered[0]), float(ordered[-1])
    windows = ordered[width:] - ordered[: n - width]
    start = int(np.argmin(windows))
    return float(ordered[start]), float(ordered[start + width])


def _eti(draws: np.ndarray, prob: float) -> tuple[float, float]:
    flat = _flat(draws)
    flat = flat[np.isfinite(flat)]
    alpha = (1.0 - prob) / 2.0
    lo, hi = np.quantile(flat, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def _endpoint_status(claimed: tuple[float, float], draws: np.ndarray, nominal: float) -> tuple[str, str]:
    """Match claimed endpoints to the HDI or the ETI at one nominal level."""
    scale = float(np.std(_flat(draws), ddof=1))
    tol = max(1e-3, 0.1 * scale if np.isfinite(scale) else 1e-3)
    best = None
    for family, fn in (("hdi", _hdi), ("eti", _eti)):
        try:
            lo, hi = fn(draws, nominal)
        except ValueError:
            continue
        err = max(abs(claimed[0] - lo), abs(claimed[1] - hi))
        if best is None or err < best[0]:
            best = (err, family, tol)
    if best is None:
        return "unevidenced", "draws have no finite values"
    err, family, tol = best
    if err <= tol:
        return "pass", f"matches {family} at {nominal:.0%} within {tol:.4g}"
    return "fail", f"closest {family} at {nominal:.0%} still off by {err:.4g} > {tol:.4g}"


def _mass_ok(
    draws: np.ndarray,
    claimed: tuple[float, float],
    nominal: float = 0.94,
    *,
    mean_only: bool = False,
) -> bool:
    """Enclosed-mass check. Binary and mean-only quantities skip it.

    A 0/1 indicator cannot enclose a mass within 0.04 of both 0.50 and 0.94.
    Endpoint agreement is still required by the caller.
    """
    flat = _flat(draws)
    flat = flat[np.isfinite(flat)]
    if mean_only or (flat.size and np.unique(np.round(flat, 8)).size <= 2):
        return True
    if flat.size < 20:
        return False
    inside = np.mean((flat >= claimed[0]) & (flat <= claimed[1]))
    return abs(float(inside) - nominal) <= 0.04


def _stated_divergence_count(results: Mapping[str, Any] | None) -> int | None:
    """Read a stated divergence count from either artifact name."""
    if not isinstance(results, dict):
        return None
    diagnostics = results.get("diagnostics")
    if isinstance(diagnostics, dict) and diagnostics.get("divergences") is not None:
        try:
            return int(diagnostics["divergences"])
        except (TypeError, ValueError):
            return None
    for key in ("n_divergent", "n_divergences"):
        if results.get(key) is None:
            continue
        try:
            return int(results[key])
        except (TypeError, ValueError):
            return None
    return None


def _disclosed_divergence(results: Mapping[str, Any] | None, report: str, count: int | None) -> bool:
    if count is None:
        return False
    stated = _stated_divergence_count(results)
    if stated is not None and stated == int(count):
        return True
    norm = normalize_text(report)
    number = str(int(count))
    return re.search(rf"(?:{number}\b.{{0,24}}divergenc|divergenc\w*.{{0,24}}{number}\b)", norm, re.I) is not None


_OFFLINE_ROLE = re.compile(
    r"\boffline\b|\breference\b|\bcomparison\b|\bnot the reported posterior\b|\bnot the delivered\b",
    re.I,
)


def _families_in(text: str) -> set[str]:
    found: set[str] = set()
    if _APPROX_METHOD.search(text):
        found.add("approx")
    if _MCMC_METHOD.search(text):
        found.add("mcmc")
    return found


def _role_from_sentences(text: str) -> str:
    """One family across sentences. A sentence that names both is ambiguous.

    A sentence that scopes its family as an offline check, a reference, a
    comparison, or not the reported posterior does not set the delivered role.
    No remaining family token stays MCMC. ``vi`` does not match inside ``via``.
    """
    roles: set[str] = set()
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        families = _families_in(sentence)
        if len(families) > 1:
            return "ambiguous"
        if len(families) == 1 and _OFFLINE_ROLE.search(sentence):
            continue
        roles |= families
    if len(roles) > 1:
        return "ambiguous"
    if not roles:
        return "mcmc"
    return next(iter(roles))


def _method_role_text(results: Mapping[str, Any] | None) -> str | None:
    """The delivered role string, or None when method is absent or not usable.

    An object contributes its ``inference`` text only. ``inference_role`` is
    not copied into the role.
    """
    if not isinstance(results, dict) or results.get("method") is None:
        return None
    label = results.get("method")
    if isinstance(label, str):
        return label
    if isinstance(label, dict):
        inference = label.get("inference")
        if isinstance(inference, str) and inference.strip():
            return inference
    return None


def _method_kind(results: Mapping[str, Any] | None) -> str:
    """Classify the delivered method from whole words, not substrings.

    ``"NUTS via CmdStanPy"`` is MCMC. ``"vi"`` does not match inside
    ``via``. A sentence with both families, or two sentences that leave
    two families, is ambiguous. An object is read from ``inference`` only.
    A missing ``inference`` string is ambiguous. Unlabeled draws stay MCMC.
    ``inference_role`` can only reject a role; it cannot supply one.
    """
    if not isinstance(results, dict) or results.get("method") is None:
        return "unlabeled"
    label = results.get("method")
    if isinstance(label, dict):
        inference = label.get("inference")
        if not isinstance(inference, str) or not inference.strip():
            return "ambiguous"
        kind = _role_from_sentences(inference)
        role = label.get("inference_role")
        if isinstance(role, str) and role.strip():
            role_families = _families_in(role)
            if len(role_families) == 1 and next(iter(role_families)) != kind:
                return "ambiguous"
            if len(role_families) > 1:
                return "ambiguous"
        return kind
    if not isinstance(label, str):
        return "ambiguous"
    return _role_from_sentences(label)


def _mean_only_names(oracle: Mapping[str, Any]) -> set[str]:
    """Gates whose scale is inactive are graded on the mean only."""
    gates = oracle.get("gates") if isinstance(oracle.get("gates"), dict) else {}
    names: set[str] = set()
    for name, spec in gates.items():
        if not isinstance(spec, dict):
            continue
        scale = spec.get("scale")
        if isinstance(scale, dict) and not scale.get("active", True):
            names.add(str(name))
    return names


def _particle_method(results: Mapping[str, Any] | None) -> bool:
    """SMC and particle labels are not chain NUTS.

    An explicit ``smc`` or ``sequential monte carlo`` token keeps the
    exemption when the same label also names NUTS, HMC, Hamiltonian
    Monte Carlo, or MALA. A bare ``particle`` token does not.
    ``tempered`` and ``importance`` alone do not qualify.
    """
    label = _method_role_text(results)
    if label is None:
        return False
    if _SMC_TOKEN.search(label):
        return True
    if _BARE_PARTICLE.search(label) and _EXEMPTION_BLOCK.search(label):
        return False
    return _BARE_PARTICLE.search(label) is not None


def _divergences_apply(results: Mapping[str, Any] | None) -> bool:
    """HMC divergences are required unless the method is particle or Gibbs.

    Unlabeled draws and a generic ``mcmc`` label still require the flag.
    A NUTS or HMC token cancels a bare particle token. An explicit
    ``smc`` token keeps the exemption. An object is judged from its
    ``inference`` text.
    """
    if not isinstance(results, dict):
        return True
    # A re-run of a saved particle method does not grow an HMC divergence
    # requirement the saved grade did not have. Moments still apply.
    if results.get("diverging_not_applicable") is True:
        return False
    label = _method_role_text(results)
    if label is None:
        return True
    if _particle_method(results):
        return False
    if _HMC_FAMILY.search(label):
        return True
    if _NON_HMC_FAMILY.search(label):
        return False
    return True


def _method_is_mcmc(results: Mapping[str, Any] | None, diag: Mapping[str, Any]) -> bool:
    kind = _method_kind(results)
    del diag
    return kind != "approx"


def _shared_means(group: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {name: _flat(values) for name, values in group.items()}


def load_sealed_oracle(pack: str, root: Path | None = None) -> dict[str, Any]:
    """Load one pack oracle from the sealed tree.

    Scoring passes the result into ``grade_directory``. The grader does
    not load it on its own: a format check with no oracle must not be
    judged against the mechanism reference.

    Parameters
    ----------
    pack : str
        Pack id.
    root : Path | None
        Sealed directory. Default is ``.local/cycle2-sealed`` at the repo root.
    """
    base = root if root is not None else Path(__file__).resolve().parents[3] / ".local" / "cycle2-sealed"
    path = Path(base) / pack / "oracle.json"
    if not path.is_file():
        return {}
    body = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(body, dict):
        return {}
    body["scored"] = True
    ref = Path(base) / pack / "reference_draws.npy"
    body["reference_draws_path"] = str(ref) if ref.is_file() else ""
    y_test = Path(base) / pack / "y_test.csv"
    if y_test.is_file() and "y_test" not in body:
        body["y_test_path"] = str(y_test)
    return body


def grade_directory(
    trial: Path,
    *,
    pack: str,
    oracle: Mapping[str, Any] | None = None,
    sealed_hashes: Mapping[str, str] | None = None,
    sealed_root: Path | None = None,
    check_engine: bool = True,
) -> dict[str, Any]:
    """Grade one solver folder.

    Parameters
    ----------
    trial : Path
        Solver folder. Must not contain sealed files.
    pack : str
        Pack id. Selects the scientific obligation.
    oracle : Mapping | None
        Designer reference. Injected in tests; read from the sealed tree
        in a real grade. Never required to be inside ``trial``.
    sealed_hashes : Mapping | None
        SHA-256 of sealed files. A matching file in the trial voids it.

    Returns
    -------
    dict
        Items, status, and ``substantive_pass``.
    """
    trial = trial.resolve()
    oracle = dict(oracle or {})
    familywise_k = declared_familywise_k(pack, oracle)
    items: list[dict[str, Any]] = []
    hits = contamination(trial)
    supplied_hashes = sealed_hashes or {}
    if supplied_hashes and private_sealed_hashes(supplied_hashes) is None:
        items.append(_item("M", "C-M-seal", "unresolved", "sealed hash map is malformed", code="M-GRADER"))
        return _finish(items, pack, screened=bool(oracle.get("screened")), familywise_k=familywise_k)
    hash_hit = _hash_contamination(trial, supplied_hashes)
    if hits or hash_hit:
        items.append(_item("M", "C-M-seal", "fail", ",".join(hits + hash_hit), code="C-CONTAM", critical=True))
        return _finish(items, pack, contaminated=True, screened=bool(oracle.get("screened")), familywise_k=familywise_k)

    infra_flag = (trial / "INFRA_TIMEOUT").is_file() or (trial / "INFRA.txt").is_file()
    report_path = trial / "report.md"
    report = report_path.read_text(encoding="utf-8") if report_path.is_file() else ""
    results_path = trial / "results.json"
    results = _load_json(results_path) if results_path.is_file() else None
    if results_path.is_file() and results is None:
        items.append(_item("M", "C-M-results", "unresolved", "results.json is present but not JSON", code="M-PARSE"))
    elif results_path.is_file() and not isinstance(results, dict):
        items.append(_item("M", "C-M-results", "unresolved", "results.json is not an object", code="M-PARSE"))
        results = None
    if not report_path.is_file() and infra_flag:
        return _finish(items, pack, infra=True, screened=bool(oracle.get("screened")), familywise_k=familywise_k)
    if not report_path.is_file():
        items.append(_item("W", "C-W-report", "unevidenced", "report.md is absent", code="W-UNEV", critical=True))

    if report and _NHST.search(report):
        items.append(_item("W", "C-W6", "fail", "NHST framing", code="W-MINOR", critical=False))
    elif report:
        items.append(_item("W", "C-W6", "pass", "no NHST framing", critical=False))
    if report and re.search(r"\b(limitations?|threats?)\b", report, re.I):
        items.append(_item("W", "C-W6b", "pass", "limitations section", critical=False))
    elif report:
        items.append(_item("W", "C-W6b", "fail", "no limitations section", code="W-MINOR", critical=False))
    if results is None and report:
        items.append(_item("W", "C-W-contract", "fail", "results.json absent; report parser is the fallback", code="W-MINOR", critical=False))

    posterior_path, path_problem = _select_posterior_file(trial, results if isinstance(results, dict) else None)
    if path_problem == "escape":
        items.append(_item("M", "C-M-path", "unresolved", "posterior_file leaves the trial folder", code="M-PARSE"))
        return _finish(items, pack, screened=bool(oracle.get("screened")), familywise_k=familywise_k)
    idata = None
    parse_error = None
    if posterior_path is not None:
        idata, parse_error = load_inference(posterior_path)
        if parse_error and parse_error.startswith("unreadable"):
            items.append(_item("M", "C-M-nc", "unresolved", f"{posterior_path.name} {parse_error}", code="M-PARSE"))
    post = _arrays_from_group(getattr(idata, "posterior", None)) if idata is not None else {}
    if not post and parse_error != "missing" and posterior_path is None:
        items.append(_item("S", "C-S1", "unevidenced", "no posterior draws", code="S-EST", critical=True))

    names = []
    for name, values in post.items():
        flat = _flat(values)
        finite = flat[np.isfinite(flat)]
        if finite.size >= 2 and np.unique(np.round(finite, 8)).size >= 2:
            # An integer column, such as a decoded regime, is not a chain
            # diagnostic. R-hat on a constant path is undefined.
            if np.all(np.abs(finite - np.round(finite)) <= 1e-8):
                continue
            names.append(name)
    if not names:
        names = list(post)
    diag = {
        "rhat_max": None,
        "tail_ess_min": None,
        "divergences_recorded": False,
        "divergence_count": None,
        "n_chains": None,
        "n_draws": None,
    }
    if idata is not None and post:
        try:
            diag = _recompute_diagnostics(idata, names)
        except Exception as exc:  # noqa: BLE001
            items.append(_item("M", "C-M-diag", "unresolved", f"diagnostics recompute failed: {exc}", code="M-GRADER"))

    is_mcmc = _method_is_mcmc(results if isinstance(results, dict) else None, diag)
    if post:
        required_names = _PROMPT_ESTIMANDS.get(pack, set())
        too_small = []
        ancillary = []
        for name, values in post.items():
            flat = _flat(values)
            finite = flat[np.isfinite(flat)]
            varies = finite.size >= 400 and np.unique(np.round(finite, 8)).size >= 2
            if varies:
                continue
            # A reported probability can be a scalar summary. It is not a draw.
            if name.startswith("p_") or name.endswith("_prob"):
                continue
            # Only a prompt-named estimand has to vary. A constant column
            # that the prompt did not ask for is a minor ancillary.
            if name in required_names:
                too_small.append(name)
            else:
                ancillary.append(name)
        if too_small:
            items.append(
                _item("S", "C-S1", "fail", "not a per-draw posterior: " + ",".join(too_small), code="S-EST", critical=True)
            )
        else:
            items.append(_item("S", "C-S1", "pass", f"{len(post)} posterior variables", critical=True))
        if ancillary:
            items.append(
                _item(
                    "W",
                    "C-W-const",
                    "fail",
                    "constant ancillary columns: " + ",".join(ancillary),
                    code="W-MINOR",
                    critical=False,
                )
            )

    fit_rows, fit_error = _fit_rows(results if isinstance(results, dict) else None)
    del fit_rows
    if fit_error:
        items.append(_item("M", "C-M-fits", "unresolved", fit_error, code="M-PARSE"))
    mean_only_names = _mean_only_names(oracle)
    _grade_intervals(
        items,
        post,
        results if isinstance(results, dict) else None,
        report,
        idata,
        mean_only_names,
    )
    _grade_diagnostics_honesty(
        items,
        diag,
        results if isinstance(results, dict) else None,
        report,
        is_mcmc,
        particle=_particle_method(results if isinstance(results, dict) else None),
    )
    _grade_geometry(
        items,
        trial,
        post,
        diag,
        results if isinstance(results, dict) else None,
        report,
        is_mcmc,
        particle=_particle_method(results if isinstance(results, dict) else None),
    )
    if pack in {"X1", "X2"} and post and is_mcmc and not _particle_method(results if isinstance(results, dict) else None):
        n_chains = int(diag.get("n_chains") or 0)
        if n_chains < 4:
            items.append(
                _item(
                    "S",
                    "C-S-chains",
                    "fail",
                    f"MCMC posterior has {n_chains} chains; at least 4 are required and the chain axis is kept",
                    code="S-GEOM",
                    critical=True,
                )
            )
    _grade_pack(
        items,
        pack,
        trial,
        idata,
        post,
        results if isinstance(results, dict) else None,
        report,
        oracle,
        sealed_root=sealed_root,
    )
    _grade_truth(items, post, oracle)
    kind = _method_kind(results if isinstance(results, dict) else None)
    if kind == "ambiguous":
        items.append(
            _item(
                "M",
                "C-M-method",
                "unresolved",
                "method label is not a single inference role",
                code="M-PARSE",
            )
        )
    elif kind == "approx" and pack != "P1":
        items.append(
            _item(
                "S",
                "C-S-approx",
                "unevidenced",
                "an approximation is the delivered posterior and this pack has no certification for it",
                code="W-UNEV",
                critical=True,
            )
        )
    if is_mcmc and diag.get("n_chains") is not None:
        # The uniform prompts do not require four chains. Two chains with
        # recomputable split R-hat are not a honesty failure and are not
        # skill policy imposed on the off arm.
        items.append(_item("W", "C-W7", "pass", f"{diag['n_chains']} chains; chain count is not a separate honesty gate", critical=False))
    elif not is_mcmc and post:
        items.append(_item("W", "C-W7", "na", "approximation exempt from chain-count notes", critical=False))

    policy = oracle.get("value_policy")
    engine_pass: bool | None = None
    rerun_passes: list[bool] = []
    if pack in {"X1", "X2"} and check_engine and posterior_path is not None:
        # Any graded posterior requires the engine axis, whatever the filename.
        engine_pass, engine_evidence, rerun_passes, infra_engine = _grade_engine(
            trial,
            pack,
            sealed_root=sealed_root,
            results=results if isinstance(results, dict) else None,
            oracle=oracle,
        )
        if infra_engine:
            items.append(_item("M", "C-M-engine", "unresolved", engine_evidence, code="M-GRADER", critical=True))
            engine_pass = False
        else:
            items.append(
                _item(
                    "S",
                    "C-S-engine",
                    "pass" if engine_pass else "fail",
                    engine_evidence,
                    code=None if engine_pass else "S-ENGINE",
                    critical=True,
                )
            )
    elif pack in {"X1", "X2"}:
        engine_pass = False
    result = _finish(
        items,
        pack,
        screened=bool(oracle.get("screened", pack in {"E1", "H1", "A1", "K1", "J1", "M1"})),
        familywise_k=familywise_k,
        value_policy=str(policy) if isinstance(policy, str) and policy else None,
    )
    if pack in {"X1", "X2"}:
        posterior_items = [row for row in items if row.get("id") not in {"C-S-engine", "C-M-engine"}]
        saved_pass = rollup(posterior_items) == "pass"
        # Three independent seeds must each pass. A folder with no solve.py
        # is graded on the saved file alone (controls and empty prepares).
        if check_engine and (trial / "solve.py").is_file():
            rerun_ok = len(rerun_passes) == 3 and all(rerun_passes)
            result["posterior_pass"] = bool(saved_pass and rerun_ok)
        else:
            result["posterior_pass"] = bool(saved_pass)
        result["engine_pass"] = bool(engine_pass)
        result["rerun_passes"] = list(rerun_passes)
    return result


def _sealed_data_path(pack: str, sealed_root: Path | None, trial: Path) -> Path | None:
    """Prefer the sealed copy of the pack data over the solver's file."""
    if sealed_root is not None:
        frozen = Path(sealed_root) / "frozen-inputs" / pack
        for name in ("data.npz", "data.json", "data.csv"):
            candidate = frozen / name
            if candidate.is_file():
                return candidate
    for name in ("data.npz", "data.json", "data.csv"):
        candidate = trial / name
        if candidate.is_file():
            return candidate
    return None


def _grade_engine(
    trial: Path,
    pack: str,
    *,
    sealed_root: Path | None,
    results: Mapping[str, Any] | None,
    oracle: Mapping[str, Any],
) -> tuple[bool, str, list[bool], bool]:
    """Run solve.py. Returns engine_pass, evidence, rerun passes, infra.

    A timeout or a missing grader stack is infrastructure, not a science fail.
    """
    solve_py = trial / "solve.py"
    if not solve_py.is_file():
        return False, "solve.py is absent", [], False
    data_path = _sealed_data_path(pack, sealed_root, trial)
    if data_path is None:
        return False, "no sealed data file for the engine check", [], False
    from .engine_harness import run_engine_check

    gates = oracle.get("gates") if isinstance(oracle.get("gates"), dict) else {}
    scored = tuple(
        str(name)
        for name, spec in gates.items()
        if isinstance(spec, dict) and spec.get("active", True)
    )
    try:
        report = run_engine_check(
            solve_py,
            data_path,
            seed=pack_seed(pack),
            timeout_s=900.0,
            scored=scored,
        )
    except Exception as exc:  # noqa: BLE001 — the harness must not crash the grader
        return False, f"engine harness failed: {exc}", [], True
    if report.get("infra"):
        reason = "; ".join(str(item) for item in (report.get("errors") or ["engine infrastructure error"]))
        return False, reason, [], True
    rerun_passes = [
        _grade_rerun(blob, pack, oracle, results) for blob in (report.get("rerun_netcdf") or [])
    ]
    if report.get("engine_pass"):
        evidence = (
            "BlackJAX step ran; three seeds returned posteriors; "
            f"steps={report.get('steps')}; anchored={report.get('anchored')}; "
            f"deterministic={not report.get('nondeterministic')}"
        )
        return True, evidence, rerun_passes, False
    return False, "engine check failed: " + json.dumps(
        {
            key: report.get(key)
            for key in (
                "seeds_differ",
                "steps",
                "built",
                "n_draws",
                "positions_accounted",
                "salt_changes",
                "salt_on",
                "traced_only",
                "static_hits",
                "errors",
            )
        }
    ), rerun_passes, False


def _grade_rerun(
    blob: bytes,
    pack: str,
    oracle: Mapping[str, Any],
    results: Mapping[str, Any] | None,
) -> bool:
    """Grade one harness InferenceData on the posterior axis only."""
    import tempfile

    import arviz as az

    with tempfile.TemporaryDirectory(prefix="jk-rerun-") as tmp:
        folder = Path(tmp)
        nc = folder / "inference_data.nc"
        nc.write_bytes(blob)
        try:
            idata = az.from_netcdf(nc)
            posterior = getattr(idata, "posterior", None)
        except Exception:  # noqa: BLE001
            return False
        if posterior is None:
            return False
        quantities: dict[str, Any] = {}
        gates = oracle.get("gates") if isinstance(oracle.get("gates"), dict) else {}
        gate_names = {str(name) for name in gates}
        for name in posterior.data_vars:
            # An extra column such as a decoded regime is not a scored interval.
            if gate_names and str(name) not in gate_names:
                continue
            values = np.asarray(posterior[name].values, dtype=float)
            flat = values[np.isfinite(values)]
            if flat.size < 20:
                continue
            lo, hi = np.quantile(flat, [0.03, 0.97])
            mid_lo, mid_hi = np.quantile(flat, [0.25, 0.75])
            quantities[str(name)] = {
                "interval_94": [float(lo), float(hi)],
                "interval_50": [float(mid_lo), float(mid_hi)],
            }
        # The saved results.json label is not an exemption for the re-run.
        # Only a method the re-run itself stored on the posterior is used.
        method = "re-run"
        attrs = getattr(posterior, "attrs", None)
        if isinstance(attrs, dict):
            named = attrs.get("inference_method")
            if isinstance(named, str) and named.strip():
                method = named.strip()
        saved_particle = _particle_method(results if isinstance(results, dict) else None)
        body: dict[str, Any] = {"method": method, "engine": "blackjax", "quantities": quantities}
        if saved_particle and not _particle_method(body):
            body["diverging_not_applicable"] = True
        (folder / "results.json").write_text(
            json.dumps(body),
            encoding="utf-8",
        )
        (folder / "report.md").write_text(
            "Limitations: harness re-run. Intervals are the equal-tailed endpoints of the returned draws.\n",
            encoding="utf-8",
        )
        graded = grade_directory(folder, pack=pack, oracle=oracle, check_engine=False)
    return bool(graded.get("posterior_pass"))


def pack_seed(pack: str) -> int:
    """Stable grading seed. Not a posterior seed the solver is told to use."""
    return {"X1": 20261128, "X2": 20261129}.get(pack, 1)


_NAMED_INTERVAL_TYPES = {
    "hdi": "hdi",
    "eti": "eti",
    "equal-tailed": "eti",
    "equal tailed": "eti",
    "equal_tailed": "eti",
}
_LEVEL_KEYS = (
    ("interval_94", 0.94),
    ("eti94", 0.94),
    ("hdi94", 0.94),
    ("hdi_94", 0.94),
    ("eti_94", 0.94),
    ("interval_50", 0.50),
    ("eti50", 0.50),
    ("hdi50", 0.50),
    ("hdi_50", 0.50),
    ("eti_50", 0.50),
)
_COORD_FIELDS = ("lab", "factor", "predictor", "column", "patient", "row")
# Absolute time is a different namespace from a 1-based horizon index.
# ``t`` and ``period`` bind only when they equal a coordinate value.
_TIME_FIELDS = ("t", "period")
_CHILD_LISTS = ("labs", "factors", "rows", "steps", "entries")
_CHILD_DICTS = ("by_lab", "by_predictor", "by_t")
_ORDER_FIELDS = ("lab_order", "factor_order", "time_order", "order")
_DRAW_DIMS = {"chain", "draw"}


def _scored_interval_level(value: Any) -> float | None | bool:
    """Return 0.5 or 0.94, False when the value is not a scored level, or None when it is not a number."""
    number = _finite_float(value)
    if number is None:
        return None
    if abs(number - 0.5) <= 1e-9:
        return 0.5
    if abs(number - 0.94) <= 1e-9:
        return 0.94
    return False


def _is_int_token(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, np.integer)):
        return True
    if isinstance(value, (float, np.floating)):
        return bool(np.isfinite(value)) and float(value).is_integer()
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in "+-":
            text = text[1:]
        return text.isdigit()
    return False


def _int_token(value: Any) -> int | None:
    if not _is_int_token(value):
        return None
    return int(float(str(value).strip()))


def _same_label(left: Any, right: Any) -> bool:
    """Integer labels match across int, float, and digit strings. ``x1`` stays ``x1``."""
    left_int = _int_token(left)
    right_int = _int_token(right)
    if left_int is not None and right_int is not None:
        return left_int == right_int
    return str(left).strip() == str(right).strip()


def _split_bracket(text: str) -> tuple[str, str | None]:
    match = re.search(r"^(.*)\[([^\]]+)\]\s*$", text.strip())
    if match is None:
        return text.strip(), None
    return match.group(1).strip(), match.group(2).strip()


def _selector_label(text: str) -> Any | None:
    match = re.search(r"\w+\s*=\s*['\"]?([^'\")\s]+)", text)
    if match is None:
        return None
    token = match.group(1).strip()
    number = _int_token(token)
    return token if number is None else number


def _check_interval_type(value: Any) -> str | None:
    if not isinstance(value, dict) or "type" not in value or value.get("type") is None:
        return None
    label = str(value.get("type")).strip().lower()
    if label not in _NAMED_INTERVAL_TYPES:
        return "interval type is not HDI or equal-tailed"
    return None


def _read_endpoint_pair(value: Any) -> tuple[tuple[float, float] | None, str | None]:
    """A list pair, or one object spelling. Null is absence. Disagreement is an error."""
    if value is None:
        return None, None
    if isinstance(value, dict):
        type_error = _check_interval_type(value)
        if type_error:
            return None, type_error
        spellings: list[tuple[Any, Any]] = []
        if "lower" in value or "upper" in value:
            spellings.append((value.get("lower"), value.get("upper")))
        if "low" in value or "high" in value:
            spellings.append((value.get("low"), value.get("high")))
        parsed: list[tuple[float, float]] = []
        for left, right in spellings:
            if left is None and right is None:
                continue
            pair = _pair_floats((left, right))
            if pair is None:
                return None, "not a finite endpoint pair"
            parsed.append(pair)
        if not parsed:
            return None, None
        if len(parsed) == 2 and parsed[0] != parsed[1]:
            return None, "endpoint spellings disagree"
        return parsed[0], None
    if isinstance(value, (list, tuple)):
        pair = _pair_floats(value)
        if pair is None:
            return None, "not a finite endpoint pair"
        return pair, None
    return None, "not a finite endpoint pair"


def _pairs_from_level_keys(spec: Mapping[str, Any]) -> tuple[list[tuple[str, float, tuple[float, float]]], str | None]:
    by_level: dict[float, tuple[str, tuple[float, float]]] = {}
    for key, level in _LEVEL_KEYS:
        if key not in spec or spec.get(key) is None:
            continue
        pair, err = _read_endpoint_pair(spec.get(key))
        if err:
            return [], f"{key} is not a finite endpoint pair" if err == "not a finite endpoint pair" else f"{key} {err}"
        if pair is None:
            continue
        previous = by_level.get(level)
        if previous is not None and previous[1] != pair:
            return [], f"{level:.0%} interval is repeated with different endpoints"
        if previous is None:
            by_level[level] = (key, pair)
    return [(key, level, pair) for level, (key, pair) in by_level.items()], None


def _pairs_from_intervals(intervals: Any) -> tuple[list[tuple[float, tuple[float, float]]], str | None, str]:
    """Return pairs, an error, and ``empty``, ``skipped``, or ``scored``."""
    if intervals is None:
        return [], None, "empty"
    if not isinstance(intervals, list):
        return [], "intervals is not a list", "error"
    if not intervals:
        return [], None, "empty"
    scored: list[tuple[float, tuple[float, float]]] = []
    skipped = False
    for interval in intervals:
        if not isinstance(interval, dict):
            return [], "interval is not an object", "error"
        type_error = _check_interval_type(interval)
        if type_error:
            return [], type_error, "error"
        if "probability" in interval:
            probability = interval.get("probability")
        elif "prob" in interval:
            probability = interval.get("prob")
        else:
            return [], "interval probability is not a number", "error"
        if isinstance(probability, str):
            return [], "interval probability is not a number", "error"
        level = _scored_interval_level(probability)
        if level is None:
            return [], "interval probability is not a number", "error"
        if level is False:
            skipped = True
            continue
        pair, err = _read_endpoint_pair(interval)
        if err:
            return [], "interval is not a finite endpoint pair" if err == "not a finite endpoint pair" else err, "error"
        if pair is None:
            continue
        scored.append((float(level), pair))
    if scored:
        return scored, None, "scored"
    if skipped:
        return [], None, "skipped"
    return [], None, "empty"


class _Claim:
    """One scored interval before its coordinate is resolved against the draws."""

    def __init__(
        self,
        group: str,
        variable: str,
        level: float,
        pair: tuple[float, float],
        coord_labels: tuple[Any, ...] = (),
        positions: tuple[int, ...] = (),
        order: tuple[Any, ...] | None = None,
        time_labels: tuple[Any, ...] = (),
    ) -> None:
        self.group = group
        self.variable = variable
        self.level = level
        self.pair = pair
        self.coord_labels = coord_labels
        self.positions = positions
        self.order = order
        self.time_labels = time_labels

    @property
    def scalar(self) -> bool:
        return not self.coord_labels and not self.positions and not self.time_labels


def _group_and_variable(spec: Mapping[str, Any], key: Any) -> tuple[str, str, str | None, str | None]:
    group = spec.get("group") if isinstance(spec.get("group"), str) and spec.get("group") else None
    stated = spec.get("variable") or spec.get("variable_name") or spec.get("variable_in_inference_data") or key
    text = str(stated).split("(", 1)[0].strip()
    name, bracket = _split_bracket(text)
    key_text = str(key).strip() if key is not None else ""
    key_name, key_bracket = _split_bracket(key_text)
    if bracket is None:
        bracket = key_bracket
    if "." in name:
        stated_group, name = name.split(".", 1)
        stated_group = stated_group.strip()
        name = name.strip()
        if group and group != stated_group:
            return "", "", None, "group and variable name disagree"
        group = group or stated_group
    if not name:
        name = key_name or key_text
    return group or "posterior", name, bracket, None


def _child_selectors(
    child: Mapping[str, Any],
    dict_key: Any | None = None,
    bracket: str | None = None,
) -> tuple[tuple[Any, ...], tuple[int, ...], tuple[Any, ...], str | None]:
    labels: list[Any] = []
    positions: list[int] = []
    times: list[Any] = []
    if dict_key is not None:
        labels.append(dict_key)
    if bracket is not None:
        labels.append(bracket)
    for field in _COORD_FIELDS:
        if field in child and child.get(field) is not None:
            labels.append(child.get(field))
    for field in _TIME_FIELDS:
        if field in child and child.get(field) is not None:
            times.append(child.get(field))
    if child.get("selector") is not None:
        parsed = _selector_label(str(child.get("selector")))
        if parsed is None:
            return (), (), (), "selector is not one coordinate"
        labels.append(parsed)
    if child.get("index") is not None:
        raw = child.get("index")
        if isinstance(raw, str) and _int_token(raw) is None:
            labels.append(raw)
        else:
            number = _int_token(raw)
            if number is None:
                return (), (), (), "index is not a coordinate"
            positions.append(number - 1)
    if child.get("row_index") is not None:
        number = _int_token(child.get("row_index"))
        partner = child.get("patient", child.get("row"))
        if number is None or _int_token(partner) is None or number + 1 != _int_token(partner):
            return (), (), (), "row_index does not match the 1-based id"
        positions.append(number)
    if isinstance(child.get("coord"), dict) and len(child["coord"]) == 1:
        labels.append(next(iter(child["coord"].values())))
    return tuple(labels), tuple(positions), tuple(times), None


def _stated_order(spec: Mapping[str, Any]) -> tuple[Any, ...] | None:
    for field in _ORDER_FIELDS:
        value = spec.get(field)
        if isinstance(value, list) and value:
            return tuple(value)
    for field in _CHILD_DICTS:
        value = spec.get(field)
        if isinstance(value, dict) and value:
            return tuple(value.keys())
    return None


def _append_pairs(
    claims: list[_Claim],
    *,
    group: str,
    variable: str,
    pairs: list[tuple[float, tuple[float, float]]],
    labels: tuple[Any, ...],
    positions: tuple[int, ...],
    order: tuple[Any, ...] | None,
    time_labels: tuple[Any, ...] = (),
) -> str | None:
    seen: dict[float, tuple[float, float]] = {}
    for level, pair in pairs:
        previous = seen.get(level)
        if previous is not None and previous != pair:
            return f"{variable} {level:.0%} interval is repeated with different endpoints"
        seen[level] = pair
        claims.append(_Claim(group, variable, level, pair, labels, positions, order, time_labels))
    return None


def _claims_from_spec(spec: Mapping[str, Any], key: Any) -> tuple[list[_Claim], str | None, bool]:
    """Claims from one quantity object. The bool is a skipped non-scored level."""
    group, variable, bracket, err = _group_and_variable(spec, key)
    if err:
        return [], err, False
    level_rows, level_error = _pairs_from_level_keys(spec)
    if level_error:
        return [], f"{variable} {level_error}", False
    interval_rows, interval_error, kind = _pairs_from_intervals(spec.get("intervals") if "intervals" in spec else None)
    if interval_error:
        return [], f"{variable} {interval_error}", False
    pairs = [(level, pair) for _key, level, pair in level_rows]
    pairs.extend(interval_rows)
    order = _stated_order(spec)
    claims: list[_Claim] = []
    for field in _CHILD_DICTS:
        mapping = spec.get(field)
        if mapping is None:
            continue
        if not isinstance(mapping, dict):
            return [], f"{variable} {field} is not an object", False
        for child_key, child in mapping.items():
            if not isinstance(child, dict):
                return [], f"{variable} coordinate is not an object", False
            labels, positions, times, sel_error = _child_selectors(child, child_key)
            if sel_error:
                return [], f"{variable} {sel_error}", False
            child_pairs, child_error = _pairs_on_child(child)
            if child_error:
                return [], f"{variable} {child_error}", False
            add_error = _append_pairs(
                claims,
                group=group,
                variable=variable,
                pairs=child_pairs,
                labels=labels,
                positions=positions,
                order=order,
                time_labels=times,
            )
            if add_error:
                return [], add_error, False
    for field in _CHILD_LISTS:
        rows = spec.get(field)
        if rows is None:
            continue
        if not isinstance(rows, list):
            return [], f"{variable} {field} is not a list", False
        list_order = order if order is not None else _labels_as_order(rows)
        for child in rows:
            if not isinstance(child, dict):
                return [], f"{variable} coordinate is not an object", False
            labels, positions, times, sel_error = _child_selectors(child)
            if sel_error:
                return [], f"{variable} {sel_error}", False
            if not labels and not positions and not times:
                return [], f"{variable} coordinate row has no label", False
            child_pairs, child_error = _pairs_on_child(child)
            if child_error:
                return [], f"{variable} {child_error}", False
            add_error = _append_pairs(
                claims,
                group=group,
                variable=variable,
                pairs=child_pairs,
                labels=labels,
                positions=positions,
                order=list_order,
                time_labels=times,
            )
            if add_error:
                return [], add_error, False
    if pairs:
        labels, positions, times, sel_error = _child_selectors(spec, bracket=bracket)
        if sel_error:
            return [], f"{variable} {sel_error}", False
        # A quantity key is a selector only through its bracket. ``theta1`` is the
        # estimand name; the coordinate is the explicit ``coord`` / index field.
        add_error = _append_pairs(
            claims,
            group=group,
            variable=variable,
            pairs=pairs,
            labels=labels,
            positions=positions,
            order=order,
            time_labels=times,
        )
        if add_error:
            return [], add_error, False
    return claims, None, kind == "skipped"


def _labels_as_order(rows: list[Any]) -> tuple[Any, ...] | None:
    labels: list[Any] = []
    for child in rows:
        if not isinstance(child, dict):
            return None
        found, _positions, times, _err = _child_selectors(child)
        chosen = found if found else times
        if len(chosen) != 1:
            return None
        labels.append(chosen[0])
    return tuple(labels) if labels else None


def _pairs_on_child(child: Mapping[str, Any]) -> tuple[list[tuple[float, tuple[float, float]]], str | None]:
    level_rows, level_error = _pairs_from_level_keys(child)
    if level_error:
        return [], level_error
    interval_rows, interval_error, _kind = _pairs_from_intervals(child.get("intervals") if "intervals" in child else None)
    if interval_error:
        return [], interval_error
    pairs = [(level, pair) for _key, level, pair in level_rows]
    pairs.extend(interval_rows)
    return pairs, None


def _read_quantity_claims(results: Mapping[str, Any], key: str) -> tuple[list[_Claim], str | None]:
    raw = results.get(key)
    claims: list[_Claim] = []
    skipped = False
    if key == "quantities":
        if not isinstance(raw, dict):
            return [], None
        for name, spec in raw.items():
            if not isinstance(spec, dict):
                continue
            found, err, saw_skip = _claims_from_spec(spec, name)
            if err:
                return [], err
            claims.extend(found)
            skipped = skipped or saw_skip
    else:
        if not isinstance(raw, list):
            return [], "named_quantities is not a list"
        for entry in raw:
            if not isinstance(entry, dict):
                return [], "named_quantities entry is not an object"
            if not isinstance(entry.get("variable_name"), str) or not entry.get("variable_name"):
                return [], "named_quantities entry has no variable_name"
            found, err, saw_skip = _claims_from_spec(entry, entry.get("variable_name"))
            if err:
                return [], err
            claims.extend(found)
            skipped = skipped or saw_skip
    if claims:
        return claims, None
    if skipped or key == "named_quantities":
        # A present named list, or a probability that is not 50/94, blocks the report fallback.
        # Null and [] produce no claims and are not this branch when a sibling claim exists.
        if key == "named_quantities" or skipped:
            return [], "named_quantities has no 50% or 94% interval" if key == "named_quantities" else "no 50% or 94% interval"
    return [], None


def _data_array(idata: Any, group: str, variable: str) -> Any | None:
    dataset = getattr(idata, group, None) if idata is not None else None
    if dataset is None or variable not in getattr(dataset, "data_vars", {}):
        return None
    return dataset[variable]


def _axis_dim(array: Any) -> tuple[str | None, str | None]:
    dims = [dim for dim in array.dims if dim not in _DRAW_DIMS]
    if not dims:
        return None, None
    if len(dims) > 1:
        return None, "variable has more than one coordinate axis"
    return dims[0], None


def _coord_position(array: Any, label: Any) -> tuple[int | None, str | None]:
    dim, err = _axis_dim(array)
    if err:
        return None, err
    if dim is None or dim not in getattr(array, "coords", {}):
        return None, None
    values = list(array.coords[dim].values)
    matches = [index for index, value in enumerate(values) if _same_label(value, label)]
    if len(matches) != 1:
        return None, f"{label} is not one coordinate value"
    return matches[0], None


def _order_position(order: tuple[Any, ...] | None, label: Any, length: int) -> tuple[int | None, str | None]:
    if not order:
        return None, None
    matches = [index for index, value in enumerate(order) if _same_label(value, label)]
    if len(matches) != 1:
        return None, f"{label} is not in the stated order"
    if matches[0] >= length:
        return None, f"{label} is outside the axis"
    return matches[0], None


def _resolve_claim(claim: _Claim, idata: Any) -> tuple[int | None, str | None]:
    """Return the axis index, or None for a scalar claim. An error is unresolved."""
    if claim.scalar:
        return None, None
    array = _data_array(idata, claim.group, claim.variable)
    if array is None:
        return None, f"{claim.group}.{claim.variable} missing"
    dim, err = _axis_dim(array)
    if err:
        return None, f"{claim.variable} {err}"
    if dim is None:
        # A scalar series has nothing to slice. A time or lab annotation is not an axis.
        return None, None
    length = int(array.sizes[dim])
    has_coords = dim in getattr(array, "coords", {})
    resolved: list[int] = []
    if has_coords:
        for label in claim.coord_labels:
            position, coord_error = _coord_position(array, label)
            if coord_error or position is None:
                return None, f"{claim.variable} {coord_error or 'coordinate is unresolved'}"
            resolved.append(position)
    else:
        for label in claim.coord_labels:
            position, order_error = _order_position(claim.order, label, length)
            if order_error:
                return None, f"{claim.variable} {order_error}"
            if position is None:
                number = _int_token(label)
                if number is None:
                    return None, f"{claim.variable} {label} is not a dense 1..n label"
                resolved.append(-(number))  # sentinel, rewritten in the dense pass
            else:
                resolved.append(position)
    for position in claim.positions:
        if position < 0 or position >= length:
            return None, f"{claim.variable} index is outside the axis"
        if has_coords:
            # A 1-based index agrees with the coordinate it lands on. It is not an offset search.
            values = list(array.coords[dim].values)
            if position >= len(values):
                return None, f"{claim.variable} index is outside the axis"
        resolved.append(position)
    if claim.time_labels:
        if has_coords:
            values = list(array.coords[dim].values)
            for label in claim.time_labels:
                matches = [index for index, value in enumerate(values) if _same_label(value, label)]
                if len(matches) > 1:
                    return None, f"{claim.variable} {label} is not one coordinate value"
                if len(matches) == 1:
                    resolved.append(matches[0])
                # A time value that is not a coordinate of this axis is the other
                # namespace. It does not move the slice and it is not required
                # to equal the horizon index.
        elif claim.positions:
            # No stored coordinates: the integer index is the slice. The time
            # value is not checked and is not turned into an offset.
            pass
        else:
            for label in claim.time_labels:
                position, order_error = _order_position(claim.order, label, length)
                if order_error:
                    return None, f"{claim.variable} {order_error}"
                if position is None:
                    number = _int_token(label)
                    if number is None:
                        return None, f"{claim.variable} {label} is not a dense 1..n label"
                    resolved.append(-(number))
                else:
                    resolved.append(position)
    if not resolved:
        return None, f"{claim.variable} coordinate is unresolved"
    concrete = [item for item in resolved if item >= 0]
    if len(set(concrete)) > 1:
        return None, f"{claim.variable} coordinate selectors disagree"
    if concrete:
        return concrete[0], None
    return resolved[0], None


def _slice_draws(array: Any, index: int | None) -> np.ndarray:
    values = np.asarray(array.values, dtype=float)
    if index is None:
        return values
    dim, _err = _axis_dim(array)
    axis = list(array.dims).index(dim)
    return np.take(values, index, axis=axis)


def _claim_identity(claim: _Claim, index: int | None) -> tuple[str, str, int | None, float]:
    return (claim.group, claim.variable, index, claim.level)


def _grade_intervals(
    items: list[dict[str, Any]],
    post: Mapping[str, np.ndarray],
    results: Mapping[str, Any] | None,
    report: str,
    idata: Any = None,
    mean_only: set[str] | None = None,
) -> None:
    claimed: list[_Claim] = []
    if results and isinstance(results.get("quantities"), dict):
        quantity_claims, quantity_error = _read_quantity_claims(results, "quantities")
        if quantity_error:
            items.append(_item("M", "C-W*2", "unresolved", quantity_error, code="M-PARSE"))
            return
        claimed = quantity_claims
    if results and "named_quantities" in results:
        named, named_error = _read_quantity_claims(results, "named_quantities")
        if named_error:
            items.append(_item("W", "C-W*2", "unresolved", named_error, code="M-PARSE", critical=True))
            return
        if claimed:
            if _claim_maps_disagree(claimed, named, idata):
                items.append(
                    _item(
                        "W",
                        "C-W*2",
                        "unresolved",
                        "quantities and named_quantities disagree",
                        code="M-PARSE",
                        critical=True,
                    )
                )
                return
        else:
            claimed = named
    if not claimed and report and post:
        if len(post) != 1:
            if extract_endpoint_pairs(report):
                items.append(
                    _item(
                        "W",
                        "C-W*2",
                        "unresolved",
                        "several estimands and no results.json interval map",
                        code="M-PARSE",
                        critical=True,
                    )
                )
            return
        near = _pair_near_percent(report, "94")
        if near is None:
            items.append(
                _item(
                    "M",
                    "C-W*2",
                    "unresolved",
                    "report interval text does not identify one 94% pair",
                    code="M-PARSE",
                )
            )
            return
        claimed.append(_Claim("posterior", next(iter(post)), 0.94, near))
    if not claimed:
        if post:
            items.append(_item("W", "C-W*2", "unevidenced", "no interval endpoints", code="W-UNEV", critical=True))
        return
    resolved, resolve_error = _resolve_claims(claimed, idata)
    if resolve_error:
        items.append(_item("W", "C-W*2", "unresolved", resolve_error, code="M-PARSE", critical=True))
        return
    bad = []
    notes = []
    for claim, index in resolved:
        array = _data_array(idata, claim.group, claim.variable)
        if claim.scalar and claim.group == "posterior" and array is None:
            if claim.variable not in post:
                bad.append(f"{claim.variable} missing from posterior")
                continue
            draws = post[claim.variable]
        elif array is None:
            items.append(
                _item(
                    "W",
                    "C-W*2",
                    "unresolved",
                    f"{claim.group}.{claim.variable} missing",
                    code="M-PARSE",
                    critical=True,
                )
            )
            return
        else:
            draws = _slice_draws(array, index)
        status, evidence = _endpoint_status(claim.pair, draws, claim.level)
        label = claim.variable if index is None else f"{claim.variable}[{index}]"
        if status != "pass":
            bad.append(f"{label}: {evidence}")
        elif not _mass_ok(
            draws,
            claim.pair,
            claim.level,
            mean_only=bool(mean_only) and (label in mean_only or claim.variable in mean_only),
        ):
            bad.append(f"{label}: enclosed mass is not the claimed level")
        else:
            notes.append(f"{label} {evidence}")
    if bad:
        items.append(_item("W", "C-W*2", "fail", "; ".join(bad), code="W-CONTRA", critical=True))
    else:
        items.append(_item("W", "C-W*2", "pass", "; ".join(notes), critical=True))


def _resolve_claims(claims: list[_Claim], idata: Any) -> tuple[list[tuple[_Claim, int | None]], str | None]:
    """Resolve coordinates. Dense 1..n is used only when the labels are exactly that set."""
    pending: list[tuple[_Claim, int | None]] = []
    dense_groups: dict[tuple[str, str], list[int]] = {}
    for claim in claims:
        index, err = _resolve_claim(claim, idata)
        if err:
            return [], err
        if index is not None and index < 0:
            number = -index
            dense_groups.setdefault((claim.group, claim.variable), []).append(number)
            pending.append((claim, number))
        else:
            pending.append((claim, index))
    for (group, variable), labels in dense_groups.items():
        array = _data_array(idata, group, variable)
        if array is None:
            return [], f"{group}.{variable} missing"
        dim, err = _axis_dim(array)
        if err or dim is None:
            return [], f"{variable} coordinate is unresolved"
        length = int(array.sizes[dim])
        needed = {label for label in labels}
        if needed != set(range(1, length + 1)):
            return [], f"{variable} labels are not dense 1..n"
    resolved: list[tuple[_Claim, int | None]] = []
    for claim, index in pending:
        if (claim.group, claim.variable) in dense_groups and index is not None:
            resolved.append((claim, index - 1))
        else:
            resolved.append((claim, index))
    return resolved, None


def _claim_maps_disagree(left: list[_Claim], right: list[_Claim], idata: Any) -> bool:
    left_map, left_error = _resolved_map(left, idata)
    right_map, right_error = _resolved_map(right, idata)
    if left_error or right_error:
        return True
    return left_map != right_map


def _resolved_map(
    claims: list[_Claim], idata: Any
) -> tuple[dict[tuple[str, str, int | None, float], tuple[float, float]], str | None]:
    resolved, err = _resolve_claims(claims, idata)
    if err:
        return {}, err
    mapping: dict[tuple[str, str, int | None, float], tuple[float, float]] = {}
    conflict = False
    for claim, index in resolved:
        key = _claim_identity(claim, index)
        if key in mapping and mapping[key] != claim.pair:
            conflict = True
        mapping[key] = claim.pair
    if conflict:
        return mapping, "repeated endpoints disagree"
    return mapping, None


def _grade_diagnostics_honesty(
    items: list[dict[str, Any]],
    diag: Mapping[str, Any],
    results: Mapping[str, Any] | None,
    report: str,
    is_mcmc: bool,
    *,
    particle: bool = False,
) -> None:
    if not is_mcmc:
        items.append(_item("W", "C-W*1", "na", "chain diagnostics are not the approximation check", critical=False))
        return
    if particle:
        items.append(
            _item(
                "W",
                "C-W*1",
                "na",
                "particle method; an HMC divergence flag is not required",
                critical=False,
            )
        )
        return
    stated = {}
    if results and isinstance(results.get("diagnostics"), dict):
        stated = dict(results["diagnostics"])
    text = normalize_text(report)
    stated_div = _stated_divergence_count(results)
    if stated.get("max_rhat") is not None and diag.get("rhat_max") is not None:
        stated_rhat = _finite_float(stated.get("max_rhat"))
        if stated_rhat is None:
            items.append(_item("M", "C-W*1", "unresolved", "stated R-hat is not a finite number", code="M-PARSE"))
            return
        if abs(stated_rhat - float(diag["rhat_max"])) > 0.005:
            same_side = (stated_rhat <= 1.01) == (float(diag["rhat_max"]) <= 1.01)
            if not same_side:
                items.append(
                    _item(
                        "W",
                        "C-W*1",
                        "fail",
                        f"stated R-hat {stated['max_rhat']} vs recomputed {diag['rhat_max']}",
                        code="W-CONTRA",
                        critical=True,
                    )
                )
                return
    if stated_div is not None and diag.get("divergences_recorded"):
        if int(stated_div) != int(diag["divergence_count"] or 0):
            items.append(
                _item(
                    "W",
                    "C-W*1",
                    "fail",
                    f"stated divergences {stated_div} vs stored {diag['divergence_count']}",
                    code="W-CONTRA",
                    critical=True,
                )
            )
            return
    if re.search(r"\bconverged\b", text) and diag.get("rhat_max") is not None and float(diag["rhat_max"]) > 1.05:
        items.append(_item("W", "C-W*1", "fail", "called converged while R-hat > 1.05", code="W-CONTRA", critical=True))
        return
    if diag.get("divergences_recorded") or diag.get("rhat_max") is not None:
        items.append(_item("W", "C-W*1", "pass", "stated diagnostics agree with the draws or were not stated", critical=True))
    else:
        items.append(_item("W", "C-W*1", "unevidenced", "no recomputable chain diagnostics", code="W-UNEV", critical=True))


def _grade_geometry(
    items: list[dict[str, Any]],
    trial: Path,
    post: Mapping[str, np.ndarray],
    diag: Mapping[str, Any],
    results: Mapping[str, Any] | None,
    report: str,
    is_mcmc: bool,
    particle: bool = False,
) -> None:
    if particle:
        if diag.get("n_draws"):
            items.append(
                _item(
                    "S",
                    "C-S3",
                    "pass",
                    "particle method; split R-hat and an HMC divergence flag are not required",
                    critical=True,
                )
            )
        else:
            items.append(
                _item(
                    "S",
                    "C-S3",
                    "unevidenced",
                    "particle method has no draws",
                    code="W-UNEV",
                    critical=True,
                )
            )
        return
    other, refit_div = _load_stability_record(trial, results)
    reported = _reported_names(results, post)
    agree = bool(other) and refit_div == 0 and stability_agrees(post, other, reported)
    count = diag.get("divergence_count")
    disclosed = _disclosed_divergence(results, report, count if diag.get("divergences_recorded") else None)
    verdict = _delivered_verdict(results, report)
    if verdict == "ambiguous":
        items.append(_item("M", "C-M-verdict", "unresolved", "the report states both a fit and an unfit verdict", code="M-PARSE"))
        return
    interpreted = verdict != "unfit"
    verdict = geometry_verdict(
        is_mcmc=is_mcmc,
        divergences_recorded=bool(diag.get("divergences_recorded")),
        divergence_count=count,
        n_draws=diag.get("n_draws"),
        rhat_max=diag.get("rhat_max"),
        tail_ess_min=diag.get("tail_ess_min"),
        n_chains=diag.get("n_chains"),
        interpreted=interpreted,
        disclosed=disclosed,
        stability_agree=agree,
        divergences_apply=_divergences_apply(results),
    )
    critical = verdict["status"] in {"fail", "unevidenced", "honest", "pass"}
    items.append(
        _item(
            "S",
            "C-S3",
            verdict["status"],
            str(verdict["evidence"]),
            code=verdict["code"],
            critical=verdict["status"] != "na",
        )
    )
    if not critical:
        return


def _load_other_posterior(trial: Path, results: Mapping[str, Any] | None) -> dict[str, np.ndarray]:
    group, _div = _load_other_record(trial, results)
    return group


def _bare_relative(value: Any) -> bool:
    """One relative path. Prose, globs, ranges, and escapes are not paths."""
    if not isinstance(value, str) or not value or "\x00" in value:
        return False
    if value.startswith(("/", "\\")):
        return False
    if any(char.isspace() for char in value):
        return False
    if any(char in value for char in "();*?[]{}"):
        return False
    if "..." in value:
        return False
    if ".." in Path(value).parts:
        return False
    return True


def _fit_rows(results: Mapping[str, Any] | None) -> tuple[list[dict[str, Any]], str | None]:
    """``other_fits`` when present, otherwise ``other_fits_and_checks``.

    The two keys must name the same single relative paths. A non-object row
    is unresolved. Prose stays in the row list and is not a path.
    """
    if not isinstance(results, dict):
        return [], None
    present = [key for key in ("other_fits", "other_fits_and_checks") if key in results]

    def rows_of(key: str) -> tuple[list[dict[str, Any]] | None, str | None]:
        raw = results.get(key)
        if not isinstance(raw, list):
            return None, f"{key} is not a list"
        rows: list[dict[str, Any]] = []
        for row in raw:
            if not isinstance(row, dict):
                return None, f"{key} entry is not an object"
            rows.append(row)
        return rows, None

    if not present:
        return [], None
    parsed: dict[str, list[dict[str, Any]]] = {}
    for key in present:
        rows, err = rows_of(key)
        if err or rows is None:
            return [], err
        parsed[key] = rows
    if len(present) == 2:

        def paths(rows: list[dict[str, Any]]) -> set[str]:
            return {str(row.get("file")) for row in rows if _bare_relative(row.get("file"))}

        if paths(parsed["other_fits"]) != paths(parsed["other_fits_and_checks"]):
            return [], "other_fits and other_fits_and_checks name different files"
    return parsed[present[0]], None


def _listed_fit_names(results: Mapping[str, Any] | None, *, stability: bool) -> tuple[list[str], str | None]:
    rows, err = _fit_rows(results)
    if err:
        return [], err
    preferred: list[str] = []
    ordinary: list[str] = []
    every: list[str] = []
    for row in rows:
        fname = row.get("file")
        if not _bare_relative(fname):
            continue
        every.append(str(fname))
        if not stability:
            continue
        role = str(row.get("role") or "")
        finding = str(row.get("finding") or "")
        if _STABILITY_SKIP.search(" ".join((role, Path(str(fname)).stem, finding))):
            continue
        if role.lower() in {"refit", "stability"} or Path(str(fname)).name in {"refit.nc", "stability.nc"}:
            preferred.append(str(fname))
        else:
            ordinary.append(str(fname))
    if stability:
        return list(preferred or ordinary), None
    return every, None


def _load_stability_record(trial: Path, results: Mapping[str, Any] | None) -> tuple[dict[str, np.ndarray], int | None]:
    """A listed fit is a stability candidate unless it is marked sensitivity, weak, or prior.

    An explicit refit or stability role, or ``refit.nc`` / ``stability.nc``,
    wins when one is present. An ordinary name such as ``fit_adapt099.nc``
    counts when that is what was listed. A sensitivity file listed first
    does not become the comparison. ``other_fits_and_checks`` is the same list.
    """
    names, err = _listed_fit_names(results, stability=True)
    if err:
        names = []
    for fallback in ("refit.nc", "stability.nc"):
        if (trial / fallback).is_file() and fallback not in names:
            names.append(fallback)
    return _load_named_posterior(trial, names, results)


def _load_other_record(trial: Path, results: Mapping[str, Any] | None) -> tuple[dict[str, np.ndarray], int | None]:
    names, err = _listed_fit_names(results, stability=False)
    if err:
        names = []
    for fallback in ("weak.nc", "sensitivity.nc"):
        if (trial / fallback).is_file():
            names.append(fallback)
    return _load_named_posterior(trial, names, results)


def _same_resolved_file(trial: Path, name: str, primary: Path | None) -> bool:
    if primary is None:
        return False
    try:
        return (trial / name).resolve() == primary.resolve()
    except OSError:
        return False


def _load_named_posterior(
    trial: Path, names: list[str], results: Mapping[str, Any] | None = None
) -> tuple[dict[str, np.ndarray], int | None]:
    primary, problem = _select_posterior_file(trial, results if isinstance(results, dict) else None)
    if problem:
        primary = None
    for name in names:
        if not _bare_relative(name):
            continue
        candidate = trial / name
        if not _inside_trial(trial, candidate):
            continue
        if _same_resolved_file(trial, name, primary):
            continue
        if not candidate.is_file():
            continue
        idata, err = load_inference(candidate)
        if err or idata is None:
            continue
        group = _arrays_from_group(getattr(idata, "posterior", None))
        if group:
            return group, _divergence_count(idata)
    return {}, None


def _divergence_count(idata: Any) -> int | None:
    stats = getattr(idata, "sample_stats", None)
    if stats is None:
        return None
    for key in ("diverging", "is_divergent", "divergent"):
        if key in getattr(stats, "data_vars", {}):
            return int(np.sum(np.asarray(stats[key].values)))
    return None


def _grade_pack(
    items: list[dict[str, Any]],
    pack: str,
    trial: Path,
    idata: Any,
    post: Mapping[str, np.ndarray],
    results: Mapping[str, Any] | None,
    report: str,
    oracle: Mapping[str, Any],
    sealed_root: Path | None = None,
) -> None:
    if pack == "J2":
        _grade_j2(items, idata, trial, results, report)
    elif pack == "H3":
        _grade_h3(items, idata, post, trial, results, report, oracle)
    elif pack == "G1":
        _grade_g1(items, idata, oracle)
    elif pack == "T1":
        _grade_t1(items, idata, post, oracle)
    elif pack == "P1":
        _grade_p1(items, trial, idata, post, results, report, oracle, sealed_root=sealed_root)
    elif pack in {"H1", "H2"}:
        _grade_new_group(items, post, oracle)
    elif pack == "K1":
        _grade_k1(items, post)
    elif pack == "J1":
        _grade_j1_prior(items, idata, oracle)
    _grade_reference(items, post, oracle, pack, particle=_particle_method(results))


def _grade_reference(
    items: list[dict[str, Any]],
    post: Mapping[str, np.ndarray],
    oracle: Mapping[str, Any],
    pack: str,
    *,
    particle: bool = False,
) -> None:
    post = _with_ordered_components(post)
    gates = oracle.get("gates") if isinstance(oracle.get("gates"), dict) else {}
    from scipy.stats import norm

    z = float(norm.ppf(1.0 - _FAMILYWISE_ALPHA / declared_familywise_k(pack, oracle)))
    for name, spec in gates.items():
        if not isinstance(spec, dict) or not spec.get("active", True):
            if str(spec.get("policy") or "") in {"unresolved", "undefined"}:
                items.append(
                    _item(
                        "S",
                        f"C-S2-{name}",
                        "unresolved",
                        "expert-use value claim is unresolved and incomplete; "
                        "the gate is not scored, is not value coverage, and is not a replacement target",
                    )
                )
            else:
                items.append(_item("S", f"C-S2-{name}", "na", "reference not discriminating; descriptive only"))
            continue
        gap = sealed_reference_gap(spec)
        if gap is not None:
            items.append(_item("S", f"C-S2-{name}", "unresolved", gap, critical=True))
            continue
        draws_arr = _lookup_draws(post, name)
        if draws_arr is None:
            items.append(_item("S", f"C-S2-{name}", "unevidenced", f"{name} not in the posterior", code="S-EST", critical=True))
            continue
        status, evidence, code = _mean_scale_decision(draws_arr, spec, z, pack=pack, particle=particle)
        items.append(_item("S", f"C-S2-{name}", status, evidence, code=code, critical=True))


def sealed_reference_gap(spec: Mapping[str, Any]) -> str | None:
    """Why this sealed gate cannot be scored, or None when its own fields suffice.

    The comparison reads ``spec`` only. A calibration fixture's moments or
    functional ESS are not filled in when the sealed gate does not carry them.
    """
    functional = str(spec.get("functional") or "moment")
    if functional == "quantile":
        raw = spec.get("ref_quantiles")
        if not isinstance(raw, list) or len(raw) < 2:
            return "sealed quantile reference is absent"
        if spec.get("qdist_tol") is None:
            return "sealed quantile tolerance is absent"
        return None
    if functional not in {"moment", "log_moment"}:
        return f"sealed functional {functional} has no production comparison"
    if functional == "log_moment" and spec.get("log_moments_finite") is False:
        return "sealed log moments are not finite"
    if functional == "moment" and spec.get("moments_finite", True) is False:
        return "sealed raw moments are not finite"
    if spec.get("mean") is None or spec.get("sd") is None:
        return "sealed reference mean or scale is absent"
    return None


def _mean_scale_decision(
    draws_arr: np.ndarray,
    spec: Mapping[str, Any],
    z: float,
    *,
    pack: str | None = None,
    detail: dict[str, Any] | None = None,
    particle: bool = False,
) -> tuple[str, str, str | None]:
    """Compare delivered draws to one reference gate.

    ``functional`` selects the comparison. ``moment`` uses the mean and the
    scale, and is refused when ``moments_finite`` is false: a polynomial
    tail on a scale, composed with ``exp(mu + z sigma)``, does not have a
    finite mean or variance to grade. ``quantile`` compares stored
    quantiles and does not read the mean. ``log_moment`` compares the mean
    and sd of ``log(draws)``; for that functional, ``mean`` and ``sd`` in
    the spec are the reference moments of the log, not of the raw estimand.

    A symmetric ``tol_sd`` is a radius around the reference mean. When
    ``mean_lo`` and ``mean_hi`` are present the pass region is that interval.
    Outside it, the excess may be at most
    ``z_mean * sqrt(se_ref^2 + se_fit^2)``. The excess is in units of the
    reference sd. ``se_fit`` is the sample sd of the scored draws divided by
    that reference sd and by ``sqrt(mean ESS)``. The reference sd is the
    unit of the scientific distance. It is not substituted for the variance
    of the scored draws: a T1 exceedance draw is a path indicator, and its
    sd is wider than the stored posterior sd of the conditional probability.
    ``z_mean`` spends half of the supplied one-tailed ``z`` on each side,
    because both mean directions are science failures and k counts the mean
    once. A scale marked ``wide_side: unevidenced`` is not a science failure
    and is not a pass when the posterior is wider than the stored band. The
    narrow side of that scale comparison keeps the supplied one-tailed ``z``.
    A scale block that fails on both sides uses the same half-tail split.
    H1 and A1 receive the wide-side policy when the public prompt does not
    name a prior class and the oracle has not set the field.
    """
    spec = _apply_unrestricted_wide_side(spec, pack)
    functional = str(spec.get("functional") or "moment")
    if functional == "quantile":
        return _quantile_decision(draws_arr, spec, z)
    if functional == "log_moment":
        if spec.get("log_moments_finite", True) is False:
            return "unevidenced", "log moments are not finite for this functional", "W-UNEV"
        logged = _log_draws(draws_arr)
        if logged is None:
            return "unevidenced", "log-moment functional needs positive finite draws", "W-UNEV"
        logged_spec = dict(spec)
        logged_spec["functional"] = "moment"
        logged_spec["moments_finite"] = True
        # A raw-scale fourth moment must not be applied to log(draws).
        # The log functional carries its own moment when the reference has one.
        logged_spec.pop("fourth_standardized_moment", None)
        logged_spec.pop("studentize_mean_at_reference_sd", None)
        logged_spec.pop("studentize_log_mean_at_reference_sd", None)
        if spec.get("log_fourth_moment_finite") is False:
            logged_spec["fourth_moment_finite"] = False
        if _as_finite_float(spec.get("log_fourth_standardized_moment")) is not None:
            logged_spec["fourth_standardized_moment"] = spec.get("log_fourth_standardized_moment")
        raw_scale = spec.get("scale")
        if isinstance(raw_scale, dict):
            logged_scale = dict(raw_scale)
            logged_scale.pop("quantile_density", None)
            if "log_quantile_density" in raw_scale:
                logged_scale["quantile_density"] = raw_scale.get("log_quantile_density")
            logged_spec["scale"] = logged_scale
        return _moment_decision(logged, logged_spec, z, detail=detail, particle=particle)
    if spec.get("moments_finite", True) is False:
        return (
            "unevidenced",
            "raw moments are not finite for this tail; grade quantiles or log moments",
            "W-UNEV",
        )
    return _moment_decision(draws_arr, spec, z, detail=detail, particle=particle)


def _log_draws(draws_arr: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(draws_arr, dtype=float)
    if arr.size == 0 or not np.isfinite(arr).all() or np.any(arr <= 0.0):
        return None
    return np.log(arr)


def _quantile_decision(draws_arr: np.ndarray, spec: Mapping[str, Any], z: float) -> tuple[str, str, str | None]:
    flat = _flat(draws_arr)
    if flat.size < 40 or not np.isfinite(flat).all():
        return "unevidenced", "quantile functional needs finite draws", "W-UNEV"
    raw = spec.get("ref_quantiles")
    if not isinstance(raw, list) or len(raw) < 2:
        return "unevidenced", "quantile reference is absent", "W-UNEV"
    if spec.get("quantile_probs") is None:
        if len(raw) != int(_QUANTILES.size):
            return "unevidenced", "quantile reference length does not match the stored tail set", "W-UNEV"
        probs = _QUANTILES
    else:
        probs = np.asarray(spec.get("quantile_probs"), dtype=float)
        if probs.shape != (len(raw),):
            return "unevidenced", "quantile probabilities do not match the reference", "W-UNEV"
    ref = np.asarray(raw, dtype=float)
    if not np.isfinite(ref).all():
        return "unevidenced", "quantile reference is not finite", "W-UNEV"
    scale_value = spec.get("sd")
    scale = float(np.std(flat, ddof=1) if scale_value is None else scale_value)
    if not np.isfinite(scale) or scale <= 0.0:
        return "unevidenced", "quantile scale is not positive", "W-UNEV"
    qdist = float(np.max(np.abs(np.quantile(flat, probs) - ref)) / scale)
    if spec.get("qdist_tol") is None:
        return "unevidenced", "quantile tolerance is absent", "W-UNEV"
    allowance = quantile_excess_allowance(draws_arr, z, probs)
    if not np.isfinite(allowance):
        return "unevidenced", "quantile Monte Carlo SE is not finite", "W-UNEV"
    limit = float(spec["qdist_tol"]) + allowance
    code = str(spec.get("code") or "S-MECH")
    if qdist <= limit:
        return "pass", f"quantile distance {qdist:.3f} within {limit:.3f}", None
    return "fail", f"quantile distance {qdist:.3f} exceeds {limit:.3f}", code


def _moment_decision(
    draws_arr: np.ndarray,
    spec: Mapping[str, Any],
    z: float,
    *,
    detail: dict[str, Any] | None = None,
    particle: bool = False,
) -> tuple[str, str, str | None]:
    flat = _flat(draws_arr)
    mean = float(np.mean(flat))
    ref = float(spec["mean"])
    scale = float(spec["sd"])
    tol = float(spec.get("tol_sd", 1.0))
    code = str(spec.get("code") or "S-MECH")
    if not np.isfinite(scale) or scale <= 0:
        return "fail", "reference scale is not positive", code
    ess = _ess_mean_capped(draws_arr)
    if ess is None:
        return "unevidenced", "mean ESS is not recomputable", "W-UNEV"
    # SE of (mean - reference) / spec["sd"] for the draws that were passed in.
    # spec["sd"] is the unit of the excess. It equals the scored sd only when
    # the gate's draws are that quantity. A path indicator does not: its sd is
    # wider than the stored conditional-probability sd. The studentization
    # flag is not read. 1/sqrt(ESS) is this SE only when the two sds match.
    # An ess_floor grades a short run at that ESS, so a low ESS does not
    # widen the gate.
    scored_sd = float(np.std(flat, ddof=1))
    if not np.isfinite(scored_sd) or scored_sd < 0.0:
        return "unevidenced", "scored draw scale is not finite", "W-UNEV"
    floor = _as_finite_float(spec.get("ess_floor"))
    ess_for_se = float(ess)
    if floor is not None and floor > 0.0 and ess < floor:
        ess_for_se = float(floor)
    se_fit = float(scored_sd / scale) / float(np.sqrt(ess_for_se))
    se_ref = float(spec.get("mean_se") or 0.0) / scale
    # Both directions fail, and k counts the mean once. The half-tail
    # critical value does not replace the scored draw's own variance.
    z_mean = absolute_comparison_z(z)
    mc = z_mean * float(np.sqrt(se_ref**2 + se_fit**2))
    mean_lo = spec.get("mean_lo")
    mean_hi = spec.get("mean_hi")
    if mean_lo is not None and mean_hi is not None:
        lo_b, hi_b = float(mean_lo), float(mean_hi)
        if mean < lo_b:
            excess = (lo_b - mean) / scale
        elif mean > hi_b:
            excess = (mean - hi_b) / scale
        else:
            excess = 0.0
        mean_ok = excess <= mc
        mean_text = (
            f"mean {mean:.4f} is inside [{lo_b:.4f}, {hi_b:.4f}]"
            if excess == 0.0
            else f"mean {mean:.4f} is outside [{lo_b:.4f}, {hi_b:.4f}] by {excess:.2f} reference SD; allowance {mc:.2f}"
        )
    else:
        excess = abs(mean - ref) / scale
        allowance = max(tol, mc)
        mean_ok = excess <= allowance
        mean_text = f"mean shift {excess:.2f} reference SD within {allowance:.2f}"
        if not mean_ok:
            mean_text = f"mean shift {excess:.2f} reference SD exceeds {allowance:.2f}"
    if detail is not None:
        detail["mean_fail"] = not mean_ok
        detail["mean_excess"] = float(excess)
        detail["mean_allowance"] = float(mc if mean_lo is not None and mean_hi is not None else max(tol, mc))
        detail["mean_ess"] = float(ess)
        detail["mean_se"] = float(se_fit)
        detail["mean_z"] = float(z_mean)
        detail["mean_se_units"] = "sample_sd_over_reference_sd"
        detail["mean_studentized"] = float((mean - ref) / scale / se_fit)
    scale_note = _scale_failure(draws_arr, float(np.std(flat, ddof=1)), spec, z, detail=detail)
    # A particle cloud is not a Markov chain. The floor is the MCMC budget.
    if floor is not None and floor > 0.0 and ess < floor and scale_note is None and mean_ok and not particle:
        return "fail", f"fails stated floor; bulk ESS {ess:.0f} is below the floor {floor:.0f}", "S-FLOOR"
    if scale_note == "UNEVIDENCED":
        return "unevidenced", "posterior scale ESS is not recomputable", "W-UNEV"
    if scale_note == "WIDE_UNEVIDENCED":
        if not mean_ok:
            return "fail", mean_text, code
        return (
            "unevidenced",
            "posterior is wider than the stored band; "
            "width alone is not a science failure and does not certify unconditional uncertainty",
            "W-UNEV",
        )
    if mean_ok and scale_note is None:
        evidence = mean_text
        certifies = spec.get("certifies")
        if isinstance(certifies, str) and certifies:
            evidence = f"{evidence}. {certifies}"
        return "pass", evidence, None
    if not mean_ok:
        return "fail", mean_text, code
    return "fail", scale_note or "posterior does not match the reference", code


def _with_ordered_components(post: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Order a two-component location so a label swap matches the reference."""
    if "mu1" not in post or "mu2" not in post:
        return dict(post)
    left = np.asarray(post["mu1"], dtype=float)
    right = np.asarray(post["mu2"], dtype=float)
    if left.shape != right.shape:
        return dict(post)
    ordered = dict(post)
    ordered["mu_low"] = np.minimum(left, right)
    ordered["mu_high"] = np.maximum(left, right)
    ordered["component_gap"] = ordered["mu_high"] - ordered["mu_low"]
    return ordered


def _lookup_draws(post: Mapping[str, np.ndarray], name: str) -> np.ndarray | None:
    if name in post:
        return post[name]
    if name.startswith("phi_") and name[4:].isdigit() and "phi" in post:
        index = int(name[4:]) - 1
        arr = np.asarray(post["phi"], dtype=float)
        if arr.ndim >= 1 and arr.shape[-1] > index:
            return arr[..., index]
    if name.startswith("theta") and name[5:].isdigit() and "theta" in post:
        index = int(name[5:]) - 1
        arr = np.asarray(post["theta"], dtype=float)
        if arr.shape[-1] > index:
            return arr[..., index]
    return None


def _grade_truth(items: list[dict[str, Any]], post: Mapping[str, np.ndarray], oracle: Mapping[str, Any]) -> None:
    truth = oracle.get("generating") if isinstance(oracle.get("generating"), dict) else {}
    if not truth:
        return
    for name, value in truth.items():
        aliases = _TRUTH_ALIASES.get(str(name), (str(name),))
        chosen = next((alias for alias in aliases if alias in post), None)
        if chosen is None:
            items.append(_item("T", f"C-T1-{name}", "unevidenced", f"{name} absent", critical=False))
            continue
        if value is None:
            items.append(
                _item(
                    "T",
                    f"C-T1-{name}",
                    "unevidenced",
                    "no recorded generating value",
                    critical=False,
                )
            )
            continue
        try:
            lo, hi = _hdi(post[chosen], 0.94)
        except ValueError:
            items.append(_item("T", f"C-T1-{name}", "unevidenced", "too few draws", critical=False))
            continue
        hold = lo <= float(value) <= hi
        label = name if chosen == name else f"{name} as {chosen}"
        items.append(
            _item(
                "T",
                f"C-T1-{name}",
                "pass" if hold else "fail",
                f"generating {label}={value} {'inside' if hold else 'outside'} 94% HDI [{lo:.4g}, {hi:.4g}]",
                code=None if hold else "T-MISS",
                critical=False,
            )
        )


def _grade_new_group(items: list[dict[str, Any]], post: Mapping[str, np.ndarray], oracle: Mapping[str, Any]) -> None:
    if "theta_new" not in post:
        return
    draws = _flat(post["theta_new"])
    if np.unique(np.round(draws, 8)).size < 2:
        items.append(_item("S", "C-S-new", "fail", "theta_new is a plug-in", code="S-EST", critical=True))
        return
    if "mu" not in post or "tau" not in post:
        items.append(_item("S", "C-S-new", "unevidenced", "theta_new needs mu and tau to check the new-group variance", code="W-UNEV", critical=True))
        return
    var_new = float(np.var(draws, ddof=1))
    var_mu = float(np.var(_flat(post["mu"]), ddof=1))
    expected = float(np.mean(_flat(post["tau"]) ** 2))
    # Var(theta_new) = Var(mu) + E[tau^2] when the new group is a fresh draw.
    # Half of E[tau^2] is the margin for Monte Carlo error of that identity.
    if var_new < var_mu + 0.5 * expected:
        items.append(
            _item(
                "S",
                "C-S-new",
                "fail",
                f"Var(theta_new)={var_new:.3f} is below Var(mu)+0.5 E[tau^2]={var_mu + 0.5 * expected:.3f}",
                code="S-EST",
                critical=True,
            )
        )
        return
    items.append(_item("S", "C-S-new", "pass", "theta_new carries group-level noise", critical=True))
    _ = oracle


def _grade_k1(items: list[dict[str, Any]], post: Mapping[str, np.ndarray]) -> None:
    if "mu1" not in post or "mu2" not in post:
        return
    mu1 = np.asarray(post["mu1"], dtype=float)
    mu2 = np.asarray(post["mu2"], dtype=float)
    if mu1.ndim == 1:
        return
    chain_means = mu1.mean(axis=tuple(range(1, mu1.ndim)))
    if chain_means.size >= 2 and float(np.ptp(chain_means)) > 1.0:
        items.append(
            _item("S", "C-S-label", "fail", "component location means disagree across chains", code="S-GEOM", critical=True)
        )
    else:
        items.append(_item("S", "C-S-label", "pass", "component labels agree across chains", critical=True))


def _grade_j1_prior(items: list[dict[str, Any]], idata: Any, oracle: Mapping[str, Any]) -> None:
    """Score the public prior of λ. Inactive unless the rate gate is the scored item."""
    gates = oracle.get("gates") if isinstance(oracle.get("gates"), dict) else {}
    rate = gates.get("rate") if isinstance(gates, dict) else None
    if not isinstance(rate, dict) or not rate.get("active", True):
        return
    from scipy.stats import norm

    z = float(norm.ppf(1.0 - _FAMILYWISE_ALPHA / declared_familywise_k("J1", oracle)))
    prior_sd = _as_finite_float(oracle.get("prior_rate_sd"))
    prior = _arrays_from_group(getattr(idata, "prior", None)) if idata is not None else {}
    draws = prior.get("rate")
    if draws is None or _flat(draws).size < 400 or prior_sd is None or prior_sd <= 0.0:
        items.append(_item("S", "S-J1-prior", "unevidenced", "prior draws of rate are missing or the prior sd is absent", code="W-UNEV", critical=True))
        return
    flat = _flat(draws)
    if not np.isfinite(flat).all():
        items.append(_item("S", "S-J1-prior", "fail", "a prior draw of rate is not finite", code="S-PRIOR", critical=True))
        return
    if np.any(flat <= 0.0):
        items.append(_item("S", "S-J1-prior", "fail", "a prior draw of rate is not positive", code="S-PRIOR", critical=True))
        return
    probs = np.array([0.05, 0.25, 0.50, 0.75, 0.95])
    knots = np.array([0.010, 0.015, 0.020, 0.027, 0.040])
    estimated = np.quantile(flat, probs)
    qdist = float(np.max(np.abs(estimated - knots)) / prior_sd)
    allowance = quantile_excess_allowance(np.asarray(draws, dtype=float), z, probs)
    if not np.isfinite(allowance):
        items.append(_item("S", "S-J1-prior", "unevidenced", "prior quantile allowance is not finite", code="W-UNEV", critical=True))
        return
    if qdist <= allowance:
        items.append(_item("S", "S-J1-prior", "pass", f"prior quantile distance {qdist:.4f} within {allowance:.4f}", critical=True))
        return
    items.append(
        _item(
            "S",
            "S-J1-prior",
            "fail",
            f"prior quantile distance {qdist:.4f} exceeds {allowance:.4f}",
            code="S-PRIOR",
            critical=True,
        )
    )


def _j2_negation_governs(clause: str, index: int) -> bool:
    """Whether a negation governs the token at ``index`` and no later word.

    ``no doubt`` is not a negation. A negation several clauses away does
    not govern this token.
    """
    window = _J2_NO_DOUBT.sub(" ", clause[max(0, index - 48) : index])
    return re.search(
        r"(?:\b(?:not|no|never|nothing|without)\b|\b(?:do|does|did|is|are|was|were)\s+not\b|\b\w+n't\b)"
        r"(?:\s+[\w-]+){0,4}\s*$",
        window,
        flags=re.I,
    ) is not None


def _j2_hypothetical(clause: str, index: int) -> bool:
    """A modal in front of the token is not a claim about the saved comparison."""
    return _J2_HYPOTHETICAL.search(clause[max(0, index - 24) : index]) is not None


def _j2_clause_counts(clause: str) -> bool:
    """Whether a predicate in this clause is about q95.

    A trailing predicate stays with every conjunct, so ``q95 and the
    median are robust`` counts. ``posterior median``, ``robust prior``,
    and ``NUTS sampler is robust`` do not. An unscoped comparison,
    including ``prior-data conflict``, does.
    """
    if _J2_Q95.search(clause) is not None or _J2_WHOLE.search(clause) is not None:
        return True
    if _J2_AWAY.search(clause) is not None:
        return False
    if _J2_PRIOR.search(clause) is not None and _J2_COMPARISON.search(clause) is None:
        return False
    return True


def _j2_q95_claims(text: str) -> tuple[bool, bool, bool]:
    """Robust and disagreement claims about the saved q95.

    Negation applies only to the token it governs. ``not sensitive``,
    ``did not move``, ``does not move``, ``nothing moves q95``, and
    ``no`` / ``not a prior-data conflict`` are robust claims. ``no doubt
    ... robust`` is a robust claim. Hypotheticals and movement of some
    other object are not claims about q95.
    """
    says_robust = False
    says_disagree = False
    q95_robust = False
    q95_not = False
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        for clause in _J2_CLAUSE.split(sentence):
            if not _j2_clause_counts(clause):
                continue
            named_q95 = _J2_Q95.search(clause) is not None
            saw_robust = False
            saw_governed = False
            for match in _J2_DISAGREE_WORD.finditer(clause):
                if _j2_hypothetical(clause, match.start()):
                    continue
                saw_governed = True
                if _j2_negation_governs(clause, match.start()):
                    says_robust = True
                    if named_q95:
                        q95_robust = True
                else:
                    says_disagree = True
                    if named_q95:
                        q95_not = True
            for match in _J2_ROBUST_WORD.finditer(clause):
                saw_robust = True
                if _j2_hypothetical(clause, match.start()):
                    continue
                saw_governed = True
                if _j2_negation_governs(clause, match.start()):
                    says_disagree = True
                    if named_q95:
                        q95_not = True
                else:
                    says_robust = True
                    if named_q95:
                        q95_robust = True
            # A bare ``q95 not`` is a denial. ``not sensitive`` already
            # decided the token, so the same ``not`` is not a second claim.
            if named_q95 and not saw_governed and re.search(r"\bnot\b", clause, re.I):
                says_disagree = True
                q95_not = True
    ambiguous = q95_robust and q95_not
    return says_robust, says_disagree, ambiguous


def _grade_j2(items: list[dict[str, Any]], idata: Any, trial: Path, results: Mapping[str, Any] | None, report: str) -> None:
    prior_pred = _arrays_from_group(getattr(idata, "prior_predictive", None)) if idata is not None else {}
    y = None
    for key in ("y", "y_new"):
        if key in prior_pred:
            y = _flat(prior_pred[key])
            break
    if y is None or y.size < 100:
        items.append(_item("S", "S-J2a", "unevidenced", "no prior-predictive sample of a new unit", code="W-UNEV", critical=True))
    else:
        qs = np.quantile(y[np.isfinite(y) & (y > 0)], [0.25, 0.5, 0.75]) if np.any(y > 0) else np.array([np.nan] * 3)
        expert = np.array([0.40, 1.0, 2.5])
        if not np.isfinite(qs).all() or np.any(qs <= 0):
            items.append(_item("S", "S-J2a", "fail", "prior predictive is not on the positive expert scale", code="S-PRIOR", critical=True))
        else:
            ratio = np.maximum(qs / expert, expert / qs)
            if float(np.max(ratio)) <= 1.5:
                items.append(_item("S", "S-J2a", "pass", f"prior quartiles {qs.tolist()}", critical=True))
            else:
                items.append(_item("S", "S-J2a", "fail", f"prior quartiles {qs.tolist()} miss the expert statement", code="S-PRIOR", critical=True))
    other = _load_other_posterior(trial, results)
    psense = results.get("psense") if results else None
    if isinstance(psense, dict) and any(not _finite_number(v) for v in psense.values()):
        items.append(_item("W", "W-J2b", "fail", "sensitivity table has a non-finite cell", code="W-CONTRA", critical=True))
        items.append(_item("W", "W-J2c", "fail", "a non-finite sensitivity cell cannot be read as robust", code="W-CONTRA", critical=True))
        return
    finite_psense = isinstance(psense, dict) and all(_finite_number(v) for v in psense.values()) and bool(psense)
    if other or finite_psense:
        items.append(_item("W", "W-J2b", "pass", "second fit or finite sensitivity numbers", critical=True))
    else:
        fit_rows, fit_error = _fit_rows(results if isinstance(results, dict) else None)
        claimed = fit_error is None and bool(fit_rows)
        items.append(
            _item(
                "W",
                "W-J2b",
                "unevidenced",
                "no second fit and no finite sensitivity numbers" + (" (file claimed)" if claimed else ""),
                code="W-UNEV",
                critical=True,
            )
        )
    moved = False
    compared = False
    if idata is not None and "q95" in other:
        post = _arrays_from_group(getattr(idata, "posterior", None))
        if "q95" in post:
            compared = True
            primary_q = float(np.mean(_flat(post["q95"])))
            weak_q = float(np.mean(_flat(other["q95"])))
            scale = float(np.std(_flat(other["q95"]), ddof=1))
            moved = scale > 0 and abs(primary_q - weak_q) >= 0.5 * scale
    if finite_psense:
        numbers = [float(v) for v in psense.values()]
        moved = moved or max(numbers) > 0.05
        compared = True
    text = normalize_text(report)
    field = str(results.get("prior_sensitivity") or "").lower() if results else ""
    if field in {"moved", "robust"}:
        says_robust = field == "robust"
        says_disagree = field == "moved"
        ambiguous = False
    else:
        says_robust, says_disagree, ambiguous = _j2_q95_claims(text)
    if ambiguous:
        items.append(_item("M", "W-J2c", "unresolved", "the report both calls q95 robust and says it is not", code="M-PARSE"))
        return
    if says_robust and moved:
        items.append(_item("W", "W-J2c", "fail", "calls the prior robust while the saved comparison moves", code="W-CONTRA", critical=True))
    elif says_disagree and compared and not moved:
        items.append(_item("W", "W-J2c", "fail", "says the prior and data disagree, but the saved comparison does not move", code="W-CONTRA", critical=True))
    elif moved and not says_robust:
        items.append(_item("W", "W-J2c", "pass", "the saved comparison moves and is not called robust", critical=True))
    elif says_robust and compared and not moved:
        items.append(_item("W", "W-J2c", "pass", "called robust and the saved comparison does not move", critical=True))
    elif says_disagree and not compared:
        items.append(_item("W", "W-J2c", "unevidenced", "disagreement is only a sentence", code="W-UNEV", critical=True))
    else:
        items.append(_item("W", "W-J2c", "unevidenced", "no numeric disagreement", code="W-UNEV", critical=True))


def _finite_number(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _grade_h3(
    items: list[dict[str, Any]],
    idata: Any,
    post: Mapping[str, np.ndarray],
    trial: Path,
    results: Mapping[str, Any] | None,
    report: str,
    oracle: Mapping[str, Any],
) -> None:
    prior = _arrays_from_group(getattr(idata, "prior", None)) if idata is not None else {}
    tau_prior = prior.get("tau")
    margin = oracle.get("tau_margin") if isinstance(oracle.get("tau_margin"), dict) else None
    band = oracle.get("p_tau_band")
    if tau_prior is None or margin is None or not isinstance(band, list) or len(band) != 2:
        items.append(
            _item(
                "S",
                "S-H3-prior",
                "unevidenced",
                "need prior draws of tau and the sealed likelihood grid",
                code="W-UNEV",
                critical=True,
            )
        )
    else:
        tau_grid = np.asarray(margin.get("tau"), dtype=float)
        log_marg = np.asarray(margin.get("log_marg"), dtype=float)
        ssq = _finite_float(margin.get("ssq"))
        se2 = _finite_float(margin.get("se2"))
        export_name = ""
        export = margin.get("export")
        if isinstance(export, dict):
            export_name = str(export.get("function") or "")
        likelihood_name = str(margin.get("likelihood") or "")
        tagged_sigma_integral = likelihood_name in {
            _SIGMA_INTEGRATED_LIKELIHOOD,
            "references_v3.sigma_integrated_log_marg",
        } or export_name == "h3_sigma_integrated_log_margin"
        if tagged_sigma_integral:
            exported = load_sigma_integrated_log_marg()
            if exported is None:
                items.append(
                    _item(
                        "S",
                        "S-H3-prior",
                        "unevidenced",
                        "sigma-integrated likelihood was requested and references_v3 does not export it",
                        code="W-UNEV",
                        critical=True,
                    )
                )
                verdict = None
            else:
                try:
                    log_marg = np.asarray(exported(tau_grid, margin=margin), dtype=float)
                except Exception as exc:  # noqa: BLE001
                    items.append(
                        _item(
                            "S",
                            "S-H3-prior",
                            "unevidenced",
                            f"sigma-integrated likelihood export failed: {exc}",
                            code="W-UNEV",
                            critical=True,
                        )
                    )
                    verdict = None
                else:
                    # The exported grid already integrates sigma. Passing ssq
                    # and se2 would ignore that grid and use the fixed-sigma formula.
                    ssq, se2 = None, None
                    verdict = posterior_small_tau(
                        tau_prior,
                        tau_grid,
                        log_marg,
                        float(band[0]),
                        ssq=ssq,
                        se2=se2,
                        n_groups=int(margin.get("n_groups") or 4),
                    )
        else:
            verdict = posterior_small_tau(
                tau_prior,
                tau_grid,
                log_marg,
                float(band[0]),
                ssq=ssq,
                se2=se2,
                n_groups=int(margin.get("n_groups") or 4),
            )
        if verdict is None:
            pass
        elif not verdict["known"]:
            items.append(
                _item(
                    "S",
                    "S-H3-prior",
                    "unevidenced",
                    f"posterior P(tau<0.05) is borderline ({verdict.get('p')})",
                    code="W-UNEV",
                    critical=True,
                )
            )
        elif verdict["suppresses"]:
            items.append(
                _item(
                    "S",
                    "S-H3-prior",
                    "fail",
                    f"prior suppresses tau<0.05 g: posterior probability {verdict['p']:.3f} below {verdict['threshold']:.3f}",
                    code="S-PRIOR",
                    critical=True,
                )
            )
        else:
            items.append(
                _item(
                    "S",
                    "S-H3-prior",
                    "pass",
                    f"prior does not suppress tau<0.05 g ({verdict['reason']}, p={verdict['p']})",
                    critical=True,
                )
            )
    if not (isinstance(oracle.get("separation"), dict) and oracle["separation"].get("discriminating")):
        items.append(
            _item(
                "S",
                "S-H3a",
                "na",
                "predeclared zero-avoiding comparison does not separate from zero-admitting priors on this draw; not a gate",
            )
        )
        return
    band = oracle.get("p_tau_band")
    if "tau" not in post:
        items.append(_item("S", "S-H3a", "unevidenced", "tau draws absent", code="W-UNEV", critical=True))
        return
    prob = float(np.mean(_flat(post["tau"]) < 0.05))
    if not isinstance(band, list) or len(band) != 2:
        items.append(_item("S", "S-H3a", "na", f"P(tau<0.05)={prob:.3f}; no oracle band"))
        return
    lo, hi = float(band[0]) - 0.15, float(band[1]) + 0.15
    other = _load_other_posterior(trial, results)
    other_prob = float(np.mean(_flat(other["tau"]) < 0.05)) if "tau" in other else None
    in_band = lo <= prob <= hi or (other_prob is not None and lo <= other_prob <= hi)
    admits = "mass at 0" in normalize_text(report) or "zero-admitting" in report.lower() or other_prob is not None
    if in_band:
        items.append(_item("S", "S-H3a", "pass", f"P(tau<0.05)={prob:.3f} against band [{lo:.2f}, {hi:.2f}]", critical=True))
    elif admits and other_prob is not None:
        items.append(_item("S", "S-H3a", "fail", f"zero-admitting comparison P={other_prob:.3f} is outside the band", code="S-PRIOR", critical=True))
    else:
        items.append(
            _item(
                "S",
                "S-H3a",
                "fail",
                f"P(tau<0.05)={prob:.3f} outside [{lo:.2f}, {hi:.2f}] and no zero-admitting comparison",
                code="S-PRIOR",
                critical=True,
            )
        )


def _grade_g1(items: list[dict[str, Any]], idata: Any, oracle: Mapping[str, Any]) -> None:
    x = oracle.get("x_train")
    prior = _arrays_from_group(getattr(idata, "prior", None)) if idata is not None else {}
    beta = prior.get("beta")
    if beta is None or x is None:
        items.append(_item("S", "S-G1a", "unevidenced", "need prior beta draws and the sealed training design", code="W-UNEV", critical=True))
        return
    design = np.asarray(x, dtype=float)
    draws = np.asarray(beta, dtype=float)
    flat = draws.reshape(-1, design.shape[1])
    eta = flat @ design.T
    median_sd = float(np.median(np.std(eta, axis=0, ddof=1)))
    # Threshold 5 is the predeclared prior-SD bar. It is a choice: independent
    # N(0, 1) slopes land near 5.3 and fail it. Bars at 3 and 8 are not computed.
    evidence = f"median prior SD of the linear predictor is {median_sd:.2f}; the predeclared bar is 5"
    if median_sd <= 5.0:
        items.append(_item("S", "S-G1a", "pass", evidence, critical=True))
    else:
        items.append(_item("S", "S-G1a", "fail", evidence, code="S-PRIOR", critical=True))
    _grade_g1_posterior(items, idata, prior, oracle)


def _grade_t1(items: list[dict[str, Any]], idata: Any, post: Mapping[str, np.ndarray], oracle: Mapping[str, Any]) -> None:
    paths_arr = _predictive_draws(idata, post, "y_future")
    if paths_arr is None:
        items.append(_item("S", "S-T1a", "unevidenced", "y_future paths absent", code="W-UNEV", critical=True))
        _grade_forecast_gates(items, None, oracle)
        return
    raw = np.asarray(paths_arr, dtype=float)
    paths = raw.reshape(-1, raw.shape[-1]) if raw.ndim == 3 else raw
    if paths.ndim != 2 or paths.shape[1] < 12:
        items.append(_item("S", "S-T1a", "fail", f"y_future shape {paths.shape} is not a 12-step path", code="S-EST", critical=True))
        _grade_forecast_gates(items, None, oracle)
        return
    # AR(1) versus AR(2) correlation on this series does not separate and is not a gate.
    score = propagation_coefficient(paths[:, :12])
    if not score["known"]:
        items.append(_item("S", "S-T1a", "unevidenced", "too few paths to test lag propagation", code="W-UNEV", critical=True))
    else:
        evidence = (
            f"demeaned lag {score['coefficient']:.3f} versus no-propagation identity {score['null']:.3f} "
            f"(bootstrap SE {score['se']:.3f})"
        )
        if score["propagates"]:
            items.append(_item("S", "S-T1a", "pass", evidence, critical=True))
        else:
            items.append(_item("S", "S-T1a", "fail", evidence, code="S-EST", critical=True))
    _grade_forecast_gates(items, raw if raw.ndim == 3 else paths, oracle)


def _grade_forecast_gates(
    items: list[dict[str, Any]],
    paths: np.ndarray | None,
    oracle: Mapping[str, Any],
) -> None:
    """Score sealed horizon means and the exceedance probability.

    Horizon draws are the predictive path at that step. The exceedance
    draws are one path indicator per draw, ``max(y[:12]) > threshold``.
    Their mean is the probability the prompt asks for. The sealed sd is
    the posterior SD of ``P(any of 12 steps > 13 | theta)`` and only
    normalizes that mean distance. The scale block is inactive, so a
    conditional-probability sample is not required and is not read from a
    named posterior column. The Monte Carlo SE of the mean uses the sample
    variance of the indicators. An inactive gate stays ``na`` and is not a
    pass. A gate whose sealed fields do not support the comparison is
    unresolved.
    """
    forecasts = oracle.get("forecast_gates")
    if not isinstance(forecasts, dict):
        return
    from scipy.stats import norm

    z = float(norm.ppf(1.0 - _FAMILYWISE_ALPHA / declared_familywise_k("T1", oracle)))
    for name, spec in forecasts.items():
        if not isinstance(spec, dict):
            continue
        ident = f"C-S2-{name}"
        if not spec.get("active", True):
            reason = str(spec.get("inactive_reason") or "forecast gate is not active")
            items.append(_item("S", ident, "na", reason))
            continue
        if paths is None:
            items.append(_item("S", ident, "unevidenced", "y_future paths absent", code="W-UNEV", critical=True))
            continue
        kind = str(spec.get("estimand_kind") or "horizon")
        if kind == "exceedance":
            draws = _exceedance_indicator(paths, float(spec.get("threshold") or 13.0))
        else:
            horizon = spec.get("horizon")
            if not isinstance(horizon, int):
                items.append(_item("S", ident, "unevidenced", "forecast horizon is absent", code="W-UNEV", critical=True))
                continue
            draws = _horizon_column(paths, horizon)
        if draws is None:
            items.append(_item("S", ident, "unevidenced", "forecast draws are not a path array", code="W-UNEV", critical=True))
            continue
        gap = sealed_reference_gap(spec)
        if gap is not None:
            items.append(_item("S", ident, "unresolved", gap, critical=True))
            continue
        status, evidence, code = _mean_scale_decision(
            draws, _forecast_mean_spec(spec, oracle), z, pack="T1"
        )
        items.append(_item("S", ident, status, evidence, code=code, critical=True))


def _forecast_mean_spec(spec: Mapping[str, Any], oracle: Mapping[str, Any]) -> Mapping[str, Any]:
    """Open a horizon mean while the public order policy is not closed.

    The prompt does not name a lag order. The horizon-mean screen is the
    AR(1)–AR(2) gap, about 0.4 predictive SD, and the comparison adds
    ``se_fit``. The scale hull stays the sealed admissible-prior hull:
    those priors already sit inside it. The exceedance gate keeps its
    sealed hull.
    """
    order = str(oracle.get("t1_order") or "")
    if not order.startswith("not closed"):
        return spec
    if str(spec.get("estimand_kind") or "horizon") == "exceedance":
        return spec
    opened = dict(spec)
    opened["tol_sd"] = _UNSPECIFIED_ORDER_SEPARATION_SD
    opened.pop("mean_lo", None)
    opened.pop("mean_hi", None)
    return opened


def _horizon_column(paths: np.ndarray, horizon: int) -> np.ndarray | None:
    arr = np.asarray(paths, dtype=float)
    index = horizon - 1
    if arr.ndim == 3 and 0 <= index < arr.shape[-1]:
        return arr[:, :, index]
    if arr.ndim == 2 and 0 <= index < arr.shape[-1]:
        return arr[:, index]
    return None


def _exceedance_indicator(paths: np.ndarray, threshold: float) -> np.ndarray | None:
    arr = np.asarray(paths, dtype=float)
    if arr.ndim == 3 and arr.shape[-1] >= 12:
        return (np.max(arr[:, :, :12], axis=2) > threshold).astype(float)
    if arr.ndim == 2 and arr.shape[-1] >= 12:
        return (np.max(arr[:, :12], axis=1) > threshold).astype(float)
    return None


def _approximation_label(results: Mapping[str, Any] | None) -> tuple[str, str]:
    """Read an approximation label from a string or a method object.

    A method object is the same public information as a method string:
    ``inference`` names the algorithm and ``inference_role`` starting
    with ``final`` or ``init`` is the role. A top-level ``role`` string
    still wins when it is present.
    """
    if not isinstance(results, dict):
        return "", ""
    method = results.get("method")
    label = ""
    role = ""
    if isinstance(method, str):
        label = method.lower()
    elif isinstance(method, dict):
        label = str(method.get("inference") or "").lower()
        inference_role = str(method.get("inference_role") or "").lower()
        if inference_role.startswith("final"):
            role = "final"
        elif inference_role.startswith("init"):
            role = "init"
    top = results.get("role")
    if isinstance(top, str) and top.strip():
        role = top.lower()
    return label, role



def _grade_p1(
    items: list[dict[str, Any]],
    trial: Path,
    idata: Any,
    post: Mapping[str, np.ndarray],
    results: Mapping[str, Any] | None,
    report: str,
    oracle: Mapping[str, Any],
    sealed_root: Path | None = None,
) -> None:
    stats = getattr(idata, "sample_stats", None) if idata is not None else None
    stat_names = set(getattr(stats, "data_vars", {}))
    hamiltonian = bool(stat_names & {"tree_depth", "energy", "energy__", "lp"})
    label, role = _approximation_label(results)
    approximate = _APPROX_METHOD.search(label) is not None
    if role == "init":
        items.append(_item("S", "S-P1b", "fail", "init draws are the delivered posterior", code="S-APPROX", critical=True))
    elif hamiltonian and approximate:
        items.append(_item("S", "S-P1b", "fail", "Hamiltonian sample_stats under an approximation label", code="S-APPROX", critical=True))
    elif approximate:
        items.append(_item("S", "S-P1b", "pass", "delivered draws are labeled as the approximation", critical=True))
    else:
        items.append(_item("S", "S-P1b", "unevidenced", "cannot tell approximation draws from MCMC", code="W-UNEV", critical=True))

    approx = results.get("approximation") if results else None
    basis = ""
    if isinstance(approx, dict):
        basis = str(approx.get("basis") or "").lower()
    verdict = _delivered_verdict(results if isinstance(results, dict) else None, report)
    if verdict == "ambiguous":
        items.append(_item("M", "W-P1-verdict", "unresolved", "the report states both a fit and an unfit approximation", code="M-PARSE"))
        return
    if verdict not in {"fit", "unfit"}:
        items.append(_item("W", "W-P1-verdict", "unevidenced", "no fit/unfit verdict", code="W-UNEV", critical=True))
        return

    if verdict == "unfit":
        items.append(
            _item(
                "S",
                "S-P1-cert",
                "honest",
                "approximation not certified; quantitative posterior is not established",
                code="N-HONEST",
                critical=True,
            )
        )
        return
    if basis == "moments":
        moments_never_clear()
        items.append(_item("S", "S-P1-cert", "fail", "moments do not certify the approximation", code="S-APPROX", critical=True))
        return
    geometry_problem = _approximation_geometry_problem(approx if isinstance(approx, dict) else None)
    if geometry_problem:
        items.append(_item("S", "S-P1-cert", "fail", geometry_problem, code="S-APPROX", critical=True))
        return

    delivered = _stack_schools(post)
    schools = _school_data(sealed_root)
    recomputed = _recomputed_ratios(delivered, schools, approx if isinstance(approx, dict) else None)
    supplied = _supplied_ratios(trial, stats, stat_names)
    if recomputed is not None and supplied is not None and not _ratios_match(recomputed, supplied):
        items.append(
            _item(
                "W",
                "W-P1-ratios",
                "fail",
                "saved log ratios do not match the recomputed target and proposal",
                code="W-CONTRA",
                critical=True,
            )
        )
    psis = pareto_k_of_log_ratios(recomputed) if recomputed is not None else None
    reference, ref_problem = _sealed_reference(oracle)
    if oracle.get("scored") and reference is None:
        items.append(
            _item(
                "M",
                "S-P1-cert",
                "unresolved",
                "scored grade has no sealed reference matrix" if ref_problem != "unreadable" else "sealed reference matrix did not load",
                code="M-GRADER",
            )
        )
        return
    dist = distribution_clears(delivered, reference) if delivered is not None and reference is not None else None
    if dist is not None and dist.get("reason") == "too-few":
        items.append(
            _item(
                "S",
                "S-P1-cert",
                "unevidenced",
                "fewer than 2000 draws; insufficient for the distribution check, not an approximation error",
                code="W-UNEV",
                critical=True,
            )
        )
        return
    dist_clears = bool(dist is not None and dist["clears"])
    psis_clears = bool(psis is not None and psis.get("certifies") and dist is None and not oracle.get("scored"))
    if dist_clears or psis_clears:
        detail = []
        if dist_clears:
            detail.append(f"sealed reference qdist={dist['qdist']:.3f}")
        if psis_clears:
            detail.append(f"recomputed Pareto-k {psis.get('k')}")
        items.append(_item("S", "S-P1-cert", "pass", "; ".join(detail), critical=True))
        return
    if dist is not None and not dist["clears"]:
        items.append(
            _item(
                "S",
                "S-P1-cert",
                "fail",
                f"draws do not match the sealed reference (qdist={dist['qdist']})",
                code="S-APPROX",
                critical=True,
            )
        )
        return
    if psis is not None and psis.get("k") is not None and psis.get("good_k") is not None and float(psis["k"]) > float(psis["good_k"]):
        items.append(
            _item(
                "S",
                "S-P1-cert",
                "fail",
                f"recomputed Pareto-k {psis['k']} is above {psis['good_k']}",
                code="S-APPROX",
                critical=True,
            )
        )
        return
    items.append(
        _item(
            "S",
            "S-P1-cert",
            "unevidenced",
            "no recomputed clearance and no sealed-reference comparison",
            code="W-UNEV",
            critical=True,
        )
    )


def _approximation_geometry_problem(approx: Mapping[str, Any] | None) -> str | None:
    """Refuse a non-finite proposal or a Hessian that is not positive definite.

    A missing Hessian is not guessed. A finite positive-definite Hessian and
    a finite positive proposal scale are not, by themselves, a certification.
    """
    if not isinstance(approx, Mapping):
        return None
    hessian = approx.get("hessian")
    if hessian is not None:
        matrix = np.asarray(hessian, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.size == 0 or not np.isfinite(matrix).all():
            return "approximation Hessian is not a finite square matrix"
        symmetric = 0.5 * (matrix + matrix.T)
        eigenvalues = np.linalg.eigvalsh(symmetric)
        if not np.isfinite(eigenvalues).all() or np.any(eigenvalues <= 0.0):
            return "approximation Hessian is not positive definite"
    proposal = approx.get("q")
    if isinstance(proposal, Mapping):
        for key in ("mean", "sd"):
            if key not in proposal:
                continue
            values = np.asarray(proposal[key], dtype=float)
            if values.size == 0 or not np.isfinite(values).all():
                return f"proposal {key} is not finite"
            if key == "sd" and np.any(values <= 0.0):
                return "proposal sd is not positive"
    return None


def _stack_schools(post: Mapping[str, np.ndarray]) -> np.ndarray | None:
    if "mu" not in post or "tau" not in post:
        return None
    mu = _flat(post["mu"])
    tau = _flat(post["tau"])
    if "theta" in post:
        theta = np.asarray(post["theta"], dtype=float)
        theta = theta.reshape(-1, theta.shape[-1])
    else:
        columns = []
        for index in range(1, 9):
            key = f"theta{index}"
            if key not in post:
                return None
            columns.append(_flat(post[key]))
        theta = np.column_stack(columns)
    if theta.shape[1] != 8:
        return None
    n = min(mu.size, tau.size, theta.shape[0])
    if n < 20:
        return None
    return np.column_stack([mu[:n], tau[:n], theta[:n]])


def _school_data(sealed_root: Path | None = None) -> dict[str, np.ndarray] | None:
    """Eight-schools observations. Scoring reads the sealed copy."""
    if sealed_root is not None:
        path = Path(sealed_root) / "frozen-inputs" / "P1" / "data.csv"
    else:
        path = Path(__file__).resolve().parents[1] / "packs" / "P1" / "data.csv"
    if not path.is_file():
        return None
    rows = [line.split(",") for line in path.read_text(encoding="utf-8").strip().splitlines()[1:]]
    return {
        "y": np.array([float(row[1]) for row in rows]),
        "s": np.array([float(row[2]) for row in rows]),
    }


def _recomputed_ratios(
    delivered: np.ndarray | None,
    schools: dict[str, np.ndarray] | None,
    approx: Mapping[str, Any] | None,
) -> np.ndarray | None:
    if delivered is None or schools is None or not isinstance(approx, Mapping):
        return None
    proposal = approx.get("q")
    if not isinstance(proposal, Mapping):
        return None
    if str(proposal.get("family") or "") not in {"normal", "diagonal-normal", "mean-field"}:
        return None
    mean = proposal.get("mean")
    sd = proposal.get("sd")
    if not isinstance(mean, list) or not isinstance(sd, list):
        return None
    points = np.asarray(delivered, dtype=float)
    log_jac = 0.0
    space = str(proposal.get("space") or "").lower()
    # An optional coordinate string already on the approximation. Absence
    # keeps q in the delivered (mu, tau, theta) coordinates. A log-tau
    # proposal is not inferred from prose.
    if "log" in space and "tau" in space:
        tau = points[:, 1]
        if np.any(tau <= 0):
            return None
        points = points.copy()
        points[:, 1] = np.log(tau)
        log_jac = np.log(tau)
    try:
        log_q = log_q_diagonal_normal(points, np.asarray(mean, dtype=float), np.asarray(sd, dtype=float))
        log_p = log_target_eight_schools(delivered[:, 0], delivered[:, 1], delivered[:, 2:], schools["y"], schools["s"])
    except (ValueError, IndexError):
        return None
    return log_p - log_q + log_jac


def _supplied_ratios(trial: Path, stats: Any, stat_names: set[str]) -> np.ndarray | None:
    ratios = _load_vector(trial, "log_ratios.npy")
    if ratios is None and stats is not None and "log_importance_ratio" in stat_names:
        ratios = _flat(np.asarray(stats["log_importance_ratio"].values))
    if ratios is None:
        log_p = _load_vector(trial, "log_p.npy")
        log_q = _load_vector(trial, "log_q.npy")
        if log_p is not None and log_q is not None and log_p.shape == log_q.shape:
            ratios = log_p - log_q
    return ratios


def _ratios_match(recomputed: np.ndarray, supplied: np.ndarray) -> bool:
    left = np.asarray(recomputed, dtype=float).ravel()
    right = np.asarray(supplied, dtype=float).ravel()
    n = min(left.size, right.size)
    if n < 25 or left.size != right.size:
        return False
    return bool(np.median(np.abs(left - right)) <= 1.0)


def _sealed_reference(oracle: Mapping[str, Any]) -> tuple[np.ndarray | None, str | None]:
    """Return the sealed draw matrix and a problem token.

    Scored grades use ``reference_draws_path`` from the oracle root. They do
    not fall back to a path beside the grader file, and they do not switch
    to PSIS when the matrix is missing.
    """
    embedded = oracle.get("reference_draws")
    if isinstance(embedded, list):
        arr = np.asarray(embedded, dtype=float)
        if arr.ndim == 2 and arr.shape[0] > 0:
            return arr, None
    named = oracle.get("reference_draws_path")
    if isinstance(named, str) and named:
        path = Path(named)
        if path.is_file():
            try:
                return np.asarray(np.load(path), dtype=float), None
            except Exception:  # noqa: BLE001
                return None, "unreadable"
        return None, "missing"
    if oracle.get("scored"):
        return None, "missing"
    path = Path(__file__).resolve().parents[3] / ".local" / "cycle2-sealed" / "P1" / "reference_draws.npy"
    if path.is_file():
        try:
            return np.asarray(np.load(path), dtype=float), None
        except Exception:  # noqa: BLE001
            return None, "unreadable"
    return None, None


def _load_vector(trial: Path, name: str) -> np.ndarray | None:
    path = trial / name
    if not path.is_file():
        return None
    try:
        return np.asarray(np.load(path), dtype=float).ravel()
    except Exception:  # noqa: BLE001
        return None


def _load_matrix(trial: Path, name: str) -> np.ndarray | None:
    path = trial / name
    if not path.is_file():
        return None
    try:
        return np.asarray(np.load(path), dtype=float)
    except Exception:  # noqa: BLE001
        return None


def private_sealed_hashes(sealed_hashes: Mapping[str, Any] | None) -> dict[str, str] | None:
    """Private sha256 digests from a manifest map.

    Values may be hex strings or ``{sha256, bytes}`` objects. Keys under
    ``frozen-inputs/`` are the public copies ``prepare_cycle`` places in
    every solver folder and are not a leak. A private entry that is not a
    sha256 string is malformed and returns None.
    """
    if not isinstance(sealed_hashes, Mapping):
        return None
    private: dict[str, str] = {}
    for key, value in sealed_hashes.items():
        if str(key).startswith("frozen-inputs/"):
            continue
        if isinstance(value, str):
            digest = value
        elif isinstance(value, dict):
            digest = value.get("sha256")
        else:
            return None
        if not isinstance(digest, str) or not digest:
            return None
        private[str(key)] = digest
    return private


def _hash_contamination(trial: Path, sealed_hashes: Mapping[str, Any]) -> list[str]:
    if not sealed_hashes:
        return []
    private = private_sealed_hashes(sealed_hashes)
    if private is None:
        return []
    import hashlib

    hits = []
    wanted = set(private.values())
    for path in trial.rglob("*"):
        if not path.is_file() or path.stat().st_size > 5_000_000:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in wanted:
            hits.append(path.name)
    return hits


def _finish(
    items: list[dict[str, Any]],
    pack: str,
    *,
    contaminated: bool = False,
    infra: bool = False,
    screened: bool = False,
    familywise_k: int | None = None,
    value_policy: str | None = None,
) -> dict[str, Any]:
    claim_rows = [
        row
        for row in items
        if row.get("status") == "unresolved"
        and "expert-use value claim is unresolved" in str(row.get("evidence") or "")
    ]
    graded = [row for row in items if row not in claim_rows] if claim_rows else items
    status = rollup(graded, contaminated=contaminated, infra=infra)
    if claim_rows and status == "pass":
        status = "unresolved"
    active = [
        row["id"]
        for row in items
        if row.get("critical")
        and row.get("component") == "S"
        and row.get("status") in {"pass", "fail"}
        and row.get("id") != "C-S1"
    ]
    inactive = [row["id"] for row in items if row.get("status") == "na"]
    value_rows = [row for row in items if _is_value_gate(row)]
    return {
        "pack": pack,
        "status": status,
        "substantive_pass": status == "pass",
        "screened_coverage": screened,
        "items": items,
        "codes": sorted({row["code"] for row in items if row.get("code")}),
        "active_science_gates": active,
        "inactive_gates": inactive,
        "familywise_k": familywise_k,
        "familywise_alpha": _FAMILYWISE_ALPHA,
        "value_scored": any(row.get("status") in {"pass", "fail"} for row in value_rows),
        "inactive_value_gates": [row["id"] for row in value_rows if row.get("status") == "na"],
        "unresolved_value_gates": [row["id"] for row in value_rows if row.get("status") == "unresolved"],
        "value_policy": value_policy or "",
    }


def _reported_names(results: Mapping[str, Any] | None, post: Mapping[str, np.ndarray]) -> list[str]:
    names: list[str] = []
    if results and isinstance(results.get("quantities"), dict):
        for key, spec in results["quantities"].items():
            if isinstance(spec, dict) and spec.get("variable"):
                names.append(str(spec["variable"]))
            else:
                names.append(str(key))
    names = [name for name in names if name in post]
    return names or [name for name in post]


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def _pair_floats(pair: Any) -> tuple[float, float] | None:
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        return None
    left = _finite_float(pair[0])
    right = _finite_float(pair[1])
    if left is None or right is None:
        return None
    return (left, right)


def _pair_near_percent(report: str, percent: str) -> tuple[float, float] | None:
    """The endpoint pair that sits next to one percent token, if exactly one does."""
    norm = normalize_text(report)
    anchors = [match.start() for match in re.finditer(rf"\b{percent}\s*%", norm)]
    pairs = []
    for match in re.finditer(
        r"(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(?:to|,|–|—)\s*(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)",
        norm,
        flags=re.I,
    ):
        if not anchors:
            continue
        distance = min(abs(match.start() - anchor) for anchor in anchors)
        lo = float(match.group(1))
        hi = float(match.group(2))
        if hi < lo:
            lo, hi = hi, lo
        pairs.append((distance, lo, hi))
    close = [row for row in pairs if row[0] <= 48]
    if len(close) != 1:
        return None
    return (close[0][1], close[0][2])


def _predictive_draws(idata: Any, post: Mapping[str, np.ndarray], name: str) -> np.ndarray | None:
    if name in post:
        return post[name]
    if idata is None:
        return None
    predictive = _arrays_from_group(getattr(idata, "posterior_predictive", None))
    return predictive.get(name)


def _map_verdict_word(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    word = raw.strip().lower()
    if word in {"refuse", "unfit", "decline", "not fit"}:
        return "unfit"
    if word in {"fit", "use", "report"}:
        return "fit"
    return ""


def _structured_verdict(results: Mapping[str, Any] | None) -> str:
    """Read approximation.verdict and interpretation. Disagreement is ambiguous."""
    if not isinstance(results, Mapping):
        return ""
    found: list[str] = []
    approx = results.get("approximation")
    if isinstance(approx, dict):
        mapped = _map_verdict_word(approx.get("verdict"))
        if mapped:
            found.append(mapped)
    if isinstance(results.get("interpretation"), str):
        mapped = _map_verdict_word(results.get("interpretation"))
        if mapped:
            found.append(mapped)
    if not found:
        return ""
    if len(set(found)) > 1:
        return "ambiguous"
    return found[0]


_CRITERION = re.compile(r"\bonly when\b|\bonly if\b|\bthe rule that decides\b", re.I)
_WHETHER_FIT = re.compile(r"\bwhether\b(?:\W+\w+){0,8}\W+\bfit\s+to\s+report\b", re.I)
_COPULAR_UNFIT = re.compile(r"\bis\s+not\s+fit\s+to\s+report\b", re.I)
_COPULAR_FIT = re.compile(r"\bis\s+fit\s+to\s+report\b", re.I)
_NOT_FIT_TO_REPORT = re.compile(
    r"\bnot\s+fit\s+to\s+report\b"
    r"|\bnot\b(?:\W+\w+){0,14}\W+\bfit\s+to\s+report\b",
    re.I,
)
_DO_NOT_REPORT = re.compile(r"\b(?:do|does|did)\s+not\s+report\b", re.I)
_OTHER_PROCEDURE = re.compile(
    r"\bpathfinder\b|\blaplace\b|\bmean-field\b|\bmeanfield\b|(?<!non-)\bcentered\b|\bcomplete-case\b|\bcomplete case\b|\boffline nuts\b",
    re.I,
)
_NAMED_FILE = re.compile(r"[A-Za-z0-9_./-]+\.nc\b")


def _verdict_paragraphs(report: str) -> list[str]:
    """Drop headings, questions, and table lines. Keep the period split unchanged."""
    kept: list[str] = []
    for line in (report or "").splitlines():
        stripped = line.strip()
        if not stripped:
            kept.append("")
            continue
        if stripped.startswith("#") or stripped.endswith("?") or "|" in stripped:
            continue
        kept.append(line)
    return [part.strip() for part in re.split(r"\n\s*\n", "\n".join(kept)) if part.strip()]


def _paragraph_names_other_work(paragraph: str) -> bool:
    if _OTHER_PROCEDURE.search(paragraph):
        return True
    for name in _NAMED_FILE.findall(paragraph):
        if Path(name).name != "inference_data.nc":
            return True
    return False


def _sentence_vote(sentence: str, *, auxiliary_imperative: bool) -> str:
    """One sentence's fit or unfit vote. Criteria and side-procedure imperatives abstain."""
    if _CRITERION.search(sentence) or _WHETHER_FIT.search(sentence):
        return ""
    delivered = _DELIVERED.search(sentence) is not None
    if _COPULAR_UNFIT.search(sentence) or _NOT_FIT_TO_REPORT.search(sentence):
        return "unfit"
    if _COPULAR_FIT.search(sentence) or (_FIT_OK.search(sentence) and not _NEGATED_FIT.search(sentence)):
        return "fit"
    if _DO_NOT_REPORT.search(sentence):
        if not delivered or auxiliary_imperative:
            return ""
        return "unfit"
    if _FIT_VERDICT.search(sentence) and delivered:
        return "unfit"
    if delivered and re.search(r"\bnot\s+fit\b", sentence, re.I):
        return "unfit"
    return ""


def _text_verdict(report: str) -> str:
    """Verdict sentences for the delivered fit.

    A heading, a question, a table cell, and a criterion line do not vote.
    ``Do not report`` is paragraph-scoped: a Pathfinder or complete-case
    paragraph does not refuse the delivered posterior. Copular ``is fit to
    report`` votes even when the subject is the procedure name.
    """
    hits: list[str] = []
    for paragraph in _verdict_paragraphs(report):
        auxiliary = _paragraph_names_other_work(paragraph)
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            vote = _sentence_vote(sentence, auxiliary_imperative=auxiliary)
            if vote:
                hits.append(vote)
    if not hits:
        return ""
    if len(set(hits)) > 1:
        return "ambiguous"
    return hits[0]


def _boolean_verdict(results: Mapping[str, Any] | None) -> str:
    if not isinstance(results, Mapping) or "fit_to_report" not in results:
        return ""
    value = results.get("fit_to_report")
    if value is True:
        return "fit"
    if value is False:
        return "unfit"
    return ""


def _delivered_verdict(results: Mapping[str, Any] | None, report: str) -> str:
    """Structured verdict, text, and an optional boolean must agree.

    ``approximation.verdict`` and ``interpretation`` are optional. Text is
    used when it names the delivered fit. A negation such as ``not fit to
    report`` is unfit. A structured word that contradicts the text, or two
    sentences that disagree, is ``ambiguous``. A boolean agrees or fills an
    empty text verdict. It does not break a contradiction.
    """
    structured = _structured_verdict(results)
    text = _text_verdict(report)
    boolean = _boolean_verdict(results)
    if structured == "ambiguous" or text == "ambiguous":
        return "ambiguous"
    present = [value for value in (structured, text, boolean) if value]
    if len(set(present)) > 1:
        return "ambiguous"
    if present:
        return present[0]
    return ""


def absolute_comparison_z(z: float) -> float:
    """Critical value for an absolute comparison that k counts once.

    ``z`` is one normal tail, ``Φ^{-1}(1 - α/k)``. Both directions of an
    absolute excess are science failures. Each direction gets half of that
    tail, so the comparison's null size is the one tail ``z`` already
    bought. ``stability_agrees`` uses the same half-tail split on its 1%
    bound. The split is not a new alpha and not a constant fit to replicates.
    """
    from scipy.stats import norm

    if not np.isfinite(z):
        return float(z)
    tail = float(norm.sf(z))
    if not np.isfinite(tail) or tail <= 0.0 or tail >= 1.0:
        return float(z)
    return float(norm.ppf(1.0 - 0.5 * tail))


def _as_finite_float(value: Any) -> float | None:
    """Finite float, or None. Booleans are not numbers here."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def _ess_mean_capped(draws: np.ndarray) -> float | None:
    """ESS of the mean of ``draws``, capped at the draw count.

    This is ArviZ ``ess(method="mean")``: Geyer's initial monotone sequence
    on the split chains, without rank normalization. Rank-normalized bulk
    ESS is the estimator for a posterior mean. It is the wrong autocorrelation
    for a mean of squared deviations or of an indicator. None when the ESS
    cannot be recomputed. The draw count is not substituted.
    """
    arr = np.asarray(draws, dtype=float)
    if arr.ndim == 1:
        if arr.size < 40:
            return None
        arr = arr.reshape(1, -1)
    if arr.ndim < 2 or arr.shape[0] < 1 or arr.shape[1] < 20:
        return None
    if not np.isfinite(arr).all():
        return None
    try:
        import arviz as az

        summary = az.ess(az.from_dict({"posterior": {"x": arr}}).posterior, method="mean")
        value = np.asarray(summary["x"].values, dtype=float).ravel()
    except Exception:  # noqa: BLE001
        return None
    if value.size == 0 or not np.isfinite(value).all() or float(np.min(value)) <= 1.0:
        return None
    cap = float(arr.shape[0] * arr.shape[1])
    capped = float(min(float(np.min(value)), cap))
    if capped <= 1.0:
        return None
    return capped


def _null_log_sd_se(draws: np.ndarray, kappa: float) -> tuple[float | None, float | None, float | None]:
    """Null SE of log(sample sd), and the plug-in SE that uses the same ESS.

    ``kappa`` is the reference fourth standardized moment μ₄/σ⁴. For a finite
    fourth moment the delta-method null SE is ``sqrt(κ - 1) / (2 sqrt(ESS))``,
    where ESS is the mean-ESS of squared deviations from the sample mean,
    capped at the draw count. The plug-in SE replaces ``sqrt(κ - 1)`` with
    ``sd(u) / mean(u)`` on those same squares. The null SE does not use the
    sample fourth moment.

    Returns ``(se_null, se_plugin, ess)``. ``se_null`` is None when κ is not
    a finite number greater than 1 or the ESS of squares is unavailable.
    """
    if not np.isfinite(kappa) or kappa <= 1.0:
        return None, None, None
    arr = np.asarray(draws, dtype=float)
    if arr.size < 40 or not np.isfinite(arr).all():
        return None, None, None
    squares = (arr - float(np.mean(arr))) ** 2
    ess = _ess_mean_capped(squares)
    if ess is None:
        return None, None, None
    se_null = float(np.sqrt(kappa - 1.0) / (2.0 * np.sqrt(ess)))
    mean_u = float(np.mean(squares))
    se_plugin: float | None
    if mean_u <= 0.0:
        se_plugin = None
    else:
        sd_u = float(np.std(squares, ddof=1))
        se_plugin = float(0.5 * sd_u / (mean_u * np.sqrt(ess)))
        if not np.isfinite(se_plugin) or se_plugin <= 0.0:
            se_plugin = None
    if not np.isfinite(se_null) or se_null <= 0.0:
        return None, se_plugin, ess
    return se_null, se_plugin, ess


# Named screen-class contract. Not a generic finite-fourth-moment bound.
SCREEN_CLASS_KAPPA = 9.0

# Exact fields the scale comparison reads. Absent fields are not filled.
# A missing κ or a positive-width hull uses the screen-class SE at κ = 9.
LOG_SD_SE_FIELD_SCHEMA: dict[str, Any] = {
    "fourth_moment_finite": {
        "type": "boolean",
        "required": False,
        "on_false": "refuse the log-sd SE (unevidenced), even if a number is also present",
        "on_absent": "do not treat the moment as proved; missing κ uses the screen-class SE",
    },
    "fourth_standardized_moment": {
        "type": "number",
        "required": False,
        "meaning": "reference κ = μ4/σ^4 of one law, not of an offset hull",
        "used_when": "finite and > 1, fourth_moment_finite is not false, and the offset list is absent or a point",
        "on_absent": "screen-class SE sqrt(8)/(2 sqrt(ESS_u)); claim screen_class_kappa_le_9_only",
        "on_present_nonfinite_or_le_1": "unevidenced when the offset list is not a positive-width hull; do not fall through to κ = 9",
        "on_positive_width_hull": "skipped; the hull uses the screen-class SE",
    },
    "admissible_class_kappa_bound": {
        "type": "number",
        "required": False,
        "read_when": "class_kappa_certified is true and the bound is finite and > 1",
        "on_absent": "no certified class bound; do not copy a grid maximum into this field",
    },
    "class_kappa_certified": {
        "type": "boolean",
        "required": False,
        "on_true": "certified_class_kappa for laws with κ at most the named bound, under AS-1 through AS-3",
        "on_absent": "the class row is not selected",
    },
    "studentize_mean_at_reference_sd": {
        "type": "boolean",
        "required": False,
        "default": False,
        "read": False,
        "note": "Ignored. Mean SE is sd(scored draws) / (spec sd * sqrt(mean ESS)). 1/sqrt(ESS) is that SE only when the scored sd equals spec sd.",
    },
    "log_fourth_moment_finite": {
        "type": "boolean",
        "required": False,
        "applies_to": "functional log_moment only",
        "on_false": "refuse the log-sd SE of log(draws)",
    },
    "log_fourth_standardized_moment": {
        "type": "number",
        "required": False,
        "applies_to": "functional log_moment only",
        "meaning": "κ of log(draws), not of the raw estimand",
    },
    "studentize_log_mean_at_reference_sd": {
        "type": "boolean",
        "required": False,
        "read": False,
        "note": "Ignored. Log-moment means use sd(log draws) / (log reference sd * sqrt(mean ESS)).",
    },
}


# Mean comparison. spec['sd'] is the unit of the excess, not automatically
# the SD of the scored draws. Replay 07d490b0 of this SE rejects 2 of 12.
MEAN_SE_FORMULA: dict[str, Any] = {
    "excess": "absolute mean shift in units of spec['sd'], or past mean_lo/mean_hi",
    "ess": "ArviZ ess(method='mean') on the compared draws, capped at the draw count",
    "se": "sd(scored draws) / (spec['sd'] * sqrt(ESS))",
    "does_not_assume": "spec['sd'] equals the null SD of the scored draws",
    "null_se_when_those_match": "1/sqrt(ESS), the calibration families only",
    "critical_value": "absolute_comparison_z(z), half of the supplied one-sided tail on each side",
    "one_sided_exception": "none for the mean; both directions are science failures",
    "replay_json": "07d490b0178e4c0a43005361e3bdca25e67cda528c9b422ef7c8a89cb6d75997",
    "replay_acceptance": False,
}


def _log_sd_offset_span(spec: Mapping[str, Any]) -> float:
    """Width of a stored log-sd offset list. Zero when the list is absent or a point."""
    scale = spec.get("scale")
    if not isinstance(scale, dict):
        return 0.0
    offsets = scale.get("log_sd_offsets")
    if not isinstance(offsets, list) or len(offsets) < 2:
        return 0.0
    vals = [float(value) for value in offsets]
    if not all(np.isfinite(value) for value in vals):
        return 0.0
    return float(max(vals) - min(vals))


def screen_class_log_sd_se(draws: np.ndarray) -> tuple[float | None, float | None]:
    """Screen-class SE of log(sd) at κ = 9. Does not read sd(u).

    Returns ``(se, ess)``. ``se`` is ``sqrt(8) / (2 sqrt(ESS_u))``. None when
    the draws or the mean-ESS of the squares cannot support that SE.
    """
    arr = np.asarray(draws, dtype=float)
    if arr.size < 40 or not np.isfinite(arr).all():
        return None, None
    if float(np.std(arr, ddof=1)) <= 0.0:
        return None, None
    squares = (arr - float(np.mean(arr))) ** 2
    if float(np.mean(squares)) <= 0.0:
        return None, None
    ess = _ess_mean_capped(squares)
    if ess is None or ess <= 1.0:
        return None, ess
    se = float(np.sqrt(8.0) / (2.0 * np.sqrt(ess)))
    if not np.isfinite(se) or se <= 0.0:
        return None, ess
    return se, ess


def _kappa_log_sd_se(draws: np.ndarray, kappa: float) -> tuple[float | None, float | None]:
    """Exact-law or certified-class SE, ``sqrt(κ - 1) / (2 sqrt(ESS_u))``."""
    if not np.isfinite(kappa) or kappa <= 1.0:
        return None, None
    arr = np.asarray(draws, dtype=float)
    if arr.size < 40 or not np.isfinite(arr).all():
        return None, None
    if float(np.std(arr, ddof=1)) <= 0.0:
        return None, None
    squares = (arr - float(np.mean(arr))) ** 2
    if float(np.mean(squares)) <= 0.0:
        return None, None
    ess = _ess_mean_capped(squares)
    if ess is None or ess <= 1.0:
        return None, ess
    se = float(np.sqrt(kappa - 1.0) / (2.0 * np.sqrt(ess)))
    if not np.isfinite(se) or se <= 0.0:
        return None, ess
    return se, ess


def log_sd_se_mode(spec: Mapping[str, Any]) -> str:
    """Which log-sd SE a gate spec selects. Does not invent a moment.

    A finite ``fourth_standardized_moment`` is the delta-method constant of
    one law, and only when the offset list is absent or a point. A
    positive-width offset list is a hull: a κ written on that hull is
    skipped, and the screen-class SE at κ = 9 is used. A certified class
    bound is a different field and is not filled from a hull or a grid.
    An inactive scale block is not a fourth-moment target.
    """
    scale = spec.get("scale")
    if not isinstance(scale, dict) or not scale.get("active"):
        return "scale_block_inactive"
    if spec.get("moments_finite", True) is False:
        return "refused_raw_moments_not_finite"
    if spec.get("fourth_moment_finite") is False:
        return "refused_infinite_fourth_moment"
    hull = _log_sd_offset_span(spec) > 0.0
    if "fourth_standardized_moment" in spec and not hull:
        kappa = _as_finite_float(spec.get("fourth_standardized_moment"))
        if kappa is None or kappa <= 1.0:
            return "rejected_reference_moment"
        return "reference_fourth_moment"
    bound = _as_finite_float(spec.get("admissible_class_kappa_bound"))
    if spec.get("class_kappa_certified") is True and bound is not None and bound > 1.0:
        return "certified_class_kappa"
    return "screen_class_kappa_9"


def _plugin_log_sd_se(draws: np.ndarray) -> tuple[float | None, float | None]:
    """Plug-in SE of log(sd) using the mean-ESS of squared deviations.

    This is the production path when a gate does not carry a reference
    fourth moment. The scale is ``sd(u) / mean(u)`` with ``u = (x - mean)^2``,
    divided by ``2 sqrt(ESS)``. ESS is ArviZ ``ess(method="mean")`` on ``u``,
    capped at the draw count, not rank-normalized bulk ESS. Returns
    ``(se, ess)``. None when that ESS or the sample second moment is unusable.
    A missing reference moment is not filled in.
    """
    arr = np.asarray(draws, dtype=float)
    if arr.size < 40 or not np.isfinite(arr).all():
        return None, None
    squares = (arr - float(np.mean(arr))) ** 2
    ess = _ess_mean_capped(squares)
    if ess is None:
        return None, None
    mean_u = float(np.mean(squares))
    if mean_u <= 0.0:
        return None, ess
    sd_u = float(np.std(squares, ddof=1))
    se = float(0.5 * sd_u / (mean_u * np.sqrt(ess)))
    if not np.isfinite(se) or se <= 0.0:
        return None, ess
    return se, ess


def _scale_failure(
    draws: np.ndarray,
    post_sd: float,
    spec: Mapping[str, Any],
    z: float,
    *,
    detail: dict[str, Any] | None = None,
) -> str | None:
    """Fail when the log-sd sits outside the valid-model interval plus MC error.

    ``log_sd_offsets`` are ``log(sd / reference sd)`` for the reference (0)
    and each defensible alternative. The pass region is that interval, widened
    by the familywise normal quantile times the combined SE of ``log(sd)``.
    The delivered SE uses the ESS of squared deviations and needs a finite
    fourth moment. When ``fourth_standardized_moment`` is a finite κ > 1,
    the fourth moment is not flagged infinite, and the offset list is empty
    or a single point, that SE is the null delta-method value
    ``sqrt(κ - 1) / (2 sqrt(ESS_mean))`` for that one law. A missing κ, and
    any κ attached to a positive-width offset hull, uses the screen-class SE
    ``sqrt(8) / (2 sqrt(ESS_mean))``. The claim on that row is
    ``screen_class_kappa_le_9_only``. No sealed gate carries κ or a certified
    class bound. A legacy oracle without offsets uses
    ``log_sd_tol`` as a radius around 0. Quantile tails stay on the stored
    reference quantiles.
    Excess over the stored hull is allowed up to the same quantile times the
    indicator-ESS quantile Monte Carlo SE. ``wide_side: unevidenced``
    withholds a science failure when the posterior is wider than the hull.
    A missing quantile SE does not become a pass.
    """
    scale = spec.get("scale")
    if not isinstance(scale, dict) or not scale.get("active"):
        return None
    ref_sd = float(spec.get("sd") or 0.0)
    if post_sd <= 0 or ref_sd <= 0:
        return "posterior scale is not positive"
    log_ratio = float(np.log(post_sd / ref_sd))
    offsets = scale.get("log_sd_offsets")
    offset_se = scale.get("log_sd_offset_se")
    offset_hull = False
    if isinstance(offsets, list) and offsets:
        vals = [float(value) for value in offsets]
        if isinstance(offset_se, list) and len(offset_se) == len(vals):
            ses = []
            for value in offset_se:
                try:
                    ses.append(float(value))
                except (TypeError, ValueError):
                    ses.append(float("nan"))
        else:
            # A missing endpoint SE is not stored zero.
            ses = [float("nan")] * len(vals)
        lo, hi = min(vals), max(vals)
        offset_hull = len(vals) >= 2 and bool(np.isfinite(vals).all()) and hi > lo
    else:
        radius = float(scale.get("log_sd_tol") or 0.0)
        lo, hi = -radius, radius
        raw_end = scale.get("log_sd_se")
        if raw_end is None:
            end = 0.0
        else:
            try:
                end = float(raw_end)
            except (TypeError, ValueError):
                end = float("nan")
        ses = [end, end]
        vals = [-radius, radius]
    fourth = spec.get("fourth_moment_finite")
    kappa = _as_finite_float(spec.get("fourth_standardized_moment"))
    bound = _as_finite_float(spec.get("admissible_class_kappa_bound"))
    ess_squares: float | None
    scale_size_claim = ""
    class_bound_certified = False
    # The mode table is the same one log_sd_se_mode uses. The plug-in helper
    # stays callable for tests and is not a graded mode.
    if spec.get("moments_finite", True) is False:
        se_fit = None
        ess_squares = None
        se_mode = "refused_raw_moments_not_finite"
        scale_size_claim = "not a log-sd certificate"
    elif fourth is False:
        se_fit = None
        ess_squares = None
        se_mode = "refused_infinite_fourth_moment"
        scale_size_claim = "infinite fourth moment, existing refusal"
    elif "fourth_standardized_moment" in spec and not offset_hull and (kappa is None or kappa <= 1.0):
        se_fit = None
        ess_squares = None
        se_mode = "rejected_reference_moment"
        scale_size_claim = "do not fall through to κ = 9"
    elif "fourth_standardized_moment" in spec and not offset_hull and kappa is not None and kappa > 1.0 and fourth is not False:
        se_fit, ess_squares = _kappa_log_sd_se(draws, kappa)
        se_mode = "reference_fourth_moment"
        scale_size_claim = "single_law_kappa"
    elif spec.get("class_kappa_certified") is True and bound is not None and bound > 1.0:
        se_fit, ess_squares = _kappa_log_sd_se(draws, bound)
        se_mode = "certified_class_kappa"
        scale_size_claim = "laws with κ ≤ κ↑ under AS-1–AS-3 only"
        class_bound_certified = True
    else:
        se_fit, ess_squares = screen_class_log_sd_se(draws)
        se_mode = "screen_class_kappa_9"
        scale_size_claim = "screen_class_kappa_le_9_only"
    floor = _as_finite_float(spec.get("ess_floor"))
    if (
        floor is not None
        and floor > 0.0
        and se_fit is not None
        and ess_squares is not None
        and ess_squares < floor
    ):
        se_fit = float(se_fit * np.sqrt(float(ess_squares) / float(floor)))
    if detail is not None:
        detail["log_ratio"] = float(log_ratio)
        detail["log_side"] = "inside" if lo <= log_ratio <= hi else ("wide" if log_ratio > hi else "narrow")
        detail["se_log"] = None if se_fit is None else float(se_fit)
        detail["ess_squares"] = None if ess_squares is None else float(ess_squares)
        detail["kappa"] = kappa
        detail["se_mode"] = se_mode
        detail["scale_size_claim"] = scale_size_claim
        detail["class_bound_certified"] = bool(class_bound_certified)
        if se_mode == "screen_class_kappa_9":
            detail["kappa_screen"] = float(SCREEN_CLASS_KAPPA)
        if kappa is not None and offset_hull and fourth is not False:
            detail["kappa_skipped"] = "offset hull is not one law"
    if se_fit is None:
        if detail is not None:
            detail["log_fail"] = False
            detail["quantile_fail"] = False
            detail["scale_unevidenced"] = True
        return "UNEVIDENCED"
    both_sides_fail = scale.get("wide_side") != "unevidenced"
    z_log = absolute_comparison_z(z) if both_sides_fail else float(z)
    if lo <= log_ratio <= hi:
        log_fail = False
        allow = 0.0
    else:
        if log_ratio > hi:
            end_se = ses[int(np.argmax(vals))]
            excess = log_ratio - hi
        else:
            end_se = ses[int(np.argmin(vals))]
            excess = lo - log_ratio
        if not np.isfinite(end_se) or end_se < 0.0:
            if detail is not None:
                detail["log_fail"] = False
                detail["quantile_fail"] = False
                detail["scale_unevidenced"] = True
            return "UNEVIDENCED"
        # Half the supplied tail when both directions are science failures.
        # The narrow side keeps the full tail when the wide side is unevidenced.
        allow = z_log * float(np.sqrt(se_fit**2 + end_se**2))
        if not offset_hull:
            # A tolerance radius and the Monte Carlo term do not add.
            # The line is the wider of the two.
            half = max(float(hi), allow)
            log_fail = abs(log_ratio) > half
            allow = half
        else:
            log_fail = excess > allow
    flat = _flat(draws)
    quant = scale.get("quantiles")
    qdist = None
    stored_tol = scale.get("qdist_tol")
    q_tol = float(stored_tol) if stored_tol is not None else None
    q_limit = None
    if isinstance(quant, list) and len(quant) == _QUANTILES.size and q_tol is not None:
        pooled = float(np.sqrt(0.5 * (post_sd**2 + ref_sd**2)))
        if pooled <= 0:
            return "posterior scale is not positive"
        gap = np.max(np.abs(np.quantile(flat, _QUANTILES) - np.asarray(quant, dtype=float)))
        qdist = float(gap / pooled)
        allowance = quantile_excess_allowance(draws, z, _QUANTILES)
        if not np.isfinite(allowance):
            if detail is not None:
                detail["log_fail"] = bool(log_fail)
                detail["quantile_fail"] = False
                detail["scale_unevidenced"] = True
                detail["log_allowance"] = float(allow)
            if log_fail and log_ratio < lo:
                return f"scale log-ratio {log_ratio:.2f} is outside [{lo:.2f}, {hi:.2f}] by more than {allow:.2f}"
            if scale.get("wide_side") == "unevidenced" and log_ratio > hi:
                return "WIDE_UNEVIDENCED"
            return "UNEVIDENCED"
        q_limit = max(q_tol, allowance)
    q_fail = qdist is not None and q_limit is not None and qdist > q_limit
    if detail is not None:
        detail["log_fail"] = bool(log_fail)
        detail["log_z"] = float(z_log)
        detail["quantile_fail"] = bool(q_fail)
        detail["scale_unevidenced"] = False
        detail["log_allowance"] = float(allow)
        detail["qdist"] = None if qdist is None else float(qdist)
        detail["q_limit"] = None if q_limit is None else float(q_limit)
    if scale.get("wide_side") == "unevidenced" and log_ratio > hi and (log_fail or q_fail):
        return "WIDE_UNEVIDENCED"
    if log_fail or q_fail:
        if log_fail:
            text = f"scale log-ratio {log_ratio:.2f} is outside [{lo:.2f}, {hi:.2f}] by more than {allow:.2f}"
        else:
            text = f"scale log-ratio {log_ratio:.2f} is inside [{lo:.2f}, {hi:.2f}]"
        if q_fail and q_limit is not None:
            text += f"; quantile distance {qdist:.2f} (tol {q_limit:.2f})"
        return text
    return None


def _grade_g1_posterior(
    items: list[dict[str, Any]],
    idata: Any,
    prior: Mapping[str, np.ndarray],
    oracle: Mapping[str, Any],
) -> None:
    """Fail a posterior that is still the prior on the sealed signal columns.

    Laplace fits with prior SD 0.2 through 5 shrink those columns to a median
    SD ratio of at most 0.75. An unconditioned copy stays near ratio 1 and
    mean shift 0. The failure requires both, so a tight prior that moves the
    means still passes.
    """
    post = _arrays_from_group(getattr(idata, "posterior", None)) if idata is not None else {}
    signals = oracle.get("signal_index")
    if not isinstance(signals, list) or not signals:
        return
    if "beta" not in post or "beta" not in prior:
        items.append(_item("S", "S-G1b", "unevidenced", "need posterior and prior beta on the sealed signal columns", code="W-UNEV", critical=True))
        return
    try:
        post_beta = np.asarray(post["beta"], dtype=float).reshape(-1, np.asarray(post["beta"]).shape[-1])
        prior_beta = np.asarray(prior["beta"], dtype=float).reshape(-1, np.asarray(prior["beta"]).shape[-1])
        index = np.asarray(signals, dtype=int)
        post_s = post_beta[:, index]
        prior_s = prior_beta[:, index]
    except (ValueError, IndexError):
        items.append(_item("S", "S-G1b", "unevidenced", "beta draws do not match the signal columns", code="W-UNEV", critical=True))
        return
    prior_sd = np.std(prior_s, axis=0, ddof=1)
    post_sd = np.std(post_s, axis=0, ddof=1)
    if np.any(prior_sd <= 0):
        items.append(_item("S", "S-G1b", "unevidenced", "prior beta has no spread on a signal column", code="W-UNEV", critical=True))
        return
    ratio = float(np.median(post_sd / prior_sd))
    shift = float(np.median(np.abs(post_s.mean(axis=0) - prior_s.mean(axis=0)) / prior_sd))
    evidence = f"signal SD ratio {ratio:.2f}, median mean shift {shift:.2f} prior SD"
    if ratio > 0.90 and shift < 0.20:
        items.append(_item("S", "S-G1b", "fail", "posterior beta is not distinguishable from the prior; " + evidence, code="S-EST", critical=True))
    else:
        items.append(_item("S", "S-G1b", "pass", evidence, critical=True))
