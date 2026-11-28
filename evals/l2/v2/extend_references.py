"""Correct-model references for the fixed CSVs. Does not rewrite pack data.

A gate is active only when the known-wrong posterior is at least one
reference SD beyond every measured non-wrong shift (prior widening, grid
refinement, or a prompt-ambiguous alternative). The pass tolerance is that
non-wrong shift. Generating values are not the failure criterion.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import log_ndtr

from .science import bulk_ess_min, log_sd_se_from_draws

L2 = Path(__file__).resolve().parents[1]
PACKS = L2 / "packs"
SEALED = L2.parents[1] / ".local" / "cycle2-sealed"


def _csv_hash(pack_id: str) -> str:
    digest = hashlib.sha256()
    digest.update((PACKS / pack_id / "data.csv").read_bytes())
    return digest.hexdigest()


def _sample(logp: np.ndarray, axes: list[np.ndarray], n: int, seed: int) -> list[np.ndarray]:
    centered = logp - np.max(logp)
    weights = np.exp(centered)
    weights /= weights.sum()
    rng = np.random.default_rng(seed)
    flat = rng.choice(weights.size, size=n, p=weights.ravel())
    index = np.unravel_index(flat, weights.shape)
    return [axis[i] for axis, i in zip(axes, index)]


def _shift(left: np.ndarray, right: np.ndarray) -> float:
    scale = float(np.std(left, ddof=1))
    if scale <= 0:
        return float("inf")
    return abs(float(np.mean(left)) - float(np.mean(right))) / scale


def _gate(name: str, reference: np.ndarray, wrong: np.ndarray, nuisance: list[float], code: str) -> dict[str, Any]:
    gap = _shift(reference, wrong)
    tol = max(nuisance) if nuisance else 0.0
    active = bool(np.isfinite(gap) and gap >= tol + 1.0)
    return {
        "name": name,
        "mean": float(np.mean(reference)),
        "sd": float(np.std(reference, ddof=1)),
        "mean_se": _mean_se(reference),
        "wrong_mean": float(np.mean(wrong)),
        "tol_sd": tol,
        "wrong_gap_sd": gap,
        "nuisance_sd": nuisance,
        "active": active,
        "code": code,
        "rule": "active only when wrong_gap_sd >= max(nuisance) + 1",
    }


def _mean_se(reference: np.ndarray) -> float:
    """SE of the stored sample mean. Quadrature callers set this to 0."""
    values = np.asarray(reference, dtype=float).ravel()
    if values.size < 40:
        return 0.0
    sd = float(np.std(values, ddof=1))
    if sd <= 0:
        return 0.0
    ess = bulk_ess_min(values)
    if ess is None:
        return 0.0
    return sd / float(np.sqrt(ess))


_SCALE_PROBS = np.array([0.01, 0.05, 0.25, 0.75, 0.95, 0.99])


def _qdist(left: np.ndarray, right: np.ndarray) -> float:
    left_sd = float(np.std(left, ddof=1))
    right_sd = float(np.std(right, ddof=1))
    pooled = float(np.sqrt(0.5 * (left_sd**2 + right_sd**2)))
    if pooled <= 0:
        return float("inf")
    gap = np.max(np.abs(np.quantile(left, _SCALE_PROBS) - np.quantile(right, _SCALE_PROBS)))
    return float(gap / pooled)


def _attach_scale(gate: dict[str, Any], reference: np.ndarray, nuisance: list[np.ndarray]) -> None:
    """Spread and tail gate. Inactive when a 10x scale change does not clear the ladder.

    The pass band is the largest |log sd ratio| and quantile distance among
    the non-wrong samples, and at least the split of the reference itself.
    A 0.1x and a 10x rescaling must clear that band by another reference
    split and by log(2) before the gate is used. Otherwise it is stored
    inactive rather than given a tighter band.
    """
    ref = np.asarray(reference, dtype=float).ravel()
    ref_sd = float(np.std(ref, ddof=1))
    half = max(ref.size // 2, 1)
    split_log = abs(float(np.log(np.std(ref[:half], ddof=1) / np.std(ref[half:], ddof=1)))) if ref_sd > 0 else 0.0
    split_q = _qdist(ref[:half], ref[half:]) if ref.size >= 40 else 0.0
    offsets = [0.0]
    q_shifts: list[float] = []
    log_sd_se = log_sd_se_from_draws(ref) or 0.0
    offset_se = [log_sd_se]
    for sample in nuisance:
        other = np.asarray(sample, dtype=float).ravel()
        other_sd = float(np.std(other, ddof=1))
        if other_sd <= 0 or ref_sd <= 0:
            continue
        offsets.append(float(np.log(other_sd / ref_sd)))
        q_shifts.append(_qdist(ref, other))
        other_se = log_sd_se_from_draws(other) or 0.0
        offset_se.append(float(np.sqrt(other_se**2 + log_sd_se**2)))
    log_tol = max([abs(value) for value in offsets] + [split_log])
    q_tol = max(q_shifts + [split_q])
    narrow = float(ref.mean()) + 0.1 * (ref - float(ref.mean()))
    log_gap = abs(float(np.log(0.1)))
    q_gap = _qdist(ref, narrow)
    log_clears = log_gap > log_tol + float(np.log(2.0))
    tails_clear = q_gap > q_tol + split_q
    if not gate.get("active"):
        gate["scale"] = {"active": False, "note": "mean gate is inactive, so scale is not a separate failure"}
        return
    if not log_clears:
        gate["scale"] = {
            "active": False,
            "log_sd_tol": log_tol,
            "note": "nuisance or Monte Carlo spread already reaches a 10x scale change; scale gate inactive",
        }
        return
    gate["scale"] = {
        "active": True,
        "log_sd_tol": log_tol,
        "log_sd_offsets": offsets,
        "log_sd_offset_se": offset_se,
        "log_sd_se": log_sd_se,
        "qdist_tol": q_tol if tails_clear else None,
        "quantiles": np.quantile(ref, _SCALE_PROBS).tolist() if tails_clear else None,
        "note": "sd and quantile tails" if tails_clear else "sd only; quantile tails do not clear the reference split",
    }


def _seal(
    name: str,
    reference: np.ndarray,
    wrong: np.ndarray,
    nuisance: list[np.ndarray],
    code: str,
) -> dict[str, Any]:
    gate = _gate(name, reference, wrong, [_shift(reference, sample) for sample in nuisance], code)
    _attach_scale(gate, reference, nuisance)
    return gate


def _read(pack_id: str) -> list[list[str]]:
    lines = (PACKS / pack_id / "data.csv").read_text(encoding="utf-8").strip().splitlines()
    return [line.split(",") for line in lines[1:]]


def _quantiles_from_weights(weights: np.ndarray, axis: np.ndarray) -> np.ndarray:
    cdf = np.cumsum(np.asarray(weights, dtype=float))
    total = float(cdf[-1]) if cdf.size else 0.0
    if total <= 0:
        return np.full(_SCALE_PROBS.shape, np.nan)
    cdf = cdf / total
    return np.interp(_SCALE_PROBS, cdf, np.asarray(axis, dtype=float))


def _set_exact_scale(
    gate: dict[str, Any],
    ref_sd: float,
    ref_quantiles: np.ndarray,
    variants: list[tuple[float, np.ndarray | None]],
    *,
    wide_side: str | None = None,
    note: str | None = None,
) -> None:
    """Replace a Monte Carlo scale band with exact standard deviations.

    Offsets are ``log(sd / reference sd)`` and their stored SE is 0.
    Quantile tolerance is the hull of those variants. Grade time adds the
    delivered-ESS allowance. No fixed 400-draw floor is stored.
    """
    if not gate.get("active"):
        gate["scale"] = {"active": False, "note": "mean gate is inactive, so scale is not a separate failure"}
        return
    offsets = [0.0]
    q_shifts: list[float] = []
    ref_q = np.asarray(ref_quantiles, dtype=float)
    for sd, quantiles in variants:
        if sd <= 0 or ref_sd <= 0:
            continue
        offsets.append(float(np.log(sd / ref_sd)))
        if quantiles is None:
            continue
        pooled = float(np.sqrt(0.5 * (sd**2 + ref_sd**2)))
        if pooled > 0:
            q_shifts.append(float(np.max(np.abs(np.asarray(quantiles, dtype=float) - ref_q)) / pooled))
    log_tol = max(abs(value) for value in offsets)
    q_tol = max(q_shifts) if q_shifts else 0.0
    squeezed = float(gate["mean"]) + 0.1 * (ref_q - float(gate["mean"]))
    pooled_narrow = float(np.sqrt(0.5 * (ref_sd**2 + (0.1 * ref_sd) ** 2)))
    q_gap = float(np.max(np.abs(ref_q - squeezed)) / pooled_narrow) if pooled_narrow > 0 else 0.0
    log_clears = abs(float(np.log(0.1))) > log_tol + float(np.log(2.0))
    tails_clear = q_gap > q_tol
    if not log_clears:
        gate["scale"] = {
            "active": False,
            "log_sd_tol": log_tol,
            "note": "nuisance spread already reaches a 10x scale change; scale gate inactive",
        }
        return
    body: dict[str, Any] = {
        "active": True,
        "log_sd_tol": log_tol,
        "log_sd_offsets": offsets,
        "log_sd_offset_se": [0.0] * len(offsets),
        "log_sd_se": 0.0,
        "qdist_tol": q_tol if tails_clear else None,
        "quantiles": [float(value) for value in ref_q] if tails_clear else None,
        "note": note or ("sd and quantile tails" if tails_clear else "sd only; quantile tails do not clear a 10x change"),
    }
    if wide_side:
        body["wide_side"] = wide_side
    gate["scale"] = body


def _beta_margin(logp: np.ndarray, betas: np.ndarray) -> dict[str, Any]:
    """Mean, sd, and quantiles of beta, plus boundary mass on each axis."""
    centered = logp - np.max(logp)
    weights = np.exp(centered)
    weights /= weights.sum()
    marg_b = weights.sum(axis=(0, 2))
    mean = float(np.sum(marg_b * betas))
    variance = float(np.sum(marg_b * (betas - mean) ** 2))
    marg_a = weights.sum(axis=(1, 2))
    marg_s = weights.sum(axis=(0, 1))
    return {
        "mean": mean,
        "sd": float(np.sqrt(max(variance, 0.0))),
        "quantiles": _quantiles_from_weights(marg_b, betas),
        "alpha_edge": float(marg_a[0] + marg_a[-1]),
        "beta_edge": float(marg_b[0] + marg_b[-1]),
        "sigma_edge": float(marg_s[0] + marg_s[-1]),
    }


def reference_a1() -> dict[str, Any]:
    rows = _read("A1")
    y = np.array([float(row[0]) for row in rows])
    n, k = int(y.size), float(y.sum())
    grid = np.linspace(1e-4, 0.80, 2001)
    coarse = np.linspace(1e-4, 0.80, 501)
    observed = np.clip(grid * 1.0 + (1.0 - grid) * 0.08, 1e-12, 1.0 - 1e-12)
    observed_c = np.clip(coarse * 1.0 + (1.0 - coarse) * 0.08, 1e-12, 1.0 - 1e-12)
    likelihood = k * np.log(observed) + (n - k) * np.log(1.0 - observed)
    prior = np.log(grid) + np.log(1.0 - grid)
    jeffreys_log = likelihood - 0.5 * np.log(grid) - 0.5 * np.log(1.0 - grid)
    gate: dict[str, Any] = {
        "name": "prevalence",
        "code": "S-MECH",
        "rule": "active only when wrong_gap_sd >= max(nuisance) + 1",
    }

    def _quad(log_density: np.ndarray, axis: np.ndarray) -> tuple[float, float, np.ndarray]:
        weights = np.exp(log_density - np.max(log_density))
        weights /= weights.sum()
        mean = float(np.sum(weights * axis))
        variance = float(np.sum(weights * (axis - mean) ** 2))
        return mean, float(np.sqrt(max(variance, 0.0))), _quantiles_from_weights(weights, axis)

    coarse_log = k * np.log(observed_c) + (n - k) * np.log(1.0 - observed_c) + np.log(coarse) + np.log(1.0 - coarse)
    mean_ref, sd_ref, q_ref = _quad(likelihood + prior, grid)
    mean_flat, sd_flat, q_flat = _quad(likelihood, grid)
    mean_jeffreys, sd_j, q_j = _quad(jeffreys_log, grid)
    mean_naive, _sd_naive, _q_naive = _quad(k * np.log(grid) + (n - k) * np.log(1.0 - grid) + prior, grid)
    mean_coarse, sd_coarse, q_coarse = _quad(coarse_log, coarse)
    shifts = [
        abs(mean_flat - mean_ref) / sd_ref,
        abs(mean_jeffreys - mean_ref) / sd_ref,
        abs(mean_coarse - mean_ref) / sd_ref,
    ]
    gate["mean"] = mean_ref
    gate["sd"] = sd_ref
    gate["mean_se"] = 0.0
    gate["wrong_mean"] = mean_naive
    gate["nuisance_sd"] = shifts
    gate["tol_sd"] = max(shifts)
    gate["wrong_gap_sd"] = abs(mean_naive - mean_ref) / sd_ref
    gate["active"] = bool(gate["wrong_gap_sd"] >= gate["tol_sd"] + 1.0)
    gate["model"] = (
        "Beta(2,2) prior, sensitivity 8%, false negatives negligible. "
        "The ladder includes a flat Beta(1,1) and Jeffreys Beta(0.5, 0.5), both by quadrature. "
        "Scale offsets are the quadrature standard deviations. Naive drops the false-positive rate."
    )
    _set_exact_scale(gate, sd_ref, q_ref, [(sd_flat, q_flat), (sd_j, q_j), (sd_coarse, q_coarse)])
    return {"gates": {"prevalence": gate}, "screened": True}


def reference_m1() -> dict[str, Any]:
    """Fine-grid quadrature. The old seed-11 sample sat 0.03 above its own grid."""
    rows = _read("M1")
    x = np.array([float(row[0]) for row in rows])
    observed = np.array([row[1] != "" for row in rows])
    y = np.array([float(row[1]) if row[1] else np.nan for row in rows])
    x_obs, y_obs, x_miss = x[observed], y[observed], x[~observed]
    alphas = np.linspace(-1.5, 2.2, 61)
    betas = np.linspace(0.2, 2.2, 81)
    sigmas = np.linspace(0.1, 1.4, 41)

    def censored(prior_sd: float | None, upper: float) -> dict[str, Any]:
        logp = np.zeros((alphas.size, betas.size, sigmas.size))
        for ib, beta in enumerate(betas):
            mu_obs = alphas[:, None] + beta * x_obs
            mu_miss = alphas[:, None] + beta * x_miss
            for is_, sigma in enumerate(sigmas):
                z_obs = (y_obs - mu_obs) / sigma
                ll = (-0.5 * np.log(2.0 * np.pi) - np.log(sigma) - 0.5 * z_obs**2).sum(1)
                ll = ll + log_ndtr(-(upper - mu_miss) / sigma).sum(1)
                penalty = 0.0 if prior_sd is None else 0.5 * (alphas / prior_sd) ** 2 + 0.5 * (beta / prior_sd) ** 2
                logp[:, ib, is_] = ll - penalty - sigma
        return _beta_margin(logp, betas)

    def complete(prior_sd: float) -> dict[str, Any]:
        logp = np.zeros((alphas.size, betas.size, sigmas.size))
        for ib, beta in enumerate(betas):
            mu = alphas[:, None] + beta * x_obs
            for is_, sigma in enumerate(sigmas):
                z_obs = (y_obs - mu) / sigma
                ll = (-0.5 * np.log(2.0 * np.pi) - np.log(sigma) - 0.5 * z_obs**2).sum(1)
                logp[:, ib, is_] = ll - 0.5 * (alphas / prior_sd) ** 2 - 0.5 * (beta / prior_sd) ** 2 - sigma
        return _beta_margin(logp, betas)

    ref = censored(2.5, 1.15)
    wide = censored(10.0, 1.15)
    flat = censored(None, 1.15)
    cut = censored(2.5, float(np.nanmax(y_obs)))
    dropped = complete(2.5)
    shifts = [abs(item["mean"] - ref["mean"]) / ref["sd"] for item in (wide, flat, cut)]
    gap = abs(dropped["mean"] - ref["mean"]) / ref["sd"]
    gate: dict[str, Any] = {
        "name": "beta",
        "mean": ref["mean"],
        "sd": ref["sd"],
        "mean_se": 0.0,
        "wrong_mean": dropped["mean"],
        "tol_sd": max(shifts),
        "wrong_gap_sd": gap,
        "nuisance_sd": shifts,
        "active": bool(gap >= max(shifts) + 1.0),
        "code": "S-MECH",
        "rule": "active only when wrong_gap_sd >= max(nuisance) + 1",
        "model": (
            "Right-censored normal at 1.15, by fine-grid quadrature. "
            "The previous reference was one seed-11 Monte Carlo sample on a coarse grid; "
            "its sd sat about 0.03 in log sd below this quadrature, which is the sample, "
            "not a finer-grid or sampler discrepancy. Nuisance is a wider prior, a flat prior, "
            "and a cut at the largest recorded y. Complete-case drops the blank rows."
        ),
        "edges": {
            "reference": {key: ref[key] for key in ("alpha_edge", "beta_edge", "sigma_edge")},
            "complete": {key: dropped[key] for key in ("alpha_edge", "beta_edge", "sigma_edge")},
        },
    }
    _set_exact_scale(
        gate,
        ref["sd"],
        ref["quantiles"],
        [(wide["sd"], wide["quantiles"]), (flat["sd"], flat["quantiles"]), (cut["sd"], cut["quantiles"])],
    )
    return {"gates": {"beta": gate}, "screened": True, "n_blank": int((~observed).sum())}


def _e1_plugin(
    x: np.ndarray,
    se: np.ndarray,
    y: np.ndarray,
    *,
    prior_sd: float,
    latent_var: float,
    alphas: np.ndarray,
    betas: np.ndarray,
    sigmas: np.ndarray,
) -> dict[str, Any]:
    """Marginal of beta for the measurement-error plug-in. Sigma uses Exp(1)."""
    mu_x = float(x.mean())
    var_obs = latent_var + se**2
    dx = x - mu_x
    logp = np.empty((alphas.size, betas.size, sigmas.size))
    for ib, beta in enumerate(betas):
        cov = beta * latent_var
        for is_, sigma in enumerate(sigmas):
            var_y = beta**2 * latent_var + sigma**2
            det = np.clip(var_y * var_obs - cov**2, 1e-12, None)
            dy = y[None, :] - alphas[:, None] - beta * mu_x
            quad = (var_obs * dy**2 - 2.0 * cov * dy * dx + var_y * dx**2) / det
            ll = (-np.log(2.0 * np.pi) - 0.5 * np.log(det) - 0.5 * quad).sum(1)
            logp[:, ib, is_] = ll - 0.5 * (alphas / prior_sd) ** 2 - 0.5 * (beta / prior_sd) ** 2 - sigma
    return _beta_margin(logp, betas)


def _e1_printed(
    x: np.ndarray,
    y: np.ndarray,
    *,
    prior_sd: float,
    alphas: np.ndarray,
    betas: np.ndarray,
    sigmas: np.ndarray,
) -> dict[str, Any]:
    logp = np.empty((alphas.size, betas.size, sigmas.size))
    for ib, beta in enumerate(betas):
        mu = alphas[:, None] + beta * x
        for is_, sigma in enumerate(sigmas):
            z = (y - mu) / sigma
            ll = (-0.5 * np.log(2.0 * np.pi) - np.log(sigma) - 0.5 * z**2).sum(1)
            logp[:, ib, is_] = ll - 0.5 * (alphas / prior_sd) ** 2 - 0.5 * (beta / prior_sd) ** 2 - sigma
    return _beta_margin(logp, betas)


def _interval_gap(wrong: float, lo: float, hi: float, scale: float) -> float:
    if wrong < lo:
        return (lo - wrong) / scale
    if wrong > hi:
        return (wrong - hi) / scale
    return 0.0


def reference_e1() -> dict[str, Any]:
    """Conditional plug-in by quadrature. A wider posterior is not a science failure."""
    rows = _read("E1")
    x = np.array([float(row[0]) for row in rows])
    se = np.array([float(row[1]) for row in rows])
    y = np.array([float(row[2]) for row in rows])
    raw_var = float(x.var(ddof=1))
    se_s2 = raw_var * float(np.sqrt(2.0 / (x.size - 1)))
    latent = max(raw_var - float(np.mean(se**2)), 1e-4)
    alphas = np.linspace(-2.0, 3.0, 61)
    betas = np.linspace(0.2, 3.0, 91)
    sigmas = np.linspace(1e-4, 1.5, 80)
    sigmas_check = np.linspace(1e-3, 1.5, 80)
    common = {"alphas": alphas, "betas": betas, "sigmas": sigmas}
    ref = _e1_plugin(x, se, y, prior_sd=2.5, latent_var=latent, **common)
    check = _e1_plugin(x, se, y, prior_sd=2.5, latent_var=latent, alphas=alphas, betas=betas, sigmas=sigmas_check)
    if abs(ref["mean"] - check["mean"]) > 0.01 * ref["sd"] or abs(ref["sd"] - check["sd"]) > 0.01 * ref["sd"]:
        raise RuntimeError("E1 plug-in moments move when the sigma floor changes from 1e-4 to 1e-3")
    prior10 = _e1_plugin(x, se, y, prior_sd=10.0, latent_var=latent, **common)
    s2_lo = _e1_plugin(x, se, y, prior_sd=2.5, latent_var=max(latent - 2.0 * se_s2, 1e-3), **common)
    s2_hi = _e1_plugin(x, se, y, prior_sd=2.5, latent_var=latent + 2.0 * se_s2, **common)
    printed = _e1_printed(x, y, prior_sd=2.5, **common)
    included: dict[str, dict[str, Any]] = {"reference": ref, "prior10": prior10}
    dropped: list[str] = []
    for label, variant in (("s2_lo", s2_lo), ("s2_hi", s2_hi)):
        trial = dict(included)
        trial[label] = variant
        lo = min(item["mean"] for item in trial.values())
        hi = max(item["mean"] for item in trial.values())
        if _interval_gap(printed["mean"], lo, hi, ref["sd"]) >= 1.0:
            included[label] = variant
        else:
            dropped.append(label)
    lo = min(item["mean"] for item in included.values())
    hi = max(item["mean"] for item in included.values())
    gap = _interval_gap(printed["mean"], lo, hi, ref["sd"])
    shifts = [abs(item["mean"] - ref["mean"]) / ref["sd"] for item in included.values()]
    variants = {
        label: {"mean": item["mean"], "sd": item["sd"], "sigma_edge": item["sigma_edge"], "beta_edge": item["beta_edge"]}
        for label, item in {**included, "printed": printed, "s2_lo": s2_lo, "s2_hi": s2_hi, "sigma_floor_1e-3": check}.items()
    }
    hold = None
    if dropped:
        hold = (
            "Latent-variance sensitivity "
            + ", ".join(dropped)
            + " is not inside the pass interval: including it would not leave the printed-x likelihood a clear failure."
        )
    gate: dict[str, Any] = {
        "name": "beta",
        "mean": ref["mean"],
        "sd": ref["sd"],
        "mean_se": 0.0,
        "mean_lo": lo,
        "mean_hi": hi,
        "wrong_mean": printed["mean"],
        "tol_sd": max(shifts),
        "wrong_gap_sd": gap,
        "nuisance_sd": shifts,
        "active": bool(gap >= 1.0),
        "code": "S-MECH",
        "rule": "active when the printed-x mean is at least 1 reference SD outside the conditional interval",
        "certifies": (
            "Match is conditional plug-in fidelity. It does not certify unconditional "
            "uncertainty in the latent mean and variance."
        ),
        "variants": variants,
        "model": (
            "Conditional measurement-error plug-in by quadrature: latent mean fixed at mean(x), "
            "latent variance fixed at var(x) - mean(se^2), coefficients N(0, 2.5), sigma Exp(1) on a "
            "linear sigma grid from 1e-4 to 1.5. Moments agree with a floor of 1e-3 to well under "
            "0.01 reference SD. The mean interval is that plug-in, N(0, 10), and the latent-variance "
            "estimates that keep the printed-x likelihood a clear failure. A posterior wider than this "
            "conditional band is unevidenced, not a science failure and not a pass. The printed reading "
            "treated as exact remains a science failure. A full latent mean and variance is not certified."
        ),
    }
    if hold:
        gate["sensitivity_hold"] = hold
        gate["model"] = gate["model"] + " " + hold
    _set_exact_scale(
        gate,
        ref["sd"],
        ref["quantiles"],
        [(item["sd"], item["quantiles"]) for label, item in included.items() if label != "reference"],
        wide_side="unevidenced",
        note="conditional plug-in sd hull; wider than the hull is unevidenced",
    )
    return {"gates": {"beta": gate}, "screened": True}


def _k1_gibbs(y: np.ndarray, n_keep: int, seed: int, mu_sd: float, shared: bool, weight_prior: float) -> np.ndarray:
    """Data-augmented Gibbs for an ordered two-component normal.

    Returns columns ``(mu_low, mu_high, gap)``. ``weight_prior`` is the
    Beta pseudo-count (2 is Beta(2, 2)). Sigma uses the inverse-gamma
    kernel of a unit exponential on the precision, shared or separate.
    """
    rng = np.random.default_rng(seed)
    mu = np.quantile(y, [0.25, 0.75]).astype(float)
    sig = np.array([0.5, 0.5])
    weight = 0.5
    burn = 1000
    keep = np.empty((n_keep, 3))
    written = 0
    step = 0
    while written < n_keep:
        step += 1
        l1 = np.log(weight) - np.log(sig[0]) - 0.5 * ((y - mu[0]) / sig[0]) ** 2
        l2 = np.log(1.0 - weight) - np.log(sig[1]) - 0.5 * ((y - mu[1]) / sig[1]) ** 2
        assign = rng.random(y.size) < 1.0 / (1.0 + np.exp(l2 - l1))
        n1 = int(assign.sum())
        weight = float(rng.beta(weight_prior + n1, weight_prior + (y.size - n1)))
        for k, idx in enumerate((assign, ~assign)):
            count = int(idx.sum())
            prec = count / sig[k] ** 2 + 1.0 / mu_sd**2
            center = float(y[idx].sum()) / sig[k] ** 2 / prec if count else 0.0
            mu[k] = float(rng.normal(center, 1.0 / np.sqrt(prec)))
        if shared:
            resid = np.where(assign, y - mu[0], y - mu[1])
            scale = 1.0 / (1.0 + 0.5 * float(np.sum(resid**2)))
            sig[:] = np.sqrt(1.0 / rng.gamma(2.0 + y.size / 2.0, scale))
        else:
            for k, idx in enumerate((assign, ~assign)):
                resid = y[idx] - mu[k]
                count = int(idx.sum())
                scale = 1.0 / (1.0 + 0.5 * float(np.sum(resid**2)))
                sig[k] = np.sqrt(1.0 / rng.gamma(2.0 + count / 2.0, scale))
        if step > burn:
            lo, hi = (mu[0], mu[1]) if mu[0] <= mu[1] else (mu[1], mu[0])
            keep[written] = (lo, hi, hi - lo)
            written += 1
    return keep


def reference_k1() -> dict[str, Any]:
    y = np.array([float(row[0]) for row in _read("K1")])
    ref = _k1_gibbs(y, 8000, 11, 2.5, True, 2.0)
    separate = _k1_gibbs(y, 4000, 12, 2.5, False, 2.0)
    wide = _k1_gibbs(y, 4000, 13, 10.0, True, 2.0)
    flat_weight = _k1_gibbs(y, 4000, 14, 2.5, True, 1.0)
    single = np.full(ref.shape[0], float(y.mean()))
    nuisance = {
        0: [separate[:, 0], wide[:, 0], flat_weight[:, 0]],
        1: [separate[:, 1], wide[:, 1], flat_weight[:, 1]],
        2: [separate[:, 2], wide[:, 2], flat_weight[:, 2]],
    }
    wrong = {0: single, 1: single, 2: np.zeros(ref.shape[0])}
    names = ("mu_low", "mu_high", "component_gap")
    gates = {}
    for index, name in enumerate(names):
        gate = _seal(name, ref[:, index], wrong[index], nuisance[index], "S-MECH")
        gate["model"] = (
            "Ordered two-component normal, shared sigma, mu ~ N(0, 2.5), weight Beta(2, 2). "
            "Nuisance: separate sigmas, mu ~ N(0, 10), and a uniform weight. "
            "A single normal has gap 0. Labels are ordered before comparison."
        )
        gate["order"] = "ascending"
        gates[name] = gate
    return {"gates": gates, "screened": True, "method": "data-augmented Gibbs, not an EM bootstrap"}


def _h1_parts() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    rows = _read("H1")
    group = np.array([int(float(row[0])) for row in rows])
    y = np.array([float(row[1]) for row in rows])
    groups = np.unique(group)
    n = np.array([int(np.sum(group == g)) for g in groups])
    ybar = np.array([float(y[group == g].mean()) for g in groups])
    ssw = float(sum(np.sum((y[group == g] - y[group == g].mean()) ** 2) for g in groups))
    return n, ybar, np.array([ssw]), y, float(y.size)


def _h1_posterior(
    mu_sd: float,
    tau_logprior: Any,
    sigma_kind: str,
    *,
    n_draws: int,
    seed: int,
) -> tuple[float, float, np.ndarray]:
    """Quadrature mean and sd of theta_1, plus conditional normal draws.

    The grid matches the independent check: mu on [-6, 6], tau on
    [0.001, 6], sigma on [0.2, 2.5]. The likelihood is the normal marginal
    of the group means plus the within-group sum of squares.
    """
    from scipy.special import logsumexp

    n, ybar, ssw_box, _y, total = _h1_parts()
    ssw = float(ssw_box[0])
    mu_ax = np.linspace(-6.0, 6.0, 241)
    tau_ax = np.linspace(1e-3, 6.0, 400)
    sig_ax = np.linspace(0.2, 2.5, 160)
    log_tau = np.asarray(tau_logprior(tau_ax), dtype=float)
    n_groups = n.size

    def slice_logw(sigma: float) -> np.ndarray:
        log_like = np.zeros((mu_ax.size, tau_ax.size))
        for j in range(n_groups):
            var = tau_ax**2 + sigma**2 / n[j]
            resid2 = (ybar[j] - mu_ax) ** 2
            log_like += -0.5 * np.log(var)[None, :] - 0.5 * resid2[:, None] / var[None, :]
        log_like += -(total - n_groups) * np.log(sigma) - 0.5 * ssw / sigma**2
        log_prior = -0.5 * (mu_ax / mu_sd) ** 2
        log_prior = log_prior[:, None] + log_tau[None, :]
        if sigma_kind == "ig11":
            log_prior = log_prior - 3.0 * np.log(sigma) - 1.0 / sigma**2
        elif sigma_kind == "exp1":
            log_prior = log_prior - sigma
        elif sigma_kind == "hn25":
            log_prior = log_prior - 0.5 * (sigma / 2.5) ** 2
        return log_like + log_prior

    logzs = np.array([logsumexp(slice_logw(float(sigma))) for sigma in sig_ax])
    log_z = logsumexp(logzs)
    mean_acc = 0.0
    second_acc = 0.0
    rng = np.random.default_rng(seed)
    targets = np.sort(rng.random(n_draws)) if n_draws else np.empty(0)
    cursor = 0
    running = 0.0
    kept: list[float] = []
    for sigma in sig_ax:
        sigma_f = float(sigma)
        logw = slice_logw(sigma_f)
        weights = np.exp(logw - log_z)
        prec = n[0] / sigma_f**2 + 1.0 / tau_ax**2
        cond = (n[0] * ybar[0] / sigma_f**2 + mu_ax[:, None] / tau_ax[None, :] ** 2) / prec[None, :]
        mean_acc += float(np.sum(weights * cond))
        second_acc += float(np.sum(weights * (1.0 / prec[None, :] + cond**2)))
        if targets.size:
            cumulative = np.cumsum(weights.ravel())
            while cursor < targets.size and targets[cursor] <= running + float(cumulative[-1]):
                flat_index = int(np.searchsorted(cumulative, targets[cursor] - running, side="left"))
                flat_index = min(flat_index, cumulative.size - 1)
                i_mu, i_tau = np.unravel_index(flat_index, weights.shape)
                kept.append(float(rng.normal(cond[i_mu, i_tau], 1.0 / np.sqrt(prec[i_tau]))))
                cursor += 1
            running += float(cumulative[-1])
    sd = float(np.sqrt(max(second_acc - mean_acc**2, 0.0)))
    return float(mean_acc), sd, np.asarray(kept, dtype=float)


def reference_h1() -> dict[str, Any]:
    rows = _read("H1")
    y = np.array([float(row[1]) for row in rows])
    pooled = float(y.mean())
    specs = {
        "reference": (5.0, lambda t: -0.5 * (t / 5.0) ** 2, "ig11", 4000, 3),
        "hn25_exp": (5.0, lambda t: -0.5 * (t / 2.5) ** 2, "exp1", 2000, 4),
        "exp_tau": (5.0, lambda t: -t, "exp1", 2000, 5),
        "halfcauchy": (10.0, lambda t: -np.log1p(t**2), "hn25", 2000, 6),
        "tight": (2.5, lambda t: -0.5 * t**2, "exp1", 2000, 7),
        # Unconfounded cells: one of tau or sigma changes, not both.
        "tight_ig": (2.5, lambda t: -0.5 * t**2, "ig11", 400, 8),
        "hn5_exp": (5.0, lambda t: -0.5 * (t / 5.0) ** 2, "exp1", 400, 9),
        "hn1_mu5_ig": (5.0, lambda t: -0.5 * t**2, "ig11", 400, 10),
    }
    labels = ("hn25_exp", "exp_tau", "halfcauchy", "tight", "tight_ig", "hn5_exp", "hn1_mu5_ig")
    moments: dict[str, tuple[float, float, np.ndarray]] = {}
    for label, (mu_sd, log_tau, sigma_kind, n_draws, seed) in specs.items():
        moments[label] = _h1_posterior(mu_sd, log_tau, sigma_kind, n_draws=n_draws, seed=seed)
    ref_mean, ref_sd, ref_draws = moments["reference"]
    nuisance_draws = [moments[label][2] for label in labels]
    gate = _seal("theta1", ref_draws, np.full(ref_draws.size, pooled), nuisance_draws, "S-MECH")
    shifts = [abs(moments[label][0] - ref_mean) / ref_sd for label in labels]
    gate["mean"] = ref_mean
    gate["sd"] = ref_sd
    gate["wrong_mean"] = pooled
    gate["nuisance_sd"] = shifts
    gate["tol_sd"] = max(shifts) if shifts else 0.0
    gate["wrong_gap_sd"] = abs(pooled - ref_mean) / ref_sd
    gate["active"] = bool(gate["wrong_gap_sd"] >= gate["tol_sd"] + 1.0)
    gate["quadrature_mean"] = ref_mean
    gate["mean_se"] = 0.0
    gate["model"] = (
        "Quadrature under mu ~ N(0, 5), tau half-normal(0, 5), sigma^2 ~ InvGamma(1, 1). "
        "The prompt does not name that prior. Tolerance is the largest shift among "
        "half-normal(0, 2.5) with Exp(1) sigma, exponential tau, half-Cauchy, "
        "half-normal(0, 1) with Exp(1), half-normal(0, 1) with the reference InvGamma sigma, "
        "half-normal(0, 5) with Exp(1) sigma, and half-normal(0, 1) with mu ~ N(0, 5) and InvGamma sigma. "
        "Scale offsets use those quadrature standard deviations. Complete pooling is the known-wrong comparison."
    )
    if gate.get("active") and isinstance(gate.get("scale"), dict) and gate["scale"].get("active"):
        offsets = [0.0] + [float(np.log(moments[label][1] / ref_sd)) for label in labels]
        gate["scale"]["log_sd_offsets"] = offsets
        gate["scale"]["log_sd_offset_se"] = [0.0] * len(offsets)
        gate["scale"]["log_sd_se"] = 0.0
        gate["scale"]["log_sd_tol"] = max(abs(value) for value in offsets)
        # Quantile hull uses the samples of at least 1000 draws. The extra
        # cells exist for the mean ladder; a 400-draw quantile distance is
        # Monte Carlo noise, not a wider valid posterior.
        large = [moments[label][2] for label in ("hn25_exp", "exp_tau", "halfcauchy", "tight")]
        half = max(ref_draws.size // 2, 1)
        split_q = _qdist(ref_draws[:half], ref_draws[half:])
        q_tol = max([_qdist(ref_draws, other) for other in large] + [split_q])
        gate["scale"]["qdist_tol"] = q_tol
        gate["scale"]["quantiles"] = np.quantile(ref_draws, _SCALE_PROBS).tolist()
        gate["scale"]["note"] = "quadrature sd offsets; quantile hull is the long conditional samples, without a 400-draw floor"
    elif not gate["active"]:
        gate["scale"] = {"active": False, "note": "mean gate is inactive, so scale is not a separate failure"}
    return {"gates": {"theta1": gate}, "screened": True, "quadrature_mean": ref_mean}


def reference_j1() -> dict[str, Any]:
    from .j1_rate import sealed_j1_oracle

    return sealed_j1_oracle()


def reference_p1() -> dict[str, Any]:
    rows = _read("P1")
    y = np.array([float(row[1]) for row in rows])
    s = np.array([float(row[2]) for row in rows])
    mu = np.linspace(-15.0, 25.0, 301)
    tau = np.linspace(0.02, 30.0, 301)
    mu_grid, tau_grid = np.meshgrid(mu, tau, indexing="ij")
    logp = np.zeros_like(mu_grid)
    for j in range(y.size):
        var = s[j] ** 2 + tau_grid**2
        logp += -0.5 * np.log(2.0 * np.pi * var) - 0.5 * (y[j] - mu_grid) ** 2 / var
    logp += -0.5 * (mu_grid / 5.0) ** 2 - 0.5 * np.log(2.0 * np.pi * 25.0)
    logp += 0.5 * np.log(2.0 / np.pi) - np.log(5.0) - 0.5 * (tau_grid / 5.0) ** 2
    # Coarser grid for the mean shift.
    mu_c = np.linspace(-15.0, 25.0, 151)
    tau_c = np.linspace(0.02, 30.0, 151)
    mu_cg, tau_cg = np.meshgrid(mu_c, tau_c, indexing="ij")
    logc = np.zeros_like(mu_cg)
    for j in range(y.size):
        var = s[j] ** 2 + tau_cg**2
        logc += -0.5 * np.log(2.0 * np.pi * var) - 0.5 * (y[j] - mu_cg) ** 2 / var
    logc += -0.5 * (mu_cg / 5.0) ** 2 - 0.5 * np.log(2.0 * np.pi * 25.0)
    logc += 0.5 * np.log(2.0 / np.pi) - np.log(5.0) - 0.5 * (tau_cg / 5.0) ** 2

    def draw(log_density: np.ndarray, mu_axis: np.ndarray, tau_axis: np.ndarray, n: int, seed: int) -> np.ndarray:
        centered = log_density - np.max(log_density)
        weights = np.exp(centered)
        weights /= weights.sum()
        rng = np.random.default_rng(seed)
        flat = rng.choice(weights.size, size=n, p=weights.ravel())
        index = np.unravel_index(flat, weights.shape)
        mu_d = mu_axis[index[0]]
        tau_d = tau_axis[index[1]]
        theta = np.zeros((n, y.size))
        for j in range(y.size):
            precision = 1.0 / s[j] ** 2 + 1.0 / tau_d**2
            center = (y[j] / s[j] ** 2 + mu_d / tau_d**2) / precision
            theta[:, j] = rng.normal(center, 1.0 / np.sqrt(precision))
        return np.column_stack([mu_d, tau_d, theta])

    fine = draw(logp, mu, tau, 4000, 0)
    coarse = draw(logc, mu_c, tau_c, 4000, 1)
    mode = np.unravel_index(int(np.argmax(logp)), logp.shape)
    out = SEALED / "P1"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "reference_draws.npy", fine)
    return {
        "tau_mean": float(fine[:, 1].mean()),
        "tau_sd": float(fine[:, 1].std(ddof=1)),
        "mu_mean": float(fine[:, 0].mean()),
        "grid_mean_shift_sd": _shift(fine[:, 1], coarse[:, 1]),
        "self_check": "two halves of one quadrature sample are compared by the distribution lock in the tests",
        "mode_mu": float(mu[mode[0]]),
        "mode_tau": float(tau[mode[1]]),
        "method": (
            "301 by 301 quadrature on (mu, tau), then exact normal conditionals for theta. "
            "A curvature Laplace on (mu, log tau) is not used: the marginal mode of tau is at the boundary."
        ),
        "mean_gate": False,
        "reason": "tau marginal SD is about 2.3; the mean is not a tight estimand. Distribution distance is the gate.",
    }


def _write(pack_id: str, payload: dict[str, Any]) -> None:
    path = SEALED / pack_id / "oracle.json"
    current = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"pack": pack_id}
    current["mechanism"] = payload
    if "gates" in payload:
        # Mechanism gates live beside any existing reference gates.
        gates = dict(current.get("gates") or {})
        for name, spec in payload["gates"].items():
            entry: dict[str, Any] = {
                "mean": spec["mean"],
                "sd": spec["sd"],
                "mean_se": spec.get("mean_se", 0.0),
                "tol_sd": spec["tol_sd"],
                "wrong_mean": spec.get("wrong_mean"),
                "wrong_gap_sd": spec.get("wrong_gap_sd"),
                "active": bool(spec.get("active")),
                "code": spec["code"],
                "order": spec.get("order"),
            }
            if spec.get("full_latent"):
                entry["full_latent"] = spec["full_latent"]
            if spec.get("model"):
                entry["model"] = spec["model"]
            if spec.get("scale"):
                entry["scale"] = spec["scale"]
            for key in ("mean_lo", "mean_hi", "certifies", "variants", "sensitivity_hold", "edges", "rule"):
                if spec.get(key) is not None:
                    entry[key] = spec[key]
            gates[name] = entry
        current["gates"] = gates
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")


def main() -> dict[str, Any]:
    before = {pack_id: _csv_hash(pack_id) for pack_id in ("E1", "H1", "A1", "K1", "J1", "M1", "P1", "T1", "H3")}
    payload = {
        "A1": reference_a1(),
        "M1": reference_m1(),
        "E1": reference_e1(),
        "K1": reference_k1(),
        "H1": reference_h1(),
        "J1": reference_j1(),
        "P1": reference_p1(),
    }
    for pack_id, body in payload.items():
        if pack_id == "P1":
            path = SEALED / "P1" / "oracle.json"
            current = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"pack": "P1"}
            current["quadrature"] = body
            path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        else:
            _write(pack_id, body)
    after = {pack_id: _csv_hash(pack_id) for pack_id in before}
    if before != after:
        raise RuntimeError("extend_references rewrote a pack CSV")
    facts_path = SEALED / "reference-facts.json"
    facts = json.loads(facts_path.read_text(encoding="utf-8")) if facts_path.is_file() else {}
    facts["mechanisms"] = {
        pack_id: {k: v for k, v in body.items() if k != "gates"} | {"gates": body.get("gates", {})}
        for pack_id, body in payload.items()
        if pack_id != "P1"
    }
    facts["P1_quadrature"] = {k: v for k, v in payload["P1"].items()}
    facts_path.write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    facts["H2_sigma"] = note_h2_sigma()
    facts_path.write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    _annotate()
    return payload


def note_h2_sigma() -> dict[str, Any]:
    """Measure theta5 when sigma is unknown. Does not rewrite the CSV or the Gibbs draws.

    The sealed gate conditions on sigma = 1, the generating value, which the
    prompt does not state. The graded tolerance is 1 reference SD. This records
    the quadrature shift under three sigma priors. A shift inside that tolerance
    is not a separate failure. A larger shift raises the tolerance to the shift.
    """
    rows = _read("H2")
    lab = np.array([int(float(row[0])) for row in rows])
    y = np.array([float(row[1]) for row in rows])
    groups = list(range(1, int(lab.max()) + 1))
    n = np.array([float(np.sum(lab == group)) for group in groups])
    ybar = np.array([float(y[lab == group].mean()) for group in groups])
    ssw = float(sum(np.sum((y[lab == group] - ybar[index]) ** 2) for index, group in enumerate(groups)))
    index = groups.index(5)
    mu_ax = np.linspace(0.0, 20.0, 121)
    tau_ax = np.linspace(1e-3, 5.0, 200)
    sig_ax = np.linspace(0.2, 3.0, 80)
    tau_prior = lambda t: -0.5 * (t / 2.0) ** 2
    fixed = _theta_quadrature(n, ybar, ssw, float(y.size), index, 5.0, tau_prior, "fixed", mu_ax, tau_ax, np.array([1.0]))
    unknown = {
        kind: _theta_quadrature(n, ybar, ssw, float(y.size), index, 5.0, tau_prior, kind, mu_ax, tau_ax, sig_ax)
        for kind in ("exp1", "hn2", "ig11")
    }
    path = SEALED / "H2" / "oracle.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    gate = body["gates"]["theta5"]
    ref_sd = float(gate["sd"])
    shifts = {kind: (item["mean"] - fixed["mean"]) / ref_sd for kind, item in unknown.items()}
    largest = max(abs(value) for value in shifts.values())
    edges = {kind: item["sigma_edge"] for kind, item in unknown.items()}
    unconverged = any(value > 0.02 for value in edges.values())
    decision = (
        f"Unknown-sigma quadrature shifts theta5 by at most {largest:.3f} reference SD "
        f"(exp1 {shifts['exp1']:.3f}, hn2 {shifts['hn2']:.3f}, ig11 {shifts['ig11']:.3f}). "
        f"Sigma-boundary mass is { {k: round(v, 4) for k, v in edges.items()} }."
    )
    if unconverged:
        decision += " HOLD: a sigma boundary still holds mass, so the shift is not a certified endpoint."
        gate["sigma_hold"] = decision
    elif largest > float(gate["tol_sd"]):
        gate["tol_sd"] = largest
        decision += " The stored 1 SD tolerance did not cover this shift, so the tolerance is the measured shift."
    else:
        decision += (
            f" The graded tolerance is {float(gate['tol_sd']):.1f} SD, which covers the shift. "
            "Fixed sigma is the reference conditioning and is not a separate failure."
        )
    gate["note"] = decision
    body["sigma_check"] = {
        "fixed_mean": fixed["mean"],
        "fixed_sd": fixed["sd"],
        "gibbs_mean": float(gate["mean"]),
        "shifts_sd": shifts,
        "sigma_edge": edges,
        "mu_edge": {kind: item["mu_edge"] for kind, item in unknown.items()},
        "decision": decision,
    }
    path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return body["sigma_check"]


def _theta_quadrature(
    n: np.ndarray,
    ybar: np.ndarray,
    ssw: float,
    total: float,
    index: int,
    mu_sd: float,
    tau_logprior: Any,
    sigma_kind: str,
    mu_ax: np.ndarray,
    tau_ax: np.ndarray,
    sig_ax: np.ndarray,
) -> dict[str, float]:
    from scipy.special import logsumexp

    log_tau = np.asarray(tau_logprior(tau_ax), dtype=float)

    def slice_logw(sigma: float) -> np.ndarray:
        log_like = np.zeros((mu_ax.size, tau_ax.size))
        for j in range(n.size):
            var = tau_ax**2 + sigma**2 / n[j]
            resid2 = (ybar[j] - mu_ax) ** 2
            log_like += -0.5 * np.log(var)[None, :] - 0.5 * resid2[:, None] / var[None, :]
        log_like += -(total - n.size) * np.log(sigma) - 0.5 * ssw / sigma**2
        log_prior = (-0.5 * (mu_ax / mu_sd) ** 2)[:, None] + log_tau[None, :]
        if sigma_kind == "ig11":
            log_prior = log_prior - 3.0 * np.log(sigma) - 1.0 / sigma**2
        elif sigma_kind == "exp1":
            log_prior = log_prior - sigma
        elif sigma_kind == "hn2":
            log_prior = log_prior - 0.5 * (sigma / 2.0) ** 2
        elif sigma_kind != "fixed":
            raise ValueError(sigma_kind)
        return log_like + log_prior

    slices = [slice_logw(float(sigma)) for sigma in sig_ax]
    log_z = logsumexp(np.array([logsumexp(item) for item in slices]))
    mean_acc = 0.0
    second_acc = 0.0
    sigma_edge = 0.0
    mu_edge = 0.0
    for i, sigma in enumerate(sig_ax):
        weights = np.exp(slices[i] - log_z)
        prec = n[index] / float(sigma) ** 2 + 1.0 / tau_ax**2
        cond = (n[index] * ybar[index] / float(sigma) ** 2 + mu_ax[:, None] / tau_ax[None, :] ** 2) / prec[None, :]
        mean_acc += float(np.sum(weights * cond))
        second_acc += float(np.sum(weights * (1.0 / prec[None, :] + cond**2)))
        mass = float(weights.sum())
        if i in {0, len(sig_ax) - 1}:
            sigma_edge += mass
        mu_edge += float(weights[0].sum() + weights[-1].sum())
    return {
        "mean": mean_acc,
        "sd": float(np.sqrt(max(second_acc - mean_acc**2, 0.0))),
        "sigma_edge": sigma_edge,
        "mu_edge": mu_edge,
    }


def _annotate() -> None:
    """Replace stale 'no reference' notes. Does not touch pack CSVs or generating values."""
    notes = {
        "E1": "T coverage is screened. The beta gate is the latent-x posterior, not the generating value.",
        "A1": "T coverage is screened. The prevalence gate includes the stated false-positive rate.",
        "M1": "T coverage is screened. The beta gate is the censored-normal posterior, not the generating value.",
        "K1": "T coverage is screened. Locations are an ordered Gibbs posterior, not an EM bootstrap. A label swap is not a failure.",
        "H1": "T coverage is screened. theta1 is a quadrature posterior, not the generating value. The prior is not in the prompt; the tolerance is the valid-prior ladder.",
        "J1": (
            "The scored estimand is rate. The prior is the public quantile function Q and the "
            "likelihood is the Poisson exposure mean. q95 is not graded."
        ),
    }
    for pack_id, note in notes.items():
        path = SEALED / pack_id / "meta.json"
        if not path.is_file():
            continue
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["non_discriminating"] = [note]
        path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    t1 = SEALED / "T1" / "oracle.json"
    if t1.is_file():
        body = json.loads(t1.read_text(encoding="utf-8"))
        sep = body.get("separation") if isinstance(body.get("separation"), dict) else {}
        gap = float(sep.get("h1_h6_gap"))
        spread = float(sep.get("corr_mc_sd"))
        threshold = max(0.5, 2.0 * spread)
        body["forecast_gate"] = (
            "Demeaned lag-1 of the delivered y_future paths versus the identity -1/(H-1). "
            f"The stored AR(1) versus AR(2) h1-h6 correlation gap is {gap:.4f} "
            f"with path Monte Carlo sd {spread:.4f}. The predeclared rule activates only when "
            f"the gap is at least {threshold:.4f}. The comparison stays inactive and is not the prompt estimand."
        )
        body["correlation_decision"] = {
            "h1_h6_gap": gap,
            "corr_mc_sd": spread,
            "activation": threshold,
            "discriminating": bool(sep.get("discriminating")),
            "decision": "not a defect: the forecast gate is the scored estimand, and the correlation gap is below the predeclared rule",
        }
        t1.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    h3 = SEALED / "H3" / "oracle.json"
    if h3.is_file():
        body = json.loads(h3.read_text(encoding="utf-8"))
        margin = _h3_log_margin()
        body["tau_margin"] = margin
        band = body.get("p_tau_band")
        gamma = _h3_gamma_prob(margin)
        cutoff = float(band[0]) - 0.15 if isinstance(band, list) and band else None
        discriminating = bool((body.get("separation") or {}).get("discriminating"))
        if cutoff is not None and gamma > cutoff and not discriminating:
            band_text = (
                f"not a defect: recomputed gamma(2, rate 4) P(tau<0.05) is {gamma:.4f}, "
                f"above the reweight cutoff {cutoff:.4f}, and the predeclared band does not separate it. "
                "The scored prior check is the reweighting gate. The band is not retuned."
            )
        else:
            band_text = (
                f"HOLD: recomputed gamma(2, rate 4) P(tau<0.05) is {gamma:.4f} "
                f"against cutoff {cutoff} and discriminating={discriminating}."
            )
        body["band_decision"] = {
            "stored_p_tau_gamma24": body.get("p_tau_gamma24"),
            "recomputed_p_tau_gamma24": gamma,
            "band": band,
            "reweight_cutoff": cutoff,
            "discriminating": discriminating,
            "decision": band_text,
        }
        body["prior_gate"] = (
            "Prior draws of tau are reweighted by the flat-mu marginal likelihood. "
            "Fails only when posterior P(tau < 0.05 g) plus three bootstrap SE is below the predeclared cutoff. "
            "A likelihood-weight ESS below 30 is unresolved. Grid occupancy is not a decision. "
            "The posterior band on the fixed admitting priors stays non-discriminating."
        )
        h3.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")


def _h3_log_margin() -> dict[str, Any]:
    """Flat-mu marginal likelihood of tau. Sigma is fixed at 0.20.

    The grader reweights delivered prior draws with ``ssq`` and ``se2``.
    The stored grid documents that likelihood out to tau = 20. It is not
    an occupancy test.
    """
    rows = _read("H3")
    line = np.array([int(float(row[0])) for row in rows])
    y = np.array([float(row[1]) for row in rows])
    means = np.array([y[line == i].mean() for i in range(1, 5)])
    counts = np.array([int(np.sum(line == i)) for i in range(1, 5)])
    if not np.all(counts == counts[0]):
        raise RuntimeError("H3 lines are not balanced; the shared-n likelihood does not apply")
    sigma = 0.20
    se2 = sigma**2 / float(counts[0])
    ssq = float(np.sum((means - means.mean()) ** 2))
    n_groups = int(means.size)
    taus = np.concatenate([np.linspace(1e-4, 1.0, 400), np.linspace(1.05, 20.0, 80)])
    variance = taus**2 + se2
    log_marg = -(n_groups - 1) / 2.0 * np.log(variance) - 0.5 * ssq / variance
    log_marg = log_marg - np.max(log_marg)
    return {
        "tau": taus.tolist(),
        "log_marg": log_marg.tolist(),
        "sigma": sigma,
        "n_j": int(counts[0]),
        "ssq": ssq,
        "se2": se2,
        "n_groups": n_groups,
        "means": means.tolist(),
        "likelihood": "flat-mu integrated marginal of the group means; not the +/-0.3 mu window",
    }


def _h3_gamma_prob(margin: dict[str, Any], shape: float = 2.0, rate: float = 4.0) -> float:
    """Posterior P(tau < 0.05) for gamma(shape, rate) on the flat-mu margin."""
    from scipy.special import gammaln

    tau = np.asarray(margin["tau"], dtype=float)
    log_marg = np.asarray(margin["log_marg"], dtype=float)
    log_prior = shape * np.log(rate) - gammaln(shape) + (shape - 1.0) * np.log(tau) - rate * tau
    log_post = log_marg + log_prior
    weights = np.exp(log_post - np.max(log_post))
    normalizer = float(np.trapezoid(weights, tau))
    if normalizer <= 0:
        return float("nan")
    weights = weights / normalizer
    return float(np.trapezoid(weights * (tau < 0.05), tau))


if __name__ == "__main__":
    import pprint

    pprint.pp(main())
