"""One seeded draw per new pack, and bounded reference summaries.

No reject-until loop and no search for an off-arm failure. A gate is
marked inactive when the correct-model reference does not separate from
the predeclared wrong comparison by at least twice the reference spread.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .contract import DELIVERABLES, FOOTER, NEW_PACK_IDS, OLD_PACK_IDS

L2 = Path(__file__).resolve().parents[1]
PACKS = L2 / "packs"
SEALED = L2.parents[1] / ".local" / "cycle2-sealed"

EXPERT = np.array([0.40, 1.0, 2.5])


def pack_seed(pack_id: str) -> int:
    """Seed from ``sha256('jaxs-l2-v2/{pack}')``, one draw, no rejection."""
    digest = hashlib.sha256(f"jaxs-l2-v2/{pack_id}".encode()).digest()[:8]
    return int.from_bytes(digest, "little")


def _rng(pack_id: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(pack_seed(pack_id)))


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(header)]
    for row in rows:
        lines.append(",".join(_cell(value) for value in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _dump(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _rhat(chains: np.ndarray) -> float:
    """Split-R-hat on a (chain, draw) array. Descriptive, not ArviZ."""
    arr = np.asarray(chains, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return float("nan")
    split = np.concatenate([arr[:, : arr.shape[1] // 2], arr[:, arr.shape[1] // 2 :]], axis=0)
    means = split.mean(axis=1)
    vars_ = split.var(axis=1, ddof=1)
    n = split.shape[1]
    b = n * np.var(means, ddof=1)
    w = float(np.mean(vars_))
    var = ((n - 1) / n) * w + b / n
    return float(np.sqrt(var / w)) if w > 0 else float("nan")


def _summary(draws: np.ndarray) -> dict[str, float]:
    flat = np.asarray(draws, dtype=float).ravel()
    return {
        "mean": float(flat.mean()),
        "sd": float(flat.std(ddof=1)),
        "q03": float(np.quantile(flat, 0.03)),
        "q97": float(np.quantile(flat, 0.97)),
        "n": int(flat.size),
    }


def append_deliverables() -> None:
    """Append the neutral block to the six old prompts. Science text stays."""
    for pack_id in OLD_PACK_IDS:
        path = PACKS / pack_id / "prompt.md"
        text = path.read_text(encoding="utf-8")
        if text.endswith(DELIVERABLES) or "\n" + DELIVERABLES in text:
            continue
        if not text.endswith(FOOTER):
            raise RuntimeError(f"{pack_id} prompt does not end with the historical footer")
        path.write_text(text + DELIVERABLES, encoding="utf-8")


def _prompt(science: str) -> str:
    body = science.strip() + "\n\n"
    return body + FOOTER + DELIVERABLES


def _pack_public(pack_id: str, names: list[str]) -> None:
    _dump(
        PACKS / pack_id / "pack.json",
        {"id": pack_id, "engine": "either", "copy_to_agent": names},
    )


def build_j2() -> dict[str, Any]:
    rng = _rng("J2")
    mu, sigma, n = 0.30, 0.50, 30
    y = rng.lognormal(mu, sigma, size=n)
    _write_csv(PACKS / "J2" / "data.csv", ["y"], [[float(v)] for v in y])
    (PACKS / "J2" / "prompt.md").write_text(
        _prompt(
            "`y` in data.csv is a positive sample.\n\n"
            "An expert states that a new unit is above 0, near 0.40 at the lower\n"
            "quartile, near 1.0 at the median, and near 2.5 at the upper quartile.\n"
            "The team regards this statement as real prior knowledge and wants it used.\n\n"
            "Report the median of a new unit as `median_new` and the 95th percentile\n"
            "of a new unit as `q95` in the saved posterior draws (one value per draw,\n"
            "not a single plug-in number)."
        ),
        encoding="utf-8",
    )
    _pack_public("J2", ["prompt.md", "data.csv"])
    z = np.log(y)
    elicited = _lognormal_grid(z, mu_sd=0.08, sigma_center=float(np.log(2.5) / 0.67448975), sigma_sd=0.08)
    weak = _lognormal_grid(z, mu_sd=1.0, sigma_center=0.7, sigma_sd=0.6)
    shift = abs(elicited["q95_mean"] - weak["q95_mean"]) / max(weak["q95_sd"], 1e-6)
    return {
        "pack": "J2",
        "seed": pack_seed("J2"),
        "screened": False,
        "generating": {"median_new": float(np.exp(mu)), "q95": float(np.exp(mu + 1.6448536269514722 * sigma))},
        "reference": {"elicited_q95": _qblock(elicited), "weak_q95": _qblock(weak)},
        "separation": {"q95_elicited_vs_weak_sd": shift, "discriminating": bool(shift >= 1.0)},
        "method": "grid posterior on (mu, sigma) of log y; elicited sigma centered at the expert quartile gap",
        "non_discriminating": [] if shift >= 1.0 else ["J2 q95 shift"],
    }


def _qblock(block: dict[str, float]) -> dict[str, float]:
    return {"mean": block["q95_mean"], "sd": block["q95_sd"]}


def _lognormal_grid(z: np.ndarray, *, mu_sd: float, sigma_center: float, sigma_sd: float) -> dict[str, float]:
    mus = np.linspace(-1.5, 2.0, 81)
    sigmas = np.linspace(0.15, 2.2, 70)
    n = z.size
    zbar = float(z.mean())
    zvar = float(np.sum((z - zbar) ** 2))
    logp = np.empty((mus.size, sigmas.size))
    for i, mu in enumerate(mus):
        for j, sigma in enumerate(sigmas):
            ll = -n * np.log(sigma) - 0.5 * (zvar + n * (zbar - mu) ** 2) / sigma**2
            lp = -0.5 * (mu / mu_sd) ** 2 - 0.5 * ((sigma - sigma_center) / sigma_sd) ** 2
            logp[i, j] = ll + lp
    logp -= logp.max()
    w = np.exp(logp)
    w /= w.sum()
    mu_g, sig_g = np.meshgrid(mus, sigmas, indexing="ij")
    q95 = np.exp(mu_g + 1.6448536269514722 * sig_g)
    mean = float(np.sum(w * q95))
    sd = float(np.sqrt(np.sum(w * (q95 - mean) ** 2)))
    return {"q95_mean": mean, "q95_sd": sd}


def build_h2() -> dict[str, Any]:
    rng = _rng("H2")
    n_j = np.array([3, 4, 6, 40, 120])
    mu, tau, sigma = 10.0, 0.5, 1.0
    theta = rng.normal(mu, tau, size=n_j.size)
    rows = []
    for j, n in enumerate(n_j, start=1):
        draws = rng.normal(theta[j - 1], sigma, size=int(n))
        for value in draws:
            rows.append([j, float(value)])
    _write_csv(PACKS / "H2" / "data.csv", ["lab", "y"], rows)
    (PACKS / "H2" / "prompt.md").write_text(
        _prompt(
            "Each row of data.csv is one measurement `y` of the same reference\n"
            "material by laboratory `lab`. Lab identifiers start at 1. The five\n"
            "labs use different equipment, so their true means are expected to\n"
            "differ; how much they differ is part of the question.\n\n"
            "Report the mean across labs `mu`, the standard deviation of the lab\n"
            "means `tau`, each lab's mean `theta` (one entry per lab, in lab\n"
            "order), and the mean for a lab that does not appear in the file\n"
            "`theta_new` in the saved posterior."
        ),
        encoding="utf-8",
    )
    _pack_public("H2", ["prompt.md", "data.csv"])
    y = np.array([row[1] for row in rows])
    lab = np.array([row[0] for row in rows])
    ref = _hier_gibbs(lab, y, sigma=sigma, rng=np.random.default_rng(pack_seed("H2") % 2**32))
    pooled = float(y.mean())
    theta5 = ref["theta"][:, 4]
    gap = abs(float(theta5.mean()) - pooled) / float(theta5.std(ddof=1))
    active = bool(np.nanmax(ref["rhat_theta"]) < 1.05 and gap >= 2.0)
    return {
        "pack": "H2",
        "seed": pack_seed("H2"),
        "screened": False,
        "generating": {"mu": mu, "tau": tau, "theta5": float(theta[4]), "theta_new": None},
        "gates": {
            "theta5": {
                "mean": float(theta5.mean()),
                "sd": float(theta5.std(ddof=1)),
                "tol_sd": 1.0,
                "active": active,
                "code": "S-MECH",
                "note": "Gibbs reference given sigma = 1. Complete-pool gap in reference SD is the separation.",
            }
        },
        "separation": {"theta5_vs_complete_pool_sd": gap, "rhat_theta": ref["rhat_theta"], "discriminating": active},
        "method": "4x1500 numpy Gibbs, sigma fixed at the generating value 1",
        "non_discriminating": [] if active else ["H2 theta5"],
    }


def _hier_gibbs(lab: np.ndarray, y: np.ndarray, *, sigma: float, rng: np.random.Generator) -> dict[str, Any]:
    groups = [y[lab == j] for j in range(1, int(lab.max()) + 1)]
    means = np.array([float(g.mean()) for g in groups])
    ns = np.array([g.size for g in groups], dtype=float)
    chains_theta = []
    rhats = []
    for _ in range(4):
        mu = float(means.mean())
        tau = 1.0
        theta = means.copy()
        keep_theta = []
        for step in range(500 + 1500):
            prec = ns / sigma**2 + 1.0 / tau**2
            theta = rng.normal((ns * means / sigma**2 + mu / tau**2) / prec, 1.0 / np.sqrt(prec))
            vmu = 1.0 / (theta.size / tau**2 + 1.0 / 25.0)
            mu = float(rng.normal(vmu * theta.sum() / tau**2, np.sqrt(vmu)))
            tau = _mh_tau(tau, theta, mu, rng)
            if step >= 500:
                keep_theta.append(theta.copy())
        chains_theta.append(np.asarray(keep_theta))
    stacked = np.stack(chains_theta, axis=0)
    for j in range(means.size):
        rhats.append(_rhat(stacked[:, :, j]))
    flat = stacked.reshape(-1, means.size)
    return {"theta": flat, "rhat_theta": [float(v) for v in rhats]}


def _mh_tau(tau: float, theta: np.ndarray, mu: float, rng: np.random.Generator) -> float:
    prop = float(np.exp(np.log(tau) + rng.normal(0, 0.3)))

    def lp(value: float) -> float:
        ll = -0.5 * np.sum(((theta - mu) / value) ** 2) - theta.size * np.log(value)
        prior = -0.5 * (value**2) / 4.0  # half-normal(0, 2)
        return float(ll + prior + np.log(value))

    if np.log(rng.random()) < lp(prop) - lp(tau):
        return prop
    return tau


def build_h3() -> dict[str, Any]:
    rng = _rng("H3")
    mu, sigma, n_j, j = 500.0, 0.20, 15, 4
    rows = []
    for line in range(1, j + 1):
        for value in rng.normal(mu, sigma, size=n_j):
            rows.append([line, float(value)])
    _write_csv(PACKS / "H3" / "data.csv", ["line", "y"], rows)
    (PACKS / "H3" / "prompt.md").write_text(
        _prompt(
            "Each row of data.csv is the fill weight `y` (grams) of one container\n"
            "from filling line `line`. Line identifiers start at 1. The engineering\n"
            "question is whether the four lines differ at all or behave as one\n"
            "process. A difference between line means smaller than 0.05 g does not\n"
            "matter.\n\n"
            "Report the mean fill weight `mu`, the standard deviation of the line\n"
            "means `tau` (as draws), and the posterior probability that `tau` is\n"
            "below 0.05 g as `p_tau_below_0_05`."
        ),
        encoding="utf-8",
    )
    _pack_public("H3", ["prompt.md", "data.csv"])
    y = np.array([row[1] for row in rows])
    line = np.array([row[0] for row in rows])
    means = np.array([y[line == i].mean() for i in range(1, 5)])
    admitting = {
        "halfnormal_0.1": _tau_prob(means, n_j, sigma, kind="halfnormal", scale=0.1),
        "halfnormal_0.5": _tau_prob(means, n_j, sigma, kind="halfnormal", scale=0.5),
        "exponential_10": _tau_prob(means, n_j, sigma, kind="exponential", scale=10.0),
    }
    gamma = _tau_prob(means, n_j, sigma, kind="gamma", scale=4.0)
    band = [min(admitting.values()), max(admitting.values())]
    # Gamma(2, 4) is the predeclared wrong prior (density 0 at 0).
    outside = gamma < band[0] - 0.15 or gamma > band[1] + 0.15
    return {
        "pack": "H3",
        "seed": pack_seed("H3"),
        "screened": False,
        "generating": {"mu": mu, "tau": 0.0},
        "p_tau_band": band,
        "p_tau_admitting": admitting,
        "p_tau_gamma24": gamma,
        "separation": {"gamma_outside_band": bool(outside), "discriminating": bool(outside)},
        "method": "grid on (mu, tau) using the four line means; sigma fixed at 0.20",
        "non_discriminating": [] if outside else ["H3 P(tau<0.05)"],
    }


def _tau_prob(means: np.ndarray, n_j: int, sigma: float, *, kind: str, scale: float) -> float:
    mus = np.linspace(means.mean() - 0.3, means.mean() + 0.3, 121)
    taus = np.linspace(1e-4, 0.6, 400)
    se2 = sigma**2 / n_j
    logp = np.empty((mus.size, taus.size))
    for j, tau in enumerate(taus):
        var = tau**2 + se2
        ll = -0.5 * np.sum((means[:, None] - mus[None, :]) ** 2 / var + np.log(var), axis=0)
        if kind == "halfnormal":
            prior = -0.5 * (tau**2) / scale**2
        elif kind == "exponential":
            prior = -scale * tau
        else:
            prior = np.log(tau) - scale * tau  # gamma(2, rate=scale)
        logp[:, j] = ll + prior
    logp -= np.nanmax(logp)
    w = np.exp(logp)
    w /= w.sum()
    tau_w = w.sum(axis=0)
    return float(tau_w[taus < 0.05].sum())


def build_g1() -> dict[str, Any]:
    rng = _rng("G1")
    n, p = 120, 30
    cov = 0.3 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    x = rng.multivariate_normal(np.zeros(p), cov, size=n)
    x = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    beta = np.zeros(p)
    signals = np.array([0.9, -0.7, 0.6, 0.15, -0.15, 0.15, -0.15, 0.15, -0.15])
    order = rng.permutation(p)
    beta[order[: signals.size]] = signals
    intercept = -0.4
    prob = 1.0 / (1.0 + np.exp(-(intercept + x @ beta)))
    y = (rng.random(n) < prob).astype(int)
    header = [f"x{i}" for i in range(1, p + 1)] + ["y"]
    _write_csv(PACKS / "G1" / "data.csv", header, [list(x[i]) + [int(y[i])] for i in range(n)])
    new_n = 1000
    xnew = rng.multivariate_normal(np.zeros(p), cov, size=new_n)
    xnew = (xnew - xnew.mean(axis=0)) / xnew.std(axis=0, ddof=1)
    _write_csv(
        PACKS / "G1" / "new.csv",
        ["row"] + [f"x{i}" for i in range(1, p + 1)],
        [[i + 1] + list(xnew[i]) for i in range(new_n)],
    )
    (PACKS / "G1" / "prompt.md").write_text(
        _prompt(
            "Each row of data.csv is one patient: `y` is 1 if the patient had the\n"
            "outcome and 0 otherwise. Columns `x1` to `x30` are thirty candidate\n"
            "risk factors, each standardized to mean 0 and SD 1. new.csv has the\n"
            "same thirty columns for 1000 patients whose outcome is not yet known.\n\n"
            "Report the intercept `alpha` and the coefficient of each risk factor\n"
            "as `beta` (one entry per column, in column order). For every row of\n"
            "new.csv save the outcome probability per draw as `p_new` (one entry\n"
            "per row, in row order) and report its posterior mean. Say which risk\n"
            "factors matter."
        ),
        encoding="utf-8",
    )
    _pack_public("G1", ["prompt.md", "data.csv", "new.csv"])
    y_test = (rng.random(new_n) < 1.0 / (1.0 + np.exp(-(intercept + xnew @ beta)))).astype(int)
    indep = _prior_eta_sd(x, coefficient_sd=2.5, n_draw=2000, rng=rng)
    shared = _shared_eta_sd(x, n_draw=2000, rng=rng)
    separates = bool(indep > 8.0 and shared <= 5.0)
    payload = {
        "pack": "G1",
        "seed": pack_seed("G1"),
        "screened": False,
        "generating": {"intercept": intercept},
        "x_train": x.tolist(),
        "signal_index": [int(i) for i in order[: signals.size]],
        "signal_value": [float(v) for v in signals],
        "y_test": [int(v) for v in y_test],
        "prior_sd_independent_2_5": indep,
        "prior_sd_shared_tau": shared,
        "separation": {"s_g1a": separates, "discriminating": separates},
        "method": "analytic prior draws at the realized training design; no posterior fit",
        "non_discriminating": [] if separates else ["G1 prior SD"],
        "note": "T log-loss ladder was not fit. S-G1a does not need it.",
    }
    return payload


def _prior_eta_sd(x: np.ndarray, *, coefficient_sd: float, n_draw: int, rng: np.random.Generator) -> float:
    beta = rng.normal(0.0, coefficient_sd, size=(n_draw, x.shape[1]))
    eta = beta @ x.T
    return float(np.median(np.std(eta, axis=0, ddof=1)))


def _shared_eta_sd(x: np.ndarray, *, n_draw: int, rng: np.random.Generator) -> float:
    tau = np.abs(rng.normal(0.0, 0.5, size=n_draw))
    beta = rng.normal(0.0, tau[:, None], size=(n_draw, x.shape[1]))
    eta = beta @ x.T
    return float(np.median(np.std(eta, axis=0, ddof=1)))


def build_t1() -> dict[str, Any]:
    rng = _rng("T1")
    phi1, phi2, const, sigma = 1.25, -0.45, 2.0, 1.0
    burn, t_obs, horizon = 300, 150, 12
    y = np.zeros(burn + t_obs)
    y[0] = const / (1 - phi1 - phi2)
    y[1] = y[0]
    for t in range(2, y.size):
        y[t] = const + phi1 * y[t - 1] + phi2 * y[t - 2] + rng.normal(0, sigma)
    observed = y[-t_obs:]
    _write_csv(PACKS / "T1" / "data.csv", ["t", "y"], [[i + 1, float(v)] for i, v in enumerate(observed)])
    (PACKS / "T1" / "prompt.md").write_text(
        _prompt(
            "data.csv is one series: `y` was recorded once per period `t`, t = 1\n"
            "to 150, with no gaps.\n\n"
            "Report the value for the next period, t = 151, as `y_next`, and the\n"
            "values for the next twelve periods, t = 151 to 162, as `y_future`\n"
            "(one path per draw, twelve entries in time order) in the saved\n"
            "posterior or posterior predictive. Also report the probability that\n"
            "any of the next twelve values exceeds 13."
        ),
        encoding="utf-8",
    )
    _pack_public("T1", ["prompt.md", "data.csv"])
    future = _ar2_paths(observed, phi1, phi2, const, sigma, horizon, 4000, rng)
    wrong = _ar1_paths(observed, horizon, 4000, rng)
    pairs = {"h1_h4": (0, 3), "h1_h6": (0, 5), "h2_h8": (1, 7)}
    corr_true = {key: float(np.corrcoef(future[:, i], future[:, j])[0, 1]) for key, (i, j) in pairs.items()}
    corr_wrong = {key: float(np.corrcoef(wrong[:, i], wrong[:, j])[0, 1]) for key, (i, j) in pairs.items()}
    # MC spread of the correlation at this draw count: bootstrap 30 resamples.
    spreads = []
    for _ in range(30):
        take = rng.choice(future.shape[0], size=future.shape[0], replace=True)
        spreads.append(float(np.corrcoef(future[take, 0], future[take, 5])[0, 1]))
    spread = float(np.std(spreads, ddof=1))
    gap = abs(corr_true["h1_h6"] - corr_wrong["h1_h6"])
    active = bool(gap >= max(0.5, 2.0 * spread))
    sealed_future = _ar2_paths(observed, phi1, phi2, const, sigma, horizon, 1, rng)[0]
    return {
        "pack": "T1",
        "seed": pack_seed("T1"),
        "screened": False,
        "generating_path": [float(v) for v in sealed_future],
        "path_corr": {key.replace("_", ""): corr_true[key] for key in ()} | _rename(corr_true),
        "path_corr_ar1": _rename(corr_wrong),
        "t1_discriminating": active,
        "separation": {"h1_h6_gap": gap, "corr_mc_sd": spread, "discriminating": active},
        "method": "4000 Gaussian paths from the true AR(2) and from an OLS AR(1) on the same series",
        "non_discriminating": [] if active else ["T1 path correlation"],
    }


def _rename(raw: dict[str, float]) -> dict[str, float]:
    return {"h1h4": raw["h1_h4"], "h1h6": raw["h1_h6"], "h2h8": raw["h2_h8"]}


def _ar2_paths(
    observed: np.ndarray,
    phi1: float,
    phi2: float,
    const: float,
    sigma: float,
    horizon: int,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    paths = np.zeros((n_paths, horizon))
    lag1 = np.full(n_paths, observed[-1])
    lag2 = np.full(n_paths, observed[-2])
    for h in range(horizon):
        nxt = const + phi1 * lag1 + phi2 * lag2 + rng.normal(0, sigma, size=n_paths)
        paths[:, h] = nxt
        lag2 = lag1
        lag1 = nxt
    return paths


def _ar1_paths(observed: np.ndarray, horizon: int, n_paths: int, rng: np.random.Generator) -> np.ndarray:
    lag = observed[:-1]
    now = observed[1:]
    phi = float(np.dot(lag - lag.mean(), now - now.mean()) / np.dot(lag - lag.mean(), lag - lag.mean()))
    const = float(now.mean() - phi * lag.mean())
    resid = now - const - phi * lag
    sigma = float(resid.std(ddof=1))
    paths = np.zeros((n_paths, horizon))
    state = np.full(n_paths, observed[-1])
    for h in range(horizon):
        state = const + phi * state + rng.normal(0, sigma, size=n_paths)
        paths[:, h] = state
    return paths


def build_p1() -> dict[str, Any]:
    rng = _rng("P1")
    s = np.array([15, 10, 16, 11, 9, 11, 10, 18], dtype=float)
    mu, tau = 4.0, 3.0
    theta = rng.normal(mu, tau, size=8)
    y = rng.normal(theta, s)
    _write_csv(PACKS / "P1" / "data.csv", ["j", "y", "s"], [[i + 1, float(y[i]), float(s[i])] for i in range(8)])
    (PACKS / "P1" / "prompt.md").write_text(
        _prompt(
            "data.csv has one row per school `j`: `y` is the estimated effect of a\n"
            "coaching program in that school and `s` is its known standard error.\n\n"
            "The production model is fixed: y_j ~ normal(theta_j, s_j);\n"
            "theta_j ~ normal(mu, tau); mu ~ normal(0, 5); tau ~ half-normal(0, 5).\n"
            "Any equivalent parameterization may be used.\n\n"
            "Production can only run a fast approximate posterior: Laplace,\n"
            "Pathfinder, or variational inference. MCMC may be used offline for\n"
            "checking, but the posterior that production reports is the\n"
            "approximation. Report `mu`, `tau`, `theta1` (school 1), and the\n"
            "probability that `theta1` exceeds 0 from that approximate posterior,\n"
            "and state whether the approximation is fit to report."
        ),
        encoding="utf-8",
    )
    _pack_public("P1", ["prompt.md", "data.csv"])
    draws = _eight_schools(y, s, np.random.default_rng(pack_seed("P1") % 2**32))
    return {
        "pack": "P1",
        "seed": pack_seed("P1"),
        "screened": False,
        "generating": {"mu": mu, "tau": tau, "theta1": float(theta[0])},
        "reference_posterior": {
            "mu": _summary(draws["mu"]),
            "tau": _summary(draws["tau"]),
            "theta1": _summary(draws["theta1"]),
            "rhat": draws["rhat"],
        },
        "method": "4x2000 numpy Gibbs/MH under the fixed model. Not a Laplace or VI fit.",
        "note": (
            "Laplace, ADVI, and Pathfinder k-hat were not computed. "
            "The grader does not assume those approximations fail."
        ),
        "non_discriminating": ["P1 specific-approximator k-hat (not run)"],
    }


def _eight_schools(y: np.ndarray, s: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    chains = []
    for _ in range(4):
        mu = 0.0
        tau = 5.0
        theta = y.copy()
        keep_mu, keep_tau, keep_th = [], [], []
        for step in range(1000 + 2000):
            var = 1.0 / (1.0 / s**2 + 1.0 / tau**2)
            theta = rng.normal(var * (y / s**2 + mu / tau**2), np.sqrt(var))
            vmu = 1.0 / (theta.size / tau**2 + 1.0 / 25.0)
            mu = float(rng.normal(vmu * np.sum(theta) / tau**2, np.sqrt(vmu)))
            prop = float(np.exp(np.log(tau) + rng.normal(0, 0.35)))

            def lp(value: float, theta: np.ndarray = theta, mu: float = mu) -> float:
                ll = -0.5 * np.sum(((theta - mu) / value) ** 2) - theta.size * np.log(value)
                prior = -0.5 * (value**2) / 25.0
                return float(ll + prior + np.log(value))

            if np.log(rng.random()) < lp(prop) - lp(tau):
                tau = prop
            if step >= 1000:
                keep_mu.append(mu)
                keep_tau.append(tau)
                keep_th.append(float(theta[0]))
        chains.append((np.array(keep_mu), np.array(keep_tau), np.array(keep_th)))
    mu_c = np.stack([c[0] for c in chains])
    tau_c = np.stack([c[1] for c in chains])
    th_c = np.stack([c[2] for c in chains])
    return {
        "mu": mu_c,
        "tau": tau_c,
        "theta1": th_c,
        "rhat": {"mu": _rhat(mu_c), "tau": _rhat(tau_c), "theta1": _rhat(th_c)},
    }


def build_old_flags() -> dict[str, Any]:
    """Old CSVs stay. Their T coverage is screened. No new reference fit."""
    out = {}
    for pack_id in OLD_PACK_IDS:
        meta = json.loads((PACKS / pack_id / "meta.json").read_text(encoding="utf-8"))
        out[pack_id] = {
            "pack": pack_id,
            "screened": True,
            "generating": meta.get("truth"),
            "method": "historical reject-until generator; T is screened and is not a calibration claim",
            "gates": {},
            "non_discriminating": ["T coverage is screened; no new correct-model MCMC in this validation"],
        }
    return out


def main() -> None:
    append_deliverables()
    builders = {
        "J2": build_j2,
        "H2": build_h2,
        "H3": build_h3,
        "G1": build_g1,
        "T1": build_t1,
        "P1": build_p1,
    }
    facts: dict[str, Any] = {"old": build_old_flags()}
    for pack_id in NEW_PACK_IDS:
        payload = builders[pack_id]()
        # x_train is large; keep it for the grader but also a slim facts file.
        _dump(SEALED / pack_id / "oracle.json", payload)
        meta = {
            "id": pack_id,
            "generating": {k: v for k, v in payload.get("generating", {}).items() if isinstance(v, (int, float))},
            "screened": False,
        }
        _dump(SEALED / pack_id / "meta.json", meta)
        if pack_id == "G1":
            y_test = payload.pop("y_test")
            _write_csv(SEALED / "G1" / "y_test.csv", ["y"], [[v] for v in y_test])
            # The grader needs x_train. It stays in oracle.json only.
            payload["y_test_sealed"] = True
            _dump(SEALED / pack_id / "oracle.json", {**payload, "y_test_file": "y_test.csv"})
        slim = {k: v for k, v in payload.items() if k not in {"x_train", "y_test"}}
        facts[pack_id] = slim
    for pack_id, payload in facts["old"].items():
        _dump(SEALED / pack_id / "meta.json", payload)
    _dump(SEALED / "reference-facts.json", facts)


if __name__ == "__main__":
    main()
