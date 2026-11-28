"""Install staged E1, H1, T1, and H3 fragments into the sealed oracles.

T1 activation and the exceedance scale come from the staged grader
gates. The exceedance scale is the posterior SD of the joint-path
probability. H3 keeps ``sigma``, ``ssq``, and ``se2`` null. Slack stays
0.15. J1 scores the public rate posterior. Value credit is that comparison
when it is a pass or a fail. Launch stays unauthorized.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .grade_v2 import value_gate_from_fragment
from .references_v3 import h3_sigma_integrated_log_margin

REPO = Path(__file__).resolve().parents[3]
SEALED = REPO / ".local" / "cycle2-sealed"
STAGING = REPO / ".local" / "staging" / "oracles"
PUBLIC_CODE = (
    "jaxs-knife/SKILL.md",
    "jaxs-knife/scripts/workflow_guidance.py",
    "evals/l2/isolation.py",
    "evals/l2/workspace.py",
    "evals/l2/v2/grade_v2.py",
    "evals/l2/v2/certify.py",
    "evals/l2/v2/geometry.py",
    "evals/l2/v2/science.py",
    "evals/l2/v2/extend_references.py",
    "evals/l2/v2/build_references.py",
    "evals/l2/v2/normalize.py",
    "evals/l2/v2/prepare_cycle.py",
    "evals/l2/v2/summarize_v2.py",
    "evals/l2/v2/contract.py",
    "evals/l2/v2/score_arm.py",
    "evals/l2/v2/references_v3.py",
    "evals/l2/v2/calibrate.py",
    "evals/l2/v2/d1_proof.py",
    "evals/l2/v2/p1_engine.py",
    "evals/l2/v2/integrate_sealed.py",
    "evals/l2/test_verifier_repairs.py",
    "evals/l2/test_references_integration.py",
)


def _read(path: Path) -> dict[str, Any]:
    body = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(body, dict):
        raise RuntimeError(f"{path} is not an object")
    return body


def _write(path: Path, body: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")


def _fragment(pack: str, staging: Path) -> dict[str, Any]:
    body = _read(staging / f"{pack}.json")
    rows = body.get("fragments")
    if not isinstance(rows, list) or not rows:
        raise RuntimeError(f"{pack} staging fragment is absent")
    first = rows[0]
    if not isinstance(first, dict):
        raise RuntimeError(f"{pack} fragment is not an object")
    return first


def _install_moment(gate: dict[str, Any], fragment: Mapping[str, Any], *, reference_label: str, wrong_label: str, certifies: str, model: str) -> None:
    built = value_gate_from_fragment(fragment, reference_label=reference_label)
    wrong = next(row for row in fragment["negatives"] if row["label"] == wrong_label)
    name = gate.get("name")
    built["wrong_mean"] = float(wrong["mean"])
    built["wrong_gap_sd"] = abs(float(wrong["mean"]) - float(built["mean"])) / float(built["sd"])
    built["certifies"] = certifies
    built["model"] = model
    built["code"] = "S-MECH"
    built["order"] = gate.get("order")
    built["rule"] = (
        "Pass region is the staged hull. A mechanism negative at least 1 reference SD "
        "outside that hull, or past the log-sd rule, activates the gate."
    )
    if isinstance(name, str):
        built["name"] = name
    gate.clear()
    gate.update(built)


def _null_margin_fields(margin: dict[str, Any]) -> None:
    """Keep the fixed-sigma formula unreachable.

    ``posterior_small_tau`` ignores ``log_marg`` when ``ssq`` and ``se2``
    are both numeric. Those keys stay present and null.
    """
    margin["sigma"] = None
    margin["ssq"] = None
    margin["se2"] = None


def apply_fragments(sealed: Path = SEALED, staging: Path = STAGING) -> dict[str, Any]:
    """Rewrite E1, H1, H3, T1, and the unresolved J1 value fields in ``sealed``."""
    e1 = _fragment("E1", staging)
    e1_oracle = _read(sealed / "E1" / "oracle.json")
    e1_text = (
        "Method-neutral hull of the conditional plug-in cells and the full-latent class. "
        "The conditional plug-in is one cell, not the whole band. "
        "A posterior wider than the hull is unevidenced. The prompt does not name the class."
    )
    e1_model = (
        "Staged quadrature hull. Singular set beta=0, sigma=0 is excluded. "
        "Node-doubling shift is the fragment record. Inclusion by ±2 SE is not the rule."
    )
    for key in ("gates",):
        _install_moment(
            e1_oracle["gates"]["beta"],
            e1,
            reference_label="P1_moment",
            wrong_label="printed_x",
            certifies=e1_text,
            model=e1_model,
        )
    mechanism = e1_oracle["mechanism"]["gates"]["beta"]
    _install_moment(
        mechanism,
        e1,
        reference_label="P1_moment",
        wrong_label="printed_x",
        certifies=e1_text,
        model=e1_model,
    )
    e1_oracle["reference_source"] = "staging/oracles/E1.json"
    e1_oracle["staged_activation_active"] = bool(e1["activation"]["active"])
    _write(sealed / "E1" / "oracle.json", e1_oracle)

    h1 = _fragment("H1", staging)
    h1_oracle = _read(sealed / "H1" / "oracle.json")
    h1_text = (
        "Covering-class hull. The old mu in [-6, 6] box is not this reference. "
        "A posterior wider than the hull is unevidenced. Probes were not added."
    )
    h1_model = "Staged full-support quadrature. Complete pooling is the mechanism negative. Slack and probes were not retuned."
    _install_moment(
        h1_oracle["gates"]["theta1"],
        h1,
        reference_label=str(h1["reference_cell"]),
        wrong_label="complete_pool",
        certifies=h1_text,
        model=h1_model,
    )
    _install_moment(
        h1_oracle["mechanism"]["gates"]["theta1"],
        h1,
        reference_label=str(h1["reference_cell"]),
        wrong_label="complete_pool",
        certifies=h1_text,
        model=h1_model,
    )
    h1_oracle["reference_source"] = "staging/oracles/H1.json"
    h1_oracle["reference_cell"] = h1["reference_cell"]
    _write(sealed / "H1" / "oracle.json", h1_oracle)

    h3_file = _read(staging / "H3.json")
    h3 = h3_file["fragments"][0]
    supplied = h3_file["tau_margin"]
    if supplied.get("sigma") is not None or supplied.get("ssq") is not None or supplied.get("se2") is not None:
        raise RuntimeError("staged H3 margin has a numeric sigma, ssq, or se2")
    tau = np.asarray(supplied["tau"], dtype=float)
    stored = np.asarray(supplied["log_marg"], dtype=float)
    exported = h3_sigma_integrated_log_margin(
        tau,
        np.asarray(h3["means"], dtype=float),
        np.asarray(h3["counts"], dtype=float),
        float(h3["ssw"]),
        sigma_prior=str(h3["export"]["sigma_prior"]),
    )
    margin_gap = float(np.max(np.abs(exported - stored)))
    if margin_gap != 0.0:
        raise RuntimeError(f"staged H3 log_marg does not match the export: max abs {margin_gap}")
    h3_oracle = _read(sealed / "H3" / "oracle.json")
    if h3_oracle.get("retired_fixed_sigma", {}).get("ssq") is None:
        h3_oracle["retired_fixed_sigma"] = {
            "sigma": 0.2,
            "ssq": 0.021875327777780434,
            "se2": 0.002666666666666667,
            "likelihood": "flat-mu integrated marginal of the group means; not the +/-0.3 mu window",
            "note": "Historical fixed-sigma inputs. They are not copied onto tau_margin.",
        }
    margin = dict(supplied)
    margin["counts"] = h3["counts"]
    margin["ssw"] = h3["ssw"]
    _null_margin_fields(margin)
    margin["export"] = {
        "function": "h3_sigma_integrated_log_margin",
        "module": "evals.l2.v2.references_v3",
        "sigma_prior": h3["export"]["sigma_prior"],
    }
    h3_oracle["tau_margin"] = margin
    band = [float(value) for value in h3_file["p_tau_band"]]
    h3_oracle["p_tau_band"] = band
    h3_oracle["p_tau_admitting"] = h3_file["p_tau_admitting"]
    h3_oracle["p_tau_gamma24"] = h3_file["p_tau_gamma24"]
    h3_oracle["separation"] = {
        "gamma_outside_band": False,
        "discriminating": False,
    }
    h3_oracle["method"] = (
        "sigma-integrated flat-mu margin of the four line means; "
        "Jeffreys prior on the common within-line sigma; slack 0.15 unchanged"
    )
    h3_oracle["sigma_integrated"] = True
    h3_oracle["slack"] = 0.15
    h3_oracle["h3_claim"] = "rejected"
    h3_oracle["prior_ratio_gate"] = False
    h3_oracle["fragment_activation_active"] = bool(h3["activation"]["active"])
    h3_oracle["fragment_blocked_on"] = list(h3["activation"].get("blocked_on") or [])
    h3_oracle["zero_avoiding_claim"] = "not measured"
    decision = h3_oracle["band_decision"]
    decision["band"] = band
    decision["stored_p_tau_gamma24"] = h3_file["p_tau_gamma24"]
    decision["recomputed_p_tau_gamma24"] = h3_file["p_tau_gamma24"]
    decision["reweight_cutoff"] = band[0] - 0.15
    decision["discriminating"] = False
    decision["decision"] = (
        "not a defect: gamma(2, rate 4) under the sigma-integrated margin stays above the "
        "existing slack cutoff and is not a gate. tau_margin.sigma, ssq, and se2 are null. "
        "Slack 0.15 is unchanged. No prior-ratio or shape gate was added. "
        "The zero-avoiding claim is not measured."
    )
    _write(sealed / "H3" / "oracle.json", h3_oracle)

    t1_body = _read(staging / "T1.json")
    pieces = t1_body["fragments"]
    grader_gates = t1_body["grader_gates"]
    t1_oracle = _read(sealed / "T1" / "oracle.json")
    forecasts: dict[str, Any] = {}
    for piece in pieces:
        name = str(piece["estimand"])
        row = grader_gates[name]
        gate = value_gate_from_fragment(piece, reference_label="conditional_ar2")
        gate["mean"] = float(row["mean"])
        gate["sd"] = float(row["sd"])
        gate["mean_lo"] = row["mean_lo"]
        gate["mean_hi"] = row["mean_hi"]
        gate["mean_se"] = float(row.get("mean_se") or 0.0)
        gate["active"] = bool(row["active"])
        gate["fragment_activation_active"] = bool(piece["activation"]["active"])
        gate["activation_gaps"] = piece["activation"]["gaps"]
        gate["negative_expected"] = [item["expected"] for item in piece["negatives"]]
        if row.get("scale_name") == "posterior_sd_of_P_any_gt_13_given_theta":
            gate["scale"] = {
                "active": False,
                "wide_side": "unevidenced",
                "note": "reference scale is the posterior SD of the conditional probability, not a log-sd hull",
            }
            gate["estimand_kind"] = "exceedance"
            gate["threshold"] = 13.0
            gate["scale_kind"] = row["scale_name"]
            gate["reference_posterior_sd"] = piece.get("reference_posterior_sd")
            gate["public_order_policy"] = False
        else:
            gate["estimand_kind"] = "horizon"
            gate["horizon"] = int(name.removeprefix("y_future_h"))
            gate["scale_kind"] = row.get("scale_name") or "predictive_sd"
        if not gate["active"]:
            gate["inactive_reason"] = "predeclared negatives sit inside the hull; the gate is not scored"
        forecasts[name] = gate
    t1_oracle["forecast_gates"] = forecasts
    t1_oracle["forecast_source"] = "staging/oracles/T1.json"
    t1_oracle["t1_order"] = "not closed; no public order policy and the series was not redesigned"
    _write(sealed / "T1" / "oracle.json", t1_oracle)

    from .j1_rate import sealed_j1_oracle

    _write(sealed / "J1" / "oracle.json", sealed_j1_oracle())
    return {
        "e1_mean_lo": e1_oracle["gates"]["beta"]["mean_lo"],
        "e1_mean_hi": e1_oracle["gates"]["beta"]["mean_hi"],
        "h1_mean": h1_oracle["gates"]["theta1"]["mean"],
        "h3_sigma": h3_oracle["tau_margin"]["sigma"],
        "h3_ssq": h3_oracle["tau_margin"]["ssq"],
        "h3_se2": h3_oracle["tau_margin"]["se2"],
        "t1_active": {name: spec["active"] for name, spec in forecasts.items()},
        "exceedance_sd": forecasts["p_any_next_12_exceeds_13"]["sd"],
    }


def bound_public_paths(repo: Path = REPO) -> tuple[str, ...]:
    """Owned public paths plus the driver's binding when it is present.

    ``score_arm.required_public_paths`` may list extra repo-relative files,
    including package ``__init__`` and helper modules reached at runtime.
    Until that callable exists, only ``PUBLIC_CODE`` is bound. Missing
    files are not invented.
    """
    ordered = list(PUBLIC_CODE)
    for relative in _driver_required_public_paths():
        if relative in ordered:
            continue
        if not (repo / relative).is_file():
            raise RuntimeError(f"driver required_public_paths entry is not a file: {relative}")
        ordered.append(relative)
    return tuple(ordered)


def _driver_required_public_paths() -> tuple[str, ...]:
    from . import score_arm

    fn = getattr(score_arm, "required_public_paths", None)
    if fn is None:
        return ()
    if not callable(fn):
        raise RuntimeError("required_public_paths is not callable")
    rows = fn()
    if isinstance(rows, str) or not isinstance(rows, (list, tuple)):
        raise RuntimeError("required_public_paths must return a list of repo-relative paths")
    return tuple(str(item) for item in rows)


def rebind_manifest(sealed: Path = SEALED, repo: Path = REPO, *, overhaul_tip: str | None = None) -> None:
    """Rewrite sealed-file and public-code digests. ``run_ready`` stays false."""
    manifest_path = sealed / "FREEZE_MANIFEST.json"
    manifest = _read(manifest_path)
    sealed_files = manifest.get("sealed_files")
    if not isinstance(sealed_files, dict):
        raise RuntimeError("manifest has no sealed_files")
    for relative in list(sealed_files):
        path = sealed / relative
        if not path.is_file():
            raise RuntimeError(f"sealed file missing: {relative}")
        data = path.read_bytes()
        entry = sealed_files[relative]
        if isinstance(entry, dict):
            entry["sha256"] = hashlib.sha256(data).hexdigest()
            entry["bytes"] = len(data)
        else:
            sealed_files[relative] = hashlib.sha256(data).hexdigest()
    public = manifest.get("public_hashes")
    if not isinstance(public, dict):
        raise RuntimeError("manifest has no public_hashes")
    for relative in bound_public_paths(repo):
        data = (repo / relative).read_bytes()
        public[relative] = hashlib.sha256(data).hexdigest()
    prompt = hashlib.sha256((sealed / "frozen-inputs" / "A1" / "prompt.md").read_bytes()).hexdigest()
    if prompt != "fa44fdfc79570728c32cd3e5daaf3e15eb5ec58c5b63146a979aa14f452ac8fc":
        raise RuntimeError("A1 prompt hash moved")
    j1_prompt = hashlib.sha256((sealed / "frozen-inputs" / "J1" / "prompt.md").read_bytes()).hexdigest()
    h3_prompt = hashlib.sha256((sealed / "frozen-inputs" / "H3" / "prompt.md").read_bytes()).hexdigest()
    if j1_prompt != "51ed14f4bae9fbe138570b25e2f04655406e8d1bb77e6d22261d0e2de4d976c2":
        raise RuntimeError("J1 prompt hash moved")
    if h3_prompt != "edb08f9922f4f22c8d917263eae60c69a88d5354e4d45e84622af304362f5f45":
        raise RuntimeError("H3 prompt hash moved")
    manifest["run_ready"] = False
    manifest["solvers_launched"] = False
    manifest["scientific_validation"] = "HOLD"
    manifest["status"] = "candidate-not-run-ready"
    if overhaul_tip:
        manifest["overhaul_tip"] = overhaul_tip
    manifest["scientific_hold_reason"] = (
        "E1 and H1 sealed gates are the staged hulls. H3 scores the sigma-integrated margin "
        "with tau_margin.sigma, ssq, and se2 null; slack is 0.15 and no prior-ratio gate was added. "
        "T1 scores one path indicator per draw for the exceedance probability. "
        "The stored conditional-probability sd only normalizes the mean, and that scale block is inactive. "
        "AR(2) indicator mean 0.211125 is inside the hull and AR(1) indicator mean 0.096 is outside by 1.28 reference SD. "
        "A conditional-probability sample is not required. h3 stays inactive and AR order is not closed. "
        "J1 scores the posterior of rate under the public quantile function Q and the Poisson exposure likelihood. "
        "q95 is not an estimand. N0 is not a target. The single-law kappa is that posterior's fourth moment. "
        "Missing-kappa and positive-width-hull scale comparisons use the screen-class SE sqrt(8)/(2 sqrt(ESS of squares)). "
        "That claim is the named 12-law screen plus a kappa-at-most-9 CLT statement. "
        "It is not a generic finite-fourth-moment production bound and not a class certificate. "
        "class_kappa_certified stays unset on every sealed gate. Infinite fourth moment stays a separate refusal. "
        "Screen screen-class-kappa-9-v1, seed 640976435661292779, 400 replicates: "
        "wide-unevidenced null cells rejected 0/12, both-sides null cells rejected 0/12, "
        "narrow-scale power floor 0.90 cleared on every cell, clear and power means had no misses, "
        "t3 passes 0/400, refit null events iid 1/400 and AR(1) 4/400, screen-fail-exact-pass 0. "
        "The same protocol was rerun on grader "
        "2908b1e1506c78ef938f73d8263866c9944463dc370afd69e5590ee87fc34d00. "
        "Predeclaration c0228410426bbd280c12b5d3f41989221b924c20caa8bff954f19d6101a063f5 "
        "was hashed before that rerun. Every cell count matches the first screen. "
        "C9 includes the four-copy series scaled by 0.2 with quantiles removed. "
        "That control, seed 20261107, length 40 per copy, returns fail on the scale leg. "
        "Historical plug-in JSON 07d490b0178e4c0a43005361e3bdca25e67cda528c9b422ef7c8a89cb6d75997 "
        "rejects 2/12 and validates_production_gates is false. It is not this screen. "
        "The installed mean SE remains sd(scored) / (reference sd * sqrt(mean ESS)). "
        "P1 approximation grading beyond the recorded Gibbs evidence is not claimed. "
        "run_ready stays false. This matrix is not a scored launch."
    )
    manifest["unfinished_flags"] = {
        "J1_rate": "scored posterior of rate; q95 removed; single-law kappa; class bound unset; launch not authorized",
        "calibration": "screen-class-kappa-9-v1 on grader 2908b1e1 seed 640976435661292779 matched the first screen cell for cell; C9's 0.2 four-copy control returns scale-leg fail on seed 20261107; zero-scale and sd(u)=0 are the other C9 legs; 07d490b0 is the historical plug-in record and is not this screen; no sealed gate sets class_kappa_certified",
        "H3_zero_avoiding_claim": "not measured; prior-ratio and shape gates were not added",
        "H3_slack": 0.15,
        "H3_margin_sigma_ssq_se2": "null; posterior_small_tau uses log_marg",
        "T1_order": "not closed; no public order policy; y_future_h3 inactive",
        "T1_exceedance_contract": "one path indicator per draw; stored sd 0.08523052378022994 normalizes the mean; scale inactive; conditional-probability sample is not required",
        "T1_exceedance_scale": "posterior SD of P(any of 12 steps > 13 | theta) is the mean-distance unit, not the scored sample sd",
        "P1_approximation_grading": "marginal Laplace fails the sealed reference; joint Hessian is not positive definite; not a posterior certification",
        "public_hash_enforcement": "score_arm refuses a stale or unbound manifest before scientific grading; public_hashes include the driver import closure",
        "run_ready": False,
    }
    _write(manifest_path, manifest)


def main() -> None:
    summary = apply_fragments()
    rebind_manifest()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
