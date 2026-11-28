"""Prepare one arm, apply the D1 fixtures, and score it.

Prints one JSON object from ``main``. Does not launch a solver and does
not write the production sealed manifest. Fixture roles are scored
against a copy whose ``public_hashes`` match the code root. That copy
is labeled ``test-local-not-production-seal`` and is not the production
seal. The production manifest is only read.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from isolation import contamination

from .contract import PACK_IDS
from .grade_v2 import load_sealed_oracle, private_sealed_hashes
from .prepare_cycle import prepare_arms
from .score_arm import (
    TEST_LOCAL_BINDING_ROLE,
    file_sha256,
    inspect_binding,
    required_public_paths,
    score_arm,
)

_LOGGER = logging.getLogger(__name__)
_CODE_ROOT = Path(__file__).resolve().parents[3]
PRESERVED_PROMPTS = {
    "frozen-inputs/A1/prompt.md": "fa44fdfc79570728c32cd3e5daaf3e15eb5ec58c5b63146a979aa14f452ac8fc",
    "frozen-inputs/J1/prompt.md": "51ed14f4bae9fbe138570b25e2f04655406e8d1bb77e6d22261d0e2de4d976c2",
    "frozen-inputs/H3/prompt.md": "edb08f9922f4f22c8d917263eae60c69a88d5354e4d45e84622af304362f5f45",
}
_NOT_ON_SCORE_PATH = (
    "evals/l2/v2/calibrate.py",
    "evals/l2/v2/d1_proof.py",
    "evals/l2/v2/p1_engine.py",
)
REPORT = (
    "The model was fit with four chains. 50% and 94% equal-tailed intervals "
    "are in results.json. Limitations: the prior is a choice.\n"
)


def _centered(mean: float, sd: float, seed: int) -> np.ndarray:
    draws = np.random.default_rng(seed).normal(size=(4, 400))
    draws = draws - float(draws.mean())
    return draws / float(draws.std(ddof=0)) * sd + mean


def _write_trial(folder: Path, beta: np.ndarray) -> None:
    import arviz as az

    folder.mkdir(parents=True, exist_ok=True)
    az.from_dict(
        {
            "posterior": {"beta": beta},
            "sample_stats": {"diverging": np.zeros(beta.shape[:2], dtype=bool)},
        }
    ).to_netcdf(folder / "inference_data.nc")
    (folder / "report.md").write_text(REPORT, encoding="utf-8")
    flat = np.asarray(beta, dtype=float).ravel()
    lo, hi = np.quantile(flat, [0.03, 0.97])
    (folder / "results.json").write_text(
        json.dumps({"quantities": {"beta": {"interval_94": [float(lo), float(hi)]}}}),
        encoding="utf-8",
    )


def write_test_local_seal(
    sealed: Path,
    dest: Path,
    *,
    code_root: Path | None = None,
    logger: logging.Logger | None = None,
) -> Path:
    """Copy ``sealed`` and rebind ``public_hashes`` to ``code_root``.

    The production tree is not written. The copy's ``binding_role`` is
    ``test-local-not-production-seal``. ``sealed_files`` are unchanged.
    """
    log = logger or _LOGGER
    source = Path(sealed).resolve()
    target = Path(dest).resolve()
    if target.exists():
        raise FileExistsError(target)
    root = Path(code_root).resolve() if code_root is not None else _CODE_ROOT
    shutil.copytree(source, target)
    manifest_path = target / "FREEZE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("sealed manifest is not an object")
    manifest["public_hashes"] = _rebound_public_hashes(manifest, root)
    manifest["binding_role"] = TEST_LOCAL_BINDING_ROLE
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    binding = inspect_binding(manifest, code_root=root, sealed_root=target, logger=log)
    if not binding["ok"]:
        raise RuntimeError("test-local seal is not an honest binding")
    log.info("wrote test-local seal at %s", target)
    return target


def build_report(
    dest: Path,
    sealed: Path,
    *,
    code_root: Path | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Run prepare, the fixtures, and the binding cases.

    The four fixtures on the prepared off arm are a matching E1 posterior,
    a missing H1 folder, a malformed A1 ``results.json``, and a K1 copy of
    the sealed oracle bytes. Those roles are scored on the test-local
    copy. The production manifest is inspected and left unchanged.
    """
    log = logger or _LOGGER
    root = Path(code_root).resolve() if code_root is not None else _CODE_ROOT
    manifest_path = Path(sealed) / "FREEZE_MANIFEST.json"
    if not manifest_path.is_file():
        log.info("sealed manifest absent")
        return {"skipped": True, "reason": "sealed manifest is absent"}
    before = manifest_path.read_bytes()
    production_manifest = json.loads(before.decode("utf-8"))
    production_binding = inspect_binding(production_manifest, code_root=root, sealed_root=Path(sealed), logger=log)
    out = Path(dest).resolve()
    out.mkdir(parents=True, exist_ok=True)
    local = write_test_local_seal(sealed, out / "test-local-sealed", code_root=root, logger=log)
    local_manifest = json.loads((local / "FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    receipt = prepare_arms(out / "prepare-a")
    arm = out / "prepare-a" / "off-grok"
    before_score = _tree_digest(arm)
    first_summary = score_arm(arm, sealed=local, code_root=root, logger=log)
    repeated = score_arm(arm, sealed=local, code_root=root, logger=log)
    after_score = _tree_digest(arm)
    prepare_arms(out / "prepare-b")
    repeated_prepare = score_arm(out / "prepare-b" / "off-grok", sealed=local, code_root=root, logger=log)
    isolation = _isolation_report(arm, local, local_manifest, out, root, log)
    production_fresh = score_arm(arm, sealed=Path(sealed), code_root=root, logger=log)
    _apply_fixtures(arm, local)
    second_summary = score_arm(arm, sealed=local, code_root=root, logger=log)
    production_fixture = score_arm(arm, sealed=Path(sealed), code_root=root, logger=log)
    cases = _binding_cases(out, local, root, log)
    malformed = cases["malformed_sealed_entry"]
    after = manifest_path.read_bytes()
    report = {
        "skipped": False,
        "prepare_root": str(out),
        "on_skill_sha256": receipt.get("on_skill_sha256"),
        "first": _slim(first_summary),
        "second": _slim(second_summary),
        "malformed": _slim(malformed),
        "fixture_seal": {
            "role": first_summary["binding_role"],
            "production_seal": first_summary["production_seal"],
            "path": str(local),
            "binding_ok": first_summary["binding"]["ok"] and second_summary["binding"]["ok"],
        },
        "candidate": {
            "production_manifest_sha256": file_sha256(manifest_path),
            "production_manifest_unchanged": before == after,
            "prompts": _prompt_hashes(Path(sealed)),
            "production_binding_ok": production_binding["ok"],
            "fixture_binding_role": TEST_LOCAL_BINDING_ROLE,
        },
        "production_binding": production_binding,
        "production_fresh_score": _case(production_fresh),
        "production_fixture_score": _case(production_fixture),
        "idempotence": {
            "repeated_score": first_summary == repeated,
            "arm_bytes_unchanged_by_score": before_score == after_score,
            "repeated_prepare": _slim(first_summary) == _slim(repeated_prepare),
        },
        "isolation": isolation,
        "binding_cases": {name: _case(summary) for name, summary in cases.items()},
        "requirements": _requirements(root, production_binding),
    }
    report["invariant_failures"] = invariant_failures(report)
    return report


def invariant_failures(report: Mapping[str, Any]) -> list[str]:
    """Return human-readable invariant breaks. An empty list means the proof held."""
    if report.get("skipped"):
        return ["proof skipped"]
    failures: list[str] = []
    candidate = report["candidate"]
    if not candidate["production_manifest_unchanged"]:
        failures.append("production manifest bytes changed")
    for rel, digest in PRESERVED_PROMPTS.items():
        if candidate["prompts"].get(rel) != digest:
            failures.append(f"preserved prompt changed: {rel}")
    fixture = report["fixture_seal"]
    if fixture["role"] != TEST_LOCAL_BINDING_ROLE or fixture["production_seal"] is not False:
        failures.append("fixture seal was not labeled as a non-production copy")
    if fixture["binding_ok"] is not True:
        failures.append("fixture seal did not bind")
    first = report["first"]
    if (
        first["counts"]["unevidenced"] != len(PACK_IDS)
        or first["counts"]["science_fail"] != 0
        or first["counts"]["contaminated"] != 0
    ):
        failures.append("fresh prepare was not all unevidenced")
    expected = {pack_id: "unevidenced" for pack_id in PACK_IDS}
    expected.update({"E1": "pass", "H1": "unresolved", "A1": "unresolved", "K1": "contaminated"})
    second = report["second"]
    for pack_id, status in expected.items():
        if second["packs"][pack_id]["status"] != status:
            failures.append(f"fixture role {pack_id} was {second['packs'][pack_id]['status']}, expected {status}")
    if second["counts"]["science_fail"] != 0:
        failures.append("fixture roles produced a science failure")
    if second["value_scored_packs"] != ["E1"]:
        failures.append("value-scored packs were not exactly E1")
    if report["malformed"]["counts"]["unresolved"] != len(PACK_IDS) or report["malformed"]["counts"]["science_fail"] != 0:
        failures.append("malformed manifest was not unresolved for every pack")
    idem = report["idempotence"]
    if not (idem["repeated_score"] and idem["arm_bytes_unchanged_by_score"] and idem["repeated_prepare"]):
        failures.append("prepare to score was not idempotent")
    isolation = report["isolation"]
    for key in ("private_bytes_absent", "frozen_inputs_match", "forbidden_names_absent", "public_duplicate_not_contaminated", "oracle_bytes_contaminated"):
        if not isolation[key]:
            failures.append(f"isolation check failed: {key}")
    if isolation["public_duplicate_status"] != "unevidenced" or isolation["oracle_leak_status"] != "contaminated":
        failures.append("public and private inputs were not distinguished")
    if isolation["public_duplicate_science_fail"] or isolation["oracle_leak_science_fail"]:
        failures.append("isolation fixtures became science failures")
    for name, case in report["binding_cases"].items():
        if case["binding_ok"] or case["counts"]["unresolved"] != len(PACK_IDS) or case["counts"]["science_fail"] or case["counts"]["pass"]:
            failures.append(f"binding case {name} did not fail closed")
    production_ok = report["production_binding"]["ok"]
    fresh = report["production_fresh_score"]
    fixture_score = report["production_fixture_score"]
    if production_ok:
        if _same_counts(fresh, report["first"]) is False or _same_counts(fixture_score, report["second"]) is False:
            failures.append("honest production seal did not match the fixture scores")
    else:
        for label, case in (("production fresh", fresh), ("production fixture", fixture_score)):
            if case["counts"]["unresolved"] != len(PACK_IDS) or case["counts"]["science_fail"] or case["counts"]["pass"]:
                failures.append(f"{label} arm was not fail-closed unresolved")
            if case["production_seal"] is not True:
                failures.append(f"{label} score lost the production-seal label")
    required = set(report["requirements"]["required_public_paths"])
    if "evals/l2/v2/references_v3.py" not in required:
        failures.append("references_v3 was not required")
    for rel in _NOT_ON_SCORE_PATH:
        if rel in required:
            failures.append(f"{rel} was pulled onto the scoring import path")
    return failures


def _requirements(code_root: Path, production_binding: Mapping[str, Any]) -> dict[str, Any]:
    instructions = []
    for item in production_binding["failures"]:
        kind = item["kind"]
        if kind == "public_hash_mismatch":
            instructions.append({"path": item["path"], "action": "replace", "sha256": item["actual_sha256"]})
        elif kind == "required_unbound":
            path = code_root / str(item["path"])
            instructions.append(
                {
                    "path": item["path"],
                    "action": "add",
                    "sha256": file_sha256(path) if path.is_file() else None,
                }
            )
    return {
        "interface": (
            "score_arm leaves every pack unresolved, and does not grade, unless "
            "each sealed_files entry matches the sealed bytes, each public_hashes "
            "value is the lowercase sha256 of that file under the code root, and "
            "every module imported by the production scorer is one of those keys. "
            "references_v3 is imported by grade_v2 and is therefore required. "
            "A copy used for fixture checks must set binding_role to "
            "test-local-not-production-seal. That label does not skip the checks "
            "and the copy is not the production seal. This driver does not write "
            "the production FREEZE_MANIFEST.json."
        ),
        "fail_closed_status": "unresolved",
        "public_hash_format": "lowercase sha256 hex, 64 characters",
        "required_public_paths": list(production_binding["required_public_paths"]),
        "not_on_scoring_import_path": list(_NOT_ON_SCORE_PATH),
        "observed_against_this_candidate_only": True,
        "final_manifest_bytes_are_integrator_owned": True,
        "observed_rebind": instructions,
        "test_local_binding_role": TEST_LOCAL_BINDING_ROLE,
    }


def _binding_cases(dest: Path, local: Path, code_root: Path, logger: logging.Logger) -> dict[str, dict[str, Any]]:
    stale_root = dest / "stale-hash-sealed"
    shutil.copytree(local, stale_root)
    stale_manifest_path = stale_root / "FREEZE_MANIFEST.json"
    stale_manifest = json.loads(stale_manifest_path.read_text(encoding="utf-8"))
    stale_manifest["public_hashes"]["evals/l2/v2/grade_v2.py"] = _flip_hex(
        stale_manifest["public_hashes"]["evals/l2/v2/grade_v2.py"]
    )
    stale_manifest_path.write_text(json.dumps(stale_manifest, indent=2) + "\n", encoding="utf-8")

    unbound_root = dest / "unbound-sealed"
    shutil.copytree(local, unbound_root)
    unbound_path = unbound_root / "FREEZE_MANIFEST.json"
    unbound_manifest = json.loads(unbound_path.read_text(encoding="utf-8"))
    unbound_manifest["public_hashes"].pop("evals/l2/v2/references_v3.py", None)
    unbound_path.write_text(json.dumps(unbound_manifest, indent=2) + "\n", encoding="utf-8")

    staged = dest / "staged-code"
    staged_paths = list(json.loads((local / "FREEZE_MANIFEST.json").read_text(encoding="utf-8"))["public_hashes"])
    _stage_code(code_root, staged, staged_paths)
    code_seal = write_test_local_seal(local, dest / "modified-code-sealed", code_root=staged, logger=logger)
    target = staged / "evals/l2/v2/references_v3.py"
    target.write_bytes(_flip_byte(target.read_bytes()))

    sealed_bytes = dest / "modified-sealed-bytes"
    shutil.copytree(local, sealed_bytes)
    oracle = sealed_bytes / "E1" / "oracle.json"
    oracle.write_bytes(_flip_byte(oracle.read_bytes()))

    broken = dest / "broken-sealed"
    broken.mkdir()
    (broken / "FREEZE_MANIFEST.json").write_text(
        json.dumps(
            {
                "binding_role": TEST_LOCAL_BINDING_ROLE,
                "sealed_files": {"E1/oracle.json": {"bytes": 4}},
            }
        ),
        encoding="utf-8",
    )
    corrupt = dest / "corrupt-json"
    corrupt.mkdir()
    (corrupt / "FREEZE_MANIFEST.json").write_text("{", encoding="utf-8")
    empty = dest / "empty-arm"
    return {
        "stale_public_hash": score_arm(empty, sealed=stale_root, code_root=code_root, logger=logger),
        "unbound_references_module": score_arm(empty, sealed=unbound_root, code_root=code_root, logger=logger),
        "modified_code": score_arm(empty, sealed=code_seal, code_root=staged, logger=logger),
        "modified_sealed_bytes": score_arm(empty, sealed=sealed_bytes, code_root=code_root, logger=logger),
        "malformed_sealed_entry": score_arm(empty, sealed=broken, code_root=code_root, logger=logger),
        "corrupt_manifest_json": score_arm(empty, sealed=corrupt, code_root=code_root, logger=logger),
    }


def _isolation_report(
    arm: Path,
    local: Path,
    manifest: Mapping[str, Any],
    dest: Path,
    code_root: Path,
    logger: logging.Logger,
) -> dict[str, Any]:
    private_map = private_sealed_hashes(manifest["sealed_files"])
    leaks: list[str] = []
    if private_map is None:
        leaks.append("sealed hash map is malformed")
        private: set[str] = set()
    else:
        private = set(private_map.values())
    mismatches: list[str] = []
    forbidden: list[str] = []
    for pack_id in PACK_IDS:
        trial = arm / pack_id
        forbidden.extend(f"{pack_id}/{hit}" for hit in contamination(trial))
        for path in trial.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(trial).as_posix()
            if file_sha256(path) in private:
                leaks.append(f"{pack_id}/{relative}")
            sealed_file = local / "frozen-inputs" / pack_id / relative
            if not sealed_file.is_file() or file_sha256(path) != file_sha256(sealed_file):
                mismatches.append(f"{pack_id}/{relative}")
    public_arm = dest / "isolation-public"
    leak_arm = dest / "isolation-leak"
    shutil.copytree(arm, public_arm)
    shutil.copytree(arm, leak_arm)
    public_bytes = (public_arm / "M1" / "data.csv").read_bytes()
    (public_arm / "M1" / "extra.txt").write_bytes(public_bytes)
    (leak_arm / "K1" / "notes.json").write_bytes((local / "K1" / "oracle.json").read_bytes())
    public_score = score_arm(public_arm, sealed=local, code_root=code_root, logger=logger)
    leak_score = score_arm(leak_arm, sealed=local, code_root=code_root, logger=logger)
    return {
        "private_bytes_absent": not leaks,
        "frozen_inputs_match": not mismatches,
        "forbidden_names_absent": not forbidden,
        "leaks": leaks,
        "mismatches": mismatches,
        "forbidden": forbidden,
        "public_duplicate_status": public_score["packs"]["M1"]["status"],
        "public_duplicate_not_contaminated": public_score["counts"]["contaminated"] == 0,
        "public_duplicate_science_fail": public_score["counts"]["science_fail"] != 0,
        "oracle_leak_status": leak_score["packs"]["K1"]["status"],
        "oracle_bytes_contaminated": leak_score["counts"]["contaminated"] == 1,
        "oracle_leak_science_fail": leak_score["counts"]["science_fail"] != 0,
    }


def _apply_fixtures(arm: Path, sealed: Path) -> None:
    oracle = load_sealed_oracle("E1", root=sealed)
    gate = oracle["gates"]["beta"]
    _write_trial(arm / "E1", _centered(float(gate["mean"]), float(gate["sd"]), seed=4))
    shutil.rmtree(arm / "H1")
    (arm / "A1" / "results.json").write_text("{", encoding="utf-8")
    (arm / "K1" / "notes.json").write_bytes((Path(sealed) / "K1" / "oracle.json").read_bytes())


def _rebound_public_hashes(manifest: Mapping[str, Any], code_root: Path) -> dict[str, str]:
    public = manifest.get("public_hashes")
    listed = public if isinstance(public, dict) else {}
    order = [str(key) for key in listed]
    for rel in required_public_paths(code_root):
        if rel not in listed:
            order.append(rel)
    rebuilt: dict[str, str] = {}
    missing: list[str] = []
    for rel in order:
        path = code_root / rel
        if not path.is_file() or not path.resolve().is_relative_to(code_root.resolve()):
            missing.append(rel)
            continue
        rebuilt[rel] = file_sha256(path)
    if missing:
        raise FileNotFoundError("cannot honestly rebind: " + ", ".join(missing))
    return rebuilt


def _stage_code(code_root: Path, dest: Path, paths: list[str]) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for rel in paths:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(code_root / rel, target)


def _prompt_hashes(sealed: Path) -> dict[str, str]:
    return {rel: file_sha256(sealed / rel) for rel in PRESERVED_PROMPTS}


def _tree_digest(root: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            found[path.relative_to(root).as_posix()] = file_sha256(path)
    return found


def _flip_hex(digest: str) -> str:
    replacement = "0" if digest[-1] != "0" else "1"
    return digest[:-1] + replacement


def _flip_byte(payload: bytes) -> bytes:
    raw = bytearray(payload)
    raw[0] ^= 0xFF
    return bytes(raw)


def _case(summary: Mapping[str, Any]) -> dict[str, Any]:
    binding = summary["binding"]
    return {
        "denominator": summary.get("denominator"),
        "counts": summary.get("counts"),
        "pass_over_total": summary.get("pass_over_total"),
        "incomplete": summary.get("incomplete"),
        "value_scored_packs": summary.get("value_scored_packs"),
        "packs": summary.get("packs"),
        "binding_ok": binding["ok"],
        "binding_role": summary.get("binding_role"),
        "production_seal": summary.get("production_seal"),
        "failure_kinds": sorted({str(item["kind"]) for item in binding["failures"]}),
    }


def _same_counts(case: Mapping[str, Any], slim: Mapping[str, Any]) -> bool:
    return case["counts"] == slim["counts"] and case["packs"] == slim["packs"]


def _slim(summary: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "denominator": summary.get("denominator"),
        "counts": summary.get("counts"),
        "pass_over_total": summary.get("pass_over_total"),
        "incomplete": summary.get("incomplete"),
        "value_scored_packs": summary.get("value_scored_packs"),
        "science_fraction_value_scored_text": summary.get("science_fraction_value_scored_text"),
        "packs": summary.get("packs"),
    }


def main() -> None:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="D1 prepare, fixture, and score proof.")
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--sealed", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, default=None)
    args = parser.parse_args()
    report = build_report(args.dest, args.sealed, code_root=args.code_root)
    json.dump(report, sys.stdout)
    sys.stdout.write("\n")
    if report.get("skipped") and os.environ.get("REQUIRE_SEALED") == "1":
        raise SystemExit(2)
    if report.get("invariant_failures"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
