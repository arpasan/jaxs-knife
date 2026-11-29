"""Discovery prompts must not name the skill or leak evaluator files."""

from __future__ import annotations

from pathlib import Path

PACKS = Path(__file__).resolve().parent / "packs"
FORBIDDEN = (
    "jaxs-knife",
    "rubric.json",
    "eval_metadata.json",
    "truth.json",
    "meta.json",
    "log_mix",
    "jacobian",
    "non-centered",
    "noncentered",
    "truncated",
    "lccdf",
    "hierarchical",
    "measurement error",
    "attenuation",
    "rogan",
    "blackjax",
    "generated quantities",
    "vmap",
    "transpile",
    "write a jax",
    "jax log-density",
    "cmdstan",
    "logdensity",
    "log-density",
    "jqpd",
    "j-qpd",
    "metalog",
    "gld",
    "tobit",
    "dropna",
    "mnar",
    "unmarked true value",
    "if the sampler diverges",
    "sensitivity",
    "conflict",
    "power-scal",
    "psense",
    "cjs",
    "zero-avoiding",
    "gamma prior",
    "horseshoe",
    "shrinkage",
    "sparsity",
    "r2d2",
    "projpred",
    "sequential",
    "one-step",
    "free-running",
    "leave-future-out",
    "pareto",
    "psis",
    "importance",
    "centered",
    "funnel",
    "partial pooling",
    "lognormal",
    "autoregress",
)

_ALLOW = {"P1": ("half-normal", "laplace", "pathfinder", "variational", "mcmc")}

_FOOTER = (
    "Prior predictive checks before sampling. Diagnose R-hat, ESS, and\n"
    "divergences. Write report.md with 50% and 94% HDIs, probability\n"
    "language (no p-values), and a limitations section. Save posterior\n"
    "draws. Draw posterior predictives from the same likelihood used for\n"
    "inference, not a numpy rewrite of that likelihood. State how a row\n"
    "entered the file and why any cell is blank.\n"
)
EXPECTED = {"E1", "H1", "A1", "K1", "J1", "M1", "J2", "H2", "H3", "G1", "T1", "P1", "X1", "X2"}


def test_pack_prompts_do_not_name_the_skill() -> None:
    prompts = sorted(PACKS.glob("*/prompt.md"))
    assert prompts, "no pack prompts found"
    for path in prompts:
        text = path.read_text(encoding="utf-8").lower()
        for token in FORBIDDEN:
            if token == "blackjax" and path.parent.name in {"X1", "X2"}:
                continue
            assert token not in text, f"{path}: contains {token}"
        if path.parent.name != "P1":
            assert "half-normal" not in text


def test_expected_packs_exist() -> None:
    ids = {p.name for p in PACKS.iterdir() if p.is_dir()}
    assert ids == EXPECTED


def test_pack_prompts_share_the_same_footer() -> None:
    prompts = sorted(PACKS.glob("*/prompt.md"))
    assert prompts, "no pack prompts found"
    for path in prompts:
        text = path.read_text(encoding="utf-8")
        assert _FOOTER in text, f"{path}: footer drifted"
        assert text.endswith(
            "one-line finding.\n"
        ), f"{path}: deliverables block drifted"
        assert text.index(_FOOTER) < text.rindex("Deliverables.")
