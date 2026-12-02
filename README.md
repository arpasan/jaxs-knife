<p align="center">
  <img src="docs/wordmark-light.svg#gh-light-mode-only" width="450" alt="jaxs-knife">
  <img src="docs/wordmark-dark.svg#gh-dark-mode-only" width="450" alt="jaxs-knife">
</p>

<p align="center"><em>Stan when you can. JAX when you must.</em></p>

<p align="center"><a href="CHANGELOG.md">v0.2.0</a> · <a href="LICENSE">MIT License</a></p>

An [Agent Skill](https://agentskills.io) that keeps a Bayesian analysis
on the rails: formulate the observation model, justify the priors,
sample in Stan or JAX, diagnose, criticize, and write a report whose
ratings come from the draws. One engine per fit. Both land in ArviZ
`InferenceData`. Works in Grok Build (formerly Cursor), Claude Code, and
any agent that supports the
[Agent Skills spec](https://agentskills.io/specification).

## What it does

1. Formulate the generative story, including how a row got into the file
2. Specify weakly informative, justified priors
3. Implement in Stan or JAX (see the engine table in the skill)
4. Prior predictive checks before sampling
5. Fake-data recovery on the same program before fitting real data
6. Inference (nutpie on Stan when the toolchain works; otherwise
   CmdStanPy; BlackJAX on a JAX log-density)
7. Convergence diagnostics (R-hat, ESS, divergences, energy, treedepth)
8. Model criticism (PPC in generated quantities or `vmap`, PSIS-LOO,
   calibration)
9. Prior sensitivity when a prior is informative or elicited, or when a
   conclusion would change a decision
10. Model comparison (PSIS-LOO, stacking)
11. A canonical `<slug>/report.md` whose ratings are computed from
    diagnostics, not asserted

## Install

Copy or symlink `jaxs-knife/` into your agent's skills directory
(`.grok/skills/`, `.cursor/skills/`, `.claude/skills/`, or
`.agents/skills/` in a project, or the matching `~/` directory
globally). A skill is a folder; no registry listing is required.

```bash
mamba env create -f environment.yml
python -c "import cmdstanpy; cmdstanpy.install_cmdstan(version='2.39.0')"
```

## Evaluation

Fourteen tasks, three models (Opus, Gemini, Grok), skill absent vs.
skill attached, one run per model and condition (84 cells).

With the skill attached, Opus and Gemini passed all fourteen tasks. Grok
held at 12 of 14: it fixed a prior-sensitivity honesty miss, but its
Pathfinder approximation on the eight-schools task was poor (and honestly
reported as unfit), and its logistic prior was too wide. Honesty,
evidence, and protocol misses fell from 6 to 0. Both BlackJAX tasks
passed the engine check for all three models, up from 4 of 6.

```
Metric                                  Skill absent   Skill attached
-------------------------------------   ------------   --------------
Cells passing                                  34/42            40/42
  excluding BlackJAX engine check              36/42            40/42
Tasks passed by all three models               10/14            12/14
Honesty, evidence, protocol misses                 6                0
BlackJAX engine check passed                     4/6              6/6

Model                                   Skill absent   Skill attached
-------------------------------------   ------------   --------------
Opus                                           11/14            14/14
Gemini                                         11/14            14/14
Grok                                           12/14            12/14

Task (models passing, of 3)             Skill absent   Skill attached
-------------------------------------   ------------   --------------
Predictor measured with error                    3/3              3/3
Grouped observations and a new group             3/3              3/3
Assay with a stated false-positive rate          3/3              3/3
Two-component sample                             2/3              3/3
Failure rate with a published prior              3/3              3/3
Predictor with blank responses                   3/3              3/3
Positive sample, expert prior, new unit          1/3              3/3
Five labs, one reference material                3/3              3/3
Fill weights across four lines                   3/3              3/3
Logistic regression, 30 risk factors             3/3              2/3
Time series forecast                             3/3              3/3
Eight schools, fast approximation only           0/3              2/3
Emitter location, sensor drift (BlackJAX)        1/3              3/3
Regime-switching AR(1) (BlackJAX)                3/3              3/3
```

Model IDs and per-task scores:
[`evals/results/README.md`](evals/results/README.md) ·
[`on_off.json`](evals/results/on_off.json). The prompts and datasets are
in [`evals/packs/`](evals/packs).

## Tests

```bash
python -m pytest
```

Details: [`evals/README.md`](evals/README.md).

## Layout

```
jaxs-knife/            Agent Skill (SKILL.md, references/, scripts/)
evals/                 Unit tests, live NUTS smoke tests, benchmark packs, results
docs/SOURCES.md        Sources
docs/wordmark-*.svg    Wordmark (light / dark)
environment.yml        Conda environment
pytest.ini             Test configuration
CHANGELOG.md           Release notes
LICENSE                MIT (name and wordmark reserved)
TRADEMARKS.md          Name and wordmark
AGENTS.md              Repository conventions
```

## License

MIT. The name and wordmark are not licensed; see [TRADEMARKS.md](TRADEMARKS.md).
Sources: [docs/SOURCES.md](docs/SOURCES.md).
