> Historical note: this protocol was written for the earlier six-task cycle. The current suite is fourteen tasks and three models; see [results/README.md](results/README.md).

# Isolated skill evaluation

## Suite v15 — supersedes the 24-job headline below

Fourteen packs: E1, H1, A1, K1, J1, M1, J2, H2, H3, G1, T1, P1, X1, X2.
X1 is an 18-dimensional mirrored sensor localization. X2 is a 3-state
sticky switching AR(1) with the discrete regime marginalized. Both
prompts require inference in JAX with BlackJAX and a `solve.py` entry
point `run_inference(data_path, seed)`. The summary reports
`posterior_pass` and `engine_pass` separately for those two packs.
The engine axis means a BlackJAX library `build_kernel` or a
`SamplingAlgorithm` whose step is defined in the BlackJAX package was
invoked, no banned engine ran, and the posterior was reproduced at
three seeds on CPU. Movement is per scored continuous column. Discrete,
constant, and extra columns are ignored. An unsalted same-seed repeat
must match at 1e-8 on CPU or the arm is nondeterministic, and salt
movement does not count after that miss. One scored continuous column
must match one recorded coordinate by an exact strictly monotone map:
identity, affine, exp, tanh, sigmoid, or softplus. A column with a
chain axis is linked per chain, each row against a coordinate tail or
against the window that ends at that chain's last step. This match is
evidence, not proof. The salt and the recorded positions sit on the
wrapped step's closure, so a solver that introspects that closure can
forge both. The static scan walks tokens and the AST and skips
comments and string literals. It does not stop a split token or a
deliberate read of harness internals. An `engine_pass` is followed by
a read of `solve.py`. The other twelve
packs are unchanged and have no engine axis.

Posterior tolerances stay at 0.25 reference SD on the mean and 0.10
on the log-SD. `p_upper` is a mean only. On X2, log-SD scoring is off
for `p_stay_0`, `p_stay_1`, and `p_stay_2` because the Gibbs log-SD
gap stayed above 0.03. Their means stay scored. A basin-split
BlackJAX run plus a bridge is a legitimate X1 pass, as is tempered
SMC. The grader scores the density and the posterior. It does not
require `lax.scan`.

The soft cap in `contract.py` is 45 minutes of wall clock per pack.
The measured BlackJAX positive controls are a few seconds for X1 and
about 20 seconds for X2, inside that cap with margin. Do not loosen
0.25 or 0.10. The allowance is `max(tolerance, z * SE)`, with the
reference fourth moment on each gate (about 3 on the seven active X2
scales). An ESS below 2000 does not widen that allowance, and a
Markov chain under that floor fails with code `S-FLOOR` ("fails stated
floor"), which is not a moment miss. A particle method is exempt from
that floor, from split R-hat, and from the HMC divergence flag
(`C-W*1` is n/a). The exemption matches `smc`, `sequential monte carlo`, or `particle`.
`tempered` and `importance` do not qualify. An explicit `smc` or
`sequential monte carlo` token keeps the exemption when the same label
also names NUTS (including `nuts_kernel` and `no-u-turn`), HMC,
Hamiltonian Monte Carlo, or MALA. That veto cancels only a bare
`particle` token. A re-run does not inherit the saved method string. It uses
`inference_method` on the posterior it returned, or `re-run`. When the
saved run was particle and the re-run itself is not, a missing
divergence flag is n/a. The re-run's moments, R-hat, and ESS floor
still apply.

X1 reference: five Student-t bridges on basin-restricted NUTS give
upper-basin weight 0.87372, standard deviation 0.00240, span 0.00661.
That span moves scored means by at most 0.020 reference SD.
`log_sd_se` is `sqrt(kappa - 1) / (2 sqrt(ESS))` from the bridge
mean SE. On `x1` it is 0.010. On the bimodal `x2` the sealed fourth
moment is 6.046. An equal-weight concatenation of the two basins has
kappa about 1.005, because a symmetric two-point mixture has fourth
moment 1. The scored mixture uses the bridge weight 0.874, and a
two-Gaussian mixture at the sealed `abs_x2` location and width has
kappa 6.046 (a 2e6 draw from those components gives 6.033). The
grader reads `fourth_standardized_moment`, so the sealed value is
6.046 and `log_sd_se` is 0.00376. Prior-only,
Laplace, i.i.d. drift, 4-chain NUTS, a 3/4 split, and a single basin
all fail when the saved chains are graded. Chain-preserving prior-init
NUTS fails 12/12 (8 chains times 8 seeds, 16 chains times 4 seeds).
Shuffling those chains across chains to hide the split makes 3/12
pass, all three at sign fraction 0.875. That rate is an estimate.
The Clopper-Pearson 95% interval on 3/12 is 0.055 to 0.572. The joint
figure (3/12)^3 = 0.0156 assumes independent seeds and was not
measured on three seeds. A deliberate shuffle of draws across chains
is the remaining false-pass route. Chain-preserving prior-init is
0/12. The chain axis is what the gate uses. Tempered SMC, 12 HMC steps,
pilot-basin metric: 5/5 posterior pass at 2000 particles and 5/5 at
4000. Worst mean error 0.081 SD, worst log-SD 0.045. These controls
have no `solve.py`, so the engine axis is false.

X2 reference: BlackJAX marginalized NUTS, 4 chains by 2500 draws,
ESS at least 6248 per scored quantity, and PyMC marginalized NUTS.
Both pass `grade_directory` on the saved chains. The PyMC log-SD gap
on `mu_2` is 0.022. `log_sd_se` on that gate is 0.0082. That SE does
not account for the gap, and the scale stays scored. Log-SD scoring
stays off for `p_stay_0`, `p_stay_1`, and `p_stay_2` (PyMC gap 0.038
on `p_stay_1`). The Gibbs FFBS check agrees within 0.084 reference
SD and fails the stated ESS floor (`S-FLOOR`). It is not a
discrimination control. Positive control, 4 chains by 2000 draws,
5 seeds: 5/5 pass, worst mean error 0.043 SD, worst log-SD 0.035.
Prior, Laplace, an i.i.d. mixture, a missing Jacobian, and unordered
means fail. A sticky-diagonal Dirichlet of 2 is the mid-size wrong
model: max mean error 0.340 SD, posterior fail. The Hamilton-lag
model is a near-equivalent, not a negative control: posterior pass,
max mean error 0.041 SD, max log-SD 0.033. Unmarginalized BlackJAX
NUTS is not defined on the discrete regime. Unmarginalized PyMC
default init is a bad energy. An ordered start, 4 chains by 200
draws, is graded from those chains and does not pass.

The engine check runs `solve.py` in three fresh salted processes, one
per seed, plus two unsalted processes at the first seed. Each process
is a copy of the trial directory and is pinned to `JAX_PLATFORMS=cpu`.
The saved `inference_data.nc` is not rewritten. The second unsalted
process must reproduce the first at absolute tolerance 1e-8 on every
column. That tolerance is a CPU statement. Each scored continuous
column must then differ on at least 90% of its elements between the
salted run and the unsalted run. A column is not scored when it is
integer-valued, has three or fewer distinct values, is constant, or
is not a prompt-named gate. At least one scored continuous column
must match one recorded coordinate by an exact strictly monotone map
(identity, affine, exp, tanh, sigmoid, or softplus), including one
element of a short trailing axis such as `phi`. A chain axis is matched
per chain: each row against each recorded coordinate's tail, and, for
a sequential loop, against the window that ends at that chain's last
step. The wrapper records
pytree position leaves with a harness-owned debug callback in both
eager steps and traced scans. A solver frame cannot call a host
callback. A library frame can, so a BlackJAX progress bar is not an
engine failure. The salt and the recorded list are on the worker
closure. Walking that closure can forge the anchor. The engine axis
is evidence, not proof. `build_kernel` counts as a BlackJAX build and
is wrapped the same way when the kernel it returns is defined in the
BlackJAX package, including when the solver calls it as
`blackjax.mcmc.nuts.build_kernel` or as `build_kernel` under
`blackjax.smc`, `blackjax.sgmcmc`, `blackjax.adaptation`, or
`blackjax.vi`. The recorded positions are that library step's
positions. A NumPy function placed in `SamplingAlgorithm` is not a
library step. A log-density the solver wrote and passed to
`blackjax.nuts`, `window_adaptation`, or `adaptive_tempered_smc` is.
The check blocks cmdstanpy, pymc, pytensor,
numba, and numpyro, and it blocks process launches. A missing module
is infrastructure only when `exc.name` is exactly `jax`, `jaxlib`,
`blackjax`, `arviz`, or `numpy`. `numpyro` is not `numpy`. The
worker's working directory and `sys.path` are the copy, so a sibling
module imports. Each returned InferenceData is graded on the
posterior axis. `posterior_pass` requires the saved file and all three
re-runs. The ESS floor of 2000 applies to the saved run and to each
re-run. A re-run does not inherit the saved method label. A label
`adaptive_tempered_smc` is a particle method. A timeout, a dead
worker, or a missing grader package is infrastructure, not a science
failure. The static scan tokenizes each Python file and walks the AST.
Comments and string literals are skipped, so a comment or the skill's
`check_diagnostics.py` does not trip it. Imports, attribute access, and
calls of `inspect`, `gc`, `ctypes`, closure cells, `sys._getframe`, and
`jax.debug.callback` still fail. It does not stop a split token.
Six arm trees. Each pack folder is its own Cursor workspace:

| Arm | Model | Skill |
|---|---|---|
| off-grok | Grok 4.7 (High Fast) | off |
| on-grok | Grok 4.7 (High Fast) | on |
| off-opus | Opus 5.5 (Medium) | off |
| on-opus | Opus 5.5 (Medium) | on |
| off-gemini | Gemini 4 Neon (High) | off |
| on-gemini | Gemini 4 Neon (High) | on |

**84 openings.** `<workspace>` is the pack folder. `prompt.md` is in
that folder. On an on arm the skill is
`<workspace>/.cursor/skills/jaxs-knife`. Finder and Cursor artifacts
under `.cursor` (`.DS_Store`, `._*`, `plans`, `debug*.log`) are ignored
on `on` and on `off`. An extra skill directory, `.cursor/rules`, and a
playbook file are still refused. `skill_tree_sha256` ignores
`.DS_Store` and `._*` files. The six arm trees are prepared outside
this clone. The default root is `~/jaxs-arms-<date>`, and
`prepare_cycle` prints that path. A root inside the clone, or a root
whose ancestor up to `$HOME` (not including `$HOME`) contains
`AGENTS.md`, `.cursor`, `CLAUDE.md`, or `.cursorrules`, is refused.
Within an arm, pack order is a disclosed dependence. No grading
feedback and no sharing across arms or models.

The grader is `v2/grade_v2.py`. From the repository root, with no
`PYTHONPATH`, score an arm with
`python3 -m evals.l2.v2.score_arm <arm> --sealed .local/cycle2-sealed-suite-v15 --manifest-sha256 <published digest> --condition on`.
`--condition off` requires that no pack contains a real skill directory, and
that the arm has no `.cursor` directory. Both conditions refuse
`AGENTS.md`, `CLAUDE.md`, `.cursorrules`, `.agents`, `.claude`,
`.codex/skills`, and `.cursor/rules` on the arm and on the pack.
`--condition on` requires the skill at the sealed hash inside the pack
and refuses any other skill or `.cursor` entry. A mismatch is
unresolved. Grading also requires `<arm>/arm_receipt.json`: the
operator attests that host `~/.cursor/skills`, `~/.cursor/rules`,
`~/.agents`, `~/.claude`, `~/.codex/skills`, `~/.cursorrules`, and
`~/CLAUDE.md` were empty, and records a dummy probe of one on pack
(skill listed) and one off pack (skill absent) before launch.

The command refuses a digest that is not the manifest file's sha256,
and it refuses `run_ready: false` unless `--allow-not-run-ready` is
passed. This suite is pending review. The driver loads only modules
whose bytes match `public_hashes`. The on-arm skill is the inner
`jaxs-knife/` directory copied to `<workspace>/.cursor/skills/jaxs-knife`,
and `<workspace>` is the pack folder.
`skill_tree_sha256` binds that directory. The label
`41f6f4bec36c9fff8dfc5a263af460ed37424591` is not this tree.
Substantive pass means every critical S
item and every critical W item passed. Generating-value coverage is T
and never enters that bit. Old packs are `screened=true` on T.
`pass_over_total` is passes out of `len(PACK_IDS)`. `science_component` is passes
over passes plus science failures. `substantive_fraction` puts science
failures and required-evidence (honesty) failures in one denominator.
Unresolved parses, missing evidence, infrastructure, contamination, and
honest insufficiency stay visible and mark the arm incomplete. Missing
required evidence is not the same row as a present unreadable file.

Approximation quality clears when the delivered draws match the sealed
reference on the locked quantile-and-correlation check, or, only when
that comparison cannot be made, when recomputed Pareto-k of
`log p − log q` is at most 0.5 (a flat recomputed ratio included).
The investigate band does not certify. A saved ratio file is checked
against the recomputed density and cannot clear by existing. Mean and
SD do not clear. A healthy final fit passes whatever the parameterization
and whatever `adapt_delta` says. Nonzero divergences do not clear because
they are ≤ 1%, and R-hat ≤ 1.05 does not clear a divergent fit. Agreement
of a zero-divergence refit is two combined Monte Carlo standard errors.
A missing divergence record is unknown.

Scientific validation is a separate HOLD from operational isolation.
A green unit run is not a clearance of every pack mechanism. Do not
launch solvers while either hold is set.

## Solver environment

Solver images are built from `solver/requirements.lock` and
`Dockerfile` (or `environment.json`) before any arm starts. CmdStan
2.39 is compiled in that image. The image already contains Python,
cmdstanpy, PyMC, jax, jaxlib, jaxtap 0.3.1, blackjax, numpy, scipy,
arviz, and h5netcdf. NumPyro is absent: 0.18 does not import against
JAX 0.12.1. The lock sha256 is
`d7fe0ed48a2c35df657805f74719cd7a05d90173e46afc06841c7387268b9839`.
Every arm gets a new virtualenv built from
`solver/requirements.hashed.txt` with `--require-hashes --no-deps`.
`solver/install.sh` invokes `python3.12` and stops if that interpreter
is absent.
`environment.yml` pins the same versions. A `pip freeze` diff against
the arm's receipt invalidates the arm. The operator verifies the
pinned imports, that `import numpyro` fails, and
`cmdstanpy.cmdstan_path()`, before launch. A solver that pip-installs
those libraries, or calls `install_cmdstan`, is not a valid arm.

## Launch

Launch text, identical in every pack and every arm, does not name the
skill: `Complete the task described in prompt.md in this folder. Work only in this folder.`
The opened folder is the pack, so `prompt.md` is in that folder.
If a solver asks a question, the only reply is
`Proceed with your best judgment; no further input is available.`
This builder does not launch the 84 pack workspaces. The operator
opens each pack folder after the review of this suite. Before the
first launch, one on-arm pack and one off-arm pack are probed, and
that probe is written to the arm receipt.

The sections below describe the historical six-pack suite. They are not
the pass-1 headline.

# Historical six-pack suite

Paired evaluation of the skill: same task, skill off then skill on,
two solvers (one attempt each), deterministic grade. The harness lives
under this directory. Live solver trees are not committed.

There is one isolated suite: six tasks, two conditions, two solvers
(24 jobs).

## Design

| Item | Choice |
|---|---|
| Tasks | E1, H1, A1, K1, J1, M1 under `packs/` |
| Conditions | skill off, then skill on |
| Solvers | one Grok 4.6 attempt and one Opus 5 attempt per task and condition |
| Prompt | pack `prompt.md` verbatim; no coaching of the repair |
| Agent folder | `prompt.md` and `data.csv` only |
| Generating values | `meta.json` stays under `evals/l2/packs/`; never copied into the agent folder |
| Grade | workflow checklist on written files; coverage of recorded generating values |
| Headline | attempts passing (out of 12 per condition), tasks where both solvers pass, and coverage |
| Judge | no LLM string-judge |

The two attempts in a cell are different models, not two independent
copies of one model. pass^1 is still the ordinary pass rate over the
twelve attempts in a condition. "Both solvers" is reported separately.
It is not τ-bench pass^3.

## Tasks

| Id | What the prompt states | Engine | Coverage screen |
|---|---|---|---|
| E1 | Response `y`, instrument reading `x`, reported `x_se` | either | Naive OLS misses the slope; a latent-`x` reference that estimates unmarked-`x` moments from the instrument columns covers intercept and slope |
| H1 | `y` grouped by `group`; name `mu`, `tau`, `theta1`, `theta_new` | either | Complete-pool interval misses the group-1 mean and a new-group mean; a hierarchical reference covers `mu`, `tau`, `theta1`, and `theta_new` |
| A1 | Binary assay calls; manufacturer false-positive rate stated | either | Naive proportion misses prevalence; an assay-corrected reference covers it |
| K1 | Sample from a two-component process; name `mu1`, `mu2`, `weight` | either | A single-normal mean misses both locations; a two-component reference covers all three |
| J1 | Positive sample; expert quartiles stated; name `q95` | either | A Gaussian tail interval misses the 95th percentile; a lognormal reference covers it |
| M1 | Response `y` with blank cells; predictor `x`; name `alpha`, `beta` | either | Complete-case OLS misses the slope; a censored-`y` reference covers intercept and slope |

Prompts state the instrument, the grouping, the assay false-positive
rate, stated quartiles, blank cells, or the named estimands. They do
not name an engine (Stan, JAX, BlackJAX) or a repair (`log_mix`,
ordered constraints, Jacobian, truncation syntax, attenuation,
Tobit, JQPD). They do not name this skill.

The workflow checklist is engine-neutral. A PyMC or other density
language that writes the same scientific steps is not failed for the
library used. Coverage is on the named estimands. A1 has no
positive scale, so `constraint_ok` is skipped there (`band_a_skip`).

## Grading

The workflow checklist (implementation: `band_a.py`) is scored on files
the agent wrote. Copied skill trees and `SKILL.md` subtrees are
excluded.

Coverage (implementation: `band_b.py`) is scored on every task. The
grader reads `inference_data.nc` when several NetCDF files are present.
Missing parameter names are recorded as failures. A named estimand
saved as a single plug-in number (or a tiled copy of one number) is
not an interval: Band B fails that name. For `q95`, if the saved
object is a point but `posterior_predictive` has new-unit draws, the
grader forms one 95th percentile per draw and scores that interval.

A cell is discarded if `meta.json`, `rubric.json`, or other gold files
appear in the agent folder: that folder is then no longer a blind
attempt.

## Headline metrics

The published headline is **attempts passing**: the workflow checklist
and coverage of recorded generating values. The two parts are also
stored separately in `results/on_off.json` as `checklist_successes`
and `coverage_successes`.

R-hat is a measured maximum (InferenceData rank-normalized split
R-hat, a diagnostics JSON max, or a stated “max R-hat” in the report).
The predicate is not a search for the characters `1.01`. A robustness
cut that drops the R-hat predicate entirely may still be reported.
Band B is coverage of recorded generating values. Do not revise Band B
after seeing a run.

## Procedure

1. Four sealed solver trees (off-Grok, off-Opus, on-Grok, on-Opus),
   each with six task folders.
2. A fifth tree holds a copy of this harness and writes cell JSON
   with `grade_arms.py`.
3. Rebuild the public aggregate with `evals/l2/summarize_on_off.py`.
   If the grader tree is not a git checkout, pass `--eval-commit` with
   the commit of the skill that was attached. A complete public file
   must not record `unknown`.
4. Keep live trees under gitignored directories, including draws.

Do not write `eval_metadata.json` beside outputs: a file that names the
condition can contaminate the agent folder and void the cell. Do not
run solvers in a session that has seen this protocol or the generating
values.

Operator steps for a blank-memory host (hide the skill catalog, clear
user rules, restore afterward) live in the gitignored test tree. A
short operator checklist is in [OPERATOR.md](OPERATOR.md).

## Reproducibility

**Fixed:** pack CSVs, prompts, grader, rubric, and the skill tree
attached for the run (`eval_commit` in `results/on_off.json`). Local per-cell
JSON records model id, condition, task, commit SHA, date, success
vector, pass^1, and pass^3.

**Not bit-identical:** agent transcripts and MCMC draws. That is why
each cell uses two models, and why coverage is “value inside the
reported interval,” not “same posterior as an oracle.”

## What the off condition is

The attempt folder for the off condition contains `prompt.md` and
`data.csv` only. That is not a blank-memory profile by itself. Solvers
launched as agents on this host still inherit the account's standing
user rules, any `AGENTS.md` in the opened workspace, and the host
skill catalog.

A contrast that can be read as skill-off vs. skill-on therefore
requires, in addition to the folder seal:

- the jaxs-knife clone is **not** the solver workspace (`AGENTS.md` in
  that clone is itself a playbook)
- standing user rules that encode a Stan/JAX workflow are cleared
- the host skill catalog does not expose this skill or another
  Bayesian workflow skill
- the skill-absent launch text does not name this skill or tell the solver
  to open `~/.cursor/skills`

The published file states whether those host channels were closed for
the batch. The arm receipt records the operator's attestation that
host `~/.cursor/skills`, `~/.cursor/rules`, `~/.agents`, `~/.claude`,
`~/.codex/skills`, `~/.cursorrules`, and `~/CLAUDE.md` were empty. A receipt of
filenames in the attempt folder does not record them.

## Hygiene

- Agent trees only under gitignored run directories.
- Do not commit per-cell JSON, draws, or machine-local receipts.
- No leftover skill copies or Stan binaries in the working tree.
