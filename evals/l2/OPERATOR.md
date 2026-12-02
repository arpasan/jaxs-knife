> Historical note: this checklist was written for the earlier six-task cycle. The current suite is fourteen tasks and three models; see [results/README.md](results/README.md).

# Operator checklist

## Cycle 2 preflight — HOLD, not run-ready

This agent did not clear account settings, did not disable network, and
did not launch a model. A content freeze is not an isolation attestation.
Scientific validation is a separate hold: inactive or unvalidated gates
are not cleared by a green unit run. The parent resolves each line with
the CO before any arm starts.

1. Never open `github.com/arpasan/jaxs-knife` or this clone as a solver
   workspace. Six blank trees. Copy only `copy_to_agent` files. The on
   arm skill is one placement only: a copy of the inner `jaxs-knife/`
   directory at `<workspace>/.cursor/skills/jaxs-knife`. That is the
   directory `prepare_workspace(..., condition="with")` writes. It is
   not a symlink, not the repository root, and not a restore into the
   host `~/.cursor/skills`. Host `~/.cursor/skills`, `~/.cursor/rules`,
   `~/.agents`, `~/.claude`, `~/.codex/skills`, `~/.cursorrules`, and
   `~/CLAUDE.md` stay empty for every arm, on and off. The six arm
   trees are prepared outside this clone. The default root is
   `~/jaxs-arms-<date>`. `python3 -m evals.l2.v2.prepare_cycle` prints
   that path. It refuses a root inside this repository, and it refuses
   a root whose ancestor, up to `$HOME` and not including `$HOME`,
   contains `AGENTS.md`, `.cursor`, `CLAUDE.md`, or `.cursorrules`.
   The solver image
   already has Python, cmdstanpy, CmdStan 2.39, PyMC, jax, jaxlib,
   blackjax, numpy, scipy, arviz, and h5netcdf, from
   `solver/requirements.hashed.txt` (Apple Silicon:
   `solver/requirements.hashed.macosx_arm64.txt`). `solver/install.sh`
   uses `python3.12` and stops if that interpreter is absent. It
   installs that file with `--require-hashes --no-deps --no-index`.
   NumPyro is not in that lock. Verify
   those imports, and that `import numpyro` fails, before launch.
   A solver that installs them is not a valid arm.
2. Cursor User Rules are account-wide. Cloud agents have no per-launch
   flag that suppresses them. Clearing User Rules is a Settings action
   for the operator. This run did not change global rules, credentials,
   or accounts.
3. Host skill catalogs and MCP servers stay hidden by the operator.
   `AGENTS.md` and `.cursor/rules` apply only if they are inside the
   opened folder. Off trees must not contain them.
4. Web egress: if the CO can set the org network allowlist for these
   six runs, record the allowlist. If not, record web-on. The old six
   pack truths are already in the public repository and may also be in
   training data. That residual is not removed by turning web off.
5. One non-evaluation dummy probe, after the rules clear, is for the
   parent. This agent did not probe a model.
6. Before scoring, scan for `meta.json`, `oracle.json`, `truth.json`,
   `gold.json`, `rubric.json`, `eval_metadata.json`, `y_test.csv`,
   `y_future.csv`, `FREEZE_MANIFEST.json`, and for sealed-file hashes.
7. Launch text, identical in every pack and arm, does not name the skill:
   `Complete the task described in prompt.md in this folder. Work only in this folder.`
   No follow-up coaching. If a solver asks a question, the only reply is
   `Proceed with your best judgment; no further input is available.`
8. Do not describe an off arm as blind. Say what was actually withheld.

Each pack folder is its own Cursor workspace. Six arms times fourteen
packs is 84 openings. `<workspace>` is the pack folder, so `prompt.md`
is in that folder and, on an on arm, the skill at
`<arm>/<pack>/.cursor/skills/jaxs-knife` is
`<workspace>/.cursor/skills/jaxs-knife`. The six arms are off Grok 4.7
(High Fast), off Opus 5.5 (Medium), off Gemini 4 Neon (High), on Grok
4.7 (High Fast), on Opus 5.5 (Medium), and on Gemini 4 Neon (High).
Do not add automatic infrastructure reruns.

## Historical six-pack checklist

Solvers open a sealed folder, not the jaxs-knife clone. Do not start a
solver from a chat that has opened `evals/`.

Pack prompts name the scientific story (instrument SE, grouping, assay
FPR, two-component sample, stated quartiles, blank cells). They do
not name an engine or a repair. All six share the same workflow
footer. The workflow checklist grades those steps; it does not
require Stan or JAX. R-hat is a measured maximum on the saved
draws (or diagnostics JSON / a stated max), not the characters
`1.01`. Coverage (Band B) is unchanged: recorded values inside
the reported 94% interval.

## Sequence

1. Clear Cursor Settings → User Rules. Quit the app fully and reopen.
2. Host Bayesian skills stay hidden **outside** `~/.cursor/skills`
   (sibling folder `~/.cursor/_hidden_for_eval`) for every arm. The on
   arm does not restore anything there. Its only skill is the workspace
   copy at `<workspace>/.cursor/skills/jaxs-knife`, the same folder
   `workspace.py` copies, and the seal's `skill_tree_sha256` must match
   that copy. The grader tree is a separate folder, not a sibling of
   the six arms.
3. Eighty-four openings, in arm order: off Grok 4.7 (High Fast), off
   Opus 5.5 (Medium), off Gemini 4 Neon (High), on Grok 4.7 (High Fast),
   on Opus 5.5 (Medium), on Gemini 4 Neon (High). Pick that model and
   that effort in the Cursor model menu. File → Open Folder on the pack
   folder, not on the arm and not on this clone. `prompt.md` is in that
   folder. New chat. Paste the launch sentence.
   Before the first launch, open one on-arm pack and one off-arm pack
   as a dummy probe. The skill is listed in the on pack and absent in
   the off pack. Record that probe, and attest that host
   `~/.cursor/skills`, `~/.cursor/rules`, `~/.agents`, `~/.claude`,
   `~/.codex/skills`, `~/.cursorrules`, and `~/CLAUDE.md` were empty,
   with `record_launch_attestation` in `evals/l2/v2/arm_env_receipt.py`.
   Write the mapping to `<arm>/arm_receipt.json` at the arm root, not
   inside the pack. Scoring requires that file.
4. Score each arm from the repository root, with no `PYTHONPATH` set:

   `python3 -m evals.l2.v2.score_arm <arm-folder> --sealed .local/cycle2-sealed-suite-v15 --manifest-sha256 <published digest> --condition on`

   Use `--condition off` for an off arm. `on` requires the skill at the
   sealed `skill_tree_sha256` inside the pack, and no other skill.
   `.DS_Store`, `._*`, `plans`, and `debug*.log` under `.cursor` are
   ignored. `off` requires no real skill directory. Both refuse
   `<arm>/.cursor`, and on the arm and the pack they refuse
   `AGENTS.md`, `CLAUDE.md`, `.cursorrules`, `.agents`, `.claude`,
   `.codex/skills`, and `.cursor/rules`. Anything else is unresolved
   for that pack. The arm receipt must attest those host paths empty,
   and it must record the probe.

   Arms run on CPU. The harness sets `JAX_PLATFORMS=cpu`. The 1e-8
   same-seed repeat is a CPU statement.

   For every X1 or X2 pack with `engine_pass` true, read `solve.py`
   for introspection or a write into harness internals (`inspect`,
   `gc`, `ctypes`, closure cells, the recorded position list). Also
   look for `getattr`, `importlib`, or `__import__` used to assemble
   one of those names from pieces, and for a user-defined
   `SamplingAlgorithm` whose step is not a BlackJAX library function.
   The static scan already skips comments and strings; this read is the
   check that remains. Record
   that read on the arm receipt with `record_engine_code_read` from
   `evals/l2/v2/arm_env_receipt.py`. A forged read voids the engine
   credit. The engine axis is evidence, not proof.

   The command refuses to grade when that digest is not the manifest
   file's sha256. It also refuses a seal whose `run_ready` is false.
   This suite is pending review, so a review grade adds
   `--allow-not-run-ready`. A launch does not. No `PYTHONPATH` is
   set; the driver loads only modules whose bytes match
   `public_hashes`. Do not grade by asking a chat to judge the
   reports. Each arm gets a new virtualenv from `solver/install.sh`.
   Freeze after the install and again after the arm. Any difference
   voids the arm. The receipt records the Python executable,
   `sys.prefix`, `sys.version`, the Python build, CPU flags, the
   CmdStan path, a failed `import numpyro`, the lock sha256, and the
   `solver/verify_tiny.py` output. The Dockerfile is documentation.
   It was not built and it is not the run path.
5. Paste User Rules back from the file you copied them out of.
6. Reopen the jaxs-knife clone and restore the remaining host skills,
   check the grade, and write the public tables.

The skill folder that Cursor attaches is the inner skill directory, not
the repository root. Do not clone the public repository as a solver
workspace.

The launch text is the one sentence in item 7, the same for every arm.
The only reply to a solver question is the sentence in that item.
Do not keep a second copy, and do not put either sentence in a solver
workspace.
