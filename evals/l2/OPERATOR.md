# Operator checklist

## Cycle 2 preflight — HOLD, not run-ready

This agent did not clear account settings, did not disable network, and
did not launch a model. A content freeze is not an isolation attestation.
Scientific validation is a separate hold: inactive or unvalidated gates
are not cleared by a green unit run. The parent resolves each line with
the CO before any arm starts.

1. Never open `github.com/arpasan/jaxs-knife` or this clone as a solver
   workspace. Six blank trees. Copy only `copy_to_agent` files. The on
   arm skill is a copy of the inner `jaxs-knife/` directory at the frozen
   tip, not a symlink and not the repository root. The solver image
   already has Python, cmdstanpy, CmdStan 2.39, PyMC, jax, jaxlib,
   blackjax, numpy, scipy, arviz, and h5netcdf, from
   `solver/requirements.lock`. NumPyro is not in that lock. Verify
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
   four runs, record the allowlist. If not, record web-on. The old six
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

Six workspaces times fourteen packs is 84 logical scored attempts inside
those six workspaces. It is not 84 cloud-agent launches. The six arms
are off Grok 4.7 (High Fast), off Opus 5.5 (Medium), off Gemini 4 Neon
(High), on Grok 4.7 (High Fast), on Opus 5.5 (Medium), and on Gemini 4
Neon (High). Do not add automatic infrastructure reruns.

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
   (sibling folder `~/.cursor/_hidden_for_eval`) until an on-solver
   puts **only** this skill folder back. That folder must be a copy
   of the skill, not a symlink into the jaxs-knife clone. The grader tree
   is a separate folder, not a sibling of the four arms.
3. Six solver windows, in order: off Grok 4.7 (High Fast), off Opus 5.5
   (Medium), off Gemini 4 Neon (High), on Grok 4.7 (High Fast), on Opus
   5.5 (Medium), on Gemini 4 Neon (High). Pick that model and that
   effort in the Cursor model menu. File → Open Folder on that sealed
   tree. New chat. Paste the prompt for that tree.
4. Score each arm with `python3 -m evals.l2.v2.score_arm <arm-folder> --sealed .local/cycle2-sealed-suite-v5`.
   That is the suite seal, and it is the driver's default. The driver
   reads that manifest, its oracles, and its file hashes.
   Do not grade by asking a chat to judge the reports.
5. Paste User Rules back from the file you copied them out of.
6. Reopen the jaxs-knife clone and restore the remaining host skills,
   check the grade, and write the public tables.

The skill folder that Cursor attaches is the inner skill directory, not
the repository root. Do not clone the public repository as a solver
workspace.

Exact launch text is not published. It is kept in the gitignored run
archive and in a second copy outside the working tree. Never copy it
into a solver workspace.
