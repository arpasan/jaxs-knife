# jaxs-knife

Agent Skill for a Gelman-Vehtari Bayesian workflow on Stan and JAX.
ArviZ `InferenceData` is the shared posterior object.

## Layout

- `jaxs-knife/`: the skill (`SKILL.md`, `references/`, `scripts/`)
- `evals/`: unit tests, live NUTS smoke tests, benchmark packs, and results; not shipped inside the skill folder
- `docs/`: wordmark (name and artwork are not MIT; see `TRADEMARKS.md`)

Do not copy eval prompts or datasets into `SKILL.md` or into an agent
working directory.

## Conventions

- Scripts consume InferenceData. Qualitative ratings come from JSON.
- Public Python functions: full type hints; optional injected `logger`;
  no prints in library code.
- Do not treat BridgeStan host-callbacks as a JIT/GPU Stan path.
- Do not transpile Stan to XLA.
- Plain punctuation: no en or em dashes in text or code.

## Stack

CmdStan 2.39, CmdStanPy 1.3, BridgeStan 2.9 (nutpie may fetch 2.8),
nutpie 0.16.11, BlackJAX 1.6.2, ArviZ current.
