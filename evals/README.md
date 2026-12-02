# Evals

```bash
python -m pytest
```

- `unit/`: fast tests of the skill's scripts on constructed traces, plus
  checks that the benchmark prompts do not name the skill.
- `smoke/`: live NUTS. CmdStanPy and BlackJAX sample the same mini-normal
  data, and both must recover the known generating values inside a 94%
  HDI. If CmdStan is missing, the smoke installs 2.39.0. JAX and BlackJAX
  are required dependencies.
- `packs/`: the fourteen benchmark tasks. Each folder holds `prompt.md`
  and its dataset (`data.csv`, or `data.npz` for the two BlackJAX tasks;
  `G1` also has `new.csv`).
- `results/`: scores for the skill-absent vs. skill-attached run. See
  [`results/README.md`](results/README.md) and
  [`results/on_off.json`](results/on_off.json).

## Inspection gallery

After a live smoke run:

```bash
python evals/smoke/live_nuts.py
```

Open `evals/smoke/artifacts/index.html`. Plots are for inspection; ratings
are computed by `diagnose_model` / `check_diagnostics`. The gallery is
gitignored.
