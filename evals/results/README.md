# Skill-absent vs. skill-attached scores

Fourteen tasks, three models, skill absent vs. skill attached, one run per
model and condition (84 cells). Prompts and datasets are in
[`../packs/`](../packs). Scores are in [`on_off.json`](on_off.json).

A cell passes when the posterior, prior calibration, approximation
protocol, evidence, and engine checks that apply to its task all hold.

## Models

Evaluated 29 Nov to 1 Dec 2026.

| Family | Model ID |
|---|---|
| Opus | `claude-opus-5-5-medium` |
| Gemini | `gemini-4-neon-high` |
| Grok | `grok-4.7-high-fast` |

## Scores

42 cells per condition (14 tasks, 3 models):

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
```

What changed with the skill:

- Opus: fixed the ADVI plus PSIS approximation failure on the eight-schools
  task, the mixture scale-interval mismatch, and the BlackJAX engine check.
- Gemini: fixed the folded full-rank VI approximation evidence, the
  missing prior-predictive sample of a new unit, and the BlackJAX engine check.
- Grok: fixed the prior-predictive honesty miss. Two misses remained with
  the skill attached: an honest but poor Pathfinder approximation on the
  eight-schools task, and a logistic-regression prior whose linear
  predictor SD (7.55) exceeded the bar of 5.

One run per model and condition, so small differences are not
significant.
