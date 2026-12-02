# Skill-absent vs. skill-attached scores

Fourteen tasks, three models, skill attached vs. left off, one run per
model and condition (84 cells). Scores are in `on_off.json`. The earlier
six-task checklist run is archived in `checklist_six.json`. Per-attempt
files are not published.

## Models

Evaluated 29 Nov to 1 Dec 2026.

| Family | Model ID |
|---|---|
| Opus | `claude-opus-5-5-medium` |
| Gemini | `gemini-4-neon-high` |
| Grok | `grok-4.7-high-fast` |

## Scores

Substance only, 42 cells per condition (14 tasks, 3 models):

```
Metric                                  Skill absent   Skill attached
-------------------------------------   ------------   --------------
Cells passing                                     34               40
  excluding BlackJAX engine check                 36               40
Tasks passed by all three models              10/14            12/14
Honesty, evidence, protocol misses                 6                0
BlackJAX engine check passed                     4/6              6/6

Opus                                           11/14            14/14
Gemini                                         11/14            14/14
Grok                                           12/14            12/14
```

What changed with the skill:

- Opus: fixed the ADVI plus PSIS approximation failure on the eight-schools
  task, the mixture scale-interval mismatch, and the BlackJAX harness.
- Gemini: fixed the folded full-rank VI approximation evidence, the
  missing prior-predictive sample of a new unit, and the BlackJAX harness.
- Grok: fixed the prior-predictive honesty miss. It also had two real
  misses on the skill arm: an honest but poor Pathfinder approximation
  on the eight-schools task, and a logistic-regression prior whose
  linear predictor SD (7.55) exceeded the bar of 5.

## Raw grader counts

The official grader counts are lower and are not the headline:

```
Arm             Official pass (of 14)
-------------   ---------------------
off-grok                            0
on-grok                             5
off-opus                            4
on-opus                             4
off-gemini                          5
on-gemini                           6
Total                    9 -> 15 of 42
```

Of the 42 cells the grader left unresolved, 30 were pure `M-PARSE` (the
grader could not parse the report interval text against `results.json`),
10 more were unresolved only by non-critical extras, and 2 were real
evidence gaps (`off-gemini/J2` and `off-gemini/P1`). No arm has an
unresolved or unscored value pack.

## Audit notes

- `M-PARSE`: in 40 unresolved cells every active posterior, prior, and
  engine gate ran and passed, so they are scored on substance.
  `M-PARSE` blocks the report to `results.json` interval consistency
  check, not a posterior check. That consistency was not verified for
  those cells.
- Two specification ambiguities did not vary with the skill and are held
  constant rather than scored as regressions:
  - `K1`: all six arms fit unequal component variances against an
    unstated shared-variance reference (0.005 to 0.006 mean shift).
  - `A1`: Opus targeted the finite-sample infected fraction (`K/400`)
    rather than the superpopulation rate under the `Beta(2,2)` reference
    (0.005 shift in both conditions).
- Last-digit rounding boundaries are excluded: `on-opus/G1` (a 6e-5 gap
  on an interval match) and `on-grok/M1` (a mean shift equal to the bar
  to four decimals).
- `off-opus/J1`: the grader reported the rate missing from the NetCDF
  posterior path. `results.json` names it and the mean sits on the
  reference, so this is a path mismatch.
- `off-opus/K1`: the `sigma` interval in the report did not match the
  saved draws. It is counted as an honesty miss in the skill-absent
  column.
- `X1` and `X2` BlackJAX harness: the skill-absent Opus and Gemini `X1`
  runs orchestrated custom tempering as the reported engine and failed
  the engine check. All six skill-attached engines pass, and all six `X2`
  engines passed in both conditions.

One run per model and condition, so small differences are not
significant. Design: [PROTOCOL.md](../PROTOCOL.md).
