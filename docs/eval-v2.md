# Decision eval v2: rules, fixed before any arm runs

Written 2026-12-07, before any model was scored on v2. Change these rules only
with a dated note below saying why, and rescore every arm.

## What it measures

Can a planner pick a good target from a real game moment, judged by what the
game does next, not by a rubric written by hand? Also, how much of a model's
score comes from remembering FireRed (plain vs masked vs mirrored).

## Points

- **States** come from logged runs: every planner call is replayed and saved
  (`spike/outcome_table.py snapshot`). Sources: Qwen3.5-9B runs v027-v031 and
  DeepSeek runs v030/v031, including three new-game runs (2026-12-06).
- **Dedupe:** states with the same map, flags, party size, items, number of
  maps visited and label set are one state (`spike/table_report.py`).
- **Split:** `seen` = Pallet Town, Oak's lab, Rival's house, Player's house
  1F/2F. Everything else (Route 1, Viridian and its buildings, Route 22) is
  `held_out`.
- **Never train on a v2 state.** Training data comes from other runs.

## Answer key

1. Every CHECKLIST label is forced from the state and carried out by a
   scripted executor (yes to offers, no to nicknames, strongest move).
2. It is then followed by up to 3 more planner calls, each taking the label
   whose one-step rollout ranks highest (ties: most new tiles). The path stops
   early at a checkpoint, a blackout or a refusal. This greedy follow-up makes
   each value a lower bound.
3. Each path is scored by the best rung it reaches on the ladder:

   | Score | What happened |
   |---|---|
   | 5 | new checkpoint (C3 Oak's lab ... C9 Viridian Centre, `docs/milestones.md`) |
   | 4 | new party member or item |
   | 3 | a map not visited before |
   | 2 | new clue (dialogue or sign text not seen before) |
   | 1 | new tiles seen |
   | 0 | nothing |
   | -1 | blacked out |
   | -2 | the harness refused the target |

4. Three RNG draws per label (0, 19 and 53 idle frames before acting; the first
   three states keyed used five draws: 0, 7, 19, 31, 53). A label's value is
   the mean.
5. **Acceptable** labels: value within 1.0 of the best label's value, and not
   refused. A state where every allowed label is acceptable is dropped.

## Variants

Each point is rendered three ways on the current harness (not the logged
prompt, so the only difference between variants is the mask):

- `plain`: unmasked.
- `masked`: FireRed names renamed, D/N/S labels renumbered (seed 1).
- `mirrored`: masked with seed 2 and flipped east-west.

A masked reply's first `set_target` label is mapped back to the real label
before scoring. Known leaks the mask cannot hide: move names, famous lines,
the word Pokemon, map layouts (`src/pokellmon/mask.py`, `spike/mask_check.py`).

## Scoring

- Correct = the reply's first `set_target` label is acceptable. No parse =
  wrong. A provider error (no route, transport timeout) is not an answer: it
  is retried and never scored. Thinking replies cut off before `</think>` = wrong.
- Also recorded: regret = best value minus the chosen label's value.
- Reported per distinct state (mean over samples), split into seen and
  held out, per variant. Report n beside every number; with about 100 points
  a score is good to roughly ±10 points, held out alone to roughly ±15.

## Arms

- Logged picks of the runs that produced each state (free reference).
- DeepSeek v4.1 Flash via opencode (free).
- Qwen3.5-9B thinking off and thinking on (Modal; ask before spending).

## Known weaknesses

- The greedy follow-up chases text and tiles; it can undervalue a label whose
  payoff needs a sensible follow-up. A frontier-played follow-up on contested
  states is the proposed check (not yet run).
- In towns with many doors (Viridian) nearly every label reaches a new map,
  so those states separate labels poorly or get dropped.
- Ranks 2-5 are proxies chosen by us; only rank 5 is a pre-registered
  milestone.

## Changes

- 2026-12-07: tolerance 0.5 -> 1.0, after 26 DeepSeek replies (masked and
  mirrored only, no totals looked at). At Route 1 step 294 walking west scored
  3.33 and north 2.67 only because one greedy follow-up happened to talk to
  the Potion man; with three draws one lucky draw moves a mean by 0.67 per
  rung gap, so 0.5 was tighter than the noise. The report now recomputes
  correctness from the key, so earlier replies are rescored, not rerun.
- 2026-12-07: provider errors were being scored as wrong answers (54 of 532
  DeepSeek calls: "model unavailable" or transport timeouts), which pulled
  held-out plain below random. They are now retried and excluded.
