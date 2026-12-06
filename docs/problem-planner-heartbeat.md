# Problem statement: should the planner get a routine heartbeat?

Written 2026-11-18 for an independent reviewer. Read-only analysis; do not
change code, prompts or runs. Repo: `<repo>`.

## Context

Pokellmon is an emulator harness for Pokemon FireRed. A base Qwen3.5-4B plays
through a typed tool API (`walk_to`, `walk_to_map`, `go_to(label)`,
`talk_to(label)`, `explore(direction)`, `interact`, battle tools, `advance`,
`choose`). One call per decision.

A separate planner prompt is triggered on events and writes:
`strategy`, `subgoals` (hard checks plus advisory), and a short `plan`. The
executor sees the plan and chooses the concrete call. The planner is the same
4B model with a different prompt.

Current planner triggers (`src/pokellmon/triggers.py`): `start`, `stall`,
`step failed twice`, `progress`, `whiteout`, `subgoal done`. There is **no
routine heartbeat** and no loop-specific trigger.

## The observed problem

The model sometimes wanders without a clear objective, and the planner is not
asked to intervene because no event fires. Examples:

- Seed 1c: 34 unique tiles, top-two tile share 43.8% — it moves, but often
  between the same few tiles.
- Seed 2: top-two share 69.5%; it ping-pongs between House 1F and 2F and
  re-enters the house after reaching Pallet Town.
- Seed 3: **97.4%** of rows on two tiles `(8,3)` and `(8,2)`; 378 of 648 rows
  are auto dialogue from repeatedly talking to `N1` (mom). Only 2 `stall`
  triggers fired in 648 steps.

The `stall` trigger is signature-based (map, position, situation, party,
flags) and requires 4 repeats in the last 12 decisions. A two-tile loop
alternates signatures, and auto/dialogue rows are not decisions, so it can
slip through.

## Evidence from the three latest runs

Prompt `0.7-provisional`, model-card sampling (`temperature 0.7`, `top_p 0.8`,
`top_k 20`, `min_p 0`, `presence_penalty 1.5`, `repetition_penalty 1.0`),
seeds 1–3, start `states/bedroom.state`.

| | Seed 1c | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| Steps | 281 | 328 | 648 |
| Executor calls | 255 | 176 | 270 |
| Planner calls | 15 | **35** | 18 |
| Valid calls | 0.9922 | 0.9773 | 0.9481 |
| Tool errors | 36.1% | 42.1% | 34.1% |
| Checkpoints | C0→C1→C2 | C0→C1→C2 | C0→C1 |
| Final map | Pallet Town | House 1F | House 1F |
| Unique tiles | 34 | 16 | 9 |
| Top-two share | 43.8% | 69.5% | 97.4% |
| Auto/dialogue rows | 26 | 152 | 378 |
| Planner adopted/rejected | 7/8 | 21/14 | 6/12 |

Logs: `states/pilot/qwen_cd_seed1c.jsonl`, `..._seed2.jsonl`,
`..._seed3.jsonl`, with `_manifest.json` and `_stats.json` beside them.

Planner cost: ~6.7 s latency and ~1.4K tokens per call; executor latency is
~0.8 s. Seed 2’s 35 calls are 20% of its executor-call count, largely due to a
bug (below).

## Confounders and known bugs

1. **False `whiteout` triggers.** `whiteout_from_call` treats any unrequested
   entry into a map whose name contains “Player’s house” or “Pokemon Center”
   as a whiteout. Seed 2 got **20** such triggers just from taking the stairs
   between 1F and 2F; each fires the highest-priority planner trigger.
2. **State drift while thinking.** `_policy_call` steps emulator frames while
   the model thinks (`game_clock=run`). The observation is built before the
   call, and the action executes after the frames, so the action can run on a
   drifted state. A warp can fire during thinking; the tool reports “warp did
   not fire”, the next observation is the new map, and the model retries. The
   prompt’s map can therefore be one step behind the log row.
3. **Missing planner schema fields.** The 0.7 stall rule requires a non-empty
   `what_changed` on replans; 7/8/11 plans were rejected for omitting it. Nine
   plans were rejected for `talked_to` missing `arg`. None of the adopted plans
   used the new `target` label, even though the executor uses labels
   (`talk_to("N1")` 63 times in seed 3).
4. **NPC-tile targeting.** 34–48 calls per run report `target is occupied`
   (e.g., `(10,8)`, `(8,4)`) — the model walks onto an NPC instead of
   approaching and talking.
5. **Dialogue loop.** Seed 3 talks to `N1` 63 times; each conversation costs
   six auto `advance()` rows. The planner does not break the cycle.

## The decision to make

Should the harness add a **routine planner heartbeat**? The user’s concern is
that replanning every few steps would overwhelm the system with planner calls,
latency and tokens, especially because the planner is the same 4B model and
many revisions are rejected or repeat the previous plan.

If the answer is yes, what exact policy should it use? The options on the table:

- **A. No heartbeat.** Fix the concrete bugs first (whiteout, state drift,
  warp reporting, NPC targeting, planner schema fields), add a cheap loop line
  to the executor observation, and measure whether loops persist.
- **B. Heartbeat only after a long dry spell** (e.g., 40+ calls with no map or
  checkpoint change and no event trigger), one call, with a movement summary.
- **C. Model-initiated `replan()` tool.** The executor asks for a replan when
  it notices it is stuck; no timer.
- **D. Continuous replanning every step.** Expensive and redundant; listed for
  completeness.

A previously discussed tiered proposal: cheap loop detector + conditional
heartbeat (no planner call in the last 20 calls, no event in 10, loop score
bad) + cooldowns + a hard budget (~20 planner calls per 400 executor calls).
The user is not convinced of this.

## Constraints and rules

- Base model only; no model switch; no fine-tune in this step.
- The planner decides strategy/objective/POIs; the executor decides how. The
  harness may show, execute, refuse — it must not choose or recommend targets.
- No harness-computed `walk_to(x,y)` answers in the prompt.
- Live runs use the game clock (`game_clock=run`), so the state can move while
  the model thinks. That must not be “fixed” by pausing the clock without
  discussion.
- Each planner call costs ~6.7 s and ~1.4K tokens; the safety caps are 400
  executor calls, 900 steps, 1200 s, 400K tokens.

## What a good answer should contain

1. A position on whether a heartbeat is worth it at all for this model, given
   the evidence and the planner’s rejection rate.
2. If yes: the exact trigger condition, cooldown, deduplication and budget, and
   why those numbers.
3. What to fix or measure first to decide, including whether the whiteout,
   state-drift and schema issues change the answer.
4. Any better alternative that was missed (action-space change, planner
   authority, loop line, stronger planner diagnostic, etc.).
5. A short recommendation, not a restatement of the options.

## Files worth reading

- `src/pokellmon/triggers.py` — stall/whiteout logic, priority.
- `src/pokellmon/runner.py` — `_policy_call`, observation order, idle frames,
  budget caps, planner suppression.
- `src/pokellmon/prompts.py` — executor and planner prompts, schema example.
- `src/pokellmon/output.py` — planner validation and rejection strings.
- `docs/base-qwen-analysis.md` — the earlier run analysis and design context.
- `docs/handoff-harness-v05.md` — the 0.5/0.6/0.7 harness changes and rules.
- `states/pilot/qwen_cd_seed*/` — the three runs’ logs, manifests and stats.
