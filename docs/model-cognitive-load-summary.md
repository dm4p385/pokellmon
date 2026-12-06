# Why the base 4B model stalls: a cognitive-load summary

Written 2026-11-30 for another agent. Read-only context; no code changes needed
to use it. Repo: `<repo>`.

## The question

The harness can now parse tools and plans, but the model still stalls in the
player's house. Is it failing to read the text, drowning in information, or is
a base 4B model simply too small for this task?

## The evidence

Three 0.9 runs, bedroom start, model-card sampling, 400 calls / 900 steps /
1200 s / 400K tokens.

| Run | Steps | Calls | Planners | Valid | Tool errors | Final | Stop |
|---|---:|---:|---:|---:|---:|---|---|
| `qwen_target_seed1` (pre-fix) | 271 | 237 | 65 | 0.9536 | 57.8% | Pallet Town `(10,9)` | tokens |
| `qwen_target_fix_seed1` | 292 | 140 | 70 | 0.9714 | 34.3% | House 1F `(12,8)` | wall |
| `qwen_target_fix2_seed1` | 235 | 126 | 60 | **0.9841** | **17.5%** | House 2F `(1,2)` | wall |

Across all three: **0 planner rejections** in the 0.9 `set_target` contract.
Tool syntax is solved. The failures are target selection, not formatting.

The latest run's target mix:

```
D1 (stairs)          55 rows
S1/S2/S3 (signs)     46 rows
Player's house 1F    14 rows
Pallet Town           9 rows
```

Map transitions bounce 1F↔2F for most of the run. It reached Pallet Town at
steps 130, 165 and 170, then returned inside each time. Final: House 2F.

Earlier evidence:

- 0.7 seeds: C1/C2, 34–42% tool errors, two-tile loops.
- 0.8 seed: C1, killed, 57.8% tool errors; planner JSON rejections.
- Ghost NPC (static map object at `(10,8)`) fixed in `24b53f3`; tool errors
  dropped sharply after that.
- Repeated-talk guard, NPC identity (`MOM` from game text), warp settle and
  target-failure counting are in `4939a83` / `629d385`.

## What the model can do

- 98.4% valid executor calls; 0 planner rejections.
- Reads signs, dialogue, labels and the map.
- Uses `walk_to`, `go_to`, `talk_to`, stairs and warps.
- Retries after errors and changes calls.
- Uses the game-sourced NPC identity (`N3 MOM`) once it is shown.

So the **interface** is not the problem.

## The three causes

### 1. The prompt instructs checklist completion

The planner prompt says:

> "Choose the target from what the CHECKLIST shows. Prefer an unchecked point,
> or a target that moves the run forward."

That is a direct instruction to pick local unchecked points. The model follows
it: D1, signs, the 1F place. This is a prompt design bug, not a 4B limit.

### 2. Abstract targets have no action mapping

`TARGET: EN · area (6,3)` is harder to act on than `D1 door (6,7)`. The only
example in the executor prompt is `walk_to(12, 27)`. When the target is an
abstract area, the model falls back to a concrete tile/door. It once had
`TARGET: EN` and chose `walk_to(6, 7)` — the house door — instead of
`go_to("EN")`.

### 3. The policy is local

Even with a correct target, the model picks the most concrete/salient local
option. It does not do internal search or maintain a goal → subgoal → door
hierarchy. That is where 4B capacity matters: it can hold the interface, not a
multi-step plan under abstraction.

## Is it text reading? No

It reads the text and uses it. The mom failure was not decoding "MOM" or
"nothing new"; it was not prioritizing that fact until the harness refused the
target. The same with "same reply last 2 times". The model can read the hint;
it does not act on meta-facts that conflict with its local prior.

## Is it information overload? Not in tokens; yes in salience

Prompts are ~1,200–1,300 tokens against an 8K window. That is not raw overload.
The load is the number of simultaneous constraints:

- goal (badge), current target, map geometry, CHECKLIST status, target history,
  tool semantics, recent errors, dialogue state.

The target is one line among a map, a checklist and history. The concrete map
and CHECKLIST win attention. There is also a **conflict**: "reach the TARGET"
vs "prefer an unchecked point". A small model resolves toward the concrete,
local instruction.

## Is 4B too small?

- For the **interface**: no. 98% valid calls, 0 planner rejections, labels and
  text work.
- For **zero-shot hierarchical planning**: probably yes.

The current evidence is still confounded by fixable bugs: the "prefer
unchecked" instruction, the current-map place target, the abstract target with
no `go_to` example, and the done-target re-target loop.

## Fixes already in flight / recommended

1. **Current-map place target:** if `set_target` names the current map, mark it
   done immediately; never leave it open.
2. **Already-done point refusal:** refuse a door/sign/NPC/area already done in
   this map visit. Fact-based refusal, not a progress judgment.
3. **Planner prompt:** replace "prefer an unchecked point" with a
   goal-directed rule: choose the target that best advances the goal; do not
   re-target a done point.
4. **Planner bench:** a House 1F case with the front door, stairs, signs and
   mom; compare old/new prompt and record the chosen target.
5. **Executor:** add a `go_to(label)` example with placeholders; use the
   offline executor bench on the exact `TARGET: EN` and `TARGET: Pallet Town`
   prompts. **No target-adherence refusal.**
6. **Do not add** a refusal that judges whether a call "advances" the target;
   that makes the harness choose. Keep only fact-based refusals.

## The decisive next test

Run one validation seed after fixes 1–3, same bedroom/sampling/caps.

- If the planner now chooses the **front door / Pallet Town** and the stair
  loop disappears, the failure was prompt/harness design.
- If it still chooses D1/signs with a goal-directed prompt, the base 4B
  model's planning is the limit. Then:
  - SFT on target-selection and executor traces (the planned path), or
  - a stronger planner (DeepSeek) as a diagnostic to separate planning from
    execution, or
  - a higher-level action space (`go_to`, `explore`, `leave_map`) so the model
    chooses an intent, not a tile.

## Bottom line

It can read, it can act, it can follow labels. It cannot yet rank the goal
above the nearest concrete point under a dense, conflicting prompt. Part of
that is our prompt/harness; part is the base 4B model. Fix the prompt/harness
conflicts, run the validation, then decide between SFT and a stronger planner.
