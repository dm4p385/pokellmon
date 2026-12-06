# Handoff: single-target planner and status checklist

For the implementing agent. Written 2026-11-20 after Claude and the user
reviewed seed 1e (`states/pilot/qwen_steer_seed1e.jsonl`) and redesigned the
planner from first principles. This replaces the planner parts of
`docs/handoff-planner-steering.md` (fix 6 planner format, fix 7 structured
steps). The other fixes from that handoff stay as built: real whiteouts only,
stall triggers never muted, the loop check, talk counts and the loop line,
drift reporting.

Standing rules from `docs/handoff-roadmap.md` apply. The harness rule holds:
the harness may show, execute and refuse; it never chooses, ranks or
recommends. Bump `prompt_version` to `0.9-provisional`. Apply all changes in
one change set, run `spike/check_all.py`, write one agent-log entry. The user
handles sampling settings, run plans and checkpoints; this handoff does not
change them.

**Parked, do not build:** refusing a talk or read target that gave the same
reply twice with nothing changed since.

## Why

- Steering works: in seed 1e the executor followed the current step exactly
  (18 `talk_to("D1")` calls on an impossible step).
- The rich plan format is beyond this model: 50 to 67% of planner replies
  rejected in the 0.7 runs, 12 of 15 timed calls retried in seed 1e, while the
  same model's executor tool calls are 95 to 99% valid.
- Labels exist only on the current map, so plan steps after the first point at
  things nobody has seen yet.
- The 0.8 reply-shape example was filled with live labels (`talk to D1`,
  `explore EE`) and the model copied it as its plan.

## 1. Planner reply: one target

The planner replies with one tool-call line, parsed by the executor's parser:

```
set_target("D2", "leave the house and look around outside")
```

- First argument: a label from the current `CHECKLIST` (any kind except a
  blocked edge), or a place name allowed by the existing place-name rule
  (visited, or named by an in-game source).
- Second argument: the intent, the model's own words, required, at most 120
  characters. It replaces the strategy field and is shown until the next
  target.
- Refuse, with the reason and the valid targets grouped by kind:
  - an unknown label, a blocked edge, or a place name the player does not know;
  - a target that has failed or expired twice in this map visit.
- Keep the one retry with the error. The harness never fills in a reply.

## 2. When a target is done

The done check comes from the target's kind. The model never writes one.

| Target | Done when |
|---|---|
| `N` person | talked to it |
| `S` sign | read it |
| `D` door or warp | went through it |
| `X<dir>` map edge | crossed it |
| `E<dir>` unexplored area | stood on a tile that was in that area's frontier when the target was set |
| place name | arrived on that map |

- **Expired:** not done within 15 executor overworld decisions (40 for a place
  name). Named constants, recorded in the manifest.
- **Map change:** a label target ends when the map changes. It is done if the
  change was through that door or edge, otherwise `ended: left map`. A place
  name target carries across maps.
- **Blocked:** the executor can call `target_blocked(reason)` (replaces
  `step_blocked`).

## 3. When the planner is called

`start`, no target, target done, target ended by a map change, target expired,
`target_blocked`, stall, whiteout. Remove the `subgoal done`, `plan done` and
`progress` triggers; the map-change trigger covers new maps.

## 4. Status checklist (replaces `POINTS` in both views)

Same labels and coordinates as `POINTS`, so `go_to` and `talk_to` keep working.
Each entry adds what the player has done there:

```
CHECKLIST  Player's house 1F
N1  person   (8,4)   talked 3x · last: "Right. All boys leave home some..." · same reply last 2 times · nothing new since
S1  sign     (6,1)   read 1x
D1  stairs   (10,2)  -> Player's house 2F (visited, 0 unchecked)
D2  door     (5,8)   not entered yet
EW  unexplored area west 4 tiles (1,3) · not reached
```

- `N`: talk count, the first 60 characters of the last reply, `same reply last
  2 times` when true, and `nothing new since` when no flag, item or party
  change has happened since the last talk.
- `S`: read count.
- `D`: the destination name only if visited or named by an in-game source,
  otherwise `not entered yet`. For a visited destination, the number of
  unchecked points there.
- `X<dir>`: crossed or not. Blocked-edge facts stay as they are.
- `E<dir>`: reached or not.
- "Unchecked" means a person not talked to, a sign not read, a door not
  entered, an edge not crossed, or an area not reached.
- Fixed order: kind, then position. Never sorted by status, no "next" marker,
  no hints.
- Stored per map in harness memory, kept across visits, save and load.

## 5. What each role sees

**Planner prompt.** Remove the strategy, subgoal and plan blocks, the check
menu, the `FAILED PLANS` block, the `what_changed` rules and the JSON shape
example. It shows:
- the local map, `CHECKLIST`, `KNOWN`, `TEXT READ`, the trigger;
- the current intent;
- `TARGET HISTORY`: the last 8 targets, each as `label@map`, the outcome
  (`done`, `expired`, `ended: left map`, `blocked: <reason>`, or `failed:` with
  the last tool error), and the executor calls used;
- the reply format with placeholders only: `set_target("<label or place>",
  "<intent>")`. Reject any reply that still contains `<` or `>` in an argument.

**Executor view.** Replace the `CURRENT STEP` and `PLAN` blocks with one line at
the top:

```
TARGET: D2 · door (5,8) · not entered yet · done when: you go through it
INTENT: leave the house and look around outside
```

System prompt: replace the current-step line with "Your job is to reach the
TARGET. Choose the tool call that gets you there." The executor keeps its full
tool set.

**Live view:** the goal panel shows the target, intent and target history in
place of subgoals and plan steps.

## 6. Fixes from seed 1e

- **Kind errors name the right tool:** `error: D1 is a door; talk_to takes N or
  S labels, go_to takes any label`. Same pattern for every verb and kind.
- **No live labels in any prompt example**, planner or executor. Examples use
  placeholders.
- **Targets are tied to their map:** store each target as map plus label plus
  object id or position, so `D1` on 2F is never confused with `D1` on 1F.
- **Movement loop across stairs:** the movement loop check allows up to 2 maps
  in the window when neither is a first visit, so a 1F to 2F back-and-forth
  counts.

## 7. Remove

Subgoals and subgoal checks in the planner, structured plan steps, step
advance, the `plan done` trigger, the strategy field (replaced by intent),
`what_changed`, the `FAILED PLANS` block and the repeated-target refusal from
0.8 (replaced by the failed-twice refusal in section 1). Delete code only if
nothing else uses it; checkpoint scoring is separate and stays.

## 8. Offline planner test

A planner-only script, `spike/planner_bench.py`, so planner prompts can be
iterated in minutes, not in live runs.

- Inputs: a list of cases. Each case is a recorded state plus a harness memory
  snapshot (checklist and target history). List `states/` and pick about 8
  overworld cases across the bedroom, house 1F, Pallet Town, Oak's lab, Route 1
  and Viridian where they exist. Include at least 3 cases with history taken
  from existing run logs, for example house 1F after Mom has been talked to
  several times (seed 1e or seed 3).
- Calls the server at the run's URL with the sampling config passed in; it does
  not choose sampling itself. N samples per case, N a flag.
- Report per case and overall: first-reply valid rate, retries, median
  latency, the targets chosen, share choosing an unchecked point, share
  repeating a done, failed or expired target.
- Runs through the Kaggle run queue. Store reports next to the run logs, not in
  git if they contain prompts with state data.

## Checks

Add to `spike/check_all.py`:
- `set_target` parsing and each refusal (unknown label, blocked edge, unknown
  place, failed twice, placeholder left in);
- done detection for each target kind, expiry, and map-change endings;
- the checklist on a recorded state with history, surviving save and load,
  fixed order;
- executor view shows `TARGET` and `INTENT`, no plan blocks;
- the kind error messages;
- the movement loop firing on a 1F to 2F back-and-forth;
- `planner_bench.py` runs on one case against a stub policy.
