# Implementation plan: single-target planner (0.9)

This is the implementation breakdown of `docs/handoff-planner-target.md`. The
source handoff is authoritative on behavior; this file only orders the work,
names the touch points and lists the decisions that must not be guessed. If the
two disagree, stop and ask.

## Scope and ground rules

- Apply the source handoff as **one change set**, bump `prompt_version` to
  `0.9-provisional`, run `spike/check_all.py`, write one agent-log entry.
- The user owns sampling settings, run plans and checkpoints. Do not change
  them. Do not start live seed runs as part of this task.
- Standing rules: buttons only; no ROM, saves, states or run logs in git; no
  secrets in prompts or reports; the harness may show, execute and refuse, but
  never chooses, ranks or recommends.
- Current baseline: `a82593d`, prompt `0.8-provisional`. The 0.8 planner format
  is being replaced. The killed `qwen_steer_seed1e` log is historical evidence,
  not a fair baseline; do not tune to it.

## What changes, what stays

**Replaced:** planner strategy/subgoals/plan, the check menu, `what_changed`,
`FAILED PLANS`, structured steps, step advance, `plan done`, the repeated-target
refusal, the POINTS block in the planner, and the 0.8 planner JSON shape.

**New:** `set_target(label, intent)`, target lifecycle, CHECKLIST, target
history, `target_blocked`, map-change ending, planner bench.

**Stays as built:** real-whiteout detection, un-muted stall triggers, the
20-decision loop/talk-repeat check, talk counts and loop line, state-drift
reporting, checkpoint scoring, the executor tool set.

**Parked:** refusing a talk/read target whose reply is unchanged twice. Do not
build it.

## Work packages

Implement in this order; commit as one coherent change set at the end.

### WP0 — Audit and compatibility map (read-only)

Inventory every consumer of the fields being removed: `strategy`, `subgoals`,
`plan`, plan steps, step advance, `plan done`, `what_changed`, `FAILED PLANS`,
`step_blocked`, POINTS. Check at least:

- `src/pokellmon/prompts.py`, `observation.py`, `output.py`, `plan.py`,
  `triggers.py`, `runner.py`, `liveview.py`
- `spike/prompt_check.py`, `runner_check.py`, `live_check.py`,
  `observation_check.py`, `llm_check.py`, `check_all.py`, `metrics_table.py`
- `spike/live_replay.py` and the dashboard (old logs contain planner plan
  fields; replay must not crash)
- manifests/stats: prompt version, planner metrics, checkpoint scoring

Deliverable: a short list of files to change, files to keep for backward
compatibility, and any consumer that would break. No code yet.

**Acceptance:** each removed field has a keeper (old-log reader or deletion)
and no live path still requires it.

### WP1 — Memory and data model

- `Target`: map identity, label, position (or object id), intent, set step,
  state (`open`, `done`, `expired`, `ended`, `blocked`), outcome, executor
  calls used.
- `TargetHistory`: last 8 targets, `label@map`, outcome, calls used.
- `ChecklistMemory` per map: talk count, first 60 chars of the last reply,
  `same reply last 2 times`, `nothing new since`, read count, door destination
  and entered flag, edge crossed, area reached. Fixed order by kind then
  position. Persist across visits, save and load.
- Constants: expiry 15 overworld decisions (40 for a place name), history 8,
  loop window 20 with up to 2 maps.

**Acceptance:** a recorded state survives save/load with the checklist and
history; a target is never confused between maps; constants are in the manifest.

### WP2 — Planner contract

- Parse one tool-call line: `set_target("<label or place>", "<intent>")`.
  Reuse the executor parser where possible.
- Intent: required, ≤120 chars, shown until the next target.
- Refusals: unknown label; blocked edge; place not allowed by the existing
  place-name rule; target failed or expired twice in this map visit; any reply
  still containing `<` or `>` in an argument. Group valid targets by kind in the
  error.
- One retry with the error; the harness never fills a field.
- Rewrite the planner prompt: local map, CHECKLIST, KNOWN, TEXT READ, trigger,
  current intent, TARGET HISTORY, and the reply format with placeholders only.
  Remove the old strategy/subgoal/plan/check-menu/JSON/FAILED PLANS blocks.
- No live labels in any example.

**Acceptance:** parser/refusal tests; prompt contains no removed blocks and no
live labels; first-reply schema errors return the named-field error.

### WP3 — Target lifecycle and triggers

- Done checks by kind: N talked, S read, D went through, X crossed, E stood on
  a frontier tile from when the target was set, place arrived.
- Expiry at 15 overworld decisions (40 place).
- Map change: label target ends; done if the change was through that door/edge,
  else `ended: left map`; place targets carry across maps.
- `target_blocked(reason)` replaces `step_blocked`.
- Triggers: `start`, `no target`, `target done`, `ended by map change`,
  `expired`, `target_blocked`, `stall`, `whiteout`. Remove `subgoal done`,
  `plan done`, `progress`.
- Event-only planner; no heartbeat.

**Acceptance:** lifecycle tests for every kind, expiry and map endings; trigger
list matches the handoff; no stale plan across a map change.

### WP4 — Observation, executor and live view

- Replace POINTS with CHECKLIST in both views; same labels/coordinates so
  `go_to`/`talk_to` keep working; show the status fields from WP1.
- Executor top line: `TARGET: ... · done when: ...` and `INTENT: ...`; remove
  CURRENT STEP/PLAN.
- Executor system prompt: “Your job is to reach the TARGET. Choose the tool call
  that gets you there.” Keep the full tool set.
- Kind errors name the right tool, e.g. `D1 is a door; talk_to takes N or S
  labels, go_to takes any label`.
- Live view: target, intent and target history replace subgoals and plan steps.
- Old logs: keep a read-only fallback so replay does not crash on plan fields.

**Acceptance:** observation/prompt checks; live view shows target/intent/history;
an old replay still opens.

### WP5 — Seed 1e fixes

- Kind error messages for every verb.
- No live labels in any prompt example.
- Target identity is map + label + object id/position.
- Movement loop allows up to 2 maps when neither is a first visit, so stairs
  count.
- Remove `at`/`explored` subgoal checks if nothing else uses them.

**Acceptance:** tests for the kind errors, placeholders, map identity and the
stairs loop.

### WP6 — Checks

Add to `spike/check_all.py`:
- `set_target` parsing and each refusal;
- done detection per kind, expiry, map-change endings;
- checklist on a recorded state with history, save/load, fixed order;
- executor view shows TARGET/INTENT and no plan blocks;
- kind error messages;
- movement loop on a 1F↔2F back-and-forth;
- `planner_bench.py` on one case against a stub policy.

Update `prompt_check`, `observation_check`, `runner_check`, `live_check` and any
hardcoded 0.8 strings they still assert.

**Acceptance:** `check_all` PASS on the change set.

### WP7 — `spike/planner_bench.py`

- Cases: recorded state + memory snapshot (checklist and target history). About
  8 overworld cases from bedroom, house 1F, Pallet Town, Oak's lab, Route 1 and
  Viridian; at least 3 with history from the seed logs (e.g. 1F after several
  mom talks).
- Sampling config is passed in; the script does not choose it.
- `N` samples per case; report first-reply validity, retries, median latency,
  targets chosen, share choosing an unchecked point, share repeating a
  done/failed/expired target.
- Run through the Kaggle run queue. Store reports next to the run logs, not in
  git if they contain prompts/state data.

**Acceptance:** one stub case in `check_all`; one real report produced.

### WP8 — Evidence

- One agent-log entry with the removed fields, new contract, check result and
  bench result.
- Bump prompt to `0.9-provisional`.
- Do not change sampling, run plans, checkpoints or the parked item.

## Dependencies

```
WP0 -> WP1 -> WP2 + WP3 (parallel) -> WP4 + WP5 -> WP6 -> WP7 -> WP8
```

The execution order is for sanity; the commit is one change set.

## Decisions to confirm before coding

These are ambiguous in the source; do not silently choose:

1. **One commit or staged commits?** The source says one change set. Confirm a
   single commit (recommended) versus a small series with one agent-log entry.
2. **Overworld decision counter:** exactly which rows count (non-auto, free
   situation, not battle/dialogue)? The expiry depends on it.
3. **Blocked-edge representation:** which checklist glyph/kind, and how
   `set_target` refuses it.
4. **Label vs place disambiguation:** case-insensitivity, and whether a place
   name equal to a label is possible.
5. **“Failed or expired twice in this map visit”:** is the counter per
   label+map, and does leaving and returning reset it?
6. **Map-change cause:** how to know the change was through the target door/edge
   when the executor used a raw `walk_to` rather than `go_to`.
7. **“Nothing new since”:** which flags/items/party fields are compared.
8. **“Same reply last 2 times”:** exact string equality or normalised?
9. **Place target on the current map:** done immediately, or refused?
10. **Old logs:** keep the plan/subgoal fallback in replay/live view, or drop
    old-plan rendering?

## Definition of done

Code, checks, prompt 0.9, planner bench, evidence and agent-log entry are
complete; `check_all` passes; no sampling/run/checkpoint changes; old logs still
replay. Live seed runs are the user’s next step, not this task.
