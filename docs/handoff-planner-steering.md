# Handoff: planner steering, stall recovery and trigger fixes

For the implementing agent. Written 2026-11-18 after Claude reviewed
`docs/problem-planner-heartbeat.md` with the user. Read that file first, then
`STATUS.md` and `docs/handoff-roadmap.md` (standing rules).

Standing rules apply: buttons only, no ROM, saves, states or run logs in git,
never print or commit the ngrok token or API key, evidence for every claim,
`spike/check_all.py` at the end. The harness rule holds for every fix: the
harness may show, execute and refuse; it never chooses, ranks or recommends.

**Apply all fixes below in one change set**, then one agent-log entry, then the
runs in "After the fixes". Bump `prompt_version` to `0.8-provisional`. Do not
change the model, sampling settings, caps, start state or `game_clock=run`.

**Decision recorded:** no routine planner heartbeat. The planner is called on
events only. The fixes below make those events fire correctly and make the plan
steer the executor.

---

## 1. False whiteouts

`whiteout_from_call` (`triggers.py:105`) counts any unrequested entry into a
map named "Player's house" or "Pokemon Center" as a whiteout. Seed 2 got 20
from taking the stairs. Because whiteout is the highest-priority trigger, these
also beat stall triggers on the same step.

- Set a "party fainted" flag when a battle ends with a non-empty party whose
  members all have 0 HP. A whiteout is the next map change into a Pokemon
  Center or the player's house while that flag is set. Clear the flag after.
- An empty party (before the starter) can never whiteout.

**Check:** stairs 1F to 2F and back give no whiteout; a recorded or constructed
all-fainted battle followed by the warp gives exactly one.

## 2. Stall triggers are never muted

Today, after two stall replans with no progress, `StallTracker.stalled` is set
and `runner.py:670-671` drops every later stall trigger for the rest of the run.
The flag never clears. Seed 3 ran about 500 steps with stall detection off.

- Remove the mute. Every stall trigger reaches the planner.
- After a stall replan, clear the loop window (`decision_history` and the
  window for fix 3), so the next stall can fire only after a full fresh window
  under the new plan. No other cooldown, cap or backoff.
- A stall never ends the run.
- Keep `stalled` only as a recorded fact, not a control: count stalls and how
  many recovered (see Metrics).

**More information on each repeated stall.** Keep a list of failed plans since
the last progress event (new map, flag, item, party change, subgoal done).
Progress clears it. On a stall replan, the planner prompt gets a `FAILED PLANS`
block, oldest first, one entry per plan:

```
FAILED PLANS (since last progress)
1. steps: talk to Mom [N1]; go downstairs [D1] · ended by: stall (talk repeat N1 x3)
2. steps: go to [D1] · ended by: stall (moves: 2 tiles in 20 calls, 0 new)
```

**Refuse repeated targets.** On a stall replan, reject a plan whose step targets
are all targets of the last two failed plans. The error names those targets and
lists the current `POINTS` labels. The model still picks the new target.

**Check:** a test that fires three stalls with no progress gets three replans,
with `FAILED PLANS` growing to 2 entries; a progress event clears it.

## 3. Loop check (new stall condition)

A fixed rule computed by the harness after every executor decision. No model
call. It adds to the existing signature rule; either one fires a `stall`
trigger, and the trigger detail names which condition fired.

**Window:** the last 20 executor decisions in the overworld situation. Auto
dialogue rows and battle decisions are not counted.

**A. Movement loop.** Fires when, over the full window, all hold:
- at most 3 distinct player tiles, all on one map;
- no newly seen tiles;
- no first visit to any map;
- no change in flags, bag or party.

**B. Talk repeat.** Fires on the 3rd talk to the same `N` label when no flag or
item changed since the 1st talk and the last two conversations produced the same
text.

**Calibrate on existing logs before freezing.** Write an offline script that
replays the rule over `states/pilot/qwen_cd_seed1c.jsonl`, `_seed2`, `_seed3` and
the earlier pilot runs. For window 15, 20 and 30 and tile limit 2, 3 and 4,
report per run: when each condition fires, false alarms (fired, then progress
within 5 calls anyway), and visible loops it missed. Keep 20 and 3 unless the
report shows a clear reason to change. Freeze the values as named constants and
record them in the run manifest.

## 4. Facts in the observation

- **Talk history on NPCs.** In `POINTS`, each `N` entry shows how many times the
  player talked to it and the first 60 characters of the last thing it said:
  `N1  NPC  (8,4)  talked 12x · last: "Right. All boys leave home some..."`.
  Store it in harness memory so save and load keep it. Never-talked NPCs show
  nothing extra.
- **Loop line.** One executor line: `Last 20 calls: 2 tiles, 0 new tiles`. Same
  window rules as fix 3. Facts only, no advice text.
- **Occupied tiles.** `target is occupied` errors name the occupant:
  `error: (8,4) is occupied by N1`.
- Remove the executor system line that tells the model what to do when it
  returns to the same tiles (`prompts.py:22`, "change what you do..."). The loop
  line and stall replans replace it.

## 5. State drift while the model thinks

The observation is built before the call, frames step while the model thinks,
and the action runs on the state after. A warp can fire during thinking and the
tool then reports `warp did not fire`.

- At execution time, compare the current state to the observed one.
- **Map changed:** do not execute. Return
  `interrupted: map changed while thinking (now <map>)`. Not counted as a tool
  error or a failed step.
- **Same map, player moved:** execute from the current position (pathing only).
- **Occupied target:** record whether the occupant was on that tile in the
  observation the model saw.
- Log per step: observed map and position, executed map and position, frames
  stepped during thinking.
- Stats split tool errors into `model` and `drift`.
- Do not pause the game clock.

**Check:** a test that forces a warp during the policy wait gets the
`interrupted:` result and no tool error.

## 6. Planner replies that fail validation

47 of 68 planner calls in the three seeds needed the retry after a rejected
first reply, which doubles their latency (about 4 s to 8 s). The main reasons
were a missing `what_changed` on stall replans and `talked_to` checks with no
`arg`.

- Make a table of every rejection reason across the three seeds before
  changing anything, and put it in the log entry.
- The planner prompt shows the exact JSON shape for the current trigger. A
  stall replan's example includes `what_changed` and `FAILED PLANS` handling. A
  normal replan's example has no `what_changed`.
- The retry message names the missing or bad field and shows the expected shape
  for that field.
- The harness never fills a missing field for the model.
- Cut output length: at most 5 plan steps (now 10) and a shorter strategy cap
  (state the new cap). Structured steps (fix 7) replace free text.

**Targets:** first-reply acceptance at least 75%, median planner latency under
5 s.

## 7. The plan steers the executor

The executor is told the plan is "advice" (`prompts.py:20`), sees up to 10 steps
with no marker for the current one (`observation.py:186-189`), and gets free text
with no target. The planner's job is to give executable steps; the executor's
job is to turn the current step into tool calls.

**Structured steps.** Each plan step is:

```json
{"do": "talk to Mom", "target": "N1", "done": {"check": "talked_to", "arg": "N1"}}
```

- `target`: a current `POINTS` label. Required when the step is about a point;
  the validator rejects a step that names a point without one, and any label not
  in `POINTS`.
- `done` checks reuse the subgoal checks (`reach_new_map`, reach a named map,
  `talked_to`, item obtained, battle won) plus `at <label>` (standing on or next
  to it) and `explored <E label>` (reached a tile that was in that region's
  frontier when the plan was made).
- Every step needs a `done` check.

**Current step.** The harness tracks the current step and moves to the next when
its check is met (a game-state fact, like subgoal checks). The executor's view
shows it at the top, the rest below:

```
== CURRENT STEP 2/4 ==
talk to Mom · target N1 · done when: talked to N1
== PLAN ==
 1. [done] go downstairs (D1)
 2. [now] talk to Mom (N1)
 3. go out the front door (D2)
 4. explore north (EN)
```

- Executor system prompt: replace "The strategy, subgoals and plan are advice"
  with "Your job is the current step. Choose the tool call that carries it out."
  Strategy and `[advisory]` subgoals stay marked as advice.
- When the last step is done, fire a `plan done` planner trigger.
- If a step's target label leaves `POINTS` (the map changed), keep the step and
  show `target not visible`. A `step failed twice` or stall trigger handles it.

**`step_blocked(reason)` executor tool.** The executor calls it when it cannot do
the current step. It fires a `step blocked` planner trigger, and the reason goes
into the planner prompt. Add it to the tool set and the manifest.

**Live view:** the plan panel shows the current step and done steps (the panel
already has step chips).

## Checks

Add to `spike/check_all.py`, on recorded states where possible:
- fix 1 stairs and real whiteout cases;
- fix 2 three stalls with no progress, `FAILED PLANS` growth and reset, repeated
  target refusal;
- fix 3 both conditions firing on a constructed history, and not firing during
  a battle or auto dialogue;
- fix 4 talk count survives save and load; occupant named in the error;
- fix 5 forced warp during the wait;
- fix 6 a reply missing `what_changed` on a stall gets the named-field error;
- fix 7 validator cases (missing target, unknown label, missing `done`), step
  advance on each check kind, `plan done` and `step blocked` triggers.

## After the fixes

Rerun seeds 1, 2 and 3 with the same settings, start and caps as the 0.7 runs,
through the Kaggle run queue. Report one table with the 0.7 runs beside them:

- the metrics in the problem statement (steps, calls, unique tiles, top-two
  share, auto rows, checkpoints, final map);
- planner: calls, first-reply acceptance, median latency, rejection reasons;
- stalls: count by condition (signature, movement, talk), and recovered (progress
  within 30 executor calls) with calls to recovery;
- plan steering: adherence (share of executor calls whose target is the current
  step's target, or that shorten the path to it), steps completed, executor
  calls per completed step, `step_blocked` calls;
- tool errors split into `model` and `drift`, and `interrupted` counts;
- whiteout triggers (expected 0 unless a real whiteout happened).
