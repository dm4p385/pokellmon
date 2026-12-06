# Handoff A2: continuity, objective, clean clues, grounding, executor shrink

For the implementing agent. One change set, one commit, prompt
`0.10-provisional`. **No live model runs in this change set.** The gate is
`spike/check_all.py`, the door checks, and the new checks below.

Baseline: `516c186` (prompt `0.9-provisional`, Step 1 green). Preserve the Step 1
fixes and the 0.9 target lifecycle unless this handoff explicitly replaces a
piece. Old run logs must still replay through the read-only fallback.

The live 9B run (`qwen35_9b_step1_seed1`) is a separate diagnostic. Do not stop
it, restart it, edit files under it, or start another live run. Do this work in a
separate worktree if the live run is still using the main checkout.

## Decision: D uses the strict rule

No hidden list of game proper nouns. A capitalized name in the objective is
allowed only if it appears in:

- a CLUES entry,
- a TEXT READ / sign line,
- the name of a visited map (KNOWN: Visited), or
- the current map name.

A small allowlist covers common words that are not names: `GYM`, `POKEMON`,
`POKéMON`, `CENTER`, `MART`, `PROFESSOR`, `PROF`, `MR`, `MRS`, `MS`, `NURSE`,
`OFFICER`, `TRAINER`, `BADGE`, `LEAGUE`, `CITY`, `TOWN`, `ISLAND`, `FOREST`,
`CAVE`, `MOUNTAIN`, `SEA`. Do **not** allowlist `ROUTE` or any place name.

The check is refusal-only. It never suggests a replacement, never confirms that a
name is real, and never uses `MAPS` or pret names. A made-up name and a real
unseen name get the same refusal.

## Ground rules

- Buttons only. The harness may show, execute and refuse; it never chooses, ranks
  or suggests.
- Do not add "next", "unchecked" or ranking text.
- Do not write or suggest an objective.
- Do not judge whether an objective makes sense given its clue.
- Do not show NPC names the screen never displayed.
- Do not show where a door leads before the player has gone through it.
- No ROM, saves, states or run logs in git. No secrets in prompts or reports.
- Bump `PROMPT_VERSION` to `0.10-provisional`; update every check that asserts
  0.9.

## A. Continuity across maps

### A1 — Stable labels

Current `world._label(key, token, prefix)` already keys NPCs on
`npc:<local_id>`, but the visible number is a first-sight counter and labels can
be retired when an object is merely off-screen. Make the identity stable across
visits and independent of list order:

- NPC label key: `(map, "npc", local_id)`; display `N<local_id>` when local_id is
  present, else `N<index>`. The number is an ID, not a rank.
- Sign label key: `(map, "sign", sign index or tile)`; display `S<n>` stable for
  that sign.
- Door label key: `(map, "door", warp tile)`; display `D<n>` stable for that
  warp.
- Do not renumber a label because the object list order changed or the NPC is
  temporarily off-screen. A label is retired only when the object is gone from
  the map's object list, not when it is invisible.
- The label remains a number only: no name, role or dialogue.

Test: load a recorded map, capture labels, shuffle/permute `object_events`, reload,
assert the same NPC labels. Re-enter the map and assert the same labels.

### A2 — History under the source map

A target is recorded under the map where it was **set**, not the map where it
finished. Add `source_map_key` and `source_map_name` to `Target` at creation.
`TargetHistory.add` uses them:

```
D2@Player's house 1F · done · 2 calls
```

not `D2@Pallet Town`. For old logs without the field, fall back to the finish map
so replay does not crash.

### A3 — Arrival marker

Remember the warp the player just used: source map, destination map, the door
label on the destination map, and the step. On the destination map's CHECKLIST,
annotate only that door:

```
D1  door  (6,7)  -> Player's house 1F  · you came out of here
```

No "inside: all checked", no counts, no ranking. The marker is factual: the
player saw the door and came out of it. Clear/replace it on the next map change.
Persist it in memory across save/load.

Test: walk through D1, assert the marker is on the matching door on the new map,
and not on any other door. Leave the map and assert the marker moved.

### A4 — Trail line

Record the player's own last 5 map changes: from map, to map, via label or edge.
Render one line in both planner and executor views:

```
Trail: Player's house 2F --D1--> 1F --D2--> Pallet Town (now)
```

The `via` is the door/edge label the player used. No hidden destinations and no
suggestions. Persist across save/load.

Test: a 3-map walk produces the exact trail; the oldest entry drops after 5.

## B. Persistent objective

### B1 — Data model

Add an `Objective` record:

- `text` — the planner's words, stored verbatim, max 200 characters;
- `clue_id` — optional, must exist in CLUES;
- `set_step`, `trigger`, `source_map`;
- `to_dict` / `from_dict`; save/load with the runner memory.

The object is shown at the top of the planner and executor views on every map
until the planner replaces it. The harness never edits it. Remove `intent` from
the new target contract; the objective is the why. Keep reading old logs' intent
via the replay fallback only.

### B2 — Planner contract

The planner reply is one or two lines, in this order:

```
set_objective("<text>", clue="C3")   # optional, only when a reconsider trigger fired
set_target("<label>")                # always required
```

- `set_target` takes exactly one argument. If the model passes intent as a second
  argument, refuse: `error: set_target takes one argument; the objective is set
  separately`.
- `set_objective` takes one or two arguments: the text, and an optional
  `clue="C<n>"` keyword. No other arguments.
- If `set_objective` appears when no reconsider trigger fired, refuse:
  `error: the objective can only change after a new clue, a new map, a flag,
  item or party change, or 3 targets without progress`.
- If the reply has two calls, the first must be `set_objective` and the second
  `set_target`. If it has one, it must be `set_target`.
- One repair retry with the named error, same as 0.9. The harness never fills a
  field.

The planner prompt must show:

```
OBJECTIVE: <text>            (or "none yet")
OBJECTIVE TRIGGER: <reason>  (only when reconsider is allowed)
```

and the two-line reply format. The target line no longer has an intent.

### B3 — Reconsider triggers

The planner is asked to reconsider the objective only when one of these factual
events occurred:

- a new clue was added;
- a map was visited for the first time;
- a flag, item or party member changed since the objective was set;
- 3 targets in a row finished (done, blocked, expired or ended) with no progress.

Progress for the last counter means any of: a new tile, a new map, a new clue, a
checkpoint, or a flag/item/party change. Reset the counter on progress. N = 3.

The trigger reason is shown to the planner. The planner may omit
`set_objective` and keep the current objective; it must still set a target. A
`set_objective` without a trigger is refused.

### B4 — Rendering and history

- Planner and executor top: `OBJECTIVE: ...`.
- Executor: `TARGET: ...` plus the objective; no `INTENT:` line.
- Target history: `label@source_map · outcome · calls`; no intent.
- Live view and dashboard: show the objective instead of the target intent.
- Log `objective_history` (text, clue, step, trigger) for evidence; do not show
  the history in the prompt.

## C. Clean clues

### C1 — Capture only fully printed text

The journal must read the text box only when the game is waiting for A after the
text has fully printed. A partially typed page, a screen fade, or a map
transition is not a clue. Find the text-printer/wait state in the game RAM; if
the existing `state["text"]` is set while the printer is still running, add the
missing flag and test it.

Acceptance: a multi-page NPC line yields no partial fragments and no duplicate
half-lines.

### C2 — Join one conversation

Assign a `conversation_id` when a dialogue starts (the interaction that opened
it: `person N1`, `sign S2`, or a scripted source). Append each fully printed page
to that conversation until the dialogue ends. Store **one** clue per
conversation, with the pages joined by a space or newline. Do not store each page
as a separate clue.

### C3 — Deduplicate and count

If the joined text is identical to an existing clue (after whitespace
normalisation), do not add a new clue: bump that clue's `seen` count. Keep the
original clue ID. Show `(seen Nx)` only when N > 1; it is a factual repetition
marker, not a ranking.

### C4 — Speaker attribution

The speaker is what the player interacted with to start the conversation:

- `person N1` for an NPC;
- `sign S2` for a sign;
- `no speaker` for text that appeared without an interaction (cutscene, the
  player's own thoughts).

Include the map in brackets: `C3 [Player's house 1F] person N1: "..."`.

If the on-screen text itself starts with `MOM:`, keep that text inside the
quotes. Never use a name from `MAPS`, pret, or game data that the screen did not
show. The label is a number; the speaker is `person N1`, not "Mom".

### C5 — IDs and persistence

Clue IDs are assigned once and never renumbered by dedupe. The CLUES block shows
`C<n> [map] source: "text"`. The clue list survives save/load, including the
`seen` count and speaker.

## D. Grounding check (refuse only)

Add `validate_objective(text, *, clues, texts, visited_maps, allowlist) ->
error | None` in `output.py` or a new `grounding.py`.

### D1 — Allowed text

Build the allowed corpus from:

- every CLUES entry's text;
- every TEXT READ / journal line;
- every visited map name from KNOWN;
- the current map name.

Normalise case, whitespace and accents. Do not use `MAPS` or any pret names.

### D2 — Name extraction

- Tokenise words, keeping internal apostrophes/hyphens.
- Do **not** skip a token just because it is first in the objective. Skip a
  capitalized token only when it is in a small sentence-initial common-word
  list: `Find, Go, Talk, Explore, Head, Reach, Enter, Leave, Get, Read, Meet,
  Travel, Receive, Use, Check, Return, Walk, Move, Look, Ask, Buy, Heal, Catch,
  Train, Defeat, Cross, Follow, Visit, Search, Investigate, Try, Make, Start,
  Begin, Continue, Open, Deliver, Give, Take, Bring, Speak, Interact, Approach`.
  This list is verbs/adverbs, not names.
- A candidate is any other token that starts with an uppercase letter and is not
  in the allowlist. `CERULEAN CITY` as the whole objective still checks
  `CERULEAN` and must be refused if unseen.
- Combine consecutive candidates into a phrase (`CERULEAN CITY`, `PROFESSOR
  OAK`). Check the phrase first; if it is not in the corpus, check its tokens.
  A token passes only if it is in the corpus or the allowlist.
- All-caps words are candidates too; the allowlist is case-insensitive.

### D3 — Refusal

If a candidate/phrase fails, return exactly:

```
error: "<the model's own phrase>" has not appeared in anything you have read or visited
```

Do not add a suggestion, do not name a real place, do not confirm the name is
real. The objective is not stored. The planner may retry once; the same strict
check applies.

### D4 — Tests

- `Find Professor Oak` with C5 present → pass.
- `Go to Cerulean City` with no Cerulean in clues/visited → refuse.
- `Cerulean City` as the whole objective, unseen → refuse. The first word is
  not exempt.
- `Go to Pewter City` unseen → refuse, same shape as a made-up name.
- `Explore` → pass.
- `Talk to the woman` → pass.
- `GYM`, `POKéMON`, `CENTER`, `MART` → pass via allowlist.
- `MOM` with C4 → pass; `MOM` without C4 → refuse.
- `AAAAAAA` (player name) with a clue that shows it → pass; otherwise refuse.
- A cited clue ID that does not exist → refuse before the name check.

## E. Executor shrink (A2)

### E1 — Harness executes the target

When the situation is `free` and a target is open, the harness executes the
target directly with the same tool code the executor would have called:

| Target kind | Harness call |
|---|---|
| `npc` / `sign` | `talk_to(label)` (walk, face, press A) |
| `door` / `exit` | `go_to(label)` (walk to the warp/edge) |
| `region` | `explore(direction)` from the `E<dir>` label |
| `place` | current-map only; if it is the current map, done immediately |

The harness uses the same `tools.*` functions, so every action still goes through
button presses. The harness does not choose a target; it only executes the one
the planner set. If the execution fails twice, finish the target with
`blocked: <error>` and send a `target_blocked` trigger to the planner.

**Place targets must be on the current map.** A place name that is a visited map
other than the current map is refused at `set_target` time:
`error: a place target must be on the current map; target the door or edge that
leads there`. This is required because the harness executor cannot path across
maps. Cross-map travel is a door/exit target.

### E2 — When the model executor runs

The model executor (`policy.act`) is called only when:

- the situation is `dialogue`, `battle`, `choice`, `menu`, or another non-free
  situation; or
- there is no target and the planner must be asked (planner call, not executor).

It is **not** called for free-movement target execution, and not after a failed
target execution (that goes back to the planner). The AUTO dialogue/battle text
advance stays as it is.

The model executor's free tool set is removed: `go_to`, `walk_to`,
`walk_to_map`, `talk_to`, `explore`, `interact`, `face`, `target_blocked` are
harness-only. The model executor keeps the situation tools (`advance`, `fight`,
`switch`, `use_item`, `run`, `choose`, `close_menu`). The harness executor uses
the free tools internally.

### E3 — Metrics

Keep separate counters:

- `planner_calls`, `planner_tokens`;
- `executor_model_calls`, `executor_tokens`;
- `harness_exec_calls`, `harness_exec_errors`;
- `model_calls` = planner + executor model calls only.

Do not count a harness execution as a model call. The `tool_error_rate` should be
reported for the model calls; add `harness_error_rate` separately. The run log
rows should mark `auto` harness calls and `model` calls distinctly.

### E4 — Target lifecycle

- The target's `intent` is gone; the objective is the why.
- The target's `source_map` is the map where it was set (A2).
- A region target whose direction has a walkable map exit must **not** be marked
  done by "nothing unseen". End it on the map change or a wall. Evidence: the
  9B run's `EN` at Pallet Town was marked done at the north edge, the executor
  then went back into the house, and the lab loop began. The harness executor's
  `explore(direction)` must actually cross the edge.
- Label targets end on map change (0.9 behavior) unless the change was through
  that door/edge (done).
- Place targets are current-map only; they do not carry across maps.
- `refuse_done_targets` stays on; fix it so place targets cannot be re-created
  after they are done. The 0.9 loop (`Oak's lab` re-targeted with 0 calls) must be
  impossible.

## F. Harness bug fixes (correctness only)

1. **Fake doors.** `world.points()` lists only warps whose tile behaviour is a
   working door, stairs or mat. Verify the Step 1 filter and add the door gate:
   every listed door in the house and Pallet Town fires when walked through.
2. **False dialogue on arrival.** Detect `dialogue` only when a text box is open
   and waiting; a screen fade or map transition is not dialogue. No `advance`
   offered on arrival. Add a recorded map-transition test.
3. **Accidental warp.** Pathing never routes through a warp tile unless that warp
   is the target. Add a test: a path passing next to a door does not enter it; a
   path to the door does.
4. **Counter talk.** `talk_to` also tries across counter tiles, as the game
   allows. Add a recorded mart-counter test.

## Anti-cheat audit

| Fix | Information | Choice | Input |
|---|---|---|---|
| A1 stable labels | Map + object ID, number only | Fixed order, no ranking | Labels only; execution still buttons |
| A2 source map | The harness's own log | Bookkeeping only | No change |
| A3 arrival marker | The door the player used | No counts, no ranking | No change |
| A4 trail | The player's own map changes | No suggestion | No change |
| B objective | The model's own words; triggers are facts | Model writes; harness stores/shows | Target execution still buttons |
| C clues | Fully printed on-screen text; speaker is the interaction | Dedupe only; no ranking | No new input |
| D grounding | Only seen clues/text/visited maps; no hidden list | Refusal only | No new input |
| E executor | Target from the model; harness executes | Model picks target; harness maps kind to tool deterministically | Same button-press tools |
| F bugs | Correctness only | None | None |

## Work packages

0. **WP0 — Audit (read-only).** Inventory every consumer of `intent`,
   `TargetHistory`, `render_planner`, `TOOL_SETS["free"]`, `set_target`,
   `validate_set_target`, journal clues, warp labels, and the live view/dashboard.
   List old-log fallbacks. No code.
1. **WP1 — A.** Stable labels, source-map history, arrival marker, trail.
2. **WP2 — B + D.** Objective model, planner contract, triggers, rendering,
   strict grounding.
3. **WP3 — C.** Full-print capture, conversation join, dedupe/seen, speaker.
4. **WP4 — E.** Harness target executor, model executor shrink, metrics,
   place-target restriction, done-guard fix.
5. **WP5 — F.** Four bug fixes.
6. **WP6 — Checks.** Add the tests above to `check_all.py` and the focused
   checks; update prompt/observation/runner/live checks for 0.10.
7. **WP7 — Evidence.** One agent-log entry, prompt 0.10, `check_all` PASS, door
   gate, no live run.

## Gate

- `spike/check_all.py` PASS.
- Every listed door in the house and Pallet Town fires.
- New tests for A1–A4, B1–B4, C1–C5, D1–D4, E1–E4 and F1–F4 pass.
- No live model run.
- One commit and one agent-log entry.
- Old logs still replay.
- Prompt version `0.10-provisional`; sampling, run plans and checkpoints
  unchanged.

## Decisions to confirm (do not silently change)

1. **D:** strict rule, allowlist above. No hidden game list.
2. **Objective max length:** 200 characters.
3. **No-progress target count:** 3.
4. **Clue seen count:** show `(seen Nx)` only when N > 1.
5. **Place targets:** current-map only; cross-map places refused. Required by E1.
6. **Model executor free tools:** removed from the model; harness-only.
7. **Progress for the no-progress counter:** new tile, new map, new clue,
   checkpoint, flag/item/party change.
8. **Prompt version:** `0.10-provisional`.
9. **Old logs:** keep the read-only intent/plan fallback; do not rewrite old
   traces.

If any of these is wrong, stop and ask before coding.
