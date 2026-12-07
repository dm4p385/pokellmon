# SimRunner interface inventory

Research for `docs/design/2026-12-07-synthetic-worlds-design.md` sections 3 and
5. Facts only; nothing here is implemented. Paths are under `src/pokellmon/`
unless stated. Counts come from `states/tables/*/outcomes.jsonl` (3,895 rows in
12 run folders; the design says "about 3,900").

Two facts that shape everything below:

- The logged runs (and the outcome tables) use `harness_walks=False`
  (`states/pilot/deepseek_flash_v031_seed1_manifest.json`). The executor is a
  policy that issues `go_to`/`talk_to`; the harness refuses off-target calls
  (`runner.py:1148`). `RECENT` is therefore the executor's own call log.
- Every module reads the module-global `maps.MAPS` (bound by
  `from .maps import MAPS` in 9 modules). It can be extended by mutating the
  dict in place; it cannot be swapped by rebinding.

## 1. Inputs of the planner prompt

`Runner._replan_step` (`runner.py:939`) builds `planner_obs = self._observation(state)`
(`runner.py:1689`) then `planner_obs.render_planner(trigger)`
(`observation.py:363`). `_observation` calls `Observation.from_state`
(`observation.py:124`). Blocks, in render order, with caps from
`observation.py:28`.

### 1a. Prompt block to source

| Block (cap tokens) | Built from | Computed at | Emulator-dependent? |
|---|---|---|---|
| system (540) | `prompts.planner_system()` | `prompts.py:30` | No. Text names "Pokemon FireRed" (see risks) |
| GOAL / OBJECTIVE / TARGET | `prompts.GOAL`; `Runner.objective.text`; `_target_view()` (`runner.py:1659`) rendered by `observation.py:182-193` | runner state | No |
| NOTES (520) | `Runner.notes`, formatted `[step N, map] text` (`runner.py:1698`), cap `NOTES_KEPT=10`, text cut at `NOTE_MAX` in `output.validate_planner_reply` | `_planner_reply` `runner.py:1020` | No |
| YOUR LAST PLANS (700) | `Runner._thread_lines()` (`runner.py:1184`), fed by `_thread_event` calls | `_planner_reply:1035`, `_finish_target:1279`, `_detect_triggers:1516-1529`, `_next_plan_step:1117,1122`, `_moved_while_planning:912` | No |
| SITUATION (360) | state `situation`, `map_name`/`map_group`/`map_num`, `x`, `y`, `party`, `bag`, `badges`; `Runner._progress_line()` (`runner.py:1651`); `world.trail_line()`; `enemy` line from `state["battle"]["enemy"]`; `screen` (intro/naming only) | `observation.py:139-175,264-288` | `screen` uses `intro_menu(emu)` / `read_naming(emu)` (`runner.py:1709-1713`), only for `intro_menu` and `naming` situations |
| local map (500) | `WorldMemory.render(state)` (`world.py:929`) | pure on `MAPS` + memory | No |
| CHECKLIST (320) | `target.checklist_lines(state, world)` (`target.py:242`) over `world.points(state)` (`world.py:282`) | pure | No |
| TARGET HISTORY (160) | `Runner.target_history.lines()` (`target.py:126`), written by `_finish_target` | pure | No |
| KNOWN (400) | `Visited`, `Tried and failed here` (`Runner.failures[map_name]`), `world.edge_fact_lines`, `Not done on other maps` (`target.unchecked_labels`) | `observation.py:194-203` | No |
| TEXT READ (300) | `Journal.retrieve(state, step, field_only=not in_battle)` minus entries already in CLUES (`observation.py:165-175`) | `journal.py:206` | No |
| CLUES (600) | `Journal.clue_lines()` (`journal.py:146`) | pure | No |
| RECENT (250) | `Runner.history[-6:]` plus, in the executor prompt only, loop lines. Planner call passes `include_hint=False` (`observation.py:381`), so `loop_line` and the `Pattern:` hint never reach the planner prompt | `runner.py:871-872` | Strings come from tools (section 3) |

`loop_line` (`Runner._loop_line`, `runner.py:1680`) and `Observation._loop_hint`
(`observation.py:312`) therefore matter only for executor prompts, not
`render_planner`. `Observation.thread`, `notes`, `history` are plain string lists.

### 1b. `state` dict keys read by modules

Source of truth is `state.read_state` (`state.py:531-598`). Keys, who reads
them, and whether a simulator must supply them.

| Key | Readers (file:line) | SimRunner must supply |
|---|---|---|
| `map_group`, `map_num` | everywhere; `world.py:119`, `observation.py:153`, `runner.py` (many), `checkpoints.py:23`, `triggers.py` | yes (tuple key into `MAPS`) |
| `map_name` | `observation.py:154,164`; `journal.py:79,90`; `world.py`, `progress.py:73,92`, `triggers.py:150` | yes; must equal `MAPS[key]["name"]` or `"New game"` (`state.NEW_GAME`) |
| `x`, `y` | `world.py` (9), `journal.py:79`, `plan.py`, `navigation.py` | yes |
| `situation` | `observation.py:139`, `journal.py:50,71`, `tools.py`, `runner.py:650`, `triggers.py:68` | yes. Values used: `free`, `dialogue`, `choice`, `battle`, `battle_menu`, `battle_moves`, `menu`, `party_menu`, `bag_menu`, `intro_menu`, `naming`, `non_gameplay` (`TOOL_SETS`, `prompts.py:126`) |
| `party[]` (`name`, `nickname`, `level`, `hp`, `max_hp`, `moves[{name,pp,max_pp,...}]`, plus `species`, `status*` for tools) | `observation.py:141-147`, `world.py:390`, `progress.py`, `triggers.py:49`, `checkpoints.py:21` | yes |
| `bag` `{items,key_items,poke_balls,tm_hm,berries: [{item,name,quantity}]}` | `observation.py:149`, `progress.py:12`, `triggers.py:255`, `world.py:387`, `plan.py` | yes (all 5 pockets as keys; `item` id used by `progress._bag`) |
| `badges[8]` | `observation.py:152`, `progress.py:68`, `plan.py` | yes |
| `battle` `{player, enemy}` (`enemy`: `name`,`level`,`hp`,`max_hp`) | `observation.py:158-162`, `tools.py:57,96` | yes in battle |
| `in_battle` | `observation.py:171`, `navigation.py`, `tools.py:44`, `progress.py:46` | yes |
| `object_events[]` (`index`,`x`,`y`,`graphics`,`local_id`,`map_group`,`map_num`,`facing`,`is_player`,`invisible`,`off_screen`) | `world.py:166-177` (the only source of NPCs and their sprite word), `navigation.py:65`, `triggers.py:50` (`facing`) | yes. NPC labels `N<local_id>` come from here; `MAPS[...]["objects"]` is not used for labels |
| `flags` `{starter,pokedex,rival_completed,defeated_brock,brock_beaten}` | `checkpoints.py:20`, `navigation.py:73`, `triggers.py:44` (signature hash), `world.py:392` | yes, as a dict (content only affects signatures and `checkpoints`) |
| `text`, `text_ready`, `text_valid`, `text_active`, `text_source`, `text_page` | `journal.py:50-81`, `runner.py:727-733`, `text.py:121` | yes in dialogue/choice/battle; `text_source` in `{field, sign, battle}` |
| `battle_outcome` | `progress.py:43`, `tools.py:46` | yes when a battle ends (1 won, 2 lost, 4 ran, ...; `progress.OUTCOME_WORDS`) |
| `old_man_var` | `navigation.py:80` (Viridian special case) | default 2 |
| `player_name`, `rival_name` | `mask.py:182` | only if masking |
| `frame` | optional (`runner.py:903`) | optional |
| `warp_x`, `warp_y`, `gender`, `battle_main_func`, `battle_communication`, `start_menu_window`, `choice_box`, `callback2`, `text_state` | only `state.classify`/`read_state` (and `callback2` in `tools.switch`) | no |

### 1c. `MAPS`-format fields actually read

`name`, `width`, `height`, `collision`, `terrain`, `warps[{x,y,to,behavior}]`,
`connections[{direction,offset,to}]`, `objects`, `signs`. (`raw` and `id` are
never read.) Constants coupled to real tile semantics: `world.WALKABLE`
(`world.py:21`, terrain chars `. G D I`), `WORKING_WARP_BEHAVIORS`
(`world.py:54`; a warp with another behaviour is hidden from CHECKLIST),
`navigation.ENTRY_DIRECTION` (`navigation.py:34`), window 15x10
(`world.py:14-19`). `maps.resolve` and `ALIASES` (`maps.py:457,552`) map names
to keys for `walk_to_map`/`named_map`.

Import-time caches of `MAPS` that a late injection would miss:
`oracle.MAPS_BY_NAME` (`oracle.py:33`), `llm.MAP_NAMES` (`llm.py:29`),
`state.MAP_NAMES` (`state.py:80`, used by `mask.py:171`).

Code that hard-wires FireRed ids: `navigation._dynamic_objects` (`navigation.py:73-85`,
maps `(3,0)` and `(3,1)`); `checkpoints.observe_checkpoints` (real map keys);
`progress.WHITEOUT_PLACES` and `triggers.whiteout_trigger` match map names by
substring `"Pokemon Center"` / `"Player's house"` (`progress.py:11`,
`triggers.py:150`).

### 1d. Per-argument provenance (`Observation.from_state`)

| Argument | Source in Runner | Pure Python? |
|---|---|---|
| `state` | `read_state(self.emu)` | **No** (emulator memory) |
| `world` (`WorldMemory`, `world.py:70`) | `Runner.world`, updated by `world.update(state, step)` (`runner.py:647`), `set_arrival` (`runner.py:1474`, `912`), `record_talk`/`record_read` via `_credit_conversations` (`runner.py:1226`), `mark_entered`/`mark_crossed` (`runner.py:1476,1481`, also `navigation.py:701,672`), `note_new_text` (`runner.py:644`), `note_scene` (`runner.py:1233`) | Yes |
| `journal` | `Journal.add(state, step)` each step (`runner.py:640,716`), `declined()` (`runner.py:860`), `last_speaker` set from `speaker_for` (`runner.py:200,869`) | Yes (fed by state text keys) |
| `step` | `Runner.step` | Yes |
| `recent` | `Runner.history` (`runner.py:871`): `f"{call.render()} -> {result}"`; auto-advanced text is NOT appended (auto branch `runner.py:725-767` records but does not append) | Yes, given result strings |
| `failures` | `Runner.failures[map_name]`: tool `error:` calls (`runner.py:873-877`) and refused planner targets (`_remember_refusal`, `runner.py:1212`) | Yes |
| `subgoals`, `plan`, `plan_obj` | legacy; `plan_obj=None` when a target exists (`runner.py:1693`); `Runner.plan` is `None` in current runs | Yes |
| `progress` | `_progress_line` (`runner.py:1651`): uses `world.first_visit`, `world.visited`, `Runner.new_tiles` | Yes |
| `target` | `_target_view` (`runner.py:1659`) from `Runner.target` and `plan_queue` | Yes |
| `objective` | `Runner.objective.text`, set by `_adopt_objective` (`runner.py:1300`) | Yes |
| `notes` | `Runner.notes` | Yes |
| `thread` | `_thread_lines` | Yes |
| `objective_clue`, `intent` | `Runner.objective.clue_id`, `target.intent` (`runner.py:1701-1703`); not rendered in the planner prompt except `INTENT:` when no objective (`observation.py:247`) | Yes |
| `history` | `TargetHistory.lines()` | Yes |
| `loop_line`, `trail` | `_loop_line` (`runner.py:1680`), `world.trail_line(state)` (`world.py:641`) | Yes |
| planner-side context (not in the prompt) | `_refusal_context` (`runner.py:961`) sets `policy.failed_targets`, `exhausted_targets`, `done_labels`, `done_places`; `_objective_context` (`runner.py:1290`) sets `objective_context` for `grounding.validate_objective` | Yes |

Conclusion: every prompt input except `state` is pure Python driven by `state`
and by the result strings of executor calls. Two further emulator-derived
inputs shape state transitions: the executor's call results (section 3) and
`settle_after_warp` (`runner.py:66`).

## 2. Runner methods: reuse or replace

`Runner` touches the emulator only through `read_state(self.emu)`,
`self.emu.step/ram_hash/frame_counter/load_state*`, `self.tools = Tools(emu)` and
`self.nav = Navigator(emu, ...)` (`runner.py:226-233`).

| Method (line) | Class |
|---|---|
| `__init__` (220) | mixed: builds `Tools(emu)`/`Navigator(emu)`; ~60 pure fields |
| `load_start` (313) | emulator-bound (replace) |
| `load_memory` (336), `save_memory` (411) | mixed: world/journal/target (de)serialisation is pure, `load_state_from`/`save_state_to` is not |
| `_reset_memory` (473) | pure (reuse) |
| `run` (512) | emulator-bound (frame hooks, live view, audio) |
| `_should_stop` (552), `_budget_left` (568) | pure |
| `_live_frame` (579) | emulator-bound (display only) |
| `_policy_call` (595) | mixed: pure when `game_clock="pause"`; `"run"` steps the emu while the model thinks |
| `_step_once` (632) | mixed: the whole control flow is pure but it calls `read_state(self.emu)` at 634,654,702,732,749,791,847,862 and `self.emu.step` at 656,731,827 |
| `_moved_while_planning` (907), `_replan_step` (939), `_refusal_context` (961), `_planner_reply` (997), `_adopt_target` (1072), `_next_plan_step` (1100), `_outcome_words` (1130), `_off_plan` (1148), `_thread_event` (1180), `_thread_lines` (1184), `_count_planner_call` (1199), `_remember_refusal` (1212), `_credit_conversations` (1226), `_planner_record` (1246), `_finish_target` (1268), `_objective_context` (1290), `_adopt_objective` (1300), `_off_target` (1309), `_target_call` (1327) | pure (reuse) |
| `_execute_target` (1334) | emulator-bound (`self.nav`), used only when `harness_walks` |
| `_advance_target` (1350), `_subgoal_progress` (1503), `_detect_triggers` (1507), `_refresh_plan` (1639), `_progress_line` (1651), `_target_view` (1659), `_loop_line` (1680) | pure (reuse) |
| `_observation` (1689) | mixed: pure except `intro_menu(emu)`/`read_naming(emu)` for `intro_menu`/`naming` |
| `_execute` (1716) | emulator-bound (replace): `wait`, `hold_step`, `press_a` act on `emu`; navigation and battle verbs delegate to `self.nav`/`self.tools` |
| `_plan_hash` (1752), `_meta` (1858), `_event` (1872) | pure (log shaping; `_event` reads `read_state` at 1873) |
| `_record` (1757) | mixed: pure except `read_state(self.emu)` at 1772 (checkpoints) |
| `_manifest` (1973), `_write_manifest`, `_open_outputs`, `_close_outputs`, `summary` (2040) | mixed: logging; `emu.ram_hash()`, `read_state` at 2041 |
| `settle_after_warp` (module fn, 66) | emulator-bound (steps frames, polls state) |

### Smallest seam

Option A (zero change to `runner.py`, recommended first): subclass and replace
three things, all public attributes or module names.

1. `pokellmon.runner.read_state` (a module-level name) patched to the simulator's
   state function, and a stub `emu` with `step(n)` (no-op, increments
   `frame_counter`), `frame_counter`, `ram_hash()`, `frame_hook`, `states_dir`.
   `settle_after_warp` then only loops over the patched `read_state`.
2. `runner.nav` and `runner.tools` replaced after construction by `SimNav` and
   `SimTools` exposing the same method names (`go_to`, `talk_to`, `explore`,
   `walk_to`, `walk_to_map`, `interact`, `face`, `advance`, `choose`, `fight`,
   `switch`, `use_item`, `run`, `close_menu`, `pick`, `type_name`) that return
   the exact strings of section 3. `Runner._execute` (`runner.py:1740-1745`)
   dispatches with `getattr`, so nothing else changes.
3. `RunConfig(game_clock="pause", auto=True)`, as `spike/outcome_table.py:63`.

Option B (cleaner, touches `runner.py`): introduce a `GameBackend` protocol with
`read_state()`, `step(n)`, `frame_counter`, `ram_hash()`, `nav`, `tools`; change
`read_state(self.emu)` (14 sites in `runner.py`) to `self.backend.read_state()`
and construct `Tools`/`Navigator` from the backend. `Navigator` and `Tools`
themselves only need `_state()` (`navigation.py:59`, `tools.py:37`) plus button
presses, so a `SimNav` could subclass `Navigator` and override `_state`, `_step`
and the `emu.*` calls, reusing `_path` (`navigation.py:99`), `_approach`
(`navigation.py:587`), `_blocked`, `_connection_tiles`, `go_to`, `talk_to`,
`explore` verbatim. Those methods are pure given `(mapdata, state, extra)`; only
`_step`, `_walk_path`, `_try_warp`, `_hold_until_warp`, `interact`, `face`,
`_player_facing` (wram scan) press buttons.

Limits of Option A: `Mask.for_state` and the import-time caches in 1c still need
refreshing after `MAPS.update(...)`.

## 3. Executor side

### 3a. `ForcedLabel` (`spike/outcome_table.py:156`)

- `plan(obs)` (168): first call validates `set_target(label)` with
  `validate_planner_reply` for the log only (`refused`), then
  `resolve_target(label, points=obs.point_items, named=obs.named,
  current_map=...)` (`output.py:511`) ignoring done/failed/exhausted. An
  unresolvable label raises `StopIteration` (`unresolved`). Later calls return
  `None`.
- `act(obs)` (190), reached only for non-auto situations:
  - `free`: if `runner.target` is missing, wrong label or not `open`, raise
    `StopIteration` (ends the rollout, `stop = "policy exhausted"`); else
    `talk_to(label)` for kinds `npc`/`sign`, otherwise `go_to(label)`
    (`TALKED_KINDS`, line 53). Kind `region` also uses `go_to`.
  - `choice`: `choose("no")` if the on-screen text contains "nickname", else
    `choose(answer)` (always `"yes"` in the 3,895 rows).
  - `naming`: `type_name("MON")`.
  - `battle_menu`/`battle_moves`: `oracle.rule_battle(self, obs)` (`oracle.py:244`;
    parses the rendered party/enemy lines and picks `best_move_slot`, `oracle.py:200`),
    else `fight(1)`.
  - other: `close_menu` if offered, else `advance` if offered, else stop.
- `dialogue` and `battle` text never reach `act`: `AUTO_SITUATIONS`
  (`runner.py:45`) with `Policy.peek() is None` runs `self.tools.advance()`
  (`runner.py:725-767`).
- Rollout ends on `StopIteration` or `max_steps=60` (`ROLLOUT_STEPS`);
  46 of 3,895 rows hit it (31 ended `free`, 15 `dialogue`).
- Events recorded: `progress` of every step, minus `hp_change`
  (`outcome_table.py:290`); `new_journal` texts are the first 300 characters
  (`progress.py:91`).

### 3b. Result strings that reach the planner prompt

`RECENT` lines are `<call.render()> -> <result>` where `call.render()`
(`output.py:35`) yields `go_to("EN")`, `talk_to("N2")`, `advance()` (strings
double-quoted, ints bare). Results (exact text; `{}` are formatted values):

| Tool | Result | Source |
|---|---|---|
| `go_to` npc/sign | `ok: at ({x}, {y}) facing {dir}; use talk_to("{label}") to talk to them` (sign: `... to read it`); or `ok: at ({x}, {y}); its text opened (situation dialogue)` (no suffix) | `navigation.py:620,628,688-693` |
| `go_to` door | `ok: entered {map_name}` (warp fired) / `ok: reached ({x}, {y})` | `navigation.py:333,335` |
| `go_to` exit | `ok: entered {map_name}`; `error: the {word} edge is water (can't cross)`; `error: could not cross the {word} edge`; `error: no {word} edge is known here` | `navigation.py:647-679` |
| `go_to` region | `ok: reached the {text}` where text is e.g. `unseen area north  9 tiles` (two spaces; steps part of the label text, `world.py:310`) | `navigation.py:712` |
| `go_to` unknown | `error: unknown label '{label}'; valid labels now: {labels or none}` | `navigation.py:575` |
| `talk_to` | `ok: interacted; situation dialogue` (also `choice`) `[; you have talked to them {n} time(s) before]` (sign: `read this`); `error: nothing to interact with[; {label} moved to ({x}, {y}) / is no longer in view]`; `error: {label} is a {kind}; talk_to takes N or S labels, go_to takes any label` | `navigation.py:716-752,578-585,834` |
| any walk interrupted | `ok: stopped at ({x}, {y}); a text opened (situation dialogue)` / `a choice prompt opened (...)` / `a battle started (situation battle)` | `navigation.py:156-159,29-30` |
| `explore` | `ok: explored {n} tiles {dir}; stopped at {a wall \| a door or warp \| a map change \| a battle \| the 8-tile limit}`; `ok: explored {n} tiles {dir}; map changed to {name}`; `error: unknown direction ...` | `navigation.py:754-802` |
| `walk_to` | `ok: reached ({x}, {y})`, `ok: entered {name}`, `error: target ({x}, {y}) is outside the map / has not been seen / is blocked / is occupied [by {label}]`, `error: no path from ({x}, {y}) to {target}`, `error: could not reach (...)` | `navigation.py:315-352,300,313` |
| `advance` | `ok: advanced {before} -> {after}[; battle ended: you {won/lost/ran/...}]`; errors `error: this is a choice prompt; use choose`, `error: advance is only legal on battle or dialogue text` | `tools.py:277-287`, `progress.py:25` |
| `choose` | `ok: chose {yes/no}; situation {s}`; `error: choice prompt did not close` | `tools.py:381-393` |
| `fight` | `ok: used {MOVE} (PP {pp}/{max}); enemy HP {before}->{after}[; battle ended: you {outcome}]; situation {s}`; `ok: {MOVE} was not used; battle ended...`; errors for slot/PP | `tools.py:146-156` |
| `run` | `ok: selected RUN; situation {s}`; `error: cannot run from a trainer battle` | `tools.py:158-169` |
| `use_item` | `ok: used {ITEM}; quantity {a}->{b}; situation {s}` | `tools.py:272` |
| `type_name` | `ok: entered '{name}'; situation {s}` | `tools.py:379` |
| harness refusals | `error: the target is {label}; work toward it, for example talk_to("{label}"), or call target_blocked(reason)` (`OFF_PLAN`, `runner.py:114,1165`); `interrupted: map changed while thinking (now {name})` (`runner.py:853`) | runner |

`error:` results are also appended to `Runner.failures[map_name]` as the call
text (`runner.py:873-877`) and feed KNOWN's "Tried and failed here".

### 3c. Other planner-visible strings produced by the Runner (pure)

- `YOUR LAST PLANS` events (`runner.py:1184-1197`): `{label} {outcome}` plus the
  quoted words ` : they said "<90 chars>"` / `it reads "..."` on `done`
  (`_outcome_words`, `runner.py:1130`, `OUTCOME_CHARS=90`); `rest of plan dropped
  ({reason})`; `next step {label} started in {map}`; `entered {map}`; `got Pokemon
  {NAME}`; `got item {NAME}`; `got a badge`; `{n} new text(s) read` /
  `no new text read`; `You aimed to: "<_aim(said)>"`.
- Outcome words: `done`, `expired`, `ended: left map`, `blocked: {reason}`
  (`_finish_target`, `runner.py:1273`).
- `TARGET HISTORY` lines `label@map · outcome · N calls` (`target.py:142`).
- Triggers rendered as `Trigger: {planner_value}` (`prompts.PLANNER_TRIGGERS`).

## 4. Mechanics inventory from the 3,895 outcome rows

### 4a. Event types

Real types in `outcomes.jsonl` (the design lists `checkpoint`; it is not an
event, it is the row key `checkpoints_reached`; `new_badge` never occurs):

| Event | Count | Fields | Notes |
|---|---|---|---|
| `new_journal` | 6,411 | `texts[]` (<=300 chars each) | 267 distinct texts |
| `map_change` | 736 | `before`, `after` | 24 distinct pairs |
| `battle_result` | 219 | `result`, `map`, `party_hp` | won/lost only; Route 1 126 won / 78 lost; Oak's lab 12 won / 3 lost |
| `new_map` | 170 | `map`, `map_key` | |
| `whiteout` | 53 | `map`, `party_hp` | all at `Player's house 1F`, all from Route 1 |
| `level_change` | 48 | `party[{slot,name,before,after}]` | |
| `new_item` | 22 | `item`, `before`, `after` | OAK'S PARCEL x14, POTION x7, POKé BALL x1 |
| `hp_change` | stripped | | removed at `outcome_table.py:290` |

Row-level: `after.flags` changed `starter` (194), `rival_completed` (120),
`pokedex` (1); party gained SQUIRTLE/CHARMANDER/BULBASAUR (65/65/64);
`checkpoints_reached` C4 194, C5 120, C3 25, C6 9, C1 7, C7 6, C8 4, C2 3.
Start maps of rows: Oak's lab 1905, Pallet Town 970, Viridian City 373, Route 1
288, Rival's house 113, Viridian Pokemon Center 95, Player's house 1F/2F 47/33,
Viridian school 30, Viridian house 18, `map 5,3` 18, Route 22 5. Coverage is
dominated by Pallet/Oak's lab; Viridian maps and beyond are thin.

### 4b. Mechanic by mechanic

"Needed" refers to the quest grammar of design section 2 (clue, gate,
fetch/deliver, receive, heal, explore, battle gate, distractors). Difficulty is
for an exact match to the real harness result and to the real game.

| Mechanic | Evidence in tables | Needed by grammar | Exactness difficulty |
|---|---|---|---|
| Doors/warps (indoor, `D<n>`) | 591 `D` labels; map_change pairs such as Pallet to Oak's lab 176 | clue/gate/fetch/heal/distractor (buildings) | Medium. Arrival tile after a warp and `settle_after_warp` (text byte flicker up to ~17 frames, `runner.py:56-80`) decide what text the next prompt shows. Needs the warp's destination tile (pret `warp_events`), which `MAPS` does not carry (only `to` map key); arrival position must be modelled |
| Map connections (edges, `X<dir>`, `E<dir>`) | 171 `X`; Route 1/Viridian/Pallet pairs | explore, route travel | Medium. Offsets and coordinate shift between maps (`world._connection_tiles`, `navigation._connection_tiles`); arrival coordinates not in `MAPS` |
| Unexplored regions `E<dir>` | 588 | explore | Low-medium. Pure on `seen` set and window 15x10 (`world.py:231-268`) but `go_to` stops at first interrupt and counts steps |
| NPC talk | 1,243 `N` labels; person text via `record_talk` | clue, gate, receive, fetch/deliver | Medium. Needs `object_events` (graphics sprite id, local_id), facing, adjacency, the `talk_to` "nothing to interact with" cases, and NPCs that move (Oak's lab aides, Route 1 people); the first `A` can be ignored just after arrival (`navigation.py:730-734`) |
| Signs | 1,302 `S` labels; `text_source="sign"` | clue, distractor | Low. Static tiles from `MAPS.signs`; read-from-front-only rule (`state.py:546-551`) |
| Item gift / pickup | `new_item` 22 (parcel, potion, ball) | receive, fetch/deliver | Medium. Bag pocket, quantity key XOR irrelevant in sim; message texts ("put the X in the KEY ITEMS POCKET") must match the game's wording |
| Pokemon gift (starter) with yes/no | 194 starter rows, 457 yes/no-ish texts | receive | Medium. Scripted event in Oak's lab: ball sprites are NPC objects with `poke ball` look; yes/no then nickname prompt |
| Yes/no choice | `choose("yes")` 3,895; nickname prompt answered "no" 197 texts | receive, gate | Low for harness behaviour (`tools.choose`); cost is the text wording |
| Naming keyboard | `naming` situation exists, not seen in any row end state | not needed (non-goal: scripted executor) | n/a; exclude |
| Wild battles (Route 1) | 126 won + 78 lost on Route 1 | heal need, battle gate (optional) | High (separate battle simulator, design section 4). Interaction with map layer: encounter roll per grass step, `battle_menu` prompt, `Enemy:` line, text pages, level-up (48 `level_change`), faint |
| Trainer battle | none besides the rival | battle gate | High; not in data except as the rival |
| Rival battle (Oak's lab) | 12 won, 3 lost; "RIVAL GREEN would like to battle!" text 15 | battle gate (scripted) | High and special: loss does not whiteout in the real game; the rival's team depends on the starter picked |
| Scripted cutscenes that move the player | Oak stops the player at Pallet's north edge ("OAK: Hey! Wait! Don't go out!", 29 texts) then walks the player to the lab; rival leaves ("Smell you later", 120); `walk_to`-dependent triggers | gate only if re-implemented generically | Very high to copy exactly (forced movement plus text); the design's open question already lists it. Recommend excluding from the first version |
| Gate by flag / blocking NPC | Viridian old man (`old_man_var`, `navigation.py:76-85`), sign lady at (12,2) after starter (`navigation.py:73`) | gate | Medium for a generic blocker; real behaviour is event-script driven |
| Heal at a Pokemon Center | **0 of 95** Center rollouts raised HP; no nurse dialogue text in any row (only the receptionist's hint texts and sign text) | heal | **No conformance data.** The only healing in data is the whiteout respawn at Player's house 1F |
| Whiteout | 53 events, always Route 1 to Player's house 1F, party HP restored | heal, battle gate | Medium. Detection is name-based (`Pokemon Center`/`Player's house` substrings in `progress.py:11`, `triggers.py:150`); money loss and respawn tile not in tables |
| Shops / PC / menus | `menu`, `close_menu`; mart sign text only | not needed | exclude |
| Level-up / experience | 48 `level_change` | not for the planner prompt except party line | tied to the battle simulator |
| Item use (potion) | none observed | heal | no data |
| Hidden items, ledges, water, cut trees | none observed | no | exclude; `terrain` chars `W`, `I` appear in `MAPS` but only `W` water is exercised in `WATER_CONNECTIONS` (`maps.py:8`) |

### 4c. Coverage gaps worth knowing

- Nothing in the tables exercises: Pokemon Center healing, shops, trainer
  battles other than the rival, status moves, item use, running, fleeing,
  switching, ledges, surf, or any map past Viridian's immediate neighbours.
  The conformance gate in design section 5 therefore cannot cover heal, trainer
  battle gate or item-fetch beyond the parcel.
- Labels in the tables are the harness's own (`D1`, `N2`, `EN`, `XN`, `S3`); the
  conformance check on prompts needs the same label numbering rules, which
  depend on sorted tile order (`world.door_label`, `world.py:64`; signs
  `world.py:372-379`; NPC `N{local_id}` `world.py:362-366`).

## 5. Biggest risks to exact fidelity

1. **Real NPC and warp data are not in `MAPS`.** NPC positions, graphics, local
   ids, facing and movement come from `state["object_events"]` (live RAM), and
   warp arrival tiles are not stored at all. The sim has to invent both; the
   planner prompt (N-label numbers, `looks`, `N` glyphs on the map) depends on them.
2. **Text fidelity.** `Journal`/`CLUES`/`RECENT`/`TEXT READ` quote game text with
   page breaks, `\n` line wraps (`text.py:42`) and speaker prefixes; the
   harness matches `INSTRUCTION` words (`journal.py:15`) and "nickname" in
   rules. Invented dialogue must follow the same page/wrap/speaker format, and
   `text_ready`/`text_valid`/`text_page` semantics.
3. **Executor result strings depend on emulator timing.** `ok: stopped at (...)`,
   `a text opened`, `error: nothing to interact with`, "first A ignored after
   arrival" and the 120-frame `settle_after_warp` depend on frame-level behaviour; a
   planner-level sim must choose deterministic equivalents and cannot be
   conformance-tested frame by frame.
4. **Scripted cutscenes and forced movement** (Oak at the north edge, rival
   exits, Viridian old man) are not simulable exactly and are central to FireRed
   early game; excluding them breaks line-for-line replay of most logged runs.
5. **Healing and trainer-gate mechanics have no ground truth in the tables**
   (0 Center heals, rival only). Design goals 4-5 would have to rely on new
   emulator rollouts to prove them.
6. **Module-global `MAPS` and import-time caches** (`oracle.MAPS_BY_NAME`,
   `llm.MAP_NAMES`, `state.MAP_NAMES`) plus name-substring whiteout detection
   and FireRed map-key special cases (`navigation.py:73-85`,
   `checkpoints.py`) leak into synthetic worlds unless map names and keys are
   chosen to avoid them (and `checkpoints` become meaningless for them).
7. **The prompt itself names the game.** `EXECUTOR_SYSTEM[0]` and `PLANNER_SYSTEM[0]`
   say "Pokemon FireRed" (`prompts.py:18,30`); only `mask.py:29` rewrites it.
   Training prompts will contain it unless masked or the text is changed (a
   `PROMPT_VERSION` bump).
8. **Hidden Runner state affects the prompt**: `TargetHistory`, `thread`,
   `notes`, `quiet_changes`, `scenes`, `talk_done` rules (`world.py:422`) and
   `failures`. All are pure, but any divergence in when `_credit_conversations`
   runs (it depends on the journal finishing a conversation on the step after
   the text closes, `journal.py:51-52`) changes `done`/`talked` flags in CHECKLIST.
9. **Battle prompt rendering** needs the full `party`/`battle` shape (moves with
   PP, `Enemy:` percent line) and `rule_battle` parses it back
   (`oracle.py:97-130`, `parse_party`/`parse_enemy`); a mismatch silently changes the scripted move choice.
10. **Stochastic elements** (wild encounters, battle RNG, NPC movement) are
    one-draw-per-saved-state in the tables (`outcome_table.py:277`); the tables
    cannot validate rates, only single outcomes.
