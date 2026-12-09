# Executor audit: what the scripted executor knows and does

2026-12-09. Question: the live harness lets the model execute the planner's
target (`RunConfig.harness_walks=False`, `runner.py:149-151`), but the planner
training data and the planner evals use the scripted executor
(`sim.runner.ScriptedExecutor`, a port of `outcome_table.ForcedLabel`). If the
planner is trained this way, is its exploration broken?

Facts below are cited to file:line. "Verified" means read in the code or run;
"inferred" means a reading of the code that was not separately tested.

## a) Information the executor, its tools and the prompts use

**Clean: the planner prompt.** The prompt is built from `WorldMemory`, which
only knows tiles that were ever inside the player's 15x10 window
(`world.py:1-5`, `126-136`, updated at `154-158`). `WorldMemory.points` lists
a door only once its tile is seen (`world.py:342-355`), a person only while it
is visible now (`357-370`), a sign only once seen (`372-379`), and an unseen
area `E<dir>` from a BFS over seen tiles to their unseen edge
(`231-268`). `Observation.from_state` renders the map, points and CHECKLIST
from that (`observation.py:184-198`), and the planner template has no other
source (`observation.py:368-388`). No unseen tile, hidden door or quest answer
reaches the planner prompt. (Verified in code; the E7 prompts are the same.)

**Clean: the executor prompt.** It is the same observation plus the offered
tools (`observation.py:355-366`); no quest data.

**Clean: the scripted executor's decisions.** `ScriptedExecutor`
(`sim/runner.py:211-281`) reads the target, the screen and `rule_battle`; it
never reads the quest. The quest oracle is only the planner
`WorldPlanner.plan` (`sim/runner.py:475-491`), which calls
`score_labels_at` (`sim/quest.py:298-368`). In training-data generation
DeepSeek is the planner and `ScriptedExecutor` the executor
(`gen_sft_planner.py:131-136`, `223-322`); quest scores are stored beside the
decision and used by the answer key and the outcome credit
(`gen_sft_planner.py:157-163`, `345-347`), not put in the prompt. That the key
itself uses full-map lookahead is documented in `planner-key-v3.md`.

**Leak: pathfinding uses the whole map.** `Navigator._path` is a BFS over
`mapdata["collision"]`, the map's static objects and its warps, with no seen
filter (`navigation.py:99-119`, `_blocked` `87-97`). `enforce_seen` only
checks the *target* tile of `walk_to` (`navigation.py:315-324`). `_approach`
picks a standing tile from full map data (`587-628`), `go_to` on a door calls
`walk_to` (`694-702`), `_cross_exit` walks to connection tiles taken from full
map data (`634-679`), `walk_to_map` uses every warp and connection
(`497-563`), and `explore` stops before a warp even when it is unseen
(`_warp_ahead` `804-824`). In the simulator the scripted executor counts as a
model (`LLMPolicy.is_model = True`, `llm.py:74`; `sim/runner.py:334-336`), so
`enforce_seen` is on - and the path still crosses unseen tiles.

**Test** (`spike/executor_audit.py`, seeds 6000-6019, with and without battle
gates, 40 scripted episodes): 84 successful walking steps landed on a tile the
player had never seen, and in 8 `go_to` calls the goal was reachable on the
full map but **not** over seen tiles - the only route was through unseen
area. Examples: seed 6006 gates=False, door D2 at (4,11), goal (14,17); seed
6008 gates=False, door D2 at (3,10), goal (12,20); seed 6018 gates=True, door
D1. The scripted executor walked those routes. (Verified by the run.)

Inferred: the live model uses the same `Navigator`, so it shares this pathing
leak; it matters more for training data because the scripted executor always
carries out the oracle-chosen label, while a live executor's own mistakes
would expose the unseen structure.

**Verdict a.** The prompts are clean and the executor never uses the quest's
answers. Its pathing does use unseen map structure (collision, warps, static
objects). That is a real leak into training trajectories, though not into the
text the model sees.

## b) How exploration happens, and what differs from live

**Training.** The planner names an unseen area `E<dir>`, and the scripted
executor calls `go_to("E<dir>")` (the free branch names `talk_to` only for a
person or sign, `sim/runner.py:249-257`). `Navigator.go_to` walks to the
region's frontier tile (`navigation.py:705-713`). The target ends when the
region label disappears (`target_done`, `target.py:214-219`), the map changes,
or the target expires; then the planner is called again. The scripted
executor never calls `explore()`.

**Live.** The model has the free tool set (`prompts.py:134-148`): explore,
walk_to, walk_to_map, go_to, talk_to, interact, face, close_menu,
target_blocked. The harness refuses only `go_to`/`talk_to` to a label other
than the target, `walk_to_map`, and `walk_to` into a door that is not the
target (`runner.py:1148-1178`). `explore`, `walk_to` to other tiles, `interact`
and `face` are allowed off-target; they are only counted
(`runner.py:1309-1324`, `818-820`).

What only the live executor does (never the scripted one):

- `explore(dir)` at all (the scripted one explores only through `go_to`),
- `walk_to`, `walk_to_map`, `interact`, `face`, `target_blocked`, `pick`,
- `run`/`use_item`/a voluntary `switch` in battle, and picking moves itself,
- answer `no` to anything but a nickname prompt,
- keep acting when no target is open, and recover from a tool error.

What only the scripted one does:

- stop as soon as the target is not open (`sim/runner.py:252-255`), where the
  live model can still explore or report a block,
- re-validate the planner's label with `validate_planner_reply`
  (`sim/runner.py:234-239`) before acting.

Decisions the scripted executor makes for the model
(`sim/runner.py:258-281`):

- yes/no: **yes**, except a nickname prompt (**no**) - it does not read the
  question;
- naming: types `MON`;
- battle: `rule_battle`'s best damaging move, else `fight(1)` - never a
  switch, item or run;
- a forced send-out: the first able mon after the active one;
- menus: `close_menu`; text: `advance`.

One fact both share: dialogue text is auto-advanced by the harness, not the
executor (`AUTO_SITUATIONS`, `runner.py:45`; the auto branch `725-767`), so
the model is rarely asked about plain dialogue. The 400 E7 prompts are 388
free-movement and 12 yes/no; no dialogue or menu prompt reached the executor
in these worlds.

## c) Is exploration broken?

**Verdict: not broken in outcome, but it is a narrower and cleaner world
than the live one.**

- The exploration that happens is real: `E<dir>` labels come from seen tiles,
  the scripted `go_to` physically walks into the unseen area, and the
  planner's later prompt sees the revealed map. The planner prompt never
  contains unseen information.
- The executor is not doing the model's job: it only follows the label, never
  explores off-target, interacts, or recovers. Planner data therefore never
  shows an executor failing to explore, getting stuck, or choosing a
  different way - only oracle-planned success, expiry or refusal.
- Pathing leaks unseen structure, so routes are smoother than a live model's
  would be.
- Yes/no, battle, naming and menu decisions in the data are made by rules,
  not by the model being trained. If the same model is the executor live,
  those decisions need their own examples (Part 3, `gen_sft_executor.py`) or
  the E3-full measurement.

**Minimal fixes.**

1. In `ScriptedExecutor.act`, call `explore(dir)` for a region target
   instead of `go_to(label)` (`sim/runner.py:249-257`), matching the live
   semantics and `Runner._execute_target` (`runner.py:1343-1347`).
2. Make `Navigator` path over seen tiles only when `enforce_seen` is on
   (`navigation.py:99-119`), in `_approach`, `_cross_exit` and `walk_to_map`
   too, falling back to `explore` when no seen path exists.
3. On a repeated tool error, have the scripted executor call
   `target_blocked(reason)` instead of repeating the same call (61 of 400
   scripted calls in E7 were refused; the same label was retried until
   expiry).
4. Keep E3 (scripted) and add E3-full (model executor) as the amendment says,
   so the planning-only and full-agent gaps are measured, and count the
   scripted executor's yes/no answers per arm.

**E7 note (same commit).** The executor decision eval (`spike/eval_executor.py`,
400 prompts from 100 held-out worlds: 388 free-movement, 12 yes/no) scores
the scripted executor's own call at 0.848 [0.812, 0.882], a uniformly random
valid call at 0.319 [0.285, 0.354] and SubQ at 0.901 [0.873, 0.927] (95%
bootstrap CI over prompts, 10,000 resamples, seed 0). The scripted executor is
not a ceiling: 61 of its 400 calls were refused (a label that vanished, or a
blocked path, retried until expiry).

## Fix (2026-12-09): navigation over seen tiles only

`Navigator._known` (`navigation.py:65-76`) is what a model may use: the tiles
`WorldMemory` has seen plus the 15x10 window on screen now. With
`enforce_seen` on and a `WorldMemory` attached, `_path`/`_blocked`
(`100-140`) treat every tile outside it as blocked, the target included, so a
warp, a connection tile or a standing tile must have been on screen. Every
caller uses it: `walk_to` (344), `_try_warp` (463), `walk_to_map` (531),
`_approach` (625), `_cross_exit` (674), the region branch of `go_to` (724) and
`explore`'s `_warp_ahead` (847). `enforce_seen=False` (scripted and oracle
routes outside a model) is unchanged.

A walk replans per segment (`_walk_to_tile`, 311): each segment is a BFS over
the currently known tiles, and the next segment starts from the window the
walk just revealed. Every tile used was therefore on screen when it was used.
When no known path exists the call returns "no known path from ...; explore
first" instead of guessing; `explore(dir)` still steps into the unknown one
visible tile at a time.

| Measure | Before | After |
|---|---|---|
| `executor_audit.py`, seeds 6000-6019 both gates: walking steps onto unseen tiles | 84 | **0** |
| same: `go_to` goals reachable only through unseen area | 8 | 11,896, now refused |
| E3 oracle quest progress | 0.717 [0.669, 0.764] | 0.603 [0.538, 0.668] |
| E3 explorer | 0.287 [0.251, 0.322] | 0.272 [0.235, 0.308] |
| E3 random | 0.157 [0.129, 0.185] | 0.157 [0.128, 0.186] |
| E7 scripted executor | 0.848 [0.812, 0.882] | 0.848 [0.812, 0.882] |
| E7 random | 0.319 [0.285, 0.354] | 0.319 [0.285, 0.354] |

Paired E3 differences (after minus before, same 100 worlds, 95% bootstrap CI):
oracle -0.114 [-0.171, -0.065], explorer -0.015 [-0.029, -0.004], random
+0.000 [-0.014, +0.014]. Both E3 folders were played on this branch: the older
`states/eval/episodes` results predate other harness changes, so they are not
the before arm. The oracle loses most because the scripted executor keeps
asking for doors whose only route is hidden until the target expires or is
marked blocked, so episodes end at the decision cap with less progress; the
explorer loses little because region targets are seen frontier tiles. E7 is
unchanged: each candidate call is replayed once from a state whose local
route is already seen.

The conformance talk replay keeps one recorded row apart
(`TALK_NAV_DIFFERENCES`, `sim_runner_check.py`): its recorded approach stood on
a tile that had never been seen, which the seen-only navigator refuses.

## Follow-up (2026-12-09): a blocked target is reported, not retried

`spike/nav_seen_only_check.py` showed episode 6008 spending 1494 of its 1500
steps repeating one `go_to` that the seen-only navigator refuses, and the E3
oracle fell 0.717 -> 0.603. `ScriptedExecutor.act` now reads the recent tool
results (the result text only, never map data): when the same target call has
failed with the same error `NAV_RETRY_LIMIT = 2` times, it returns
`target_blocked(reason)` instead of the call, so the harness ends the target
and re-asks the planner with the `target_blocked` trigger, as it does for a
live model executor. Two is the harness's own related-failure count
(`runner.py:1410`): one refusal may follow a partial walk that revealed a
window, while the same refusal twice cannot change over unchanged seen tiles.
The rule applies only when `enforce_seen` is on; full-map routes are
unchanged. `WorldPlanner` and E3's `OracleArm` also stop naming a label in
`failed_targets` (the veto a model's prompt already shows), so the planner
acts on the trigger instead of re-targeting the same door.

On the audit batch (seeds 6000-6019, both gate settings) the longest run of
one call with the same error was 1500 before and 9 episodes were over the
limit; after it is 2, none are over, and all 10 episodes that reach the limit
were re-asked with `target_blocked`. The three named episodes now stop after
2-8 steps instead of hitting the 1500-step cap. The E3 rerun
(`states/eval/episodes_v3b`, 100 worlds, 95% bootstrap CI) is oracle 0.604
[0.538, 0.668], explorer 0.268 [0.231, 0.304], random 0.156 [0.127, 0.186]:
paired against `episodes_navfix`, oracle +0.000 [-0.004, +0.005], explorer
-0.004 [-0.012, +0.000], random -0.001 [-0.004, +0.000]; against the pre-fix
`episodes_base`, oracle -0.114 [-0.170, -0.066]. The drop is therefore the
seen-only routes themselves, not the retries: the fix removes the wasted
decisions, but the oracle still cannot reach a door whose route has never
been on screen. E7's prompt set is unchanged by this (0/100 worlds differ
when replayed; the stored set already predates the seen-only fix at 24/100),
so E7 stays comparable on the stored prompts.

Provider errors in the same evals (E3, E6, E7, planner data) now go through
one retry rule, `spike/provider_retry.py`: six attempts waiting
30/60/120/240/300 s, then a `ProviderFailed` that is recorded as unscored,
never as a model mistake. The reports count them per arm.

