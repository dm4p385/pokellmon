# Catching port: audit and plan

Audit date 2026-12-20, branch `explorer` (HEAD `9d95395`). No code changed.
Companion design: `docs/catching-labels-design.md`.

## 1. Status

| Piece | State | Where / evidence |
|---|---|---|
| Sim wild encounters | **exists** | `src/pokellmon/sim/game.py:132-145` (pret `wild_encounter.c` constants), `:175` `WildEncounterData`, `:242` `land_slot` (12-slot land table, rate 21), `:666` `start_wild_battle`, `:758-775` wild RNG state, `:1279-1290` per-step encounter check. |
| Sim ball throw + catch formula | **missing on this branch; written on unmerged `t3/b55689af`** | Current `sim/battle.py:1185-1202` `_action_choices` only offers HP items; `:1337-1352` `_use_item` only handles potions. The unmerged commit `1831649` adds `catch_odds`, `shake_threshold`, `ball_shakes`, `_throw_ball` (see §2). |
| Sim party add / PC when full | **partial** | Gift mons are added and a full party is refused, not sent to the PC: `sim/game.py:1748-1763`. No catch path, no PC/box anywhere; `OUTCOME_CODES` lacks `"caught": 7`: `sim/game.py:236`. The unmerged commit adds `caught` outcome, party append, refuses PC (`send to PC not ported`). |
| Worldgen grass / encounter tables | **exists** | `sim/worldgen.py:55-58` `LAND_SPECIES`, `:47-48` `ENCOUNTER_RATE`/`LAND_SLOT_RATES`, `:1267-1278` per-grass-area 12-slot tables, `:1206` `encounters`, `:1327-1334` level cap checks. `WORLDGEN_VERSION = 2` (`:72`), `generate_world` at `:867`. |
| Balls in shops / bag / gifts | **partial (gifts only; no shops, no money)** | `GIFT_ITEMS` includes `POKé BALL` `sim/worldgen.py:91`; `pocket_of` routes balls to `poke_balls` `sim/game.py:326-335`; item gifts are handed into `self.bag` `sim/game.py:1771`; start bag is empty; `SimGame.begin_battle` only reads the `items` pocket `sim/game.py:2000` (so a ball in `poke_balls` is invisible to battles). No shops, `money = 0`. The unmerged commit adds `generate_world(..., catchable=True)` (10 balls in start bag, all wild species pre-marked caught) off by default. |
| Live harness ball use in wild battle | **missing / broken** | `tools.py:312-366` `use_item`: looks up only `state["bag"]["items"]` (`:323`), matches item names without the accent (`POKé BALL` vs `POKE BALL`, `:318-321`), then always presses through a party-target screen (`:350-357`). `state.py:164-167` already parses `poke_balls`, so the ball is visible in state but unusable. `prompts.py:152` offers `use_item` in `battle_menu`; trainer battles would need the ball block. Battle yes/no box (nickname question) is classified at `state.py:442,533`, but no nickname/caught-outcome handling in `tools._settle_battle`. |
| Battle prompt shows catchability info | **partial** | Enemy `HP n%` and status token (with `show_status`): `observation.py:233-241`. Bag lists all pockets incl. `poke_balls` (`observation.py:224-228`) so ball count appears in the Bag line; no dedicated "Balls left" line and no catch-chance/catch-rate hint. |
| Battle solver catch-aware | **missing** | `spike/battle_solver.py:75` `WIN_OUTCOMES` already counts `"caught"` as a win, and `:508` parses only `item:<HP item>`; there is no ball action, no analytic catch probability, no `U(end)` utility; the potion gate (`:290-333`) treats every `item:` as a healing item. |
| Planner "when to go catch" | **missing** | `sim/quest.py:117-135` `Quest` steps are flags only, no catch flag; `oracle.py:268` `rule_battle` fights/throws moves only; `:632` says "Fight wild battles only when necessary"; `worldgen.py` rolls random item gifts that may be a ball (`GIFT_ITEMS`) but never requires or motivates catching; no gym-type sign/NPC. |
| Data or eval for catching | **missing** | `docs/eval-v3.md` has Amendments 1-7 (`:170,237,278,305,329,359,381`); Amendment 5 is E5 stall, not E8. No `spike/eval_catch*.py`; `spike/gen_sft_battle.py:315-349` bags contain potions only. Design doc's "Draft Amendment 5" for E8 must be renumbered (Amendment 8) and E8 seeds 900200-900399 are inside `EVAL_SEEDS` (`worldgen.py:855`) and unused by current evals (`eval_executor.py:81` uses 900100-900200) — confirm before use. |
| Sim catching checks | **exists only on unmerged branch** | `spike/sim_catch_check.py` (708 lines, not on HEAD). |

## 2. Unmerged catching work

- Branch `t3/b55689af` (worktree `.t3/worktrees/pokellmon/t3-b55689af-c7b89cd7ad0f8324`), commit `1831649` "Port Poke Ball catching to the simulator" (2026-12-10), parent `a542d03` — 10 days behind `explorer`; also two commits ahead of `t3/sim-catch-pokemon`, which was reset to `a542d03` (empty branch, ignore).
- Contents (7 files, +1173/-25):
  - `sim/battle.py`: exact pret `Cmd_handleballthrow` odds (`catch_odds`), BIOS sqrt (`math.isqrt`), 4-shake loop (`ball_shakes`), ball action `item:<BALL>` in `_action_choices`, `_throw_ball` script (used text, 4 escape texts, Gotcha, trainer block, `finishturn` on catch vs `finishaction` on failure, nickname NO, party append, outcome `"caught"`). Refuses: Master/contextual/Safari balls, `odds == 0`, dex registration for unseen species (unless in `dex_caught`), nickname YES, full party (PC), ball animation timing.
  - `sim/screens.py`: `BagScreen` (3 battle pockets, per-pocket cursor, USE/CANCEL submenu, measured input windows `BAG_OPEN_VISIBLE/ACCEPT`, `BAG_SWITCH_FRAMES=13`, `BAG_CLOSE_FRAMES=67`, `BAG_USE_FRAMES=72`).
  - `sim/game.py`: bag-screen plumbing, `OUTCOME_CODES["caught"]=7`, `caught_species`, battle bag from all pockets, nickname prompt, item removal from bag.
  - `sim/worldgen.py`: `SimWorld.bag`, `SimWorld.caught_species`, `generate_world(..., catchable=False)` putting 10 Poké Balls in the start bag and marking wild species caught.
  - `tools.py`: pocket-aware `use_item`, accent-insensitive name match, skip party-target screen for ball ids `{2,3,4}`.
  - `spike/sim_catch_check.py` and 6 rows appended to `docs/design/sim-fidelity-ledger.md`.
- Mergeability: `git merge-tree HEAD 1831649` reports content conflicts only in `src/pokellmon/sim/battle.py` and `src/pokellmon/sim/worldgen.py` (both files moved a lot: status conditions, move types, v2 required gift, worldgen_version). `tools.py`, `game.py`, `screens.py` apply cleanly.
- Checks run in its worktree (ROM + `states/wild_menu.state` present):
  - `--only formula`: **PASS**, 125 seeded throws, 0 mismatches vs mGBA seed-for-seed (threshold -1/0/+1 boundary seeds).
  - `--only bag`: **PASS**, 21 keys, 0 mismatches vs `gBagMenuState`.
  - `--only flow`: **PASS**, 3 calls, 8/16 seeds follow, 0 mismatches, 0 refused.
  - `--only controls`: **PASS**, all 5 red controls caught (rounded sqrt, RNG without VBlank offset, bag opening 8 frames late, wrong pocket order, dex screen not skipped).
- Usable? **Yes, as the base of step 1**, after rebase + a default-off switch. One trap: `GIFT_ITEMS` already includes `POKé BALL`, so existing worlds can have a ball in `poke_balls`; once `Battle.begin_battle` reads all pockets, those worlds would gain ball choices and change existing datasets/eval replays unless ball actions are gated off by default.

## 3. Implementation plan

All steps behind default-off switches. Existing datasets must replay byte-exact with every switch unset (regression: `spike/sim_play_check.py`, `spike/sim_world_check.py`, `spike/sim_runner_check.py`, `spike/sim_battle_check.py` plus existing data checks).

### Step 1 — Land the catching port cleanly (rebased, default off)
- **Files:** `sim/battle.py`, `sim/screens.py`, `sim/game.py`, `sim/worldgen.py`, `tools.py`, `docs/design/sim-fidelity-ledger.md`, `spike/sim_catch_check.py`.
- **Changes:** cherry-pick/rebase `1831649`; resolve `battle.py` (keep new status/move code; insert `catch_odds`/`ball_shakes`/`_throw_ball` and ball choices) and `worldgen.py` (keep v2 flow and `worldgen_version`; add `catchable` only as an extra parameter); add switch **`POKELLMON_SIM_CATCH`** (constructor `balls_enabled=False` / world `catch_enabled=False`): when off, `_action_choices` never includes ball items, `item:<BALL>` is refused, `generate_world(catchable=...)` unchanged, and `game.begin_battle` bag reading stays items-only (or ball pickup from `poke_balls` does not change choices — verify old worlds byte-exact).
- **Exactness:** `battle_script_commands.c` `Cmd_handleballthrow`, `sBallCatchBonuses`, `Cmd_givecaughtmon`, `Cmd_finishturn`/`Cmd_finishaction`; `data/battle_scripts_2.s` `BattleScript_ThrowBall`, `_SuccessBallThrow`, `_ShakeBallThrow`, `_TrainerBallBlock`; `include/battle_controllers.h` `BALL_3_SHAKES_SUCCESS`; BIOS `Sqrt`; `item_menu.c` `Task_BagMenu_HandleInput`, `item_use.c` `BattleUseFunc_PokeBallEtc`. Checks: full `sim_catch_check.py` (all 4 sections, finish controls) + unchanged old checks with switch off.
- **Landed (2026-12-20):** on branch `catching-port`, behind `POKELLMON_SIM_CATCH=1` (off by default): ball choices and `item:<BALL>`, the battle bag, caught-mon party add, pocket-aware `use_item`, and `generate_world(catchable=True)`. With the switch unset, worlds, scripted play, battle logs and prompts are identical to `9d95395` (`spike/sim_catch_off_check.py`); `spike/sim_catch_check.py` passes all sections with the switch on.
- **Size:** 1 day (mostly conflict resolution and rerunning emulator checks).

### Step 2 — Caught mon, dex/nickname, full-party decision
- **Files:** `sim/battle.py`, `sim/game.py`, `spike/sim_catch_check.py`, `spike/sim_runner_check.py`, `docs/design/sim-fidelity-ledger.md`.
- **Changes:** finish `caught` outcome wiring (`OUTCOME_CODES`, no EXP/evolution on catch, party sync back to `game.mons`, bag writeback), set dex seen/caught flags on catch, decide full-party policy: recommend a world-level `pc` list (pret `SendMonToPC`) recorded in world state, invisible to party screens until a PC UI exists (or refuse with a clear `SimUnsupported` for v1 and document). Add switch **`POKELLMON_SIM_CATCH_PC`** (or fold under `catch_enabled` with `full_party="pc"|"refuse"`). Nickname YES stays refused.
- **Exactness:** `battle_script_commands.c` `Cmd_trysetcaughtmondexflags`, `Cmd_displaydexinfo`, `Cmd_trygivecaughtmonnick`, `Cmd_givecaughtmon`; `pokemon.c` `GiveMonToPlayer`, `SendMonToPC`; `battle_controller_opponent.c` `SetOpponentMonData` (HP/status kept); `pokedex_screen.c` registration.
- **Landed (2026-12-21):** on branch `catching-step2`, behind `POKELLMON_SIM_CATCH=1` (off by default): the caught wild `Mon` joins the party with its current HP and status and the stats/moves/level the wild generator gave it (`battle.py` `give_caught_mon`); a full party sends it to a world-level flat `SimGame.pc` list, box 1 first, 30 slots per box (`SendMonToPC`, PP restored) with the `Someone's PC` / `BILL'S PC` transfer text (`not_someones_pc` flag); a catch registers seen+caught dex flags (`Battle.dex_seen`/`dex_caught`, synced to `SimGame.seen_species`/`caught_species`), printing the data-added line for a new species and skipping the dex registration screen; the wild battle start marks the foe seen. `sim_catch_party_check.py` covers room, full party, dex flags and one red control per section; `sim_catch_off_check.py` still passes unchanged.
- **Size:** 0.5-1 day.

### Step 3 — Catch-enabled synthetic worlds
- **Files:** `sim/worldgen.py`, `sim/worldgen` gift/encounter code, `sim/quest.py` (only if catch quests), `spike/sim_world_check.py`, `spike/sim_play_check.py`.
- **Changes:** `generate_world(seed, catch_enabled=False, catch_balls=5)` with `WORLDGEN_VERSION = 3` only when enabled (world records `catch_enabled`, `catch_balls`); guaranteed ball gift before first grass (or start bag as port does); scarcity variant 2 balls; grass tables already exist — bias species toward catch-motivating ones (Mankey/Caterpie line for Brock, warm bodies when party < 3, duplicate types); optionally in-world gym-type sign/NPC for observable coverage; worldgen currently gives no shops/money. Switch **`catch_enabled` / `POKELLMON_WORLD_CATCH`**. Off: `worldgen_version=2` worlds identical.
- **Exactness:** none required (world design, not a FireRed mechanic); land encounter tables/rates still must match `wild_encounters.json` slot rates (`worldgen.py:47-48`) and `sim_world_check.species_and_items`.
- **Landed (2026-12-21):** on branch `catching-step3`, behind `POKELLMON_SIM_CATCH=1` and `generate_world(..., catch_enabled=True, catch_balls=5)` (or `worldgen_version=3`), off by default with v2 worlds and v1/v2 fixtures byte-identical (`sim_catch_off_check.py`, `worldgen_version_check.py`). Catch worlds (no shops/money; gifts only) choose a gym type, a leader party of that type and a starter weak to it (2x+); add a `catch_hint` NPC in the home saying a counter type "would do well against this gym"; replace the first required mon gift with a `catch_giver` who hands over `catch_balls` (default 5) POKé BALLs via the new `item:NAME:qty` gift form; make route grass dense and draw its 12-slot tables (real catch rates, 3-5 varied player-allowed first-stage species, counter-type species present) from `CATCH_WILD_SPECIES`. `spike/sim_catch_world_check.py` (200 seeds) passes: grass 200/200, balls before gym 200/200, hint 200/200, starter weak/leader typed 200/200, leak_filter 105 unique new NPC lines 0 rejected, scripted `rule_battle` player with ball throws catches in 167/200 (83.5%), and red controls (mutated hint/gift/encounters fail; no-ball world 0 catches). `sim_catch_check.py` and `sim_catch_party_check.py` pass with the switch on; the 55 other spike checks pass.
- **Size:** 1 day.

### Step 4 — Live harness: throw balls in real FireRed wild battles + prompt
- **Files:** `src/pokellmon/tools.py`, `src/pokellmon/observation.py`, `src/pokellmon/prompts.py`, `src/pokellmon/state.py` (if nickname box needs it), `src/pokellmon/runner.py`, new `spike/live_catch_check.py`.
- **Changes:** port the pocket-aware `use_item` (accent-insensitive names, bag pocket navigation, no party-target screen for ball ids), handle trainer ball block (turn not used, message), handle nickname question (`choose("no")`), caught outcome in `_settle_battle` (situation/outcome, party grows, reward/EXP absent), ball count consumed; prompt: add `Balls: POKé BALL xN` line in battle info and optional catch-chance estimate computed from pret's integer formula/status/HP% (information rule: catch rate is hidden in game, so show only a qualitative/estimated chance or computed-from-species value only if accepted; recommend showing HP%, status, balls left and no hidden catch rate by default). Switch **`RunConfig.battle_balls`** (`POKELLMON_BATTLE_BALLS`) and **`RunConfig.show_catch_info`** (`POKELLMON_SHOW_CATCH_INFO`), both off.
- **Exactness:** same pret functions as step 1; emulator checks on `states/wild_menu.state` (bag navigation, used/escape/Gotcha texts, nickname NO, turn rules, trainer block) following `sim_catch_check.py` style; new red controls for wrong pocket order / missing target-screen skip.
- **Size:** 2 days (emulator timing/text checks dominate).

### Step 5 — Catch-aware battle solver, labels and rule oracle
- **Files:** `spike/battle_solver.py`, `spike/gen_sft_battle.py`, new `spike/catch_rule.py` (or in solver), `spike/battle_solver_check.py`, `spike/gen_sft_battle` checks, `docs/catching-labels-design.md` reference.
- **Changes:** add ball actions `item:<BALL>` to solver action set when switch on; call `sim.battle.catch_odds`/`ball_shakes` (never reimplement); analytic `Q(b) = P_catch * P_badge(party + caught) + (1-P_catch) * V(after failed ball) - ball_price`; utility `U(end) = P_badge(party, bag) - ball_price*balls_used - hp_weight*hp_lost`; add `P_badge` heuristic (party size, level gap, HP fraction, type diversity, potions/balls; no hidden leader data); separate ball rank from the potion gate (`WIN_OUTCOMES` already includes `caught`); scenario generator bags with balls; depth 2 / ~30 draws, margin filter; rule oracle for easy cases (party < 3, non-duplicate type, HP <= 1/3, ball reserve, never trainers); labels written with switch tag. Switch **`POKELLMON_SOLVER_CATCH`** (default off; existing battle pools/keys unchanged).
- **Exactness:** pret `Cmd_handleballthrow` formula via the port; verify `P_catch` against 10,000 simulated throws at fixed states (design §4.2, red/green MC CI); trap semantics of `_heal_choice`/potion gate for `item:POKé BALL`.
- **Size:** 3-4 days (includes label dry run + 50-label replay audit).

### Step 6 — Planner "go catch" situations
- **Files:** `sim/quest.py`, `sim/worldgen.py`, `sim/runner.py`, `oracle.py`/`plan.py`, `spike/gen_sft_planner.py`, `spike/gen_sft_planner` checks, `spike/sim_runner_check.py`.
- **Changes:** add optional catch quest/objective type to the synthetic `Quest` grammar (e.g. flag set on first catch / catch N distinct, or party-size objective) so planner credit can see catches; planner trigger situations: party empty/weak (`party < 3` or below gym guarantee), lacks type coverage, ball gift in bag, grass on route; worldgen places catch quests and a gym-type clue (sign/NPC) when `catch_enabled`; oracle planner routes to grass when a catch is needed; executor battle uses ball tools from step 1/4. Switch **`POKELLMON_PLANNER_CATCH`** (and world `catch_enabled`).
- **Exactness:** none against pret (synthetic); determinism and replay-exactness of existing planner worlds with switch off.
- **Size:** 3 days.

### Step 7 — E8 evaluation and pre-registration
- **Files:** `docs/eval-v3.md` (new **Amendment 8**, superseding the design doc's mislabelled "Draft Amendment 5"), new `spike/eval_catch.py`, `spike/eval_catch_check.py`, optionally `explorer` source wiring.
- **Changes:** pre-register E8 before scoring: 200 held-out worlds seeds 900200-900399 (confirm unused; inside `EVAL_SEEDS`), `catch_enabled` v3 with guaranteed 5-ball gift (scarcity 2-ball secondary); arms never-catch, always-catch, rule, solver-utility, SubQ, prompted 9B, SFT 9B; primary paired badge rate vs never-catch (bootstrap 10k, seed 0); secondary gym entry/win, catches/ball, balls/episode, whiteout, quest progress, team components at gym entry; informative worlds filter; record switches/catch setting on every row.
- **Exactness:** synthetic-only, no FireRed states; seeds held out from data generators.
- **Size:** 1.5 days (model arms extra wall time).

Total: **~12-15 person-days** (about 2.5-3 working weeks), of which the rebased port (step 1-2) is ~2 days and live harness verification ~2 days.

## 4. Risks and open questions

- **Rebase drift:** the port commit is from 2026-12-10; `battle.py` (+216 lines) and `worldgen.py` (+73 lines) changed since; conflict resolution must be checked with the full emulator suite, not just `sim_catch_check`.
- **Default-off trap:** existing worlds can contain a `POKé BALL` gift (`worldgen.py:91`), so merging the port without a gate would change old world replays and remove the battle-BAG refusal; the switch must gate ball choices and bag reading.
- **Full party / PC:** simulator has no PC; decide refuse vs world `pc` list before E8 (design's open question).
- **Dex screen:** simulator refuses Pokedex registration for a new species; current port works by pre-marking all wild species caught in catchable worlds. In live FireRed the dex screen and nickname keyboard after a catch must be advanced by the harness (needs check).
- **Unmeasured timings:** ball animation duration / held frame count and `gBattleResults`, caught mon's held item/OT/met data are not modelled (ledger notes).
- **Hidden information:** catch rate is never shown in game; the labeler may use it but the prompt must not leak it; type coverage for the gym is unlearnable unless worldgen exposes the gym type in-game.
- **Value calibration:** `P_badge`/team value `v` and ball price decide whether labels say "catch all" or "never catch"; need paired rollouts before scaling labels; if `v ≈ 0`, the design's own conclusion is "do not catch".
- **Balls not ported:** Master Ball, Net/Nest/Timer/etc., Safari ball, `odds == 0` are refused; only Poké/Great/Ultra early-game balls matter.
- **Planner credit:** unless quest grammar gets a catch objective, planner outcome credit cannot see catches at all; E8 uses scripted executor + quest-oracle planner, which also must be able to use a caught mon.
- **E8 numbering and seeds:** design doc's Amendment 5 collides with existing Amendment 5; use Amendment 8; verify 900200-900399 are unused by every generator (currently `eval_executor.py:81` stops at 900200).
- **SubQ teacher labels:** deferred until E8 shows solver labels underperform (design decision).
