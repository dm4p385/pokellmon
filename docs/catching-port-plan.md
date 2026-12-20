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
- **Landed (2026-12-21):** on branch `catching-step5`, behind `POKELLMON_SOLVER_CATCH=1` (and `POKELLMON_SIM_CATCH=1`; off by default): `sim.catch_probability` reuses the ported odds/shake threshold; `spike/battle_solver.py` values ball actions by U with the analytic catch branch and a 0.10 utility margin, keeping the potion gate for healing items and excluding balls in trainer battles; `spike/catch_rule.py` is the easy-case rule oracle and calibration arm; `spike/calibrate_catch_value.py` calibrated `CATCH_TEAM_VALUE = 0.18` (100 paired worlds, seeds 0-99, 18.8 s, ratio 0.1808, bootstrap 95% CI [0.0447, 0.3636], badge rate 11.0% never vs 13.0% catch-first; evidence in `docs/catching-labels-design.md` section 5); `spike/gen_sft_battle.py play-solver-catch` produced 268 pilot rows in `states/sft/battle_catch_pilot/` (throw 15.7%, weaken 21.6%, attack 30.6%, run 13.1%, switch 19.0%; 1191 keyed decisions below margin, 406 wrong actions all >= 0.1002 below best). `spike/solver_catch_off_check.py` passes against `f361dbf` with both switches off; `spike/solver_catch_check.py` passes 32/32.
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

### Step 5b — Recalibrate team value with a realistic catch arm (2026-12-21)
- **Status:** landed on branch `catching-step5b`, default-off switches unchanged.
- **Why:** step 5's 100-pair calibration had a CI including zero and a catch arm that threw one ball on the first wild battle only (and its harness run did not enable `POKELLMON_BATTLE_BALLS=1`, so its episode ball tool call was refused; the hook could also see solver-simulation catches). Superseded, old numbers kept above.
- **Calibration** (`spike/calibrate_catch_value.py`, `POKELLMON_SIM_CATCH=1`, seeds 0-2999, 3,000 paired catch-enabled v3 worlds, 10 workers, 783.6 s): never fast solver vs realistic catch arm (catch-aware rule oracle `catch_rule.catch_rule_label` deciding weaken/status/throw across all wild encounters until one mon is caught, then the same fast solver); plus ordinary v2 world same seed/gates for the same player. Catch success 2245/3000 = 74.83% (Wilson [73.25%, 76.35%]); badge rate never 191/3000 = 6.37% (Wilson [5.55%, 7.30%]) vs catch 228/3000 = 7.60% (Wilson [6.71%, 8.60%]); paired difference +0.0123, bootstrap 95% CI [+0.0037, +0.0210] (107 better, 2823 tie, 70 worse); fitted team value 0.0835, bootstrap CI [0.0370, 0.1311]; chosen `CATCH_TEAM_VALUE = 0.08`. Ordinary v2 badge rate 1058/3000 = 35.27% (Wilson [33.58%, 36.99%]); v2 minus catch-world never +0.2890 [+0.2713, +0.3077]: catch worlds are much harder for this player (72.8% whiteout in never vs 29.3% in v2), so the effect is real but small and measured only in catch worlds; the player is the bottleneck.
- **Pilot regenerated** at 0.08 (`POKELLMON_SIM_CATCH=1 POKELLMON_SOLVER_CATCH=1 POKELLMON_BATTLE_BALLS=1 spike/gen_sft_battle.py play-solver-catch 600000-600399 10`): 399 battles, 1404 keyed, 31 informative (vs 268 at 0.18), 1373 below margin; shares throw 1 (3.2%), weaken 6 (19.4%), attack 6 (19.4%), run 12 (38.7%), switch 6 (19.4%); gap < 0.02: 14/31 (45.2%), median 0.0398. Existing battle labels keep near-ties (v5 median best-second win-rate gap 0, 64.3% < 0.02; only honest-audit rows dropped via `battle_label_drops.json`); recommendation: keep and mark the 14 near-tie rows multi-acceptable, do not drop; scale the pilot before SFT.
- **Checks:** `spike/solver_catch_check.py` 32/32 with switches on (section 3 depth-2 weaken fixture uses explicit team_value=0.18 where weaken-then-throw pays; section 2 low-HP fixture uses a level-8 foe so throw is right at the calibrated 0.08); `spike/solver_catch_off_check.py` PASS against `f361dbf` and `spike/sim_catch_off_check.py` PASS against `9d95395` with switches off.

### Step 5c — Rebalance catch worlds around real counters (2026-12-21)
- **Status:** landed on branch `t3/catching-step3b`, switches still
  default-off (`POKELLMON_SIM_CATCH`, `POKELLMON_SOLVER_CATCH`,
  `POKELLMON_BATTLE_BALLS`). Worldgen v1/v2 output stays byte-identical
  (`spike/sim_catch_off_check.py`, `spike/worldgen_version_check.py`).
- **Diagnosis of the existing v3 worlds** (seeds 0-2999, 3,000 worlds, old
  `generate_world(seed, catch_enabled=True, battle_gates=seed % 2)`):
  - The hinted counter type is in the first route's encounter table in
    3000/3000 worlds, but its share of land encounters is low: mean 21.79%,
    median 16.0%, minimum 14% (the 20/20/10/10/... slot table gave the forced
    last species only 14-25% of encounters).
  - Counter levels are low: first-route counter minimum is 2 in 2615/3000
    worlds (3 in 385); its maximum is 2/3/4/5 in 24/363/1284/1329 worlds. The
    gym leader's highest level is 4/5/6/7 in 605/1249/925/221 worlds, so the
    first-route counter can even reach the leader's level in only 1073/3000
    worlds (35.8%).
  - Type label != working counter: only 244/3000 worlds (8.13%) have any
    first-route counter species that knows a damaging move of the hinted
    type by level 8. Most counter species had Normal/status moves only
    (Cubone Growl/Tail Whip, Shuckle Constrict, Geodude Tackle/Defense Curl,
    Mareep Tackle, Swinub Tackle, etc.), so they did not actually threaten
    the leader.
  - The catch giver replaced the v2 required second-mon gift: 2243/3000
    worlds (74.8%) had no mon gift at all and the same 2243 worlds had a
    one-mon leader team; 757 had two mons.
  - Episode diagnosis on seeds 0-299 (old v3 worlds, catch arm = catch rule
    until one catch then fast solver; never arm = fast solver): never-catch
    gym entry 99/300 (33.0%), badge 27/300 (9.0%; 191/3000 = 6.37% in the
    full run); catch arm caught 240/300 (80.0%), gym entry 86/300 (28.7%),
    badge 24/300 (8.0%; 228/3000 = 7.60% full). Gym win rate among entries
    was 27.3% never vs 27.9% catch. The caught mon was in the party at the
    gym fight in 82/86 catch-arm gym entries (95.3%), but the fast solver
    explicitly chose switch in only 4/82 gym battles (4.9%); the caught mon
    became active in 26/82 (31.7%), mostly on the forced send-out after the
    starter fainted.
- **Changes:**
  - `_catch_plan` now requires the counter species to know a damaging move of
    the hinted type by `WORLD_MAX_LEVEL` (so the hint names a working counter:
    Flying vs Grass gym, Grass vs Rock/Ground/Water/Ice gyms), keeps starters
    from sharing a type with or being weak to the counter species, and keeps
    the partner gift off those types too.
  - Catch-world grass puts the counter species in the top three slots (rates
    20, 20 and 10: 50% of wild encounters) at leader level; other slots stay
    varied; species of the hinted type without a useful move of that type are
    kept out of the catch-world wild pool. Only the catch RNG stream is used,
    so the base v2 layout/draws (and solvability) are unchanged.
  - The catch giver hands over the v2 partner mon as an extra gift on the
    same NPC (part of the same talk, through the catch RNG stream), restoring
    a guaranteed two-mon party on the quest path at the gym; catch-world
    leader levels are one lower (`top + 1`) to keep the weak-starter gym
    plausible without being hopeless.
  - `game.begin_battle` records `battle_order` with the active mon first even
    when the lead is not party slot 0, **only behind `POKELLMON_SIM_CATCH=1`**;
    ordinary v1/v2 worlds keep the old `None` order so old replays stay
    identical. In the catch arm this lets forced party screens work after
    the starter fainted and the caught counter is the lead.
  - `spike/calibrate_catch_value.py`'s catch arm now follows the in-game hint:
    only catches a wild mon of the hinted type (recording `hint_skips`), and
    lets the fast solver play other wild battles.
- **Final calibration** (`spike/calibrate_catch_value.py`,
  `POKELLMON_SIM_CATCH=1`, seeds 0-2999, 3,000 paired worlds, 10 workers,
  1386.3 s wall; catch arm follows the hint and uses the catch rule until
  one hinted-type mon is caught, then the fast solver; solver catch value
  off inside the rollouts):

  | arm / world | badges / n | rate (95% Wilson CI) |
  |---|---:|---:|
  | never-catch, rebalanced catch v3 | 583 / 3000 | 19.43% [18.06%, 20.89%] |
  | catch-hinted rule, rebalanced catch v3 | 804 / 3000 | 26.80% [25.25%, 28.41%] |
  | never-catch, ordinary v2 | 1071 / 3000 | 35.70% [34.00%, 37.43%] |

  Catch success 2032 / 3000 = 67.73% (Wilson [66.04%, 69.38%]); mean throws
  per pair 0.833 (1.205 among caught pairs); mean caught-mon quality 0.2837.
  Paired badge difference (catch minus never, all pairs): mean +0.0737,
  bootstrap 95% CI [+0.0607, +0.0867] (10,000 resamples, seed 0); 315 pairs
  catch better, 2591 tie, 94 catch worse. Among caught pairs: +0.1152
  [+0.0969, +0.1339]. Fitted pooled ratio team value = **0.406**, bootstrap
  95% CI [0.3407, 0.4720]; `CATCH_TEAM_VALUE = 0.406` in
  `spike/battle_solver.py`. Stop causes: never whiteout 1648 (54.9%),
  stuck 709, quest done 583; catch whiteout 1405 (46.8%), quest done 804,
  stuck 709 (the previous v3 never rate was 6.37% with 72.8% whiteout).
- **Label pilot** regenerated with the new value and worlds
  (`POKELLMON_SIM_CATCH=1 POKELLMON_SOLVER_CATCH=1 POKELLMON_BATTLE_BALLS=1
  spike/gen_sft_battle.py play-solver-catch 600000-600399 10`): see
  `docs/catching-labels-design.md` section 5c for the report.
- **Old-data replay proof against `0cabb5d` with switches off:** planner
  prompts `8078/8078` byte-identical in 150 worlds both sides;
  `planner_subq_v4`; battle solver v5 `3890/3892` byte-identical prompts
  (the same two pre-existing mismatches at seed 50186 decisions 4 and 7 on
  both sides); E3 oracle replays 100/100 worlds identical on every
  non-commit/timing field (stops 38 policy exhausted, 32 whiteout, 19 quest
  done, 10 decision cap, 1 SUMMARY refusal); `sim_play_check --seeds 300`
  identical output on 600 ordinary worlds (same stop counts and ALL PASS).
  With the catch switch on, 10 sampled seeds of `calibrate_catch_value.py`
  replay their stored `calibration.json` rows exactly (10/10), so the
  3,000-pair numbers stand. Caught mon use on the new 300-seed catch arm:
  caught mon in party in 110/134 gym entries; explicit switch to it 31/110
  (28.2%) vs 4/82 before; active at least once 56/110 (50.9%) vs 26/82
  before.
- **Checks:** `spike/sim_catch_off_check.py`, `spike/solver_catch_off_check.py`,
  `spike/worldgen_version_check.py` pass; with the switches on
  `spike/sim_catch_world_check.py` (200 seeds, 178/200 scripted catches),
  `spike/solver_catch_check.py` (32/32; section 4.1 pins `team_value=0.08`
  because the `LOW_FOE` gap at 0.406 is 0.108, just above the 0.10 margin),
  `spike/sim_catch_check.py` and `spike/sim_catch_party_check.py` pass.
  The remaining `spike/*_check.py` scripts pass except the known base
  failures/timeouts and `sim_battle_screen_check.py`, whose
  `battle_state_match` (0/97) also fails on HEAD `0cabb5d` (its prompt and
  forced-action sections pass).
