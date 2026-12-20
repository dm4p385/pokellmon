# Catching labels: throw, fight or weaken

Design doc, written 2026-12-10 on branch `t3/catching-labels-design`. No
simulator code. It assumes the catching port (another agent) exists and that
the ported ball mechanics are exact against emulator recordings; this doc does
not re-derive them. Every label here is computed in the simulator on generated
worlds: no FireRed state is ever training data (`docs/eval-v3.md`, common
rules).

## Summary

- A caught mon is worth something only through the next boss: in the
  whiteout diagnosis, the gym leader is the dominant cause of lost episodes
  and the player's loss rate falls steeply with party size (76% lost with one
  mon in the v1 sample; 47.6% with two and 21.2% with three in v2;
  `docs/whiteout-diagnosis.md`). So catching should be valued in
  **badge-probability units**, not in "battle won" units.
- The catch decision is a battle decision (throw / weaken then throw /
  attack / run / switch), so it belongs in the battle situation, next to the
  solver, not in the planner's quest-target labels.
- Recommended: a **catch-aware solver** for the tactical decision, with the
  one strategic term (what a caught mon is worth) **calibrated by paired
  episode rollouts**; the **rule oracle** only for easy cases and as the E8
  calibration arm; **teacher labels deferred** until E8 shows the solver
  labels are not enough.
- Minimal first version: pre-register E8 first, then one team-value
  parameter, the analytic catch chance from pret, 50-100 training worlds and
  a margin filter. Stop and reassess before scaling.

## 1. The decision structure in FireRed's early game

### 1.1 Where the decision sits

In the harness, a wild encounter is a **battle situation**: the model (the
executor in live runs) sees the battle prompt and picks one tool call
(`fight(slot)`, `switch(slot)`, `use_item(item, target)`, `run()`), and code
carries it out. The planner decides where to go; it does not decide whether to
throw a ball. This is the same split as `docs/situation-spec.md`: the model
owns the battle decision, code owns movement and menus.

| Decision point | What the prompt shows | Options | Who decides in the harness | Eval | Data source |
|---|---|---|---|---|---|
| A wild battle starts | species, level, enemy HP %, status, your party and HP, bag, your moves | fight, ball, run, switch, potion | model (executor); solver/rule as calibration | E8 (new) | generated worlds |
| Each turn of a catchable battle | as above, updated | as above | model | E8 | generated worlds |
| After a failed ball | enemy HP %, balls left | throw again, weaken, attack, run | model | E8 | generated worlds |
| After a catch | new mon (species, level, HP, status), party count | keep as is, switch it in, heal later | model/harness (party screen) | E8 secondary | generated worlds |
| Whether to go looking for catches | map, grass, party, balls | route choice | planner | E3 (quest progress) | generated worlds |

The last row is out of scope for v1: the quest grammar has no "catch a mon"
flag (`src/pokellmon/sim/quest.py`), so a catch is never a quest step and the
planner's outcome credit cannot see it directly. Catching is an action that
changes the **party**, which changes the last battle of the quest, the gym.

### 1.2 Mechanics that matter

**The throw.** pret `pokefirered`, `src/battle_script_commands.c`,
`Cmd_handleballthrow`
(<https://github.com/pret/pokefirered/blob/master/src/battle_script_commands.c>).
The game computes, all in integer arithmetic:

```
a = (catchRate * ballMultiplier / 10) * (3*maxHP - 2*HP) / (3*maxHP)
if status is sleep or freeze:  a *= 2
if status is poison, burn, paralysis or toxic:  a = a * 15 / 10

caught if a > 254
else b = 1048560 / floor(sqrt(floor(sqrt(floor(16711680 / a)))))
     P(catch) = (b / 65536)^4
```

- `catchRate` is the species' base catch rate (`src/data/pokemon/species_info.h`,
  `.catchRate`): Pidgey and Rattata 255, Mankey and Pikachu 190, Metapod and
  Kakuna 120, Butterfree, Beedrill, the starters and Onix 45.
- `ballMultiplier` is in tenths: Poké Ball 10, Great Ball 15, Ultra Ball 20
  (`sBallCatchBonuses` in the same file). Conditional balls (Net, Nest, Timer
  ...) are a switch in the same function, 10 to 40; only the three plain balls
  matter early.
- The four shake checks are `BALL_3_SHAKES_SUCCESS` in
  `include/battle_controllers.h`, an enum whose value is 4
  (<https://github.com/pret/pokefirered/blob/master/include/battle_controllers.h>).
  This is worth stating because the commonly quoted Gen III-IV formula also
  uses four checks; the pret loop is the authority for FireRed.
- Cross-check, independent sources:
  <https://pokemon.fandom.com/wiki/Catch_rate>,
  <https://www.dragonflycave.com/mechanics/gen-iii-iv-capturing>,
  <https://www.smogon.com/ingame/guides/capture_mechanics>,
  <https://infinitycalculator.com/gaming/pokemon-catch-rate-calculator>.
  They agree on the formula and the `a/255` approximation of the final
  probability. Bulbapedia's
  <https://bulbapedia.bulbagarden.net/wiki/Catch_rate> is the standard page
  but refuses automated fetches (403), so it is not cited as read.

Illustrative probabilities (Poké Ball, no status, `maxHP = 20`; the integer
steps quantise them, so exact numbers for a real mon differ a little):

| species (catch rate) | full HP | half HP | quarter HP | 1 HP | asleep at half |
|---|---:|---:|---:|---:|---:|
| Pidgey/Rattata (255) | 33.7% | 78.5% | 100% | 100% | 100% |
| Mankey/Pikachu (190) | 28.0% | 50.3% | 62.4% | 78.5% | 100% |
| Metapod/Kakuna (120) | 16.8% | 33.7% | 41.0% | 50.3% | 78.5% |
| Butterfree/starter (45) | 6.2% | 12.3% | 16.8% | 19.8% | 28.0% |

The shape matters for labelling: for common species, one or two hits of
damage already saturate the catch chance; for rare species, weakening and
status are the only way to make a throw worthwhile, and even then a catch is
a coin flip at best. A Great Ball (1.5x) multiplies `a`, not the final
probability.

**Other mechanics that shape the decision** (all from pret sources above
unless marked):

- **Trainer battles refuse balls** (`Cmd_handleballthrow`: the trainer branch
  jumps to `BattleScript_TrainerBallBlock`). The gym is a trainer battle, so
  a catch can only pay off later.
- **A failed ball costs the turn**: the shake script ends with
  `finishaction` (`data/battle_scripts_2.s`), so the wild mon still acts.
- **A successful catch gives no EXP**: `BattleScript_SuccessBallThrow` sets
  `gBattleOutcome = B_OUTCOME_CAUGHT` and finishes; there is no `getexp`.
- **The caught mon is the enemy party mon**: HP, status and held item are
  kept (`Cmd_givecaughtmon` calls `GiveMonToPlayer(&gEnemyParty[...])`). A
  target weakened to 1 HP joins at 1 HP. If the party is full it goes to the
  PC; the simulator has no PC, so the port has to decide what a full-party
  catch does (open question for the port, not for this doc).
- **Ball supply is finite.** Poké Ball 200, Great Ball 600, Ultra Ball 1200,
  Potion 300 (`src/data/items.json`). Oak gives 5 with the Pokédex, and 5 more
  after the Route 22 rival if you have none
  (`data/maps/PalletTown_ProfessorOaksLab/scripts.inc`); Viridian Mart sells
  Poké Balls, Potions, Antidotes and Paralyze Heals
  (`data/maps/ViridianCity_Mart/scripts.inc`). In the generated worlds there
  are **no shops and no money** (`src/pokellmon/sim/worldgen.py`; `money` is 0),
  and balls can only arrive as gift items (`GIFT_ITEMS` already lists
  `POKé BALL`). So in training worlds ball scarcity is set by worldgen, and
  the design has to say what it is.
- **The early wild pool is thin.** FireRed land encounters
  (`src/data/wild_encounters.json`): Route 1 Pidgey/Rattata L2-5, Route 2 the
  same plus Caterpie/Weedle L4-5, Route 22 Rattata/Mankey/Spearow L2-5,
  Viridian Forest Caterpie/Weedle/Metapod/Kakuna/Pikachu L3-6. Nidoran is not
  in any of those: in FireRed it is on Route 3, beyond Pewter (whether the
  badge is strictly required to get there is not checked here), so the
  Nidoran Double Kick answer is not reliably available before Brock.
- **Brock** has Geodude L12 and Onix L14 (`src/data/trainer_parties.h`,
  `sParty_LeaderBrock`). Rock/Ground takes 4x from Grass and Water, 2x from
  Fighting and Ground, 0x from Electric (the project's type chart,
  `pokellmon.data.type_multiplier`). Useful pre-Brock catches: **Mankey**
  (Low Kick at L6; Onix weighs 210 kg, so Low Kick is 120 BP on it, 40 on
  Geodude at 20 kg, `pokedex_entries.h` and `sWeightToDamageTable`),
  **Caterpie to Butterfree** (Confusion at L10, Sleep Powder at L15, both in
  `src/data/pokemon/level_up_learnsets.h`), and a second body in general.
  Pikachu is useless against Brock.
- **The catching tutorial** in Viridian City is a scripted
  `StartOldManTutorialBattle` (`data/maps/ViridianCity/scripts.inc`): a
  one-off story event, never training data under the project's data rules
  (`docs/milestones.md`).

### 1.3 What makes a catch good

Decompose the value of a caught mon into terms the prompt can actually show
(the information rule: the model sees only what a player has seen):

1. **A warm body.** Party size is the factor the whiteout diagnosis points at
   most strongly in the gym outcome (47.6% of two-mon leader starts lost vs
   21.2% of three-mon starts, v2 worlds; correlation, not proof of cause).
   This term is fully observable (party screen).
2. **Level and moves.** The caught mon joins at the wild's level (2-8 in
   generated worlds; `WORLD_MAX_LEVEL = 8`), with the moves it knows at that
   level. The leader is `top + 2` levels, so a caught mon is roughly at parity.
   Observable once caught; the species and level are shown in the battle.
3. **Its HP and status.** Kept from the battle: a mon caught at 20% HP and
   poisoned needs a Potion or a Center before it is worth anything. Visible.
4. **Type coverage.** Useful, but the gym leader's species are hidden until
   the gym battle. A coverage label computed from the leader's party is
   therefore **not learnable from the prompt**, and training on it would teach
   superstition. Either the team-value term uses only observable features
   (party types seen so far, duplicate-type penalties), or the world gives an
   in-game source of the gym's type before the catch (a sign, an NPC line), as
   the information rule allows. This doc assumes the latter is a worldgen
   decision to make, not something the labeler may smuggle in.
5. **Costs.** One ball (200 in the real game; a gift in worlds), the turns
   spent, the HP the wild mon took from you, the potion to repair the caught
   mon, and the lost EXP from not knocking it out (catching gives none).

The catch rate itself is hidden (a species property the game never shows);
the model can only reason from species, level, HP % and status. The labeler
may use the true values, but the margin filter should drop decisions where
the hidden details decide the label (the same idea as the planner key's
hindsight veto).

## 2. Candidate labelling methods

Shared frame. A label at a decision state `s` is the best action
`a* = argmax_a U(a)` under a utility `U` over end states, kept only when the
decision is **informative** (the best beats the second by a margin, so draw
noise cannot flip it). This is `play-solver`'s "informative" filter applied
to a different objective. The action ids are the harness's own tool calls
(`fight:1`, `item:POKé BALL`, `run`), as in the existing battle data.

### (a) Catch-aware solver extension

**How labels are computed.** Extend `spike/battle_solver.py`'s search with
the ball action and change the leaf value from the win rank to a scalar:

```
U(end) = P_badge(party, bag) - ball_price * balls_used - hp_weight * hp_lost
```

- `P_badge` is a small value function of the party and bag after the battle
  (party size, levels relative to the leader, HP fraction, type diversity,
  potions and balls left). It is the crux: a heuristic table in v1, fitted to
  simulated gym battles or paired rollouts later.
- A ball action `b` (multiplier `m`) is valued analytically instead of by
  extra draws:
  `Q(b) = P_catch * P_badge(party + caught) + (1 - P_catch) * V(after failed ball) - ball_price`,
  with `P_catch` from pret's formula (section 1.2) and `V(after failed ball)`
  the solver's value of the state after the enemy's free turn. No RNG draw is
  needed to decide the catch itself; the shake RNG only realises it.
- The search already expands two player decisions at the accepted default
  (`DEPTH = 2`), which is exactly enough to compare "weaken then throw" with
  "throw now" and "attack twice". The fast in-episode setting (depth 1, 10
  draws, `FAST_CONFIGS["fast"]`) is not enough for labels; use depth 2 with a
  moderate draw count (30 is a starting point; check the variance as in
  `docs/battle-key-v2.md`).

**Cost.** In-episode the fast solver costs 0.131 s per call; over a 400-world
v1 sample that was 1.45 s per world against 0.26 s for the rule (v2 worlds
are longer: 0.56 s per world with the rule; `docs/whiteout-diagnosis.md`). A
depth-2, 30-draw solver costs roughly 3 s per decision (the accepted
100-draw depth-2 setting is 9.7 s/decision). Adding one ball
action is a small fraction of that (the catch-success branch ends the battle
immediately; the failure branch is one more turn). 300 labels: about
10-30 minutes of CPU, parallel over worlds. The one-time cost is fitting
`P_badge`.

**Risks.** The utility weights are the whole ballgame: a high caught-mon value
plus free balls labels "catch everything", and a low one labels "never
catch". The margin filter hides but does not remove this. `P_badge` based on
hidden leader data is unlearnable (section 1.3). The solver's potion gate
(`docs/eval-v3.md`, Amendment 1) is about healing items and does not transfer
to balls: ball actions need their own rank, by `U`. The draws already count a
`caught` outcome as a win (`WIN_OUTCOMES`); under `U` the two are separated,
because a win brings EXP and a catch brings a mon.

**FireRed-state rule.** Runs only in the simulator on generated worlds; the
prompts are generated-world prompts. Fine.

### (b) Paired episode credit

**How labels are computed.** From a saved decision state (ball in the bag,
wild battle), branch with the same world seed and RNG position:

- A: throw the ball now (then continue with the solver/scripted policy);
- B: never throw (fight or run);
- C: weaken below a third, then throw.

Play each branch to the episode end (badge, whiteout, decision cap) with the
quest-oracle planner and scripted executor, and compare the paired outcomes
(quest progress fraction, badge, whiteout). Credit the catch when the paired
difference is positive over many seeds. This is the planner's outcome credit
(`spike/gen_sft_planner.py`, `OUTCOME_WINDOW = 8`) moved from quest flags to
episode outcomes, because a catch is not a quest flag.

**Cost.** A v2 episode costs 0.56 s with the rule and about 1.45 s with the
fast solver. Three branches x 20 paired seeds x 100 decisions is 6000 episode
segments, roughly 1-3 hours of CPU; a class-level grid (20-40 decisions) is
20-40 minutes. Much cheaper than the solver's one-time calibration but noisy.

**Risks.** Variance: quest progress has about six steps and the badge is
binary, so a single catch's effect is buried unless hundreds of pairs are
pooled per class. The oracle planner does not catch and may not use the caught
mon well, which biases the catch branch down. Branch streams diverge after
the first different action, so pairing only holds up to the branch point.

**FireRed-state rule.** Same as (a): synthetic worlds only.

### (c) Rule oracle

**How labels are computed.** A hand-written policy with explicit thresholds,
e.g.:

- catch only when `party < 3` (or `party < guaranteed gym party`) and the
  species is not a duplicate of a party member's type;
- throw a Poké Ball at `HP <= 1/3` (or `<= 1/2` when the species' catch rate is
  high), a Great Ball only when `P_catch` is low;
- status first if a status move is available;
- keep one ball in reserve when no shop exists;
- never in trainer battles (illegal anyway).

Only decisions where the rule is confident are labelled; ambiguous ones are
dropped.

**Cost.** Milliseconds. It is also the E8 calibration arm.

**Risks.** Myopic and hand-set: the project already saw a rule key teach
potion spam (`docs/writeup-notes.md`). It encodes the designer's answer and
cannot value "weaken then throw" against the risk of a KO. It should never be
the only label source (the project's rule: if code solves it perfectly, do not
train on it).

**FireRed-state rule.** Fine if the thresholds come from mechanics, not
from walkthrough memory; applied to generated worlds.

### (d) Teacher labels filtered by outcome

**How labels are computed.** SubQ reads the rendered battle prompt (with the
ball actions in the menu) and picks an action; keep it only when a replay
shows it led to a catch or a better paired outcome. This is the current
teacher pipeline for executor and planner data.

**Cost.** SubQ is free but slow: 12-26 s per call at 4 parallel, 45-70 s at
20 (`docs/writeup-notes.md`); 300 labels is about 12-30 minutes of wall time
plus cheap replay filtering.

**Risks.** The teacher's catching judgement is not measured yet (E8 would
measure it), and outcome filtering throws away most samples. It may repeat
FireRed walkthrough lore; prompts are generated-world prompts, so that is a
style problem, not a state-leak problem.

**FireRed-state rule.** Fine: generated-world prompts only.

### Comparison

| | labels | cost per 300 | variance | covers | hacking risk | FireRed states |
|---|---|---|---|---|---|---|
| (a) solver | tactical best action under `U` | 10-30 min CPU + calibration | low | throw/weaken/attack/run/ball choice | high if `U` is hand-set | no |
| (b) paired credit | aggregate value of a catch class | 20 min - 3 h CPU | high | the strategic term | medium (noise, oracle bias) | no |
| (c) rule | easy cases | seconds | none | obvious cases only | myopic by construction | no |
| (d) teacher + filter | judgement cases | 12-30 min wall + replay | medium | anything the teacher knows | teacher bias | no |

## 3. E8 catching judgement and pre-registration

**Question.** Does an arm choose when to catch well enough to build a better
team and win more gyms, with balls and turns accounted?

- **Worlds:** 200 held-out worlds, seeds 900200-900399 (unused by E3's
  900000-900099 and E7's 900100-900199; confirm against every generator
  before use). A worldgen version 3 setting `catch_enabled` with a guaranteed
  5-ball gift before the first grass; a scarcity variant (2 balls) is a
  secondary setting. Every world, episode and data line records the setting,
  as `worldgen_version` does now.
- **Play:** the quest-oracle planner and the scripted executor, as E3, so the
  arm owns only battle actions (fight, switch, item, ball, run). Whiteouts
  end the episode, as in E3. This isolates catching judgement from
  navigation.
- **Arms:** never-catch; always-catch (throw on the first turn of every wild
  battle until the balls are gone); the catch rule; the solver-utility
  player; SubQ; the prompted 9B; the SFT 9B.
- **Metrics:** badge rate (primary); gym entry rate and gym win rate among
  entries; catches per ball; balls thrown per episode; whiteout rate; quest
  progress; and at gym entry the team components (party size, mean level gap
  to the leader, count of super-effective moves, mean HP fraction), reported
  separately, not as one composite.
- **Primary test:** badge rate, paired over worlds against never-catch,
  bootstrap 10,000 resamples, seed 0; an arm wins only when the 95% CI of the
  paired difference excludes 0. Secondary: gym win rate among entries.
- **Informative worlds:** worlds where never-catch and always-catch differ in
  badge or gym outcome; report the full set and the informative subset.
- **Calibration:** never/always/rule bound the problem; if the solver-utility
  arm is no better than the rule, the labeler adds nothing.
- **Leakage:** E8 seeds are held out (`worldgen.EVAL_SEEDS`) and no FireRed
  state is involved.

**Draft Amendment 5** (to be added to `docs/eval-v3.md` before any E8 arm is
scored):

> ## Amendment 5 (2026-12-10, before any E8 arm is scored)
>
> E8 catching judgement (simulator, held-out worlds). Worlds: 200 held-out
> worlds, seeds 900200-900399, worldgen version 3 with `catch_enabled` and a
> guaranteed 5-ball gift before the first grass (the scarcity variant, 2
> balls, is secondary). Play: the quest-oracle planner and the scripted
> executor, as E3; the arm owns every battle action. Arms: never-catch,
> always-catch, the catch rule, the solver-utility player, SubQ, the prompted
> 9B, the SFT 9B. Primary: badge rate, paired over worlds against
> never-catch (bootstrap, 10,000 resamples, seed 0). Secondary: gym entry and
> win rates, catches per ball, balls per episode, whiteout rate, quest
> progress, team components at gym entry. Informative worlds: never and
> always differ in badge or gym outcome. No FireRed states; E8 seeds are held
> out from every data generator.

**Cost.** 200 worlds x 7 arms at 0.5-1.5 s per world is under an hour of CPU;
the model arms are the expensive ones (about 1800 battle calls per arm, at
SubQ's 20-worker throughput a bit over an hour each), so run the model arms on
100 worlds if needed and say so.

## 4. Recommendation and minimal first version

**Recommendation: (a) for the label, (b) to calibrate its one strategic
parameter, (c) for easy cases and as the E8 arm, (d) deferred.**

The reason is the shape of the problem: the tactical part (throw now vs weaken
vs attack) is exactly what the solver already does well, but its win-rank is
the wrong objective once a ball is an option. The strategic part (is this mon
worth a ball at all) is a long-horizon question the solver cannot see, and the
only honest way to price it in this project is paired episode outcomes. The
rule is the sanity floor; the teacher is a fallback if E8 shows the solver
labels underperform.

**Minimal first version**

1. Pre-register E8 (Amendment 5) before scoring anything.
2. After the catching port lands: add the ball action to the episode battle
   screen and to the solver's action set; compute `P_catch` with pret's exact
   integer formula and check it against 10,000 simulated throws at fixed
   states (red/green: the empirical rate inside the Monte Carlo CI). Never
   reimplement the ball logic in the labeler; call the ported battle.
3. Define `U` with one team-value parameter `v` (a warm body at level `L`,
   HP `h`), calibrated by paired rollouts on 30-50 training worlds: branch
   "catch the first wild mon" vs "never", and regress the paired badge/quest
   outcome on the party change. Take the median `v`; do not add a
   type-coverage term until a world exposes the gym type in-game.
4. Label 50-100 training worlds at depth 2 with 30 draws; keep informative
   decisions with a utility margin (start at 0.1 in badge-probability units),
   cap 8 per world and dedupe prompts, as the planner pipeline does. Audit 50
   labels by replay.
5. Train the 9B and run E8. Gate before scaling labels: the SFT arm beats
   never-catch and the rule on badge rate with a CI excluding 0, and the
   solver-utility arm is at least the rule. Otherwise stop and fix the
   utility, not the data volume.

**What would change the recommendation**

- If paired rollouts put `v` near 0 (catching does not move the badge), the
  whole catching exercise reduces to "do not catch", and the doc should say
  so rather than manufacture labels.
- If always-catch wins E8 by a lot, ball scarcity in worlds is fake; fix
  worldgen (fewer balls, more expensive throws) before labelling.
- If SubQ beats the solver-utility arm on E8 by a CI-separated margin, use
  teacher labels filtered by outcome (d) as the main source.

## 5. Step 5 calibration and pilot evidence (2026-12-21)

**Team-value calibration** (`spike/calibrate_catch_value.py`, seeds 0-99,
catch-enabled worlds `generate_world(seed, catch_enabled=True,
battle_gates=seed % 2)`, `POKELLMON_SIM_CATCH=1`, solver catch value off
inside the rollouts; 6 workers, 18.8 s wall):

- Paired arms on the same world: never throw vs throw one Poké Ball on the
  first wild battle menu where a ball is in the bag, then play on with the
  existing fast solver player (`battle_solver.battle_call`) and the quest
  oracle planner to badge/whiteout/step cap.
- Badge rate: never 11/100 (11.0%), catch-first 13/100 (13.0%). Paired badge
  difference mean +0.020, bootstrap 95% CI [-0.03, +0.08] over all 100 pairs.
- 32/100 catch arms caught the first wild mon (mean caught-mon quality 0.6914,
  where quality = HP fraction x level factor up to level 8, range 0-1).
  Among those 32 caught pairs the mean paired badge difference is +0.125
  (4 pairs +1, 28 pairs 0, 0 pairs -1).
- Pooled ratio `team_value = sum(delta_badge) / sum(quality)` = **0.1808**,
  10,000-resample paired bootstrap 95% CI **[0.0447, 0.3636]** (seed 0);
  median per-pair ratio 0.0 (most pairs have zero badge delta; the mean
  ratio estimator uses the whole caught sample). Chosen solver constant:
  `CATCH_TEAM_VALUE = 0.18` (`spike/battle_solver.py`).
- Stop causes: never whiteout 73, stuck 14, quest done 11, 2 refusals;
  catch whiteout 68, stuck 19, quest done 13. The CI excludes 0, so the
  design's "do not catch if v is near 0" branch did not trigger, but the
  value is small and uncertain: one caught mon is worth roughly 0.18 badge
  probability units at full quality, versus a ball price of 0.02.

**Solver, rule oracle, margin filter and pilot**
(`POKELLMON_SIM_CATCH=1 POKELLMON_SOLVER_CATCH=1`):

- Exact `P_catch` in `sim.catch_probability` (reuses `catch_odds` and
  `shake_threshold`, no re-derivation); checked against 10,000 simulated
  `ball_shakes` throws at a fixed state (empirical 0.4980 vs analytic 0.5028,
  inside the 95% CI, one-shake red control outside it).
- Utility `U(end) = P_badge(party, bag) - 0.02 * balls_used - 0.10 * hp_lost`;
  `P_badge = clip(0.18 * sum(mon_quality) + 0.02 * min(2, potions))`, no
  hidden leader data and no type-coverage term. Ball action
  `Q(b) = P_catch * U_success + (1 - P_catch) * mean(U_failure draws)`;
  failure branch is the mean utility of paired draws where the throw failed.
  Healing items keep the potion gate (never the label); balls are ranked
  directly by `U`; trainer battles never label a ball.
- Margin filter: `CATCH_MARGIN = 0.10` badge-probability units (an action is
  wrong only when its utility is at least 0.10 below the best; a decision is
  informative only when some action is wrong).
- Rule oracle `spike/catch_rule.py`: confident labels only while party < 3,
  wild, non-duplicate type, a ball left after keeping one in reserve, HP
  <= 1/2 for catch rate >= 190 else <= 1/3, Great Ball when the exact Poké
  Ball chance is < 0.35, status move first when available, never trainers;
  also the E8 calibration arm (`catch_rule_call`, battle_name `catch_rule`).
- Pilot generation `spike/gen_sft_battle.py play-solver-catch
  600000-600399 8` (depth 2, 30 draws, max 8 decisions per battle) wrote 268
  informative decisions from 399 catch-pilot battle scenarios into
  `states/sft/battle_catch_pilot/` (same decision/battle row schema and
  chat/meta export files as `states/sft/battle_solver_v5`): 1459 keyed, 1191
  below margin, 0 unsupported, 0 draw errors. Action shares: throw 42
  (15.7%; 40 Poké Ball, 2 Great Ball), weaken 58 (21.6%), attack 82 (30.6%),
  run 35 (13.1%), switch 51 (19.0%). Best-vs-second utility gap: min 0.0,
  median 0.0128, mean 0.0285, max 0.1787 (>= 0.1: 14); 406 wrong actions
  all at least 0.1002 below the best (median 0.1177).
- Default-off regression: `spike/solver_catch_off_check.py` passes, with
  both switches unset scenario JSON, solver output and solver label
  rows/prompts identical to base `f361dbf`; `spike/solver_catch_check.py`
  passes 32/32 with switches on (including red controls for ignoring catch
  value, one-shake probability, depth 1, high margin, trainer/duplicate/party/
  reserve-rule cases and v=0).

## 5c. Step 5c recalibration on rebalanced catch worlds (2026-12-21)

**This section supersedes 5b for both the world distribution and the team
value.** The 5b run used v3 worlds whose hinted counter species was present in
every first route table (3000/3000) but at mean 21.79% / median 16.0% of land
encounters, mostly at first-route max level 2-5 (only 1073/3000 = 35.8% could
reach the leader's max level), and only 244/3000 (8.13%) had a first-route
counter species that actually knew a damaging move of the hinted type by level
8 (most had Normal/status moves only). 2243/3000 (74.8%) worlds also had no
mon gift because the catch giver replaced the v2 required gift, and the same
2243 had a one-mon leader team. On seeds 0-299 of those worlds the catch arm
caught 240/300 (80.0%), the caught mon was in the party at the gym in 82/86
gym entries (95.3%), but the fast solver chose an explicit switch in only 4/82
gym battles (4.9%); the caught mon became active in 26/82 (31.7%), mostly on
the forced send-out after the starter fainted. Gym win rate among entries was
27.3% never vs 27.9% catch.

**Worldgen and player changes** (`docs/catching-port-plan.md`, step 5c);
all behind `POKELLMON_SIM_CATCH=1`, v1/v2 output unchanged:

- catch-world gym/counter pairs are restricted to counter species that know a
  damaging move of the hinted type by level 8 (Flying vs Grass gym; Grass vs
  Rock/Ground/Water/Ice gyms); starters and partner gifts avoid those types
  and are not weak to the counter type;
- the counter species fills the top three encounter slots (rates 20, 20 and
  10: 50% of wild encounters) at leader level (`top + 1` base, so the counter
  is at the leader's own level range); hinted-type species without a useful
  move of that type are kept out of catch-world wild tables;
- the catch giver also hands over the v2 partner mon as an extra gift in the
  same talk (catch RNG stream only), restoring a guaranteed two-mon party on
  the quest path; the leader keeps a team of at most the guaranteed party;
- `game.begin_battle` records `battle_order` with the active mon first when a
  non-lead leads (starter fainted), so forced party screens work with caught
  mons;
- `spike/calibrate_catch_value.py`'s catch arm follows the in-game hint: it
  only catches wild mons of the hinted counter type, recording `hint_skips`,
  and lets the fast solver play other wild battles.

**Calibration** (`spike/calibrate_catch_value.py`, `POKELLMON_SIM_CATCH=1`,
seeds 0-2999, 3,000 paired worlds, 10 workers, 1386.3 s wall; solver catch
value off inside the rollouts):

| arm / world | badges / n | rate (95% Wilson CI) |
|---|---:|---:|
| never-catch, rebalanced catch v3 | 583 / 3000 | 19.43% [18.06%, 20.89%] |
| catch-hinted rule, rebalanced catch v3 | 804 / 3000 | 26.80% [25.25%, 28.41%] |
| never-catch, ordinary v2 | 1071 / 3000 | 35.70% [34.00%, 37.43%] |

- **Catch success**: 2032 / 3000 = 67.73% (95% Wilson [66.04%, 69.38%]);
  mean throws per pair 0.833 (1.205 among caught pairs); mean caught-mon
  quality 0.2837.
- **Paired badge difference (catch minus never, all pairs)**: mean **+0.0737**,
  paired bootstrap 95% CI **[+0.0607, +0.0867]** (10,000 resamples, seed 0);
  315 pairs catch better, 2591 tie, 94 catch worse. Among the 2032 caught
  pairs: +0.1152, 95% CI [+0.0969, +0.1339].
- **Fitted team value**: pooled ratio `sum(delta_badge) / sum(quality)` over
  caught pairs (quality sum 576.392) = **0.406**, paired bootstrap 95% CI
  **[0.3407, 0.4720]**; median per-pair ratio 0.0. Chosen solver constant:
  **`CATCH_TEAM_VALUE = 0.406`** (`spike/battle_solver.py`). Stop causes:
  never whiteout 1648 (54.9%), stuck 709, quest done 583; catch whiteout
  1405 (46.8%), quest done 804, stuck 709.
- **Catch worlds vs v2 worlds**: the same fast solver player wins 35.70% of
  ordinary v2 worlds and 19.43% of rebalanced catch worlds as never-catch
  (paired v2-minus-never +0.1627, 95% CI [+0.1427, +0.1823]); catch worlds
  are harder but no longer near-unwinnable, and catching the hinted counter
  type pays clearly (+7.37 percentage points overall, +11.52 among caught).

**Regenerated pilot labels** (`POKELLMON_SIM_CATCH=1
POKELLMON_SOLVER_CATCH=1 POKELLMON_BATTLE_BALLS=1 spike/gen_sft_battle.py
play-solver-catch 600000-600399 10`, depth 2, 30 draws, max 8 decisions per
battle, `CATCH_TEAM_VALUE=0.406`): 399 battles, 1511 keyed decisions,
**826 informative** (54.7% of keyed), 685 below margin, 0 unsupported,
0 draw errors. Action shares: throw 142 (17.2%; 127 Poké Ball, 15 Great
Ball), weaken 227 (27.5%), attack 246 (29.8%), run 72 (8.7%), switch 139
(16.8%). Utility gap (best minus second): min 0.0, median 0.0217, mean
0.0426, max 0.471; >=0.1: 98, >=0.2: 21; <0.02: 394 (47.7%), <0.05: 577
(69.8%); 1592 wrong actions with gap min 0.1001, median 0.1625. Stops:
battle over 252 (outcomes 7/4/1), runner planner 61, decision cap 52,
refused: whiteout 23, others 12.

## Open questions

- What does a full-party catch do in the simulator? pret sends the mon to the
  PC (`Cmd_givecaughtmon`); the simulator has no PC.
- Does worldgen give balls at all in v2 worlds? Balls are one of seven gift
  items and there are no shops, so catch-enabled worlds need a deliberate
  supply setting.
- Is the gym's type observable before the gym? If not, type-coverage labels
  are unlearnable and must stay out of `U`.
- How many draws are needed for a stable ball-vs-fight ranking at depth 2?
  (The battle key's variance study is the template.)
- Does the ported battle expose the caught outcome to the episode runner
  (`WIN_OUTCOMES` already lists `"caught"`), and how is the caught mon added
  to the party mid-episode?

## Sources

pret `pokefirered` (read 2026-12-10, master):
`src/battle_script_commands.c` (`Cmd_handleballthrow`, `sBallCatchBonuses`,
`Cmd_givecaughtmon`), `include/battle_controllers.h` (`BALL_3_SHAKES_SUCCESS`),
`data/battle_scripts_2.s` (ball scripts), `src/data/items.json` (prices),
`src/data/pokemon/species_info.h` (catch rates),
`src/data/pokemon/level_up_learnsets.h`,
`src/data/trainer_parties.h` (`sParty_LeaderBrock`),
`src/data/wild_encounters.json`,
`data/maps/PalletTown_ProfessorOaksLab/scripts.inc`,
`data/maps/ViridianCity_Mart/scripts.inc`,
`data/maps/ViridianCity/scripts.inc`.

Web: <https://pokemon.fandom.com/wiki/Catch_rate>,
<https://www.dragonflycave.com/mechanics/gen-iii-iv-capturing>,
<https://www.smogon.com/ingame/guides/capture_mechanics>,
<https://infinitycalculator.com/gaming/pokemon-catch-rate-calculator>
(formula cross-check; Bulbapedia's catch page returned 403 and was not
read).

Project: `docs/whiteout-diagnosis.md` (timings, party-size losses),
`docs/eval-v3.md` (Amendments 1-4, held-out seeds, calibration arms),
`docs/writeup-notes.md` (SubQ throughput, potion-spam lesson),
`docs/battle-key-v2.md` (rank and draws), `docs/milestones.md` (data rules),
`spike/battle_solver.py`, `spike/gen_sft_battle.py`,
`spike/gen_sft_planner.py`, `spike/sim_key.py`,
`src/pokellmon/sim/{battle,game,quest,worldgen}.py`.

## 5b. Step 5b recalibration with a realistic catch arm (2026-12-21)

**The section 5 calibration above is superseded by this run.** Its numbers
are kept for the record, but they were based on 100 pairs (paired badge
difference +0.020, 95% CI [-0.03, +0.08]) and a catch arm that threw at most
one ball on the first wild battle (32/100 pairs recorded as caught). The old
script also predates enabling `POKELLMON_BATTLE_BALLS=1` for the simulator
harness (the episode tool refuses `use_item` balls when that switch is off)
and its `give_caught_mon` hook could record a catch from a solver simulation;
the new script sets the switch and ignores hook calls while the solver is
evaluating.

**Method** (`spike/calibrate_catch_value.py`, `POKELLMON_SIM_CATCH=1`,
seeds 0-2999, 3,000 paired worlds, 10 workers, 783.6 s wall = 529.4 s for
seeds 0-1999 plus 254.2 s for seeds 2000-2999; solver catch value off inside
the rollouts). Each seed is played three ways:

- **never**: catch-enabled v3 world
  `generate_world(seed, catch_enabled=True, battle_gates=seed % 2)`, fast
  solver player (`battle_solver.battle_call`), quest oracle planner to
  badge/whiteout/step cap;
- **catch**: the same world, planner and fast solver player, except that
  while no mon is caught yet every wild battle is played by the catch-aware
  rule oracle (`spike/catch_rule.py` `catch_rule_label`: weaken/status when
  confident, throw a Poké Ball when its party/type/HP/ball-reserve conditions
  hold), across all wild encounters until one mon is caught or the rule keeps
  its last ball in reserve; after the catch the fast solver plays on;
- **v2**: the ordinary v2 world for the same seed and battle gates
  (`generate_world(seed, battle_gates=seed % 2)`) with the same fast solver
  player, to test whether catch worlds are harder for the same player.

| arm / world | badges / n | rate (95% Wilson CI) |
|---|---:|---:|
| never-catch, catch-enabled v3 world | 191 / 3000 | 6.37% [5.55%, 7.30%] |
| catch-rule, catch-enabled v3 world | 228 / 3000 | 7.60% [6.71%, 8.60%] |
| never-catch, ordinary v2 world | 1058 / 3000 | 35.27% [33.58%, 36.99%] |

- **Catch success rate**: 2245 / 3000 = 74.83% (95% Wilson CI [73.25%,
  76.35%]); mean throws per pair 0.999 (1.291 among caught pairs); mean
  caught-mon quality 0.240 (quality = HP fraction x level factor up to level
  8; the rule weakens before throwing, so caught mons are low-HP bodies).
- **Paired badge difference (catch - never, all pairs)**: mean **+0.0123**,
  paired bootstrap 95% CI **[+0.0037, +0.0210]** (10,000 resamples, seed 0);
  107 pairs catch better, 2823 tie, 70 catch worse. Among the 2245 caught
  pairs the mean paired difference is +0.0200 (95% CI [+0.0085, +0.0312]).
- **Fitted team value**: pooled ratio `sum(delta_badge) / sum(quality)` over
  the 2245 caught pairs (quality sum 538.842) = **0.0835**, paired bootstrap
  95% CI **[0.0370, 0.1311]**; median per-pair ratio 0.0. Chosen solver
  constant: **`CATCH_TEAM_VALUE = 0.08`** (`spike/battle_solver.py`),
  replacing 0.18.
- **Catch worlds vs v2 worlds**: the same fast solver player wins 35.27% of
  ordinary v2 worlds but only 6.37% of catch-enabled worlds (paired
  v2-minus-never difference +0.2890, 95% CI [+0.2713, +0.3077]). Catch
  worlds are much harder for this player, not near-unwinnable overall: the
  never arm still takes 6.4% of badges, and the catch rule lifts that to
  7.6%. The dominant stop is whiteout in both catch-world arms (never 2185
  = 72.8%, catch 2069 = 69.0%; v2 whiteout 880 = 29.3%, stuck 941, quest done
  1058). The effect is real but small, and it is measured only in the
  catch-enabled world distribution; it says little about ordinary v2 worlds.
  The fast solver player is the bottleneck in these worlds, and the catch
  arm's low-HP catches mean one full-quality warm body is worth about 0.08
  badge-probability units.

**Regenerated pilot labels** (`POKELLMON_SIM_CATCH=1
POKELLMON_SOLVER_CATCH=1 POKELLMON_BATTLE_BALLS=1
spike/gen_sft_battle.py play-solver-catch 600000-600399 10`, depth 2, 30
draws, max 8 decisions per battle, `CATCH_TEAM_VALUE=0.08`): 399 battles,
1404 keyed decisions, **31 informative** (vs 268 at 0.18), 1373 below margin,
0 unsupported, 0 draw errors. The lower team value makes far fewer catch
decisions clear-cut. Action shares: throw 1 (3.2%; 1 Poké Ball), weaken 6
(19.4%), attack 6 (19.4%), run 12 (38.7%), switch 6 (19.4%). Utility gap
(best minus second): min 0.0, median 0.0398, mean 0.0424, max 0.124;
**14 / 31 kept rows (45.2%) have gap < 0.02** (< 0.05: 17 / 31 = 54.8%);
52 wrong actions, gap min 0.1007, median 0.1137. `spike/gen_sft_battle.py
report-solver-catch` now records the < 0.02 / < 0.05 near-tie shares in
`report.json` and `report.txt`.

**Near-tie convention and recommendation**: the existing battle labels keep
near-ties. `judge` marks a state informative when some action is
significantly worse by the paired test, not when best beats second by a
margin; in the existing `states/sft/battle_solver_v5` set the median
best-vs-second win-rate gap is 0.0 and 64.3% of rows are below 0.02. The
only battle labels dropped are the 483/3892 v5 rows (plus older sets) in
`spike/battle_label_drops.json`, chosen by the honest open-loop audit, not by
a near-tie cutoff; `spike/build_sft_mix.py` tags rows strategic when the
chosen action beats the reference by >= 20 win-rate points but keeps them.
**Recommendation: keep the 31 pilot rows and mark the 14 rows with utility
gap < 0.02 as multi-acceptable (any action within 0.02 of best accepted),
rather than dropping them.** Dropping would discard 45% of an already tiny
pilot, and the same near-tie rate is normal in the accepted battle data; the
pilot should be scaled (more seeds, e.g. 2000 scenarios, or easy-case rule
labels) before SFT rather than filtered on tie margin. If the value is later
moved toward the upper end of its CI (0.13), more throw labels appear.
