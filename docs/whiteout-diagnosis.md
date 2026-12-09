# Whiteout diagnosis and the fast solver

Written 2026-12-09 on branch `t3/whiteout-diagnosis-fast-solver`.
Reproduce with:

```
.venv/bin/python spike/whiteout_diagnosis.py run 8000-8199 3
.venv/bin/python spike/whiteout_diagnosis.py replay 8000-8199 3
.venv/bin/python spike/whiteout_diagnosis.py replay 8000-8199 3 --solver
.venv/bin/python spike/whiteout_diagnosis.py run 8000-8199 1 --solver
.venv/bin/python spike/whiteout_diagnosis.py report
```

The sample is 200 training seeds (8000-8199), each with and without battle
gates (`gen_sft_planner.world_setting`: gates on odd seeds), 400 worlds,
played by the oracle planner (`sim.runner.WorldPlanner`) and the scripted
executor, as `sim_play_check` plays them. No eval seed is touched. The
whiteout rate measured here is 48.8%; the brief quoted 50-60% (and 60-61.5%
for `sim_play_check`), which this sample does not reproduce - `sim_play_check`
on seeds 0-199 measures 52% on the current code. The difference is not
explained here (a different seed range and code state are likely); the
diagnosis below does not depend on the exact rate.

## Phase 1: why episodes white out

### Episode stops (400 worlds)

| stop | worlds | share |
|---|---:|---:|
| whiteout | 195 | 48.8% |
| stuck: no label scores above staying put | 126 | 31.5% |
| quest done (badge) | 63 | 15.8% |
| refused (4 causes) | 16 | 4.0% |

573 battles were played and 192 were lost (33.5%); every lost battle ends the
episode, so 192 worlds whited out. (One world can end in a refusal after a
lost battle was already counted; the stop table counts the final cause.)

### Which battle

| battle | whiteouts | share of all battles of that kind |
|---|---:|---:|
| gym leader | 109 | 60.2% (of 181) |
| wild | 62 | 20.1% (of 308) |
| gate trainer | 12 | 26.7% (of 45) |
| gym trainer | 9 | 23.1% (of 39) |

The gym leader is the single dominant cause: 109 of 192 whiteouts, and the
leader beats the player in 60% of all leader battles.

### What the whiteout battle looks like (192)

| measure | value |
|---|---|
| party HP at the start: `<25%` / `25-50%` / `50-75%` / `>=75%` | 6% / 11% / 16% / 67% |
| party size vs enemy: 1v2 / 1v1 / 2v2 / 2v1 / 3v2 | 45% / 27% / 18% / 6% / 3% |
| enemy top level minus party top level | mean -0.4, range -4..+2; party at or below it in 56% |
| potions in the bag | none in 81% |
| nearest Pokemon Center, map hops: 0 / <=1 / <=2 / <=3 | 0% / 10% / 22% / 52% |
| battles since the last heal: 0 / 1 / 2 / 3 / 4 | 89 / 63 / 31 / 7 / 2 |
| quest progress | mean 0.65 of the chain; at the gym's own stage or later 62% |
| party has no super-effective damaging move | 96% |

Most whiteouts are not entered at death's door (67% start at three quarters
HP or more), and the party is usually not under-levelled (mean gap -0.4
levels). What stands out is party size and resources: 45% are one mon
against two, 81% have no potion, and 96% have no super-effective move
against the enemy's species.

### Gym leader whiteouts (109)

| measure | value |
|---|---|
| party HP at the start `>=75%` | 62% |
| party 1 vs enemy 2 / 2 vs 2 / 3 vs 2 | 64% / 30% / 6% |
| party at or below the leader's top level | 73% |
| potions in the bag | none in 83% |
| nearest Center <= 2 / <= 3 maps | 20% / 56% |
| battles since the last heal: 0 / 1 / 2+ | 42 / 37 / 30 |
| no super-effective damaging move | 94% |

The leader's party has two mons (`worldgen._give_parties`: `party(top + 2,
2)`), so every leader whiteout is a 1-, 2- or 3-mon party against two (94% of
the leader's own battles were lost with 1-2 mons). At a mean level gap of
about zero, levels are not the problem; the second mon and the missing
potions are. The leader's win rate by the player's party size at the start:

| party size | leader battles | lost |
|---:|---:|---:|
| 1 | 92 | 76% |
| 2 | 70 | 47% |
| 3 | 17 | 35% |
| 4 | 2 | 0% |

### Counterfactual replays of the same battle start

Each whiteout battle was replayed from the identical start (the play before
it is byte-identical, so only the battle differs):

| battle player at the whiteout battle | won | ran | lost | unfinished |
|---|---:|---:|---:|---:|
| heal rule (potion at a third HP, else the rule) | 0 | - | 182 | 10 |
| full HP at the start, rule play | 32 | - | 160 | 0 |
| fast solver (`FAST_CONFIGS["fast"]`) | 31 | 41 | 120 | 0 |

The "unfinished" heal-rule replays are battles where the heal rule chose a
potion: the battle BAG screen is not ported inside an episode, so the call is
refused. The fast solver avoids the whiteout in 72 of 192 battles (37.5%):
31 won, 41 ran (all wild). By kind:

| kind | n | won | ran | lost |
|---|---:|---:|---:|---:|
| wild | 62 | 17 | 41 | 4 |
| gate trainer | 12 | 2 | - | 10 |
| gym trainer | 9 | 2 | - | 7 |
| gym leader | 109 | 10 | - | 99 |

Better battle play fixes 58 of the 62 wild whiteouts (the solver runs from a
losing wild battle; the rule never runs), but only 10 of 109 leader whiteouts.

### Cause attribution (192 whiteout battles)

| fix | whiteouts removed | share |
|---|---:|---:|
| better battle play (fast solver won or ran) | 72 | 37.5% |
| full HP before the battle (rule play wins) | 16 | 8.3% |
| neither: difficulty / party size | 104 | 54.2% |

The three are disjoint: the HP row counts only battles the solver still lost,
and "neither" counts the rest. With overlaps, the fast solver removes 37.5%
and full HP removes 16.7% (32/192); the leader battles that neither fixes are
the bulk.

### Is the generated difficulty in line with FireRed's early game?

Levels: the player starts with one L5 mon (`worldgen.generate_world`:
`start_party=[(species, 5)]`, line 1275). Routes are L2+Lindex (`Area(...,
level=2 + index)`, line 882); their grass holds `low = area.level +
rng.randint(0, 1)`, `high = low + rng.randint(0, 2)` (lines 1233-1234). Route
trainers are `route.level + 1` (line 1280), the gym trainer `top + 1` (line
1283), and the leader is given a two-mon party at `top + 2` (lines 1284 and
1315). `WORLD_MAX_LEVEL` is 8 (line 67).

FireRed (pret sources in `scratch/pret/ref`): the starter is L5, Route 1 wild
mons are L2-5 and Viridian Forest L3-6, and Brock has Geodude L12 and Onix L14
(`src/data/trainer_parties.h`, `sParty_LeaderBrock`). So the generated
*levels* are easier than FireRed's, and the wild levels match the early
routes. The generated world is harder in *resources*: one starter, no shops
(`worldgen` line 82), no catching (the battle BAG screen is not ported, so a
POKe BALL can never be used; `game.py` `_press` refuses the BAG choice), no
evolution (`game.py` `_battle_text_done` refuses an evolution), and potions
only as gifts. FireRed's Brock is a two-mon wall you clear with caught mons,
potions and 8-10 levels of grinding; here the same two-mon shape arrives at
level parity with no way to add party members. The leader's 2-mon party
against a 1-mon player is the difficulty mismatch the data points at, not the
enemy levels.

## Phase 2: a fast solver battle player

### The named fast setting

`battle_solver.FAST_CONFIGS["fast"]`:

| setting | value | accepted default |
|---|---|---|
| paired draws | 10 | 100 |
| depth | 1 | 2 |
| leaf portfolio | greedy + heal | greedy, heal, status, setup |
| per-decision time cap | 0.3 s (fallback: heal rule) | none |
| per-battle solver budget | 30 s | none |
| per-draw act cap | 150 | 400 |

The accepted defaults (`DRAWS`, `DEPTH`) are unchanged. `live_choice(battle,
start)` values a live menu by replaying the battle from its recorded
`BattleStart` (the factory plus every choice so far); `battle_call` is the
harness battle player and is recorded as `solver_fast` in every output that
played a battle. Items are excluded in an episode (the BAG screen is not
ported) - only fight, switch and run are offered to the solver.

### Whole-battle comparison

The same held-out battles as `battle_solver_eval.py` (the gen_sft_battle
sampler, seeds 920000-920299), played to the end by each arm; win rate with
its 95% bootstrap CI (10,000 resamples, seed 0) and the paired difference
against the rule on the seeds the arm and the rule share. Seconds per
decision are the solver's own `solve_state` calls, uncapped (no deadline in
this measurement), with mean, p95 and max.

| arm | n | win rate | 95% CI | vs rule | 95% CI | s/decision mean | p95 | max ||---|---:|---:|---|---:|---|---:|---:|---:|
| rule | 300 | 72.3% | [67.3%, 77.3%] | - | - | - | - | - |
| heal | 300 | 80.0% | [75.3%, 84.3%] | +7.7% | [+4.3%, +11.0%] | - | - | - |
| fast10d1p2 (the fast setting) | 300 | 87.7% | [84.0%, 91.3%] | +15.3% | [+11.3%, +19.7%] | 0.244 | 0.82 | 1.62 |
| fast25d1p4 | 300 | 87.3% | [83.3%, 91.0%] | +15.0% | [+11.0%, +19.3%] | 1.084 | 3.32 | 10.22 |
| fast50d1p4 | 300 | 85.7% | [81.7%, 89.7%] | +13.3% | [+9.7%, +17.3%] | 2.364 | 7.55 | 15.85 |
| fast20d2p4 (stopped at 67) | 67 | 88.1% | [79.1%, 95.5%] | +19.4% | [+10.4%, +29.9%] | 3.799 | 10.77 | 19.62 |
| full (100 draws, depth 2, stopped at 24) | 24 | 75.0% | [58.3%, 91.7%] | +12.5% | [+0.0%, +25.0%] | 9.728 | 35.14 | 44.64 |

The solver arms are not separated from each other (the CIs overlap):
the choice is made on cost, not on win rate. On the 24 seeds the full solver
finished, fast10d1p2 wins 79.2% against the full solver's 75.0% (+4.2 points,
95% CI [+0.0, +12.5]): the fast setting keeps the whole measured gain of the
full one, at 0.244 s mean per decision against 9.7 s, with a 1.62 s worst
decision against 44.6 s. Depth 2 and 50 draws cost 4-40x more for no measured
win-rate gain. The full arm was stopped at 24 of 40 seeds: its heavy tail (a
44.6 s decision) made the rest cost hours, so its row is the first 24 seeds
and its CI is wide. (The earlier accepted full-solver 86.7% was measured on
the E5 seeds 910000-910399, a different set, so it is not compared here.)
Inside an episode the 0.3 s deadline cuts the long decisions (13.5% of calls
in the whiteout replays) and falls back to the heal rule, so the in-episode
mean is 0.131 s.

The per-seed rows are cached. The rule, heal and fast arms were played before
a behaviour-neutral refactor of `BattleStart` (the wild enemy now comes from
the battle's own enemy party instead of a separate capture); 10
fast10d1p2 seeds re-run at the final code reproduced every metric exactly
(won, fought-HP, items, turns, decisions), so the rows are reported together.
`battle_solver_fast_eval.py report` itself needs every arm under one code id,
so the table above was assembled from the cache directly.

### In-episode effect (400 worlds, same sample)

| stop | rule | fast solver | paired change (solver - rule), 95% CI |
|---|---:|---:|---|
| whiteout | 48.8% | 44.0% | -4.8% [-7.5%, -2.2%] |
| quest done | 15.8% | 20.0% | +4.2% [+2.0%, +6.5%] |
| stuck | 31.5% | 33.5% | |

25 worlds stop whiting out under the solver and 6 do the reverse; 19 reach the
badge that did not and 2 lose it. The worlds saved from a whiteout often then
get stuck (stuck rises 2 points): surviving the battle is not the same as
making progress.

### Timing

- The solver's calls in the whiteout-battle replays: 1,190 calls, mean 0.131
  s per call, 13.5% cut by the 0.3 s cap (fallback to the heal rule).
- The full 400-world sample cost 578 s of CPU with the fast solver versus 105
  s for the rule (about 5.5x), i.e. about 1.45 s per world against 0.26 s.
  `sim_play_check` is unchanged by default (it plays the rule).

## What the data supports

1. **Party size / the gym leader is the main fix** (54% of whiteouts survive
   both better play and full HP). The leader fields two mons against a party
   that is usually one, and nothing in a world lets the party grow except
   gifts. Options to discuss: a one-mon leader, a smaller level edge, or a
   second starter/gift early enough to matter. **Done in version 2** (the
   second-mon gift and the leader size cap; see the last section).

2. **Battle play is the second** (37.5%): it is nearly all wild battles
   (running from a losing one), and the fast solver is cheap enough to use.
3. **Healing before the battle is third** (8.3% disjoint, 16.7% raw): most
   whiteouts start above 75% HP, so this is not where the mass is.

## Version 2 worlds (2026-12-09)

World generation is versioned (`worldgen_version`; version 2 is the default,
every world, episode and data line records it, and version 1 replays recorded
lines byte for byte). Version 2 makes the first route's gate key a required
gift of a second party mon (the ported gift flow, first-stage species, never
the starter's), and caps the gym leader's team at the party the quest path
guarantees (starter plus required gifts). The partner gift is placed before
every battle gate, so the player has two mons from the first route on.

Reproduce (training seeds 8000-8199, both gate settings, oracle planner and
scripted executor, `rule_battle` in both runs so only the world differs):

```
.venv/bin/python spike/worldgen_version_check.py
.venv/bin/python spike/worldgen_v2_measure.py run 3
.venv/bin/python spike/worldgen_v2_measure.py report
```

### The 400-world sample, version 1 vs version 2

| stop | v1 | v2 | paired v2 - v1 (95% CI) |
|---|---:|---:|---|
| whiteout | 47.2% | 34.2% | -13.0% [-19.0%, -6.8%] |
| quest done | 15.5% | 25.0% | +9.5% [+4.5%, +14.5%] |
| stuck | 31.2% | 29.0% | -2.2% [-8.2%, +3.8%] |
| refused | 1.5% | 3.0% | +1.5% [-0.5%, +3.5%] |
| snapshot in battle (harness bookkeeping, not a game refusal) | 4.5% | 8.8% | +4.2% [+0.8%, +7.8%] |

Mean episode wall time 0.43 s -> 0.56 s (paired +0.13 s [+0.00, +0.26]):
a longer episode with more battles and party screens.

Battles: 572 played and 186 lost (32.5%) in v1; 646 and 136 (21.1%) in v2.
Whiteouts by battle kind, lost of all battles of that kind:

| kind | v1 | v2 |
|---|---|---|
| gym leader | 106 of 181 (58.6%) | 90 of 218 (41.3%) |
| wild | 59 of 307 (19.2%) | 30 of 339 (8.8%) |
| gate trainer | 12 of 45 (26.7%) | 6 of 35 (17.1%) |
| gym trainer | 9 of 39 (23.1%) | 10 of 54 (18.5%) |

Gym leader losses by the player's party size at the battle start:

| party | v1 | v2 |
|---:|---|---|
| 1 | 70 of 92 (76.1%) | never (the gift is required first) |
| 2 | 30 of 70 (42.9%) | 79 of 166 (47.6%) |
| 3 | 6 of 17 (35.3%) | 11 of 52 (21.2%) |
| 4 | 0 of 2 (0.0%) | - |

The leader is still a real fight (47.6% of the two-mon starts lost): the
gift removes the one-mon mismatch, not the difficulty. The refused rise is
mostly party-screen and level-up-move refusals that bigger parties reach more
often (see the per-cause table in `sim_play_check`).

### E3 rerun (100 held-out worlds 900000-900099, v2 worlds, fast solver)

`states/eval/episodes_v4`, commit `234015f`; the old E3 results are
archived and not compared (they used version 1 worlds and `rule_battle`).

| arm | progress fraction (95% CI) | badge rate (95% CI) | stops |
|---|---|---|---|
| oracle | 0.658 [0.599, 0.716] | 0.18 [0.11, 0.26] | exhausted 38, whiteout 31, badge 18, decision cap 13 |
| explorer | 0.356 [0.322, 0.391] | 0.00 | decision cap 96, whiteout 4 |
| random | 0.194 [0.162, 0.227] | 0.00 | decision cap 88, whiteout 8, exhausted 4 |

Paired: oracle - random +0.464 [+0.398, +0.527], oracle - explorer +0.302
[+0.235, +0.368], explorer - random +0.162 [+0.122, +0.204] (all n=100).

