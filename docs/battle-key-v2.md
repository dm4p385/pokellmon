# Battle answer key v2: wins first, then the HP of the mons that fought

Written 2026-12-08, before the v2 key was applied to any saved DeepSeek
reply. It fixes two weaknesses of the v1 key (`docs/eval-battle-v2.md`),
measured on the saved 57 decisions with the simulator only (no model calls):
the three-draw mean is very noisy, and a won draw is worth `1 + the whole
party's HP fraction`, which credits healing a mon that never fights.

## What a draw records

A draw is one simulated play of the battle from the decision: the action is
forced after `offset` idle RNG draws, then the battle is finished with
`pokellmon.oracle.rule_battle` (the harness's scripted move choice) exactly as
in v1. For each draw v2 records:

- the outcome (`won`, `lost`, `ran`; caught counts as won),
- the turns from the forced action to the end,
- the **fought set**: every party index that was on the field at any point
  (the active mon before the action and after every later act), and from it
  the **fought-HP fraction** = sum of those mons' HP over sum of their max HP.

## Draws

- **N = 100**, offsets 0..99 idle RNG draws, the same 100 offsets for every
  action of a state (paired comparison). The simulator has no per-frame RNG,
  so an offset is only a position in the RNG stream (`sim_key.py`).
- Chosen from the variance study below. `KEY_DRAWS` in
  `spike/gen_sft_battle.py` is the default; N is a parameter, not a rule.

### Why 100: the study

Re-drawing every action of the saved 57 decisions:

| draws | mean SE of an action's mean (v1 value) |
|-------|----------------------------------------|
| 3     | 0.171 |
| 30    | 0.081 |
| 100   | 0.047 |

Acceptable sets (v1 rule, tolerance 0.25) against the stored 3-draw key:
**20/57 change at 30 draws and 20/57 at 100**; the best action changes on
9/57. With the tolerance scaled to the same win span (0.25 x 3/N) 28/57 and
27/57 change. Between 30 and 100 draws 10/57 acceptable sets still change.
On the v2 rank itself, 30 against 100 draws: **11/57 best actions and 18/57
acceptable sets differ**, so 30 draws is not converged either. 100 is the
affordable default (about 1 ms a draw); raising `KEY_DRAWS` is the only
change needed for more.

## Value and rank

Per action over N draws: `wins`, `losses`, `runs`, `hp` (mean fought-HP
fraction over won draws) and `turns` (mean turns over won draws).

The rank of an action is lexicographic:

1. **most wins** (a won draw is the only thing that scores),
2. then **highest `hp`** (HP of the mons that fought, on won draws only),
3. then **fewest turns per win** (a faster win took less damage and risk),
4. then **fewest losses**,
5. then **the battle menu's own order** (the last tie-break; the simulator
   lists moves, then items, then switches, then run).

The best action is the maximum rank; ties are broken by steps 2-5, so the
choice is deterministic.

### Why

- **Wins first.** v1 let a party-HP bonus outrank a win: on the saved
  decisions, a potion on a benched mon was the best action in seed 1000's
  first state (v1 1.37 against 0.55 for the best move). Under v1 a won draw
  is `1 + party HP fraction`, so the HP term (up to 1) is as large as a
  whole win.
- **HP only for mons that fought.** A mon that never left its ball cannot
  have helped this battle. Its HP is value for a later battle, and paying a
  turn for it is not better than winning this one. On seed 1001 decision 0
  two actions both win 100/100; v1 ranks `switch:3` over `fight:2` (1.662
  against 1.569) mostly because the benched mons stay at full HP (0.28 of
  the value against 0.25). The fought-HP rank keeps only what took part.
- **Not the active mon's HP only.** A mon that fought, was hurt and was
  switched out still matters if it comes back; the fought set keeps it.
- **Runs are not losses.** A run ends a wild battle without a blackout, so
  it ranks above a loss, but below any action that wins at least once. This
  deliberately prefers trying to win over fleeing; a key that always ran
  would never teach a battle.
- **Turns only as a tie-break.** Among equal wins and equal fought HP,
  fewer turns is strictly better; it does not trade against HP.

## Acceptable and informative

- `margin = max(1, round(sqrt(N / 2)))` = 7 wins at N = 100: one standard
  error of a win-rate difference at worst-case p = 0.5.
- An action is **acceptable** when it is not clearly worse than the best:
  it has more than `best wins - margin` wins, and, if it has exactly the
  best's wins, its fought-HP fraction is within **0.25** of the best's.
- A state is **informative** when some action is clearly worse. Only
  informative states are kept by `play-key`.

## Known limits

- The finish is the greedy rule, which never switches or heals. A potion
  used on a backup before it is sent out can look better than it would under
  a stronger continuation, because the rule lets the backup fight after the
  lead faints. This is v1's limit too, and the key measures the outcome
  under the rule, not a model of perfect play.
- One step: the action is valued, then the rule plays, not the key.
- 100 draws still has a win-rate SE of about 0.05; a best action that is
  only a few wins ahead of the second is not settled.
