# Battle key potion study

2026-12-09. The battle answer key v2 labels most keyed decisions with a
potion. This study measures the label mix, tests the suspected cause and
compares three alternative valuations. It changes no default: every run went
to `states/sft/battle_keystudy/<variant>/` (git-ignored), and an unset
environment gives the same v2 key as before.

## The question

The v2 key (`docs/battle-key-v2.md`) ranks actions by wins first, then by the
HP of the mons that fought. Every draw is finished by the scripted rule
(`oracle.rule_battle`), which never heals. The suspicion: a battle that every
action wins anyway is decided by HP, a potion adds HP, and the bag cost of
the potion (it is used up and gone for later battles) is counted nowhere.

## How it was measured

Seeds 5000-5059, 100 draws, 4 workers:

```
SFT_BATTLE_KEY_DIR=states/sft/battle_keystudy/v2 \
    .venv/bin/python spike/gen_sft_battle.py play-key 5000-5059 4
SFT_BATTLE_KEY_DIR=states/sft/battle_keystudy/v2 \
    .venv/bin/python spike/gen_sft_battle.py report-key 4
.venv/bin/python spike/battle_key_study.py \
    states/sft/battle_keystudy/{v2,cost,gate,heal}
```

`spike/gen_sft_battle.py` gained two environment overrides, both unset by
default: `SFT_BATTLE_KEY_DIR` (the run folder) and `SFT_BATTLE_KEY_VARIANT`
(the valuation). `spike/battle_key_study.py` reads the saved runs and prints
the tables below. It writes nothing.

One caveat throughout: each run steers its own battle with its own labels, so
the decision sets differ. Paired statements are made only on decisions both
runs wrote (same seed and index).

## v2 reproduced

| measure | v2 run |
|---|---|
| battles | 60 |
| written decisions | 177 |
| keyed / informative (completed battles) | 183 / 152 (83%) |
| item / fight / switch labels | 101 (57%) / 58 (33%) / 18 (10%) |

Win rates over the full battles: key 86.7%, rule 68.3%, random 45.0%. The
item share is 57%, close to the 60% that prompted the study.

## The cause, with numbers

The 101 item labels of the v2 run:

| measure | count |
|---|---|
| item at the maximum win count | 101/101 |
| every action at the maximum win count | 16/101 |
| win gap to the best non-item: 0 | 59 |
| win gap to the best non-item: 1 to 7 (the margin) | 8 |
| win gap to the best non-item: more than 7 | 34 |

| HP gap, item minus best non-item | value |
|---|---|
| mean | +0.253 |
| median | +0.256 |
| positive | 98/101 |
| median against the best fight | +0.268 |
| win ties within the key's 0.25 tolerance | 27 of 59 |

So the suspicion is partly confirmed. In 59 of 101 the potion ties the best
non-item on wins and is chosen on HP alone (16 of those have every action
tied). In 27 of the 59 the HP gap is inside the key's own tolerance, so the
key already calls the alternative acceptable. Eight more labels have a win
edge inside the noise margin. The remaining 34 have a clear win edge: under
the rule the potion really does change the outcome. The bag cost is counted
nowhere (verified by reading `draw_outcome` and `score_draws`).

## Options

Three variants, each a few lines in `spike/gen_sft_battle.py`:

| id | rule | where |
|---|---|---|
| cost | a used item loses a fixed 0.5 fought-HP fraction | `score_draws`, `key_state_v2` |
| gate | an item may only be best when it wins by more than the margin over the best non-item | `key_state_v2` |
| heal | the HP the item restored is subtracted from the fought HP | `item_heal`, `score_draws` |

`cost`'s 0.5 is about 1.5 times the mean heal measured on shared potion
decisions (0.32, median 0.29), so it is deliberately harsh. `heal` is the
calibrated form of the same idea. `gate` uses no constant.

## Results

Per run:

| run | written | keyed | informative | item | fight | switch |
|---|---|---|---|---|---|---|
| v2 | 177 | 183 | 152 (83%) | 101 (57%) | 58 (33%) | 18 (10%) |
| cost | 189 | 184 | 162 (88%) | 47 (25%) | 104 (55%) | 38 (20%) |
| gate | 161 | 172 | 134 (78%) | 32 (20%) | 96 (60%) | 33 (20%) |
| heal | 171 | 185 | 144 (78%) | 41 (24%) | 94 (55%) | 36 (21%) |

Item labels by win gap to the best non-item:

| run | item labels | gap 0 | gap 1 to 7 | gap over 7 |
|---|---|---|---|---|
| v2 | 101 | 59 | 8 | 34 |
| cost | 47 | 5 | 8 | 34 |
| gate | 32 | 0 | 0 | 32 |
| heal | 41 | 1 | 6 | 34 |

Label changes against v2, on shared decisions:

| run | shared | changed | item to fight | item to switch | v2 items no longer written |
|---|---|---|---|---|---|
| cost | 170 | 48 (28%) | 34 | 14 | 7 |
| gate | 152 | 45 (30%) | 36 | 9 | 24 |
| heal | 161 | 44 (27%) | 33 | 11 | 16 |

On shared decisions every change moves away from the potion. The three
variants agree on which potions stay: the ones with a clear win edge.

Win rates over the full battles (key / rule / random):

| run | key | rule | random |
|---|---|---|---|
| v2 | 86.7% | 68.3% | 45.0% |
| cost | 86.7% | 68.3% | 45.0% |
| gate | 88.1% | 67.8% | 44.1% |
| heal | 86.7% | 68.3% | 45.0% |

The key arm wins as often while spending far fewer potions; its mean party
HP on wins falls (0.64 to 0.57-0.60), as expected. Gate's rows cover 59
battles, not 60 (see limits). The differences between the variants are
inside noise and are not evidence that one plays better.

## Recommendation

Use the gate rule: an item may only be the label when it wins by more than
the margin over every non-item. It needs no constant, and every potion it
keeps has a win edge above the noise margin. The HP-only potions it drops are
exactly the ones the key itself would call acceptable alternatives.

Before using it in the data pipeline, fold the rule into the rank rather than
reordering `best` afterwards. As prototyped, `rank[0]` can still be the
demoted item; a production version should rank an item below a non-item
whenever the win gap is within the margin.

The remaining 32 potion labels are not fully settled: the key still does not
price the bag, and the rule continuation is weak (see limits). They are at
least labels where the potion beats the alternatives under the measured
policy.

## What is verified and what is inferred

Verified: the reproduced mix; the win-gap and HP-gap counts; the variant
mixes, label changes and win rates (all reproducible from the commands
above); and that the default v2 path is unchanged (`sft_battle_check.py
--v2` passes on a fresh key set, and an A/B against the HEAD code gave the
same key on 6 sampled decisions, the only difference being the new stored
`variant` field).

Inferred: that fewer HP-only potion labels make better SFT data. No model was
trained or evaluated here, so this rests on the key's own reasoning, not on a
measured milestone change. It is also inferred that a potion with a clear win
edge under the rule is a good label; the rule is a poor player.

## Known limits

- The finish is the greedy rule, which never heals or switches. A potion is
  the only way to heal inside a draw, so its win value is measured against a
  weak continuation and is likely overstated.
- The bag is per draw and per battle. The cost of spending a potion now is
  approximated at best; `gate` does not address it at all.
- Trajectories differ between runs. Paired counts cover only shared
  decisions.
- Gate seed 5015 was abandoned on a pre-existing bug: `fight:struggle` is a
  legal simulator choice but `render_action` gives `fight(struggle)`, which
  the harness's fight tool (a move slot) rejects. The same bug exists in v2;
  it was not hit there.
- Refused seeds (whiteout, the SUMMARY screen) shorten some battles and add
  partial files.
- `spike/sft_battle_check.py` on its default saved set fails on this machine:
  the scenarios were generated before the current worldgen and the saved key
  is older than the simulator. It fails the same way on `main` at `87e3cb8`,
  before this study's changes. The `--v2` check passes on the fresh key set
  made here.
