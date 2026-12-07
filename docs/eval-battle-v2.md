# Battle decision eval v2: rules, fixed before any arm runs

Written 2026-12-07, before any model was scored on it. Change these rules only
with a dated note below saying why, and rescore every arm.

## What it measures

Can a model pick a good battle action from a real FireRed battle moment, judged
by what the game does next? It is the battle counterpart of `docs/eval-v2.md`
and the fixed yardstick for whether training in synthetic worlds transfers to
the real game. Never train on a state in this eval.

## Points

- **States** come from logged runs, replayed through the real runner
  (`spike/outcome_table.py battle-snapshot RUN`): every step that opens on the
  battle action menu (`battle_menu`) or the move list (`battle_moves`) and has
  no planner call first. Only runs whose replay shows no drift from the log are
  used: the four DeepSeek runs `deepseek_flash_v031_newgame_seed1`, `_seed2`,
  `_seed3` and `deepseek_flash_v031_seed1`. The Qwen runs and
  `deepseek_flash_v030_seed1` drifted from the log (the harness changed since)
  and are left out.
- **Dedupe:** two snapshots are one state when they have the same map, menu,
  active mon (species, level, HP, moves with PP), enemy (species, level, HP),
  party HP, bag and trainer flag. The first run in name order owns it; the
  other runs' logged picks are kept as references.
- **Prompt:** the executor prompt the current harness renders at the snapshot
  (`Observation.render()`), plain: no masking and no mirroring, so no
  FireRed-memory split yet. The reply is read from the last battle tool call
  in it: `fight(N)`, `run()`, `use_item("NAME")`, `switch(N)`.
- **Split:** the same rule as eval v2: `seen` = a map every run visits before
  Route 1 (Oak's lab, where the rival fight happens); everything else (Route 1
  wild battles) is `held_out`.

## Answer key

1. **Actions** forced from each state are exactly the ones the menu offers, so
   the real game can resolve them through the harness's own tools: `fight(N)`
   for each move with PP; `run()` in a wild battle; `use_item` on each potion
   when the active mon is below full HP; `switch(N)` to each other mon that has
   not fainted. The move list (`battle_moves`) offers only the moves. An action
   the tool refuses (an `error:` result) is not offered. No ball throws are
   offered: no run held balls.
2. **Rollout:** the forced action is made through the tool, then the battle is
   finished with `pokellmon.oracle.rule_battle` (the move the harness's oracle
   picks) until the battle ends. It stops the moment the game leaves battle.
3. **Three RNG offsets:** 0, 19 and 53 idle frames before acting, as in
   `spike/lookahead.py`, so wild encounters, hits and crits differ between
   draws. Each draw records outcome (the game's own `gBattleOutcome`: won,
   lost, ran, caught), HP left, turns and whether the party was wiped.
4. **Value** of a draw: won (or caught) = 1 + the party's HP fraction left
   (sum of HP over sum of max HP); lost = -1 (the party fainted; this is a
   blackout in the wild and a scripted loss to the rival); ran or the enemy
   fled, drew, teleported or forfeited = 0 (only won, lost, ran and enemy fled
   occur in the rollouts so far). An action's value is the mean over the three draws.
5. **Acceptable** actions: value within **0.25** of the best action's value.
6. **Drops:** a state is dropped when every offered action is acceptable (no
   signal), when fewer than two actions are legal, when the tool refused an
   offered action in any draw (the harness occasionally fails to open the move
   list at 0 idle frames: "could not open the move list"; the state's action
   set would then be wrong), or when any draw did not end the battle within 150
   steps. Counts are reported at build.
7. **Contested** states: some action other than `run` is unacceptable, so the
   state tells moves, items or switches apart. Most states are not contested:
   `run` is worth 0 against 1 or more for a won fight, so "do not run" alone
   makes a state keep. The report shows contested states as a third column.

## Scoring

- Correct = the reply's action is acceptable. No parse, or an action the menu
  does not offer (for example `run()` in a trainer battle, a move without PP),
  is wrong; its regret counts as the worst value, -1.
- A provider error (no route, transport timeout) is not an answer: it is
  retried and never scored. Thinking replies cut off before `</think>` are
  wrong.
- Also recorded: regret = best action's value minus the chosen action's value.
- Reported per distinct state (mean over samples), split into seen and held
  out, with n beside every number. The random-pick row is the mean over states
  of acceptable actions over offered actions.

## Arms

- Logged picks of the runs that reached each state (free reference; the
  DeepSeek runs played the battles, so this is DeepSeek in the harness).
- DeepSeek v4.1 Flash via opencode (free), 2 samples per point.
- Qwen3.5-9B thinking off and on (Modal; only with the user's OK).

## Known weaknesses

- Three draws per action: one lucky hit moves a mean, so the 0.25 tolerance is
  tight for wild battles with a spread of outcomes. Counts of draws with
  different outcomes are stored in the points file (`outcomes`).
- The finish after the forced action is the oracle's greedy move choice. It
  plays the rest of the battle the same way for every action, so a value is a
  lower bound for lines that need a later switch or potion.
- Few distinct states; the rival fight and Route 1 are all the logs reach, so
  a score is good to roughly ±10 points per split. Held-out here means other
  map, not other species: the species are the same few early ones.
- Move and species names are FireRed's, so remembered type knowledge helps. The
  game's own prompt shows species names, not types, so this is the real screen.

## Changes

- 2026-12-07 (before any arm was scored): states where the tool refused an
  offered action in any draw are dropped, and the "contested" column was added
  (rules 6 and 7), after seeing that two states failed to open the move list
  at 0 idle frames and that most points only separate fight from run.
- 2026-12-07 (before any arm was scored): outcomes other than won, caught and
  lost score 0 (rule 4).
- 2026-12-07 (review fix, same day): a reply is parsed with the live
  executor's own rule (`validate_tool_call` on the reply with thinking
  stripped): exactly one call, no prose, offered in the menu, arguments in
  range. Anything it rejects is unparsed and wrong. This replaces a looser
  "last call anywhere in the reply" reader; DeepSeek's stored replies were
  rescored and did not change. Item names are upper-cased on both sides. The
  report prints unparsed and provider-error counts per arm.
