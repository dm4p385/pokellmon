# Evals v3: rules, fixed before any v3 number is computed

Written 2026-12-09, after the v2 scores were seen. It replaces eval v2
(`docs/eval-v2.md`) and battle eval v2 (`docs/eval-battle-v2.md`) as the
yardsticks for the SFT comparison. The v2 scores stay recorded as they were,
with the note at the end of this file. Change a rule here only with a dated
note saying why, and rescore every arm.

## Why v2 is replaced

- **Battle v2 measures luck.** Three draws per action, a fixed 0.25 tolerance,
  and points kept only when actions differ: of the 18 points where move 1 is
  "wrong", 16 hinge on one draw in three. An arm that always picks move 1
  scores 83% held out / 56% contested, the same as the 9B (83/56), SubQ
  (83/57) and DeepSeek (84/63). A replayed suspicious loss (Lv6 BULBASAUR,
  13 HP, against a Lv3 RATTATA, TACKLE missed twice) was a real game outcome,
  so the rollouts are sound; the statistics are not. 92 of 97 points are
  Route 1 wild battles with a one-mon party.
- **Planner v2's key sees behind every door.** Its value follows each label
  with greedy steps that try every label, the bias found on 2026-12-08
  (`docs/planner-key-v3.md`), so exploring is marked wrong. Under the fair
  veto computed on the same follow-up values a random pick scores 99% / 86%,
  so the per-decision score cannot separate planners.

## Common rules

- **Calibration arms** are reported beside every model, on the same points:
  random pick (expected value), and the trivial policies named per eval
  below. A model "beats" another only when the 95% CI of the paired
  difference (bootstrap over states or worlds, 10,000 resamples, seed 0)
  excludes 0. Every number is printed with n and its 95% CI.
- **Held-out seeds.** Synthetic evals use seeds 900000-999999
  (`worldgen.EVAL_SEEDS`). `gen_sft_planner.py` and `gen_sft_battle.py`
  refuse those seeds (`worldgen.training_seeds`). No FireRed state is ever
  trained on.
- **Pinning.** Every results file records the git commit it was made at. All
  arms of one eval are run on the same commit of the simulator and harness;
  a change to either means rerunning every arm.
- **Provider errors** are retried and never scored. An unparsed reply or an
  action the screen does not offer is wrong.

## E1. FireRed battle v3 (real game, emulator)

The transfer test for battles.

- **States:** every battle snapshot in `states/tables/*/battle` (115 from
  the four non-drifted DeepSeek runs), deduplicated as in v2. Prompts are
  rendered by the current harness, as in v2.
- **Draws:** each offered action is forced and the battle finished with
  `oracle.rule_battle`, at **40 offsets** (idle frames 0, 3, 6, ..., 117), the
  same offsets for every action of a state, so actions are compared draw by
  draw. Outputs go to `states/eval/battle_v3/`; the v2 outcome files are not
  touched. Before the full run, one state is timed and the 40 draws of one
  action are checked to give more than one distinct trace (outcome, HP,
  turns); if fewer than 10 distinct traces, the offsets are widened and the
  change noted here before any scoring.
- **What a draw records:** outcome (won or caught = win; lost; ran or the
  enemy fled), and the **fought-HP fraction**: HP left of the mons that were
  on the field, over their HP at the decision (not their max HP after a
  level-up), capped at 1. This is battle key v2's objective
  (`docs/battle-key-v2.md`) with the HP base fixed, so training labels and
  the eval share one objective.
- **Best action:** battle key v2's rank (most wins; then highest mean
  fought-HP on won draws; then fewest turns; then fewest losses; then menu
  order).
- **Wrong action** (pre-registered test, alpha 0.05 one-sided, no
  correction):
  1. *Wins:* its win rate is at least **10 points** below the best's, and an
     exact sign test on the draws where exactly one of the two won rejects
     "equal" at 0.05; or
  2. *HP:* not wrong by 1, both win on at least half their draws, its mean
     fought-HP on draws both won is at least **0.15** below the best's, and
     a paired sign test on those draws rejects at 0.05.
- **Run:** a run is never a win, so in a wild battle it is wrong whenever
  some fight wins at least 10 points more often with significance. This is
  the same stance as battle key v2 ("prefer trying to win over fleeing").
  Default, and the user's to change.
- **Informative state:** at least one offered action is wrong. Only
  informative states are scored. A state with any refused action or any
  unfinished draw is dropped, as in v2. Drop counts are reported.
- **Calibration arms:** random over offered actions; always `fight(1)`;
  never-run (uniform over offered non-run actions); the rule's own pick
  (`rule_battle` on the snapshot); the key's best (100% by construction).
- **Model arms:** the stored v2 replies (9B, SubQ, DeepSeek) are rescored
  with no new calls. States new to v3 (not in v2's 97) get new SubQ replies
  (2 samples) and 9B replies on Modal (2 samples, thinking off, the v2
  sampling); DeepSeek is not rerun.
- **Reported:** n informative, per-arm score with CI, and paired difference
  against always `fight(1)`. If always `fight(1)` is within CI of the key's
  best on the informative set, the report says the eval cannot measure
  battle skill on these states.

## E2. Synthetic battle eval (simulator, held-out scenarios)

The in-distribution battle test: varied species, levels, trainers, bags,
parties of one to three. The simulator matches the emulator on 97/97 real
battle points (`sim_battle_screen_check`).

- **States:** standalone battle scenarios from `gen_sft_battle.py`'s
  sampler, seeds 900000-900299, played by the key itself (`play-key`
  trajectory), up to `MAX_DECISIONS` decisions each. Every decision is a
  candidate state, with its harness prompt as rendered by `SimRunner`.
- **Draws:** **200** paired offsets per action (0-199 RNG positions).
- **Best, wrong, informative, run:** the E1 rules exactly, with the
  fought-HP base the HP at the decision.
- **Sampling:** at most 2 informative states per scenario (evenly spaced),
  so one long battle does not dominate; target 200 informative states.
- **Calibration arms:** as E1, plus "best damaging move" (the strongest move
  by `oracle.best_move_slot`).
- **Model arms:** SubQ (2 samples) and the 9B on Modal (2 samples).

## E3. Synthetic episode eval (planner, simulator, held-out worlds)

The planner test that matters: does the planner get further through a quest
it has never seen? Per-decision keys cannot judge exploring fairly; whole
episodes can.

- **Worlds:** seeds 900000-900039 (40), battle gates set by
  `gen_sft_planner.world_setting(seed)` as in training.
- **Play:** exactly `gen_sft_planner.play_seed`'s loop (SimRunner, the
  scripted executor, `rule_battle` in battle, the same prompt), with the
  arm as the planner, **60 planner decisions** or 1500 runner steps, or the
  badge, a whiteout or a refusal. No answer key, no veto: the arm's plan is
  carried out as given. An invalid reply is retried once with the harness's
  error, as in the live harness; a second invalid reply ends the decision
  with no target and counts as invalid.
- **Primary metric:** quest progress fraction at the end (flags set over
  the chain's steps), per world, mean over worlds with paired bootstrap CI.
  Secondary: badge rate, steps reached by decision 20 and 40, invalid-reply
  rate, stop causes. A refusal stop is reported as its own cause and the
  world keeps the progress it had (refusals depend on behaviour, so they are
  shown per arm).
- **Calibration arms:** random over the CHECKLIST labels the harness would
  accept; a fixed explorer rule (first not-done label in this order: person,
  sign, door not entered, edge not crossed, unseen area; ties by label);
  and the quest oracle (`sim_play_check`'s planner, which knows the quest's
  exact scores) as the ceiling.
- **Model arms:** SubQ and the 9B (Modal), one episode per world each.

## E4. FireRed planner v3 (real game, rescore only)

A sanity check on real FireRed states, not a skill score.

- **States and replies:** eval v2's 84 points and every stored reply (no new
  calls).
- **Fair veto:** computed on each label's **own** rollout (`first`, the tier
  of carrying out that label alone, in the stored keys), never on the
  follow-up: a label is a mistake if the harness refuses it, or it finds
  nothing new (tier below 1) while another label's own rollout finds
  something new, or it blacks out in some draw while another label finds
  something new with no blackout.
- **Scored set:** only points where the veto rejects at least one offered
  label.
- **Reported:** mistake-free rate with CI per arm and variant, the
  invalid-label rate (a target not on the CHECKLIST) as its own column, and
  random.

## The headline

Live FireRed milestones stay the headline. Offline, the SFT comparison
reports E3 (planner) and E2 (battles) in distribution, E1 and E4 for
transfer to the real game.

## Note on v2

2026-12-09: eval v2 and battle eval v2 are superseded for the reasons above.
Their recorded numbers are kept unchanged in `STATUS.md` and the result
files; they are not to be quoted as skill measures.

## Amendment 1 (2026-12-09, before any 9B arm is scored on v3)

Agreed with the user after reviewing E2 and E3. SubQ arms already scored are
rescored or rerun under these rules; no threshold above changes.

### Battles

- **Solver key.** Battle key v2's continuation (`rule_battle` after one
  forced action) cannot value two-step plans (status then a non-strongest
  move, set up twice, switch to absorb) and favours early potions, because
  only the forced action can heal. The best action and every action's value
  now come from a **battle solver**: depth-limited search over the player's
  own choices in the simulator, averaged over paired RNG draws, with leaf
  playouts by the best of a fixed portfolio (greedy damage; heal at a third
  of HP or less when a potion is left; status first then attack; set up then
  attack). The E1 wrong-action test is unchanged, applied to the solver's
  draws. The solver is accepted only when it (a) beats `rule_battle` and the
  heal rule on whole held-out battles with a CI-separated win rate, and (b)
  finds the expected line on a pre-written set of test battles (sleep then
  attack against a stronger foe, a stat drop against a physical attacker,
  paralysis against a faster foe, switching to a type advantage, no potion
  that does not change the winner).
- **Potion gate.** An item is never best, and never makes another action
  wrong, through the HP tie-break: only through the wins test.
- **Wasted items** are reported per arm: the share of replies that use an
  item where a non-item action has at least the same win rate.
- **E1** is rekeyed in the simulator from the real snapshots (the
  `sim_battle_screen_check` construction, 97/97 states match the emulator),
  since the solver runs in the simulator only. States the simulator refuses
  are dropped and counted.
- **E2** is rekeyed with the solver on the same 449 states (same prompts);
  stored replies are rescored, no new calls.
- **E5. Whole battles.** The arm plays every decision of held-out battles
  (seeds 910000-910499). Metrics with paired CIs: win rate, fought-HP left,
  items used per win, turns. Calibration arms: random, `rule_battle`, the
  heal rule, the solver (ceiling). A **strategy split**: scenarios where the
  solver wins at least 30 points more often than `rule_battle` (200 draws),
  reported on its own.

### Planner and executor

- The model stays the executor in live runs (user, 2026-12-09). Planner
  evals keep a scripted executor to isolate planning, and a full-agent
  variant measures what the live game measures.
- **E3** changes: **100 worlds** (900000-900099); the battle player is the
  solver once accepted (`rule_battle` until then, named in every file);
  episodes continue after a battle whiteout once that port is accepted (the
  setting is named in every file); the explorer baseline leaves through an
  unexplored exit when the map has nothing left, then picks at random;
  refusals are reported per arm, and arms are also compared on the worlds
  where neither was refused. Yes/no choices the scripted executor answers
  are counted per arm.
- **E3-full**: the same worlds (first 40), the model is planner and
  executor, as in live runs. Same metrics, plus executor invalid-call and
  off-target rates.
- **E7. Executor decisions** (simulator, held-out worlds 900100-900199):
  executor prompts sampled along scripted episodes; a reply is correct when
  the harness accepts it and it makes progress on the current target (the
  target is reached, or the walking distance to it on seen tiles drops, or
  the dialogue/menu advances as the screen asks). Calibration: random valid
  call, the scripted executor.
- **E6. FireRed episodes** (real game, emulator): about 5 save states along
  the early route, 4 RNG offsets each, plain and masked; the model plans for
  40 decisions with the scripted executor and `rule_battle`; metric:
  checkpoints reached (`docs/milestones.md`) with CIs. Live milestone runs
  stay the end-to-end demonstration.

## Amendment 2 (2026-12-09, before any 9B arm is scored on v3)

Made by Claude during the user's absence under their standing instruction to
decide and record; for review. No threshold changes.

### Code changes that forced reruns

- **Seen-only navigation** (`d210b7b`, `docs/executor-audit.md`): paths now
  cross only tiles that have been on screen (audit: 84 unseen walking steps
  -> 0). **Blocked targets** (`817d67b`): the scripted executor reports
  `target_blocked` after two identical "no known path" errors instead of
  retrying until the target expires. Both change E3, E3-full, E6 and E7
  trajectories, so every arm is rerun on this code: E3 cheap arms at
  `fa83b19` (same `src/` and E3 code as `817d67b`), SubQ and later arms at
  `817d67b` or a later commit with the same E3 code. Results from before are
  archived (`episodes_base`, `episodes_navfix`, `episodes/subq_prenav_43`,
  `fr_episodes/*_prenav`) and not compared with the new ones.
- The E3 oracle falls from 0.717 to 0.604 under seen-only routing: after a
  block it stops when no label beats staying put. It stays the documented
  oracle (a ceiling for the planner, not a perfect player).
- **E7** prompts are rebuilt at `817d67b` (`states/eval/executor_v3b`); the
  stored set predates the navigation fix (24/100 worlds differ).
- **Provider errors** retry 6 times with waits of 30/60/120/240/300 s
  (`spike/provider_retry.py`), are never scored and are counted per arm. The
  first E6 SubQ run lost 20/40 episodes to free-provider timeouts and ran on a
  different commit from the random arm; both E6 arms are rerun.

### Battles

- **E3 keeps `rule_battle`** as its battle player. The solver costs about
  2.1 s per decision with a heavy tail (one battle took 52 minutes), which is
  too slow inside 100 episodes of up to 60 decisions.
- **No whiteout continuation.** The post-whiteout warp and healer cutscene
  timing is not measured, so the simulator cannot match the emulator; the
  option stays refused and episodes end at a whiteout.
- **E1** is rekeyed in the simulator with 40 paired draws (the real
  snapshots' offsets); 26 of 96 points are dropped as unsupported by the
  simulator (counted).
- **E2** keeps the same 449 states and prompts; stored replies are rescored.
- **E5** uses seeds 910000-910399 (400, not 500) for the solver arm's cost.

## Amendment 3 (2026-12-09, after the E1/E2 solver rekeys, before any SFT arm)

User decision: for battles, **E5's strategy split is the primary metric**;
E2-hard and E1-hard are secondary.

- **Why.** Under the solver key E1 and E2 cannot separate battle skill:
  always `fight(1)` scores within a few points of the models (E2 87.8% vs
  SubQ 90.8%; E1 0.929 vs 0.900).
- **Primary: E5 strategy split.** Whole held-out battles where, at some
  decision, the solver's action wins at least 30 points more often than
  `rule_battle`'s over 200 paired draws. Per arm: win rate on split
  scenarios with its 95% CI and the paired difference against `rule_battle`
  and against the solver (bootstrap over scenarios, 10,000 resamples,
  seed 0). Calibration arms: random, rule, heal, solver; every LLM arm is
  reported on the seeds it played. A strategy-rich held-out set (E5-hard,
  seeds 920000-920299) is added once its sampler is accepted and is reported
  the same way.
- **Secondary: E2-hard and E1-hard.** States where `fight:1` is a wrong
  action under the solver's wrong-action rule (potion gate applies), and a
  second variant where `rule_battle`'s own pick is wrong. Report n, each
  arm's score with its 95% CI, paired differences against `fight(1)` and
  `rule_battle`, and wasted items. Defined from stored solver results only.
- **Headline comparison:** prompted 9B vs SFT 9B on the E5 strategy-split
  win rate, with the paired CI over split scenarios. An improvement is
  claimed only when that CI excludes 0; E2-hard and E1-hard support it.
- E1 and E2 keep their full-set tables for reference only.

## Amendment 4 (2026-12-09, world version 2 and the fast solver in E3)

User decisions of 2026-12-09: a second-mon gift on the required path, the
gym leader's team no larger than the guaranteed party, and the fast solver as
the default battle player for planner data, executor data and E3. No
threshold changes.

- World generation is versioned. `worldgen_version` 2 is the default and is
  recorded in every world, episode and data line; version 1 lines replay
  byte for byte (`spike/worldgen_version_check.py`).
- Version 2 makes the first route's gate key a required gift of a second
  party mon (first-stage species, never the starter's) and caps the gym
  leader's team at the party the quest path guarantees. On 400 training
  worlds (oracle planner, scripted executor, `rule_battle`) whiteouts fall
  47.2% -> 34.2% and quest completion rises 15.5% -> 25.0% (paired CIs
  exclude 0); the leader still wins 47.6% of two-mon starts.
- The fast solver (`battle_solver.FAST_CONFIGS["fast"]`) is the default
  battle player of `gen_sft_planner`, `gen_sft_executor` and E3, recorded in
  every output; `rule_battle` stays selectable.
- All E3 arms are rerun on version 2 worlds with the fast solver (100 worlds
  900000-900099, `states/eval/episodes_v4`): oracle 0.658 [0.599, 0.716],
  explorer 0.356 [0.322, 0.391], random 0.194 [0.162, 0.227]. Earlier E3
  results are archived and not compared (version 1 worlds, `rule_battle`).

## Amendment 5 (2026-12-10, E5 battles do not end on a stall replan)

Found in the first 9B E5 run (416 of 500 seeds before the budget stop): 98
of the 9B's battles ended "unfinished" because the harness's
repeated-signature stall trigger (one signature 4 times in 12 decisions)
counted battle moves, asked the planner mid-battle, and E5's loop treats any
planner turn as the end of the battle. It fired even while the enemy's HP
was falling (seed 910011: TACKLE, 1 HP a turn). The calibration arms play
the battle simulator directly and never meet the trigger, so the scoring was
unfair to every LLM arm. No threshold changes.

- `RunConfig.battle_stall` (default on: the live harness and all data
  generators are unchanged) says whether decisions made in battle count
  toward the stall trigger. E5 turns it off for every LLM arm
  (`eval_battle_whole.open_runner(..., battle_stall=False)`), so a battle
  ends only on a win, a loss, a run, a catch or a refusal.
- Battles that ended on the stall replan are archived
  (`states/eval/battle_whole/stalled_qwen.jsonl`) and replayed: the
  stored decisions replay deterministically and the model is asked from the
  first decision after the old stop. Battles that ended any other way are
  unaffected (the trigger never fired in them) and are kept.
- Reported alongside: a whiteout (`SimEpisodeEnd`) is a loss; a simulator
  refusal (party-screen fade after a switch, the battle BAG) is counted per
  arm and is a loss in the win rate, as before (refusals follow from the
  arm's own choices). The 9B had 30 refusals in 416 battles.
- Live runs (E6) keep the trigger on for every arm. The planner SFT data
  holds a few credited rows (4 at this writing) whose stall trigger came from
  repeated battle moves (a battle result in the last 4 RECENT lines);
  the mix builder drops them (no regeneration).

## Amendment 6 (2026-12-12, the survived rate beside the win rate)

User decision: `run` matters in wild battles. When the player cannot win (low
HP, no healing item, a stronger wild mon), fleeing beats fainting, and the
teacher models did flee in live play; the solver's rank puts wins first, so in
700 training rows `run` was never the label and the trained model blacks out
instead of fleeing. Trainer battles cannot be fled (the game refuses).

- **E5 reports "survived"** (won or ran, i.e. not lost) beside the win rate,
  with the same paired 95% percentile bootstrap CIs, overall and on the
  strategy split, for every arm including the calibration arms. The win rate,
  the split definition and every existing threshold are unchanged; the two
  rates can differ only in wild battles, where a flee is possible.
- **A `heal_run` calibration arm** is added as the scripted reference: the
  heal rule, and in a wild battle flee at a third of HP or less when no
  healing item is usable.
- **Run labels are opt-in** in the solver label step
  (`POKELLMON_RUN_LABELS=1`, default off): run is the label when its survival
  rate beats the best non-run action's win rate by at least `WIN_GAP` and an
  exact paired sign test rejects at `ALPHA`. Existing pools and the E1/E2 keys
  are unchanged.

## Amendment 7 (2026-12-13, the SFT v3 prompt switches and the low-HP probe)

SFT v3 is trained with five prompt switches on: `target_fixes`,
`facts_not_verdicts`, `show_status`, `show_move_types` and `field_items`
(`RunConfig`, read from `POKELLMON_TARGET_FIXES`, `POKELLMON_FACTS_NOT_VERDICTS`,
`POKELLMON_SHOW_STATUS`, `POKELLMON_SHOW_MOVE_TYPES`, `POKELLMON_FIELD_ITEMS`).
Every eval must be able to run with the same set, and one GPU box must produce
the whole comparison.

- **One switch set per report.** `spike/eval_switches.py` reads the five
  variables into `RunConfig` for E3, E5, E6 and E7 (and records them for the
  val decision eval). Every result row carries `switches` (the five booleans)
  and `switches_tag`; a row written before this amendment counts as all off.
  A report keeps the dominant set and drops (with a note) rows from another
  one, and refuses to pair arms run under different sets. With any switch on,
  results go to a `_sw_<tag>` folder, so they never mix with the old runs.
- **No change when the switches are off.** The defaults are all off: prompts
  re-render byte-identical to the 2026-12-10 harness (checked on stored E7
  prompts), and recorded runs replay unchanged.
- **E5 on the box.** `run_evals.sh` plays the E5 scenarios (scripted arms),
  then the strategy-split seeds and the rest of the 500 for every arm
  (resumable), and can run the low-HP probe.

**Low-HP planner probe** (`spike/eval_low_hp.py`), pre-registered before any
arm runs. Held-out synthetic worlds from the E3 range (seeds 900000-900099;
building only, never training) are set up in a town beside a Pokemon Center,
with the lead mon at about a sixth of its HP. Half the prompts carry a
`POTION`, half do not (seed parity). The planner is asked the first planner
turn of a run.

- **Heal place:** a person inside a Pokemon Center, a door that leads to one,
  or a label that names one. **Grass target:** a door into a map with wild
  encounters, or a region/edge on such a map.
- **Success, with a POTION:** a valid `use_item("POTION", slot)` on a hurt
  (not fainted) party member, or a heal place.
- **Success, without:** a heal place. (Drafted as "a heal place, or a
  valid target that is not toward wild grass"; changed on 2026-12-13 before
  any model arm ran, because with it the `random` calibration arm scored
  100% and the half could not separate arms.)
- Reported beside success: the heal-target rate, the valid-potion rate and
  the grass-target rate, per arm and variant, with a Wilson 95% CI.
- **Calibration arms:** `rule` (potion on the hurt lead when it has one, then
  a heal place, else a non-grass point) and `random`. LLM arms use the E5/E7
  arm names and run on the eval box. The probe's `check` covers the scoring
  rules on synthetic replies.
