# Notes for the write-up

Running log of findings, decisions and numbers worth telling, kept as they
happen so the write-up does not have to reconstruct them. Each entry names
where the evidence lives. Newest last. Started 2026-12-09.

## Evaluation design

- **Pre-registration with dated amendments** (`docs/eval-v3.md`). Every
  change after seeing data is an amendment with its reason, made before the
  affected arm is scored. Amendments 1-4 so far: solver key and potion gate;
  reruns after the navigation fixes; E5 strategy split as the primary battle
  metric; world version 2.
- **Calibration arms everywhere.** Each eval reports random and a scripted
  or oracle arm beside the models, so a score is read against a floor and a
  ceiling, not alone.
- **Held-out seeds enforced in code** (`worldgen.EVAL_SEEDS`, 900000-999999):
  every data generator refuses them.

## Finding: the first battle key rewarded potion spam

- Battle key v2 forced one action, then finished the battle with a rule that
  never heals, so the only way to heal was the forced action itself: 60% of
  training labels were potions (`docs/battle-key-potion-study.md`). The user
  spotted that it would teach potion spam, which is not viable with scarce
  potions, and that a one-step lookahead cannot value two-step plans.
- Fix: a depth-2 search solver over paired random draws with a portfolio of
  playouts (`spike/battle_solver.py`), accepted on pre-written test battles
  (10/10) and on whole held-out battles: wins 86.7% [82.7, 90.3] vs the
  attack rule 72.3% and the heal rule 80.0%. Potion gate: an item is never
  best through the HP tie-break. Solver labels: items 9% (was 60%).
- With the solver key, SubQ's wasted items rose from 4.5% to 14.5% of
  replies: the potion spam was in the teacher too, hidden by the old key.

## Finding: our battle evals could not see skill

- Under the solver key, "always use move 1" scores 87.8% on E2 vs SubQ
  90.8%, and 0.929 vs 0.900 on E1 (real FireRed states). Early-game battles
  are mostly won by attacking.
- Fix (Amendment 3): E5 whole battles with a **strategy split** (battles
  where the solver wins at least 30 points more often than the attack rule)
  as the primary metric. On the split (52 of 300 battles): rule 28.8%, heal
  69.2%, solver 90.4%. E2-hard (54 states where move 1 is wrong): fight(1)
  0%, rule 16.7%, prompted 9B 20.4% [11.1, 30.6], random 44.7%, SubQ 56.5%
  [44.4, 68.5].
- Follow-up: a strategy-rich battle sampler so more battles need tactics
  (agent running).

## Finding: the harness leaked unseen map data through pathfinding

- Audit (`docs/executor-audit.md`): prompts were clean, but the navigator's
  BFS used the full map, so walks crossed tiles the player had never seen
  (84 steps in 40 audit episodes; 8 goals reachable only through unseen
  area). This leaked into training trajectories and live runs. Raised by the
  user's question "if this is how we train the planner, is exploration
  broken?".
- Fix: paths only over tiles that have been on screen (`d210b7b`), and the
  scripted executor reports a blocked target instead of retrying it until it
  expires (one episode had spent 1,494 of 1,500 steps on that). Unseen steps
  84 -> 0. E3 oracle 0.717 -> 0.604: part of the old ceiling was the leak.

## Finding: whiteouts came from world difficulty, not play

- 49% of synthetic episodes ended in a whiteout. Diagnosis
  (`docs/whiteout-diagnosis.md`, 400 worlds): the gym leader caused 109 of
  192 whiteouts, beating a one-mon party 76% of the time, because the worlds
  gave one starter, no catching, no evolution and almost no potions. Better
  battle play alone (fast solver) only cut whiteouts 48.8% -> 44.0%.
- Fix (user decision, world version 2): a required gift of a second mon
  before the gym, and the leader's team no larger than the guaranteed party.
  Whiteouts 47.2% -> 34.2%, quest completion 15.5% -> 25.0% (paired CIs
  exclude 0); the leader still wins 48% of two-mon starts.
- Fast solver for in-episode battles: 10 draws, depth 1, 0.24 s/decision,
  wins 87.7% vs the full solver's cost of ~10 s/decision.
- Open: catching is being ported to the simulator so worlds can include it.

## Baseline: prompted Qwen3.5-9B vs the teacher

| Eval | 9B prompted | SubQ (teacher) | scripted / oracle | random |
|---|---|---|---|---|
| E4 planner, fair veto (seen / held-out) | 44% / 57% | 82% / 81% | - | 56% |
| E7 executor decisions | 0.682 [0.64, 0.73] | 0.890 | 0.850 | 0.320 |
| E6 FireRed episodes, new checkpoints | 0.95 [0.65, 1.27] | running | - | 0.93 |
| E2-hard battle states | 20.4% | 56.5% | rule 16.7% | 44.7% |
| E3 v4 quest progress (100 worlds) | 0.186 [0.157, 0.217] | running | oracle 0.658, explorer 0.356 | 0.194 |
| E5 whole battles (463 of 500, Amendment 5) | 51.0% [46.4, 55.7] | - | rule 68.2%, heal 77.4%, solver 83.2% | 40.8% |
| E5 strategy split (82 of 91) | 26.8% [17.1, 36.6] | - | rule 25.3%, heal 65.9%, solver 90.1% | 29.7% |

The prompted 9B plans no better than random (E4, E6) with 16-25% invalid
replies, executes clearly worse than the teacher (E7), and barely beats
always-attack in battles where attacking is wrong (E2-hard).

## Finding: the stall trigger ended the model's battles early (2026-12-10)

The first 9B E5 run scored 42.1% wins, about random (40.8%). Breaking the
"unfinished" outcomes down: 98 of 416 battles ended because the harness's
stall trigger (same action 4 times in 12 decisions) counted battle moves,
asked the planner mid-battle, and the eval treats a planner turn as the end
of the battle. It fired even while the enemy's HP was falling (TACKLE doing
1 HP a turn). The calibration arms play the simulator directly and never
meet the trigger, so only LLM arms were penalised. Fix (Amendment 5): E5
turns battle moves off for the trigger; the stored decisions replay for
free and the model is asked from the old stop on. The same trigger had
put a few false "stall" planner rows into the SFT data (4 credited); the
mix builder drops them, no regeneration. Lesson: break a surprising score
down by outcome before reading it as model skill; an eval loop that exits
on any non-battle turn hides harness events as losses.

After the fix (463 of 500 battles): 51.0% wins, 18 points below the rule
(68.2%); on the strategy split 26.8%, level with the rule (25.3%) and far
below the heal rule (65.9%). Simulator refusals 47 of 463 (10%: party
screen fade 26, battle BAG 17). Before the fix: 83 whiteouts, 30 simulator refusals (party
screen fade after a switch, battle BAG), 30 runs; 25% of the 9B's E6
replies and 18% of its E3 planner replies were invalid.

## Data and teacher

- Teacher: SubQ (free on OpenCode Go). The free DeepSeek route refuses calls
  made through a custom agent ("free models work in OpenCode"), so it was not
  used for bulk data.
- Executor labels from SubQ, kept only when a replay shows progress: 88.2%
  kept vs the scripted executor's 84.5% on the same 400 prompts; SubQ right
  and scripted wrong in 16 cases, the reverse in 1.
- Throughput: SubQ latency rises with concurrency (12-26 s per call at 4
  parallel, 45-70 s at ~20), but total throughput still rises; at 20
  workers planner data ran at roughly 50 worlds per hour.

## Process notes

- Agents were free SubQ models dispatched in parallel worktrees, each with a
  red/green check; the orchestrator verified checks on main before merging.
- Costs: Modal 9B baseline session $1.96 (`docs/modal-budget.md`).
- Mistakes worth admitting: a skip step killed the whole Modal session script
  (the GPU app was stopped by hand, no overspend); the first E6 SubQ run lost
  20/40 episodes to provider timeouts before retries with backoff were added.

## Catching (2026-12-10)

- The user noticed the worlds never teach catching, which is core to
  FireRed's early game and part of why the gym was so hard. Catching is being
  ported to the simulator (proven against emulator recordings) behind an
  off-by-default world switch, so existing data stays valid (user: no dataset
  regeneration).
- Labels: the battle solver values winning the current battle, which says
  nothing about catching. Design (`docs/catching-labels-design.md`): extend
  the solver with an analytic catch probability (pret's formula) and a team
  value calibrated by paired episode outcomes (catch vs not from the same
  state); a rule oracle for easy cases and as a calibration arm; a new eval
  E8 (catching judgement, badge rate primary). Planned for a later training
  round, not SFT v1.

## Eval gaps (open, 2026-12-10)

Reviewed with the user; none is amended into eval-v3 yet.

1. **E3-full never run.** Every E3 number is plain E3 (the model plans; a
   scripted executor walks, the fast solver battles). E3-full (first 40
   worlds, the model as planner and executor) is the only offline measure
   of the agent as it plays live. Added to the run list (user, 2026-12-10).
2. **E7 is 97% free movement** (388 of 400 prompts); dialogue, menus,
   yes/no, party and items have 12.
3. **No isolated healing / Pokemon Center eval** (only inside E3).
4. **No catching eval** (E8 designed, after SFT v1).
5. **Live milestones M1-M4 and cost per milestone** (the original plan's
   headline) not measured in the v3 era; E6 (40 episodes) is the proxy.
6. **E1-hard** named secondary in Amendment 3, not computed.

## SubQ throughput (2026-12-10)

Calls were not slow (median 21 s), but the tail was: p90 150 s, p99
1,121 s, and the slowest 10% of calls held 62% of the wall time. Each call
also started a private opencode server (`--standalone`, about 2.5 s of CPU),
and 40 at once loaded the 10-core Mac to a load average of 73, slowing the
simulators and the agents' checks too. Fix (`fc5a8bd`, off by default):
one shared `opencode serve` for every call (0.2 s of CPU per call) and
hedging (a duplicate call after 90 s, first reply wins). Possible bias to
note: hedging keeps the faster of two replies, which may favour shorter
answers.

## Executor data v3 and the solver clairvoyance check (2026-12-10)

- Executor v3 (agent, merged `d561d7a`): 600 version-2 worlds, stratified by
  situation, 2,364 prompts, 2,118 kept by SubQ (89.6%). go_to falls from
  74-76% of kept rows to 45%; choose 26%, talk_to 22%. A first scan suggested
  the 435 `choose("no")` labels declined gifts; parsing the newest TEXT READ
  entry shows every one answers "give a nickname?" and every `yes` accepts a
  gift mon: the labels are right, but nickname-no is one trivial pattern in
  16% of executor rows (cap it in the mix). No sign/menu/dialogue prompts:
  the harness auto-advances dialogue.
- Clairvoyance check, ordinary battle set (269 decisions, 200 draws): with
  the same draws at depth 1, picking the leaf policy per draw (clairvoyant)
  vs one policy per action by its mean (honest) changes the best action in
  18.2% of decisions and makes the clairvoyant pick significantly worse in
  4.1%; mean inflation 2.2 win-rate points per action, max 29. Against the
  stored depth-2 labels the honest depth-1 pick differs in 42.8% and calls
  the stored label significantly worse in 13.4%, but that comparison mixes
  depth with clairvoyance (depth 1 cannot value two-step plans).
- Clairvoyance check, hard set (395 decisions, 200 draws): the honest pick
  differs from the stored depth-2 label in 33.4% but calls it significantly
  worse in only 2.0% (8); mean honest regret of the stored label 0.80
  points (1.84 on the ordinary set), >= 10 points in 6 decisions (13
  ordinary). Same-draws depth 1: best action changes in 23.8%, the
  clairvoyant pick is significantly worse in 0.5%; inflation 3.4 points per
  action, max 31. Proposal (pending the user): keep labels where honest
  agrees or ties, relabel or drop the 44 flagged decisions; no regeneration.

## Explorer (2026-12-10)

The user: the explorer is "genuinely the only way this project succeeds".
Two mockups were rejected (a summary dashboard; a static page of packed
colour tiles, "data slop"). Research (`scratch/research/explorer-*.md`): no
existing eval viewer (Inspect, Docent, Braintrust, LangSmith, Weave, Zeno)
renders game state, per-step engine values or aligned arms; the closest
templates are the lichess analysis board (per-step engine verdict over a
scrubbable replay) and AISI Transect (labels on a shared turn axis, each
linked to its transcript passage). The data audit verified that every
synthetic case can be rebuilt exactly from its seed plus the recorded
replies (E5 model battles in 0.1 s, E3 worlds in 1-5 s, E7 by snapshot), so
the explorer replays instead of re-logging, and verifies every replay against
the recorded run. Design: `docs/superpowers/specs/2026-12-10-explorer-design.md`.

Battle text line breaks (2026-12-10, `scratch/research/battle-text-newlines.md`):
the game breaks "X used\nTACKLE!", "\nfainted!" and stat-change lines where
the simulator writes one line. No stored prompt is affected today: none of
the 269 SFT battle prompts, 449 E2 prompts or 193 real battle prompts contain
a used/fainted/stat message (prompts only carry the opening line and the
single-line `fight(n) -> ok: used X` summary). Latent: it would matter if a
prompt ever shows the battle log. Fix site: `src/pokellmon/sim/battle.py`.

Explorer frontend on real data (2026-12-10): every breakdown cell that counts
cases opens the case table filtered to that row and arm, and
`explorer/web/scripts/click.mjs` checks the table count against the cell for
all 218 such cells on e3, e5, e7, sft_planner_subq_v3, sft_executor_v1/v3 and
sft_battle_solver (0 mismatches). Breakdowns that count decisions or per-step
rows (tool called, trigger, first rejection, label action) cannot be opened
as a case list: the case table has no field for them. E3 oracle scores are
"minus the targets still needed to reach the badge", so a gap of 1 is about
one extra target and a gap of 0.5 is the oracle's tie-break for unseen areas
(`Quest.score_labels_at`); the reference panel now says so in words. Two E3
timelines replay with a mismatch against the record (900005 subq, 900011
oracle) and show the red banner. The home page's featured case is chosen by a
stated rule from the source JSON, not typed in.

First findings from the explorer (2026-12-10):
- Of the 44 battle labels the honest check calls significantly worse, only
  19 lose win rate (all by >= 10 points: 13 ordinary, 6 hard); 24 have the
  same honest win rate as the honest best and are flagged on HP left (the
  rule's tiebreak), 1 by a few points. So the labels that clearly need
  fixing are 19, not 44 (seen on the solver audit page, e.g.
  `sft_battle_solver` seed 20000 decision 1: every action wins 200/200, the
  flag is HP only).
- Standalone battle prompts (battle training data and E5) carry filler
  context: Location "Player's house 1F", a map grid, a CHECKLIST and a goal
  from the stub room the battle is staged in. A real battle prompt carries
  the real map. Realism gap to weigh for SFT; not changed (no regeneration).

## Audit of jobs finished 2026-12-09/10 (written 2026-12-10)
- Planner parser: a reply with set_target(...) on the same line as prose is
  rejected as "empty reply" (`src/pokellmon/output.py:632`). E3 v4 9B: 268 of
  4,849 decisions, repair fixed 161; SubQ 53 of 5,557. The message is wrong
  (the reply is not empty), so the repair prompt misleads.
- Unseen-area targets (EW/EE/EN) that cannot be finished: E7 scripted
  reference fails 33 of its 60 misses on go_to("EW") with distance 0 -> 0;
  E3 SubQ has 281 "failed or expired twice" refusals on area targets. Likely
  the same cause (unverified).
- "Valid targets now: none" dead end: E6 SubQ 13 of 39 episodes, E3 SubQ 3,
  planner_subq_v3 2 worlds.
- E6 SubQ: 5 of 39 episodes ended on provider timeouts (no reply in 300 s).
- E3 v4 arms ran on different commits, but the play path is unchanged
  (only `battle_stall`, default on = old behaviour).
- battle_solver data: 33 of 122 battles gave 0 informative decisions.
- Root cause of the stale area target (verified on E7 point 900101-03):
  seen tiles update at the start of a step (`runner.py:651`,
  `world.update(before)`), but the area "done" check runs after the step
  with the old seen set. The next executor call gets a finished target,
  go_to("EW") errors "unknown label", that error counts as a target
  failure, and two in one map visit ban the direction ("EW failed or expired
  twice"). Area labels are directions, so later, different west areas are
  banned too. E7: 41 of 400 points have a finished target; without them
  scripted 0.947, SubQ 0.936, 9B 0.749, random 0.343.
- E3 9B parser refusals: 89 of 100 episodes touched, 80 would take a
  different path (median decision 14), so the episode score cannot be
  rebuilt offline from saved replies.
- E3 oracle stops "policy exhausted" 38/100: at least 17 on a quest door
  whose warp "did not fire" (e.g. 900009 D5, Brovale Town (23, 8), not
  root-caused), 3 on "no way to stand next to N1".
- E3 decision mix: oracle talks to people on 32% of decisions, SubQ 11%,
  explorer 11%; SubQ crosses edges on 30%.
- Correction: SubQ does talk to people. In 34 E3 worlds it talked to 81% of
  people on maps it visited (86% of quest people); the oracle 46% (83%).
  "11% of decisions" was a share-of-decisions artefact. SubQ stalls before
  a gate (17 of 34) or a giver (11 of 34).
- Dead ends ("Valid targets now: none") are door bans, not area bans:
  E6 SubQ 11 of 13 banned an exit door (Oak's lab D2 x5: the game blocks
  leaving before the starter). Two more harness bugs found:
  (a) `navigation._try_warp` returns None when no path over seen tiles
  reaches the door's front tile, which `walk_to` reports as "the warp ...
  did not fire" (E3 900000: door at the view's bottom row, front tile
  unseen); it counts as a failure and bans the door;
  (b) the scripted executor carried a town door's blocked reason to the
  house's D2 (same label, different map) and banned the house exit.
- Executor rows in mix v2: go_to 1390 and talk_to 544, all copying the
  planner's target label; choose 570 (no 446, yes 124); explore/walk_to
  276, of which 78 are on finished area targets (stale-target bug).
- Battle sets: ordinary 124 battles, 551 labelled (156 in mix); hard 100
  battles, 603 labelled (17 unsupported), not exported. Honest best differs
  from the label 43% / 33%; 62 of 100 hard battles are 1-vs-1 wild.
- Fixes on branch `harness-target-bugs` (e21a77e), behind
  `RunConfig.target_fixes` (default off so old runs replay): area target
  finished at step start; "no known path ... explore first" instead of "did
  not fire"; repeated executor errors counted only since the target was set.
  `spike/target_fixes_check.py` checks each off and on.
- With the fixes on, E3 world 900009's oracle stop is confirmed a no-route
  door (two "no known path" errors at (20, 3) for D5 at (23, 8)), but the
  oracle still stops: it does not explore toward a door it cannot reach.
  The oracle's 38 early stops will not fall until the oracle does that.

## 2026-12-11: how much SFT data the target bugs touched (exact count)

`spike/data_regen_count.py` replays every world behind SFT mix v2 with
`target_fixes` off and on and compares each training prompt byte for byte.
With the fixes off, 2,776 of 2,780 executor rows and all 234 planner rows
reproduce exactly, so the replay is faithful.

| Source | Rows | Same under the fixes | Changed | Worlds with a change |
|---|---|---|---|---|
| Planner (`planner_subq_v2`) | 234 | 47 | 187 (80%) | 30 of 30 |
| Executor (`executor_subq_v1-v3`) | 2,780 | 680 | 2,096 (75%), 4 not reproduced | 1,043 of 1,260 |
| Battle | 156 | not affected | 0 | - |

A changed row is not one wrong line: the stale-area error early in an episode
shifts the whole trajectory, so by the row's step the player is elsewhere with
another target (executor 9144 step 47: Nailey Town (21, 3) target EW became
(7, 2) target XN). Text invariants a generator should have refused: 78
executor rows target an area missing from their own checklist; 1,307 executor
and 104 planner prompts carry the stale-area error in their history.

Also found on 2026-12-11: E7 `evaluate_reply` replayed replies outside the
stored candidates on a version 1 world; the v4 set is version 2, so the 9B's
first reply crashed (fixed in `fd8595c`). The old v3b set was version 1, so
its scores stand. Executor SFT labelling passed the version and is unaffected.

## 2026-12-11: four more harness bugs, found by making the oracle finish

Each fix is behind `target_fixes` and checked off and on in
`spike/target_fixes_check.py` (cases F-I).

- Failure bans never reset. The planner is told a label "failed twice in this
  map visit", but `FailureCounter.reset_map` was never called, so a ban
  lasted the whole run. A door that failed only for want of a seen route also
  stayed banned after the route came into view. Now counts reset on a map
  change, and "no known path" or "no way to stand next to" failures are
  lifted when new tiles are seen or a talk on the map is done.
- A gate person who steps aside. In E3 world 900052, talking to the gym's
  gate person opened the gate and the person left. The harness reported the
  talk as "blocked: object gone", and the gym door it had blocked stayed
  banned. Now that talk is done.
- The planner asked mid-battle. A gym leader's talk is done once the battle
  starts, so "target done" asked the planner at every battle step. The oracle
  named the leader again each time: 1,432 of 1,453 planner calls in world
  900080 came during battles, and 27 of 100 E3 oracle worlds hit the decision
  cap. A model would lose about one call per battle. Now the trigger waits
  for the battle to end.
- The oracle's next step can be a person out of view when no unexplored area
  is listed. Only what is on screen is listed, so nothing leads there. The
  oracle now walks to the nearest sign it has not used yet. Doors are
  excluded: one looped in and out of a Pokemon Center (seed 9002).

E3 oracle progress, same 100 worlds: 0.688 at the start of the day, 0.797
with the ban fix, 0.838 with the gate fix, and 0.864 [0.833, 0.893] with the
battle fix. Badges went from 0.27 to 0.40, and decision-cap stops from 25 to
1; no world stops stuck any more. The rest are mostly whiteouts (55), which
are down to the battle player, not the planner.

## 2026-12-11: SubQ over HTTP, and gates on the data

The old SubQ path (`eval_decisions.opencode_reply`) started an `opencode
run` process for every call: an agent session, a title call, and a hedged
second process after a delay. Planner worlds took about an hour each (3,089
to 4,174 s mean per world in `planner_subq_v1` to `v3`). `spike/subq_client.py`
sends one request per call over a kept-alive connection to the opencode
server's raw generate endpoint, with only our prompt. One call took 1.3 s,
and 16 real mix prompts on 8 threads took 22.5 s of wall time (5.6 s mean per
call), with no rate limits.

A disk cache keyed by prompt hash makes reruns free. It is seeded with the
7,460 recorded SubQ replies (`spike/subq_cache_seed.py`), so a regenerated
world replays the recorded replies until the fixed harness first shows a
different prompt. That is the "replay until divergence" plan with no
separate replay code. Each reply records its transport.

`spike/sft_gates.py` lists the bug text that reached training data:
- stale-area errors;
- an area target missing from its checklist;
- "did not fire" and "object gone";
- "Valid targets now: none";
- runner exceptions.

In mix v2, 1,303 of 2,656 executor rows and 102 of 226 planner rows hit a
gate. Generators now skip a gated prompt without asking the teacher, and
`build_sft_mix` refuses to write a mix with one. Data runs refuse to start
without `POKELLMON_TARGET_FIXES=1` and record it on each world.

In a 10-world executor dry run, 40 prompts were labelled in 59 s: 7 from
recorded replies and 33 over HTTP. No row was gated, and 38 of 40 were kept.

## Case study: E3 v4 world 900004, Qwen 9B (2026-12-11)

The run stopped at the decision cap with quest progress 0.2: it got the
ANTIDOTE from GREJER (flag `g1`) but never reached `g0`. To get `g0` it had
to talk to REKEL in the Todeafield Town house (door D2), who gives a MAREEP.
That opens the road on Route 85 to Gushaw City and its gym.

- **Step 23 (model error).** REKEL was on screen as N1, the oracle's best
  pick. Qwen wrote "confirmed no new items or clues remain" and left by D2.
- **Step 35 (harness: person forgotten).** On its second visit the player
  stood at the door with REKEL off screen. People are listed only while
  visible, and `last_points` keeps only the last render of each map, so
  "Not done on other maps" lost "person N1" for good.
- **Step 36 (harness: door exhausted).** Back in town, Qwen picked D2 again,
  which was the oracle's best. The harness refused it ("D2 is exhausted"),
  although the house still had an unread sign and the forgotten person.
  `door_exhausted` does not check what is still undone inside.
- **Steps 101-116 (edge confusion).** Qwen wanted Route 85, which is through
  XW, but picked XE, which leads to Route 58. It did this eight times, until
  the decision cap.
  - The CHECKLIST shows edges as `XW edge crossed`, with no destination.
  - The destination appears only on the exits line, as "left -> Route 85;
    right -> Route 58".
  - The model itself wrote "re-cross XE to Route 85" at step 76.
  - It also invented targets such as `N1@Route 85`, copying the
    `label@map` form that TARGET HISTORY prints.

Across all 100 E3 v4 Qwen worlds (explorer replays):

| Issue | Count |
|---|---|
| A person dropped from "Not done on other maps" without a talk | 73 events in 49 worlds |
| "Door exhausted" refusals | 169 |
| Refusals where the refused door was the oracle's best | 23 |
| Edge picks whose reply names a different destination than the edge's (rough heuristic) | 39 of 217 |

The current harness still behaves this way, but **SubQ solves the same
world with it**. In E3 v6 (current harness), SubQ talked to the Route 85
guard, went into the house, explored north, saw REKEL and talked to them
(`g0`), then whited out on Route 58 in a battle. In its first 29 v6 worlds it
had 0 first-reply "exhausted" refusals.

Decision: no harness change. The prompt already holds what a careful player
needs: the exits line names where each edge leads, and exploring the house
shows REKEL again. Telling the model that a building is unfinished would be
the harness solving the task (user's call, 2026-12-11). These are Qwen
failure modes that SFT should fix:
- leaving a person on screen without talking to them;
- mixing up which edge leads where;
- inventing `label@map` targets.

One caveat for the write-up: the "door exhausted" refusal is a guard against
loops that can also block a correct move. In Qwen's E3 v4 runs, it refused
the oracle's best door 23 times. It applies to every arm alike.

## Run write-ups by SubQ (2026-12-11)

`explorer/writeups.py` writes a review of every run.
- **Facts from code:** it builds a digest from the verified replay: the quest
  chain, every decision against the oracle's best pick, refusals, battles and
  map ping-pong.
- **Prose from SubQ:** SubQ writes the review from the digest, citing steps.
- **Checks:** a cited step that isn't in the run, or a tag outside the list,
  is sent back once.

On Qwen's 900004 run, the first write-up named the same root causes as the
manual analysis, with no bad citations. The prose is still a model's: in
SubQ's 900004 write-up it tagged "never-found-key-person" for a run that did
find REKEL. The page header says to check cited steps.

They have already surfaced one harness message bug.
- **Where:** `fight(1): error: move slot 1 did not consume PP` appears in 5 of
  the first 25 SubQ E3 digests.
- **What happens:** the lead fainted before it could move, and the game asked
  "Use next POKéMON?". `tools.fight` reports an error only because the next
  screen is that yes/no box, not the party menu.
- **Effect:** only the battle history text. The solver plays these battles,
  so planner decisions are unaffected. Not changed, because a fix would alter
  prompts already in the data.

## Final-harness evals (2026-12-11, `target_fixes` on)

The same model and settings as the baseline above, re-run after harness
fixes A-I. Qwen is served on Kaggle T4x2 (TP=2, fp16). SubQ runs over HTTP.

| Eval | 9B prompted | SubQ (teacher) | scripted / oracle | random |
|---|---|---|---|---|
| E7 v5 executor decisions | 0.833 [0.795, 0.868] | 0.963 | scripted 0.985 | 0.360 |
| E3 v6 quest progress (100 worlds) | 0.204 [0.161, 0.248], **52 of 100** | 0.499 [0.444, 0.553] | oracle 0.857, explorer 0.356 | 0.236 [0.201, 0.273] |
| E3 v6 badge rate | 0.00 (52 worlds) | 0.14 [0.07, 0.21] | oracle 0.41 | 0.00 |
| E6 v2 FireRed new checkpoints | 1.03 [0.72, 1.34], **32 of 40** | 1.27 [0.97, 1.62] | - | 0.90 [0.57, 1.25] |

- **E3:** on the 52 shared worlds Qwen is level with random (-0.001
  [-0.054, +0.054]). Qwen had 973 refused replies in 52 worlds and 16%
  invalid decisions. Half of its worlds stop because no valid label is left
  ("exhausted" 25, decision cap 25). SubQ beats random by +0.262 [+0.204,
  +0.320] and gets 14 badges. The oracle shows the worlds are solvable
  (0.857, 41 badges), so the gap is in planning, not the harness.
- **E6:** SubQ beats random (+0.38 [+0.05, +0.68] new checkpoints, n=40).
  Qwen is level with random (+0.06 [-0.28, +0.38], n=32) with 10.4% invalid
  replies against SubQ's 0.2%.
- **E7:** the executor gap is smaller than the planner gap. Qwen moved from
  0.682 (old harness) to 0.833, still well below SubQ's 0.963.
- **Reading:** the prompted 9B is a usable executor and a poor planner. SFT
  v1 should move E3 and E6 most if it works. E7 has less room.
- **Commits:** the E6 SubQ episodes span ac18ba9, 033468e and 5159254. The
  only code change between them is the E6 resume of provider-cut episodes
  (`spike/eval_fr_episodes.py`), so the harness is the same.
- **Pending:** Qwen's last 48 E3 worlds and 8 E6 episodes wait on Kaggle
  kernel live22, queued since 07:09.

## SFT v1 run (2026-12-11)

- **Box:** Vast RTX 6000 Ada 48 GB, spot at the minimum bid $0.2005/h
  (instance 65270139). Kaggle's T4 queue and interactive sessions never
  allocated a GPU in more than 4 h (7.4 of 30 weekly hours used), so the
  9B baseline arm moves to the Vast eval box with the SFT arm.
- **Run:** Qwen3.5-9B, bf16 LoRA r16/alpha 32 on all attention and MLP
  projections (29.1M trainable), mix v3 (3,371 train / 220 val), 3 epochs,
  1,266 steps, effective batch 8, lr 1e-4 cosine. About 4.6-5.3 s/step,
  2,300-2,650 tokens/s, 37.5 GB of 48 GB, GPU at 100%.
- **Cost:** $0.47 GPU on the ledger (2.31 h incl. loading), no reclaims.
- **Val loss:** 0.366 (100), 0.329, 0.311, 0.303 (400), 0.311, 0.307,
  **0.2945 (700, best)**, 0.301, 0.310, 0.310, 0.313, 0.314, 0.3135 (1266).
  Train loss fell to ~0.22-0.28 in epoch 3: epoch 3 overfits.
- **Behaviour probe (30 held-out val prompts, exact action match):**

| Step | Planner (10) | Executor (15) | Battle (5) |
|---|---|---|---|
| 422 (epoch 1) | 3 | 15 | 1 |
| 844 (epoch 2) | 7 | 15 | 1 |
| 1266 (epoch 3) | 6 | 15 | 1 |

- **Adapters:** `states/sft/runs/sft-v1/best_adapter` (step 700, default
  for the evals) and the final one in `states/sft/runs/sft-v1/`.
- **Incidents, both mine:** (1) the val-patience check was inverted (`<`
  for `>`) and stopped the run at step 400 with val loss still falling;
  the format checks only produced two evals, so it never fired. The driver
  was hard-killed before it destroyed the box; resumed from checkpoint-400
  after clearing `should_training_stop` saved in its trainer state. Lost
  about 3 GPU-minutes. (2) The driver's 60 s sync loop died under
  `pipefail` when the local checkpoint dir did not exist yet; a stand-in
  loop pulled checkpoints instead. Fixed in d37ca91.
- **Open:** battle is 1/5 at every probe; look at its replies before the
  evals (too few rows to judge, and the exact-match probe may be strict).

## SFT mix v4 (2026-12-11)

Mix v3's battle role failed its probe (1/5, where "always fight(1)" scores
4/5) because battle was only 144 rows (4%). v4 keeps v3's planner and executor
rules, adds battle data and rebalances, and is byte-identical to v3 when the
new flags are off.

**Build command** (new flags are default-off; `--battle-cap 800` keeps battle
near the 25% share target):

```bash
.venv/bin/python spike/build_sft_mix.py --out states/sft/mix/v4 \
  --planner-dir states/sft/planner_subq_v4 \
  --battle-dir states/sft/battle_solver \
  --battle-extra-sets ordinary-nonstrategic,hard-honest \
  --battle-extra-dir states/sft/battle_solver_v4 \
  --battle-cap 800 \
  --executor-dir states/sft/executor_subq_v4 --executor-cap 1200 \
  --battle-val-min 100 --battle-max-fight1-share 0.5 \
  --planner-rare-upsample 3 --planner-rare-below 100 --planner-rare-cap 100
```

**Summary** (3,133 rows: 2,891 train / 242 val from 1,594 seeds):

| source | exported | capped | train | val | share |
|---|---|---|---|---|---|
| planner | 1,047 | 1,047 | 1,049 | 84 | 36.2% |
| battle | 861 | 800 | 700 | 100 | 25.5% |
| executor | 5,485 | 1,200 | 1,142 | 58 | 38.3% |

Train is over its source count for planner because the rare upsample is
added after the split (1047 + 86 = 1133).

**Battle sources** (861 before the 800 cap):
- ordinary strategic: 144 (v3's set);
- ordinary non-strategic: 112 (attacking is usually right);
- hard set where the solver label equals the honest open-loop best:
  290 of 439;
- newly generated battles: 315 informative rows from 151 battles.

`spike/battle_label_drops.json` is applied to every battle row: 13 rows
matched in v4 (12 in v3's strategic set plus one ordinary non-strategic row;
the 6 hard entries are already excluded by the honest filter).

The "~395 ordinary non-strategic" estimate was optimistic: the 551 written in
the earlier notes counted *keyed* decisions; only 269 informative decisions
were ever written, and 156 of those were strategic. So the shortfall was
filled by generation rather than by more existing rows.

**New battle generation** (`gen_sft_battle.py play-solver`, seeds 40000-40150,
8 workers, `SFT_BATTLE_SOLVER_DIR=states/sft/battle_solver_v4`): 151 battles,
579 keyed decisions, 315 informative (54%), 7 unsupported, 1 draw error, 0
time-cap skips. Per battle: mean 114.6 s, median 23.4 s, p95 496.8 s, max
959.8 s; per decision mean 23.1 s, median 8.4 s, p95 103.7 s. Solver time
17,297 s, wall about 43 min for both batches.

**Battle label distribution** (after cap and drops):

| | train (700) | val (100) |
|---|---|---|
| fight:1 | 318 (45.4%) | 50 (50.0%) |
| fight:2 | 180 (25.7%) | 25 (25.0%) |
| fight:3 | 52 (7.4%) | 5 (5.0%) |
| fight:4 | 13 (1.9%) | 0 |
| switch | 108 (15.4%) | 18 (18.0%) |
| item | 32 (4.6%) | 2 (2.0%) |

fight:1 was 50.7% of the pre-cap union, so `--battle-max-fight1-share 0.5`
was set; after the battle cap it was already 46% and nothing was dropped.

**Battle validation:** 100 val rows from 32 battles, split by battle seed.
The 5% hash draw gave 56 rows, so `--battle-val-min 100` moved 14 whole
battles from train (ascending seed digest, stable).

**Planner rare situations** (train; val unchanged at 84 rows):

| situation | v3 | v4 before upsample | v4 after |
|---|---|---|---|
| target done | 616 | 616 | 616 |
| new text | 304 | 304 | 304 |
| target_blocked | 22 | 22 | 66 |
| start | 14 | 14 | 42 |
| no target | 7 | 7 | 21 |

The `planner_subq_v4` full set has only +3 target_blocked and +3 start rows
beyond the credited main set, so they were not added; the rare ones are
copied x3 in train only (cap 100 per situation).

**Tokens:** 5,533,235 per epoch (v3: 6,421,393), no row over 8,192.
Planner median 2,684, battle 1,063, executor 1,517.

**Checks:** `sft_mix_check` ALL PASS with `--battle-val-min 100
--battle-max-fight1-share 0.5` (the new `battle_fight1`, `battle_val` and
`meta_fields` audits pass and go red on planted rows). `meta.jsonl` keeps
`split` and `source` on every row.

**v3 is unchanged:** rebuilding with the old command into
`scratch/sft_mix/v3check` gives `cmp`-identical train.jsonl, val.jsonl and
meta.jsonl to `states/sft/mix/v3`.

**Label quality worry:** the generated rows are not honest-filtered (no honest
precompute exists for the new seeds), and 276 of 315 are `hp_only_pick`: the
solver label is not provably ahead on wins, so the HP tie-break or a later key
picked it. The hard set, by contrast, keeps only honest-best labels. If the
battle probe is still weak after v4, filter or relabel the generated rows
before adding more.

## Live runs with the game primer (2026-12-17)

Box: Vast RTX 3090 on-demand (Quebec), $0.217/h, vLLM 0.34, base
`Qwen/Qwen3.5-9B` plus LoRAs `v3e2` and `v2e2` pulled from the private HF
repo on the box (`boot.sh --hf-lora`, 6 s; nothing big uploaded from the Mac).
All runs: bedroom start, temperature 0.7, all prompt switches on, plus
`game_primer` (general goal "beat the game" and a HOW THE GAME WORKS block)
and `fast_actions` (frames outside thinking unpaced; thinking frames keep the
60 fps clock).

| Run | Best checkpoint | How it ended |
|---|---|---|
| v3e2 primer1 | C3 lab | stopped by hand at step 233 (stale "nothing new" on the balls) |
| v3e2 primer2 | C5 rival beaten | ball at 172; D2 refused after a script block; "no targets left" |
| v3e2 primer3 | C3 | no ball; looped on D2 with a false "ok"; stopped by hand |
| v3e2 primer4 | C7 Route 1 | ball at 233; blacked out on Route 1, potion never used; "no targets left" |
| v2e2 primer1 | C8 Viridian | ball at 210; Viridian at 513; 900-step cap, in the school blackboard loop |
| v3e2 primer5 (seed 2) | C8 Viridian | ball at 106; potion at 5/23 HP (step 227); Viridian at 290; blackboard loop 364-899 |

**Harness bugs found by these runs and fixed (facts mode only):**
- "nothing new since" stayed on a person after a new scene played.
- A transient script block counted toward the two-failure ban on a door.
- A walk stopped by a script's text was reported as `ok`.
- A map's only exit could be marked exhausted, leaving no target.
- Auto A on the Viridian school blackboard's topic list re-read the same
  topics forever (536 steps, no model call). `loop_guard` presses B after 20
  out-of-battle pages with nothing new (`spike/loop_guard_check.py`, on the
  real state).
- New `max_stale_steps` stop (300): no checkpoint, text, map or tile.

**Resume replay fixed:** `save_resume_point.py` stepped the recorded think
frames but reported 0, so the runner skipped its post-think re-read (Oak's
scene started while the planner thought, step 168 of v2e2) and drifted.
The runner now takes a replayed policy's `think_frames`. Both runs replay
exactly: v2e2 to step 890, v3e2 primer5 to step 360, each verified 9 steps
past the save. Resumed runs: `sft_v2e2_primer1_r890`, `sft_v3e2_primer5_r360`.

**Low-HP probe, v3e2:** 84% overall (potion 100% [92.9, 100], no potion 68%
[54.2, 79.2]), above the pre-registered 70%. Teacher (subq) 58%, random 34%.

**Counter fix (same day):** `talk_to` stood only on tiles next to a person,
so nobody behind a counter (pret behaviour `MB_COUNTER` 0x80) was reachable:
the Viridian nurse at (7, 2), the Mart clerk, the 2F clerks. v3e2 picked the
nurse twice and got "no way to stand next to N1"; no Qwen run under harness
walks could heal at a Centre. DeepSeek had worked around it with
`walk_to(7, 4)`, `face("up")`, `interact()`; the SFT data has 585 `talk_to`
executor calls and no such fallback, and the synthetic worlds have no
counters. `gen_maps.py` now records counter tiles in `maps.py` (additions
only) and `_approach` also stands across a counter from a person, as the game
allows. `spike/counter_talk_check.py`: the nurse heals 6/25 -> 25/25 (old
code: the live error). Live, `sft_v3e2_primer5_r300c` healed at step 328.
Data to-do: counter buildings in worldgen (off by default) and tool-failure
recovery rows for the next top-up.

Both earlier resumed runs got OAK'S PARCEL from the Mart clerk, then looped on
the Viridian old man's blockade instead of returning to Oak; v2e2 ended by
the no-progress stop at step 1573 (C8).

**Blockade fix (same day):** a `go_to` or `talk_to` stopped by a scene on
the same map is now `error: did not reach <label>` for every target kind
(before: doors and exits only), except a sign whose text opens one tile
away. From the step-482 resume point (`sft_v3e2_r482b`), each target behind
the Viridian old man was refused after two tries, v3e2 explored south, found
the Mart and got OAK'S PARCEL at step 571 (earlier run: never in 400 steps).
It then walked to Pallet Town (step 616) and turned back to the gym door: the
clerk's "Can I get you to take it to him?" was in every planner prompt and
the bag showed the parcel, but the objective stayed "Find the first gym in
Viridian City" and was never updated. The loop is fixed; objective revision
from a request is the remaining model weakness. Next: a prompt-replay probe
at step 617 (v3e2, v2e2, base) to see if base 9B shares it.

Fresh `sft_v2e2_primer2` (bedroom, all fixes): C3 only, no-progress stop at
step 522. Box 66263472 destroyed; credit $1.45 -> $0.95 for the session.

## Teacher on the student's stuck states (2026-12-20)

Question: is a stuck state the harness's fault or the student's? The exact
recorded planner prompts (prompt 0.30) from six places where v3e2/v2e2 got
stuck went to DeepSeek v4.1 flash and SubQ (the planner data's labeller),
10 samples each, thinking off (`spike/teacher_stuck_probe.py`, rows in
`states/pilot/teacher_stuck_probe{,_subq}.jsonl`).

| Case (student's choice) | DeepSeek | SubQ |
|---|---|---|
| Mart, parcel just received (v3e2 kept "find the gym") | 10/10 deliver | 9/10 |
| Pallet with the parcel (v3e2 said "fully checked", went north) | 10/10 | 10/10 |
| v2e2, parcel just received ("find Indigo Plateau") | 10/10 | 9/10 |
| Old-man blockade, no parcel (v3e2 retried EE/D4/S4 ~50 times) | 10/10 leave | 10/10 |
| Parcel in bag, Bulbasaur 6/25, nurse unreachable (pre counter fix) | 4/10 deliver, rest heal first | 4/10 |
| Same run at the blockade, 6/25 HP | 4/10 deliver, 6 heal first | 3/10, 7 heal |

Both teachers get every clean case right on the identical prompt; the two
low cells are healing first at 6/25 HP, a sensible choice. The prompt
carries what is needed, so these failures are the student's, not the
harness's or the labeller's. Training data explains it: of 2,093 planner
rows in mix v5, 14 show a delivery request (4 with the item in the
objective), 127 follow a received item (19 name it), and only 127 of 937
objectives cite a clue; 88% of rows teach sweeping (unseen, door, person,
sign, edge). The SFT runs reached Viridian on that sweep habit, valid
replies and the heal batch, not on quest decoding.

## Quest decode eval: Qwen arms (2026-12-20)

290 items, thinking off, temperature 0. Overall action-correct: base 9B
83.4%, v2e2 87.9%, v3e2 89.0%, DeepSeek 96.6%, SubQ 96.9%. Real FireRed /
Emerald lines: v3e2 32/40 and 32/40, teachers 36-39/40. SFT added about 5
points of reading over base. v3e2 decodes the parcel line correctly in
isolation but did not act on it live: the gap is acting, not reading.
Details and error classes: `docs/eval-decode.md`, "Qwen results". Cost
$0.13 (two Vast 3090s; the first stuck loading and was destroyed).

## Decode prefill probe (2026-12-20)

Question: does a decode line at the start of the planner reply make the
student act on a quest, before we spend on data and training?
`spike/decode_prefill_probe.py`: the recorded stuck planner prompts (four
primary: parcel_mart, parcel_pallet, parcel_v2e2, blockade; two secondary at
6/25 HP), 20 samples each at live sampling, three conditions: base (prompt
as recorded), prefill (we write the correct decode line, the model writes the
rest), self (one added instruction: start with a decode line). Pre-registered
rule: the decode line helps if prefill beats base by >= 30 points on the
pooled primary cases. Vast 3090, vLLM 0.34, thinking off.

| Model | base | prefill | self | verdict |
|---|---|---|---|---|
| Qwen3.5-9B base | 20/80 (25%) | 27/80 (34%) | 19/80 (24%) | no clear gain (+9) |
| v3e2 | 4/80 (5%) | 36/80 (45%) | 18/80 (23%) | helps (+40) |
| v2e2 | 6/80 (8%) | 49/80 (61%) | 16/80 (20%) | helps (+54) |

Secondary (low HP) cases: base 0/40 for both SFT models; prefill 10/40 and
19/40.

**Reading in context is also broken.** In the self condition, on the parcel
cases, the models decode the parcel as `receive` (got it from the clerk) or
`heal`, almost never `deliver` (v3e2 0/120, v2e2 6/120, base 0/120). The
same line in isolation (decode eval fr-0001) is decoded correctly. So the
student reads "obtained OAK'S PARCEL" as the event and misses the obligation
the clerk stated a few lines earlier. When the decode is right (prefill), the
SFT models act on it far more often.

Conclusion: the decode line is worth training, and its labels must be
decodes of the full planner prompt (the standing obligation), not of the
newest line. The training data must teach `deliver` after a `receive` that
came with a request. Vast credit fell $0.37 over this probe (two boxes rented, the slower
destroyed while loading; may include late charges from the decode-eval boxes).

## SubQ batching pilot (2026-12-20)

`spike/subq_batch_pilot.py`: 100 decode-eval items (30 template, 70
reworded) labelled by free SubQ at 1, 10 and 25 items per call; instruction
and examples sent once per call. Action-correct: B1 99/100, B10 100/100,
B25 100/100 (no decay by batch position, no parse failures). Estimated tokens
(chars/4; the client returns no usage) per correct label: 510 / 106 / 79,
so B25 uses about 6.4x fewer tokens. Caveat: B25 is only 4 calls and these
items are near SubQ's ceiling; re-check on a larger, harder sample before
locking it in. Batching applies to short text-in/decode-out rows; planner
replies need a full ~4k-token prompt each and are not batched.

## The fast/think loop, and what the harness hid (2026-12-25)

One model now plays the whole game with its own plan. A **quick turn** (no
thinking) carries on with the plan; a **thinking turn** comes on news: new
text, a blocked target, a stall, a blackout. A quick turn can ask for one with
`THINK`, and a quick turn that rewrites the plan gets one too, because the
untrained 9B's rewrites were often false ("Oak has received the parcel", with
the parcel still in the bag).

**First 9B parcel delivery.** Base Qwen3.5-9B, no adapter, from our saves with
the parcel just received. It happened only after the harness stopped hiding
Oak. Results: see the table in `STATUS.md`.

**DeepSeek V4.1 beat Brock** in the older loop with travel (`pilot1225_ds_p1`,
parcel save to Boulder Badge, steps 731 to 1726, no lost battle). So the
harness can carry a run through the first gym. What is left is the 9B.

**What the page hid from every model until tonight.** Each was found by reading
one failed turn and asking what a person at the screen would have seen.

| The page said | What was true | Now |
|---|---|---|
| nothing about Oak or the nurse from the door | they are off screen, seen before | people are remembered where last seen |
| "person" for everyone | a nurse, a clerk, a lab coat | people are told by their looks |
| "door" for every building | P.C., MART and GYM are marked outside | the building's sign is told |
| "D4 blocked: no known path" | the way was only partly seen | code heads there and looks on the way |
| door refused: "nothing new was read there" | the party was at 7/30 HP | never refused; the model decides |
| ledges are walls | jumped one way | jumped, and drawn on the map |
| 37 maps | the game has 425 | all 425 |

**Lesson.** We blamed the model for weeks of parcel failures. Part of it was
the page: the 9B planned the delivery, walked to the lab and was not told Oak
was in the room. Check what the page hides before training against a failure.

**What is still the model's.** It believes its own false notes ("delivered the
parcel to the clerk"), walks in and out of a Center without asking the nurse,
and goes for the first gym it sees. Those are reading and truthfulness errors,
and they are the training target (`docs/next-training.md`).

**Limits of this evidence.** Few runs, all from saves made by older adapters.
The saves lacked remembered people, so those were filled in from the pages the
same runs had shown and from people who never move on tiles already seen
(`spike/add_people.py`). Games were restarted when a harness bug was found, so
these are bug-finding runs, not a success rate.

**Made-up worlds, held-out seeds 900200-900204, quest steps finished.** Code
plays the battles in these worlds.

| Player | Loop | Quest steps | Won | Turns per world |
|---|---|---|---|---|
| Untrained 9B | old | 8 of 29 | 0 of 5 | 89 to 125 |
| Untrained 9B | fast/think | 2 of 29 | 0 of 5 | 53 to 62 (time ran out at 2 hours) |
| DeepSeek V4.1 | fast/think | 18 of 29 | 2 of 5 | 30 to 129 |

So the new loop has **not** been shown to help the 9B. It got about half the
turns, because it turned most quick turns into thoughts of 2 to 4 minutes, and
it was started before most of tonight's page fixes. At turn 53 both loops had
seen about as many maps. When each quest step was finished was not logged, so
scores at equal turns cannot be compared; `quest_by_turn` now records it.

**Live FireRed, the last four 9B games.** Two started after the delivery, two
with the parcel in the bag. None delivered it again and none got past Viridian
(checkpoint C9). The two with the road north open went back to the locked gym
instead. A clerk who repeats "say hi to Oak" was read as proof of delivery.

**SubQ as the teacher** (paid API, training seeds 70001-70003): 20 of 21 quest
steps, 2 of 3 won, about 4 seconds a turn and $0.12 a world by our estimate.
Its reasoning comes back encrypted, so it can teach by its visible replies only.
