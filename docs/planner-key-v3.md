# Planner key v3: a mistake veto plus outcome credit

Decided 2026-12-08 with the user. Replaces the eval v2 key's role as the
planner training filter (`spike/sim_key.py`, `spike/gen_sft_planner.py`).

## The problem

The eval v2 key values a label by carrying it out, then following it with up
to two greedy steps. Each greedy step tries every label in the simulator and
keeps whichever turned out best. The follow-up therefore knows what is behind
every door. A player only knows what the game has shown it. It has to read
signs, talk to people and open unseen areas to find out where the quest goes.
The key gives that information no value beyond its own rung (a clue is 2, a
new map is 3), because its follow-up never needs it. A label was acceptable
only within 1.0 of the best, so a sensible exploring move lost to the door
that, in hindsight, led to the quest.

Evidence from the 101 DeepSeek worlds (`states/sft/planner`, replayed by
`spike/planner_key_audit.py` with every prompt byte-equal):

- Of 245 first labels the key rejected, 233 lost to a label worth 5 (quest
  progress inside three calls). The teacher's label was mostly worth 3 (a new
  map). The rejected labels were mostly signs, people and unseen areas. The
  key preferred doors and exits.
- Example, seed 2002 step 15: the teacher reads the town's second sign to
  find the gym ("S1 was only a town motto; S2 may point toward the gym").
  The key wanted an unentered door, because a quest person stands behind it.
- Decisions the key rejected went on to more quest progress on the teacher's
  own run than accepted ones. Over the next 10 decisions the mean gain was
  0.95 against 0.68 (cluster-bootstrap CI of the difference -0.45 to -0.09).
  By the end of the world 50% of rejected decisions are followed by progress
  within 8 decisions against 37% of accepted ones.
- The audit's best-versus-worst test (key-best 44% vs key-worst 20% progress
  over 3 labels) used the same all-seeing follow-up, so it mostly shows the
  key agreeing with itself. It is not evidence that the key ranks fairly.

## The rule now

1. **Veto** (`sim_key.acceptable`). A label is rejected only for a mistake a
   player who cannot see ahead could also have avoided:
   - it finds nothing new (value below rung 1, new tiles) when another label
     finds something new, or
   - some draw of it ends in a whiteout while another label finds something
     new with no whiteout.

   When no label finds anything new, the old rule applies. The key does not
   rank the labels that pass. Unsupported labels still drop the decision.
   98% of the teacher's first labels pass, against 82% under the old rule
   (kept as `sim_key.hindsight_acceptable` for comparison).
2. **Outcome credit** (`gen_sft_planner.credit`). A decision is credited when
   the world's true quest progress rises within `OUTCOME_WINDOW` = 8 planner
   decisions on the teacher's own run. 8 is the median number of decisions
   between two quest steps in the 101 worlds (quartiles 5, 8 and 10; 95
   steps). New worlds store `quest_progress` per decision and
   `final_progress` per world. The 101 old worlds use
   `states/sft/planner/progress.jsonl` (`planner_key_audit.py progress`).

`train.jsonl` (the main set) holds the kept and credited examples.
`train_all.jsonl` adds the kept ones with no progress after them. On the 101
worlds that is 361 examples from 57 worlds and 651 from 95 (it was 295 and
619 under the old rule).

## Limits

- Credit rewards a whole stretch that reached the next quest step, including
  any wasted move in it. It is the usual filtered behaviour cloning trade.
  The window bounds it, but it does not judge single moves.
- The 20-decision cap per world (set to save DeepSeek calls) cuts many worlds
  before their next quest step, so their late decisions cannot be credited.
  With a free teacher the cap can rise.
- The decision-level eval v2 score uses the old rule (pre-registered).
  `eval_v2.py report` now also prints the share of replies with no mistake
  under the veto. A random pick already scores 99% (seen) and 86% (held out)
  there, so decision-level scores cannot separate good planners from merely
  sane ones. Full-run milestones stay the headline metric.
- `planner_key_audit.py` q2 (later plan steps) was run with the old rule.
