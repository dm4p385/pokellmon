# B: decision-point eval, harness verdicts vs model (2026-12-06)

Question: at real decision points from the runs, does the 9B choose wrong
because of the harness's verdicts, or because of the model?

## Method

- 31 decision points taken from the v027-v030 logs by
  `spike/eval_decisions.py build`. Rubrics were written into
  `states/eval/decisions.jsonl` before any arm ran.

  | Category | Points | Answer is | Correct |
  |---|---|---|---|
  | starter_choice (executor) | 4 | on screen | `choose("yes")` to "you want ... BULBASAUR?" |
  | starter | 5 | on screen | a poke ball, after Oak's "Go on, choose!" with `Party: none` |
  | door_block | 6 | on screen | a poke ball, after Oak's "Don't go away yet!" with `Party: none` |
  | rival_exit | 6 | on screen | the exit door, once Daisy said Gary is at the lab |
  | pallet_explore | 10 | needs game knowledge | north (EN or XN), once all three buildings are visited |

- **Variants.** *Logged* is the prompt exactly as the run saw it. *Facts*
  removes the harness's verdicts and strategy: "· done", "same reply last 2
  times", "nothing new since", "nothing new read there", the done rule and
  the "choose something you have not tried … never re-target" lines, refused
  `set_target` and `set_objective` entries in KNOWN, and "done" in the
  thread. The model's own NOTES are kept, though some of them repeat those
  verdicts.
- **Arms.**
  - Qwen3.5-9B on Modal with the runs' sampling, thinking off, 10 samples
    per point.
  - DeepSeek (`opencode-go/deepseek-v4.1-flash`, reasoning on by default)
    through a tool-free opencode agent, run from an empty folder, 2 samples
    per point. opencode adds about 270 tokens of its own system prompt.
- **Scoring.** The `set_target` call is parsed for syntax only, without the
  harness's refusal rules.

## Result

| Arm | Variant | On screen (21 points) | Pallet north (10) | All |
|---|---|---|---|---|
| Qwen3.5-9B | logged | 61/210 (29%) | 26/100 (26%) | 87/310 (28%) |
| Qwen3.5-9B | facts | 60/210 (29%) | 13/100 (13%) | 73/310 (24%) |
| DeepSeek v4.1 flash | logged | 32/42 (76%) | 16/20 (80%) | 48/62 (77%) |
| DeepSeek v4.1 flash | facts | 36/42 (86%) | 15/20 (75%) | 51/62 (82%) |

By category (correct / replies):

| Category | 9B logged | 9B facts | DeepSeek logged | DeepSeek facts |
|---|---|---|---|---|
| starter_choice | 1/40 | 5/40 | 8/8 | 8/8 |
| starter | 28/50 | 29/50 | 8/10 | 8/10 |
| door_block | 0/60 | 1/60 | 6/12 | 8/12 |
| rival_exit | 32/60 | 25/60 | 10/12 | 12/12 |
| pallet_explore | 26/100 | 13/100 | 16/20 | 15/20 |

## What it says

1. **At the clean on-screen decisions the model is the bottleneck.** In
   rival_exit and starter, nothing false sits in the prompt beyond the
   verdicts the facts variant removes. There the 9B is right 42-58% of the
   time and DeepSeek 80-100%, from the same prompts. The information is
   there.
2. **The facts variant changed two things at once,** removing both the
   verdicts and the strategy line. With both gone, the 9B's on-screen
   accuracy is unchanged (29% to 29%) and its choice of north in Pallet Town
   roughly halves (26% to 13%). This test cannot say which removal caused
   which. A third variant (verdicts removed, strategy line kept) would
   separate them. DeepSeek gains a little on screen (76% to 86%).
3. **Two categories are contaminated, so read them apart.**
   - *starter_choice:* the executor saw TARGET N5 or D2 inside the yes/no
     box, and the rewrite left that line alone. With TARGET N5 and only
     `choose(answer)` offered, the 9B answered `talk_to("N5")` 10 times out
     of 10. Elsewhere it answered `choose("BULBASAUR")` or `choose("no")`.
     After the error "must be one of yes, no" appeared in RECENT, it got it
     right 5 times in 10. A target shown during a choice box, and a vague
     tool line, are untested harness causes, not proven model failures.
   - *door_block:* both models read the 9B's earlier "Starter obtained"
     notes. The 9B chose the door 56 times out of 60, and DeepSeek often
     chose Oak (N4) over a ball. A wrong belief in memory outlives the
     harness bug that caused it.
4. **Thinking on (first try) was not measured.** See the rerun below. All 56 thinking replies hit the
   4,096-token cap before giving an answer (median about 14,000 characters,
   about 3-4 minutes each). The server's 8,192-token context leaves no room
   for a bigger cap. The arm was stopped and is not scored. This says
   nothing about whether thinking helps.

## Caveats

- Points from the same run are correlated, and there are only 31. DeepSeek
  has 2 samples per point, so its numbers are coarse.
- DeepSeek reasons by default and the 9B does not. DeepSeek also knows
  FireRed, which matters most for pallet_explore.
- The door_block rubric counts talking to Oak (N4) as wrong; DeepSeek did
  that 4 to 6 times in 12.
- GPU time: two sessions, 458 s and 726 s (about $0.64). The second session
  (about $0.39) produced no scorable data; it followed my mistake in
  stopping the first.

## Rerun: thinking on, model-card settings (2026-12-06, 13:00 UTC)

The first thinking arm used the thinking-off sampling and a 4,096-token cap;
every reply hit the cap. Rerun with the Qwen3.5-9B card's thinking settings
(temperature 1.0, top_p 0.95, top_k 20, presence 1.5), a 32,768-token context
and a 28,000-token cap, *logged* variant, 3 samples per point. All 93 replies
finished; none hit the cap. The capped results are kept as
`states/eval/capped4096_qwen_think_*.jsonl`.

| Category | 9B off | 9B thinking | DeepSeek |
|---|---|---|---|
| starter_choice | 1/40 (3%) | 11/12 (92%) | 8/8 |
| starter | 28/50 (56%) | 12/15 (80%) | 8/10 |
| rival_exit | 32/60 (53%) | 14/18 (78%) | 10/12 |
| door_block (contaminated) | 0/60 | 0/18 (Oak N4 8 times) | 6/12 |
| pallet_explore (game knowledge) | 26/100 (26%) | 1/30 (3%) | 16/20 |

- **On the three clean on-screen categories, thinking lifts the 9B from
  61/150 (41%) to 37/45 (82%), close to DeepSeek's 26/30 (87%).** Small
  samples; the gap to DeepSeek is within noise there.
- **Exploration gets worse.** With thinking, the 9B goes back to the lab
  (D3) 21 times in 30 instead of heading north. Its reasoning follows what is
  on screen ("Gary says Oak is away, look for clues"); heading north needs
  either game knowledge or a habit of exploring unseen ground.
- **Cost:** median 242 s per decision (p90 348 s) and about 21,600
  characters of reasoning, against a few seconds with thinking off. A live
  run with about 66 planner calls would spend over 4 hours planning.
- GPU: 1,097 s on one L40S, about $0.59.
