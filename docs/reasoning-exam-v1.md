# Reasoning exam v1: pass marks, written before any 9B run

Status: FROZEN 2026-12-23, before any 9B run. 100 questions (80 known, 20 explore).
SubQ: 90% known (95% interval 82-96%), 89% overall; random 28%. Every habit is at
50% or below in every known kind. sha256 (first 16): exam.jsonl 1019f7366787341e,
stuck.jsonl 03ad0b29d6cb337d, spike/eval_reasoning.py 4517ac3a08fd19f9.
Reviewed by two independent critics (2026-12-23); their fixes are in.

## What it asks

One planner page from a made-up world, one answer: the first target. Code plays
the worlds (held-out seeds 920000-929999, never used for training or another
eval). No FireRed place, quest or page is in it. The page uses the live
harness's settings. 20 questions of each kind, one per world:

| Kind | The page has shown | Right |
|---|---|---|
| deliver | we carry the item; its receiver was met earlier, waiting for it | first step back to them |
| gate | a person blocking the way said what to bring; we have it | first step back to them |
| clue | someone named the town a wanted person lives in; we have been there | first step to that town |
| heal | lead at 34% HP or less, no potion, a Pokemon Center was entered before | first step to the nearest one |
| explore | none of these; untried things here | any untried thing |

The first four ("known") are asked only when nothing on the current map is
untried, so "look around first" is never a fair answer. In every kind, no layout
habit (first or last label, first or last road, turn round) is right on more
than half the questions.

Pages with a second fair move are left out: a hurt or poisoned party (outside
heal), a road that opened in the last 6 decisions, an errand in hand or fresh
quest news (for explore), or a door or road on the checklist that the
harness itself would refuse.

A reply counts only if the live harness's parser accepts it. Unreadable or cut
replies are wrong.

## Is the exam valid? (no 9B, free)

All must hold, or the exam is fixed and this file stays a draft:

- SubQ gets at least 70% of the known questions and 70% overall.
- Every habit stays at or below 50% on the known questions.

### What changed while it was a draft (no 9B had seen any of it)

- Drafts 1 and 2: questions with vague needs or untried things nearby dropped.
- Draft 4: SubQ got 80% known, 79% overall, and all 25 misses were read. The key
  was wrong in some: heal ignored a Center already entered on the same map
  (5 of 6 heal misses), and some pages had a second fair move. The rules above
  fix that for every world; no question was picked or dropped by hand or by
  SubQ's answer. Because its misses shaped the rules, SubQ's score shows the
  exam can be solved; it is not an unbiased ceiling.
- A sixth kind, "leave" (nothing untried here, go elsewhere), was dropped: with
  the fixed key nearly every road out is right, so taking the first road passes.
- The scorer refused replies that cite a clue by ID. Fixed, and re-scored from
  SubQ's saved replies.

## The one GPU run

| Arm | Tries | Why |
|---|---|---|
| v6b, thinking off, live sampling | 8 | what we have |
| base 9B, thinking off, same sampling | 8 | tells "thinking helps" apart from "our training hurt" |
| base 9B, free to think, no word cap | 2 | the ceiling reasoning could reach |

The only limit on thinking is the 28,000-token safety stop. If more than 10% of
replies hit it, that arm is void and is not read.

## The decision (80 known questions, gaps paired by question)

First row that fits:

| Result | Path |
|---|---|
| v6b at 80% or more | the exam does not show the live failure: stop, rethink |
| thinking base at 50% or more, 20 points or more above v6b, and 10 points or more above base without thinking (both 95% intervals above 0) | teach reasoning with SFT, then RL |
| base without thinking 20 points or more above v6b (95% interval above 0) | our training did the damage: stop and discuss before any training |
| v6b above random (95% interval above 0) and never right on at most half the questions | RL from v6b |
| anything else | SubQ corrects v6b's own mistakes, then RL |

Why "never right": RL can only strengthen an answer the model sometimes gives.
"Right on 1 to 7 of 8 tries" was dropped, because a pure guesser passes it 91%
of the time.

A result within 3 points of a cut-off is reported as a close call, not a verdict.

## Side note, never used for the decision or for training

The 12 stuck FireRed pages from 2026-12-23 are asked too (8 tries each arm, 2
for thinking). v6b and v6a got 0 of 36 there. If a model does well on the exam
but still gets about 0 there, the exam does not carry over to live play and we
say so.
