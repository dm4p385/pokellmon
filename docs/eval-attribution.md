# A: why runs get stuck, harness or model (v021-v030)

Question: when a run stalls, is it because the harness hid or misstated
something, or because the model chose wrong with the facts in front of it?

## Method

- `spike/eval_attribution.py` finds stuck stretches in 13 counted runs
  (v021-v030, aborted seeds excluded): 15 or more consecutive model
  decisions (auto steps not counted) with no new tiles, new text, first map
  visit, checkpoint, or party or bag change. It found 20 stretches and
  dumped each (calls, planner replies, planner prompts) to
  `states/eval/stretches/` (not committed: run logs).
- Two fresh agents labelled them, 10 each. They were given the game's ground
  truth for this segment and the rubric, but not our hypotheses. Every label
  quotes the prompt line it rests on. Raw labels:
  `states/eval/labels_00_09.json`, `states/eval/labels_10_19.json`.
- Labels: H-MISSING (information absent), H-FALSE (a harness statement was
  false or misleading and the model acted on it), H-BLOCKED (the right
  action was unavailable or refused), M-WRONG (information present and true,
  action available, model chose wrong, including following its own wrong
  notes).

## Result

| Primary cause | Stretches |
|---|---|
| M-WRONG | 17 of 20 |
| H-FALSE | 2 (09: north area marked done short of the edge; 02: starter ball marked done before YES/NO) |
| H-BLOCKED | 1 (10: north area done at (12,3), no north-edge label offered) |

A harness fault is involved, as primary or secondary cause, in 6 of 20.
Four of those six are already fixed: the area target ending short of the
edge (09, 10; fixed in v029), balls labelled as persons (00; v029), and the
exhausted exit door (14; v030). Still open: the talk counted as done before
the YES/NO answer (02), and sign text credited to a person (06).

## What the model gets wrong when the facts are there

- **Never takes the unexplored north.** EN or XN was listed, and often named
  in the refusal's own "valid targets", in nearly every M-WRONG stretch. The
  model chose doors, signs and people it had already used.
- **Follows its own wrong notes.** "Mom says he's in town", "Oak is at
  Indigo Plateau", "Just received Charmander!" (with `Party: none` on
  screen), "must read S5 first". Once written, a wrong belief steers many
  later turns.
- **Reasons correctly, then acts against it.** It writes "Oak is absent from
  the lab" and then targets the lab door again (01, 04, 08).
- **Invalid targets.** Repeated `set_target("Oak's lab")` and
  `"N2@Oak's lab"` after the refusal listed the valid labels (15, 01).

## Caveats

- One labeller per stretch, and the labellers are models. Each label quotes
  its evidence so it can be checked; I have not re-labelled them all.
- "Information present" is judged from the prompt text. Present is not the
  same as salient: EN is one line among about 15. That judgement belongs
  with the model, and B tests it directly.
- Mostly older harness versions (v021-v024 make up half). The newer
  verdicts, such as the strict executor and plan queue, appear in fewer
  stretches.
