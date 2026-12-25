# Decode v2: design and pre-registration

Written 2026-12-21, before any decode-v2 data exists. Changes after data
generation starts go in an Amendments section at the end, with the date and
the reason, never by editing the rules above it.

## Why

- The decode eval (`docs/eval-decode.md`) showed the student reads single
  quest lines fairly well (v3e2 89%, base 9B 83%, teachers about 97%).
- The prefill probe (`spike/decode_prefill_probe.py`, write-up notes
  2026-12-20) showed two things on the stuck planner prompts:
  - with a correct decode written at the start of the reply, the SFT models
    act on it far more often (v3e2 5% to 45%, v2e2 8% to 61%);
  - when they write their own decode in the full prompt, they read the
    parcel as `receive` or `heal`, almost never `deliver`.
- So the skill to train is reading the whole prompt into what the game wants
  now, in a form the planner then acts on. It has to work on quest kinds and
  wordings the model never saw.

## The decode line

The planner writes one decode line before its usual reply:

```
decode: goal=<free text>; need=<free text or ->; step=<verb> <object>; from=<clue or source>; closes=<Q id or ->
```

- `goal`: what the game wants the player to do, in free text. Free text so no
  kind of input is unsayable.
- `need`: what must be true first (an item, a badge, a move, a healed party),
  or `-`.
- `step`: the next concrete action, one verb from the closed set below plus
  its object as shown in the prompt (a label, person, item, place or option).
- `from`: the clue id (C38), person or sign the goal came from, or `-`.
- `closes`: the open-quest id this step finishes, or `-`.
- When nothing asks for anything, the line is
  `decode: goal=-; need=-; step=none -; from=-; closes=-` and the planner
  explores as before.

**Closed step verbs** (the harness's actions, from
`docs/decode-v2-inventory.md` section 2): `go`, `talk`, `interact`, `use`,
`heal`, `fight`, `catch`, `switch`, `run`, `answer`, `pick`, `name`, `buy`,
`store`, `withdraw`, plus `none`. A verb outside the set is a parse error and
goes to the existing repair path. The list grows only when the harness gets a
new tool.

**Open-quest list** (prompt switch `open_quests`, off by default): every
decode with a goal other than `-` becomes an entry `Q<n>` in a new OPEN
QUESTS section of the planner prompt (goal, need, source, step written),
until a decode names it in `closes`. Measured as its own A/B.

## Scope

- **Decoding covers the whole game**, FireRed and Emerald: every category in
  the inventory except the Battle Frontier. Decode-only rows are text in,
  decode out; they need no simulator.
- **Acting** (planner rows, planner GRPO) covers only what the harness and
  simulator can do. Acting scope before planner GRPO: **pending the user**
  (recommended: through the second gym: catching, shops and money, move
  learning and evolution, PC, key-item quests).
- **GRPO does not start while a big part of the game is left out of the
  decode data** (user, 2026-12-20). Catching is in from the start.

## Data

All teacher calls use free SubQ (`subq-savant-1.4-free`).

| Set | Rows | Source of the decode | Source of the reply |
|---|---|---|---|
| Decode bank (decode-only rows) | about 3,000 to 4,000 | invented scenario's own truth, kept only if a blind SubQ decode agrees | none (decode is the whole answer) |
| Existing planner rows, no quest text | about 1,500 | code: the none line | kept as is |
| Existing planner rows with quest text | 583 | SubQ, full prompt | kept, or relabelled by SubQ when it ignores the decode |
| New planner rows (synthetic worlds, quest chains) | about 600 | generator truth | SubQ, kept only if it acts on the decode |

**Decode bank generation:**
- SubQ invents scenarios in batches of 25 per call (the batching pilot kept
  quality at about 6x fewer tokens; re-checked on the first 200 rows before
  scaling). Each scenario is a short prompt context (dialogue lines, signs,
  party, bag, map facts) plus its true decode.
- A second, blind SubQ pass decodes each scenario; keep only agreement.
- Every kind gets a share; within a kind, wordings vary across the styles of
  the decode eval plus free rewording, and the relevant text sits anywhere
  from the newest line to far back with chatter in between.
- Some scenarios teach a rule early and apply it later (someone explains a
  mechanic; 30 lines later the situation needs it).
- Some use invented mechanics (an invented key item that lights caves, an
  invented obstacle) so the only way to get them right is to read.

**Leak filter (user, 2026-12-21):** the generator prompt forbids real
FireRed or Emerald plots, people and places. Every scenario is compared with
the real dialogue of both games (pret text, `scratch/decode_src/` and the
games' full script text) and dropped on a close match (n-gram overlap above a
threshold set on the pilot, or any real person or place name). Real
mechanics names stay (POKé BALL, POTION, CUT, SURF, species, moves, types),
so the data stays close to Pokémon. Quest-specific people, places, key items
and badge names are invented.

**Quality gates before scaling any set:** a pilot of 100 to 200 rows; I
read 50 by hand; record tokens per accepted row; no set scales until its
pilot is clean.

## Held-out split (fixed now)

**Held-out kinds**, never in any training row (inventory category numbers):
9 event-flag blocker, 13 dark cave / Flash, 21 special catches (Safari Zone,
legendaries), 22 fishing rods, 29 hidden items, 32 trades, 35 puzzles,
38 time/day events, 39 weather/terrain, 43 field abilities. Some are near
neighbours of trained kinds (9 vs 8), some are far, so the gap shows how
far reading transfers.

**Invented mechanics:** a held-out set of scenarios with mechanics that
appear in no training row.

**Real game text in full planner prompts:** FireRed quest lines across the
whole game, placed in synthetic planner prompts. Emerald items are built the
same way but **sealed**: scored once, at the final gate, never looked at for
design.

## Evals and pass rules

Decode eval v2 (`states/eval/decode_v2/`, built before training): seen kinds
(dev), held-out kinds, invented mechanics, real FireRed in context, sealed
Emerald in context. Teachers score it first as the ceiling.

**Gate 1, SFT v6** (short run, held-out kinds scored after each epoch, best
epoch kept):
- decode lines parse in at least 95% of planner replies;
- decode eval v1 does not drop below v3e2's 89.0% by more than its CI;
- on the stuck-state probe, the self-decode condition reaches at least the
  v3e2 prefill rate (45% pooled primary).

**Gate 2, GRPO** (from the SFT v6 adapter, reward from the generator's
truth): beats SFT v6 by at least 10 points on held-out kinds, loses no more
than 3 points on seen kinds, and E3/E6 do not regress. Otherwise the SFT
adapter stays.

**Data ablation:** v6a (new data, no decode line) and v6b (with it), same
mix otherwise, to separate the data fix from the decode line.

**Final test:** the Emerald run. Designing from earlier FireRed runs is
accepted (observations from previous runs, user 2026-12-21); the Emerald
run is the result that answers "tuned on the test". The Emerald harness port
itself must not be tuned on Emerald play beyond making memory reading and
maps correct.

**Evidence rule (agreed 2026-12-25):** made-up worlds decide, FireRed shows
what breaks, Emerald is the final proof. See `docs/challenge-rules.md`,
section 5.

## Prerequisites and order

1. Catching steps 2 to 7 (`docs/catching-port-plan.md`); step 1 landed
   (00bb2c4).
2. Decode eval v2 and the leak filter.
3. Decode bank pilot, then scale.
4. Planner rows: decorate existing, generate new.
5. Mix v6 (caps: planner share about 45%, quest rows at most about 35% of
   planner rows, equal shares per kind), SFT v6a/v6b, Gate 1.
6. GRPO, Gate 2.
7. Live FireRed runs, then the Emerald harness and the Emerald run.
