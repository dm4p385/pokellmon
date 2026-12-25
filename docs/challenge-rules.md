# How Far Can Your Agent Get? (challenge rules, DRAFT)

Status: **draft, not frozen.** Values marked `[to be set]` are still open. Once
they are set this file is frozen. After that, any change is a logged
deviation that applies to every entrant, including us.

These are the same constraints the pokellmon project holds itself to (source:
`docs/milestones.md`, its information rule and budget protocol). Every entry is
judged only on the metric in section 6.

---

## 1. The task

An agent plays **Pokémon FireRed (US)** from a new game with no human help.
The score is how far it gets, measured by flags in the game's own memory.

**Flex leaderboard:** Pokémon Emerald (US), same rules, scored separately. Its
milestone flags are listed in section 9.

Any model or mix of models may be used, API or local, of any size. How the
agent is built is up to each entrant, within the rules below.

## 2. Game and start state (identical for everyone)

- **ROM:** FireRed US v1.0, SHA-1 `41cb23d8dccc8ebd7c649cd8fbb58eeace6e2fdc`.
  Each entrant uses their own legally obtained copy and checks its hash. Any
  other build or revision is invalid.
- **Emulator:** mGBA. Version: `[to be set]`.
- **Start:** cold boot, no save file. Press through the title, the controls
  guide and the "In the world which you are about to enter" pages, which show
  no readable text. The scored run starts **on the first frame of Professor
  Oak's speech**. From there the agent plays the intro itself: it reads Oak's
  speech, picks BOY or GIRL, and names itself and the rival.
- **Run variants:** each entry plays **3 runs**. They differ only in how many
  idle frames pass before the agent's first input (offsets: `[to be set]`).
  This changes the game's randomness without changing the game.
- **No shared game files:** nobody shares ROMs, save files or save states.
  Each entrant creates the start state from their own ROM by following the
  steps above.

## 3. How the agent may touch the game

- **Inputs are button presses only.** That covers A, B, Start, Select, the
  D-pad, L and R, plus waiting frames. Nothing else.
- **Not allowed:** memory writes, cheat codes, loading save states, undo,
  rewind or reset during a scored run. Speed-up (fast-forward) is fine.
- **Reading memory is allowed,** so the harness can turn RAM into text state.
  Section 4 limits what that text may contain.
- **Tools may be high level,** for example `walk_to(x, y)`, `talk_to(npc)` or
  `use_move(name)`, if every tool:
  1. turns into ordinary button presses, and
  2. acts only on what the model chose. A tool may carry out a decision; it
     may not make one.
- **No human intervention** after the run starts. If the run crashes, it ends
  there and is scored as it stands.

## 4. Information rule: what the model may see

The model sees **only what a real player has seen or been told by the game so
far**, plus general Pokémon knowledge an experienced player has.

Allowed:
- what is on screen now, and the player's own menus (party, bag, badges,
  money, Pokédex as the game shows them)
- every text the player has read so far, logged and shown back (signs,
  dialogue, battle text)
- a map of **tiles already seen on screen** (fog of war). Movement targets must
  be tiles already seen.
- names of exits and places **only once visited or named by an in-game
  source**
- what people and buildings look like: a nurse, a shop clerk, a lab coat; the
  markings on the outside of a Pokémon Center, a Mart or a Gym. Never a story
  character's name before the game gives it
- where people stood when last on screen, marked as remembered
- general mechanics: the type chart, and move power, type and PP
- in battle: the opponent's species and level, and HP **as a percentage**,
  as the game's bar shows it

Not allowed:
- enemy moves, enemy PP, exact enemy HP, hidden stats, RNG state
- unseen map tiles, the location of hidden items, warps not yet seen
- walkthroughs, guides, route lists, maps or any game-specific strategy text
  supplied by the harness, the prompt, retrieval or the agent's memory, at any
  point, including before the run
- game state read from memory that the player could not see (for example
  story flags that say what to do next)

The model's own pretraining may already know FireRed. That is allowed and is a
stated limitation for everyone.

## 5. Who decides: the model makes every game decision

- **Code may not choose for the model.** No solver or script may pick battle
  moves, switches, items, catches, targets, routes or answers in a scored run.
  A harness that plays any part of the game itself is not allowed.
- **Allowed code helpers:**
  - pathfinding to a tile the model picked, over seen tiles only
  - pressing A through plain text boxes
  - rejecting an illegal action and telling the model why
  - turning the model's choice into button presses
  - walking the whole way to a target the model named: a person, door, sign, map
    edge, seen tile, or a place this run has already visited. The route may
    cross several maps, but only over tiles and doors already seen. Code stops
    and hands back on anything new (text, a battle, a blocked way)
  - heading for a target the model can see when the ground between is not all
    seen yet: code walks toward it, looks, and goes on. It only ever steps on
    tiles already seen, and nothing about unseen tiles is told to the model
  - working the mart counter for `buy(item, count)` and `sell(item, count)`:
    the model picks the item and the count from the shelf on screen
- **When to think is a harness setting, not a game decision.** Our loop gives
  the model a long thinking turn on news (new text, a blocked target, a stall,
  a whiteout) and short turns in between. The model can ask for a thinking turn
  at any time. The plan is always the model's own text; code never writes,
  completes or reorders it.
- **Memory is allowed** (notes, summaries, a journal), as long as everything in
  it came from the game during this run or from the model itself.
- **Hard-coded progress is not allowed.** Nothing like "go to Viridian next" or
  "the gym is north", whether in code, in the prompt or pre-written into memory.

**Training and tuning:** anything goes, **except** training on, or tuning
prompts against, FireRed or Emerald gameplay: no game states, recordings,
transcripts or playthroughs. You may train on anything else, including
simulators and data you generate yourself. *(This is the pokellmon rule: our
model trains on synthetic worlds only.)* Entrants declare their training data
in the write-up.

**How we use each world (agreed 2026-12-25).** Made-up worlds decide: which
version is better is settled on held-out generated worlds. FireRed shows what
breaks: a live run finds harness bugs and missing features, and is never a
reason to train on that quest. Emerald is the final proof, run once at the end.

## 6. The metric (the only thing judged)

**Milestone ladder.** A milestone counts as reached if its predicate is ever
true during the run. Once reached, it stays reached.

| Id | Milestone | Predicate (FireRed US) | Evidence |
|---|---|---|---|
| H1 | Starter chosen | flag `0x828` (FLAG_SYS_POKEMON_GET) | verified |
| H2 | Rival battle done | flag `0x258` (FLAG_BEAT_RIVAL_IN_OAKS_LAB), set win or lose | verified |
| H3 | Viridian City | map `(3, 1)` entered | verified |
| H4 | Pewter City | map `(3, 2)` entered | verified |
| H5 | Boulder Badge (Brock) | flag `0x820` (FLAG_BADGE01_GET) | verified |
| B2-B8 | Badges 2 to 8 | flags `0x821`-`0x827` (FLAG_BADGE02-08_GET) | **unverified: confirm in pret before freezing** |
| G1 | Hall of Fame | game-clear flag | **unverified: flag id to confirm before freezing** |

**Score of a run:** the highest milestone reached.

**Score of an entry:** the **median** run score over the 3 runs. All 3 runs
are listed.

**Ranking:**
1. Median milestone, higher first.
2. Tie: median **actions** to reach that milestone, fewer first. An action is
   one model decision.
3. Tie again: median **cost** to reach it, lower first.

**Shown but not ranked:** cost per milestone, tokens, wall-clock time, and the
partial-credit ladder below (useful for comparing runs that stall early).

**Partial-credit ladder (diagnostic only, not ranked):**
C1 downstairs `(4,0)`, C2 outside house `(3,0)`, C3 Oak's lab `(4,3)`,
C6 leave lab after the rival, C7 Route 1 `(3,19)`, C10 Viridian Forest `(1,0)`,
C11 Route 2 after the forest `(3,20)`, C13 Pewter Gym `(6,2)`.

## 7. Budget per run (hard caps)

A run ends at the first cap it hits, and is scored by its last milestone.

| Cap | Value |
|---|---|
| Model decisions (actions) | `[to be set]` |
| Model spend in USD (API bills, or GPU-hours × the listed hourly price) | `[to be set]` |
| Wall-clock | `[to be set]` |

Cost accounting: report API spend from the provider's billing. For local or
rented GPUs, report hours multiplied by the hourly price of the GPU used.

## 8. Submission and verification

Each run submits:
1. **Input log:** every button press with its frame number, from the start
   state.
2. **Transcript:** every prompt sent to the model and every reply.
3. **Run manifest:**
   - ROM SHA-1, emulator version, frame offset
   - model(s) used, harness commit or version
   - actions, tokens, spend and wall-clock time
   - the frame or action at which each milestone was first reached
4. **Write-up** (once per entry, short): the harness tools, what the model
   sees, training data, and anything you think is close to a rule.

**Verification:** the organiser replays the input log from their own copy of
the start state in the pinned mGBA version, and reads the milestone flags from
memory. A run that does not replay to the claimed milestone scores only what
the replay shows. Transcripts are spot-checked against sections 4 and 5.

## 9. Emerald (flex leaderboard)

The same rules apply with Emerald US. The ROM hash, start point, milestone map
ids and badge flags are to be filled in from pret `pokeemerald` and verified in
the emulator before Emerald opens. Until then, Emerald results are shown but
not ranked.
