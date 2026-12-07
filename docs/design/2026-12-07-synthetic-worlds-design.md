# Synthetic worlds: training data and RL environment (design)

Status: draft for the user's approval, 2026-12-07. Nothing here is built yet.

## Intent

Train Qwen3.5-9B (thinking off) to play the early game well, without ever
training it on states from FireRed itself. Training happens in procedurally
generated worlds that the real harness renders exactly as it renders the game;
testing happens on real FireRed (and later Emerald, the long-term goal).

Why: training on FireRed states would let the model memorise the eval
("in Pallet, pick the lab door"). The claim we want is "trained only in
synthetic worlds, tested on the real game", and skills that carry over to
Emerald, which shares FireRed's move list and type chart but has different
maps and Pokemon.

Where we start (decision eval v2, `docs/eval-v2.md`, 84 real FireRed points):

| Arm | Seen | Held out |
|---|---|---|
| Random pick | 53% | 67% |
| 9B thinking off | 39% | 59% |
| DeepSeek v4.1 Flash | 84% | 86% |

About 15% of the 9B's replies name a target that is not on screen.

## Goals

1. A world generator and planner-level simulator whose prompts are produced by
   the harness's own code, so training prompts match real prompts exactly.
2. A battle simulator that is a line-by-line Python port of pret's Gen 3
   battle code, proven equal to the real engine by tests.
3. Fidelity guaranteed by construction or by test: every simulated mechanic
   is cited to its pret source and passes a conformance test against the real
   game before it may produce training data.
4. SFT data: DeepSeek (via OpenCode Go, user-approved) plays the worlds; only
   decisions the simulator scores as good are kept.
5. GRPO in the same simulator with its exact reward, after SFT.
6. Evals that show transfer: eval v2 (target choice), a new battle eval, and
   live checkpoint runs, all on the real game.

## Non-goals

- No training example is ever a FireRed (or Emerald) state, masked or not.
- No training of the non-battle executor decisions (yes/no boxes, naming,
  advancing text): a scripted executor handles them, as the outcome tables
  do. Battle decisions are trained (stage 2, below).
- No compiled ROM worlds (pret decomp builds): too slow per world, and it
  means handling modified ROMs.
- No status conditions, abilities, held items, double battles or trainer AI
  in the first battle version (each is added only once it passes its test).

## Anti-goals (a failure even if it "works")

- **A simulator that differs from the real game.** Training on a mechanic the
  game does not have teaches the wrong game. This is the overriding rule.
- Worlds shaped like FireRed's plot (professor, starter, parcel templates):
  that reintroduces the memorisation we are avoiding.
- A reward the model can farm (endless new tiles or text) instead of
  progress.
- Showing the model anything the real screen would not show (the harness's
  "only what is on screen" rule; the battle screen shows species names, not
  types).

## Constraints

- CPU-only local machine: the simulator and data generation run locally on CPU.
- Never commit the ROM, saves, states or run logs.
- The harness's rules stay: buttons only (the harness never decides for the
  model), only what is on screen, refusal rules unchanged.

## Approaches considered

**Where training data comes from.**
- A. Masked FireRed states (renamed, relabelled, mirrored). Rejected: still
  FireRed underneath; eval states would be near-duplicates.
- B. A different stretch of FireRed (past Viridian). Rejected: still the
  game, and it contaminates milestones M3 and M4 (Pewter, Brock).
- **C. Synthetic worlds (chosen).** No game content in training at all.

**How the overworld simulator makes prompts.**
- Standalone text generator imitating the prompt format. Rejected: the
  format drifts from the harness and the model learns the wrong format.
- **Generate `state` records and a `MAPS`-format table, and let the existing
  harness code render them (chosen).** The prompt is built from those two
  inputs today (`WorldMemory.mapdata` reads `MAPS`; `Observation.from_state`
  reads the state), so synthetic inputs give real-format prompts.

**How battles are simulated.**
- Run real battles in the emulator with synthetic matchups written into
  memory. Exact by construction, but slower and more complex; the user
  preferred a Python lookalike.
- **Python port of pret's battle code, with the emulator used only as a test
  reference (chosen).** Fast, and any mismatch with the real game fails a
  test.

**Quest content.**
- FireRed-shaped templates. Rejected (anti-goal).
- **Generic RPG quest grammar (chosen).** FireRed's early game is one possible
  combination of its blocks, but never the training script.

**Species in battles.** Real Gen 3 species, types and moves (game-general
knowledge, same in Emerald). Species that appear in Emerald but not in
FireRed are held out of training, so the battle eval can measure transfer to
unseen species now.

## Design

### 1. World generator

- Outputs a small region: 2-4 towns, routes between them, 3-8 buildings,
  people, signs, doors, exits, grass patches and a gym. Layouts are random but
  built from the game's real tile semantics (walls, doors, grass, water,
  ledges only if the simulator supports them) and the same `MAPS` fields:
  `name`, `width`, `height`, `collision`, `terrain`, `warps`, `connections`,
  `objects`, `signs`.
- Invented place and person names in the game's style (all-caps person
  names, routes named "Route NN" as the game does).
- Map keys use a reserved range that never collides with real `(group, num)`
  keys.
- Dialogue in the game's text style: line lengths, paging, all-caps names,
  the same yes/no and naming prompts the harness already handles.

### 2. Quest grammar

A world's goal is always the harness's real goal ("Earn your first gym
badge"). The path to it is a random chain of blocks:

- **Clue:** a person or sign points to a place or person ("The old man in the
  north house knows the way").
- **Gate:** a person or obstacle blocks an exit until a flag is set.
- **Fetch and deliver:** an item from one person must reach another.
- **Receive:** a person gives a Pokemon or an item (with a yes/no box).
- **Heal:** a healing building restores HP; needed because wild encounters
  drain HP.
- **Explore:** the next step is behind an unseen area or exit, found only by
  exploring.
- **Battle gate:** a trainer or the gym leader must be beaten.
- **Distractors:** dead-end houses, people with flavour text, signs with
  nothing useful.

Only block types whose mechanics pass the conformance gate (section 5) may be
generated. Chains vary in length and order; the same block appears in many
contexts so no single script can be memorised.

### 3. Planner-level simulator (the game layer)

- Holds the true world state: map, position, party, items, flags, money, HP,
  quest progress.
- Exposes the same planner interface the runner uses: the harness renders a
  planner prompt; the model replies with `set_target`, `set_objective` and
  `note`; replies go through the unchanged `validate_planner_reply` and
  refusal rules.
- A scripted executor carries each target out, as `spike/outcome_table.py`
  does (yes to offers, no to nicknames, a fixed battle policy where the
  battle simulator is not the thing under training). Walking follows the
  harness's own pathfinding on the collision grid, so step counts and tiles
  crossed are real.
- Each grass step rolls a wild encounter with the game's rate and the map's
  encounter table (pret `wild_encounter.c`, to be fetched); battles run in
  the battle simulator; a loss is a whiteout with the game's rules (respawn
  at the last healing place, money lost per pret).
- Events update the journal, clues, flags and memory through the same harness
  modules (`WorldMemory`, `Journal`, `target`, `Observation`). A small
  `SimRunner` replaces `Runner`, which is tied to the emulator; it must
  produce the same planner inputs (thread, history, recent, failures, loop
  line, trail) as `Runner` does. Where it cannot, the difference goes in the
  ledger.

### 4. Battle simulator

- A line-by-line Python port of pret's Gen 3 battle code: stat calculation,
  damage formula, random roll, critical hits, accuracy and evasion, type chart,
  same-type bonus, PP, run chance, experience, wild move choice, potions and
  switching. Sources already local in `scratch/pret` (`battle_main.c`,
  `battle_util.c`, `pokemon.c`, `battle_moves.h`); base stats and learnsets
  are added to `spike/gen_data.py` from pret.
- Renders the battle state in the fields `read_state` produces, so the
  executor's battle prompt is the harness's own.
- First version: wild battles, single Pokemon each side, damaging moves only
  where secondary effects are not ported yet (a move with an unported effect
  is excluded from generated learnsets, not approximated).

### 5. Fidelity: ledger and conformance gate

Every simulated mechanic has a ledger row: what it is, the pret source (file
and function), how the port works, and the test that proves it. The ledger
lives at `docs/design/sim-fidelity-ledger.md`.

Gates, in order; a stage does not generate training data until its gate
passes:

- **Overworld conformance.** Run the simulator on the real FireRed `MAPS`
  data and real start states, and compare against the 3,900 real outcome
  table rollouts (`states/tables/*/outcomes.jsonl`): for each supported
  (state, label), the simulator must reproduce the real result (map reached,
  position, new text, items, party, checkpoint, tiles seen). Prompts rendered
  from replayed runs must match the logged prompts line for line, apart from
  a written list of deliberate differences (for example cutscenes the
  simulator does not support are excluded from the comparison, not faked).
- **Battle conformance.** Set up identical battles in the emulator and the
  simulator. Damage ranges per (attacker, defender, move, level) must match
  exactly; hit, critical and run rates must agree within a pre-set
  statistical bound over enough trials; wild move choice distribution must
  match.
- **Rule:** a mechanic that cannot be made exact is left out of the worlds,
  never approximated.

The real game remains the final check: the trained model is always measured
on real FireRed. A drop there means the simulator taught something wrong.

### 6. SFT data

- DeepSeek v4.1 Flash via OpenCode Go plays generated worlds through the same
  prompts.
- At each planner decision the simulator scores every label (it knows the
  quest state), so a reply is kept only if it is among the good labels; the
  simulator's exact score replaces the greedy lookahead used on the real
  game.
- Battle decisions: kept only if the move is among the best by the
  simulator's expected outcome.
- Battle data uses only non-held-out species.
- First target: 300-500 checked examples, grown once the first SFT run shows
  the format is learnt.

### 7. GRPO

After SFT, in the same simulator, thinking off. Reward from exact quest
progress (subgoal reached, badge earned), battle outcome, minus invalid or
refused replies; blackouts are penalised. Design details (group size,
library, GPU) are decided after SFT results, inside the budget. Plan stage:
`docs/plan.html` Phase 5b.

### 8. Evals (all on the real game)

- **Decision eval v2** (target choice), plain, masked and mirrored: the
  headline transfer test. No eval state is ever used in training (they are
  FireRed states, so this holds by construction).
- **Battle eval (new):** real battle moments from logged runs (rival battle,
  Route 1 wild battles), every move or action forced and scored by the real
  game, built like the outcome tables. Split: trained species vs held-out
  (Emerald-only) species, where the real game offers such battles; if FireRed
  has none, the held-out split is measured in the simulator only and labelled
  as such.
- **In-simulator eval:** held-out generated worlds (seeds never trained on),
  for fast iteration.
- **Live runs** on FireRed, scored on checkpoints: the final result against
  the 9B baseline and DeepSeek.

## Decided by the user

- Synthetic worlds (C), not game states (2026-12-07).
- Generic quest grammar, not FireRed-shaped templates.
- Battles are trained; real Gen 3 types and moves; long-term goal Emerald.
- Python lookalike for battles rather than the real engine, as long as it is
  proven equal to the game.
- Fidelity plan central: ledger, conformance gate, leave out what is not
  exact.
- DeepSeek via OpenCode Go may write training data.

## Left to the builder

- Generator algorithms (layout, naming), file layout of the new modules,
  statistical bounds for the battle tests (set and written down before the
  tests run), how many worlds per batch.
- Which pret files to fetch beyond those in `scratch/pret`.

## Open questions

- Which overworld mechanics FireRed's early game needs that the first version
  leaves out (moving people, cutscenes that walk the player): the
  conformance run will list them; the user decides whether each is ported or
  excluded.
- Order: stage 1 trains the planner (where the 9B is below random); stage 2
  adds battle decisions once the battle simulator passes its gate. Whether
  both go into one SFT run or two is decided after stage 1.

## Rulings after the builder check (2026-12-07)

The builder check and the interface inventory (`docs/design/sim-interface-inventory.md`)
found gaps. Decisions, each with what it costs if wrong:

1. **Battles are on the critical path, including early trainer battles.**
   Stage 1 worlds need HP, healing, wild encounters, whiteouts and a gym
   leader, or they miss the decisions eval v2 tests (low-HP choices on Route
   1). So Track A also ports trainer battles with the AI script commands
   FireRed's early trainers use (rival, Route trainers, Brock), and no
   planner data is generated until wild and trainer battles pass their gate.
   Cost if wrong: a longer path to the first SFT data.
2. **The trained model stays the executor.** Live runs use the model for
   every executor call (`harness_walks=False`), and "buttons only" stays.
   So SFT data includes executor turns (`go_to`, `talk_to`, `choose`,
   `advance`, battle actions) from the simulator, and the non-goal "no
   executor training" is withdrawn. The simulator's executor tools must
   return the harness's exact result strings. Cost if wrong: more data per
   world; a planner-only LoRA could otherwise have made executor turns worse.
3. **Overworld gate criteria.** Deterministic fields (map, position, tiles
   seen as a set, visited maps, journal entries, items, party, flags) must
   match the real game on 100% of supported cases, using fresh rollouts from
   the saved snapshots that record position and tile sets (the existing
   tables lack them). Random events (encounters, battle draws) are judged by
   distribution against the emulator, like the battle gate. Frame-timing
   details of executor strings (the first A press ignored after arrival, warp
   settle) are reproduced as the deterministic strings the harness emits and
   listed in the ledger. Cost if wrong: a statistical gate can hide a small
   bias; the bound is fixed before the test runs.
4. **One definition of a good label.** The training filter uses the same
   procedure as the eval v2 answer key (ladder plus a 3-call greedy lookahead
   over 3 RNG draws, acceptable within 1.0 of the best), run exactly in the
   simulator, so training and evaluation agree. True quest progress is kept
   for GRPO rewards and reported separately. Cost if wrong: the filter
   inherits the key's known myopia.
5. **FireRed wiring in the harness.** `MAPS` is extended in place and the
   import-time caches (`llm.MAP_NAMES`, `state.MAP_NAMES`,
   `oracle.MAPS_BY_NAME`) are refreshed when a world is registered. Healing
   buildings and the home follow the game's naming ("<Town> Pokemon Center",
   "Player's house 1F"), which the harness's whiteout detection relies on.
   Synthetic quest flags live in the simulator; the state record keeps its
   real keys. The system prompt keeps its real text ("Pokemon FireRed"), so
   training prompts are byte-for-byte what deployment shows; the invented
   world teaches the model not to lean on FireRed memory. Any harness seam
   must keep live prompts byte-identical (a check like `mask_check.py`).
   Cost if wrong: a stray FireRed-only rule (navigation special cases,
   checkpoints) fires in a synthetic world; the runner check must catch it.
6. Pret sources: `wild_encounter.c`, `battle_script_commands.c`,
   `battle_controller_opponent.c`, `battle_ai_script_commands.c` and
   `random.c` are already under `scratch/pret/ref/src/`.
