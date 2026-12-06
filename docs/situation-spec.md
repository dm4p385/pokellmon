# Situation spec (draft v2)

Status: **draft, role agreed by the user, details open.** Built from `spike/FINDINGS.md` (what is readable) and `CLAUDE.md` (what was agreed). Items marked (unverified) are inference or not yet checked in the emulator.

Change from v1: the model now owns objective and target choice, not just battle. Code executes movement and menus. The oracle is a teacher as well as a reference player.

## Why this exists

"The state" is too broad to build or train against. This spec splits the game into situation types and, for each one, fixes: the state fields, the tools, who decides, the eval, and the data source. It also lists what is still missing, so the harness work can be sized.

## Principles

1. **Two roles for the oracle.** As a *player* it replaces the model where there is nothing to learn (dialogue, known yes/no prompts, menu button presses, pathfinding). As a *teacher* it supplies correct (state, action) labels where the model should learn the decision (objective choice, battle, heal or not). The oracle also runs as the scripted reference arm, which is the ceiling the model is compared against.
2. **Tools are legal-by-construction.** The harness rejects illegal calls (a move slot that does not exist, an item that is not in the bag) and returns an error string. Illegal-call rate is a metric, not a crash.
3. **Every situation has a classifier label** (`src/pokellmon/state.py`, `classify()`), so the harness always knows which tools to offer.
4. **Milestones stay memory-flag based** (`docs/milestones.md`). Situation evals are the fast inner loop beside them.
5. **The model is given the goal, not the answer.** The prompt says "earn the Boulder Badge". It does not say which checkpoint is next. The checkpoint ladder is for scoring only.

## Fixed run conditions

- Start: `states/bedroom.state` (`docs/milestones.md`).
- **Starter: Bulbasaur** for training and default runs, chosen by the oracle. Squirtle is the held-out starter for evaluation, and Charmander a separate stress test (`docs/milestones.md`, Generalisation tests). All existing saved states past the starter use Bulbasaur. Type matchups against Brock are from general knowledge, unverified here. The oracle must support Bulbasaur and Squirtle.

## Situation map

| Classifier label | Spec situation | Decides | Executes |
|---|---|---|---|
| `non_gameplay` | Intro and boot | Oracle | Oracle |
| `dialogue` | Dialogue | Oracle | Oracle |
| `choice` | Choice box (yes/no) | Oracle for known prompts, model for unknown | Oracle |
| `free` | Navigation and objectives | **Model** (where to go, who to talk to) | Oracle (`walk_to`) |
| `menu`, `party_menu`, `bag_menu` | Inventory and healing | **Model** (heal or use an item, which one) | Oracle (menu presses) |
| `battle`, `battle_menu`, `battle_moves` | Battle | **Model** | Oracle for `advance` on battle text |

## 1. Dialogue and choice boxes

- **State now:** situation label, `text_active`, `choice_box`, map, x/y, flags.
- **State missing (G1):** the on-screen text.
- **Tools:** `advance()`, `choose(yes|no)`.
- **Decides:** oracle. `advance` always. `choose` from a lookup of known prompts (starter: yes, nickname: no). An unknown prompt goes to the model with the text once G1 exists.
- **Eval (offline):** replay recorded states, compare to the oracle. Expected near 100%. It is a harness regression test, not a skill measure.
- **Data:** oracle logs, useful only as output-format examples.
- **Caveat:** `choice` is a structural heuristic (an active 6x4 window while text shows), seen on two prompts only. Likely new prompts: "use next Pokémon?" after a faint, "forget a move?", shop quantities.

## 2. Battle

- **Labels:** `battle`, `battle_menu`, `battle_moves`, plus `party_menu` and
  `bag_menu` while the in-battle party or bag screen is open.
- **State now:** situation label, `battle_communication`, party (species, name,
  types, level, HP, max HP, status, moves, PP), battle player/enemy
  (species, name, types, level, HP, max HP, status), and lookup tables for
  species, moves (name/type/power/PP) and items. The enemy slot and PP fields
  are runtime-verified (see `spike/FINDINGS.md`).
- **State still missing (G2 residual):** PP Ups are not modelled (`max_pp` is
  the base value; fixture PP can be higher), enemy moves are deliberately
  hidden, item effects and full battle text are not read.
- **Tools:** `fight(move_slot 1-4)`, `switch(party_slot)`, `use_item(item, target)`, `run()`, `advance()`. Implemented in `src/pokellmon/tools.py`. `switch` handles the party screen's SHIFT submenu and `use_item` the USE submenu; both were verified on a synthetic fixture party and a copied Potion (see `spike/FINDINGS.md`).
- **Decides:** **model** for `fight`, `switch`, `use_item`, `run`.
- **Eval:** offline, replay recorded battle states and compare the move to an oracle (best expected damage by type chart) plus legality. Online: win rate, turns, HP lost, items used.
- **Data:** oracle moves as teacher, the user's demonstrations for judgement calls (switch, item), filtered rollouts later.
- **Not covered yet (G5):** wild battles, multi-Pokémon trainer battles, forced switches, level-up prompts, whiteout after a loss. The core signals probably behave as in the rival fight, but these flows add new prompts.

## 3. Navigation and objectives

- **Labels:** `free`.
- **State now:** map, x/y, `warp_x`/`warp_y`, party summary, flags, badges,
  plus a generated collision grid, warps and connections for 16 early maps
  (`src/pokellmon/maps.py`, from pret JSON and `map.bin`).
- **State missing:**
  - **G3 residual:** full-map coverage (caves, water, multi-map routes) and a
    live-RAM grid for maps outside the generated table. The early gate routes
    work with the generated data.
  - **G6:** memory across steps (see below).
- **Tools:** `walk_to(x, y)`, `walk_to_map(name)`, `interact()` and `face(dir)`
  are implemented in `src/pokellmon/navigation.py`; `note(text)` waits for T4.
  They handle ledges by replanning, field dialogue by advancing it, wild
  battles by running, and warps by snapshotting and polling while the direction
  is held. Directional stair warps are entered from the paired tile sideways.
  `walk_to_map` handles one map hop per call.
- **Decides:** **model** chooses the target (which exit, which building, which NPC, when to heal). **Oracle executes** the walk by pathfinding on the collision grid.
- **Exits shown to the model:** for the current map, each exit with its direction and destination name. This is world knowledge the game does not show up front, so it makes the task easier. It keeps the eval on planning, not on blind exploration (Open decision 1).
- **Memory (G6):** the harness keeps a rolling summary and a `note()` store, and includes both in every prompt. Without this a small model forgets where it has been over thousands of steps.
- **Eval:** checkpoints reached, tiles moved, path length against the shortest route, loops and stalls (`milestones.md`). Offline: replay states and compare the chosen target to the oracle's next checkpoint.
- **Data:** oracle teacher (the next ladder checkpoint given the state is free and correct), perturbation recovery (knock the agent off course, record the recovery), filtered rollouts.

## 4. Inventory and healing

- **Labels:** `menu`, `party_menu`, `bag_menu`.
- **State now:** party HP and levels, bag item ids and quantities.
- **State missing:** item names (lookup, G2), money, menu cursor.
- **Tools:** `use_item(item, target)`, `heal_at_center()`, `close_menu()`. Opening the menu is part of the tool, not a separate decision.
- **Decides:** **model** (heal now or go on, which item). Oracle drives the presses.
- **Eval:** HP at the start of each battle, items wasted, blackouts. Offline: replay low-HP states against the oracle's threshold rule.
- **Data:** oracle rule as teacher, user demonstrations for borderline cases.

## 5. Intro and boot

Scripted start. Not part of any model eval.

## Gaps and handoff order

| Id | Gap | Blocks | Size |
|---|---|---|---|
| G2 | Battle and name data: own moves and PP, enemy state, status, lookup tables | Battle tools and eval | medium, **done** |
| G4 | Tool layer: legality checks, error strings, one call per tool above | Everything | medium, **done for battle/dialogue; switch/use_item success unverified** |
| G3 | Collision grid, connections, warps, `walk_to` | Navigation and objectives | large, **done for 16 early maps; Condominiums route to Route 7 verified** |
| G6 | Memory: rolling summary and `note()` store | Long runs | small to medium |
| G1 | On-screen text decoding | Unknown prompts | small |
| G5 | Unverified items: wild and trainer battles, new prompts, whiteout, Viridian, Pewter, Brock flag flip | H3-H5 | needs a route run |

Order: G5 wild-battle check (short), G2, G4, G3, G6, G1, then the rest of G5. The agent loop (prompt building, model calls, run manifest) is a separate handoff after G4.

## Open decisions for the user

1. **World knowledge shown to the model.** Default: current-map exits with destination names. The alternative is to hide names and make the model explore. This changes what the headline measures, so decide before the baseline.
2. **Run budget.** The caps in `docs/milestones.md` are still placeholders.

## Not verified

- The enemy battler slot layout and PP fields during a battle are now
  runtime-verified; PP Ups and nonzero status remain unverified.
- The live map grid location in RAM.
- Whether `choice` detection holds for prompts other than the two seen.
- Brock's flag flip at runtime.
