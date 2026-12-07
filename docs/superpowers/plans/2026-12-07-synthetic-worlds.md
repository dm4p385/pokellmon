# Synthetic Worlds Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A fidelity-gated synthetic training environment (world generator, planner-level simulator, Gen 3 battle port) rendered by the real harness code, plus a real-game battle eval.

**Architecture:** New package `src/pokellmon/sim/`. The simulator produces `state` dicts in `read_state`'s format and `MAPS`-format map tables; the existing harness modules (`WorldMemory`, `Journal`, `target`, `Observation`, `output`) render prompts and judge replies unchanged. Battles are a line-by-line port of pret's Gen 3 code. Nothing generates training data until its conformance check passes against the real game.

**Tech Stack:** Python 3.15 from `.venv` (stdlib only; install nothing), mGBA bindings already in `.venv` for conformance checks, pret/pokefirered sources in `scratch/pret/`.

**Spec:** `docs/design/2026-12-07-synthetic-worlds-design.md`

## Global Constraints

- The overriding rule: any mechanic that differs from the real game is a bug. A mechanic that cannot be made exact is left out, never approximated.
- Every ported mechanic gets a row in `docs/design/sim-fidelity-ledger.md`: mechanic, pret file and function, port notes, the check that proves it.
- No training example is ever a FireRed or Emerald state.
- Only what the real screen shows reaches a prompt (battle screen: species names, not types).
- Harness rules unchanged: buttons only, refusal rules, prompt code. Do not edit `observation.py`, `prompts.py`, `target.py`, `output.py`, `world.py`, `journal.py` behaviour; if a seam is needed, add it with live behaviour byte-identical and prove it with the existing checks.
- Checks follow the repo style: `spike/<name>_check.py` printing `PASS`/`FAIL` lines and exiting non-zero on failure; run with `.venv/bin/python`.
- Never commit `rom/`, `states/`, `scratch/`, saves or logs. Subagents do not commit; the controller commits each track after review.
- UK spelling in docs and comments.

## Review Focus

- A battle damage value that differs from the emulator by one point (integer division order or 16-bit truncation): the battle check compares exact values, not ranges alone.
- A synthetic map key colliding with a real `(group, num)` key: `sim_world_check` asserts every generated key is in the reserved range and absent from real `MAPS`.
- A generated quest that cannot be finished (gate never opens, item unreachable): `sim_world_check` solves every generated world with the oracle before accepting it.
- Planner prompts from `SimRunner` drifting from `Runner` (thread, history, recent, failures lines): `sim_runner_check` compares against real replays line for line.
- Held-out species leaking into training battles: `sim_battle_check` asserts no generated encounter or party uses a held-out species.

---

## File structure

| File | Track | Responsibility |
|---|---|---|
| `spike/gen_data.py`, `src/pokellmon/data.py` (generated) | A | add base stats, learnsets, move effects, growth rates, held-out species list |
| `src/pokellmon/sim/__init__.py` | A | package marker |
| `src/pokellmon/sim/rng.py` | A | Gen 3 LCG |
| `src/pokellmon/sim/battle.py` | A | mon creation, stats, damage, wild battle state machine |
| `spike/sim_battle_check.py` | A | port vs emulator conformance |
| `src/pokellmon/sim/game.py` | B | game layer: true world state, scripted executor, events |
| `src/pokellmon/sim/runner.py` | B | `SimRunner`: harness modules on top of `SimGame` |
| `spike/sim_runner_check.py` | B | prompt and transition conformance vs real runs |
| `src/pokellmon/sim/worldgen.py` | C | world generator (maps in `MAPS` format) |
| `src/pokellmon/sim/quest.py` | C | quest grammar, quest state, label scoring |
| `spike/sim_world_check.py` | C | generator invariants, solvability |
| `spike/outcome_table.py` (battle snapshots), `spike/eval_battle_v2.py` | D | real-game battle eval |
| `docs/design/sim-fidelity-ledger.md` | A, B | ledger rows |

## Shared interfaces (all tracks)

```python
# src/pokellmon/sim/rng.py
class Rng:
    def __init__(self, seed: int) -> None: ...
    def next(self) -> int: ...          # Random(): seed = seed*0x41C64E6D + 0x6073 (32-bit); return seed >> 16
    seed: int

# src/pokellmon/sim/battle.py
@dataclass
class Mon:
    species: int; level: int; personality: int; ivs: tuple[int, ...]  # hp, atk, def, spe, spa, spd
    evs: tuple[int, ...]; moves: list[int]; pp: list[int]; hp: int
    stats: dict[str, int]              # max_hp, atk, def, spa, spd, spe (from calc_stats)
    nickname: str = ""
def calc_stats(species: int, level: int, ivs, evs, personality: int) -> dict[str, int]
def make_wild(species: int, level: int, rng: Rng) -> Mon              # as the game creates a wild mon
def damage(attacker: Mon, defender: Mon, move: int, *, crit: bool, roll: int) -> int  # roll 0..15 as the game draws it
class WildBattle:
    def __init__(self, player: list[Mon], enemy: Mon, bag: dict[int, int], rng: Rng) -> None
    def choices(self) -> list[str]                  # e.g. ["fight:0", "fight:1", "item:POTION", "switch:1", "run"]
    def act(self, choice: str) -> list[str]         # game-style text lines shown during the turn
    def battle_state(self) -> dict                  # same shape as state.read_battle()
    outcome: str | None                             # None, "won", "lost", "ran"

# src/pokellmon/sim/worldgen.py
@dataclass
class SimWorld:
    seed: int
    maps: dict[tuple[int, int], dict]               # MAPS format; keys in SIM_GROUPS
    start: tuple[tuple[int, int], int, int]         # map key, x, y
    people: dict[tuple[tuple[int, int], int, int], "Person"]
    signs: dict[tuple[tuple[int, int], int, int], list[str]]
    encounters: dict[tuple[int, int], list[tuple[int, int, int, int]]]  # species, min lvl, max lvl, slot rate
    heal: list[tuple[tuple[int, int], int, int]]    # healing spots (person tile)
    quest: "Quest"
SIM_GROUPS = range(100, 128)                         # map groups no real game uses
def generate_world(seed: int) -> SimWorld

# src/pokellmon/sim/quest.py
@dataclass
class Person:
    name: str; lines: list[str]; gives: str | None; needs_flag: str | None
    sets_flag: str | None; blocks: tuple[int, int] | None; is_trainer: bool
class Quest:
    flags: set[str]
    def done(self) -> bool                                   # badge earned
    def progress(self) -> int                                # count of quest steps reached
    def score_labels(self, game: "SimGame") -> dict[str, float]  # exact value per CHECKLIST label

# src/pokellmon/sim/game.py
class SimGame:
    def __init__(self, world: SimWorld, rng: Rng) -> None
    def state(self) -> dict                                  # read_state() format
    def carry_out(self, label: str, runner: "SimRunner") -> list[dict]  # scripted executor; returns progress events (same shape as Runner logs)
    def snapshot(self) -> bytes; def restore(self, data: bytes) -> None

# src/pokellmon/sim/runner.py
class SimRunner:
    def __init__(self, game: SimGame) -> None
    def planner_prompt(self) -> tuple[str, str]              # (prompt text, trigger)
    def apply_reply(self, raw: str) -> dict                  # validates like Runner, carries out, returns {"valid", "refused", "events", "done"}
```

---

## Track A: battle port (starts when `scratch/pret/SOURCES.md` exists; sources and quirks there)

### Task A1: data for battles

**Files:** Modify `spike/gen_data.py`; regenerate `src/pokellmon/data.py`.

- [ ] Add per species: base stats (hp, atk, def, spe, spa, spd), growth rate, catch rate, base exp; level-up learnsets; per move: effect id, priority; `HELD_OUT_SPECIES: frozenset[int]` (Emerald-only species, rule and source from `SOURCES.md`).
- [ ] Check in `spike/sim_battle_check.py`: `SPECIES[1]` base stats equal Bulbasaur's in pret (45, 49, 49, 45, 65, 65); `HELD_OUT_SPECIES` contains the Hoenn starters and not Pidgey.
- [ ] Run `.venv/bin/python spike/gen_data.py` and confirm `git diff --stat src/pokellmon/data.py` changes only additions.

### Task A2: RNG, stats, damage

**Files:** Create `src/pokellmon/sim/{__init__,rng,battle}.py`; add to `spike/sim_battle_check.py`.

- [ ] Check `rng_matches_emulator`: from a battle save state, read `gRngValue`, step `Rng` and the emulator side by side (address from pret `random.c`/`.ld`), first 100 values equal.
- [ ] Check `stats_match_party`: for every party mon in saved states (`states/*.state` with a party), `calc_stats` from its species, level, IVs, EVs, personality equals the stats `read_state` reports.
- [ ] Check `damage_matches_emulator`: from `states/battle_moves.state`, write both `gBattleMons` entries (species, level, stats, types, moves, HP) for at least 40 attacker/defender/move cases covering STAB, super-effective, not very effective, immune, physical/special split by type, level 2-60; set the RNG seed; choose the move; read the HP lost; it must equal `damage(..., crit=<as the game rolled>, roll=<as drawn>)` exactly. Record any case the emulator cannot be set up for and why.
- [ ] Implement until all pass; ledger rows for RNG, stats, damage, crit, roll, type chart, STAB.

### Task A3: wild battle state machine

**Files:** `src/pokellmon/sim/battle.py`; checks in `spike/sim_battle_check.py`.

- [ ] Port wild move choice, accuracy, critical hits, PP, run chance, potion use, switching, fainting, experience and level-up (stats and learnset moves); moves whose effects are not ported are excluded from `learnable_moves()`.
- [ ] Check `rates_match_emulator`: hit rate, critical rate and run success over at least 500 seeded trials per case agree with the emulator within the bound written at the top of the check before it first runs (binomial 99% interval).
- [ ] Check `battle_state_shape`: `WildBattle.battle_state()` has exactly the keys and types `read_battle()` returns on `states/battle_moves.state`.
- [ ] Check `held_out_never_trained`: `make_wild` refuses species in `HELD_OUT_SPECIES` unless `allow_held_out=True`.

### Task A4: trainer battles (spec ruling 1)

**Files:** `src/pokellmon/sim/battle.py`; checks in `spike/sim_battle_check.py`.

- [ ] `TrainerBattle(player, party: list[Mon], ai_flags: int, bag, rng)`, same interface as `WildBattle` (no run; the trainer switches in its next mon on a faint; prize money as pret). Port the AI script commands used by the AI flags of FireRed's early trainers (rival battles, Route 1-3 trainers, Viridian Forest, Pewter gym; read their flags from `trainers.h`), from `battle_ai_script_commands.c` and `data/battle_ai_scripts.s`. AI flags not ported are refused by the constructor.
- [ ] Check `trainer_ai_matches_emulator`: from a real trainer battle state (the rival battle in the saved states or the replayed runs), with the RNG seed written into `gRngValue`, the AI's move choice distribution over at least 300 seeded turns per case agrees with the simulator within the pre-set bound; where a seed can be written, choices match exactly.

---

## Track B: SimRunner and overworld conformance (starts when `docs/design/sim-interface-inventory.md` exists)

### Task B1: game layer and runner on real FireRed maps

Seam (from `docs/design/sim-interface-inventory.md`): drive the real `Runner` with `pokellmon.runner.read_state` patched to the simulator, a stub `emu` (`step`, `frame_counter`, `ram_hash`), `runner.nav`/`runner.tools` replaced by `SimNav`/`SimTools` that return the harness's exact result strings, and `game_clock="pause"`; or the inventory's backend-protocol variant if the patch proves fragile. Either way, live behaviour stays byte-identical (all 17 checks and `mask_check.py` pass). The executor is the model (spec ruling 2): `SimRunner` must expose executor prompts and accept executor replies as `Runner` does.

**Files:** Create `src/pokellmon/sim/{game,runner}.py`; create `spike/sim_runner_check.py`; a seam in `src/pokellmon/runner.py` only if the inventory shows one is unavoidable, with all 17 existing checks still passing.

- [ ] Check `prompts_match_replay`: for the snapshots under `states/tables/*/snap/` (about 430), build `SimGame` from the snapshot's state and memory (a FireRed fixture: real `MAPS`, people and text taken from the snapshot, used for testing only) and render `SimRunner.planner_prompt()`; it must equal `outcome_table.snapshot_prompt(emu, stem, None)` line for line, except lines listed in `KNOWN_DIFFERENCES` at the top of the check (empty to start; every entry needs a reason).
- [ ] Record fresh conformance rollouts from `states/tables/*/snap/*.state` that keep position and the set of seen tiles (the existing tables keep only counts; spec ruling 3), with a scripted executor, into `states/conformance/`.
- [ ] Check `moves_match_outcomes` (100% of supported cases, spec ruling 3): for every fresh rollout whose label is a door, exit or unseen area, `SimGame.carry_out` from the same snapshot gives the same map, position, visited maps, set of seen tiles and checkpoint as the real rollout (rows with a wild battle are compared after A3 lands).
- [ ] Check `talk_mechanics_match`: for person and sign rows, journal entries, clue counts, items and party changes match (text content comes from the fixture).
- [ ] Ledger rows: warps, connections, visibility window, seen tiles, talk, signs, item gift, yes/no, whiteout (pret source for respawn and money).

### Task B2: encounters and whiteout

- [ ] Port grass-step encounter roll and slot choice (pret `wild_encounter.c`); check `encounter_rate_matches`: over seeded walks on Route 1 grass in the emulator vs `SimGame`, encounter frequency and slot distribution agree within the pre-set bound.
- [ ] Whiteout: respawn place, money and party heal as pret; check against `states/blackout_pending.state`.

---

## Track C: world generator and quest grammar (starts now)

### Task C1: maps

**Files:** Create `src/pokellmon/sim/{worldgen,quest}.py`, `spike/sim_world_check.py`.

- [ ] Check `maps_valid`: for seeds 0-199, every map has the `MAPS` fields and types real maps have (compare against `MAPS[(3, 0)]`), collision and terrain agree tile by tile with the real terrain alphabet, every warp lands on a walkable tile, every connection is reciprocal, keys are in `SIM_GROUPS` and not in real `MAPS`.
- [ ] Check `renders_in_harness`: `WorldMemory`, `checklist_lines` and `Observation.render_planner` run on generated worlds (maps registered into `MAPS` for the process) and give a CHECKLIST with doors, people, signs, exits and areas.
- [ ] Names: invented, game style (people all caps), none equal to a real FireRed or Emerald proper noun (use `pokellmon.mask` vocabulary to test).

### Task C2: quest grammar

- [ ] Blocks: clue, gate, fetch and deliver, receive (yes/no), heal, explore, battle gate (trainer or gym leader; uses Track A when present, else the world has no battle gate), distractors. The goal line is the harness's `GOAL`.
- [ ] Check `worlds_solvable`: a solver using full knowledge finishes every world for seeds 0-199; `Quest.progress` rises monotonically along the solution.
- [ ] Check `no_fixed_script`: across 200 seeds, at least 20 distinct block orders and no single chain covering more than 5% of worlds.
- [ ] Check `score_labels_sane`: on solved paths, the label the solver takes always has the top `score_labels` value.

---

## Track D: real-game battle eval (starts now)

### Task D1: battle snapshots and forced actions

**Files:** Modify `spike/outcome_table.py` (add `battle-snapshot RUN` and `battle-rollout RUN`); create `spike/eval_battle_v2.py`; rules in `docs/eval-battle-v2.md`.

- [ ] Snapshot every step whose situation is `battle_menu` or `battle_moves` in the replayed runs (same replay and drift check as `snapshot`).
- [ ] From each, force every available action (each move with PP, run, potion if held, switch if possible), then finish the battle with `rule_battle` across 3 RNG offsets (0, 19, 53 idle frames, as `lookahead.py`); record outcome (won, lost, ran, caught), HP left, turns, whiteout.
- [ ] Value per action: mean of win = 1 plus HP fraction left, blackout = -1, ran = 0; acceptable within 0.25 of best; drop states where every action is acceptable. Write these rules in `docs/eval-battle-v2.md` before any arm is scored.
- [ ] `spike/eval_battle_v2.py build|run ARM N|report`, reusing `eval_decisions` arms and the executor battle prompt the harness renders; report per distinct state with a random-pick row, as `eval_v2.py` does.
- [ ] Score DeepSeek (free); the 9B only with the user's OK.

---

## Order and gates

- C and D start now; A starts when the pret sources are fetched; B when the interface inventory exists.
- No SFT data is generated until A2, A3 and B1 pass. SFT data generation and GRPO get their own plan after the gates pass.
