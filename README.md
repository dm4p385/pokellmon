# pokellmon

A harness, eval suite and SFT pipeline for small open LLMs playing the early
game of **Pokémon FireRed (US)** from text state. Models see RAM-derived text
and high-level tools (no screenshots), and are scored against pre-registered
memory-flag milestones. Training data comes from synthetic simulated worlds,
not from FireRed playthroughs.

## Bring your own ROM

This repository contains **no ROM, save file, save state, dataset or API key**.
You need your own legally obtained copy of **Pokémon FireRed US v1.0**
(SHA-1 `41cb23d8dccc8ebd7c649cd8fbb58eeace6e2fdc`). Do not upload or share
ROMs, saves or save states.

## Architecture

- **Harness** (`src/pokellmon/`): headless mGBA wrapper (`emu.py`), RAM state
  extraction and observation rendering (`state.py`, `observation.py`), tools,
  fog-of-war world memory, journal, run loop and logging (`runner.py`,
  `world.py`, `journal.py`). Inputs are button presses only.
- **Planner / executor** (`prompts.py`, `plan.py`, `policy.py`, `target.py`):
  one model chooses a target/plan (planner) and actions (executor); code
  executes movement and menus and refuses illegal actions. Design:
  `docs/harness-spec.md`, `docs/situation-spec.md`.
- **Synthetic world simulator** (`src/pokellmon/sim/`): Gen 3 battle,
  overworld, menus, gifts and catches, with generated worlds and quests
  (`worldgen.py`). Fidelity ledger: `docs/design/sim-fidelity-ledger.md`.
- **Evals** (`spike/eval_*.py`, `explorer/`): decision/executor/planner,
  quest progress, whole-battle and episode evals with confidence intervals;
  `explorer/` is a replay and audit UI (`explorer/README.md`). Milestones:
  `docs/milestones.md`. Write-up notes and eval history:
  `docs/writeup-notes.md`.
- **SFT pipeline** (`train/`, `spike/build_sft_mix*.py`): LoRA training on
  Qwen3.5 with format/mix checks, synthetic planner, battle and executor data,
  and a decode eval (`docs/eval-decode.md`, `docs/sft-run-plan.md`,
  `docs/sft-v6-plan.md`).

Architecture diagram: `docs/design/pokellmon-architecture.html`.

## Results so far

- **Final-harness eval, prompted Qwen3.5-9B (2026-12-11):** E7 executor 0.833
  [0.795, 0.868] vs teacher 0.963 and scripted 0.985; E3 quest progress 0.204
  [0.161, 0.248] on 52/100 worlds (random 0.236, oracle 0.857); E6 FireRed new
  checkpoints 1.03 [0.72, 1.34] on 32/40 episodes. Reading: usable executor,
  poor planner (`docs/writeup-notes.md`).
- **SFT v1 (2026-12-11):** Qwen3.5-9B LoRA r16 on mix v3 (3,371 train / 220
  val, 3 epochs, 1,266 steps); best val loss 0.2945 at step 700. Exact-match
  probe at step 700: planner 7/10, executor 15/15, battle 1/5.
- **Decode eval (2026-12-20):** 290 items, overall action-correct: base 9B
  83.4%, SFT v2e2 87.9%, SFT v3e2 89.0%, DeepSeek 96.6%, SubQ 96.9%.
- **Decode prefill probe (2026-12-20):** adding a correct decode line raised
  live action on six stuck planner prompts: v3e2 4/80 -> 36/80, v2e2 6/80 ->
  49/80, base 9B 20/80 -> 27/80.
- **SFT v6 (in progress, 2026-12-21):** a decode-line ablation. v6b replies
  start with a one-line read of what the game wants (`decode: goal=...`);
  v6a is the same data without it. Plan: `docs/sft-v6-plan.md`.
- **Live SFT runs (2026-12-17):** with the game primer, both SFT v3e2 and
  v2e2 reached Viridian City (C8). The remaining failure documented there is
  objective revision after a request (for example, carrying Oak's Parcel
  back to Oak); see `STATUS.md` and `docs/writeup-notes.md`.

## Quickstart

Requires Python 3.10+ and, for the real emulator, the mGBA Python bindings.
There is no top-level requirements file; core runtime needs only `mgba`
(`python3 -m venv .venv && .venv/bin/pip install mgba`). Training dependencies
are pinned in `train/requirements.txt`.

Run a pure-Python simulated-world eval and check (no ROM or states needed):

```bash
.venv/bin/python spike/sim_play_check.py --seeds 20
.venv/bin/python spike/npc_names_check.py
```

Some other `spike/*_check.py` scripts need the ROM, generated states under
`states/`, the pret reference tree under `scratch/pret/`, or training
dependencies (`train/requirements.txt`).

Full harness checks need your own ROM and generated states under `states/`
and require a clean git tree (`src/`, `spike/` unmodified):

```bash
.venv/bin/python spike/check_all.py
```

Explorer (optional UI): `cd explorer/web && npm ci && npm run build`, then
`.venv/bin/python -m explorer.server` (http://127.0.0.1:8771/). See
`explorer/README.md`.

## Challenge

`docs/challenge-rules.md` is a draft challenge: agents play FireRed (and
optionally Emerald) from a new game using button presses only, with memory
reads allowed and strict information limits; the score is the highest
memory-flag milestone reached (median of 3 runs).

## Disclaimer

Unofficial fan project. Not affiliated with, endorsed by or associated with
Nintendo, Game Freak, Creatures or The Pokémon Company. Pokémon and Pokémon
FireRed/Emerald are trademarks of their respective owners. Game data tables
in `src/pokellmon/data.py`, `maps.py`, `text_data.py` and
`battle_ai_scripts.py` were generated from the pret decompilation projects
(`pret/pokefirered`, `pret/pokeemerald`, `pret/pokemerald`).
