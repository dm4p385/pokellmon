# Emulator spike: implementation plan

Handoff for an implementing agent. Read `CLAUDE.md` first for project context. This file covers only the emulator spike.

## Goal

Find out whether FireRed game state can be read reliably from emulator memory, and produce a findings table that feeds the situation spec. This is a feasibility check, not the harness.

Time box: about one day. Cost: $0. Local only.

## Environment (verified on 2026-11-14)

- Project folder: `<repo>` (same folder as `<repo>`).
- ROM: `rom/Pokemon - FireRed Version (USA, Europe).gba`, SHA-1 `41cb23d8dccc8ebd7c649cd8fbb58eeace6e2fdc`. From memory this is US v1.0. **Confirm against pret's `firered.sha1` before anything else.** RAM addresses are version specific.
- `rom/` also holds a `.sav` from the user's GUI session. **Never read or write the original.** Work from a copy in a scratch folder. mGBA writes saves next to the ROM.
- Python: `.venv` with Python 3.15.0. The `mgba` binding is hand-built (`.venv/lib/python3.15/site-packages/mgba`, `_pylib.abi3.so`) against Homebrew mGBA 0.10.5. It is not in `pip list`. `import mgba.core` works. A ROM has not yet been loaded through it.
- `pygba` is not installed and is not needed: the mgba binding already gives frame stepping, key input, save states and raw memory access.
- `.gitignore` already ignores the ROM and `.venv`. Add `states/` and `*.sav`.
- The folder sits inside the Homebrew git repo (`/opt/homebrew`). Ignore Homebrew's `AGENTS.md` rules. Do not commit unless asked.

## Constraints

- Never commit, upload or publish the ROM, a `.sav` or save states.
- Ask before installing or downloading anything outside this folder.
- Do not download a ROM.
- The user wants concise reports that separate verified from unverified facts. Search before asking them to run an experiment.
- Prefer pret/pokefirered source over community RAM maps. The party block address `0x02024284` from one community map is unverified.

## Steps

Each step says why it exists, so you can judge when a shortcut is safe.

### 0. Pre-flight (about 1h)

Do:
- Check the ROM hash against pret's `firered.sha1`.
- Copy the ROM and `.sav` to a scratch folder.
- Write a small `Emu` wrapper: load headless, `step(n)`, `press(keys, frames)`, save and load state, `read8/16/32`, screenshot to PNG.

Why:
- Wrong revision gives plausible but wrong values.
- The scratch copy protects the user's save.
- All later steps use the same few operations, and this wrapper becomes the seed of the harness's emulator layer.
- Screenshots are the only way to check by eye what the game is doing.

Done when: 60 frames run, a screenshot shows the title screen, and pressing A advances it.

### 1. Determinism test (about 30m)

Do: load a state, apply a fixed input list, hash RAM. Repeat several times.

Why: evals, replay-based debugging and any TAS replay all assume the same state plus the same inputs gives the same result. If not, that is a project-level problem and is cheapest to find now.

Done when: hashes match across runs. If not, stop and report.

### 2. Named save states (about 1-2h)

Do: drive the game (or start from the copied save) and save states for: bedroom, Pallet overworld, Oak's lab, starter choice, rival battle, open dialogue box, open bag menu, Viridian. Save a screenshot beside each.

Why: reading memory is hard to test while the game moves. Frozen states let us check each address repeatedly across every situation type. They also become fixed start points for evals later.

Done when: about 8 states exist, each with a screenshot as proof.

### 3. Find addresses from pret symbols (about 2-3h)

Do: use the pokefirered v1.0 symbol map (build it from source or fetch the `.map`; ask before installing a toolchain). Locate:
- save-block pointers (save data is relocated at runtime, so read through pointers)
- party array
- battle flag
- text and dialogue state
- flags array

Why: community maps are often for a different version, and relocated save blocks make fixed addresses wrong. The decompiled source is the closest thing to ground truth.

Done when: each field has an address and a source (symbol or struct offset).

### 4. Decode fields and build RAM-diff tooling (about 3h)

Do:
- Decode map group and ID, x/y, party species and HP (party data is encrypted and shuffled, so it needs a decrypt step), in-battle, dialogue open, menu open.
- Build a diff tool: snapshot RAM, act, snapshot, compare. Use it for fields the symbols do not explain.

Why: raw bytes are not meaning, and undecrypted party data looks like data but is garbage. Checking each decoded value against the screenshot catches mistakes immediately. This step decides whether state can be written as text for the model.

Done when: decoded values match the screenshots in every saved state.

**Fallback gate:** if map, x/y, party and the battle flag are not all reliably readable by the end of this step, stop and report. The decision to switch to Pokémon Red is the user's.

### 5. Milestone flags (about 1-2h)

Do: pick the real flags for M1 (starter chosen, first rival battle done), M2 (reach Viridian), M3 (reach Pewter) and M4 (beat Brock). Confirm each flips at the right moment using states before and after the event.

Why: milestones are pre-registered as memory-flag-based. They are the objective eval and the ground truth for filtering training rollouts. A flag set at the wrong time corrupts both.

Done when: each flag is confirmed before and after its event.

Optional cut: this step and step 6 can wait until the situation spec if time is short. The spike then takes about half a day, with the gate checked after step 4.

### 6. State explorer CLI and findings (about 1h)

Do:
- Write a small CLI that prints decoded state for a given save state.
- Write `spike/FINDINGS.md` with a table, one row per field: readable or not, address and source, reliability, gotchas.

Why: the situation spec needs to know per situation type what is readable and how reliably. Without it the spec is guesses. The explorer is also the tool for debugging model runs later.

Done when: the findings table covers dialogue and menus, battle, navigation, inventory and healing, and objective tracking.

## Stretch (only if time remains)

Check whether the FireRed TAS ([Movie #2520](https://tasvideos.org/2520M), 1:44:17, US v1.0) ships as `.bk2` or `.vbm` and whether it can replay here. Do not start this before step 4 passes.

## Suggested layout

- `src/pokellmon/emu.py`: the `Emu` wrapper.
- `spike/explore.py`: explorer CLI and diff tool.
- `spike/FINDINGS.md`: the deliverable.
- `states/`: save states and screenshots (gitignored).

## Risks

- Wrong ROM revision: plausible but wrong values (step 0).
- Undecrypted party data (step 4).
- Python 3.15.0 is very new. It is fine for a local spike. Training runs on Kaggle, so it is not affected.

## Open questions for the user

These were asked and not yet answered. Defaults are what to assume unless the user says otherwise.
1. Use only a copy of the `.sav`, never the original. Default: yes.
2. Skip pygba. Default: yes.
3. `git init` in `pokellmon/` so project files stay out of the Homebrew repo. Default: ask, do not do it unprompted.

## Report back

When finished, report:
- which gate (if any) failed, and where
- the findings table
- the list of saved states
- anything verified versus anything still guessed
