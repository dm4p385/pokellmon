# Spike follow-ups: menu detection and determinism

Handoff for an implementing agent. Two independent tasks that close gaps left by the emulator spike. Read `CLAUDE.md`, `spike/FINDINGS.md` and `docs/spike-plan.md` first. The environment, constraints and reproduce commands are there.

Both tasks use `src/pokellmon/emu.py` and `src/pokellmon/state.py`, work from copies of the ROM in `scratch/`, and must never touch the original `.sav` in `rom/`. Never commit the ROM, saves or states. Ask before installing or downloading anything.

## Task A: tell menus, dialogue and free movement apart

### Why

The harness has to tell the model which situation it is in. The model's tools differ by situation: free movement uses `walk_to`, dialogue uses `talk` or advance, a menu needs a choice. Today the text byte at `0x02021849` is `0` for free movement and also for the START menu, the bag and the diploma screen, so a menu looks the same as free movement. The byte's identity is also only inferred (see `FINDINGS.md`, Limitations).

### Do

1. Use `spike/explore.py --diff` (snapshot, act, snapshot, compare) on pairs of states: free movement versus START menu open, bag open, party screen open, yes/no box open, and the battle menu. Capture any missing states with `Emu`, saving to `states/` with screenshots as proof.
2. Use pret sources (fetch what you need into `scratch/pret/`) to find the game's own state for these: the main callback, the script context, and the menu or task state. Prefer a pret-backed variable over an unexplained byte.
3. Choose the smallest set of reads that separates these situations: free movement, field dialogue, START or other menu, yes/no or choice box, battle, battle menu. Add them to `src/pokellmon/state.py` behind one function that returns a situation label.
4. Check the label on every existing named state (`FINDINGS.md`, Named states) and on the new ones. Compare each against its screenshot.

### Done when

- One function returns a situation label, verified against screenshots on every named state.
- `FINDINGS.md` has the new addresses with evidence levels (runtime-verified or source-verified) and the text byte's status is corrected.
- A short list of situations that still cannot be told apart, if any.

### Do not

- Do not use `gBattleMons` as a battle signal (it is stale after battle).
- Do not mark anything runtime-verified without a screenshot or a before/after pair.

## Task B: determinism over a battle-length replay

### Why

The start-state determinism test was 109 frames of walking, 4 of 4 runs. Evals and any replay-based debugging assume the same state plus the same inputs gives the same result. Battles and dialogue use the game's RNG and timers, so a short walk does not cover them.

### Do

1. From `states/rival_battle.state`, apply a fixed input list that plays the rival fight to the end (at least several thousand frames, including a move choice and text advances).
2. Hash the full WRAM and IWRAM at fixed frame intervals (for example every 500 frames) and at the end. Run it at least 5 times, including once after a fresh Python process start.
3. Repeat from `states/bedroom.state` through the intro walk into the lab trigger, so dialogue is covered.
4. If any hash differs, find the first frame where runs diverge, and report which RAM region differs.

### Done when

- Per-interval hashes match across all runs for both replays, or the first divergence is reported with its RAM region.
- The method and result are added to the Determinism section of `FINDINGS.md`.

### Note on H2

The Oak's lab rival flag (`0x258`) is set whether the fight is won or lost (pret `EndRivalBattle`), so it does not depend on play. The replay needs to finish the fight, not win it.
