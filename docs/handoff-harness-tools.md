# Handoff: state extensions and tool layer

For an implementing agent. Implements the gaps in `docs/situation-spec.md` (draft v2). Read in this order: `CLAUDE.md`, `spike/FINDINGS.md`, `docs/situation-spec.md`, `docs/milestones.md`, `docs/git-handling.md`.

## Goal

Build the layer between the emulator and any model: richer state reads, the tool functions a model will call, and offline evals on recorded states. **Out of scope:** the LLM agent loop, prompt building, model calls and the run manifest. Those are a separate handoff.

## Existing code

- `src/pokellmon/emu.py`: emulator wrapper (load, step, press, states, memory reads, screenshots).
- `src/pokellmon/state.py`: `read_state()`, `classify()`, party and bag decoding.
- `spike/`: explorer, diff tool, determinism replays, start-state script.
- `scratch/pret/`: pret sources fetched so far.
- Always work from the copies under `scratch/`, never the original `.sav` in `rom/`.

## Rules

- Never commit the ROM, a `.sav`, a save state or anything under `rom/`, `states/` or `scratch/`. Before every commit run the check in `docs/git-handling.md` (step 4).
- Small commits on `main`, short imperative subjects. No signing and no attribution trailers unless the user asks.
- Ask before installing or downloading anything outside this folder. Fetching pret source files into `scratch/pret/` is fine.
- Evidence levels as in `FINDINGS.md`: runtime-verified (a screenshot or a before/after state pair), source-verified (pret, for this exact ROM), or unverified. Never mark something runtime-verified without proof.
- Prefer pret over community RAM maps. If you use one, say so in `FINDINGS.md`.
- Tests that need the ROM must skip when it is absent. Never put ROM data in a test fixture.
- Starter is fixed to Bulbasaur. The start state is `states/bedroom.state`.
- Keep the diff small. Inline helpers used once.

## Tasks, in order

### T0. Wild-battle check (short)

Walk into Route 1 grass from `pallet_town`, fight one wild Pokémon, and save states plus screenshots for: the battle intro, action menu, move list, a faint, any "use next Pokémon" or run prompt, and the return to free movement. Check `classify()` on each. Record any label that is wrong or missing.

Why: wild and multi-Pokémon trainer battles add prompts that `choice` detection has not seen.

Done when: states exist with screenshots, and `FINDINGS.md` lists which labels held and which did not.

### T1. Battle state (G2)

Add to `read_state()`: own moves and PP (attacks substruct), status condition, enemy species, level and HP during a battle, plus name, type and power lookups for species, moves and items from pret.

Why: the model cannot choose a move without seeing its moves and the enemy.

Done when:
- every new field is checked against a screenshot on at least two states (`rival_battle`, `battle_moves`, and a wild battle from T0)
- the enemy slot layout and PP fields are confirmed or corrected in `FINDINGS.md`

### T2. Tool layer v1 (G4) and offline battle eval

Create `src/pokellmon/tools.py` with:
- battle tools: `fight`, `switch`, `use_item`, `run`, `advance`
- dialogue tools: `advance`, `choose`
- a legality check for each, returning an error string for an illegal call instead of raising

Create an offline eval: replay recorded battle states, call a policy, compare the move to an oracle (best expected damage by type chart) and record legality.

Why: this is the first model-owned situation, and an offline eval lets it run without the full harness.

Done when:
- each tool works from a saved state and is verified by the resulting state or screenshot
- an illegal call returns an error string and leaves the game state unchanged (check with a RAM hash)
- the eval prints legality rate and oracle agreement for a stub policy

### T3. Map and navigation (G3)

Find the live map grid in RAM (pret `gBackupMapLayout` and related) or parse the map data from the ROM. Add the collision grid, connections and warps around the player. Implement `walk_to(x, y)` with pathfinding, `walk_to_map(name)`, `interact`, `face`.

Why: the model chooses targets and the oracle must be able to execute them.

Done when:
- `walk_to` reaches a target on at least: Pallet Town to the lab door, Oak's lab, Pallet Town to Route 1, and Route 1 to Viridian
- an unreachable target returns an error string
- the determinism replay still matches with the new tools

This task is large (the plan budgets two to three weeks). Report progress at each map.

### T4. Memory (G6)

Add a rolling summary and a `note(text)` store, with a plain function that returns both for inclusion in a prompt.

Done when: notes persist across steps and can be serialised to a run log.

### T5. Text decoding (G1)

Decode the on-screen text from the game's text printer or window buffer. Use it to label unknown choice prompts.

Done when: the text matches the screenshot on at least five dialogue states.

### T6. Remaining unverified items (G5)

Route run to Viridian, Pewter and Brock's gym, saving states. Observe Brock's flag flip at runtime. Check whiteout after a loss.

Done when: the evidence tables in `FINDINGS.md` and `milestones.md` are updated.

## Gates

After T2, stop and report before starting T3. T3 is the largest piece and may change the plan.

## Report back

For each finished task: what was built, the evidence level of each new field, files changed, any label or flow that did not hold, and anything still guessed.
