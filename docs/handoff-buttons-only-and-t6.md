# Handoff: buttons-only rework, then T6 route run

For the implementing agent. Read `STATUS.md`, `docs/milestones.md` (run rules and generalisation tests), `docs/situation-spec.md`, and your own last entries in `docs/agent-log.md`. Two tasks. Stop and log after Task A, then continue to Task B only if Task A passes.

## The rule behind Task A

Run inputs are **button presses only**. During play there are no memory writes and no emulator snapshots or undo. Reading state is allowed. Start states and perturbations are applied before a run and logged. Memory-written test fixtures (the synthetic party and Potions) are for tool checks only, never for scored runs.

## Task A: remove cheats from the tool layer

Current problems, from your T3 log:
- `face` writes the player object's facing nibble into game memory.
- `walk_to` and `_try_warp` use emulator snapshot and restore to try a step and undo it.

Do:
1. Remove both. `walk_to` may use map data to plan a path, then only presses buttons forward. If a step fails (blocked by an NPC, a warp that did not trigger), it replans from the new state; it does not roll back.
2. Replace `face` with a button-only approach. Idea to verify, not a given: walking into a solid tile (an NPC, a sign, a wall) turns the player without moving. Then `interact(target)` approaches from the correct side and presses toward the target. If `face` cannot be done with buttons at all, remove it from the tool list and say so.
3. Add a strict mode to `Emu` (for example `Emu(..., strict=True)`) in which memory writes and snapshot or restore raise an error. Tools run in strict mode. Setup code (loading start states, building test fixtures) runs outside strict mode.
4. Run every existing check in strict mode: `spike/nav_check.py`, `spike/tool_check.py`, `spike/eval_battle.py`, and the determinism replays. Test fixtures that need memory writes run in a separate non-strict setup step and must be listed.

Done when:
- the tools contain no memory write or snapshot call (strict mode proves it)
- the T3 gate still passes in strict mode, or you list exactly which checks no longer pass and why
- the determinism replays still match

Log it in `docs/agent-log.md`, then continue to Task B if everything passes.

## Task B: T6 route run, buttons only

Goal: take the game from `states/bedroom.state` to Brock's flag using only the tools, with Bulbasaur as the starter. This both closes the evidence gaps and becomes the first draft of the oracle's route.

Do:
1. Start from `bedroom.state` (setup, not part of the run). Drive with the tools only. The harness-level driver may be a plain Python script. It does not need a model.
2. Extend map data (`spike/gen_maps.py`, pret) as needed: Route 1 to Viridian, Viridian City, the Poké Mart and Center, Viridian Forest, Route 2, Pewter City, the Pewter Gym.
3. Handle wild battles with `fight` or `run`, and trainers with `fight`. Level up as the route needs. Time-box any grinding and report how much was needed.
4. **Find out what blocks Viridian to Pewter.** Check the pret scripts for Viridian City (fetch `scripts.inc` into `scratch/pret/`). Record whether the Oak's Parcel and Pokédex steps are required, and in which order. Update the route accordingly.
5. Save states (never committed) with screenshots at: each map change on the route, entering Viridian, entering Pewter, before and after Brock.
6. Observe the flip of `FLAG_BADGE01_GET` (`0x820`) and `FLAG_DEFEATED_BROCK` (`0x4B0`) at runtime. This closes the H5/C14 gap.
7. Record the route as a log of every tool call with its result, in `spike/routes/` as JSON lines. It contains no ROM data and can be committed. This is the seed for the oracle.
8. Note what happens on a whiteout (if one occurs): where the player ends up, what the classifier says.

Rules:
- Same repo rules as before: no ROM, saves or states in git. Run the check in `docs/git-handling.md` before every commit.
- If the route cannot be completed with buttons only, stop at the point it fails and log it as a finding. Do not work around it with memory writes or snapshots.
- Ask before long downloads or installs.

Done when:
- the Brock flag flip is observed, or the exact blocker is logged
- `spike/FINDINGS.md` and `docs/milestones.md` evidence tables are updated for H3, H4, H5 and C7 to C14
- the route log exists and replays to the same end state

## Report

Use the entry format in `docs/agent-log.md`. Include the number of tool calls on the route (this sets the oracle's call budget), any grinding done, anything that surprised you about the gating, and every item you did not verify. Do not start T5 (text decoding) or any other task until told.
