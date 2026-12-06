# Handoff: information-rule fixes, route call breakdown, H2 journal, H3 observation, check_all

For the implementing agent. Read `STATUS.md`, `docs/harness-spec.md` (sections 2, 3, 4 and 8), `docs/milestones.md` (information rule), and your last entries in `docs/agent-log.md`. Four parts in order. Stop and write a log entry after each part. Do not start H4, H5 or T4.

Rules as before: tools press buttons only (`Emu(strict=True)`), no ROM, saves or states in git, run the `docs/git-handling.md` step 4 check before every commit, ask before downloads or installs. The user does not want Claude re-running your checks, so every claim in your log needs evidence a reader can see: command, output, screenshot name.

## Part 1: information-rule fixes and route call breakdown

**1a. Text shows only the visible page.** Your T5 log says the decoder returns the whole message buffer, so later pages of a multi-page message appear while the screen shows one page. That gives the model text the player has not seen yet. Fix it: read the text printer's current page, or otherwise return only what is on screen. Test on the old man's two-page block and the parcel request: page 1 state must not contain page 2 text, and page 2 state must show page 2.

**1b. Visible moving NPCs in the world render.** The Viridian old man and the Pallet sign lady are visible to a player but absent from the render. Read object events from RAM (read only), and show those inside the visible window at their current positions, with a marker such as `N`. Moving NPCs must update each step. Check against screenshots on at least 3 states with NPCs.

**1c. Route call breakdown.** From `spike/routes/route_to_brock.jsonl`, report how the 1,394 calls split by:
- situation when issued: free movement, battle menu or move list, menu, dialogue or battle text (auto-answerable), choice prompt
- how many would be model decisions under the spec (not auto-answered) and how many are raw waits and holds
- the 1,089 grind and heal calls: navigation to grass, fights, runs, heal trips

Report counts and percentages in `spike/FINDINGS.md`. This sets the cost model and the run budget.

Done when: 1a and 1b pass their checks with evidence, and the breakdown table exists.

## Part 2: H2 journal and retrieval

Follow `docs/harness-spec.md` section 3.
- Journal entry: step, map, position, source (field, sign, battle), page, text.
- Add an entry only when new text becomes visible. Deduplicate repeats.
- Retrieval, deterministic: score +3 from the current map, +2 if it matches an instruction pattern ("need", "must", "have to", "deliver", "take this", "bring", "can't") and is unresolved, +1 decaying for recency. Take the top 5 within a 300-token cap. Use characters divided by 4 as the token estimate until a tokenizer is approved.
- Define "unresolved" simply and state your definition in the log.

Done when: on the old man, Mart clerk and parcel states, retrieval returns the expected entries in a stable order, running twice gives identical output, and battle text is kept out of field-dialogue retrieval.

## Part 3: H3 observation

Build the `Observation` dataclass and renderer per spec section 2. The renderer produces the text template and nothing else; no model calls.
- Fields: goal ("Earn your first gym badge."), subgoals and plan (placeholders until H4), situation, tools offered now, location, party, bag, badges, local map with frontier and exits seen, known (visited maps, tried-and-failed targets for this map), journal text, recent steps.
- Information rule: enemy HP as a percentage; enemy moves and PP hidden; place names only for maps already visited or named by on-screen text; unvisited exits shown as "unvisited exit".
- Block caps from spec section 4 as config values, with an estimated token count per block.
- Format version string `prompt_version`, starting at `0.1-provisional`.

Done when: rendered prompts for 10 recorded states stay under the total cap, each block's estimated tokens are printed, and nothing in a render comes from outside the Observation fields. Include one battle state, one navigation state, one dialogue-choice state and one menu state.

## Part 4: check_all

Create `spike/check_all.py` that runs every existing check in strict mode (nav, tool, eval_battle, determinism, text, world, plus the new ones) and writes `spike/check_results.txt` with: timestamp, git commit hash, per-check PASS or FAIL, and the key numbers. Skip the 4-minute route replay unless `--full` is passed. The results file has no ROM data and may be committed.

Done when: running it prints all PASS and produces the file. From now on, run it at the end of every task and cite the file in your log.

## Report

Use the entry format in `docs/agent-log.md`. Evidence for every verified claim, and an explicit list of what you did not verify.
