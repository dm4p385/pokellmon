# Handoff: continuous route log, T5 text decoding, H1 world memory

For the implementing agent. Read `STATUS.md`, `docs/harness-spec.md` (sections 2, 3 and 9), `docs/milestones.md` (run rules and the information rule), and your last entries in `docs/agent-log.md`. Three parts, in this order. Stop and write a log entry after each part. Do not start anything else.

Rules as before: buttons only in tools (`Emu(strict=True)`), no ROM, saves or states in git, run the `docs/git-handling.md` step 4 check before every commit, ask before downloads or installs.

## Part 1: continuous route log to the Brock flag

Why: Task B gave checkpoint evidence, but no single run exists, and the `debug_*` states cannot be rebuilt by one script. A single replayable run gives us reproducible evidence for the H3 to H5 claims, an end-to-end test of the tool layer before the harness is built on it (your one continuous attempt already exposed bugs the checkpoints hid), a regression test to rerun after tool changes, and a call count that is a floor for budgeting, since a script knows where it is going and a model exploring under fog of war will need more. It is **not** the oracle's seed or training data: it uses coordinates and walkthrough knowledge the prompt never shows, which the information rule forbids for labels.

Time-box: if the run does not reach the flag after two attempts, log exactly where and why it fails and move on to Part 2.

Do:
1. Start from `states/bedroom.state` (setup only). Run the whole route in one go with the tools: starter (Bulbasaur), rival battle, Viridian, the parcel delivery, Route 2, Viridian Forest, Pewter, grind as needed, heal as needed, Pewter Gym, the Brock flag. Use the fixed heal helper and a level 11 or higher grind, as your log says is ready.
2. No loading of `debug_*` or `route_*` checkpoints during the run. Only the start state at the beginning.
3. Log every tool call with its result as JSON lines in `spike/routes/route_to_brock.jsonl`. This file has no ROM data and may be committed.
4. Replay the log from the start state and confirm it reaches the same end state (map, flags, party). Report the RAM hash at the end of both runs.
5. Report the call count per stage (to the rival, to Viridian, the parcel, Route 2, the forest, Pewter, grinding, the gym) and the total.

Done when: one run reaches `FLAG_BADGE01_GET` (`0x820`), the log replays to the same state, and the counts are in `spike/FINDINGS.md`. If it cannot be done with buttons only, stop at the point it fails and log it. Do not work around it.

Also answer in the log: your Task B entry mentions a "shortcut directive". What was it and who gave it?

## Part 2: T5 on-screen text decoding

Why: the model must be able to read dialogue. The game states gating conditions in text (the old man, the Mart clerk's parcel), and the harness journal is built from decoded text.

Do:
1. Find where the game keeps the text currently shown (the text printer and string buffers in pret) and decode it with the Gen 3 character table, including line breaks and control codes you meet.
2. Expose it in `read_state()` as the current box text, and add a way to get "new text since the last call" without reading the same box twice.
3. Cover field dialogue (NPC, sign), the parcel conversations, the old man's block, and battle text.
4. Prefer a pret-backed address. Say in `FINDINGS.md` if you used something else.

Done when: the decoded text matches the screenshot on at least 5 states, including a sign, an NPC, the old man block, the Mart clerk and a battle message. Decoding the same state twice gives the same text.

## Part 3: H1 world memory

Why: the model sees only what a player has seen. Navigation needs a map of seen tiles, not the whole map.

Do, following `docs/harness-spec.md` section 3:
1. Verify the on-screen window: which tiles around the player are visible (about 15 by 10, unverified). Check against screenshots on at least 3 states, including a map edge and a doorway.
2. Per map, keep the set of seen tiles with their type (walkable, blocked, grass, water, door or warp), plus objects seen (NPCs, signs) and exits. Update after every step. Read-only access to the game.
3. Render an ASCII local map of seen tiles only (`?` for unseen, `P` for the player), as in the spec's example, plus an exits-seen list and a frontier list (the nearest seen walkable tiles next to unseen tiles, with step counts).
4. Make `walk_to` accept only seen targets as a separate check. Leave its path planning alone.
5. A "percent of map seen" value.

Done when: the rendered map matches the screen on 5 states, the seen set grows correctly over a short walk, and unseen tiles never appear as known.

## Report

Use the entry format in `docs/agent-log.md`. Include anything you guessed or did not verify. Do not start H2, H3 or T4.
