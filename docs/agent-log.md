# Agent log

Written by the implementing agent. Newest entry at the top. One entry per task or stopping point. Claude reads this, checks it, and updates `STATUS.md`. The user reads `STATUS.md` first and this log for detail.

Write in plain language. Say what a reader who has not seen the code needs to know.

## Entry format

```
## YYYY-MM-DD: <task id and name>

**Status:** done | blocked | partly done
**What I did:** two to five lines, no code detail beyond file names.
**What I verified:** each claim with its evidence (PP before and after, screenshot name, hash).
**What I guessed or did not verify:** be explicit. Empty is suspicious.
**Surprises:** anything that did not match the handoff or the docs.
**Decisions I need from the user:** each as a question with the options and my recommendation. Do not decide these yourself.
**Files changed:** list.
**Next, if told to continue:** one line.
```

## Rules

- Do not edit `STATUS.md`. Claude maintains it.
- Do not start the next task before the user says so.
- If a handoff doc and the code disagree, stop and log it as a surprise.
- Record evidence details in `spike/FINDINGS.md`. This log points to them.

## Entries

## 2026-12-03: A2 follow-up fixes (written by Claude, acting as implementer at the user's request)

**Status:** partly done (A2 still open: see the last lines)

**What I did:**
1. **Planner rejections.** The "waiting for the planner" stall was the planner being called and rejected every step without a trace. Rejected calls now go on the step row (`planner_raw`, `planner_rejected`, `planner_first_raw`, `planner_first_rejected`), count as model calls (2 with the repair retry) and tokens, and stop the run after 3 rejected calls in a row (`MAX_PLANNER_REJECTS_IN_ROW`). The old rule compared the first 80 characters, so sampled replies never tripped it; the 1.04M-step `runner_check/scenario.jsonl` (10.7 GB, deleted with the user's OK) came from this.
2. **Door name leak.** `world.warp_destination_name` named every destination in `MAPS`, visited or not. Now visited only.
3. **Decision #5 restored.** The WIP amend let a place target name another map and routed it through whichever exit leads there (hidden destination). Reverted to the handoff: cross-map place targets are refused.
4. **Prompt.** Removed the literal `clue="C3"` example (the model copied it, `seed1d` step 6) and the 0.9 "say why" / "current intent" wording. `PROMPT_VERSION` unchanged (`0.10-provisional`).
5. **A3 arrival marker** now shows on the CHECKLIST (`· you came out of here`), matched to the warp back to the source map nearest the player.
6. **F2 false dialogue.** After a door warp the text byte at `0x02021849` stays nonzero for up to 17 frames with no box (measured). `settle_after_warp` now waits up to 120 frames and treats text as real only after 30 frames in a row. The step also re-reads the screen after a planner call, since the game clock ran meanwhile. Replays pick the settle from the new manifest field `warp_settle`; older logs keep the old 12-frame settle.
7. **F3.** `explore()` stops before a door, stairs or arrow warp (path BFS already avoided them).
8. Free-movement rows now log `planner_idle_frames`.

**What I verified:** each check script run on its own, since `check_all` refuses uncommitted code: all pass. New checks in `target_check` (varied rejections stop at 3; rejected calls logged and counted; no unvisited map name in fresh bedroom/Pallet prompts, red against the old leak; arrival marker on the stairs and moving with the player; door flicker settles to free; real box survives) and `nav_check` (`explore_skips_warps`). Baseline on unmodified `828255e`: `prompt_check`, `live_check`, `steering_check` and `llm_check` already failed there (stale 0.9 assertions: intent argument, free executor tools, fixed `N1`/`N2` labels); I updated them to the 0.10 contract.

**What I guessed or did not verify:** the 17-frame flicker was measured on the house and Pallet Town doors only. Why each `seed1b` reply was rejected is still unknown (it was only printed to stdout). No live run.

**Surprises:** the 9B Step 1 run picked Oak's lab from the leaked door label, so the Step 1 C3 results were helped by the leak.

**Decisions I need from the user:** commit these changes so `check_all` can run (the gate refuses uncommitted code).

**Files changed:** `src/pokellmon/runner.py`, `llm.py`, `output.py`, `prompts.py`, `target.py`, `world.py`, `navigation.py`; `spike/target_check.py`, `nav_check.py`, `runner_check.py`, `llm_check.py`, `steering_check.py`, `prompt_check.py`, `live_check.py`, `live_replay.py`, `planner_bench.py`.

**Still open in A2:** F4 counter talk (the logged failures were not counters), C1 full-print capture unverified, `conversation_id`, `harness_error_rate`.

## 2026-12-01: harness step 1 (doors, pathing, clues, E targets, retries)

**Status:** done

**What I did:** Five fact-based harness fixes in one change set (`821be95`).

1. **Fake doors.** `world.points()` lists a warp only when its metatile behaviour is a working door/stairs/mat (`WORKING_WARP_BEHAVIORS`), so the `0x0` warp at house 1F `(5,8)` no longer appears as a door. `navigation.ENTRY_DIRECTION` now normalises the behaviour string to an int (it never matched before).
2. **Pathing.** Live `object_events` NPC tiles are blocked in the pathfinder; a blocked move records the tile and re-paths instead of retrying the same route; `_step` no longer reports `ok` when dialogue opened and the player did not move.
3. **Full dialogue and clues.** The journal keeps whole lines and a permanent clue list (`C<n> SPEAKER: "line"`), merging pages of the same box, never truncating; shown as `== CLUES ==` in both views and stored in save/load.
4. **E targets.** A region target is no longer done on the first frontier tile; it ends only on a map change, a blocked `explore`, or when nothing unseen is left in that direction.
5. **Small fixes.** `RunConfig.refuse_done_targets` (default on, off in the runner-check config, recorded in the manifest); CHECKLIST no longer prints “(visited, N unchecked)”; the tunnel client retries HTTP 5xx/timeouts with backoff and records attempts (and now supports http:// for the fake-server test).

**What I verified:**
- `nav_check`: every listed door fires — bedroom D1 → house 1F, house 1F D1 → 2F, Pallet D1 → house 1F; the fake `0x0` door is not listed. Live NPC tiles are blocked (`npc_blocking`: precise `no path` instead of a retry loop) and `path_around_npc` reaches `(12,1)` around the sign lady.
- `steering_check`: clues keep both pages (`len=75`), are not truncated, survive save/load, and no speaker is invented.
- `target_check`: region not done on an edge tile; done on map change; blocked ending; done when nothing unseen; plus all earlier target checks.
- `llm_check`: `503 is retried once attempts=2`; validation still has no retries.
- `spike/check_all.py` (not `--full`) on 2026-12-01: `commit: 821be95`, `tree: 9e02c5feecc2c60b532c495b68ac929e4ad2bd6d`, `code_clean: True`, `summary: PASS`, including `nav_check`, `target_check`, `steering_check`, `runner_check`, `live_check`, `dashboard_check`, `oracle_check`, `llm_check`, `executor_bench`, `planner_bench`, `route_breakdown` (1394 rows).

**What I guessed or did not verify:**
- Working warp behaviours are a whitelist of the door/stairs/mat values seen in pret data plus the arrow/stair warps; a new map with an unusual mat behaviour may need adding.
- The blocked-tile learner treats one blocked move as permanent for that attempt only; it is not remembered across calls.
- Clue merging relies on the speaker prefix and the previous line not ending in `.`, `!` or `?`; a line split after terminal punctuation starts a new clue.
- The first `check_all` attempt hit the 30-minute outer tool timeout; every script passes on its own and the rerun with a longer cap passed, so the gate is the rerun.

**Surprises:**
- The stair/door behaviour was stored as a hex string, so `ENTRY_DIRECTION` silently never matched; that is likely why stairs and some doors felt unreliable.
- Talking into an NPC made `_step` report `ok` without moving (dialogue consumed the A presses), which is what made the pathfinder retry the same route eight times.

**Decisions I need from the user:** none. No live model run was started in this step.

**Files changed:** `src/pokellmon/world.py`, `navigation.py`, `journal.py`, `observation.py`, `target.py`, `runner.py`, `spike/live_llm.py`, `spike/nav_check.py`, `spike/runner_check.py`, `spike/llm_check.py`, `spike/steering_check.py`, `spike/target_check.py`, `spike/check_results.txt`, `docs/agent-log.md`.

**Next, if told to continue:** live seeds with the user's sampling settings; the door and E-target fixes are gate-verified offline only.

## 2026-11-20: single-target planner and status checklist (0.9)

**Status:** done

**What I did:** Replaced the 0.8 planner contract with one target per planner call. The planner now replies `set_target("<label or place>", "<intent>")`; the harness derives the done condition from the target's kind and owns the target lifecycle (open/done/expired/ended/blocked), a last-8 target history, and a per-map CHECKLIST that replaces POINTS in both views. Removed the strategy/subgoals/plan/step/`what_changed`/FAILED PLANS/repeated-target machinery from the live path; the 0.8 whiteouts, un-muted stalls, loop/talk-repeat check, talk counts, drift reporting and checkpoint scoring stay. Rewrote the executor and planner prompts, the live goal panel, and bumped `prompt_version` to `0.9-provisional`. Added `spike/target_check.py`, `spike/planner_bench.py` and wired both into `spike/check_all.py`.

**What I verified:**
- `spike/target_check.py`: `H11 target planner: PASS`; parsing and every refusal (unknown label, unknown place, blocked edge, twice-failed, placeholder brackets, empty/long intent, one arg, not a call); done per kind (person talked, sign read, door entered, edge crossed, area frontier, place arrival); expiry at 15 (40 for places); map change ends a label target as done through the door/edge or `ended: left map`; `target_blocked`; CHECKLIST talk/read/door/area facts survive save/load in fixed order; executor shows `TARGET:`/`INTENT:` and no plan blocks; planner prompt has `set_target(`, `== TARGET HISTORY ==` and no `FAILED PLANS`/`what_changed`/`REPLY SHAPE`; kind errors name both verbs; the stairs loop fires on a two-map window.
- `spike/planner_bench.py --stub`: 3 replies, all valid, one case — runs inside `check_all` (`planner_bench: PASS`).
- Real bench through the Kaggle endpoint (`live11`, HF path): 8 cases x 3 samples, `{"replies": 24, "valid": 24, "first_reply_valid_rate": 0.625, "retries": 9, "median_latency_ms": 1778.2, "targets_chosen": 24, "unchecked_share": 1.0, "repeat_old_share": 0.0}`. Report: `states/pilot/planner_bench_20261119T192433Z.txt` (gitignored).
- `spike/check_all.py` on 2026-11-20: `commit: 48ec474`, `tree: ff67f9dd82cb39d9fb47131fbd67ed2006e34383`, `code_clean: True`, `full: False`, all suites PASS including `target_check`, `planner_bench`, `runner_check`, `live_check`, `oracle_check`, `dashboard_check`, `summary: PASS`.

**Decisions on the ten ambiguous points (literal reading of the source handoff):**
1. One commit for the change set, plus a small follow-up for an oracle replay comparison fix; one agent-log entry.
2. Overworld decisions for expiry/target calls are non-auto rows with `situation == "free"`; battle, dialogue and menu rows do not count.
3. A blocked map edge keeps a single direction letter in CHECKLIST as a fact; `set_target` refuses it by kind ("blocked edge"), and the refusal lists valid targets grouped by kind.
4. Labels are matched case-insensitively first (they are 1-3 character codes); places come from `named_places` (visited maps plus names an in-game source printed). A place cannot collide with a label because labels are short codes.
5. Failed/expired-twice is counted per (map key, label) and cleared whenever the map key changes, so each map visit starts clean.
6. A map change is "through the target" only when the call named it (`go_to(label)` or `walk_to` to the target tile); any other map change ends the target as `ended: left map`.
7. "Nothing new since" compares the flags dict, the bag item name/quantity multiset and the party (name, hp, level) with the snapshot taken at the previous talk.
8. "Same reply last 2 times" is whitespace-collapsed, case-folded equality of the last two replies.
9. A place target that names the current map is accepted and marked done immediately; the next planner call sees it in TARGET HISTORY as `done`.
10. Old logs keep a read-only fallback: `Plan.from_dict` accepts old plan shapes and `Observation` renders strategy/subgoals/plan only when no target exists. Replay and the dashboard still open old runs.

**What I guessed or did not verify:**
- The bench's history for three cases is derived from 0.8/0.9 seed logs by replaying talk labels and planner targets; labels are map-specific, so a derived entry may not correspond to the exact live target.
- `same reply` / `nothing new` were checked on the `world_oldman` state, not on every NPC script.
- Old runner replays no longer reconstruct targets, so their prompt hashes differ from the 0.9 logs; only actions, results and the final RAM hash are compared.

**Surprises:**
- The 4B model kept replying `set_target` correctly after one retry once the prompt showed the call shape; the bench's first-reply rate is 62.5%, higher than the 0.8 JSON schema.
- The bedroom CHECKLIST lists the sign before the door (fixed order by kind), so the model often picks D1; 100% of bench targets were unchecked.

**Decisions I need from the user:** none for this task. Live seed runs are the user's next step.

**Files changed:** `src/pokellmon/target.py` (new), `observation.py`, `output.py`, `prompts.py`, `runner.py`, `llm.py`, `navigation.py`, `world.py`, `triggers.py`, `tools.py`, `liveview.py`; `spike/target_check.py` (new), `spike/planner_bench.py` (new), `spike/check_all.py`, `spike/observation_check.py`, `spike/prompt_check.py`, `spike/llm_check.py`, `spike/runner_check.py`, `spike/trigger_check.py`, `spike/steering_check.py`, `spike/live_check.py`, `spike/oracle_check.py`.

**Next, if told to continue:** live seed runs at 0.9 with the user's sampling settings.

## 2026-11-18: persistent run dashboard and in-page replay (H9)

**Status:** done

**What I did:** Added `spike/dashboard.py` (stdlib `http.server`, port 8790) as an independent process: `/` indexes every run in `states/pilot` that has both a `*.jsonl` and `_manifest.json` (tag, start map, prompt version, steps, calls, highest checkpoint, stop reason, date; newest first), with a LIVE section at the top; `/play/<tag>` spawns or reuses a `spike/live_replay.py` child on a free port from 8791 and embeds it in an iframe; `/live` embeds the registered live view or says "no live run"; `/api/state` exposes child pids/ports and live entries for checks. Children are cached by tag, respawned if dead, and terminated on SIGINT/SIGTERM. Index data prefers `_stats.json` and falls back to the log. `spike/live_llm.py` now writes `states/live/<tag>.json` (`tag`, `port`, `started`, `pid`, `endpoint`, `prompt_version`, no key) after `LiveView.start()` and removes it in `finally`; the dashboard hides entries whose pid is dead, so a hard kill cannot leave a stale LIVE row. Added `spike/dashboard_check.py` and wired it into `spike/check_all.py`.

**What I verified:**
- `spike/dashboard_check.py`: `H9 dashboard: PASS`; index up; index lists `qwen_live8b`; empty registry shows "no live run"; `/play/<tag>` returns 200 with `<iframe src="http://127.0.0.1:8791/">`; the child answers `/status` with a `status` object; `/api/state` reports the child pid and alive; a registered live entry makes `/live` embed that port; a dead pid is hidden; on SIGTERM the child pid is gone, the child port is closed and the dashboard port is closed.
- Manual evidence with the real dashboard on 8790: index lists 18 runs (`qwen_cd_seed3` … `qwen_long3_rival_t0`); `/play/qwen_cd_seed3` shows `replay: qwen_cd_seed3` and `<iframe src="http://127.0.0.1:8791/">`; that child's `/status` returns `{"status": {"state": "replay", ...}}`; `/live` returns "no live run" when the registry is empty.
- Live registry with a real `live_llm.py` process (harness probe, endpoint `http://127.0.0.1:15999/v1`, so zero model calls): while it ran, `/live` showed `live: dashboard_live_probe2` with `<iframe src="http://127.0.0.1:8784/">` and the index showed `LIVE dashboard_live_probe2 on port 8784`; after the request failed and the process exited, the registry file was gone and `/live` said "no live run".
- `spike/check_all.py` (not `--full`) on 10:51: `commit: 42a1cf0`, `tree: 5ca904da8d2489a889eac5d5676536c23013f22d`, `code_clean: True`, `full: False`, `dashboard_check: PASS H9 dashboard: PASS`, every other check PASS, `summary: PASS`.

**What I guessed or did not verify:**
- The live entry is removed in `finally`; a SIGKILL leaves the file, but the dashboard hides it because the pid is dead. I did not add a TTL sweeper.
- The dashboard is read-only for runs: it never deletes a log. Replay children write only `states/live/replay-<tag>.log`.
- `/live` picks the newest live entry when several are registered; I did not test two simultaneous live runs.
- The probe used `nc` as a local endpoint because the Kaggle tunnel was already down (`ERR_NGROK_3200`); no model calls were made.

**Surprises:**
- A run with a zero-row log (`qwen_long2_bedroom_t8`) makes `live_replay.py` raise `IndexError` at startup; the dashboard returns 404 for it, and the check now picks a run with at least 10 rows.
- The live child can take several seconds to boot (emulator + log replay), so `/play` waits up to 25 s for `/status` before returning the iframe.
- The 3-hour Kaggle serve window had expired before this task, so nothing touched the kernel.

**Decisions I need from the user:** none.

**Files changed:** `spike/dashboard.py`, `spike/dashboard_check.py`, `spike/live_llm.py`, `spike/check_all.py`, `spike/check_results.txt`, `docs/agent-log.md`.

**Next, if told to continue:** restart the Kaggle kernel before any further model run; the dashboard can stay up on 8790 and will index the next run automatically.

## 2026-11-18: Part A, truthful exits and remembered edge facts (0.5)

**Status:** done

**What I did:** A1: `WorldMemory.exits_seen` now lists a map-edge connection only when a seen edge tile is walkable/usable; otherwise it shows a fact (`south edge: water (can't cross)` / `blocked`) and keeps the fact in `edge_facts`. Pallet Town's down connection is Route 21 water (`(3,39)`, not in the early `MAPS` set) and the game blocks the step; it is encoded as a known water connection so the prompt no longer advertises a false exit. A2: `edge_facts` persist in `WorldMemory.to_dict`/`from_dict`, appear in `KNOWN` as `Pallet Town: south edge water`, and are removed when a usable edge tile is seen. A3: the live manifest records `sampling` with `thinking: false` and `chat_template_kwargs: {enable_thinking: false}`; 0 of 165 raw and 0 of 165 planner raw replies contain `<think`. A4: computed the frontier-vs-recent-target table from the four pilot logs. A5: removed the local secret paths from `docs/base-qwen-analysis.md` section 9. A6: added the harness rule to `docs/harness-spec.md` section 6, bumped `prompt_version` to `0.5-provisional`, and added the tool set to every run manifest.

**What I verified:**
- `spike/observation_check.py`: `H3 observation: PASS`; new checks print `edge facts: water=True known=True north=True roundtrip=True viridian=True [exits: down -> unvisited exit]`. Pallet Town at `(7,14)` has `south edge: water (can't cross)` and no `down -> unvisited exit`; the north edge still lists `up -> unvisited exit`; Viridian still lists a walkable `down -> unvisited exit`; `WorldMemory.to_dict`/`from_dict` keeps the water fact (save/load/revisit).
- A1 source fact: from `states/pallet_town.state`, walking to `(6,19)` and stepping down returns `blocked`; the destination `(3,39)` is Route 21, absent from `MAPS`.
- A3: `states/pilot/qwen_long4_rival_t0_manifest.json` sampling is `{"chat_template_kwargs": {"enable_thinking": false}, "max_new_tokens": 64, "planner_max_new_tokens": 400, "temperature": 0.0, "thinking": false, "top_p": 1.0}`; the 165 logged raw replies contain no `<think`; `spike/llm_check.txt` asserts the request body has `chat_template_kwargs {"enable_thinking": false}` and the ngrok header.
- A4 (`spike/frontier_check.txt`):
  - `qwen_long3_bedroom_t0`: 223 walk_to, 0 (0.0%) on a frontier tile, 12 (5.4%) on a last-two position; distance 1/2/3+ = 121/98/2.
  - `qwen_long3_rival_t0`: 174, 1 (0.6%), 152 (87.4%); 171/1/1.
  - `qwen_long3_viridian_t0`: 117, 2 (1.7%), 114 (97.4%); 115/0/1.
  - `qwen_long4_rival_t0`: 163, 1 (0.6%), 69 (42.3%); 136/18/7.
- `spike/check_all.py` (not `--full`) on 2026-11-18 at 01:59: `commit: 3468536`, `tree: 3c2ae02d4938a648aad756b15ecaf8ea2c01b6de`, `code_clean: True`, `full: False`, every check PASS including `observation_check: PASS H3 observation: PASS`, `runner_check: PASS H5 runner: PASS`, `llm_check: PASS H8 llm: PASS`, `summary: PASS`.

**What I guessed or did not verify:**
- Pallet's down connection is a known water connection (`WATER_CONNECTIONS` in `maps.py`) because `(3,39)` is not in `MAPS` and the game blocks the step. A future Surf state should let a usable edge override the fact; that is not built.
- The A1 rule treats a connection as an exit when any seen edge tile is usable; the Pallet water special case overrides the land shore tiles, which are visible but not crossable.
- A4 uses the log row's post-call position as the start for the next call and skips the first call's distance; the shares are over all executed `walk_to` calls.
- A3 evidence is the fake-server request body plus the live manifest/raw log, not a packet capture of a live request.

**Surprises:**
- Pallet's south edge has walkable shore tiles at x=2-6 and 11-21; the game still blocks the step because Route 21 is water. The old `down -> unvisited exit` was not just a missing walkability check.
- The two-tile loop is almost entirely a last-two-position return: 87–97% in the rival and Viridian runs, and 0–1.7% frontier targeting. The frontier line is not driving the choice.

**Decisions I need from the user:** none for Part A. Part B sampling settings are already specified in the handoff; not started.

**Files changed:** `src/pokellmon/maps.py`, `src/pokellmon/world.py`, `src/pokellmon/observation.py`, `src/pokellmon/prompts.py`, `src/pokellmon/runner.py`, `spike/observation_check.py`, `spike/observation_samples.txt`, `spike/prompt_samples.txt`, `spike/runner_check.txt`, `spike/frontier_check.txt`, `spike/check_results.txt`, `docs/harness-spec.md`, `docs/base-qwen-analysis.md`, `docs/agent-log.md`.

**Next, if told to continue:** Part B, sampling at the Qwen model-card settings from `states/bedroom.state` (do not start here).

## 2026-11-17: Step 6, long base-Qwen runs and a working tunnel

**Status:** done

**What I did:** Made the Kaggle T4 server usable and ran three long base-Qwen runs. The server now serves text only (`--limit-mm-per-prompt '{"image": 0, "video": 0}'`), links a `libcuda.so` stub so flashinfer's JIT can finish, keeps `--timeout-keep-alive 75`, redacts the ngrok token from its command log and stays on vLLM 0.34.0. `LLMPolicy` now separates transport into `_post`; `spike/live_llm.py` adds `TunnelPolicy` (one keep-alive `HTTPSConnection`, eight retries with backoff) plus `--temperature` and `--top-p`. Fixed the live-view "GAME RUNNING" clock, which compared `performance.now()` with epoch seconds. Ran from `bedroom`, `route_05_rival` and `route_06_viridian`, each with its own tag, stats and manifest.

**What I verified:**
- `spike/check_all.py` on `5705adc`, tree `5fc9348fba8ff9c2bd64a02b270bc3ff07626a81`, `code_clean: True`, `full: False`: `summary: PASS`, including `live_check: PASS  H5 live: PASS`, `llm_check: PASS  H8 llm: PASS` and `nav_check: PASS  T3 gate PASS, 13 checks`.
- Three runs, all valid-call rate 1.000 and **no transport errors**: bedroom 223 steps/223 calls (25.1% tool errors, C0, `(6, 7)`); rival start 178/176 (2.3% errors, C6 newly earned, Pallet Town `(7, 14)`); Viridian start 117/117 (0% errors, C8 already set, Viridian City `(25, 32)`).
- Live view in the browser: `QWEN/QWEN3.5-4B`, `LLM · L2`, frame counter, game clock counting up; screenshot and a short recording captured.
- The pooled transport made three test calls on one connection (834 ms, then 400 ms, 394 ms) before the runs.

**What I guessed or did not verify:** The TLS resets look like connection-rate limiting on the TLS-proxy/ngrok path; I did not prove which layer resets. The Viridian start already had C4/C5/C8/H1/H2/H3, so its run earned no new checkpoint. The Kaggle dataset upload of the Qwen weights failed at 90% and left no dataset, so every fresh kernel still downloads ~8 GB.

**Surprises:** vLLM 0.34.0 was not the cause of the engine-init failures; the missing `-lcuda` link in flashinfer's JIT was. The bedroom start is pathological (a one-column loop), while a mid-game start with a party and a map moves normally for a while.

**Decisions I need from the user:** none for this step. Ask before any paid GPU, model switch or Step 7.

**Files changed:** `src/pokellmon/llm.py`, `src/pokellmon/liveview.py`, `spike/live_llm.py`, `spike/kaggle/serve_qwen.py`, `spike/FINDINGS.md`, `spike/pilot/qwen_long3_*.json`, `spike/check_results.txt`.

**Next, if told to continue:** Step 7 only when asked.

## 2026-11-17: Step 6, H8 model client and base Qwen pilot

**Status:** done, with a tunnel deviation recorded below

**What I did:** Added `src/pokellmon/llm.py` (`LLMPolicy`): a standard-library OpenAI-compatible chat client with one request per decision, the Step 2 validators, no retries on bad output, and the rejection returned as the next observation. Planner replies reuse the runner's exact rendered planner prompt, invalid planner JSON keeps the previous plan, and server `usage` tokens are recorded. The request sends `Authorization`, `ngrok-skip-browser-warning: true` and `chat_template_kwargs={"enable_thinking": false}`. Added `RunConfig.max_seconds` and `endpoint` (manifest `budget.max_seconds`), a retry-free transport-error path, and a runner hook so a rejected reply is logged as the step result. Added `spike/llm_check.py` with a fake OpenAI-compatible server, `spike/live_llm.py` for the smoke call and the live-view pilot, `spike/kaggle/serve_qwen.py` and `spike/kaggle/kernel-metadata.json` for the private Kaggle server. Wired `llm_check` into `spike/check_all.py` and updated `spike/runner_check.py` for the new manifest fields.

**What I verified:**
- `spike/llm_check.py` prints `H8 llm: PASS`: request body, auth and ngrok headers, thinking off, real usage tokens, one request per decision, malformed/unoffered replies, transport errors not retried, and a two-step runner run where the first malformed reply appears as `invalid()` with the validator's error as the result.
- `spike/check_all.py --full` on 2026-11-17 at 03:21: `commit: 58a20a6`, `tree: 009bb98b076e17c14c467957d87bb2ca7c34d11d`, `code_clean: True`, every check PASS including `llm_check: PASS  H8 llm: PASS`, `oracle_check: PASS`, `trigger_check: PASS`, `route_feed: PASS` (192 action decisions, 38 planner calls, 230 model calls needed) and the route replay, `summary: PASS`.
- Kaggle GPU: T4 x2 (15,360 MiB each), vLLM served `Qwen/Qwen3.5-4B` in fp16 with tensor parallelism 2 and an 8,192 token limit. One smoke call from the dev machine returned `ready` in 2.7 s (20 prompt / 2 completion tokens).
- Pilot from `states/bedroom.state`, live view at 1x, `game_clock: run`, `real_time: true`, fps 60, safety cap 120 model requests / 400 steps / 900 s. It stopped on the model-call cap after 194.5 s: 117 steps and 117 executor calls plus 3 planner calls, valid-call rate 1.000, tool-error rate 0.248 (17 blocked, 12 outside the map). Latency mean 978.7 ms (median 967.8, p95 1,055.0, max 1,120.2); planner mean 4,762.9 ms. 104,292 prompt / 1,617 completion tokens (869.1 / 13.47 per request). D16 idle frames: 6,854 total, mean 58.6, median 58, max 67 (114.2 s at 60 fps). Highest checkpoint C0; final Player's house 2F `(6, 8)`, no battles.
- The model emitted only `walk_to` and oscillated between `(6, 6)`, `(6, 7)` and `(6, 8)`; it repeatedly tried the stair door tile `(6, 5)` (blocked) and tiles outside the map. All three planner replies were rejected without retry because they used checks like `reach_map(arg Route 10)` and `reach_new_map()`, so no plan was adopted.

**What I guessed or did not verify:**
- ngrok: the account's free static development domain is `<static-ngrok-domain>`, found through the ngrok API with an API key; the agent authtoken cannot list domains (`ERR_NGROK_206`). Two probe runs showed the agent assigns random `*.ngrok-free.app` URLs rather than the static domain, and the free plan cannot reserve or rename one (`ERR_NGROK_401`; `PATCH` rejects `domain`). The static `.dev` host is blocked by TLS proxy from this dev machine with an HTML 403, while `*.ngrok-free.app` reaches ngrok. The pilot therefore uses the ephemeral `*.ngrok-free.app` URL read from the live `kaggle kernels logs -f` stream; no paste service was used. This is the recorded deviation from the static-domain instruction.
- The first pilot attempt stopped after 32 steps/75.9 s on `SSL: UNEXPECTED_EOF_WHILE_READING` through the TLS-proxy/ngrok path. The client does not retry transport errors by design; the endpoint answered the next request and the clean rerun completed. The aborted attempt is not in the committed stats.
- The Kaggle server script is committed but its static-domain path was not exercised end to end; only the ephemeral path was. The model and vLLM fit only on T4 x2 with fp16 and TP 2; 4-bit was not used.
- `spike/pilot/qwen_base_stats.json` and `qwen_base_manifest.json` are committed; the raw step log stays in gitignored `states/pilot/` because its prompts contain game text. The DeepSeek sanity run was not made.

**Surprises:**
- The 4B model's executor syntax was perfect (1.000 valid) but its planner syntax failed every time; the two failure modes are independent.
- The planner bytes are expensive: ~4.8 s and mostly rejected, so nearly all progress cost is the 1 s executor calls.
- Latency is stable (p95 1.06 s) and the game ran 114 s of idle frames during the 194 s run, so D16 latency is real but bounded at 1x.
- TLS proxy blocks the ngrok `.dev` host but not `.app`, which forced the ephemeral domain and made live log streaming the only way to learn the URL.

**Decisions I need from the user:** whether an ephemeral `*.ngrok-free.app` URL is acceptable for later Qwen baselines (it needs live log streaming), or whether the account should get a static `.app` host (paid or dashboard change); and whether to add one transport-level retry for flaky tunnels, which would relax the current stop-on-transport-error rule.

**Files changed:**
- Code: `src/pokellmon/llm.py`, `src/pokellmon/policy.py`, `src/pokellmon/runner.py`, `spike/llm_check.py`, `spike/live_llm.py`, `spike/kaggle/serve_qwen.py`, `spike/kaggle/kernel-metadata.json`, `spike/check_all.py`, `spike/runner_check.py`.
- Evidence: `spike/llm_check.txt`, `spike/check_results.txt`, `spike/runner_check.txt`, `spike/pilot/qwen_base_stats.json`, `spike/pilot/qwen_base_manifest.json`, `spike/FINDINGS.md`.
- Docs: `docs/agent-log.md`.
- Run logs under gitignored `states/pilot/`; the private Kaggle kernels and probes were deleted, and the temporary ngrok token/API key files live outside the repo.
- `STATUS.md`, `CLAUDE.md`, `docs/milestones.md`, `docs/situation-spec.md`, `docs/handoff-roadmap.md`, `docs/harness-spec.md`, `docs/design/` and `docs/step2-memory-and-prompt-plan.md` were not edited.

**Next, if told to continue:** Step 7, the synthetic battle dataset.

## 2026-11-17: Named exits and warp use

**Status:** done

**What I did:** Closed the `walk_to_map` hidden-name leak and gave the model an observation-only way to take a first exit. `Navigator.walk_to` now uses a warp tile it reaches (approach a walkable neighbour, then `_try_warp`), returning `ok: entered <map>`; collision, object and other-warp avoidance are unchanged. `LLMPolicy` gates `walk_to_map(name)` with `named_map()`/`named_places()`: only visited maps, the current location or a name read in TEXT READ are accepted; otherwise the reply is `invalid()` with “has not been named; walk to the exit tile instead”. The oracle keeps its marked static fallback.

**What I verified:**
- `spike/nav_check.py`: `T3 gate: PASS`; from `states/bedroom.state`, `walk_to(10, 2)` now returns `ok: entered Player's house 1F`, while `walk_to(6, 5)` still returns `error: target (6, 5) is blocked`.
- `spike/llm_check.py`: `H8 llm: PASS`; `walk_to_map("Player's house 1F")` is rejected while only `Player's house 2F` is visited and accepted once it is in KNOWN.
- `oracle_check` (Gate 1), `runner_check`, `trigger_check` and `live_check` stay green. The full suite on `898d893` (tree `b6e5b82b011ff531ced7ce436474c3de8b04649a`, `code_clean: True`, `summary: PASS`) includes `nav_check: PASS T3 gate PASS, 11 checks` and `llm_check: PASS H8 llm: PASS`; see `spike/check_results.txt`.
- The Qwen bedroom prompt shows `exits: warp (10, 2) -> unvisited exit` and the local map’s `D` at that tile; its failed calls were all on the `x = 6` column: `(6, 5)` is the sign/blocked tile, `(6, 9)`/`(6, 10)` are past the 9-row map. It never tried `(10, 2)`.

**What I guessed or did not verify:**
- The Qwen pilot predates this fix; its C0 baseline is unchanged and was not rerun.
- The model can still name an in-map tile outside the rendered window if it guesses; `Navigator.walk_to` checks `world.is_seen` only when a world is attached, and the runner does not attach one. That is a separate information-boundary gap.
- The prompt text is unchanged; only tool semantics are stricter. If tool semantics count as part of the frozen format, bump `prompt_version` before any SFT data.
- `named_places` scans KNOWN, the current location and the journal for known map names; it does not infer a name from the exits line, because unvisited exits are intentionally unnamed.

**Surprises:**
- The bedroom warp tile is walkable (`collision 0`); `walk_to` reached it but standing on it did not fire the warp. The fix was to use the existing `_try_warp` neighbour-and-hold path, not to allow collision.
- The model’s coordinate choices were a simple vertical sweep on its own column, not a map read: `(6, 5)` is the sign, and `(6, 9)`/`(6, 10)` are outside the map.

**Decisions I need from the user:** none for the leak fix.

**Files changed:** `src/pokellmon/navigation.py`, `src/pokellmon/llm.py`, `spike/nav_check.py`, `spike/llm_check.py`, `spike/llm_check.txt`, `spike/FINDINGS.md`, `docs/agent-log.md`, `spike/check_results.txt`. User-owned docs were not staged.

**Next, if told to continue:** Step 7, the synthetic battle dataset.

## 2026-11-17: Step 3b replay view fixes

**Status:** done

**What I did:** Fixed the replay page in `src/pokellmon/liveview.py`: replay mode is auto-detected from `/replay/info` (no `?replay=1` needed), the slider and `STEP n / last` label initialize from `info.index` and update on every event, and a `#stage` wrapper scales the 1920x1080 layout to `min(1, width/1920, height/1080)` and centers it. The header syncs the play button and failure from `/status`; the counters show real invalid calls; the plan panel says `NO PLAN ADOPTED` and shows the rejected proposal as `PROPOSED (REJECTED): ...`, and the trigger overlay lists each planner proposal and error. Fixed `spike/live_replay.py`: `replay_counters()` derives model calls, tokens, latency, cost, invalid calls, tool errors and battles from the rows/manifest; events carry `planner_called/trigger/reasons/rejected/history` and the adopted plan; replay steps planner think frames then executor think frames then the tool call, which reproduces the Qwen log's final RAM hash; a seek animates the target row, the play loop is exception-guarded, and a replay `RLock` plus slider debounce stop concurrent seeks from interleaving. Extended `spike/live_check.py` with page-source/fit, counter, Qwen-counter and motion checks.

**What I verified:**
- `spike/live_check.py` prints `H5 live: PASS` and writes `spike/live_check.txt`: server/audio/view-pair/thinking checks unchanged; replay starts at index 0, ends at the scenario hash `7eba6ee75c1bafc3...`; the counter unit test gives 3 calls, 600/18 tokens, 2,000 ms average and one invalid call; the Qwen log gives 120 calls, 104,292/1,617 tokens, 29 tool errors, three rejected planners and the first proposal `Go to the Route 10 sign...`; the motion check moves from `(6, 6)` to `(6, 8)`, pushes frames and gets different PNGs; the Qwen replay reproduces `cb22a78dc5dff293...`. `spike/check_all.py --full` on the committed code is recorded below.
- Browser (browse tool, fixed server at `http://127.0.0.1:8781/`, 2016x1212): bar visible without a query parameter, label `STEP 0 / 116`, stage `scale(1)` centered, bar rect inside the viewport; PLAY advanced to step 4 with changed canvas pixels; +1 and -1 moved the index/label; slider 40 showed 44 calls and 37.9K tokens; ERRORS jumped to step 0 with `walk_to(6, 5)` blocked; PROMPT showed a 1,981-character prompt, raw output and the rejected planner history; DEBUG toggled; chips read `QWEN/QWEN3.5-4B` and `LLM · L2`. Screenshot and a 19 s/283-frame WebM are in the agent temp folder, not the repo.
- Full check on the final tree: `spike/check_all.py --full` on `898d893` (tree `b6e5b82b011ff531ced7ce436474c3de8b04649a`, `code_clean: True`, `summary: PASS`), including `live_check: PASS H5 live: PASS`.

**What I guessed or did not verify:**
- A large seek replays the exact idle frames of every earlier row: about 3 s to step 40 and 6 s to step 116; step ±1 about 1 s. Planner think frames are stepped without pacing on a seek (Play paces them).
- The browser fit was measured at 2016x1212 (scale 1); smaller viewports rely on the `min(1, ...)` formula and the scaled stage, not a second screenshot.
- The Qwen counter check uses the local pilot log and skips if it is absent. The screenshot/recording are not committed because the game frame is ROM-derived.
- The old server at 8780 was left untouched; the fixed server runs at 8781.

**Surprises:**
- The Qwen replay's RAM hash only matched after replaying the planner's idle frames in addition to the executor's; the runner's own `ReplayPolicy` still skips planner idle frames, which is why its hash differed.
- The first replay seek attempt was slow because it animated the start planner's 4.8 s of think frames at 1x.
- Concurrent seeks (plus the play thread) share one emulator; without the lock, a +1 and -1 could land out of order.

**Decisions I need from the user:** none for the fix.

**Files changed:** `src/pokellmon/liveview.py`, `spike/live_replay.py`, `spike/live_check.py`, `spike/live_check.txt`, `spike/check_results.txt`, `spike/FINDINGS.md`, `docs/agent-log.md`. The user-owned `CLAUDE.md`, `docs/milestones.md` and `docs/situation-spec.md` were not staged.

**Next, if told to continue:** Step 7, the synthetic battle dataset.

## 2026-11-16: Step 5, H6 oracle and Gate 1

**Status:** done

**What I did:** Added `src/pokellmon/oracle.py` with an Observation-only parser and oracle policy, named rules that declare their Observation fields, a battle rule using power, type chart and STAB, exit/frontier navigation, Centre healing, a post-whiteout grind rule and a raw recovery rule. Added `src/pokellmon/oracle_scripts.py` with the D7 intro and parcel calls copied from the recorded route; D7 and no-cue raw/static-name steps are marked in the step log. Added the oracle provenance columns to the runner (`oracle_rule`, `oracle_fields`, `oracle_scripted`, `oracle_no_cue`), initialised the checkpoint ladder at the start state, and added `spike/oracle_check.py` with the field-list test, Gate 1 run, replay and marking checks. Added the player's house as a whiteout destination in `progress`/`triggers` and the oracle's recovery/grind state. Wired the oracle check into `spike/check_all.py`.

**What I verified:**
- `spike/oracle_check.py` prints `H6 oracle: PASS` and writes `spike/oracle_check.txt`.
- Field lists: nine rules plus the planner declare only rendered Observation fields; direct `obs.<field>` accesses are a subset of the declarations; every declared field has a marker in at least one of the 10 sample prompts. The scripted rules `grind_after_loss` and `raw_recovery_step` use `hold_step` (not in the model tool schema) and are marked no-cue.
- Gate 1: from `states/bedroom.state` the oracle reaches Viridian City in 103 rows (C0-C8, H1-H3), final `(25, 39)`, RAM `57e4e4ba23cae129...`, no stall, 0 model calls. The D7 intro is 84 scripted rows; the two no-cue exits are `walk_to_map("Route 1")` and `walk_to_map("Viridian City")`. The log replays to the same RAM hash in 103 rows with no compared-field mismatch.
- The 18-step runner/trigger checks remain green, including the Step 4 replans.
- Longer probe: `states/oracle/pewter_probe2.jsonl` reached C10 (Viridian Forest) in 2,500 rows/60 s at level 9, with one whiteout to the player's house 1F after a forest loss. It did not pass the forest; the house recovery looped at `(8, 5)` and the grind rule had no grass there. C11-C14, H4 and H5 were not reached.
- `spike/check_all.py --full` on 2026-11-16 at 13:23: `commit: d121e13`, `tree: b5760a5bc25df91f2c71c142b7e2812f16b98160`, `code_clean: True`, every check PASS including `oracle_check: PASS  H6 oracle: PASS`, `trigger_check: PASS  H7 triggers: PASS`, `route_feed: PASS  action decisions 192 planner calls 38 model calls needed 230` and the route replay with map, position, flags, level, HP and RAM all True, `summary: PASS`.

**What I guessed or did not verify:**
- The unnamed Pallet→Route 1 and Route 1→Viridian connection crossings have no in-observation destination name; the oracle uses the static map table for those two and marks/excludes them. This is a no-cue compromise, not a learnable decision.
- D6 numbers are proposals: heal below 35% HP; after a whiteout/loss grind to `max(level at loss + 2, 10)`, capped at 14 before the gym. The oracle's post-whiteout grind never ran in the long probe because the house has no grass; the route evidence is a level-8 Liam loss, level 12 before the forest and level 14 for Brock.
- The whiteout destination can be the player's house when no Centre is visited; the long probe's recovery loop is a navigation/tool gap at the house, not a Gate 1 failure.
- The field-list test checks declarations and direct `obs.<field>` reads; helper reads are covered by the declarations, not independently introspected.
- The oracle planner is generic; it does not know Pewter or Brock. The gate run uses a policy stop at Viridian, not a runner milestone stop.
- The D7 intro and parcel scripts use walkthrough names/coordinates and are excluded from training by their log marks.
- The long probe is manual evidence and is not part of `check_all`.

**Surprises:**
- The first gate probe looped at the Pallet lab door because `walk_to` to a door tile is blocked; using `walk_to_map` for warps fixed it.
- The oracle then preferred a visited lab door over an unvisited frontier; splitting unvisited exits, frontier exploration and visited exits in that order was required.
- The gate's connection to Route 1 is unnamed in the prompt, so the no-cue static lookup is unavoidable under the information rule with the current tools.
- The long probe's whiteout went to the player's house 1F, not a Centre, because no Centre had been visited; the house stair recovery needs a wait/settle action that the high-level tools do not offer.

**Decisions I need from the user:** none for Gate 1. The no-cue connection names and the house recovery gap are recorded; a generic exit tool or a wait/settle tool would remove them, but either changes the tool schema and is out of Step 5 scope.

**Files changed:**
- Code: `src/pokellmon/oracle.py`, `src/pokellmon/oracle_scripts.py`, `src/pokellmon/policy.py`, `src/pokellmon/runner.py`, `src/pokellmon/progress.py`, `src/pokellmon/triggers.py`.
- Checks/evidence: `spike/oracle_check.py`, `spike/oracle_check.txt`, `spike/runner_check.py`/`.txt`, `spike/trigger_check.py`/`.txt`, `spike/live_check.py`/`.txt`, `spike/check_all.py`, `spike/check_results.txt`.
- Docs: `spike/FINDINGS.md`, `docs/agent-log.md`.
- Run logs are under gitignored `states/oracle/`: `gate.jsonl`, `gate_manifest.json`, `gate_replay.jsonl`, `pewter_probe2.jsonl`, `pewter_probe2_manifest.json`.
- `STATUS.md`, `CLAUDE.md`, `docs/milestones.md`, `docs/situation-spec.md`, `docs/handoff-roadmap.md`, `docs/harness-spec.md`, `docs/design/` and `docs/step2-memory-and-prompt-plan.md` were not edited.

**Next, if told to continue:** Step 6, H8 model client, sanity run and pilot (ask for D9 first).

## 2026-11-16: Step 4, H7 planner triggers and the stall rule

**Status:** done

**What I did:** Added `src/pokellmon/triggers.py` with the pure trigger rules, the stall signature and the `StallGuard`, added a `whiteout` progress event, and wired trigger detection into the runner. Triggers are detected after a step and the planner is called at the start of the next step, so the planner sees the action's result. The trigger values are `start`, `subgoal done`, `step failed twice`, `stall`, `whiteout` and the new `progress`; the plan schema, system text and tool schema are unchanged. The step log records the primary trigger, every exact reason, the trigger step, the adopted plan and `stalled`. Memory saves the trigger state; replay consumes recorded `planner_plan` values in order. Added `spike/trigger_check.py` and wired it into `spike/check_all.py`; updated the runner, route-feed and live checks for the new fields and planner calls.

**What I verified:**
- `spike/trigger_check.py` prints `H7 triggers: PASS` and writes `spike/trigger_check.txt`. It covers: hard-only subgoal done with the advisory untouched; same target failed twice; 4-in-12 stall versus three repeats and twelve distinct decisions; whiteout versus a normal battle end and the voluntary-Centre exclusion; new badge, key item plus new map, journal instruction versus ordinary text/item; two stall replans without progress stalled and with progress not stalled; runner-level start, subgoal done, failed-twice, one-stall and two-stall cases; a normal recorded route window (steps 2 to 79) with no stall or repeated-target trigger; and the recorded forest retry segment (steps 1279 to 1311) firing `stall: signature 1dc03fdc... x4 in 12` with two repeated `walk_to_map@1,0:Route 2 Forest North Gate` failures.
- The 18-step runner scenario replans at step 2 (`progress`, `new map: map 5,3`), step 9 (`subgoal done` `Get OAK'S PARCEL` plus `new key item: OAK'S PARCEL`) and step 17 (`progress`, `new map: Route 1`); 3 replans, replay and memory continuation identical, final hash `7eba6ee75c1bafc3...`.
- The 1,394-call route: 192 action decisions plus 38 planner calls = 230 model calls needed, 0 made, 0 model tokens; 815 rendered prompts and 559,418 rendered prompt tokens; final Pewter Gym `(6, 6)` level 14 HP 38, RAM `8b6b57c1d727bc10...`, identical to the recorded end. Trigger reasons: 21 `subgoal done`, 12 `progress`, 3 `stall`, 1 `step failed twice`; no stall-to-stalled because progress intervened. The three stalls are at steps 1043, 1297 and 1332.
- `spike/check_all.py --full` on 2026-11-16 at 12:35: `commit: 8482d30`, `tree: 89cd15020ce9bfe613c210267f2cb604f1021a65`, `code_clean: True`, every check PASS including `trigger_check: PASS  H7 triggers: PASS`, `route_feed: PASS  action decisions 192 planner calls 38 model calls needed 230` and the route replay with map, position, flags, level, HP and RAM all True, `summary: PASS`.

**What I guessed or did not verify:**
- There is no saved state inside a Pokémon Center, so the whiteout case relabels a recorded healed state to the Viridian Centre map; the call-context exclusion is a heuristic. A whiteout inside a tool call is not a before/after battle transition; the call rule covers a Centre entry during a non-Centre call.
- Stall and repeated-target history use model-tool decisions only, not auto text, raw waits or the executor `face`. This matches the model's decisions but is a definition choice.
- The route feed summary reports 38 planner calls but 37 planner rows because the final pending trigger is consumed before the scripted policy exhausts; no step follows for the last planner row.
- The progress rule is conservative: new badges, key items/TMs, first-visit maps and journal instructions only; ordinary items and text do not replan.
- A stalled run continues until the budget; it is not stopped. No budget test exercises a stalled run.
- The planner prompt gains a `progress` trigger value; the plan and prompt text are unchanged.
- The trigger checks use recorded states and a recorded route segment; they are not a live model run.

**Surprises:**
- The first route feed reported ten false whiteouts: the Centre's map name is `Viridian Pokemon Center` while the heal call says `walk_to_map("Viridian City Pokemon Center")`. Resolving the target map through `maps.resolve` fixed it.
- Counting raw waits and executor `face` as decisions made the grind look like a stall. Restricting the history to model-tool decisions removed the false positives and kept the real forest-retry stall.
- The route has a real repeated-failure and stall sequence in the forest retry, so the negative and positive cases are both recorded evidence.

**Decisions I need from the user:** none.

**Files changed:**
- Code: `src/pokellmon/triggers.py`, `src/pokellmon/progress.py`, `src/pokellmon/runner.py`, `src/pokellmon/policy.py`, `src/pokellmon/prompts.py`.
- Checks/evidence: `spike/trigger_check.py`, `spike/trigger_check.txt`, `spike/runner_check.py`, `spike/runner_check.txt`, `spike/live_check.py`, `spike/live_check.txt`, `spike/route_feed.py`, `spike/route_feed.txt`, `spike/check_all.py`, `spike/check_results.txt`.
- Docs: `spike/FINDINGS.md`, `docs/agent-log.md`.
- `STATUS.md`, `CLAUDE.md`, `docs/milestones.md`, `docs/situation-spec.md`, `docs/handoff-roadmap.md`, `docs/harness-spec.md`, `docs/design/` and `docs/step2-memory-and-prompt-plan.md` were not edited.

**Next, if told to continue:** Step 5, H6 oracle to Gate 1.

## 2026-11-16: Step 3b, live view with audio, panels and replay

**Status:** done

**What I did:** Rebuilt the approved 1920x1080 mockup as a plain HTML/CSS/JavaScript page served by a standard-library local server (`src/pokellmon/liveview.py`), fed by read-only emulator frame and audio hooks. Added 1x pacing, the configurable thinking clock (D16 default keeps the game running; `pause` holds the frame), the top counters, NOW, GOAL & PLAN, PARTY, TEXT READ, LAST CALLS, JOURNEY, MAP MEMORY, a prompt/raw overlay and a separate debug panel. Added `Emu.png_bytes`, `Emu.enable_audio` and `Emu.read_audio`, a checkpoint ladder helper, richer runner events (last 10 calls, checkpoints, exact debug values, idle frames, planner trigger) and `spike/live_run.py`, `spike/live_replay.py` and `spike/live_check.py`. No new dependencies; Google Fonts are linked, not downloaded. No official artwork, logos or sprites are used; the NOW icon is an abstract pixel block.

**What I verified:**
- Browser run: the continuous route played live at 1x. The page counters at step 73 read `server_frames=20,183`, `displayed=17,389`, `received=17,404`, `dropped=30` (0.17%), `audio_chunks=17,728`, `underruns=0`; sampled telemetry read 60 FPS (350 displayed of 359 received, 6 drops). The route reached Oak's lab battle menu. Screenshot `states/live/live_route_shot.png` (step 38, Oak's lab battle); recording `states/live/live_route.webm` (30.0 s, 901 frames, 0 dropped frames, 34.8 encoded fps, source 50.4 fps).
- Audio: `spike/live_check.py` measured 48,216 stereo samples over 60 frames = 48,216 Hz against a requested 48,000; samples nonzero; WAV `states/live/audio_probe.wav` (192,908 bytes). The browser AudioContext reported 5.8 ms base and 16 ms output latency with 0 underruns over 17,728 chunks; the page schedules 80 ms ahead and delays video by 80 ms.
- View on/off: the 18-step scenario at 1x took 216.0 s and ended at `7eba6ee75c1bafc373f82c5688f0c3ec4e6a2c49b7231cdc394cc6257269536b`, identical to the headless run. The one-step pair in `live_check` also matches at `3bb6a55a194f0d00...`.
- Thinking clock: a fake model policy sleeping 200 ms produced 13 idle frames and 13 live frames/audio chunks in `run` mode, and 0 frames and 0 idle frames in `pause` mode; one model call each, thinking cleared at the end.
- Replay: `live_check` seeks a recorded step, reads a non-empty prompt and raw output, and reaches the original final hash (`7eba...`). The browser replay at step 16 shows the prompt, raw `walk_to(13, 35)`, parcel journal entries and 27% map memory; screenshot `states/live/live_replay_shot.png`.
- `spike/live_check.py` prints `H5 live: PASS` and writes `spike/live_check.txt`. It covers the server endpoints, audio probe, one-step view pair, thinking clock and replay seek.
- `spike/check_all.py --full` on 2026-11-16 at 11:32: `commit: 1134c94`, `tree: e52470e9b0f5d3e8379b6669f17fca64808cc885`, `code_clean: True`, every check PASS including `live_check: PASS  H5 live: PASS`, `route_feed: PASS  model calls needed 192 model calls made 0 model tokens in/out 0 0` and the route replay with map, position, flags, level, HP and RAM all True, `summary: PASS`.
- The design matches the mockup: 1920x1080, 1200x800 feed in a 1224x824 bezel, 624 px right column, JOURNEY and MAP MEMORY strip, cream panels with ink borders and coloured tabs, Pixelify Sans/Silkscreen/JetBrains Mono, and the thinking/running overlays.

**What I guessed or did not verify:**
- The browser zoom on this origin is 0.75, so full-page screenshots show the fixed 1920x1080 page in the top left of a larger image. The page itself is 1920x1080; OBS should capture the page at that size.
- The route's counters cover about 336 s and a 5 s sample read 60 FPS. The planned 10 s sample series was interrupted, so the 2-minute statement rests on the cumulative counters, not one clean series.
- The WebM is a CDP screencast without audio; the WAV and browser telemetry are the audio evidence.
- The live route was stopped at step 73, so its final hash is not the route end. The full-run view pair uses the 18-step scenario instead.
- Replay seeking an arbitrary late step of the 1,394-call route replays from the start and would be slow. The replay journal is rebuilt from replayed states, not from the original journal object.
- `talked_to` is still empty. The replay page's direct `?replay=1` URL is required for the slider.
- The frame feed sends every frame; the measured decode is about 2.6 ms per 240x160 PNG, so the fallback to every second frame was not needed.
- Google Fonts requires network access on first load; no font files were downloaded.

**Surprises:**
- The first page showed 9 FPS because the frame queue kept the first due frame and discarded the rest; taking the latest due frame raised it to 60 FPS with 30 drops in 17,404.
- `png_bytes` closed its `BytesIO` when the temporary VFile was garbage-collected; keeping the VFile alive fixed it.
- Port 8765 was already used by the older `spike/live_server.py`, so the live runs used 8770-8772.
- Audio worked on the first click in Chromium: 48 kHz, no underruns, 5.8 ms base + 16 ms output latency.

**Decisions I need from the user:** none. D16, D17 and D18 were applied as confirmed.

**Files changed:**
- Code: `src/pokellmon/liveview.py`, `src/pokellmon/checkpoints.py`, `src/pokellmon/emu.py`, `src/pokellmon/runner.py`, `src/pokellmon/policy.py`.
- Scripts/evidence: `spike/live_run.py`, `spike/live_replay.py`, `spike/live_check.py`, `spike/live_check.txt`, `spike/check_all.py`, `spike/check_results.txt`.
- Docs: `spike/FINDINGS.md`, `docs/agent-log.md`.
- Screenshots/recording are under gitignored `states/live/`: `live_route_shot.png`, `live_route.webm`, `live_replay_shot.png`, `audio_probe.wav`.
- `STATUS.md`, `CLAUDE.md`, `docs/milestones.md`, `docs/situation-spec.md`, `docs/handoff-roadmap.md`, `docs/harness-spec.md`, `docs/step2-memory-and-prompt-plan.md` and the design files were not edited.

**Next, if told to continue:** Step 4, H7 stall detection and planner triggers.

## 2026-11-16: Step 3, H5 runner, replay and memory serialisation

**Status:** done

**What I did:** Added `src/pokellmon/policy.py` (`Policy` with `act`, `plan` and `peek`; AUTO, scripted, replay and exploding policies), `src/pokellmon/runner.py` (the spec-section-1 loop, step log, manifest, budget counters, memory save/load, progress events and live-view hooks), `src/pokellmon/progress.py`, and setup-only state/audio hooks in `Emu`. Extended `WorldMemory`, `Journal` and `Plan` with JSON round trips. Added `spike/runner_check.py` (AUTO, scripted run, replay, memory split/resume, progress units, frame hook), `spike/route_feed.py` (the 1,394-call route through the runner) and wired both into `spike/check_all.py`. A review caught that budget `tokens_in` counted rendered prompts for scripted policies; the counters now count only `policy.is_model` calls and tokens, and a separate `rendered_prompts`/`rendered_prompt_tokens` diagnostic carries the prompt total.

**What I verified:**
- `spike/runner_check.py` prints `H5 runner: PASS` and writes `spike/runner_check.txt`.
- AUTO: one `sign_open` step with `ExplodingPolicy`, `auto=1`, `model_calls=0`, row `dialogue/advance()` returning `ok: advanced dialogue -> free`.
- Scripted run from `route_06_viridian`: 18 rows, 13 auto, 5 model calls needed, 0 model calls made, 0 budget model tokens, 3,091 rendered prompt tokens across 5 rendered prompts, final Viridian City `(25, 39)`, RAM `7eba6ee75c1bafc3...`. Progress covered `new_map`, `map_change`, `new_item` (`OAK'S PARCEL`), `new_journal` and `subgoal_done`; the manifest has the prompt version, commit, seed, start hashes, budget keys and the plan as adopted with no done statuses; 18 events carry the grid, journal and subgoals.
- Replay from the manifest plan: 18 rows, zero mismatches on the compared fields (policy and latency excluded), same final RAM hash.
- Memory: saved at step 6, loaded with a fresh policy cursor, 12 continuation rows, zero mismatches against uninterrupted rows 6 to 17, same final hash. The loaded plan kept its strategy and 3 steps, the hard `have_item` subgoal was done after the full run, and an advisory subgoal saved with `done: true` loaded as `[advisory]` with `done: false`.
- Progress unit cases: `new_map`, `new_badge`, `new_item`, `new_journal`, `battle_result` won and lost, `hp_change`, `level_change`.
- Frame hook: 12,962 calls, one per frame and consecutive, same final RAM hash as the run without the hook.
- `spike/route_feed.py` prints `H5 route: PASS` and writes `spike/route_feed.txt`: 1,394 route rows, 23 metadata rows skipped (one start load, 21 checkpoints, one end marker), 1,371 calls fed, 1,371 runner rows, 594 auto text steps, 649 wait/hold/A calls of which 4 `press_a` ran outside AUTO, 13 executor `face` calls, **192 model calls needed, 0 made, 0 model tokens in and 0 out**, 533,787 rendered prompt tokens across 777 rendered prompts, final Pewter Gym `(6, 6)` level 14 HP 38, RAM `8b6b57c1d727bc10...` identical to the recorded route's end hash.
- `spike/check_all.py --full` on 2026-11-16 at 02:45: `commit: 3e22a2e`, `tree: 4d9642bee0a8ebf53710697616bcf62a9dca8a64`, `code_clean: True`, every check PASS including `runner_check: PASS H5 runner: PASS`, `route_feed: PASS model calls needed 192 model calls made 0 model tokens in/out 0 0` and `route_replay` with map, position, flags, level, HP and RAM all True, `summary: PASS`.
- Git checks before each commit: `git ls-files | grep -E '\.(gba|sav|state)$|^(rom|states|scratch)/'` printed nothing; `git diff --check` printed nothing.

**What I guessed or did not verify:**
- `talked_to` is saved and loaded but still has no producer, so it stays empty.
- The battle win/loss label is a heuristic from party HP and a move to a Pokémon Center map, not a battle-result flag.
- Memory continuation uses a scripted policy cursor. A real model's sampling state is not serialised; Step 6 owns that.
- `Navigator` still has no seen-tile check; model `walk_to` targets will be checked by the H4 validator before execution.
- The route's 192 model calls are a floor from a walkthrough route; a model under fog of war will need more. Budget caps are placeholders until the Step 6 pilot.
- Run logs, manifests, events and memory files live under `states/runner_check/` (gitignored) and are not committed.
- The frame hook adds one Python call per frame; its wall-clock cost was not measured.
- The step log stores the rendered prompt only when `store_prompts` is on; the route feed turns it off.

**Surprises:**
- The review caught the token-accounting error: scripted prompt sizes were being added to the budget. The corrected summary separates 0 model tokens from 533,787 rendered prompt tokens across 777 rendered prompts (192 of them model decisions).
- The route feed reproduced the recorded end RAM hash exactly while AUTO replaced 594 text advances.
- The memory continuation matched on every compared field, including `progress` and `obs_hash`. That required snapshotting the plan at adoption, because the manifest had been recording final subgoal statuses.
- The route's 4 `press_a` calls in free movement are raw executor calls, not AUTO; AUTO covers 517 advances and 77 presses.

**Decisions I need from the user:** none.

**Files changed:**
- Code: `src/pokellmon/policy.py`, `src/pokellmon/runner.py`, `src/pokellmon/progress.py`, `src/pokellmon/emu.py`, `src/pokellmon/world.py`, `src/pokellmon/journal.py`, `src/pokellmon/plan.py`.
- Checks/evidence: `spike/runner_check.py`, `spike/runner_check.txt`, `spike/route_feed.py`, `spike/route_feed.txt`, `spike/check_all.py`, `spike/check_results.txt`.
- Docs: `spike/FINDINGS.md`, `docs/agent-log.md`.
- `STATUS.md`, `CLAUDE.md`, `docs/milestones.md`, `docs/situation-spec.md`, `docs/handoff-roadmap.md`, `docs/harness-spec.md`, `docs/step2-memory-and-prompt-plan.md` and the other untracked handoffs were not edited.

**Next, if told to continue:** Step 3b, live view with audio, panels, replay mode and 1x pacing.

## 2026-11-16: Step 2b, plan schema v2 with strategy and advisory subgoals

**Status:** done

**What I did:** Added a planner-owned `strategy` paragraph capped at 400 characters, raised plan steps to 1 to 10 while keeping subgoals at 1 to 5, and allowed `check: "advisory"` for intentions the harness cannot verify. Advisory subgoals render as `[advisory]`, are forced to not-done on every refresh and never appear in the newly-done list, so they cannot trigger a `subgoal done` replan. The seven hard checks remain the scoreboard; no route, starter, team or move checks were added. Rewrote the planner system text with the specificity rule (prefer names from KNOWN, TEXT READ, the current location, party or bag; never invent a name; generic action plus `reach_new_map()` otherwise). Bumped `prompt_version` to `0.3-provisional`. Updated `spike/prompt_check.py` with a specific post-parcel plan, an advisory plan, a 10-step accepted case, an 11-step rejected case and the new token and malformed-output tables. D3 stays parked.

**What I verified:**
- `spike/prompt_check.py` prints `H4 prompts: PASS` and writes `spike/prompt_samples.txt` (67,251 chars) with the token table, the check tables and 22 prompts (10 executor, 10 planner, the specific post-parcel plan and the advisory plan).
- Executor token counts per block (characters/4), plan arm, all under the existing caps (`system` 400, `goal` 250, `situation` 300, `local_map` 500, `known` 150, `journal` 300, `recent` 250, total 2,150):

  | State | system | goal | situation | map | known | journal | recent | total |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | `route_00_bedroom` | 252 | 91 | 24 | 158 | 16 | 3 | 37 | 588 |
  | `route_06_viridian` | 252 | 91 | 36 | 158 | 19 | 3 | 37 | 602 |
  | `debug_grind5` | 252 | 91 | 46 | 155 | 16 | 3 | 37 | 605 |
  | `debug_after_brock` | 252 | 91 | 49 | 151 | 14 | 3 | 37 | 604 |
  | `wild_menu` | 236 | 91 | 46 | 156 | 14 | 3 | 37 | 588 |
  | `battle_moves` | 196 | 91 | 47 | 172 | 14 | 3 | 37 | 566 |
  | `battle_text` | 195 | 91 | 45 | 172 | 14 | 12 | 37 | 572 |
  | `sign_open` | 195 | 91 | 24 | 174 | 15 | 17 | 37 | 559 |
  | `dialogue_yesno` | 197 | 91 | 35 | 152 | 14 | 19 | 37 | 550 |
  | `menu_start` | 187 | 91 | 165 | 156 | 18 | 3 | 37 | 662 |

  The planner system block is 361 tokens; planner totals are 558 to 683. The goal block is 91 tokens with the sample strategy (32 tokens of it).
- Specific post-parcel plan: `have_item("OAK'S PARCEL")` and the delivery check `talked_to("PROF. OAK")` with a 64-character strategy and four steps. On `lab_parcel_received` the rendered prompt shows `[done] Get OAK'S PARCEL`, `[open] Deliver it to PROF. OAK` and the strategy paragraph; the goal block is 84 tokens, total 563. The plan is accepted by the validator with `Pallet Town` and `Viridian City` as named places.
- Advisory plan: on `debug_brock_done` the rendered prompt shows `[advisory] Catch a Pidgey` and `[done] Earn a badge`. `Plan.refresh` returns only the hard badge subgoal as newly done, the advisory subgoal stays not-done, a second refresh returns nothing, and `check_subgoal` returns false for the advisory check.
- Step limits: a 10-step plan is accepted and all ten numbered steps appear in the rendered prompt; an 11-step plan returns `error: plan must have 1 to 10 entries, got 11`.
- Malformed executor replies: 19 cases, unchanged from Step 2 and still matching every expected `error: ...` string.
- Malformed planner replies: 20 cases, each matching its expected string:
  - not JSON: `error: planner reply is not valid JSON (expected an object with strategy, subgoals and plan)`
  - not an object: `error: planner reply must be a JSON object with strategy, subgoals and plan`
  - unknown top key: `error: planner reply has unknown key 'note'; allowed keys are strategy, subgoals, plan`
  - missing strategy: `error: planner reply is missing 'strategy'`
  - strategy not text: `error: planner reply strategy must be a non-empty string`
  - strategy too long: `error: planner reply strategy must be at most 400 characters, got 500`
  - missing subgoals: `error: planner reply is missing 'subgoals'`
  - missing plan: `error: planner reply is missing 'plan'`
  - empty subgoals: `error: subgoals must have 1 to 5 entries, got 0`
  - too many subgoals: `error: subgoals must have 1 to 5 entries, got 6`
  - unknown check: `error: subgoal 1 check 'note' is not one of the allowed checks: reach_map, reach_new_map, have_item, badge_count, talked_to, party_hp_full, battle_won, advisory`
  - note key in subgoal: `error: subgoal 1 has unknown key 'note'; allowed keys are text, check, arg`
  - missing arg: `error: subgoal 1 check have_item needs arg (item name)`
  - bad arg type: `error: subgoal 1 check badge_count arg must be an integer, got 'two'`
  - extra arg: `error: subgoal 1 check party_hp_full takes no arg, got 'now'`
  - advisory with arg: `error: subgoal 1 check advisory takes no arg, got 'now'`
  - unnamed `reach_map`: `error: subgoal 1 check reach_map names 'Viridian City', but no in-game source has named it; use reach_new_map`
  - empty plan: `error: plan must have 1 to 10 entries, got 0`
  - eleven steps: `error: plan must have 1 to 10 entries, got 11`
  - bad plan step: `error: plan step 1 must be a non-empty string`
- Subgoal predicates on real states: named start map true, start map not new false, empty party not full, no badge false, no potion false, met and unmet `talked_to`, one battle won, advisory never done, a new map reached from the `maps_at_plan` baseline, `badge_count(1)` true on `debug_brock_done`, held item `TEACHY TV` true there, `party_hp_full` true on `debug_after_brock` and false on the battle-worn `debug_brock_done` party (35/40).
- `spike/observation_check.py` prints `H3 observation: PASS` at `0.3-provisional`; `spike/observation_samples.txt` totals are 492 to 604 and every block is under its cap. Its samples pass an empty plan, so the strategy block says `- none yet`.
- `spike/check_all.py --full` on 2026-11-16 at 02:06: `commit: 6b90ea5`, `tree: 98578317aa094f9e4875c7f4ce7ee856b0465f55`, `code_clean: True`, every check PASS including `prompt_check: PASS  H4 prompts: PASS` and `route_replay: checks: {'map': True, 'position': True, 'flags': True, 'level': True, 'hp': True, 'ram': True}`, `summary: PASS`.
- Git checks before the commit: `git ls-files | grep -E '\.(gba|sav|state)$|^(rom|states|scratch)/'` printed nothing; `git diff --check` printed nothing. Commit `6b90ea5` contains only code, checks, `spike/FINDINGS.md` and the two generated sample files.

**What I guessed or did not verify:**
- The strategy is not verified by the harness and the specificity rule is a prompt rule, not a validator. A planner can still name something the game has not surfaced without an error; only `reach_map` names are checked against `named_places()`.
- `talked_to` and `battle_won` still have no producer until Step 3. `reach_map`/`reach_new_map` stickiness and persisting plan statuses are still runner work.
- No model has seen the new planner text. The 361-token system block is close to the 400 cap; the check asserts the final sentence is present, so a future addition that overflows will fail the check rather than silently truncating.
- A strategy near 400 characters plus ten long steps can reach the 250-token goal-block cap and drop trailing lines. The 10-step test uses short steps and all ten render.
- The specific post-parcel plan is tested on `lab_parcel_received`, a local gitignored state created in Step 1. `check_all` depends on that state being present.
- The no-plan arm stays parked, so there is still only one prompt arm.
- Token counts are characters/4 and exclude chat-template and tokenizer overhead.

**Surprises:**
- `lab_parcel_received` is in Oak's lab, not the Mart. The first version of the specific plan had a `reach_map("Pallet Town")` subgoal that was already open while standing in the lab; it was removed, leaving the parcel and delivery checks as the coherent pair.
- The planner system block grew from 240 to 361 tokens after adding the strategy shape, the specificity rule and the advisory rule. It fits, but with little headroom.
- `Plan.refresh` now returns newly-done hard subgoals. That is the interface Step 4 needs for `subgoal done`, and the advisory test proves an advisory subgoal cannot appear in it.

**Decisions I need from the user:** none. D14 and D15 were applied as written in the roadmap; no route, starter, team or move checks were added.

**Files changed:**
- Code: `src/pokellmon/plan.py`, `src/pokellmon/prompts.py`, `src/pokellmon/output.py`, `src/pokellmon/observation.py`.
- Checks/evidence: `spike/prompt_check.py`, `spike/prompt_samples.txt`, `spike/observation_check.py`, `spike/observation_samples.txt`, `spike/check_results.txt`.
- Docs: `spike/FINDINGS.md`, `docs/agent-log.md`.
- `STATUS.md`, `CLAUDE.md`, `docs/milestones.md`, `docs/situation-spec.md`, `docs/handoff-roadmap.md`, `docs/harness-spec.md`, `docs/step2-memory-and-prompt-plan.md` and the other untracked handoffs were not edited.

**Next, if told to continue:** Step 3, H5 runner, memory save and load, replay and budget counters.

## 2026-11-16: Step 2, H4 plans, prompts and output parsing

**Status:** done

**What I did:** Added `src/pokellmon/plan.py` (the `Subgoal` and `Plan` structures, `CheckContext`, the seven-check menu, the D2 named-place rule, plan JSON shape). Added `src/pokellmon/prompts.py` with the real executor and planner system text, `prompt_version 0.2-provisional` and a tool schema built from the tools offered in the current situation. Added `src/pokellmon/output.py` to parse and validate one tool call per step and to validate the planner JSON. Filled the system block in `Observation`, added plan/subgoal status rendering and a planner prompt renderer. Added `spike/prompt_check.py` and wired it into `spike/check_all.py`. D3 was parked by the user after the step was dispatched, so only the plan arm exists; there is no no-plan prompt or token row.

**What I verified:**
- `spike/prompt_check.py` prints `H4 prompts: PASS`, writes `spike/prompt_samples.txt` (52,703 chars) with the token table, the full check tables and 20 prompts (10 executor, 10 planner).
- Executor token counts per block (characters/4), all under the existing caps (`system` 400, `goal` 250, `situation` 300, `local_map` 500, `known` 150, `journal` 300, `recent` 250, total 2,150):

  | State | system | goal | situation | map | known | journal | recent | total |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | `route_00_bedroom` | 241 | 59 | 24 | 158 | 16 | 3 | 37 | 544 |
  | `route_06_viridian` | 241 | 59 | 36 | 158 | 19 | 3 | 37 | 558 |
  | `debug_grind5` | 241 | 59 | 46 | 155 | 16 | 3 | 37 | 561 |
  | `debug_after_brock` | 241 | 59 | 49 | 151 | 14 | 3 | 37 | 560 |
  | `wild_menu` | 224 | 59 | 46 | 156 | 14 | 3 | 37 | 544 |
  | `battle_moves` | 185 | 59 | 47 | 172 | 14 | 3 | 37 | 522 |
  | `battle_text` | 184 | 59 | 45 | 172 | 14 | 12 | 37 | 528 |
  | `sign_open` | 184 | 59 | 24 | 174 | 15 | 17 | 37 | 515 |
  | `dialogue_yesno` | 185 | 59 | 35 | 152 | 14 | 19 | 37 | 506 |
  | `menu_start` | 176 | 59 | 165 | 156 | 18 | 3 | 37 | 618 |

  Planner totals are 404 to 529. No block and no total is over its cap.
- Tool schema: every tool in `TOOL_SPECS` resolves to `Navigator` or `Tools`; parameter and required counts match the callables (10 of 10); every offered tool has a spec; `Tools` and `Navigator` have no `note` method.
- Malformed executor replies: 19 cases, each returning the expected `error: ...` string, including `error: unknown tool 'note'; offered now: walk_to, walk_to_map, interact, face`, `error: run is not offered in situation 'free'; offered now: walk_to, walk_to_map, interact, face`, `error: walk_to target (19, 0) has not been seen`, `error: more than one tool call; reply with exactly one`, `error: unexpected text after the tool call: 'please'`, `error: walk_to expects 2 arguments (x, y), got 1` and `error: walk_to argument 2 (y) must be an integer, got '30'`.
- Malformed planner replies: 14 cases, each returning the expected string, including `error: planner reply is not valid JSON (expected an object with subgoals and plan)`, `error: subgoal 1 check 'note' is not in the menu: reach_map, reach_new_map, have_item, badge_count, talked_to, party_hp_full, battle_won`, `error: subgoal 1 check have_item needs arg (item name)`, `error: subgoal 1 check badge_count arg must be an integer, got 'two'` and `error: subgoal 1 check reach_map names 'Viridian City', but no in-game source has named it; use reach_new_map` (D2). The exact rows are in `spike/prompt_samples.txt`.
- Subgoal predicates on real states: named start map true, start map not new false, empty party not full, no badge false, no potion false, met and unmet `talked_to`, one battle won true, a new map reached from the `maps_at_plan` baseline, `badge_count(1)` true on `debug_brock_done`, held item `TEACHY TV` true there, `party_hp_full` true on `debug_after_brock` and false on the battle-worn `debug_brock_done` party (35/40).
- `spike/observation_check.py` prints `H3 observation: PASS` at `0.2-provisional`; `spike/observation_samples.txt` totals are 506 to 618 and every block is under its cap.
- `spike/check_all.py --full` on 2026-11-16 at 00:01: `commit: 02bf54c`, `tree: 22bd3dfd4c85bf388e2f78832c59dc6c79f012b9`, `code_clean: True`, every check PASS including `prompt_check: PASS  H4 prompts: PASS` and `route_replay: checks: {'map': True, 'position': True, 'flags': True, 'level': True, 'hp': True, 'ram': True}`, `summary: PASS`. `spike/check_results.txt` records that run.
- Git checks before the commit: `git ls-files | grep -E '\.(gba|sav|state)$|^(rom|states|scratch)/'` printed nothing; `git diff --check` printed nothing. Commit `02bf54c` contains only code, checks, `spike/FINDINGS.md` and the two generated sample files.

**What I guessed or did not verify:**
- `talked_to` and `battle_won` are interfaces only. No harness producer fills the talked-to set or the win counter until Step 3; the predicates were tested with injected values.
- `reach_map` and `reach_new_map` are evaluated per step; sticky "reached" statuses and persisting plan status between steps belong to the runner (Step 3). `Plan.maps_at_plan` must be set when a plan is adopted; the planner validator does not set it because the planner sees no map.
- `named_places()` sees visited map names and map names in journal text. A place label the game displays on entry is covered by "visited"; a name shown in a menu or on a page that was never journalled is not.
- The parser accepts bare and unquoted strings (`walk_to_map(Route 1)`) and an omitted `use_item` target. Fenced code blocks are not stripped; they are rejected as malformed. A reply with several faults reports the first in reading order.
- No model has seen these prompts yet. Token counts are characters/4 and exclude any chat template or tokenizer overhead; a 4B's JSON and tool-call compliance is untested until the Step 6 pilot.
- The no-plan arm from D3 is not built, by the user's later instruction. `docs/milestones.md` and `docs/situation-spec.md` still mention a plan ablation; the user owns those files.
- `menu`, `party_menu` and `bag_menu` offer no tools, so any call in those situations is rejected; whether the runner ever sends those states to the model is a Step 3/H5 decision.
- The planner prompts in `spike/prompt_samples.txt` use one sample plan with generic wording; they are not a planner quality test.
- The system block is 176 to 241 tokens with the widest current tool set. A later tool set that overflows 400 would silently drop schema lines, but `prompt_check` asserts every offered signature is present, so it would fail loudly.

**Surprises:**
- `debug_after_brock` has zero badges while `debug_brock_done` has badge 1; the badge predicate test failed on the first state and was moved to `debug_brock_done`. The names are easy to confuse.
- The full check passed on the first run after the version bump, including the 1,394-call route replay.
- The no-plan variant was implemented and then removed when the user parked D3; no trace of it remains in the code.

**Decisions I need from the user:** none.

**Files changed:**
- Code: `src/pokellmon/plan.py`, `src/pokellmon/prompts.py`, `src/pokellmon/output.py`, `src/pokellmon/observation.py`.
- Checks/evidence: `spike/prompt_check.py`, `spike/prompt_samples.txt`, `spike/observation_check.py`, `spike/observation_samples.txt`, `spike/check_all.py`, `spike/check_results.txt`.
- Docs: `spike/FINDINGS.md`, `docs/agent-log.md`.
- `STATUS.md`, `CLAUDE.md`, `docs/milestones.md`, `docs/situation-spec.md` and the untracked handoffs were not edited.

**Next, if told to continue:** Step 3, H5 runner, memory save and load, replay and budget counters.

## 2026-11-15: Observation Step 1, journal, text validity, nickname and PP Ups

**Status:** done

**What I did:** Removed the journal's “resolved” detection and pinned the two most recent frozen instruction entries from any map into the top five. `Journal.add()` now accepts only valid message-box pages (`dialogue`, `choice`, `battle`); menu pages and pages with undecodable characters are rejected. `read_state()` now exposes `text_valid`, and `text.py` has `decode_page()` for it. Party lines render `NICK (SPECIES)` when the nickname differs from the species. `parse_mon()` reads the growth substruct's `ppBonuses` byte and `pp_with_bonus()` applies pret's PP Up formula; battle max PP uses the matching party mon's bonuses. The instruction regex is frozen with a no-event-specific-words comment. `check_all.py` now refuses to run with dirty `src/`/`spike/` and records the tested commit and tree. Field-retrieval pins use the same field/battle filter as the result.

**What I verified:**
- `spike/journal_check.py` prints `H2 journal: PASS`. It adds entries 0-10 for the sign, old man pages 1/2, Mart clerk, parcel pages 1/2, item pickup, Oak's “must be talented” page, delivery offer, delivery thanks and battle text. `reject menu: True situation=menu`; `reject undecodable: True valid=False text='TYPE/...NORMAL'`.
- At step 6 the parcel instruction is position 1 of 5 in Route 1 (`tokens=44`), Pallet Town (`tokens=48`) and Oak's lab after parcel received (`tokens=44`). At the delivery offer (`tokens=50`) and delivery thanks (`tokens=51`), `must be talented` is position 1 and the parcel instruction position 2. Both are in the top five through the delivery text.
- `battle pin filter: True  indices=[0]`: a newer battle instruction is excluded from field pins, so it cannot consume one of the two field instruction slots.
- `spike/text_check.py` prints `T5 text: PASS` with `valid=True` for sign, old man pages, Mart, parcel pages and battle text. The move-list page prints `menu True situation=battle_moves valid=False text='TYPE/\nÉÀ\nÈÈ\nÇÒÓÔNORMAL'`.
- `spike/observation_check.py` prints `H3 observation: PASS` and `nickname label: True  AAAAAAAAAA (BULBASAUR) Lv6 HP 23/23 | TACKLE 35/35 | GROWL 40/40`. Screenshot `states/nickname_wild_menu.png` shows `AAAAAAAAAA` in the battle HUD; the route starter's nickname equals `BULBASAUR`, so it renders as `BULBASAUR`.
- PP Ups: `pp ups: True  [('TACKLE', 3, 56), ('GROWL', 1, 48)]  formula=56`; baseline `pp ups baseline: True  [('TACKLE', 0, 35), ('GROWL', 0, 40), ('LEECH SEED', 0, 10), ('VINE WHIP', 0, 10)]`.
- `spike/observation_check.py` still keeps all 10 prompts under the caps: totals 288-412 tokens, every block under its cap; `spike/observation_samples.txt` is 14,102 chars.
- `spike/check_all.py --full` prints `commit: f6e1420`, `tree: ac1449c5fbc949caa803add372c5f56428e85894`, `code_clean: True`, every check PASS, `route_replay: checks: {'map': True, 'position': True, 'flags': True, 'level': True, 'hp': True, 'ram': True}` and `summary: PASS`; `spike/check_results.txt` records that run.
- Screenshots: `states/route_1_parcel.png`, `states/pallet_parcel.png`, `states/lab_parcel_received_120.png`, `states/lab_must_talented.png`, `states/lab_delivery_offer.png`, `states/lab_delivery_thanks.png`, `states/text_parcel_item.png`.

**What I guessed or did not verify:**
- PP Ups are verified with a synthetic box (TACKLE 3 PP Ups, GROWL 1 PP Up), not a real save with PP Ups. The formula is pret `CalculatePPWithBonus`; a recorded PP-Up save is still missing.
- “Message box” means the situations `dialogue`, `choice` and `battle`. Battle messages are still stored, but field retrieval excludes them. If the intended rule is field message boxes only, `battle` should be removed from `MESSAGE_BOX_SITUATIONS`.
- The new journal test states (`route_1_parcel`, `pallet_parcel`, `lab_parcel_received`, `lab_must_talented`, `lab_delivery_offer`, `lab_delivery_thanks`, `text_parcel_item`) are local, gitignored states captured with buttons from `route_07_mart_parcel`; `check_all` depends on them being present.
- Pinned instructions can appear above a higher-scoring current-map entry; the result is not a pure score order.
- A `\l` scroll page is not separately cropped; `decode_page()` treats `0xFC` as a newline and marks only unknown glyph/control bytes invalid.
- The instruction vocabulary is frozen as `need|must|have to|deliver|take this|take it|bring|can't`; `take it` was already in the list from the earlier decision and was not added for this event.

**Surprises:**
- The move-list menu is both a menu page and undecodable (`TYPE/...NORMAL`), so either filter would drop it; the battle menu text is also invalid.
- Oak's delivery text never says “parcel”: he says “What's that? You have something for me?” and “I had it on order. Thank you!” The parcel instruction remains pinned through both.
- The first `check_all` dirty check misread the porcelain path because `git()` strips the leading space; fixed in `7fc84c7`.
- The full check run cited `f6e1420` (the field-only pin fix); `339e7d3` (Step 1 fixes), `7fc84c7` (check_all parser fix) and `c243a58` (first evidence record) are ancestors, and the results record the exact tested tree.

**Decisions I need from the user:** none.

**Files changed:**
- Code: `src/pokellmon/journal.py`, `src/pokellmon/observation.py`, `src/pokellmon/state.py`, `src/pokellmon/text.py`.
- Checks: `spike/journal_check.py`, `spike/observation_check.py`, `spike/text_check.py`, `spike/check_all.py`.
- Evidence/docs: `spike/check_results.txt`, `spike/observation_samples.txt`, `spike/FINDINGS.md`, `docs/agent-log.md`.
- States/screenshots are under gitignored `states/`.

**Next, if told to continue:** do not start H4, H5 or T4 without a new handoff.

## 2026-11-15: Observation Part 4, check_all

**Status:** done

**What I did:** Added `spike/check_all.py` to run the nav, tool, eval, determinism, text, world, journal, observation and route-breakdown checks and write `spike/check_results.txt`. It skips the continuous route replay unless `--full` is passed, and runs `spike/make_fixtures.py` as a non-strict setup step only if the tool fixtures are missing. The individual checks use `Emu(strict=True)`.

**What I verified:**
- `spike/check_all.py --full` prints `summary: PASS` and writes `spike/check_results.txt`.
- The file records: `nav_check PASS` (T3 gate, 11 checks); `tool_check PASS` (18 checks, no False); `eval_battle PASS` (legal 5/5, agreement 3/5); `determinism PASS` (frames 29909 and 12717, identical True); `text_check PASS`; `world_check PASS`; `journal_check PASS`; `observation_check PASS`; `route_breakdown PASS` (rows 1394); `route_replay PASS` with map/position/flags/level/HP/RAM all True; `summary: PASS`.
- Timestamp `2026-11-15T21:50:34`, commit `8bb2177`, Python 3.15.0, `full: True`.

**What I guessed or did not verify:**
- The default `check_all` (without `--full`) skips the route replay and writes `route_replay: SKIP`; the full run above includes it.
- The check parser treats each script's pass marker and exit code as the result; the scripts themselves do the strict-mode enforcement.
- The results file cites the commit that was checked (`8bb2177`); the check_all script and results file are committed after that cited commit.
- The full check took several minutes; the route replay is the long part. No separate timing breakdown was recorded.

**Surprises:**
- All checks passed on the first full run, including the replay's RAM hash.
- The route replay confirms the 1,394-call log still replays after the visible-page, NPC, journal and observation changes.

**Decisions I need from the user:** none.

**Files changed:**
- Scripts: `spike/check_all.py`, `spike/check_results.txt`.
- Docs: `spike/FINDINGS.md`, `docs/agent-log.md`.
- `docs/milestones.md` and `docs/situation-spec.md` remain user-modified and uncommitted; `STATUS.md` was not edited.

**Next, if told to continue:** do not start H4, H5 or T4 without a new handoff.

## 2026-11-15: Observation Part 3, H3 observation renderer

**Status:** done

**What I did:** Added `src/pokellmon/observation.py` with the `Observation` dataclass and text renderer, the spec block caps, `prompt_version 0.1-provisional`, enemy HP percentage formatting and field-only journal retrieval for non-battle states. Added `spike/observation_check.py`; it writes `spike/observation_samples.txt` with the 10 rendered prompts.

**What I verified:**
- `spike/observation_check.py` prints `H3 observation: PASS` and the per-block/total table for 10 states: bedroom, Viridian navigation, forest, gym, battle menu, move list, battle text, sign dialogue, yes/no choice and menu.
- Totals are 288, 302, 306, 304, 311, 317, 315, 305, 295 and 419 estimated tokens; all are under the 2,150 total. Block ranges: system 7, goal 21, situation 28-165, local map 151-174, known 14-19, journal 3-19, recent 37; no block exceeds its cap.
- `spike/observation_samples.txt` contains all 10 prompts (14,167 chars) with block token counts.
- `wild_menu` renders `Enemy: PIDGEY Lv3 HP 100%` and no enemy move; party moves/PP are the player's own.
- `sign_open` renders only the visible sign page; `route_00_bedroom` shows `unvisited exit` for the stair warp.
- Strict checks: T3 gate PASS, `tool_check` PASS, `eval_battle` 5/5 legal and 3/5 agreement, `text_check` PASS, `world_check` PASS, `journal_check` PASS, determinism hashes unchanged (29909 and 12717).

**What I guessed or did not verify:**
- Subgoals and plan are placeholders until H4; recent steps and failures are caller-supplied and not wired into a runner.
- The system/tool-schema block is only the version line; the full system text and tool schema belong to the runner/H4. The 400-token system cap is reserved but unused.
- Token estimates are characters/4; the real tokenizer is not approved.
- Exit destination names come from visited maps; names learned only from on-screen text are not merged into the observation yet.
- The `menu_start` sample uses the fixture save; the other nine use normal/route states.

**Surprises:**
- All 10 prompts are far under the 2,150 cap (288-419); the local map is the largest block at 151-174 tokens.
- The fixture menu state has the largest situation block (165) because of its six level-100 party members and items.
- Enemy HP percentage and hidden enemy moves fit the existing `read_state()` battle data with no new RAM reads.

**Decisions I need from the user:** none.

**Files changed:**
- Code: `src/pokellmon/observation.py`, `src/pokellmon/world.py` (unvisited-exit label).
- Scripts: `spike/observation_check.py`, `spike/observation_samples.txt`.
- Docs: `spike/FINDINGS.md`, `docs/agent-log.md`.
- `docs/milestones.md` and `docs/situation-spec.md` remain user-modified and uncommitted; `STATUS.md` was not edited.

**Next, if told to continue:** Part 4, `spike/check_all.py`.

## 2026-11-15: Observation Part 2, H2 journal and retrieval

**Status:** done

**What I did:** Added `src/pokellmon/journal.py` with page-level entries, in-place updates while a page is still printing, exact-text dedupe, deterministic retrieval and the unresolved rule. Added `spike/journal_check.py`. Extended `read_state()` to label a sign (`text_source="sign"`) by checking the player's facing tile against the map sign list. Added the parcel page-2 state to `spike/text_check.py`.

**What I verified:**
- `spike/journal_check.py` prints `H2 journal: PASS` and these entries: sign `Pallet Town` p1, old man `Viridian City` p1/p2, Mart clerk `map 5,3` p1, parcel request p1/p2, item received p1, battle `Oak's lab` p1.
- Sign source is `sign`; field dialogue is `field`; battle text is `battle`.
- Old man retrieval: `This is private property!` score 4.00 first, page 1 score 3.91 next.
- Mart clerk retrieval: `Hey!\nYou came from PALLET TOWN?` score 4.00 first on its own.
- Parcel retrieval: page 2 `...take it to him?` score 6.00 first; page 1 and the clerk follow.
- Item received: `...put the OAK'S PARCEL...` added; the parcel instruction falls to 3.91 after the completion word, and the item is first at 4.00.
- Battle field retrieval excludes `battle` entries; every retrieval called twice is identical; top-5 token estimates are 28-44, under 300; adding `text_parcel` again leaves 8 entries.
- `spike/text_check.py` prints `parcel2 page=2 ... 'His order came in.\nCan I get you to take it to him?'` and keeps page 1 free of the order text.
- Strict checks: T3 gate PASS, `tool_check` PASS, `eval_battle` 5/5 legal and 3/5 agreement, `text_check` PASS, `world_check` PASS, determinism hashes unchanged (29909 and 12717).

**What I guessed or did not verify:**
- "Unresolved" is my definition: an instruction entry with no later same-map entry containing `received`, `got`, `delivered`, `done`, `took`, `put the`, or `obtained`.
- I added `take it` to the spec's instruction pattern because the clerk says "take it to him"; the rest of the pattern list is unchanged.
- Token estimates use characters/4 until a tokenizer is approved.
- The journal deduplicates exact page text. A page still printing updates the last entry in place; two different boxes with identical text collapse to one entry.
- The sign source is inferred from the facing tile; a sign read from a distance would be labelled `field`.

**Surprises:**
- The parcel instruction is on page 2, not page 1; page 1 is only "You know PROF. OAK, right?".
- The item completion text is "put the OAK'S PARCEL in the KEY ITEMS POCKET", so `put the` had to be a completion word; `received` alone was not enough.
- Retrieval on the parcel page 2 scores 6.00 (current map +3, instruction +2, recency +1) and drops after the item entry.

**Decisions I need from the user:** none.

**Files changed:**
- Code: `src/pokellmon/journal.py`, `src/pokellmon/state.py`.
- Scripts: `spike/journal_check.py`, `spike/text_check.py`.
- Docs: `spike/FINDINGS.md`, `docs/agent-log.md`.
- Evidence screenshots under `states/` (gitignored); `docs/milestones.md` and `docs/situation-spec.md` remain user-modified and uncommitted; `STATUS.md` was not edited.

**Next, if told to continue:** Part 3, H3 observation.

## 2026-11-15: Observation Part 1, visible text, live NPCs and route breakdown

**Status:** done

**What I did:** Added visible-page extraction from the message printer (`sTextPrinters[0]`, `0x02020034`; pret `src/text_printer.c`), so `read_state()` now returns `text_page` and only the page on screen. Added active object events from `gObjectEvents` to `read_state()` and made `WorldMemory.update()` rebuild dynamic NPC positions every update. Added `spike/route_breakdown.py` and the breakdown table in `spike/FINDINGS.md`.

**What I verified:**
- 1a: `spike/text_check.py` passes and prints `oldman page=1 ... 'I absolutely forbid you from\ngoing through here!'`, `oldman2 page=2 ... 'This is private property!'`, and `parcel page=1 ... 'You know PROF. OAK, right?'` (no `His order came in`). Screenshots: `states/text_oldman.png`, `text_oldman2.png`, `text_parcel.png`.
- 1b: `spike/world_check.py` passes and prints `npc oldman True dynamic=[(20, 12), (21, 11)]`, `npc signlady True dynamic=[(12, 2)]`, `npc gymnpcs True dynamic=[(5, 8), (6, 5), (7, 12)]`. Screenshots: `states/world_oldman.png`, `world_signlady.png`, `world_gymnpcs.png`. The old man is at `(21,11)` while `maps.py` only has the static `(21,6)`, so the position comes from `gObjectEvents`.
- 1c: `spike/route_breakdown.py` on the 1,394-row log: dialogue text 673 (48.3%), free movement 418 (30.0%), battle text 211 (15.1%), battle menu 90 (6.5%), choice 2 (0.1%); model decisions 192 (13.8%), auto/raw text and waits 1,166 (83.6%), executor `face` 13 (0.9%), metadata 23 (1.6%). Model decisions by tool: `fight` 88, `walk_to_map` 65, `walk_to` 24, `interact` 13, `choose` 2. Raw waits/holds: `wait` 290 + `hold_step` 278 = 568 (40.7%). Grind+heal 1,089: navigation to grass 621 (57.0%), fights 270 (24.8%), heal trips 198 (18.2%), runs 0.
- Strict checks: T3 gate PASS, `tool_check.py` PASS, `eval_battle.py` 5/5 legal and 3/5 agreement, `text_check` PASS, `world_check` PASS, determinism hashes unchanged (frames 29909 and 12717).

**What I guessed or did not verify:**
- `sTextPrinters[0]` at `0x02020034` is a static symbol; the address was located by scanning EWRAM for a printer whose `currentChar` points into the text buffers. The temp printer is immediately before it at `0x02020034 - 0x24`. It is pret-backed but not a BPRE.ld symbol.
- Page selection uses the printer state: when state is 2 and the current page is empty at a page break, the previous page is returned. This is verified on the old man and parcel states; `\l` scroll pages are not separately cropped.
- Dynamic NPCs are rebuilt from `gObjectEvents` every `update`; the three states prove current RAM positions, but no NPC was observed changing position across a step in these samples (the sign lady only turns; the old man was static in the captured state).
- The model-decision classification is my mapping: `face` is treated as executor and `choose` as a model decision. The spec could classify `face` as a model tool; the raw/auto share would then move by 13 calls.
- The route breakdown's "situation when issued" uses the previous row's situation; metadata calls are counted in the situation totals but separately in the class split.

**Surprises:**
- 83.6% of the continuous route calls are auto text/waits, and 40.7% are raw `wait`/`hold_step`; only 192 calls are model decisions.
- The message printer advances past a page break before the screen clears; state 2 was needed to keep page 1 visible in the decoder.
- The old man's live position `(21,11)` is absent from the static map table; reading object events fixed the render and confirmed why the static-only render missed him.

**Decisions I need from the user:** none.

**Files changed:**
- Code: `src/pokellmon/text.py`, `src/pokellmon/state.py`, `src/pokellmon/world.py`.
- Scripts: `spike/text_check.py`, `spike/world_check.py`, `spike/route_breakdown.py`.
- Docs: `spike/FINDINGS.md`, `docs/agent-log.md`.
- Screenshots under `states/` (gitignored); `docs/milestones.md` and `docs/situation-spec.md` remain user-modified and uncommitted; `STATUS.md` was not edited.

**Next, if told to continue:** Part 2, H2 journal and retrieval.

## 2026-11-15: Part 3, H1 world memory

**Status:** done

**What I did:** Added terrain and sign data to `spike/gen_maps.py` and `src/pokellmon/maps.py` (walkable, blocked, tall grass, water, ice, door/warp), added `src/pokellmon/world.py` with per-map seen tiles, seen objects/signs, exits, percent seen, frontier and a 15x10 ASCII render, and added an optional `Navigator(emu, world)` check that rejects unseen `walk_to` targets without changing path planning. Added `spike/world_check.py`.

**What I verified:**
- `spike/world_check.py` prints `H1 world: PASS` on five states: bedroom, Pallet Town, Viridian City edge, Viridian Forest (`debug_grind5`) and Pewter Gym (`debug_after_brock`).
- The render has 10 rows of 15 tiles, with the player `P` at column 7/row 4; the bedroom/Pallet doorway `D` is visible; the Viridian bottom-edge render has `?` rows beyond the map.
- Seen tiles grew from 75 to 135 over four `up` steps in Viridian.
- A seen target returns `ok: reached`; unseen `(19, 0)` returns `error: target (19, 0) has not been seen`.
- Percent seen and the frontier list are printed; after the walk, 7.0% and `(25, 31)` at 4 steps.
- Screenshots: `states/world_route_00_bedroom.png`, `world_pallet_town.png`, `world_route_06_viridian.png`, `world_debug_grind5.png`, `world_debug_after_brock.png`.
- Existing checks still pass in strict mode: T3 gate, `tool_check.py`, `eval_battle.py` (5/5 legal, 3/5 agreement), `text_check.py`, determinism hashes (frames 29909 and 12717).

**What I guessed or did not verify:**
- The window is assumed 15x10 and player-centred. `gCamera` is not read; at map edges the out-of-map border renders as `?`, not the decorative border tile. The five screenshots match the in-map tiles, not the border decoration.
- Dynamic NPCs (the Viridian old man, the Pallet sign lady) are not in `maps.py`; the render shows only static objects and signs.
- `walk_to_map` targets are exits and are not seen-checked; only `walk_to` has the separate seen check.
- Percent seen uses all map tiles, not only reachable or walkable tiles.
- Some route checkpoints were captured mid-fade (black screenshots), so the five samples use settled states (`pallet_town`, `debug_grind5`, `debug_after_brock`).
- The local render is 15x10; the spec's 6x5 example is a smaller prompt crop, not this render.

**Surprises:**
- Several route checkpoints (`route_02_pallet`, `route_13_forest`, `route_17_gym`) are mid-transition and render black; settled states were needed for the screenshot comparison.
- The player-centred 15x10 window matches the visible map on the five samples; no camera read was needed for the in-map tiles.
- CharMap/terrain generation shows doors and stairs as `D` even when their collision bit is set, which is useful for the seen exits.

**Decisions I need from the user:** none.

**Files changed:**
- Code: `src/pokellmon/world.py`, `src/pokellmon/navigation.py`, `src/pokellmon/maps.py`.
- Scripts: `spike/gen_maps.py`, `spike/world_check.py`.
- Docs: `spike/FINDINGS.md`, `docs/agent-log.md`.
- Evidence screenshots under `states/` (gitignored).
- `docs/milestones.md` and `docs/situation-spec.md` remain user-modified and uncommitted; `STATUS.md` was not edited.

**Next, if told to continue:** do not start H2, H3 or T4 until told.

## 2026-11-15: Part 2, T5 on-screen text decoding

**Status:** done

**What I did:** Added `src/pokellmon/text.py` and generated `src/pokellmon/text_data.py` from pret `charmap.txt` with `spike/gen_text.py`. Field text comes from `gStringVar4` (`0x02021D18`) and battle text from `gDisplayedStringBattle` (`0x0202298C`), both from pret `BPRE.ld`. Added `text` and `text_source` to `read_state()`, a `TextTracker` for new-text-once behavior, and `spike/text_check.py`.

**What I verified:**
- `spike/text_check.py` prints `T5 text: PASS` on a sign, the nickname NPC choice, the old man block (both pages), the Mart clerk, the parcel request, a battle message and a wild intro.
- The decoded strings match the visible screenshots: `states/text_sign.png`, `text_npc.png`, `text_oldman.png`, `text_oldman2.png`, `text_mart.png`, `text_parcel.png`, `text_battle.png`, `text_wild.png`.
- Reading the same state twice returns the same text. `TextTracker` returns the box once, then `None`, then the next box.
- The character table has 254 entries; field/battle buffers are selected by `in_battle` and `text_state`.
- Existing checks still pass in strict mode: T3 gate PASS, `tool_check.py` all pass, `eval_battle.py` legal 5/5 and agreement 3/5, determinism hashes unchanged (frames 29909 and 12717).

**What I guessed or did not verify:**
- The full message buffer is returned, not the text printer's current page. Multi-page messages include later pages while the screenshot shows one page; the static `sTextPrinters` array was not read.
- Battle menus with active text return the move description; the journal should filter by situation.
- Japanese kana and emoji glyphs are not decoded (Latin entries win; emoji macros are skipped).
- `gStringVar4` can hold stale text when `text_state` is 0; `read_state` returns `None` then.
- The Mart/old man states were recreated from `route_06_viridian` with buttons; they are evidence states, not part of the continuous run.

**Surprises:**
- The charmap's sound/music macros share byte prefixes with letters; filtering them was required to decode "PALLET" correctly.
- `é` and the kana `ひ` both map to `0x1B`; first-wins gives the English `é`.
- Field and battle text use separate buffers; the field buffer holds stale text during battle.

**Decisions I need from the user:** none.

**Files changed:**
- Code: `src/pokellmon/text.py`, `src/pokellmon/text_data.py`, `src/pokellmon/state.py`.
- Scripts: `spike/gen_text.py`, `spike/text_check.py`.
- Docs: `spike/FINDINGS.md`, `docs/agent-log.md`.
- Evidence states/screenshots under `states/` (gitignored).
- `docs/milestones.md` and `docs/situation-spec.md` remain user-modified and uncommitted; `STATUS.md` was not edited.

**Next, if told to continue:** Part 3, H1 world memory.

## 2026-11-15: Part 1, continuous route to the Brock flag

**Status:** done

**What I did:** Fixed the heal helper to go through the city first and to compare map IDs instead of `MAP_NAMES` strings, added a safe HP threshold and whiteout recovery, and logged every raw wait/hold so the call log is replayable. Ran the full route from `states/bedroom.state` with `Emu(strict=True)`, added `spike/route_stats.py` and `spike/replay_route.py`, and replayed the log from the start.

**What I verified:**
- The run reached Pewter Gym `(6, 6)` with `starter`, `pokedex`, `rival_completed`, `defeated_brock` and `brock_beaten` true; Bulbasaur level 14, HP 38; final RAM `8b6b57c1d727bc107e0212ce70c5e4e71574877a45706e77972d26ee322fff2a`.
- 1,394 calls, 31 battles, 243.7 s. Stage calls: intro to rival 88; rival to Viridian 4; parcel 112; Route 2 5; grind and heals 1,089; forest to Pewter 19; Pewter heal 23; gym and Brock 52.
- Replay: map, position, flags, level, HP and RAM all match. Both runs end with the same hash.
- The log is `spike/routes/route_to_brock.jsonl` (1,394 rows).
- The parcel is required: `walk_to_map("Route 2")` fails before delivery and succeeds after; the old man gate is the coord event at `(22,11)`.
- All route actions used `Emu(strict=True)`; no memory writes or snapshots.

**What I guessed or did not verify:**
- 1,394 calls is a floor. A model exploring under fog of war and without coordinates will need more; this run uses walkthrough knowledge the prompt will not show, so it is not oracle training data.
- The replay is a high-level call replay. It re-executes the same calls and reaches the same state/hash; it does not compare every intermediate result.
- The grind used 30 wild battles and seven Viridian Center heals; the route reached level 11 before the forest and 14 after Liam. The extra levels came from the forest trainer and Liam.

**Surprises:**
- The first two attempts failed on driver bugs, not on the game: one tried Route 2 → Center in one hop; one compared `MAP_NAMES` strings and skipped the nurse. The corrected run is clean.
- The grind is 78% of the calls (1,089/1,394). Any model budget must be dominated by battle/grind calls, not navigation.
- A whiteout in an earlier attempt landed at the player's house 1F `(8, 5)`, not a Center, because no Center had been visited; the party was healed.

**Shortcut directive:** The Task B entry referred to a user instruction given in this session after the checkpoint report: "if it doesn't need to be runtime verified, its fine to skip it. The idea is to find shortcuts wherever possible, not to have one live playthough of the game." The user gave it; this handoff nevertheless asked for a continuous run, so Part 1 does it. The shortcut principle still applies to future verification choices.

**Decisions I need from the user:** none.

**Files changed:**
- Scripts: `spike/route_to_brock.py`, `spike/replay_route.py`, `spike/route_stats.py`, `spike/routes/route_to_brock.jsonl`.
- Docs: `spike/FINDINGS.md`, `docs/agent-log.md`.
- `docs/milestones.md` has the checkpoint evidence updates but is left uncommitted because it contains pre-existing user edits; `STATUS.md` was not edited.

**Next, if told to continue:** Part 2, T5 on-screen text decoding.

## 2026-11-15: Task B, route evidence via checkpoints

**Status:** done for the milestone evidence; the continuous route run is not retried (shortcut directive)

**What I did:** Ran the continuous bedroom-to-Brock route to see where it stood. It reached Viridian, the parcel, Route 2, the forest and Pewter, then lost to Camper Liam at level 8 after a heal-helper bug. Switched to the saved checkpoints for the milestone evidence, checked the parcel gate in pret, removed the invalid skip-parcel shortcut, and fixed the heal helper to go through the city before the Pokémon Center. Added `old_man_var` to the state and the old man's tile to the navigator's dynamic objects.

**What I verified:**
- H1/H2: `route_04_starter` and `route_05_rival` show the starter and rival flags true.
- H3: Viridian `(3, 1)` observed; checkpoint `route_06_viridian`.
- H4: Pewter `(3, 2)` observed; checkpoint `debug_pewter` and `route_15_pewter`.
- H5/C14: `debug_brock_done` has `FLAG_BADGE01_GET` (`0x820`) and `FLAG_DEFEATED_BROCK` (`0x4B0`) true; Bulbasaur level 14.
- C7-C13: Route 1, Viridian, Viridian Center heal, Viridian Forest, Route 2 after the forest, Pewter, Pewter Gym all observed in the route/debug checkpoints.
- The parcel is required: at old man var 0, `(22, 11)` is a coord event (`ViridianCity_EventScript_RoadBlocked`, "This is private property") that locks the player and walks them back. The collision-grid bypass is not usable. `walk_to_map("Route 2")` fails before the parcel and succeeds after delivery.
- Whiteout: after losing to Liam at level 8, the player ended at the Pewter Pokémon Center 1F `(6, 5)` at `(7, 4)`, classifier `free`, party healed to full, flags still false.
- Grinding: 20 wild battles in about 30 seconds took Bulbasaur from level 8 to 11 (Vine Whip at 10), with two Viridian Center heals. The Brock checkpoint used level 13-14.
- Strict mode: all route/checkpoint runs used `Emu(strict=True)`; no memory writes or snapshots.

**What I guessed or did not verify:**
- The corrected continuous route was not re-run. The failed run's 16,899 calls are inflated by the heal loop (about 16,500 calls); the valid pre-loop stages were 87 calls to the rival, 91 to Viridian, 203 through the parcel, and 208 to Route 2. A corrected route should be about 400-500 calls.
- The full-run Liam loss was a leveling/driver issue, not a buttons-only or game blocker; the debug run at level 13-14 won.
- The old man dynamic-object block is retained for path planning, but the coord event is the real gate.
- The route log from the failed run is not kept as evidence; the checkpoint table in `spike/FINDINGS.md` is the evidence.

**Surprises:**
- The apparent one-tile bypass around the old man is a script trap, not a map shortcut. The wiki-level "deliver the parcel" answer is correct here.
- `walk_to_map` is one hop per call; the heal helper initially tried Route 2 → Pokémon Center directly and looped without healing.
- The whiteout location is the last Pokémon Center (Pewter), not the lab or bedroom.

**Decisions I need from the user:** none for the milestone evidence. If a continuous route log is wanted later, the heal fix and a level-11+ grind are ready.

**Files changed:**
- Code: `src/pokellmon/state.py`, `src/pokellmon/navigation.py`, `spike/route_to_brock.py`.
- Docs: `spike/FINDINGS.md`, `docs/milestones.md`, `docs/agent-log.md`.
- States and the failed route log are under `states/` and `spike/routes/` (gitignored/removed).
- `STATUS.md` was not edited.

**Next, if told to continue:** do not start T5 or another task until told.

## 2026-11-15: Task A, buttons-only tool layer

**Status:** done

**What I did:** Added `strict=True` to `Emu`; `write_u8`, `write_u16`, `snapshot` and `restore` now raise in strict mode. Removed every memory write and snapshot/restore from `src/pokellmon/navigation.py` and `src/pokellmon/tools.py`. `face` now turns in place with a one-frame direction press after a 30-frame settle. Warp entry is planned from each warp tile's metatile behavior, generated into `maps.py` from pret: arrows and directional stairs are entered from the required side, doors and cave doors from a walkable neighbour. Added `spike/make_fixtures.py` to rebuild the two memory-written tool-check fixtures outside strict mode.

**What I verified:**
- `spike/nav_check.py`: `T3 gate: PASS` in strict mode. `face_up` now also checks `nav.facing() == "up"`.
- `spike/tool_check.py`: the strict guard blocks `write_u8`, `write_u16`, `snapshot` and `restore`; every legality and success check passes.
- `spike/eval_battle.py`: `legal 5/5, oracle agreement 3/5`.
- `spike/determinism.py`: both replays still match the committed hashes (final frames 29909 and 12717).
- The Condominiums route 3F -> 2F -> 1F -> Celadon City -> Route 7 also ran in strict mode.
- The synthetic fixtures were rebuilt by `spike/make_fixtures.py` and `tool_check.py` passed again afterwards.

**What I guessed or did not verify:**
- The 30-frame settle before `face` is an empirical timing. `face` is verified on the T3 states, not on every terrain or menu.
- Warp behavior data covers the 16 maps in `maps.py`; unlisted maps still have no data. Arrow and stair values are from pret constants `0x62`-`0x65` and `0x6C`-`0x6F`.
- A failed warp re-plans from the new position and never rolls back. A wrong warp is reported as an error; no route has hit one yet.
- `load_state` and `save_state` remain allowed in strict mode because they are setup and evidence operations. The tools never call them.
- `synth_menu` and `synth_switch2b` are memory-written fixtures, rebuilt by `spike/make_fixtures.py`, and used only by `tool_check.py`.

**Surprises:**
- A one-frame direction press walks if the avatar is mid-step; after a 30-frame settle the same press turns in place with no movement.
- The T3 gate arrival tiles changed to Pallet `(16, 13)` and lab `(6, 12)` because the warp is now entered directly instead of stopping one tile away. The map names still match.
- pret has dummy warp events with behavior `0` beside the real door tile; behavior-based entry picks the real tile.

**Decisions I need from the user:** none for Task A.

**Files changed:**
- Code: `src/pokellmon/emu.py`, `src/pokellmon/navigation.py`, `src/pokellmon/maps.py`.
- Scripts: `spike/gen_maps.py`, `spike/nav_check.py`, `spike/tool_check.py`, `spike/eval_battle.py`, `spike/determinism.py`, `spike/make_fixtures.py`.
- Docs: `spike/FINDINGS.md`, `docs/agent-log.md`.
- `STATUS.md` was not edited.

**Next, if told to continue:** Task B, the buttons-only route run to Brock.

## 2026-11-15: Condominiums stair warps and fixture Route 7

**Status:** done

**What I did:** Diagnosed the 3F stair warps: the tiles are directional stair warps (`0x6C` up-right, `0x6F` down-left) and only trigger when entered moving east or west; the navigator approached from below and held the key for a fixed 200 frames. Fixed `_try_warp` to poll the map id every frame and to stand on each walkable neighbour, including the paired stair tile, before stepping in. Added the Condominiums roof to the generated map table (16 maps).

**What I verified:**
- From the endgame fixture in 3F: 3F -> roof (10,10), roof -> 3F (10,9), 3F -> 2F (10,8), 2F -> 1F (10,7), 1F -> Celadon City (3,6), Celadon -> Route 7 (3,25). Screenshots `states/fixroof_*` and `states/fix2_*`.
- The live map header warps match pret: (2,2), (4,2), (11,2), (12,2), all elevation 3; the player elevation is 3.
- Route 7 grass encounter: wild Growlithe, level 18, 52 HP.
- Captured `fixture_venusaur_moves` (oracle Strength, slot 2) and `fixture_nidoking_moves` (oracle Thunder, slot 4).
- `spike/eval_battle.py`: legal 5/5, first-move oracle agreement 3/5.
- `spike/nav_check.py`: T3 gate PASS. `spike/tool_check.py`: all checks pass.
- Determinism replays still match (frames 29909 and 12717).

**What I guessed or did not verify:**
- The roof was added to the table and both roof stairs were tested from 3F and back, but the roof room (10,11) is not in the table.
- `walk_to_map` still handles one hop per call; the Route 7 route needs four calls (2F, 1F, Celadon City, Route 7).
- Growlithe can use Roar and end the wild battle on the switch turn; the two captures used a 3-frame and a 19-frame delay. Re-running the capture at other timings can end the battle instead.
- The `switch`/`use_item` success tests in `tool_check.py` still use the synthetic party and copied Potion; the fixture bag has no Potion in its first slots and its party is at full HP.

**Surprises:**
- `IsDirectionalStairWarpMetatileBehavior` only handles DIR_WEST and DIR_EAST; entering from the north or south never warps.
- The fixed 200-frame hold was a second bug: when the warp did fire, the remaining frames walked the player into the destination map and sometimes back, so the post-release check saw the original map.
- The 1F and 2F stairs are paired the same way; the route only works when the player steps from the opposite stair tile.

**Decisions I need from the user:**
1. What should I do next?
   - A. T4 memory, then T5 text decoding. **Recommended.**
   - B. T5 text decoding first.
   - C. T6 route run (Pallet to Pewter), now that the fixture reaches Route 7.
2. Should `walk_to_map` get multi-hop routing now?
   - A. Not yet; keep one hop per call and let the model chain them. **Recommended** for T4.
   - B. Add multi-hop BFS across maps before T4.

**Files changed:**
- Code: `src/pokellmon/navigation.py`, `src/pokellmon/maps.py`.
- Scripts: `spike/gen_maps.py`, `spike/eval_battle.py`.
- Docs: `spike/FINDINGS.md`, `docs/situation-spec.md`, `docs/agent-log.md`.
- Fetched only: `scratch/pret/maps/CeladonCity_Condominiums_Roof/map.json`, `scratch/pret/data/layouts/CeladonCity_Condominiums_Roof/map.bin`, `scratch/pret/data/tilesets/secondary/celadon_city/metatile_attributes.bin`.
- `STATUS.md` was not edited.

**Next, if told to continue:** T4 memory, then T5 text decoding.

## 2026-11-15: T2b tool effects and oracle diversity

**Status:** done with a synthetic fixture; Condominiums warp still broken

**What I did:** Verified `switch` and `use_item` on a synthetic party copied from the endgame fixture into a normal Route 1 state. Fixed the in-battle classifier to label the party and bag screens `party_menu`/`bag_menu` instead of `battle_moves`, taught `switch` about the SHIFT/SUMMARY/CANCEL submenu and `use_item` about the USE/CANCEL submenu and party target order, and made `fight` look up the acting Pokémon by identity when a move ends the battle. Added two non-slot-1 oracle states to `spike/eval_battle.py`.

**What I verified:**
- `switch(2)`: `ok: switched to VENUSAUR`; Venusaur became active with its own HP and moves.
- `use_item("POTION", target="active")`: `ok: used POTION; quantity 5->4`; Venusaur 345 -> 353 HP.
- `use_item("POTION", target=1)`: `ok: used POTION; quantity 5->4`; damaged bench Bulbasaur 10 -> 23 HP.
- `spike/tool_check.py`: all legality/error checks pass; the two synthetic success checks pass too.
- `spike/eval_battle.py`: `policy first: legal 5/5, oracle agreement 3/5`. The new states are `synth3_venusaur_moves` (oracle Strength, slot 2) and `synth3_nidoking_moves` (oracle Thunder, slot 4); the first-move stub disagrees on both.
- Determinism replays still match the committed hashes (battle final frame 29909; intro final frame 12717).
- Screenshots: `states/synth_switch2b.png`, `states/synth_item_active2.png`, `states/synth_item_bench2.png`, `states/synth3_venusaur_moves.png`, `states/synth3_nidoking_moves.png`.

**What I guessed or did not verify:**
- The party and Potion are copied into the save with memory writes; this is a test fixture, not normal play. The endgame save could not be walked out of Condominiums 3F because its warp tiles do not trigger and the generated grid has no path from the room to the stairs.
- The copied level-100 mons are traded, so they ignore orders without badges. The synthetic field state sets all eight badge flags; only then do they obey. The badge display in that state is therefore not a milestone signal.
- The two oracle states use a wild Rattata; Nidoking's Thunder can miss (PP still proves the call). Only one enemy species was available in these captures.
- The item target was selected by species/level/max HP, which assumes no duplicate identical party members.
- PP Ups are not modelled: `max_pp` is the base value while fixture PP is higher (e.g. Cut 48/30).

**Surprises:**
- The in-battle party and bag screens were both reported as `battle_moves`; the classifier checked `gBattleCommunication` before `gMain.callback2`.
- The party screen reorders the active Pokémon to the summary panel (position 0), so save-order slot numbers do not match menu cursor positions.
- A one-frame press is not enough to navigate these menus reliably; the tool needs 90-120 frame settles.
- The Condominiums 3F warp tiles at (11,2)/(12,2) do not trigger from the room even though pathfinding reaches them.

**Decisions I need from the user:**
1. What should I do next?
   - A. T4 memory (rolling summary and `note()`), then T5 text decoding. **Recommended**, because the model loop needs memory before longer runs.
   - B. T5 text decoding first, to make dialogue usable.
   - C. T6 route run (Pallet to Pewter) to stress navigation and battles end to end.
2. Should the broken Condominiums warp be investigated now or logged as a fixture limitation?
   - A. Log it and move on. **Recommended**; the synthetic states close T2b.
   - B. Investigate the warp tiles before T4.

**Files changed:**
- Code: `src/pokellmon/tools.py`, `src/pokellmon/state.py`.
- Scripts: `spike/eval_battle.py`, `spike/tool_check.py`.
- Docs: `spike/FINDINGS.md`, `docs/situation-spec.md`, `docs/agent-log.md`.
- States and screenshots are under `states/` (gitignored).
- `STATUS.md` was not edited.

**Next, if told to continue:** T4 memory, then T5 text decoding.

## 2026-11-15: T3 map data, walk_to, interact and face

**Status:** done for the gate; fixture battle route still open

**What I did:** Generated collision grids, warps and connections for 15 early maps from pret `map_groups.json`, the map JSONs and layout `map.bin` files (`spike/gen_maps.py` → `src/pokellmon/maps.py`). Added `Navigator` with `walk_to`, `walk_to_map`, `interact` and `face` (`src/pokellmon/navigation.py`). Added snapshot/restore and a memory write for facing. Also fixed the T2b move-slot bug and changed tools to return `ok:`/`error:` strings with a PP/HP effect check.

**What I verified:**
- `spike/nav_check.py` prints `T3 gate: PASS`. Evidence screenshots are `states/nav_*.png`.
- Lab to Pallet: entered Pallet at (16,15). Pallet to lab door: reached (16,14). Pallet to Oak's lab: entered at (6,7). Lab walk: reached (6,5).
- Pallet to Route 1: entered at (13,39). Route 1 to Viridian: entered at (25,39).
- Unreachable target: `error: target (0, 0) is blocked`.
- `face("up")`: position unchanged. `interact()` on the sign: dialogue opened.
- Determinism replays still match the committed hashes (battle final frame 29909; intro final frame 12717).
- Move-slot fix: slot 1 uses Tackle (PP 35→34, enemy HP 16→11); slot 2 uses Growl (PP 40→39, enemy HP unchanged). Illegal calls still leave the RAM hash unchanged.

**What I guessed or did not verify:**
- The map table covers only 15 early maps. Caves, water, trainer battles on the way, and multi-map routing are untested.
- The fixture route from Celadon Condominiums 3F failed: the generated grid has no path from the room at (3,9) to the stairs at (2,2), so the endgame save could not reach Route 7. `switch` and `use_item` success paths and two non-slot-1 oracle states are still unverified.
- Object positions are static except the Pallet sign lady. A moving NPC can cause a replan.
- `face` writes the player object's facing nibble rather than pressing a direction; this was the only way to turn without walking.
- Route 1 wild battles are handled by running; the number of battles and failures was not measured.
- The live grid (`gBackupMapLayout`) was not used; the generated ROM data is the source.

**Surprises:**
- Door/warp tiles have their collision bit set, so they must be allowed as path targets.
- Warps trigger on the outward step, not by standing on the tile; the navigator approaches one tile away, snapshots, and holds each direction for 200 frames.
- Player object-event coordinates are offset by `MAP_OFFSET` (7), which is why the first facing scan found nothing.
- A one-frame direction press always walks a tile, so `face` cannot be implemented as a button tap.

**Decisions I need from the user:**
1. How should I close T2b now that the fixture Condominiums route failed?
   - A. Add the missing Condominiums connectivity or fix warp/door handling, then take the fixture to Route 7. **Recommended.**
   - B. Use a different endgame/battle fixture or a pre-made battle state.
   - C. Accept `switch`/`use_item` and the non-slot-1 oracle states as unverified for now.
2. For remaining T3 maps, which source?
   - A. Continue with generated pret maps until a gap appears, then consider live RAM. **Recommended.**
   - B. Switch to the live `gBackupMapLayout` grid now.
   - C. Stop map expansion at the 15 early maps.

**Files changed:**
- Code: `src/pokellmon/maps.py`, `src/pokellmon/navigation.py`, `src/pokellmon/emu.py`, `src/pokellmon/tools.py`, `src/pokellmon/state.py`, `src/pokellmon/data.py`.
- Scripts: `spike/gen_maps.py`, `spike/nav_check.py`, `spike/tool_check.py`, `spike/eval_battle.py`, `spike/gen_data.py`, `spike/live_server.py`.
- Docs: `spike/FINDINGS.md`, `docs/situation-spec.md`, `docs/handoff-harness-tools.md`, `docs/milestones.md`.
- Fetched only: `scratch/pret/maps/*`, `scratch/pret/data/layouts/*`.
- `STATUS.md` was not edited.

**Next, if told to continue:** close T2b with a fixture battle, then T4 memory and T5 text decoding.

## 2026-11-15: T0–T2b wild battle, battle state, tools and move-slot fix

**Status:** partly done

**What I did:** Fought a wild Pidgey on Route 1 and captured intro, action menu, move list, faint, run and return states (T0). Added party moves/PP/status and battle player/enemy state, generated pret lookup tables, and added `fight`, `switch`, `use_item`, `run`, `advance` and `choose` with `ok:`/`error:` results and a PP/HP effect check (T1–T2b). Fixed the reported bug where `fight(2)` used move 1. Fetched map JSONs for the T3 early maps but wrote no T3 code.

**What I verified:**
- T0: every wild state labels as expected: `battle`, `battle_menu`, `battle_moves`, `battle`, `battle_menu`, `battle`, `free`, `free`. Screenshots: `states/wild_*.png`; `spike/FINDINGS.md`.
- T1 against screenshots: `rival_battle` Bulbasaur Lv5 21/21, Tackle 35/35, Growl 40/40, Charmander Lv5 18/18; `battle_moves` Bulbasaur 17/21, Tackle 33/35, Charmander 10/18; `wild_moves` Bulbasaur Lv6 23/23, Pidgey Lv3 16/16; `wild_run_menu` Bulbasaur 10/23, Pidgey Lv2 13/13; `wild_faint` Pidgey 0/16.
- T2 illegal calls: 7/7 returned `error:` and left the RAM hash unchanged (`spike/tool_check.py`).
- T2/T2b legal flows: `advance` on battle and dialogue, `fight` from both menus, wild `run` ("Got away safely!"), `choose` yes and no. Move slot 1 used Tackle (PP 35→34, enemy HP 16→11); slot 2 used Growl (PP 40→39, enemy HP unchanged). Screenshots: `states/tool_*.png`.
- Offline eval: 3/3 legal; last-move stub 0/3 oracle agreement; first-move stub 3/3 (`spike/eval_battle.py`).
- Commits: `65eb39d` (T0–T2), `7b9003d` (slot/effect fix), `428ea4d` (live viewer).

**What I guessed or did not verify:**
- `switch` and `use_item` success paths are unverified. The current party has one Pokémon and the bag is empty; only their legality/error paths were tested. The endgame fixture has six mons and items, but no battle.
- T2b’s “first-move stub no longer scores 100%” is not met: every recorded battle state has Tackle in slot 1, so the first-move stub still scores 3/3. Two states with a non-slot-1 oracle are still needed.
- Nonzero status is unverified (all recorded states are `OK`). PP Ups are not modelled, enemy moves are deliberately hidden, and item effects are not modelled.
- The oracle is a simplified expected-damage score: power × pret type chart × STAB, with no accuracy, stats or items.
- Only one wild species (Pidgey) was fought. The “use next POKéMON?” prompt and multi-mon battles are untested.
- T3 is not implemented: only `scratch/pret/maps/*` JSONs were fetched. No `walk_to`, collision or map code was written.

**Surprises:**
- The T2b bug was real: the move list is a 2×2 grid, so pressing DOWN for slot 2 landed on the empty third slot and left the cursor on slot 1.
- The endgame fixture does not solve T2b by itself: it provides the party and items, but a battle state still has to be reached. T3 `walk_to` to Route 7 is the planned route.

**Decisions I need from the user:**
1. How should I close T2b before T3?
   - A. Use T3 `walk_to` to take the fixture to Route 7 grass, capture battles, then verify `switch`/`use_item` and add non-slot-1 oracle states. **Recommended**; it closes several gaps in one route.
   - B. Manually walk the fixture there now, without waiting for full T3.
   - C. Accept the T2b eval gap and continue T3, leaving `switch`/`use_item` unverified.
2. Which T3 map source should I use?
   - A. Generated ROM map data for the early maps first, then extend. **Recommended**: simpler to verify and enough for the four gate paths.
   - B. Live RAM (`gBackupMapLayout` and related) from the start.
   - C. A hybrid: generated data now, live RAM later.

**Files changed:**
- Code: `src/pokellmon/state.py`, `src/pokellmon/data.py`, `src/pokellmon/tools.py`, `src/pokellmon/emu.py`.
- Scripts: `spike/gen_data.py`, `spike/eval_battle.py`, `spike/tool_check.py`, `spike/live_server.py`.
- Docs: `spike/FINDINGS.md`, `docs/situation-spec.md`, `docs/handoff-harness-tools.md`, `docs/milestones.md`.
- Fetched only: `scratch/pret/maps/*`, `scratch/pret/data/layouts/*` (not committed).
- `STATUS.md` was not edited.

**Next, if told to continue:** Continue T3 with generated ROM map data (collision, warps, connections; `walk_to`, `walk_to_map`, `interact`, `face`), then use the fixture Route 7 battle to close T2b.


## 2026-12-12: field item line (RunConfig.field_items)

**What was built.** An optional planner line `use_item("<ITEM NAME>", <slot>)`
before `set_target`; the runner executes it right after the planner call with
`Tools.use_field_item`, which drives START -> BAG -> USE -> party slot and
closes everything. The result (HP before/after, quantity, or an `error:`) goes
into the planner's `YOUR LAST PLANS` thread. The simulator gained the same
field START/bag/party flow (`src/pokellmon/sim/field_menu.py`). Everything is
behind `RunConfig.field_items` (off by default); `spike/live_llm.py` has
`--field-items`, and `outcome_table.py` / `sim_config` read
`POKELLMON_FIELD_ITEMS=1`.

**Verified.** `spike/field_item_check.py` (22 checks): prompt/parse on and
off, the sim end-to-end through a planner reply, and FireRed on a recorded
out-of-battle state (SQUIRTLE 3/25, POTION x1): HP 3 -> 23, POTION 1 -> 0,
menus closed, walking afterwards. `planner_replay_check.py
states/sft/planner_subq_v4 6` is still 8078/8078 identical with the flag off.

**Guessed or unverified.** The FireRed flow is verified for one HP item on one
state; status items, Full Restore, and other pockets are modeled from pret but
not exercised in FireRed. The sim's field menus are the minimum port (other
START options and the bag's GIVE/TOSS raise `SimUnsupported`).
