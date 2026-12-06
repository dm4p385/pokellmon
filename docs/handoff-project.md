# Project handoff: pokellmon

Written 2026-12-03 by Claude for anyone picking up the project cold: a new Claude
session, a new implementing agent, or the user after a break. It covers what we
are making, where we are, how to do things, and the problems we face right now.

Where this file disagrees with `STATUS.md`, the newer of the two wins. Where it
disagrees with the code, the code wins: say so in `docs/agent-log.md`.

---

## 1. What we are making

A **harness that lets a small open LLM play the early game of Pokémon FireRed
(US v1.0)**, measured against pre-registered milestones, followed by a first SFT
run on the same model.

- **Model:** Qwen3.5-4B, thinking off, served from a Kaggle GPU kernel. The 9B
  is under trial as a diagnostic (section 5).
- **Input to the model:** text state read from game memory plus high-level
  tools. No screenshots.
- **Headline result:** the same harness, with the model prompted vs fine-tuned,
  compared on milestone success and cost per milestone.
- **Purpose:** a harness, eval suite and first SFT run. The point is rigorous measurement, not finishing the game.
  Reliably reaching the first gym would be a good result.
- **Milestones:** M1 starter chosen and first rival battle done, M2 reach
  Viridian, M3 reach Pewter, M4 beat Brock. In runs these are tracked as
  checkpoints C0 to C14 (`docs/milestones.md`):

| C0 | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | … | C14 |
|---|---|---|---|---|---|---|---|---|---|---|
| start | downstairs | outside house | enter lab | starter | rival beaten | leave lab | Route 1 | Viridian | … | beat Brock |

Background, original decisions and the user's profile: `CLAUDE.md`. Full plan
(out of date): `docs/plan.html`.

## 2. Who does what

| Role | Does | Does not |
|---|---|---|
| **User** | Decides. Guides the implementing agent. Runs live seeds, picks sampling, checkpoints and run plans. Owns Kaggle. | |
| **Claude (planning session)** | Plans, reviews agent reports and run logs, writes handoffs (`docs/handoff-*.md`), keeps `STATUS.md` current. | Does not redo the agent's work "to verify". Commits nothing. |
| **Implementing agent** | Builds what a handoff says, runs `spike/check_all.py`, writes one entry per task in `docs/agent-log.md` and evidence in `spike/FINDINGS.md`. | Does not edit `STATUS.md`. Does not start the next task until the user says so. Decisions go to the user as questions. |

## 3. Rules that never bend

1. **Buttons only.** Run inputs are button presses. No memory writes, no save
   states or undo during a run. Enforced by `Emu(strict=True)`. "No cheats is a
   very important rule."
2. **The harness rule.** The harness may **show, execute and refuse**. It never
   chooses, ranks or recommends. Every decision with more than one possible
   outcome comes from an argument the model wrote.
3. **The information rule (fog of war).** The model sees only what a real
   player has seen or been told by the game so far, plus general mechanics.
   Place names only once visited or named by in-game text. NPC names only if the
   screen showed them. No hidden destinations. Enemy HP as a percentage.
4. **Training data rules.** Training data only from repeating situations (the
   game loop). One-off story events (parcel, old man, first gym story) are never
   training data; they are left to the model plus the harness and reported
   separately. Whole segments held out. Details in `docs/milestones.md`.
5. **Repo hygiene.** Never commit or upload the ROM. Never download one.
   `rom/`, `states/`, `scratch/`, `.venv/`, saves and run logs are never
   committed. Be careful publishing save states.
6. **Secrets.** The ngrok token and the vLLM API key live in temp files and the
   environment. Never print or commit them. Keep the user's email private.
7. **Ask first** before downloading or installing anything outside this folder.
8. **Serving is Kaggle only** (user decision). The game clock runs while the
   model thinks (`game_clock=run`); don't pause it without discussion.

## 4. How the system works

```
 dev machine (this repo)                                            Kaggle (T4 x2)
 ┌───────────────────────────────────────────────────────┐   ┌──────────────┐
 │ mGBA emulator (Emu strict) ── read_state() ──┐        │   │ vLLM serving │
 │                                              v        │   │ Qwen3.5-4B   │
 │ WorldMemory (seen tiles, labels, checklist)  Runner ──┼──>│ (or 9B,      │
 │ Journal (CLUES, TEXT READ)                   │  ^     │   │  TP=2)       │
 │ Target / Objective state                     │  │     │   └──────┬───────┘
 │ Triggers (stall, loop, whiteout, expiry) ────┘  │     │      ngrok tunnel
 │ tools.py / navigation.py ── button presses ─────┘     │
 │ LiveView (browser, 1x with audio) · dashboard :8790   │
 └───────────────────────────────────────────────────────┘
```

One model plays two roles, each with its own prompt:

- **Planner.** Called on events only: start, target done, ended, expired or
  blocked, a map change, a stall, a whiteout. There is no routine heartbeat
  (user decision). In 0.9 it replies `set_target("<label>", "<intent>")`. In
  0.10 (A2, in progress) it replies an optional `set_objective(...)` and then
  `set_target("<label>")`.
- **Executor.** Called every step and replies with one tool call. In 0.10 the
  harness itself carries out the planner's target in free movement, and the
  executor only handles dialogue, battles, choices and menus.

What the planner sees (built fresh each call from structured state, capped at
about 2.8k tokens):

- **GOAL**
- **SITUATION**
- a local ASCII map (15×10)
- **CHECKLIST**: labelled points on this map, plus what the player has done
  there
- **TARGET HISTORY**
- **KNOWN**: visited places, failures, edge facts
- **TEXT READ**
- **CLUES**
- **RECENT**

The labels:
- `N` person, `S` sign, `D` door, warp or stairs
- `X<dir>` map edge
- `E<dir>` unexplored area

The tools (high level, each implemented as button presses):

| Situation | Tools |
|---|---|
| Free movement | `go_to(label)`, `talk_to(label)`, `explore(dir)`, `walk_to(x,y)`, `walk_to_map(name)`, `interact()`, `face(dir)`, `target_blocked(reason)` |
| Dialogue, battle, menus | `advance()`, `fight(slot)`, `switch`, `use_item`, `run`, `choose`, `close_menu` |

Stall handling:
- A stall never ends a run. Every stall gets a replan.
- A loop check runs alongside: 20 overworld decisions on 3 or fewer tiles with
  nothing new, or the 3rd identical talk.

Key code (`src/pokellmon/`):

| File | What |
|---|---|
| `emu.py`, `state.py` | Emulator wrapper; RAM to state dict; situation classifier |
| `maps.py`, `navigation.py`, `tools.py` | pret map data, collision, warps, pathing, tool functions |
| `world.py` | Fog-of-war memory, labels, checklist, frontier, render |
| `journal.py` | Text journal and the CLUES list |
| `target.py`, `grounding.py` | Target lifecycle and history; objective name check (0.10) |
| `observation.py`, `prompts.py` | Prompt builders and prompt text, `PROMPT_VERSION` |
| `output.py` | Parsing and validating model replies |
| `triggers.py` | Planner triggers, stall and loop rules |
| `runner.py` | The loop: observe, call model, execute, log |
| `llm.py`, `policy.py`, `oracle.py` | Model client, policies, the scripted oracle |
| `liveview.py`, `checkpoints.py` | Browser live view; checkpoint scoring |

## 5. Where we are (2026-12-03)

### Done and solid
- **Emulator and state:** reading is verified against screenshots; the
  situation classifier works; replays are deterministic.
- **Buttons-only tool layer and navigation** for about 16 early maps.
- **Scripted route to the Brock flag:** 1,394 calls in strict mode, and the log
  replays to the same RAM hash.
- **Text decoding, journal, world memory, observation and runner:** with memory
  save and load, a live view, and a dashboard with replay.
- **`spike/check_all.py`:** the gate for every change set.

### How the planner design evolved

| Prompt | Planner contract | Outcome |
|---|---|---|
| 0.7 | Free JSON plan with strategy, subgoals and steps | 50–67% of planner replies rejected |
| 0.8 | Structured steps with a current step | Executor followed steps exactly, but plans pointed at labels nobody had seen yet, and the model copied live labels from the example |
| 0.9 | One target: `set_target(label, intent)`; status CHECKLIST | Valid replies, but continuity breaks at map changes (below) |
| **0.10 (A2, WIP)** | Persistent objective plus target; clean clues; grounding check; harness carries out targets | Partly built (`828255e`); live runs stall (section 6) |

### Latest runs (bedroom start, 1200 s wall cap, model-card instruct sampling)

All runs used temperature 0.7, top_p 0.8, top_k 20 and presence penalty 1.5.

| Run | Model | Prompt | Rows | Highest | Notes |
|---|---|---|---|---|---|
| `qwen_target_fix3_seed1b` | 4B | 0.9 | 157 | C2 | fake door cost about 55 steps |
| `qwen_step1_seed1` | 4B | 0.9 + Step 1 fixes | 280 | **C3** | reached Oak's lab, then talked to lab NPCs for about 150 steps |
| `qwen35_9b_step1_seed1` | 9B | 0.9 + Step 1 fixes | 221 | **C3** | same ceiling; tool error rate 38.5%; planner about 3.0 s per call |
| `qwen35_9b_a2_seed1b`–`e` | 9B | 0.10 WIP | 12–63 | C0–C1 | runs end in a loop of `no target -> waiting for the planner` |

Nobody has got past C3. C4 (choosing the starter) needs the Oak event: walk
north out of Pallet Town and Oak stops you. No run has crossed the north edge
and held course.

Logs are in `states/pilot/<tag>.jsonl` with a `_manifest.json` and a
`_stats.json`. Each row has the call, the result, the observed and executed
positions, the target, and on planner rows `planner_prompt`, `planner_raw` and
`planner_rejected`.

### Change sets in flight

| Handoff | State |
|---|---|
| `docs/handoff-harness-step1.md`: fake doors, pathing, full clues, E targets, retries | **Done** (`821be95`, check run `516c186`) |
| `docs/handoff-a2-continuity-objective.md`: A1–A4 continuity, B persistent objective, C clean clues, D strict grounding, E executor shrink, F bug fixes, prompt 0.10 | **In progress.** WIP commit `828255e` |
| Phase 0 SFT smoke test (user's own task) | Not started |

## 6. Problems right now, most important first

1. **Continuity breaks at map changes** (seen in `qwen_step1_seed1`; addressed
   by A2 section A):
   - Target history recorded the arrival map: `D2@Pallet Town`, when D2 was the
     house door.
   - Nothing marked the door the player had just come through.
   - NPC labels were renumbered on every visit: Mom was N2, N3, N5, N6, then N7,
     and lab labels reached N42. Nothing the player had done carried over.
   - The arrival tile sits right under the door, so one step north re-enters.
2. **The goal dies with the target.**
   - At step 42 the planner had the right idea ("reach Prof. Oak's house").
     When that target finished on the map change, the intent went with it, and
     at step 44 the planner made up "the woman at Pallet Town".
   - A2 section B adds an objective that persists across targets and maps.
3. **The planner invents things.**
   - Examples: "Cerulean City", "Oak's assistant", "the first gym in Pallet
     Town", "the game rating system".
   - Part of the cause was broken clue text: Mom's line was attributed to
     "field", fragments were merged, and the player's own thought was tagged as
     a sign.
   - A2 sections C and D fix this: clean clues, plus the **strict name rule**.
     A capitalised name in an objective must have appeared in a clue, in text
     read, or in a visited map's name. There is a small list of common words
     that always pass (GYM, POKéMON, CENTER…). There is no hidden list of game
     names, so real and made-up unseen names are refused the same way.
4. **The executor drifts off a correct target.**
   - At step 45 the planner set `EN`, and the executor ran `go_to("D1")` back
     into the house.
   - A2 section E fixes this: in free movement the harness carries out the
     target with the same tool code, and the executor only handles dialogue,
     battles and menus.
5. **Harness bugs still open:**
   - false `dialogue` on arrival, which wastes about 20 `advance()` errors per
     run;
   - paths that cross a warp tile and enter it by accident;
   - `talk_to` failing across counters ("nothing to interact with" at (2,10) in
     the lab);
   - an `EN` area marked done at the north edge instead of crossing it.

   All are in A2 section F and E4.
6. **The A2 work in progress stalls live.** The 0.10 runs end in a loop of
   `no target -> waiting for the planner` rows with no planner call recorded.
   This looks like a runner bug in the WIP, not the model; it needs to be found
   before any 0.10 result means anything.
7. **Is the planner capacity-limited? Still open.**
   - The 9B reached the same C3 as the 4B on Step 1, so model size alone didn't
     move the ceiling.
   - Re-test 4B against 9B once A2 is green. The user prefers watching live runs
     over an offline bench.
8. **Lab loop.** Both models spend 100+ steps talking to lab NPCs. A2 should
   help (stable labels, talk counts, an objective that can say "Oak isn't
   here"). Refusing a talk that gave the same reply twice is **parked**.

## 7. How to do things

### Set up and check
```
.venv/bin/python spike/check_all.py          # the gate; add --full for route replays (slow, ~30+ min)
```
Results go to `spike/check_results.txt`, with the commit and tree hash.
Individual checks are `spike/*_check.py`.

### Serve the model (Kaggle)
- `spike/kaggle/serve_qwen.py` is a private Kaggle script kernel: T4 x2,
  internet on.
- It serves `Qwen/Qwen3.5-4B` with vLLM on `127.0.0.1:8000` and exposes it
  through ngrok. For the 9B, split it across both GPUs (tensor parallel 2).
- Secrets come from Kaggle secrets (`NGROK_AUTHTOKEN`, `PILOT_API_KEY`). Never
  put them in the file or the logs.
- Watch the kernel log for these markers: `SERVER_READY`, `TUNNEL_READY`,
  `MODEL_URL=`, `TUNNEL_OK`, `FATAL=`.
- The free static ngrok domain is blocked from this dev machine, so each boot gets an
  ephemeral `*.ngrok-free.app` URL.
- Cold start, queueing and retries: `docs/handoff-kaggle-fast-start.md`.

### Run a live seed
```
POKELLMON_LLM_URL=https://<tunnel>/v1 POKELLMON_LLM_KEY=... POKELLMON_LLM_MODEL=Qwen/Qwen3.5-4B \
.venv/bin/python -u spike/live_llm.py --tag <tag> --seed 1 \
  --temperature 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5 --repetition-penalty 1.0 \
  --max-model-calls 400 --max-steps 900 --max-seconds 1200
```
- Use `--smoke` for a short check, `--no-live` for no browser, and `--start`
  for a named state from `states/` (default `bedroom`).
- The script's built-in sampling defaults are greedy. The values above are the
  model card's instruct settings, which the recent runs used. **Sampling is the
  user's call.**
- The live view opens at `http://127.0.0.1:8765` and runs at 1x with audio.

### Watch and replay
```
.venv/bin/python spike/dashboard.py --port 8790
```
- The dashboard lists every run in `states/pilot`. `/play/<tag>` replays one
  and `/live` shows the current run.
- For quick log reading, load the jsonl and print `step`, `observed_map`,
  `call`, `result`, plus `planner_trigger` and `planner_raw` on planner rows.

### Other tools
- `spike/planner_bench.py` runs the planner offline on 8 recorded cases, with
  N samples each.
- `spike/executor_bench.py` does the same for the executor.
- `spike/loop_calibration.py` tunes the loop-check constants on old logs.
- `spike/route_to_brock.py` and `spike/routes/` hold the scripted reference
  route.

### Writing a handoff (Claude)
- One change set per handoff. Bump `prompt_version`.
- End with checks to add to `check_all.py`.
- Include an anti-cheat table for anything that touches what the model sees or
  does: information, choice, input.
- Add a row to `STATUS.md`.
- No sampling advice unless asked.

### Committing (agent)
- Small commits on `main` with short imperative subjects.
- Before every commit, run the forbidden-file check in `docs/git-handling.md`.
- Claude never commits.

## 8. What comes next

1. **Finish A2**
   (`docs/handoff-a2-continuity-objective.md`):
   - fix the "waiting for the planner" stall;
   - complete sections A–F;
   - get `check_all.py` green at `0.10-provisional`;
   - write one agent-log entry.
2. **Live seeds on 0.10:**
   - 4B seed 1, and 9B seed 1 if Kaggle quota allows.
   - Same settings for both models.
   - Read the trace for continuity across map changes, objective churn,
     grounding refusals and the lab loop.
3. **Scripted stand-in ladder:**
   1. scripted objective and target;
   2. scripted objective, model target;
   3. all model.

   The first rung that collapses shows the weak level. Rung 1 also proves the
   pipeline can reach Viridian at all.
4. **Only then:** baselines (base 4B, best-of-N, scripted oracle), then the
   SFT data pipeline.
   - Training a 9B LoRA needs about 22 GB (Unsloth's figure), so a rented
     24–48 GB card at roughly $1–3 per run. The 4B fits a free T4.
   - Kaggle's two T4s can *serve* the 9B (fp16, tensor parallel 2), but cannot
     train it on one card.

## 9. Where things live

| What | Where |
|---|---|
| Status tracker (Claude keeps it current) | `STATUS.md` |
| Original planning summary, user profile | `CLAUDE.md` |
| This handoff | `docs/handoff-project.md` |
| Current change set | `docs/handoff-a2-continuity-objective.md` |
| Specs | `docs/harness-spec.md`, `docs/situation-spec.md`, `docs/milestones.md` |
| Past handoffs and analyses | `docs/handoff-*.md`, `docs/run-analysis.md`, `docs/model-cognitive-load-summary.md`, `docs/problem-planner-heartbeat.md` |
| Agent's log and evidence | `docs/agent-log.md` (newest first), `spike/FINDINGS.md` |
| Code and scripts | `src/pokellmon/`, `spike/` |
| Run logs, states, live registry (never committed) | `states/pilot/`, `states/`, `states/live/` |
| ROM and pret sources (never committed) | `scratch/rom/`, `scratch/pret/` |
