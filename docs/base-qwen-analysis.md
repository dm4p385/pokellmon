# Base Qwen on Pokellmon: run analysis and design handoff

Date: 2026-11-18. Scope: the live base-model runs on 2026-11-17, what failed, and
the planner/executor design question. Written so a stronger agent can pick this
up without reading the chat history. State when written: `HEAD 0ea0bdb`,
prompt `0.4-provisional`.

Repo: `<repo>`.
Model: `Qwen/Qwen3.5-4B` (base, no fine-tune), served by vLLM 0.34.0 on Kaggle
T4 x2, fp16, tensor parallel 2, 8K context. Prompt version `0.4-provisional`
(the runs in section 3 used `0.3-provisional` except the last one).

## 1. The project in one paragraph

Pokellmon is an emulator harness for Pokemon FireRed. A model plays through a
small typed tool API (`walk_to(x, y)`, `walk_to_map(name)`, `interact()`,
`face()`, battle tools, `advance()`, `choose()`), one call per decision. The
harness reads game state, renders an observation (ASCII local map, party, bag,
journal, recent calls), validates every call, executes it, and logs the result.
A separate planner prompt is triggered at start, on stalls and on progress; it
writes a strategy, subgoals (hard checks) and a plan. The thesis is that a good
harness can let a small base model play; the alternative is SFT.

## 2. What is built and working

- Emulator + state reading, buttons-only tools, collision-aware navigation,
  warp/exit handling, dialogue/battle handling.
- Observation with a seen-only local map, NPC/sign/warp glyphs, party, bag,
  text journal, recent calls.
- Planner triggers (`start`, `stall`, `step failed twice`, `progress`,
  `whiteout`, `subgoal done`) and a fixed subgoal-check menu.
- Runner with checkpoint tracking, idle frames (`game_clock=run`), safety caps,
  per-step JSONL logs, manifests.
- Live view (1x, game runs while the model thinks) and a replay server that
  regenerates footage from a run log.
- OpenAI-compatible `LLMPolicy`, keep-alive transport, Kaggle server with the
  model on a private dataset (`/kaggle/input/pokellmon-qwen35-4b`).

Interface reliability is not the problem: **0 invalid calls in 680 executor
calls** across the four runs below.

## 3. The runs

| Tag | Prompt | Start | Temp | Steps | Calls (exec+planner) | Valid | Tool err | Latency mean | Stop | Checkpoints | Final |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `qwen_long3_bedroom_t0` | 0.3 | bedroom | 0.0 | 223 | 223+3 | 1.000 | 25.1% | 669 ms | tokens (200K) | C0 (already set) | house 2F `(6,7)` |
| `qwen_long3_rival_t0` | 0.3 | route_05_rival | 0.0 | 178 | 176+4 | 1.000 | 2.3% | 716 ms | calls | **C6 new** | Pallet Town `(7,14)` |
| `qwen_long3_viridian_t0` | 0.3 | route_06_viridian | 0.0 | 117 | 117+3 | 1.000 | 0.0% | 725 ms | calls | none new (C8 already set) | Viridian `(25,32)` |
| `qwen_long4_rival_t0` | **0.4** | route_05_rival | 0.0 | 165 | 164+9 | 1.000 | 29.3% | 767 ms | tokens (200K) | none new | Oak's lab `(11,12)` |

Raw logs: `states/pilot/<tag>.jsonl` (gitignored, contain prompt text).
Stats/manifests: `spike/pilot/<tag>_stats.json` / `_manifest.json` (committed).

### 3.1 What the model can do

- Leave Oak's lab through the warp at `(6,12)` — the named-exit/warp fix — and
  earn C6 in the 0.3 rival run.
- Read the map, walk to seen tiles, avoid obstacles, retry after an error.
- Open a dialogue and advance it once.
- Produce syntactically valid tool calls every time.

### 3.2 What it cannot do

Every run ends in a two-tile oscillation:

| Run | Tiles that dominate | Share |
|---|---|---:|
| bedroom | `(6,6)` 60, `(6,7)` 110, `(6,8)` 53 | 100% of 223 |
| rival (Pallet Town) | `(7,13)` 73, `(7,14)` 73 | 147 of 178 steps |
| viridian | `(25,31)` 58, `(25,32)` 58 | 116 of 117 steps |
| rival 0.4 | `(11,11)` 54, `(11,12)` 62 | 116 of 165 steps |

None of the runs uses `interact()` to talk to an NPC or open a door after the
first few steps. None uses `walk_to_map` in execution (only in rejected plans).

## 4. The key failure, in detail

> Correction (2026-11-18): the handoff `docs/handoff-harness-v05.md` establishes
> that Pallet Town's south edge is **water** (Route 21), and the real route is
> **north to Route 1 `(3,19)`**. The `down -> unvisited exit` line was a
> harness bug (`exits_seen` listed a connection without checking walkability).
> The lesson below is therefore "it failed to explore north", not "it should
> have gone south". The rest of the step-40 evidence stands.

### 4.1 Pallet Town, step 40 (0.3 rival run)

The model had entered Pallet Town at step 28 and earned C6. At step 40 its
prompt contained:

```
Location: Pallet Town (7, 14)
...
map Pallet Town pos (7, 14) seen 58%
   ...
  13 # # . . . . . . . . . . . # #
  14 # # . . . S . P . . . . . . .
  15 # # . . . . . . . . . . . . .
   ...
P you  . walk  # block  G grass  W water  I ice  D door/warp  N npc  S sign  ? unseen
exits: warp (16, 13) -> Oak's lab; down -> unvisited exit
```

- The exit is explicitly named: **down -> unvisited exit**.
- `(7,15)` is seen, walkable and one step south.
- Over the next 137 steps the model targeted only `(7,14)`, `(7,13)`, `(6,12)`
  and `(7,12)`. **It never targeted any tile with `y >= 15`.**
- It never called `walk_to_map`; it never attempted the exit.

This is not missing information. The exit cue, the map, the position and a
legal one-step move were all present.

### 4.2 The model is local, not one-tile by limitation

`walk_to(x,y)` already paths to any **seen** tile. In the same run, step 31:

```
from (16,14)  walk_to(7,14)  -> ok: reached (7,14)     # 9 tiles in one call
```

But across 172 `walk_to` calls in that run, the Manhattan distance from the
previous tile was:

| Distance | Calls |
|---:|---:|
| 1 tile | 170 |
| 2 tiles | 1 |
| 9 tiles | 1 |

Bedroom: 121 at 1 tile, 98 at 2, two at 3. Viridian: 115 at 1, one at 4.
So the model *can* jump to a far seen tile, but almost never chooses to. The
limitation is the policy, not the pathfinder.

### 4.3 The seen-only rule creates a real catch-22 at map edges

`walk_to` rejects unseen targets. `walk_to_map(name)` is gated to maps the game
has actually named (unvisited exits are hidden). So when an exit is a
*direction* rather than a visible tile, the model must walk to the furthest seen
tile toward it, reveal the next row, and repeat. That is a multi-step inference
a 4B model does not make. One direction-based action would collapse it.

### 4.4 The planner was blind, then hollow

**0.3:** all 10 planner calls across the three runs were rejected. The prompt
told the model to write `reach_new_map()` / `reach_map(arg place)`, while the
validator expects the bare check name plus an `arg` field. The executor never
had a plan. This was a harness bug, fixed in 0.4.

**0.4:** 3 plans were adopted (steps 11, 23, 34) and 6 rejected (step 0 invalid
JSON, five later calls missing `reach_map`'s `arg`). The adopted plans are
ungrounded:

- step 11/23: “Navigate from Oak's lab to the nearby gym…”, plan
  `walk_to(7,4)`, `walk_to(7,5)`, … — local tiles in the lab.
- step 34: “Navigate from Oak's lab to the Viridian City Gym…”, plan
  `walk_to(7,3)`, `walk_to(7,2)`, `walk_to(7,1)`, `walk_to(7,0)`,
  `walk_to(7,-1)` — the last target is out of bounds.

The planner prompt does **not** receive the `local_map` block. The executor
sees the room; the planner does not. It plans from place names it cannot see.
That is the single clearest harness gap.

The `strategy` field is advisory prose and was empty or generic. On stalls the
planner re-emitted essentially the same plan; it was never required to state
what changed.

### 4.5 The model gets no progress signal

The prompt has no checkpoint or progress line. C6 was earned and the model was
never told. From its observation, entering Pallet Town and pacing in a room are
the same kind of event.

## 5. Diagnosis

1. **The harness is necessary and works at the interface layer.** It enabled the
   first map transition, the warp, the dialogue and 100% valid calls.
2. **Strategy never actually drove a run.** The planner was blind and its plans
   ungrounded; the executor chose local tiles regardless.
3. **The action space is too low-level for a 4B model at map boundaries.**
   Leaving a room costs 20–30 decisions; a direction-based affordance is
   missing.
4. **There is no progress/reward feedback** to reinforce a correct transition.
5. **Prompt nudges do not fix a local policy.** The 0.4 loop-breaking line was
   ignored; 70% of that run was still two tiles.

## 6. Design constraints (from the project owner)

- Do **not** have the harness compute the target and put `walk_to(7,19)` in the
  prompt. That takes the decision away from the model and defeats the point.
- The **planner** decides strategy, objective and POIs (NPC, sign, item, exit,
  explore). The **executor** decides how to execute with the available tools.
  The **harness** provides information, legality, validation and feedback.
- Affordances (new verbs) are allowed. Answers (computed targets) are not.
- Keep the base model, prompt-driven; SFT is a later step, not a substitute for
  a correct harness design.

## 7. Proposed design

### 7.1 Planner

- Give `render_planner` the same `local_map` block the executor sees. It is
  information, not a decision.
- Require **grounded, concrete objectives** per subgoal: “talk to the NPC at
  (6,10)”, “take the south exit”, “read the sign at (5,11)”, “explore the
  nearest unseen edge”. Do not accept named places that no in-game source has
  named.
- On a stall, require a **revised strategy**: state what failed and what
  changes. Repeating the same plan should be rejected.
- Let the planner choose the POI freely. The harness must not choose it.

### 7.2 Executor

- Keep `walk_to` for seen tiles.
- Add direction-based verbs so the model can express an intent it already chose:
  - `explore(direction)` — walk in a direction until blocked or the map changes.
  - `walk_to_exit()` — use the nearest seen warp/exit, when the plan targets an
    exit.
- Do not put computed targets in the prompt. The model chooses “south”; the
  harness executes it safely.
- Show facts, not directions: `Progress: C6 reached - left Oak's lab`, party,
  exits. No “go here”.

### 7.3 Observation

- Keep the loop `Pattern:` line (last 6 calls, two-tile detection). It is a
  fact, not an instruction.
- Add a progress line for checkpoints/maps already reached.

## 8. Experiments to run (one change at a time)

Baseline A (0.4, temp 0, rival) exists: 165 steps, no checkpoint, 70% two tiles.

1. **Prompt 0.5: planner sees the map + grounded concrete objectives + stall
   revision.** Executor unchanged. Run temp 0, same start/caps. Compare:
   planner adoption, whether the plan references real tiles/POIs, whether the
   executor follows it, maps/checkpoints.
2. **Add `explore(direction)` / `walk_to_exit()`** with the same prompt. Run
   temp 0. Compare: exit taken, steps to leave, loop share.
3. **Temperature 0.8** with the final harness, same start. Compare loop share
   and checkpoint progress. (The earlier temp 0.8 run died on a tunnel after 28
   steps; it was never a fair test.)
4. Only if 1–3 still fail: SFT on successful trajectories.

Metrics to log per run: steps, calls, valid rate, tool errors, latency, idle
frames, tokens, stop reason, checkpoints start vs new, maps visited, unique
tiles, `walk_to` distance distribution, loop share (top-two tiles), planner
calls with adopted/rejected, whether the strategy changed on stall, whether the
pattern line fired.

Controls: same start state, same caps, one change at a time.

## 9. Repro

```sh
# live run (model endpoint from the Kaggle kernel log)
POKELLMON_LLM_URL=<url> POKELLMON_LLM_KEY=<key> \
  .venv/bin/python -u spike/live_llm.py \
  --tag qwen_long4_rival_t0 --start route_05_rival --temperature 0.0 \
  --max-model-calls 300 --max-steps 900 --max-seconds 900 \
  --max-tokens 400000 --port 8782

# replay a finished run at 1x (frames regenerated, deterministic)
.venv/bin/python spike/live_replay.py \
  --run states/pilot/qwen_long3_rival_t0.jsonl \
  --manifest spike/pilot/qwen_long3_rival_t0_manifest.json --port 8781
```

Checks: `spike/check_all.py` (non-full) or `--full`. Prompt text and samples:
`spike/prompt_samples.txt`; observation samples:
`spike/observation_samples.txt`.

Kaggle: `spike/kaggle/serve_qwen.py` + `spike/kaggle/kernel-metadata.json`.
The model dataset `<kaggle-user>/pokellmon-qwen35-4b` is private and confirmed
queryable; `serve_qwen.py` prefers `/kaggle/input/pokellmon-qwen35-4b` when it
exists, else `Qwen/Qwen3.5-4B`.

Secrets: see local notes, not in the repo. Never print or commit the token or
key. ROM, saves, states
and `states/pilot/*.jsonl` are gitignored.

## 10. Open questions for the stronger agent

1. How should the planner express a POI so the executor can act on it without
   the harness choosing the tile? (Tile coordinates? Glyph references? “the NPC
   in front of you”?)
2. Is `explore(direction)` enough, or is a `walk_to_exit()` that uses the exits
   line too much scaffolding?
3. Should the planner and executor be the same model with two prompts (current)
   or a stronger planner model with the same executor?
4. What is the benchmark’s definition of progress — checkpoints, maps, badges,
   or a scripted route? The current checkpoints C0–C14 are independent story
   flags, not a ladder.
5. When does a harness improvement become “the harness is playing”? The project
   needs an explicit line.

## 11. Files worth reading

- `src/pokellmon/observation.py` — observation blocks, caps, `render_planner`
  (no `local_map`), recent window.
- `src/pokellmon/prompts.py` — executor/planner prompts, prompt version, tool
  specs.
- `src/pokellmon/output.py` — validators, seen-only `walk_to`, subgoal checks.
- `src/pokellmon/plan.py` — check menu, plan/subgoal structures.
- `src/pokellmon/runner.py` — triggers, caps, checkpoints, logging.
- `src/pokellmon/navigation.py` — pathing, warps, named exits.
- `spike/live_llm.py` — live pilot, `TunnelPolicy`, tags.
- `spike/live_replay.py` — deterministic replay for clips.
- `docs/run-analysis.md` — clip sheet and run inventory.
- `spike/FINDINGS.md` — harness findings, including the vLLM/T4 and ngrok
  transport notes.
