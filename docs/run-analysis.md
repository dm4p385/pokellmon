# Base-Qwen run inventory and clip guide (2026-11-17)

Short analysis of the three long base-Qwen runs, with replay commands and the
moments worth clipping. Prompt version `0.3-provisional` for these runs; the
planner fix that becomes `0.4-provisional` is described at the end.

## What is recorded

| Run | Raw step log (gitignored) | Stats | Manifest | Video |
|---|---|---|---|---|
| `qwen_long3_bedroom_t0` | `states/pilot/qwen_long3_bedroom_t0.jsonl` | `spike/pilot/qwen_long3_bedroom_t0_stats.json` | `..._manifest.json` | none |
| `qwen_long3_rival_t0` | `states/pilot/qwen_long3_rival_t0.jsonl` | `spike/pilot/qwen_long3_rival_t0_stats.json` | `..._manifest.json` | none |
| `qwen_long3_viridian_t0` | `states/pilot/qwen_long3_viridian_t0.jsonl` | `spike/pilot/qwen_long3_viridian_t0_stats.json` | `..._manifest.json` | none |

- Every step is logged, including prompt, raw reply, tool call, result,
  position, checkpoints and idle frames.
- No video was captured for these runs; one 25 s browser recording was started
  during the bedroom run but never finalized.
- Video is not lost: replay regenerates frames from the game state and the
  recorded calls, at 1x with the same pacing and audio. It does not use
  snapshots taken during the run.
- Screenshots exist only where they were taken by hand; assume none per step.

## Replay a run

```sh
# rival (best material)
.venv/bin/python spike/live_replay.py \
  --run states/pilot/qwen_long3_rival_t0.jsonl \
  --manifest spike/pilot/qwen_long3_rival_t0_manifest.json \
  --port 8781

# bedroom
.venv/bin/python spike/live_replay.py \
  --run states/pilot/qwen_long3_bedroom_t0.jsonl \
  --manifest spike/pilot/qwen_long3_bedroom_t0_manifest.json \
  --port 8782

# viridian
.venv/bin/python spike/live_replay.py \
  --run states/pilot/qwen_long3_viridian_t0.jsonl \
  --manifest spike/pilot/qwen_long3_viridian_t0_manifest.json \
  --port 8783
```

Open `http://127.0.0.1:<port>/`, use the slider to jump to a step, press PLAY,
and record the browser tab. The replay is deterministic: the live check asserts
the replayed final hash matches the run (`7eba6ee75c1bafc3` in `live_check`).
Logs contain game text; they are gitignored and should not be published.

## Clip sheet

### Rival — `route_05_rival`, 178 steps, C6 earned (the good one)

| Steps | What happens | Clip idea |
|---|---|---|
| 0–8 | paces `(7,4)/(7,5)` in Oak's lab | establishing shot, "the model is thinking" |
| 10 | `interact()` → `nothing to interact with` | small failure beat |
| 19–27 | walks straight down column 6, `(6,4)` → `(6,11)` | the "it found a path" montage |
| **28** | `walk_to(6, 12)` → `ok: entered Pallet Town`, map jumps to `(16,13)`, **C6 flips true** | the money shot |
| 29–30 | dialogue opens, first `advance()` works, second errors | comedy beat |
| 31–177 | 147 steps pacing `(7,13)/(7,14)` | 8 s of loop, then cut |

Stats: 176 model calls, valid 1.000, tool errors 2.3% (5), latency 716 ms mean.
Checkpoints at start: C3/C4/C5/H1/H2. New: **C6**.

### Bedroom — 223 steps, C0 only (the failure case)

| Steps | What happens | Clip idea |
|---|---|---|
| 0 | `walk_to(6, 5)` → `target (6, 5) is blocked` | the door refusal |
| 1–12 | starts the `(6,6)/(6,7)` two-tile loop | loop begins |
| 200–222 | still the same loop | before/after, 200 steps later |

Stats: 223 calls, valid 1.000, tool errors 25.1% (56: 30 blocked, 24 outside).
Stopped on the 200K-token cap, not the clock.

### Viridian — 117 steps, no new checkpoint (the "looks fine, goes nowhere" case)

| Steps | What happens | Clip idea |
|---|---|---|
| 0–10 | one step to `(25,35)`, then the `(25,31)/(25,32)` loop | "zero errors, zero progress" |
| 109–116 | still looping, 0 errors | the punchline |

Stats: 117 calls, valid 1.000, tool errors **0.0%**. C4/C5/C8/H1/H2/H3 were
already set in the starting save, so "highest C8" is not progress.

## Short analysis

- **Tool syntax is solid.** 516 executor calls, **0 invalid calls**. Every reply
  was a parseable tool call; the model understands the interface.
- **Navigation works; exploration does not.** It reaches seen tiles, takes a
  warp, opens a dialogue, then settles into a two-tile oscillation.
- **The start state dominates.** Bedroom: 3 tiles touched. Rival: 18 tiles
  across two maps and one new checkpoint. Viridian: 3 tiles, no new checkpoint.
- **Every planner reply was rejected.** All 10 calls (start/stall/progress)
  failed validation. The 0.3 prompt told the model to write
  `reach_new_map()` / `reach_map(arg X)`, but the validator wants the bare
  check name plus an `arg` field. The executor therefore never had a plan.
  This is a harness prompt bug, not a Qwen planning failure.
- **Costs.** 469,585 prompt tokens / 6,832 completion tokens; 12m16s of model
  time; 21,531 idle frames (~359 s of game time while thinking).
- **Prompt 0.4 fix.** The planner block now shows the exact JSON shape
  (`"check": "reach_map", "arg": "place name"`, `"check": "reach_new_map"`) and
  the executor gets one loop-breaking line. `prompt_check` and `llm_check` pass;
  the next live run uses it.
