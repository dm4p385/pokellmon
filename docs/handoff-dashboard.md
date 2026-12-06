# Handoff: persistent run dashboard + replay from the dashboard

For the implementing agent. Written 2026-11-18. Read
`docs/base-qwen-analysis.md` and the standing rules in
`docs/handoff-roadmap.md` first. Buttons only; no ROM, saves, states or run
logs in git; evidence for every claim; `spike/check_all.py` at the end; one
agent-log entry.

## Problem

`spike/live_llm.py` creates a `LiveView` inside the run process, so the
dashboard dies when the run ends. `spike/live_replay.py` is already a separate
process, but one run per process, with a manual path and port. The user wants
to play every saved run **from the dashboard itself**, and wants the dashboard
to be an independent view rather than a child of the live run.

## Design

Add a persistent `spike/dashboard.py` (stdlib `http.server`, no new deps) on
port `8790` by default:

- `GET /` — index page listing every run in `states/pilot/` that has both a
  `*.jsonl` log and a matching `_manifest.json`. Table columns: tag, start
  map, prompt version, steps, executor calls, highest checkpoint, stop reason,
  run date. A LIVE section at the top that **embeds the active live view in an
  iframe on the index itself** (not just a link), with the run list still
  visible. Poll the registry every 2 s so a new run appears without a manual
  page reload; when it exits, the panel returns to “no live run”.
- `GET /play/<tag>` — ensure a replay child for that tag and return a page with
  the run list, a back link and an **iframe** to the child. The dashboard shell
  stays visible; the replay plays inside the same dashboard.
- `GET /live` — full-page fallback that iframes the registered live view; if
  none, show “no live run”. The index LIVE panel is the primary view.

Replay children:

- Reuse `spike/live_replay.py` unchanged. Spawn
  `python spike/live_replay.py --run states/pilot/<tag>.jsonl
  --manifest states/pilot/<tag>_manifest.json --port <free> --hold 86400`.
- Cache children by tag in a dict; reuse while alive; respawn if the process
  died. Keep the free-port allocation simple (try 8791 upward, check with a
  socket bind).
- The dashboard process must not exit when a child exits. Clean up children on
  SIGINT/SIGTERM.

Live registry:

- In `spike/live_llm.py`, after `LiveView.start()`, write
  `states/live/<tag>.json` with `{"tag", "port", "started", "pid",
  "endpoint", "prompt_version"}`. Remove it in `finally` (or write
  `"finished": true`); the dashboard should show only live entries whose pid
  is alive.
- `states/live/` is gitignored. Do not put the endpoint key in it.

Index data:

- Prefer `states/pilot/<tag>_stats.json` when present (steps, calls,
  checkpoint, stop, run_seconds); fall back to the last row of the JSONL.
- Sort newest first by mtime.

## Constraints

- Do not change the model, prompts, action space, planner or run caps.
- Do not make the dashboard required for a live run: `live_llm.py` must work
  exactly as before if `states/live/` is missing.
- No secrets in the dashboard or registry.
- The dashboard is read-only for runs: it must never delete a log.

## Checks

- A `spike/dashboard_check.py` (wire into `check_all.py`) that:
  - starts the dashboard on a free port with a temp run directory or the real
    one,
  - asserts the index lists at least one known run,
  - asserts `/play/<tag>` returns 200 and an iframe URL,
  - asserts `/live` returns 200 with “no live run” when the registry is empty,
  - starts a `live_replay.py` child through the dashboard and asserts the
    child port answers `/status`,
  - kills the dashboard and leaves no child processes.
- `spike/check_all.py` must pass.

## Done when

- The dashboard survives a finished run and lists it.
- A saved run plays inside the dashboard iframe.
- The live run appears in the LIVE section while it is running, and the entry
  disappears after it exits.
- Evidence: a screenshot or curl output of the index, one replay playing, and
  the live section; the check output; one agent-log entry.
