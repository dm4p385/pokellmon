# pokellmon explorer

An audit tool for the evals and the training data: pick an eval or dataset, a
case and an arm, and replay it step by step with the game state, the exact
prompt, the reply, what the harness did and how the step was scored.

Design: `docs/superpowers/specs/2026-12-10-explorer-design.md`.
Data contract: `explorer/web/src/types.ts`.

## Run

    cd explorer/web && npm ci && npm run build && cd ../..
    .venv/bin/python -m explorer.server            # http://127.0.0.1:8771/

Dev UI with hot reload: `cd explorer/web && npm run dev` (port 5180, proxies
`/api` to 8771). Fixture mode (no backend): `VITE_FIXTURES=1 npm run dev`.

## How it works

- `explorer/adapters/`: one adapter per source. Battle sources (`battle*.py`:
  E5, E5-hard, the solver battle labels, the solver audit), world sources
  (`world*.py`: E3, E7, planner and executor training sets) and FireRed
  sources (`firered.py`: E6, E1, E4; private, never exported).
- Synthetic cases are rebuilt by replaying the seed with the recorded replies
  through the existing `spike/` code; every replay is checked against the
  recorded run and a mismatch is shown as a red banner, never hidden.
- Verified timelines are cached under `states/explorer/cache/`; slow solver
  values are precomputed by `explorer/precompute_battle.py` into
  `states/explorer/precomputed/` (resumable; run in screen).
- `explorer/export.py` writes a static copy of the public sources plus the
  built app for sharing; it refuses to write a private source.

## Tests

    .venv/bin/python -m unittest discover -s explorer/tests -t . -v

The numbers tests assert the explorer's scores equal the existing eval report
functions; the contract tests check every payload against `types.ts`.
