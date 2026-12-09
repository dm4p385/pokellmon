# pokellmon explorer: design

Status: approved for build (the user handed the build over on 2026-12-10, "operate autonomously till you finish building the explorer"). Decisions marked **(call)** are mine, not the user's.

## 1. Why

The user: "this explorer is genuinely the only way this project succeeds". Without it, the evals, datasets and labels are a black box. Two previous mockups were rejected: v1 was a summary view; v2 was "data slop on a html file". The explorer is an **audit tool**. The user should be able to check the work themselves instead of asking. It must also make sense to an outsider who knows the problem statement.

## 2. Questions it must answer (acceptance criteria)

Each must be answerable by clicking through **real data**, from an aggregate down to one step.

1. **What does each eval do?** Each eval page states the task, the scoring rule (quoted from `docs/eval-v3.md`), the arms with a one-line gloss each, the sample size, what the eval cannot show, and one real case to watch.
2. **Is the solver right?** At any battle decision: each offered action with its win rate over N paired draws, with error bars. It must label the method (clairvoyant portfolio vs honest open loop, draws, depth), show honest values where `scratch/research/clair_*.json` has them, and mark labels the honest check flags as significantly worse.
3. **Where does the teacher (SubQ) fail?** Failures grouped by situation (battle, dialogue, door, gift prompt, go_to, talk_to, choose, ...), each linking to the step.
4. **Is the eval scenario realistic?** Generated worlds rendered as tile maps (terrain, warps, people, signs, the player's path). Battles are rendered with both parties.
5. **Is anyone cheating?** At every step, show "what the player could see" next to "what the model or solver got". Known hidden inputs are labelled as such: exact enemy HP, future RNG (clairvoyant solver), quest oracle scores. v1 does not promise automatic leak detection.
6. **Which method works where, and by how much?** Per-eval paired comparisons, given as counts in words first, then the effect with its 95% CI. Breakdowns by situation. A two-arm compare on one case that jumps to the first divergence.
7. **Is the data honest?** Every number has a source drawer (file, row, commit, rule, n). Replays are verified against the recorded run, and a mismatch shows a red banner instead of a wrong timeline. Missing data says "not recorded" instead of staying blank.

The rest of the question catalogue (simulator fidelity ledger, before/after SFT, filtering bias, label triviality, loops, cost per milestone) is phase 3. The data model must not block it.

## 3. Approaches considered

| Approach | Trade-off | Verdict |
|---|---|---|
| A. Custom local web app over a replay service | Highest fidelity: game panels, solver bars, arm lanes. Costs the most to build. Static export for sharing | **Chosen** |
| B. Emit Inspect (UK AISI) logs, use `inspect view` | Cheap and shareable, but no game panels, no arm lanes, no per-step reference labels | Possible later as an extra export |
| C. Docent / Zeno | Zeno is archived; Docent is hosted-first. Neither renders game state | Rejected |
| D. Static HTML page (the rejected mockups) | Cannot seek, cannot replay, cannot scale to 40k steps | Rejected |

Sources: `scratch/research/explorer-prior-art.md`, `explorer-ux.md`, `explorer-data-audit.md`.

## 4. Architecture

```
states/ (JSONL, seeds, snapshots)            explorer/web (Vite + React + TS)
        |                                            ^
        v                                            | JSON over HTTP (GET only)
explorer/index.py   -> states/explorer/index.json    |
explorer/adapters/* -> replay through spike/ code -> explorer/server.py (stdlib, port 8771)
                     -> states/explorer/cache/<source>/<case>/<arm>.json (verified timelines)
explorer/export.py  -> static bundle: same JSON paths + built web app, synthetic sources only
```

- **Backend (call):** Python stdlib `ThreadingHTTPServer`, the same as `src/pokellmon/liveview.py`, so no new Python dependencies. It runs with `.venv/bin/python -m explorer.server`. The port is 8771, because 8766–8770 are taken.
- **Replay, not re-logging:** synthetic cases are rebuilt from the seed plus the recorded replies, through the existing functions (see the audit). Every rebuilt timeline is verified against the stored outcome, labels, steps and progress. It is cached under `states/explorer/cache/`, which is git-ignored with the rest of `states/`.
- **Frontend (call):** Vite, React 18 and TypeScript in `explorer/web/`. `node_modules/` and `dist/` stay inside the repo and are git-ignored. Routing goes through the URL hash, so the static export works on any host. Charts and maps are hand-written SVG, with no chart library.
- **Static export (call):** every API path is a plain `GET /api/....json`. `export.py` writes the same files for public sources plus the built app, so the app reads either the live server or static files. FireRed sources are filtered out in the index (`public: false`), never in the UI.
- **Expensive values** (solver valuations along the 9B's own E5 path, E2 prefixes) are precomputed by screen jobs into `states/explorer/precomputed/` and joined in. The UI labels them with the config that produced them.

## 5. Sources (what the index covers)

`id`, then the replay path for each.

| id | Kind | Public | Replay |
|---|---|---|---|
| `e5` whole battles (`states/eval/battle_whole`) | battle | yes | `eval_battle_whole.play_model` with stored actions for model arms; `battle_solver.play_policy` for random/rule/heal; solver arm from `play_policy(..., "solver")` (slow, precompute) |
| `e5h` hard battles (`battle_whole_hard`) | battle | yes | same |
| `sft_battle_solver`, `sft_battle_solver_hard` | battle | yes | `new_game(scenario)` + `replies_before`; solver values stored per decision; honest values from `clair_*.json` |
| `e2` battle states (`battle_sim*`) | battle point | yes | `make_scenario` + prefix (prefix not stored: re-run the key once, cache) |
| `e3` episodes (`episodes_v4/<arm>`) | world | yes | `gen_sft_planner.play_seed` with a ReplayArm (model arms) or `eval_episodes.make_arm` (cheap arms), hooked at `harness._record`; battle calls recorded once with `eval_executor.recorded_battles` |
| `e7` executor points (`executor_v3b`) | executor point | yes | `Runner.load_memory(stem)`; `worldgen_version=1` |
| `sft_planner_*` worlds | world | yes | the same as E3 (prompts stored) |
| `sft_executor_*` (+ `executor_subq_*` labels) | executor point | yes | snapshot restore; version 1 for v1/v2, version 2 for v3 |
| `e6`, `e1`, `e4` FireRed | various | **no** | phase 3: stored prompts and decisions only, local only |

Traps the adapters must handle (from the audit):
- **E5 duplicate battle rows:** 113 seeds have two `kind=battle` rows. Match the report (first row per seed) and surface the duplicate.
- **Worldgen version missing in older sets:** use per-directory defaults.
- **`solver_fast` wall-clock caps:** record the battle calls on the first replay.
- **Pickles are a cache only:** if a restore fails, rebuild from the seed.
- **Commit:** record and show the commit for every case.

## 6. Data contract (the JSON the frontend reads)

The TypeScript source of truth is `explorer/web/src/types.ts`, mirrored by `explorer/schema.py` (TypedDicts). Summary:

```
GET /api/overview.json
  { project: {title, blurb}, sources: SourceSummary[] }
SourceSummary { id, title, group: "eval"|"dataset", kind: "battle"|"battle_point"|"world"|"executor_point",
  question, public, n_cases, arms: ArmSummary[] }
ArmSummary { id, label, role: "model"|"teacher"|"reference"|"baseline"|"label_source", gloss, n, score?: Stat }
Stat { value, lo?, hi?, n, unit: "rate"|"points"|"count"|"fraction", source: SourceRef }
SourceRef { file, rows?: string, rule?: string, commit?: string, note?: string }

GET /api/source/<sid>.json
  { summary: SourceSummary, explain: {what, scoring_rule, rule_source, cannot_show[], arms_gloss},
    comparisons: Comparison[], breakdowns: Breakdown[], cases: CaseRow[] }
Comparison { a, b, metric, n, both, only_a, only_b, neither, diff: Stat, verdict: string }  // paired
Breakdown { by: "situation"|..., rows: {key, label, per_arm: {[arm]: Stat}}[] }
CaseRow { case_id, title, tags: string[], situation?, per_arm: {[arm]: ArmCaseSummary} }
ArmCaseSummary { outcome: string, ok: boolean|null, score?: number, steps: number,
  bad_steps: number, first_bad_step?: number, first_divergence?: number, error?: string, flags: string[] }

GET /api/case/<sid>/<case_id>.json
  { sid, case_id, title, setup: Setup, arms: string[], world_ref?: string }
Setup = BattleSetup { kind:"battle", trainer, player: Mon[], enemy: Mon[], bag: Item[], seed }
      | WorldSetup { kind:"world", seed, worldgen_version, quest_steps: string[], start_map }

GET /api/timeline/<sid>/<case_id>/<arm>.json
  { sid, case_id, arm, verified: {ok, checks: {name, recorded, replayed, ok}[]}, commit,
    recorded: ArmCaseSummary, steps: Step[], notes: string[] }
Step { i, t_label, role: "planner"|"executor"|"battle"|"scripted"|"auto", decision: boolean,
  seen: { prompt: string|null, prompt_missing?: string, screen_text?: string },
  reply: { raw: string|null, reasoning: string|null, reasoning_missing?: string, parsed: string|null,
           valid: boolean|null, error?: string },
  result: { text: string, events: {type, text}[] },
  state: BattleState | WorldState,
  hidden: { label, value }[],          // inputs the player could not see (exact enemy HP, RNG, oracle scores)
  judgement?: Judgement, source: SourceRef }
BattleState { kind:"battle", turn, player: SideState, enemy: SideState, bag: Item[], log: string[], outcome?: string }
SideState { name, active: number, party: Mon[] }
Mon { species, level, hp, max_hp, status?, moves: {name, pp?, max_pp?, type?, power?}[] }
WorldState { kind:"world", map: string, map_name, x, y, facing?, path: [x,y][], flags: string[],
  quest_progress?: number, party: Mon[], target?: string, situation?: string }
Judgement = SolverJudgement { kind:"solver", method: {name, clairvoyant: boolean, draws, depth, policies?},
               actions: {action, label, wins, draws, win_rate, lo, hi}[], best, chosen, verdict: "best"|"ok"|"wrong"|"unknown",
               rule, honest?: {method, actions, best, verdict} }
          | OracleJudgement { kind:"oracle", scores: {label, score}[], chosen, best, accepted, rejected_reason? }
          | CandidateJudgement { kind:"candidates", candidates: {call, accepted, progress, correct, reason}[], chosen, correct }

GET /api/world/<sid>/<version>/<seed>.json   static world: maps{key: {name,width,height,terrain[],warps,objects,signs}}, people, quest
GET /api/compare/<sid>/<case_id>/<a>/<b>.json   { aligned: [ia, ib][], first_divergence, summary }
```

Rules:
- Every displayed number carries a `SourceRef`.
- Missing data uses `*_missing` strings ("reasoning not recorded: thinking was off"). Null is never left unexplained.
- `hidden` lists the inputs a human player could not see. The UI shows it in a separate "Not on screen" box.

## 7. Screens

Hash routes, all deep-linkable:

1. `#/`: **Home.** The problem in three sentences, the pipeline (world generator, simulator, harness, arms, evals, training data, SFT), one line per eval with its plain question and the leader with CI, and links to datasets and audits.
2. `#/s/<sid>`: **Source page.** What it measures, the scoring rule, arms with glosses, "what this cannot show", and paired comparisons as words, then CI, then a dot strip. Breakdown by situation. Below that, the case table: words not tiles, sortable and filterable (outcome per arm, arms disagree, situation, has bad steps), each row linking to the interesting step.
3. `#/s/<sid>/c/<case>/a/<arm>/step/<n>`: **Case replay.**
   - **Header:** case setup and verification status.
   - **Scrubber and key controls:** ← → for step, Shift+arrows for the next bad step.
   - **Strips on one step axis:** the judgement strip (best, ok, wrong), a curve (HP for battles, quest progress for worlds), and event marks.
   - **Four panels:**
     - WORLD (battle panel or tile map with path);
     - MODEL (prompt shown as the model saw it, raw reply, reasoning or a "not recorded" note, parsed action);
     - WHAT HAPPENED (result text and events);
     - REFERENCE (solver bars with honest overlay, oracle scores, or candidate effects), with the rule text.
   - A **Not on screen** box.
   - A **Debug** drawer (raw row, file, row, commit).
4. `#/s/<sid>/c/<case>/compare/<a>/<b>`: **Compare.** Two lanes aligned by step. The header says where they agree, jumps to the first divergence, and shows the outcome of each. Caveat line: after the arms diverge, steps are not like-for-like.
5. `#/audit/solver`: **Solver audit.** Every labelled battle decision with stored (clairvoyant) and honest values. Filter to "label significantly worse under honest", and open into the case replay.

Phase 3: fidelity ledger page, SFT before/after, dataset health (label mix, trivial labels, duplicates), FireRed private pages.

## 8. Build order

1. **Contract and skeleton** (this commit): types, schema, server skeleton with an adapter registry, web skeleton.
2. **In parallel, in worktrees:**
   - **(a) Battle backend:** e5, e5h, sft_battle_solver(_hard), the solver audit.
   - **(b) World backend:** e3, e7, sft_planner_*, sft_executor_*.
   - **(c) Frontend:** all screens against the contract, using dev fixtures marked as such.
   - **(d) Precompute jobs:** E5 model-path solver values, as screen jobs.
3. **Integrate:** merge, run the server against real data, and walk every acceptance question on a specific case through a browser.
4. **Static export** of public sources, plus write-up notes.

## 9. Non-goals and anti-goals

- **Non-goals:** live run monitoring (`liveview.py` exists); editing data; automatic leak detection in v1.
- **Anti-goals:**
  - summary tiles with packed encodings;
  - any illustrative or invented number;
  - a timeline shown without verification;
  - FireRed data in a public export;
  - regenerating any dataset (reading and replaying only).
