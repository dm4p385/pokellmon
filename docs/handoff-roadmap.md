# Handoff: roadmap from here to the result

For the implementing agent, guided step by step by the user. This replaces
separate per-task handoffs from here on. Written 2026-11-15. Updated 2026-11-16
after the Step 2 review.

Read first: `STATUS.md`, `docs/harness-spec.md`, `docs/milestones.md`,
`docs/situation-spec.md`, `docs/git-handling.md`, and your last entries in
`docs/agent-log.md`. Where this file and an older handoff disagree, this file
wins. Where this file and `docs/milestones.md` disagree on evaluation, stop and
ask.

**Do one step at a time. Stop at the end of each step and wait for the user to
say "continue".** Some steps also have "stop and ask" points inside them.

Step 1 and Step 2 are complete. Step 2b below is required before Step 3: it
revises the plan schema so H5 does not serialise the old 5-line, hard-check-only
plan. Do not start Step 3 until Step 2b is green. Step 3b (live view) is
required after Step 3 and before Step 4.

## Standing rules (every step)

1. **Buttons only.** Run inputs are button presses. Tools and the runner use
   `Emu(strict=True)`. No memory writes, snapshots or undo during a run. Setup
   (start states, perturbations, fixtures) happens before a run and is logged.
   Fixtures with memory-written parties are for tool checks only, never scored.
2. **No ROM, saves or states in git.** Run the `docs/git-handling.md` step 4
   check before every commit. Be careful with anything that embeds game data.
3. **Ask before downloading or installing anything**, and before any paid API
   call. For paid calls, state the estimated cost first (calls x tokens x the
   price from the provider's official pricing page, with the URL).
4. **Information rule** (`docs/milestones.md`): the model sees only what a
   player has seen or been told, plus general mechanics. No walkthrough
   knowledge in the harness. Do not add words, rules or map facts tuned to a
   specific story event.
5. **Evidence for every claim**: command, output, screenshot name or file.
   List what you did not verify. An empty "not verified" list is suspicious.
6. **End of every step:** run `spike/check_all.py` on the committed code, cite
   `spike/check_results.txt` (its commit must be the one you tested), and write
   one `docs/agent-log.md` entry in the fixed format.
7. Do not edit `STATUS.md`. Decisions go to the user as questions with options
   and a recommendation, not into the code.
8. UK spelling in docs. Commit messages short, no AI trailers.

## Decisions and their defaults

Use the default unless the user has said otherwise. Each step lists the ones it
depends on; confirm with the user at the start of that step.

| Id | Decision | Default |
|---|---|---|
| D1 | Goal wording | "Earn your first gym badge." |
| D2 | Subgoal checks that name a place | `reach_map(name)` only if an in-game source has named it; else `reach_new_map()` |
| D3 | Plan in the prompt | parked by the user 2026-11-15: plan arm only; no no-plan variant |
| D4 | Model output | one tool call per step, thinking off |
| D5 | Oracle exploration cue | nearest unexplored exit first, skipping impassable ones |
| D6 | When the oracle grinds | after a whiteout or lost battle, or when party HP or level is low against the next known trainer; numbers to propose in step 5 |
| D7 | How the oracle arm passes one-off story steps (starter choice, parcel, old man) | scripted for the oracle arm only, marked in the log, never used as training data |
| D8 | Story battles (rival, Brock) in training data | excluded; wild and route-trainer battles are allowed |
| D9 | Model serving route for Qwen | Kaggle free GPU notebook with Qwen3.5-4B and vLLM, exposed through the account's **ngrok free static development domain** (chosen by user 2026-11-17); DeepSeek sanity is deferred until after the first Qwen run |
| D10 | Seeds per Qwen and oracle arm | 5 |
| D11 | Run budget caps | parked by user 2026-11-17: run base Qwen first with a safety timeout, no formal cap yet |
| D12 | Comparing H1 across harness levels | none: propose options in step 8 |
| D13 | SFT starting checkpoint | post-trained `Qwen3.5-4B`, not `-Base` |
| D14 | Plan shape | a short `strategy` paragraph, 1 to 10 advisory steps, 1 to 5 subgoals; a subgoal check may be hard or `advisory` |
| D15 | Advisory subgoals | never marked done and never trigger `subgoal done`; hard checks remain the scoreboard |
| D16 | Game clock while the model is thinking | configurable; default keeps the game running while the model thinks, so latency is part of the run. A config option can pause it and show a "thinking" indicator |
| D17 | Live view speed | 1x (60 fps) whenever the live view is attached; `max` speed only for headless runs |
| D18 | Live view audio | required: capture the mGBA audio buffers and play them in the browser, kept in step with the 1x game feed |

## Gates (go/no-go)

| Gate | Condition | If it fails |
|---|---|---|
| 1 Harness | The oracle reaches Viridian from the bedroom through the runner, deterministically | Stop. Cut the goal to Viridian if the harness work runs long |
| 2 Baseline | Prompted Qwen3.5-4B at L2 gets past the starter checkpoint | Fix memory and tools before any training. If still stuck, the project becomes a harness and eval write-up |
| 3 Dry run | 50 to 100 real examples train, loss falls, the adapter loads, the tuned model emits valid tool calls at least as often as the base in the offline eval | Fix format and data before the full run |
| 4 Result | Publish what the pre-registered metrics say, including a null result | n/a |

---

## Step 1: observation fixes

Problems found in review of `spike/observation_samples.txt`.

- **Journal instruction handling.** The "unresolved" rule marks the parcel
  instruction resolved when the parcel is *received* ("put the OAK'S PARCEL in
  the KEY ITEMS POCKET"), and only looks at the same map. Remove the
  completion-word resolution. Instead, always include the 2 most recent
  instruction entries, from any map, until newer instruction entries replace
  them. Keep the rest of the scoring.
- **Freeze the instruction-word list** as it is now. No more words added for
  specific events.
- **Only message-box pages go into the journal.** Drop UI windows (the move-info
  window decoded as `TYPE/?ÉÀ?ÈÈ?ÇÒÓÔNORMAL`, the menu `EXIT` label) and drop
  any page with undecodable characters. Battle prompts such as "What will ...
  do?" are not journaled.
- **Nickname versus species.** Battle text says `AAAAAAAAAA used TACKLE!` while
  the party line says `BULBASAUR`. Check against a screenshot which is true. If
  nicknamed, render the party as `NICKNAME (SPECIES)`; if not, fix the decoder.
- **Max PP** includes PP Ups (fixture shows `FLAMETHROWER 24/15`).
- `check_results.txt` must cite the commit that was tested.

**Done when:**
- After the parcel is received, retrieval on Viridian Mart, Route 1, Pallet Town
  and Oak's lab keeps the parcel instruction in the top 5. Show the outputs.
- Re-rendered samples contain no UI strings or garbage characters. Show them.
- Nickname case resolved with a screenshot.

## Step 2: H4, plans, prompts and output parsing

Step 2 is complete at `02bf54c` with `prompt_version 0.2-provisional`, the plan
arm only. Step 2b below revises the plan schema before Step 3; do not start
Step 3 until Step 2b is green.

Confirm D1 to D4 with the user first. Spec: `docs/harness-spec.md` sections 1,
2, 5 and 9.

- Plan structures and the subgoal-check menu: `reach_map`, `reach_new_map`,
  `have_item`, `badge_count`, `talked_to`, `party_hp_full`, `battle_won`. No
  free-form `note()`.
- Planner and executor templates, with the real system text and the tool
  schema. Fill the system block that is now only the version line.
- No no-plan variant: D3 is parked; the plan arm is the only prompt.
- Output parser and validator for one tool call per step: unknown tool, bad
  arguments, a tool not offered in this situation, unseen `walk_to` target, more
  than one call. Each returns an `error: ...` string the model sees next step.
- Bump `prompt_version` to `0.2-provisional` (Step 2b raises it to
  `0.3-provisional`).

**Done when:** a table of malformed outputs and their error strings; real full
prompt token counts per block (still chars/4) for the 10 sample states, plan arm
only.

## Step 2b: plan schema v2 (before Step 3)

Step 2 shipped with a 5-line plan and hard checks only. That is too tight for
strategy: it can choke the model's choice of route, starter, team and battle
tactics. Step 2b changes the plan shape before H5 serialises it and before the
prompt freezes. D3 stays parked.

- Add `strategy`: a planner-owned, capped paragraph. It is advisory, not a
  `note()` tool. The executor sees it; the harness never verifies it.
- Raise `steps` from 1 to 5 to **1 to 10**. Keep `subgoals` at 1 to 5.
- Allow `check: "advisory"` for intentions the harness cannot verify, such as
  "Catch a Pidgey" or "Try the west exit". An advisory subgoal renders as
  `[advisory]`, is never marked done, and never triggers `subgoal done`.
- Keep the hard-check menu as the scoreboard: `reach_map`, `reach_new_map`,
  `have_item`, `badge_count`, `talked_to`, `party_hp_full`, `battle_won`. Hard
  checks are outcome predicates, not methods. Do not add a check for a route,
  a starter, a team or a move.
- Planner system text: prefer named places, items and NPCs that appear in
  `KNOWN`, `TEXT READ`, the current location, party or bag. Never invent a
  name. If the name is unknown, use a generic action and `reach_new_map()`.
  The plan may be specific only when the game has surfaced the name.
- Bump `prompt_version` to `0.3-provisional`.
- Update `spike/prompt_check.py`: a specific post-parcel plan with
  `have_item("OAK'S PARCEL")` and a delivery check; an advisory subgoal
  accepted but never done; a 10-step plan accepted and an 11-step plan
  rejected; the new token table; the malformed-output table.
- Update `spike/FINDINGS.md` and the agent log. No runner work in this step.

**Done when:** the parser/renderer tests show the specific plan, the advisory
subgoal and the 10-step limit; the token table for the 10 states still respects
every block cap; `spike/check_all.py --full` passes on the committed code and
`spike/check_results.txt` cites the tested commit.

## Step 3: H5, runner, memory save and load

- `Policy` interface (`act(obs)`, `plan(obs)`), and an AUTO policy that advances
  dialogue and battle text without a model call.
- Runner loop per spec section 1, step log in JSON lines (fields in section 8),
  run manifest (start file and RAM hashes, harness commit, prompt version,
  model and adapter hash, seed as idle-frame offset, sampling parameters,
  budget caps).
- Record progress events for Step 4: new map, new item, new badge, new journal
  text, battle result, HP or level change. These are additional signals, not a
  replacement for hard checks.
- Replay: a run replays exactly from its tool-call log.
- **Memory serialisation:** save and load the harness memory (map memory,
  journal, visited maps, failed targets, plan including `strategy`, steps and
  subgoal statuses, recent steps) together with a game state. This is
  setup-only, never used mid-run. Advisory subgoals stay advisory on load.
- Budget counters in model calls and tokens (D11), configurable.
- **Hooks for the live view (Step 3b):** a read-only per-frame hook in the
  emulator step loop, and one event per step carrying the fields listed in
  Step 3b. The hook must not step extra frames, take snapshots or write memory.

**Done when:**
- A recorded run replays to the same RAM hash.
- Save at step N, load, continue gives a log identical to an uninterrupted run.
- The 1,394-call route, fed through the runner with AUTO handling text, reports
  how many model calls it needed.

## Step 3b: live view (required before Step 4)

**Design:** follow the approved mockup in `docs/design/livestream-overlay.dc.html`.
Read `docs/design/README.md` first: the file is a spec to rebuild in plain
HTML, CSS and JavaScript, not a page to run as-is.

The user must be able to watch every run live: the game moving frame by frame,
with sound, and beside it what the harness and the model are doing. It is for
debugging now and for clips and livestreams later. D16, D17 and D18 are
confirmed by the user (2026-11-16): the game keeps running while the model
thinks by default, a config can pause it; the view runs at 1x; audio is
required.

**Live game feed**
- Every emulated frame (or every second frame if the measured rate requires
  it) is pushed to a local browser page as it happens, during tool execution,
  not only at tool-call boundaries.
- Pacing: with the view attached, run at 1x (60 fps). Speed changes only
  wall-clock time, never the number of frames stepped, so replay hashes do not
  change.
- While waiting for the model, the game keeps running by default (D16). A
  config option can pause it; then hold the last frame and show "thinking" with
  elapsed seconds. When the game runs during thinking, log the exact number of
  frames stepped while waiting in each step's event, so replay reproduces them
  and the RAM hash still matches. Record the mode in the run manifest.
- **Audio is required (D18).** The mGBA Python binding exposes per-channel
  buffers: `core.get_audio_channels()`, `Buffer.available`, `set_rate()` and
  `read_into()`. A probe on 2026-11-16 returned nonzero stereo samples on
  `route_00_bedroom`, `route_06_viridian`, `battle_text` and
  `debug_after_brock`; `sign_open` was silent. Capture the buffers while
  stepping and play them in the browser in step with the 1x feed. Measure the
  sample rate and latency rather than guessing. No new dependency without
  asking; prefer the standard library plus the browser's Web Audio API.

**Panels beside the game, updated every step**
- Goal, `strategy`, plan steps, subgoals with status (hard checks ticked when
  true, advisory marked as advisory).
- Situation, the tools offered, and the current call with its result or error.
- The last 10 calls with results; planner triggers as they fire (start, subgoal
  done, failed twice, stall, whiteout).
- The exact prompt the model saw (expandable) and its raw output.
- Journal entries the prompt retrieved; the fog-of-war map from world memory as
  a coloured grid.
- Checkpoint ladder (C0 to C14, H1 to H5) and counters: model calls, tokens,
  latency, estimated cost.
- A separate panel labelled "debug, not shown to the model" may show hidden
  values (exact enemy HP, flags). Nothing from it may reach the prompt.

**Replay mode**
- The same page opens a finished run from its log, regenerates frames by
  replay, and offers a step slider plus jump-to filters (errors, stalls,
  battles, checkpoints). This is the base for clips later.

**Constraints**
- Read-only. No extra frames, snapshots or memory writes. A run with the view
  attached must replay to the same RAM hash as the same run without it.
- No new dependencies without asking. The venv is Python 3.15, so prefer the
  standard library plus what is already installed. ffmpeg (for clips later) is
  a Homebrew install and needs approval.
- Fixed page size (1280x720 or 1920x1080) so OBS can capture it. No API keys,
  usernames or file paths on screen.
- The view never changes the model's output format.

**Done when:**
- The continuous route log (or an oracle run once Step 5 exists) plays live in
  the browser at 1x with every panel updating and audible sound. Give a
  screenshot and a short screen recording if possible.
- Measured frame rate on the page, dropped frames and audio latency, over at
  least 2 minutes.
- View on and view off give the same final RAM hash.
- Replay mode reaches any step of a finished run and shows its prompt and
  output.

Later, after the baselines: a clip renderer (replay, overlay, MP4, automatic
highlights from milestones, whiteouts, stalls and invalid-call streaks).

## Step 4: H7, stall detection and planner triggers

Spec section 5: start, subgoal done, same target failed twice, stall (same
signature 4 or more times in 12 steps), whiteout. Two stall replans without
progress mark the run stalled; it continues until the budget ends.

`subgoal done` means a hard check. Advisory subgoals never trigger it. A new
badge, item, map or journal instruction may also justify a replan even when no
hard subgoal completes; the progress events recorded in Step 3 feed this. The
stall detector remains the backstop.

**Done when:** each trigger fires on a recorded state built for it, and does not
fire on a normal recorded segment. Can run in parallel with step 5 if the user
agrees.

## Step 5: H6, the oracle, ending at Gate 1

Confirm D5 to D7 with the user first. Spec section 7.

- `OraclePolicy` reads only the `Observation`. Executor rules: battle move by
  expected damage (type chart, move power, known stats), shortest path over seen
  tiles, explore the nearest frontier when the target is not seen, heal when HP
  is low, grind per D6.
- Each rule is a named function declaring the observation fields it reads. A
  test fails if a rule reads anything not in the rendered prompt.
- One-off story steps per D7, clearly marked in the log.
- Where the observation has no cue for a decision, the oracle says so and the
  example is excluded from training.
- Propose numbers for D6 with evidence from runs.

**Done when (Gate 1):** the oracle reaches Viridian from `states/bedroom.state`
through the runner, the run replays to the same hash, and the field-list test
passes. Then report how far it gets towards Pewter and Brock, with the
checkpoint ladder (C0 to C14).

## Step 6: H8, model client, base Qwen inference and pilot

D9 is chosen by the user (2026-11-17): a **Kaggle free GPU notebook** running
**Qwen3.5-4B** with an OpenAI-compatible vLLM server, exposed through the
account's **ngrok free static development domain** (for example
`name.ngrok-free.app`). The ngrok authtoken is an agent credential, not an API
key; it is stored outside the repo and must never be printed, committed or
shown in a screenshot. Use the `ngrok-skip-browser-warning: true` request header
on API calls. Keep the Kaggle session short-lived and private. Kaggle may treat
public model-serving tunnels as abuse; if the notebook or tunnel is blocked,
stop and ask before renting a GPU or changing route.

“Base Qwen” means the official post-trained `Qwen/Qwen3.5-4B`, not the
`-Base` checkpoint: the pilot is un-finetuned, not un-instructed. D13 stays the
SFT starting point.

- `LLMPolicy` with an OpenAI-compatible client, the validators from step 2, no
  retries on bad output (the error goes back as the next observation). A
  standard-library client is enough; do not add a dependency without asking.
- Set up the Kaggle notebook: T4 x2 or the available Kaggle GPU, internet on,
  vLLM serving `Qwen/Qwen3.5-4B` on port 8000 with an API key, and the ngrok
  free static development domain. Test one endpoint call before the pilot.
- **Pilot:** one prompted Qwen L2 run from the bedroom. D16 is in force: the
  game clock keeps running while the model thinks, so latency is part of the
  run; record idle frames and the clock mode. D17 applies if the live view is
  attached: 1x. Report model calls, tokens per call, latency, valid-call rate
  and highest checkpoint. D11 is parked: use a safety wall-clock/step cap and
  report it; do not propose a formal budget until the user asks.
- **DeepSeek sanity run is deferred** until after the first Qwen run. Do not
  make paid API calls without a fresh price check and the user's approval.
- The coding agent itself must never play. The model sees only the rendered
  prompt, never the repo.

**Done when:** the base Qwen run is logged with a manifest, the endpoint and
tunnel worked, the valid-call rate and checkpoint are reported, and D16 latency
evidence is recorded. A formal budget cap is not required yet.

## Step 7: synthetic battle dataset (can start any time after step 1)

**Ask before downloading** pret data for base stats and learnsets.

- Sampler: species, levels, moves from learnsets, HP states. Battle situations
  rendered through the H3 battle observation, same format as real prompts.
- Labels from the computed oracle (expected damage, legality).
- Split by held-out species, and keep Squirtle out of training.
- A small offline eval: base Qwen accuracy against the oracle on held-out
  species.

**Done when:** dataset files, the split listing, and a sample of 10 rendered
examples with labels.

## Step 8: context-length sweep, prompt freeze, baselines

- **Sweep:** take recorded decision prompts, pad to 1K, 2K, 4K, 8K, 16K tokens
  with irrelevant but realistic text, and measure base Qwen accuracy against
  the oracle and valid-call rate. Recommend a working length.
- **Plan-length ablation:** 5, 10 and 15 lines with the strategy paragraph,
  same states. Measure progress, model calls and valid-call rate. Do not assume
  longer is better; a stale plan can anchor the model.
- **Freeze the prompt format** as `prompt_version 1.0` once the user agrees.
  Any change after this invalidates training data and adapters.
- `docs/milestones.md` freezes at the first baseline run; later changes are
  logged as deviations.
- **Baselines, D10 seeds each:** oracle L2, Qwen base L2 (plan arm; D3 parked),
  Qwen base L0 (screenshot and buttons only), Qwen best-of-N plus validator.
  Propose D12 before running.
- **Gate 2** is judged on Qwen base L2.
- Track strategy diversity across seeds: routes, starter choices, team
  composition, battle tactics and trainer engagement. Do not score by exact
  route; score by outcomes and diversity.

**Done when:** a results table per arm: H1 to H5, highest checkpoint, failure
attribution, model calls, tokens, wall-clock.

## Step 9: scenario bank and teacher labels

Spec `docs/harness-spec.md` section 7b and the training data rules in
`docs/milestones.md`.

- Replay the scripted route through the runner and save scenarios (game state
  plus harness memory) at **repeating** situations only: wild and
  route-trainer battles, healing, exploring under fog of war, dead ends,
  menus and items, grinding. No one-off story events and no story battles (D8).
- Add start perturbations and cue-flipped twins (same place, the cue changed,
  so the right answer changes).
- Hold out whole segments per `docs/milestones.md` (Viridian to Pewter, and the
  Squirtle starter). Never take training data from them.
- Short segments of about 40 to 80 model calls toward the segment's subgoal.
  Labels: computed oracle for maths decisions, teacher (DeepSeek Flash,
  thinking off, sees only the prompt) for judgement calls. Keep segments whose
  subgoal check passes. Cap each situation type.
- Ask before spending, with the estimated cost.

**Done when:** example counts per situation type, held-out sets listed, 20
random examples shown with their prompt and label.

## Step 10: SFT dry run (Gate 3)

The user runs training in a Kaggle or Colab notebook. The agent writes the data
export and the notebook script.

- Training text must match the frozen inference prompt byte for byte. Loss on
  the answer only. Split by run or segment, never by step.
- 50 to 100 real examples. LoRA rank 16 to 32, learning rate 1e-4 to 2e-4,
  1 to 3 epochs, 16-bit LoRA (not 4-bit QLoRA). On a T4 there is no bf16, so
  fp16 stability is unconfirmed; check the Phase 0 smoke-test result first.
- Offline eval: valid-call rate and oracle agreement, tuned against base.

**Done when (Gate 3):** loss falls, the adapter reloads, and valid-call rate is
at least the base model's.

## Step 11: full SFT and evaluation

- Train on the full scenario bank plus the synthetic battle set.
- Headline evals through vLLM at the training precision, same harness and
  frozen prompt, D10 seeds: Qwen SFT L2 against Qwen base L2. Report H1 to H5,
  highest checkpoint, cost per milestone.
- Report strategy diversity across seeds: route, starter, team composition,
  battle tactics and trainer engagement. Divergence from the oracle route is
  not a failure unless the outcome is worse.
- Generalisation tests: held-out starter (Squirtle), held-out segment, held-out
  perturbations, cue-flip test, Charmander as a separate stress test.
- **No-harm check:** tuned against base on the one-off story events. One-off
  success is reported separately, not as skill.
- Optional: expert iteration (filter the model's own successful segments,
  retrain), only if the user agrees.

**Done when (Gate 4):** the report in `docs/milestones.md` "Reporting" format,
including null results.

## Stretch, only if the user asks

Frontier arms (postponed), zero-shot Emerald transfer.

---

## For the user: what to check in each report

The signs that caught real problems so far:

- **Did a test look at the case that matters?** The journal passed its test
  but was only tested on the map where the text was read. Ask for the hard
  case.
- **Read the actual outputs, not the PASS line.** The garbage in the sample
  prompts was visible in `spike/observation_samples.txt`, while every check
  passed.
- **Placeholders hidden as results.** For example, the same "recent steps" in
  every sample.
- **Rules fitted to one event** (a word added because the clerk says it). That
  slips walkthrough knowledge in.
- **Does the plan allow multiple strategies?** Hard checks must be outcomes,
  not methods. If every plan names the same route or team, the harness is
  steering the model.
- **Anything that reads RAM the player could not see**, or a memory write or
  snapshot during a run.
- **`check_results.txt` commit matches HEAD**, and the "not verified" list is
  not empty.
- **Before step 8:** the prompt freeze is final, so look at 10 rendered
  prompts yourself.
