# Harness spec (draft v1)

Status: **draft for the user's review.** Concrete design for the runner, memory, prompts, plan handling, oracle and logging. Built on decisions in `STATUS.md`: buttons only, the information rule (`docs/milestones.md`), planner and executor on one model, structured plans, rule-based compaction, no free-form notes. Items marked (unverified) are estimates or unchecked in the emulator. Numbers in token budgets are estimates until measured.

## 1. The loop

```
loop until budget or milestone H5:
  state   = read_state()                       # read-only RAM access
  world.update(state)                          # fog-of-war map, visited, talked-to
  journal.update(state)                        # new dialogue text (needs T5)
  situation = classify(state)

  if situation in AUTO:                        # no model call
      press A (dialogue, battle text); log as auto; continue

  if planner_trigger(state, plan, history):
      plan = policy.plan(build_planner_obs())  # model call, rare

  obs  = build_executor_obs(state, world, journal, plan, history)
  call = policy.act(obs)                       # model call, every decision
  result = tools.execute(call)                 # buttons only; returns ok:/error:/interrupted:
  history.append(call, result)
  plan.check_subgoal(state)                    # harness verifies, not the model
  log.step(...)
```

**AUTO situations (no model call):** `dialogue` and battle text, which press A. A `choice` box with a known prompt (starter yes, nickname no) is answered from a lookup. Unknown prompts go to the executor with the decoded text.

**Policy interface:** `plan(obs) -> Plan` and `act(obs) -> ToolCall`. Implementations: `OraclePolicy`, `LLMPolicy`, `ReplayPolicy`, `RandomPolicy`. The runner never knows which one it has.

## 2. Observation: one object, rendered to text

The runner builds an `Observation` dataclass. Both the model and the oracle receive **only this object** (the oracle gets the object, not raw state). That enforces "the oracle uses only what the prompt shows" by construction.

Fields:

| Field | Source | Notes |
|---|---|---|
| goal | fixed string | "Earn your first gym badge." Wording is itself a hint level, see Open questions. |
| subgoals | plan | each with status |
| plan_steps | plan | advisory text, max 5 lines |
| situation, tools_now | classifier | tools offered depend on the situation |
| location, position | RAM | map name only if visited or named in-game |
| party, bag, badges | RAM | enemy HP as percent, enemy moves and PP hidden |
| local_map | world memory | ASCII window of seen tiles only |
| exits_seen, frontier | world memory | frontier = nearest seen walkable tile next to unseen tiles |
| known | world memory | visited maps, talked-to, tried-and-failed targets for this map |
| text_read | journal retrieval | up to 5 entries |
| recent | history | last 6 steps |

### Illustrative executor prompt (format not final)

```
== GOAL ==
Earn your first gym badge.
== SUBGOALS ==
[done] Get a starter Pokémon
[done] Finish the rival battle
[current] Reach the next town north of Pallet Town
== PLAN (advisory) ==
1. Leave Pallet Town through the north exit
2. Follow Route 1 north
== SITUATION: free movement ==
Location: Route 1 (13, 30)   Seen: 41% of this map
Party: Bulbasaur Lv6 HP 23/23 | Tackle 35/35, Growl 40/40
Bag: Potion x1   Badges: 0
== MAP (seen tiles; north is up; ? = not seen) ==
 y\x  10 11 12 13 14 15
  27   .  .  .  .  .  #
  28   .  G  G  G  .  #
  29   .  G  G  G  .  .
  30   .  G  G  P  .  .
  31   ?  ?  .  .  .  ?
 P you   G tall grass   # blocked   . walkable
Frontier: (12,27) is 3 steps away, next to unseen tiles
Exits seen: south (13,39) to Pallet Town
== KNOWN ==
Visited: Pallet Town, Route 1
Tried and failed here: none
== TEXT READ ==
[Pallet Town sign] "PALLET TOWN: Shades of your journey await!"
== RECENT ==
5. walk_to(13,35) -> ok
6. walk_to(13,30) -> interrupted: wild battle started
7. run() -> ok: got away safely
== TOOLS NOW ==
walk_to(x, y)   walk_to_map(name)   interact(x, y)
```
Expected output: `walk_to(12, 27)`.

### Planner prompt and output

The planner prompt has the same fields minus the local map details, plus the trigger reason ("subgoal done", "step failed twice", "stall", "start", "whiteout"). Output is JSON:

```json
{
  "subgoals": [
    {"text": "Reach the next town north of Pallet Town", "check": {"reach_map": "Viridian City"}}
  ],
  "plan": ["Leave Pallet Town through the north exit", "Follow Route 1 north"]
}
```

**Subgoal checks come from a fixed menu** so the harness can verify them without trusting the model: `reach_map(name)`, `have_item(name)`, `badge_count(n)`, `talked_to(npc)`, `party_hp_full()`, `battle_won()`. A subgoal counts as done when its check is true on the game state. The plan text is advisory only. Whether a check names a map the player has not yet seen is handled in Open questions.

## 3. Memory

All memory is harness state, updated by rules. The model never edits it directly.

| Layer | Content | Update rule | In prompt |
|---|---|---|---|
| Plan | goal, subgoals with status, advisory plan | planner output; status by check | always |
| History | last N steps (call, result) | append, keep 6 | always |
| World map | per map: seen tiles with type, objects seen, exits, talked-to flags | add tiles in the visible window every step | local window only |
| Visited | list of maps entered | add on map change | always, short |
| Failures | per map: targets that failed or were blocked | add on error results | current map only |
| Journal | text read: map, position, source, text, step | add when new text is decoded (T5) | retrieved, top 5 |

**Fog of war:** after every step, the tiles inside the on-screen window (the game shows about 15 by 10 tiles around the player, unverified) are marked seen. Their type comes from map data. Unseen tiles render as `?`. `walk_to` targets must be seen tiles.

**Journal retrieval** (deterministic): score each entry, take the top 5 within a 300-token cap.
- +3 if from the current map
- +2 if it matches an instruction pattern (contains "need", "must", "have to", "deliver", "take this", "bring", "can't") and is unresolved. This is a keyword heuristic and may miss some.
- +1, decaying, for recency
- drop duplicate text

**Compaction is rule-based.** Old history is not summarised by a model. It becomes facts: visited maps, battles (opponent and result, last 3), items gained (bag diff), healing events, and failed targets. Facts are rendered as short lines, never as a transcript.

## 4. Token budget (estimates, to be measured)

| Block | Target |
|---|---|
| System text and tool schema (fixed) | 400 |
| Goal, subgoals, plan | 250 |
| Situation, party, bag | 300 |
| Local map and frontier | 500 |
| Known (visited, failures) | 150 |
| Journal | 300 |
| Recent steps | 250 |
| **Total** | **about 2,150** |

The 2,150 total is a starting point, not a principle. Block caps are config values. A context-length sweep for the 4B decides the working length: expand the same decision prompts to 1K, 2K, 4K, 8K and 16K tokens and measure accuracy and valid-call rate. Start with a 4K cap and raise it only if the sweep shows gains. Training sequence length must match inference length, and its GPU memory cost is checked in the Phase 0 smoke test. Qwen3.5-4B is advertised at a 262K native window (Azure listing, unverified in the model card), but effective context is not the same as advertised context.

A hard cap applies per block. If a block overflows, drop its lowest-priority lines. Report the real token count per step in the log.

## 5. When the planner is called

| Trigger | Condition |
|---|---|
| start | first step of a run |
| subgoal done | its check is true |
| step failed | the same target fails twice in a row |
| stall | same signature 4 or more times in the last 12 steps (signature = map, position, situation, hash of party HP and flags) |
| whiteout | the player is returned to a Pokémon Center |

After two consecutive stall-triggered replans without progress, the run is marked stalled and continues until the budget ends. The harness never calls the oracle during a scored run.

## 6. Tools and execution

Tools press buttons only. Each returns one of `ok: ...`, `error: ...` or `interrupted: ...` (a wild battle, a trainer, or a dialogue started). Macro tools stop on interruption and report why. A `settle()` waits until the game is in a stable decision state, using the classifier, instead of a fixed number of frames. Which RAM signals show "player still moving" is unverified and is part of the work.

The harness may:
- **show** what a player could see or has been told;
- **execute** a choice the model named, deciding only *how* (pathing, button
  sequences);
- **refuse** an illegal action, with the reason.

The harness may not choose between options, rank or recommend them, or add
knowledge the player does not have.

Test: every decision with more than one possible outcome comes from an argument
the model wrote. A tool that picks "nearest" or "best" by itself breaks the
rule. Record the tool set in every run manifest.

## 7. Oracle

`OraclePolicy.act(obs)` and `OraclePolicy.plan(obs)` take only the `Observation`. Rules:
- **Executor rules** are state-conditioned: battle, heal, navigation to the current subgoal by shortest path over seen tiles, explore the nearest frontier when the target is not yet seen.
- **Planner rules** need triggering cues from the observation (journal text, map, badges). Where the observation has no cue for a decision, the oracle must say so and the example is excluded from training, not filled with hidden knowledge.
- Each oracle rule is a named function listing the fields it reads. A test checks every rule's field list against the fields present in the rendered prompt.

## 7b. Labels: hybrid oracle and scenario bank (confirmed by the user 2026-11-15)

- **Computed oracle** for decisions that are maths: battle move choice (expected damage), shortest path over seen tiles, legality. Also labels the synthetic battle data.
- **Strong-model teacher** (default DeepSeek Flash, thinking off, pricing to be checked) for judgement in repeating situations: healing, grinding, exploration choices, battle judgement beyond damage. It runs as a clean policy and sees only the prompt, so its labels are learnable by construction. The hand-written planner rulebook is dropped.
- **Scenario bank:** scenarios saved while replaying the scripted route through the harness, plus perturbations and cue-flipped twins. Each scenario stores the game state **and** the harness memory (map memory, journal, visited, plan), so a new task is **memory serialisation**.
- **Short segments**, about 40 to 80 calls toward the segment's subgoal. Keep segments whose subgoal check passes. Cap each situation type.
- **Training data rules** in `docs/milestones.md`: repeating situations only, no one-off story events, held-out segments untouched.
- Estimated cost, unverified pricing: about $0.35 to $0.70 per 1,000 teacher calls on Flash. 10,000 calls is about $3.50 to $7.

## 8. Logging

JSON lines, one per step:

```
step, frame, situation, auto(bool), policy, prompt_version, prompt_tokens,
obs_hash, call, result, latency_ms, tokens_out, planner_called(bool), plan_hash
```

Manifest per run: start-state and RAM hashes, harness commit, prompt version, model and adapter hash, seed (idle-frame offset), sampling parameters, budget caps. A run replays exactly from its tool-call log, since the emulator is deterministic and tools press buttons only. For the training set, store the full rendered prompt, not only its hash.

**Freeze the prompt format before generating training data.** Any later change invalidates data and adapters. Version it as `prompt_version`.

## 9. Implementation order

| Id | Task | Depends on | Done when |
|---|---|---|---|
| H1 | World memory: visible-window computation, per-map seen tiles, ASCII local map, exits and frontier | T3 maps | window size verified against screenshots; map render matches the screen on 5 states |
| H2 | T5 text decoding, then the journal and retrieval | T5 | journal matches screenshots on 5 dialogue states; retrieval is deterministic |
| H3 | `Observation` dataclass, renderer, token counter, block caps | H1 | rendered prompts for 10 recorded states stay under cap |
| H4 | Plan structures, subgoal check menu, planner and executor templates, output parsers and validators | H3 | parsers reject malformed output with an error string |
| H5 | Runner, Policy interface, AUTO policy, step log and manifest, replay | H3 | a recorded run replays to the same end state |
| H6 | Oracle executor and planner working only from `Observation`, with the field-list test | H4, H5, T6 route | **Gate 1:** oracle reaches Viridian through the runner |
| H7 | Stall detector and planner triggers | H5 | triggers fire on recorded stall states |
| H8 | `LLMPolicy` (OpenAI-compatible client), validators, retry-free error handling | H5 | clean-policy sanity run with a strong model; prompted Qwen baseline |

H1 and H2 can run in parallel. The prompted baseline and the sanity run need H8.

## Open questions

1. **Planner oracle cues.** What in the observation tells the oracle to take Route 1 and not the water route south of Pallet Town? Options: explore unexplored exits nearest first and skip impassable ones, or use Town Map data once the player has obtained that item (whether and when the game gives it is unverified). The first needs no hidden knowledge.
2. **Goal wording.** "Earn the Boulder Badge" names a hint (Brock, Pewter). "Earn your first gym badge" does not, and relies on gym signs read in-game. Default: the second.
3. **Subgoal checks that name unseen places.** `reach_map("Viridian City")` names a place before it is seen. Allowed only if an in-game source has named it, otherwise the check must be generic (`reach_new_map()`). Needs a rule.
4. **Planner quality for a 4B model** is unknown. Test with prompting alone before training it.
5. **Plan as compulsory or ablation arm.** LangChain reported slightly better results with todo scaffolding disabled. Ablate.
6. **Camera window size and `settle()` signals** are unverified.

## What to measure early

- A context-length sweep for the 4B: pad the same decision prompt with irrelevant text and plot accuracy.
- Planner-only prompting: how often the 4B produces a valid, sensible subgoal list.
- Real token counts per block, against the budget above.
