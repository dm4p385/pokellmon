# Plan: RAM state → harness memory → observation

Status: explanatory plan for review. H4 and Step 2b are implemented at commit `6b90ea5`; the H5 runner is not built yet. This document explains the intended loop and uses a worked example so the state boundaries are explicit.

It is not a walkthrough and it does not add story knowledge to the prompt. Coordinates and party values in the example are illustrative; the state names (`route_00_bedroom`, `route_02_pallet`, `route_06_viridian`) are real checkpoint states.

## 1. Three layers, three owners

| Layer | Owner | What it is | Lifetime |
|---|---|---|---|
| Game state | Emulator / game RAM and save | Map, position, party, bag, badges, text box, battle, flags | Authoritative; changes every frame; survives in a save/state |
| Harness memory | Runner | Plan, subgoals, world map memory, journal, failures, recent steps, counters | Survives steps; serialised with a game state in H5 |
| Observation / prompt | Renderer | The exact text the model sees for one decision | Volatile; rebuilt every step |

The model never reads RAM and never edits harness memory. It receives one rendered prompt, returns one tool call, and the harness decides what that call changes.

The model itself is stateless. It has no conversation memory between calls. Continuity comes from the prompt: the plan, the retrieved journal entries, the local map, and the recent steps.

## 2. The loop, in order

```text
loop until budget or milestone:
    state = read_state()                  # read-only RAM
    world.update(state)                   # seen tiles, visited maps, NPC positions
    journal.add(state, step)              # valid message-box pages only

    plan.refresh(check_context)           # harness updates subgoal status

    if planner_trigger(state, plan, history):
        planner_obs = build_planner_obs(state, world, journal, history, plan)
        plan = policy.plan(planner_obs)   # one model call, rare

    obs = build_executor_obs(state, world, journal, history, plan)

    if situation is AUTO:
        press A; log auto; continue      # no model call

    raw = policy.act(obs)                 # one model call per decision
    call, error = parse_and_validate(raw, obs, state, world)

    if error:
        result = error                    # no tool executes
    else:
        result = tools.execute(call)      # buttons only

    history.append(call or raw, result)
    update_failures(result)
    log.step(...)
```

The order matters: world and journal memory are updated before the planner or executor sees the state. Plan status is refreshed before deciding whether to replan. The executor sees the plan after any replanning.

## 3. What is persistent and what is volatile

### 3.1 Across steps

Persistent within a run:

- `WorldMemory.seen`: which tiles have been seen, per map.
- `WorldMemory.visited`: maps entered.
- `WorldMemory.objects`: static map objects and signs seen.
- `WorldMemory.named_places`: map names the game has surfaced.
- `Journal.entries`: message-box pages read, deduplicated.
- `Plan`: `strategy`, subgoals (hard or advisory), statuses, steps, `maps_at_plan`.
- `History`: recent steps, failures, battle outcomes, budget counters.

Volatile each step:

- The `Observation` object and its rendered text.
- Current situation, party lines, bag lines, enemy line.
- The local map window, exits and frontier render.
- The raw model output and the parsed `ToolCall`.
- The tool result, except the copy appended to history.
- Emulator frame, fade, cursor and menu animation.

### 3.2 Across save/load

H5 will serialise the game state together with harness memory:

- game state;
- `WorldMemory` (seen, visited, objects, named places);
- `Journal` entries;
- `Plan` including `maps_at_plan` and statuses;
- failures and recent steps;
- counters and prompt version.

Without the harness half, a load would forget the plan and journal. `reach_new_map` would lose its baseline and the model would see an empty `TEXT READ`.

### 3.3 Across runs

The live memory dies with the process. What remains on disk:

- the run log and manifest;
- `check_results.txt`;
- a scenario bank entry, which stores game state plus harness memory;
- full prompts, if the run is training data.

## 4. The planner

### When it is called

| Trigger | Condition |
|---|---|
| `start` | first planner call of a run |
| `subgoal done` | a subgoal changed from pending to done |
| `step failed twice` | the same target failed twice in a row |
| `stall` | same signature 4 or more times in the last 12 steps |
| `whiteout` | the player is returned to a Pokémon Center |

The signature is `(map, position, situation, hash of party HP and flags)`. After two consecutive stall-triggered replans without progress, the run is marked stalled and continues to the budget.

### What it receives

- system text for the planner;
- trigger reason;
- goal, current strategy, subgoals and advisory plan;
- situation and the tools that exist;
- location, party, bag, badges;
- known visited maps and failures;
- journal retrieval;
- recent steps.

It does **not** receive the local map window. It is choosing direction and subgoals, not the next tile.

### What it returns

One JSON object. H4 uses a flat `check` string plus an optional `arg`, a `strategy` paragraph and 1 to 10 plan steps:

```json
{
  "strategy": "Head north, avoid unnecessary fights, catch a Pidgey if one appears, and heal before the gym.",
  "subgoals": [
    {"text": "Reach the next map", "check": "reach_new_map"},
    {"text": "Have a Potion", "check": "have_item", "arg": "POTION"},
    {"text": "Catch a Pidgey", "check": "advisory"}
  ],
  "plan": ["Leave through the north exit", "Follow the path"]
}
```

The seven hard checks are fixed:

```text
reach_map(place)
reach_new_map()
have_item(item)
badge_count(n)
talked_to(npc)
party_hp_full()
battle_won()
```

`check: "advisory"` is the escape hatch for intentions the harness cannot verify. An advisory subgoal is rendered as `[advisory]`, is never marked done and never triggers `subgoal done`. The hard checks remain the scoreboard.

No free-form `note()`. A planner reply that uses an unknown check, a missing argument, too many subgoals or steps, a strategy over 400 characters, or a `reach_map` naming a place the game has not surfaced is rejected with an `error: ...` string.

The planner does **not** execute tools. It only writes the plan the executor follows.

## 5. The executor

### When it is called

Every decision step that is not AUTO. AUTO covers dialogue and battle text (press A) and known choice prompts (the starter yes and nickname no lookups). An unknown choice prompt goes to the executor with the decoded text.

The planner is not called on AUTO steps.

### What it receives

- system text with the output contract and the tool schema for the tools offered now;
- goal, strategy, subgoals and advisory plan;
- situation and `TOOLS NOW`;
- location, position, party, bag, badges, enemy;
- local map window, exits and frontier;
- known visited maps and failures;
- top journal entries;
- last six recent steps.

### What it returns

Exactly one function call:

```text
walk_to(13, 35)
```

or:

```text
fight(1)
```

The parser rejects unknown tools, wrong argument count or type, a tool not offered in the current situation, an unseen `walk_to` target, more than one call, and trailing text. The error string goes into the next `RECENT` block. There is no retry inside the parser.

The executor's tools are buttons only. `walk_to`, `walk_to_map`, `interact`, `face`, `fight`, `switch`, `use_item`, `run`, `choose`. The tool result is `ok: ...`, `error: ...` or `interrupted: ...`.

## 6. Worked example

The example starts in the bedroom, moves through the house and Pallet Town, reads a sign, enters Route 1, fights a wild Pokémon, makes a parser error, and save/loads. The numbers are illustrative.

### Step 0 — bedroom, planner start

#### RAM read

```text
map_group/map_num: (4, 1)
map_name: Player's house 2F
position: (3, 4)
party: []
bag: empty
text: none
battle: none
situation: free
flags: starter=false
```

#### Harness memory before

```text
WorldMemory.visited = {(4, 1)}
WorldMemory.seen = the visible 15x10 window
WorldMemory.named_places = {"Player's house 2F"}
Journal.entries = []
Plan = None
History.recent = []
History.failures = {}
counters.model_calls = 0
```

#### Planner called

Trigger: `start`.

Planner context, abbreviated:

```text
TRIGGER: start
GOAL: Earn your first gym badge.
SITUATION: free
LOCATION: Player's house 2F (3, 4)
PARTY: none
BAG: empty
BADGES: 0
KNOWN: Visited Player's house 2F
TEXT READ: none
RECENT: none
TOOLS: walk_to, walk_to_map, interact, face
```

Planner output:

```json
{
  "strategy": "Leave the room and reach the next map.",
  "subgoals": [
    {"text": "Reach the next map", "check": "reach_new_map"}
  ],
  "plan": ["Leave the room"]
}
```

Parsed plan:

```text
Plan(
  strategy="Leave the room and reach the next map.",
  subgoals=[Subgoal(text="Reach the next map", check="reach_new_map", done=false)],
  steps=["Leave the room"],
  maps_at_plan={"Player's house 2F"},
)
```

The planner call adds 1 to `counters.model_calls`.

#### Executor called

The executor prompt now includes:

```text
== GOAL ==
Earn your first gym badge.
== STRATEGY (advisory) ==
Leave the room and reach the next map.
== SUBGOALS ==
[pending] Reach the next map (reach_new_map)
== PLAN (advisory) ==
1. Leave the room
== SITUATION ==
Situation: free
Location: Player's house 2F (3, 4)
Party: none
Bag: empty
Badges: 0
== TOOLS NOW ==
walk_to(x,y) ...
walk_to_map(name) ...
interact() ...
face(dir) ...
```

The local map window, known block, journal block and recent block are also present.

Executor output:

```text
walk_to(3, 6)
```

Parser validation:

- `walk_to` is offered in `free`;
- two integer arguments;
- `(3, 6)` is a seen tile.

Tool execution:

```text
Navigator.walk_to(3, 6) -> ok: reached (3, 6)
```

The tool presses buttons; it does not write memory. The game state changes.

#### Memory after

```text
History.recent = ["walk_to(3, 6) -> ok: reached (3, 6)"]
counters.model_calls = 2
Plan.subgoals[0].done = false   # the map has not changed yet
```

The prompt is not stored as memory. It is rebuilt next step.

### Step 1 — downstairs, subgoal done

#### RAM read

```text
map_group/map_num: (4, 0)
map_name: Player's house 1F
position: (3, 8)
situation: free
```

#### Memory update

```text
WorldMemory.visited = {(4, 1), (4, 0)}
WorldMemory.seen += the new 15x10 window
Journal.entries = []                 # no message box yet
```

`Plan.refresh()`:

```text
current map (4, 0) is not in maps_at_plan={(4, 1)}
=> subgoal "Reach the next map" becomes done
```

#### Planner called

Trigger: `subgoal done`.

The planner sees the current plan with the completed subgoal and the new location. It returns a replacement plan:

```json
{
  "subgoals": [
    {"text": "Reach the next map", "check": "reach_new_map"}
  ],
  "plan": ["Leave the house"]
}
```

The new plan takes a **new snapshot**:

```text
maps_at_plan = {"Player's house 2F", "Player's house 1F"}
```

The old plan is gone. The journal, world memory and history remain.

#### Executor called

```text
walk_to(3, 10)
```

Result:

```text
ok: reached (3, 10)
```

Memory after:

```text
Plan = new plan
History.recent = [
  "walk_to(3, 6) -> ok: reached (3, 6)",
  "walk_to(3, 10) -> ok: reached (3, 10)",
]
```

### Step 2 — Pallet Town and the sign

#### RAM read

```text
map_group/map_num: (3, 0)
map_name: Pallet Town
position: (6, 7)
situation: free
text: none
```

#### Memory update

```text
WorldMemory.visited += (3, 0)
WorldMemory.seen += Pallet window
```

`Plan.refresh()`: the current map is not in the plan snapshot, so `reach_new_map` is done again. The planner is called with trigger `subgoal done`; it creates another plan and takes a new snapshot that includes Pallet Town.

#### Executor reads the sign

The executor is in `free` and sees the sign as an `S` in the local map. It outputs:

```text
interact()
```

`Tools.interact()` presses A. Result:

```text
ok: interacted; situation dialogue
```

No model call is made for the dialogue itself. The next loop sees `situation=dialogue` and AUTO-presses A until the box closes.

The visible page is:

```text
PALLET TOWN
Shades of your journey await!
```

`Journal.add()` stores it:

```text
JournalEntry(
  step=...,
  map="Pallet Town",
  x=6, y=7,
  source="sign",
  page=1,
  text="PALLET TOWN\nShades of your journey await!",
)
```

The next executor prompt contains:

```text
== TEXT READ ==
[Pallet Town] PALLET TOWN
Shades of your journey await!
```

The journal entry persists across steps. The full journal may contain more entries; the prompt shows only the top five within the token cap.

### Step 3 — Route 1, new map

#### RAM read

```text
map_group/map_num: (3, 19)
map_name: Route 1
position: (13, 39)
situation: free
```

#### Memory update

```text
WorldMemory.visited += (3, 19)
WorldMemory.seen += Route 1 window
WorldMemory.named_places += "Route 1"    # visited map name
```

`Plan.refresh()` marks `reach_new_map` done because Route 1 is not in the snapshot. Planner trigger `subgoal done` may fire. The planner creates a new plan with a new snapshot including Route 1. The executor then acts on the new plan.

Executor output:

```text
walk_to(13, 35)
```

Tool result:

```text
ok: reached (13, 35)
```

History appends the call and result.

### Step 4 — wild battle, executor chooses a move

#### RAM read

```text
map_name: Route 1
situation: battle_menu
in_battle: true
party: BULBASAUR Lv6 23/23, TACKLE 35/35, GROWL 40/40
battle.enemy: PIDGEY Lv3 16/16
```

#### Memory update

- `WorldMemory` still marks the visible Route 1 tiles.
- `Journal.add()` may store the visible battle message, for example `Wild PIDGEY appeared!`, if it is a valid message-box page. The journal does not store UI or move-description windows.
- No planner trigger unless a subgoal changed. The current plan remains.

#### AUTO first

The initial battle text is a message box. The runner AUTO-presses A until the battle action menu is visible. No model call.

#### Executor called

The situation is `battle_menu`, so `TOOLS NOW` is:

```text
fight(slot)
switch(slot)
use_item(item, target)
run()
```

The executor prompt includes the party and `Enemy: PIDGEY Lv3 HP 100%`; it does not include enemy moves or enemy PP.

Executor output:

```text
fight(1)
```

Parser validation:

- `fight` is offered in `battle_menu`;
- one integer argument;
- slot 1 exists and has PP.

Tool execution presses buttons through the FIGHT menu and the move list. Result:

```text
ok: used TACKLE (PP 34/35); enemy HP 16->...; situation battle
```

The exact result depends on the battle. The memory after is:

```text
History.recent += ["fight(1) -> ok: ..."]
```

If the battle ends, the next loop returns to battle text (AUTO), then free movement. The harness records the battle result for `battle_won`; H4 defines the interface, H5 fills the counter.

### Step 5 — a parser error, no state change

#### RAM read

```text
map_name: Route 1
position: (13, 35)
situation: free
```

The planner is not called. The executor is called and outputs:

```text
walk_to(19, 0)
```

The parser checks `WorldMemory.is_seen(19, 0)`. It is not seen, so no tool executes. The result is:

```text
error: walk_to target (19, 0) has not been seen
```

Memory after:

```text
History.recent += ["walk_to(19, 0) -> error: walk_to target (19, 0) has not been seen"]
History.failures["Route 1"] += ["walk_to(19, 0)"]
counters.model_calls += 1
```

The game state is unchanged. The next executor prompt contains the error in `RECENT`, and the model must choose again. If the same target fails twice, the next planner trigger is `step failed twice`.

Another error example:

```text
fight(1)
```

when the situation is `free`:

```text
error: fight is not offered in situation 'free'; choose one of walk_to, walk_to_map, interact, face
```

And more than one call:

```text
walk_to(13, 35); interact()
```

```text
error: more than one tool call; reply with exactly one
```

### Step 6 — save and load

At step N, H5 serialises both halves:

```text
game state: emulator state file
harness memory:
  WorldMemory.seen
  WorldMemory.visited
  WorldMemory.objects
  WorldMemory.named_places
  Journal.entries
  Plan.subgoals, statuses, steps, maps_at_plan
  History.recent
  History.failures
  counters
  prompt_version
```

Load restores both. The prompt at step N+1 is byte-identical to the uninterrupted run. If only the game state is restored, the plan, journal and visited maps are lost; `reach_new_map` has no baseline and `TEXT READ` is empty. That is the failure mode memory serialisation exists to prevent.

### Step 7 — stall trigger

Suppose the same signature repeats four times in twelve steps:

```text
signature = (map, position, situation, hash(party HP and flags))
```

The planner is called with trigger `stall`. It gets the same fields as the other planner calls. If two consecutive stall-triggered replans make no progress, the run is marked stalled and continues until the budget ends.

## 7. What each component sees

| Component | Context | Output | Tools |
|---|---|---|---|
| Planner | trigger, goal, current subgoals/plan, situation, location, party, bag, badges, known, journal, recent | one JSON plan | none |
| Executor | system and tool schema, goal, subgoals, plan, situation/tools, location, party, bag, badges, enemy, local map, exits, frontier, known, journal top 5, recent 6 | one function call | the offered tools |
| AUTO | no model call | press A | none |
| Parser | raw reply, `Observation`, state, `WorldMemory` | `ToolCall` or `error:` string | none |
| Tools | parsed call | `ok:`, `error:` or `interrupted:` | buttons only |

## 8. Memory serialisation details

The scenario bank and save/load store the same object graph:

```text
Scenario(
  game_state=...,
  world_memory=...,
  journal=...,
  plan=...,
  history=...,
  counters=...,
  prompt_version=...,
  harness_commit=...,
)
```

The run manifest also records the start state hash, RAM hashes, model and adapter hash, seed (idle-frame offset), sampling parameters and budget caps.

The current prompt is not part of the memory. It is a render of the memory and game state. The run log stores the full prompt only when the run is training data.

## 9. The `maps_at_plan` snapshot

The snapshot is a frozen set of maps visited when the plan was created.

Plan created in the bedroom:

```text
maps_at_plan = {"Player's house 2F"}
```

Enter the house 1F:

```text
current map = "Player's house 1F"
not in maps_at_plan -> reach_new_map done
```

New plan created in the house 1F:

```text
maps_at_plan = {"Player's house 2F", "Player's house 1F"}
```

Enter Pallet Town:

```text
current map = "Pallet Town"
not in maps_at_plan -> reach_new_map done
```

If the snapshot were updated on every step, the check would lose its baseline. If it used “current map is not in the current visited set”, the current map would be added on entry and the check would be meaningless. The snapshot is fixed at plan creation and travels with the plan through save/load.

## 10. Tool contract

The executor returns exactly one function call:

```text
walk_to(13, 35)
walk_to_map("Route 1")
interact()
face("up")
fight(1)
switch(2)
use_item("POTION", "active")
run()
choose("yes")
```

The planner returns JSON. There is no `note()` tool and no free-form note field.

Parser error cases, each shown to the model next step:

| Case | Example error |
|---|---|
| unknown tool | `error: unknown tool 'note'; offered now: ...` |
| wrong situation | `error: fight is not offered in situation 'free'; choose one of ...` |
| bad argument | `error: walk_to expects two integer arguments` |
| unseen target | `error: walk_to target (19, 0) has not been seen` |
| more than one call | `error: more than one tool call; reply with exactly one` |
| malformed planner JSON | `error: subgoal 1 check 'note' is not in the menu: ...` |

The exact strings live in `src/pokellmon/output.py` and are exercised by `spike/prompt_check.py`.

## 11. Token budget

The caps are per block, total 2,150 estimated tokens (`len(text)//4`):

| Block | Cap |
|---|---:|
| system and tool schema | 400 |
| goal, subgoals, plan | 250 |
| situation, party, bag | 300 |
| local map and frontier | 500 |
| known | 150 |
| journal | 300 |
| recent | 250 |

H4 and Step 2b measured, plan arm:

- executor totals: 550–662 tokens;
- planner totals: 558–683 tokens;
- executor system block: 187–252 tokens; planner system block: 361 tokens;
- goal block with the sample strategy: 91 tokens;
- every block under its cap.

The system block does not need a budget increase. The planner system block is 361 of 400 tokens, so it has little headroom; if it grows, compact it or ask for a measured cap change. If the tool schema ever outgrows 400, the first move is to compact the schema, not silently raise the cap.

## 12. Open points

- **D3 no-plan ablation** is parked. The code is plan-only; no no-plan prompt or token row exists.
- **D14 and D15 are applied:** the plan has a 400-character strategy, 1 to 10 steps and 1 to 5 subgoals. An `advisory` subgoal is never done and never triggers `subgoal done`.
- **The strategy is not verified.** It is planner prose; the specificity rule (“use known names, never invent”) is a prompt rule, not a validator. Only `reach_map` names are checked against `named_places()`.
- **`talked_to` and `battle_won`** are interfaces in H4. H5 must populate them. H4 tests the predicates with injected values.
- **`named_places`** only sees visited maps and map names that appear in journal text. A place printed on a label that was never journalled is not named.
- **Planner JSON shape:** H4 uses flat `{"check": "reach_new_map"}` plus optional `arg`. The harness-spec example used a nested check object. This is a deliberate simplification but should be confirmed before the prompt freezes.
- **Subgoal status transitions:** H4 provides `Plan.refresh()` and returns newly-done hard subgoals. H5 must call it every loop and record transitions so `subgoal done` can trigger the planner. Advisory subgoals are excluded.
- **Parser errors** report the first fault in reading order; they do not accumulate every fault.

## 13. Evidence

- Step 2b code: `src/pokellmon/plan.py`, `src/pokellmon/prompts.py`, `src/pokellmon/output.py`, `src/pokellmon/observation.py`.
- Step 2b check: `spike/prompt_check.py` PASS; `spike/prompt_samples.txt` contains the full prompts, the specific post-parcel plan, the advisory plan and the token table.
- Full suite: `spike/check_all.py --full` PASS at commit `6b90ea5`, tree `98578317aa094f9e4875c7f4ce7ee856b0465f55`; `spike/check_results.txt` records the tested commit and tree.
- Commits: `6b90ea5 Add plan schema v2 with strategy and advisory subgoals`; `ecd19e3 Record the Step 2b check run`.
