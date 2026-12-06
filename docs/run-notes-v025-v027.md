# Run notes: `qwen35_9b_v025` to `qwen35_9b_v027` (resumed at step 126)

Both runs resume from `states/resume/lab_first_entry` (v023 seed 1 before
step 126, just before the first entry into Oak's lab), 600 s each, one seed.
Each result is one sample. Metrics were fixed before reading either run, from
the v021-v024 behaviour analysis (`docs/behaviour-analysis-v021-v024.md`);
script `compare.py` in the session's job folder.

## What changed

| Version | Prompt | Changes | Code snapshot (sha256 prefix) |
|---|---|---|---|
| v025 | 0.25 | Planner rule: a target that matches the objective is worth choosing only "while it can still give something new"; WHERE SEEN removed; a note over 160 characters is cut, not refused | `e1cd3b40e4101d65` |
| v026 | 0.26 | v025 plus: `YOUR LAST PLANS` thread (last 6 planner turns: what was planned, said, and what came of it); `set_target` takes 1-3 labels, the next taken without a planner call when a step is done or ends by map change; doors and edges done only by going through (bug H-D below) | `1c3f38a38011cad4` |

v025 went first because the GPU was ready before the thread was built; it
measures the rule change alone.

## v025 result

| Measure | v024 seed 1 | v024 seed 2 | v025 seed 1 |
|---|---|---|---|
| Highest checkpoint | C3 | C3 | C3 |
| Steps | 126-272 | 126-223 | 126-250 |
| Planner calls refused | 7 | 15 | 1 |
| Lab door chosen from the lab doorstep (16,14) | 3/5 | 2/7 | 0/5 |
| Unseen area or edge chosen in Pallet Town | 0/11 | 0/12 | 1/12 |
| Left Pallet Town | no | no | no |

The doorstep pull is gone in this sample, and refusals nearly vanished (the
cut note). The model still did not leave town. It formed a firm belief from
Mom's line ("PROF. OAK, next door, was looking for you"): "Mom said Prof. Oak
is in Pallet Town; must search the town thoroughly". It chose signs, people
and doors in town. Its one `EN` (step 206) took it to row 3, two rows below
Oak's trigger; the next call chose a door.

## Harness bug found: H-D. Doors and edges "done" without going through (fixed in 0.26)

`target_done` for a door returned `world.entered(...)`, a mark that is never
cleared and so remembers earlier visits. A door entered once was "done" one
step after it was chosen again, the player still on the same map; the edge
`crossed` mark behaved the same. The planner was asked again each step and
the executor wandered (v025, steps 157-198: `D2` in Oak's lab "done" 12 times
while the player stayed inside).

Door and edge endings with no map change:

| Run | No map change | After a real passage |
|---|---|---|
| v023 seed 1 | 12 | 28 |
| v024 seed 1 | 9 | 12 |
| v024 seed 2 | 13 | 18 |
| v025 seed 1 | 16 | 9 |

**Fix (0.26):** a door or edge is done only by going through it, which the
map-change ending already handles. Checks: `a door entered on an earlier visit
is not done until entered`, `an edge crossed before is not done until crossed`.
The old check `edge done when crossed` asserted the bug and was removed.

## v026 result

| Measure | v025 seed 1 | v026 seed 1 |
|---|---|---|
| Highest checkpoint | C3 | C3 |
| Steps | 126-250 | 126-272 |
| Accepted planner calls | 42 | 18 |
| Planner calls refused | 1 | 5 |
| Lab door chosen from the lab doorstep | 0/5 | 0/3 |
| Unseen area or edge chosen in Pallet Town (first label) | 1/12 | 0/5 |
| Plans with more than one label | - | 7/18 |
| Next steps taken without a planner call | - | 7 |
| Northmost Pallet Town row reached | 3 | 7 |
| Left Pallet Town | no | no |

The plan mechanism works: half the plans had two or three steps, every next
step that existed on the new map was taken, and planner calls fell from 42 to
18. Twice the planner planned exactly the exit we wanted, `D2` then `EN`,
inside the lab (steps 143, 220).

### Finding V26-A. The executor walks back into the lab

Both times the plan reached `EN`, the executor's first call on the doorstep
was `go_to("D3")`, back into Oak's lab (steps 160, 222; again at 253 with
target `S2`). Its prompt at step 222: `OBJECTIVE: Find Prof. Oak at his lab to
receive starter Pokemon`, `TARGET: EN`, and `D3 -> Oak's lab · you came out
of here` one tile away. The executor is told "the target is guidance; you may
deviate from it", and the objective (never updated by the planner) names the
lab. The doorstep pull measured in the planner now acts through the executor.

### Finding V26-B. The thread let the planner believe it got the starter

From step 141 the planner opened with "My last plan achieved talking to Prof.
Oak and receiving my starter Pokemon". Its step 133 reply said "I will now
talk to Prof. Oak" and targeted `N2`, the aide. The thread repeats that line
under "You said" and reports only "N2 done", so the model took its own intent
as the outcome. The objective then turned to "find the Gym route".

## Next (to discuss before building)

1. Executor: show the planner's current line ("You said") with the plan, and
   say the target comes before the objective; or narrow deviation to cases
   the target cannot handle (dialogue, a blocked path). V26-A.
2. Thread outcomes in the game's words: a person or sign step done shows the
   reply it gave (`N2 done: "I study POKeMON as PROF. OAK's AIDE."`), so the
   outcome is not the model's own intent. V26-B.

## v027 result (prompt 0.27, snapshot `59fd093ca4470c19`)

Changes: the executor carries out the target strictly (a movement call to
another point is refused with `error: the target is <label>; ...`, never
counted against the target); the thread quotes what a person said or a sign
read when the step is done, shows new Pokemon, items and badges, and records
the planner's own line as "You aimed to", without its claim about the last
plan.

| Measure | v025 | v026 | v027 |
|---|---|---|---|
| Highest checkpoint | C3 | C3 | C3 |
| Accepted planner calls / refused | 42 / 1 | 18 / 5 | 25 / 3 |
| Plans with more than one label / next steps taken | - | 7 / 7 | 13 / 6 |
| Executor calls refused as off target | - | - | 16 |
| Executor walked into the lab against the target | - | 3 | 0 (4 tries refused) |
| Unseen area or edge chosen in Pallet Town | 1/12 | 0/5 | 0/10 |
| Left Pallet Town | no | no | no |

The executor now follows the plan. The false "received my starter" belief did
not appear; replies say "Gary confirms Prof. Oak is absent". Two entries into
the lab came with no target at all (steps 289, 291), right after a refused
planner reply: with no target there is nothing to refuse against.

What remains is the planner's choice. With every sign and person in Pallet
Town done (step 286), its options were three doors and two unseen areas
(`EN unseen area north 8 tiles`, `EE`); it chose `D1, D3` and noted "Must find
Oak location via NPC dialogue or signs". In 10 Pallet Town plans it never
chose an unseen area. It treats people and signs as the only source of
information and doors as the way to them.

## Cost

v025: 12:04:22 deploy to 12:18:25, $0.46, GPU kept warm into v026. v026: 12:18:25 to 12:28:35 plus the 5 min scale-down, $0.49. v027: $0.62. Running total $18.99 of $20.
