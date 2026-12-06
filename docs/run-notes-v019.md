# Run notes: `qwen35_9b_v019_seed1` (model-played intro)

First run from `states/new_game.state`: the model plays Oak's intro. Prompt
0.19, code snapshot `states/pilot/qwen35_9b_v019_code.diff` (sha256 prefix
`2304174f125849a7`). Seeds 2 and 3 crashed at start: the batch script's
watchdog reused the variable `START`, which the new `--start` option reads.
Fixed (the watchdog uses `T0`); the retry was stopped for the fix below.

## Intro

The model picked BOY, typed "Ash", picked KAZ for the rival, answered no to
"was it KAZ?" and picked GREEN. Two malformed `choose` calls were refused and
it recovered. It reached the bedroom at step 35. The intro's words are clues
C1-C8, including "This is my grandson. He's been your rival since you both
were babies."

## Result

| Measure | Value |
|---|---|
| Highest checkpoint | C3 (step 77, including about 35 intro steps) |
| Steps in 1200 s | 280 |
| Steps in Oak's lab | 180 |
| Planner refusal rate | 0.40 (v018: 0.56) |
| "failed or expired twice" refusals | 0 (v018: 9) |
| Back-and-forth door trips | 25 |
| `EN` chosen in Pallet Town | 1 |
| Northmost row reached in Pallet Town | 4 (Oak's trigger is row 1) |

The lab no longer locks its exit. The model now leaves easily but bounces
back: on each arrival in Pallet Town the planner picks the lab door `D3`
("D3 leading to Oak's lab, which is the location where Oak resides according
to the signs and NPCs").

## Harness problem found: the exits line still called the north edge blocked

The map block's `exits:` line said `north edge: blocked (can't cross)` in
Pallet Town while the Route 1 gap was unseen. The 0.15 fix (X-A in
`docs/run-notes-v014.md`) guarded the CHECKLIST but not `exits_seen`, a second
place that renders edges. **Fix (0.20):** the same guard there. Check: `the
map's exits line does not call it blocked either`.

## Still open (design, not a bug)

`WHERE SEEN "OAK"` lists only clues with the literal word OAK, which are the
lab's signs and aides and Mom's "next door". It never lists "Gramps isn't
around" or the intro. If v020 keeps bouncing to the lab, drop the line so only
the clues speak.

## v020 seed 1 (prompt 0.20, exits-line fix)

Snapshot `states/pilot/qwen35_9b_v020_code.diff` (`9a8f0554cb765b8d`). C3 at
step 82; 291 steps, 187 in the lab; refusal rate 0.23; 31 back-and-forth
trips. No Pallet Town prompt said the north edge was blocked (0 of 24), and
`EN` was listed in 22 of them, but the planner chose the lab door `D3` in 15
and `EN` once. Northmost row 4.

Each Pallet Town visit reset the door's done mark, so `D3 -> Oak's lab` looked
new every time. **Change (0.21):** a door to a visited map says how often that
map was visited and, after two or more quiet returns, "nothing new read there
in the last N visits", as a person's line already says "nothing new since".
Facts only; nothing is refused. Check: `a door says how often its map was
visited, nothing new since`. Seeds 2-3 were stopped to try it.
