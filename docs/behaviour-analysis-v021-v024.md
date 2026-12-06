# Why the model loops between Oak's lab and Pallet Town (v021-v024)

Five counted seeds: v021 seeds 2 and 3, v022 seed 1, v023 seed 1, v024 seed 1
(resumed at step 126). Numbers from the step logs; scripts in the session's job
folder (`behaviour.py`, `lexical.py`). Only v023 seed 1 left town (step 287).

## What the numbers say

| Measure | Value |
|---|---|
| Pallet Town planner choices (accepted) | lab door 44, other doors 22, unseen areas 12, signs/people 13, north exit 1 |
| Pallet Town planner calls made on the lab door tile (16,14), right after leaving the lab | 46 of 85 |
| ... of those, lab door chosen again | 35 of 46 (76%) |
| Lab door chosen when the call is made elsewhere in town | 9 of 39 (23%) |
| Reasoning says "leave town / elsewhere", choice is a door | 15 of 18 |
| Planner replies with no reasoning line at all | 63% (median 68 tokens out; thinking is off) |
| North exit `XN` in the Pallet Town CHECKLIST | 3 of 23 calls in v023 seed 1, only once the player was near row 4 |
| First reasoning that Oak is absent | steps 118-222; the loop goes on after it in every seed |

## The mechanism

1. **The decision is made at the worst spot.** Leaving the lab ends the target
   ("door entered"), so the planner is called the moment the player appears on
   the lab doorstep. From there the visible window shows the south half of the
   town; the lab door is one tile away and marked "you came out of here". The
   north of town is one line, `EN unseen area north 14 tiles`. Three times out
   of four the planner sends the player straight back in. Away from the door
   the same model picks the lab only one time in four.

2. **The planner does not deliberate.** Thinking is disabled; most replies are
   the calls alone. Choice then follows surface cues: proximity, recency
   ("you came out of here") and word overlap with the objective (almost every
   objective names Oak; the door line says `-> Oak's lab`). Options with no
   words in common with the goal, unseen areas and edges, rarely win.

3. **Its intentions have no matching option.** When it does conclude "Oak is
   absent, leave Pallet Town" (v024 seed 1, step 191, now kept in NOTES), the
   CHECKLIST offers three doors, a south edge of water and an unseen area. The
   map block's `exits:` line lists the three building doors as the exits. The
   real exit, the Route 1 gap, is unseen and unnamed. "Leave town" becomes a
   door 15 times out of 18.

4. **Memory now holds the conclusion but cannot carry the plan.** A target is
   one label on one map; leaving the lab finishes it. The next call starts
   from the doorstep with no "and then go north".

5. **Labels change meaning between maps.** `D2` is the lab's exit and Rival's
   house in town; the model wrote "Rival's house just left" and then chose
   `D2` in town (v024 seed 1, step 126).

The v023 seed 1 exit fits this: the objective changed to "Reach Indigo Plateau
Gym" (a word with no door attached), and the planner was called near row 4,
where `XN` was listed. It chose `XN` and walked into Oak's trigger.

## Fixes, by expected effect

1. **Plans that outlive one target.** `set_target` takes up to three steps,
   e.g. `D2` then `EN`; the planner is called again when the plan ends, new
   text appears, or it stalls, not on every map change. The doorstep decision
   then belongs to the plan made inside, with the conclusion fresh. Removes
   mechanism 1 and 4. Harness change: medium.

2. **Planner thinking on** (Qwen3.5 thinking mode, planner only, with a token
   cap). Targets mechanism 2 directly. Costs latency: planner calls are about
   one per four steps, so fewer steps per run. Sampling is the user's call.

3. **Options that match its intentions.** A direction target,
   `set_target("north edge")`, legal whenever that edge is not known to be
   blocked: the executor heads that way through unseen ground until a new map,
   a blocked edge or new text. Rename `exits:` to `doors:` and list each edge
   with its status (`north edge: not seen yet`). Fog of war holds: nothing
   says the edge can be crossed. Mechanism 3. Small.

4. **One name per door everywhere** (`D2` in TARGET HISTORY and NOTES always
   with its map and destination). Mechanism 5. Small.

Recommended order: 1 and 3 together, test from `states/resume/lab_first_entry`;
2 as a separate arm on the same resume point so its effect is measured alone.
