# Run notes: `qwen35_9b_v011_seed1`

Run started 2026-12-05 01:15 UTC. The first run on prompt 0.11 (WHERE SEEN line,
explore rule, done marks, refusal memory, one capture point for text).

- Model: Qwen/Qwen3.5-9B, seed 1, model-card sampling (temp 0.7, top-p 0.8,
  top-k 20, presence 1.5), caps 400 calls / 900 steps / 1200 s.
- Serving: Modal, one L40S, TP1, fp16.
- Code provenance: uncommitted working tree on top of `828255e`. No diff was saved for this run, so its exact code can only be recovered approximately from the fixes listed in these notes.
- Code: uncommitted on top of `828255e`.
- Log: `states/pilot/qwen35_9b_v011_seed1.jsonl`.

## Result

**C3 (Oak's lab) at step 85.** It stopped at the 1200 s wall clock after 278
steps: 116 executor calls and 88 planner calls, of which 53 were refused. The
previous best on Modal was C2, so this is better. But steps 85 to 278 were
spent in and around Oak's lab, and it never reached C4.

| Map | Steps |
|---|---|
| Oak's lab | 183 |
| Pallet Town | 46 |
| Player's house 2F | 22 |
| Rival's house | 19 |
| Player's house 1F | 8 |

What the model did well:

- It read every sign and person in the house and in Pallet Town.
- It linked "PROF. OAK, next door" (Mom) and "Grandpa's LAB" (Daisy) and
  found the lab.
- In the lab, the planner concluded on its own: "Professor Oak is not
  present; I must leave the lab to find him elsewhere."

The game's own rule is that Oak appears when you try to leave Pallet Town
north. The model never tried the north edge `XN` (zero attempts).

## Harness problems (confirmed in the log; all fixed after the run)

### V-A. Area targets never finished (all run)

`_advance_target` returned early for `region` targets. It only ended them on
a map change, a blocked `explore` or expiry, never on reaching the area. So
`TARGET: EN · not reached` stayed up after `go_to("EN")` had said "reached",
and the planner was not asked again for many steps. This bug predates this
session: the dead `target_done` branch for regions sat below the early
return.
**Fix:** check `target_done` in the region branch and mark the region
reached. Check: `region done when standing in it`.

### V-B. A sign that opens on approach was recorded as a failure (steps 32, 36)

FireRed opens a sign's text when you walk or turn into it. The `go_to` walk
or the final turn opened it, then `face()` saw `dialogue` and returned
`error: face is only legal ... not dialogue`. Those signs went into "Tried
and failed" (`go_to("S1"); talk_to("S3"); go_to("S2")`) even though they had
been read.
**Fix:** `_approach` checks for open text after the walk and after the turn,
and returns `ok: at (x, y); its text opened (situation dialogue)`.
`talk_to` then does not press A, since that would skip the first page.
Check: `a sign that opens on approach is an ok with its text open`.

### V-C. Same words from two signs were filed under the first sign only (steps 52-59)

Pallet S1 and S4 both read "AAAAAAA's house": the player and the rival share
the save's default name. S4's reading was folded into C5 ("sign S1"). The
model never saw S4's words and re-read S4 three times.
**Fix:** a repeat from a new source adds that source to the clue
(`sign S1, sign S4`). Check: `same words from a second source list both
sources`.

### V-D. The CLUES block hid the newest clues (from about step 90)

`CAPS["clues"] = 220` tokens, and `_fit` keeps the *head*. So C10 onwards
never reached the model, including the rival's "Gramps isn't around". WHERE
SEEN pointed at "clue C11", which the model could not see.
**Fix:** CLUES keeps the newest lines (tail) and its budget rises to 600
tokens. KNOWN was cut the same way ("Tried and failed" was missing late in
the run), so its budget rises from 150 to 400. Check: `capped clues keep the
newest`.

### V-E. Places already visited could not be named, with no pointer (steps 140-277)

The planner tried `set_target("Pallet Town")` 7 times and `"Oak's lab"`
(while inside it) 18 times. The refusal menu listed "places: Player's house
1F, Player's house 2F", which are places that would also be refused. It
never said that D2 leads to Pallet Town. The model knew it had to leave but
could not find the label.
**Fix:**
- The place menu lists only the current map's place.
- A place on another map is refused with `D2 leads there`, when a seen door
  or edge names it.
- The current map is refused with `you are already in Oak's lab`.

Checks: `cross-map place refused, naming the door that leads there`, `the
current map as a done place says you are in it`.

### V-F. The walker pressed through text and ran from battles (design)

`Navigator._step` pressed A through any dialogue that opened mid-walk, and
ran from wild battles (`_clear_battle`). For the model arm, that is the
harness deciding: it reads for the model, it fights or flees for the model,
and the auto-advanced pages never reached the journal. Example: step 0, the
bedroom notice.
**Fix:**
- `Navigator(hand_over=True)` for model policies (the runner passes
  `policy.is_model`).
- Walking stops with `ok: stopped at (x, y); a text opened | a choice prompt
  opened | a battle started (situation ...)`.
- The runner then pages the text as usual, so every page is journalled. Battle
  menus go to the model.
- A wild encounter shows the old text box for up to about 2 s before the
  battle flag sets, so the walker waits for it and reports the battle
  correctly.
- Scripted and oracle routes keep the old press-through. They are reference
  arms, and their checks and RAM hashes are unchanged.

Check: `a model's walk hands a wild battle over`.

Side finding: walking up beside the bedroom notice sometimes opens it, in 3 of
19 idle offsets. That is real game behaviour that the old walker hid. The model
now sees it. The fake-LLM check now gives planner and executor replies from
separate queues, so it no longer depends on that timing.

### V-G. Undone places on other maps were invisible (design gap)

Once inside the lab, nothing showed that Pallet Town still had an unexplored
north edge (`XN`) and unread areas. That is the "no clue, so explore" half of
the user's balance rule.
**Fix:** a KNOWN line, `Not done on other maps: Pallet Town: edge XN, area
ES, ...`. It is built from the points the player saw on their last visit to
each map, and is memory only: it decides nothing. Check: `not-done points on
other visited maps are remembered`.

### Smaller ones

- `"NPC"` and `"PC"` tripped objective grounding as unseen names. They are now
  in the allowlist.
- `talk_to("N2")` in the lab returned "nothing to interact with" 12 times.
  The model kept trying. Not yet investigated.
- The PC menu prompt is still stored as clue C2 (known, minor).

## Cost

Deploy 01:11:50 to stop 01:35:57, about 24 GPU minutes, about $0.78.
