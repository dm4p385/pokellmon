# Run notes: `qwen35_9b_v021` (door visit memory) and the 0.22 fixes

Prompt 0.21, code snapshot `states/pilot/qwen35_9b_v021_code.diff` (sha256
prefix `91e7e019bc62ce21`). Start: `states/new_game.state`. Seed 1 stopped at
its first model call with HTTP 303 (the Modal container was not ready); the
client now waits through 303s (`spike/live_llm.py`, infrastructure only, not
in the snapshot). Seed 1 is not counted and was not re-run.

## Result

| Measure | Seed 2 | Seed 3 |
|---|---|---|
| Highest checkpoint | C3 (step 96) | C3 (step 64) |
| Steps in 1200 s | 286 | 274 |
| Planner refusal rate | 0.14 | 0.44 |
| Planner calls with no target | 0.14 | 0.43 |
| Back-and-forth door trips | 29 | 37 |
| `EN` chosen in Pallet Town | 1 | 1 |

Both seeds end in the same loop: lab, Pallet Town, lab, Pallet Town, one or
two steps each. The planner picks the lab door `D3` in town and the exit `D2`
in the lab. The door line "visited 9x · nothing new read there in the last 5
visits" was shown and ignored.

## Harness problems found

### R-A. A later unseen area north was shown done (fixed in 0.22)

`EN` means "unseen area north of the player": the label is relative, its
tiles change. The harness marked the label reached once the player stood on
one of its tiles, so every later northern area was shown "· reached · done"
and refused as a target. Seed 2, steps 231-237: `EN unseen area north 4 tiles
(12,3) · reached · done`; (12,3) is two rows below Oak's trigger (12,1). The
planner's own reasoning wanted to "re-evaluate the map for any unseen areas";
the harness had ruled the right one out.

A listed area can never be done: standing on a border tile shows its unseen
neighbour, so the area disappears from the list once nothing unseen is left.
**Fix (0.22):** no done mark for unseen areas, in the CHECKLIST, the refusal
list or "Not done on other maps". Check: `a listed region is never shown
done`.

### R-B. The model could not see that it was shuttling (fixed in 0.22)

The planner saw only `D2@Oak's lab · done` repeated in TARGET HISTORY. The
movement-loop detector needs three tiles or fewer, so a two-map shuttle never
fired it; the planner was called with "target done" after each door.
**Fix (0.22):** a fact line under the trail, `Back and forth: Pallet Town <->
Oak's lab 3 times since step N; no new text read since then`, from the third
round trip with nothing new read; and each third such trip calls the planner
with trigger `stall`. Choosing something else stays the model's job. Checks:
`back and forth shown from the third round trip`, `third round trip calls the
planner`, `new text clears back and forth`.

### R-C. History labels copied as targets (fixed in 0.22)

The planner replied `set_target("D3@Pallet Town")` (4 times in seed 2's last
60 steps), copying TARGET HISTORY's form. Refused, so the step ran without a
target. **Fix (0.22):** `label@map` naming the current map is that label;
another map's is still refused. Check: `label@this map is that label;
label@another map refused`.

## Cost

09:34 to 10:22:47, $1.58. Running total $14.98 of $20.
