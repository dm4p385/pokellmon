# Run notes: `qwen35_9b_v014` batch (seeds 1-3)

Batch run 2026-12-05 02:17-03:23 UTC on one Modal boot. Prompt 0.14: the
walker hands text and battles to the model, region targets finish when reached,
"Not done on other maps", re-read and moved-person feedback, and menu prompts
are not clues.

- Model: Qwen/Qwen3.5-9B, model-card sampling (temp 0.7, top-p 0.8, top-k 20,
  presence 1.5), caps 400 calls / 900 steps / 1200 s per seed.
- Serving: Modal, one L40S, fp16.
- Code: uncommitted on top of `828255e`. Snapshot
  `states/pilot/qwen35_9b_v014_code.diff` (sha256 prefix `b58ebcfd297201b0`).
  Seed 3's process loaded its code at 03:03:06. The `src/` edits listed under
  "Fixed after the batch" were made after that, so seed 3 ran v014 code even
  though the working tree changed during its run.
- Logs: `states/pilot/qwen35_9b_v014_seed{1,2,3}.jsonl`.

## Result

The measures were fixed before the logs were read (`scratch/probe/run_measures.py`).
Ranges across three seeds; three samples at temperature 0.7 are too few for a
mean to mean much.

| Measure | Seed 1 | Seed 2 | Seed 3 | Range |
|---|---|---|---|---|
| Highest checkpoint | C3 | C3 | C3 | C3 |
| First step at C3 | 145 | 33 | 20 | 20-145 |
| Steps in 1200 s | 263 | 181 | 257 | 181-263 |
| Planner refusal rate | 0.32 | 0.24 | 0.42 | 0.24-0.42 |
| Share of planner calls from "no target" | 0.35 | 0.26 | 0.36 | 0.26-0.36 |
| Back-and-forth door trips | 26 | 27 | 14 | 14-27 |
| Re-reads and re-talks ("you have ... before") | 19 | 11 | 31 | 11-31 |

All three seeds reached Oak's lab, two of them within 35 steps, and none
reached C4. The rest of each run was spent going between the lab, the houses
and Pallet Town.

## Headline: the harness said the way forward was blocked

To reach C4 the player has to walk out of Pallet Town north toward Route 1;
Oak then stops them. No seed tried, and **`XN` was never offered once**. In the
Pallet Town prompts the CHECKLIST instead said `N  north edge: blocked (can't
cross)`:

| Seed | Pallet rows | Rows saying north is blocked | Rows offering `XN` |
|---|---|---|---|
| 1 | 18 | 8 | 0 |
| 2 | 54 | 50 | 0 |
| 3 | 30 | 27 | 0 |

The claim was false. The player had seen the north row only west of the Route
1 gap (x 0-10; the gap is x 12-13). The harness called an edge "blocked" when
the part it had seen had no walkable tile, even though the rest of it was still
unseen.

This is not the whole story. In v011 `XN` was listed in 24 Pallet rows and the
model still never tried it. The false line took away an option the model had
not been using anyway. The fix gives it back; whether the model takes it is
for the next batch to show.

## Harness problems (confirmed in the logs; all fixed after the batch)

### X-A. A partly seen edge was called blocked (all seeds)

See above. **Fix:** an edge is called blocked only once all its tiles have been
seen. Until then the unseen part shows up as an `E` area as usual. Check: `a
partly seen edge is not called blocked`.

### X-B. Entering a door walked the player on past it (all seeds)

The door's warp animation sets the text flag for a moment. The model-mode
walker took that for an interruption, then waited up to 3 s for a battle flag
**while still holding the direction**. So the player walked 2-6 tiles into the
new map:
- the lab, (6,6) or (6,7) instead of (6,12);
- Pallet from the lab, (16,15) instead of (16,13);
- Pallet from the house, (6,10) instead of (6,7).

In seed 1 the lab door (row 12) was never in view on arrival. For about 30
steps the planner asked to "find the exit" with `exits: none seen`. It tried
`set_target("Oak's lab")` and `"Pallet Town"`, both refused.
**Fix:** the walker releases the direction before it settles. Once the game
has settled, a doorway counts as entered, and only a text that is still open
counts as an interruption. Check: `a model's door entry stops on the arrival
tile`.

### X-C. One stray frame of text stopped a walk (seed 2, twice)

`go_to("N2")` returned `ok: stopped at (11, 18); free (situation free)`. The
same brief text flag, raised mid-walk, ended the walk although nothing had
opened. **Fix:** a step only reports an interruption if it is still there once
the game settles (up to 180 frames). Check: `a text flag gone once settled is
not an interruption`. The model-mode step also no longer has a path to the
scripted arms' press-through code.

### X-D. An area target could point at a tile a person stood on (seed 1)

`go_to("ES")` in the lab failed 7 times with `no path from (3, 2) to (3, 11)`;
an aide stood on (3, 11). Area targets used the nearest unseen-edge tile by
straight-line distance and did not treat people as obstacles. **Fix:** tiles
where people stand are not walkable when finding the unseen edge, and the
nearest tile is chosen by walking distance. Check: `an area target never
points at a tile a person stands on`.

## Model behaviour (not harness bugs)

- The planner re-targets points already marked done: seed 3 asked for `N3` 14
  times and seed 1 asked for `"Oak's lab"` 14 times while inside it. The
  refusals say why each time.
- The 1F front door is out of view from the stairs arrival (10, 2), and the
  door listed there is the stairs back up. The planner sometimes takes them to
  "leave the house". That is fog of war working as designed. `ES` is listed, so
  the model has the option to explore.
- The objectives invented goals not in any clue, for example "Heal the party at
  a Pokémon Center" with no party.

## Cost

Deploy 02:17:43 to stop 03:23:19: 65.6 GPU minutes, about $2.13. The running
total is $4.53 of $20.
