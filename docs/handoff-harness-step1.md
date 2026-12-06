# Step 1: harness fixes (any model, no live runs)

For the implementing agent. These bugs cost both models equally, so they go
before any more model runs. **No live model runs in this step.** The gate is
`spike/check_all.py` plus the door checks below.

Current repo: `be1ad74` (evidence), change set `187f349`. Preserve the fixes
already in: ghost NPCs, live NPC labels, target-failure counting, repeated-talk
refusal, NPC identity, warp settle, goal-directed planner prompt.

## 1. Fake doors

`world.points()` lists every map warp that has been seen and is visible:

```python
for warp in mapdata["warps"]:
    tile = (warp["x"], warp["y"])
    if tile not in seen or tile not in visible:
        continue
    label = self._label(key, f"door:{tile[0]},{tile[1]}", "D")
    ...
```

Some warp tiles are not actually usable door/stairs/mat tiles. `D2` at `(5,8)`
was listed and cost about 55 steps of failed `warp did not fire` attempts.

Fix:

- list a warp only when its tile is a working tile — a door, stairs or mat
  (use the map tile behaviour, not just the warp list);
- add a check that every listed door fires: from a recorded state, walk each
  listed door in the house and Pallet Town and assert the map changes;
- no fake door in CHECKLIST.

## 2. Pathing error

`navigation.py:214` returns:

```
error: could not reach (4,15) from (4,14)
```

Reproduce it on the recorded state, find whether the tile is actually
reachable, and fix the pathfinder or the blocked-tile check. Add a regression
check.

## 3. Full dialogue text and a permanent clue list

The journal stores only the visible page; Mom's line is cut to about 22
characters and then scrolls out. Keep whole lines, and add a permanent clue
list that survives the page:

```
C3 MOM: "…PROF. OAK, next door…"
```

- Do not truncate a line to the visible page width; store the line the game
  produced.
- The clue list is permanent harness memory: one entry per clue, with a short
  id, the speaker/source, and the line. It must survive save/load.
- Show it in the observation with the game's words, not an interpretation.
- Add a check that a multi-page NPC line is kept whole and its clue appears.

## 4. Exploring a direction is not done on the first edge tile

`target.py` currently:

```python
if target.kind == "region":
    tile = [state["x"], state["y"]]
    return tile in (target.frontier or [])
```

An `E` target counts as done as soon as the player stands on one edge tile.
Change it so the target ends only when:

- the map changes, or
- the way is blocked, or
- that direction has nothing unseen left.

Use the executor's `explore(direction)` result and the current map/seen tiles.
Add a check for each ending and for the not-yet-done case.

## 5. Small fixes

- **Done-target refusal switch:** turn the `set_target` “already done in this
  map visit” refusal into a configuration switch (`refuse_done_targets` or
  equivalent). Default on for runs, off for the testing configuration; record
  it in the manifest.
- **Remove the “(visited, N unchecked)” count** from CHECKLIST lines. Keep the
  visited fact if useful, but drop the unchecked count.
- **Transport retries:** seed 1 died on an HTTP error. The live client retries
  connections but not HTTP 5xx/timeouts. Add bounded retries with backoff for
  HTTP 5xx and timeouts, keep the existing retry-free validation, and record
  attempts. Add a check with a fake server that returns 503 once and then 200.

## Gate

- `spike/check_all.py` passes.
- Every door listed in the house and Pallet Town fires when walked through.
- No live model run.
- One agent-log entry; evidence for each item.
