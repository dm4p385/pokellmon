# Run notes: `qwen35_9b_v012_seed1`

Run started 2026-12-05 01:45 UTC on prompt 0.12: the v011 fixes, including
the model walker handing over text and battles. Caps 400 calls / 900 steps /
1800 s, same sampling and serving as v011. Not comparable 1:1 with v011.

- Code provenance: uncommitted working tree on top of `828255e`. No diff was saved for this run, so its exact code can only be recovered approximately from the fixes listed in these notes.

## Result

**C2 (Pallet Town) at step 77.** I stopped the run by hand at step 148
(12.7 min) to save budget. From step 28 the planner held the objective "Find
the PC to save progress before exploring further" and went up and down the
stairs to the bedroom PC about six times. It got 41 of 70 planner calls
refused, and the planner was called on almost every free step.

## Findings

### W-A. A menu prompt filed as a clue started a fixation

C2 was `sign S1: "AAAAAAA booted up the PC. What would you like to do?"`.
That is the PC's menu prompt, the game's UI. The planner made it the
objective and never let go, even after Mom's Oak clue arrived.
**Fix (prompt 0.13):** a conversation that ends because a menu opened, such
as the PC or a shop counter, is still counted as read (CHECKLIST shows
`done`) but is not filed as a clue. A yes/no question inside a conversation
still is. Check: `a prompt that opens a menu is read, not a clue`.

### W-B. The exits line called doors "warp", and listed fake doors

The map's `exits:` line said `warp (10, 2) -> ...` where CHECKLIST said `D1`.
It also listed non-working warp tiles that CHECKLIST hides, such as the sides
of a doormat. That produced 7 refusals of `set_target("warp")` here and
`warp (3, 8)` in v011.
**Fix (prompt 0.13):** exits name working doors by their CHECKLIST label
(`D1 (10, 2) -> ...`) and leave out fake doors. The oracle's parser is
updated to match, and Gate 1 still passes.

### W-C. A refused plan means a planner call on the next step

A refused reply leaves no target, and "no target" fires the planner on the
next step: 41 "no target" calls out of 70. That doubles the time per step
when the planner is confused. It's a cost, not a bug: the fixes above remove
the refusal causes seen here. Watch it in the next run.

### Confirmed working

- The walker hand-over: the bedroom notice and Pallet signs opened mid-walk
  and were paged by the runner. No "face" errors and no false failures.
- `D4 leads there`: refusals named the door, and the planner followed it.

## Cost

Deploy 01:41:28 to stop 01:57:53, about 16.5 GPU minutes, about $0.53.
