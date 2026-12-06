# Run notes: `qwen35_9b_v015` (seed 1 only)

Run 2026-12-05 03:28-03:49 UTC, prompt 0.15. Same model, sampling and caps as
`docs/run-notes-v014.md`. Code snapshot `states/pilot/qwen35_9b_v015_code.diff`
(sha256 prefix `04c32d0d37b50b99`). Log: `states/pilot/qwen35_9b_v015_seed1.jsonl`.

The batch was planned for three seeds. It was stopped after seed 1 because
seed 1 showed a regression in 0.15 (Y-A below), so seeds 2 and 3 would have
spent about $1.30 on code known to be broken. Seed 2 was killed 2 s after it
started; its stub is kept as `qwen35_9b_v015_seed2_ABORTED.jsonl` and is not
a result.

## Result

C3 at step 34, then 169 of 231 steps in Oak's lab; no C4. Refusal rate 0.41,
back-and-forth trips 11 (v014: 14-27), re-reads 30.

The false "north edge: blocked" line is gone. Every Pallet Town row offered
`EN` (unseen area north); the model never took it. `XN` was never offered
because the north row was never seen. The lab door was listed on arrival
(the v014 arrival-tile fix works).

## Harness problems (fixed after the run, prompt 0.16)

### Y-A. The house's front door sometimes did not fire (regression in 0.15)

Step 16: `go_to("D2")` gave `error: the warp at (4, 8) did not fire`. The
house's arrow mat raises the text flag for two frames before it warps. The
0.15 door fix (X-B) stopped holding at the first frame of text, so the warp
never fired. 0.14 got through only by accident: it went on holding while it
waited, which is also what walked players past doorways.
**Fix:** the hold goes on through a text flag shorter than 60 frames, checking
the map every frame, and stops only for a text that lasts. Check: `a door whose
mat flickers text still fires`.

### Y-B. A page printed while the planner thought was never read (all versions)

`talk_to("N7")` gave `ok: interacted` five times in a row with no talk credit.
When a planner call fell on a text step, the step had already read the
screen while the page was still being typed. The game clock then ran about
190 frames while the planner thought, and the page finished. The step re-read
the screen but did not journal it, so the auto-advance's A closed a page that
had never been read. The person never got marked done and the model kept
coming back. Offline runs have no planner pause, which is why no check caught
it.
**Fix:** the re-read after the planner's pause goes through the journal's
single capture point before anything presses A. Check: `a page printed while
the planner thought is still read`.

## Cost

Deploy 03:24:46 to stop 03:49:09: 24.4 GPU minutes, about $0.79. The running
total is $5.32 of $20.
