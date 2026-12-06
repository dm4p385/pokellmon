# Run notes: `qwen35_9b_v016` batch

Batch 2026-12-05 03:51-05:58 UTC, prompt 0.16. Same model, sampling and caps
as `docs/run-notes-v014.md`. Code snapshot
`states/pilot/qwen35_9b_v016_code.diff` (sha256 prefix `4ec694d0d34a0d3a`).

**This is not a three-seed result.** This dev machine went into idle sleep on battery
at 04:03:54 UTC and did not fully wake until 05:33:36 UTC:
- Seed 1 froze mid-run. Its 1200 s cap counted the sleep, so it stopped at 143
  steps. Its steps are valid but there are few of them.
- Seed 2 started during a brief dark wake. Its first request got an `HTTP 303`
  (most likely a cold container after Modal's 5-minute idle scale-down), it
  recorded no steps, and it hung until about 05:38. It is null.
- Seed 3 (05:38-05:58, awake) is the only clean seed.

## Result

| Measure | Seed 1 (short) | Seed 3 (clean) |
|---|---|---|
| Highest checkpoint | C3 | C3 |
| First step at C3 | 47 | 63 |
| Steps | 143 | 253 |
| Planner refusal rate | 0.14 | 0.62 |
| Back-and-forth door trips | 6 | 12 |
| Re-reads and re-talks | 10 | 32 |
| `XN` offered / tried | 0 / 0 | 0 / 0 |
| Lab door listed on arrival | yes | yes |

Door arrivals are now on the right tiles: Pallet (6, 8), the lab (6, 12) and
the rival's house (4, 8). Talks get their credit. In seed 3 every Pallet Town
row offered `EN` (19 of 19) and the model never chose it; 179 of 253 steps
were in Oak's lab.

## Harness problems (fixed after the batch, prompt 0.17)

### Z-A. Ordinary verbs were refused as unseen names

Objective grounding treats a capitalised word that is not a known sentence
verb as a name. So "Earn your first gym badge", the harness's own goal text,
was refused with `"Earn" has not appeared in anything you have read`. That
happened 14 times in v014-v016; "Locate", "Learn" and the generic "Leader"
were refused too.
**Fix:** common verbs (Earn, Locate, Learn, Obtain, ...) join the sentence-verb
list, and the generic titles LEADER and ROUTE join the allowlist. Unseen names
are still refused ("Earn a badge from Brock" is refused for "Brock"). Check:
`an ordinary verb or title is not taken for a name`.

### Z-B. The first A after walking up to a person could be ignored

`talk_to("N2")` (Oak's aide) failed 5 times with `nothing to interact with`.
After the approach the game ignores the first A; a second press 30 frames
later opens the text. Every retry by the model repeated the same quick
sequence, so every retry failed.
**Fix:** in model mode, if the first press opens nothing, `talk_to` waits 30
frames and presses once more. That is the same action repeated, not a choice.
Check: `talking to a person right after walking up to them works`.

### Z-C. The prompt offered a target that the harness always refused

The planner prompt said a target may be "a place that is the current map", and
the refusal menu listed `places:`. A current-map place is reached the moment
it is set, and is refused with `you are already in ...` once done. No log
shows one doing anything, and those refusals add up to 57 across v012-v016.
**Fix:** the prompt now says another map is reached through the door or edge
that leads to it, and refusal menus no longer list places. Checks: `menu lists
kinds, never places`, `the current map is never a target, done or not`.

## Serving fixes (batch script)

- `caffeinate -i -s -m` keeps the dev machine out of idle sleep for the batch. It
  does not help if the lid is closed.
- A watchdog kills a run that goes more than 5 minutes past its cap.
- The batch re-warms the server before every seed, not only the first.
- The batch skips the remaining seeds when the battery is under 20% and not
  charging.

## Cost

Modal was deployed 03:51:25-05:58:35 (127.2 minutes). If the GPU was up the
whole time that is $4.14, and the ledger records that as an **upper bound**.
With the 5-minute idle scale-down, the container probably shut down during
the sleep, so the real figure is likely lower. Check modal.com/usage.
