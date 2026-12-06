# Run notes: `qwen35_9b_v017` and `qwen35_9b_v018` (one clean seed each)

Both batches were stopped in seed 2 to swap in the next fix, at the user's
request; the cut seeds are renamed `*_seed2_ABORTED*` and not counted.

- Model: Qwen/Qwen3.5-9B, model-card sampling, 1200 s per seed, Modal L40S.
- Code snapshots: `states/pilot/qwen35_9b_v017_code.diff` (sha256 prefix
  `6ded10fd405c76fc`), `states/pilot/qwen35_9b_v018_code.diff`
  (`1222873b63821115`). Start: `states/bedroom.state`.

## Result

| Measure | v017 seed 1 | v018 seed 1 |
|---|---|---|
| Highest checkpoint | C3 | C3 |
| First step at C3 | 61 | 82 |
| Steps in 1200 s | 261 | 277 |
| Steps in Oak's lab | 183 | 178 |
| Planner refusal rate | 0.63 | 0.56 |
| `EN` (north of Pallet) chosen | 0 | 0 |
| Northmost row reached in Pallet Town | 7 | 7 |

Oak appears only when the player steps on (12,1) or (13,1) at Pallet Town's
north edge (pret `PalletTown` coord events, `OakTrigger`). Neither seed got
closer than row 7.

## Why the lab trapped the model

### L-A. The lab exit was locked by targets never tried (v017; fixed in 0.18)

The planner set the lab door `D2`; the executor did other things; the target
expired twice and the harness counted each expiry as a failure, so `D2` was
refused for the rest of the visit (30 "D2 failed or expired twice" refusals,
then 20 "'Pallet Town' is not a target here" with `Valid targets now: none`).
From step 185 the planner had worked out that Oak was not there ("C12
explicitly states he isn't around in his lab") and tried to leave about 50
times. **Fix (0.18):** an expiry counts as a failure only if the executor
went for the target. Check: `an expired target never tried is not locked; a
tried one is`.

### L-B. An error about another label locked the exit (v018; fixed in 0.19)

`talk_to("N8")`, a stale label, returned `error: unknown label 'N8'; valid
labels now: D2, N2, ...`. The harness counted an error as a failure of the
target when the target's label appeared anywhere in it, and `D2` appears in
the list of valid labels. Two such errors locked `D2` (6 refusals at the end
of the run). **Fix (0.19):** only the error's own words before "valid labels
now" are matched. Check: `an error listing the target among valid labels is
not its failure`.

### L-C. The model never saw why Oak was missing (fixed in 0.19)

Runs started in the bedroom, after Oak's intro, so the model never read "This
is my grandson. He's been your rival since you both were babies." The one
in-game counter-hint, the rival's "Gramps isn't around.", could not be tied
to Oak. Both names were also `AAAAAAA`, so "AAAAAAA: What, it's only
AAAAAAA?" could not tell rival from player. **Fix (0.19):** runs start at the
first frame of Oak's speech and the model plays the intro (see
`docs/milestones.md`, start protocol).

## Model behaviour (not harness bugs)

- The planner re-targets points marked done and asks for the current map.
- `EN` was offered in every Pallet Town prompt and never chosen.

## Cost

v017: 07:13:56 to 07:50:47, $1.20. v018: 07:52:43 to 08:19:30, $0.87.
Running total $11.53 of $20 (`docs/modal-budget.md`).
