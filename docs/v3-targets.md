# SFT v3 success targets (pre-registered 2026-12-13)

Agreed with the user before mix v5 is built and before any v3 eval runs.
v3 is judged on these, with every eval run under the same prompt switches
the adapter was trained with (target_fixes, facts_not_verdicts, show_status,
show_move_types, field_items).

| Metric | Target | References |
|---|---|---|
| E5 strategy split, win rate | >= 45% | base 9B 26.8%, v2e2 30.8%, heal rule 65.9%, heal_run 61.5%, solver 90.1% |
| E5 survived rate (won or ran, Amendment 6) | above heal_run's 74.7% on the split (80.6% overall) | |
| Low-HP planner probe (heals with an item or targets a heal place) | >= 70% | calibration arms to be reported with the probe; the 70% is a starting guess to revisit only if the calibration shows it is not meaningful, and only before v3 is scored |
| E3 quest progress | no regression beyond the paired CI vs v2e2 (0.489) | |
| E7 executor | no regression beyond the paired CI vs v2e2 (0.985) | |

Base 9B and v2e2 are re-run on E5 with the same switches on the v3 eval box,
so the paired comparisons use identical prompts. The reference numbers above
are from runs without the new switches.

## Low-HP probe calibration (2026-12-14, before v3 is trained or scored)

`spike/eval_low_hp.py` on `states/eval/low_hp_sw_tf_fnv_ss_smt_fi` (100
prompts, seeds 900000-900099, 50 with a POTION in the bag, 50 without; all
five switches on). Success = heals with an item or targets a heal place.

| Arm | Potion (n=50) | No potion (n=50) | All (n=100) |
|---|---|---|---|
| random | 50.0% [36.6, 63.4] | 18.0% [9.8, 30.8] | 34% |
| rule (always heals) | 100% | 100% | 100% |
| subq (the teacher) | 74.0% [60.4, 84.1] | 42.0% [29.4, 55.8] | 58% |

The 70% bar sits above the teacher (58%) and random (34%) and below the
always-heal rule, so it separates the arms; it is kept unchanged. The base
9B and v2e2 are measured on the eval box with the same switches (the probe's
model arms crashed before c882d3d, so no earlier model numbers exist).
