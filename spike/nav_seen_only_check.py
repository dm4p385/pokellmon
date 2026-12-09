"""Check: navigation never walks onto unseen tiles when enforce_seen is on.

    .venv/bin/python spike/nav_seen_only_check.py

Replays scripted episodes (the machinery of ``spike/executor_audit.py``:
``WorldPlanner`` as the quest-oracle planner and the scripted executor in
generated worlds, battle gates on and off) and asserts that no successful
walking step lands on a tile ``WorldMemory`` had not seen at the moment of the
step. The three named cases are the ones ``docs/executor-audit.md`` recorded
before the fix:

- seed 6006 gates=False: door D2 at (4, 11), goal (14, 17);
- seed 6008 gates=False: door D2 at (3, 10), goal (12, 20);
- seed 6018 gates=True:  door D1 at (17, 12), goal (10, 18).

A ``go_to`` whose goal is reachable on the full map but not over seen tiles is
reported for information: after the fix the navigator must refuse it, so it is
not a failure by itself. The failure is any unseen step.

The batch also checks that a refused target is not retried to expiry: no
target call (``go_to``/``talk_to``) may come back with the same error more
than ``NAV_RETRY_LIMIT`` times in a row, and every episode that reaches the
limit must have re-asked the planner with the ``target_blocked`` trigger.

Exit 0 when every episode took no unseen step and no target was retried past
the limit, 1 otherwise.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "src"))

import executor_audit  # noqa: E402
from pokellmon.sim.runner import NAV_RETRY_LIMIT  # noqa: E402

# seed, battle gates, the audit's door label and goal for that episode.
CASES = [
    (6006, False, "D2", (4, 11), (14, 17)),
    (6008, False, "D2", (3, 10), (12, 20)),
    (6018, True, "D1", (17, 12), (10, 18)),
]
# The audit's batch: seeds 6000-6019 with and without battle gates.
BATCH = [(seed, gates) for seed in range(6000, 6020) for gates in (False, True)]
TARGET_CALLS = ("go_to", "talk_to")


def longest_error_run(rows: list[dict]) -> int:
    """The longest run of one target call returning the same error, in a
    row, over the episode's rows (a planner call shares its row with the
    call it decided)."""
    longest = run = 0
    previous = None
    for row in rows:
        if row.get("auto"):
            continue
        call, result = str(row.get("call") or ""), str(row.get("result") or "")
        if (not result.startswith("error:")
                or call.split("(", 1)[0] not in TARGET_CALLS):
            previous, run = None, 0
            continue
        key = (call, result)
        run = run + 1 if key == previous else 1
        previous = key
        longest = max(longest, run)
    return longest


def blocked_trigger(rows: list[dict], planner_triggers: list[str]) -> bool:
    # The trigger the planner was asked with; rows miss the call that ended
    # the episode, so the triggers recorded at the policy are the source.
    return ("target_blocked" in planner_triggers
            or any(row.get("planner_called")
                   and row.get("planner_trigger") == "target_blocked"
                   for row in rows))


def main() -> int:
    ok = True

    def check(label: str, good: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and good
        print(f"{label:28} {'PASS' if good else 'FAIL'} {detail}")

    for seed, gates, door, tile, goal in CASES:
        result = executor_audit.play(seed, gates)
        unseen = result["unseen_steps"]
        only = result["only_unseen"]
        detail = (f"steps={result['steps']} unseen_steps={len(unseen)} "
                  f"only_unseen={len(only)}")
        if unseen:
            first = unseen[0]
            detail += (f" first {first['from']}->{first['to']} "
                       f"on {first['map']}")
        matched = [case for case in only
                   if case["label"] == door
                   and tuple(case["pos"]) == tile]
        if matched:
            detail += (f" [audit case: {door} at {tile} -> "
                       f"{matched[0]['goals'][0]}]")
        check(f"episode {seed} gates={gates}", not unseen, detail)

    total = Counter()
    over_limit, missing_trigger, worst = [], [], (0, None)
    for seed, gates in BATCH:
        result = executor_audit.play(seed, gates)
        total["episodes"] += 1
        total["unseen_steps"] += len(result["unseen_steps"])
        total["only_unseen"] += len(result["only_unseen"])
        run = longest_error_run(result["rows"])
        total["max_error_run"] = max(total["max_error_run"], run)
        if run > worst[0]:
            worst = (run, (seed, gates))
        if run > NAV_RETRY_LIMIT:
            over_limit.append((seed, gates, run))
        if run >= NAV_RETRY_LIMIT:
            total["limited"] += 1
            if not blocked_trigger(result["rows"],
                                   result["planner_triggers"]):
                missing_trigger.append((seed, gates))
    check("batch 6000-6019 both gates", total["unseen_steps"] == 0,
          f"{total['episodes']} episodes, unseen_steps={total['unseen_steps']}, "
          f"only_unseen={total['only_unseen']}")
    check(f"target retries <= {NAV_RETRY_LIMIT}", not over_limit,
          f"longest same-error run {worst[0]} at {worst[1]}, "
          f"{len(over_limit)} episodes over: {over_limit[:3]}")
    check("target_blocked re-asks planner", not missing_trigger,
          f"{total['limited']} episodes reached the limit, "
          f"{len(missing_trigger)} without the trigger: {missing_trigger[:3]}")

    print("ALL PASS" if ok else "SOME FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
