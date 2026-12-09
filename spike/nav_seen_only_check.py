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

Exit 0 when every episode took no unseen step, 1 otherwise.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "src"))

import executor_audit  # noqa: E402

# seed, battle gates, the audit's door label and goal for that episode.
CASES = [
    (6006, False, "D2", (4, 11), (14, 17)),
    (6008, False, "D2", (3, 10), (12, 20)),
    (6018, True, "D1", (17, 12), (10, 18)),
]
# The audit's batch: seeds 6000-6019 with and without battle gates.
BATCH = [(seed, gates) for seed in range(6000, 6020) for gates in (False, True)]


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
    for seed, gates in BATCH:
        result = executor_audit.play(seed, gates)
        total["episodes"] += 1
        total["unseen_steps"] += len(result["unseen_steps"])
        total["only_unseen"] += len(result["only_unseen"])
    check("batch 6000-6019 both gates", total["unseen_steps"] == 0,
          f"{total['episodes']} episodes, unseen_steps={total['unseen_steps']}, "
          f"only_unseen={total['only_unseen']}")

    print("ALL PASS" if ok else "SOME FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
