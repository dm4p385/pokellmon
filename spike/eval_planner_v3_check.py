"""Checks for the planner eval v3 fair veto: own rollout only, never the
follow-up, on hand-made keys.

    .venv/bin/python spike/eval_planner_v3_check.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_planner_v3 import mistakes, own_tiers  # noqa: E402

failures = 0


def check(name: str, ok: bool) -> None:
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}")


def entry(firsts: list[int], bests: list[int] | None = None) -> dict:
    """A stored key entry: own-rollout tiers, and follow-up tiers that a
    hand-made key may set to anything."""
    bests = firsts if bests is None else bests
    return {"value": sum(bests) / len(bests),
            "blackout": sum(tier == -1 for tier in firsts) / len(firsts),
            "draws": [{"first": first, "best": best, "path": []}
                      for first, best in zip(firsts, bests)]}


def row(**labels: dict) -> dict:
    return {"key": labels}


# The nothing-new rule.
check("a nothing-new label beside a new one is a mistake",
      mistakes({"A": [0, 0, 0], "B": [1, 1, 1]}) == {"A"})
check("nothing new anywhere rejects nothing (no old-rule fallback)",
      mistakes({"A": [0, 0, 0], "B": [0, 0, 0]}) == set())
check("a new label beside a new label is no mistake",
      mistakes({"A": [1, 1, 1], "B": [2, 2, 0]}) == set())
check("one new draw in five is below NEW_TILES",
      mistakes({"A": [0, 0, 0, 0, 0], "B": [1, 0, 0, 0, 0]}) == set())
check("the mean over five draws decides",
      mistakes({"A": [0, 0, 0, 0, 0], "B": [1, 1, 1, 1, 1]}) == {"A"})

# The blackout rule.
check("a blackout while another label is safely new is a mistake",
      mistakes({"A": [-1, 3, 3], "B": [1, 1, 1]}) == {"A"})
check("a blackout beside a blacked-out new label is not",
      mistakes({"A": [-1, 3, 3], "B": [-1, 1, 1]}) == {"B"})
check("the only new label may black out",
      mistakes({"A": [-1, 2, 2], "B": [0, 0, 0]}) == {"B"})

# Refusals.
check("a refused label is a mistake even when alone",
      mistakes({"A": [-2, -2, -2]}) == {"A"})
check("a refused label beside a new one is a mistake",
      mistakes({"A": [-2, -2, -2], "B": [3, 3, 3]}) == {"A"})

# Never the follow-up: the same own rollouts, opposite best tiers.
low_own = row(A=entry([0, 0, 0], bests=[5, 5, 5]), B=entry([1, 1, 1]))
check("best is never read: a high follow-up does not save a nothing-new label",
      mistakes(own_tiers(low_own, ["A", "B"])[0]) == {"A"})
high_own = row(A=entry([2, 2, 2], bests=[-2, -2, -2]), B=entry([0, 0, 0]))
check("best is never read: a low follow-up does not refuse a label",
      mistakes(own_tiers(high_own, ["A", "B"])[0]) == {"B"})

# Matching a point's labels to stored draws.
check("a missing key row drops the point",
      own_tiers(None, ["A"]) == (None, "no key row"))
check("a label missing from the key drops the point",
      own_tiers(row(A=entry([1])), ["A", "B"]) == (None, "B: not in key"))
check("an unsupported label drops the point",
      own_tiers(row(A={"unsupported": "battle"}), ["A"])
      == (None, "A: unsupported"))
check("a draw without first drops the point",
      own_tiers(row(A={"draws": [{"best": 3}]}), ["A"])
      == (None, "A: draw without first"))
check("a matched point returns every draw's first tier",
      own_tiers(row(A=entry([1, 0]), B=entry([2, -1, 2])), ["A", "B"])
      == ({"A": [1, 0], "B": [2, -1, 2]}, ""))
sys.exit(1 if failures else 0)
