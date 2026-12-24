"""RunConfig.game_primer: the general goal and HOW THE GAME WORKS block.

Off must leave the planner prompt byte for byte; on must swap the goal and put
the block right after the rule on choosing targets, in the planner prompt only.

    .venv/bin/python spike/game_primer_check.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.observation import Observation, _caps  # noqa: E402
from pokellmon.prompts import (GAME_GOAL, GAME_PRIMER, GOAL,  # noqa: E402
                               PLANNER_SYSTEM, PROMPT_VERSION, planner_system)

FORBIDDEN = ("oak", "pallet", "viridian", "pewter", "brock", "parcel",
             "rival", "starter", "poke ball")


def main() -> int:
    results = []
    off = planner_system(facts=True, show_status=True, field_items=True)
    on = planner_system(facts=True, show_status=True, field_items=True,
                        game_primer=True)
    results.append(("off is the old prompt",
                    planner_system() == [f"prompt_version {PROMPT_VERSION}",
                                         "", *PLANNER_SYSTEM]))
    results.append(("on adds exactly the block",
                    [line for line in on if line not in off]
                    == [line for line in GAME_PRIMER]))
    choose = next(i for i, line in enumerate(on)
                  if line.startswith("Choose the target"))
    results.append(("block follows the choose rule",
                    on[choose + 2] == GAME_PRIMER[0]))
    text = " ".join([GAME_GOAL, *GAME_PRIMER]).lower()
    results.append(("names no walkthrough place, person or item",
                    not any(word in text for word in FORBIDDEN)))
    results.append(("goals differ", GOAL != GAME_GOAL))
    # The prompt the model gets, not just the line list: the system block was
    # cut at its cap with the primer on, losing the last three rules.
    for facts, status, items, primer in itertools.product((False, True),
                                                          repeat=4):
        obs = Observation(
            goal=GOAL, subgoals=[], plan=[], situation="free", tools=[],
            location="X", position=(0, 0), party=[], bag=[], badges=0,
            local_map="LOCAL MAP", known=[], journal=[], recent=[],
            points=[], checklist=[], target_line="", objective="", notes=[],
            intent="", history=[], named=[], loop_line="", trail="",
            point_items=[], progress="", failures=[], clues=[],
            facts=facts, show_status=status, field_items=items,
            game_primer=primer, caps=_caps(status, items))
        want = "\n".join(planner_system(facts, status, items, primer))
        results.append((f"whole system block in the prompt: facts={facts} "
                        f"status={status} items={items} primer={primer}",
                        obs.render_planner("start").text.startswith(
                            want + "\n\n")))
    for name, ok in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    passed = all(ok for _, ok in results)
    print("game_primer:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
