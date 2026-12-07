"""Checks for the battle eval's reply parser and action list: a reply scores
only if the live executor would accept it, and item names match in any case.

    .venv/bin/python spike/eval_battle_v2_check.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_battle_v2 import action_of, score  # noqa: E402
from outcome_table import battle_actions  # noqa: E402

failures = 0


def check(name: str, ok: bool) -> None:
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}")


MENU = "battle_menu"
check("fight(1)", action_of("fight(1)", MENU) == "fight:1")
check("run()", action_of("run()", MENU) == "run")
check('use_item("POTION")', action_of('use_item("POTION")', MENU) == "item:POTION")
check('use_item("potion", "active") upper-cased',
      action_of('use_item("potion", "active")', MENU) == "item:POTION")
check("thinking stripped",
      action_of("<think>fight(2)</think>fight(1)", MENU) == "fight:1")
check("prose plus a call is rejected",
      action_of("I will attack. fight(1)", MENU) is None)
check("two calls are rejected", action_of("fight(1)\nfight(2)", MENU) is None)
check("bad index fight(9)", action_of("fight(9)", MENU) is None)
check("run is not offered in the move list",
      action_of("run()", "battle_moves") is None)

point = {"situation": MENU, "acceptable": ["fight:1"],
         "values": {"fight:1": 1.5, "fight:2": 0.0, "run": 0.0}}
check("a move with no PP is wrong, worst regret",
      score(point, "fight(3)", "deepseek") ==
      {"answer": "fight:3", "parsed": True, "correct": False, "regret": 2.5})
check("unparsed is wrong", not score(point, "go left", "deepseek")["correct"])

state = {"situation": MENU,
         "battle": {"player": {"hp": 5, "max_hp": 20, "species": 7, "level": 5,
                               "moves": [{"pp": 1}, {"pp": 0}]}},
         "party": [{"species": 7, "level": 5, "hp": 5, "max_hp": 20}],
         "bag": {"items": [{"name": "Potion", "quantity": 1}]}}
check("state's mixed-case potion becomes an upper-case action",
      battle_actions(state, False) == ["fight:1", "run", "item:POTION"])
sys.exit(1 if failures else 0)
