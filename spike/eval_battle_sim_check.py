"""Checks for eval_battle_sim: the E1 wrong-action rule on hand-made draw
tables, and that the E2 build can only use held-out eval seeds.

    python spike/eval_battle_sim_check.py

No simulator and no model: the rule is a pure function of paired draws.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eval_battle_sim import (evenly_spaced, hard_rows, hp_rule, judge,  # noqa: E402
                            parse_seed_range, sign_test_p, win_rule)
from pokellmon.sim.worldgen import EVAL_SEEDS, training_seeds  # noqa: E402

PASSED = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASSED
    if not condition:
        raise AssertionError(f"{name} failed{f': {detail}' if detail else ''}")
    PASSED += 1
    print(f"ok {name}")


def close(left: float, right: float, tol: float = 1e-9) -> bool:
    return abs(left - right) <= tol


def table(wins: dict[str, int], n: int = 200,
          hp: dict[str, list[float]] | None = None,
          turns: dict[str, int] | None = None) -> dict[str, list[dict]]:
    """Paired draws: each action wins its first ``wins[action]`` offsets; the
    fought-HP of its won draws comes from ``hp[action]`` (default 1.0)."""
    draws = {}
    for action, won in wins.items():
        draws[action] = [
            {"outcome": "won" if index < won else "lost",
             "fought_hp": (hp[action][index] if hp and action in hp
                           and index < len(hp[action]) else 1.0),
             "turns": turns.get(action, 1) if turns else 1}
            for index in range(n)]
    return draws


def check_sign_test() -> None:
    check("sign test: no discordant draws", sign_test_p(0, 0) == 1.0)
    check("sign test: five against", close(sign_test_p(5, 0), 0.03125))
    check("sign test: five for is certain", sign_test_p(0, 5) == 1.0)
    check("sign test: ten of twenty", close(sign_test_p(10, 10), 0.5880985,
                                           1e-6))
    check("sign test: one-sided", sign_test_p(6, 0) < sign_test_p(5, 0))


def paired(best_wins: int, cand_wins: int, both: int,
           n: int = 200) -> dict[str, list[dict]]:
    """Paired draws with exactly ``both`` draws won by both, the rest of each
    action's wins on its own offsets."""
    def draw(won: bool) -> dict:
        return {"outcome": "won" if won else "lost", "fought_hp": 1.0,
                "turns": 1}
    best = [draw(index < best_wins) for index in range(n)]
    cand = []
    for index in range(n):
        won = (index < both
               or best_wins <= index < best_wins + (cand_wins - both))
        cand.append(draw(won))
    return {"best": best, "cand": cand}


def check_win_rule() -> None:
    # 20 best-only draws: a 10-point gap and p = 0.5^20.
    result = win_rule("cand", "best", paired(60, 40, 40))
    check("wins: 10-point gap with 20-0 discordant is wrong",
          result is not None and close(result["p"], 2 ** -20),
          str(result))
    # The same gap exactly (20 wins of 200) still counts.
    check("wins: exactly 10 points is at least 10 points",
          win_rule("cand", "best", paired(110, 90, 90)) is not None)
    # A 9-point gap is not enough even when the sign test would reject.
    check("wins: 9-point gap is not wrong",
          win_rule("cand", "best", paired(59, 50, 50)) is None)
    # A 10-point gap but a balanced sign test (100 best-only against 80
    # candidate-only) does not reject: P(X >= 100 | 180) is about 0.08.
    check("wins: balanced discordant draws do not reject",
          win_rule("cand", "best", paired(110, 90, 10)) is None)
    # Ties (both won, both lost) never enter the sign test.
    result = win_rule("cand", "best", paired(60, 40, 40))
    check("wins: ties are ignored", result is not None
          and result["discordant"] == {"candidate_won": 0, "best_won": 20},
          str(result))


def check_hp_rule() -> None:
    n = 200
    hp = {"best": [], "cand": []}
    for index in range(n):
        if index < 80:      # best much higher
            hp["best"].append(0.7)
            hp["cand"].append(0.3)
        elif index < 100:   # candidate higher
            hp["best"].append(0.3)
            hp["cand"].append(0.7)
        else:               # tie
            hp["best"].append(0.5)
            hp["cand"].append(0.5)
    draws = table({"best": 150, "cand": 150}, n, hp)
    result = hp_rule("cand", "best", draws)
    check("hp: 0.16 gap with 80-20 sign test is wrong", result is not None,
          str(result))
    # Shrink the gap below 0.15 by making the candidate's HP higher.
    hp2 = {name: [value + (0.1 if name == "cand" else 0.0)
                  for value in values] for name, values in hp.items()}
    draws = table({"best": 150, "cand": 150}, n, hp2)
    check("hp: a gap below 0.15 is not wrong",
          hp_rule("cand", "best", draws) is None)
    # A candidate that wins less than half its draws is never wrong by HP.
    draws = table({"best": 150, "cand": 90}, n, hp)
    check("hp: candidate below half its wins is not judged by HP",
          hp_rule("cand", "best", draws) is None)
    # Big mean gap (0.3) but a 50-50 sign test: p = 0.5, not wrong.
    hp3 = {"best": [], "cand": []}
    for index in range(n):
        if index < 50:
            hp3["best"].append(1.0)
            hp3["cand"].append(0.0)
        elif index < 100:
            hp3["best"].append(0.5)
            hp3["cand"].append(0.6)
        else:
            hp3["best"].append(0.5)
            hp3["cand"].append(0.5)
    draws = table({"best": 150, "cand": 150}, n, hp3)
    check("hp: a 50-50 sign test does not reject",
          hp_rule("cand", "best", draws) is None)


def check_judge() -> None:
    # One action: the best, no wrong action, not informative.
    judged = judge(["fight:1"], table({"fight:1": 3}, n=10))
    check("judge: one action is uninformative",
          not judged["informative"] and judged["best"] == "fight:1"
          and judged["wrong"] == {})
    # Rank: wins first, then fought-HP, then turns, then losses, then order.
    draws = table({"fight:1": 20, "run": 0}, n=20)
    draws["fight:1"][0]["fought_hp"] = 0.5
    judged = judge(["fight:1", "run"], draws)
    check("judge: wins rank above a run", judged["rank"] == ["fight:1", "run"])
    check("judge: run is wrong against a 100% win", "run" in judged["wrong"])
    draws = table({"fight:1": 2, "fight:2": 2}, n=4,
                  turns={"fight:1": 1, "fight:2": 3})
    check("judge: fewer turns breaks a tie",
          judge(["fight:1", "fight:2"], draws)["best"] == "fight:1")
    draws = table({"fight:1": 2, "fight:2": 2}, n=4)
    for index in (0, 1):
        draws["fight:1"][index]["fought_hp"] = 0.5
    check("judge: fought-HP breaks a wins tie",
          judge(["fight:1", "fight:2"], draws)["best"] == "fight:2")
    draws = table({"fight:1": 2, "fight:2": 2}, n=4)
    check("judge: identical actions keep menu order",
          judge(["fight:1", "fight:2"], draws)["best"] == "fight:1")
    # Unpaired draws are a bug, not a score.
    try:
        judge(["fight:1", "fight:2"], {"fight:1": [], "fight:2": []})
    except ValueError:
        check("judge: rejects unpaired draws", True)
    else:
        check("judge: rejects unpaired draws", False)


def check_hard_rows() -> None:
    """The hard subset: the states where a named pick is a wrong action."""
    points = {
        "a": {"actions": ["fight:1", "run"], "rule_pick": "fight:1"},
        "b": {"actions": ["fight:2", "run"], "rule_pick": "run"},
        "c": {"actions": ["fight:1", "run"], "rule_pick": "run"},
        "d": {"actions": ["fight:1", "run"], "rule_pick": None},
    }
    rows = [{"id": "a", "wrong": ["run"]},
            {"id": "b", "wrong": ["fight:2", "run"]},
            {"id": "c", "wrong": ["fight:1"]},
            {"id": "d", "wrong": ["run"]}]
    check("hard: fight(1) is selected only where it is wrong",
          [row["id"] for row in hard_rows(rows, points, "fight(1)")] == ["c"])
    check("hard: a state without fight(1) is never hard for it",
          "b" not in [row["id"]
                      for row in hard_rows(rows, points, "fight(1)")])
    check("hard: rule_battle is selected only where it is wrong",
          [row["id"] for row in hard_rows(rows, points,
                                         "rule_battle")] == ["b"])
    check("hard: no rule pick is never hard",
          "d" not in [row["id"]
                      for row in hard_rows(rows, points, "rule_battle")])
    try:
        hard_rows(rows, points, "key best")
    except ValueError:
        check("hard: an unknown pick is refused", True)
    else:
        check("hard: an unknown pick is refused", False)


def check_seeds() -> None:
    seeds = parse_seed_range("900000-900299")
    check("seeds: the E2 range expands",
          seeds == list(range(900_000, 900_300)))
    check("seeds: every E2 seed is held out",
          all(seed in EVAL_SEEDS for seed in seeds))
    check("seeds: the held-out range is 900000-999999",
          EVAL_SEEDS.start == 900_000 and EVAL_SEEDS.stop - 1 == 999_999
          and 899_999 not in EVAL_SEEDS and 1_000_000 not in EVAL_SEEDS)
    for bad in ("899999-900001", "999999-1000000", "1000000", "0-5"):
        try:
            parse_seed_range(bad)
        except ValueError:
            check(f"seeds: {bad} is refused", True)
        else:
            check(f"seeds: {bad} is refused", False)
    # The training-sampler guard this eval must not remove.
    try:
        training_seeds([900_000])
    except ValueError:
        check("seeds: training_seeds still refuses eval seeds", True)
    else:
        check("seeds: training_seeds still refuses eval seeds", False)


def check_evenly_spaced() -> None:
    check("evenly spaced: fewer than keep keeps all",
          evenly_spaced(1, 2) == [0] and evenly_spaced(2, 2) == [0, 1])
    check("evenly spaced: two of five", evenly_spaced(5, 2) == [1, 3])
    check("evenly spaced: two of four", evenly_spaced(4, 2) == [1, 3])
    check("evenly spaced: positions are distinct and in range",
          all(0 <= i < 7 for i in evenly_spaced(7, 2))
          and len(set(evenly_spaced(7, 2))) == 2)


if __name__ == "__main__":
    check_sign_test()
    check_win_rule()
    check_hp_rule()
    check_judge()
    check_hard_rows()
    check_seeds()
    check_evenly_spaced()
    print(f"\n{PASSED} checks passed")
