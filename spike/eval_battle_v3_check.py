"""Hand-made draw tables for the E1 wrong-action rule (docs/eval-v3.md).

No emulator, no game: each table is 40 paired draws with the fields the rule
reads (outcome, fought-HP, turns), and the rule is checked against what the
pre-registered text says. Run: .venv/bin/python spike/eval_battle_v3_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import eval_battle_v3 as e  # noqa: E402

DRAWS = 40


def table(wins: int | None = None, hp: float = 0.8, turns: int = 3,
          hp_at: dict[int, float] | None = None,
          win_at: set[int] | None = None) -> list[dict]:
    """40 draws; won at the first ``wins`` offsets (or ``win_at``), with
    ``hp_at`` overriding the fought-HP of single offsets."""
    if win_at is None:
        win_at = set(range(wins or 0))
    hp_at = hp_at or {}
    return [{"offset": offset,
             "outcome": "won" if offset in win_at else "ran",
             "fought_hp": hp_at.get(offset, hp),
             "turns": turns}
            for offset in range(DRAWS)]


def wrong(action: list[dict], best: list[dict]) -> bool:
    """The rule as build applies it: wrong by wins, else wrong by HP."""
    return (e.wrong_by_wins(action, best) or e.wrong_by_hp(action, best))


def check(name: str, condition: bool) -> None:
    if not condition:
        raise SystemExit(f"FAIL {name}")
    print(f"ok   {name}")


def main() -> None:
    # 1. A clear win-rate gap is wrong: 75% against 12.5%, 25 discordant draws.
    best = table(wins=30)
    action = table(wins=5)
    check("clear win-rate gap is wrong", wrong(action, best))
    check("best is never wrong", not wrong(best, best))

    # 2. A one-draw gap is not wrong, whatever the sign test says.
    best = table(win_at=set(range(20)))
    action = table(win_at=set(range(19)) | {20})
    check("one-draw gap is not wrong", not wrong(action, best))

    # 3. A 10-point gap with only 4 discordant draws does not reject (p=0.0625).
    best = table(win_at={0, 1, 2, 3})
    action = table(win_at=set())
    check("10-point gap, p=0.0625 is not wrong", not wrong(action, best))

    # 4. The HP rule: both win 30, mean fought-HP 0.9 against 0.64 on the draws
    #    both won, and the paired sign test rejects (20 worse, 2 better).
    best = table(wins=30, hp=0.9)
    hp_at = {offset: 0.5 for offset in range(20)}
    hp_at |= {20: 0.95, 21: 0.95}
    action = table(wins=30, hp=0.9, hp_at=hp_at)
    check("HP rule with a 0.15+ gap and sign test is wrong",
          e.wrong_by_hp(action, best))

    # 5. The same table with a 0.1 mean gap is not wrong.
    hp_at = {offset: 0.8 for offset in range(20)} | {20: 0.95, 21: 0.95}
    action = table(wins=30, hp=0.9, hp_at=hp_at)
    check("HP gap under 0.15 is not wrong",
          not e.wrong_by_hp(action, best))

    # 6. A 0.25 mean HP gap whose sign test does not reject (5 better, 10
    #    worse, p=0.15) is not wrong.
    hp_at = {offset: 0.5 for offset in range(10)}
    hp_at |= {offset: 0.95 for offset in range(10, 15)}
    action = table(wins=30, hp=0.9, hp_at=hp_at)
    check("HP gap with p=0.15 is not wrong",
          not e.wrong_by_hp(action, best))

    # 7. The HP rule needs both actions to win at least half their draws.
    best = table(wins=25, hp=0.9)
    action = table(wins=10, hp=0.5)
    check("HP rule needs half the draws won",
          not e.wrong_by_hp(action, best))

    # 8. Run in a wild battle: never a win, so wrong when a fight wins 10
    #    points more often with significance; not wrong when the gap is 10
    #    points but the sign test does not reject.
    actions = ["fight:1", "fight:2", "run"]
    draws = {"fight:1": table(wins=25), "fight:2": table(wins=20),
             "run": table(wins=0)}
    judged = e.judge(actions, draws)
    check("run is wrong when a fight clearly wins more",
          judged["best"] == "fight:1" and "run" in judged["wrong"])
    draws = {"fight:1": table(wins=4), "fight:2": table(wins=2),
             "run": table(wins=0)}
    judged = e.judge(actions, draws)
    check("run is not wrong on a 10-point gap without significance",
          "run" not in judged["wrong"])

    # 9. The rank's menu order: moves, items, switches, run; exact ties go to
    #    the earlier menu entry.
    check("menu order is moves, items, switches, run",
          e.menu_order(["run", "switch:2", "item:POTION", "fight:2", "fight:1"])
          == {"fight:1": 0, "fight:2": 1, "item:POTION": 2, "switch:2": 3,
              "run": 4})
    tied = {"fight:1": table(wins=20), "fight:2": table(wins=20)}
    judged = e.judge(["fight:2", "fight:1"], tied)
    check("an exact tie goes to the earlier menu entry",
          judged["best"] == "fight:1")

    print("all checks pass")


if __name__ == "__main__":
    main()
