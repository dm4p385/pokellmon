#!/usr/bin/env python3
"""RunConfig.show_move_types: each move's type after its PP, like the FIGHT
menu shows it.

A simulator battle's party lines are rendered with the flag on and off, for
the battle (executor) and planner prompts: with it on every move line is
``NAME PP/MAX TYPE``; with it off the line is exactly the old
``NAME PP/MAX`` (so recorded prompts replay byte for byte).

    .venv/bin/python spike/move_type_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from gen_sft_battle import make_scenario, new_game  # noqa: E402
from pokellmon.journal import Journal  # noqa: E402
from pokellmon.observation import Observation  # noqa: E402
from pokellmon.sim import battle as sim  # noqa: E402
from pokellmon.sim.worldgen import (generate_world, register,  # noqa: E402
                                    unregister)
from pokellmon.world import WorldMemory  # noqa: E402

SEED = 1000
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))


def prompt(game, planner: bool, show: bool) -> str:
    state = game.state()
    world = WorldMemory().update(state)
    obs = Observation.from_state(state, world, Journal(), 0,
                                 show_move_types=show)
    return obs.render_planner("start").text if planner else obs.render().text


def move_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("Party: ")]


def main() -> int:
    scenario = make_scenario(SEED)
    world = generate_world(SEED)
    register(world)
    try:
        game = new_game(scenario, world)
        mon = game.battle.active[0].mon
        moves = [(sim.MOVES[move]["name"], mon.pp[slot],
                  sim.max_pp(mon, slot), sim.MOVES[move]["type"])
                 for slot, move in enumerate(mon.moves)]
        for planner in (False, True):
            kind = "planner" if planner else "battle"
            on = prompt(game, planner, True)
            off = prompt(game, planner, False)
            plain = prompt(game, planner, False)  # the default, no argument
            check(f"[{kind}/on] every move line ends in its type",
                  all(f"{name} {pp}/{max_pp} {type_name}" in on
                      for name, pp, max_pp, type_name in moves),
                  move_lines(on)[0][:160] if move_lines(on) else "no party line")
            check(f"[{kind}/off] no move line carries a type",
                  all(f"{name} {pp}/{max_pp} {type_name}" not in off
                      for name, pp, max_pp, type_name in moves),
                  move_lines(off)[0][:160] if move_lines(off) else "no party line")
            check(f"[{kind}/off] the default render is unchanged",
                  off == plain, "identical" if off == plain else "differs")
    finally:
        game.battle = None
        unregister(world)
    for name, ok, detail in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
    failed = [name for name, ok, _ in RESULTS if not ok]
    if failed:
        print(f"{len(failed)} failed of {len(RESULTS)}")
        return 1
    print(f"ALL PASS ({len(RESULTS)} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
