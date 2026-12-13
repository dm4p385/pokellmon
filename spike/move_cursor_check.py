#!/usr/bin/env python3
"""The move cursor resets when the player's active mon changes.

pret battle_main.c HandleAction_Switch and SwitchInClearSetData set
gActionSelectionCursor and gMoveSelectionCursor to 0, so a switched-in mon's
move list opens on its first move. The simulator kept the old slot: after a
mon whose last move was slot 3 switched out for a one-move mon, fight(1)
pressed A on slot 3 and crashed ("list index out of range"). Seed 50462 of the
battle data v5 run is that battle.

    .venv/bin/python spike/move_cursor_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from gen_sft_battle import make_scenario, open_runner  # noqa: E402
from pokellmon.sim.worldgen import (generate_world, register,  # noqa: E402
                                    unregister)

SEED = 50462
# Fury Attack (slot 3) last, then Murkrow (one move) in.
REPLIES = ["fight(2)", "fight(1)", "fight(4)", "switch(2)"]


def main() -> int:
    world = generate_world(SEED)
    register(world)
    try:
        runner, game = open_runner(make_scenario(SEED), world,
                                   show_status=True, show_move_types=True)
        try:
            runner.next_turn()
            for reply in REPLIES:
                runner._reply(reply)
                runner.next_turn()
            moves = len(game.battle.active[0].mon.moves)
            cursor = game.move_cursor
            result = runner.harness.tools.fight(1)
        finally:
            runner.close()
    finally:
        unregister(world)
    checks = [
        ("one-move mon in", moves == 1, f"{moves} moves"),
        ("cursor reset on switch", cursor == 0, f"cursor {cursor}"),
        ("fight(1) after the switch", result.startswith("ok"), result[:120]),
    ]
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
    passed = all(ok for _, ok, _ in checks)
    print("ALL PASS" if passed else "FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
