"""Offline battle eval on recorded states.

For each battle state, compare a stub policy's move with an oracle that picks
the highest expected damage using pret's type chart, then call the tool to
check legality.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.data import stab_multiplier, type_multiplier  # noqa: E402
from pokellmon.emu import Emu  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon.tools import Tools  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
DEFAULT_STATES = [
    "battle_moves", "wild_moves", "wild_run_menu",
    "fixture_venusaur_moves", "fixture_nidoking_moves",
]


def expected_damage(move: dict, player: dict, enemy: dict) -> float:
    if move["power"] <= 0:
        return 0.0
    return (
        move["power"]
        * type_multiplier(move["type"], enemy["types"])
        * stab_multiplier(move["type"], player["types"])
    )


def oracle_slot(player: dict, enemy: dict) -> int:
    scores = [expected_damage(move, player, enemy) for move in player["moves"]]
    return max(range(len(scores)), key=lambda index: (scores[index], -index)) + 1


def stub_slot(player: dict, policy: str) -> int:
    if policy == "first":
        return 1
    return len(player["moves"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", nargs="+", default=DEFAULT_STATES)
    parser.add_argument("--policy", choices=["first", "last"], default="last")
    args = parser.parse_args()

    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    tools = Tools(emu)
    legal = 0
    agree = 0
    for name in args.states:
        emu.load_state(name)
        state = read_state(emu)
        battle = state.get("battle")
        if not battle or not battle.get("player") or not battle.get("enemy"):
            print(f"{name:14} skip: no battle data")
            continue
        player, enemy = battle["player"], battle["enemy"]
        if not player["moves"]:
            print(f"{name:14} skip: no moves")
            continue
        oracle = oracle_slot(player, enemy)
        stub = stub_slot(player, args.policy)
        emu.load_state(name)
        result = tools.fight(stub)
        ok = result.startswith("ok:")
        legal += ok
        agree += stub == oracle
        oracle_name = player["moves"][oracle - 1]["name"]
        stub_name = player["moves"][stub - 1]["name"]
        print(
            f"{name:14} oracle {oracle}:{oracle_name:8} "
            f"stub {stub}:{stub_name:8} legal={ok} "
            f"result={result!r}"
        )
    total = len(args.states)
    print(f"policy {args.policy}: legal {legal}/{total}, oracle agreement {agree}/{total}")


if __name__ == "__main__":
    main()
