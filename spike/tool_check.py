"""Check tool legality, hash stability and the main in-game flows.

Run from the project root. Instruments the emulator and writes evidence states
under states/ (gitignored).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon.tools import Tools  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"


def main() -> None:
    emu = Emu(ROM, load_save=True, states_dir=STATES)
    tools = Tools(emu)

    illegal = [
        ("wild_menu", "advance at action menu", lambda: tools.advance()),
        ("wild_menu", "fight slot 9", lambda: tools.fight(9)),
        ("wild_menu", "switch with one party member", lambda: tools.switch(2)),
        ("wild_menu", "use_item with empty bag", lambda: tools.use_item("POTION")),
        ("battle_menu", "run from trainer", lambda: tools.run()),
        ("dialogue_yesno", "advance at choice", lambda: tools.advance()),
        ("sign_open", "choose at plain dialogue", lambda: tools.choose("yes")),
    ]
    for state, label, call in illegal:
        emu.load_state(state)
        before = emu.ram_hash()
        result = call()
        after = emu.ram_hash()
        ok = result.startswith("error:") and before == after
        print(f"illegal {label:34} {ok}  {result!r}")

    legal = [
        ("wild_intro", "advance battle intro", lambda: tools.advance(), "tool_advance_battle"),
        ("sign_open", "advance dialogue", lambda: tools.advance(), "tool_advance_dialogue"),
        ("wild_menu", "fight from action menu", lambda: tools.fight(1), "tool_fight_open"),
        ("wild_moves", "fight from move list", lambda: tools.fight(1), "tool_fight_move"),
        ("wild_menu", "run wild", lambda: tools.run(), "tool_run"),
        ("dialogue_yesno", "choose no", lambda: tools.choose("no"), "tool_choose_no"),
        ("adv_3", "choose yes", lambda: tools.choose("yes"), "tool_choose_yes"),
    ]
    for state, label, call, evidence in legal:
        emu.load_state(state)
        result = call()
        situation = read_state(emu)["situation"]
        ok = result.startswith("ok:")
        print(f"legal   {label:34} {ok}  {result!r}")
        if ok:
            emu.save_state(evidence)
            emu.screenshot(evidence)

    # Regression: the move list is a 2-column grid. Check every available slot.
    emu.load_state("wild_moves")
    moves = read_state(emu)["party"][0]["moves"]
    for slot in range(1, len(moves) + 1):
        emu.load_state("wild_moves")
        before = {move["name"]: move["pp"] for move in read_state(emu)["party"][0]["moves"]}
        result = tools.fight(slot)
        after = {move["name"]: move["pp"] for move in read_state(emu)["party"][0]["moves"]}
        changed = [name for name in after if after[name] != before.get(name)]
        ok = result.startswith("ok:") and changed == [moves[slot - 1]["name"]]
        print(f"slot    {slot} uses {moves[slot - 1]['name']:7} {ok}  {result!r}")
        emu.screenshot(f"tool_fight_slot{slot}")

    print(
        "switch/use_item success paths need a second party member and an item; "
        "legality/error paths are covered above."
    )


if __name__ == "__main__":
    main()
