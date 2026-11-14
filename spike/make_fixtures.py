"""Build the two memory-written test fixtures used by spike/tool_check.py.

These fixtures exist only to exercise the switch and use_item success paths.
They are never used by a scored run or by the route. Run this script outside
strict mode; the checks that consume the states run in strict mode.

Run from the project root:
    .venv/bin/python spike/make_fixtures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.state import (  # noqa: E402
    PLAYER_PARTY,
    POKEMON_SIZE,
    SAVE_BLOCK1_PTR,
    SAVE_BLOCK2_PTR,
    SB2_ENCRYPTION_KEY,
    read_save_block,
    read_state,
)
from pokellmon.tools import Tools  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
FIXTURE_ROM = ROOT / "scratch/fixture/Pokemon FireRed.gba"
STATES = ROOT / "states"


def main() -> None:
    if not ROM.exists() or not FIXTURE_ROM.exists():
        print("skip: ROM or fixture ROM absent")
        return

    fixture = Emu(FIXTURE_ROM, load_save=True, states_dir=STATES)
    fixture.load_state("fixture_free")
    party = [
        fixture.read_bytes(PLAYER_PARTY + index * POKEMON_SIZE, POKEMON_SIZE)
        for index in range(1, 6)
    ]
    print("fixture party:", [mon["name"] for mon in read_state(fixture)["party"][1:6]])

    emu = Emu(ROM, load_save=True, states_dir=STATES)
    emu.load_state("wild_menu")
    for index, mon in enumerate(party, start=1):
        base = PLAYER_PARTY + index * POKEMON_SIZE
        for offset, value in enumerate(mon):
            emu.write_u8(base + offset, value)

    save2 = read_save_block(emu, SAVE_BLOCK2_PTR)
    pointer = emu.read_u32(SAVE_BLOCK1_PTR)
    key = int.from_bytes(save2[SB2_ENCRYPTION_KEY:SB2_ENCRYPTION_KEY + 2], "little")
    emu.write_u16(pointer + 0x310, 13)          # POTION
    emu.write_u16(pointer + 0x312, 5 ^ key)     # quantity
    emu.write_u16(pointer + 0x314, 0)           # end of the items pocket
    emu.write_u16(pointer + 0x316, 0)
    state = read_state(emu)
    print("synth_menu party:", [(mon["name"], mon["level"]) for mon in state["party"]])
    print("synth_menu bag:", state["bag"]["items"])
    emu.save_state("synth_menu")

    tools = Tools(emu)
    result = tools.switch(2)
    if not result.startswith("ok:"):
        raise SystemExit(f"could not build synth_switch2b: {result}")
    state = read_state(emu)
    print("synth_switch2b active:", state["battle"]["player"]["name"],
          "hp", state["battle"]["player"]["hp"])
    emu.save_state("synth_switch2b")
    print("wrote states/synth_menu.state and states/synth_switch2b.state")


if __name__ == "__main__":
    main()
