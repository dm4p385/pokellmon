"""Verify the T3 navigation gate paths.

Run from the project root. States and screenshots are evidence under states/.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.navigation import Navigator  # noqa: E402
from pokellmon.state import read_state  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"


def main() -> None:
    if not ROM.exists():
        print("skip: ROM absent")
        return
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    nav = Navigator(emu)
    ok = True

    def check(label: str, result: str, expected_map: str | None = None) -> None:
        nonlocal ok
        state = read_state(emu)
        good = result.startswith("ok:")
        if expected_map is not None:
            good = good and state["map_name"] == expected_map
        ok = ok and good
        print(f"{label:26} {good}  {result!r} -> {state['map_name']} ({state['x']}, {state['y']})")
        emu.screenshot(f"nav_{label}")

    emu.load_state("post_battle_free")
    check("lab_to_pallet", nav.walk_to_map("Pallet Town"), "Pallet Town")
    check("lab_door", nav.walk_to(16, 14))
    check("pallet_to_lab", nav.walk_to_map("Oak's lab"), "Oak's lab")
    check("inside_lab", nav.walk_to(6, 5))
    check("lab_to_pallet_2", nav.walk_to_map("Pallet Town"), "Pallet Town")
    check("pallet_to_route1", nav.walk_to_map("Route 1"), "Route 1")
    check("route1_to_viridian", nav.walk_to_map("Viridian City"), "Viridian City")

    emu.load_state("oaks_lab")
    check("lab_walk_2", nav.walk_to(6, 5))

    emu.load_state("pallet_town")
    result = nav.walk_to(0, 0)
    unreachable = result.startswith("error:") and read_state(emu)["map_name"] == "Pallet Town"
    ok = ok and unreachable
    print(f"{'unreachable':26} {unreachable}  {result!r}")

    emu.load_state("bedroom")
    check("bedroom_warp", nav.walk_to(10, 2), "Player's house 1F")

    emu.load_state("bedroom")
    wall = nav.walk_to(6, 5)
    wall_ok = wall.startswith("error:")
    ok = ok and wall_ok
    print(f"{'bedroom_wall':26} {wall_ok}  {wall!r} -> {read_state(emu)['x']}, {read_state(emu)['y']}")

    before = read_state(emu)
    result = nav.face("up")
    after = read_state(emu)
    facing = nav.facing()
    face_ok = (
        result.startswith("ok:")
        and (before["x"], before["y"]) == (after["x"], after["y"])
        and facing == "up"
    )
    ok = ok and face_ok
    print(f"{'face_up':26} {face_ok}  {result!r} facing={facing}")

    emu.load_state("sign_before")
    nav.face("down")
    result = nav.interact()
    interact_ok = result.startswith("ok:") and read_state(emu)["situation"] == "dialogue"
    ok = ok and interact_ok
    print(f"{'interact_sign':26} {interact_ok}  {result!r}")
    emu.screenshot("nav_interact_sign")

    print("T3 gate:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
