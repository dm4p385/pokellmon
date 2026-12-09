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
from pokellmon.world import WorldMemory  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"


def main() -> None:
    if not ROM.exists():
        print("skip: ROM absent")
        return
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    nav = Navigator(emu)
    ok = True

    def sync() -> None:
        emu.step(4)
        if nav.world is None:
            nav.world = WorldMemory()
        nav.world.update(read_state(emu), 0)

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

    # D: labelled verbs and explore.
    emu.load_state("bedroom")
    nav.world = None
    sync()
    labels = [item["label"] for item in nav.world.points(read_state(emu))]
    door = next((label for label in labels if label.startswith("D")), "")
    region = next((label for label in labels if label.startswith("E")), "")
    check("go_to_door", nav.go_to(door), "Player's house 1F")
    sync()
    unknown = nav.go_to("ZZ9")
    unknown_ok = unknown.startswith("error:") and "valid labels now" in unknown
    ok = ok and unknown_ok
    print(f"{'go_to_unknown':26} {unknown_ok}  {unknown!r}")
    emu.load_state("bedroom")
    nav.world = None
    sync()
    wrong = nav.talk_to(door)
    wrong_ok = wrong.startswith("error:") and "talk_to" in wrong
    ok = ok and wrong_ok
    print(f"{'talk_to_door':26} {wrong_ok}  {wrong!r}")
    walked = nav.go_to(region)
    region_ok = walked.startswith("ok:") and read_state(emu)["map_name"].startswith("Player's house")
    ok = ok and region_ok
    print(f"{'go_to_region':26} {region_ok}  {walked!r}")

    emu.load_state("sign_before")
    nav.world = None
    sync()
    signs = [item["label"] for item in nav.world.points(read_state(emu))
             if item["kind"] == "sign"]
    talked = nav.talk_to(signs[0]) if signs else "error: no sign label"
    talked_ok = talked.startswith("ok:") and read_state(emu)["situation"] == "dialogue"
    ok = ok and talked_ok
    print(f"{'talk_to_sign':26} {talked_ok}  {talked!r} signs={signs}")

    emu.load_state("bedroom")
    nav.world = None
    sync()
    nav.walk_to(1, 2)
    nav.face("up")
    nav.interact()
    for _ in range(8):
        if read_state(emu)["situation"] != "dialogue":
            break
        nav.tools.advance()
    closed = nav.tools.close_menu()
    stepped = nav._step("down")
    cleared = closed.startswith("ok:") and stepped in ("ok", "map")
    ok = ok and cleared
    print(f"{'pc_menu_close':26} {cleared}  {closed!r} step={stepped!r} "
          f"at={(read_state(emu)['x'], read_state(emu)['y'])}")

    emu.load_state("world_oldman")
    nav.world = None
    sync()
    npc = next(item["label"] for item in nav.world.points(read_state(emu))
               if item["kind"] == "npc")
    approached = nav.go_to(npc)
    talked_npc = nav.talk_to(npc)
    npc_ok = approached.startswith("ok:") and talked_npc.startswith("ok:")
    ok = ok and npc_ok
    print(f"{'go_to_talk_npc':26} {npc_ok}  {approached!r} / {talked_npc!r}")

    emu.load_state("bedroom")
    nav.world = None
    sync()
    wall = nav.explore("down")
    wall_ok = (wall.startswith("ok:") and "stopped at a wall" in wall
               and read_state(emu)["map_name"].startswith("Player's house"))
    ok = ok and wall_ok
    print(f"{'explore_wall':26} {wall_ok}  {wall!r}")

    def route1_bottom() -> None:
        emu.load_state("route1_entered2")
        emu.step(30)
        for _ in range(6):
            if read_state(emu)["situation"] != "dialogue":
                break
            nav.tools.advance()
        nav.world = None
        sync()

    route1_bottom()
    exit_labels = [item["label"] for item in nav.world.points(read_state(emu))]
    south = next((label for label in exit_labels if label.startswith("X")), "")
    exit_crossed = nav.go_to(south) if south else "error: no exit label"
    exit_ok = (exit_crossed.startswith("ok:")
               and read_state(emu)["map_name"] == "Pallet Town")
    ok = ok and exit_ok
    print(f"{'go_to_exit':26} {exit_ok}  {exit_crossed!r} labels={exit_labels}")

    route1_bottom()
    crossed = nav.explore("down")
    crossed_ok = (crossed.startswith("ok:") and "map changed" in crossed
                  and read_state(emu)["map_name"] == "Pallet Town")
    ok = ok and crossed_ok
    print(f"{'explore_map_change':26} {crossed_ok}  {crossed!r} -> {read_state(emu)['map_name']}")

    # explore() walks straight on, but never through a door or stairs.
    emu.load_state("bedroom")
    nav.world = None
    nav.walk_to(10, 2)
    emu.step(30)
    sync()
    off_stairs = nav.explore("right")
    stairs_ok = ("door or warp" in off_stairs
                 and read_state(emu)["map_name"] == "Player's house 1F")
    nav.walk_to(4, 7)
    off_door = nav.explore("down")
    door_ok = ("door or warp" in off_door
               and read_state(emu)["map_name"] == "Player's house 1F")
    ok = ok and stairs_ok and door_ok
    print(f"{'explore_skips_warps':26} {stairs_ok and door_ok}  "
          f"{off_stairs!r} / {off_door!r}")

    # Doors listed in the house and Pallet Town must fire.
    door_states = ["bedroom", "route_01_house1f", "route_02_pallet"]
    for state_name in door_states:
        emu.load_state(state_name)
        nav.world = None
        sync()
        doors = [item["label"] for item in nav.world.points(read_state(emu))
                 if item["kind"] == "door"]
        for label in doors:
            emu.load_state(state_name)
            nav.world = None
            sync()
            before = read_state(emu)
            result = nav.go_to(label)
            after = read_state(emu)
            fired = (result.startswith("ok") and
                     (after["map_group"], after["map_num"]) !=
                     (before["map_group"], before["map_num"]))
            ok = ok and fired
            print(f"{'door:' + state_name + ':' + label:26} {fired}  "
                  f"{result!r} -> {after['map_name']}")

    emu.load_state("world_oldman")
    nav.world = None
    sync()
    state = read_state(emu)
    npc_tiles = nav._dynamic_objects(state)
    live = {(obj["x"], obj["y"]) for obj in state["object_events"]
            if not obj["is_player"] and not obj["invisible"]
            and (obj["map_group"], obj["map_num"]) ==
            (state["map_group"], state["map_num"])}
    npc_ok = live <= npc_tiles and bool(live)
    blocked = nav.walk_to(21, 10)
    precise = blocked.startswith("error: no path") or \
        blocked.startswith("error: no known path") or \
        blocked.startswith("error: could not reach")
    ok = ok and npc_ok and precise
    print(f"{'npc_blocking':26} {npc_ok and precise}  "
          f"tiles={sorted(npc_tiles)} walk={blocked!r}")

    emu.load_state("world_signlady")
    nav.world = None
    sync()
    around = nav.walk_to(12, 1)
    around_ok = around.startswith("ok")
    ok = ok and around_ok
    print(f"{'path_around_npc':26} {around_ok}  {around!r}")

    emu.load_state("bedroom")
    nav.world = None
    sync()
    start = read_state(emu)
    beside = nav.walk_to(11, 2)
    stayed = ((read_state(emu)["map_group"], read_state(emu)["map_num"])
              == (start["map_group"], start["map_num"]))
    door_next = nav.walk_to(10, 2)
    fired = read_state(emu)["map_name"] == "Player's house 1F"
    path_ok = beside.startswith("ok") and stayed and door_next.startswith("ok") and fired
    ok = ok and path_ok
    print(f"{'accidental_warp':26} {path_ok}  beside={beside!r} "
          f"door={door_next!r} -> {read_state(emu)['map_name']}")

    print("T3 gate:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
