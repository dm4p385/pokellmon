"""Verify H1 world memory: window, seen growth, render and unseen targets."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.maps import MAPS  # noqa: E402
from pokellmon.navigation import Navigator  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon.world import WorldMemory  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
SAMPLES = [
    "route_00_bedroom",
    "pallet_town",
    "route_06_viridian",
    "debug_grind5",
    "debug_after_brock",
]


def map_rows(render: str) -> list[str]:
    rows = []
    for line in render.splitlines():
        parts = line.split()
        if len(parts) == 16 and parts[0].isdigit():
            rows.append(line)
    return rows


def main() -> None:
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    ok = True

    for name in SAMPLES:
        emu.load_state(name)
        emu.step(4)
        state = read_state(emu)
        world = WorldMemory().update(state)
        render = world.render(state)
        rows = map_rows(render)
        player_row = rows[4].split()[1:] if len(rows) >= 5 else []
        player_at_center = len(player_row) == 15 and player_row[7] == "P"
        open_edge = "?" in "".join(rows) if name == "route_06_viridian" else True
        doorway = ("D" in "".join(rows)) if name in ("route_00_bedroom", "pallet_town") else True
        good = len(rows) == 10 and player_at_center and open_edge and doorway
        ok = ok and good
        print(f"\n=== {name}: window {good} rows={len(rows)} "
              f"player_center={player_at_center} edge={open_edge} doorway={doorway}")
        print(render)
        emu.screenshot(f"world_{name}")

    # Moving NPCs from RAM: old man, sign lady, gym NPCs.
    def npc_check(label: str, state_name: str, expect: list[tuple[int, int]],
                  setup=None) -> None:
        nonlocal ok
        if setup is None:
            emu.load_state(state_name)
        else:
            setup()
        emu.step(4)
        data = read_state(emu)
        world = WorldMemory().update(data)
        dynamic = world.dynamic.get(world.key(data), {})
        found = all(tile in dynamic for tile in expect)
        ok = ok and found
        print(f"npc {label:10} {found}  dynamic={sorted(dynamic)}")
        emu.screenshot(f"world_{label}")
        emu.save_state(f"world_{label}")

    npc_check("oldman", "route_06b_oldman_block", [(21, 11)])
    npc_check("signlady", "route_05_rival", [(12, 2)],
              setup=lambda: (emu.load_state("route_05_rival"),
                             Navigator(emu).walk_to_map("Pallet Town"),
                             Navigator(emu).walk_to(12, 3),
                             emu.step(30)))
    npc_check("gymnpcs", "debug_after_brock", [(6, 5), (7, 12)])

    # Seen set grows over a short walk.
    emu.load_state("route_06_viridian")
    emu.step(4)
    state = read_state(emu)
    world = WorldMemory().update(state)
    before = len(world.seen[world.key(state)])
    nav = Navigator(emu)
    for _ in range(4):
        nav._step("up")
        world.update(read_state(emu))
    after = len(world.seen[world.key(read_state(emu))])
    growth = after > before
    ok = ok and growth
    print(f"\ngrowth: {before} -> {after} seen tiles {growth}")

    # Seen targets work; unseen targets are rejected without moving.
    state = read_state(emu)
    mapdata = MAPS[(state["map_group"], state["map_num"])]
    seen_nav = Navigator(emu, world)
    seen_result = seen_nav.walk_to(state["x"], state["y"])
    seen_ok = seen_result.startswith("ok:")
    unseen = None
    for y in range(mapdata["height"]):
        for x in range(mapdata["width"]):
            if mapdata["terrain"][y][x] != ".":
                continue
            if (x, y) in mapdata["objects"] or (x, y) in mapdata["signs"]:
                continue
            if not world.is_seen(state, x, y):
                unseen = (x, y)
                break
        if unseen:
            break
    unseen_result = seen_nav.walk_to(*unseen) if unseen else "no unseen tile"
    unseen_ok = unseen_result.startswith("error:") and "has not been seen" in unseen_result
    ok = ok and seen_ok and unseen_ok
    print(f"seen target {seen_ok}: {seen_result!r}")
    print(f"unseen target {unseen_ok} {unseen}: {unseen_result!r}")
    print(f"percent seen: {world.percent(state):.1f}%")
    frontier = world.frontier(state)
    print("frontier:", frontier)
    print("H1 world:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
