"""Ledges are jumped their one way: shorter down, never back up. Real game,
Route 1 from the north.

    .venv/bin/python spike/ledge_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "spike")]


def main() -> int:
    from live_llm import ROM, STATES
    from pokellmon.emu import Emu
    from pokellmon.maps import MAPS
    from pokellmon.navigation import Navigator
    from pokellmon.state import read_state
    from pokellmon.travel import _steps_from
    from pokellmon.world import WorldMemory
    results = []
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    route = MAPS[(3, 19)]
    everything = {(x, y) for x in range(route["width"])
                  for y in range(route["height"])}

    def here():
        state = read_state(emu)
        return state["map_name"], state["x"], state["y"]

    # The first ledge with open ground straight above and below it.
    walkable = _steps_from(route, (12, 1), everything)
    x, y = next((x, y) for x, y, d in route["ledges"]
                if d == "down" and (x, y - 1) in walkable
                and (x, y + 1) in walkable and route["terrain"][y - 1][x] == "."
                and walkable[(x, y + 1)] > walkable[(x, y - 1)] + 2)
    above, below = (x, y - 1), (x, y + 1)
    print("ledge", (x, y))
    world = WorldMemory()
    world.ledges = True
    nav = Navigator(emu, world=world)
    path = nav._path(route, above, below, set(), everything)
    results.append(("one press down", path == ["down"]))
    back = nav._path(route, below, above, set(), everything)
    results.append(("the way back goes round", back is not None and len(back) > 2))
    world.ledges = False
    results.append(("off: a wall as before",
                    len(nav._path(route, above, below, set(), everything)) > 2))
    world.ledges = True
    results.append(("travel knows it", _steps_from(route, above, everything, True)
                    [below] == 1))

    emu.load_state("route_11_healed")
    world.update(read_state(emu))
    print(nav.walk_to(26, 28))
    nav.enforce_seen = False
    print(nav.walk_to_map("Route 1"), here())
    for _ in range(6):  # wild battles: run
        if here()[1:] == above:
            break
        print(nav.walk_to(*above), here())
    world.update(read_state(emu))
    page = world.render(read_state(emu))
    results.append(("drawn on the map", " v " in page.split("P you")[0]))
    if here()[1:] == above:
        print(nav.walk_to(*below), here())
        results.append(("jumped in the game", here()[1:] == below))
    else:
        results.append(("reached the ledge", False))
    for name, ok in results:
        print("PASS" if ok else "FAIL", name)
    return 0 if all(ok for _, ok in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
