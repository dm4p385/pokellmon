"""A seen target is walked toward even when the way is not all seen yet, and
only a target that is truly shut in is called walled off. Real game.

    .venv/bin/python spike/head_there_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "spike")]
GYM_DOOR, GYM_FRONT = (36, 10), (36, 11)
TOWN_SOUTH, CENTER_FRONT = (25, 37), (26, 28)


def main() -> int:
    from live_llm import ROM, STATES
    from pokellmon.emu import Emu
    from pokellmon.navigation import Navigator
    from pokellmon.state import read_state
    from pokellmon.world import WorldMemory
    results = []
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)

    def setup(head_there: bool):
        """In front of Viridian's Center, having once seen the ground before the
        gym and in the south, but nothing of the way there."""
        emu.load_state("route_11_healed")
        world = WorldMemory().update(read_state(emu))
        nav = Navigator(emu, world=world, enforce_seen=True, hand_over=True)
        nav.report_no_route, nav.head_there = True, head_there
        nav.walk_to(*CENTER_FRONT)
        world.update(read_state(emu))
        world.seen[(3, 1)] |= {(x, y) for x in range(33, 40)
                               for y in range(9, 13)}
        world.seen[(3, 1)] |= {(x, y) for x in range(20, 29)
                               for y in range(35, 40)}
        return world, nav

    def here():
        state = read_state(emu)
        return state["x"], state["y"]

    for on in (False, True):
        world, nav = setup(on)
        result = nav.walk_to(*TOWN_SOUTH)
        print(on, result, here())
        results.append((f"head_there={on}: reaches ground beyond the unseen",
                        (here() == TOWN_SOUTH) == on))
    # Only seen ground is stepped on: every tile walked was on screen first.
    world, nav = setup(True)
    walked, step = [], nav._step

    def watched(direction):
        before = nav._known(read_state(emu)) | world.seen[(3, 1)]
        answer = step(direction)
        walked.append(here() in before)
        return answer
    nav._step = watched
    nav.walk_to(*GYM_FRONT)
    results.append(("never steps on unseen ground", walked and all(walked)))
    # The gym's ledge shuts the straight way: hand back, do not go round.
    result = nav.walk_to(*GYM_FRONT)
    print(result, here())
    results.append(("no straight way is handed back",
                    "a way round may lie" in result))
    # A tile fenced in by seen walls.
    world, nav = setup(True)
    world.seen[(3, 1)] |= {(x, y) for x in range(48) for y in range(40)}
    shut = next((x, y) for y in range(40) for x in range(48)
                if nav._map(read_state(emu))["terrain"][y][x] == "."
                and (x, y) not in nav._map(read_state(emu))["objects"]
                and (x, y) not in nav._dynamic_objects(read_state(emu))
                and nav._path(nav._map(read_state(emu)), here(), (x, y), set(),
                              world.seen[(3, 1)]) is None)
    before, result = here(), nav.walk_to(*shut)
    print(shut, result)
    results.append(("walled off is said, without walking",
                    "walled off" in result and here() == before))
    # A walk goes round a spot where a text stopped it, unless it is the only
    # way (Viridian's old man stands in the only way north).
    world, nav = setup(True)
    town = nav._map(read_state(emu))
    world.seen[(3, 1)] |= {(x, y) for x in range(48) for y in range(40)}
    seen = world.seen[(3, 1)]
    straight = nav._path(town, (22, 27), (22, 31), set(), seen)
    world.text_spots[town["id"]] = [[22, 29], [20, 11], [21, 11], [22, 11]]
    around = nav._path(town, (22, 27), (22, 31), set(), seen)
    results.append(("goes round a text spot", len(around) > len(straight)))
    results.append(("goes through when it is the only way", nav._path(
        town, (22, 12), (22, 9), set(), seen) is not None))
    # h4: with the old man in the way, code does not go looking on its own.
    data = json.loads((STATES / "resume/h4.json").read_text())
    emu.load_state_from(STATES / "resume/h4.state")
    nav = Navigator(emu, world=WorldMemory.from_dict(data["world"]),
                    enforce_seen=True, hand_over=True)
    nav.report_no_route = nav.head_there = True
    nav.walk_to(4, 7)
    for _ in range(3):
        print(nav.walk_to(*GYM_DOOR), here())
        for _ in range(12):
            if read_state(emu)["situation"] == "free":
                break
            emu.press("a")
            emu.step(60)
    results.append(("the old man still stops it", here() == (22, 12)))
    for name, ok in results:
        print("PASS" if ok else "FAIL", name)
    return 0 if all(ok for _, ok in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
