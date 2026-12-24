"""RunConfig.travel_memory: the map joins the player has walked.

    .venv/bin/python spike/travel_memory_check.py

Uses the 2026-12-22 restart points when they are there (states/ is not in git).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.observation import Observation  # noqa: E402
from pokellmon.world import MAPS, WorldMemory  # noqa: E402

PALLET, VIRIDIAN, ROUTE1, ROUTE2 = (3, 0), (3, 1), (3, 19), (3, 20)
CENTER, LAB = (5, 4), (4, 3)


def at(key: tuple[int, int], x: int = 5, y: int = 5) -> dict:
    return {"map_group": key[0], "map_num": key[1], "x": x, "y": y,
            "map_name": MAPS[key]["name"], "objects": [], "situation": "free",
            "party": [], "bag": {}, "badges": [], "in_battle": False}


def walk(*keys: tuple[int, int]) -> WorldMemory:
    world = WorldMemory()
    for step, key in enumerate(keys):
        world.update(at(key), step)
        world.seen[key] = {(x, y) for x in range(MAPS[key]["width"])
                           for y in range(MAPS[key]["height"])}
    return world


def prompt(world: WorldMemory, on: bool, planner: bool = True) -> str:
    obs = Observation.from_state(at(VIRIDIAN), world, travel_memory=on)
    return (obs.render_planner() if planner else obs.render()).text


def main() -> int:
    results = []
    world = walk(LAB, PALLET, ROUTE1, VIRIDIAN)
    lines = world.walked_lines(at(VIRIDIAN))
    text = "\n".join(lines)
    results += [
        ("the whole way back is there", "Viridian City: XS -> Route 1" in text
         and "XS -> Pallet Town" in text and "-> Oak's lab" in text),
        ("nearest map first", lines[0].startswith("Viridian City:")),
        ("nothing beyond what was walked",
         "Route 2" not in text and "Route 22" not in text
         and "Pokemon Center" not in text),
        ("a room's own door out is not repeated", len(lines) == 3),
    ]
    results.append(("a blackout is not a way",
                    walk(ROUTE1, CENTER).walked == set()))
    results.append(("no walk, no block",
                    "WAYS YOU" not in prompt(walk(VIRIDIAN), True)))
    off, on = prompt(world, False), prompt(world, True)
    results.append(("off has no block", "WAYS YOU" not in off))
    block = on[on.index("== WAYS YOU"):on.index("== TEXT READ")]
    results.append(("on adds only the block", on.replace(block, "") == off))
    results.append(("the actor's prompt is unchanged",
                    prompt(world, True, False) == prompt(world, False, False)))
    again = WorldMemory.from_dict(json.loads(json.dumps(world.to_dict())))
    results.append(("saved and loaded", again.walked == world.walked))
    for path in sorted((ROOT / "states/resume").glob("live1222_v6*_*.json")):
        old = WorldMemory.from_dict(json.loads(path.read_text())["world"])
        got = "\n".join(old.walked_lines(at(VIRIDIAN)))
        if VIRIDIAN in old.visited:
            results.append((f"old save {path.stem} shows the way to the lab",
                            "XS -> Pallet Town" in got and "-> Oak's lab" in got))
    for name, ok in results:
        print("PASS" if ok else "FAIL", name)
    print("\nExample:\n" + block)
    return 0 if all(ok for _, ok in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
