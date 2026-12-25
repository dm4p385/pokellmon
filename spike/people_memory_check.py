"""People stay on the checklist after they leave the screen, and naming one
walks back to them. Real game, from a Viridian City save beside the Center.

    .venv/bin/python spike/people_memory_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "spike")]


def main() -> int:
    from pokellmon.emu import Emu
    from pokellmon.navigation import Navigator
    from pokellmon.state import read_state
    from pokellmon.world import WorldMemory
    results = []
    from live_llm import ROM, STATES
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)

    def lines(world, state):
        return [f"{p['label']} {p['tile']} {p['looks']}"
                for p in world.points(state) if p["kind"] == "npc"]

    for remember in (False, True):
        emu.load_state("route_11_healed")
        world = WorldMemory()
        world.remember_people = world.person_words = remember
        nav = Navigator(emu, world=world, enforce_seen=False)
        world.update(read_state(emu))
        nav.walk_to(26, 28)  # step out of the doorway, then go in
        print(nav.walk_to(26, 26))
        world.update(read_state(emu))
        print("start", read_state(emu)["map_name"], read_state(emu)["x"], read_state(emu)["y"])
        nav.walk_to(7, 5)
        world.update(read_state(emu))
        near = lines(world, read_state(emu))
        nav.walk_to(7, 7)
        nav.walk_to(5, 8)
        world.update(read_state(emu))
        far = lines(world, read_state(emu))
        print(remember, "near", near, "\n  far", far)
        nurse = [line.split()[0] for line in near if "(7, 2)" in line]
        kept = [line for line in far if nurse and line.startswith(nurse[0] + " ")]
        results.append((f"remember={remember}: nurse on the page from the door",
                        bool(kept) == remember))
        if remember and nurse:
            print(nav.talk_to(nurse[0]))
            results.append(("naming her opens her text",
                            read_state(emu)["situation"] == "dialogue"))
            again = WorldMemory.from_dict(world.to_dict())
            results.append(("memory survives a save", again.people == world.people))
            # Someone who is not where they were seen is dropped once that
            # tile is on screen.
            key = world.key(read_state(emu))
            world.people[key]["99"] = [7, 6]
            world.update(read_state(emu))
            results.append(("gone when their spot is empty",
                            "99" not in world.people[key]))
    from pokellmon.target import checklist_lines
    emu.load_state("route_16_pewter_healed")
    town = read_state(emu)
    for shown in (False, True):
        world = WorldMemory().update(town)
        world.building_signs = shown
        results.append((f"signs={shown}: the Center is told by its sign",
                        ("Pokemon Center, by its sign" in
                         "\n".join(checklist_lines(town, world))) == shown))
    for name, ok in results:
        print("PASS" if ok else "FAIL", name)
    return 0 if all(ok for _, ok in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
