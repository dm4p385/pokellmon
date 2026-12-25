"""RunConfig.travel: walking back to a visited place.

    .venv/bin/python spike/travel_check.py          # logic, no emulator
    .venv/bin/python spike/travel_check.py --rom    # also walks in the game

Uses the 2026-12-22 restart points when they are there (states/ is not in git).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "spike")]

from pokellmon.observation import Observation  # noqa: E402
from pokellmon.output import resolve_target  # noqa: E402
from pokellmon.travel import trips  # noqa: E402
from pokellmon.maps import FIRST_MAPS  # noqa: E402
from pokellmon.world import MAPS, WorldMemory  # noqa: E402
from travel_memory_check import at, walk  # noqa: E402

PALLET, VIRIDIAN, PEWTER, ROUTE1, ROUTE2 = (3, 0), (3, 1), (3, 2), (3, 19), (3, 20)
LAB, CENTER, FOREST = (4, 3), (5, 4), (1, 0)
SOUTH_GATE, NORTH_GATE = (15, 0), (15, 3)
RESULTS: list[tuple[str, bool]] = []


def add(name: str, ok) -> None:
    RESULTS.append((name, bool(ok)))


def logic() -> None:
    world = walk(LAB, PALLET, ROUTE1, VIRIDIAN)
    here = at(VIRIDIAN, 26, 27)
    found = trips(world, here)
    add("the lab is a three-leg trip", [label for _, label in found.get(LAB, [])]
        == ["XS", "XS", "D3"])
    add("nearest first", list(found) == [ROUTE1, PALLET, LAB])
    add("never a place that was not walked to",
        CENTER not in found and ROUTE2 not in found)
    blind = walk(LAB, PALLET, ROUTE1, VIRIDIAN)
    blind.seen[ROUTE1] = set()
    add("never over tiles that were not seen", PALLET not in trips(blind, here))
    add("a door that failed is avoided",
        not trips(world, here, {(VIRIDIAN, "XS")}))
    # Route 2 is cut in two by the forest: Viridian to Pewter must go through
    # it although Route 2 itself touches both towns.
    north = walk(VIRIDIAN, ROUTE2, SOUTH_GATE, FOREST, NORTH_GATE, ROUTE2, PEWTER)
    path = trips(north, here).get(PEWTER, [])
    add("Pewter goes through the forest", [key for key, _ in path]
        == [VIRIDIAN, ROUTE2, SOUTH_GATE, FOREST, NORTH_GATE, ROUTE2])

    names = [MAPS[key]["name"] for key in found]
    known = {MAPS[key]["name"] for key in world.visited} | {"Pewter City"}

    def ask(label, **kw):
        return resolve_target(label, points=world.points(here), named=known,
                              current_map="Viridian City", **kw)
    spec, error = ask("oak's lab", travel=names)
    add("a visited place is a target",
        error is None and spec["kind"] == "place" and spec["place"] == "Oak's lab")
    add("an unvisited one is refused", "no walked way" in (
        ask("Pewter City", travel=names)[1] or ""))
    add("here is refused", "already in" in (
        ask("Viridian City", travel=names, done_places={"Viridian City"})[1] or ""))
    add("a way that failed twice is refused", "failed twice" in (
        ask("Oak's lab", travel=names, failed={"Oak's lab"})[1] or ""))
    add("switch off: refused as before",
        "is not on this map" in (ask("Route 1")[1] or ""))

    def prompt(**kw):
        return Observation.from_state(here, world, **kw).render_planner()
    on = prompt(travel_memory=True, travel=names).text
    add("the prompt lists the places",
        "== PLACES YOU CAN TRAVEL TO ==\n- Route 1\n- Pallet Town\n- Oak's lab" in on)
    add("the prompt says how", 'set_target("<place>")' in on)
    add("the old rule is gone", "nothing unseen left" in on and
        "(not a blocked edge); another map is reached" not in on)
    add("switch off: no block", "TRAVEL" not in prompt().text)
    # Nearest first, so a longer list loses only the farthest places.
    add("37 places fit", not prompt(travel_memory=True, travel=[
        MAPS[key]["name"] for key in FIRST_MAPS]).dropped.get("travel"))
    for path in sorted((ROOT / "states/resume").glob("live1222_v6*_*.json")):
        old = WorldMemory.from_dict(json.loads(path.read_text())["world"])
        if VIRIDIAN in old.visited:
            add(f"old save {path.stem} can go back to the lab",
                LAB in trips(old, here))


def in_game(name: str, place: str, world: WorldMemory | None = None) -> None:
    """A real trip by the real runner, from a restart point, or from a saved
    state with the given map memory."""
    from pokellmon.emu import Emu
    from pokellmon.output import ToolCall
    from pokellmon.runner import RunConfig, Runner
    from live_llm import ROM, STATES

    class Walker:
        """Names the place at every planner call; runs from battles."""
        is_model = True

        def __init__(self):
            self.asked = []

        def peek(self):
            return None

        def plan(self, obs):
            self.asked.append((obs.location, self.planner_trigger))
            if obs.location == place:
                return None
            spec, error = resolve_target(
                place, points=obs.point_items, named=set(obs.named),
                current_map=obs.location, travel=self.travel_places)
            if error:
                print("   refused:", error[:160])
                return None
            return {"target": spec | {"intent": "test"}, "queued": []}

        def act(self, obs):
            tools = {"battle_menu": ToolCall("run", []),
                     "choice": ToolCall("choose", ["no"])}
            return tools.get(obs.situation, ToolCall("advance", []))

    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    policy = Walker()
    out = ROOT / "scratch/travel_check"
    out.mkdir(parents=True, exist_ok=True)
    runner = Runner(emu, policy, RunConfig(
        travel=True, target_fixes=True, facts_not_verdicts=True,
        talk_fixes=True, loop_guard=True, lift_on_party=True,
        max_model_calls=10**6, max_tokens=10**9, max_steps=None),
        log_path=out / f"{name}.jsonl", manifest_path=out / f"{name}_m.json")
    if world is None:
        runner.load_memory(STATES / "resume" / name)
    else:
        runner.load_start(name)
        runner.world = runner.nav.world = world
        world.facts = True
    runner.config.max_steps = runner.step + 150
    start = runner.step
    first = None
    while runner.step < runner.config.max_steps:
        try:
            runner._step_once()
        except StopIteration:
            break
        row = runner.rows[-1] if runner.rows else {}
        if row.get("map") != first:
            first = row.get("map")
            print(f"   step {runner.step - start}: {first}  {row.get('call')} "
                  f"-> {str(row.get('result'))[:80]}")
        from pokellmon.state import read_state
        if read_state(emu)["map_name"] == place:
            break
    from pokellmon.state import read_state
    end = read_state(emu)["map_name"]
    print(f"   {name}: {runner.step - start} steps, planner asked "
          f"{len(policy.asked)}x: {policy.asked}")
    add(f"in game: {name} walked to {place}", end == place)


def main() -> int:
    logic()
    if "--rom" in sys.argv:
        for path in sorted((ROOT / "states/resume").glob("live1222_v6*_parcel.json")):
            in_game(path.stem, "Oak's lab")
        # Everything between the two towns seen and walked, as after a first
        # crossing: the forest and both gates, five doors and three edges.
        north = walk(VIRIDIAN, ROUTE2, SOUTH_GATE, FOREST, NORTH_GATE, ROUTE2,
                     PEWTER)
        north.last = None
        in_game("route_15_pewter", "Viridian City", north)
    for name, ok in RESULTS:
        print("PASS" if ok else "FAIL", name)
    return 0 if all(ok for _, ok in RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
