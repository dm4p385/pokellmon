"""WorldData (the static world of one seed) for the explorer's tile maps."""
from __future__ import annotations

from functools import lru_cache

from . import paths  # noqa: F401

from pokellmon.sim.worldgen import generate_world  # noqa: E402


def map_key(key) -> str:
    return f"{key[0]}.{key[1]}"


def build_world(seed: int, *, battle_gates: bool, first_stage_starter: bool,
                worldgen_version: int):
    return generate_world(seed, battle_gates=battle_gates,
                          first_stage_starter=first_stage_starter,
                          worldgen_version=worldgen_version)


def gives_text(gives: str | None) -> str | None:
    if not gives:
        return None
    kind, _, rest = gives.partition(":")
    if kind == "item":
        return f"item {rest}"
    if kind == "mon":
        species, _, level = rest.partition(":")
        return f"a Pokemon gift ({species}, level {level})"
    if kind == "badge":
        return "the badge (the goal)"
    return gives


def page_text(lines: list[str], limit: int = 160) -> str:
    text = " / ".join(line.replace("\n", " ") for line in lines)
    return text if len(text) <= limit else text[:limit - 1] + "..."


def world_json(seed: int, *, battle_gates: bool, first_stage_starter: bool,
               worldgen_version: int) -> dict:
    world = build_world(seed, battle_gates=battle_gates,
                        first_stage_starter=first_stage_starter,
                        worldgen_version=worldgen_version)
    maps: dict[str, dict] = {}
    for key, data in sorted(world.maps.items()):
        mk = map_key(key)
        objects = []
        for (okey, x, y), person in sorted(world.people.items(),
                                           key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
            if okey != key:
                continue
            obj = {"x": x, "y": y,
                   "kind": "trainer" if person.is_trainer else "person",
                   "name": person.name, "label": f"N{person.local_id}",
                   "role": person.role}
            gives = gives_text(person.gives)
            if gives:
                obj["gives"] = gives
            if person.needs_flag:
                obj["needs_flag"] = person.needs_flag
            if person.sets_flag:
                obj["sets_flag"] = person.sets_flag
            if person.blocks is not None and not person.is_trainer:
                obj["blocks"] = list(person.blocks)
            if person.asks:
                obj["asks"] = person.asks.replace("\n", " ")
            if person.heals:
                obj["heals"] = True
            if person.party:
                obj["party_size"] = len(person.party)
            obj["says"] = page_text(person.lines)
            objects.append(obj)
        signs = []
        for (skey, x, y), pages in sorted(world.signs.items(),
                                          key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
            if skey == key:
                signs.append({"x": x, "y": y,
                              "text": " / ".join(p.replace("\n", " ") for p in pages)})
        maps[mk] = {
            "name": data["name"], "width": data["width"],
            "height": data["height"], "terrain": list(data["terrain"]),
            "warps": [{"x": w["x"], "y": w["y"], "to": map_key(w["to"])}
                      for w in data["warps"]],
            "objects": objects, "signs": signs,
            "kind": world.kinds.get(key, ""),
        }
    connections = []
    for key, data in sorted(world.maps.items()):
        for conn in data["connections"]:
            connections.append({"from": map_key(key), "to": map_key(conn["to"]),
                                "direction": conn["direction"],
                                "offset": conn["offset"]})
    setters: dict[str, list[str]] = {}
    for (okey, x, y), person in world.people.items():
        if person.sets_flag:
            where = world.maps[okey]["name"]
            what = gives_text(person.gives)
            setters.setdefault(person.sets_flag, []).append(
                f"{person.name} ({person.role}) in {where}"
                + (f", gives {what}" if what else ""))
    steps = list(world.quest.steps)
    start_key, sx, sy = world.start
    return {
        "seed": seed, "worldgen_version": world.worldgen_version,
        "maps": maps, "connections": connections,
        "quest": {"steps": steps,
                  "steps_plain": [f"{s}: " + ("; ".join(setters[s]) if s in setters
                                              else "set by an event, not a person")
                                  for s in steps]},
        "start": {"map": map_key(start_key), "x": sx, "y": sy},
        "battle_gates": world.battle_gates,
        "start_party": [{"species_id": sp, "level": lv}
                        for sp, lv in world.start_party],
    }


@lru_cache(maxsize=512)
def chain_length(seed: int, battle_gates: bool, first_stage_starter: bool,
                 worldgen_version: int) -> int:
    return len(build_world(seed, battle_gates=battle_gates,
                           first_stage_starter=first_stage_starter,
                           worldgen_version=worldgen_version).quest.steps)
