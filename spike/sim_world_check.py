"""Checks for the synthetic world generator and quest grammar (Track C).

    .venv/bin/python spike/sim_world_check.py

maps_valid, no_walk_into_signs, names, register_clean, renders_in_harness,
worlds_solvable, gates_hold, no_fixed_script, score_labels_sane,
battle_gates_flag, trainers_talk_only, respawn_points, determinism, plus
negative
controls that break a world on purpose and must be caught. The solver here is
separate from the scorer in ``sim/quest.py``: it walks tiles with the
harness's own blocking rule (``Navigator._blocked``) and the harness's
connection tiles (``WorldMemory._connection_tiles``).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon import llm, oracle, state as state_module  # noqa: E402
from pokellmon import maps as maps_module  # noqa: E402
from pokellmon.data import HELD_OUT_SPECIES, ITEMS, SPECIES  # noqa: E402
from pokellmon.maps import MAPS, resolve  # noqa: E402
from pokellmon.navigation import Navigator  # noqa: E402
from pokellmon.observation import Observation  # noqa: E402
from pokellmon.prompts import GOAL  # noqa: E402
from pokellmon.sim.battle import (Refused, TrainerBattle,  # noqa: E402
                                  check_supported, create_mon, make_wild)
from pokellmon.sim.game import (DOOR_ENTRY_FRAMES,  # noqa: E402
                                MB_POKEMART_SIGN, MB_POKEMON_CENTER_SIGN,
                                MB_SIGNPOST, SimGame, SimUnsupported)
from pokellmon.sim.quest import BADGE, UNSOLVABLE  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim import worldgen as worldgen_module  # noqa: E402
from pokellmon.sim.worldgen import (CENTER_SUFFIX, ENEMY_SPECIES,  # noqa: E402
                                    HOME_NAME, LAND_SPECIES, MAX_LINE,
                                    PLAYER_SPECIES, SIM_GROUPS,
                                    WORLD_MAX_LEVEL, generate_world,
                                    real_words, register, unregister)
from pokellmon.target import checklist_lines  # noqa: E402
from pokellmon.world import (DIRECTION_LETTERS, DIRECTION_WORDS,  # noqa: E402
                             WALKABLE, WORKING_WARP_BEHAVIORS, WorldMemory,
                             warp_behavior)

SEEDS = range(200)
SPECIES_ID = {info["name"]: number for number, info in SPECIES.items()}
REAL_KEYS = frozenset(MAPS)
REFERENCE = MAPS[(3, 0)]
DIRS = ((0, -1), (0, 1), (-1, 0), (1, 0))
FACING = {"down": 1, "up": 2, "left": 3, "right": 4}
OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}
PRET = ROOT / "scratch/pret"
NAV = Navigator.__new__(Navigator)  # only the pure _blocked rule is used
# Real tile pairs, minus water: it is collision 0 but not walkable, and the
# worlds leave it out (no surf).
REAL_PAIRS = frozenset((c, t) for data in MAPS.values()
                       for crow, trow in zip(data["collision"], data["terrain"])
                       for c, t in zip(crow, trow)) - {("0", "W")}
REAL_BEHAVIORS = frozenset(warp_behavior(warp) for data in MAPS.values()
                           for warp in data["warps"])
GENERIC_WORDS = {"town", "city", "route", "house", "gym", "pokemon", "center",
                 "player's", "1f"}


class Check:
    def __init__(self) -> None:
        self.ok = True

    def add(self, label: str, good: bool, detail: str = "") -> None:
        self.ok = self.ok and good
        print(f"{label:34} {'PASS' if good else 'FAIL'} {detail}")


# -- maps_valid ------------------------------------------------------------


def map_errors(world) -> list[str]:
    """Everything wrong with a world's maps, as short messages."""
    errors = []
    names = [data["name"] for data in world.maps.values()]
    if len(set(names)) != len(names):
        errors.append("duplicate map names")
    real_names = {data["name"] for key, data in MAPS.items() if key in REAL_KEYS}
    for name in names:
        if name in real_names and name != HOME_NAME:
            errors.append(f"real map name {name}")
    for key, data in world.maps.items():
        where = f"{key} {data['name']}"
        if key[0] not in SIM_GROUPS or key in REAL_KEYS:
            errors.append(f"{where}: key outside the reserved range")
        if set(data) != set(REFERENCE):
            errors.append(f"{where}: fields {sorted(set(data) ^ set(REFERENCE))}")
            continue
        for field, value in REFERENCE.items():
            if type(data[field]) is not type(value):
                errors.append(f"{where}: {field} is {type(data[field]).__name__}")
        width, height = data["width"], data["height"]
        rows = data["collision"], data["terrain"]
        if any(len(grid) != height or any(len(row) != width for row in grid)
               for grid in rows):
            errors.append(f"{where}: grid size")
            continue
        pairs = {(c, t) for crow, trow in zip(*rows) for c, t in zip(crow, trow)}
        if not pairs <= REAL_PAIRS:
            errors.append(f"{where}: tile pairs {sorted(pairs - REAL_PAIRS)}")
        warps = {(warp["x"], warp["y"]): warp for warp in data["warps"]}
        doors = {(x, y) for y, row in enumerate(data["terrain"])
                 for x, ch in enumerate(row) if ch == "D"}
        if doors != set(warps):
            errors.append(f"{where}: D tiles and warps differ")
        for tile, warp in warps.items():
            if set(warp) != {"x", "y", "to", "behavior"}:
                errors.append(f"{where}: warp fields")
            if warp_behavior(warp) not in REAL_BEHAVIORS:
                errors.append(f"{where}: behaviour {warp['behavior']}")
            if warp["to"] not in world.maps:
                errors.append(f"{where}: warp to unknown map")
                continue
            arrival = world.arrivals.get((key, tile[0], tile[1]))
            if arrival is None or arrival[0] != warp["to"]:
                errors.append(f"{where}: warp {tile} has no destination")
                continue
            dest = world.maps[arrival[0]]
            back = [w for w in dest["warps"] if (w["x"], w["y"]) == arrival[1:]]
            if not back or back[0]["to"] != key:
                errors.append(f"{where}: warp {tile} lands off a warp back")
                continue
            x, y = arrival[1:]
            if dest["collision"][y][x] == "1":
                x, y = x, y + 1  # out of a door, one step south
            if not (0 <= y < dest["height"]) or dest["collision"][y][x] != "0" \
                    or dest["terrain"][y][x] not in WALKABLE:
                errors.append(f"{where}: warp {tile} lands on a blocked tile")
            if data["collision"][tile[1]][tile[0]] == "1":
                # An outdoor door: entered from the floor tile south of it only.
                south = (tile[0], tile[1] + 1)
                if data["collision"][south[1]][south[0]] != "0":
                    errors.append(f"{where}: door {tile} has no floor south")
                for dx, dy in ((0, -1), (-1, 0), (1, 0)):
                    if data["collision"][tile[1] + dy][tile[0] + dx] != "1":
                        errors.append(f"{where}: door {tile} open on a side")
        working = [w for w in data["warps"] if warp_behavior(w) in WORKING_WARP_BEHAVIORS]
        if data["warps"] and not working:
            errors.append(f"{where}: no working warp")
        for connection in data["connections"]:
            if set(connection) != {"direction", "offset", "to"}:
                errors.append(f"{where}: connection fields")
            other = world.maps.get(connection["to"])
            if other is None:
                errors.append(f"{where}: connection to unknown map")
                continue
            back = [c for c in other["connections"] if c["to"] == key]
            if len(back) != 1 or back[0]["direction"] != OPPOSITE[connection["direction"]] \
                    or back[0]["offset"] != -connection["offset"]:
                errors.append(f"{where}: connection {connection['direction']} not reciprocal")
                continue
            here = edge_walkable(data, connection, other)
            there = edge_walkable(other, back[0], data)
            mapped = {translate(tile, connection, data, other) for tile in here}
            if not here or mapped != there:
                errors.append(f"{where}: {connection['direction']} gap does not line up")
        for side in ("up", "down", "left", "right"):
            connected = [c for c in data["connections"] if c["direction"] == side]
            covered = set()
            for connection in connected:
                if connection["to"] in world.maps:
                    covered |= set(edge_tiles(data, connection,
                                              world.maps[connection["to"]]))
            border = edge_tiles(data, {"direction": side, "offset": 0}, None)
            for tile in border:
                if tile not in covered and data["collision"][tile[1]][tile[0]] == "0" \
                        and data["connections"]:
                    errors.append(f"{where}: open {side} edge with no connection")
                    break
        people = [(tile, person) for (map_key, *tile), person in world.people.items()
                  if map_key == key for tile in [tuple(tile)]]
        ids = sorted(person.local_id for _, person in people)
        if ids != list(range(1, len(ids) + 1)):
            errors.append(f"{where}: local ids {ids}")
        for tile, person in people:
            if data["collision"][tile[1]][tile[0]] != "0" or tile in warps:
                errors.append(f"{where}: {person.name} stands on a wall or warp")
        if not set(data["objects"]) <= {tile for tile, _ in people}:
            errors.append(f"{where}: objects without people")
        for tile in data["signs"]:
            x, y = tile
            if data["collision"][y][x] != "1" or data["collision"][y + 1][x] != "0":
                errors.append(f"{where}: sign {tile} not readable from the south")
            if (key, x, y) not in world.signs:
                errors.append(f"{where}: sign {tile} has no text")
    homes = [data for data in world.maps.values() if data["name"] == HOME_NAME]
    centers = [data for data in world.maps.values()
               if data["name"].endswith(CENTER_SUFFIX)]
    if len(homes) != 1 or not centers:
        errors.append("home or Pokemon Center missing")
    if not world.start_party:
        errors.append("empty starting party: grass would be reachable with no POKéMON")
    return errors


# pret field_control_avatar.c TrySetUpWalkIntoSignpostScript: behaviours a
# step or a turn opens; SimGame refuses them (text timing unknown).
WALK_INTO_SIGNS = (MB_SIGNPOST, MB_POKEMON_CENTER_SIGN, MB_POKEMART_SIGN)


def walk_into_errors(world) -> list:
    """Tiles a SimGame of the world reads as a walk-into signpost, and signs
    whose walk-up (from the south, facing north) the simulator refuses."""
    game = SimGame(world, Rng(world.seed))
    errors = [(key, x, y) for key, data in world.maps.items()
              for y in range(data["height"]) for x in range(data["width"])
              if game.behavior(x, y, key) in WALK_INTO_SIGNS]
    for key, x, y in world.signs:
        game.key, game.x, game.y, game.facing = key, x, y + 1, "up"
        try:
            game.walk("up")
        except SimUnsupported:
            errors.append(("refused", key, x, y))
    return errors


def edge_tiles(data, connection, other) -> list[tuple[int, int]]:
    direction, offset = connection["direction"], connection["offset"]
    if direction in ("up", "down"):
        low, high = 0, data["width"]
        if other is not None:
            low, high = max(low, offset), min(high, offset + other["width"])
        y = 0 if direction == "up" else data["height"] - 1
        return [(x, y) for x in range(low, high)]
    low, high = 0, data["height"]
    if other is not None:
        low, high = max(low, offset), min(high, offset + other["height"])
    x = 0 if direction == "left" else data["width"] - 1
    return [(x, y) for y in range(low, high)]


def edge_walkable(data, connection, other) -> set[tuple[int, int]]:
    return {tile for tile in edge_tiles(data, connection, other)
            if data["collision"][tile[1]][tile[0]] == "0"}


def translate(tile, connection, data, other) -> tuple[int, int]:
    x, y = tile
    offset = connection["offset"]
    if connection["direction"] == "up":
        return x - offset, other["height"] - 1
    if connection["direction"] == "down":
        return x - offset, 0
    if connection["direction"] == "left":
        return other["width"] - 1, y - offset
    return 0, y - offset


# -- names -------------------------------------------------------------------


def all_real_words() -> set[str]:
    """The mask vocabulary and generator list, plus FireRed map and trainer
    names and Emerald map names from the local pret sources when present."""
    words = set(real_words())
    sources = []
    if (PRET / "map_groups.json").exists():
        groups = json.loads((PRET / "map_groups.json").read_text())
        for group in groups["group_order"]:
            for name in groups[group]:
                sources += re.findall(r"[A-Z][a-z]+", name)
    encounters = PRET / "emerald/src/data/wild_encounters.json"
    if encounters.exists():
        data = json.loads(encounters.read_text())
        for group in data["wild_encounter_groups"]:
            for entry in group["encounters"]:
                sources += entry.get("map", "").removeprefix("MAP_").split("_")
    trainers = PRET / "ref/src/data/trainers.h"
    if trainers.exists():
        for name in re.findall(r'trainerName = _\("([^"]*)"\)', trainers.read_text()):
            sources += re.split(r"[ &.]+", name)
    words |= {word.lower() for word in sources if len(word) >= 3 and word.isalpha()}
    # Plain English words from map ids (house, city, route) are not names.
    return words - GENERIC_WORDS - {"house", "center", "gym", "city", "town", "route"}


def name_errors(world, real: set[str]) -> list[str]:
    errors = []
    for data in world.maps.values():
        if data["name"] == HOME_NAME:
            continue
        match = re.fullmatch(r"Route (\d+)( house(?: \d+)?)?", data["name"])
        if match:
            number = int(match.group(1))
            if number <= 46 or 101 <= number <= 134:
                errors.append(f"real route number {data['name']}")
            continue
        for word in data["name"].split():
            if word.lower() in GENERIC_WORDS or word.isdigit():
                continue
            if word.lower() in real:
                errors.append(f"real word {word} in {data['name']}")
    for person in world.people.values():
        name = person.name
        if not (name.isupper() and name.isalpha()):
            errors.append(f"person name {name!r} not all caps")
        if name.lower() in real:
            errors.append(f"real person name {name}")
    return errors


# -- harness states -----------------------------------------------------------


def make_state(world, key, x, y, flags=()) -> dict:
    """A read_state-shaped record for one tile of a generated world."""
    data = world.maps[key]
    species, level = world.start_party[0]
    events = [{"index": 0, "local_id": 255, "x": x, "y": y, "graphics": 0,
               "map_group": key[0], "map_num": key[1], "facing": 1,
               "is_player": True, "invisible": False, "off_screen": False}]
    for (tile, person) in world.people_on(key, flags):
        events.append({"index": person.local_id, "local_id": person.local_id,
                       "x": tile[0], "y": tile[1], "graphics": person.graphics,
                       "map_group": key[0], "map_num": key[1],
                       "facing": FACING[person.facing], "is_player": False,
                       "invisible": False, "off_screen": False})
    return {
        "map_group": key[0], "map_num": key[1], "map_name": data["name"],
        "x": x, "y": y, "warp_x": 0, "warp_y": 0, "old_man_var": 2,
        "player_name": "PLAYER", "gender": 0, "rival_name": "",
        "party": [{"species": species, "name": SPECIES[species]["name"],
                   "types": SPECIES[species]["types"], "nickname": "",
                   "level": level, "hp": 20, "max_hp": 20, "status": 0,
                   "status_label": "", "pp_bonuses": 0,
                   "moves": [{"name": "TACKLE", "pp": 35, "max_pp": 35}]}],
        "battle": None,
        "bag": {"items": [], "key_items": [], "poke_balls": [], "tm_hm": [],
                "berries": []},
        "object_events": events, "in_battle": False, "situation": "free",
        "battle_main_func": 0, "battle_communication": 0, "battle_outcome": 0,
        "start_menu_window": 0, "choice_box": False, "callback2": 0,
        "text_state": 0, "text_active": False, "text": None,
        "text_source": None, "text_page": None, "text_valid": False,
        "text_ready": False,
        "flags": {"starter": False, "pokedex": False, "rival_completed": False,
                  "defeated_brock": False, "brock_beaten": False},
        "badges": [False] * 8,
    }


# -- the solver (tiles, harness blocking rule) --------------------------------


def blockers(world, key, flags) -> set[tuple[int, int]]:
    return {tile for tile, _ in world.people_on(key, flags)}


def reach_from(data, start, extra) -> set[tuple[int, int]]:
    warps = {(warp["x"], warp["y"]) for warp in data["warps"]}
    seen = {start}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for dx, dy in DIRS:
            nx, ny = x + dx, y + dy
            if (nx, ny) in seen or NAV._blocked(data, nx, ny, None, warps, extra):
                continue
            seen.add((nx, ny))
            queue.append((nx, ny))
    return seen


def solver_moves(world, node, frozen=()):
    """(entity, next node) from ``node`` = (map, tile, flags). People in
    ``frozen`` never act (to test that a gate holds)."""
    key, tile, flags = node
    data = world.maps[key]
    extra = blockers(world, key, flags)
    reach = reach_from(data, tile, extra)
    warps = {(warp["x"], warp["y"]) for warp in data["warps"]}
    moves = []
    for warp in data["warps"]:
        if warp_behavior(warp) not in WORKING_WARP_BEHAVIORS:
            continue
        spot = (warp["x"], warp["y"])
        if spot == tile or any((spot[0] + dx, spot[1] + dy) in reach for dx, dy in DIRS):
            dest_key, x, y = world.arrivals[(key,) + spot]
            if world.maps[dest_key]["collision"][y][x] == "1":
                y += 1
            moves.append((("door", spot), (dest_key, (x, y), flags)))
    memory = WorldMemory()
    for connection in data["connections"]:
        other = world.maps[connection["to"]]
        for edge in memory._connection_tiles(data, connection):
            if edge in reach and data["collision"][edge[1]][edge[0]] == "0":
                moves.append((("exit", connection["direction"]),
                              (connection["to"], translate(edge, connection, data, other),
                               flags)))
                break
    for spot, person in world.people_on(key, flags):
        if id(person) in frozen:
            continue
        for dx, dy in DIRS:
            stand = (spot[0] - dx, spot[1] - dy)
            if stand in reach and stand not in warps and stand not in extra \
                    and stand not in data["objects"] \
                    and data["collision"][stand[1]][stand[0]] == "0":
                _, after = person.act(flags)
                moves.append((("npc", spot), (key, stand, after)))
                break
    return moves


def solve(world, frozen=()) -> tuple[list, tuple] | None:
    """Fewest targets from the start to the badge: ([(node, entity), ...],
    final node)."""
    key, x, y = world.start
    start = (key, (x, y), frozenset())
    parent = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if BADGE in node[2]:
            final = node
            path = []
            while parent[node] is not None:
                previous, entity = parent[node]
                path.append((previous, entity))
                node = previous
            return path[::-1], final
        for entity, nxt in solver_moves(world, node, frozen):
            if nxt not in parent:
                parent[nxt] = (node, entity)
                queue.append(nxt)
    return None


# -- points for scoring ---------------------------------------------------------


def full_points(world, key, flags) -> list[dict]:
    """Every door, exit, person and sign of the map, as WorldMemory.points
    dicts (as if the whole map were on screen)."""
    data = world.maps[key]
    points = []
    order = sorted((warp["x"], warp["y"]) for warp in data["warps"])
    for warp in data["warps"]:
        if warp_behavior(warp) in WORKING_WARP_BEHAVIORS:
            tile = (warp["x"], warp["y"])
            points.append({"label": f"D{order.index(tile) + 1}", "kind": "door",
                           "tile": tile})
    for connection in data["connections"]:
        word = DIRECTION_WORDS[connection["direction"]]
        points.append({"label": f"X{DIRECTION_LETTERS[word]}", "kind": "exit",
                       "direction": word, "tile": None})
    for tile, person in world.people_on(key, flags):
        points.append({"label": f"N{person.local_id}", "kind": "npc", "tile": tile})
    for index, tile in enumerate(sorted(data["signs"]), 1):
        points.append({"label": f"S{index}", "kind": "sign", "tile": tile})
    return points


def label_for(points, entity) -> str | None:
    kind, where = entity
    for item in points:
        if kind == "exit" and item["kind"] == "exit" \
                and item["direction"] == DIRECTION_WORDS[where]:
            return item["label"]
        if kind in ("door", "npc") and item["kind"] == kind \
                and tuple(item["tile"]) == where:
            return item["label"]
    return None


# -- trainers and respawn points -------------------------------------------

# Farther than any FireRed trainer's sight (trainerRange_berryTreeId).
SIGHT_TILES = 9


class SightGame(SimGame):
    """A red control: a SimGame with trainer sight bolted on (a step that
    ends in front of a trainer, on their facing line, starts their battle)."""

    def walk(self, direction: str) -> None:
        super().walk(direction)
        for (key, tx, ty), person in self.world.people.items():
            dx, dy = {"up": (0, -1), "down": (0, 1), "left": (-1, 0),
                      "right": (1, 0)}[person.facing]
            ahead = [(tx + dx * n, ty + dy * n) for n in range(1, SIGHT_TILES + 1)]
            if key == self.key and person.role in ("trainer", "leader") \
                    and (self.x, self.y) in ahead and self.battle is None:
                try:
                    self._start_trainer_battle(person)
                except SimUnsupported:
                    pass  # the attempt is counted in ``battles``
                return


def trainer_errors(world, game_class=SimGame) -> tuple[list, int]:
    """Trainers battle only when talked to (sight is not ported): walking
    every tile of each trainer's line of sight, and into the trainer, opens
    no text and no battle and leaves the trainer's tile closed, also once the
    trainer is beaten (real trainers stay); talking to
    the trainer and paging the intro begins its TrainerBattle (or its
    refusal, for a party the battle simulator does not support). Returns the
    errors and the sight tiles walked. Wild encounters are off."""
    errors, walked = [], 0
    for (key, tx, ty), person in sorted(world.people.items(),
                                        key=lambda item: item[0]):
        if person.role not in ("trainer", "leader"):
            continue
        data = world.maps[key]
        dx, dy = {"up": (0, -1), "down": (0, 1), "left": (-1, 0),
                  "right": (1, 0)}[person.facing]
        line = []
        x, y = tx + dx, ty + dy
        others = {(px, py) for (pkey, px, py) in world.people if pkey == key}
        warps = {(warp["x"], warp["y"]) for warp in data["warps"]}
        while len(line) < SIGHT_TILES and 0 <= x < data["width"] \
                and 0 <= y < data["height"] and data["collision"][y][x] == "0" \
                and (x, y) not in others | warps:
            line.append((x, y))
            x, y = x + dx, y + dy
        if not line:
            errors.append((person.name, "faces a wall, a person or a warp"))
            continue
        game = game_class(world, Rng(world.seed))
        game.encounters = {}
        game.key, game.x, game.y = key, line[-1][0], line[-1][1]
        game._load_map()
        toward = {(0, -1): "down", (0, 1): "up", (-1, 0): "right",
                  (1, 0): "left"}[(dx, dy)]
        for _ in range(len(line) + 1):  # up to the trainer, then into them
            game.walk(toward)
            walked += 1
            if game.battle is not None or game.page is not None or game.battles:
                errors.append((person.name, "sight", (game.x, game.y)))
                break
        if (game.x, game.y) != line[0]:
            errors.append((person.name, "not blocked", (game.x, game.y)))
            continue
        beaten = game_class(world, Rng(world.seed))  # a beaten trainer stays
        beaten.encounters = {}
        beaten.quest_flags.add(person.sets_flag)
        beaten.key, beaten.x, beaten.y = key, line[0][0], line[0][1]
        beaten._load_map()
        beaten.walk(toward)
        if (beaten.x, beaten.y) != line[0]:
            errors.append((person.name, "gone once beaten", (beaten.x, beaten.y)))
        try:
            game.press("a")
            for _ in range(len(person.lines) + 1):
                game.advance(4 * 200)
                if game.battle is not None:
                    break
                game.press("a")
        except SimUnsupported:
            pass  # the battle began and refused (an unsupported party)
        if not (isinstance(game.battle, TrainerBattle) or game.battles):
            errors.append((person.name, "talk starts no battle"))
    return errors, walked


def respawn_errors(world) -> list:
    """The home's (8, 5) and every centre's (7, 4) are free floor, and
    entering a centre through its door sets the game's respawn there."""
    errors = []
    taken = {(key, x, y) for key, x, y in world.people}
    for key, x, y in [world.respawn] + list(world.respawns.values()):
        data = world.maps[key]
        warps = {(warp["x"], warp["y"]) for warp in data["warps"]}
        if data["collision"][y][x] != "0" or data["terrain"][y][x] != "." \
                or (key, x, y) in taken or (x, y) in warps:
            errors.append(("not free", key, (x, y)))
    homes = [k for k, v in world.maps.items() if v["name"] == HOME_NAME]
    if world.respawn is None or world.respawn[0] not in homes:
        errors.append(("start respawn not the home", world.respawn))
    for (key, x, y), (dest, _, _) in world.arrivals.items():
        if dest not in world.respawns or world.maps[key]["collision"][y][x] != "1":
            continue
        game = SimGame(world, Rng(world.seed))
        game.encounters = {}
        game.key, game.x, game.y, game.facing = key, x, y + 1, "up"
        game._load_map()
        game.walk("up")
        game.advance(DOOR_ENTRY_FRAMES)
        if game.key != dest or game.respawn != world.respawns[dest]:
            errors.append(("entering", dest, game.key, game.respawn))
    return errors


# -- digests ---------------------------------------------------------------


def digest(world) -> str:
    people = {f"{key}": [person.name, person.lines, person.waiting, person.gives,
                         person.needs_flag, person.sets_flag, person.blocks]
              for key, person in sorted(world.people.items())}
    blob = json.dumps([sorted((str(k), v) for k, v in world.maps.items()),
                       people, sorted((str(k), v) for k, v in world.signs.items()),
                       str(world.start), world.quest.blocks, world.quest.steps,
                       sorted((str(k), v) for k, v in world.encounters.items())],
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


# -- main ---------------------------------------------------------------------


def main() -> int:
    check = Check()
    worlds = [generate_world(seed) for seed in SEEDS]

    # Negative controls: the validator must catch a broken world.
    base = worlds[0]
    controls = {}
    broken = copy.deepcopy(base)
    key = next(k for k, v in broken.maps.items() if v["connections"])
    broken.maps[key]["connections"][0]["offset"] += 1
    controls["connection offset"] = broken
    broken = copy.deepcopy(base)
    key = next(k for k, v in broken.maps.items() if v["warps"])
    warp = broken.maps[key]["warps"][0]
    broken.arrivals[(key, warp["x"], warp["y"])] = (warp["to"], 0, 0)
    controls["warp into a wall"] = broken
    broken = copy.deepcopy(base)
    key = next(iter(broken.maps))
    broken.maps[(3, 0)] = broken.maps.pop(key)
    controls["real map key"] = broken
    broken = copy.deepcopy(base)
    key = next(iter(broken.maps))
    rows = list(broken.maps[key]["terrain"])
    rows[5] = rows[5][:5] + "W" + rows[5][6:]
    broken.maps[key]["terrain"] = tuple(rows)
    controls["water tile"] = broken
    caught = {name: bool(map_errors(world)) for name, world in controls.items()}
    # A gate whose flag nobody sets: the solver and the scorer both give up.
    broken = copy.deepcopy(base)
    next(p for p in broken.people.values() if p.role == "gate").needs_flag = "never"
    register(broken)
    try:
        key, x, y = broken.start
        start = broken.quest.node(key, (x, y), ())
        caught["gate never opens"] = (solve(broken) is None and
                                      broken.quest.distance(start) == UNSOLVABLE)
    finally:
        unregister(broken)
    # A gate taken off the map: gates_hold must see the leak.
    broken = copy.deepcopy(base)
    gate_key = next(k for k, p in broken.people.items() if p.role == "gate")
    gate = broken.people.pop(gate_key)
    register(broken)
    try:
        caught["gate missing"] = solve(broken, frozen={id(gate)}) is not None
    finally:
        unregister(broken)
    check.add("controls caught", all(caught.values()), f"{caught}")

    errors = {seed: map_errors(world) for seed, world in zip(SEEDS, worlds)}
    bad = {seed: errs[:3] for seed, errs in errors.items() if errs}
    sizes = Counter(len(world.maps) for world in worlds)
    check.add("maps_valid", not bad,
              f"{len(worlds)} worlds, maps per world {min(sizes)}-{max(sizes)}"
              + (f"; {dict(list(bad.items())[:3])}" if bad else ""))

    signposts = {seed: walk_into_errors(world)[:3]
                 for seed, world in zip(SEEDS, worlds)}
    signposts = {seed: errs for seed, errs in signposts.items() if errs}
    control = copy.deepcopy(base)
    key = next(k for k, v in control.maps.items() if v["warps"])
    control.maps[key]["warps"][0]["behavior"] = MB_SIGNPOST
    check.add("no_walk_into_signs",
              not signposts and bool(walk_into_errors(control)),
              f"{sum(len(w.signs) for w in worlds)} signs in {len(worlds)} "
              f"worlds, no tile with behaviour 0x84/0x87/0x88, walk-ups not "
              f"refused; a 0x84 warp caught"
              + (f"; {dict(list(signposts.items())[:3])}" if signposts else ""))

    real = all_real_words()
    named = {seed: name_errors(world, real) for seed, world in zip(SEEDS, worlds)}
    bad = {seed: errs[:3] for seed, errs in named.items() if errs}
    control = copy.deepcopy(base)
    next(iter(control.people.values())).name = "BROCK"
    check.add("names", not bad and bool(name_errors(control, real)),
              f"{len(real)} real words; " + (f"{dict(list(bad.items())[:3])}" if bad
                                              else "none used; BROCK caught"))

    pages = [page for world in worlds for person in world.people.values()
             for page in person.lines + person.waiting + person.after
             + person.declined + person.accepted
             + ([person.asks] if person.asks else [])]
    pages += [page for world in worlds for texts in world.signs.values() for page in texts]
    long = [page for page in pages
            if page.count("\n") > 1 or any(len(line) > MAX_LINE for line in page.split("\n"))]
    check.add("text_style", not long and all(pages),
              f"{len(pages)} pages, max {MAX_LINE} chars x 2 lines"
              + (f"; {long[:2]}" if long else ""))

    gifts = [person.gives for world in worlds for person in world.people.values()
             if person.gives and person.gives != BADGE]
    item_names = set(ITEMS.values())
    species_names = {info["name"] for info in SPECIES.values()}
    unknown = [gift for gift in gifts
               if not ((gift.startswith("item:") and gift[5:] in item_names)
                       or (gift.startswith("mon:") and gift.split(":")[1] in species_names))]
    wild = {species for world in worlds for table in world.encounters.values()
            for species, *_ in table}
    wild |= {species for world in worlds for species, _ in world.start_party}
    firered = set()
    source = PRET / "ref/src/data/wild_encounters.json"
    if source.exists():
        by_name = {info["name"].replace("♀", " F").replace("♂", " M"): number
                   for number, info in SPECIES.items()}
        data = json.loads(source.read_text())
        for group in data["wild_encounter_groups"]:
            for entry in group["encounters"]:
                if "FireRed" in entry.get("base_label", "") and "land_mons" in entry:
                    for mon in entry["land_mons"]["mons"]:
                        name = mon["species"].removeprefix("SPECIES_").replace("_", " ")
                        if name in by_name:
                            firered.add(by_name[name])
    outside = sorted(wild - firered) if firered else []
    held_out = sorted(wild & HELD_OUT_SPECIES)
    check.add("species_and_items", not unknown and not outside and not held_out,
              f"{len(wild)} species, all in FireRed land tables"
              f"{'' if firered else ' (pret source missing: not checked)'}; "
              f"held out used: {held_out}"
              + (f"; unknown {unknown[:3]} outside {outside[:5]}" if unknown or outside else ""))

    # Worlds generate only species whose every reachable property is ported.
    gated = [generate_world(seed, battle_gates=True) for seed in SEEDS]
    enemy, player, levels = set(), set(), []
    for world in worlds + gated:
        for table in world.encounters.values():
            enemy |= {species for species, *_ in table}
            levels += [high for _, _, high, _ in table]
        for person in world.people.values():
            enemy |= {species for species, _, _ in person.party}
            levels += [level for _, level, _ in person.party]
            if person.gives and person.gives.startswith("mon:"):
                _, name, level = person.gives.split(":")
                player.add(SPECIES_ID[name])
                levels.append(int(level))
        player |= {species for species, _ in world.start_party}
        levels += [level for _, level in world.start_party]
    # The runtime refusals agree: every allowed species at every level up to
    # the bound is a mon a battle accepts (check_supported), wild or given.
    refused = []
    for species in ENEMY_SPECIES:
        for level in range(1, WORLD_MAX_LEVEL + 1):
            mons = [(make_wild(species, level, Rng(species)), False)]
            if species in PLAYER_SPECIES:
                mons.append((create_mon(species, level, Rng(species)), True))
            for mon, mine in mons:
                try:
                    check_supported(mon, player=mine)
                except Refused as exc:
                    refused.append(str(exc))
    # Red control: generate_world itself refuses a world past the bound.
    worldgen_module.WORLD_MAX_LEVEL = max(levels) - 1
    guarded = False
    try:
        for seed in SEEDS:
            for gates in (False, True):
                try:
                    generate_world(seed, battle_gates=gates)
                except ValueError:
                    guarded = True
            if guarded:
                break
    finally:
        worldgen_module.WORLD_MAX_LEVEL = WORLD_MAX_LEVEL
    names = lambda pool: [SPECIES[s]["name"] for s in pool]  # noqa: E731
    excluded = {name: SPECIES_ID[name] not in ENEMY_SPECIES
                for name in ("GROWLITHE", "KOFFING", "DROWZEE", "EKANS")}  # A5: Pikachu (Static) now allowed; A6: Meowth and Paras (held items) now allowed
    excluded["CATERPIE (player)"] = SPECIES_ID["CATERPIE"] not in PLAYER_SPECIES
    check.add("species_allowed",
              (not firered or set(LAND_SPECIES) == firered)
              and enemy <= set(ENEMY_SPECIES) and player <= set(PLAYER_SPECIES)
              and set(PLAYER_SPECIES) <= set(ENEMY_SPECIES)
              and max(levels) <= WORLD_MAX_LEVEL and not refused
              and all(excluded.values()) and guarded,
              f"of {len(LAND_SPECIES)} land-table species, {len(ENEMY_SPECIES)} "
              f"allowed for wild and trainer mons {names(ENEMY_SPECIES)}, "
              f"{len(PLAYER_SPECIES)} for the start party and gifts "
              f"{names(PLAYER_SPECIES)} (up to level {WORLD_MAX_LEVEL}); "
              f"{len(worlds + gated)} worlds use {len(enemy)} and {len(player)}, "
              f"highest level {max(levels)}; refused at runtime: {refused[:3]}; "
              f"controls excluded {excluded}, a bound of {max(levels) - 1} "
              f"refused in generate_world {guarded}"
              + (f"; outside: {sorted(enemy - set(ENEMY_SPECIES))} "
                 f"{sorted(player - set(PLAYER_SPECIES))}"
                 if not (enemy <= set(ENEMY_SPECIES) and player <= set(PLAYER_SPECIES))
                 else ""))

    # register / unregister leave the harness tables as they were.
    before = (dict(MAPS), dict(maps_module.ALIASES), dict(state_module.MAP_NAMES),
              dict(oracle.MAPS_BY_NAME), llm.MAP_NAMES)
    world = worlds[0]
    register(world)
    home_key = next(k for k, v in world.maps.items() if v["name"] == HOME_NAME)
    town_key = next(k for k, kind in world.kinds.items() if kind == "town")
    town = world.maps[town_key]["name"]
    live = (oracle.MAPS_BY_NAME.get(HOME_NAME) == home_key
            and state_module.MAP_NAMES.get(town_key) == town
            and town in llm.MAP_NAMES and resolve(town) == town_key
            and MAPS.get(town_key) is world.maps[town_key])
    try:
        register(generate_world(len(SEEDS) * len(SIM_GROUPS)))
        refused = False
    except ValueError:
        refused = True
    unregister(world)
    after = (dict(MAPS), dict(maps_module.ALIASES), dict(state_module.MAP_NAMES),
             dict(oracle.MAPS_BY_NAME), llm.MAP_NAMES)
    check.add("register_clean", live and refused and before == after
              and before[4] is after[4],
              f"tables refreshed {live}, clash refused {refused}, restored {before == after}")

    # renders_in_harness: CHECKLIST and planner prompt on every map.
    seen_kinds = Counter()
    render_errors = []
    for seed, world in zip(SEEDS, worlds):
        register(world)
        try:
            memory = WorldMemory()
            kinds = set()
            step = 0
            for key in sorted(world.maps):
                data = world.maps[key]
                spots = [(x, y) for y in range(data["height"]) for x in range(data["width"])
                         if data["collision"][y][x] == "0" and data["terrain"][y][x] in ".G"]
                for x, y in spots[::max(1, len(spots) // 4)][:5]:
                    state = make_state(world, key, x, y)
                    memory.update(state, step)
                    lines = checklist_lines(state, memory)
                    prompt = Observation.from_state(state, memory, step=step).render_planner("start").text
                    step += 1
                    if "== CHECKLIST ==" not in prompt or f"Location: {data['name']}" not in prompt \
                            or GOAL not in prompt:
                        render_errors.append((seed, key))
                    for line in lines:
                        label = line.split()[0]
                        kinds.add("edges" if len(label) == 1 else
                                  {"D": "doors", "N": "people", "S": "signs",
                                   "X": "exits", "E": "areas"}[label[0]])
            seen_kinds.update(kinds)
            if not {"doors", "people", "signs", "exits", "areas"} <= kinds:
                render_errors.append((seed, sorted(kinds)))
        finally:
            unregister(world)
    check.add("renders_in_harness", not render_errors,
              f"{len(worlds)} worlds; worlds showing each kind {dict(seen_kinds)}"
              + (f"; {render_errors[:3]}" if render_errors else ""))

    # Solvable, progress monotonic, gates hold, scores agree with the solver.
    unsolved, not_monotonic, leaky, score_bad = [], [], [], []
    fog_checked = fog_skipped = 0
    lengths = []
    for seed, world in zip(SEEDS, worlds):
        register(world)
        try:
            solved = solve(world)
            if solved is None:
                unsolved.append(seed)
                continue
            path, final = solved
            lengths.append(len(path))
            quest = world.quest
            progress = []
            for node, _ in path:
                quest.flags = set(node[2])
                progress.append(quest.progress())
            quest.flags = set(final[2])
            progress.append(quest.progress())
            if progress != sorted(progress) or progress[-1] != len(quest.steps) \
                    or not quest.done():
                not_monotonic.append((seed, progress, len(quest.steps)))
            quest.flags = set()
            for person in world.people.values():
                if person.role == "gate" or (person.is_trainer and person.role == "trainer"):
                    if solve(world, frozen={id(person)}) is not None:
                        leaky.append((seed, person.name))
            memory = WorldMemory()
            for step, (node, entity) in enumerate(path):
                key, tile, flags = node
                points = full_points(world, key, flags)
                label = label_for(points, entity)
                scores = quest.score_labels_at(key, tile[0], tile[1], flags, points)
                if label is None or scores.get(label) != max(scores.values()) \
                        or scores[label] != -float(len(path) - step):
                    score_bad.append((seed, step, entity, label, scores.get(label),
                                      max(scores.values()) if scores else None))
                    break
                state = make_state(world, key, tile[0], tile[1], flags)
                memory.update(state, step)
                fog = memory.points(state)
                scores = quest.score_labels_at(key, tile[0], tile[1], flags, fog)
                label = label_for(fog, entity)
                stay = -(1.0 + (len(path) - step))
                if label is not None:
                    fog_checked += 1
                    if scores[label] != max(scores.values()):
                        score_bad.append((seed, step, "fog", entity, label))
                        break
                elif any(item["kind"] == "region" for item in fog) and \
                        max(scores.values()) > stay:
                    fog_checked += 1
                else:
                    fog_skipped += 1
        finally:
            unregister(world)
    check.add("worlds_solvable", not unsolved,
              f"{len(worlds) - len(unsolved)}/{len(worlds)} solved, targets "
              f"{min(lengths)}-{max(lengths)}" + (f"; unsolved {unsolved[:5]}" if unsolved else ""))
    check.add("progress_monotonic", not not_monotonic,
              f"{not_monotonic[:2]}" if not_monotonic else "rises to every step at the badge")
    check.add("gates_hold", not leaky,
              f"{leaky[:3]}" if leaky else "no finish with any gate or trainer frozen")
    check.add("score_labels_sane", not score_bad,
              f"solver's label top on every step (full view); fog: {fog_checked} "
              f"steps label top or a region ahead, {fog_skipped} with target off "
              f"screen and no region" + (f"; {score_bad[:2]}" if score_bad else ""))

    orders = Counter(tuple(world.quest.blocks) for world in worlds)
    chains = Counter(tuple(b for b in world.quest.blocks if b not in ("distractor", "heal"))
                     for world in worlds)
    share = max(orders.values()) / len(worlds)
    chain_share = max(chains.values()) / len(worlds)
    # The reduced-chain share is 5% from version 2 on: every world's first
    # gate is the same required partner gift (a fixed receive, gate prefix),
    # so a one-gate world is always receive, gate, gym (8% in 200 worlds).
    # Full block orders still have to stay under 5%, so a fixed script
    # elsewhere is caught.
    check.add("no_fixed_script", len(orders) >= 20 and share <= 0.05
              and len(chains) >= 20 and chain_share <= 0.10,
              f"{len(orders)} block orders (top {share:.1%}); without heal and "
              f"distractors {len(chains)} (top {chain_share:.1%})")

    # Battle gates behind the flag: still valid and solvable.
    battle = [generate_world(seed, battle_gates=True) for seed in range(50)]
    errs = [seed for seed, world in enumerate(battle) if map_errors(world)]
    unsolved = []
    trainers = 0
    for seed, world in enumerate(battle):
        trainers += sum(1 for person in world.people.values() if person.role == "trainer")
        register(world)
        try:
            if solve(world) is None:
                unsolved.append(seed)
        finally:
            unregister(world)
    sight, walked, trainer_count = [], 0, 0
    for seed, world in enumerate(battle):
        register(world)
        try:
            found, tiles = trainer_errors(world)
        finally:
            unregister(world)
        trainer_count += sum(1 for p in world.people.values() if p.is_trainer)
        walked += tiles
        sight += [(seed,) + error for error in found]
    # Control: a trainer made an ordinary person must be caught.
    control = copy.deepcopy(battle[0])
    trainer = next(p for p in control.people.values() if p.is_trainer)
    trainer.is_trainer = False
    register(control)
    try:
        caught = any(error[0] == trainer.name for error in trainer_errors(control)[0])
    finally:
        unregister(control)
    # Control: trainer sight bolted onto SimGame must be caught as "sight".
    register(battle[0])
    try:
        sight_caught = any(error[1] == "sight"
                           for error in trainer_errors(battle[0], SightGame)[0])
    finally:
        unregister(battle[0])
    check.add("trainers_talk_only", not sight and caught and sight_caught,
              f"50 worlds with the flag: {trainer_count} trainers incl. "
              f"leaders, {walked} steps along their sight lines and into "
              "them: no text or battle, the trainer's tile stays closed (also "
              "once beaten); "
              f"talking starts the TrainerBattle; a non-trainer control "
              f"caught {caught}, a sight control caught {sight_caught}" + (f"; {sight[:3]}" if sight else ""))
    respawns = {}
    for seed, world in zip(SEEDS, worlds):
        register(world)
        try:
            found = respawn_errors(world)
        finally:
            unregister(world)
        if found:
            respawns[seed] = found[:2]
    check.add("respawn_points", not respawns,
              f"{len(worlds)} worlds: the home's (8, 5) and "
              f"{sum(len(w.respawns) for w in worlds)} centres' (7, 4) free "
              "floor; entering each centre sets its respawn"
              + (f"; {dict(list(respawns.items())[:3])}" if respawns else ""))
    check.add("battle_gates_flag", not errs and not unsolved and trainers > 0
              and all(p.role != "trainer" for w in worlds for p in w.people.values()),
              f"50 worlds with the flag: {trainers} trainers, valid and solved; "
              "none without it" + (f"; errors {errs[:3]} unsolved {unsolved[:3]}"
                                   if errs or unsolved else ""))

    # Determinism across hash seeds.
    local = [digest(world) for world in worlds[:10]]
    code = ("import sys; sys.path.insert(0, 'spike'); sys.path.insert(0, 'src');"
            "from sim_world_check import digest;"
            "from pokellmon.sim.worldgen import generate_world;"
            "print(' '.join(digest(generate_world(s)) for s in range(10)))")
    remote = []
    for hash_seed in ("1", "2"):
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                             text=True, env={**os.environ, "PYTHONHASHSEED": hash_seed})
        remote.append(out.stdout.split())
    check.add("determinism", all(r == local for r in remote),
              "seeds 0-9 identical under PYTHONHASHSEED 1 and 2")

    print("ALL PASS" if check.ok else "SOME FAIL")
    return 0 if check.ok else 1


if __name__ == "__main__":
    sys.exit(main())
