"""Fog-of-war world memory for the early FireRed maps.

Only tiles that have been inside the player's 15x10 screen window are known.
The renderer shows that window, with `?` for unseen or out-of-map tiles.
"""

from __future__ import annotations

import json
import re
from collections import deque

from .maps import MAPS, WATER_CONNECTIONS

WINDOW_LEFT = 7
WINDOW_RIGHT = 7
WINDOW_UP = 4
WINDOW_DOWN = 5
WINDOW_WIDTH = WINDOW_LEFT + WINDOW_RIGHT + 1
WINDOW_HEIGHT = WINDOW_UP + WINDOW_DOWN + 1
DIRS = ((0, -1), (0, 1), (-1, 0), (1, 0))
LEDGE_STEPS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0),
               "right": (1, 0)}
LEDGE_CHARS = {"up": "^", "down": "v", "left": "<", "right": ">"}
_LEDGES: dict[int, dict[tuple[int, int], str]] = {}  # by id of the map entry
WALKABLE = {".", "G", "D", "I"}
DIRECTION_WORDS = {"up": "north", "down": "south",
                   "left": "west", "right": "east"}
DIRECTION_LETTERS = {"north": "N", "south": "S", "east": "E", "west": "W"}
# What an object looks like on screen, from its sprite (pret pokefirered
# include/constants/event_objects.h, OBJ_EVENT_GFX_*): 0-91 are people,
# 92 ITEM_BALL, 95 CUT_TREE, 96 ROCK_SMASH_ROCK, 97 PUSHABLE_BOULDER, 102-104
# signs, 109-150 Pokemon; other ids up to 151 are things (town map, Pokedex,
# fossils, a clipboard...). 240+ are per-map variable sprites, people in practice.
SPRITE_WORDS = {92: "poke ball", 95: "tree", 96: "rock", 97: "boulder",
                102: "sign", 103: "sign", 104: "sign"}
# What a person looks like, for RunConfig.own_plan: the kind of person their
# sprite shows any player. Never a name: story characters and gym leaders are
# told by their looks (71 Prof. Oak, 72 the rival) or stay "person".
PERSON_WORDS = {
    16: "little boy", 17: "little girl", 18: "youngster", 19: "boy",
    20: "bug catcher", 21: "boy", 22: "lass", 23: "woman", 24: "girl",
    25: "man", 26: "man", 27: "man", 28: "woman", 29: "woman", 30: "man",
    31: "woman", 32: "old man", 33: "old man", 34: "old man lying down",
    35: "old woman", 39: "camper", 40: "picnicker", 41: "trainer",
    42: "trainer", 43: "swimmer", 44: "swimmer", 45: "swimmer",
    46: "swimmer", 47: "worker", 48: "worker", 49: "Team Rocket member",
    50: "Team Rocket member", 53: "biker", 54: "black belt",
    55: "scientist in a lab coat", 56: "hiker", 57: "fisherman",
    58: "channeler", 59: "chef", 60: "policeman", 61: "gentleman",
    62: "sailor", 63: "ship's captain", 64: "nurse", 65: "receptionist",
    66: "receptionist", 67: "receptionist", 68: "shop clerk",
    69: "delivery man", 71: "old man in a lab coat",
    72: "boy with spiky hair"}
FIRST_THING_SPRITE = 92
FIRST_POKEMON_SPRITE, LAST_POKEMON_SPRITE = 109, 150
FIRST_VARIABLE_SPRITE = 240


def sprite_word(graphics, people: bool = False) -> str:
    """The plain word for what an object looks like; never its name.
    ``people``: tell people apart by their looks."""
    if people and graphics in PERSON_WORDS:
        return PERSON_WORDS[graphics]
    if not isinstance(graphics, int) or graphics < FIRST_THING_SPRITE \
            or graphics >= FIRST_VARIABLE_SPRITE:
        return "person"
    if FIRST_POKEMON_SPRITE <= graphics <= LAST_POKEMON_SPRITE:
        return "Pokemon"
    return SPRITE_WORDS.get(graphics, "object")
ROUND_TRIPS_SHOWN = 3  # two trips can be a normal errand; three is a pattern
POINT_ORDER = {"region": 0, "exit": 1, "edge": 2, "door": 3, "npc": 4,
               "sign": 5}
# Metatile behaviours that actually fire a warp: doors, stairs and mats, as in
# pret IsWarpMetatileBehavior and the arrow and stair warps. 0x60 (cave door)
# was missing until 2026-12-25: the Viridian Forest gates were never listed.
WORKING_WARP_BEHAVIORS = {0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
                          0x69, 0x6A, 0x6B, 0x6C, 0x6D, 0x6E, 0x6F, 0x70, 0x71}


def building_word(name: str) -> str:
    """The kind of building a door belongs to, where the game marks it on the
    outside (the P.C. and MART roofs, the GYM sign), else ""."""
    return next((word for word in ("Pokemon Center", "Mart", "Gym")
                 if name.endswith(word)), "")


def ledge_jumps(mapdata: dict, tile: tuple[int, int]
                ) -> list[tuple[str, tuple[int, int], tuple[int, int]]]:
    """(direction, ledge tile, landing tile) for each ledge that can be
    jumped from ``tile``: one way, and the player lands just beyond it."""
    ledges = _LEDGES.get(id(mapdata))
    if ledges is None:
        ledges = _LEDGES[id(mapdata)] = {
            (x, y): direction for x, y, direction in mapdata.get("ledges", ())}
    jumps = []
    for direction, (dx, dy) in LEDGE_STEPS.items() if ledges else ():
        ledge = (tile[0] + dx, tile[1] + dy)
        landing = (tile[0] + 2 * dx, tile[1] + 2 * dy)
        if (ledges.get(ledge) == direction
                and 0 <= landing[0] < mapdata["width"]
                and 0 <= landing[1] < mapdata["height"]):
            jumps.append((direction, ledge, landing))
    return jumps


def warp_behavior(warp: dict) -> int:
    value = warp.get("behavior", 0)
    if isinstance(value, str):
        try:
            return int(value, 0)
        except ValueError:
            return 0
    return int(value or 0)


def door_label(mapdata: dict, tile: tuple[int, int]) -> str:
    """D<n>: the door's place among the map's warps in tile order."""
    order = sorted((warp["x"], warp["y"]) for warp in mapdata["warps"])
    return f"D{order.index(tuple(tile)) + 1}"


class WorldMemory:
    def __init__(self) -> None:
        self.seen: dict[tuple[int, int], set[tuple[int, int]]] = {}
        self.objects: dict[tuple[int, int], dict[tuple[int, int], str]] = {}
        self.dynamic: dict[tuple[int, int], dict[tuple[int, int], str]] = {}
        # What each object looks like, by map and object id.
        self.sprites: dict[tuple[int, int], dict[str, str]] = {}
        # The step new text was last read anywhere, and the step of the last
        # arrival at each map: a door is exhausted only if nothing new was
        # read anywhere since its map was last visited.
        self.last_new_text_step = -1
        self.arrival_steps: dict[tuple[int, int], int] = {}
        self.visited: set[tuple[int, int]] = set()
        # Pairs of maps the player has walked between (sorted), for
        # RunConfig.travel_memory.
        self.walked: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        # Seen map-edge facts: {map key: {"south": "water", ...}}.
        self.edge_facts: dict[tuple[int, int], dict[str, str]] = {}
        # Stable point labels, keyed by map and object, assigned on first sight.
        self.point_labels: dict[tuple[int, int], dict[str, str]] = {}
        self.point_counters: dict[tuple[int, int], dict[str, int]] = {}
        # How often the player stood on a tile, per map.
        self.visits: dict[tuple[int, int], dict[tuple[int, int], int]] = {}
        # Step when a map was first visited.
        self.first_visit: dict[tuple[int, int], int] = {}
        # Talks per map and label: {map key: {label: {"count", "last"}}}.
        self.talks: dict[tuple[int, int], dict[str, dict]] = {}
        # First-time scenes nobody started (a cutscene), per map: a person
        # talked to before one may have something new to say.
        self.scenes: dict[tuple[int, int], int] = {}
        # RunConfig.facts_not_verdicts (set by the runner, not saved): a
        # person is never "done"; talks are told with their step instead.
        self.facts = False
        # NPC names the game has shown the player, per map key and label
        # (RunConfig.npc_names; the flag is set by the runner, not saved).
        self.npc_names: dict[tuple[int, int], dict[str, str]] = {}
        self.npc_names_on = False
        # Steps to every seen tile that can be walked to, from the last
        # points() call.
        self.reach: dict[tuple[int, int], int] = {}
        self.names_rendered = 0
        # RunConfig.own_plan (set by the runner, not saved): people stay
        # listed where they were last seen, like doors and signs, until that
        # spot is on screen without them. {map key: {object id: [x, y]}}.
        self.remember_people = False
        # Where a text stopped a walk (Navigator.head_there), by map id: a
        # later walk goes round the spot if it can.
        self.text_spots: dict[str, list[list[int]]] = {}
        # RunConfig.own_plan: people are listed by their looks (PERSON_WORDS).
        self.person_words = False
        # RunConfig.own_plan: ledges are drawn, and jumped, their one way.
        self.ledges = False
        # RunConfig.own_plan: an unvisited Center, Mart or Gym door is told by
        # the sign on its building.
        self.building_signs = False
        self.people: dict[tuple[int, int], dict[str, list[int]]] = {}
        # Live NPC objects per map: {map key: {object id: label}}.
        self.npc_ids: dict[tuple[int, int], dict[str, str]] = {}
        # The door the player just came out of: source/dest maps and label.
        self.arrival: dict | None = None
        # The player's own last five map changes.
        self.trail: list[dict] = []
        # Checklist status per map: reads, entered doors, crossed edges,
        # reached regions and the last points snapshot for each map.
        self.reads: dict[tuple[int, int], dict[str, int]] = {}
        self.read_marks: dict[tuple[int, int], dict[str, dict]] = {}
        self.entered_doors: dict[tuple[int, int], dict[str, bool]] = {}
        # Arrivals per map, and the arrival on which new text was last read
        # there: a door can say its map has had nothing new for a while.
        self.map_arrivals: dict[tuple[int, int], int] = {}
        self.new_text_arrival: dict[tuple[int, int], int] = {}
        # Map changes since new text was last read, for back-and-forth trips.
        self.quiet_changes: list[dict] = []
        self.crossed_exits: dict[tuple[int, int], dict[str, bool]] = {}
        self.last_points: dict[tuple[int, int], list] = {}
        self.last: dict | None = None

    @staticmethod
    def key(state: dict) -> tuple[int, int]:
        return state["map_group"], state["map_num"]

    @staticmethod
    def mapdata(state: dict) -> dict | None:
        return MAPS.get((state["map_group"], state["map_num"]))

    def visible_tiles(self, state: dict) -> list[tuple[int, int]]:
        mapdata = self.mapdata(state)
        if mapdata is None:
            return []
        x0, y0 = state["x"] - WINDOW_LEFT, state["y"] - WINDOW_UP
        return [
            (x, y)
            for y in range(y0, y0 + WINDOW_HEIGHT)
            for x in range(x0, x0 + WINDOW_WIDTH)
            if 0 <= x < mapdata["width"] and 0 <= y < mapdata["height"]
        ]

    def update(self, state: dict, step: int | None = None) -> "WorldMemory":
        key = self.key(state)
        mapdata = self.mapdata(state)
        self.visited.add(key)
        if self.last is not None:
            self._note_walked(self.key(self.last), key)
        if step is not None and key not in self.first_visit:
            self.first_visit[key] = step
        tile = (state["x"], state["y"])
        last_tile = None
        if self.last is not None and self.key(self.last) == key:
            last_tile = (self.last["x"], self.last["y"])
        if tile != last_tile:
            counts = self.visits.setdefault(key, {})
            counts[tile] = counts.get(tile, 0) + 1
        if mapdata is None:
            self.last = state
            return self
        seen = self.seen.setdefault(key, set())
        objects = self.objects.setdefault(key, {})
        visible = self.visible_tiles(state)
        visible_set = set(visible)
        seen.update(visible)
        # Signs are static map data; NPCs come only from live object events.
        objects.clear()
        for tile in visible:
            if tile in mapdata["signs"]:
                objects[tile] = "sign"
        dynamic = {}
        live_ids = {}
        for obj in state.get("object_events", []):
            if obj["is_player"] or obj["invisible"]:
                continue
            if (obj["map_group"], obj["map_num"]) != key:
                continue
            tile = (obj["x"], obj["y"])
            if tile not in visible_set:
                continue
            object_id = str(obj.get("local_id") or obj.get("index"))
            dynamic[tile] = object_id
            self.sprites.setdefault(key, {})[object_id] = sprite_word(
                obj.get("graphics"), self.person_words)
            label = self._label(key, f"npc:{object_id}", "N")
            live_ids[object_id] = label
        people = self.people.setdefault(key, {})
        for object_id, spot in list(people.items()):
            if tuple(spot) in visible_set and object_id not in live_ids:
                del people[object_id]
        if self.remember_people:
            people.update({object_id: list(tile)
                           for tile, object_id in dynamic.items()})
        known = self.npc_ids.setdefault(key, {})
        for object_id in list(known):
            if object_id not in live_ids and object_id not in people:
                # The object is gone: retire its label with it.
                known.pop(object_id, None)
                labels = self.point_labels.get(key, {})
                labels.pop(f"npc:{object_id}", None)
        known.update(live_ids)
        self.dynamic[key] = dynamic
        self._update_edge_facts(state, mapdata, seen)
        self.last = state
        return self

    @staticmethod
    def _usable_edge(mapdata: dict, tile: tuple[int, int]) -> bool:
        x, y = tile
        if mapdata["collision"][y][x] == "1":
            return False
        return mapdata["terrain"][y][x] in WALKABLE

    def _update_edge_facts(self, state: dict, mapdata: dict,
                           seen: set[tuple[int, int]]) -> None:
        """Remember seen edges that cannot be crossed; drop the fact if usable."""
        key = self.key(state)
        facts = self.edge_facts.setdefault(key, {})
        for connection in mapdata["connections"]:
            tiles = self._connection_tiles(mapdata, connection)
            seen_tiles = [tile for tile in tiles if tile in seen]
            if not seen_tiles:
                continue
            word = DIRECTION_WORDS[connection["direction"]]
            if (key, connection["direction"]) in WATER_CONNECTIONS:
                facts[word] = "water"
            elif any(self._usable_edge(mapdata, tile) for tile in seen_tiles):
                facts.pop(word, None)
            elif len(seen_tiles) == len(tiles):
                # Blocked only once the whole edge has been seen.
                water = any(mapdata["terrain"][y][x] == "W"
                            for x, y in seen_tiles)
                facts[word] = "water" if water else "blocked"

    def _label(self, key: tuple[int, int], token: str, prefix: str) -> str:
        """Return a stable label for one point; assign it on first sight."""
        labels = self.point_labels.setdefault(key, {})
        if token not in labels:
            counters = self.point_counters.setdefault(key, {})
            number = counters.get(prefix, 0) + 1
            counters[prefix] = number
            labels[token] = f"{prefix}{number}"
        return labels[token]

    def _frontier_map(self, state: dict) -> dict[tuple[int, int], int]:
        """Path distance to every reachable seen tile that touches the unseen.
        ``self.reach`` keeps the distance to every reachable seen tile."""
        self.reach = {}
        key = self.key(state)
        mapdata = self.mapdata(state)
        if mapdata is None:
            return {}
        seen = self.seen.get(key, set())
        start = (state["x"], state["y"])
        if start not in seen:
            return {}
        # A person stands where the player cannot walk.
        people = set(self.dynamic.get(key, {}))
        distance = {start: 0}
        queue = deque([start])
        while queue:
            x, y = queue.popleft()
            for dx, dy in DIRS:
                nx, ny = x + dx, y + dy
                if (nx, ny) in distance or (nx, ny) not in seen:
                    continue
                if mapdata["terrain"][ny][nx] not in WALKABLE:
                    continue
                if (nx, ny) in people:
                    continue
                distance[(nx, ny)] = distance[(x, y)] + 1
                queue.append((nx, ny))
            for _, ledge, landing in (ledge_jumps(mapdata, (x, y))
                                      if self.ledges else ()):
                if (landing in distance or ledge not in seen
                        or landing not in seen or landing in people
                        or mapdata["terrain"][landing[1]][landing[0]]
                        not in WALKABLE):
                    continue
                distance[landing] = distance[(x, y)] + 1
                queue.append(landing)
        self.reach = distance
        frontier = {}
        for (x, y), steps in distance.items():
            if mapdata["terrain"][y][x] not in WALKABLE:
                continue
            for dx, dy in DIRS:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < mapdata["width"] and 0 <= ny < mapdata["height"]):
                    continue
                if (nx, ny) not in seen:
                    frontier[(x, y)] = steps
                    break
        return frontier

    @staticmethod
    def _region_word(tile: tuple[int, int],
                     start: tuple[int, int]) -> str:
        """Player-relative compass word for a frontier tile."""
        dx = tile[0] - start[0]
        dy = tile[1] - start[1]
        if abs(dx) > abs(dy):
            return "east" if dx > 0 else "west"
        if dy != 0:
            return "south" if dy > 0 else "north"
        return "east" if dx > 0 else "west"

    def points(self, state: dict) -> list[dict]:
        """Labelled points of interest: visible things and reachable regions.

        Listing only. Order is fixed (kind, then position), never by usefulness.
        """
        key = self.key(state)
        mapdata = self.mapdata(state)
        if mapdata is None:
            return []
        seen = self.seen.get(key, set())
        visible = set(self.visible_tiles(state))
        dynamic = self.dynamic.get(key, {})
        items: list[dict] = []

        # Unexplored regions, grouped by the direction of the unseen side.
        groups: dict[str, list] = {}
        frontier = self._frontier_map(state)
        for tile, steps in frontier.items():
            word = self._region_word(tile, (state["x"], state["y"]))
            entry = groups.setdefault(word, [[], steps])
            entry[0].append(list(tile))
            entry[1] = min(entry[1], steps)
        for word, (tiles, steps) in sorted(groups.items()):
            letter = DIRECTION_LETTERS[word]
            nearest = min(tiles, key=lambda tile: (frontier[tuple(tile)],
                                                   tile[1], tile[0]))
            items.append({"label": f"E{letter}", "kind": "region",
                          "tile": tuple(nearest), "frontier": tiles,
                          "text": f"unseen area {word}  {steps} tiles"})

        for connection in mapdata["connections"]:
            word = DIRECTION_WORDS[connection["direction"]]
            tiles = self._connection_tiles(mapdata, connection)
            seen_tiles = [tile for tile in tiles if tile in seen]
            if not seen_tiles:
                continue
            if (key, connection["direction"]) in WATER_CONNECTIONS:
                letter = DIRECTION_LETTERS[word]
                items.append({"label": letter, "kind": "edge", "tile": None,
                              "text": f"{word} edge: water (can't cross)"})
                continue
            if any(self._usable_edge(mapdata, tile) for tile in seen_tiles):
                letter = DIRECTION_LETTERS[word]
                target = connection["to"]
                label = (MAPS.get(target, {}).get("name")
                         if target in self.visited else None)
                text = f"exit {word}" + (f" -> {label}" if label else "")
                items.append({"label": f"X{letter}", "kind": "exit",
                              "direction": word, "tile": None, "text": text})
                continue
            if len(seen_tiles) < len(tiles):
                # Part of the edge is unseen: not known to be blocked.
                continue
            kind = self.edge_facts.get(key, {}).get(word, "blocked")
            letter = DIRECTION_LETTERS[word]
            items.append({"label": letter, "kind": "edge", "tile": None,
                          "text": f"{word} edge: {kind} (can't cross)"})

        # Doors and signs are static: once seen they stay listed, like the
        # map grid and the exits line. People move, so they need to be seen now.
        for warp in mapdata["warps"]:
            tile = (warp["x"], warp["y"])
            if tile not in seen:
                continue
            if warp_behavior(warp) not in WORKING_WARP_BEHAVIORS:
                continue
            label = door_label(mapdata, tile)
            self.point_labels.setdefault(key, {})[
                f"door:{tile[0]},{tile[1]}"] = label
            target = warp["to"]
            name = (MAPS.get(target, {}).get("name")
                    if target in self.visited else None)
            items.append({"label": label, "kind": "door", "tile": tile,
                          "text": f"door -> {name or 'unvisited exit'}"})

        shown = {tile: object_id for tile, object_id in dynamic.items()
                 if tile in visible}
        for object_id, spot in self.people.get(key, {}).items():
            if object_id not in shown.values():
                shown.setdefault(tuple(spot), object_id)
        for tile, object_id in sorted(shown.items()):
            label = (self.npc_ids.get(key, {}).get(object_id)
                     or self._label(key, f"npc:{object_id}", "N"))
            if object_id.isdigit():
                label = f"N{object_id}"
                self.npc_ids.setdefault(key, {})[object_id] = label
                self.point_labels.setdefault(key, {})[
                    f"npc:{object_id}"] = label
            items.append({"label": label, "kind": "npc", "tile": tile,
                          "text": "NPC", "object_id": object_id,
                          "looks": self.sprites.get(key, {}).get(
                              object_id, "person"),
                          **({} if tile in dynamic else {"off_screen": True})})

        sign_order = sorted(tuple(sign) for sign in mapdata["signs"])
        for tile in sign_order:
            if tile in seen:
                label = f"S{sign_order.index(tile) + 1}"
                self.point_labels.setdefault(key, {})[
                    f"sign:{tile[0]},{tile[1]}"] = label
                items.append({"label": label, "kind": "sign", "tile": tile,
                              "text": "sign"})
        items.sort(key=lambda item: (POINT_ORDER[item["kind"]],
                                     item.get("tile") or (0, 0)))
        self.last_points[key] = [dict(item) for item in items]
        return items

    @staticmethod
    def _snapshot(state: dict) -> str:
        items = sorted((slot["name"], slot["quantity"])
                       for slots in state.get("bag", {}).values()
                       for slot in slots if slot.get("quantity", 0) > 0)
        party = [(mon["name"], mon["hp"], mon["level"])
                 for mon in state.get("party", [])]
        return json.dumps({"flags": state.get("flags", {}), "items": items,
                           "party": party}, sort_keys=True)

    @staticmethod
    def _norm(text: str) -> str:
        return " ".join((text or "").split()).lower()

    def record_talk(self, state: dict, label: str, text: str,
                    step: int | None = None) -> None:
        """Remember one successful talk and compare it with the previous one."""
        key = self.key(state)
        item = self.talks.setdefault(key, {}).setdefault(
            label, {"count": 0, "last": "", "prev": "", "same2": False,
                    "snapshot": "", "nothing_new": False, "speaker": ""})
        previous = self._norm(item.get("last", ""))
        item["prev"] = item.get("last", "")
        item["same2"] = bool(previous) and previous == self._norm(text)
        item["nothing_new"] = (bool(item.get("snapshot"))
                               and item["snapshot"] == self._snapshot(state))
        item["count"] += 1
        if text:
            item["last"] = " ".join(text.split())
            match = re.match(r"\s*([A-Z][A-Za-z0-9 .'\-]{0,20}):", item["last"])
            if match:
                item["speaker"] = match.group(1).strip()
        item["snapshot"] = self._snapshot(state)
        item["scene"] = self.scenes.get(key, 0)
        if step is not None:
            item["step"] = step

    def note_scene(self, key: tuple[int, int]) -> None:
        self.scenes[key] = self.scenes.get(key, 0) + 1

    def talk_done(self, key: tuple[int, int], label: str) -> bool:
        """Talked to since the map's last new scene (qwen35_9b_v031_seed3:
        the balls, talked to before Oak's "Go on, choose!", stayed done)."""
        item = self.talks.get(key, {}).get(label) or {}
        if self.facts:
            return bool(item.get("count"))
        return bool(item.get("count")) and \
            int(item.get("scene", 0)) == self.scenes.get(key, 0)

    def talked_since(self, key: tuple[int, int], label: str,
                     step: int) -> bool:
        """Talked to after ``step`` (talks are credited at the start of the
        step after they end, so a talk at a target's set step is older)."""
        item = self.talks.get(key, {}).get(label) or {}
        return int(item.get("step", -1)) > step

    def talk_count(self, key: tuple[int, int], label: str) -> int:
        return int((self.talks.get(key, {}).get(label) or {}).get("count", 0))

    def same_reply(self, state: dict, label: str) -> bool:
        return bool((self.talks.get(self.key(state), {}).get(label)
                     or {}).get("same2", False))

    def nothing_new(self, state: dict, label: str) -> bool:
        return bool((self.talks.get(self.key(state), {}).get(label)
                     or {}).get("nothing_new", False))

    def record_read(self, state: dict, label: str, text: str = "") -> None:
        key = self.key(state)
        reads = self.reads.setdefault(key, {})
        reads[label] = reads.get(label, 0) + 1
        item = self.read_marks.setdefault(key, {}).setdefault(
            label, {"last": "", "same2": False, "snapshot": "",
                    "nothing_new": False})
        previous = self._norm(item.get("last", ""))
        item["same2"] = bool(previous) and previous == self._norm(text)
        item["nothing_new"] = (bool(item.get("snapshot"))
                               and item["snapshot"] == self._snapshot(state))
        item["last"] = " ".join((text or "").split())
        item["snapshot"] = self._snapshot(state)

    def read_same2(self, state: dict, label: str) -> bool:
        return bool((self.read_marks.get(self.key(state), {}).get(label)
                     or {}).get("same2", False))

    def read_nothing_new(self, state: dict, label: str) -> bool:
        return bool((self.read_marks.get(self.key(state), {}).get(label)
                     or {}).get("nothing_new", False))

    def read_count(self, state: dict, label: str) -> int:
        return int(self.reads.get(self.key(state), {}).get(label, 0))

    def read_count_key(self, key: tuple[int, int], label: str) -> int:
        return int(self.reads.get(key, {}).get(label, 0))

    def mark_entered(self, state: dict, label: str) -> None:
        self.entered_doors.setdefault(self.key(state), {})[label] = True

    def entered(self, state: dict, label: str) -> bool:
        return bool(self.entered_doors.get(self.key(state), {}).get(label))

    def entered_key(self, key: tuple[int, int], label: str) -> bool:
        return bool(self.entered_doors.get(key, {}).get(label))

    def mark_crossed(self, state: dict, label: str) -> None:
        self.crossed_exits.setdefault(self.key(state), {})[label] = True

    def crossed(self, state: dict, label: str) -> bool:
        return bool(self.crossed_exits.get(self.key(state), {}).get(label))

    def crossed_key(self, key: tuple[int, int], label: str) -> bool:
        return bool(self.crossed_exits.get(key, {}).get(label))

    def points_for_map(self, key: tuple[int, int]) -> list[dict]:
        return list(self.last_points.get(key, []))

    def warp_for(self, state: dict, label: str) -> dict | None:
        mapdata = self.mapdata(state)
        if mapdata is None:
            return None
        for warp in mapdata["warps"]:
            cached = self.point_labels.get(self.key(state), {})
            token = f"door:{warp['x']},{warp['y']}"
            if cached.get(token) == label:
                return warp
        return None

    def warp_destination_name(self, state: dict, label: str) -> str:
        warp = self.warp_for(state, label)
        if warp is None:
            return ""
        target = warp["to"]
        # Fog of war: a door names its destination only once that map has
        # been visited.
        if target in self.visited:
            return MAPS.get(target, {}).get("name", "")
        return ""

    def building_at(self, state: dict, label: str) -> str:
        """What the outside of a door's building says it is. Only seen doors
        have a label, so nothing off screen is told."""
        warp = self.warp_for(state, label) if self.building_signs else None
        return building_word(MAPS.get(warp["to"], {}).get("name", "")
                             if warp and warp["to"] else "")

    def warp_destination_key(self, state: dict, label: str):
        warp = self.warp_for(state, label)
        return warp["to"] if warp else None

    def npc_object(self, key: tuple[int, int], object_id: str) -> str | None:
        return self.npc_ids.get(key, {}).get(object_id)

    def npc_label_at(self, state: dict, tile: tuple[int, int]) -> str | None:
        for item in self.points(state):
            if item["kind"] == "npc" and item.get("tile") == tile:
                return item["label"]
        return None

    def talk_info(self, state: dict, label: str) -> dict:
        return (self.talks.get(self.key(state), {}).get(label)
                or {"count": 0, "last": ""})

    def note_npc_name(self, key: tuple[int, int], label: str,
                      name: str) -> None:
        """Remember a name the game itself showed for this person."""
        name = " ".join(str(name or "").split())
        if not name or not label:
            return
        self.npc_names.setdefault(tuple(key), {})[label] = name

    def npc_name(self, key: tuple[int, int], label: str) -> str:
        return self.npc_names.get(tuple(key), {}).get(label, "")

    def npc_name_for_map_name(self, map_name: str, label: str) -> str:
        if not map_name or not label:
            return ""
        for key, mapdata in MAPS.items():
            if mapdata.get("name") == map_name:
                name = self.npc_name(key, label)
                if name:
                    return name
        return ""

    def render_name(self, key: tuple[int, int], label: str) -> str:
        """The name annotation for a person on this map (counts a render)."""
        if not self.npc_names_on:
            return ""
        name = self.npc_name(key, label)
        if name:
            self.names_rendered += 1
        return name

    def render_name_for_map_name(self, map_name: str, label: str) -> str:
        if not self.npc_names_on:
            return ""
        name = self.npc_name_for_map_name(map_name, label)
        if name:
            self.names_rendered += 1
        return name

    def label_at(self, state: dict, tile: tuple[int, int]) -> str | None:
        for item in self.points(state):
            if item.get("tile") == tile:
                return item["label"]
        return None

    def point_lines(self, state: dict) -> list[str]:
        lines = []
        for item in self.points(state):
            line = f"{item['label']:<3} {item['text']}"
            tile = item.get("tile")
            if tile is not None and item["kind"] in ("door", "npc", "sign"):
                line += f"  ({tile[0]}, {tile[1]})"
            elif tile is not None and item["kind"] == "region":
                line += f"  ({tile[0]}, {tile[1]})"
            if item["kind"] == "npc":
                info = self.talk_info(state, item["label"])
                if info["count"]:
                    last = (info["last"][:60] + "..."
                            if len(info["last"]) > 60 else info["last"])
                    speaker = info.get("speaker") or ""
                    if speaker:
                        line += f"  {speaker} \u00b7"
                    line += f' talked {info["count"]}x \u00b7 last: "{last}"'
            lines.append(line)
        return lines

    def set_arrival(self, before: dict, after: dict, via: str,
                    step: int) -> None:
        """Remember the door/warp the player just used, both maps."""
        source_key = (before["map_group"], before["map_num"])
        dest_key = (after["map_group"], after["map_num"])
        dest_label = ""
        mapdata = MAPS.get(dest_key)
        if mapdata is not None:
            # The door the player came out of: a warp back to the source map,
            # the one under the player if there is one, else the nearest.
            here = (after["x"], after["y"])
            back = [(warp["x"], warp["y"]) for warp in mapdata["warps"]
                    if tuple(warp["to"]) == source_key]
            if back:
                tile = min(back, key=lambda t: abs(t[0] - here[0])
                           + abs(t[1] - here[1]))
                order = sorted((w["x"], w["y"]) for w in mapdata["warps"])
                dest_label = f"D{order.index(tile) + 1}"
        self.arrival = {"source_key": list(source_key),
                        "source_name": before["map_name"],
                        "dest_key": list(dest_key),
                        "dest_name": after["map_name"],
                        "via": via, "dest_label": dest_label,
                        "step": step}
        self.map_arrivals[dest_key] = self.map_arrivals.get(dest_key, 0) + 1
        self.arrival_steps[dest_key] = step
        self.trail.append({"from": before["map_name"],
                           "to": after["map_name"], "via": via,
                           "step": step})
        self.trail = self.trail[-5:]
        self.quiet_changes.append({"maps": sorted({before["map_name"],
                                                   after["map_name"]}),
                                   "from": before["map_name"],
                                   "to": after["map_name"], "step": step})

    def note_new_text(self, state: dict, step: int) -> None:
        key = self.key(state)
        self.last_new_text_step = step
        self.new_text_arrival[key] = self.map_arrivals.get(key, 0)
        self.quiet_changes = [change for change in self.quiet_changes
                              if change["step"] > step]

    def round_trip(self) -> dict | None:
        """The latest unbroken shuttle between two maps with no new text."""
        run = []
        for change in reversed(self.quiet_changes):
            if run and change["maps"] != run[0]["maps"]:
                break
            run.append(change)
        trips = len(run) // 2
        if trips < ROUND_TRIPS_SHOWN:
            return None
        first = run[-1]
        return {"from": first["from"], "to": first["to"], "trips": trips,
                "changes": len(run), "since": first["step"],
                "last": run[0]["step"]}

    def door_exhausted(self, state: dict, label: str, visits: int) -> int:
        """Quiet visits to the door's map when the door is exhausted: no new
        text there in the last ``visits`` visits and none anywhere since the
        last one. 0 when it is not exhausted. A door out to an outdoor map is
        never exhausted: that map still has unseen ground and edges."""
        warp = self.warp_for(state, label)
        if not warp:
            return 0
        dest = tuple(warp["to"])
        if MAPS.get(dest, {}).get("connections"):
            return 0
        quiet = self.quiet_visits(dest)
        if quiet < visits or dest not in self.arrival_steps:
            return 0
        if self.last_new_text_step > self.arrival_steps[dest]:
            return 0
        return quiet

    def quiet_visits(self, key: tuple[int, int]) -> int:
        """Arrivals at a map since new text was last read there."""
        return self.map_arrivals.get(key, 0) - self.new_text_arrival.get(key, 0)

    def arrival_for(self, state: dict) -> dict | None:
        if self.arrival is None:
            return None
        if tuple(self.arrival["dest_key"]) != self.key(state):
            return None
        return self.arrival

    def trail_line(self, state: dict) -> str:
        if not self.trail:
            return ""
        parts = [f"{item['from']} --{item['via'] or 'warp'}--> "
                 f"{item['to']}" for item in self.trail]
        current = MAPS.get(self.key(state), {}).get("name", state["map_name"])
        line = "Trail: " + " ".join(parts) + f" (now {current})"
        trip = self.round_trip()
        if trip:
            line += (f"\nBack and forth: {trip['from']} <-> {trip['to']} "
                     f"{trip['trips']} times since step {trip['since']}; "
                     "no new text read since then")
        return line

    @staticmethod
    def _ways(source: tuple[int, int], dest: tuple[int, int]) -> list[tuple]:
        """(label, door tile or None) of every way from ``source`` to ``dest``."""
        mapdata = MAPS.get(source)
        if mapdata is None:
            return []
        ways = [(f"X{DIRECTION_WORDS[connection['direction']][0].upper()}", None)
                for connection in mapdata["connections"]
                if tuple(connection["to"]) == dest]
        tiles = sorted((warp["x"], warp["y"]) for warp in mapdata["warps"]
                       if tuple(warp["to"]) == dest)
        return ways + [(door_label(mapdata, tile), tile) for tile in tiles]

    def _note_walked(self, source: tuple[int, int],
                     dest: tuple[int, int]) -> None:
        """Remember a map change, if a road or door joins the two maps: a
        blackout or a story warp is not a way the player can walk."""
        if source != dest and (self._ways(source, dest)
                               or self._ways(dest, source)):
            self.walked.add(tuple(sorted((source, dest))))

    def walked_lines(self, state: dict) -> list[str]:
        """The map joins the player has walked, one line per map, nearest map
        first. Only what was walked: never where to go, nor what is beyond."""
        links: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for one, two in sorted(self.walked):
            links.setdefault(one, []).append(two)
            links.setdefault(two, []).append(one)
        order = [self.key(state)]
        for key in order:
            order += [other for other in links.get(key, ()) if other not in order]
        order += [key for key in sorted(links) if key not in order]
        lines = []
        for key in order:
            parts = []
            for other in links.get(key, ()):
                # A room's door back outside is told on the outdoor map's line.
                if (MAPS[other]["connections"] and not MAPS[key]["connections"]
                        and self._ways(other, key)):
                    continue
                labels = [label for label, tile in self._ways(key, other)
                          if tile is None or tile in self.seen.get(key, ())]
                if labels:
                    parts.append(f"{'/'.join(labels)} -> {MAPS[other]['name']}")
            if parts:
                lines.append(f"{MAPS[key]['name']}: {', '.join(parts)}")
        return lines

    def edge_fact_lines(self, state: dict) -> list[str]:
        key = self.key(state)
        facts = self.edge_facts.get(key, {})
        return [f"{state['map_name']}: {word} edge {kind}"
                for word, kind in sorted(facts.items())]

    def is_seen(self, state: dict, x: int, y: int) -> bool:
        return (x, y) in self.seen.get(self.key(state), set())

    # -- serialisation (setup only) --------------------------------------

    @staticmethod
    def _key_text(key: tuple[int, int]) -> str:
        return f"{key[0]},{key[1]}"

    @staticmethod
    def _key_tuple(text: str) -> tuple[int, int]:
        group, number = text.split(",", 1)
        return int(group), int(number)

    @staticmethod
    def _tile_text(tile: tuple[int, int]) -> str:
        return f"{tile[0]},{tile[1]}"

    @staticmethod
    def _tile_tuple(text: str) -> tuple[int, int]:
        x, y = text.split(",", 1)
        return int(x), int(y)

    def to_dict(self) -> dict:
        return {
            "seen": {self._key_text(key): sorted(self._tile_text(tile) for tile in tiles)
                     for key, tiles in self.seen.items()},
            "objects": {self._key_text(key): {self._tile_text(tile): kind
                                              for tile, kind in values.items()}
                        for key, values in self.objects.items()},
            "dynamic": {self._key_text(key): {self._tile_text(tile): kind
                                              for tile, kind in values.items()}
                        for key, values in self.dynamic.items()},
            "visited": [list(key) for key in sorted(self.visited)],
            "walked": [[list(key) for key in pair]
                       for pair in sorted(self.walked)],
            "sprites": {self._key_text(key): dict(values)
                        for key, values in self.sprites.items()},
            "last_new_text_step": self.last_new_text_step,
            "arrival_steps": {self._key_text(key): value
                              for key, value in self.arrival_steps.items()},
            "edge_facts": {
                self._key_text(key): dict(values)
                for key, values in self.edge_facts.items()},
            "point_labels": {
                self._key_text(key): dict(values)
                for key, values in self.point_labels.items()},
            "point_counters": {
                self._key_text(key): dict(values)
                for key, values in self.point_counters.items()},
            "visits": {
                self._key_text(key): {self._tile_text(tile): count
                                      for tile, count in values.items()}
                for key, values in self.visits.items()},
            "first_visit": {self._key_text(key): step
                            for key, step in self.first_visit.items()},
            "talks": {self._key_text(key): values
                      for key, values in self.talks.items()},
            **({"npc_names": {self._key_text(key): dict(values)
                              for key, values in self.npc_names.items()}}
               if self.npc_names_on else {}),
            "scenes": {self._key_text(key): count
                       for key, count in self.scenes.items()},
            **({"text_spots": self.text_spots,
                "people": {self._key_text(key): dict(values)
                           for key, values in self.people.items()}}
               if self.remember_people else {}),
            "npc_ids": {self._key_text(key): dict(values)
                        for key, values in self.npc_ids.items()},
            "arrival": self.arrival,
            "trail": list(self.trail),
            "map_arrivals": {self._key_text(key): count
                             for key, count in self.map_arrivals.items()},
            "new_text_arrival": {self._key_text(key): count
                                 for key, count in self.new_text_arrival.items()},
            "quiet_changes": list(self.quiet_changes),
            "reads": {self._key_text(key): values
                      for key, values in self.reads.items()},
            "read_marks": {self._key_text(key): values
                           for key, values in self.read_marks.items()},
            "entered_doors": {self._key_text(key): values
                              for key, values in self.entered_doors.items()},
            "crossed_exits": {self._key_text(key): values
                              for key, values in self.crossed_exits.items()},
            "last_points": {self._key_text(key): values
                            for key, values in self.last_points.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "WorldMemory":
        world = cls()
        world.seen = {
            cls._key_tuple(key): {cls._tile_tuple(tile) for tile in tiles}
            for key, tiles in data.get("seen", {}).items()}
        world.objects = {
            cls._key_tuple(key): {cls._tile_tuple(tile): kind
                                  for tile, kind in values.items()}
            for key, values in data.get("objects", {}).items()}
        world.dynamic = {
            cls._key_tuple(key): {cls._tile_tuple(tile): kind
                                  for tile, kind in values.items()}
            for key, values in data.get("dynamic", {}).items()}
        world.visited = {tuple(key) for key in data.get("visited", [])}
        world.sprites = {cls._key_tuple(key): dict(values)
                         for key, values in data.get("sprites", {}).items()}
        world.last_new_text_step = int(data.get("last_new_text_step", -1))
        world.arrival_steps = {cls._key_tuple(key): int(value) for key, value
                               in data.get("arrival_steps", {}).items()}
        world.edge_facts = {
            cls._key_tuple(key): dict(values)
            for key, values in data.get("edge_facts", {}).items()}
        world.point_labels = {
            cls._key_tuple(key): dict(values)
            for key, values in data.get("point_labels", {}).items()}
        world.point_counters = {
            cls._key_tuple(key): dict(values)
            for key, values in data.get("point_counters", {}).items()}
        world.visits = {
            cls._key_tuple(key): {cls._tile_tuple(tile): int(count)
                                  for tile, count in values.items()}
            for key, values in data.get("visits", {}).items()}
        world.first_visit = {
            cls._key_tuple(key): int(step)
            for key, step in data.get("first_visit", {}).items()}
        world.talks = {
            cls._key_tuple(key): {
                label: {"count": int(value.get("count", 0)),
                        "last": str(value.get("last", "")),
                        "prev": str(value.get("prev", "")),
                        "same2": bool(value.get("same2", False)),
                        "snapshot": str(value.get("snapshot", "")),
                        "nothing_new": bool(value.get("nothing_new", False)),
                        "speaker": str(value.get("speaker", "")),
                        "scene": int(value.get("scene", 0)),
                        **({"step": int(value["step"])}
                           if value.get("step") is not None else {})}
                for label, value in values.items()}
            for key, values in data.get("talks", {}).items()}
        world.npc_names = {
            cls._key_tuple(key): {label: str(name)
                                  for label, name in values.items()}
            for key, values in data.get("npc_names", {}).items()}
        world.scenes = {cls._key_tuple(key): int(count)
                        for key, count in data.get("scenes", {}).items()}
        world.people = {cls._key_tuple(key): dict(values)
                        for key, values in data.get("people", {}).items()}
        world.text_spots = dict(data.get("text_spots", {}))
        world.npc_ids = {cls._key_tuple(key): dict(values)
                         for key, values in data.get("npc_ids", {}).items()}
        world.arrival = data.get("arrival")
        world.trail = list(data.get("trail", []))
        world.map_arrivals = {cls._key_tuple(key): int(count) for key, count
                              in data.get("map_arrivals", {}).items()}
        world.new_text_arrival = {cls._key_tuple(key): int(count) for key, count
                                  in data.get("new_text_arrival", {}).items()}
        world.quiet_changes = list(data.get("quiet_changes", []))
        world.reads = {cls._key_tuple(key): {label: int(count)
                                             for label, count in values.items()}
                       for key, values in data.get("reads", {}).items()}
        world.read_marks = {cls._key_tuple(key): dict(values)
                            for key, values in data.get("read_marks", {}).items()}
        world.entered_doors = {
            cls._key_tuple(key): {label: bool(value)
                                  for label, value in values.items()}
            for key, values in data.get("entered_doors", {}).items()}
        world.crossed_exits = {
            cls._key_tuple(key): {label: bool(value)
                                  for label, value in values.items()}
            for key, values in data.get("crossed_exits", {}).items()}
        world.last_points = {
            cls._key_tuple(key): list(values)
            for key, values in data.get("last_points", {}).items()}
        if "walked" in data:
            world.walked = {tuple(tuple(key) for key in pair)
                            for pair in data["walked"]}
        else:
            # Saved before this was kept: the doors entered and edges crossed.
            for source in world.visited:
                used = {*world.entered_doors.get(source, ()),
                        *world.crossed_exits.get(source, ())}
                for dest in world.visited:
                    if any(label in used for label, _ in world._ways(source, dest)):
                        world._note_walked(source, dest)
        return world

    def percent(self, state: dict) -> float:
        mapdata = self.mapdata(state)
        if mapdata is None:
            return 0.0
        return 100.0 * len(self.seen.get(self.key(state), set())) / (
            mapdata["width"] * mapdata["height"])

    def _connection_tiles(self, mapdata: dict, connection: dict) -> list[tuple[int, int]]:
        direction = connection["direction"]
        offset = connection["offset"]
        target = MAPS.get(connection["to"])
        if direction in ("up", "down"):
            low, high = 0, mapdata["width"]
            if target:
                low = max(low, offset)
                high = min(high, offset + target["width"])
            edge = 0 if direction == "up" else mapdata["height"] - 1
            return [(x, edge) for x in range(low, high)]
        low, high = 0, mapdata["height"]
        if target:
            low = max(low, offset)
            high = min(high, offset + target["height"])
        edge = 0 if direction == "left" else mapdata["width"] - 1
        return [(edge, y) for y in range(low, high)]

    def exits_seen(self, state: dict) -> list[str]:
        key = self.key(state)
        mapdata = self.mapdata(state)
        if mapdata is None:
            return []
        seen = self.seen.get(key, set())
        exits = []
        for warp in mapdata["warps"]:
            tile = (warp["x"], warp["y"])
            if tile not in seen:
                continue
            if warp_behavior(warp) not in WORKING_WARP_BEHAVIORS:
                continue  # a fake door: not an exit, and not in CHECKLIST
            target = warp["to"]
            label = MAPS.get(target, {}).get("name") if target in self.visited else "unvisited exit"
            # The CHECKLIST label, so the map and CHECKLIST name a door alike.
            exits.append(f"{door_label(mapdata, tile)} {tile} -> {label}")
        for connection in mapdata["connections"]:
            tiles = self._connection_tiles(mapdata, connection)
            seen_tiles = [tile for tile in tiles if tile in seen]
            if not seen_tiles:
                continue
            word = DIRECTION_WORDS[connection["direction"]]
            if (key, connection["direction"]) in WATER_CONNECTIONS:
                exits.append(f"{word} edge: water (can't cross)")
                continue
            if any(self._usable_edge(mapdata, tile) for tile in seen_tiles):
                target = connection["to"]
                label = (MAPS.get(target, {}).get("name")
                         if target in self.visited else "unvisited exit")
                exits.append(f"{connection['direction']} -> {label}")
                continue
            if len(seen_tiles) < len(tiles):
                # Part of the edge is unseen: not known to be blocked.
                continue
            kind = self.edge_facts.get(key, {}).get(word, "blocked")
            exits.append(f"{word} edge: {kind} (can't cross)")
        # Every map border with unseen tiles, connected or not, so a missing
        # direction is never read as a wall. Says nothing of what is there.
        # Outdoor maps only: a room's walls are its edges (v029: Rival's house
        # was listed with "south edge: not seen yet").
        described = {line.split()[0] for line in exits}
        for direction, word in (DIRECTION_WORDS.items()
                                if mapdata["connections"] else ()):
            if word in described or direction in described:
                continue
            border = self._connection_tiles(
                mapdata, {"direction": direction, "offset": 0, "to": None})
            if any(tile not in seen for tile in border):
                exits.append(f"{word} edge: not seen yet")
        return exits

    def frontier(self, state: dict, limit: int = 5) -> list[tuple[int, int, int]]:
        key = self.key(state)
        mapdata = self.mapdata(state)
        if mapdata is None:
            return []
        seen = self.seen.get(key, set())
        start = (state["x"], state["y"])
        if start not in seen:
            return []
        distance = {start: 0}
        queue = deque([start])
        while queue:
            x, y = queue.popleft()
            for dx, dy in DIRS:
                nx, ny = x + dx, y + dy
                if (nx, ny) in distance or (nx, ny) not in seen:
                    continue
                if mapdata["terrain"][ny][nx] not in WALKABLE:
                    continue
                distance[(nx, ny)] = distance[(x, y)] + 1
                queue.append((nx, ny))
        candidates = []
        for (x, y), steps in distance.items():
            if mapdata["terrain"][y][x] not in WALKABLE:
                continue
            for dx, dy in DIRS:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < mapdata["width"] and 0 <= ny < mapdata["height"]):
                    continue
                if (nx, ny) not in seen:
                    candidates.append((steps, x, y))
                    break
        candidates.sort()
        return [(x, y, steps) for steps, x, y in candidates[:limit]]

    def render(self, state: dict) -> str:
        key = self.key(state)
        mapdata = self.mapdata(state)
        if mapdata is None:
            return f"{state['map_name']}: no map data"
        seen = self.seen.get(key, set())
        objects = self.objects.get(key, {})
        dynamic = self.dynamic.get(key, {})
        visits = self.visits.get(key, {})
        ledges = {(x, y): LEDGE_CHARS[direction]
                  for x, y, direction in mapdata.get("ledges", ())
                  } if self.ledges else {}
        x0, y0 = state["x"] - WINDOW_LEFT, state["y"] - WINDOW_UP
        xs = list(range(x0, x0 + WINDOW_WIDTH))
        lines = [
            f"map {mapdata['name']} pos ({state['x']}, {state['y']}) "
            f"seen {self.percent(state):.0f}%",
            "     " + " ".join(f"{x % 10}" for x in xs),
        ]
        for y in range(y0, y0 + WINDOW_HEIGHT):
            chars = []
            for x in xs:
                if (x, y) == (state["x"], state["y"]):
                    char = "P"
                elif not (0 <= x < mapdata["width"] and 0 <= y < mapdata["height"]):
                    char = "?"
                elif (x, y) not in seen:
                    char = "?"
                elif visits.get((x, y), 0) >= 3:
                    char = "*"
                elif (x, y) in dynamic:
                    char = "N"
                elif (x, y) in objects:
                    char = "N" if objects[(x, y)] == "npc" else "S"
                elif (x, y) in ledges:
                    char = ledges[(x, y)]
                else:
                    char = mapdata["terrain"][y][x]
                chars.append(char)
            lines.append(f"{y:4d} " + " ".join(chars))
        lines.append("P you  . walk  # block  G grass  W water  I ice  "
                     "D door/warp  N npc  S sign  * stood 3+  ? unseen"
                     + ("  v ^ < > ledge, jumped only that way"
                        if self.ledges else ""))
        exits = self.exits_seen(state)
        lines.append("exits: " + ("; ".join(exits) if exits else "none seen"))
        return "\n".join(lines)
