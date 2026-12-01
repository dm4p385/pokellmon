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
WALKABLE = {".", "G", "D", "I"}
DIRECTION_WORDS = {"up": "north", "down": "south",
                   "left": "west", "right": "east"}
DIRECTION_LETTERS = {"north": "N", "south": "S", "east": "E", "west": "W"}
POINT_ORDER = {"region": 0, "exit": 1, "edge": 2, "door": 3, "npc": 4,
               "sign": 5}
# Metatile behaviours that actually fire a warp: doors, stairs and mats.
WORKING_WARP_BEHAVIORS = {0x61, 0x62, 0x63, 0x64, 0x65, 0x69, 0x6A, 0x6B,
                          0x6C, 0x6D, 0x6E, 0x6F, 0x70}


def warp_behavior(warp: dict) -> int:
    value = warp.get("behavior", 0)
    if isinstance(value, str):
        try:
            return int(value, 0)
        except ValueError:
            return 0
    return int(value or 0)


class WorldMemory:
    def __init__(self) -> None:
        self.seen: dict[tuple[int, int], set[tuple[int, int]]] = {}
        self.objects: dict[tuple[int, int], dict[tuple[int, int], str]] = {}
        self.dynamic: dict[tuple[int, int], dict[tuple[int, int], str]] = {}
        self.visited: set[tuple[int, int]] = set()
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
        self.crossed_exits: dict[tuple[int, int], dict[str, bool]] = {}
        self.reached_regions: dict[tuple[int, int], dict[str, bool]] = {}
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
            label = self._label(key, f"npc:{object_id}", "N")
            live_ids[object_id] = label
        known = self.npc_ids.setdefault(key, {})
        for object_id in list(known):
            if object_id not in live_ids:
                # The object is gone: retire its label with it.
                known.pop(object_id, None)
                labels = self.point_labels.get(key, {})
                labels.pop(f"npc:{object_id}", None)
        known.update(live_ids)
        self.dynamic[key] = dynamic
        self._update_edge_facts(state, mapdata, seen)
        reached = self.reached_regions.setdefault(key, {})
        for item in self.last_points.get(key, []):
            if item.get("kind") != "region":
                continue
            if [state["x"], state["y"]] in item.get("frontier", []):
                reached[item["label"]] = True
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
            else:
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
        """Path distance to every reachable seen tile that touches the unseen."""
        key = self.key(state)
        mapdata = self.mapdata(state)
        if mapdata is None:
            return {}
        seen = self.seen.get(key, set())
        start = (state["x"], state["y"])
        if start not in seen:
            return {}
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
        objects = self.objects.get(key, {})
        dynamic = self.dynamic.get(key, {})
        items: list[dict] = []

        # Unexplored regions, grouped by the direction of the unseen side.
        groups: dict[str, list] = {}
        for tile, steps in self._frontier_map(state).items():
            word = self._region_word(tile, (state["x"], state["y"]))
            entry = groups.setdefault(word, [[], steps])
            entry[0].append(list(tile))
            entry[1] = min(entry[1], steps)
        for word, (tiles, steps) in sorted(groups.items()):
            letter = DIRECTION_LETTERS[word]
            nearest = min(tiles, key=lambda tile: (abs(tile[0] - state["x"])
                                                   + abs(tile[1] - state["y"])))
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
            kind = self.edge_facts.get(key, {}).get(word, "blocked")
            letter = DIRECTION_LETTERS[word]
            items.append({"label": letter, "kind": "edge", "tile": None,
                          "text": f"{word} edge: {kind} (can't cross)"})

        for warp in mapdata["warps"]:
            tile = (warp["x"], warp["y"])
            if tile not in seen or tile not in visible:
                continue
            if warp_behavior(warp) not in WORKING_WARP_BEHAVIORS:
                continue
            door_order = sorted((w["x"], w["y"]) for w in mapdata["warps"])
            number = door_order.index(tile) + 1
            label = f"D{number}"
            self.point_labels.setdefault(key, {})[
                f"door:{tile[0]},{tile[1]}"] = label
            target = warp["to"]
            name = (MAPS.get(target, {}).get("name")
                    if target in self.visited else None)
            items.append({"label": label, "kind": "door", "tile": tile,
                          "text": f"door -> {name or 'unvisited exit'}"})

        for tile, object_id in sorted(dynamic.items()):
            if tile not in visible:
                continue
            label = (self.npc_ids.get(key, {}).get(object_id)
                     or self._label(key, f"npc:{object_id}", "N"))
            if object_id.isdigit():
                label = f"N{object_id}"
                self.npc_ids.setdefault(key, {})[object_id] = label
                self.point_labels.setdefault(key, {})[
                    f"npc:{object_id}"] = label
            items.append({"label": label, "kind": "npc", "tile": tile,
                          "text": "NPC", "object_id": object_id})

        for tile, kind in sorted(objects.items()):
            if tile not in visible:
                continue
            if kind == "sign":
                sign_order = sorted(tuple(sign) for sign in mapdata["signs"])
                number = sign_order.index(tile) + 1 if tile in sign_order else 1
                label = f"S{number}"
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

    def record_talk(self, state: dict, label: str, text: str) -> None:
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
            item["last"] = " ".join(text.split())[:120]
            match = re.match(r"\s*([A-Z][A-Za-z0-9 .'\-]{0,20}):", item["last"])
            if match:
                item["speaker"] = match.group(1).strip()
        item["snapshot"] = self._snapshot(state)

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
        item["last"] = " ".join((text or "").split())[:120]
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

    def reached(self, state: dict, label: str) -> bool:
        return bool(self.reached_regions.get(self.key(state), {}).get(label))

    def reached_key(self, key: tuple[int, int], label: str) -> bool:
        return bool(self.reached_regions.get(key, {}).get(label))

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
        if target in self.visited or target in MAPS:
            return MAPS.get(target, {}).get("name", "")
        return ""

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
        if after["map_name"] and mapdata is not None:
            for warp in mapdata["warps"]:
                order = sorted((w["x"], w["y"]) for w in mapdata["warps"])
                tile = (warp["x"], warp["y"])
                label = f"D{order.index(tile) + 1}"
                if via and label == via:
                    dest_label = label
                    break
                if warp["to"] == source_key:
                    dest_label = label
                    break
        self.arrival = {"source_key": list(source_key),
                        "source_name": before["map_name"],
                        "dest_key": list(dest_key),
                        "dest_name": after["map_name"],
                        "via": via, "dest_label": dest_label,
                        "step": step}
        self.trail.append({"from": before["map_name"],
                           "to": after["map_name"], "via": via,
                           "step": step})
        self.trail = self.trail[-5:]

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
        return "Trail: " + " ".join(parts) + f" (now {current})"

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
            "npc_ids": {self._key_text(key): dict(values)
                        for key, values in self.npc_ids.items()},
            "arrival": self.arrival,
            "trail": list(self.trail),
            "reads": {self._key_text(key): values
                      for key, values in self.reads.items()},
            "read_marks": {self._key_text(key): values
                           for key, values in self.read_marks.items()},
            "entered_doors": {self._key_text(key): values
                              for key, values in self.entered_doors.items()},
            "crossed_exits": {self._key_text(key): values
                              for key, values in self.crossed_exits.items()},
            "reached_regions": {self._key_text(key): values
                                for key, values in self.reached_regions.items()},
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
                        "speaker": str(value.get("speaker", ""))}
                for label, value in values.items()}
            for key, values in data.get("talks", {}).items()}
        world.npc_ids = {cls._key_tuple(key): dict(values)
                         for key, values in data.get("npc_ids", {}).items()}
        world.arrival = data.get("arrival")
        world.trail = list(data.get("trail", []))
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
        world.reached_regions = {
            cls._key_tuple(key): {label: bool(value)
                                  for label, value in values.items()}
            for key, values in data.get("reached_regions", {}).items()}
        world.last_points = {
            cls._key_tuple(key): list(values)
            for key, values in data.get("last_points", {}).items()}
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
            target = warp["to"]
            label = MAPS.get(target, {}).get("name") if target in self.visited else "unvisited exit"
            exits.append(f"warp {tile} -> {label}")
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
            kind = self.edge_facts.get(key, {}).get(word, "blocked")
            exits.append(f"{word} edge: {kind} (can't cross)")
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
                else:
                    char = mapdata["terrain"][y][x]
                chars.append(char)
            lines.append(f"{y:4d} " + " ".join(chars))
        lines.append("P you  . walk  # block  G grass  W water  I ice  "
                     "D door/warp  N npc  S sign  * stood 3+  ? unseen")
        exits = self.exits_seen(state)
        lines.append("exits: " + ("; ".join(exits) if exits else "none seen"))
        return "\n".join(lines)
