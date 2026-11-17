"""Fog-of-war world memory for the early FireRed maps.

Only tiles that have been inside the player's 15x10 screen window are known.
The renderer shows that window, with `?` for unseen or out-of-map tiles.
"""

from __future__ import annotations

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


class WorldMemory:
    def __init__(self) -> None:
        self.seen: dict[tuple[int, int], set[tuple[int, int]]] = {}
        self.objects: dict[tuple[int, int], dict[tuple[int, int], str]] = {}
        self.dynamic: dict[tuple[int, int], dict[tuple[int, int], str]] = {}
        self.visited: set[tuple[int, int]] = set()
        # Seen map-edge facts: {map key: {"south": "water", ...}}.
        self.edge_facts: dict[tuple[int, int], dict[str, str]] = {}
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

    def update(self, state: dict) -> "WorldMemory":
        key = self.key(state)
        mapdata = self.mapdata(state)
        self.visited.add(key)
        if mapdata is None:
            self.last = state
            return self
        seen = self.seen.setdefault(key, set())
        objects = self.objects.setdefault(key, {})
        visible = self.visible_tiles(state)
        visible_set = set(visible)
        seen.update(visible)
        for tile in visible:
            if tile in mapdata["objects"]:
                objects[tile] = "npc"
            if tile in mapdata["signs"]:
                objects[tile] = "sign"
        dynamic = {}
        for obj in state.get("object_events", []):
            if obj["is_player"] or obj["invisible"]:
                continue
            if (obj["map_group"], obj["map_num"]) != key:
                continue
            tile = (obj["x"], obj["y"])
            if tile in visible_set:
                dynamic[tile] = "npc"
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
            else:
                water = any(mapdata["terrain"][y][x] == "W"
                            for x, y in seen_tiles)
                facts[word] = "water" if water else "blocked"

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
                elif (x, y) in dynamic:
                    char = "N"
                elif (x, y) in objects:
                    char = "N" if objects[(x, y)] == "npc" else "S"
                else:
                    char = mapdata["terrain"][y][x]
                chars.append(char)
            lines.append(f"{y:4d} " + " ".join(chars))
        lines.append("P you  . walk  # block  G grass  W water  I ice  "
                     "D door/warp  N npc  S sign  ? unseen")
        exits = self.exits_seen(state)
        lines.append("exits: " + ("; ".join(exits) if exits else "none seen"))
        frontier = self.frontier(state)
        if frontier:
            lines.append("frontier: " + "; ".join(
                f"({x},{y}) {steps} steps" for x, y, steps in frontier))
        else:
            lines.append("frontier: none")
        return "\n".join(lines)
