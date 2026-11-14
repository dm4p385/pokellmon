"""Map navigation for the early FireRed maps.

The map table is generated from pret JSON and map.bin by spike/gen_maps.py.
Coordinates are the same x/y used by read_state().
"""

from __future__ import annotations

from collections import deque

from .emu import Emu
from .maps import MAPS, resolve
from .state import read_state
from .tools import Tools

DIRS = {
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}


class Navigator:
    def __init__(self, emu: Emu) -> None:
        self.emu = emu
        self.tools = Tools(emu)

    def _state(self) -> dict:
        return read_state(self.emu)

    def _map(self, state: dict) -> dict | None:
        return MAPS.get((state["map_group"], state["map_num"]))

    def _dynamic_objects(self, state: dict) -> set[tuple[int, int]]:
        # After the starter, the sign lady stands at (12, 2) in Pallet Town.
        if (state["map_group"], state["map_num"]) == (3, 0) and state["flags"]["starter"]:
            return {(12, 2)}
        return set()

    def _blocked(self, mapdata: dict, x: int, y: int, target: tuple[int, int],
                 warps: set[tuple[int, int]], extra: set[tuple[int, int]]) -> bool:
        if not (0 <= x < mapdata["width"] and 0 <= y < mapdata["height"]):
            return True
        if mapdata["collision"][y][x] == "1" and (x, y) != target:
            return True
        if (x, y) in mapdata["objects"] or (x, y) in extra:
            return True
        if (x, y) in warps and (x, y) != target:
            return True
        return False

    def _path(self, mapdata: dict, start: tuple[int, int], target: tuple[int, int],
              extra: set[tuple[int, int]]) -> list[str] | None:
        if target == start:
            return []
        warps = {(warp["x"], warp["y"]) for warp in mapdata["warps"]}
        queue = deque([(start, [])])
        seen = {start}
        while queue:
            (x, y), path = queue.popleft()
            for direction, (dx, dy) in DIRS.items():
                nx, ny = x + dx, y + dy
                if (nx, ny) in seen:
                    continue
                if self._blocked(mapdata, nx, ny, target, warps, extra):
                    continue
                next_path = path + [direction]
                if (nx, ny) == target:
                    return next_path
                seen.add((nx, ny))
                queue.append(((nx, ny), next_path))
        return None

    def _clear_battle(self) -> str:
        """Run from a wild battle, advancing text until free movement."""
        for _ in range(30):
            state = self._state()
            if not state["in_battle"]:
                return "ok"
            if state["situation"] == "choice":
                return "error: battle choice prompt"
            if state["situation"] == "battle_menu":
                result = self.tools.run()
                if result.startswith("error:"):
                    return result
                continue
            self.emu.press("a")
            self.emu.step(90)
        return "error: battle did not end"

    def _step(self, direction: str) -> str:
        before = self._state()
        if before["in_battle"]:
            result = self._clear_battle()
            if not result.startswith("ok"):
                return result
            before = self._state()
        if before["situation"] == "dialogue":
            for _ in range(12):
                self.emu.press("a")
                self.emu.step(90)
                before = self._state()
                if before["in_battle"]:
                    return "battle"
                if before["situation"] != "dialogue":
                    break
            if before["situation"] == "choice":
                return "choice"
        before_map = (before["map_group"], before["map_num"])
        before_pos = (before["x"], before["y"])
        self.emu.hold(direction)
        self.emu.step(16)
        self.emu.release(direction)
        self.emu.step(20)
        after = self._state()
        if after["in_battle"]:
            moved = (after["x"], after["y"]) != before_pos
            cleared = self._clear_battle()
            if not cleared.startswith("ok"):
                return cleared
            return "ok" if moved else "battle"
        if (after["map_group"], after["map_num"]) != before_map:
            return "map"
        if (after["x"], after["y"]) == before_pos:
            return "blocked"
        if after["situation"] == "dialogue":
            for _ in range(12):
                self.emu.press("a")
                self.emu.step(90)
                after = self._state()
                if after["in_battle"]:
                    return "battle"
                if (after["map_group"], after["map_num"]) != before_map:
                    return "map"
                if after["situation"] != "dialogue":
                    break
            if after["situation"] == "choice":
                return "choice"
        if after["situation"] == "choice":
            return "choice"
        return "ok"

    def _walk_path(self, path: list[str], allow_map: tuple[int, int] | None = None) -> str:
        for direction in path:
            result = None
            for _ in range(4):
                result = self._step(direction)
                if result == "ok":
                    break
                if result.startswith("error:"):
                    return result
                if result == "choice":
                    return "error: a choice prompt interrupted movement"
                if result == "battle":
                    continue
                self.emu.step(20)
            if result == "ok":
                continue
            if result == "map":
                state = self._state()
                if allow_map and (state["map_group"], state["map_num"]) == allow_map:
                    return "ok"
                return f"error: left the map while walking ({state['map_name']})"
            return f"error: movement blocked at ({self._state()['x']}, {self._state()['y']})"
        return "ok"

    def _walk_to_tile(self, mapdata: dict, target: tuple[int, int],
                      extra: set[tuple[int, int]]) -> str:
        for _ in range(8):
            state = self._state()
            if (state["x"], state["y"]) == target:
                return "ok"
            path = self._path(mapdata, (state["x"], state["y"]), target, extra)
            if path is None:
                return f"error: no path from ({state['x']}, {state['y']}) to {target}"
            result = self._walk_path(path)
            if result.startswith("ok"):
                continue
            if result.startswith("error: movement blocked"):
                continue
            return result
        state = self._state()
        return f"error: could not reach ({target[0]}, {target[1]}) from ({state['x']}, {state['y']})"

    def walk_to(self, x: int, y: int) -> str:
        state = self._state()
        mapdata = self._map(state)
        if mapdata is None:
            return f"error: no map data for {state['map_name']}"
        if not (0 <= x < mapdata["width"] and 0 <= y < mapdata["height"]):
            return f"error: target ({x}, {y}) is outside the map"
        if (x, y) in mapdata["objects"]:
            return f"error: target ({x}, {y}) is occupied"
        if mapdata["collision"][y][x] == "1":
            return f"error: target ({x}, {y}) is blocked"
        extra = self._dynamic_objects(state)
        result = self._walk_to_tile(mapdata, (x, y), extra)
        if result.startswith("ok"):
            return f"ok: reached ({x}, {y})"
        return result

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

    def _hold_until_warp(self, direction: str, target: tuple[int, int],
                         source: tuple[int, int], frames: int = 150) -> str:
        """Hold a direction until the map changes or the hold runs out."""
        self.emu.hold(direction)
        try:
            for _ in range(frames):
                self.emu.step(1)
                state = self._state()
                current = (state["map_group"], state["map_num"])
                if current == target:
                    return "ok"
                if current != source:
                    return "other"
                if state["in_battle"]:
                    return "error: a wild battle interrupted the warp"
                if state["situation"] == "choice":
                    return "error: a choice prompt interrupted the warp"
            return "no"
        finally:
            self.emu.release(direction)

    def _try_warp(self, warp: dict, target: tuple[int, int]) -> str | None:
        state = self._state()
        mapdata = self._map(state)
        if mapdata is None:
            return None
        extra = self._dynamic_objects(state)
        path = self._path(mapdata, (state["x"], state["y"]), (warp["x"], warp["y"]), extra)
        if path is None:
            return None
        source = (state["map_group"], state["map_num"])

        # Phase 1: stop next to the warp and hold outward. This is the door
        # path; a normal 16-frame step onto a door tile can stall on its script.
        approach = path[:-1] if path else []
        result = self._walk_path(approach, allow_map=target)
        if not result.startswith("ok"):
            if result.startswith("error: left"):
                return None
            return result
        state = self._state()
        if (state["map_group"], state["map_num"]) == target:
            return "ok"
        snapshot = self.emu.snapshot()
        for direction in ("down", "up", "right", "left"):
            self.emu.restore(snapshot)
            result = self._hold_until_warp(direction, target, source)
            if result == "ok":
                return "ok"
            if result.startswith("error:"):
                self.emu.restore(snapshot)
                return result
            if result == "other":
                self.emu.restore(snapshot)
        self.emu.restore(snapshot)

        # Phase 2: directional stair warps only fire when the player enters the
        # tile from a specific side. Walk to each walkable neighbour, then step
        # into the warp tile.
        neighbours = (
            ("down", 0, -1), ("up", 0, 1), ("left", 1, 0), ("right", -1, 0),
        )
        for direction, dx, dy in neighbours:
            nx, ny = warp["x"] + dx, warp["y"] + dy
            if not (0 <= nx < mapdata["width"] and 0 <= ny < mapdata["height"]):
                continue
            if mapdata["collision"][ny][nx] == "1":
                continue
            if (nx, ny) in mapdata["objects"] or (nx, ny) in extra:
                continue
            # A paired stair tile is itself a warp; walking onto it from this
            # side does not trigger it, and the hold below enters the target.
            self.emu.restore(snapshot)
            current = self._state()
            neighbour_path = self._path(
                mapdata, (current["x"], current["y"]), (nx, ny), extra)
            if neighbour_path is None:
                continue
            walked = self._walk_path(neighbour_path, allow_map=target)
            if not walked.startswith("ok"):
                continue
            state = self._state()
            if (state["map_group"], state["map_num"]) == target:
                return "ok"
            result = self._hold_until_warp(direction, target, source)
            if result == "ok":
                return "ok"
            if result.startswith("error:"):
                self.emu.restore(snapshot)
                return result
        self.emu.restore(snapshot)
        return None

    def walk_to_map(self, name: str) -> str:
        state = self._state()
        target = resolve(name)
        if target is None:
            return f"error: unknown map {name!r}"
        if (state["map_group"], state["map_num"]) == target:
            return f"ok: already in {name}"
        mapdata = self._map(state)
        if mapdata is None:
            return f"error: no map data for {state['map_name']}"
        extra = self._dynamic_objects(state)
        base = self.emu.snapshot()

        for warp in mapdata["warps"]:
            if warp["to"] == target:
                self.emu.restore(base)
                result = self._try_warp(warp, target)
                if result == "ok":
                    return f"ok: entered {name}"
                if result and not result.startswith("error: left"):
                    return result

        for connection in mapdata["connections"]:
            if connection["to"] != target:
                continue
            tiles = sorted(
                self._connection_tiles(mapdata, connection),
                key=lambda tile: abs(tile[0] - state["x"]) + abs(tile[1] - state["y"]),
            )
            for tile in tiles:
                self.emu.restore(base)
                path = self._path(mapdata, (state["x"], state["y"]), tile, extra)
                if path is None:
                    continue
                reached = self._walk_to_tile(mapdata, tile, extra)
                if not reached.startswith("ok"):
                    continue
                if (self._state()["map_group"], self._state()["map_num"]) == target:
                    return f"ok: entered {name}"
                step = self._step(connection["direction"])
                if step == "map":
                    current = self._state()
                    if (current["map_group"], current["map_num"]) == target:
                        return f"ok: entered {name}"
                    continue
                if step in ("battle", "choice"):
                    return f"error: movement interrupted by {step}"
        self.emu.restore(base)
        return f"error: no visible exit from {state['map_name']} to {name}"

    def interact(self) -> str:
        before = self._state()
        self.emu.press("a")
        self.emu.step(90)
        after = self._state()
        if (after["map_group"], after["map_num"]) != (before["map_group"], before["map_num"]):
            return f"ok: interacted; entered {after['map_name']}"
        if after["situation"] in ("dialogue", "choice"):
            return f"ok: interacted; situation {after['situation']}"
        if after["in_battle"]:
            return "ok: interacted; battle started"
        return "error: nothing to interact with"

    def face(self, direction: str) -> str:
        if direction not in DIRS:
            return f"error: unknown direction {direction!r}"
        state = self._state()
        wram = self.emu.region("wram")
        wanted = {"down": 1, "up": 2, "left": 3, "right": 4}[direction]
        for offset in range(0, len(wram) - 0x24, 4):
            if not (wram[offset] & 0x01):  # active
                continue
            if not (wram[offset + 2] & 0x01):  # isPlayer
                continue
            x = int.from_bytes(wram[offset + 0x10:offset + 0x12], "little", signed=True)
            y = int.from_bytes(wram[offset + 0x12:offset + 0x14], "little", signed=True)
            if (x, y) != (state["x"] + 7, state["y"] + 7):
                continue
            address = 0x02000000 + offset + 0x18
            current = self.emu.read_u8(address)
            self.emu.write_u8(address, (current & 0xF0) | wanted)
            self.emu.step(2)
            return f"ok: facing {direction}"
        return "error: could not find the player object event"
