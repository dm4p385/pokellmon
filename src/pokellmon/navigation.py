"""Map navigation for the early FireRed maps.

The map table is generated from pret JSON and map.bin by spike/gen_maps.py.
Coordinates are the same x/y used by read_state().
"""

from __future__ import annotations

from collections import deque

from .emu import Emu
from .maps import MAPS, WATER_CONNECTIONS, resolve
from .state import read_state
from .tools import Tools
from .world import DIRECTION_WORDS, WorldMemory, ledge_jumps, warp_behavior

HEAD_THERE_LEGS = 12  # looks on the way to one target
WALLED = ": walled off by the ground you have seen"
SHUT_HERE = (": no straight way from here; a way round may lie in ground you "
             "have not seen")
DIRS = {
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}

FACING = {1: "down", 2: "up", 3: "left", 4: "right"}
TALK_FOLLOWS = 3  # new tries at a person who moved during the approach
SIGN_OPEN_FRAMES = 30  # a walked-into sign opens its text within this
BATTLE_START_FRAMES = 180  # an encounter sets the battle flag within this
TEXT_FLAG_FRAMES = 60  # a text flag this long in a door hold is a real text
# Walking stops when the game takes over: the model reads, chooses or fights.
INTERRUPTS = {"dialogue": "a text opened", "choice": "a choice prompt opened",
              "battle": "a battle started"}

# Metatile behaviors that only warp when entered in a specific direction.
# Values are from pret include/constants/metatile_behaviors.h.
ENTRY_DIRECTION = {
    0x62: "right",  # east arrow warp
    0x63: "left",   # west arrow warp
    0x64: "up",     # north arrow warp
    0x65: "down",   # south arrow warp
    0x6C: "right",  # up-right stair warp
    0x6D: "left",   # up-left stair warp
    0x6E: "right",  # down-right stair warp
    0x6F: "left",   # down-left stair warp
}


class Navigator:
    def __init__(self, emu: Emu, world: WorldMemory | None = None,
                 enforce_seen: bool = True, hand_over: bool = False,
                 follow_people: bool = False) -> None:
        self.emu = emu
        self.tools = Tools(emu)
        self.world = world
        # Model calls may only target seen tiles; recorded and oracle routes
        # are walkthrough data and keep their scripted targets.
        self.enforce_seen = enforce_seen
        # For a model, walking stops when text, a choice or a battle opens:
        # the model reads, chooses and fights. Scripted routes press through.
        self.hand_over = hand_over
        self.follow_people = follow_people
        # RunConfig.target_fixes: a door with no route over seen tiles says
        # so instead of "the warp did not fire".
        self.report_no_route = False
        # RunConfig.own_plan: a seen target the way to which is not all seen
        # yet is walked toward, looking on the way, as anyone would.
        self.head_there = False
        self.walled = False

    def _state(self) -> dict:
        return read_state(self.emu)

    def _map(self, state: dict) -> dict | None:
        return MAPS.get((state["map_group"], state["map_num"]))

    def _known(self, state: dict) -> set[tuple[int, int]] | None:
        """Tiles a model may use: seen before plus the window on screen now.

        None means no restriction: recorded and oracle routes keep full map
        knowledge (``enforce_seen`` off, or no ``WorldMemory`` attached).
        """
        if not (self.enforce_seen and self.world is not None):
            return None
        key = (state["map_group"], state["map_num"])
        known = set(self.world.seen.get(key, set()))
        known.update(self.world.visible_tiles(state))
        return known

    def _dynamic_objects(self, state: dict) -> set[tuple[int, int]]:
        key = (state["map_group"], state["map_num"])
        tiles = {
            (obj["x"], obj["y"])
            for obj in state.get("object_events", [])
            if not obj["is_player"] and not obj["invisible"]
            and (obj["map_group"], obj["map_num"]) == key}
        # After the starter, the sign lady stands at (12, 2) in Pallet Town.
        if (state["map_group"], state["map_num"]) == (3, 0) and state["flags"]["starter"]:
            tiles.add((12, 2))
            return tiles
        # The Viridian old man blocks the road until the parcel is delivered;
        # once standing by the road he still occupies (21, 8). The road is two
        # tiles wide here, so a planner that knows his tile can step around him.
        if (state["map_group"], state["map_num"]) == (3, 1):
            old_man = state.get("old_man_var", 2)
            if old_man == 0:
                tiles.add((21, 11))
            if old_man == 1:
                tiles.add((21, 8))
        return tiles

    def _blocked(self, mapdata: dict, x: int, y: int, target: tuple[int, int],
                 warps: set[tuple[int, int]], extra: set[tuple[int, int]],
                 seen: set[tuple[int, int]] | None = None) -> bool:
        if not (0 <= x < mapdata["width"] and 0 <= y < mapdata["height"]):
            return True
        # A model may only walk on tiles that have been on screen; this also
        # applies to the target (a warp, connection tile or standing tile).
        if seen is not None and (x, y) not in seen:
            return True
        if mapdata["collision"][y][x] == "1" and (x, y) != target:
            return True
        if (x, y) in mapdata["objects"] or (x, y) in extra:
            return True
        if (x, y) in warps and (x, y) != target:
            return True
        return False

    def _path(self, mapdata: dict, start: tuple[int, int], target: tuple[int, int],
              extra: set[tuple[int, int]],
              seen: set[tuple[int, int]] | None = None,
              guess: frozenset | set = frozenset()) -> list[str] | None:
        """The shortest way, round the spots where a text stopped an earlier
        walk if seen ground allows it (head_there). ``guess``: unseen tiles to
        treat as open (_uncover_way)."""
        spots = ({tuple(tile) for tile in
                  self.world.text_spots.get(mapdata["id"], ())}
                 - {start, target} if self.head_there and not guess else set())
        path = (self._search(mapdata, start, target, extra | spots, seen,
                             guess) if spots else None)
        return path if path is not None else self._search(
            mapdata, start, target, extra, seen, guess)

    def _search(self, mapdata: dict, start: tuple[int, int],
                target: tuple[int, int], extra: set[tuple[int, int]],
                seen: set[tuple[int, int]] | None,
                guess: frozenset | set) -> list[str] | None:
        if seen is not None and start not in seen:
            return None
        if target == start:
            return []
        warps = {(warp["x"], warp["y"]) for warp in mapdata["warps"]}
        queue = deque([(start, [])])
        seen_tiles = {start}
        while queue:
            (x, y), path = queue.popleft()
            for direction, (dx, dy) in DIRS.items():
                nx, ny = x + dx, y + dy
                if (nx, ny) in seen_tiles:
                    continue
                if (nx, ny) not in guess and self._blocked(
                        mapdata, nx, ny, target, warps, extra, seen):
                    continue
                next_path = path + [direction]
                if (nx, ny) == target:
                    return next_path
                seen_tiles.add((nx, ny))
                queue.append(((nx, ny), next_path))
            for direction, ledge, landing in (
                    ledge_jumps(mapdata, (x, y))
                    if self.world is not None and self.world.ledges else ()):
                if (landing in seen_tiles
                        or seen is not None and ledge not in seen
                        or self._blocked(mapdata, *landing, target, warps,
                                         extra, seen)):
                    continue
                if landing == target:
                    return [*path, direction]
                seen_tiles.add(landing)
                queue.append((landing, [*path, direction]))
        return None

    def _uncover_way(self, stands) -> str | None:
        """head_there: while no way over seen ground reaches a ``stands``
        tile, walk toward it as far as the ground is seen, look, and try
        again. Unseen tiles count as open for choosing the direction and are
        never stepped on, so nothing about them is told. Stops when the way
        gets no shorter: which way round to try is the model's to choose.
        None when there is a way, or none to head along; ``walled`` when what
        has been seen shuts the target off."""
        self.walled, left = False, None
        start = self._state()
        key = (start["map_group"], start["map_num"])
        for _ in range(HEAD_THERE_LEGS if self.head_there else 0):
            state = self._state()
            mapdata, seen = self._map(state), self._known(state)
            if (seen is None or mapdata is None
                    or (state["map_group"], state["map_num"]) != key):
                return None
            self.world.seen.setdefault(key, set()).update(seen)
            here, extra = (state["x"], state["y"]), self._dynamic_objects(state)
            unseen = {(x, y) for x in range(mapdata["width"])
                      for y in range(mapdata["height"])} - seen
            warps = {(warp["x"], warp["y"]) for warp in mapdata["warps"]}
            goals = [tile for tile in stands if tile == here or tile in unseen
                     or not self._blocked(mapdata, *tile, (-1, -1), warps,
                                          extra, seen)]
            if any(self._path(mapdata, here, tile, extra, seen) is not None
                   for tile in goals):
                return None
            ways = [path for tile in goals if (path := self._path(
                mapdata, here, tile, extra, seen, guess=unseen)) is not None]
            if not ways:
                self.walled = True
                return None
            way = min(ways, key=len)
            if left is not None and len(way) >= left:
                return None
            left = len(way)
            leg, (x, y) = [], here
            for direction in way:
                x, y = x + DIRS[direction][0], y + DIRS[direction][1]
                if (x, y) in unseen:
                    break
                leg.append(direction)
            if not leg:
                return None
            walked = self._walk_path(leg)
            if self._is_interrupted(walked) or walked.startswith("error: left"):
                return walked
        return None

    def _interrupt(self, state: dict) -> str | None:
        """The interruption the game shows now, if any."""
        if state["in_battle"]:
            return "battle"
        if state["situation"] in ("dialogue", "choice"):
            return state["situation"]
        return None

    def _lasting_interrupt(self, state: dict) -> str | None:
        """The interruption, if it is still there once the game settles.

        A door's animation or a walking person can raise the text flag for a
        frame; that is not something the model has to deal with.
        """
        if not self._interrupt(state):
            return None
        for _ in range(BATTLE_START_FRAMES // 30):
            state = self._state()
            if state["in_battle"] or not self._interrupt(state):
                break
            self.emu.step(30)
        return self._interrupt(self._state())

    def _interruption(self) -> str:
        """What took over, e.g. 'a battle started (situation battle)'."""
        # A wild encounter shows the old text box for a moment before the
        # battle flag sets: wait so it is reported as the battle it is.
        for _ in range(BATTLE_START_FRAMES // 30):
            if self._state()["in_battle"]:
                break
            self.emu.step(30)
        state = self._state()
        what = self._interrupt(state) or state["situation"]
        return f"{INTERRUPTS.get(what, what)} (situation {state['situation']})"

    def _interrupted(self) -> str:
        what = self._interruption()
        state = self._state()
        return f"ok: stopped at ({state['x']}, {state['y']}); {what}"

    @staticmethod
    def _is_interrupted(result: str) -> bool:
        return result.startswith("ok: stopped at")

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

    def _press_through(self, before_map: tuple[int, int]) -> str | None:
        """Scripted routes only: advance open text; report what ended it."""
        for _ in range(12):
            self.emu.press("a")
            self.emu.step(90)
            state = self._state()
            if state["in_battle"]:
                return "battle"
            if (state["map_group"], state["map_num"]) != before_map:
                return "map"
            if state["situation"] != "dialogue":
                break
        return "choice" if self._state()["situation"] == "choice" else None

    def _step(self, direction: str) -> str:
        before = self._state()
        if self.hand_over:
            # The model's text and battles are never cleared for it.
            if self._interrupt(before):
                interrupt = self._lasting_interrupt(before)
                if interrupt:
                    return interrupt
                before = self._state()
        else:
            if before["in_battle"]:
                result = self._clear_battle()
                if not result.startswith("ok"):
                    return result
                before = self._state()
            if before["situation"] == "dialogue":
                ended = self._press_through((before["map_group"],
                                             before["map_num"]))
                if ended in ("battle", "choice"):
                    return ended
                before = self._state()
        before_map = (before["map_group"], before["map_num"])
        before_pos = (before["x"], before["y"])
        self.emu.hold(direction)
        self.emu.step(16)
        self.emu.release(direction)
        self.emu.step(20)
        after = self._state()
        if self.hand_over:
            if (after["map_group"], after["map_num"]) != before_map:
                return "map"
            interrupt = self._lasting_interrupt(after)
            if interrupt:
                return interrupt
            after = self._state()
            if (after["map_group"], after["map_num"]) != before_map:
                return "map"
            if (after["x"], after["y"]) == before_pos:
                return "blocked"
            return "ok"
        if after["in_battle"]:
            moved = (after["x"], after["y"]) != before_pos
            cleared = self._clear_battle()
            if not cleared.startswith("ok"):
                return cleared
            return "ok" if moved else "battle"
        if (after["map_group"], after["map_num"]) != before_map:
            return "map"
        if (after["x"], after["y"]) == before_pos:
            # A wall, or a talk or sign opened on the tile ahead.
            return "blocked"
        if after["situation"] == "dialogue":
            # Text opened after the move: press through, then re-plan.
            return self._press_through(before_map) or "blocked"
        if after["situation"] == "choice":
            return "choice"
        return "ok"

    def _walk_path(self, path: list[str], allow_map: tuple[int, int] | None = None) -> str:
        for direction in path:
            result = None
            for _ in range(4):
                probe = self._state()
                result = self._step(direction)
                if result == "ok" and (self._state()["x"],
                                       self._state()["y"]) == (probe["x"],
                                                               probe["y"]):
                    self.last_blocked = (probe["x"] + DIRS[direction][0],
                                         probe["y"] + DIRS[direction][1])
                    result = "blocked"
                if result == "ok":
                    break
                if result.startswith("error:"):
                    return result
                if result in INTERRUPTS and self.hand_over:
                    if result == "dialogue" and self.head_there:
                        state = self._state()
                        spots = self.world.text_spots.setdefault(
                            self._map(state)["id"], [])
                        if [state["x"], state["y"]] not in spots:
                            spots.append([state["x"], state["y"]])
                    return self._interrupted()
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
            state = self._state()
            self.last_blocked = (state["x"] + DIRS[direction][0],
                                 state["y"] + DIRS[direction][1])
            return f"error: movement blocked at ({state['x']}, {state['y']})"
        return "ok"

    def _walk_to_tile(self, mapdata: dict, target: tuple[int, int],
                      extra: set[tuple[int, int]]) -> str:
        blocked: set[tuple[int, int]] = set()
        # Each segment replans on seen tiles plus the window on screen now: a
        # model walking reveals one window at a time, so a long walk continues
        # as new tiles appear. Only tiles that were on screen are ever used.
        for _ in range(8):
            state = self._state()
            if (state["x"], state["y"]) == target:
                return "ok"
            seen = self._known(state)
            path = self._path(mapdata, (state["x"], state["y"]), target,
                              extra | blocked, seen)
            if path is None:
                if seen is not None and self.head_there:
                    return (f"error: no known path to {target}"
                            + (WALLED if self.walled else SHUT_HERE))
                if seen is not None:
                    return (f"error: no known path from ({state['x']}, "
                            f"{state['y']}) to {target}; explore first")
                return (f"error: no path from ({state['x']}, {state['y']}) "
                        f"to {target}")
            result = self._walk_path(path)
            if self._is_interrupted(result):
                return result
            if result.startswith("ok"):
                continue
            if result.startswith("error: movement blocked"):
                tile = getattr(self, "last_blocked", None)
                if tile is not None and tile not in blocked:
                    blocked.add(tile)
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
        seen = self._known(state)
        if seen is not None and (x, y) not in seen:
            return f"error: target ({x}, {y}) has not been seen"
        warp = next((item for item in mapdata["warps"]
                     if (item["x"], item["y"]) == (x, y)), None)
        if warp is not None:
            # A door is used from a walkable neighbour, never walked through:
            # paths still avoid collision, objects and other warps.
            fixed = ENTRY_DIRECTION.get(warp_behavior(warp))
            stopped = self._uncover_way(
                [(x - dx, y - dy) for name, (dx, dy) in DIRS.items()
                 if fixed in (None, name)])
            if stopped:
                return stopped
            result = self._try_warp(warp, warp["to"],
                                    report_no_route=self.report_no_route)
            current = self._state()
            if (current["map_group"], current["map_num"]) == warp["to"]:
                return f"ok: entered {current['map_name']}"
            if result == "ok":
                return f"ok: reached ({x}, {y})"
            if result and (result.startswith("error:")
                           or self._is_interrupted(result)):
                return result
            return f"error: the warp at ({x}, {y}) did not fire"
        if (x, y) in mapdata["objects"]:
            occupant = (self.world.label_at(state, (x, y))
                        if self.world is not None else None)
            return (f"error: ({x}, {y}) is occupied by {occupant}"
                    if occupant else
                    f"error: target ({x}, {y}) is occupied")
        if mapdata["collision"][y][x] == "1":
            return f"error: target ({x}, {y}) is blocked"
        stopped = self._uncover_way([(x, y)])
        if stopped:
            return stopped
        extra = self._dynamic_objects(self._state())
        result = self._walk_to_tile(mapdata, (x, y), extra)
        if result.startswith("ok") and not self._is_interrupted(result):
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
        flagged = 0
        try:
            for _ in range(frames):
                self.emu.step(1)
                state = self._state()
                current = (state["map_group"], state["map_num"])
                if current == target:
                    return "ok"
                if current != source:
                    return "other"
                if self.hand_over and self._interrupt(state):
                    # A door's mat raises the text flag for a few frames
                    # before it warps: hold on unless the text lasts.
                    flagged += 1
                    if flagged < TEXT_FLAG_FRAMES:
                        continue
                    break
                flagged = 0
                if state["in_battle"]:
                    return "error: a wild battle interrupted the warp"
                if state["situation"] == "choice":
                    return "error: a choice prompt interrupted the warp"
            else:
                return "no"
        finally:
            self.emu.release(direction)
        # Settle with the direction released, so the player is never walked on
        # past a doorway while the game decides what opened.
        interrupted = self._interrupted()
        state = self._state()
        current = (state["map_group"], state["map_num"])
        if current == target:
            return "ok"
        if current != source:
            return "other"
        return interrupted if self._interrupt(state) else "no"

    def _neighbor_candidates(self, mapdata: dict, warp: dict, state: dict,
                             extra: set[tuple[int, int]]) -> list[tuple[str, int, int]]:
        """Walkable tiles around a warp, nearest first.

        The direction is the movement from the neighbour into the warp tile.
        """
        candidates = []
        for direction, dx, dy in (
                ("down", 0, -1), ("up", 0, 1), ("left", 1, 0), ("right", -1, 0)):
            nx, ny = warp["x"] + dx, warp["y"] + dy
            if not (0 <= nx < mapdata["width"] and 0 <= ny < mapdata["height"]):
                continue
            if mapdata["collision"][ny][nx] == "1":
                continue
            if (nx, ny) in mapdata["objects"] or (nx, ny) in extra:
                continue
            candidates.append((direction, nx, ny))
        candidates.sort(
            key=lambda item: abs(item[1] - state["x"]) + abs(item[2] - state["y"]))
        return candidates

    def _try_warp(self, warp: dict, target: tuple[int, int],
                  report_no_route: bool = False) -> str | None:
        state = self._state()
        mapdata = self._map(state)
        if mapdata is None:
            return None
        known = self._known(state)
        if known is not None and (warp["x"], warp["y"]) not in known:
            return None
        extra = self._dynamic_objects(state)
        source = (state["map_group"], state["map_num"])

        # Directional warps (arrows and stairs) only fire from one side.
        behavior = warp.get("behavior", 0)
        if isinstance(behavior, str):
            try:
                behavior = int(behavior, 0)
            except ValueError:
                behavior = 0
        fixed = ENTRY_DIRECTION.get(behavior)
        if fixed is not None:
            dx, dy = DIRS[fixed]
            candidates = [(fixed, warp["x"] - dx, warp["y"] - dy)]
        else:
            candidates = self._neighbor_candidates(mapdata, warp, state, extra)

        routed = False
        for direction, nx, ny in candidates:
            state = self._state()
            current = (state["map_group"], state["map_num"])
            if current == target:
                return "ok"
            if current != source:
                return "other"
            seen = self._known(state)
            path = self._path(mapdata, (state["x"], state["y"]), (nx, ny),
                              extra, seen)
            if path is None:
                continue
            routed = True
            walked = self._walk_path(path, allow_map=target)
            state = self._state()
            current = (state["map_group"], state["map_num"])
            if current == target:
                return "ok"
            if current != source:
                return "other"
            if self._is_interrupted(walked):
                return walked
            if not walked.startswith("ok"):
                if walked.startswith("error: left"):
                    continue
                return walked
            held = self._hold_until_warp(direction, target, source)
            if held == "ok":
                return "ok"
            if held.startswith("error:") or self._is_interrupted(held):
                return held
            if held == "other":
                return "other"
            # The doorway can need a second hold after the approach step.
            self.emu.step(12)
            held = self._hold_until_warp(direction, target, source, frames=180)
            if held == "ok":
                return "ok"
            if held.startswith("error:") or self._is_interrupted(held):
                return held
            if held == "other":
                return "other"
        if report_no_route and not routed and self.head_there:
            return (f"error: no known path to the door at ({warp['x']}, "
                    f"{warp['y']})" + (WALLED if self.walled else SHUT_HERE))
        if report_no_route and not routed:
            state = self._state()
            if not self.enforce_seen:
                return (f"error: no path from ({state['x']}, {state['y']}) to "
                        f"the door at ({warp['x']}, {warp['y']})")
            return (f"error: no known path from ({state['x']}, {state['y']}) "
                    f"to the door at ({warp['x']}, {warp['y']}); explore first")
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
        source = (state["map_group"], state["map_num"])

        for warp in mapdata["warps"]:
            if warp["to"] != target:
                continue
            result = self._try_warp(warp, target)
            current = self._state()
            if (current["map_group"], current["map_num"]) == target:
                return f"ok: entered {name}"
            if result == "ok":
                return f"ok: entered {name}"
            if result == "other":
                return (f"error: a warp led to {current['map_name']}, "
                        f"not {name}")
            if result and self._is_interrupted(result):
                return result
            if result and result.startswith("error:") \
                    and not result.startswith("error: left"):
                return result
            if (current["map_group"], current["map_num"]) != source:
                return f"error: left {state['map_name']} during the warp"

        for connection in mapdata["connections"]:
            if connection["to"] != target:
                continue
            tiles = sorted(
                self._connection_tiles(mapdata, connection),
                key=lambda tile: abs(tile[0] - state["x"]) + abs(tile[1] - state["y"]),
            )
            for tile in tiles:
                state = self._state()
                if (state["map_group"], state["map_num"]) == target:
                    return f"ok: entered {name}"
                if (state["map_group"], state["map_num"]) != source:
                    return f"error: left {name} while approaching the exit"
                seen = self._known(state)
                if seen is not None and tile not in seen:
                    continue
                path = self._path(mapdata, (state["x"], state["y"]), tile,
                                  extra, seen)
                if path is None:
                    continue
                reached = self._walk_to_tile(mapdata, tile, extra)
                if self._is_interrupted(reached):
                    return reached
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
                if step in INTERRUPTS and self.hand_over:
                    return self._interrupted()
                if step in ("battle", "choice"):
                    return f"error: movement interrupted by {step}"
        return f"error: no visible exit from {state['map_name']} to {name}"

    # -- labelled verbs (D) ------------------------------------------------

    def _point_list(self, state: dict) -> list[dict]:
        if self.world is None:
            self.world = WorldMemory().update(state)
        return self.world.points(state)

    @staticmethod
    def _point_error(label: str, points: list[dict]) -> str:
        valid = ", ".join(item["label"] for item in points) or "none"
        return f"error: unknown label {label!r}; valid labels now: {valid}"

    @staticmethod
    def _wrong_kind(label: str, kind: str, wanted: str) -> str:
        words = {"npc": "person", "sign": "sign", "door": "door",
                 "exit": "edge", "edge": "blocked edge", "region": "area"}
        allowed = {"talk_to": "N or S labels, go_to takes any label",
                   "go_to": "any label",
                   "explore": "a direction"}
        return (f"error: {label} is a {words.get(kind, kind)}; {wanted} takes "
                f"{allowed.get(wanted, 'the right labels')}")

    def _approach(self, point: dict) -> str:
        """Walk to a walkable neighbour of the point, then face it."""
        state = self._state()
        mapdata = self._map(state)
        if mapdata is None:
            return f"error: no map data for {state['map_name']}"
        tile = point["tile"]
        extra = self._dynamic_objects(state)
        seen = self._known(state)
        warps = {(warp["x"], warp["y"]) for warp in mapdata["warps"]}
        counters = set(mapdata.get("counters", ()))
        stands = []
        for direction, (dx, dy) in DIRS.items():
            nx, ny = tile[0] - dx, tile[1] - dy
            stands.append((direction, nx, ny))
            if point["kind"] == "npc" and (nx, ny) in counters:
                # A press across a counter reaches the person beyond it
                # (GetInteractedObjectEventScript): nurses and clerks.
                stands.append((direction, nx - dx, ny - dy))
        stopped = self._uncover_way([(nx, ny) for _, nx, ny in stands])
        if stopped:
            return stopped
        state = self._state()
        extra, seen = self._dynamic_objects(state), self._known(state)
        best = None
        for direction, nx, ny in stands:
            if not (0 <= nx < mapdata["width"] and 0 <= ny < mapdata["height"]):
                continue
            if mapdata["collision"][ny][nx] == "1":
                continue
            if (nx, ny) in mapdata["objects"] or (nx, ny) in extra:
                continue
            if (nx, ny) in warps:
                continue
            path = self._path(mapdata, (state["x"], state["y"]), (nx, ny),
                              extra, seen)
            if path is None:
                continue
            key = (len(path), nx, ny)
            if best is None or key < best[0]:
                best = (key, direction, nx, ny)
        if best is None:
            return (f"error: no way to stand next to {point['label']}"
                    + (WALLED if self.walled else SHUT_HERE))
        _, direction, nx, ny = best
        walked = self._walk_to_tile(mapdata, (nx, ny), extra)
        if not walked.startswith("ok") or self._is_interrupted(walked):
            return walked
        # FireRed opens a sign's text when the player walks or turns into it.
        opened = f"ok: at ({nx}, {ny}); its text opened (situation dialogue)"
        if self._settled_situation() == "dialogue":
            return opened
        faced = self.face(direction)
        if not faced.startswith("ok"):
            return faced
        if self._settled_situation() == "dialogue":
            return opened
        return f"ok: at ({nx}, {ny}) facing {direction}"

    def _settled_situation(self) -> str:
        self.emu.step(SIGN_OPEN_FRAMES)
        return self._state()["situation"]

    def _cross_exit(self, word: str) -> str:
        """Walk across a named map-edge connection into the next map."""
        state = self._state()
        mapdata = self._map(state)
        if mapdata is None:
            return f"error: no map data for {state['map_name']}"
        key = (state["map_group"], state["map_num"])
        extra = self._dynamic_objects(state)
        source = key
        for connection in mapdata["connections"]:
            if DIRECTION_WORDS[connection["direction"]] != word:
                continue
            if (key, connection["direction"]) in WATER_CONNECTIONS:
                return f"error: the {word} edge is water (can't cross)"
            tiles = [tile for tile in self._connection_tiles(mapdata, connection)
                     if mapdata["collision"][tile[1]][tile[0]] != "1"]
            tiles.sort(key=lambda tile: abs(tile[0] - state["x"])
                       + abs(tile[1] - state["y"]))
            for tile in tiles:
                current = self._state()
                if (current["map_group"], current["map_num"]) != source:
                    return f"ok: entered {current['map_name']}"
                seen = self._known(current)
                if seen is not None and tile not in seen:
                    continue
                path = self._path(mapdata, (current["x"], current["y"]),
                                  tile, extra, seen)
                if path is None:
                    continue
                reached = self._walk_to_tile(mapdata, tile, extra)
                if self._is_interrupted(reached):
                    return reached
                if not reached.startswith("ok"):
                    continue
                step = self._step(connection["direction"])
                current = self._state()
                if (current["map_group"], current["map_num"]) != source:
                    if self.world is not None:
                        letter = {"north": "N", "south": "S",
                                  "east": "E", "west": "W"}[
                            DIRECTION_WORDS[connection["direction"]]]
                        self.world.mark_crossed(state, f"X{letter}")
                    return f"ok: entered {current['map_name']}"
                if step in INTERRUPTS and self.hand_over:
                    return self._interrupted()
                if step in ("battle", "choice"):
                    return f"error: movement interrupted by {step}"
            return f"error: could not cross the {word} edge"
        return f"error: no {word} edge is known here"

    def go_to(self, label: str) -> str:
        state = self._state()
        points = self._point_list(state)
        point = next((item for item in points if item["label"] == label), None)
        if point is None:
            return self._point_error(label, points)
        kind = point["kind"]
        if kind in ("npc", "sign"):
            result = self._approach(point)
            if result.startswith("ok") and "text opened" not in result:
                verb = "read it" if kind == "sign" else "talk to them"
                result += f'; use talk_to("{label}") to {verb}'
            return result
        if kind == "door":
            before = self._state()
            result = self.walk_to(point["tile"][0], point["tile"][1])
            after = self._state()
            if (result.startswith("ok") and self.world is not None
                    and (after["map_group"], after["map_num"])
                    != (before["map_group"], before["map_num"])):
                self.world.mark_entered(before, label)
            return result
        if kind == "exit":
            return self._cross_exit(point["direction"])
        if kind == "region":
            mapdata = self._map(state)
            if mapdata is None:
                return f"error: no map data for {state['map_name']}"
            extra = self._dynamic_objects(state)
            result = self._walk_to_tile(mapdata, point["tile"], extra)
            if result.startswith("ok") and not self._is_interrupted(result):
                return f"ok: reached the {point['text']}"
            return result
        return f"error: cannot go to {kind} label {label!r}"

    def talk_to(self, label: str) -> str:
        result = self._talk_once(label)
        # People walk about while the player comes over: go after them, as
        # anyone holding the pad would, before calling it a failure.
        for _ in range(TALK_FOLLOWS if self.follow_people else 0):
            if (not label.startswith("N")
                    or not result.startswith("error: nothing")
                    or result.endswith("no longer in view")):
                break
            result = self._talk_once(label)
        return result

    def _live_tile(self, point: dict) -> tuple[int, int] | None:
        """Where a person stands now; None when out of view. The point list
        is from the last world update, before this walk."""
        state = self._state()
        visible = set(self.world.visible_tiles(state))
        return next(((obj["x"], obj["y"]) for obj in state["object_events"]
                     if str(obj.get("local_id") or obj.get("index"))
                     == point.get("object_id") and not obj["invisible"]
                     and not obj["is_player"]
                     and (obj["x"], obj["y"]) in visible), None)

    def _talk_once(self, label: str) -> str:
        state = self._state()
        points = self._point_list(state)
        point = next((item for item in points if item["label"] == label), None)
        if point is None:
            return self._point_error(label, points)
        if point["kind"] not in ("npc", "sign"):
            return self._wrong_kind(label, point["kind"], "talk_to")
        follow = self.follow_people and point["kind"] == "npc"
        if follow:
            point = {**point, "tile": self._live_tile(point) or point["tile"]}
        approached = self._approach(point)
        if not approached.startswith("ok") or "text opened" in approached:
            return approached
        # Talk and read memory are credited when the conversation ends, from
        # the journal's fully printed pages (Runner._credit_conversations).
        result = self.interact()
        if result.startswith("error: nothing") and self.hand_over:
            # The game can ignore the first A just after the player arrives
            # (seen with Oak's aide): press once more after it settles.
            self.emu.step(SIGN_OPEN_FRAMES)
            result = self.interact()
        before = (0 if self.world is None
                  else self.world.read_count(state, label)
                  if point["kind"] == "sign"
                  else self.world.talk_info(state, label)["count"])
        if result.startswith("ok") and before:
            verb = "read this" if point["kind"] == "sign" else "talked to them"
            result += (f"; you have {verb} {before} "
                       f"time{'s' if before > 1 else ''} before")
        if result.startswith("error: nothing") and point["kind"] == "npc":
            # People walk about: say where this one stands now.
            tile = self._live_tile(point) if follow else next(
                (item["tile"] for item in self._point_list(self._state())
                 if item["label"] == label), None)
            if tile is None:
                result += f"; {label} is no longer in view"
            elif tuple(tile) != tuple(point["tile"]):
                result += f"; {label} moved to ({tile[0]}, {tile[1]})"
        return result

    def explore(self, direction: str) -> str:
        if direction not in DIRS:
            return f"error: unknown direction {direction!r}"
        state = self._state()
        if state["situation"] != "free":
            return (f"error: explore is only legal during free movement, "
                    f"not {state['situation']}")
        start = (state["map_group"], state["map_num"])
        moved = 0
        reason = "the 8-tile limit"
        for _ in range(8):
            current = self._state()
            if current["in_battle"]:
                reason = "a battle"
                break
            if (current["map_group"], current["map_num"]) != start:
                reason = "a map change"
                break
            if self._warp_ahead(current, direction):
                reason = "a door or warp"
                break
            result = self._step(direction)
            if result.startswith("error:"):
                return result
            if result == "ok":
                moved += 1
                continue
            if result == "map":
                reason = "a map change"
                break
            if result == "blocked":
                reason = "a wall"
                break
            if result in INTERRUPTS and self.hand_over:
                return (f"ok: explored {moved} tiles {direction}; "
                        f"{self._interruption()}")
            if result == "battle":
                reason = "a battle"
                break
            if result == "choice":
                reason = "a choice prompt"
                break
            reason = result
            break
        current = self._state()
        if (current["map_group"], current["map_num"]) != start:
            return (f"ok: explored {moved} tiles {direction}; map changed to "
                    f"{current['map_name']}")
        return f"ok: explored {moved} tiles {direction}; stopped at {reason}"

    def _warp_ahead(self, state: dict, direction: str) -> bool:
        """True if one more step this way would enter a door, stairs or arrow.

        explore() walks straight on; it must not go through a warp the
        planner did not target.
        """
        mapdata = self._map(state)
        if mapdata is None:
            return False
        dx, dy = DIRS[direction]
        here = (state["x"], state["y"])
        known = self._known(state)
        for warp in mapdata["warps"]:
            tile = (warp["x"], warp["y"])
            if known is not None and tile not in known:
                continue  # an unseen warp is not knowledge the model may use
            if tile == (here[0] + dx, here[1] + dy):
                return True
            behavior = warp.get("behavior", 0)
            if isinstance(behavior, str):
                behavior = int(behavior, 0)
            if tile == here and ENTRY_DIRECTION.get(behavior) == direction:
                return True
        return False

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

    def _player_facing(self, state: dict) -> int | None:
        wram = self.emu.region("wram")
        for offset in range(0, len(wram) - 0x24, 4):
            if not (wram[offset] & 0x01):  # active
                continue
            if not (wram[offset + 2] & 0x01):  # isPlayer
                continue
            x = int.from_bytes(wram[offset + 0x10:offset + 0x12], "little", signed=True)
            y = int.from_bytes(wram[offset + 0x12:offset + 0x14], "little", signed=True)
            if (x, y) != (state["x"] + 7, state["y"] + 7):
                continue
            return wram[offset + 0x18] & 0xF
        return None

    def facing(self) -> str | None:
        return FACING.get(self._player_facing(self._state()))

    def face(self, direction: str) -> str:
        """Turn in place using buttons only.

        A one-frame direction press turns when the requested direction differs
        from the current facing; holding it would take a step. Settle first so
        an in-flight step cannot eat the press.
        """
        if direction not in DIRS:
            return f"error: unknown direction {direction!r}"
        wanted = {"down": 1, "up": 2, "left": 3, "right": 4}[direction]
        self.emu.step(30)
        state = self._state()
        if state["situation"] != "free":
            return f"error: face is only legal during free movement, not {state['situation']}"
        current = self._player_facing(state)
        if current is None:
            return "error: could not find the player object event"
        if current == wanted:
            return f"ok: facing {direction}"
        before = (state["x"], state["y"])
        for _ in range(2):
            self.emu.press(direction, frames=1)
            self.emu.step(10)
            after = self._state()
            if (after["x"], after["y"]) != before:
                return "error: face moved the player"
            current = self._player_facing(after)
            if current == wanted:
                return f"ok: facing {direction}"
        return "error: face did not change the facing"
