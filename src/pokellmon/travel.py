"""RunConfig.travel: how to walk back to a place already visited.

Only the player's own knowledge is used: map joins they have walked
(``WorldMemory.walked``) and tiles that have been on screen. The planner names
the place; this only answers which known door or edge comes next, by the
fewest known steps. Search nodes are landing tiles, not maps: Route 2 is cut
in two by a forest, so "on Route 2" does not say which exits can be walked to.
"""

from __future__ import annotations

import heapq
from collections import deque

from .maps import MAPS, WATER_CONNECTIONS
from .navigation import DIRS, ENTRY_DIRECTION
from .world import (DIRECTION_LETTERS, DIRECTION_WORDS, WORKING_WARP_BEHAVIORS,
                    WorldMemory, door_label, ledge_jumps, warp_behavior)

Key = tuple[int, int]
Tile = tuple[int, int]


def _steps_from(mapdata: dict, start: Tile, seen: set[Tile],
                ledges: bool = False) -> dict[Tile, int]:
    """Steps from ``start`` to every seen tile that can be walked to."""
    shut = {(warp["x"], warp["y"]) for warp in mapdata["warps"]}
    shut |= {tuple(tile) for tile in mapdata["objects"]}
    steps = {start: 0}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for dx, dy in DIRS.values():
            tile = (x + dx, y + dy)
            if (tile in steps or tile not in seen or tile in shut
                    or mapdata["collision"][tile[1]][tile[0]] == "1"):
                continue
            steps[tile] = steps[(x, y)] + 1
            queue.append(tile)
        for _, ledge, landing in (ledge_jumps(mapdata, (x, y))
                                  if ledges else ()):
            if (landing in steps or ledge not in seen or landing not in seen
                    or landing in shut
                    or mapdata["collision"][landing[1]][landing[0]] == "1"):
                continue
            steps[landing] = steps[(x, y)] + 1
            queue.append(landing)
    return steps


def _landings(source: Key, warp: dict) -> list[Tile]:
    """Where ``warp`` lets the player out: its paired warp when the map table
    has the pairing, else every warp that leads back."""
    warps = MAPS[tuple(warp["to"])]["warps"]
    paired = warp.get("to_warp")
    if paired is not None and paired < len(warps):
        return [(warps[paired]["x"], warps[paired]["y"])]
    return [(back["x"], back["y"]) for back in warps
            if back["to"] and tuple(back["to"]) == source]


def _ways_out(world: WorldMemory, key: Key, start: Tile
              ) -> list[tuple[str, Key, Tile, int]]:
    """(label, next map, landing tile, steps) for each walked join that can be
    reached from ``start`` over seen tiles."""
    mapdata = MAPS[key]
    seen = world.seen.get(key, set())
    steps = _steps_from(mapdata, start, seen, world.ledges)
    ways = []
    for warp in mapdata["warps"]:
        dest = tuple(warp["to"]) if warp["to"] else None
        tile = (warp["x"], warp["y"])
        if (dest not in MAPS or tuple(sorted((key, dest))) not in world.walked
                or tile not in seen
                or warp_behavior(warp) not in WORKING_WARP_BEHAVIORS):
            continue
        fixed = ENTRY_DIRECTION.get(warp_behavior(warp))
        sides = [DIRS[fixed]] if fixed else list(DIRS.values())
        near = [steps[(tile[0] - dx, tile[1] - dy)] for dx, dy in sides
                if (tile[0] - dx, tile[1] - dy) in steps]
        if near:
            ways += [(door_label(mapdata, tile), dest, landing, min(near) + 1)
                     for landing in _landings(key, warp)]
    for connection in mapdata["connections"]:
        dest, direction = tuple(connection["to"]), connection["direction"]
        if (dest not in MAPS or tuple(sorted((key, dest))) not in world.walked
                or (key, direction) in WATER_CONNECTIONS):
            continue
        near = [(steps[tile], tile) for tile
                in world._connection_tiles(mapdata, connection) if tile in steps]
        if not near:
            continue
        count, (x, y) = min(near)
        offset, there = connection["offset"], MAPS[dest]
        landing = {"up": (x - offset, there["height"] - 1),
                   "down": (x - offset, 0),
                   "left": (there["width"] - 1, y - offset),
                   "right": (0, y - offset)}[direction]
        letter = DIRECTION_LETTERS[DIRECTION_WORDS[direction]]
        ways.append((f"X{letter}", dest, landing, count + 1))
    return ways


def trips(world: WorldMemory, state: dict,
          avoid: set[tuple[Key, str]] = frozenset()
          ) -> dict[Key, list[tuple[Key, str]]]:
    """The way to every visited map that can be walked to from here, nearest
    first: {map key: [(map key, label), ...]}. ``avoid`` holds (map, label)
    pairs that failed on this trip."""
    here = world.key(state)
    if here not in MAPS:
        return {}
    found: dict[Key, list[tuple[Key, str]]] = {}
    done: set[tuple[Key, Tile]] = set()
    heap = [(0, 0, here, (state["x"], state["y"]), [])]
    order = 0  # breaks ties, so paths are never compared
    while heap:
        cost, _, key, tile, path = heapq.heappop(heap)
        if (key, tile) in done:
            continue
        done.add((key, tile))
        if key != here:
            found.setdefault(key, path)
        for label, dest, landing, count in _ways_out(world, key, tile):
            if (key, label) in avoid or (dest, landing) in done:
                continue
            order += 1
            heapq.heappush(heap, (cost + count, order, dest, landing,
                                  [*path, (key, label)]))
    return found
