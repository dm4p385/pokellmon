"""Quest grammar state and exact label scores for generated worlds (Track C).

A world's goal is always the harness's ``GOAL``. The path to it is a chain of
blocks (clue, gate, fetch and deliver, receive, heal, explore, battle gate,
distractor) built by ``worldgen.generate_world``. Progress is held as flags.

People follow one rule set (``Person.act``), the same one the simulator uses:

- a person whose ``sets_flag`` is already set says ``after``;
- else, while ``needs_flag`` is unset, they say ``waiting``;
- else they say ``lines``; with ``asks`` a yes/no box follows, and only YES
  goes on; then ``takes`` leaves the bag, ``gives`` enters it and
  ``sets_flag`` is set. A trainer (``is_trainer``) battles instead, and the
  flag is set only when the battle is won.

A person with ``blocks`` who is not a trainer stands on that tile until their
``sets_flag`` is set, then is gone (the script's ``removeobject``). A beaten
trainer stays where they are; a battle gate is a gate person beside the
trainer whose ``needs_flag`` is the trainer's flag. Trainers battle only when
talked to: trainer sight (pret ``trainer_see.c``) is not ported, so no tile is
closed by a trainer's line of sight.

Scores (``score_labels``) count planner targets: a label's value is minus the
number of targets the shortest finish takes if this label is chosen now
(choosing it counts as one). They are computed on a zone graph (map, walkable
area, flags) by breadth-first search, apart from the check's solver, which
walks tiles with the harness's own blocking rules.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..prompts import GOAL
from ..world import DIRECTION_WORDS, WORKING_WARP_BEHAVIORS, warp_behavior

if TYPE_CHECKING:  # pragma: no cover
    from .worldgen import SimWorld

DIRS = ((0, -1), (0, 1), (-1, 0), (1, 0))
BADGE = "badge"
UNSOLVABLE = 1000  # targets; larger than any world's finish
# A region toward the hidden best target: better than any target that changes
# nothing, worse than the best target itself once it is on screen.
REGION_BONUS = 0.5


@dataclass
class Person:
    """One object event. ``lines``/``waiting``/``after`` are pages ("\\n"
    joins the two lines of a page). ``gives`` is ``item:<NAME>`` (a name from
    ``data.ITEMS``), ``mon:<SPECIES>:<level>`` or ``badge``; ``takes`` is
    ``item:<NAME>``."""

    name: str
    lines: list[str]
    gives: str | None
    needs_flag: str | None
    sets_flag: str | None
    blocks: tuple[int, int] | None
    is_trainer: bool
    # Additions to the shared interface (all defaulted).
    waiting: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)
    asks: str | None = None          # the yes/no page; None = no box
    declined: list[str] = field(default_factory=list)  # after NO
    accepted: list[str] = field(default_factory=list)  # after YES, before a mon gift
    takes: str | None = None
    heals: bool = False              # a nurse: YES heals the party
    local_id: int = 0                # N<local_id> label, set by worldgen
    facing: str = "down"
    role: str = "flavour"            # flavour clue giver receiver gate nurse trainer leader
    graphics: int | None = None      # None: an ordinary person sprite (simulator's choice)
    # A trainer's battle (gTrainers[] fields; battle.trainer_party builds the
    # party): (species, level, iv) per mon, AI flags, TRAINER_CLASS_* suffix,
    # items (always empty: trainer items are refused), F_TRAINER_FEMALE, and
    # the defeat text shown in battle.
    party: tuple[tuple[int, int, int], ...] = ()
    ai_flags: int = 0
    trainer_class: str = ""
    items: tuple[int, ...] = ()
    female: bool = False
    defeat: tuple[str, ...] = ()

    def present(self, flags) -> bool:
        """False once a removable blocker's flag is set."""
        return not (self.blocks is not None and not self.is_trainer
                    and self.sets_flag is not None and self.sets_flag in flags)

    def act(self, flags, yes: bool = True, won: bool = True
            ) -> tuple[list[str], frozenset[str]]:
        """Pages said and the flags afterwards. ``yes`` answers the box,
        ``won`` is a trainer battle's result (the battle itself is Track A's)."""
        flags = frozenset(flags)
        if self.sets_flag is not None and self.sets_flag in flags:
            return list(self.after or self.lines), flags
        if self.needs_flag is not None and self.needs_flag not in flags:
            return list(self.waiting or self.lines), flags
        pages = list(self.lines)
        if self.asks is not None:
            pages.append(self.asks)
            if not yes:
                return pages + list(self.declined), flags
            pages += self.accepted
        if self.is_trainer and not won:
            return pages, flags
        if self.sets_flag is not None:
            flags = flags | {self.sets_flag}
        return pages, flags


Node = tuple[tuple[int, int], tuple[int, int], frozenset]  # map, zone id, flags


class Quest:
    """Flags and exact scores for one world. ``world`` is set by worldgen."""

    def __init__(self, blocks: list[str], steps: list[str],
                 world: "SimWorld | None" = None) -> None:
        self.goal = GOAL
        self.blocks = list(blocks)   # block order, as the chain was built
        self.steps = list(steps)     # flags that count as progress, in order
        self.flags: set[str] = set()
        self.world = world
        self._zones: dict = {}
        self._dist: dict[Node, int] = {}
        self._by_map: dict | None = None

    def done(self) -> bool:
        return BADGE in self.flags

    def progress(self) -> int:
        return sum(1 for flag in self.steps if flag in self.flags)

    # -- zone model ----------------------------------------------------------

    def _people(self, key) -> list[tuple[tuple[int, int], Person]]:
        if self._by_map is None:
            self._by_map = {}
            for (map_key, x, y), person in sorted(self.world.people.items(),
                                                  key=lambda item: item[0]):
                self._by_map.setdefault(map_key, []).append(((x, y), person))
        return self._by_map.get(key, [])

    def _closed(self, key, flags) -> frozenset:
        closed = set()
        for tile, person in self._people(key):
            if person.present(flags):
                closed.add(tile)
        return frozenset(closed)

    def _zone(self, key, start, flags) -> frozenset:
        """Tiles reachable on foot from ``start``: not collision, not a warp,
        not a person. The start tile is always in."""
        mapdata = self.world.maps[key]
        closed = self._closed(key, flags)
        cache = (key, start, closed)
        if cache in self._zones:
            return self._zones[cache]
        warps = {(warp["x"], warp["y"]) for warp in mapdata["warps"]}
        width, height = mapdata["width"], mapdata["height"]
        seen = {start}
        queue = deque([start])
        while queue:
            x, y = queue.popleft()
            for dx, dy in DIRS:
                nx, ny = x + dx, y + dy
                if (nx, ny) in seen or not (0 <= nx < width and 0 <= ny < height):
                    continue
                if mapdata["collision"][ny][nx] == "1" or (nx, ny) in warps \
                        or (nx, ny) in closed:
                    continue
                seen.add((nx, ny))
                queue.append((nx, ny))
        zone = frozenset(seen)
        for tile in zone:
            self._zones[(key, tile, closed)] = zone
        return zone

    def node(self, key, tile, flags) -> Node:
        zone = self._zone(key, tuple(tile), frozenset(flags))
        return key, min(zone, key=lambda t: (t[1], t[0])), frozenset(flags)

    def _edge_tiles(self, key, connection):
        mapdata = self.world.maps[key]
        target = self.world.maps[connection["to"]]
        offset = connection["offset"]
        if connection["direction"] in ("up", "down"):
            y = 0 if connection["direction"] == "up" else mapdata["height"] - 1
            ty = target["height"] - 1 if connection["direction"] == "up" else 0
            low, high = max(0, offset), min(mapdata["width"], offset + target["width"])
            return [((x, y), (x - offset, ty)) for x in range(low, high)]
        x = 0 if connection["direction"] == "left" else mapdata["width"] - 1
        tx = target["width"] - 1 if connection["direction"] == "left" else 0
        low, high = max(0, offset), min(mapdata["height"], offset + target["height"])
        return [((x, y), (tx, y - offset)) for y in range(low, high)]

    def actions(self, node: Node) -> list[tuple[tuple, Node]]:
        """(entity, next node) for every target that can be carried out.

        Entities: ("door", (x, y)), ("exit", direction), ("npc", (x, y)).
        Signs change nothing, so they are left out."""
        key, zone_id, flags = node
        world = self.world
        mapdata = world.maps[key]
        zone = self._zone(key, zone_id, flags)
        out = []
        for warp in mapdata["warps"]:
            if warp_behavior(warp) not in WORKING_WARP_BEHAVIORS:
                continue
            tile = (warp["x"], warp["y"])
            if tile in zone or any((tile[0] + dx, tile[1] + dy) in zone
                                   for dx, dy in DIRS):
                dest_key, dest_tile = world.arrival(key, tile)
                out.append((("door", tile), self.node(dest_key, dest_tile, flags)))
        for connection in mapdata["connections"]:
            pairs = [(here, there) for here, there in self._edge_tiles(key, connection)
                     if here in zone]
            if pairs:
                _, there = min(pairs, key=lambda pair: (pair[0][1], pair[0][0]))
                out.append((("exit", connection["direction"]),
                            self.node(connection["to"], there, flags)))
        closed = self._closed(key, flags)
        warps = {(warp["x"], warp["y"]) for warp in mapdata["warps"]}
        for tile, person in self._people(key):
            if not person.present(flags):
                continue
            stands = [(tile[0] + dx, tile[1] + dy) for dx, dy in DIRS]
            stands = [t for t in stands if t in zone and t not in warps
                      and t not in closed]
            if not stands:
                continue
            _, after = person.act(flags)
            stand = min(stands, key=lambda t: (t[1], t[0]))
            out.append((("npc", tile), self.node(key, stand, after)))
        return out

    def distance(self, node: Node) -> int:
        """Fewest targets from ``node`` to the badge (UNSOLVABLE if none)."""
        if node in self._dist:
            return self._dist[node]
        # Explore everything reachable from here (stopping at nodes already
        # known), then count back from the badge and the known nodes.
        edges: dict[Node, list[Node]] = {}
        queue = deque([node])
        seen = {node}
        while queue:
            current = queue.popleft()
            if current in self._dist or BADGE in current[2]:
                edges[current] = []
                continue
            edges[current] = [nxt for _, nxt in self.actions(current)]
            for nxt in edges[current]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        reverse: dict[Node, list[Node]] = {}
        for source, targets in edges.items():
            for target in targets:
                reverse.setdefault(target, []).append(source)
        buckets: dict[int, list[Node]] = {}
        for n in edges:
            if BADGE in n[2]:
                buckets.setdefault(0, []).append(n)
            elif self._dist.get(n, UNSOLVABLE) < UNSOLVABLE:
                buckets.setdefault(self._dist[n], []).append(n)
        settled: dict[Node, int] = {}
        level = 0
        while buckets:
            for n in buckets.pop(level, []):
                if n in settled:
                    continue
                settled[n] = level
                for source in reverse.get(n, []):
                    if source not in settled:
                        buckets.setdefault(level + 1, []).append(source)
            level += 1
        for n in edges:
            if n not in self._dist:
                self._dist[n] = settled.get(n, UNSOLVABLE)
        return self._dist[node]

    # -- scores ----------------------------------------------------------------

    def score_labels(self, game) -> dict[str, float]:
        """Exact value per CHECKLIST label for the game's current state.

        ``game`` must expose ``map_key`` (tuple), ``x`` and ``y`` (ints) and
        ``points`` (the ``WorldMemory.points(state)`` list for the current
        map, or a method returning it); flags are this quest's ``flags``.
        """
        points = game.points() if callable(game.points) else game.points
        return self.score_labels_at(tuple(game.map_key), game.x, game.y,
                                    self.flags, points)

    def score_labels_at(self, map_key, x: int, y: int, flags,
                        points: list[dict]) -> dict[str, float]:
        """Value per label in ``points`` (``WorldMemory.points`` dicts).

        door/exit/npc: minus (1 + targets left after it); a label that cannot
        be carried out from here, or changes nothing, leaves the state as it
        is. sign: changes nothing. region: as a label that changes nothing,
        except that when no best target is on screen, the region(s) nearest
        (on foot) to a best target score REGION_BONUS better. Blocked edges are
        not targets and get no value.
        """
        flags = frozenset(flags)
        here = self.node(tuple(map_key), (x, y), flags)
        base = self.distance(here)
        stay = -(1.0 + base)
        options = self.actions(here)
        best_entities = [entity for entity, nxt in options
                         if self.distance(nxt) + 1 == base]
        scores: dict[str, float] = {}
        shown = set()
        mapdata = self.world.maps[tuple(map_key)]
        for item in points:
            kind = item["kind"]
            entity = None
            if kind == "door":
                entity = ("door", tuple(item["tile"]))
            elif kind == "npc":
                entity = ("npc", tuple(item["tile"]))
            elif kind == "exit":
                direction = next(d for d, w in DIRECTION_WORDS.items()
                                 if w == item["direction"])
                entity = ("exit", direction)
            if entity is not None:
                shown.add(entity)
                nxt = next((n for e, n in options if e == entity), None)
                scores[item["label"]] = (stay if nxt is None
                                         else -(1.0 + self.distance(nxt)))
            elif kind in ("sign", "region"):
                scores[item["label"]] = stay
        hidden = [entity for entity in best_entities if entity not in shown]
        if hidden and not any(entity in shown for entity in best_entities):
            zone = self._zone(tuple(map_key), self.node(map_key, (x, y), flags)[1],
                              flags)
            goals = set()
            for kind, where in hidden:
                if kind == "exit":
                    connection = next(c for c in mapdata["connections"]
                                      if c["direction"] == where)
                    goals |= {here_tile for here_tile, _ in
                              self._edge_tiles(tuple(map_key), connection)
                              if here_tile in zone}
                else:
                    goals |= {(where[0] + dx, where[1] + dy) for dx, dy in DIRS
                              if (where[0] + dx, where[1] + dy) in zone}
                    if where in zone:
                        goals.add(where)
            steps = _walk_distances(zone, goals)
            regions = {}
            for item in points:
                if item["kind"] != "region":
                    continue
                tiles = [tuple(tile) for tile in item.get("frontier") or [item["tile"]]]
                reach = [steps[tile] for tile in tiles if tile in steps]
                if reach:
                    regions[item["label"]] = min(reach)
            if regions:
                nearest = min(regions.values())
                for label, walk in regions.items():
                    if walk == nearest:
                        scores[label] = stay + REGION_BONUS
        return scores


def _walk_distances(zone, goals) -> dict[tuple[int, int], int]:
    """Steps from every zone tile to the nearest goal tile."""
    dist = {tile: 0 for tile in goals}
    queue = deque(sorted(goals, key=lambda t: (t[1], t[0])))
    while queue:
        x, y = queue.popleft()
        for dx, dy in DIRS:
            tile = (x + dx, y + dy)
            if tile in zone and tile not in dist:
                dist[tile] = dist[(x, y)] + 1
                queue.append(tile)
    return dist
