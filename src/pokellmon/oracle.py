"""H6 oracle policy: rules that read only the rendered Observation.

The oracle is an arm of the harness, not a model. Generic rules use only
Observation fields; one-off D7 scripted steps and no-cue raw actions are marked
and excluded from training. Static species, move and type tables are general
mechanics, not observation fields.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field

from .data import MOVES, SPECIES, stab_multiplier, type_multiplier
from .maps import MAPS
from .observation import Observation
from .oracle_scripts import INTRO_CALLS, PARCEL_CALLS
from .output import ToolCall, parse_tool_call
from .plan import Plan, Subgoal
from .policy import Policy

HEAL_FRACTION = 0.35
GRIND_LOSS_LEVELS = 2
GRIND_MIN_LEVEL = 10
GRIND_MAX_LEVEL = 14
CENTRE = "Pokemon Center"
WHITEOUT_PLACES = ("Pokemon Center", "Player's house")

SPECIES_BY_NAME = {data["name"].upper(): data for data in SPECIES.values()}
MOVES_BY_NAME = {}
for _move in MOVES.values():
    MOVES_BY_NAME.setdefault(_move["name"].upper(), _move)
MAPS_BY_NAME = {data["name"]: key for key, data in MAPS.items()}


def _field(*names):
    return names


RULES: dict[str, object] = {}


def rule(name: str, fields: tuple[str, ...], scripted: bool = False,
         no_cue: bool = False):
    def decorate(fn):
        fn.rule_name = name
        fn.fields = fields
        fn.scripted = scripted
        fn.no_cue = no_cue
        RULES[name] = fn
        return fn
    return decorate


@dataclass
class MoveView:
    name: str
    pp: int
    max_pp: int


@dataclass
class MonView:
    name: str
    species: str
    level: int
    hp: int
    max_hp: int
    moves: list[MoveView]


@dataclass
class EnemyView:
    name: str
    level: int
    hp_percent: int


@dataclass
class ExitView:
    kind: str
    label: str
    direction: str = ""
    tile: tuple[int, int] | None = None


@dataclass
class MapView:
    name: str
    position: tuple[int, int]
    seen_percent: int
    tiles: dict[tuple[int, int], str]
    exits: list[ExitView]
    frontier: list[tuple[int, int, int]]


PARTY_LINE = re.compile(r"^(.+?) Lv(\d+) HP (\d+)/(\d+)(?: \| (.*))?$")
_MOVE_LINE = re.compile(r"^(.+?) (\d+)/(\d+)$")
_ENEMY_LINE = re.compile(r"^Enemy: (.+?) Lv(\d+) HP (\d+)%$")


@functools.cache
def _parse_mon_line(line: str):
    """One party line as (nickname, species, level, hp, max_hp, moves), or
    None. Pure, so it is cached: the same line recurs across turns."""
    match = PARTY_LINE.match(line)
    if not match:
        return None
    name_part, level, hp, max_hp, moves_text = match.groups()
    nickname = ""
    species = name_part.strip()
    nick_match = re.match(r"^(.+?) \((.+)\)$", name_part.strip())
    if nick_match:
        nickname, species = nick_match.groups()
    moves = []
    for item in (moves_text or "").split(" | "):
        move = _MOVE_LINE.match(item.strip())
        if move:
            moves.append((move.group(1), int(move.group(2)),
                          int(move.group(3))))
    return (nickname, species, int(level), int(hp), int(max_hp), tuple(moves))


def parse_party(obs: Observation) -> list[MonView]:
    party = []
    for line in obs.party:
        parsed = _parse_mon_line(line)
        if parsed is None:
            continue
        nickname, species, level, hp, max_hp, moves = parsed
        party.append(MonView(nickname or species, species.upper(),
                             level, hp, max_hp,
                             [MoveView(*move) for move in moves]))
    return party


def parse_enemy(obs: Observation) -> EnemyView | None:
    match = re.match(r"^Enemy: (.+?) Lv(\d+) HP (\d+)%$", obs.enemy)
    if not match:
        return None
    return EnemyView(match.group(1), int(match.group(2)), int(match.group(3)))


def parse_bag(obs: Observation) -> dict[str, int]:
    bag = {}
    for item in obs.bag:
        match = re.match(r"^(.+?) x(\d+)$", item)
        if match:
            bag[match.group(1)] = int(match.group(2))
    return bag


def parse_map(obs: Observation) -> MapView | None:
    lines = obs.local_map.splitlines()
    if not lines:
        return None
    header = re.match(r"^map (.+?) pos \((\d+), (\d+)\) seen (\d+)%$", lines[0])
    if not header:
        return None
    name = header.group(1)
    pos = (int(header.group(2)), int(header.group(3)))
    seen = int(header.group(4))
    x0, y0 = pos[0] - 7, pos[1] - 4
    tiles: dict[tuple[int, int], str] = {}
    exits: list[ExitView] = []
    frontier: list[tuple[int, int, int]] = []
    for line in lines[1:]:
        row = re.match(r"^\s*(\d+)\s+((?:[.#?PGWIDNS*]\s*)+)$", line)
        if row:
            y = int(row.group(1))
            cells = row.group(2).split()
            for index, cell in enumerate(cells):
                tiles[(x0 + index, y)] = cell
            continue
        if line.startswith("exits: "):
            for item in line[len("exits: "):].split("; "):
                warp = re.match(r"^D\d+ \((\d+), (\d+)\) -> (.+)$", item)
                if warp:
                    exits.append(ExitView("warp", warp.group(3),
                                          tile=(int(warp.group(1)),
                                                int(warp.group(2)))))
                    continue
                connection = re.match(
                    r"^(up|down|left|right) -> (.+)$", item)
                if connection:
                    exits.append(ExitView("connection", connection.group(2),
                                          direction=connection.group(1)))
    # Unexplored regions live in the POINTS block; one tile per direction.
    for line in (obs.points or []):
        match = re.match(
            r"^E([NSEW])\s+unseen area (north|south|east|west)\s+"
            r"(\d+) tiles\s+\((\d+), (\d+)\)$", line)
        if match:
            frontier.append((int(match.group(4)), int(match.group(5)),
                             int(match.group(3))))
    return MapView(name, pos, seen, tiles, exits, frontier)


def latest_text(obs: Observation) -> str:
    if not obs.journal:
        return ""
    text = obs.journal[-1]
    return text.split("] ", 1)[1] if "] " in text else text


@functools.cache
def _move_score_cached(move_name: str, pp: int, mon_species: str,
                       enemy_name: str) -> float:
    data = MOVES_BY_NAME.get(move_name)
    if data is None or data["power"] <= 0 or pp <= 0:
        return 0.0
    enemy_data = SPECIES_BY_NAME.get(enemy_name, {"types": ()})
    mon_data = SPECIES_BY_NAME.get(mon_species, {"types": ()})
    return (data["power"]
            * type_multiplier(data["type"], enemy_data["types"])
            * stab_multiplier(data["type"], mon_data["types"]))


def _move_score(move: MoveView, mon: MonView, enemy: EnemyView) -> float:
    return _move_score_cached(move.name.upper(), move.pp, mon.species.upper(),
                              enemy.name.upper())


def best_move_slot(mon: MonView, enemy: EnemyView) -> int:
    scores = [_move_score(move, mon, enemy) for move in mon.moves]
    if not scores:
        return 1
    return max(range(len(scores)),
               key=lambda index: (scores[index], -index)) + 1


def _failed_targets(obs: Observation) -> set[str]:
    for line in obs.known:
        if line.startswith("Tried and failed here: "):
            return {item.strip() for item in
                    line[len("Tried and failed here: "):].split(";")
                    if item.strip()}
    return set()


def _visited(obs: Observation) -> list[str]:
    for line in obs.known:
        if line.startswith("Visited: "):
            return [name.strip() for name in line[len("Visited: "):].split(",")
                    if name.strip()]
    return []


def _hp_fraction(party: list[MonView]) -> float:
    if not party:
        return 1.0
    mon = party[0]
    return mon.hp / max(1, mon.max_hp)


def _distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


@rule("advance_text", _field("situation"))
def rule_advance(policy: "OraclePolicy", obs: Observation) -> ToolCall | None:
    if obs.situation in ("dialogue", "battle"):
        return ToolCall("advance", [])
    return None


@rule("battle_move", _field("situation", "party", "enemy", "tools"))
def rule_battle(policy: "OraclePolicy", obs: Observation) -> ToolCall | None:
    if obs.situation not in ("battle_menu", "battle_moves"):
        return None
    party = parse_party(obs)
    enemy = parse_enemy(obs)
    if not party or enemy is None:
        return ToolCall("fight", [1]) if "fight" in obs.tools else None
    slot = best_move_slot(party[0], enemy)
    return ToolCall("fight", [slot]) if "fight" in obs.tools else None


@rule("choice_answer", _field("situation", "journal", "recent"))
def rule_choice(policy: "OraclePolicy", obs: Observation) -> ToolCall | None:
    if obs.situation != "choice":
        return None
    text = latest_text(obs).lower()
    if "nickname" in text or "give a nickname" in text:
        return ToolCall("choose", ["no"])
    if "yes" in text or "no" in text:
        return ToolCall("choose", ["no"])
    policy.last_no_cue = True
    return ToolCall("choose", ["no"])


@rule("heal_at_centre", _field("party", "location", "known", "local_map",
                               "position"))
def rule_heal(policy: "OraclePolicy", obs: Observation) -> ToolCall | None:
    party = parse_party(obs)
    if not party or _hp_fraction(party) >= HEAL_FRACTION:
        policy.heal_step = 0
        return None
    if CENTRE in obs.location:
        view = parse_map(obs)
        if view is None:
            return None
        if policy.heal_step == 0:
            target = None
            for (x, y), char in sorted(view.tiles.items()):
                if char != "N":
                    continue
                for dx, dy in ((0, 1), (0, -1), (-1, 0), (1, 0)):
                    tile = (x + dx, y + dy)
                    if view.tiles.get(tile) in (".", "G", "I", "*"):
                        target = (tile, (x, y), (dx, dy))
                        break
                if target:
                    break
            if target is None:
                return None
            policy.heal_target = target[1]
            policy.heal_step = 1
            return ToolCall("walk_to", [target[0][0], target[0][1]])
        if policy.heal_step == 1 and policy.heal_target:
            dx = policy.heal_target[0] - obs.position[0]
            dy = policy.heal_target[1] - obs.position[1]
            direction = ("up" if dy < 0 else "down" if dy > 0
                         else "left" if dx < 0 else "right")
            policy.heal_step = 2
            return ToolCall("face", [direction])
        if policy.heal_step == 2:
            policy.heal_step = 0
            return ToolCall("interact", [])
    centres = [name for name in _visited(obs) if CENTRE in name]
    if centres:
        return ToolCall("walk_to_map", [centres[-1]])
    return None


@rule("grind_after_loss", _field("party", "local_map", "position", "location",
                                 "recent"), scripted=True, no_cue=True)
def rule_grind(policy: "OraclePolicy", obs: Observation) -> ToolCall | None:
    party = parse_party(obs)
    if not party or not policy.grind_mode:
        return None
    mon = party[0]
    if mon.level >= policy.grind_level or _hp_fraction(party) <= 0.5:
        if mon.level >= policy.grind_level:
            policy.grind_mode = False
        return None
    view = parse_map(obs)
    if view is None:
        return None
    grass = [(x, y) for (x, y), char in view.tiles.items() if char == "G"]
    if not grass:
        return None
    target = min(grass, key=lambda tile: _distance(tile, obs.position))
    dx, dy = target[0] - obs.position[0], target[1] - obs.position[1]
    if dx == 0 and dy == 0:
        return None
    direction = ("up" if dy < 0 else "down" if dy > 0
                 else "left" if dx < 0 else "right")
    policy.last_scripted = True
    policy.last_no_cue = True
    return ToolCall("hold_step", [direction, 16])


def _exit_action(policy: "OraclePolicy", obs: Observation, view: MapView,
                 candidates: list[ExitView], visited: set[str]):
    def key(exit_: ExitView):
        if exit_.tile is not None:
            return _distance(exit_.tile, obs.position)
        edge = {"up": (obs.position[0], 0),
                "down": (obs.position[0], 10 ** 6),
                "left": (0, obs.position[1]),
                "right": (10 ** 6, obs.position[1])}[exit_.direction]
        return _distance(edge, obs.position)

    map_key = MAPS_BY_NAME.get(view.name) or MAPS_BY_NAME.get(obs.location)
    data = MAPS.get(map_key) if map_key else None
    failed = _failed_targets(obs)
    for chosen in sorted(candidates, key=key):
        if chosen.kind == "warp" and chosen.tile is not None:
            if (chosen.label in visited and chosen.label != obs.location
                    and ToolCall("walk_to_map", [chosen.label]).render()
                    not in failed):
                return ToolCall("walk_to_map", [chosen.label])
            if data:
                for warp in data["warps"]:
                    if (warp["x"], warp["y"]) != chosen.tile:
                        continue
                    destination = MAPS.get(warp["to"], {}).get("name")
                    if (destination and destination != obs.location
                            and ToolCall("walk_to_map", [destination]).render()
                            not in failed):
                        policy.last_scripted = True
                        policy.last_no_cue = True
                        return ToolCall("walk_to_map", [destination])
            continue
        if chosen.kind == "connection" and data:
            for connection in data["connections"]:
                if connection["direction"] != chosen.direction:
                    continue
                destination = MAPS.get(connection["to"], {}).get("name")
                if (destination and destination != obs.location
                        and ToolCall("walk_to_map", [destination]).render()
                        not in failed):
                    if chosen.label not in visited:
                        policy.last_scripted = True
                        policy.last_no_cue = True
                    return ToolCall("walk_to_map", [destination])
    return None


@rule("take_unvisited_exit", _field("local_map", "location", "position",
                                     "known", "situation"))
def rule_take_unvisited(policy: "OraclePolicy",
                        obs: Observation) -> ToolCall | None:
    if obs.situation != "free":
        return None
    view = parse_map(obs)
    if view is None:
        return None
    visited = set(_visited(obs))
    unvisited = [exit_ for exit_ in view.exits
                 if exit_.label == "unvisited exit"
                 or exit_.label not in visited]
    return _exit_action(policy, obs, view, unvisited, visited)


@rule("take_visited_exit", _field("local_map", "location", "position",
                                   "known", "situation"))
def rule_take_visited(policy: "OraclePolicy",
                      obs: Observation) -> ToolCall | None:
    if obs.situation != "free":
        return None
    view = parse_map(obs)
    if view is None:
        return None
    visited = set(_visited(obs))
    exits = [exit_ for exit_ in view.exits
             if exit_.label in visited and exit_.label != obs.location]
    return _exit_action(policy, obs, view, exits, visited)


@rule("explore_frontier", _field("local_map", "position", "location", "known",
                                 "situation"))
def rule_explore(policy: "OraclePolicy", obs: Observation) -> ToolCall | None:
    if obs.situation != "free":
        return None
    view = parse_map(obs)
    if view is None or not view.frontier:
        return None
    failed = _failed_targets(obs)
    options = [item for item in view.frontier
               if (item[0], item[1]) != obs.position
               and ToolCall("walk_to", [item[0], item[1]]).render()
               not in failed]
    if not options:
        return None
    target = min(options, key=lambda item: (item[2], _distance(
        (item[0], item[1]), obs.position)))
    return ToolCall("walk_to", [target[0], target[1]])


@rule("raw_recovery_step", _field("local_map", "position", "situation"),
      scripted=True, no_cue=True)
def rule_recover(policy: "OraclePolicy", obs: Observation) -> ToolCall | None:
    if obs.situation != "free":
        return None
    view = parse_map(obs)
    if view is None:
        return None
    for direction, (dx, dy) in (("down", (0, 1)), ("up", (0, -1)),
                                ("left", (-1, 0)), ("right", (1, 0))):
        tile = (obs.position[0] + dx, obs.position[1] + dy)
        if view.tiles.get(tile) in (".", "G", "I", "D", "*"):
            policy.last_scripted = True
            policy.last_no_cue = True
            return ToolCall("hold_step", [direction, 16])
    return None


@rule("fallback_interact", _field("situation", "local_map", "position"))
def rule_fallback(policy: "OraclePolicy", obs: Observation) -> ToolCall | None:
    if obs.situation == "free":
        return ToolCall("interact", [])
    if obs.situation in ("menu", "party_menu", "bag_menu"):
        policy.last_no_cue = True
        return ToolCall("advance", [])
    return None


FREE_RULES = (rule_heal, rule_grind, rule_take_unvisited, rule_explore,
              rule_take_visited, rule_recover, rule_fallback)


class OraclePolicy(Policy):
    """A reference player that reads only the Observation."""

    name = "oracle"
    is_model = False

    def __init__(self, script_intro: bool = True, script_parcel: bool = True,
                 stop_at_viridian: bool = False) -> None:
        self.script_intro = script_intro
        self.script_parcel = script_parcel
        self.stop_at_viridian = stop_at_viridian
        self.phase = "intro" if script_intro else "generic"
        self.script_calls = list(INTRO_CALLS) if script_intro else []
        self.script_index = 0
        self.parcel_started = False
        self.grind_mode = False
        self.grind_level = GRIND_MIN_LEVEL
        self.heal_step = 0
        self.heal_target: tuple[int, int] | None = None
        self.prev_location = ""
        self.prev_hp = 1.0
        self.prev_level = 1
        self.last_rule = ""
        self.last_fields: tuple[str, ...] = ()
        self.last_scripted = False
        self.last_no_cue = False
        self.viridian_seen = False

    def peek(self) -> str | None:
        if self.phase in ("intro", "parcel"):
            if self.script_index < len(self.script_calls):
                return parse_tool_call(self.script_calls[self.script_index]).name
        return None

    def _reset_marks(self) -> None:
        self.last_rule = ""
        self.last_fields = ()
        self.last_scripted = False
        self.last_no_cue = False

    def _remember(self, obs: Observation) -> None:
        party = parse_party(obs)
        hp = _hp_fraction(party)
        level = party[0].level if party else 1
        here_whiteout = any(place in obs.location
                            for place in WHITEOUT_PLACES)
        before_whiteout = any(place in self.prev_location
                              for place in WHITEOUT_PLACES)
        if (self.prev_location and not before_whiteout
                and here_whiteout and self.prev_hp < 0.5
                and hp >= 0.99):
            self.grind_mode = True
            self.grind_level = min(GRIND_MAX_LEVEL,
                                   max(GRIND_MIN_LEVEL,
                                       self.prev_level + GRIND_LOSS_LEVELS))
        if self.grind_mode and level >= self.grind_level:
            self.grind_mode = False
        self.prev_location = obs.location
        self.prev_hp = hp
        self.prev_level = level

    def _script_call(self) -> ToolCall | None:
        if self.script_index >= len(self.script_calls):
            return None
        call = parse_tool_call(self.script_calls[self.script_index])
        self.script_index += 1
        self.last_rule = "d7_" + self.phase
        self.last_fields = ("location", "position", "party", "journal")
        self.last_scripted = True
        if self.script_index >= len(self.script_calls):
            if self.phase == "intro":
                self.phase = "parcel_wait"
            elif self.phase == "parcel":
                self.phase = "generic"
        return call

    def act(self, obs: Observation) -> ToolCall:
        self._reset_marks()
        self._remember(obs)
        if obs.location == "Viridian City":
            self.viridian_seen = True
            if self.stop_at_viridian:
                raise StopIteration("oracle reached Viridian")
        if self.phase == "intro":
            call = self._script_call()
            if call is not None:
                return call
            self.phase = "parcel_wait"
        if self.phase == "parcel_wait":
            self.phase = "generic"
        if (self.script_parcel and self.phase == "generic"
                and not self.parcel_started and self.viridian_seen
                and obs.location == "Viridian City"):
            self.phase = "parcel"
            self.script_calls = list(PARCEL_CALLS)
            self.script_index = 0
            self.parcel_started = True
            call = self._script_call()
            if call is not None:
                return call
            self.phase = "generic"
        if self.phase == "parcel":
            call = self._script_call()
            if call is not None:
                return call
            self.phase = "generic"

        for candidate in (rule_battle, rule_choice, rule_advance):
            call = candidate(self, obs)
            if call is not None:
                self.last_rule = candidate.rule_name
                self.last_fields = candidate.fields
                return call
        if obs.situation == "free":
            for candidate in FREE_RULES:
                call = candidate(self, obs)
                if call is not None:
                    self.last_rule = candidate.rule_name
                    self.last_fields = candidate.fields
                    return call
        for candidate in (rule_fallback,):
            call = candidate(self, obs)
            if call is not None:
                self.last_rule = candidate.rule_name
                self.last_fields = candidate.fields
                return call
        self.last_no_cue = True
        return ToolCall("advance", [])

    def plan(self, obs: Observation) -> Plan:
        return Plan(
            goal=obs.goal,
            strategy=("Explore the nearest unseen exit, fight only when "
                      "necessary, and heal when HP is low."),
            subgoals=[Subgoal("Reach a place you have not visited",
                              "reach_new_map")],
            steps=["Take the nearest unseen exit.",
                   "Fight wild battles only when necessary.",
                   "Heal when HP is low."])
