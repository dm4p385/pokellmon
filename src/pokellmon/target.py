"""Single-target planner model (0.9): target lifecycle, history and checklist.

The planner names one target; the harness decides when it is done. This module
holds the data and the pure checks; the runner owns the wiring.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .maps import MAPS

TARGET_EXPIRY = 15
TARGET_EXPIRY_PLACE = 40
TARGET_HISTORY = 8
CHECKLIST_KINDS = ("npc", "sign", "door", "exit", "edge", "region")
KIND_WORDS = {"npc": "person", "sign": "sign", "door": "door",
              "exit": "edge", "edge": "blocked edge", "region": "area",
              "place": "place"}
# Fixed order: kind, then position (the source example lists N, S, D, E).
KIND_ORDER = {"npc": 0, "sign": 1, "door": 2, "exit": 3, "edge": 4,
              "region": 5}


@dataclass
class Objective:
    text: str
    clue_id: str = ""
    set_step: int = 0
    trigger: str = ""
    source_map: str = ""

    def to_dict(self) -> dict:
        return {"text": self.text, "clue_id": self.clue_id,
                "set_step": self.set_step, "trigger": self.trigger,
                "source_map": self.source_map}

    @classmethod
    def from_dict(cls, data: dict | None) -> "Objective | None":
        if not data:
            return None
        return cls(text=str(data.get("text", "")),
                   clue_id=str(data.get("clue_id", "")),
                   set_step=int(data.get("set_step", 0)),
                   trigger=str(data.get("trigger", "")),
                   source_map=str(data.get("source_map", "")))


@dataclass
class Target:
    label: str
    intent: str
    map_key: tuple[int, int]
    kind: str
    tile: tuple[int, int] | None = None
    direction: str | None = None
    place: str | None = None
    frontier: list[list[int]] = field(default_factory=list)
    object_id: str | None = None
    source_map_key: tuple[int, int] | None = None
    source_map_name: str = ""
    via: str | None = None
    set_step: int = 0
    calls: int = 0
    state: str = "open"          # open | done | expired | ended | blocked
    outcome: str = ""            # done, expired, ended: left map, blocked: ...
    exec_calls: int = 0

    def to_dict(self) -> dict:
        return {"label": self.label, "intent": self.intent,
                "map": list(self.map_key), "kind": self.kind,
                "tile": list(self.tile) if self.tile else None,
                "direction": self.direction, "place": self.place,
                "frontier": self.frontier, "object_id": self.object_id,
                "source_map_key": (list(self.source_map_key)
                                   if self.source_map_key else None),
                "source_map_name": self.source_map_name,
                "via": self.via,
                "set_step": self.set_step,
                "calls": self.calls, "state": self.state,
                "outcome": self.outcome, "exec_calls": self.exec_calls}

    @classmethod
    def from_dict(cls, data: dict) -> "Target":
        return cls(label=data.get("label", ""),
                   intent=data.get("intent", ""),
                   map_key=tuple(data.get("map") or (0, 0)),
                   kind=data.get("kind", "npc"),
                   tile=tuple(data["tile"]) if data.get("tile") else None,
                   direction=data.get("direction"),
                   place=data.get("place"),
                   frontier=list(data.get("frontier") or []),
                   object_id=data.get("object_id"),
                   source_map_key=(tuple(data["source_map_key"])
                                   if data.get("source_map_key") else None),
                   source_map_name=data.get("source_map_name", ""),
                   via=data.get("via"),
                   set_step=int(data.get("set_step", 0)),
                   calls=int(data.get("calls", 0)),
                   state=data.get("state", "open"),
                   outcome=data.get("outcome", ""),
                   exec_calls=int(data.get("exec_calls", 0)))

    @property
    def expired_after(self) -> int:
        return TARGET_EXPIRY_PLACE if self.kind == "place" else TARGET_EXPIRY


class TargetHistory:
    def __init__(self) -> None:
        self.entries: list[dict] = []

    def add(self, target: Target, map_name: str) -> None:
        self.entries.append({
            "label": target.label,
            "map": target.source_map_name or map_name,
            "outcome": target.outcome or target.state,
            "calls": target.exec_calls,
            "intent": target.intent,
        })
        self.entries = self.entries[-TARGET_HISTORY:]

    def lines(self) -> list[str]:
        out = []
        for item in self.entries:
            out.append(f"{item['label']}@{item['map']} · {item['outcome']} "
                       f"· {item['calls']} calls")
        return out

    def to_dict(self) -> list[dict]:
        return list(self.entries)

    @classmethod
    def from_dict(cls, data) -> "TargetHistory":
        history = cls()
        history.entries = list(data or [])[-TARGET_HISTORY:]
        return history


class FailureCounter:
    """Failed or expired targets in this map visit, keyed by map and label."""

    def __init__(self) -> None:
        self.counts: dict[tuple[tuple[int, int], str], int] = {}

    def bump(self, map_key: tuple[int, int], label: str) -> None:
        key = (tuple(map_key), label)
        self.counts[key] = self.counts.get(key, 0) + 1

    def count(self, map_key: tuple[int, int], label: str) -> int:
        return int(self.counts.get((tuple(map_key), label), 0))

    def blocked_targets(self, map_key: tuple[int, int]) -> set[str]:
        return {label for (key, label), count in self.counts.items()
                if key == tuple(map_key) and count >= 2}

    def reset_map(self, map_key: tuple[int, int]) -> None:
        for key in list(self.counts):
            if key[0] != tuple(map_key):
                del self.counts[key]

    def to_dict(self) -> dict:
        return {f"{key[0]},{key[1]}|{label}": count
                for (key, label), count in self.counts.items()}

    @classmethod
    def from_dict(cls, data: dict) -> "FailureCounter":
        counter = cls()
        for token, count in (data or {}).items():
            key, label = token.split("|", 1)
            group, number = key.split(",", 1)
            counter.counts[((int(group), int(number)), label)] = int(count)
        return counter


def target_done(target: Target, state: dict, world) -> bool:
    """Check a target's kind-specific done condition."""
    key = (state["map_group"], state["map_num"])
    if target.kind == "place":
        name = target.place or target.label
        return str(state.get("map_name", "")).strip().upper() == \
            str(name).strip().upper()
    if key != target.map_key:
        # A label target on another map is handled by the map-change ending.
        return False
    if target.kind == "npc":
        if target.object_id and world.npc_object(key, target.object_id) is None:
            return False
        info = world.talk_info(state, target.label)
        return info["count"] > 0
    if target.kind == "sign":
        return world.read_count(state, target.label) > 0
    if target.kind == "door":
        return world.entered(state, target.label)
    if target.kind == "exit":
        return world.crossed(state, target.label)
    if target.kind == "region":
        tile = [state["x"], state["y"]]
        return tile in (target.frontier or [])
    return False


def unchecked_count(state: dict, world, map_key: tuple[int, int]) -> int:
    """How many points on that map are still unchecked (checklist memory)."""
    points = world.points_for_map(map_key)
    total = 0
    for item in points:
        label = item["label"]
        kind = item["kind"]
        if kind == "npc" and world.talk_count(map_key, label) == 0:
            total += 1
        elif kind == "sign" and world.read_count_key(map_key, label) == 0:
            total += 1
        elif kind == "door" and not world.entered_key(map_key, label):
            total += 1
        elif kind == "exit" and not world.crossed_key(map_key, label):
            total += 1
        elif kind == "region" and not world.reached_key(map_key, label):
            total += 1
    return total


def checklist_lines(state: dict, world) -> list[str]:
    """CHECKLIST block for the current map, fixed order (kind then position)."""
    key = (state["map_group"], state["map_num"])
    items = world.points(state)
    items.sort(key=lambda item: (KIND_ORDER.get(item["kind"], 9),
                                 item.get("tile") or (0, 0)))
    lines = []
    for item in items:
        label, kind = item["label"], item["kind"]
        tile = item.get("tile")
        pos = f"({tile[0]},{tile[1]})" if tile else ""
        if kind == "npc":
            text = f"N{label[1:]}  person   {pos}"
            info = world.talk_info(state, label)
            if info["count"]:
                last = info["last"][:60]
                speaker = info.get("speaker") or ""
                if speaker:
                    text += f"   {speaker} ·"
                text += f' talked {info["count"]}x · last: "{last}"'
                if world.same_reply(state, label):
                    text += " · same reply last 2 times"
                if world.nothing_new(state, label):
                    text += " · nothing new since"
            lines.append(text)
        elif kind == "sign":
            count = world.read_count(state, label)
            text = f"{label}  sign     {pos}"
            if count:
                text += f"   read {count}x"
            lines.append(text)
        elif kind == "door":
            text = f"{label}  door     {pos}"
            destination = world.warp_destination_name(state, label)
            if world.entered(state, label):
                text += (f"   -> {destination}" if destination
                         else "   entered")
            else:
                text += (f"   -> {destination}" if destination
                         else "   not entered yet")
            lines.append(text)
        elif kind == "exit":
            crossed = world.crossed(state, label)
            text = (f"{label}  edge     {pos}   crossed" if crossed
                    else f"{label}  edge     {pos}   not crossed")
            lines.append(text)
        elif kind == "edge":
            lines.append(f"{label[0]}  {item['text']}")
        elif kind == "region":
            reached = world.reached(state, label)
            text = f"{label}  {item['text']} {pos}"
            text += " · reached" if reached else " · not reached"
            lines.append(text)
    return lines


def place_name_for_map(state: dict) -> str:
    return MAPS.get((state["map_group"], state["map_num"]), {}).get(
        "name", state.get("map_name", ""))
