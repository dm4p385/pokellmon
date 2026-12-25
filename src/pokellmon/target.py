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
              "place": "place", "tile": "tile"}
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
    set_step: int = 0
    calls: int = 0
    state: str = "open"          # open | done | expired | ended | blocked
    outcome: str = ""            # done, expired, ended: left map, blocked: ...
    exec_calls: int = 0
    # Executor calls that went at this target (not named elsewhere).
    attempts: int = 0

    def to_dict(self) -> dict:
        return {"label": self.label, "intent": self.intent,
                "map": list(self.map_key), "kind": self.kind,
                "tile": list(self.tile) if self.tile else None,
                "direction": self.direction, "place": self.place,
                "frontier": self.frontier, "object_id": self.object_id,
                "source_map_key": (list(self.source_map_key)
                                   if self.source_map_key else None),
                "source_map_name": self.source_map_name,
                "set_step": self.set_step,
                "calls": self.calls, "state": self.state,
                "outcome": self.outcome, "exec_calls": self.exec_calls,
                "attempts": self.attempts}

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
                   set_step=int(data.get("set_step", 0)),
                   calls=int(data.get("calls", 0)),
                   state=data.get("state", "open"),
                   outcome=data.get("outcome", ""),
                   exec_calls=int(data.get("exec_calls", 0)),
                   attempts=int(data.get("attempts", 0)))

    @property
    def expired_after(self) -> int:
        return TARGET_EXPIRY_PLACE if self.kind == "place" else TARGET_EXPIRY


class TargetHistory:
    def __init__(self) -> None:
        self.entries: list[dict] = []

    def add(self, target: Target, map_name: str,
            step: int | None = None) -> None:
        """``step`` (facts_not_verdicts) is when it ended, told instead of a
        bare "done"."""
        self.entries.append({
            "kind": target.kind,
            "tile": list(target.tile) if target.tile else None,
            "label": target.label,
            "map": target.source_map_name or map_name,
            "outcome": target.outcome or target.state,
            "calls": target.exec_calls,
            "intent": target.intent,
            **({"step": step} if step is not None else {}),
        })
        self.entries = self.entries[-TARGET_HISTORY:]

    def lines(self, world=None) -> list[str]:
        out = []
        for item in self.entries:
            if item.get("kind") == "region" or (
                    item["label"][:1] == "E" and len(item["label"]) == 2):
                # An area label is a direction whose tiles change: say where
                # it went, never "EN done" for a later, different area.
                word = {"N": "north", "S": "south", "E": "east",
                        "W": "west"}.get(item["label"][1:2], "")
                tile = item.get("tile")
                where = f" to ({tile[0]},{tile[1]})" if tile else ""
                outcome = ("" if item["outcome"] == "done"
                           else f" · {item['outcome']}")
                out.append(f"area {word}@{item['map']} · explored{where}"
                           f"{outcome} · {item['calls']} calls")
                continue
            outcome = item["outcome"]
            if item.get("step") is not None and outcome == "done":
                verb = {"npc": "talked to", "sign": "read"}.get(
                    item.get("kind"), "reached")
                outcome = f"{verb} at step {item['step']}"
            label = item["label"]
            if world is not None and item.get("kind") == "npc":
                name = world.render_name_for_map_name(item["map"], label)
                if name:
                    label = f"{label} ({name})"
            out.append(f"{label}@{item['map']} · {outcome} "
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
        if world.facts:
            return world.talked_since(key, target.label, target.set_step)
        return world.talk_done(key, target.label)
    if target.kind == "sign":
        return world.read_count(state, target.label) > 0
    if target.kind in ("door", "exit"):
        # Done only by going through, which changes map and is handled by the
        # map-change ending. The entered/crossed marks remember earlier
        # visits and must not end a new target (seen: the lab exit "done"
        # one step after it was chosen, the player still inside).
        return False
    if target.kind == "region":
        # Done when that direction has nothing unseen left (its label is gone
        # from the list), not on reaching the first border tile: v028 step
        # 208 ended EN at (12,3), two rows short of the north edge.
        return not any(item["kind"] == "region" and item["label"] == target.label
                       for item in world.points(state))
    return False


def unchecked_labels(world, map_key: tuple[int, int]) -> list[str]:
    """Points remembered from a map's last visit that are not done yet."""
    labels = []
    for item in world.points_for_map(map_key):
        label = item["label"]
        kind = item["kind"]
        if ((kind == "npc" and not world.talk_done(map_key, label))
                or (kind == "sign" and world.read_count_key(map_key, label) == 0)
                or (kind == "door" and not world.entered_key(map_key, label)
                    and "unvisited" in item.get("text", ""))
                or (kind == "exit" and not world.crossed_key(map_key, label))
                or kind == "region"):
            labels.append(f"{KIND_WORDS[kind]} {label}")
    return labels


QUIET_VISITS_SHOWN = 2  # one quiet return is normal; two is a pattern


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
            text = f"N{label[1:]}  {item.get('looks', 'person')}   {pos}"
            if item.get("off_screen"):
                text += "  (off screen now; this is where you last saw them)"
            shown_name = world.render_name(key, label)
            if shown_name:
                text += f"  {shown_name}"
            info = world.talk_info(state, label)
            if info["count"]:
                last = info["last"][:60]
                speaker = info.get("speaker") or ""
                if speaker and not shown_name:
                    text += f"   {speaker} ·"
                elif shown_name:
                    text += " ·"
                text += f' talked {info["count"]}x · last: "{last}"'
                # A new scene since the last talk makes the old reply stale
                # (sft_v3e2_primer1 step 207: the balls before Oak's scene).
                # Facts mode only: the old wording replays byte for byte.
                scene_since = world.facts and (int(info.get("scene", 0))
                                               != world.scenes.get(key, 0))
                if world.same_reply(state, label) and not scene_since:
                    text += " · same reply last 2 times"
                if world.nothing_new(state, label) and not scene_since:
                    text += " · nothing new since"
                if world.facts:
                    # Facts, not verdicts: when, not whether it is done.
                    step = info.get("step")
                    if step is not None:
                        text = text.replace(
                            f'talked {info["count"]}x',
                            f'talked {info["count"]}x'
                            + (" at" if info["count"] == 1 else ", last at")
                            + f" step {step}", 1)
                    if scene_since:
                        text += " · a new scene played since"
                elif world.talk_done(key, label):
                    text += " · done"
                else:
                    text += " · a new scene played since"
            lines.append(text)
        elif kind == "sign":
            count = world.read_count(state, label)
            text = f"{label}  sign     {pos}"
            if count:
                # Facts, not verdicts: how often, not "done".
                text += (f"   read {count}x" if world.facts
                         else f"   read {count}x · done")
            lines.append(text)
        elif kind == "door":
            text = f"{label}  door     {pos}"
            destination = world.warp_destination_name(state, label)
            building = world.building_at(state, label)
            if building and not destination:
                text += f"   {building}, by its sign ·"
            if world.entered(state, label):
                text += (f"   -> {destination}" if destination
                         else "   entered")
            else:
                text += (f"   -> {destination}" if destination
                         else "   not entered yet")
            warp = world.warp_for(state, label)
            target = tuple(warp["to"]) if warp and destination else None
            if target and world.map_arrivals.get(target):
                text += f" · visited {world.map_arrivals[target]}x"
                quiet = world.quiet_visits(target)
                if quiet >= QUIET_VISITS_SHOWN:
                    text += f" · nothing new read there in the last {quiet} visits"
            arrival = world.arrival_for(state)
            if arrival and arrival.get("dest_label") == label:
                text += " · you came out of here"
            lines.append(text)
        elif kind == "exit":
            crossed = world.crossed(state, label)
            text = (f"{label}  edge     {pos}   crossed" if crossed
                    else f"{label}  edge     {pos}   not crossed")
            lines.append(text)
        elif kind == "edge":
            lines.append(f"{label[0]}  {item['text']}")
        elif kind == "region":
            lines.append(f"{label}  {item['text']} {pos}")
    return lines


def place_name_for_map(state: dict) -> str:
    return MAPS.get((state["map_group"], state["map_num"]), {}).get(
        "name", state.get("map_name", ""))
