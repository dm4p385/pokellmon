"""H7 planner triggers for the H5 runner.

The trigger rules are pure functions over recorded state, progress events and
recent decisions. The runner calls the planner once when any trigger fires and
logs every exact reason.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from .journal import INSTRUCTION
from .maps import resolve
from .output import ToolCall
from .world import ROUND_TRIPS_SHOWN

STALL_WINDOW = 12
STALL_COUNT = 4
# Frozen loop-check constants (calibrated on the 0.7 seed logs, see
# spike/loop_calibration.txt).
LOOP_WINDOW = 20
LOOP_TILES = 3
TALK_REPEAT = 3
PLANNER_PRIORITY = ("whiteout", "target_blocked", "stall", "expired",
                    "target done", "ended by map change", "new text",
                    "no target", "start")


@dataclass
class Trigger:
    kind: str
    reason: str
    planner_value: str
    detail: dict = field(default_factory=dict)


def action_signature(state: dict) -> str:
    """Map, position, situation and a hash of party HP and flags."""
    data = {
        "map": [state["map_group"], state["map_num"]],
        "position": [state["x"], state["y"]],
        "situation": state["situation"],
        "party": [[mon["name"], mon["hp"], mon["max_hp"]]
                  for mon in state.get("party", [])],
        "flags": state.get("flags", {}),
    }
    return hashlib.sha256(
        json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def _facing(state: dict) -> int | None:
    for obj in state.get("object_events", []):
        if obj.get("is_player"):
            return obj.get("facing")
    return None


def target_key(call: ToolCall, state: dict) -> str:
    """A stable identity for the target of one decision."""
    map_key = f"{state['map_group']},{state['map_num']}"
    if call.name == "walk_to" and len(call.args) == 2:
        return f"walk_to@{map_key}:{call.args[0]},{call.args[1]}"
    if call.name == "walk_to_map" and call.args:
        return f"walk_to_map@{map_key}:{call.args[0]}"
    if call.name == "interact":
        return (f"interact@{map_key}:{state['x']},{state['y']}:"
                f"{_facing(state)}")
    return f"{call.name}({','.join(str(arg) for arg in call.args)})"


def stall_trigger(decisions: list[dict], step: int) -> Trigger | None:
    """Same signature 4 or more times in the last 12 decisions."""
    window = decisions[-STALL_WINDOW:]
    counts: dict[str, list[int]] = {}
    for index, decision in enumerate(window):
        counts.setdefault(decision["signature"], []).append(index)
    repeating = [(len(indices), signature, indices)
                 for signature, indices in counts.items()
                 if len(indices) >= STALL_COUNT]
    if not repeating:
        return None
    count, signature, indices = max(repeating, key=lambda item: (item[0], item[2][-1]))
    return Trigger(
        "stall",
        f"stall: signature {signature} x{count} in {len(window)} decisions",
        "stall",
        {"signature": signature, "count": count, "step": step,
         "first": window[indices[0]]["step"],
         "last": window[indices[-1]]["step"]},
    )


def loop_trigger(history: list[dict], step: int) -> Trigger | None:
    """The 20-decision movement loop or the 3rd repeated talk."""
    window = [item for item in history if item.get("overworld")][-LOOP_WINDOW:]
    if len(window) == LOOP_WINDOW:
        tiles = {(item["map_key"], item["x"], item["y"]) for item in window}
        maps = {item["map_key"] for item in window}
        first_visits = any(item.get("first_visit") for item in window)
        map_ok = ((len(maps) == 1)
                  or (len(maps) == 2 and not first_visits))
        stable = (len(tiles) <= LOOP_TILES and map_ok
                  and len({item["seen"] for item in window}) == 1
                  and len({item["visited"] for item in window}) == 1
                  and len({item["flags"] for item in window}) == 1
                  and len({item["bag"] for item in window}) == 1
                  and len({item["party"] for item in window}) == 1)
        if stable:
            return Trigger(
                "stall",
                f"stall: movement loop, {len(tiles)} tiles in "
                f"{LOOP_WINDOW} calls, 0 new",
                "stall",
                {"condition": "movement", "tiles": len(tiles),
                 "window": LOOP_WINDOW, "step": step})
    talks = [item for item in history if item.get("talk")]
    if talks:
        label, text = talks[-1]["talk"]
        same = [item for item in talks if item["talk"][0] == label]
        if len(same) >= TALK_REPEAT:
            first, last = same[0], same[-1]
            stable = (first["flags"] == last["flags"]
                      and first["bag"] == last["bag"]
                      and same[-2]["talk"][1] == text)
            if stable and same[-3]["talk"][1] == text:
                return Trigger(
                    "stall",
                    f"stall: talk repeat {label} x{len(same)}",
                    "stall",
                    {"condition": "talk", "label": label, "count": len(same),
                     "step": step})
    return None


def party_wiped(state: dict) -> bool:
    party = state.get("party") or []
    return bool(party) and all(mon["hp"] <= 0 for mon in party)


def whiteout_trigger(before: dict, after: dict, call: ToolCall | None,
                     fainted: bool) -> Trigger | None:
    """A forced return to a Centre or the player's house after a wipe."""
    if not fainted:
        return None
    if after.get("map_name") == before.get("map_name"):
        return None
    if not any(place in after.get("map_name", "")
               for place in ("Pokemon Center", "Player's house")):
        return None
    if call is not None and call.name == "walk_to_map" and call.args:
        target = resolve(str(call.args[0]))
        if target is not None and target == (after["map_group"],
                                             after["map_num"]):
            return None
        if str(call.args[0]).strip().upper() == after.get("map_name", "").strip().upper():
            return None
    return Trigger("whiteout", f"whiteout: {after['map_name']}", "whiteout",
                   {"map": after["map_name"]})


def failed_twice(previous: dict | None, current: dict) -> Trigger | None:
    """The same target failed twice in a row."""
    if previous is None:
        return None
    if previous["target"] != current["target"]:
        return None
    if not (previous["result"].startswith("error:")
            and current["result"].startswith("error:")):
        return None
    return Trigger(
        "same target failed twice",
        f"same target failed twice: {current['target']}",
        "step failed twice",
        {"target": current["target"], "step": current["step"]},
    )


def whiteout_from_call(before: dict, after: dict, call: ToolCall) -> bool:
    """A Centre entry that the player did not ask to make by name."""
    if not any(place in after.get("map_name", "")
               for place in ("Pokemon Center", "Player's house")):
        return False
    if after.get("map_name") == before.get("map_name"):
        return False
    if call.name == "walk_to_map" and call.args:
        target = resolve(str(call.args[0]))
        if target is not None and target == (after["map_group"],
                                             after["map_num"]):
            return False
        wanted = str(call.args[0]).strip().upper()
        if wanted == after.get("map_name", "").strip().upper():
            return False
    return True


def subgoal_triggers(newly_done: list) -> list[Trigger]:
    return [Trigger("subgoal done", f"subgoal done: {subgoal.text}",
                    "subgoal done", {"text": subgoal.text,
                                     "check": subgoal.check})
            for subgoal in newly_done]


def _key_item_names(state: dict) -> set[str]:
    names = set()
    for pocket in ("key_items", "tm_hm"):
        for slot in state.get("bag", {}).get(pocket, []):
            if slot.get("quantity", 0) > 0:
                names.add(slot.get("name"))
    return names


def progress_triggers(progress: list[dict], after: dict) -> list[Trigger]:
    """New badge, key item/TM, map or journal instruction."""
    key_items = _key_item_names(after)
    triggers = []
    for event in progress:
        if event.get("type") == "new_badge":
            triggers.append(Trigger(
                "new badge", f"new badge: {event['after']}", "progress", event))
        elif event.get("type") == "new_item" and event.get("item") in key_items:
            triggers.append(Trigger(
                "new key item", f"new key item: {event['item']}", "progress",
                event))
        elif event.get("type") == "new_map":
            triggers.append(Trigger(
                "new map", f"new map: {event['map']}", "progress", event))
        elif event.get("type") == "new_journal":
            for entry in event.get("entries", []):
                if INSTRUCTION.search(entry.get("text", "")):
                    text = " ".join(entry["text"].split())
                    triggers.append(Trigger(
                        "new journal instruction",
                        f"new journal instruction: {text[:80]}", "progress",
                        entry))
                    break
    return triggers


def choose_primary(triggers: list[Trigger]) -> Trigger:
    for value in PLANNER_PRIORITY:
        for trigger in triggers:
            if trigger.planner_value == value:
                return trigger
    return triggers[0]


def round_trip_trigger(world, step: int) -> Trigger | None:
    """Each third round trip between the same two maps with no new text."""
    trip = world.round_trip()
    if (trip is None or trip["last"] != step
            or trip["changes"] % (2 * ROUND_TRIPS_SHOWN)):
        return None
    return Trigger(
        "stall", f"stall: back and forth {trip['from']} <-> {trip['to']} "
        f"{trip['trips']} times, no new text", "stall",
        {"condition": "round trip", "trips": trip["trips"], "step": step})


@dataclass
class StallGuard:
    """Two stall replans without progress mark the run stalled."""

    stall_replans: int = 0
    progress_since_stall: bool = True
    stalled: bool = False

    def on_progress(self) -> None:
        self.progress_since_stall = True

    def on_stall(self) -> bool:
        stalled_now = self.stall_replans > 0 and not self.progress_since_stall
        self.stall_replans += 1
        self.progress_since_stall = False
        if stalled_now:
            self.stalled = True
        return stalled_now
