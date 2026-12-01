"""Checks for the single-target planner (0.9).

Covers set_target parsing/refusals, the target lifecycle, the checklist, the
executor view, kind errors and the stairs loop. Recorded states only.

    .venv/bin/python spike/target_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.journal import Journal  # noqa: E402
from pokellmon.navigation import Navigator  # noqa: E402
from pokellmon.observation import Observation  # noqa: E402
from pokellmon.output import ToolCall, validate_set_target  # noqa: E402
from pokellmon.policy import ScriptedPolicy  # noqa: E402
from pokellmon.runner import Runner, RunConfig  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon.target import (TARGET_EXPIRY, Target,  # noqa: E402
                              checklist_lines, target_done)
from pokellmon.triggers import LOOP_WINDOW, Trigger, loop_trigger  # noqa: E402
from pokellmon.world import WorldMemory  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"


class Check:
    def __init__(self) -> None:
        self.ok = True

    def add(self, label: str, good: bool, detail: str = "") -> None:
        self.ok = self.ok and good
        print(f"{label:34} {'PASS' if good else 'FAIL'} {detail}")


def state_of(emu: Emu, name: str) -> dict:
    emu.load_state(name)
    emu.step(4)
    return read_state(emu)


def parsing(check: Check, emu: Emu) -> None:
    state = state_of(emu, "bedroom")
    world = WorldMemory().update(state, 0)
    points = world.points(state)
    named = {"Pallet Town", "Player's house 1F"}
    spec, error = validate_set_target('set_target("D1", "leave the room")',
                                      points=points, named=named)
    check.add("set_target accepts a label", error is None
              and spec["label"].startswith("D"), f"{spec}")
    place, error = validate_set_target('set_target("Pallet Town", "go outside")',
                                       points=points, named=named)
    check.add("set_target accepts a place", error is None
              and place["kind"] == "place", f"{place}")
    bad = [
        ("unknown label", 'set_target("ZZ9", "x")', "not a target here"),
        ("unknown place", 'set_target("Cerulean City", "x")', "not a target here"),
        ("placeholder", 'set_target("<label>", "x")', "angle brackets"),
        ("empty intent", 'set_target("D1", " ")', "intent must not be empty"),
        ("long intent", f'set_target("D1", "{"x" * 130}")', "at most 120"),
        ("one arg", 'set_target("D1")', "needs two arguments"),
        ("not a call", "go north", "tool call"),
    ]
    for name, text, wanted in bad:
        _, error = validate_set_target(text, points=points, named=named)
        check.add(f"refuses {name}", error is not None and wanted in error,
                  f"{error}")
    edge_points = [{"label": "S", "kind": "edge"}]
    _, error = validate_set_target('set_target("S", "x")', points=edge_points)
    check.add("refuses a blocked edge", error is not None
              and "blocked edge" in error, f"{error}")
    _, error = validate_set_target('set_target("D1", "x")', points=points,
                                   failed={"D1"})
    check.add("refuses a twice-failed target", error is not None
              and "twice" in error, f"{error}")
    # Valid-target menu groups by kind.
    _, error = validate_set_target('set_target("ZZ9", "x")', points=points,
                                   named=named)
    check.add("menu lists kinds", all(word in error for word in
                                      ("door:", "sign:", "places:")), f"{error}")


def lifecycle(check: Check, emu: Emu) -> None:
    up = state_of(emu, "bedroom")
    down = state_of(emu, "route_01_house1f")
    runner = Runner(emu, ScriptedPolicy([]), RunConfig(policy_name="scripted",
                                                       max_steps=1,
                                                       store_prompts=False))
    runner.load_start("bedroom")
    world = runner.world

    door = Target("D1", "leave", (up["map_group"], up["map_num"]), "door",
                  tile=(10, 2))
    runner.target = door
    trigger = runner._advance_target(up, down, ToolCall("go_to", ["D1"]), "ok")
    check.add("door done through go_to", trigger is not None
              and trigger.planner_value == "target done"
              and runner.target_history.entries[-1]["outcome"] == "done",
              f"{trigger.reason if trigger else None}")

    runner.target = Target("D1", "leave", (up["map_group"], up["map_num"]),
                           "door", tile=(10, 2))
    trigger = runner._advance_target(up, down, ToolCall("walk_to", [5, 5]), "ok")
    check.add("map change ends the target", trigger is not None
              and trigger.planner_value == "ended by map change"
              and runner.target_history.entries[-1]["outcome"].startswith(
                  "ended"), f"{trigger.reason if trigger else None}")

    runner.target = Target("N1", "talk", (up["map_group"], up["map_num"]),
                           "npc", tile=(1, 1))
    check.add("npc done when talked", not target_done(
        runner.target, up, world))
    world.record_talk(up, "N1", "hello")
    check.add("npc done after a talk", target_done(runner.target, up, world))

    runner.target = Target("S1", "read", (up["map_group"], up["map_num"]),
                           "sign")
    world.record_read(up, "S1")
    check.add("sign done when read", target_done(runner.target, up, world))

    runner.target = Target("XS", "cross", (up["map_group"], up["map_num"]),
                           "exit")
    world.mark_crossed(up, "XS")
    check.add("edge done when crossed", target_done(runner.target, up, world))

    runner.target = Target("Pallet Town", "go", (up["map_group"],
                                                 up["map_num"]), "place",
                           place="Pallet Town")
    check.add("place done on arrival",
              target_done(runner.target, down, world) is False)
    pallet = dict(down)
    pallet["map_name"] = "Pallet Town"
    check.add("place done with the right name",
              target_done(runner.target, pallet, world))

    runner.target = Target("N7", "talk", (up["map_group"], up["map_num"]),
                           "npc", tile=(1, 1), calls=TARGET_EXPIRY)
    runner.target.calls = TARGET_EXPIRY
    trigger = runner._advance_target(up, up, ToolCall("walk_to", [6, 6]), "ok")
    check.add("expiry ends the target", trigger is not None
              and trigger.planner_value == "expired", f"{trigger}")

    # blocked target
    runner.target = Target("N1", "talk", (up["map_group"], up["map_num"]),
                           "npc", tile=(1, 1))
    trigger = runner._advance_target(
        up, up, ToolCall("target_blocked", ["no path"]), "ok")
    has = any(entry["outcome"].startswith("blocked")
              for entry in runner.target_history.entries)
    check.add("target_blocked ends the target",
              trigger is not None and trigger.planner_value == "target_blocked"
              and has, f"{trigger.reason if trigger else None}")


def checklist(check: Check, emu: Emu) -> None:
    state = state_of(emu, "world_oldman")
    world = WorldMemory().update(state, 0)
    npc = next(item for item in world.points(state) if item["kind"] == "npc")
    sign = next(item for item in world.points(state) if item["kind"] == "sign")
    world.record_talk(state, npc["label"], "Oh, Grandpa! Don't be silly.")
    world.record_talk(state, npc["label"], "Oh, Grandpa! Don't be silly.")
    world.record_read(state, sign["label"])
    lines = checklist_lines(state, world)
    kinds = [line[0] for line in lines]
    order_ok = kinds == sorted(kinds, key=lambda kind: "NSDXE".index(kind))
    talk_line = next((line for line in lines
                      if line.startswith(npc["label"])), "")
    check.add("checklist shows talk facts", "talked 2x" in talk_line
              and "same reply last 2 times" in talk_line
              and "nothing new since" in talk_line, talk_line)
    check.add("checklist fixed order", order_ok, f"{kinds}")
    restored = WorldMemory.from_dict(world.to_dict())
    again = checklist_lines(state, restored)
    check.add("checklist survives save/load", again == lines, "")

    observ = Observation.from_state(
        state, restored, Journal(), 0,
        target={"label": "D1", "kind": "door", "tile": (10, 2),
                "status": "not entered yet", "done": "you go through it"},
        intent="leave the house")
    text = observ.render().text
    check.add("executor shows TARGET and INTENT",
              "TARGET: D1" in text and "INTENT: leave the house" in text
              and "== CHECKLIST ==" in text and "== PLAN" not in text
              and "== CURRENT STEP" not in text, "")
    planner = observ.render_planner("start").text
    check.add("planner has 0.9 blocks",
              "set_target(" in planner and "== TARGET HISTORY ==" in planner
              and "== FAILED PLANS" not in planner
              and "== REPLY SHAPE" not in planner
              and "what_changed" not in planner
              and '"check"' not in planner, "")


def kind_errors(check: Check, emu: Emu) -> None:
    state = state_of(emu, "bedroom")
    world = WorldMemory().update(state, 0)
    nav = Navigator(emu, world)
    result = nav.talk_to("D1")
    check.add("talk_to names the kind and tools",
              result.startswith("error:") and "is a door" in result
              and "talk_to takes N or S labels" in result
              and "go_to takes any label" in result, result)


def stairs(check: Check) -> None:
    entries = []
    for index in range(LOOP_WINDOW):
        entries.append({"step": index,
                        "map_key": "4,1" if index % 2 == 0 else "4,2",
                        "x": 5 + index % 2, "y": 3, "seen": 10, "visited": 2,
                        "flags": "f", "bag": "b", "party": "p",
                        "overworld": True, "talk": None,
                        "first_visit": False})
    fire = loop_trigger(entries, LOOP_WINDOW)
    check.add("stairs loop fires", fire is not None
              and fire.detail["condition"] == "movement",
              fire.reason if fire else "none")
    for entry in entries:
        entry["first_visit"] = True
    check.add("first visits do not fire",
              loop_trigger(entries, LOOP_WINDOW) is None, "")


def done_labels(check: Check) -> None:
    points = [{"label": "D1", "kind": "door", "tile": (5, 8)},
              {"label": "S1", "kind": "sign", "tile": (6, 5)},
              {"label": "N1", "kind": "npc", "tile": (8, 4)},
              {"label": "EE", "kind": "region", "tile": (9, 2)}]
    done = {"D1": "entered", "S1": "read", "N1": "talked to",
            "EE": "reached"}
    for label in ("D1", "S1", "N1", "EE"):
        _, error = validate_set_target(f'set_target("{label}", "x")',
                                       points=points, done=done)
        check.add(f"refuses done {label}", error is not None
                  and "already done in this map visit" in error, f"{error}")


def exhausted_and_place(check: Check, emu: Emu) -> None:
    state = state_of(emu, "world_oldman")
    world = WorldMemory().update(state, 0)
    npc = next(item for item in world.points(state) if item["kind"] == "npc")
    world.record_talk(state, npc["label"], "same words")
    world.record_talk(state, npc["label"], "same words")
    world.record_talk(state, npc["label"], "same words")
    exhausted = world.same_reply(state, npc["label"]) and \
        world.nothing_new(state, npc["label"])
    _, error = validate_set_target(
        f'set_target("{npc["label"]}", "talk")', points=world.points(state),
        exhausted={npc["label"]: "the last two replies were the same"})
    check.add("exhausted talk refused", exhausted and error is not None
              and "exhausted" in error, f"{error}")

    class PlacePolicy(ScriptedPolicy):
        def plan(self, obs):
            return {"label": state["map_name"], "kind": "place", "tile": None,
                    "direction": None, "frontier": [],
                    "place": state["map_name"], "intent": "stay here"}

    runner = Runner(emu, PlacePolicy([]), RunConfig(policy_name="scripted",
                                                    max_steps=1,
                                                    store_prompts=False))
    runner.load_start("world_oldman")
    trigger = Trigger("start", "start", "start")
    runner._replan_step(runner.step, read_state(emu), trigger, ["start"], 0)
    done_immediately = (runner.target is None
                        and runner.target_history.entries[-1]["outcome"] == "done"
                        and runner.pending_triggers
                        and runner.pending_triggers[0].planner_value == "target done")
    check.add("place on the current map is done", done_immediately,
              f"{runner.target_history.entries[-1:]}")
    obs = Observation.from_state(
        read_state(emu), WorldMemory().update(read_state(emu), 0), Journal(), 0)
    check.add("executor prompt shows go_to example",
              'go_to("<label>")' in obs.render().text, "")


def region_endings(check: Check, emu: Emu) -> None:
    pallet = state_of(emu, "route_02_pallet")
    route1 = state_of(emu, "route1_entered2")
    runner = Runner(emu, ScriptedPolicy([]), RunConfig(policy_name="scripted",
                                                       max_steps=1,
                                                       store_prompts=False))
    runner.load_start("route_02_pallet")
    target = Target("EN", "explore", (pallet["map_group"], pallet["map_num"]),
                    "region", direction="north", frontier=[[4, 5]])
    runner.target = target
    not_done = runner._advance_target(pallet, pallet, None, "")
    check.add("region not done on an edge tile", not_done is None,
              f"{not_done}")

    runner.target = Target("EN", "explore",
                           (pallet["map_group"], pallet["map_num"]), "region",
                           direction="north", frontier=[[4, 5]])
    done = runner._advance_target(pallet, route1, None, "")
    check.add("region done on map change", done is not None
              and done.planner_value == "target done", f"{done}")

    runner.target = Target("EN", "explore",
                           (pallet["map_group"], pallet["map_num"]), "region",
                           direction="north", frontier=[[4, 5]])
    blocked = runner._advance_target(
        pallet, pallet, ToolCall("explore", ["up"]),
        "ok: explored 2 tiles up; stopped at a wall")
    check.add("region blocked ending", blocked is not None
              and blocked.planner_value == "target_blocked", f"{blocked}")

    runner.target = Target("EN", "explore",
                           (pallet["map_group"], pallet["map_num"]), "region",
                           direction="north", frontier=[[4, 5]])
    original = runner.world._frontier_map
    runner.world._frontier_map = lambda state: {}
    none_left = runner._advance_target(pallet, pallet, None, "")
    runner.world._frontier_map = original
    check.add("region not done with nothing unseen", none_left is None,
              f"{none_left}")


class RejectPolicy(ScriptedPolicy):
    def __init__(self):
        super().__init__([])
        self.rejected = "error: already done"
        self.last_raw = 'set_target("EW")'

    def plan(self, obs):
        return None


def place_and_reject(check: Check, emu: Emu) -> None:
    from pokellmon.output import validate_planner_reply
    points = [{"label": "D1", "kind": "door", "tile": (10, 2)}]
    named = {"Player's house 1F", "Pallet Town"}
    result, error = validate_planner_reply(
        'plan\nset_target("Player\'s house 1F");', points=points,
        named=named, current_map="Player's house 2F",
        place_links={"Player's house 1F": ["D1"]})
    check.add("place resolves to the door", error is None
              and result["target"]["kind"] == "place"
              and result["target"].get("via") == "D1", f"{error}")
    result, error = validate_planner_reply(
        'set_target("Pallet Town")', points=points, named=named,
        current_map="Player's house 2F",
        place_links={"Pallet Town": ["D1", "XS"]})
    check.add("multiple doors refused", error is not None
              and "more than one exit" in error, f"{error}")

    runner = Runner(emu, RejectPolicy(), RunConfig(policy_name="scripted",
                                                   max_steps=10,
                                                   store_prompts=False))
    runner.load_start("bedroom")
    runner.target = Target("D1", "x", (4, 1), "door", tile=(10, 2))
    runner._replan_step(0, read_state(emu),
                        Trigger("no target", "no target", "no target"), [], 0)
    try:
        runner._replan_step(1, read_state(emu),
                            Trigger("no target", "no target", "no target"),
                            [], 0)
        runner._replan_step(2, read_state(emu),
                            Trigger("no target", "no target", "no target"),
                            [], 0)
        stopped = False
    except StopIteration:
        stopped = True
    check.add("3 identical rejections stop", stopped
              and "repeated the same rejected reply" in runner.stop_reason,
              runner.stop_reason)


def planner_prose(check: Check) -> None:
    from pokellmon.output import validate_planner_reply
    points = [{"label": "D1", "kind": "door", "tile": (5, 8)}]
    named = {"Pallet Town"}
    prose = ('No objective trigger is active yet, so I cannot set an '
             'objective.\nset_target("D1");')
    result, error = validate_planner_reply(prose, points=points, named=named,
                                           current_map="Pallet Town")
    check.add("prose + set_target + ;", error is None
              and result["target"]["label"] == "D1", f"{error}")
    two = ('Note: a new map.\nset_objective("Go to Pallet Town")'
           '\nset_target("D1");')
    result, error = validate_planner_reply(two, points=points, named=named,
                                           allow_objective=True,
                                           current_map="Pallet Town")
    check.add("prose + objective + target", error is None
              and result["objective"]["text"] == "Go to Pallet Town"
              and result["target"]["label"] == "D1", f"{error}")
    plain = 'set_target("D1").'
    result, error = validate_planner_reply(plain, points=points, named=named,
                                           current_map="Pallet Town")
    check.add("trailing period", error is None, f"{error}")


def main() -> None:
    if not ROM.exists():
        print("skip: ROM absent")
        return
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    check = Check()
    parsing(check, emu)
    lifecycle(check, emu)
    checklist(check, emu)
    kind_errors(check, emu)
    stairs(check)
    npc_lifecycle(check, emu)
    target_errors(check, emu)
    warp_timing(check, emu)
    exhausted_and_place(check, emu)
    done_labels(check)
    region_endings(check, emu)
    planner_prose(check)
    place_and_reject(check, emu)
    print("H11 target planner:", "PASS" if check.ok else "FAIL")
    if not check.ok:
        raise SystemExit(1)




def npc_lifecycle(check: Check, emu: Emu) -> None:
    """NPC labels follow live object events; moved/vanished objects behave."""
    state = state_of(emu, "world_oldman")
    world = WorldMemory().update(state, 0)
    items = [item for item in world.points(state) if item["kind"] == "npc"]
    check.add("npc list is live", len(items) >= 1, f"{[i['label'] for i in items]}")
    first = items[0]
    label, tile = first["label"], first["tile"]
    moved = dict(state)
    events = [dict(obj) for obj in state.get("object_events", [])]
    target_index = next(i for i, obj in enumerate(events)
                        if not obj["is_player"] and (obj["x"], obj["y"]) == tile)
    events[target_index]["x"] = tile[0] - 1
    events[target_index]["y"] = tile[1] + 1
    moved["object_events"] = events
    world.update(moved, 1)
    after = [item for item in world.points(moved)
             if item["kind"] == "npc" and item["object_id"]
             == first.get("object_id")]
    moved_ok = bool(after) and after[0]["label"] == label \
        and after[0]["tile"] == (tile[0] - 1, tile[1] + 1)
    check.add("moved npc keeps its label", moved_ok, f"{after}")

    gone = dict(state)
    gone_events = [obj for i, obj in enumerate(events) if i != target_index]
    gone["object_events"] = gone_events
    world.update(gone, 2)
    labels = [item["label"] for item in world.points(gone)
              if item["kind"] == "npc"]
    check.add("vanished npc label removed", label not in labels, f"{labels}")

    target = Target(label, "talk", (state["map_group"], state["map_num"]),
                    "npc", tile=tile, object_id=first.get("object_id"))
    runner = Runner(emu, ScriptedPolicy([]), RunConfig(policy_name="scripted",
                                                       max_steps=1,
                                                       store_prompts=False))
    runner.load_start("world_oldman")
    runner.world = world
    runner.target = target
    trigger = runner._advance_target(gone, gone,
                                     ToolCall("walk_to", [tile[0], tile[1]]),
                                     "ok")
    check.add("vanished target ends", trigger is not None
              and trigger.planner_value == "target_blocked", f"{trigger}")


def target_errors(check: Check, emu: Emu) -> None:
    state = state_of(emu, "world_oldman")
    runner = Runner(emu, ScriptedPolicy([]), RunConfig(policy_name="scripted",
                                                       max_steps=1,
                                                       store_prompts=False))
    runner.load_start("world_oldman")
    npc = next(item for item in runner.world.points(state)
               if item["kind"] == "npc")
    target = Target(npc["label"], "talk",
                    (state["map_group"], state["map_num"]), "npc",
                    tile=npc["tile"], object_id=npc["object_id"])
    runner.target = target
    for _ in range(2):
        trigger = runner._advance_target(
            state, state, ToolCall("talk_to", [npc["label"]]),
            "error: nothing to interact with")
    count = runner.target_failures.count(target.map_key, npc["label"])
    check.add("tool errors count as failures", count >= 2, f"count={count}")

    points = [{"label": npc["label"], "kind": "npc", "tile": npc["tile"]}]
    _, error = validate_set_target(
        f'set_target("{npc["label"]}", "talk")', points=points,
        failed={npc["label"]})
    check.add("failed label is refused", error is not None
              and "twice" in error, f"{error}")


def warp_timing(check: Check, emu: Emu) -> None:
    emu.load_state("bedroom")
    emu.step(4)
    world = WorldMemory().update(read_state(emu), 0)
    nav = Navigator(emu, world)
    result = nav.walk_to(10, 2)
    state = read_state(emu)
    check.add("door walk enters the next map", result.startswith("ok: entered")
              and state["map_name"] == "Player's house 1F", result)

    runner = Runner(emu, ScriptedPolicy(["walk_to(10, 2)"]),
                    RunConfig(policy_name="scripted", max_steps=1,
                              store_prompts=False))
    runner.load_start("bedroom")
    runner.run()
    row = runner.rows[0]
    check.add("observed and executed are logged",
              row.get("observed_map") == "Player's house 2F"
              and row.get("executed_map") == "Player's house 2F"
              and row.get("executed_position") is not None
              and row.get("map") == "Player's house 1F", f"{row.get('observed_map')} -> {row.get('executed_map')} / {row.get('map')}")


if __name__ == "__main__":
    main()
