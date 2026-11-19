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
from pokellmon.triggers import LOOP_WINDOW, loop_trigger  # noqa: E402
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

    runner.target = Target("EE", "explore", (up["map_group"], up["map_num"]),
                           "region", frontier=[[up["x"], up["y"]]])
    check.add("region done on a frontier tile",
              target_done(runner.target, up, world))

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
    world.record_talk(state, "N1", "Oh, Grandpa! Don't be silly.")
    world.record_talk(state, "N1", "Oh, Grandpa! Don't be silly.")
    world.record_read(state, "S1")
    lines = checklist_lines(state, world)
    kinds = [line[0] for line in lines]
    order_ok = kinds == sorted(kinds, key=lambda kind: "NSDXE".index(kind))
    talk_line = next((line for line in lines if line.startswith("N1")), "")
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
    print("H11 target planner:", "PASS" if check.ok else "FAIL")
    if not check.ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
