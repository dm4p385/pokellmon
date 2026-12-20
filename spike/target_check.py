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
from pokellmon.grounding import validate_objective  # noqa: E402
from pokellmon.journal import Journal  # noqa: E402
from pokellmon.navigation import Navigator  # noqa: E402
from pokellmon.observation import Observation  # noqa: E402
from pokellmon.output import ToolCall, validate_set_target  # noqa: E402
from pokellmon.policy import ScriptedPolicy  # noqa: E402
from pokellmon.runner import Runner, RunConfig, settle_after_warp  # noqa: E402
from pokellmon.state import NEW_GAME, TEXT_STATE, read_state  # noqa: E402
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
    check.add("menu lists kinds, never places",
              all(word in error for word in ("door:", "sign:"))
              and "places:" not in error, f"{error}")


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
    at_door = runner._advance_target(
        pallet, pallet, ToolCall("explore", ["up"]),
        "ok: explored 0 tiles up; stopped at a door or warp")
    check.add("region blocked at a door", at_door is not None
              and at_door.planner_value == "target_blocked", f"{at_door}")

    runner.target = Target("EN", "explore",
                           (pallet["map_group"], pallet["map_num"]), "region",
                           direction="north", frontier=[[4, 5]])
    original = runner.world._frontier_map
    runner.world._frontier_map = lambda state: {}
    none_left = runner._advance_target(pallet, pallet, None, "")
    runner.world._frontier_map = original
    check.add("region done once nothing unseen is left that way",
              none_left is not None
              and none_left.planner_value == "target done", f"{none_left}")

    here = [pallet["x"], pallet["y"]]
    runner.target = Target("EN", "explore",
                           (pallet["map_group"], pallet["map_num"]), "region",
                           direction="north", frontier=[here])
    reached = runner._advance_target(pallet, pallet, None, "")
    check.add("region not done on its first tile while it is still listed",
              reached is None, f"{reached}")
    # EN only means "north of the player": a later north area is new ground.
    listed = [line for line in checklist_lines(pallet, runner.world)
              if line.startswith("E")]
    check.add("a listed region is never shown done",
              listed and not any("done" in line for line in listed),
              f"{listed}")


class RejectPolicy(ScriptedPolicy):
    """A model whose replies are always rejected, each with different text."""

    is_model = True

    def __init__(self):
        super().__init__([])
        self.plans = 0
        self.acts = 0

    def act(self, obs):
        # The executor keeps acting between rejected plans.
        self.acts += 1
        return ToolCall("face", ["down"])

    def plan(self, obs):
        self.plans += 1
        self.last_raw = f"I think about it ({self.plans}).\nset_target(\"EW\")"
        self.rejected = "error: EW is already done in this map visit"
        self.last_repaired = True
        self.first_raw = f"first try {self.plans}"
        self.first_rejected = "error: first refusal"
        self.last_tokens_in, self.last_tokens_out = 100, 10
        return None


def place_and_reject(check: Check, emu: Emu) -> None:
    from pokellmon.output import validate_planner_reply
    points = [{"label": "D1", "kind": "door", "tile": (10, 2),
               "text": "door -> Player's house 1F"}]
    named = {"Player's house 1F", "Pallet Town"}
    _, error = validate_planner_reply(
        'set_target("Player\'s house 1F")', points=points, named=named,
        current_map="Player's house 2F")
    check.add("cross-map place refused, naming the door that leads there",
              error is not None and "D1 leads there" in error
              and "places:" not in error, f"{error}")
    _, error = validate_planner_reply(
        'set_target("Player\'s house 2F")', points=points, named=named,
        current_map="Player's house 2F", done_places={"Player's house 2F"})
    check.add("the current map as a done place says you are in it",
              error is not None and "already in Player's house 2F" in error,
              f"{error}")

    _, error = validate_planner_reply(
        'set_target("Player\'s house 2F")', points=points, named=named,
        current_map="Player's house 2F")
    check.add("the current map is never a target, done or not",
              error is not None and "already in Player's house 2F" in error,
              f"{error}")

    # Rejected replies that differ every time must still end the run, and
    # every rejected call must be logged and counted.
    policy = RejectPolicy()
    runner = Runner(emu, policy, RunConfig(policy_name="reject", max_steps=6,
                                           store_prompts=False,
                                           real_time=False))
    runner.load_start("bedroom")
    summary = runner.run()
    rows = runner.rows
    logged = all(row.get("planner_rejected") and row.get("planner_raw")
                 and row.get("planner_prompt")
                 and row.get("planner_first_rejected")
                 for row in rows if row["planner_called"])
    check.add("rejections never stop the run", policy.plans > 3
              and summary["stop_reason"] == "max steps",
              f"calls={policy.plans} stop={summary['stop_reason']!r}")
    planned = [row for row in rows if row["planner_called"]]
    tried = runner.failures.get("Player's house 2F", [])
    check.add("refused targets kept in tried-and-failed",
              any('set_target("EW")' in item for item in tried), f"{tried}")
    check.add("rejected calls logged on rows",
              len(planned) == policy.plans and logged, f"rows={len(planned)}")
    check.add("rejected calls counted",
              summary["model_calls"] == 2 * policy.plans + policy.acts
              and summary["planner_rejects"] == policy.plans
              and summary["planner_calls"] == policy.plans,
              f"model_calls={summary['model_calls']} "
              f"rejects={summary['planner_rejects']}")


def fog_names(check: Check, emu: Emu) -> None:
    """No unvisited map name appears anywhere in a fresh planner prompt."""
    from pokellmon.maps import MAPS
    for name in ("bedroom", "pallet_town"):
        state = state_of(emu, name)
        world = WorldMemory().update(state, 0)
        text = Observation.from_state(state, world, Journal(), 0) \
            .render_planner("start").text
        hidden = sorted({info["name"] for key, info in MAPS.items()
                         if key not in world.visited
                         and info["name"] != state["map_name"]
                         and info["name"] in text})
        check.add(f"no unvisited names ({name})", not hidden, f"{hidden}")


def arrival_marker(check: Check, emu: Emu) -> None:
    """The door the player came out of is marked, and only that door."""
    emu.load_state("bedroom")
    nav = Navigator(emu)
    world = WorldMemory()
    upstairs = read_state(emu)
    world.update(upstairs, 0)
    nav.walk_to(10, 2)
    emu.step(30)
    downstairs = read_state(emu)
    world.update(downstairs, 1)
    world.set_arrival(upstairs, downstairs, "D1", 1)
    lines = checklist_lines(downstairs, world)
    marked = [line for line in lines if "you came out of here" in line]
    check.add("arrival marks the stairs", len(marked) == 1
              and marked[0].startswith("D4") and "(10,2)" in marked[0],
              f"{marked}")
    nav.walk_to_map("Pallet Town")
    emu.step(120)
    outside = read_state(emu)
    world.update(outside, 2)
    world.set_arrival(downstairs, outside, "D2", 2)
    marked = [line for line in checklist_lines(outside, world)
              if "you came out of here" in line]
    inside = [line for line in checklist_lines(downstairs, world)
              if "you came out of here" in line]
    check.add("arrival marker moves with the player", len(marked) == 1
              and not inside, f"{marked} inside={inside}")


def warp_settle(check: Check, emu: Emu) -> None:
    """The text flicker after a door is not dialogue; a real box still is."""
    runner = Runner(emu, ScriptedPolicy([]), RunConfig(policy_name="scripted",
                                                       max_steps=1,
                                                       store_prompts=False))
    runner.load_start("bedroom")
    nav = Navigator(emu)
    nav.walk_to(10, 2)
    nav.walk_to_map("Pallet Town")
    settled = settle_after_warp(emu)
    check.add("door arrival settles to free", settled["situation"] == "free"
              and settled["map_name"] == "Pallet Town",
              f"{settled['situation']} {settled['map_name']}")
    runner.load_start("sign_open")
    settled = settle_after_warp(emu)
    check.add("a real text box survives the settle",
              settled["situation"] == "dialogue", settled["situation"])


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
                                           current_map="Pallet Town")
    check.add("prose + objective + target", error is None
              and result["objective"]["text"] == "Go to Pallet Town"
              and result["target"]["label"] == "D1", f"{error}")
    plain = 'set_target("D1").'
    result, error = validate_planner_reply(plain, points=points, named=named,
                                           current_map="Pallet Town")
    check.add("trailing period", error is None, f"{error}")


def compass_words(check: Check) -> None:
    # deepseek_flash_v030: CHECKLIST says north and south, explore said up.
    from pokellmon.output import validate_tool_call
    call, error = validate_tool_call('explore("north")', situation="free",
                                     offered=["explore"])
    check.add("explore takes a compass word", error is None
              and call.args == ["up"], f"{error} {call}")


def choice_keeps_talk_open(check: Check) -> None:
    # qwen35_9b_v030 step 308: the ball's yes/no box ended the talk, so N5
    # was done and the planner asked before the answer was given.
    journal = Journal()
    base = {"map_name": "Oak's lab", "map_group": 4, "map_num": 3, "x": 7,
            "y": 4, "text_valid": True, "text_ready": True,
            "text_active": True, "text_source": "field", "text_page": 0}
    journal.add({**base, "situation": "dialogue",
                 "text": "I see! BULBASAUR is your choice."}, 1)
    journal.add({**base, "situation": "choice",
                 "text": "So, you want the GRASS POKeMON BULBASAUR?"}, 2)
    open_at_choice = not journal.finished
    journal.add({**base, "situation": "free", "text": "",
                 "text_active": False}, 3)
    texts = [item["text"] for item in journal.finished]
    check.add("a yes/no box does not end the talk; its question is kept",
              open_at_choice and len(texts) == 1 and "BULBASAUR?" in texts[0],
              f"{open_at_choice} {texts}")
    # Answering no leaves the offer open: the ball must not become done
    # (and refused) after choose("no"), or v030's end state comes one step
    # later.
    journal.add({**base, "situation": "dialogue",
                 "text": "I see! BULBASAUR is your choice."}, 4)
    journal.add({**base, "situation": "choice",
                 "text": "So, you want the GRASS POKeMON BULBASAUR?"}, 5)
    journal.declined()
    journal.add({**base, "situation": "free", "text": "",
                 "text_active": False}, 6)
    check.add("a talk answered no is marked declined",
              journal.finished[-1].get("declined") is True,
              f"{journal.finished[-1]}")


def no_target_in_choice(check: Check, emu: Emu) -> None:
    # qwen35_9b_v030 step 308: with TARGET N5 shown in the ball's yes/no box,
    # the executor sent talk_to("N5"), and then choose("BULBASAUR").
    runner = Runner(emu, ScriptedPolicy([]), RunConfig(policy_name="scripted",
                                                       max_steps=1,
                                                       store_prompts=False))
    runner.load_start("dialogue_yesno")
    state = read_state(emu)
    runner.target = Target("N5", "choose", (state["map_group"],
                                            state["map_num"]), "npc",
                           tile=(7, 4))
    runner.journal.finished = [{"key": runner.target.map_key,
                                "speaker": "person N5", "declined": True,
                                "text": "So, you want BULBASAUR?"}]
    runner._credit_conversations(state)
    check.add("a declined talk does not count as talked to",
              runner.world.talk_count(runner.target.map_key, "N5") == 0,
              f"{runner.world.talk_count(runner.target.map_key, 'N5')}")
    text = runner._observation(state).render().text
    check.add("scene: a yes/no box", state["situation"] == "choice",
              state["situation"])
    check.add("no movement TARGET inside a yes/no box",
              "TARGET:" not in text, text[text.find("TARGET"):][:80])
    check.add("the choose line names its answers",
              'choose("yes")' in text and 'choose("no")' in text,
              text[text.find("choose"):][:120])


def speaker_of_cut_walk(check: Check) -> None:
    # qwen35_9b_v030 step 226: go_to("N2") stopped when the lab sign's text
    # opened, and the sign's words were filed as said by person N2.
    from pokellmon.runner import speaker_for
    points = [{"label": "N2", "kind": "npc", "tile": (12, 7)},
              {"label": "S5", "kind": "sign", "tile": (16, 14)}]
    after = {"x": 16, "y": 15, "text_source": "sign"}
    cut = speaker_for(ToolCall("go_to", ["N2"]),
                      "ok: stopped at (16, 15); a text opened (situation "
                      "dialogue)", points, after)
    reached = speaker_for(ToolCall("talk_to", ["N2"]),
                          "ok: interacted; situation dialogue", points,
                          {"x": 12, "y": 8, "text_source": "field"})
    check.add("a walk cut short by a sign credits the sign",
              (cut, reached) == ("sign S5", "person N2"), f"{cut} {reached}")


def whiteout_message_is_text(check: Check, emu: Emu) -> None:
    # qwen35_9b_v031 seeds 1 and 2: after a blackout the game prints
    # "... scurried back home ..." on a black screen and waits for A, but the
    # state read "free", so 80 movement calls were blocked and nothing pressed A.
    emu.load_state("blackout_pending")
    emu.step(480)
    state = read_state(emu)
    check.add("the blackout message is a text to advance",
              state["situation"] == "dialogue"
              and "scurried back home" in (state.get("text") or ""),
              f"{state['situation']} {state.get('text')!r}")
    free_states = []
    for path in sorted(STATES.glob("*.state")):
        try:
            emu.load_state(path.stem)
        except Exception:  # noqa: BLE001 - some states are fixtures
            continue
        emu.step(2)
        probe = read_state(emu)
        if (probe["situation"] == "dialogue" and probe["map_name"] != NEW_GAME
                and emu.read_u8(TEXT_STATE) == 0):
            free_states.append(path.stem)
    check.add("no other saved state reads as such a text",
              set(free_states) <= {"blackout_pending"}, f"{free_states}")


def scene_reopens_talks(check: Check, emu: Emu) -> None:
    # qwen35_9b_v031_seed3: the balls were talked to before Oak's "Go on,
    # choose!" scene, so they stayed "done" and refused for the whole visit
    # and the 9B could never take one (outcome table, step 403).
    from pokellmon.target import checklist_lines
    lab = state_of(emu, "oaks_lab")  # the balls are N5, N6 and N7 here
    world = WorldMemory()
    world.update(lab, 0)
    key = (lab["map_group"], lab["map_num"])
    world.record_talk(lab, "N5", "This is a POKe BALL.")
    done_before = world.talk_done(key, "N5")
    world.note_scene(key)
    reopened = not world.talk_done(key, "N5")
    lines = "\n".join(checklist_lines(lab, world))
    world.record_talk(lab, "N5", "You want BULBASAUR?")
    check.add("a scene since the talk reopens a person",
              done_before and reopened and world.talk_done(key, "N5"),
              f"{done_before} {reopened} {world.talk_done(key, 'N5')}")
    check.add("a reopened person is not marked done",
              not any(line.startswith("N5") and "· done" in line
                      for line in lines.splitlines()), lines)
    # sft_v3e2_primer1 step 207: with facts_not_verdicts the same talks
    # showed "same reply last 2 times · nothing new since" after Oak's scene,
    # and the planner left the lab. A talk from before the scene says so.
    facts = WorldMemory()
    facts.facts = True
    facts.update(lab, 0)
    facts.record_talk(lab, "N7", "Those are POKe BALLS.", step=92)
    facts.record_talk(lab, "N7", "Those are POKe BALLS.", step=102)
    facts.note_scene(key)
    n7 = next(line for line in checklist_lines(lab, facts)
              if line.startswith("N7"))
    check.add("facts: a talk before a new scene says so, no stale verdicts",
              "a new scene played since" in n7 and "nothing new" not in n7
              and "same reply" not in n7 and "at step 102" in n7, n7)
    journal = Journal()
    base = {"map_name": "Oak's lab", "map_group": 4, "map_num": 3, "x": 6,
            "y": 7, "text_valid": True, "text_ready": True,
            "text_active": True, "text_source": "field", "text_page": 0}
    for text in ("OAK: Go on, choose!", "OAK: Go on, choose!"):
        journal.add({**base, "situation": "dialogue", "text": text}, 1)
        journal.add({**base, "situation": "free", "text": "",
                     "text_active": False}, 2)
    check.add("only a first-time scene counts as new",
              [item.get("new") for item in journal.finished] == [True, False],
              f"{[item.get('new') for item in journal.finished]}")


def grounding(check: Check) -> None:
    seen = dict(clues=['Oh, yes. PROF. OAK, next door, was\nlooking for you.'],
                texts=[], visited_maps=["Player's house 1F"],
                current_map="Player's house 2F")
    error = validate_objective("Reach Professor Oak's lab", **seen)
    check.add("possessive of a seen name passes", error is None, f"{error}")
    error = validate_objective("Go to Viridian's gym", **seen)
    check.add("possessive of an unseen name refused", error is not None,
              f"{error}")
    errors = [validate_objective(text, **seen) for text in (
        "Earn your first gym badge", "Locate the Gym Leader",
        "Learn where to go")]
    check.add("an ordinary verb or title is not taken for a name",
              errors == [None, None, None], f"{errors}")
    error = validate_objective("Earn a badge from Brock", **seen)
    check.add("an unseen name after a verb is still refused",
              error is not None, f"{error}")
    # Refused in deepseek_flash_v030 and the 9B runs: labels, a plural
    # title and imperative verbs are not names.
    errors = [validate_objective(text, **seen) for text in (
        "Resolve the lab scene", "Finish talking to N2 and D2",
        "Talk to NPCs N2 N5-N9 then S1-S5", "Select a ball",
        "Retrieve the item", "Exhaust EN then XN")]
    check.add("labels, NPCs and imperative verbs are not names",
              errors == [None] * 6, f"{errors}")
    from pokellmon.output import validate_planner_reply
    result, error = validate_planner_reply(
        'set_objective("Go to Viridian City")\nset_target("D1")',
        points=[{"label": "D1", "kind": "door", "tile": (5, 8)}],
        named={"Pallet Town"}, current_map="Pallet Town",
        clues=[{"id": "C1", "text": seen["clues"][0]}], texts=[],
        visited_maps=seen["visited_maps"])
    check.add("an ungrounded objective keeps the reply's target",
              error is None and result["target"]["label"] == "D1"
              and result["objective"] is None
              and "Viridian" in result.get("objective_error", ""),
              f"{error} {result}")


def go_to_hint(check: Check, emu: Emu) -> None:
    runner = Runner(emu, ScriptedPolicy([]), RunConfig(policy_name="scripted",
                                                       max_steps=1,
                                                       store_prompts=False))
    runner.load_start("bedroom")
    nav = Navigator(emu)
    nav.world = runner.world
    runner.world.update(read_state(emu), 0)
    result = nav.go_to("S2")
    check.add("go_to a sign says how to read it",
              result.startswith("ok") and 'talk_to("S2")' in result, result)


def sign_opens_on_approach(check: Check, emu: Emu) -> None:
    # Pallet's S1 opens its text as the walk reaches (4, 6): an ok, not a
    # face error that lands the sign in tried-and-failed.
    emu.load_state("route_02_pallet")
    while read_state(emu)["situation"] != "free":  # the start's open text
        emu.press("a")
        emu.step(90)
    nav = Navigator(emu)
    nav.world = WorldMemory()
    nav.world.update(read_state(emu), 0)
    nav.walk_to(4, 4)
    nav.world.update(read_state(emu), 1)
    result = nav.go_to("S1")
    check.add("a sign that opens on approach is an ok with its text open",
              result == "ok: at (4, 6); its text opened (situation dialogue)",
              result)


def battle_handed_over(check: Check, emu: Emu) -> None:
    # A model's walk stops at a wild battle; the harness never runs from it.
    emu.load_state("wild_free")
    nav = Navigator(emu, hand_over=True)
    nav.explore("up")
    result = nav.explore("down")
    state = read_state(emu)
    check.add("a model's walk hands a wild battle over",
              result.endswith("a battle started (situation battle)")
              and state["in_battle"], result)


def door_entry_hand_over(check: Check, emu: Emu) -> None:
    # The door's animation reads as text for a moment: a model's walk must
    # not hold on past the doorway while it settles.
    emu.load_state("pallet_town")
    nav = Navigator(emu, enforce_seen=False, hand_over=True)
    result = nav.walk_to_map("Oak's lab")
    state = read_state(emu)
    check.add("a model's door entry stops on the arrival tile",
              result == "ok: entered Oak's lab"
              and (state["x"], state["y"]) == (6, 12),
              f"{result} at ({state['x']}, {state['y']})")


def frontier_avoids_people(check: Check, emu: Emu) -> None:
    # A person standing on the nearest edge of the unseen is not a place to
    # walk to: the area target must point at a tile the player can reach.
    state = state_of(emu, "route_03_lab")
    world = WorldMemory().update(state, 0)
    key = world.key(state)
    regions = [p for p in world.points(state) if p["kind"] == "region"]
    tile = regions[0]["tile"]
    world.dynamic.setdefault(key, {})[tile] = "99"
    listed = [tuple(t) for p in world.points(state) if p["kind"] == "region"
              for t in p["frontier"]]
    check.add("an area target never points at a tile a person stands on",
              tuple(tile) not in listed, f"{regions[0]['label']} {tile}")


def text_flicker_not_interrupt(check: Check, emu: Emu) -> None:
    # One frame of a text flag that is gone once the game settles is not an
    # interruption: the step counts as walked.
    class StillEmu:
        def hold(self, direction): pass
        def release(self, direction): pass
        def step(self, frames): pass
    base = {"map_group": 3, "map_num": 0, "in_battle": False}
    frames = iter([{**base, "x": 5, "y": 5, "situation": "free"},
                   {**base, "x": 5, "y": 6, "situation": "dialogue"}])
    settled = {**base, "x": 5, "y": 6, "situation": "free"}
    nav = Navigator(StillEmu(), hand_over=True)
    nav._state = lambda: next(frames, settled)
    result = nav._step("down")
    check.add("a text flag gone once settled is not an interruption",
              result == "ok", result)


def edge_not_blocked_while_unseen(check: Check, emu: Emu) -> None:
    # Pallet's north row seen only west of the Route 1 gap: the edge is not
    # known to be blocked, so it must not be listed as blocked.
    state = state_of(emu, "route_02_pallet")
    while state["situation"] == "dialogue":
        emu.press("a")
        emu.step(40)
        state = read_state(emu)
    world = WorldMemory().update(state, 0)
    Navigator(emu, world, hand_over=True).go_to("EN")
    state = read_state(emu)
    world.update(state, 1)
    edges = [p["label"] for p in world.points(state)
             if p["kind"] in ("edge", "exit")]
    check.add("a partly seen edge is not called blocked", "N" not in edges,
              f"at ({state['x']}, {state['y']}) edges {edges}")
    exits = world.exits_seen(state)
    check.add("the map's exits line does not call it blocked either",
              not any(line.startswith("north edge") and "can't cross" in line
                      for line in exits),
              f"{exits}")


def talk_after_walk(check: Check, emu: Emu) -> None:
    # In Oak's lab the first A after walking up to the aide at (2, 10) is
    # ignored by the game; talk_to must still start the conversation.
    state = state_of(emu, "oaks_lab")
    world = WorldMemory().update(state, 0)
    result = Navigator(emu, world, hand_over=True).talk_to("N2")
    check.add("talking to a person right after walking up to them works",
              result.startswith("ok: interacted"), result)


def moved_person_reported(check: Check, emu: Emu) -> None:
    # A wandering aide steps away during the approach: say where it is now.
    nav = Navigator(emu)
    spots = iter([[{"label": "N2", "kind": "npc", "tile": (2, 10)}],
                  [{"label": "N2", "kind": "npc", "tile": (2, 11)}]])
    nav._state = lambda: {}
    nav._point_list = lambda state: next(spots)
    nav._approach = lambda point: "ok: at (3, 10) facing left"
    nav.interact = lambda: "error: nothing to interact with"
    result = nav.talk_to("N2")
    check.add("a failed talk says where the person moved",
              result == "error: nothing to interact with; N2 moved to (2, 11)",
              result)


class PagedScript(ScriptedPolicy):
    """A model-mode script: the runner pages text, as for a live model."""

    is_model = True

    def peek(self) -> str | None:
        return None


def reread_counted(check: Check, emu: Emu) -> None:
    # Re-reading a done sign says how often it was read before.
    runner = Runner(emu, PagedScript(['talk_to("S2")', 'talk_to("S2")']),
                    RunConfig(policy_name="scripted", max_steps=12,
                              store_prompts=False))
    runner.load_start("bedroom")
    results = []
    original = runner._record

    def record(step, frame, situation, auto, call, result, *args, **kwargs):
        if not auto:
            results.append(result)
        return original(step, frame, situation, auto, call, result,
                        *args, **kwargs)

    runner._record = record
    try:
        runner.run()
    except StopIteration:
        pass
    second = results[1] if len(results) > 1 else ""
    check.add("re-reading a sign says how often it was read before",
              "you have read this 1 time before" in second, f"{results}")


def page_read_while_planning(check: Check, emu: Emu) -> None:
    # The game clock runs while the planner thinks during a text step: the
    # page that finished printing meanwhile must be read before A closes it.
    runner = Runner(emu, PagedScript(['go_to("N7")', 'talk_to("N7")',
                                      'talk_to("N7")']),
                    RunConfig(policy_name="scripted", max_steps=10,
                              store_prompts=False))
    runner.load_start("oaks_lab")

    def think(step, before, primary, reasons, trigger_step):
        emu.step(188)
        return True, 188

    runner._replan_step = think
    results = []
    original = runner._record

    def record(step, frame, situation, auto, call, result, *args, **kwargs):
        if not auto:
            results.append(result)
            if call.startswith("talk_to") and len(results) == 2:
                runner.pending_triggers = [Trigger("x", "x", "x")]
        return original(step, frame, situation, auto, call, result,
                        *args, **kwargs)

    runner._record = record
    try:
        runner.run()
    except StopIteration:
        pass
    third = results[2] if len(results) > 2 else ""
    check.add("a page printed while the planner thought is still read",
              "you have talked to them 1 time before" in third, f"{results}")


def door_fires_after_flicker(check: Check, emu: Emu) -> None:
    # The house's arrow mat raises the text flag for two frames before it
    # warps: the hold must go on through it, or the door never fires.
    runner = Runner(emu, PagedScript(['go_to("S1")', 'go_to("ES")',
                                      'go_to("N1")', 'talk_to("N1")',
                                      'go_to("D2")']),
                    RunConfig(policy_name="scripted", max_steps=14,
                              store_prompts=False))
    runner.load_start("route_01_house1f")
    results = []
    original = runner._record

    def record(step, frame, situation, auto, call, result, *args, **kwargs):
        if not auto:
            results.append(result)
        return original(step, frame, situation, auto, call, result,
                        *args, **kwargs)

    runner._record = record
    try:
        runner.run()
    except StopIteration:
        pass
    last = results[-1] if results else ""
    check.add("a door whose mat flickers text still fires",
              last == "ok: entered Pallet Town", f"{results}")


def ignored_target_not_locked(check: Check, emu: Emu) -> None:
    # A door the executor never went for expires, but has not failed: two
    # such expiries must not lock it. Two that were tried still do.
    runner = Runner(emu, ScriptedPolicy([]), RunConfig(policy_name="scripted",
                                                       max_steps=1,
                                                       store_prompts=False))
    runner.load_start("route_03_lab")
    state = read_state(emu)
    key = (state["map_group"], state["map_num"])
    for attempts in (0, 0):
        runner.target = Target(label="D2", intent="", map_key=key, kind="door",
                               attempts=attempts)
        runner._finish_target("expired: 4 calls", state, None)
    untried = runner.target_failures.blocked_targets(key)
    for attempts in (1, 1):
        runner.target = Target(label="D1", intent="", map_key=key, kind="door",
                               attempts=attempts)
        runner._finish_target("expired: 4 calls", state, None)
    tried = runner.target_failures.blocked_targets(key)
    check.add("an expired target never tried is not locked; a tried one is",
              "D2" not in untried and "D1" in tried, f"{untried} {tried}")


def door_visits_shown(check: Check, emu: Emu) -> None:
    # A door to a map visited again and again with nothing new read there
    # says so, as a person who keeps repeating does (seen: lab ping-pong).
    pallet = state_of(emu, "route_02_pallet")
    world = WorldMemory().update(pallet, 0)
    world.points(pallet)  # labels the doors
    warp = world.warp_for(pallet, "D1")
    inside = dict(pallet, map_group=warp["to"][0], map_num=warp["to"][1])
    world.visited.add(tuple(warp["to"]))
    for visit in range(3):
        world.set_arrival(pallet, inside, "door", visit)
        if visit == 0:
            world.note_new_text(inside, 0)
    door = next((line for line in checklist_lines(pallet, world)
                 if line.startswith("D1")), "")
    check.add("a door says how often its map was visited, nothing new since",
              "visited 3x · nothing new read there in the last 2 visits" in door,
              door)


def back_and_forth(check: Check, emu: Emu) -> None:
    # Lab ping-pong: the planner saw only "D2@Oak's lab · done" repeated and
    # never that it was shuttling between two maps reading nothing new.
    from pokellmon.triggers import round_trip_trigger
    pallet = state_of(emu, "route_02_pallet")
    world = WorldMemory().update(pallet, 0)
    world.points(pallet)
    warp = world.warp_for(pallet, "D1")
    inside = dict(pallet, map_group=warp["to"][0], map_num=warp["to"][1],
                  map_name="Player's house 1F")
    world.visited.add(tuple(warp["to"]))
    world.note_new_text(inside, 1)
    lines, fired = [], []
    for step in range(2, 8):
        before, after = (pallet, inside) if step % 2 == 0 else (inside, pallet)
        world.set_arrival(before, after, "door", step)
        lines.append(world.trail_line(pallet))
        fired.append(round_trip_trigger(world, step))
    expected = ("Back and forth: Pallet Town <-> Player's house 1F 3 times "
                "since step 2; no new text read since then")
    check.add("back and forth shown from the third round trip",
              expected in lines[-1]
              and not any("Back and forth" in line for line in lines[:-2]),
              lines[-1])
    check.add("third round trip calls the planner",
              fired[-1] is not None and fired[-1].kind == "stall"
              and not any(fired[:-1]), f"{fired[-1]}")
    saved = WorldMemory.from_dict(json.loads(json.dumps(world.to_dict())))
    check.add("saved memory keeps door visits and round trips",
              saved.trail_line(pallet) == world.trail_line(pallet)
              and saved.quiet_visits(tuple(warp["to"]))
              == world.quiet_visits(tuple(warp["to"])),
              saved.trail_line(pallet)[-90:])
    world.note_new_text(inside, 8)
    check.add("new text clears back and forth",
              "Back and forth" not in world.trail_line(pallet)
              and round_trip_trigger(world, 8) is None,
              world.trail_line(pallet))


def history_label_on_this_map(check: Check) -> None:
    # The model copies TARGET HISTORY's label@map form: on that same map the
    # label is unambiguous; another map's label is still refused.
    from pokellmon.output import resolve_target
    points = [{"label": "D3", "kind": "door", "tile": (16, 13)}]
    here, _ = resolve_target("D3@Pallet Town", points=points,
                             current_map="Pallet Town")
    _, other = resolve_target("D3@Oak's lab", points=points,
                              current_map="Pallet Town")
    check.add("label@this map is that label; label@another map refused",
              here is not None and here["label"] == "D3"
              and other.startswith("error:"), f"{here} {other}")


def listed_label_not_a_failure(check: Check, emu: Emu) -> None:
    # An error about another label lists every valid label; naming the target
    # in that list is not a failed try at it (seen: the lab door locked).
    runner = Runner(emu, ScriptedPolicy([]), RunConfig(policy_name="scripted",
                                                       max_steps=1,
                                                       store_prompts=False))
    runner.load_start("route_03_lab")
    state = read_state(emu)
    key = (state["map_group"], state["map_num"])
    runner.target = Target(label="D2", intent="", map_key=key, kind="door")
    error = ("error: unknown label 'N8'; valid labels now: D2, N2, N1, N3, "
             "S1, S2, S3, S4")
    for _ in range(2):
        runner._advance_target(state, state, ToolCall("talk_to", ["N8"]), error)
    check.add("an error listing the target among valid labels is not its failure",
              runner.target_failures.count(key, "D2") == 0,
              f"{runner.target_failures.count(key, 'D2')}")


def objective_any_call(check: Check) -> None:
    # The planner may restate its objective whenever its understanding
    # changes (seen: "no new clues were added to trigger an objective update").
    from pokellmon.output import validate_planner_reply
    points = [{"label": "D1", "kind": "door", "tile": (10, 2)}]
    reply = ('set_objective("Find Professor Oak to begin the journey", '
             'clue="C1")\nset_target("D1")')
    result, error = validate_planner_reply(
        reply, points=points, named={"Player's house 2F"},
        objective_text="Find Professor Oak to begin your journey",
        clues=[{"id": "C1", "text": "PROF. OAK, next door, was looking for you."}],
        current_map="Player's house 2F")
    check.add("an objective is accepted at any planner call",
              error is None and result["objective"] is not None
              and result["objective"]["text"]
              == "Find Professor Oak to begin the journey", f"{error!r} {result}")


class NotePolicy(ScriptedPolicy):
    """A model that writes one note with its first target, then waits."""

    is_model = True

    def __init__(self, reply: str) -> None:
        super().__init__(['face("down")'] * 4)
        self.reply = reply

    def plan(self, obs):
        from pokellmon.output import validate_planner_reply
        self.last_raw, self.reply = self.reply, 'set_target("D1")'
        result, error = validate_planner_reply(
            self.last_raw, points=list(obs.point_items),
            named=set(obs.named or []), current_map=obs.location)
        self.rejected = error or ""
        return result


class NoPlanner(ScriptedPolicy):
    """Fails the check if the planner is called."""

    is_model = True

    def __init__(self) -> None:
        super().__init__(['face("down")'] * 4)
        self.planned = 0

    def plan(self, obs):
        self.planned += 1
        self.last_raw = 'set_target("ZZ")'
        self.rejected = "error: no planner here"
        return None


def door_entered_before(check: Check, emu: Emu) -> None:
    # v025 seed 1, steps 157-198: the lab exit D2 had been entered on an
    # earlier visit, so every new D2 target was "done" one step later, in the
    # lab, and the planner was asked again and again.
    world = WorldMemory()
    state = {"map_group": 4, "map_num": 3, "x": 6, "y": 8,
             "map_name": "Oak's lab"}
    world.mark_entered(state, "D2")
    world.mark_crossed(state, "XN")
    door = Target(label="D2", intent="", kind="door", map_key=(4, 3),
                  tile=(6, 12))
    edge = Target(label="XN", intent="", kind="exit", map_key=(4, 3),
                  tile=(6, 0))
    check.add("a door entered on an earlier visit is not done until entered",
              not target_done(door, state, world), "")
    check.add("an edge crossed before is not done until crossed",
              not target_done(edge, state, world), "")


class ModelCalls(ScriptedPolicy):
    """Scripted calls that the runner treats as the model's."""

    is_model = True


def strict_executor(check: Check, emu: Emu) -> None:
    # v026 seed 1, steps 160 and 222: the planner planned D2 then EN, and the
    # executor's first call outside was go_to("D3"), back into the lab.
    from pokellmon.runner import OFF_PLAN
    probe = Runner(emu, ModelCalls([]), RunConfig(policy_name="m", max_steps=0,
                                                 store_prompts=False))
    probe.load_start("oaks_lab")
    state = read_state(emu)
    points = probe.world.points(state)
    door = next(item for item in points if item["kind"] == "door")
    region = next(item for item in points if item["kind"] == "region")

    def runner_with(calls: list[str]) -> Runner:
        runner = Runner(emu, ModelCalls(calls),
                        RunConfig(policy_name="m", max_steps=len(calls),
                                  store_prompts=False))
        runner.load_start("oaks_lab")
        runner.started = True
        runner.target = Target(label=region["label"], intent="", kind="region",
                               map_key=(state["map_group"], state["map_num"]),
                               tile=tuple(region["tile"]),
                               frontier=[list(t) for t in
                                         region.get("frontier", [])])
        return runner

    calls = [f'go_to("{door["label"]}")'] * 2
    runner = runner_with(calls)
    try:
        runner.run()
    except StopIteration:
        pass
    after = read_state(emu)
    said = list(runner.history)
    check.add("a free call to another point is refused, nothing moves",
              all(item.split(" -> ", 1)[1].startswith(OFF_PLAN)
                  for item in said) and after["map_name"] == state["map_name"],
              f"{said[-1][:90]} {after['map_name']}")
    check.add("refused calls never count against the target",
              runner.target is not None and runner.target.state == "open"
              and runner.target_failures.count(runner.target.map_key,
                                               region["label"]) == 0,
              f"{runner.target and runner.target.state}")
    runner = runner_with([])
    target_call = ToolCall("go_to", [region["label"]])
    other_door = ToolCall("walk_to", [door["tile"][0], door["tile"][1]])
    advance = ToolCall("advance", [])
    check.add("a call toward the target is not refused",
              runner._off_plan(target_call, state, "free") == "", "")
    check.add("walking onto another door is refused",
              runner._off_plan(other_door, state, "free").startswith(OFF_PLAN),
              "")
    check.add("a dialogue call is never refused",
              runner._off_plan(advance, state, "dialogue") == "", "")


def thread_outcomes(check: Check, emu: Emu) -> None:
    # v026 seed 1, step 141: "achieved talking to Prof. Oak and receiving my
    # starter" after the thread showed only its own words and "N2 done".
    from pokellmon.runner import _aim
    runner = Runner(emu, ModelCalls([]), RunConfig(policy_name="m",
                                                  max_steps=0,
                                                  store_prompts=False))
    runner.load_start("route_02_pallet")
    state = read_state(emu)
    runner.world.record_talk(state, "N2", "PROF. OAK may not look like much, "
                             "but he's the authority on POKeMON.")
    target = Target(label="N2", intent="", kind="npc",
                    map_key=(state["map_group"], state["map_num"]))
    runner.target = target
    runner.thread = [{"step": 133, "map": state["map_name"],
                      "planned": ["N2"], "said": "", "events": [],
                      "texts": 0}]
    runner._finish_target("done", state, None)
    check.add("a done talk shows what they said",
              runner.thread[-1]["events"][-1].startswith(
                  'N2 done: they said "PROF. OAK may not look like much'),
              runner.thread[-1]["events"][-1])
    runner.target = Target(label="N2", intent="", kind="npc",
                           map_key=(state["map_group"], state["map_num"]))
    runner._finish_target("blocked: nothing to interact with", state, None)
    check.add("a blocked talk quotes no old reply",
              runner.thread[-1]["events"][-1]
              == "N2 blocked: nothing to interact with",
              runner.thread[-1]["events"][-1])
    before = dict(state, party=[])
    after = dict(state, party=[{"name": "BULBASAUR", "hp": 20, "max_hp": 20,
                                "level": 5}])
    runner._detect_triggers(134, before, after, [], [], None, "ok", True)
    check.add("a new Pokemon is shown when it joins",
              "got Pokemon BULBASAUR" in runner.thread[-1]["events"],
              f"{runner.thread[-1]['events']}")
    check.add("own words are the aim, not the claimed outcome",
              _aim("My last plan achieved talking to Prof. Oak; I will now "
                   "leave the lab") == "I will now leave the lab", "")


def lab_starter_fixes(check: Check, emu: Emu) -> None:
    # v028: the three poke balls were listed as persons; EN ended two rows
    # short of the edge; doors stayed open forever; Oak's offer did not reach
    # the planner.
    from pokellmon.world import sprite_word
    check.add("objects are named by what they look like",
              [sprite_word(g) for g in (0, 72, 92, 94, 120, 245, None)]
              == ["person", "person", "poke ball", "object", "Pokemon",
                  "person", "person"], "")
    runner = Runner(emu, ModelCalls([]), RunConfig(policy_name="m",
                                                  max_steps=0,
                                                  store_prompts=False))
    runner.load_start("oaks_lab")
    state = read_state(emu)
    runner.world.update(state)
    lines = checklist_lines(state, runner.world)
    balls = [line for line in lines if "poke ball" in line]
    check.add("the lab's three balls are listed as poke balls", len(balls) == 3,
              f"{balls}")
    check.add("a fully seen room lists no unseen edge",
              "not seen yet" not in "\n".join(runner.world.exits_seen(state)),
              "")
    # v029: Rival's house D2 was refused as exhausted, trapping the player.
    world = runner.world
    door = next(item for item in world.points(state) if item["kind"] == "door")
    dest = tuple(world.warp_for(state, door["label"])["to"])
    world.map_arrivals[dest], world.new_text_arrival[dest] = 5, 0
    world.arrival_steps[dest], world.last_new_text_step = 50, 40
    check.add("a door out to a town is never exhausted",
              world.door_exhausted(state, door["label"], 2) == 0, f"{dest}")

    runner.load_start("route_02_pallet")
    state = read_state(emu)
    runner.world.update(state)
    region = next(item for item in runner.world.points(state)
                  if item["kind"] == "region" and item["label"] == "EN")
    target = Target(label="EN", intent="", kind="region",
                    map_key=(state["map_group"], state["map_num"]),
                    tile=tuple(region["tile"]),
                    frontier=[list(region["tile"])])
    check.add("an unseen map edge is listed as not seen yet",
              any(line == "north edge: not seen yet"
                  for line in runner.world.exits_seen(state)),
              f"{runner.world.exits_seen(state)}")
    history = runner.target_history
    target.outcome, target.state = "done", "done"
    history.add(target, "Pallet Town")
    check.add("area history says where, never EN done",
              history.lines()[-1].startswith("area north@Pallet Town · explored")
              and "done" not in history.lines()[-1], history.lines()[-1])

    world = runner.world
    door = next(item for item in world.points(state) if item["kind"] == "door")
    dest = tuple(world.warp_for(state, door["label"])["to"])
    world.map_arrivals[dest], world.new_text_arrival[dest] = 3, 1
    world.arrival_steps[dest], world.last_new_text_step = 50, 40
    check.add("a door with two quiet visits and nothing new since is exhausted",
              world.door_exhausted(state, door["label"], 2) == 2, "")
    world.last_new_text_step = 60
    check.add("new text anywhere reopens the door",
              world.door_exhausted(state, door["label"], 2) == 0, "")

    runner.pending_triggers = []
    before = dict(state, situation="dialogue")
    runner._detect_triggers(1, before, before,
                            [{"type": "new_journal", "entries": []}], [],
                            None, "ok", True)
    runner._detect_triggers(2, before, dict(state, situation="free"), [], [],
                            None, "ok", True)
    check.add("new text asks the planner once the player can move",
              any(trigger.planner_value == "new text"
                  for trigger in runner.pending_triggers),
              f"{[t.planner_value for t in runner.pending_triggers]}")
    prompt = runner._observation(state).render_planner("new text").text
    check.add("the planner prompt renders for new text", "== CHECKLIST ==" in prompt,
              "")


def plan_steps(check: Check, emu: Emu) -> None:
    # A plan made inside must survive the doorstep (seen: "Oak absent, leave
    # town" in the lab, then the lab door again from the step outside).
    from pokellmon.output import PLAN_MAX, validate_planner_reply
    points = [{"label": "D1", "kind": "door", "tile": (10, 2)}]
    result, error = validate_planner_reply(
        'The lab gave nothing new.\nset_target("D1", "EN", "XN")',
        points=points, current_map="Pallet Town")
    check.add("set_target takes a plan of up to three labels", error is None
              and result["target"]["label"] == "D1"
              and result["queued"] == ["EN", "XN"]
              and result["said"] == "The lab gave nothing new",
              f"{error!r} {result}")
    _, error = validate_planner_reply(
        'set_target("D1", "EN", "XN", "XS")', points=points,
        current_map="Pallet Town")
    check.add(f"more than {PLAN_MAX} labels refused", error is not None
              and "set_target" in error, f"{error!r}")

    def ready(policy, queue: list[str], trigger: str, log=None) -> Runner:
        if log is not None:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.unlink(missing_ok=True)
        runner = Runner(emu, policy, RunConfig(policy_name="plan", max_steps=1,
                                               store_prompts=False),
                        log_path=log)
        runner.load_start("route_02_pallet")
        runner.started = True
        runner.thread = [{"step": 0, "map": "Pallet Town", "planned":
                          ["X1", *queue], "said": "", "events": [],
                          "texts": 0}]
        runner.plan_queue = list(queue)
        runner.pending_triggers = [Trigger(trigger, trigger, trigger, {})]
        runner.pending_trigger_step = 0
        return runner

    probe = Runner(emu, NoPlanner(), RunConfig(policy_name="plan", max_steps=0,
                                               store_prompts=False))
    probe.load_start("route_02_pallet")
    state = read_state(emu)
    label = next(item["label"] for item in probe.world.points(state)
                 if item["kind"] in ("door", "region", "exit", "sign"))

    policy = NoPlanner()
    runner = ready(policy, [label, "EN"], "target done",
                   log=STATES / "target_check" / "plan_step.jsonl")
    try:
        runner.run()
    except StopIteration:
        pass
    check.add("a done step takes the next label without a planner call",
              policy.planned == 0 and runner.plan_queue == ["EN"]
              and any(f"next step {label} started" in event
                      for event in runner.thread[-1]["events"]),
              f"planned={policy.planned} queue={runner.plan_queue} "
              f"{runner.thread[-1]['events']}")

    policy = NoPlanner()
    runner = ready(policy, ["Q9", "EN"], "ended by map change")
    try:
        runner.run()
    except StopIteration:
        pass
    check.add("a next label not on this map drops the plan and asks",
              policy.planned == 1 and runner.plan_queue == []
              and any("next step Q9 and the rest dropped" in event
                      for event in runner.thread[-1]["events"]),
              f"planned={policy.planned} {runner.thread[-1]['events']}")

    policy = NoPlanner()
    runner = ready(policy, [label], "stall")
    try:
        runner.run()
    except StopIteration:
        pass
    check.add("a stall drops the rest of the plan",
              policy.planned == 1 and runner.plan_queue == []
              and any("rest of plan dropped" in event
                      for event in runner.thread[-1]["events"]),
              f"planned={policy.planned} {runner.thread[-1]['events']}")

    runner.thread[-1]["events"].append("entered Pallet Town")
    runner.plan_queue = ["EN"]
    stem = STATES / "target_check" / "plan_memory"
    stem.parent.mkdir(parents=True, exist_ok=True)
    runner.save_memory(stem)
    again = Runner(emu, NoPlanner(), RunConfig(policy_name="plan",
                                               max_steps=0,
                                               store_prompts=False))
    again.load_memory(stem)
    check.add("saved memory keeps the plan thread and the next steps",
              again.thread == runner.thread and again.plan_queue == ["EN"],
              f"{again.plan_queue}")
    prompt = again._observation(read_state(emu)).render_planner("stall").text
    block = prompt.split("== YOUR LAST PLANS ==")[-1].split("\n==")[0]
    long_said = "x" * 160
    again.thread = [{"step": turn, "map": "Pallet Town", "planned":
                     ["D1", "EN", "XN"], "said": long_said,
                     "events": [f"next step EN and the rest dropped: {'y' * 100}"]
                     * 7, "texts": 0} for turn in range(6)]
    full = again._observation(read_state(emu)).render_planner("stall").text
    shown = full.split("== YOUR LAST PLANS ==")[-1].split("\n==")[0]
    check.add("a long thread keeps the newest plan", "[step 5," in shown,
              shown.strip()[:80])
    check.add("a plan step is logged on its row",
              any(json.loads(line).get("plan_step") == label for line in
                  (STATES / "target_check" / "plan_step.jsonl").read_text()
                  .splitlines() if line), "")
    check.add("the planner sees its last plans and what came of them",
              "You planned: X1" in block and "entered Pallet Town" in block
              and "new text read" in block, block.strip()[:200])


def planner_notes(check: Check, emu: Emu) -> None:
    # The planner's own conclusions must outlive a map change (seen: "Oak
    # isn't listed... look for other options", forgotten outside the lab).
    from pokellmon.output import NOTE_MAX, validate_planner_reply
    points = [{"label": "D1", "kind": "door", "tile": (10, 2)}]
    result, error = validate_planner_reply(
        'Oak is not here.\nnote("Oak is not in his lab")\nset_target("D1")',
        points=points, current_map="Pallet Town")
    check.add("note then target is one reply", error is None
              and result["note"] == "Oak is not in his lab"
              and result["target"]["label"] == "D1", f"{error!r} {result}")
    # The forms the model wrote in v023 seed 1, all dropped as prose there.
    written = ['NOTES: Oak is not in his lab', 'NOTES("Oak is not in his lab")',
               'NOTE: Oak is not in his lab', 'NOTES Oak is not in his lab']
    notes = [validate_planner_reply(f'{line}\nset_target("D1")', points=points,
                                    current_map="Pallet Town")[0]
             for line in written]
    check.add("the note forms the model writes are kept",
              all(result and result["note"] == "Oak is not in his lab"
                  for result in notes), f"{notes}")
    long, error = validate_planner_reply(
        f'note("{"x" * (NOTE_MAX + 1)}")\nset_target("D1")', points=points,
        current_map="Pallet Town")
    check.add("an over-long note is cut and the target kept",
              error is None and len(long["note"]) == NOTE_MAX
              and long["note"].endswith("…")
              and long["target"]["label"] == "D1", f"{error!r} {long}")
    runner = Runner(emu, NotePolicy('note("Oak is not in his lab")\n'
                                    'set_target("D1")'),
                    RunConfig(policy_name="note", max_steps=3,
                              store_prompts=False))
    runner.load_start("route_02_pallet")
    try:
        runner.run()
    except StopIteration:
        pass
    prompt = runner._observation(read_state(emu)).render_planner("start").text
    block = prompt.split("== NOTES ==")[-1].split("==")[0]
    check.add("notes are shown in later planner prompts",
              "== NOTES ==" in prompt and "Oak is not in his lab" in block
              and "Pallet Town" in block, block.strip()[:120])


def remembered_points(check: Check, emu: Emu) -> None:
    """Seen doors and signs stay listed off screen; people need to be seen."""
    calls = ['walk_to(1, 2)']
    runner = Runner(emu, ScriptedPolicy(calls),
                    RunConfig(policy_name="scripted", max_steps=1,
                              store_prompts=False))
    runner.load_start("bedroom")
    runner.run()
    state = read_state(emu)
    visible = set(runner.world.visible_tiles(state))
    doors = {item["tile"]: item["label"] for item in runner.world.points(state)
             if item["kind"] == "door"}
    check.add("seen stairs listed while off screen",
              (10, 2) not in visible and (10, 2) in doors,
              f"pos={state['x'],state['y']} doors={doors}")


def not_done_elsewhere(check: Check, emu: Emu) -> None:
    """KNOWN remembers what was left undone on maps already visited."""
    runner = Runner(emu, ScriptedPolicy(['go_to("D1")']),
                    RunConfig(policy_name="scripted", max_steps=1,
                              store_prompts=False))
    runner.load_start("bedroom")
    runner.run()
    state = read_state(emu)
    known = Observation.from_state(state, runner.world, runner.journal, 0).known
    line = next((item for item in known
                 if item.startswith("Not done on other maps:")), "")
    check.add("not-done points on other visited maps are remembered",
              state["map_name"] == "Player's house 1F"
              and "Player's house 2F: " in line and "sign S2" in line,
              f"{state['map_name']} {line}")


def refusal_menu(check: Check) -> None:
    from pokellmon.output import validate_planner_reply
    points = [{"label": "N1", "kind": "npc", "tile": (8, 4)},
              {"label": "D2", "kind": "door", "tile": (4, 8)}]
    _, error = validate_planner_reply(
        'set_target("N1")', points=points, named={"Player's house 1F"},
        done={"N1": "talked to"}, done_places={"Player's house 1F"},
        current_map="Player's house 1F")
    menu = error.split("Valid targets now:")[-1]
    check.add("refusal never lists refused or done targets",
              "N1" not in menu and "D2" in menu
              and "Player's house 1F" not in menu, f"{error}")


def done_marks(check: Check, emu: Emu) -> None:
    from pokellmon.target import checklist_lines
    calls = ['go_to("D1")', 'talk_to("N1")'] + ['advance()'] * 6 + ['face("down")']
    runner = Runner(emu, ScriptedPolicy(calls),
                    RunConfig(policy_name="scripted", max_steps=len(calls) + 2,
                              store_prompts=False))
    runner.load_start("bedroom")
    runner.run()
    lines = checklist_lines(read_state(emu), runner.world)
    mom = next((line for line in lines if line.startswith("N1")), "")
    check.add("talked-to person marked done", mom.endswith("· done"), mom)


def moved_while_planning(check: Check, emu: Emu) -> None:
    # deepseek_flash_v030 step 295: the planner was asked on Route 1 with the
    # party at 0 HP; the blackout warp home happened while it thought, and the
    # Route 1 target then refused every way out of the house.
    import time
    from pokellmon.runner import OFF_PLAN
    probe = Runner(emu, ModelCalls([]), RunConfig(policy_name="m", max_steps=0,
                                                 store_prompts=False))
    probe.load_start("blackout_pending")
    scene = read_state(emu)
    region = next(item for item in probe.world.points(scene)
                  if item["kind"] == "region")

    class SlowPlanner(ModelCalls):
        def plan(self, obs):
            time.sleep(3)  # the game clock runs about 180 frames meanwhile
            return {"label": region["label"], "kind": "region",
                    "tile": region["tile"], "direction": None,
                    "frontier": region.get("frontier", []), "place": None,
                    "intent": "head north"}

    runner = Runner(emu, SlowPlanner(['explore("down")']),
                    RunConfig(policy_name="m", max_steps=1,
                              store_prompts=False, game_clock="run"))
    runner.load_start("blackout_pending")
    try:
        runner.run()
    except StopIteration:
        pass
    now = read_state(emu)
    target = runner.target
    check.add("scene: the blackout warp happens while the planner thinks",
              scene["map_name"] == "Route 1" and now["map_name"] != "Route 1",
              f"{scene['map_name']} -> {now['map_name']}")
    check.add("a target from the map left while planning is not kept",
              target is None or tuple(target.map_key)
              == (now["map_group"], now["map_num"]), f"{target}")
    check.add("no call is refused for a target on another map",
              not any(row["result"].startswith(OFF_PLAN)
                      for row in runner.rows), f"{[r['result'] for r in runner.rows]}")
    # The refusal itself: a target on a map the player is not on must not
    # refuse the way out (deepseek_flash_v030 step 296, go_to the house door).
    house = state_of(emu, "route_01_house1f")
    runner.world.update(house, 1)
    runner.target = Target(region["label"], "head north",
                           (scene["map_group"], scene["map_num"]), "region",
                           tile=tuple(region["tile"]))
    door = next(item["label"] for item in runner.world.points(house)
                if item["kind"] == "door")
    refusal = runner._off_plan(ToolCall("go_to", [door]), house, "free")
    check.add("a target on another map refuses nothing", refusal == "",
              refusal)
    check.add("the planner is asked again after the blackout",
              any(trigger.planner_value == "whiteout"
                  for trigger in runner.pending_triggers),
              f"{runner.pending_triggers}")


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
    compass_words(check)
    choice_keeps_talk_open(check)
    no_target_in_choice(check, emu)
    speaker_of_cut_walk(check)
    place_and_reject(check, emu)
    fog_names(check, emu)
    arrival_marker(check, emu)
    warp_settle(check, emu)
    grounding(check)
    go_to_hint(check, emu)
    sign_opens_on_approach(check, emu)
    battle_handed_over(check, emu)
    door_entry_hand_over(check, emu)
    frontier_avoids_people(check, emu)
    text_flicker_not_interrupt(check, emu)
    edge_not_blocked_while_unseen(check, emu)
    talk_after_walk(check, emu)
    moved_person_reported(check, emu)
    reread_counted(check, emu)
    page_read_while_planning(check, emu)
    door_fires_after_flicker(check, emu)
    ignored_target_not_locked(check, emu)
    listed_label_not_a_failure(check, emu)
    door_visits_shown(check, emu)
    back_and_forth(check, emu)
    history_label_on_this_map(check)
    objective_any_call(check)
    planner_notes(check, emu)
    plan_steps(check, emu)
    door_entered_before(check, emu)
    strict_executor(check, emu)
    thread_outcomes(check, emu)
    lab_starter_fixes(check, emu)
    moved_while_planning(check, emu)
    whiteout_message_is_text(check, emu)
    scene_reopens_talks(check, emu)
    remembered_points(check, emu)
    refusal_menu(check)
    not_done_elsewhere(check, emu)
    done_marks(check, emu)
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
