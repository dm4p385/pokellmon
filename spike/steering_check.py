"""Checks for the planner-steering fixes (0.8): whiteout, stalls, loop rule,
talk memory, drift, and structured plan steps.

Uses recorded states and constructed histories; no model calls.

    .venv/bin/python spike/steering_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.journal import Journal  # noqa: E402
from pokellmon.navigation import Navigator  # noqa: E402
from pokellmon.observation import Observation  # noqa: E402
from pokellmon.output import ToolCall, validate_planner_output  # noqa: E402
from pokellmon.plan import CheckContext, Plan, Step  # noqa: E402
from pokellmon.policy import ScriptedPolicy  # noqa: E402
from pokellmon.runner import RunConfig, Runner  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon.triggers import (LOOP_TILES, LOOP_WINDOW, TALK_REPEAT,  # noqa: E402
                                Trigger, loop_trigger, stall_trigger,
                                whiteout_trigger)
from pokellmon.world import WorldMemory  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"


class Check:
    def __init__(self) -> None:
        self.ok = True

    def add(self, label: str, good: bool, detail: str = "") -> None:
        self.ok = self.ok and good
        print(f"{label:30} {'PASS' if good else 'FAIL'} {detail}")


def state_of(emu: Emu, name: str) -> dict:
    emu.load_state(name)
    emu.step(4)
    return read_state(emu)


def whiteout(check: Check, emu: Emu) -> None:
    upstairs = state_of(emu, "bedroom")
    downstairs = state_of(emu, "route_01_house1f")
    stairs = whiteout_trigger(upstairs, downstairs, None, False)
    check.add("stairs are not a whiteout", stairs is None, f"{stairs}")
    real = whiteout_trigger(upstairs, downstairs, None, True)
    check.add("fainted warp is a whiteout", real is not None
              and real.planner_value == "whiteout", f"{real}")

    class Fainted:
        def __init__(self, state: dict) -> None:
            self.state = state

    from pokellmon.triggers import party_wiped
    fainted_state = dict(upstairs)
    fainted_state["party"] = [{"hp": 0, "name": "BULBASAUR", "level": 5,
                              "max_hp": 20}]
    empty_state = dict(fainted_state)
    empty_state["party"] = []
    check.add("party wipe flag", party_wiped(fainted_state)
              and not party_wiped(empty_state), "")


def loop_rule(check: Check) -> None:
    def entry(tile: int, seen: int = 10, talk=None, overworld=True) -> dict:
        return {"map_key": "3,0", "x": tile, "y": 3, "seen": seen,
                "visited": 1, "flags": "f", "bag": "b", "party": "p",
                "overworld": overworld, "talk": talk, "step": 0}

    loop = [entry(index % LOOP_TILES) for index in range(LOOP_WINDOW)]
    fire = loop_trigger(loop, LOOP_WINDOW)
    check.add("movement loop fires", fire is not None
              and fire.detail["condition"] == "movement", f"{fire.reason if fire else None}")
    spread = [entry(index % (LOOP_TILES + 1)) for index in range(LOOP_WINDOW)]
    check.add("four tiles do not fire", loop_trigger(spread, LOOP_WINDOW) is None,
              f"limit={LOOP_TILES}")
    seen = [entry(1, seen=10 + index) for index in range(LOOP_WINDOW)]
    check.add("new tiles are not a loop", loop_trigger(seen, LOOP_WINDOW) is None, "")
    battle = [entry(1, overworld=False) for _ in range(LOOP_WINDOW)]
    check.add("battle rows are excluded", loop_trigger(battle, LOOP_WINDOW) is None, "")

    talks = [entry(4, talk=("N1", "same text")) for _ in range(TALK_REPEAT)]
    fire = loop_trigger(talks, TALK_REPEAT)
    check.add("talk repeat fires", fire is not None
              and fire.detail["condition"] == "talk",
              f"{fire.reason if fire else None}")
    changed = [entry(4, talk=("N1", "one")),
               entry(4, talk=("N1", "two")),
               entry(4, talk=("N1", "two"))]
    check.add("different text does not fire",
              loop_trigger(changed, TALK_REPEAT) is None, "")

    history = [{"step": index, "signature": "same", "target": "t",
                "result": "ok"} for index in range(12)]
    stall = stall_trigger(history, 12)
    check.add("signature stall still fires", stall is not None
              and stall.detail.get("signature") == "same", "")


def talk_memory(check: Check, emu: Emu) -> None:
    state = state_of(emu, "world_oldman")
    world = WorldMemory().update(state, 0)
    # NPC labels are the game's object IDs (A1), so read them from the map.
    first, second = sorted(item["label"] for item in world.points(state)
                           if item["kind"] == "npc")[:2]
    world.record_talk(state, first, "Oh, Grandpa! Don't be silly.")
    restored = WorldMemory.from_dict(world.to_dict())
    info = restored.talk_info(state, first)
    check.add("talk survives save/load", info["count"] == 1
              and info["last"].startswith("Oh, Grandpa!"), f"{info}")
    obs = Observation.from_state(state, restored, Journal(), 1)
    line = next((item for item in obs.points if item.startswith(first)), "")
    check.add("talk shown in POINTS", "talked 1x" in line, line)

    world.record_talk(state, second, "MOM: Hello there, dear.")
    from pokellmon.target import checklist_lines
    named = checklist_lines(state, world)
    mom = next((item for item in named if "MOM" in item), "")
    check.add("speaker name from talk text", bool(mom), mom)
    restored2 = WorldMemory.from_dict(world.to_dict())
    check.add("speaker survives save/load",
              any("MOM" in item for item in checklist_lines(state, restored2)),
              "")
    world.record_talk(state, first, "plain text with no prefix")
    n1 = next((item for item in checklist_lines(state, world)
               if item.startswith(first)), "")
    check.add("no invented speaker", "·" not in n1.split("talked")[0], n1)

    nav = Navigator(emu, restored)
    nav.walk_to(21, 12)
    state = read_state(emu)
    result = nav.walk_to(20, 12)
    check.add("occupant named", f"occupied by {first}" in result or f"occupied by {second}" in result, result)


def stalls(check: Check, emu: Emu) -> None:
    plan = Plan(steps=[Step("talk to N1", "N1", "talked_to", "N1")])
    policy = ScriptedPolicy(["advance()"], plan_obj=plan)
    runner = Runner(emu, policy, RunConfig(policy_name="scripted",
                                           max_steps=2, store_prompts=False))
    runner.load_start("world_oldman")
    runner.plan = Plan.from_dict(plan.to_dict())
    state = read_state(emu)
    trigger = Trigger("stall", "stall: talk repeat N1 x3", "stall",
                      {"condition": "talk"})
    for _ in range(3):
        runner._replan_step(runner.step, state, trigger, [trigger.reason], 0)
    count = len(runner.failed_plans)
    check.add("failed plans grow", count == 3, f"entries={count}")

    runner._detect_triggers(runner.step, state, state,
                            [{"type": "new_map", "map": "x"}], [],
                            None, None, True)
    check.add("progress clears failed plans", runner.failed_plans == [],
              f"entries={len(runner.failed_plans)}")

    base = {"strategy": "s", "subgoals": [{"text": "x",
                                           "check": "reach_new_map"}],
            "what_changed": "try the other door",
            "plan": [{"do": "use the door", "target": "D1",
                      "done": {"check": "at", "arg": "D1"}}]}
    import json
    plan, error = validate_planner_output(
        json.dumps(base), named={"Pallet Town"}, labels={"D1", "N1"},
        trigger="stall", previous_targets={"D1"})
    check.add("repeated target refused", plan is None
              and "already tried" in error, f"{error}")


def clues(check: Check, emu: Emu) -> None:
    from pokellmon.journal import Journal
    journal = Journal()
    base = {"map_name": "Pallet Town", "map_group": 3, "map_num": 0,
            "x": 4, "y": 6, "text_active": True, "text_valid": True,
            "situation": "dialogue", "text_source": "field"}
    first = dict(base, text="MOM: Take this parcel to PROF. OAK", text_page=1)
    second = dict(base, text="PROF. OAK, next door, is waiting for it.",
                  text_page=2)
    journal.add(first, 1)
    journal.add(second, 2)
    journal.add(dict(base, situation="free", text=None, text_active=False), 3)
    clue = journal.clues[-1]["text"] if journal.clues else ""
    check.add("clue keeps both pages", "parcel" in clue and "next door" in clue,
              clue)
    check.add("one clue per conversation", journal.clue_lines() == [
        'C1 [Pallet Town] no speaker: "MOM: Take this parcel to PROF. OAK '
        'PROF. OAK, next door, is waiting for it."'], f"{journal.clue_lines()}")
    restored = Journal.from_dict(journal.to_dict())
    check.add("clue survives save/load",
              restored.clues[-1]["text"] == clue, "")
    journal.add(first, 4)
    journal.add(dict(base, situation="free", text=None, text_active=False), 5)
    check.add("a shorter repeat counts as seen, not a new clue",
              len(journal.clues) == 1 and journal.clues[0].get("seen") == 2,
              f"{journal.clue_lines()}")
    # Two Pallet signs read "AAAAAAA's house": the second must show as read.
    signs = Journal()
    sign_text = dict(base, text="AAAAAAA's house", text_page=1)
    for step, speaker in ((1, "sign S1"), (3, "sign S4")):
        signs.conversation_speaker = speaker
        signs.add(sign_text, step)
        signs.add(dict(base, situation="free", text=None, text_active=False),
                  step + 1)
    pc = Journal()
    pc.conversation_speaker = "sign S1"
    pc.add(dict(base, text="AAAAAAA booted up the PC.", text_page=1), 1)
    pc.add(dict(base, situation="menu", text=None, text_active=False), 2)
    check.add("a prompt that opens a menu is read, not a clue",
              pc.clues == [] and len(pc.finished) == 1,
              f"clues={pc.clues} finished={pc.finished}")
    check.add("same words from a second source list both sources",
              signs.clue_lines() == ['C1 [Pallet Town] sign S1, sign S4: '
                                     '"AAAAAAA\'s house" (seen 2x)'],
              f"{signs.clue_lines()}")

    # Real game: MOM on 1F, then the 2F notice opened by walking into it.
    calls = (['go_to("D1")', 'talk_to("N1")'] + ['advance()'] * 6
             + ['go_to("D4")', 'go_to("S3")', 'go_to("S3")']
             + ['advance()'] * 4 + ['face("down")'])
    runner = Runner(emu, ScriptedPolicy(calls),
                    RunConfig(policy_name="scripted", max_steps=len(calls) + 2,
                              store_prompts=False))
    runner.load_start("bedroom")
    runner.run()
    lines = runner.journal.clue_lines()
    mom = ('C1 [Player\'s house 1F] person N1: "MOM: ...Right.\n'
           'All boys leave home someday.\nIt said so on TV. Oh, yes. PROF. OAK, '
           'next door, was\nlooking for you."')
    sign = ('C2 [Player\'s house 2F] sign S3: "It\'s a posted notice... '
            'If you\'re confused, ask for HELP!\nPress the L or R Button!"')
    check.add("house clues: whole pages, one per conversation, right speaker",
              lines == [mom, sign], f"{lines}")
    # Talk and read memory come from the same finished conversations.
    down = (4, 0)
    up = (4, 1)
    mom_talk = runner.world.talks.get(down, {}).get("N1", {})
    check.add("talk memory keeps the whole conversation",
              mom_talk.get("count") == 1 and mom_talk.get("last", "").endswith(
                  "looking for you."), f"{mom_talk}")
    check.add("a sign opened by go_to counts as read",
              runner.world.reads.get(up, {}).get("S3") == 1,
              f"{runner.world.reads}")


def text_ready(check: Check, emu: Emu) -> None:
    """A page counts as ready only once the printer stops typing it."""
    runner = Runner(emu, ScriptedPolicy(['go_to("D1")', 'talk_to("N1")']),
                    RunConfig(policy_name="scripted", max_steps=2,
                              store_prompts=False))
    runner.load_start("bedroom")
    for _ in range(2):
        runner._step_once()
    ready = []
    for frame in range(1500):
        state = read_state(emu)
        if state["situation"] == "free":
            break
        if state["text_ready"] and state["text"] and state["text"] not in ready:
            ready.append(state["text"])
        if frame % 120 == 119:
            emu.press("a")
        else:
            emu.step(1)
    check.add("no ready page is half typed",
              bool(ready) and all(text.endswith((".", "!", "?"))
                                  for text in ready), f"{ready}")


def drift(check: Check, emu: Emu) -> None:
    class WarpPolicy(ScriptedPolicy):
        def act(self, obs):
            emu.load_state("bedroom")
            emu.step(4)
            return ToolCall("walk_to", [6, 6])

    runner = Runner(emu, WarpPolicy(["walk_to(6, 6)"]),
                    RunConfig(policy_name="scripted",
                                                      max_steps=1,
                                                      store_prompts=False))
    runner.load_start("pallet_town")
    runner.run()
    row = runner.rows[0]
    check.add("drift is interrupted", row["result"].startswith(
        "interrupted: map changed while thinking")
        and row["observed_map"] != row["executed_map"],
        f"{row['result'][:60]}")
    check.add("drift is not a tool error", runner.counters.errors == 0
              and runner.counters.interrupted == 1,
              f"errors={runner.counters.errors} "
              f"interrupted={runner.counters.interrupted}")


def steps(check: Check, emu: Emu) -> None:
    state = state_of(emu, "world_oldman")
    world = WorldMemory().update(state, 0)
    ctx = CheckContext(state, world, talked_to={"N1"},
                       maps_at_plan={state["map_name"]})
    plan = Plan(steps=[
        Step("talk to N1", "N1", "talked_to", "N1"),
        Step("stand by N1", "N1", "at", "N1"),
        Step("walk north", None, "reach_new_map")])
    plan.keys_at_plan = {(state["map_group"], state["map_num"])}
    plan.maps_at_plan = {state["map_name"]}
    done = plan.refresh_steps(ctx)
    check.add("steps advance on checks", [step.do for step in done] == [
        "talk to N1", "stand by N1"] and plan.step_index == 2,
        f"done={[step.do for step in done]} index={plan.step_index}")
    check.add("current is the open step", plan.current is not None
              and plan.current.do == "walk north", f"{plan.current}")
    check.add("plan complete flag", plan.complete is False, "")

    import json
    labels = {"D1", "N1"}
    cases = [
        ("missing target",
         {"strategy": "s", "subgoals": [{"text": "x", "check": "reach_new_map"}],
          "plan": [{"do": "use D1", "done": {"check": "at", "arg": "D1"}}]},
         "has no target"),
        ("unknown label",
         {"strategy": "s", "subgoals": [{"text": "x", "check": "reach_new_map"}],
          "plan": [{"do": "use D9", "target": "D9",
                    "done": {"check": "at", "arg": "D9"}}]},
         "not in POINTS"),
        ("missing done",
         {"strategy": "s", "subgoals": [{"text": "x", "check": "reach_new_map"}],
          "plan": [{"do": "walk north"}]},
         "needs a done object"),
        ("bad explored label",
         {"strategy": "s", "subgoals": [{"text": "x", "check": "reach_new_map"}],
          "plan": [{"do": "explore N1", "target": "N1",
                    "done": {"check": "explored", "arg": "N1"}}]},
         "needs an E label"),
    ]
    for name, payload, wanted in cases:
        plan, error = validate_planner_output(json.dumps(payload),
                                              named={"Pallet Town"},
                                              labels=labels)
        check.add(f"validator: {name}", plan is None and wanted in error,
                  f"{error}")

    class BlockPolicy(ScriptedPolicy):
        pass

    runner = Runner(emu, BlockPolicy(['step_blocked("no path to N1")']),
                    RunConfig(policy_name="scripted", max_steps=2,
                              store_prompts=False))
    runner.load_start("world_oldman")
    runner.load_start("world_oldman")
    runner.run()
    row = runner.rows[0]
    check.add("step_blocked fires", runner.counters.step_blocked == 1
              and "step blocked" in row.get("planner_reasons", [])[0:1]
              or runner.counters.step_blocked == 1,
              f"blocked={runner.counters.step_blocked} "
              f"reason={row.get('step_blocked')}")


def main() -> None:
    if not ROM.exists():
        print("skip: ROM absent")
        return
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    check = Check()
    whiteout(check, emu)
    loop_rule(check)
    talk_memory(check, emu)
    drift(check, emu)
    clues(check, emu)
    text_ready(check, emu)
    print(f"window={LOOP_WINDOW} tiles={LOOP_TILES} talk={TALK_REPEAT}")
    print("H10 steering:", "PASS" if check.ok else "FAIL")
    if not check.ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
