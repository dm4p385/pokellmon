"""Verify H7 planner triggers and the two-stall rule.

Each trigger is exercised on a recorded state or a recorded route segment. The
normal segment must not fire a stall or a repeated-target trigger.

    .venv/bin/python spike/trigger_check.py
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.maps import MAPS  # noqa: E402
from pokellmon.output import ToolCall, parse_tool_call  # noqa: E402
from pokellmon.plan import CheckContext, Plan, Subgoal  # noqa: E402
from pokellmon.policy import ScriptedPolicy  # noqa: E402
from pokellmon.progress import progress_events  # noqa: E402
from pokellmon.prompts import GOAL  # noqa: E402
from pokellmon.runner import Runner, RunConfig  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon.triggers import (StallGuard, action_signature,  # noqa: E402
                                failed_twice, progress_triggers,
                                stall_trigger, subgoal_triggers, target_key,
                                whiteout_from_call, whiteout_trigger)
from pokellmon.world import WorldMemory  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
ROUTE = ROOT / "spike/routes/route_to_brock.jsonl"
OUT = ROOT / "spike/trigger_check.txt"
MODEL = {"walk_to", "walk_to_map", "interact", "fight", "switch", "use_item",
         "run", "choose"}


class Check:
    def __init__(self) -> None:
        self.ok = True
        self.lines: list[tuple[str, bool, str]] = []

    def add(self, case: str, good: bool, reason: str) -> None:
        self.ok = self.ok and good
        self.lines.append((case, good, reason))
        print(f"{case:34} {'PASS' if good else 'FAIL':4} {reason}")


def load(emu: Emu, name: str) -> dict:
    emu.load_state(name)
    emu.step(30)
    return read_state(emu)


def empty_plan(strategy: str = "Test plan.") -> Plan:
    return Plan(goal=GOAL, strategy=strategy, subgoals=[],
                steps=["Test step."])


def run_scripted(emu: Emu, state: str, calls: list[str], plan: Plan | None,
                 initial: bool = True) -> Runner:
    policy = ScriptedPolicy(calls, plan or empty_plan())
    runner = Runner(emu, policy,
                    RunConfig(policy_name="scripted", store_prompts=True),
                    initial_plan=plan if initial else None)
    runner.load_start(state)
    runner.run()
    return runner


def pure_checks(emu: Emu, check: Check) -> None:
    parcel_state = load(emu, "lab_parcel_received")
    plan = Plan(goal=GOAL, strategy="Parcel.",
                subgoals=[Subgoal("Get OAK'S PARCEL", "have_item",
                                  "OAK'S PARCEL"),
                          Subgoal("Catch a Pidgey", "advisory")],
                steps=["Deliver."])
    ctx = CheckContext(parcel_state, WorldMemory().update(parcel_state))
    newly = plan.refresh(ctx)
    reasons = [trigger.reason for trigger in subgoal_triggers(newly)]
    advisory = plan.subgoals[1]
    check.add("subgoal done (hard only)",
              len(newly) == 1 and newly[0].check == "have_item"
              and not advisory.done and reasons ==
              ["subgoal done: Get OAK'S PARCEL"],
              f"newly={[s.text for s in newly]} advisory_done={advisory.done} "
              f"reasons={reasons}")

    target = "walk_to@4,1:0,0"
    previous = {"step": 0, "target": target, "result": "error: blocked"}
    current = {"step": 1, "target": target, "result": "error: blocked"}
    trigger = failed_twice(previous, current)
    other = failed_twice(previous, {"step": 2, "target": "face(up)",
                                     "result": "ok"})
    success = failed_twice(
        {"step": 0, "target": target, "result": "ok"},
        {"step": 1, "target": target, "result": "error: blocked"})
    check.add("same target failed twice",
              trigger is not None and trigger.reason ==
              f"same target failed twice: {target}"
              and other is None and success is None,
              f"{trigger.reason if trigger else None}")

    repeated = [{"step": index, "signature": "same"} for index in range(4)]
    no_stall = stall_trigger(repeated[:3], 3)
    stall = stall_trigger(repeated, 3)
    distinct = stall_trigger(
        [{"step": index, "signature": f"s{index}"} for index in range(12)], 11)
    check.add("stall 4 in 12",
              no_stall is None and stall is not None
              and distinct is None
              and "x4" in stall.reason,
              stall.reason if stall else "no trigger")

    before = load(emu, "wild_menu")
    after = dict(load(emu, "debug_healed"))
    after["map_name"] = "Viridian City Pokemon Center"
    after["map_group"] = 5
    after["map_num"] = 4
    events = progress_events(before, after)
    whiteout = whiteout_trigger(events)
    normal_after = dict(before)
    normal_after["in_battle"] = False
    normal = whiteout_trigger(progress_events(before, normal_after))
    fight_call = ToolCall("fight", [1])
    centre_walk = ToolCall("walk_to_map", ["Viridian City Pokemon Center"])
    call_positive = whiteout_from_call(before, after, fight_call)
    call_negative = whiteout_from_call(before, after, centre_walk)
    check.add("whiteout",
              whiteout is not None and normal is None
              and whiteout.reason == f"whiteout: {after['map_name']}"
              and call_positive and not call_negative,
              f"{whiteout.reason if whiteout else None}; "
              f"normal={normal} call_positive={call_positive} "
              f"call_negative={call_negative}")

    badge_before = load(emu, "debug_before_brock")
    badge_after = load(emu, "debug_brock_done")
    badge_triggers = progress_triggers(
        progress_events(badge_before, badge_after), badge_after)
    badge_reason = next((trigger.reason for trigger in badge_triggers
                         if trigger.kind == "new badge"), None)
    check.add("progress: new badge", badge_reason is not None, str(badge_reason))

    parcel_before = load(emu, "route_06_viridian")
    parcel_after = load(emu, "route_07_mart_parcel")
    parcel_triggers = progress_triggers(
        progress_events(parcel_before, parcel_after,
                        visited_before={(3, 1)},
                        visited_after={(3, 1), (5, 3)}), parcel_after)
    key_reason = next((trigger.reason for trigger in parcel_triggers
                       if trigger.kind == "new key item"), None)
    map_reason = next((trigger.reason for trigger in parcel_triggers
                       if trigger.kind == "new map"), None)
    check.add("progress: key item and map",
              key_reason == "new key item: OAK'S PARCEL" and map_reason is not None,
              f"{key_reason}; {map_reason}")

    instruction = progress_triggers(
        [{"type": "new_journal", "entries": [
            {"text": "You must deliver this parcel."}]}], parcel_after)
    plain = progress_triggers(
        [{"type": "new_journal", "entries": [{"text": "Hello there."}]},
         {"type": "new_item", "item": "POTION", "before": 0, "after": 1}],
        parcel_after)
    check.add("progress: journal instruction",
              len(instruction) == 1 and instruction[0].kind ==
              "new journal instruction" and not plain,
              instruction[0].reason if instruction else "none")

    guard = StallGuard()
    first = guard.on_stall()
    second = guard.on_stall()
    guard2 = StallGuard()
    guard2.on_stall()
    guard2.on_progress()
    third = guard2.on_stall()
    check.add("two stall replans without progress",
              first is False and second is True and guard.stalled
              and third is False and not guard2.stalled,
              f"first={first} second={second} stalled={guard.stalled} "
              f"with_progress_stalled={guard2.stalled}")


def runner_checks(emu: Emu, check: Check) -> None:
    start_plan = empty_plan("Start strategy.")
    start = run_scripted(emu, "route_00_bedroom", ["walk_to(6, 6)"],
                         start_plan, initial=False)
    row = start.rows[0]
    check.add("runner: start trigger",
              row["planner_called"] and row["planner_trigger"] == "start"
              and "Start strategy." in row.get("prompt", ""),
              f"step={row['step']} trigger={row['planner_trigger']} "
              f"prompt_has_plan={'Start strategy.' in row.get('prompt', '')}")

    parcel_plan = Plan(goal=GOAL, strategy="Parcel.",
                       subgoals=[Subgoal("Get OAK'S PARCEL", "have_item",
                                         "OAK'S PARCEL")],
                       steps=["Deliver."])
    subgoal = run_scripted(emu, "lab_parcel_received",
                           ["face(up)", "face(down)"], parcel_plan)
    row = subgoal.rows[1]
    check.add("runner: subgoal done trigger",
              row["planner_called"] and row["planner_trigger"] == "subgoal done"
              and any("subgoal done" in reason
                      for reason in row["planner_reasons"]),
              f"step={row['step']} reasons={row['planner_reasons']}")

    failed = run_scripted(emu, "route_00_bedroom",
                          ["walk_to(0, 0)", "walk_to(0, 0)", "face(up)"],
                          empty_plan())
    row = failed.rows[2]
    check.add("runner: step failed twice",
              row["planner_called"]
              and row["planner_trigger"] == "step failed twice"
              and any("same target failed twice" in reason
                      for reason in row["planner_reasons"]),
              f"step={row['step']} reasons={row['planner_reasons']}")

    stall = run_scripted(emu, "route_00_bedroom", ["walk_to(6, 6)"] * 5,
                         empty_plan())
    row = stall.rows[4]
    check.add("runner: stall trigger",
              row["planner_called"] and row["planner_trigger"] == "stall"
              and stall.counters.stall_replans == 1 and not stall.stalled,
              f"step={row['step']} reasons={row['planner_reasons']} "
              f"stall_replans={stall.counters.stall_replans} "
              f"stalled={stall.stalled}")

    twice = run_scripted(emu, "route_00_bedroom", ["walk_to(6, 6)"] * 9,
                         empty_plan())
    rows = {row["step"]: row for row in twice.rows if row["planner_called"]}
    check.add("runner: stalled after two stall replans",
              set(rows) >= {4, 8}
              and rows[4]["planner_trigger"] == "stall"
              and rows[8]["planner_trigger"] == "stall"
              and twice.counters.stall_replans == 2 and twice.stalled,
              f"replans={sorted(rows)} stall_replans="
              f"{twice.counters.stall_replans} stalled={twice.stalled}")


def route_segment_checks(check: Check) -> None:
    rows = [json.loads(line) for line in ROUTE.read_text().splitlines()
            if line]
    by_name = {data["name"]: key for key, data in MAPS.items()}

    def state_from_row(row: dict) -> dict:
        key = by_name.get(row["map"], (0, 0))
        party = []
        if row.get("hp") is not None:
            party = [{"name": "mon", "hp": row["hp"],
                      "max_hp": row["max_hp"]}]
        return {"map_group": key[0], "map_num": key[1],
                "map_name": row["map"], "x": row["x"], "y": row["y"],
                "situation": row["situation"], "flags": row["flags"],
                "party": party, "object_events": []}

    decisions = []
    previous = None
    failures = []
    for row in rows:
        name = row["call"].split("(", 1)[0]
        if name not in MODEL:
            continue
        state = state_from_row(row)
        decision = {"step": row["step"],
                    "signature": action_signature(state),
                    "target": target_key(parse_tool_call(row["call"]), state),
                    "result": row["result"]}
        if previous and failed_twice(previous, decision):
            failures.append((previous["step"], decision["step"],
                             decision["target"]))
        decisions.append(decision)
        previous = decision

    clean = None
    for index in range(len(decisions) - 11):
        window = decisions[index:index + 12]
        if stall_trigger(window, window[-1]["step"]) is None:
            clean = window
            break
    forest = [decision for decision in decisions
              if 1279 <= decision["step"] <= 1311]
    forest_stall = stall_trigger(forest, forest[-1]["step"]) if forest else None
    check.add("route: normal segment quiet",
              clean is not None
              and stall_trigger(clean, clean[-1]["step"]) is None
              and not any(first >= clean[0]["step"] and second <= clean[-1]["step"]
                          for first, second, _target in failures),
              f"window {clean[0]['step']}..{clean[-1]['step']} "
              f"decisions={len(decisions)}")
    check.add("route: recorded forest retry stalls",
              forest_stall is not None
              and any(first >= 1279 and second <= 1311
                      for first, second, _target in failures),
              f"{forest_stall.reason if forest_stall else 'no stall'}; "
              f"failure_pairs={[pair for pair in failures if 1279 <= pair[0] <= 1311]}")


class Tee:
    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def main() -> None:
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    check = Check()
    buffer = io.StringIO()
    with contextlib.redirect_stdout(Tee(sys.stdout, buffer)):
        pure_checks(emu, check)
        runner_checks(emu, check)
        route_segment_checks(check)
        print(f"\nH7 triggers: {'PASS' if check.ok else 'FAIL'}")
    lines = [f"{case:34} {'PASS' if good else 'FAIL'} {reason}"
             for case, good, reason in check.lines]
    lines += ["", f"H7 triggers: {'PASS' if check.ok else 'FAIL'}"]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}")
    if not check.ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
