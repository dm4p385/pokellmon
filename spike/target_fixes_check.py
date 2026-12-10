"""Checks for RunConfig.target_fixes (2026-12-10), each against the case that
showed the bug. Every case runs with the setting off (the old behaviour, which
recorded runs replay) and on (the fix).

A. Stale area target. Seen tiles are updated at the start of a step, but an
   area target's done check ran at the end of the step on the old seen tiles,
   so the next executor call got a label that was gone. E7 point 900101-03
   (states/eval/executor_v3b): target EW, which is no longer listed.
   Off: the step calls go_to("EW"), gets "unknown label" and counts a failure.
   On: EW is finished as done at step start; no failure is counted.

B. "The warp did not fire" for a door with no route over seen tiles. E3 v4
   subq world 900000 step 41: Dreabrook Town door D2 at (19, 22) on the
   bottom row of the view, its front tile (19, 23) unseen.
   Off: "did not fire". On: "no known path ... explore first".

C. Repeated errors counted across maps. The scripted executor reports a
   target blocked when the same call failed NAV_RETRY_LIMIT times, but it
   matched calls by text, so the town's go_to("D2") errors blocked the
   house's D2 (E3 v4 subq 900000 step 50).
   Off: blocked. On: only calls since the target was set count.

D. No targets left. Once every CHECKLIST label is done, exhausted or failed
   twice in this map visit, every reply is refused and the visit can never
   end (E6 SubQ oaks_lab_masked_off97: 24 of 40 decisions refused with
   "Valid targets now: none").
   Off: the planner is asked anyway. On: the run stops as "no targets left";
   with one label still open the planner is asked as before.

E. "Empty reply" for a call written after prose on the same line (the 9B in
   E3 v4: 268 of 4,849 decisions). Off: "empty reply". On: the refusal says
   the call must start its own line; a reply with no call says so.

F. Failure counts were never reset, though the planner is told "failed twice
   in this map visit" (FailureCounter.reset_map was never called), and a
   door that failed for want of a seen route stayed banned after the route
   came into view. On: counts reset when the map changes; a "no known path"
   or "no way to stand next to" failure is lifted when new tiles on that map
   are seen or a talk there is done. Other failures stay.

G. A gate person who steps aside. E3 world 900052, Hoahurst City: the gym
   door D3 failed "no known path" (the gate person N3 stood in front of it);
   talking to N3 opened the gate and N3 left, which the harness reported as
   "blocked: object gone", and D3 stayed banned, so the oracle stopped stuck.
   Off: stuck (before reaching the gate). On: N3 done, D3 entered.

H. The oracle's next step is a person out of view and no unexplored area is
   listed (E3 worlds 900053 and 900007). Off: stuck. On: oracle_label picks
   the listed sign or door nearest to them (an unexplored area first).

I. The planner asked in a battle. A gym leader's talk is done once the
   battle starts, so "target done" asked the planner at every battle step and
   the oracle named the leader again each time (E3 world 900080: 39 of 60
   decisions in one gym battle). Off: asked in battle. On: the trigger waits
   for the battle to end.

    .venv/bin/python spike/target_fixes_check.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "src"))

from eval_executor import CandidatePlanner  # noqa: E402
from pokellmon.output import ToolCall, validate_planner_reply  # noqa: E402
from pokellmon.runner import Trigger  # noqa: E402
from pokellmon.sim.game import SimGame  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import (NAV_RETRY_LIMIT, SimRunner,  # noqa: E402
                                  WorldPlanner, oracle_label, play_world,
                                  read_state, sim_config)
from pokellmon.sim.worldgen import generate_world, register, unregister  # noqa: E402
from pokellmon.target import Target  # noqa: E402

E7_POINT = ROOT / "states/eval/executor_v3b/snap/900101-03"
FAILURES = []


def check(name: str, good: bool, detail: str = "") -> None:
    print(("PASS " if good else "FAIL ") + name + (f": {detail}" if detail else ""))
    if not good:
        FAILURES.append(name)


def runner_for(seed: int, gates: bool, fixes: bool,
               call: str = "") -> tuple[SimRunner, SimGame]:
    """A sim on a generated world; with ``call``, E7's candidate policy
    (that call at the first executor turn, then the scripted executor)."""
    world = generate_world(seed, battle_gates=gates, first_stage_starter=True,
                           worldgen_version=2)
    register(world)
    game = SimGame(world, Rng(world.seed))
    config = sim_config(0)
    config.target_fixes = fixes
    policy = CandidatePlanner(game, call) if call else WorldPlanner(game)
    return SimRunner(game, policy=policy, config=config), game


def stale_area(fixes: bool) -> None:
    # The scripted executor's call at this point, as E7 recorded it.
    sim, game = runner_for(900101, True, fixes, call='go_to("EW")')
    try:
        harness = sim.harness
        harness.load_memory(E7_POINT)
        target = harness.target
        key = target.map_key
        harness.config.max_steps = harness.step + 1
        asked = []
        plan = sim.policy.plan
        sim.policy.plan = lambda obs: (asked.append(harness.step), plan(obs))[1]
        try:
            harness.run()
        except Exception as exc:  # noqa: BLE001 - the step itself is what we read
            print(f"   (run ended: {type(exc).__name__}: {exc})")
        calls = [row.get("call", "") for row in harness.rows]
        results = [str(row.get("result", "")) for row in harness.rows]
        failures = harness.target_failures.count(key, "EW")
        stale_call = any('go_to("EW")' in call for call in calls)
        unknown = any("unknown label 'EW'" in result for result in results)
        if fixes:
            # The oracle then stops (STUCK), as the recorded episode did.
            check("A on: the planner is asked instead of the executor",
                  bool(asked) and not stale_call,
                  f"planner asked at {asked}, calls {calls}")
            check("A on: no failure counted for EW", failures == 0,
                  f"failures {failures}")
            last = harness.target_history.entries[-1]
            check("A on: EW recorded as done", last["label"] == "EW"
                  and last["outcome"] == "done", str(last))
        else:
            check("A off (old behaviour): go_to(EW) fails with unknown label",
                  stale_call and unknown, f"calls {calls} results {results}")
            check("A off (old behaviour): one failure counted for EW",
                  failures == 1, f"failures {failures}")
    finally:
        unregister(game.world)


def door_route(fixes: bool) -> None:
    sim, game = runner_for(900000, False, fixes)
    try:
        key = next(k for k, m in game.world.maps.items()
                   if m["name"] == "Dreabrook Town")
        game.key, game.x, game.y = key, 20, 17
        game._load_map()
        harness = sim.harness
        state = read_state(sim.emu)
        harness.world.update(state)
        seen = harness.world.seen.get(key, set())
        check("B setup: door (19, 22) seen, front (19, 23) unseen",
              (19, 22) in seen and (19, 23) not in seen)
        result = harness.nav.walk_to(19, 22)
        if fixes:
            check("B on: no route reported as such",
                  result.startswith("error: no known path") and
                  "explore first" in result, result)
        else:
            check("B off (old behaviour): reported as a warp that did not fire",
                  "did not fire" in result, result)
    finally:
        unregister(game.world)


def repeated_errors(fixes: bool) -> None:
    sim, game = runner_for(900000, False, fixes)
    try:
        harness = sim.harness
        policy = sim.policy
        error = "error: no known path from (27, 18) to the door at (19, 22)"
        harness.recent_calls = [
            {"step": 41 + i, "call": 'go_to("D2")', "result": error,
             "auto": False} for i in range(NAV_RETRY_LIMIT)]
        harness.target = Target(label="D2", intent="", kind="door", map_key=(105, 4),
                                set_step=50)
        reported = policy._repeated_navigation_error(ToolCall("go_to", ["D2"]))
        if fixes:
            check("C on: the town's D2 errors do not block the house's D2",
                  reported == "", reported)
        else:
            check("C off (old behaviour): the town's errors block the house's D2",
                  reported == error, reported)
        harness.recent_calls += [
            {"step": 50 + i, "call": 'go_to("D2")', "result": error,
             "auto": False} for i in range(NAV_RETRY_LIMIT)]
        reported = policy._repeated_navigation_error(ToolCall("go_to", ["D2"]))
        check(f"C {'on' if fixes else 'off'}: errors for this target still block it",
              reported == error, reported)
    finally:
        unregister(game.world)


def no_targets_left(fixes: bool) -> None:
    for open_label in (False, True):
        sim, game = runner_for(900000, False, fixes)
        try:
            harness = sim.harness
            state = read_state(sim.emu)
            harness.world.update(state)
            key = (state["map_group"], state["map_num"])
            labels = [item["label"] for item in harness.world.points(state)
                      if item["kind"] != "edge"]
            banned = labels[1:] if open_label else labels
            for label in banned:
                harness.target_failures.counts[(key, label)] = 2
            asked = []
            sim.policy.plan = lambda obs: asked.append(1)
            stopped = ""
            try:
                harness._replan_step(harness.step, state,
                                     Trigger("start", "start", "start", {}),
                                     [], None)
            except StopIteration as exc:
                stopped = str(exc)
            name = f"D {'on' if fixes else 'off'}"
            if open_label:
                check(f"{name}: one label open ({labels[0]}), planner asked",
                      asked == [1] and not stopped, f"stopped {stopped!r}")
            elif fixes:
                check(f"{name}: all {len(labels)} labels refused, run stops",
                      not asked and stopped == "no targets left"
                      and harness.stop_reason == "no targets left",
                      f"asked {asked} stopped {stopped!r}")
            else:
                check(f"{name} (old behaviour): all {len(labels)} labels "
                      "refused, planner asked anyway", asked == [1]
                      and not stopped, f"stopped {stopped!r}")
            check(f"{name}: the runner gives the policy call_line_hint",
                  getattr(sim.policy, "call_line_hint", None) is fixes)
        finally:
            unregister(game.world)


def call_line(fixes: bool) -> None:
    name = f"E {'on' if fixes else 'off'}"
    replies = {
        "call after prose": 'Next the door. set_target("D1")',
        "no call": "I will explore the town first.",
        "empty": "",
    }
    errors = {what: validate_planner_reply(reply, points=[],
                                           call_line_hint=fixes)[1]
              for what, reply in replies.items()}
    if fixes:
        check(f"{name}: call after prose says it must start its own line",
              "must start its own line" in errors["call after prose"],
              errors["call after prose"])
        check(f"{name}: a reply with no call says so",
              errors["no call"].startswith("error: no set_target call"),
              errors["no call"])
    else:
        check(f"{name} (old behaviour): call after prose is an empty reply",
              "empty reply" in errors["call after prose"],
              errors["call after prose"])
    check(f"{name}: an empty reply is still called empty",
          "empty reply" in errors["empty"], errors["empty"])


def visit_failures(fixes: bool) -> None:
    if not fixes:
        return  # off: _visit_failures is never called (_step_once)
    sim, game = runner_for(900000, False, fixes)
    try:
        harness = sim.harness
        here, there = (1, 1), (2, 2)
        counts = harness.target_failures.counts
        counts[(here, "D1")] = 2
        counts[(here, "N1")] = 2
        harness._note_route_failure(here, "D1", "blocked: no known path from")
        harness._note_route_failure(here, "D1", "error: no known path from")
        harness._note_route_failure(here, "N1", "blocked: object gone")
        state = {"map_group": 1, "map_num": 1}
        harness.new_tiles = 0
        harness._visit_failures(state)
        check("F on: no new tiles, nothing lifted", counts.get((here, "D1")) == 2,
              str(counts))
        harness.new_tiles = 3
        harness._visit_failures(state)
        check("F on: new tiles lift the no-route failure only",
              (here, "D1") not in counts and counts.get((here, "N1")) == 2,
              str(counts))
        harness._visit_failures({"map_group": 2, "map_num": 2})
        check("F on: a new map visit resets the counts",
              not harness.target_failures.counts and harness.failure_map == there,
              str(harness.target_failures.counts))
    finally:
        unregister(game.world)


def play(seed: int, fixes: bool, watch: set) -> tuple[dict, list]:
    """WorldPlanner on an E3 world; the outcomes of the watched targets."""
    from pokellmon import runner as harness_module
    world = generate_world(seed, battle_gates=__import__(
        "gen_sft_planner").world_setting(seed), first_stage_starter=True,
        worldgen_version=2)
    finish = harness_module.Runner._finish_target
    seen = []

    def watched(self, outcome, state, trigger):
        if self.target is not None and self.target.label in watch:
            seen.append((self.target.label, outcome))
        return finish(self, outcome, state, trigger)

    harness_module.Runner._finish_target = watched
    was = os.environ.get("POKELLMON_TARGET_FIXES")
    os.environ["POKELLMON_TARGET_FIXES"] = "1" if fixes else "0"
    try:
        return play_world(world), seen
    finally:
        harness_module.Runner._finish_target = finish
        if was is None:
            os.environ.pop("POKELLMON_TARGET_FIXES")
        else:
            os.environ["POKELLMON_TARGET_FIXES"] = was


def gate_steps_aside(fixes: bool) -> None:
    name = f"G {'on' if fixes else 'off'}"
    out, seen = play(900052, fixes, {"N3", "D3"})
    stuck = str(out.get("stop")).startswith("stuck")
    if fixes:
        check(f"{name}: the gate talk is done and the gym door then entered",
              ("N3", "done") in seen and ("D3", "done") in seen, str(seen))
        check(f"{name}: not stuck", not stuck, str(out.get("stop")))
    else:
        check(f"{name} (old behaviour): stuck", stuck, str(out.get("stop")))


def hidden_person(fixes: bool) -> None:
    name = f"H {'on' if fixes else 'off'}"
    points = [{"label": "XE", "kind": "exit", "direction": "east"},
              {"label": "D1", "kind": "door", "tile": (9, 12)},
              {"label": "D2", "kind": "door", "tile": (20, 9)},
              {"label": "S1", "kind": "sign", "tile": (2, 10)},
              {"label": "S2", "kind": "sign", "tile": (21, 10)}]
    scores = {"XE": -7.0, "D1": -7.0, "D2": -7.0, "S1": -6.0, "S2": -6.0}
    label = oracle_label(points, scores, -6.0, set(), fixes, lambda: [(20, 10)])
    if fixes:
        check(f"{name}: the sign nearest the out-of-view person",
              label == "S2", label)
        with_area = points + [{"label": "EN", "kind": "region", "tile": (25, 2)}]
        label = oracle_label(with_area, dict(scores, EN=-6.0), -6.0, set(),
                             fixes, lambda: [(20, 10)])
        check(f"{name}: an unexplored area comes first", label == "EN", label)
    else:
        check(f"{name} (old behaviour): stuck", label == "", label)
    out, _ = play(900007, fixes, set())
    stuck = str(out.get("stop")).startswith("stuck")
    check(f"{name}: world 900007 {'not ' if fixes else ''}stuck",
          stuck is not fixes, str(out.get("stop")))


def planner_in_battle(fixes: bool) -> None:
    name = f"I {'on' if fixes else 'off'}"
    plan = WorldPlanner.plan
    in_battle = []

    def counted(self, obs):
        in_battle.append(bool(read_state(self.runner.emu)["in_battle"]))
        return plan(self, obs)

    WorldPlanner.plan = counted
    try:
        play(900080, fixes, set())
    finally:
        WorldPlanner.plan = plan
    asked = sum(in_battle)
    if fixes:
        check(f"{name}: the planner is never asked in a battle", asked == 0,
              f"{asked} of {len(in_battle)}")
    else:
        check(f"{name} (old behaviour): the planner is asked in battles",
              asked > 10, f"{asked} of {len(in_battle)}")


def main() -> int:
    for fixes in (False, True):
        stale_area(fixes)
        door_route(fixes)
        repeated_errors(fixes)
        no_targets_left(fixes)
        call_line(fixes)
        visit_failures(fixes)
        gate_steps_aside(fixes)
        hidden_person(fixes)
        planner_in_battle(fixes)
    print("ALL PASS" if not FAILURES else f"{len(FAILURES)} FAILED")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
