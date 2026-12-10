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

    .venv/bin/python spike/target_fixes_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "src"))

from eval_executor import CandidatePlanner  # noqa: E402
from pokellmon.output import ToolCall  # noqa: E402
from pokellmon.sim.game import SimGame  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import (NAV_RETRY_LIMIT, SimRunner,  # noqa: E402
                                  WorldPlanner, read_state, sim_config)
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


def main() -> int:
    for fixes in (False, True):
        stale_area(fixes)
        door_route(fixes)
        repeated_errors(fixes)
    print("ALL PASS" if not FAILURES else f"{len(FAILURES)} FAILED")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
