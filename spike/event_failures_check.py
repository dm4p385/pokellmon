"""facts_not_verdicts: a battle or a new scene lifts earlier target failures.

sft_v3e2_primer2: go_to("D2") failed twice while Oak's and the rival's
scripts held the player in place; the door was refused for the rest of the
visit and the run ended with "no targets left". A failure from before a battle
or a new scene on that map must no longer refuse the target, and KNOWN must say
it came before.

    .venv/bin/python spike/event_failures_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.maps import MAPS  # noqa: E402
from pokellmon.runner import RunConfig, Runner  # noqa: E402
from pokellmon.target import FailureCounter  # noqa: E402

LAB = next(key for key, data in MAPS.items() if data["name"] == "Oak's lab")


def runner(facts: bool) -> Runner:
    run = Runner.__new__(Runner)
    run.config = RunConfig(facts_not_verdicts=facts)
    run.target_failures = FailureCounter()
    run.target_failures.bump(LAB, "D2")
    run.target_failures.bump(LAB, "D2")
    run.route_failures = {}
    run.failures = {"Oak's lab": ['go_to("D2")']}
    run.step = 231
    return run


def main() -> int:
    results = []
    on = runner(True)
    before = on.target_failures.blocked_targets(LAB)
    on._lift_failures_after_event(LAB, "a battle")
    results.append(("facts: D2 refused before, not after the battle",
                    before == {"D2"}
                    and on.target_failures.blocked_targets(LAB) == set()))
    results.append(("facts: KNOWN says the failure came before",
                    on.failures["Oak's lab"]
                    == ['go_to("D2") (before a battle at step 231)']))
    on._lift_failures_after_event(LAB, "a new scene")
    results.append(("marked once", on.failures["Oak's lab"]
                    == ['go_to("D2") (before a battle at step 231)']))
    off = runner(False)
    off._lift_failures_after_event(LAB, "a battle")
    results.append(("off: unchanged", off.target_failures.blocked_targets(LAB)
                    == {"D2"} and off.failures["Oak's lab"] == ['go_to("D2")']))
    results.extend(party_cases())
    results.extend(blocked_walk_cases())
    results.extend(only_exit_cases())
    for name, ok in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    passed = all(ok for _, ok in results)
    print("event_failures:", "PASS" if passed else "FAIL")
    return 0 if passed else 1



def party_cases() -> list[tuple[str, bool]]:
    """lift_on_party (sft_v6b_primer1): the starter from a ball talk lifts the
    D2 failures from Oak's script; off, or no new POKeMON, changes nothing."""
    lab = {"map_group": LAB[0], "map_num": LAB[1]}
    empty, one = dict(lab, party=[]), dict(lab, party=[{"hp": 21}])
    cases = []
    for name, lift, before, after, want in (
            ("party: starter lifts D2", True, empty, one, set()),
            ("party: off keeps D2 refused", False, empty, one, {"D2"}),
            ("party: no new POKeMON keeps D2", True, one, one, {"D2"})):
        run = runner(True)
        run.config = RunConfig(facts_not_verdicts=True, lift_on_party=lift)
        run._lift_on_party_change(before, after)
        cases.append((name, run.target_failures.blocked_targets(LAB) == want))
    run = runner(True)
    run.config = RunConfig(facts_not_verdicts=True, lift_on_party=True)
    run._lift_on_party_change(empty, one)
    cases.append(("party: KNOWN says before the new POKeMON",
                  run.failures["Oak's lab"]
                  == ['go_to("D2") (before a new POKéMON at step 231)']))
    return cases


def blocked_walk_cases() -> list[tuple[str, bool]]:
    from pokellmon.runner import blocked_walk_result
    from pokellmon.output import ToolCall
    points = [{"label": "D2", "kind": "door"}, {"label": "XN", "kind": "exit"},
              {"label": "S1", "kind": "sign", "tile": (6, 7)},
              {"label": "S4", "kind": "sign", "tile": (32, 10)},
              {"label": "EE", "kind": "region"}]
    stopped = "ok: stopped at (6, 8); a text opened (situation dialogue)"
    door = blocked_walk_result(ToolCall("go_to", ["D2"]), stopped, points, True)
    sign = blocked_walk_result(ToolCall("go_to", ["S1"]), stopped, points, True)
    # sft_v3e2_primer5_r300c: the old man's scene at (22, 11).
    grandpa = "ok: stopped at (22, 11); a text opened (situation dialogue)"
    area = blocked_walk_result(ToolCall("go_to", ["EE"]), grandpa, points, True)
    far_sign = blocked_walk_result(ToolCall("talk_to", ["S4"]), grandpa,
                                   points, True)
    moved = blocked_walk_result(ToolCall("go_to", ["D2"]), stopped, points,
                                False)
    entered = blocked_walk_result(ToolCall("go_to", ["D2"]),
                                  "ok: entered Pallet Town", points, True)
    return [
        ("a door walk stopped by text is an error naming the door",
         door == "error: did not reach D2; stopped at (6, 8); a text opened "
                 "(situation dialogue)"),
        ("a sign walk stopped by its text stays ok", sign == stopped),
        ("an area walk stopped by a scene is an error",
         area == "error: did not reach EE; stopped at (22, 11); a text "
                 "opened (situation dialogue)"),
        ("a talk_to a far sign stopped by a scene is an error",
         far_sign.startswith("error: did not reach S4; stopped at (22, 11)")),
        ("a map change is not a failed walk", moved == stopped),
        ("an entered door stays ok", entered == "ok: entered Pallet Town"),
    ]



class QuietWorld:
    """Every door is exhausted; points are given per case."""
    def __init__(self, points):
        self._points = points

    def points(self, state):
        return self._points

    def door_exhausted(self, state, label, visits):
        return 3

    def same_reply(self, state, label):
        return False

    def read_same2(self, state, label):
        return False

    def talk_done(self, key, label):
        return False

    def read_count(self, state, label):
        return 1


def only_exit_cases() -> list[tuple[str, bool]]:
    state = {"map_group": 4, "map_num": 1}

    def refused(points, facts=True):
        run = runner(facts)
        run.world = QuietWorld(points)
        run.policy = type("P", (), {})()
        run.done_places = set()
        run._refusal_context(state)
        return set(run.policy.exhausted_targets)

    one = [{"label": "D1", "kind": "door"}, {"label": "S1", "kind": "sign"}]
    two = one + [{"label": "D2", "kind": "door"}]
    return [
        ("facts: a map's only exit is never exhausted", refused(one) == set()),
        ("facts: with two exits a quiet door is still refused",
         refused(two) == {"D1", "D2"}),
        ("off: the only exit is refused as before",
         refused(one, facts=False) == {"D1"}),
    ]


if __name__ == "__main__":
    raise SystemExit(main())
