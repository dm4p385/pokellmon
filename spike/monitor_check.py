"""Check the watcher's run summary (`pokellmon.monitor.RunMonitor`).

Feeds hand-made step rows and proves each panel's numbers: refusals and their
streak, prompt blocks, loop measures, harness-health counts, alerts and cost.

    .venv/bin/python spike/monitor_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokellmon.monitor import RunMonitor  # noqa: E402

PLANNER_PROMPT = """== GOAL ==
Earn your first gym badge.
OBJECTIVE: Find PROF. OAK

== NOTES ==
[step 0, Oak's lab] Oak is not in his lab

== YOUR LAST PLANS ==
[step 0, Oak's lab] You planned: D1, EN. You said: "Oak is away". Since then: nothing new read

== CHECKLIST ==
D1  door     (6,12)   -> Pallet Town
EN  unseen area north  5 tiles (4,6) · not reached

== TARGET HISTORY ==
N1@Oak's lab · done · 2 calls

== KNOWN ==
Not done on other maps: Pallet Town: area EN

== CLUES ==
C1 [Player's house 1F] person N1: "PROF. OAK, next door, was looking for you."
"""


class Check:
    def __init__(self) -> None:
        self.ok = True

    def add(self, name: str, passed: bool, detail: str) -> None:
        self.ok &= passed
        print(f"{name:52} {'PASS' if passed else 'FAIL'} {detail}")


def row(step: int, **extra) -> dict:
    base = {"step": step, "map": "Oak's lab", "position": [5, 5],
            "result": "ok", "progress": [], "planner_called": False}
    base.update(extra)
    return base


def main() -> None:
    check = Check()
    monitor = RunMonitor()
    monitor.update(row(0, planner_called=True, planner_prompt=PLANNER_PROMPT,
                       planner_raw='set_target("EN")', planner_trigger="start"))
    for step in (1, 2, 3):
        monitor.update(row(step, planner_called=True,
                           planner_raw='thinking\nset_target("Oak\'s lab")',
                           planner_rejected="error: you are already in Oak's lab."
                                            " Valid targets now: door: D1"))
    monitor.update(row(4, result="error: nothing to interact with"))
    monitor.update(row(5, map="Pallet Town",
                       result="ok: talked; you have talked to them 1 time before"))
    monitor.update(row(6, map="Oak's lab", progress=[{"type": "new_journal"}]))
    snap = monitor.snapshot(run_seconds=1000, gpu_rate_per_second=0.000542,
                            batch="2/3")
    measures = snap["measures"]

    check.add("refusals keep the reply and the reason",
              snap["refusals"][-1] == {"step": 3, "reply": 'set_target("Oak\'s lab")',
                                       "reason": "error: you are already in "
                                                 "Oak's lab. Valid targets now: "
                                                 "door: D1"},
              f"{snap['refusals'][-1]}")
    check.add("refusal streak and rate",
              measures["refusal_streak"] == 3 and measures["refusal_rate"] == 0.75,
              f"{measures['refusal_streak']} {measures['refusal_rate']}")
    check.add("objective comes from the prompt",
              snap["objective"] == "Find PROF. OAK", f"{snap['objective']}")
    check.add("prompt blocks are kept by name",
              set(snap["sections"]) == {"CHECKLIST", "CLUES", "KNOWN",
                                        "NOTES", "TARGET HISTORY", "YOUR LAST PLANS"}
              and "Oak is not in his lab" in snap["sections"]["NOTES"]
              and "You planned: D1, EN" in snap["sections"]["YOUR LAST PLANS"]
              and snap["sections"]["CHECKLIST"].startswith("D1  door"),
              f"{sorted(snap['sections'])}")
    check.add("a map round trip counts as back-and-forth",
              measures["back_forth"] == 1 and measures["maps"] == 2,
              f"{measures['back_forth']} {measures['maps']}")
    check.add("re-reads and harness health are counted",
              measures["rereads"] == 1
              and snap["health"]["nothing to interact"] == 1, f"{snap['health']}")
    check.add("new text resets the quiet count", measures["quiet_steps"] == 0,
              f"{measures['quiet_steps']}")
    check.add("alerts name the streak and the recent harness failure",
              any("refused 3 times" in alert for alert in snap["alerts"])
              and any("nothing to interact" in alert for alert in snap["alerts"]),
              f"{snap['alerts']}")
    check.add("GPU cost and batch position", snap["gpu_cost"] == 0.54
              and snap["batch"] == "2/3", f"{snap['gpu_cost']} {snap['batch']}")
    monitor.update(row(7, planner_called=True, planner_raw='set_target("D1")'))
    check.add("an accepted reply ends the streak",
              monitor.snapshot()["measures"]["refusal_streak"] == 0, "")
    print("Monitor:", "PASS" if check.ok else "FAIL")
    if not check.ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
