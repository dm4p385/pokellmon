"""talk_to reaches a person across a counter (nurses, clerks).

The nurse N1 in the Viridian Pokemon Center stands at (7, 2) behind the
counter tile (7, 3); every tile next to her is counter or wall, so talk_to
answered "no way to stand next to N1" (sft_v3e2_primer5 steps 498-499, the
party at 6/25 HP never healed). Now talk_to stands at (7, 4), faces up and
presses A, as a player does: the check talks to her, answers her prompt and
wants a full-HP party. No GPU.

    .venv/bin/python spike/save_resume_point.py --run sft_v3e2_primer5 \
        --step 300 --name sft_v3e2_primer5_step300
    .venv/bin/python spike/counter_talk_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.llm import LLMPolicy  # noqa: E402
from pokellmon.maps import MAPS  # noqa: E402
from pokellmon.runner import Runner, RunConfig  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from save_resume_point import RESUME, ROM, SCRATCH, STATES  # noqa: E402

NAME = "sft_v3e2_primer5_step300"


def hp(state: dict) -> list[tuple[int, int]]:
    return [(mon["hp"], mon["max_hp"]) for mon in state["party"]]


def main() -> None:
    failures = []
    centre = next(data for data in MAPS.values()
                  if data["name"] == "Viridian City Pokemon Center")
    if (7, 3) not in centre["counters"]:
        failures.append("map data: (7, 3) is not a counter")
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    config = RunConfig(policy_name="llm", game_clock="pause",
                       target_fixes=True, facts_not_verdicts=True)
    runner = Runner(emu, LLMPolicy("check", "", "check"), config, log_path=SCRATCH / "counter_talk.jsonl",
                    manifest_path=SCRATCH / "counter_talk_manifest.json")
    runner.load_memory(RESUME / NAME)
    start = read_state(emu)
    runner.world.update(start, runner.step)  # the tiles on screen are seen
    # The run's own next move (step 301) brings the counter into view.
    print("go_to EW:", runner.nav.go_to("EW"))
    start = read_state(emu)
    runner.world.update(start, runner.step + 1)
    print("start", start["map_name"], (start["x"], start["y"]), "HP", hp(start))
    # Labels follow the order people came into view: find hers by tile.
    nurse = next((point["label"] for point in runner.nav._point_list(start)
                  if tuple(point["tile"]) == (7, 2)), None)
    if nurse is None:
        failures.append("no label on the nurse's tile (7, 2)")
        nurse = "N1"
    result = runner.nav.talk_to(nurse)
    state = read_state(emu)
    print(f"talk_to {nurse}:", result, "at", (state["x"], state["y"]))
    if not result.startswith("ok: interacted"):
        failures.append(f"talk_to {nurse}: {result}")
    # Her script: welcome, a yes/no (A is yes), the healing jingle, goodbye.
    for _ in range(40):
        if state["situation"] == "free":
            break
        runner.tools._tap("a", 90)
        state = read_state(emu)
    print("after", state["situation"], "HP", hp(state))
    if any(now != full for now, full in hp(state)):
        failures.append(f"party not healed: {hp(state)}")
    for failure in failures:
        print("FAIL", failure)
    print("FAIL" if failures else "PASS", "counter_talk_check")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
