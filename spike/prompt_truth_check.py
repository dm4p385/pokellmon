"""What the prompt says about the game is true and complete (live-run audit,
2026-12-22).

- a wild battle's opening is `battle`, not `battle_menu`: gBattleCommunication
  still holds the last battle's menu state, so run() and fight() were offered,
  refused, and then listed under "Tried and failed here" (sft_v3e2_primer4
  steps 289 and 354, sft_v2e2_primer1_r890 step 1167);
- every known map has one name everywhere: the Viridian Mart read as
  `map 5,3`, and the Pokemon Centers had two names, so failures there were
  never lifted;
- a full TARGET HISTORY drops the oldest entry, not the newest;
- a lab-sized checklist keeps its doors.

    .venv/bin/python spike/prompt_truth_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.maps import MAPS  # noqa: E402
from pokellmon.observation import Observation  # noqa: E402
from pokellmon.prompts import GOAL  # noqa: E402
from pokellmon.state import MAP_NAMES, read_state  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
BATTLES = {"battle_intro_stale_menu": "battle", "battle_menu": "battle_menu",
           "battle_moves": "battle_moves", "battle_text": "battle",
           "fixture_route7_menu": "battle_menu"}
# Nine people with a quoted last reply each, four signs, one door: Oak's lab
# in sft_v3e2_primer4 step 222, where the door line was cut.
LAB = [f'N{i}  person   ({i},4)  RIVAL · talked 2x, last at step 21{i} · '
       f'last: "{"Heh, I do not need to be greedy like you. I am mature!"}"'
       f' · a new scene played since' for i in range(1, 10)]
LAB += [f"S{i}  sign     ({i},1)   read 1x" for i in range(1, 5)]
LAB += ["D2  door     (6,12)   -> Pallet Town · visited 3x"]


def main() -> int:
    results = []
    emu = Emu(ROM, load_save=True, states_dir=ROOT / "states", strict=True)
    for name, want in BATTLES.items():
        emu.load_state(name)
        got = read_state(emu)["situation"]
        results.append((f"{name} reads {want} (got {got})", got == want))
    # The intro must still reach the real menu.
    emu.load_state("battle_intro_stale_menu")
    for _ in range(20):
        if read_state(emu)["situation"] == "battle_menu":
            break
        emu.press("a", 2)
        emu.step(90)
    results.append(("the intro reaches battle_menu",
                    read_state(emu)["situation"] == "battle_menu"))
    wrong = [key for key, data in MAPS.items()
             if MAP_NAMES.get(key) != data["name"]]
    results.append((f"one name per map (wrong: {wrong})", not wrong))
    history = [f"S{i}@Viridian City · blocked: did not reach S{i}; stopped at "
               "(22, 11); a text opened (situat · 2 calls"
               for i in range(1, 9)]
    obs = Observation(
        goal=GOAL, subgoals=[], plan=[], situation="free", tools=[],
        location="X", position=(0, 0), party=[], bag=[], badges=0,
        local_map="LOCAL MAP", known=[], journal=[], recent=[], points=[],
        checklist=LAB, target_line="", objective="", notes=[], intent="",
        history=history, named=[], loop_line="", trail="", point_items=[],
        progress="", failures=[], clues=[])
    text = obs.render_planner("start").text
    results.append(("the newest target history entry is shown",
                    history[-1] in text))
    results.append(("the lab's door is on the checklist", LAB[-1] in text))
    for name, ok in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    passed = all(ok for _, ok in results)
    print("prompt_truth:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
