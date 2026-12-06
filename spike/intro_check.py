"""Check the model-played intro, from the first frame of Oak's speech.

A scripted stand-in for the model answers the intro's menus and keyboards;
the runner pages the text and waits out the animations. Checks that the names
and gender are the ones chosen, that the intro's words are clues and that the
menu and keyboard prompts show the game's options. No GPU, no network.

    .venv/bin/python spike/make_start_state.py --new-game   # once
    .venv/bin/python spike/intro_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.policy import ScriptedPolicy  # noqa: E402
from pokellmon.runner import Runner, RunConfig  # noqa: E402
from pokellmon.state import read_naming, read_state  # noqa: E402
from pokellmon.tools import Tools  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
RUN_DIR = STATES / "intro_check"
INTRO_CALLS = ['pick("GIRL")', 'type_name("Zoe")', 'choose("yes")',
               'pick("gary")', 'choose("no")', 'pick("NEW NAME")',
               'type_name("Blaze")', 'choose("yes")']
MAX_STEPS = 120
NICKNAME_OPEN_SLICES = 60


class IntroPolicy(ScriptedPolicy):
    """Answers only when asked, like a model: the runner pages the text."""

    def peek(self) -> str | None:
        return None

    def plan(self, obs):
        return None


class Check:
    def __init__(self) -> None:
        self.ok = True

    def add(self, name: str, passed: bool, detail: str = "") -> None:
        self.ok &= passed
        print(f"{name:56} {'PASS' if passed else 'FAIL'} {detail}")


def main() -> None:
    check = Check()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    runner = Runner(emu, IntroPolicy(INTRO_CALLS),
                    RunConfig(policy_name="intro", max_steps=MAX_STEPS,
                              store_prompts=True, max_model_calls=50,
                              max_tokens=500_000),
                    log_path=RUN_DIR / "intro.jsonl",
                    manifest_path=RUN_DIR / "intro_manifest.json",
                    events_path=RUN_DIR / "intro_events.jsonl")
    runner.load_start("new_game")
    try:
        runner.run()
    except StopIteration:
        pass
    rows = [json.loads(line) for line in
            (RUN_DIR / "intro.jsonl").read_text().splitlines() if line]
    state = read_state(emu)
    calls = [row["call"] for row in rows if not row.get("auto")
             and row["call"] != "wait"]
    check.add("every intro answer was the model's call",
              calls[:len(INTRO_CALLS)] == INTRO_CALLS, f"{calls[:9]}")
    check.add("the game reached the bedroom with the chosen names",
              state["map_name"] == "Player's house 2F"
              and state["player_name"] == "Zoe"
              and state["rival_name"] == "Blaze" and state["gender"] == 1,
              f"{state['map_name']} {state['player_name']} "
              f"{state['rival_name']} gender {state['gender']}")
    clues = runner.journal.clue_lines()
    check.add("Oak's grandson line is a clue from the new game",
              any("[New game]" in line and "This is my grandson" in line
                  for line in clues), f"{len(clues)} clues")
    menu = next((row for row in rows if row["situation"] == "intro_menu"), {})
    check.add("the menu prompt lists the game's options",
              "Menu options: BOY, GIRL" in menu.get("prompt", ""))
    keyboard = next((row for row in rows if row["situation"] == "naming"), {})
    check.add("the keyboard prompt names what is being named",
              "Naming keyboard: YOUR NAME? (up to 7 letters)"
              in keyboard.get("prompt", ""))
    check.add("no planner call before the bedroom",
              not any(row.get("planner_called") for row in rows
                      if row.get("map") == "New game"))
    emu.load_state("new_game")
    tools = Tools(emu)
    check.add("type_name refuses outside the keyboard",
              tools.type_name("Zoe").startswith("error: type_name is only"))
    check.add("pick refuses outside a menu",
              tools.pick("BOY").startswith("error: pick is only"))
    emu.load_state("dialogue_yesno")  # "give a nickname to this BULBASAUR?"
    tools.choose("yes")
    for _ in range(NICKNAME_OPEN_SLICES):
        if read_state(emu)["situation"] == "naming":
            break
        emu.step(10)
    title = read_naming(emu)["title"]
    check.add("a nickname keyboard is naming, titled with the species",
              read_state(emu)["situation"] == "naming"
              and title == "BULBASAUR's nickname?", repr(title))
    result = tools.type_name("Sprout")
    party = [mon.get("nickname") for mon in read_state(emu)["party"]]
    check.add("type_name sets the nickname", party == ["Sprout"],
              f"{result} {party}")
    print("Intro:", "PASS" if check.ok else "FAIL")
    if not check.ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
