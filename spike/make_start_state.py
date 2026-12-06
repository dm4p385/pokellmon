"""Rebuild the canonical start state (bedroom, party empty) from a cold boot.

The sequence is timing-sensitive; it is pinned here so the pre-registered
start state can be regenerated. Run with:

    .venv/bin/python spike/make_start_state.py

It writes states/bedroom.state and prints its frame and SHA-256.
With --new-game it writes states/new_game.state instead: the first frame of
Oak's speech, from which the model plays the intro and names both players.
The controls guide before it draws no readable text, so it is pressed through.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.state import intro_text_shown, read_state  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"


def mash(emu: Emu, presses: int, frames: int) -> None:
    for _ in range(presses):
        emu.press("a")
        emu.step(frames)


def main() -> None:
    emu = Emu(ROM, load_save=True, states_dir=ROOT / "states")
    emu.step(870)                      # title screen
    emu.press("start")
    emu.step(60)
    if "--new-game" in sys.argv:
        while not intro_text_shown(emu):  # controls guide, then Oak appears
            emu.press("a")
            for _ in range(40):
                emu.step(1)
                if intro_text_shown(emu):
                    break
        path = emu.save_state("new_game")
        print("frame", emu.frame_counter)
        print("sha256", hashlib.sha256(path.read_bytes()).hexdigest())
        return

    mash(emu, 16, 50)                  # controls + Oak intro
    mash(emu, 80, 25)                  # Oak speech
    emu.step(120)                      # player name entry

    mash(emu, 8, 60)                   # name "AAAAAAAAAA", confirm
    mash(emu, 30, 30)                  # rival name
    mash(emu, 12, 120)                 # final speech, fade in
    emu.step(240)

    path = emu.save_state("bedroom")
    emu.screenshot("bedroom")
    state = read_state(emu)
    print("frame", emu.frame_counter)
    print("map", state["map_name"], "pos", state["x"], state["y"], "party", len(state["party"]))
    print("sha256", hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
