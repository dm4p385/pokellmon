"""Replay fixed inputs and hash full RAM at fixed intervals.

Two replays:
  battle: rival battle to the end, including move choices and text advances.
  intro:  bedroom through the walk to the Oak trigger and the dialogue after it.

Run:
    .venv/bin/python spike/determinism.py --replay both --runs 5
    .venv/bin/python spike/determinism.py --replay battle --runs 1

The second form is the fresh-process check: compare its one run with the first
run from the multi-run invocation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.state import read_state  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
INTERVAL = 500

# One press = hold A for 10 frames, then wait 90. 80 presses finish the fight.
BATTLE_ACTIONS = [("a", 10, 90)] * 80

# Walk from the bedroom to Pallet Town, then to the Oak trigger at (12, 1),
# then advance the dialogue. Frames are the values used in the spike.
INTRO_ACTIONS = [
    ("hold", "right", 45), ("hold", "up", 32), ("hold", "right", 48),
    ("hold", "up", 32), ("hold", "left", 16), ("hold", "left", 16),
    ("hold", "down", 16), ("hold", "left", 16), ("hold", "down", 16),
    *[("hold", "down", 16)] * 10,
    *[("hold", "left", 16)] * 7,
    ("hold", "up", 16), ("hold", "right", 16), ("hold", "down", 300),
    *[("hold", "right", 16)] * 6,
    *[("hold", "down", 16)] * 5,
    ("hold", "up", 16),
    *[("hold", "up", 16)] * 20,
    *[("a", 10, 120)] * 32,
]


def replay(emu: Emu, start: str, actions, interval: int = INTERVAL) -> dict:
    emu.load_state(start)
    start_frame = emu.frame_counter
    marks: list[dict] = []
    next_mark = interval

    def advance(frames: int) -> None:
        nonlocal next_mark
        for _ in range(frames):
            emu.step(1)
            elapsed = emu.frame_counter - start_frame
            while elapsed >= next_mark:
                marks.append({"frame": next_mark, "hash": emu.ram_hash()})
                next_mark += interval

    for action in actions:
        if action[0] == "hold":
            _, key, frames = action
            emu.hold(key)
            advance(frames)
            emu.release(key)
        else:
            _, hold_frames, wait_frames = action
            emu.hold("a")
            advance(hold_frames)
            emu.release("a")
            advance(wait_frames)

    state = read_state(emu)
    return {
        "start": start,
        "interval": interval,
        "marks": marks,
        "final_hash": emu.ram_hash(),
        "final_frame": emu.frame_counter,
        "final_situation": state["situation"],
        "final_map": state["map_name"],
        "final_flags": state["flags"],
        "final_party_count": len(state["party"]),
    }


def hash_list(result: dict) -> list[str]:
    return [mark["hash"] for mark in result["marks"]] + [result["final_hash"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", choices=["battle", "intro", "both"], default="both")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--out", default=str(ROOT / "spike/determinism.json"))
    args = parser.parse_args()

    replays = []
    if args.replay in ("battle", "both"):
        replays.append(("battle", "rival_battle", BATTLE_ACTIONS))
    if args.replay in ("intro", "both"):
        replays.append(("intro", "bedroom", INTRO_ACTIONS))

    output = {
        "rom_sha1": hashlib.sha1(ROM.read_bytes()).hexdigest(),
        "interval": INTERVAL,
        "replays": {},
    }
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)

    for name, start, actions in replays:
        runs = []
        for _ in range(args.runs):
            runs.append(replay(emu, start, actions))
        hashes = [hash_list(run) for run in runs]
        identical = len({tuple(h) for h in hashes}) == 1
        first = runs[0]
        print(f"{name}: {len(first['marks'])} intervals, final frame {first['final_frame']}, "
              f"situation {first['final_situation']}, identical {identical}")
        if not identical:
            lengths = {len(h) for h in hashes}
            print("  run hash lengths differ:", lengths)
            for index, h in enumerate(hashes[1:], start=2):
                for mark, (a, b) in enumerate(zip(hashes[0], h)):
                    if a != b:
                        print(f"  first divergence vs run {index} at mark {mark} "
                              f"({mark * INTERVAL} frames)")
                        break
                else:
                    if len(h) != len(hashes[0]):
                        print(f"  run {index} length mismatch")
                break
        output["replays"][name] = {
            "runs": [hash_list(run) for run in runs],
            "marks": [mark["frame"] for mark in first["marks"]],
            "identical": identical,
            "final": {
                "frame": first["final_frame"],
                "situation": first["final_situation"],
                "map": first["final_map"],
                "flags": first["final_flags"],
                "party_count": first["final_party_count"],
            },
        }

    Path(args.out).write_text(json.dumps(output, indent=2) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
