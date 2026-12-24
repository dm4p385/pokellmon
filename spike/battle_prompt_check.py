"""The harness never answers a battle's yes/no box by itself.

"Will you change POKéMON?" (a trainer's next mon) and "Use next POKéMON?" (a
faint in a wild battle) open their box on the frame after the last letter. The
text before it reads `battle`, which the harness advances with A: one frame of
240 let that A answer YES. From every frame around both questions, on the real
game, advance() and a battle action's settling must stop at the box with no
answer given.

    .venv/bin/python spike/battle_prompt_check.py
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "spike")]

from pokellmon.state import read_state  # noqa: E402
from sim_faint_check import Real  # noqa: E402

FRAMES = 240


def frames_to_box(real: Real, kind: str) -> list[bytes]:
    """Snapshots of each frame after the last two A presses before the box."""
    if kind == "shift":
        real.trainer_battle(enemy_hp=1)
    else:
        real.wild()
    settle = real.tools._settle_battle
    real.tools._settle_battle = lambda halt_party=False: read_state(real.emu)
    real.tools.fight(1)
    real.tools._settle_battle = settle
    pages = []
    while read_state(real.emu)["situation"] != "choice":
        pages.append(real.emu.snapshot())
        real.emu.press("a")
        real.emu.step(90)
    frames = []
    for page in pages[-2:]:
        real.emu.restore(page)
        real.emu.press("a")
        for _ in range(FRAMES):
            frames.append(real.emu.snapshot())
            real.emu.step(1)
    return frames


def main() -> int:
    real = Real()
    passed = True
    for kind in ("shift", "next"):
        frames = frames_to_box(real, kind)
        for name, call in (("advance", real.tools.advance),
                           ("settle", lambda: real.tools._settle_battle(
                               halt_party=True))):
            seen = Counter()
            for frame in frames:
                real.emu.restore(frame)
                if read_state(real.emu)["situation"] != "battle":
                    continue
                call()
                seen[read_state(real.emu)["situation"]] += 1
            ok = bool(seen) and set(seen) <= (
                {"choice"} if name == "settle" else {"choice", "battle"})
            passed &= ok
            print(f"{'PASS' if ok else 'FAIL'}  {kind} question, {name} from "
                  f"{sum(seen.values())} frames of battle text: {dict(seen)}")
    print("battle_prompt:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
