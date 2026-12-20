"""RunConfig.fast_actions: unpaced frames outside model thinking, paced inside.

With the switch on, a live run's action frames (walking, text) are not held to
fps, while frames stepped during a model call keep the fps clock, so the game
moves exactly as far per second of thinking as before. Off must pace every
frame as before.

    .venv/bin/python spike/fast_actions_check.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.runner import FAST_FRAME_EVERY, RunConfig, Runner  # noqa: E402


class Live:
    def __init__(self):
        self.frames, self.audio, self.stats = [], 0, {}

    def push_frame(self, frame, png):
        self.frames.append(frame)

    def push_audio(self, frame, pcm, rate):
        self.audio += 1

    def set_thinking(self, value):
        pass


class Emu:
    audio_rate = 48000

    def __init__(self, runner):
        self.runner, self.frame = runner, 0

    def png_bytes(self):
        return b""

    def read_audio(self):
        return b"pcm"

    def step(self, count):
        for _ in range(count):
            self.frame += 1
            self.runner._live_frame(self.frame)


class Pacer:
    def __init__(self):
        self.waits, self.late = 0, 0

    def wait(self):
        self.waits += 1


class Policy:
    is_model = True


def runner(fast: bool) -> Runner:
    run = Runner.__new__(Runner)
    run.config = RunConfig(real_time=True, fast_actions=fast)
    run.live, run.pacer, run.policy = Live(), Pacer(), Policy()
    run.emu = Emu(run)
    return run


def think_frames(fast: bool, seconds: float = 0.5) -> int:
    run = runner(fast)
    _, frames = run._policy_call(lambda obs: time.sleep(seconds), None)
    return frames


def main() -> int:
    results = []
    off = runner(False)
    off.emu.step(40)
    results.append(("off: every action frame paced, shown and heard",
                    off.pacer.waits == 40 and len(off.live.frames) == 40
                    and off.live.audio == 40))
    on = runner(True)
    on.emu.step(40)
    results.append(("on: action frames unpaced, every Nth shown, no audio",
                    on.pacer.waits == 0
                    and len(on.live.frames) == 40 // FAST_FRAME_EVERY
                    and on.live.audio == 0))
    slow, quick = think_frames(False), think_frames(True)
    results.append((f"thinking keeps the fps clock (off {slow}, on {quick} "
                    "frames in 0.5 s)", abs(slow - quick) <= 3
                    and 25 <= quick <= 33))
    after = runner(True)
    after._policy_call(lambda obs: None, None)
    results.append(("thinking flag clears after the call",
                    after._model_thinking is False))
    for name, ok in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    passed = all(ok for _, ok in results)
    print("fast_actions:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
