"""loop_guard: stale out-of-battle text gets B instead of A; max_stale_steps.

Resumes sft_v3e2_primer5 before step 360 (Viridian school) and replays its
recorded replies: at step 363 the planner's talk_to("S1") opens the
blackboard's topic list, where auto A read the same topics until the 900-step
cap. With loop_guard the harness presses B after STALE_TEXT_LIMIT stale pages
and the player is free again; without it the loop runs on. No GPU.

    .venv/bin/python spike/save_resume_point.py --run sft_v3e2_primer5 \
        --step 360 --name sft_v3e2_primer5_step360
    .venv/bin/python spike/loop_guard_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.runner import STALE_TEXT_LIMIT, Runner, RunConfig  # noqa: E402
from save_resume_point import PILOT, RESUME, ROM, SCRATCH, STATES, \
    RecordedPolicy  # noqa: E402

RUN = "sft_v3e2_primer5"
NAME = "sft_v3e2_primer5_step360"
STEPS = 60


class Recorded(RecordedPolicy):
    """Stops the run once the recorded replies run out (after the B)."""

    def plan(self, obs):
        if not self.plans:
            raise StopIteration
        return super().plan(obs)

    def act(self, obs):
        if not self.acts:
            raise StopIteration
        return super().act(obs)


def replay(loop_guard: bool, stale: int | None = None) -> tuple[list[dict], str]:
    rows = [json.loads(line) for line in
            (PILOT / f"{RUN}.jsonl").read_text().splitlines() if line]
    manifest = json.loads((PILOT / f"{RUN}_manifest.json").read_text())
    later = [row for row in rows if row["step"] >= 360]
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    config = RunConfig(policy_name="llm", max_steps=360 + STEPS,
                       max_model_calls=10_000, max_tokens=10**9,
                       max_seconds=10**6, store_prompts=False,
                       game_clock="pause", fps=60,
                       target_fixes=bool(manifest.get("target_fixes")),
                       **{name: bool(value) for name, value
                          in (manifest.get("switches") or {}).items()})
    config.loop_guard = loop_guard
    config.max_stale_steps = stale
    log = SCRATCH / f"loop_guard_{int(loop_guard)}.jsonl"
    runner = Runner(emu, Recorded(later, emu), config, log_path=log,
                    manifest_path=SCRATCH / f"loop_guard_{int(loop_guard)}_manifest.json")
    runner.load_memory(RESUME / NAME)
    runner.run()
    return ([json.loads(line) for line in log.read_text().splitlines() if line],
            runner.stop_reason)


def main() -> None:
    failures = []
    off, _ = replay(False)
    if any(row["call"] == "press_b()" for row in off):
        failures.append("loop_guard off pressed B")
    if off[-1]["situation"] != "dialogue":
        failures.append(f"off: wanted the old loop, ended {off[-1]['situation']}")
    on, _ = replay(True)
    # No-progress stop: the old loop's last new text is at step 374.
    stopped, reason = replay(False, stale=30)
    if reason != "no progress" or stopped[-1]["step"] > 374 + 30:
        failures.append(f"no-progress stop: {reason} at step {stopped[-1]['step']}")
    else:
        print(f"no-progress stop after step {stopped[-1]['step']}")
    pressed = [row for row in on if row["call"] == "press_b()"]
    if not pressed:
        failures.append("loop_guard on never pressed B")
    else:
        row = pressed[0]
        print(f"B at step {row['step']}: {row['result']}")
        if not row["result"].endswith("-> free"):
            failures.append(f"B did not free the player: {row['result']}")
        talk = next(r["step"] for r in on if r["call"] == 'talk_to("S1")')
        if row["step"] - talk > 2 * STALE_TEXT_LIMIT:
            failures.append(f"B came {row['step'] - talk} steps after the talk")
    for failure in failures:
        print("FAIL", failure)
    print("FAIL" if failures else "PASS", "loop_guard_check")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
