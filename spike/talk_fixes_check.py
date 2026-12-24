"""RunConfig.talk_fixes, on the real game (live-run audit, 2026-12-22).

- a person who walks off while the player comes over is followed
  (sft_v6b_primer2 step 47: N2 left (8, 16); talk_to pressed A at nothing);
- a finished talk ends its target before the model is asked again
  (sft_v2e2_primer2 steps 48-53: talking to N1 with nothing new to say left
  "TARGET: N1 · not done yet", so the model talked to N1 again).

Off must behave as recorded.

    .venv/bin/python spike/save_resume_point.py --run sft_v6b_primer2 \\
        --step 47 --name talk_wanderer --verify 1
    .venv/bin/python spike/save_resume_point.py --run sft_v2e2_primer2 \\
        --step 48 --name talk_repeat --verify 3
    .venv/bin/python spike/talk_fixes_check.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "spike")]

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.runner import Runner, RunConfig  # noqa: E402
from save_resume_point import (PILOT, RESUME, ROM, STATES,  # noqa: E402
                               RecordedPolicy)


def replay(emu: Emu, run: str, name: str, first: int, steps: int,
           fixes: bool) -> list[dict]:
    """The run's own replies from resume point ``name``."""
    rows = [json.loads(line) for line in
            (PILOT / f"{run}.jsonl").read_text().splitlines()]
    manifest = json.loads((PILOT / f"{run}_manifest.json").read_text())
    config = RunConfig(
        policy_name="llm", max_steps=first + steps, max_model_calls=10_000,
        max_tokens=10**9, max_seconds=10**6, game_clock="pause", fps=60,
        store_prompts=True, target_fixes=bool(manifest.get("target_fixes")),
        talk_fixes=fixes, **manifest["switches"])
    with tempfile.TemporaryDirectory() as folder:
        log = Path(folder) / "log.jsonl"
        runner = Runner(emu, RecordedPolicy(rows[first:], emu), config,
                        log_path=log, manifest_path=Path(folder) / "m.json")
        runner.load_memory(RESUME / name)
        runner.run()
        return [json.loads(line) for line in log.read_text().splitlines()]


def main() -> int:
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    results = []
    for fixes, want in ((False, "error: nothing to interact with"),
                        (True, "ok: interacted")):
        row = replay(emu, "sft_v6b_primer2", "talk_wanderer", 47, 1, fixes)[0]
        results.append((f"talk_to a person who walked off, fixes={fixes}: "
                        f"{row['result'][:60]}",
                        row["result"].startswith(want)))
    for fixes, want in ((False, "N1"), (True, "N2")):
        rows = replay(emu, "sft_v2e2_primer2", "talk_repeat", 48, 7, fixes)
        asked = [row for row in rows[1:] if not row["auto"]][0]
        line = next(line for line in asked["prompt"].splitlines()
                    if line.startswith("TARGET:"))
        results.append((f"the next prompt after the talk, fixes={fixes}: "
                        f"{line[:46]}", line.startswith(f"TARGET: {want} ")))
    for name, ok in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    passed = all(ok for _, ok in results)
    print("talk_fixes:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
