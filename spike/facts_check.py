#!/usr/bin/env python3
"""RunConfig.facts_not_verdicts: the harness reports what happened and when,
never that a person is "done" (sft_v2e1_live1, Oak's lab).

The model talked to the three balls (N5-N7) before Oak's "Go on, choose!"
scene. At planner step 191 the prompt still said they were done or failed in
three places, the rules said "Never re-target a point marked done", and the
harness would refuse set_target("N5"). With the flag on, none of that holds;
with it off the prompt stays exactly as recorded.

Needs the snapshots from ``spike/outcome_table.py snapshot sft_v2e1_live1``,
run once as is and once with ``POKELLMON_FACTS_NOT_VERDICTS=1``.

    .venv/bin/python spike/facts_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from outcome_table import Captured, CapturePlanner, ROM, STATES  # noqa: E402
from pokellmon.emu import Emu  # noqa: E402
from pokellmon.output import validate_planner_reply  # noqa: E402
from pokellmon.runner import RunConfig, Runner  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon.target import Target, target_done  # noqa: E402

TABLE = ROOT / "states/tables/sft_v2e1_live1"
# Replayed with the switch off (as recorded) and on (POKELLMON_FACTS_NOT_VERDICTS=1).
SNAP = {False: TABLE / "snap", True: TABLE / "snap_facts"}
BALLS = ("N5", "N6", "N7")
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))


def planner_at(step: int, facts: bool):
    """The runner, policy and prompt of one snapshot's planner call."""
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    config = RunConfig(policy_name="llm", max_steps=0, max_model_calls=10_000,
                       max_tokens=10**9, max_seconds=10**6,
                       store_prompts=False, game_clock="pause", fps=60,
                       facts_not_verdicts=facts)
    runner = Runner(emu, CapturePlanner(""), config)
    runner.load_memory(SNAP[facts] / f"step_{step}")
    try:
        runner._step_once()
    except Captured as caught:
        runner.policy.captured = caught.args[0]
    return runner, runner.policy, runner.policy.planner_prompt


def section(prompt: str, name: str) -> list[str]:
    lines = prompt.splitlines()
    start = lines.index(f"== {name} ==")
    out = []
    for line in lines[start + 1:]:
        if line.startswith("== "):
            break
        out.append(line)
    return out


def run(facts: bool) -> None:
    tag = "on" if facts else "off"
    runner, policy, prompt = planner_at(191, facts)
    checklist = section(prompt, "CHECKLIST")
    balls = [line for line in checklist if line.split()[:1] and
             line.split()[0] in BALLS]
    check(f"[{tag}] three balls listed", len(balls) == 3, repr(balls))
    check(f"[{tag}] no ball line has a verdict",
          not any("· done" in line or "new scene" in line for line in balls),
          repr(balls))
    check(f"[{tag}] balls say when they were talked to",
          all("at step " in line for line in balls), repr(balls))
    history = section(prompt, "TARGET HISTORY")
    stale = [line for line in history
             if line.split("@")[0] in BALLS and "· done" in line]
    check(f"[{tag}] TARGET HISTORY gives no ball a verdict", not stale,
          repr(stale))
    known = next(line for line in section(prompt, "KNOWN")
                 if line.startswith("Tried and failed here"))
    check(f"[{tag}] a harness order refusal is not a failure",
          'talk_to("N7")' not in known, known)
    check(f"[{tag}] a world refusal is still a failure",
          'talk_to("N2")' in known, known)
    check(f"[{tag}] no 'never re-target done' rule",
          "Never re-target a point marked done" not in prompt, "")
    context = dict(getattr(policy, "objective_context", {}) or {})
    _, refusal = validate_planner_reply(
        'set_target("N5")', points=list(policy.captured.point_items),
        named=set(policy.captured.named or []),
        failed=policy.failed_targets, done=policy.done_labels,
        exhausted=policy.exhausted_targets, **context)
    check(f"[{tag}] set_target(\"N5\") accepted", refusal is None,
          str(refusal))
    before, early, _ = planner_at(122, facts)
    early_context = dict(getattr(early, "objective_context", {}) or {})
    _, refusal = validate_planner_reply(
        'set_target("N5")', points=list(early.captured.point_items),
        named=set(early.captured.named or []),
        failed=early.failed_targets, done=early.done_labels,
        exhausted=early.exhausted_targets, **early_context)
    check(f"[{tag}] step 122: a ball already talked to can be chosen",
          refusal is None, str(refusal))
    state = read_state(runner.emu)
    ball = next(item for item in runner.world.points(state)
                if item["label"] == "N5")
    target = Target(label="N5", intent="", kind="npc",
                    map_key=(state["map_group"], state["map_num"]),
                    tile=tuple(ball["tile"]),
                    object_id=ball.get("object_id"), set_step=runner.step)
    check(f"[{tag}] a re-set ball target is not done at once",
          not target_done(target, state, runner.world), "")


def recorded_prompt_unchanged() -> None:
    """Flag off: the logged prompt of step 191 is rebuilt byte for byte."""
    _, _, prompt = planner_at(191, False)
    logged = json.loads((SNAP[False] / "step_191_prompt.json").read_text())
    text = logged.get("prompt") if isinstance(logged, dict) else logged
    check("[off] step 191 prompt as recorded", prompt == text,
          "differs" if prompt != text else "")


def main() -> int:
    run(True)
    if "--red" in sys.argv:  # the old behaviour fails the same checks
        run(False)
    recorded_prompt_unchanged()
    failed = 0
    for name, ok, detail in RESULTS:
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}"
              + (f"  ({detail[:300]})" if not ok and detail else ""))
    print(f"{len(RESULTS) - failed}/{len(RESULTS)} pass")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
