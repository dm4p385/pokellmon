"""Feed the 1,394-call route through the H5 runner with AUTO handling text.

The route log supplies every call. Metadata rows (start load, checkpoints and
the end marker) are setup/evidence and are skipped: the runner loads the start
state itself and never saves or restores mid-run. AUTO consumes the route's
`advance`/`press_a` calls in dialogue and battle text, so they cost no model
call. `model_calls_needed` counts the high-level tool calls a model policy would
have had to supply.

Run:
    .venv/bin/python spike/route_feed.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.plan import Plan, Subgoal  # noqa: E402
from pokellmon.policy import ScriptedPolicy  # noqa: E402
from pokellmon.prompts import GOAL  # noqa: E402
from pokellmon.runner import MODEL_TOOLS, Runner, RunConfig  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
LOG = ROOT / "spike/routes/route_to_brock.jsonl"
OUT = ROOT / "spike/route_feed.txt"
RUN_DIR = STATES / "runner_check"
META = {"load_state", "checkpoint", "route_end"}


def call_name(call: str) -> str:
    return call.split("(", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default=str(LOG))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.log).read_text().splitlines()
            if line]
    end_rows = [row for row in rows if row["call"] == "route_end"]
    if not end_rows:
        raise SystemExit("route log has no route_end row")
    original_hash = end_rows[-1]["result"].removeprefix("ram ")

    skipped = Counter()
    calls = []
    for row in rows:
        name = call_name(row["call"])
        if name in META:
            skipped[name] += 1
            continue
        calls.append(row["call"])

    plan = Plan(goal=GOAL, strategy="Follow the recorded route.",
                subgoals=[Subgoal("Reach a place you have not visited",
                                  "reach_new_map")],
                steps=["Follow the recorded calls."])
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    policy = ScriptedPolicy(calls, plan)
    runner = Runner(
        emu, policy,
        # The reference route was recorded with the old post-warp settle;
        # replaying it frame for frame needs that settle.
        RunConfig(policy_name="route", max_model_calls=10_000,
                  max_tokens=10_000_000, store_prompts=False,
                  warp_settle=""),
        log_path=RUN_DIR / "route_steps.jsonl",
        manifest_path=RUN_DIR / "route_manifest.json",
        initial_plan=plan)
    runner.load_start("bedroom")
    summary = runner.run()
    names = Counter(call_name(row["call"]) for row in runner.rows)
    auto_text = summary["auto_steps"]
    raw = names["wait"] + names["hold_step"] + names["press_a"]
    executor = names["face"]
    action_calls = sum(names[name] for name in MODEL_TOOLS)
    planner_calls = summary["replans"]
    model_calls = summary["model_calls_needed"]
    hash_ok = summary["final_ram_hash"] == original_hash
    expected = 1394
    print("route rows", len(rows), "skipped", dict(skipped), "fed", len(calls))
    print("runner rows", summary["steps"], "auto text", auto_text,
          "raw waits/holds/A", raw, "executor face", executor)
    print("action decisions", action_calls, "planner calls", planner_calls,
          "model calls needed", model_calls)
    print("model calls made", summary["model_calls"],
          "model tokens in/out", summary["tokens_in"], summary["tokens_out"])
    print("rendered prompt calls", summary["rendered_prompts"],
          "rendered prompt tokens", summary["rendered_prompt_tokens"])
    print("final", summary["final_map"], summary["final_position"],
          "level", summary["final_level"], "hp", summary["final_hp"])
    print("original ram", original_hash)
    print("runner ram  ", summary["final_ram_hash"], "match", hash_ok)
    print("by call:", dict(sorted(names.items())))

    checks = {
        "rows": len(rows) == expected,
        "fed": len(calls) == expected - sum(skipped.values()),
        "hash": hash_ok,
        "action_calls": action_calls == 192,
        "model_calls": model_calls == 192 + planner_calls,
        "model_tokens": summary["tokens_in"] == 0
                        and summary["tokens_out"] == 0,
        "rendered_prompts": summary["rendered_prompts"]
                            == summary["steps"] - auto_text + planner_calls,
    }
    ok = all(checks.values())
    lines = [
        "H5 route feed: " + ("PASS" if ok else "FAIL"),
        f"route_rows: {len(rows)}",
        f"skipped: {dict(sorted(skipped.items()))}",
        f"fed_calls: {len(calls)}",
        f"runner_steps: {summary['steps']}",
        f"auto_text: {auto_text}",
        f"raw_waits_holds_a: {raw}",
        f"executor_face: {executor}",
        f"action_calls: {action_calls}",
        f"planner_calls: {planner_calls}",
        f"model_calls_needed: {model_calls}",
        f"model_calls_made: {summary['model_calls']}",
        f"model_tokens_in: {summary['tokens_in']}",
        f"model_tokens_out: {summary['tokens_out']}",
        f"rendered_prompts: {summary['rendered_prompts']}",
        f"rendered_prompt_tokens: {summary['rendered_prompt_tokens']}",
        f"final_map: {summary['final_map']}",
        f"final_position: {summary['final_position']}",
        f"final_level: {summary['final_level']}",
        f"final_hp: {summary['final_hp']}",
        f"original_ram: {original_hash}",
        f"runner_ram: {summary['final_ram_hash']}",
        f"checks: {checks}",
        f"run_log: {RUN_DIR / 'route_steps.jsonl'}",
        f"manifest: {RUN_DIR / 'route_manifest.json'}",
    ]
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("H5 route:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
