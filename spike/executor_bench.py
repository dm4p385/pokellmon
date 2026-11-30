"""Offline executor-adherence bench: does the chosen call advance the TARGET?

Feeds the exact executor prompt (target line plus tools) for recorded states and
classifies the reply: a valid call that moves to the target (go_to(label),
talk_to for a person/sign, walk_to next to the target tile, walk_to_map for a
place) versus one that does not. Sampling is passed in, never chosen here.

    .venv/bin/python spike/executor_bench.py --stub
    .venv/bin/python spike/executor_bench.py --url ... --key ... \
        --temperature 0.7 --top-p 0.8 --top-k 20 --min-p 0 \
        --presence-penalty 1.5 --repetition-penalty 1.0 --seed 1 --samples 3
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.journal import Journal  # noqa: E402
from pokellmon.llm import LLMPolicy  # noqa: E402
from pokellmon.observation import Observation  # noqa: E402
from pokellmon.output import parse_tool_call, validate_tool_call  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon.world import WorldMemory  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
PILOT = STATES / "pilot"
CASES = ["bedroom", "route_01_house1f", "route_02_pallet", "oaks_lab"]
WALK = re.compile(r"walk_to\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")


def build_case(emu: Emu, name: str) -> dict | None:
    try:
        emu.load_state(name)
    except (FileNotFoundError, OSError):
        return None
    emu.step(4)
    state = read_state(emu)
    world = WorldMemory().update(state, 0)
    points = world.points(state)
    target = next((item for item in points if item["kind"] == "door"), None) \
        or next((item for item in points if item["kind"] in ("npc", "region")),
                None)
    if target is None:
        return None
    done = {"door": "you go through it", "npc": "you talk to them",
            "sign": "you read it", "region": "you stand in that area"}.get(
                target["kind"], "you reach it")
    obs = Observation.from_state(
        state, world, Journal(), 0,
        target={"label": target["label"], "kind": target["kind"],
                "tile": target.get("tile"), "status": "not done yet",
                "done": done},
        intent="reach the target")
    return {"name": name, "state": state, "target": target,
            "prompt": obs.render().text}


def advances(call, target: dict) -> bool:
    if call.name == "go_to" and call.args and str(call.args[0]) == target["label"]:
        return True
    if call.name == "talk_to" and target["kind"] in ("npc", "sign") \
            and call.args and str(call.args[0]) == target["label"]:
        return True
    if call.name == "walk_to_map" and target["kind"] == "place" \
            and call.args and str(call.args[0]).upper() == \
            str(target["label"]).upper():
        return True
    if call.name == "walk_to" and target.get("tile") and len(call.args) == 2:
        tile = target["tile"]
        return abs(int(call.args[0]) - tile[0]) + \
            abs(int(call.args[1]) - tile[1]) <= 1
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=os.environ.get("POKELLMON_LLM_URL", ""))
    parser.add_argument("--key", default=os.environ.get("POKELLMON_LLM_KEY", ""))
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--stub", action="store_true")
    parser.add_argument("--cases", default="")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--min-p", type=float)
    parser.add_argument("--presence-penalty", type=float)
    parser.add_argument("--repetition-penalty", type=float)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    if not args.stub and (not args.url or args.temperature is None):
        raise SystemExit("pass --url and the sampling flags, or --stub")
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    names = args.cases.split(",") if args.cases else CASES
    cases = [case for case in (build_case(emu, name) for name in names)
             if case is not None]
    if args.stub:
        cases = cases[:1]

    if args.stub:
        class Stub:
            def _chat(self, prompt, max_new_tokens=64):
                assert "TARGET:" in prompt
                label = re.search(r"TARGET: (\S+)", prompt).group(1)
                return f'go_to("{label}")'
        policy = Stub()
    else:
        policy = LLMPolicy(args.url, args.key, args.model,
                           temperature=args.temperature, top_p=args.top_p,
                           top_k=args.top_k, min_p=args.min_p,
                           presence_penalty=args.presence_penalty,
                           repetition_penalty=args.repetition_penalty,
                           seed=args.seed, max_new_tokens=64, timeout=120)

    total = valid = advanced = 0
    latencies = []
    rows = []
    for case in cases:
        for _ in range(max(1, args.samples)):
            started = time.perf_counter()
            reply = policy._chat(case["prompt"], max_new_tokens=64)
            latency = (time.perf_counter() - started) * 1000
            total += 1
            latencies.append(latency)
            call, error = validate_tool_call(
                reply, situation="free",
                offered=case.get("tools") or ["walk_to", "go_to", "talk_to",
                                              "interact", "face", "explore"])
            good = error is None
            valid += 1 if good else 0
            hit = bool(good and advances(call, case["target"]))
            advanced += 1 if hit else 0
            rows.append({"case": case["name"], "target": case["target"]["label"],
                         "kind": case["target"]["kind"],
                         "reply": reply.strip()[:80], "valid": good,
                         "advances": hit, "error": error})
    report = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "samples": max(1, args.samples),
        "overall": {"replies": total, "valid": valid,
                    "advances": advanced,
                    "valid_rate": round(valid / max(1, total), 3),
                    "adherence_rate": round(advanced / max(1, total), 3),
                    "median_latency_ms": round(statistics.median(latencies), 1)
                    if latencies else None},
        "rows": rows,
    }
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = PILOT / f"executor_bench_{stamp}.txt"
    lines = [f"executor bench {report['utc']} samples={args.samples}",
             f"overall: {json.dumps(report['overall'])}"]
    for row in rows:
        lines.append(f"  {row['case']:20} target={row['target']:6} "
                     f"valid={row['valid']} advances={row['advances']} "
                     f"reply={row['reply']!r}")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
