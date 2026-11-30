"""Offline planner bench for the 0.9 single-target contract.

Builds a planner prompt from a recorded state plus harness memory, samples the
model N times (or a stub), and reports validity, latency, the chosen targets and
whether they are unchecked or repeat an old outcome. The script never chooses
sampling: pass the same flags the run uses.

    .venv/bin/python spike/planner_bench.py --stub
    .venv/bin/python spike/planner_bench.py --url https://.../v1 --key ... \
        --temperature 0.7 --top-p 0.8 --top-k 20 --min-p 0 \
        --presence-penalty 1.5 --repetition-penalty 1.0 --seed 1 --samples 3

Reports go to states/pilot/planner_bench_<utc>.{json,txt} (gitignored).
"""

from __future__ import annotations

import argparse
import json
import os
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
from pokellmon.output import validate_set_target  # noqa: E402
from pokellmon.plan import named_places  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon.target import KIND_WORDS, TargetHistory  # noqa: E402
from pokellmon.world import WorldMemory  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
PILOT = STATES / "pilot"
CASES = ["bedroom", "route_01_house1f", "route_02_pallet", "oaks_lab",
         "route1_entered2", "route_06_viridian", "world_oldman", "debug_grind5"]
HISTORY_LOGS = ["qwen_steer_seed1e", "qwen_cd_seed3"]


def history_from_log(tag: str, state: dict) -> tuple[TargetHistory, list]:
    """Approximate target history and talk replay from a recorded run."""
    history = TargetHistory()
    path = PILOT / f"{tag}.jsonl"
    talks = []
    if not path.exists():
        return history, talks
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    for row in rows:
        call = str(row.get("call", ""))
        if call.startswith("talk_to(") and row.get("map") == state["map_name"]:
            label = call.split('"')[1] if '"' in call else ""
            if label:
                talks.append(label)
        if row.get("planner_called"):
            plan = row.get("planner_plan") or {}
            steps = plan.get("plan") or []
            target = next((step.get("target") for step in steps
                           if isinstance(step, dict) and step.get("target")), "")
            if target:
                history.entries.append({
                    "label": target, "map": row.get("map", ""),
                    "outcome": "done" if plan.get("step_index") else "ended",
                    "calls": 0, "intent": ""})
    history.entries = history.entries[-8:]
    return history, talks


def build_case(emu: Emu, name: str) -> dict | None:
    try:
        emu.load_state(name)
    except (FileNotFoundError, OSError):
        return None
    emu.step(4)
    state = read_state(emu)
    world = WorldMemory().update(state, 0)
    history = TargetHistory()
    for tag in HISTORY_LOGS:
        derived, talks = history_from_log(tag, state)
        if derived.entries:
            history = derived
        if talks:
            for label in talks:
                world.record_talk(state, label, "")
            break
    obs = Observation.from_state(state, world, Journal(), 0,
                                 history=history.lines())
    return {"name": name, "state": state, "world": world,
            "prompt": obs.render_planner("start").text,
            "points": obs.point_items, "history": history,
            "named": set(obs.named)}


OLD_RULE = ("Choose the target from what the CHECKLIST shows. Prefer an "
            "unchecked point, or a target that moves the run forward. Do not "
            "repeat a target that already failed or expired twice in this "
            "map visit.")
NEW_RULE = ("Choose the target that best advances the current goal. Do not "
            "pick a point just because it is unchecked; an unchecked sign or "
            "person is only useful if it serves the current intent. Do not "
            "re-target a point already done in this map visit.")


def prompt_variant(prompt: str, variant: str) -> str:
    if variant == "old":
        return prompt.replace(NEW_RULE, OLD_RULE)
    return prompt


def sample(policy, case: dict, variant: str = "new") -> dict:
    started = time.perf_counter()
    reply = policy._chat(prompt_variant(case["prompt"], variant),
                         max_new_tokens=64)
    latency = (time.perf_counter() - started) * 1000
    target, error = validate_set_target(
        reply, points=case["points"], named=case["named"])
    first = error is None
    retries = 0
    if error is not None:
        retries = 1
        repair = (f"{prompt_variant(case['prompt'], variant)}\n\n== REJECTED ==\n{error}\n"
                  'Reply again with one set_target("<label or place>", '
                  '"<intent>") call.')
        started = time.perf_counter()
        reply = policy._chat(repair, max_new_tokens=64)
        latency = (time.perf_counter() - started) * 1000
        target, error = validate_set_target(
            reply, points=case["points"], named=case["named"])
    return {"reply": reply.strip()[:120], "first_ok": first,
            "retries": retries, "latency_ms": round(latency, 1),
            "target": target, "error": error}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=os.environ.get("POKELLMON_LLM_URL", ""))
    parser.add_argument("--key", default=os.environ.get("POKELLMON_LLM_KEY", ""))
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--stub", action="store_true")
    parser.add_argument("--variant", choices=("old", "new"), default="new",
                        help="old swaps the goal rule for the 0.9 wording")
    parser.add_argument("--cases", default="")
    parser.add_argument("--temperature", type=float, required=False)
    parser.add_argument("--top-p", type=float, required=False)
    parser.add_argument("--top-k", type=int, required=False)
    parser.add_argument("--min-p", type=float, required=False)
    parser.add_argument("--presence-penalty", type=float, required=False)
    parser.add_argument("--repetition-penalty", type=float, required=False)
    parser.add_argument("--seed", type=int, required=False)
    args = parser.parse_args()

    if not args.stub and not args.url:
        raise SystemExit("pass --url or --stub")
    if not args.stub and args.temperature is None:
        raise SystemExit("pass the sampling flags (temperature, top-p, ...)")

    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    names = args.cases.split(",") if args.cases else CASES
    cases = [case for case in (build_case(emu, name) for name in names)
             if case is not None]
    if args.stub:
        cases = cases[:1]

    class Stub:
        def _chat(self, prompt, max_new_tokens=64):
            assert "set_target(" in prompt
            return 'set_target("D1", "leave the room and look around")'

    if args.stub:
        policy = Stub()
    else:
        policy = LLMPolicy(args.url, args.key, args.model,
                           temperature=args.temperature, top_p=args.top_p,
                           top_k=args.top_k, min_p=args.min_p,
                           presence_penalty=args.presence_penalty,
                           repetition_penalty=args.repetition_penalty,
                           seed=args.seed, max_new_tokens=64, timeout=120)

    samples = max(1, args.samples)
    report = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "variant": args.variant,
              "sampling": {name: getattr(args, name) for name in
                           ("temperature", "top_p", "top_k", "min_p",
                            "presence_penalty", "repetition_penalty", "seed")},
              "samples": samples, "cases": []}
    total = valid = retried = 0
    latencies = []
    checked = repeated = chosen = 0
    for case in cases:
        rows = []
        for _ in range(samples):
            row = sample(policy, case, args.variant)
            rows.append(row)
            total += 1
            valid += 1 if row["target"] else 0
            retried += row["retries"]
            latencies.append(row["latency_ms"])
            target = row["target"]
            if not target:
                continue
            chosen += 1
            key = (case["state"]["map_group"], case["state"]["map_num"])
            world = case["world"]
            label = target["label"]
            unchecked = not (
                (target["kind"] == "npc" and world.talk_count(key, label))
                or (target["kind"] == "sign" and world.read_count_key(key, label))
                or (target["kind"] == "door" and world.entered_key(key, label))
                or (target["kind"] == "exit" and world.crossed_key(key, label))
                or (target["kind"] == "region" and world.reached_key(key, label)))
            checked += 1 if unchecked else 0
            old = {entry["label"]: entry["outcome"]
                   for entry in case["history"].entries}
            if label in old and old[label] in ("done", "expired", "failed"):
                repeated += 1
        case_targets = [row["target"]["label"] for row in rows
                        if row["target"]]
        report["cases"].append({
            "case": case["name"], "map": case["state"]["map_name"],
            "samples": [
                {"first_ok": row["first_ok"], "retries": row["retries"],
                 "latency_ms": row["latency_ms"],
                 "target": row["target"]["label"] if row["target"] else None,
                 "kind": row["target"]["kind"] if row["target"] else None,
                 "intent": row["target"]["intent"] if row["target"] else None,
                 "error": row["error"]} for row in rows],
            "targets": case_targets})
    report["overall"] = {
        "replies": total,
        "valid": valid,
        "first_reply_valid_rate": round(1 - retried / max(1, total), 3),
        "retries": retried,
        "median_latency_ms": round(statistics.median(latencies), 1)
        if latencies else None,
        "targets_chosen": chosen,
        "unchecked_share": round(checked / max(1, chosen), 3),
        "repeat_old_share": round(repeated / max(1, chosen), 3),
    }
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    suffix = ("stub" if args.stub
              else f"{args.variant}_{stamp}" if args.variant == "old"
              else stamp)
    out_json = PILOT / f"planner_bench_{suffix}.json"
    out_txt = PILOT / f"planner_bench_{suffix}.txt"
    out_json.write_text(json.dumps(report, indent=2))
    lines = [f"planner bench {report['utc']} samples={samples}",
             f"overall: {json.dumps(report['overall'])}", ""]
    for case in report["cases"]:
        lines.append(f"{case['case']} ({case['map']}): "
                     f"targets={case['targets']}")
        for row in case["samples"]:
            lines.append(f"  {'ok' if row['first_ok'] else 'retry'} "
                         f"{row['latency_ms']}ms target={row['target']} "
                         f"error={row['error']}")
    out_txt.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out_txt}")


if __name__ == "__main__":
    main()
