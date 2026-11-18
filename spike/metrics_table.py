"""Side-by-side metrics for the 0.7 and 0.8 seed runs.

Reads the logs, manifests and stats only. Prints one row per run.

    .venv/bin/python spike/metrics_table.py
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "states/pilot"
OUT = ROOT / "spike/metrics_table.txt"
RUNS = {
    "0.7": ["qwen_cd_seed1c", "qwen_cd_seed2", "qwen_cd_seed3"],
    "0.8": ["qwen_steer_seed1", "qwen_steer_seed2", "qwen_steer_seed3"],
}
POINT = re.compile(r"^([DNSX][A-Z0-9]*|E[NSEW])\s+.*\((\d+), (\d+)\)", re.M)
CALL = re.compile(r"walk_to\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")


def load(tag: str) -> tuple[list[dict], dict, dict]:
    log = PILOT / f"{tag}.jsonl"
    rows = ([json.loads(line) for line in log.read_text().splitlines() if line]
            if log.exists() else [])
    manifest = {}
    stats = {}
    mp = PILOT / f"{tag}_manifest.json"
    sp = PILOT / f"{tag}_stats.json"
    if mp.exists():
        manifest = json.loads(mp.read_text())
    if sp.exists():
        stats = json.loads(sp.read_text())
    return rows, manifest, stats


def metrics(tag: str) -> dict:
    rows, manifest, stats = load(tag)
    executor = [row for row in rows
                if not row.get("auto") and row.get("policy") != "scripted"]
    calls = [row for row in rows if row.get("planner_called")]
    positions = [tuple(row.get("position") or ()) for row in executor]
    counts = Counter(positions)
    top2 = sum(count for _, count in counts.most_common(2))
    latency = [row["planner_latency_ms"] for row in calls
               if row.get("planner_latency_ms")]
    first_ok = sum(1 for row in calls if not row.get("planner_rejected")
                   and not row.get("planner_repaired"))
    stalls = Counter()
    for row in calls:
        if row.get("planner_trigger") == "stall":
            detail = row.get("planner_reasons") or []
            condition = "signature"
            for reason in detail:
                if "talk repeat" in reason:
                    condition = "talk"
                elif "movement loop" in reason:
                    condition = "movement"
            stalls[condition] += 1
    blocked = sum(1 for row in executor if row.get("step_blocked"))
    steps_done = 0
    if manifest.get("summary"):
        steps_done = manifest["summary"].get("plan_steps_done", 0)
    adherence = []
    for row in executor:
        target = row.get("step_target") or ""
        if not target:
            continue
        prompt = row.get("prompt") or ""
        tile = None
        for label, x, y in POINT.findall(prompt):
            if label == target:
                tile = (int(x), int(y))
                break
        call = row.get("call") or ""
        hit = target in call
        if not hit and tile is not None:
            match = CALL.match(call)
            if match:
                hit = abs(int(match.group(1)) - tile[0]) + \
                    abs(int(match.group(2)) - tile[1]) <= 1
        adherence.append(1 if hit else 0)
    checkpoints = {}
    if stats:
        checkpoints = {"highest": stats.get("highest_checkpoint", "")}
    else:
        checkpoints = {"highest": rows[-1]["checkpoints"]["highest"]
                       if rows else ""}
    return {
        "tag": tag,
        "steps": len(rows),
        "calls": len(executor),
        "planner_calls": len(calls),
        "first_ok": round(first_ok / len(calls), 3) if calls else None,
        "planner_ms": round(statistics.median(latency), 1) if latency else None,
        "unique_tiles": len(counts),
        "top2": round(100 * top2 / max(1, len(executor)), 1),
        "auto": sum(1 for row in rows if row.get("auto")),
        "checkpoint": checkpoints["highest"],
        "final_map": (stats or {}).get("final_map")
                      or (rows[-1]["map"] if rows else ""),
        "stalls": dict(stalls),
        "stall_total": sum(stalls.values()),
        "recovered": (manifest.get("summary") or {}).get("stall_recovered", "n/a"),
        "adherence": round(statistics.mean(adherence), 3) if adherence else "n/a",
        "steps_done": steps_done or "n/a",
        "calls_per_step": (round(len(executor) / steps_done, 1)
                           if steps_done else "n/a"),
        "blocked": blocked,
        "errors": (manifest.get("summary") or {}).get("errors_model",
                                                      stats.get("errors", 0)),
        "drift": (manifest.get("summary") or {}).get("errors_drift", "n/a"),
        "interrupted": (manifest.get("summary") or {}).get("interrupted", "n/a"),
        "whiteouts": (manifest.get("summary") or {}).get("whiteouts", 0),
    }


def main() -> None:
    rows = []
    for prompt_version, tags in RUNS.items():
        for tag in tags:
            rows.append((prompt_version, metrics(tag)))
    columns = ["steps", "calls", "planner_calls", "first_ok", "planner_ms",
               "unique_tiles", "top2", "auto", "checkpoint", "final_map",
               "stall_total", "recovered", "adherence", "steps_done",
               "calls_per_step", "blocked", "errors", "drift", "interrupted",
               "whiteouts"]
    lines = ["run metrics (0.7 vs 0.8)", "",
             f"{'run':22} {'ver':4} " + " ".join(f"{c:>9}" for c in columns)]
    for version, data in rows:
        lines.append(f"{data['tag']:22} {version:4} " + " ".join(
            f"{str(data.get(c, ''))[:9]:>9}" for c in columns))
    lines.append("")
    for version, data in rows:
        lines.append(f"{data['tag']}: stalls={data['stalls']}")
    text = "\n".join(lines) + "\n"
    OUT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
