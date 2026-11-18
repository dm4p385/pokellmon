"""Table of planner rejection reasons and acceptance across the 0.7 seeds.

Reads the run logs only.

    .venv/bin/python spike/planner_rejections.py
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "states/pilot"
OUT = ROOT / "spike/planner_rejections.txt"
RUNS = ["qwen_cd_seed1c", "qwen_cd_seed2", "qwen_cd_seed3"]


def reason_key(text: str) -> str:
    text = text.lower()
    if not text:
        return "accepted"
    if "what_changed" in text:
        return "missing what_changed"
    if "not in points" in text:
        return "label not in POINTS"
    if "no in-game source has named it" in text:
        return "reach_map not named in game"
    if "unknown key" in text:
        return "unknown key"
    if "not valid json" in text:
        return "not JSON"
    if "needs arg" in text or "arg must" in text:
        return "check arg problem"
    if "already tried" in text or "repeats the previous plan" in text:
        return "repeated target/plan"
    if "not one of the allowed checks" in text:
        return "unknown check"
    if "missing 'strategy'" in text or "strategy must" in text:
        return "strategy problem"
    return text[:50]


def main() -> None:
    lines = ["planner rejections (0.7 seeds)", ""]
    total_calls = accepted = 0
    all_latency: list[float] = []
    for tag in RUNS:
        path = PILOT / f"{tag}.jsonl"
        if not path.exists():
            lines.append(f"{tag}: missing")
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines()
                if line]
        calls = [row for row in rows if row.get("planner_called")]
        reasons = Counter(reason_key(row.get("planner_rejected", ""))
                          for row in calls)
        latency = [row["planner_latency_ms"] for row in calls
                   if row.get("planner_latency_ms")]
        first = sum(1 for row in calls
                    if not row.get("planner_rejected")
                    and not row.get("planner_repaired"))
        total_calls += len(calls)
        accepted += first
        all_latency.extend(latency)
        lines.append(f"{tag}: calls={len(calls)} first_reply_ok={first} "
                     f"({100 * first / max(1, len(calls)):.0f}%) "
                     f"median_latency_ms="
                     f"{statistics.median(latency) if latency else None}")
        for reason, count in reasons.most_common():
            lines.append(f"  {count:3d}  {reason}")
        lines.append("")
    lines.append(f"all: calls={total_calls} first_reply_ok={accepted} "
                 f"({100 * accepted / max(1, total_calls):.0f}%) "
                 f"median_latency_ms="
                 f"{statistics.median(all_latency) if all_latency else None}")
    text = "\n".join(lines) + "\n"
    OUT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
