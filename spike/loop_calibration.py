"""Calibrate the loop-check window and tile limit on recorded pilot runs.

Reads the run logs only; no emulator. For each (window, tile limit) prints when
the movement condition fires, false alarms (progress within 5 executor calls)
and long low-tile stretches it missed. The talk-repeat condition is reported
separately.

    .venv/bin/python spike/loop_calibration.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "states/pilot"
OUT = ROOT / "spike/loop_calibration.txt"
RUNS = ["qwen_cd_seed1c", "qwen_cd_seed2", "qwen_cd_seed3",
        "qwen_long3_bedroom_t0", "qwen_long3_rival_t0",
        "qwen_long3_viridian_t0", "qwen_long4_rival_t0"]
WINDOWS = (15, 20, 30)
TILES = (2, 3, 4)
TALK = re.compile(r'talk_to\(\s*"([A-Za-z]+[0-9]+)"\s*\)')


def text_tail(prompt: str) -> str:
    marker = "== TEXT READ =="
    if marker not in prompt:
        return ""
    tail = prompt.split(marker, 1)[1].split("== RECENT ==", 1)[0]
    lines = [line.strip() for line in tail.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def rows_from(tag: str) -> list[dict]:
    path = PILOT / f"{tag}.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    out = []
    for row in rows:
        if row.get("auto"):
            continue
        if row.get("situation") != "free":
            continue
        match = TALK.match(str(row.get("call", "")))
        out.append({
            "step": row.get("step"),
            "map": row.get("map"),
            "pos": tuple(row.get("position") or (0, 0)),
            "progress": bool(row.get("progress")),
            "talk": match.group(1) if match else None,
            "text": text_tail(row.get("prompt", "")) if match else "",
        })
    return out


def calibrate() -> str:
    lines = ["loop calibration (movement window / tile limit)", ""]
    for window in WINDOWS:
        for limit in TILES:
            lines.append(f"window {window}, tiles {limit}")
            for tag in RUNS:
                rows = rows_from(tag)
                fires = false = missed = 0
                index = 0
                while index < len(rows):
                    end = index + window
                    if end > len(rows):
                        break
                    span = rows[index:end]
                    if len({row["map"] for row in span}) == 1 and \
                            len({row["pos"] for row in span}) <= limit:
                        fires += 1
                        if any(row["progress"]
                               for row in rows[end:end + 5]):
                            false += 1
                        index = end
                        continue
                    index += 1
                # Missed: a stretch of 2*window rows where any window of
                # `window` stays inside the limit, above the last fire.
                cursor = 0
                while cursor + window <= len(rows):
                    span = rows[cursor:cursor + window]
                    if (len({row["map"] for row in span}) == 1
                            and len({row["pos"] for row in span}) <= limit):
                        cursor += window
                        continue
                    if (len({row["map"] for row in rows[cursor:cursor + 2 * window]})
                            == 1
                            and len({row["pos"]
                                     for row in rows[cursor:cursor + 2 * window]})
                            <= limit):
                        missed += 1
                        cursor += 2 * window
                        continue
                    cursor += 1
                lines.append(f"  {tag:24} fires={fires:3d} false={false:3d} "
                             f"missed={missed:3d} rows={len(rows)}")
            lines.append("")
    lines.append("talk repeat (3rd talk to one label, same last text)")
    for tag in RUNS:
        rows = rows_from(tag)
        talks = [row for row in rows if row["talk"]]
        fires = 0
        counts: dict[str, int] = {}
        last: dict[str, str] = {}
        for row in talks:
            label = row["talk"]
            counts[label] = counts.get(label, 0) + 1
            if (counts[label] >= 3 and last.get(label)
                    and last[label] == row["text"]):
                fires += 1
            last[label] = row["text"]
        lines.append(f"  {tag:24} talks={len(talks):3d} fires={fires:2d} "
                     f"labels={sorted(counts)}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    text = calibrate()
    OUT.write_text(text)
    print(text)
