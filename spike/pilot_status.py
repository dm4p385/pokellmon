"""One line per live run: where it is, what it spent, and its last planner replies.

    .venv/bin/python spike/pilot_status.py pilot1225_ds_s1 pilot1225_ds_s2 [-v N]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

PILOT = Path(__file__).resolve().parents[1] / "states/pilot"
# opencode-go/deepseek-v4.1-flash list price, models.dev 2026-12-25.
USD_IN, USD_OUT = 0.15e-6, 0.60e-6


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="+")
    parser.add_argument("-v", type=int, default=0, help="last N rows")
    args = parser.parse_args()
    for tag in args.tags:
        path = PILOT / f"{tag}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        planned = [row for row in rows if row.get("planner_called")]
        calls = tokens_in = tokens_out = 0
        for row in rows:
            for side in (row, {"tokens_in": row.get("planner_tokens_in"),
                               "tokens_out": row.get("planner_tokens_out")}):
                if side.get("tokens_out"):
                    calls += 1
                    tokens_in += side.get("tokens_in") or 0
                    tokens_out += side.get("tokens_out") or 0
        maps = []
        for row in rows:
            if not maps or maps[-1][1] != row["map"]:
                maps.append((row["step"], row["map"]))
        if not rows:
            print(f"{tag}: no steps yet")
            continue
        last = rows[-1]
        print(f"{tag}: step {last['step']} {last['map']} "
              f"checkpoint {(last.get('checkpoints') or {}).get('highest')} | "
              f"{calls} calls {len(planned)} planner, {tokens_in} in "
              f"{tokens_out} out, ${tokens_in*USD_IN + tokens_out*USD_OUT:.2f}"
              f" | row age {time.time() - path.stat().st_mtime:.0f}s")
        print("   maps:", " > ".join(f"{name}@{step}" for step, name in maps[-12:]))
        for row in rows[-args.v:] if args.v else []:
            print("  ", row["step"], row["situation"], row["call"], "->",
                  str(row["result"])[:110])


if __name__ == "__main__":
    main()
