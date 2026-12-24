#!/usr/bin/env python3
"""Run rerender_planner_v6_names.py on the v6b2 folder without editing it.

The original script hardcodes its NEW_ROWS/NEW_WORLDS/NEW_OUT paths. This
adapter imports it, points those module globals at
states/sft/planner_decode_new_v6b3, and calls its process_folder() for the
new rows only (same v6a/v6b logic, switches and verification). Worker
processes get the paths through a small picklable wrapper.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPIKE = Path(__file__).resolve().parent
for _path in (str(SPIKE), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import rerender_planner_v6_names as rr  # noqa: E402

SFT = ROOT / "states" / "sft"
SRC = SFT / "planner_decode_new_v6b3"
OUT = SFT / "planner_decode_new_v6b3_names"
_ORIG_JOB = rr.rerender_world_job


def _patched_job(payload):
    _rr = __import__("rerender_planner_v6_names")
    _rr.NEW_ROWS = SRC / "rows.jsonl"
    _rr.NEW_WORLDS = SRC / "worlds"
    _rr.NEW_OUT = OUT
    return _ORIG_JOB(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify", type=int, default=20)
    args = parser.parse_args()
    rr.NEW_ROWS = SRC / "rows.jsonl"
    rr.NEW_WORLDS = SRC / "worlds"
    rr.NEW_OUT = OUT
    rr.rerender_world_job = _patched_job
    rows = rr.read_jsonl(rr.NEW_ROWS)
    rr.process_folder(rows, "new", OUT, max(1, min(6, args.workers)),
                      args.verify, "planner_decode_new_v6b3",
                      history_decorations=None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
