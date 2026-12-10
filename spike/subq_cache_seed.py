"""Seed the SubQ reply cache (subq_client) with the replies already recorded
by earlier SubQ data runs, so a regenerated run replays them for free.

A regenerated world asks SubQ the same prompts as the recorded run until the
fixed harness first shows something different; those prompts hit this cache
and get the recorded reply, exactly as a replay would, and only the new
prompts reach the server. Only a reply recorded for that exact prompt is
used. A prompt recorded with two different replies is left out (the run asks
again), and so is an empty reply or one with a provider error.

Sources: planner worlds (decision rows: prompt, raw) and executor prompts
(teacher subq: prompt, reply). Each entry's transport names the run it came
from, so a row's label source stays traceable (subq_client.transport_of).

    .venv/bin/python spike/subq_cache_seed.py [SOURCE ...]
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from subq_client import SubqClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [ROOT / "states/sft" / name for name in (
    "planner_subq_v1", "planner_subq_v2", "planner_subq_v3",
    "executor_subq_v1", "executor_subq_v2", "executor_subq_v3")]


def pairs(source: Path):
    for path in sorted((source / "worlds").glob("*.jsonl")) + \
            sorted((source / "prompts").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("kind") == "decision":
                reply = row.get("raw") or ""
            elif row.get("teacher") == "subq" and not row.get("teacher_error"):
                reply = row.get("reply") or ""
            else:
                continue
            if row.get("prompt") and reply.strip():
                yield row["prompt"], reply


def main() -> int:
    client = SubqClient()
    sources = [Path(arg) for arg in sys.argv[1:]] or SOURCES
    replies: dict[str, set] = defaultdict(set)
    origin: dict[str, str] = {}
    for source in sources:
        for prompt, reply in pairs(source):
            replies[prompt].add(reply)
            origin.setdefault(prompt, source.name)
    written = existing = conflicts = 0
    for prompt, found in replies.items():
        if len(found) > 1:
            conflicts += 1
            continue
        key = client.key(prompt)
        path = client._cache_file(key)
        if path.is_file():
            existing += 1
            continue
        record = {"text": next(iter(found)), "model": "opencode-go/"
                  + client.model["id"], "key": key, "seconds": 0.0,
                  "attempts": 0, "transport":
                  f"opencode run --agent player (recorded in {origin[prompt]})"}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}")
        tmp.write_text(json.dumps(record))
        os.replace(tmp, path)
        written += 1
    print(f"{len(replies)} recorded prompts: {written} written, {existing} "
          f"already cached, {conflicts} left out (two different replies)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
