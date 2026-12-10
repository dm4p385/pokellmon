"""Self-check for a planner data folder: replay every world with its own
recorded replies (planner_key_audit.Replay) on the harness setting it was
played with, and compare each decision's stored prompt byte for byte with
the prompt the replay shows at that step. A mismatch means the stored row is
not what the harness sends, and the folder must not be used.

    .venv/bin/python spike/planner_replay_check.py FOLDER [WORKERS]
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def check_world(folder: str, seed: int) -> tuple[int, int, int, list]:
    """(seed, rows, matching, first mismatches)."""
    import planner_key_audit as audit
    path = Path(folder) / f"{seed}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    world = next(row for row in rows if row["kind"] == "world")
    decisions = [row for row in rows if row["kind"] == "decision"]
    os.environ["POKELLMON_TARGET_FIXES"] = \
        "1" if world.get("target_fixes") else "0"
    entry = audit.load_worlds(Path(folder))[seed]
    replay = audit.Replay(seed, entry)
    prompts: dict[int, str] = {}
    original = audit.Replay.prompt_seen

    def prompt_seen(self, prompt, record):
        prompts.setdefault(record["step"], prompt)
        return original(self, prompt, record)

    replay.prompt_seen = prompt_seen.__get__(replay)
    try:
        replay.run()
    except Exception:  # noqa: BLE001 - a diverged replay ends early
        pass
    finally:
        replay.cleanup()
    bad = [row["step"] for row in decisions
           if prompts.get(row["step"]) != row["prompt"]]
    return seed, len(decisions), len(decisions) - len(bad), bad[:3]


def main() -> int:
    folder = Path(sys.argv[1])
    folder = folder / "worlds" if (folder / "worlds").is_dir() else folder
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    seeds = sorted(int(path.stem) for path in folder.glob("*.jsonl")
                   if path.stem.isdigit())
    total = same = 0
    failed = []
    with ProcessPoolExecutor(workers) as pool:
        for seed, rows, matching, bad in pool.map(
                check_world, [str(folder)] * len(seeds), seeds):
            total += rows
            same += matching
            if matching != rows:
                failed.append((seed, rows - matching, bad))
    print(f"{same} of {total} planner prompts re-render identical "
          f"({len(seeds)} worlds)")
    for seed, count, bad in failed:
        print(f"  seed {seed}: {count} differ, first steps {bad}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
