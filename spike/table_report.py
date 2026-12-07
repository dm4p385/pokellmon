"""Summarise outcome tables: score every forced label, dedupe states, and say
how often the logged choice was among the best.

    .venv/bin/python spike/table_report.py [--json OUT]
"""
import argparse
import glob
import json
import os
import re
from collections import Counter, defaultdict

TABLES = "states/tables"
TIERS = ["nothing", "new tiles", "new text", "new map", "new party/item",
         "new checkpoint"]
NAMES = ["refused", "blacked out"] + TIERS
HELD_OUT = ("Route 1", "Viridian")
TARGET = re.compile(r'set_target\(([^)]*)\)')


def tier(row: dict) -> int:
    if row["refused"] or row["unresolved"]:
        return -2
    if any(event["type"] == "whiteout" for event in row["events"]):
        return -1
    before, after = row["before"], row["after"]
    if row["checkpoints_reached"]:
        return 5
    if (len(after["party"]) > len(before["party"])
            or len(after["items"]) > len(before["items"])):
        return 4
    if len(after["visited"]) > len(before["visited"]):
        return 3
    if after["clues"] > before["clues"]:
        return 2
    if after["seen_tiles"] > before["seen_tiles"]:
        return 1
    return 0


def chosen(raw: str) -> list[str]:
    found = TARGET.findall(raw or "")
    return re.findall(r'"([^"]+)"', found[-1]) if found else []


def state_key(run_dir: str, step: int, before: dict, labels: tuple) -> tuple:
    with open(f"{run_dir}/snap/step_{step}_prompt.json") as f:
        meta = json.load(f)
    # The logged map and position are read after the step's action, so key
    # on the snapshot's own facts and its label set instead.
    flags = tuple(sorted(k for k, v in before["flags"].items() if v))
    return (before["map"], flags, len(before["party"]),
            tuple(before["items"]), len(before["visited"]), labels), meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json")
    args = parser.parse_args()
    states: dict[tuple, dict] = {}
    for path in sorted(glob.glob(f"{TABLES}/*/outcomes.jsonl")):
        run_dir = os.path.dirname(path)
        rows: dict[int, list] = defaultdict(list)
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                rows[row["step"]].append(row)
        for step, group in rows.items():
            key, meta = state_key(run_dir, step, group[0]["before"],
                                  tuple(sorted({r["label"] for r in group})))
            scores = {r["label"]: tier(r) for r in group}
            entry = states.setdefault(key, {
                "map": group[0]["before"]["map"], "scores": scores, "picks": [],
                "runs": set(), "where": f"{os.path.basename(run_dir)}:{step}"})
            entry["runs"].add(os.path.basename(run_dir))
            pick = chosen(meta["raw"])
            if pick:
                entry["picks"].append((os.path.basename(run_dir), pick[0]))
    total = len(states)
    by_map = Counter(e["map"] for e in states.values())
    best_dist = Counter(NAMES[max(e["scores"].values()) + 2]
                        for e in states.values())
    informative = [e for e in states.values()
                   if len({s for s in e["scores"].values()}) > 1]
    hit = defaultdict(lambda: [0, 0])
    for e in states.values():
        top = max(e["scores"].values())
        for run, label in e["picks"]:
            arm = "deepseek" if run.startswith("deepseek") else "9b"
            good = e["scores"].get(label, -2) == top
            hit[arm][0] += good
            hit[arm][1] += 1
            hit[arm + (" held-out" if e["map"].startswith(HELD_OUT) else " train")][0] += good
            hit[arm + (" held-out" if e["map"].startswith(HELD_OUT) else " train")][1] += 1
    print(f"distinct states {total}, informative (labels differ) {len(informative)}")
    print("by map:", dict(by_map.most_common()))
    print("best label tier:", dict(best_dist.most_common()))
    print("logged pick was a best label:")
    for arm, (good, n) in sorted(hit.items()):
        print(f"  {arm:18s} {good}/{n} = {good / n:.0%}" if n else f"  {arm} 0")
    if args.json:
        with open(args.json, "w") as f:
            for key, e in states.items():
                f.write(json.dumps({"map": e["map"], "where": e["where"],
                                    "runs": sorted(e["runs"]),
                                    "scores": e["scores"], "picks": e["picks"]}) + "\n")


if __name__ == "__main__":
    main()
