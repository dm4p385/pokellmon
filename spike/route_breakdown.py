"""Break down the continuous route log by situation and call class."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "spike/routes/route_to_brock.jsonl"

MODEL = {"walk_to", "walk_to_map", "interact", "fight", "switch", "use_item",
         "run", "choose"}
RAW = {"advance", "press_a", "wait", "hold_step"}
META = {"load_state", "checkpoint", "route_end"}
BATTLE_SITUATIONS = {"battle", "battle_menu", "battle_moves"}
SITUATION_LABELS = {
    "free": "free movement",
    "battle_menu": "battle menu",
    "battle_moves": "move list",
    "menu": "menu",
    "party_menu": "party menu",
    "bag_menu": "bag menu",
    "dialogue": "dialogue text",
    "battle": "battle text",
    "choice": "choice prompt",
}


def call_name(call: str) -> str:
    return call.split("(", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default=str(DEFAULT))
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.log).read_text().splitlines() if line]
    total = len(rows)

    situations = Counter()
    classes = Counter()
    raw = Counter()
    model_calls = Counter()
    previous_situation = None
    for row in rows:
        name = call_name(row["call"])
        before = previous_situation or row["situation"]
        situations[SITUATION_LABELS.get(before, before)] += 1
        if name in MODEL:
            classes["model decision"] += 1
            model_calls[name] += 1
        elif name == "face":
            classes["executor (face)"] += 1
        elif name in RAW:
            classes["raw/auto text"] += 1
            raw[name] += 1
        elif name in META:
            classes["metadata"] += 1
        else:
            classes["unknown"] += 1
        previous_situation = row["situation"]

    print(f"rows {total}")
    print("by situation when issued:")
    for label, count in situations.most_common():
        print(f"  {label:20} {count:5} {100*count/total:5.1f}%")
    print("by call class:")
    for label, count in classes.most_common():
        print(f"  {label:20} {count:5} {100*count/total:5.1f}%")
    print("model decisions by tool:")
    for name, count in model_calls.most_common():
        print(f"  {name:20} {count:5}")
    print("raw waits/holds:")
    for name in ("wait", "hold_step", "press_a", "advance"):
        print(f"  {name:20} {raw[name]:5}")

    # Grind + heal stage: after the Route 2 checkpoint to the healed checkpoint.
    start = next(r["step"] for r in rows if "route_09_route2" in r["call"])
    end = next(r["step"] for r in rows if "route_11_healed" in r["call"])
    grind = [r for r in rows if start <= r["step"] < end]
    counters = Counter()
    previous_battle = False
    for row in grind:
        name = call_name(row["call"])
        battleish = (
            row["in_battle"] or previous_battle
            or name in ("fight", "run")
            or row["situation"] in BATTLE_SITUATIONS
        )
        previous_battle = row["in_battle"]
        if name == "run":
            counters["runs"] += 1
        elif battleish:
            counters["fights"] += 1
        elif "Pokemon Center" in row["map"] or row["map"] == "Viridian City":
            counters["heal trips"] += 1
        else:
            counters["navigation to grass"] += 1
    print(f"grind + heal rows {len(grind)} (steps {start}..{end-1}):")
    for label, count in counters.most_common():
        print(f"  {label:20} {count:5} {100*count/max(1,len(grind)):5.1f}%")


if __name__ == "__main__":
    main()
