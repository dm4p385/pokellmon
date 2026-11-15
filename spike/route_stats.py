"""Print per-stage call counts from a route JSONL log.

Run after spike/route_to_brock.py:
    .venv/bin/python spike/route_stats.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROUTES = ROOT / "spike/routes"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default=str(ROUTES / "route_to_brock.jsonl"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.log).read_text().splitlines() if line]
    checkpoints = {}
    for row in rows:
        if row["call"].startswith("checkpoint("):
            name = row["call"].split("'")[1]
            checkpoints[name] = row["step"]
    end = next((row for row in reversed(rows) if row["call"] == "route_end"), None)
    if end is None:
        raise SystemExit("no route_end row")

    def step(name: str) -> int:
        return checkpoints.get(name, -1)

    points = [
        ("to rival", "route_05_rival"),
        ("to Viridian", "route_06_viridian"),
        ("parcel delivered", "route_08_parcel_delivered"),
        ("Route 2", "route_09_route2"),
        ("grind + heal", "route_11_healed"),
        ("south gate", "route_12_south_gate"),
        ("forest", "route_13_forest"),
        ("north gate", "route_14_north_gate"),
        ("Pewter", "route_15_pewter"),
        ("Pewter heal", "route_16_pewter_healed"),
        ("gym", "route_17_gym"),
        ("after Brock", "route_19_after_brock"),
    ]
    print("checkpoint steps:")
    for label, name in points:
        print(f"  {label:18} {step(name):6}")
    stages = [
        ("intro to rival", 0, step("route_05_rival")),
        ("rival to Viridian", step("route_05_rival"), step("route_06_viridian")),
        ("parcel", step("route_06_viridian"), step("route_08_parcel_delivered")),
        ("Route 2", step("route_08_parcel_delivered"), step("route_09_route2")),
        ("grind + heal", step("route_09_route2"), step("route_11_healed")),
        ("forest to Pewter", step("route_11_healed"), step("route_15_pewter")),
        ("Pewter heal", step("route_15_pewter"), step("route_16_pewter_healed")),
        ("gym and Brock", step("route_16_pewter_healed"), step("route_19_after_brock")),
    ]
    print("stages:")
    for label, first, last in stages:
        print(f"  {label:20} {max(0, last - first):6}")
    print(f"  {'total calls':20} {end['step'] + 1:6}")
    print(f"end: {end['map']} ({end['x']}, {end['y']}) flags {end['flags']}")
    print(f"ram: {end['result']}")


if __name__ == "__main__":
    main()
