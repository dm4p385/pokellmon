"""Check src/pokellmon/maps_full.py against maps.py and the pret map data.

Prints one PASS/FAIL line per check and exits 1 if any FAIL is printed.
Only reads files; never writes.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "ce6406d8c2eaf46d543c8a2606de0c3cb1951982"
PRET = ROOT / f"scratch/pret/full/pokefirered-{COMMIT}"
OLD_FIELDS = ("name", "raw", "id", "width", "height", "collision", "terrain",
              "warps", "connections", "objects", "signs", "counters")
NEW_FIELDS = OLD_FIELDS + ("ledges",)
WALKABLE_TERRAIN = {".", "G", "D", "I"}

failures: list[str] = []


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def result(ok: bool, label: str, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'} {label}" + (f": {detail}" if detail else ""))
    if not ok:
        failures.append(label)


def expected_map_count() -> int:
    groups = json.loads((PRET / "data/maps/map_groups.json").read_text())
    layouts = {
        entry["id"] for entry in
        json.loads((PRET / "data/layouts/layouts.json").read_text())["layouts"]
        if "id" in entry
    }
    count = 0
    for group in groups["group_order"]:
        for name in groups[group]:
            map_json = PRET / "data/maps" / name / "map.json"
            if not map_json.exists():
                continue
            meta = json.loads(map_json.read_text())
            if meta.get("layout") in layouts:
                count += 1
    return count


def edge_pairs(source: dict, target: dict, connection: dict):
    direction = connection["direction"]
    offset = connection["offset"]
    width, height = source["width"], source["height"]
    if direction in ("up", "down"):
        low = max(0, offset)
        high = min(width, offset + target["width"])
        source_y = 0 if direction == "up" else height - 1
        target_y = target["height"] - 1 if direction == "up" else 0
        return [((x, source_y), (x - offset, target_y))
                for x in range(low, high)]
    low = max(0, offset)
    high = min(height, offset + target["height"])
    source_x = 0 if direction == "left" else width - 1
    target_x = target["width"] - 1 if direction == "left" else 0
    return [((source_x, y), (target_x, y - offset))
            for y in range(low, high)]


def usable(terrain: str, collision: str) -> bool:
    return collision == "0" and terrain in WALKABLE_TERRAIN


def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    from pokellmon import maps as old
    new = load_module("pokellmon_full_maps",
                      ROOT / "src/pokellmon/maps_full.py")

    # 1. Map count against map_groups.json + layouts.json.
    expected = expected_map_count()
    result(len(new.MAPS) == expected, "map count",
           f"{len(new.MAPS)} maps in maps_full.py, {expected} expected "
           f"from map_groups.json and layouts.json")

    # 2. Unique names.
    names = [entry["name"] for entry in new.MAPS.values()]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    result(len(set(names)) == len(names), "unique names",
           f"{len(set(names))}/{len(names)} unique"
           + (f", duplicates: {duplicates}" if duplicates else ""))

    # 3. The 37 maps already in maps.py are identical (except extra ledges;
    #    any `to` resolution differences are reported).
    old_issues: list[str] = []
    to_differences: list[str] = []
    for key in old.FIRST_MAPS:
        old_entry = old.MAPS[key]
        new_entry = new.MAPS.get(key)
        if new_entry is None:
            old_issues.append(f"{key} missing")
            continue
        if set(new_entry) != set(NEW_FIELDS):
            old_issues.append(f"{key} fields {sorted(new_entry)}")
        if not isinstance(new_entry.get("ledges"), tuple):
            old_issues.append(f"{key} ledges not a tuple")
        for field in OLD_FIELDS:
            old_value = old_entry[field]
            new_value = new_entry[field]
            if field in ("warps", "connections"):
                old_clean = [{k: v for k, v in item.items() if k != "to"}
                             for item in old_value]
                new_clean = [{k: v for k, v in item.items() if k != "to"}
                             for item in new_value]
                if old_clean != new_clean:
                    old_issues.append(f"{key}.{field} differ")
                old_tos = [item.get("to") for item in old_value]
                new_tos = [item.get("to") for item in new_value]
                if old_tos != new_tos:
                    to_differences.append(
                        f"{old_entry['raw']}.{field}: {old_tos} -> {new_tos}")
            elif old_value != new_value:
                old_issues.append(f"{key}.{field} differ")
    result(not old_issues, "37 old maps identical",
           "all original fields match maps.py; `to` differences: "
           + ("none" if not to_differences else "; ".join(to_differences))
           + (f"; problems: {old_issues[:5]}" if old_issues else ""))

    # 4. Every warp `to`/`to_warp` resolves to an existing map and warp,
    #    with MAP_DYNAMIC warps listed as exceptions.
    warp_issues: list[str] = []
    dynamic_exceptions: dict[tuple[int, int], list[tuple[int, int]]] = {}
    resolved_warps = 0
    map_json_cache: dict[str, dict] = {}
    for key, entry in new.MAPS.items():
        raw = entry["raw"]
        meta = map_json_cache.get(raw)
        if meta is None:
            meta = json.loads(
                (PRET / "data/maps" / raw / "map.json").read_text())
            map_json_cache[raw] = meta
        events = meta.get("warp_events") or []
        for index, warp in enumerate(entry["warps"]):
            target = warp.get("to")
            if target is None:
                event = events[index] if index < len(events) else {}
                dest_map = str(event.get("dest_map", ""))
                if dest_map != "MAP_DYNAMIC":
                    warp_issues.append(
                        f"{raw} warp {index} unresolved non-dynamic "
                        f"{dest_map!r}")
                else:
                    dynamic_exceptions.setdefault(key, []).append(
                        (warp["x"], warp["y"]))
                continue
            if not isinstance(target, tuple) or target not in new.MAPS:
                warp_issues.append(
                    f"{raw} warp {index} target {target!r} missing")
                continue
            resolved_warps += 1
            if "to_warp" not in warp:
                warp_issues.append(f"{raw} warp {index} has no to_warp")
                continue
            destination = new.MAPS[target]
            if not 0 <= warp["to_warp"] < len(destination["warps"]):
                warp_issues.append(
                    f"{raw} warp {index} to_warp {warp['to_warp']} out of "
                    f"range for {destination['raw']} "
                    f"({len(destination['warps'])} warps)")
    dynamic_total = sum(len(items) for items in dynamic_exceptions.values())
    result(not warp_issues, "warps resolve",
           f"{resolved_warps} fixed warps resolve to an existing map and "
           f"to_warp; {dynamic_total} MAP_DYNAMIC exceptions in "
           f"{len(dynamic_exceptions)} maps")
    for key in sorted(dynamic_exceptions):
        raw = new.MAPS[key]["raw"]
        print(f"EXCEPTION dynamic warp {raw} {key}: "
              f"{len(dynamic_exceptions[key])} warp(s) on MAP_DYNAMIC "
              f"(link/elevator destination chosen at runtime)")

    # 5. Every connection has a matching reverse connection. Pret itself has
    #    asymmetric duplicate maps; list those as exceptions.
    connection_issues: list[str] = []
    quirks: list[str] = []
    total_connections = 0
    exact_round_trips = 0
    opposite = {"up": "down", "down": "up", "left": "right", "right": "left"}
    lookup: dict[tuple[tuple[int, int], str], dict] = {}
    for key, entry in new.MAPS.items():
        for connection in entry["connections"]:
            lookup[(key, connection["direction"])] = connection
    for key, entry in new.MAPS.items():
        for connection in entry["connections"]:
            total_connections += 1
            target_key = connection["to"]
            if target_key is None or target_key not in new.MAPS:
                connection_issues.append(
                    f"{entry['raw']} {connection['direction']} target missing")
                continue
            reverse_key = (target_key, opposite[connection["direction"]])
            reverse = lookup.get(reverse_key)
            if reverse is None:
                connection_issues.append(
                    f"{entry['raw']} {connection['direction']} -> "
                    f"{new.MAPS[target_key]['raw']}: no reverse-direction "
                    f"connection")
                continue
            if (reverse["to"] == key
                    and reverse["offset"] == -connection["offset"]):
                exact_round_trips += 1
                continue
            if reverse["to"] in new.MAPS:
                quirks.append(
                    f"{entry['raw']} {connection['direction']} -> "
                    f"{new.MAPS[target_key]['raw']} "
                    f"(offset {connection['offset']}); reverse "
                    f"{new.MAPS[target_key]['raw']} {reverse['direction']} "
                    f"-> {new.MAPS[reverse['to']]['raw']} "
                    f"(offset {reverse['offset']})")
            else:
                connection_issues.append(
                    f"{entry['raw']} {connection['direction']}: "
                    f"reverse target missing")
    result(not connection_issues,
           "every connection has a matching reverse connection",
           f"{total_connections} connections; {exact_round_trips} exact "
           f"round-trips, {len(quirks)} pret asymmetry/offset exceptions")
    for quirk in quirks:
        print(f"EXCEPTION connection {quirk}")

    # 6. Grid sizes agree with widths/heights and the pret layouts.
    layouts = {
        entry["id"]: entry for entry in
        json.loads((PRET / "data/layouts/layouts.json").read_text())["layouts"]
        if "id" in entry
    }
    grid_issues: list[str] = []
    for key, entry in new.MAPS.items():
        width, height = entry["width"], entry["height"]
        if len(entry["collision"]) != height or len(entry["terrain"]) != height:
            grid_issues.append(f"{entry['raw']} rows != height {height}")
            continue
        if any(len(row) != width for row in entry["collision"]):
            grid_issues.append(f"{entry['raw']} collision row width != {width}")
        if any(len(row) != width for row in entry["terrain"]):
            grid_issues.append(f"{entry['raw']} terrain row width != {width}")
        if any(char not in "01" for row in entry["collision"] for char in row):
            grid_issues.append(f"{entry['raw']} bad collision character")
        if any(char not in "#.GWDI"
               for row in entry["terrain"] for char in row):
            grid_issues.append(f"{entry['raw']} bad terrain character")
        meta = map_json_cache.get(entry["raw"])
        if meta is None:
            meta = json.loads(
                (PRET / "data/maps" / entry["raw"] / "map.json").read_text())
            map_json_cache[entry["raw"]] = meta
        layout = layouts.get(meta.get("layout"))
        if layout is None:
            grid_issues.append(f"{entry['raw']} missing pret layout")
        elif (layout["width"], layout["height"]) != (width, height):
            grid_issues.append(
                f"{entry['raw']} {width}x{height} != pret layout "
                f"{layout['width']}x{layout['height']}")
    result(not grid_issues, "grid sizes agree",
           f"{len(new.MAPS)} maps match layout width/height and grid rows"
           + (f"; issues: {grid_issues[:5]}" if grid_issues else ""))

    # 7. WATER_CONNECTIONS: recompute and compare, plus alias sanity.
    water_issues: list[str] = []
    expected_water = {}
    for source_key, source in new.MAPS.items():
        for connection in source["connections"]:
            target_key = connection["to"]
            if target_key is None or target_key not in new.MAPS:
                continue
            target = new.MAPS[target_key]
            pairs = edge_pairs(source, target, connection)
            crossable = any(
                usable(source["terrain"][sy][sx],
                       source["collision"][sy][sx])
                and usable(target["terrain"][ty][tx],
                           target["collision"][ty][tx])
                for (sx, sy), (tx, ty) in pairs)
            if not crossable:
                expected_water[(source_key, connection["direction"])] = (
                    target["name"])
    if expected_water != new.WATER_CONNECTIONS:
        added = set(new.WATER_CONNECTIONS) - set(expected_water)
        missing = set(expected_water) - set(new.WATER_CONNECTIONS)
        changed = [key for key in
                   set(expected_water) & set(new.WATER_CONNECTIONS)
                   if expected_water[key] != new.WATER_CONNECTIONS[key]]
        water_issues.append(
            f"added {sorted(added)}, missing {sorted(missing)}, "
            f"changed {changed}")
    result(not water_issues, "WATER_CONNECTIONS complete",
           f"{len(new.WATER_CONNECTIONS)} water/impassable edges"
           + (f"; {water_issues}" if water_issues else ""))

    alias_issues: list[str] = []
    for key, entry in new.MAPS.items():
        for text in (entry["name"], entry["raw"], entry["id"]):
            if new.resolve(text) != key:
                alias_issues.append(f"resolve({text!r}) != {key}")
    for alias, key in new.ALIASES.items():
        if key not in new.MAPS:
            alias_issues.append(f"alias {alias!r} -> missing {key}")
    result(not alias_issues, "aliases resolve",
           f"{len(new.ALIASES)} aliases; all map names/raw/id resolve"
           + (f"; issues: {alias_issues[:5]}" if alias_issues else ""))

    if failures:
        print(f"FAILED {len(failures)} check(s): {', '.join(failures)}")
        return 1
    print("PASS all checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
