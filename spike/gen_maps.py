"""Generate src/pokellmon/maps.py from the pret map JSON and layout binaries.

Only the early maps are included. Run after fetching the files into
scratch/pret/ with the paths listed in run instructions.
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRET = ROOT / "scratch/pret"
OUT = ROOT / "src/pokellmon/maps.py"

NAMES = [
    "PalletTown", "PalletTown_PlayersHouse_1F", "PalletTown_PlayersHouse_2F",
    "PalletTown_ProfessorOaksLab", "Route1", "ViridianCity", "Route2",
    "ViridianForest", "PewterCity", "PewterCity_Gym", "CeladonCity",
    "CeladonCity_Condominiums_1F", "CeladonCity_Condominiums_2F",
    "CeladonCity_Condominiums_3F", "CeladonCity_Condominiums_Roof",
    "Route7",
]

FRIENDLY = {
    "PalletTown": "Pallet Town",
    "PalletTown_PlayersHouse_1F": "Player's house 1F",
    "PalletTown_PlayersHouse_2F": "Player's house 2F",
    "PalletTown_ProfessorOaksLab": "Oak's lab",
    "Route1": "Route 1",
    "ViridianCity": "Viridian City",
    "Route2": "Route 2",
    "ViridianForest": "Viridian Forest",
    "PewterCity": "Pewter City",
    "PewterCity_Gym": "Pewter Gym",
    "CeladonCity": "Celadon City",
    "CeladonCity_Condominiums_1F": "Celadon Condominiums 1F",
    "CeladonCity_Condominiums_2F": "Celadon Condominiums 2F",
    "CeladonCity_Condominiums_3F": "Celadon Condominiums 3F",
    "CeladonCity_Condominiums_Roof": "Celadon Condominiums Roof",
    "Route7": "Route 7",
}


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def main() -> None:
    groups = json.loads((PRET / "map_groups.json").read_text())
    ids = {}
    for group_index, group in enumerate(groups["group_order"]):
        for map_index, name in enumerate(groups[group]):
            ids[name] = (group_index, map_index)

    layouts = {
        entry["id"]: entry
        for entry in json.loads((PRET / "layouts.json").read_text())["layouts"]
        if "id" in entry
    }

    raw_id_to_key = {}
    maps = {}
    aliases = {}
    for name in NAMES:
        meta = json.loads((PRET / f"maps/{name}/map.json").read_text())
        group, number = ids[name]
        layout = layouts[meta["layout"]]
        width, height = layout["width"], layout["height"]
        data = (PRET / layout["blockdata_filepath"]).read_bytes()
        rows = []
        for y in range(height):
            row = []
            for x in range(width):
                value = struct.unpack_from("<H", data, (y * width + x) * 2)[0]
                row.append("1" if (value >> 10) & 3 else "0")
            rows.append("".join(row))

        raw_id_to_key[meta["id"].upper()] = (group, number)
        entry = {
            "name": FRIENDLY[name],
            "raw": name,
            "id": meta["id"],
            "width": width,
            "height": height,
            "collision": tuple(rows),
            "warps": [],
            "connections": [],
            "objects": [],
        }
        for warp in meta.get("warp_events") or []:
            entry["warps"].append({
                "x": warp["x"], "y": warp["y"], "to": warp["dest_map"],
            })
        for connection in meta.get("connections") or []:
            entry["connections"].append({
                "direction": connection["direction"],
                "offset": connection["offset"],
                "to": connection["map"],
            })
        for obj in meta.get("object_events") or []:
            entry["objects"].append((obj["x"], obj["y"]))
        maps[(group, number)] = entry
        aliases[norm(name)] = (group, number)
        aliases[norm(FRIENDLY[name])] = (group, number)
        aliases[norm(meta["id"])] = (group, number)

    # Resolve warp and connection targets after all selected maps are known.
    all_names = {norm(name): (g, n) for name, (g, n) in ids.items()}
    all_names.update({norm(f"MAP_{name}"): key for name, key in ids.items()})
    for entry in maps.values():
        for warp in entry["warps"]:
            warp["to"] = raw_id_to_key.get(warp["to"].upper()) or all_names.get(norm(warp["to"]))
        for connection in entry["connections"]:
            connection["to"] = raw_id_to_key.get(connection["to"].upper()) or all_names.get(norm(connection["to"]))

    lines = [
        '"""Generated from pret map JSON and map.bin by spike/gen_maps.py. Do not edit."""',
        "",
        "import re",
        "",
        "MAPS = {",
    ]
    for key in sorted(maps):
        entry = maps[key]
        lines.append(f"    {key}: {{")
        lines.append(f"        'name': {entry['name']!r},")
        lines.append(f"        'raw': {entry['raw']!r},")
        lines.append(f"        'id': {entry['id']!r},")
        lines.append(f"        'width': {entry['width']}, 'height': {entry['height']},")
        lines.append(f"        'collision': {entry['collision']!r},")
        lines.append(f"        'warps': {entry['warps']!r},")
        lines.append(f"        'connections': {entry['connections']!r},")
        lines.append(f"        'objects': {tuple(entry['objects'])!r},")
        lines.append("    },")
    lines += ["}", "", "ALIASES = {"]
    for alias, key in sorted(aliases.items()):
        lines.append(f"    {alias!r}: {key},")
    lines += [
        "}",
        "",
        "",
        "def resolve(name: str):",
        "    return ALIASES.get(re.sub(r'[^a-z0-9]', '', name.lower()))",
        "",
    ]
    OUT.write_text("\n".join(lines))
    print(f"{OUT}: {len(maps)} maps")


if __name__ == "__main__":
    main()
