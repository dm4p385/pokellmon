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
    "ViridianForest", "Route2_ViridianForest_SouthEntrance",
    "Route2_ViridianForest_NorthEntrance", "PewterCity", "PewterCity_Gym", "CeladonCity",
    "ViridianCity_Mart", "ViridianCity_PokemonCenter_1F",
    "PewterCity_PokemonCenter_1F",
    "CeladonCity_Condominiums_1F", "CeladonCity_Condominiums_2F",
    "CeladonCity_Condominiums_3F", "CeladonCity_Condominiums_Roof",
    "Route7",
    # Every other map reachable before Brock, so no building is a dead end.
    "PalletTown_RivalsHouse",
    "ViridianCity_House",
    "ViridianCity_Gym",
    "ViridianCity_School",
    "ViridianCity_PokemonCenter_2F",
    "PewterCity_Museum_1F",
    "PewterCity_Museum_2F",
    "PewterCity_Mart",
    "PewterCity_House1",
    "PewterCity_House2",
    "PewterCity_PokemonCenter_2F",
    "Route2_House",
    "Route2_EastBuilding",
    "Route22",
    "Route22_NorthEntrance",
    "Route3",
]

MB_COUNTER = 0x80  # pret metatile_behaviors.h: talk across it to the person beyond
GRASS_BEHAVIORS = {0x02}  # MB_TALL_GRASS
WATER_BEHAVIORS = {0x13, 0x15, 0x16, 0x17, 0x22}  # waterfall/ocean/puddle/shallow/seaweed
ICE_BEHAVIORS = {0x23}

FRIENDLY = {
    "PalletTown": "Pallet Town",
    "PalletTown_PlayersHouse_1F": "Player's house 1F",
    "PalletTown_PlayersHouse_2F": "Player's house 2F",
    "PalletTown_ProfessorOaksLab": "Oak's lab",
    "Route1": "Route 1",
    "ViridianCity": "Viridian City",
    "Route2": "Route 2",
    "ViridianForest": "Viridian Forest",
    "Route2_ViridianForest_SouthEntrance": "Route 2 Forest South Gate",
    "Route2_ViridianForest_NorthEntrance": "Route 2 Forest North Gate",
    "PewterCity": "Pewter City",
    "PewterCity_Gym": "Pewter Gym",
    "ViridianCity_Mart": "Viridian City Mart",
    "ViridianCity_PokemonCenter_1F": "Viridian City Pokemon Center",
    "PewterCity_PokemonCenter_1F": "Pewter City Pokemon Center",
    "CeladonCity": "Celadon City",
    "CeladonCity_Condominiums_1F": "Celadon Condominiums 1F",
    "CeladonCity_Condominiums_2F": "Celadon Condominiums 2F",
    "CeladonCity_Condominiums_3F": "Celadon Condominiums 3F",
    "CeladonCity_Condominiums_Roof": "Celadon Condominiums Roof",
    "Route7": "Route 7",
    "PalletTown_RivalsHouse": "Rival's house",
    "ViridianCity_House": "Viridian City house",
    "ViridianCity_Gym": "Viridian Gym",
    "ViridianCity_School": "Viridian City school",
    "ViridianCity_PokemonCenter_2F": "Viridian City Pokemon Center 2F",
    "PewterCity_Museum_1F": "Pewter Museum 1F",
    "PewterCity_Museum_2F": "Pewter Museum 2F",
    "PewterCity_Mart": "Pewter City Mart",
    "PewterCity_House1": "Pewter City house 1",
    "PewterCity_House2": "Pewter City house 2",
    "PewterCity_PokemonCenter_2F": "Pewter City Pokemon Center 2F",
    "Route2_House": "Route 2 house",
    "Route2_EastBuilding": "Route 2 east building",
    "Route22": "Route 22",
    "Route22_NorthEntrance": "Route 22 north gate",
    "Route3": "Route 3",
}


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def tileset_slug(name: str) -> str:
    """gTileset_GenericBuilding1 -> generic_building_1."""
    name = name.removeprefix("gTileset_")
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    name = re.sub(r"(?<=[A-Za-z])(?=[0-9])", "_", name)
    return name.lower()


def load_attributes(path: Path) -> list[int]:
    data = path.read_bytes()
    return [struct.unpack_from("<I", data, index * 4)[0]
            for index in range(len(data) // 4)]


def metatile_behavior(block: int, primary: list[int], secondary: list[int]) -> int:
    metatile = block & 0x3FF
    if metatile < 640:
        attributes = primary[metatile] if metatile < len(primary) else 0
    else:
        index = metatile - 640
        attributes = secondary[index] if index < len(secondary) else 0
    return attributes & 0x1FF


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
    attribute_cache: dict[tuple[str, bool], list[int]] = {}

    def attributes_for(tileset: str, secondary: bool) -> list[int]:
        key = (tileset, secondary)
        if key not in attribute_cache:
            kind = "secondary" if secondary else "primary"
            path = (PRET / f"data/tilesets/{kind}/{tileset_slug(tileset)}"
                    / "metatile_attributes.bin")
            if not path.exists():
                raise FileNotFoundError(
                    f"missing {path}; fetch the pret tileset attributes first")
            attribute_cache[key] = load_attributes(path)
        return attribute_cache[key]

    for name in NAMES:
        meta = json.loads((PRET / f"maps/{name}/map.json").read_text())
        group, number = ids[name]
        layout = layouts[meta["layout"]]
        width, height = layout["width"], layout["height"]
        data = (PRET / layout["blockdata_filepath"]).read_bytes()
        primary_attrs = attributes_for(layout["primary_tileset"], False)
        secondary_attrs = attributes_for(layout["secondary_tileset"], True)
        warp_tiles = {(warp["x"], warp["y"])
                      for warp in meta.get("warp_events") or []}
        rows = []
        terrain_rows = []
        counters = []
        for y in range(height):
            row = []
            terrain_row = []
            for x in range(width):
                value = struct.unpack_from("<H", data, (y * width + x) * 2)[0]
                collision = (value >> 10) & 3
                row.append("1" if collision else "0")
                behavior = metatile_behavior(value, primary_attrs, secondary_attrs)
                if behavior == MB_COUNTER:
                    counters.append((x, y))
                if (x, y) in warp_tiles:
                    tile = "D"
                elif collision:
                    tile = "#"
                elif behavior in GRASS_BEHAVIORS:
                    tile = "G"
                elif behavior in WATER_BEHAVIORS:
                    tile = "W"
                elif behavior in ICE_BEHAVIORS:
                    tile = "I"
                else:
                    tile = "."
                terrain_row.append(tile)
            rows.append("".join(row))
            terrain_rows.append("".join(terrain_row))

        raw_id_to_key[meta["id"].upper()] = (group, number)
        entry = {
            "name": FRIENDLY[name],
            "raw": name,
            "id": meta["id"],
            "width": width,
            "height": height,
            "collision": tuple(rows),
            "terrain": tuple(terrain_rows),
            "warps": [],
            "connections": [],
            "objects": [],
            "counters": tuple(counters),
        }
        for warp in meta.get("warp_events") or []:
            block = struct.unpack_from(
                "<H", data, (warp["y"] * width + warp["x"]) * 2)[0]
            entry["warps"].append({
                "x": warp["x"], "y": warp["y"], "to": warp["dest_map"],
                # The warp there that lets the player out (travel.py). Link and
                # dynamic warps have no fixed one.
                **({"to_warp": int(warp["dest_warp_id"])}
                   if str(warp.get("dest_warp_id", "")).isdigit() else {}),
                "behavior": metatile_behavior(block, primary_attrs, secondary_attrs),
            })
        for connection in meta.get("connections") or []:
            entry["connections"].append({
                "direction": connection["direction"],
                "offset": connection["offset"],
                "to": connection["map"],
            })
        for obj in meta.get("object_events") or []:
            entry["objects"].append((obj["x"], obj["y"]))
        entry["signs"] = [
            (event["x"], event["y"])
            for event in meta.get("bg_events") or []
            if event.get("type") == "sign"
        ]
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
        "# Known map-edge connections whose destination is water and whose early map",
        "# data is not in MAPS. Pallet Town's south edge is Route 21 (the sea); the",
        "# game blocks it, so it is a fact, not an exit.",
        'WATER_CONNECTIONS = {((3, 0), "down"): "Route 21"}',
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
        lines.append(f"        'terrain': {entry['terrain']!r},")
        lines.append(f"        'warps': {entry['warps']!r},")
        lines.append(f"        'connections': {entry['connections']!r},")
        lines.append(f"        'objects': {tuple(entry['objects'])!r},")
        lines.append(f"        'signs': {tuple(entry['signs'])!r},")
        # Talk across a counter to the person beyond it (nurses, clerks).
        lines.append(f"        'counters': {entry['counters']!r},")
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
