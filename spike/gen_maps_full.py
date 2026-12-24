"""Generate src/pokellmon/maps_full.py from the full pret/pokefirered map data.

Reads every map in data/maps/map_groups.json whose map.json and layout exist
from the pinned pret snapshot under scratch/pret/full/ (commit
ce6406d8c2eaf46d543c8a2606de0c3cb1951982, same as scratch/pret/SOURCES.md).
The existing 37 maps keep exactly the names and fields of maps.py; every other
map gets a unique plain English name from the rule below plus overrides.
"""

from __future__ import annotations

import json
import os
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "ce6406d8c2eaf46d543c8a2606de0c3cb1951982"
PRET = ROOT / f"scratch/pret/full/pokefirered-{COMMIT}"
OUT = ROOT / "src/pokellmon/maps_full.py"

MB_COUNTER = 0x80  # pret metatile_behaviors.h: talk across it to the person beyond
GRASS_BEHAVIORS = {0x02}  # MB_TALL_GRASS
WATER_BEHAVIORS = {0x13, 0x15, 0x16, 0x17, 0x22}  # waterfall/ocean/puddle/shallow/seaweed
ICE_BEHAVIORS = {0x23}
# MB_JUMP_*: the direction the player hops over a one-way ledge tile
# (pret GetLedgeJumpDirection, src/event_object_movement.c). Maps use the
# same up/down/left/right words as connection directions.
LEDGE_DIRECTIONS = {0x38: "right", 0x39: "left", 0x3A: "up", 0x3B: "down"}
WALKABLE_TERRAIN = {".", "G", "D", "I"}

# The 37 names already in maps.py, kept verbatim.
OLD_FRIENDLY = {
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

# Name exceptions: punctuation, compounds, spoiler-free renames and the
# Celadon roof room (same "Celadon Condominiums" style as the old maps).
OVERRIDES = {
    "BattleColosseum_2P": "Battle Colosseum 2P",
    "BattleColosseum_4P": "Battle Colosseum 4P",
    "SSAnne_CaptainsOffice": "S.S. Anne Captain's Office",
    "UndergroundPath_NorthSouthTunnel": "Underground Path North-South Tunnel",
    "UndergroundPath_EastWestTunnel": "Underground Path East-West Tunnel",
    "PokemonLeague_HallOfFame": "Pokemon League Hall of Fame",
    "CeladonCity_Condominiums_RoofRoom": "Celadon Condominiums Roof Room",
    # Avoid naming an item's hiding place (Ruby, Sapphire, Tanoby Key).
    "SixIsland_DottedHole_SapphireRoom": "Six Island Dotted Hole Deep Room",
    "SevenIsland_SevaultCanyon_TanobyKey":
        "Seven Island Sevault Canyon Inner Cave",
    "SevenIsland_House_Room1": "Seven Island House Room 1",
    "SevenIsland_House_Room2": "Seven Island House Room 2",
}

FRIENDLY = {**OVERRIDES, **OLD_FRIENDLY}

MAPWORDS = {
    "Mt": "Mt.", "SS": "S.S.", "Mr": "Mr.",
    "Digletts": "Diglett's", "Oaks": "Oak's", "Rivals": "Rival's",
    "Players": "Player's", "Copycats": "Copycat's", "Psychics": "Psychic's",
    "Wardens": "Warden's", "Loreleis": "Lorelei's", "Brunos": "Bruno's",
    "Agathas": "Agatha's", "Lances": "Lance's", "Champions": "Champion's",
    "Captains": "Captain's",
}


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def split_camel(segment: str) -> str:
    if re.fullmatch(r"B?\d+F", segment):
        return segment
    match = re.fullmatch(r"Room(\d+)", segment)
    if match:
        return f"Room {match.group(1)}"
    match = re.fullmatch(r"House(\d*)", segment)
    if match:
        return "house" + (f" {match.group(1)}" if match.group(1) else "")
    match = re.fullmatch(r"Route(\d+)", segment)
    if match:
        return f"Route {match.group(1)}"
    if re.fullmatch(r"\d+P", segment):
        return segment
    segment = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", segment)
    return re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", segment)


def default_name(raw: str) -> str:
    words = []
    for segment in (part for part in raw.split("_") if part):
        if re.fullmatch(r"House\d*", segment):
            match = re.fullmatch(r"House(\d*)", segment)
            words.append("house")
            if match.group(1):
                words.append(match.group(1))
            continue
        if segment == "Corridor":
            words.append("corridor")
            continue
        if segment == "UnusedHouse":
            words.extend(["unused", "house"])
            continue
        for token in split_camel(segment).split():
            words.append(MAPWORDS.get(token, token))
    name = " ".join("of" if word.lower() == "of" else word for word in words)
    if raw.startswith("Route"):
        name = re.sub(r"\b(North|South|East|West) Entrance\b",
                      r"\1 Gate", name)
    # First-floor Pokemon Centers keep the old maps.py style (no "1F").
    name = re.sub(r" Pokemon Center 1F$", " Pokemon Center", name)
    # Gyms use the short town name, as in Viridian Gym / Pewter Gym.
    name = re.sub(r" (City|Island) Gym$", " Gym", name)
    name = name.replace("Celadon City Department Store",
                        "Celadon Department Store")
    name = name.replace("Celadon City Condominiums",
                        "Celadon Condominiums")
    name = name.replace("North South Tunnel", "North-South Tunnel")
    name = name.replace("East West Tunnel", "East-West Tunnel")
    name = name.replace("Mt. Ember Ruby Path", "Mt. Ember Cave")
    return name


def friendly_name(raw: str) -> str:
    return FRIENDLY.get(raw) or default_name(raw)


def tileset_directories() -> dict[tuple[str, str], str]:
    """(kind, normalized name) -> directory for every pret tileset."""
    result = {}
    for kind in ("primary", "secondary"):
        base = PRET / "data/tilesets" / kind
        for directory in os.listdir(base):
            result[(kind, norm(directory))] = directory
    return result


def tileset_path(kind: str, name: str, directories: dict) -> Path:
    normalized = norm(name.removeprefix("gTileset_"))
    directory = directories.get((kind, normalized))
    if directory is None:
        raise FileNotFoundError(f"missing {kind} tileset for {name}")
    path = PRET / "data/tilesets" / kind / directory / "metatile_attributes.bin"
    if not path.exists():
        raise FileNotFoundError(f"missing tileset attributes: {path}")
    return path


def load_attributes(path: Path) -> list[int]:
    data = path.read_bytes()
    return [struct.unpack_from("<I", data, index * 4)[0]
            for index in range(len(data) // 4)]


def metatile_behavior(block: int, primary: list[int],
                      secondary: list[int]) -> int:
    metatile = block & 0x3FF
    if metatile < 640:
        attributes = primary[metatile] if metatile < len(primary) else 0
    else:
        index = metatile - 640
        attributes = secondary[index] if index < len(secondary) else 0
    return attributes & 0x1FF


def usable(tile: str, collision: str) -> bool:
    return collision == "0" and tile in WALKABLE_TERRAIN


def edge_pairs(source: dict, target: dict, connection: dict):
    """(source tile, target tile) pairs across a map connection seam.

    Like world.WorldMemory._connection_tiles, but the target exists in the
    table, so the overlap is clipped to both maps.
    """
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


def find_water_connections(maps: dict) -> dict:
    """Every connection whose seam is entirely water or impassable.

    A seam tile is crossable only when both the source edge tile and the
    target landing tile are walkable (collision 0, not water/ice/grass
    exception set: usable terrain letters . G D I). If no seam tile is
    crossable, the edge is recorded with the destination's friendly name.
    """
    result = {}
    for source_key in sorted(maps):
        source = maps[source_key]
        for connection in source["connections"]:
            target_key = connection["to"]
            if target_key is None or target_key not in maps:
                continue
            target = maps[target_key]
            pairs = edge_pairs(source, target, connection)
            crossable = any(
                usable(source["terrain"][sy][sx],
                       source["collision"][sy][sx])
                and usable(target["terrain"][ty][tx],
                           target["collision"][ty][tx])
                for (sx, sy), (tx, ty) in pairs)
            if not crossable:
                result[(source_key, connection["direction"])] = target["name"]
    return result


def main() -> None:
    if not PRET.exists():
        raise FileNotFoundError(
            f"missing pret snapshot {PRET}; unpack the pinned pret tarball there")
    groups = json.loads((PRET / "data/maps/map_groups.json").read_text())
    ids = {}
    ordered = []
    for group_index, group_name in enumerate(groups["group_order"]):
        for map_index, name in enumerate(groups[group_name]):
            ids[name] = (group_index, map_index)
            ordered.append((group_index, map_index, name))

    layouts = {
        entry["id"]: entry
        for entry in json.loads(
            (PRET / "data/layouts/layouts.json").read_text())["layouts"]
        if "id" in entry
    }
    directories = tileset_directories()
    attribute_cache: dict[tuple[str, str], list[int]] = {}

    def attributes_for(kind: str, tileset: str) -> list[int]:
        key = (kind, tileset)
        if key not in attribute_cache:
            path = tileset_path(kind, tileset, directories)
            attribute_cache[key] = load_attributes(path)
        return attribute_cache[key]

    raw_id_to_key = {}
    maps = {}
    aliases = {}
    friendly_seen: dict[str, str] = {}

    for group, number, name in ordered:
        map_path = PRET / "data/maps" / name / "map.json"
        if not map_path.exists():
            continue
        meta = json.loads(map_path.read_text())
        if meta.get("layout") not in layouts:
            continue
        layout = layouts[meta["layout"]]
        width, height = layout["width"], layout["height"]
        data = (PRET / layout["blockdata_filepath"]).read_bytes()
        primary = attributes_for("primary", layout["primary_tileset"])
        secondary = attributes_for("secondary", layout["secondary_tileset"])
        warp_tiles = {(warp["x"], warp["y"])
                      for warp in meta.get("warp_events") or []}
        rows, terrain_rows, counters, ledges = [], [], [], []
        for y in range(height):
            row, terrain_row = [], []
            for x in range(width):
                value = struct.unpack_from("<H", data, (y * width + x) * 2)[0]
                collision = (value >> 10) & 3
                row.append("1" if collision else "0")
                behavior = metatile_behavior(value, primary, secondary)
                if behavior == MB_COUNTER:
                    counters.append((x, y))
                if behavior in LEDGE_DIRECTIONS:
                    ledges.append((x, y, LEDGE_DIRECTIONS[behavior]))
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

        display_name = friendly_name(name)
        if display_name in friendly_seen:
            raise ValueError(
                f"duplicate map name {display_name!r} for {name} and "
                f"{friendly_seen[display_name]}")
        friendly_seen[display_name] = name

        raw_id_to_key[meta["id"].upper()] = (group, number)
        entry = {
            "name": display_name,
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
                **({"to_warp": int(warp["dest_warp_id"])}
                   if str(warp.get("dest_warp_id", "")).isdigit() else {}),
                "behavior": metatile_behavior(block, primary, secondary),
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
        entry["ledges"] = tuple(ledges)
        key = (group, number)
        maps[key] = entry
        aliases[norm(name)] = key
        aliases[norm(display_name)] = key
        aliases[norm(meta["id"])] = key

    # Resolve warp and connection targets after every map is known.
    all_names = {norm(name): key for name, key in ids.items()}
    all_names.update({norm(f"MAP_{name}"): key for name, key in ids.items()})
    for entry in maps.values():
        for warp in entry["warps"]:
            warp["to"] = (raw_id_to_key.get(warp["to"].upper())
                          or all_names.get(norm(warp["to"])))
        for connection in entry["connections"]:
            connection["to"] = (
                raw_id_to_key.get(connection["to"].upper())
                or all_names.get(norm(connection["to"])))

    water_connections = find_water_connections(maps)

    lines = [
        '"""Generated from pret map JSON and map.bin by spike/gen_maps_full.py. Do not edit."""',
        "",
        "import re",
        "",
        "# Map-edge connections whose seam is entirely water or impassable from",
        "# that side: no seam tile is walkable on both maps. The game blocks them,",
        "# so they are facts, not exits. Values are the destination map's name.",
        "WATER_CONNECTIONS = {",
    ]
    for (source_key, direction), destination in sorted(water_connections.items()):
        lines.append(f"    ({source_key!r}, {direction!r}): {destination!r},")
    lines += ["}", "", "MAPS = {"]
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
        lines.append(f"        'counters': {entry['counters']!r},")
        lines.append(f"        'ledges': {entry['ledges']!r},")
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
    print(f"{OUT}: {len(maps)} maps, {len(water_connections)} water edges")


if __name__ == "__main__":
    main()
