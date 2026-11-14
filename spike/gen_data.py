"""Generate src/pokellmon/data.py from the pret sources in scratch/pret.

Run after fetching the files listed below. The output is committed so the
harness does not need a pret checkout at runtime.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRET = ROOT / "scratch/pret"
OUT = ROOT / "src/pokellmon/data.py"

TYPE_NAMES = {
    "NORMAL": "NORMAL", "FIGHTING": "FIGHTING", "FLYING": "FLYING",
    "POISON": "POISON", "GROUND": "GROUND", "ROCK": "ROCK", "BUG": "BUG",
    "GHOST": "GHOST", "STEEL": "STEEL", "MYSTERY": "MYSTERY",
    "FIRE": "FIRE", "WATER": "WATER", "GRASS": "GRASS",
    "ELECTRIC": "ELECTRIC", "PSYCHIC": "PSYCHIC", "ICE": "ICE",
    "DRAGON": "DRAGON", "DARK": "DARK",
}


def defines(name: str, prefix: str) -> dict[str, int]:
    text = (PRET / name).read_text()
    return {
        key: int(value)
        for key, value in re.findall(rf"^#define {prefix}_(\w+)\s+(\d+)", text, re.M)
    }


def main() -> None:
    species_ids = defines("species.h", "SPECIES")
    move_ids = defines("moves.h", "MOVE")
    item_ids = defines("items.h", "ITEM")

    species_names = dict(re.findall(
        r'\[SPECIES_(\w+)\]\s*=\s*_\("([^"]*)"\)',
        (PRET / "species_names.h").read_text(),
    ))
    species_info = (PRET / "species_info.h").read_text()
    species = {}
    blocks = list(re.finditer(r"\[SPECIES_(\w+)\]\s*=\s*", species_info))
    for index, match in enumerate(blocks):
        key = match.group(1)
        if key not in species_ids or key == "NONE":
            continue
        end = blocks[index + 1].start() if index + 1 < len(blocks) else len(species_info)
        body = species_info[match.end():end]
        types_match = re.search(r"\.types\s*=\s*\{([^}]*)\}", body)
        types = []
        if types_match:
            types = [
                TYPE_NAMES.get(name, name)
                for name in re.findall(r"TYPE_(\w+)", types_match.group(1))
                if name != "MYSTERY"
            ]
        species[species_ids[key]] = {
            "name": species_names.get(key, key),
            "types": tuple(dict.fromkeys(types)),
        }

    move_names = dict(re.findall(
        r'\[MOVE_(\w+)\]\s*=\s*_\("([^"]*)"\)',
        (PRET / "move_names.h").read_text(),
    ))
    move_data = (PRET / "battle_moves.h").read_text()
    moves = {}
    for match in re.finditer(r"\[MOVE_(\w+)\]\s*=\s*\{(.*?)\n    \},", move_data, re.S):
        key, body = match.groups()
        if key not in move_ids:
            continue
        def field(name: str, default: str = "") -> str:
            found = re.search(rf"\.{name}\s*=\s*([^,\n]+)", body)
            return found.group(1).strip() if found else default
        type_match = re.fullmatch(r"TYPE_(\w+)", field("type"))
        moves[move_ids[key]] = {
            "name": move_names.get(key, key),
            "type": TYPE_NAMES.get(type_match.group(1), "") if type_match else "",
            "power": int(field("power", "0")),
            "pp": int(field("pp", "0")),
            "accuracy": int(field("accuracy", "0")),
            "effect": field("effect"),
        }

    item_names = {entry["itemId"]: entry["english"] for entry in json.loads(
        (PRET / "items.json").read_text()
    )["items"]}
    items = {
        item_ids[key]: item_names.get(f"ITEM_{key}", key)
        for key in item_ids
        if key != "NONE"
    }

    chart = {}
    battle_main = (PRET / "battle_main.c").read_text()
    block = re.search(r"const u8 gTypeEffectiveness\[336\]\s*=\s*\{(.*?)\n\};", battle_main, re.S)
    if not block:
        raise SystemExit("gTypeEffectiveness block not found")
    multipliers = {
        "SUPER_EFFECTIVE": 2.0, "NORMAL": 1.0,
        "NOT_EFFECTIVE": 0.5, "NO_EFFECT": 0.0,
    }
    for attack, defend, multiplier in re.findall(
        r"TYPE_(\w+),\s*TYPE_(\w+),\s*TYPE_MUL_(\w+)", block.group(1)
    ):
        if attack not in TYPE_NAMES or defend not in TYPE_NAMES:
            continue
        if multiplier not in multipliers:
            continue
        chart[(TYPE_NAMES[attack], TYPE_NAMES[defend])] = multipliers[multiplier]

    lines = [
        '"""Generated from pret/pokefirered by spike/gen_data.py. Do not edit."""',
        "",
        "SPECIES = {",
    ]
    for key in sorted(species):
        entry = species[key]
        lines.append(f"    {key}: {{'name': {entry['name']!r}, 'types': {tuple(entry['types'])!r}}},")
    lines += ["}", "", "MOVES = {"]
    for key in sorted(moves):
        entry = moves[key]
        lines.append(
            f"    {key}: {{'name': {entry['name']!r}, 'type': {entry['type']!r}, "
            f"'power': {entry['power']}, 'pp': {entry['pp']}, "
            f"'accuracy': {entry['accuracy']}, 'effect': {entry['effect']!r}}},"
        )
    lines += ["}", "", "ITEMS = {"]
    for key in sorted(items):
        lines.append(f"    {key}: {items[key]!r},")
    lines += ["}", "", "TYPE_CHART = {"]
    for (attack, defend), value in sorted(chart.items()):
        lines.append(f"    ({attack!r}, {defend!r}): {value},")
    lines += [
        "}",
        "",
        "",
        "def type_multiplier(attack: str, defend: tuple[str, ...] | list[str]) -> float:",
        "    result = 1.0",
        "    for name in defend:",
        "        result *= TYPE_CHART.get((attack, name), 1.0)",
        "    return result",
        "",
        "",
        "def stab_multiplier(attack: str, attacker_types: tuple[str, ...] | list[str]) -> float:",
        "    return 1.5 if attack in attacker_types else 1.0",
        "",
    ]
    OUT.write_text("\n".join(lines))
    print(f"{OUT}: {len(species)} species, {len(moves)} moves, {len(items)} items, {len(chart)} chart entries")


if __name__ == "__main__":
    main()
