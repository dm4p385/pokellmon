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


REF = PRET / "ref"

# pret include/constants/abilities.h was not fetched; Gen 3 ability ids in
# order (ABILITY_NONE = 0). sim_battle_check `data_matches_rom` compares every
# species' ability bytes in the ROM's gSpeciesInfo with these ids.
ABILITY_NAMES = (
    "NONE STENCH DRIZZLE SPEED_BOOST BATTLE_ARMOR STURDY DAMP LIMBER SAND_VEIL "
    "STATIC VOLT_ABSORB WATER_ABSORB OBLIVIOUS CLOUD_NINE COMPOUND_EYES "
    "INSOMNIA COLOR_CHANGE IMMUNITY FLASH_FIRE SHIELD_DUST OWN_TEMPO "
    "SUCTION_CUPS INTIMIDATE SHADOW_TAG ROUGH_SKIN WONDER_GUARD LEVITATE "
    "EFFECT_SPORE SYNCHRONIZE CLEAR_BODY NATURAL_CURE LIGHTNING_ROD "
    "SERENE_GRACE SWIFT_SWIM CHLOROPHYLL ILLUMINATE TRACE HUGE_POWER "
    "POISON_POINT INNER_FOCUS MAGMA_ARMOR WATER_VEIL MAGNET_PULL SOUNDPROOF "
    "RAIN_DISH SAND_STREAM PRESSURE THICK_FAT EARLY_BIRD FLAME_BODY RUN_AWAY "
    "KEEN_EYE HYPER_CUTTER PICKUP TRUANT HUSTLE CUTE_CHARM PLUS MINUS FORECAST "
    "STICKY_HOLD SHED_SKIN GUTS MARVEL_SCALE LIQUID_OOZE OVERGROW BLAZE "
    "TORRENT SWARM ROCK_HEAD DROUGHT ARENA_TRAP VITAL_SPIRIT WHITE_SMOKE "
    "PURE_POWER SHELL_ARMOR CACOPHONY AIR_LOCK"
).split()


def firered(text: str) -> str:
    """Keep the FireRed side of `#if defined(FIRERED)` / `#elif defined(LEAFGREEN)`
    blocks (the ROM is FireRed; nested conditionals are not used in these files)."""
    out, keep = [], [True]
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#if"):
            keep.append(keep[-1] and "FIRERED" in stripped)
        elif stripped.startswith("#elif"):
            keep[-1] = keep[-2] and "FIRERED" in stripped
        elif stripped.startswith("#else"):
            keep[-1] = keep[-2] and not keep[-1]
        elif stripped.startswith("#endif"):
            keep.pop()
        elif keep[-1]:
            out.append(line)
    return "\n".join(out)


def c_int(expr: str, consts: dict[str, int]) -> int:
    """Evaluate a small C integer expression (ints, | and named constants)."""
    total = 0
    for part in expr.split("|"):
        part = part.strip().strip("()")
        if not part:
            continue
        shift = re.fullmatch(r"1\s*<<\s*(\d+)", part)
        if shift:
            total |= 1 << int(shift.group(1))
        elif re.fullmatch(r"-?\d+", part):
            total |= int(part)
        elif re.fullmatch(r"0x[0-9A-Fa-f]+", part):
            total |= int(part, 16)
        else:
            total |= consts[part]
    return total


def exp_value(curve: str, n: int) -> int:
    """pret experience_tables.h macros; every intermediate is positive for n >= 2,
    so Python floor division equals C truncation."""
    cube, square = n ** 3, n ** 2
    if curve == "SLOW":
        return 5 * cube // 4
    if curve == "FAST":
        return 4 * cube // 5
    if curve == "MEDIUM_FAST":
        return cube
    if curve == "MEDIUM_SLOW":
        return 6 * cube // 5 - 15 * square + 100 * n - 140
    if curve == "ERRATIC":
        if n <= 50:
            return (100 - n) * cube // 50
        if n <= 68:
            return (150 - n) * cube // 100
        if n <= 98:
            return ((1911 - 10 * n) // 3) * cube // 500
        return (160 - n) * cube // 100
    if curve == "FLUCTUATING":
        if n <= 15:
            return ((n + 1) // 3 + 24) * cube // 50
        if n <= 36:
            return (n + 14) * cube // 50
        return ((n // 2) + 32) * cube // 50
    raise ValueError(curve)


def battle_data_lines(species_ids: dict[str, int], move_ids: dict[str, int],
                      item_ids: dict[str, int]) -> list[str]:
    """Tables the battle simulator needs (Track A1). Additions only: the
    tables above stay byte-identical, and the per-species and per-move fields
    are merged into SPECIES and MOVES at import time."""
    pokemon_h = (REF / "include/constants/pokemon.h").read_text()
    consts = {k: int(v, 0) for k, v in re.findall(
        r"^#define (\w+)\s+(\d+|0x[0-9A-Fa-f]+)\b", pokemon_h, re.M)}
    for key, shift in re.findall(r"^#define (FLAG_\w+)\s+\(1 << (\d+)\)", pokemon_h, re.M):
        consts[key] = 1 << int(shift)
    consts.update({f"SPECIES_{k}": v for k, v in species_ids.items()})
    consts.update({f"ITEM_{k}": v for k, v in item_ids.items()})
    consts.update({f"MOVE_{k}": v for k, v in move_ids.items()})
    consts["MON_MALE"], consts["MON_FEMALE"], consts["MON_GENDERLESS"] = 0, 0xFE, 0xFF
    type_ids = {k[5:]: v for k, v in consts.items()
                if k.startswith("TYPE_") and k != "TYPE_NONE" and v < 18}
    growth = {k[7:]: v for k, v in consts.items() if k.startswith("GROWTH_")}
    effect_ids = {k: int(v) for k, v in re.findall(
        r"^#define (EFFECT_\w+) (\d+)",
        (REF / "include/constants/battle_move_effects.h").read_text(), re.M)}
    abilities = {name: index for index, name in enumerate(ABILITY_NAMES)}

    # gSpeciesInfo, including the OLD_UNOWN_SPECIES_INFO macro entries.
    info_text = firered((REF / "src/data/pokemon/species_info.h").read_text())
    macro = re.search(r"#define OLD_UNOWN_SPECIES_INFO\s*\\\n(.*?)\n\n", info_text, re.S)
    if not macro:
        raise SystemExit("OLD_UNOWN_SPECIES_INFO not found")
    macro_body = macro.group(1).replace("\\", "")

    def gender(expr: str) -> int:
        found = re.fullmatch(r"PERCENT_FEMALE\(([\d.]+)\)", expr)
        if found:  # min(254, ((percent * 255) / 100)) in C; percent may be 12.5
            return min(254, int(float(found.group(1)) * 255 / 100))
        return c_int(expr, consts)

    species_battle = {}
    entries = list(re.finditer(r"^    \[SPECIES_(\w+)\]\s*=\s*", info_text, re.M))
    for index, match in enumerate(entries):
        key = match.group(1)
        if key not in species_ids or key == "NONE":
            continue
        end = entries[index + 1].start() if index + 1 < len(entries) else len(info_text)
        body = info_text[match.end():end]
        if body.lstrip().startswith("OLD_UNOWN_SPECIES_INFO"):
            body = macro_body

        def field(name: str) -> str:
            found = re.search(rf"\.{name}\s*=\s*([^,\n]+),", body)
            if not found:
                raise SystemExit(f"{key}: no .{name}")
            return found.group(1).strip()

        def pair(name: str) -> list[str]:
            found = re.search(rf"\.{name}\s*=\s*\{{([^}}]*)\}}", body)
            if not found:
                raise SystemExit(f"{key}: no .{name}")
            return [part.strip() for part in found.group(1).split(",")]

        species_battle[species_ids[key]] = {
            "base_stats": tuple(int(field(name)) for name in (
                "baseHP", "baseAttack", "baseDefense", "baseSpeed",
                "baseSpAttack", "baseSpDefense")),
            "battle_types": tuple(name[5:] for name in pair("types")),
            "catch_rate": int(field("catchRate")),
            "exp_yield": int(field("expYield")),
            "ev_yield": tuple(int(field(f"evYield_{name}")) for name in (
                "HP", "Attack", "Defense", "Speed", "SpAttack", "SpDefense")),
            "held_items": (c_int(field("itemCommon"), consts),
                           c_int(field("itemRare"), consts)),
            "gender_ratio": gender(field("genderRatio")),
            "growth_rate": growth[field("growthRate")[7:]],
            "abilities": tuple(abilities[name[8:]] for name in pair("abilities")),
            "safari_flee_rate": int(field("safariZoneFleeRate")),
        }

    move_text = firered((REF / "src/data/battle_moves.h").read_text())
    move_battle = {}
    for match in re.finditer(r"\[MOVE_(\w+)\]\s*=\s*\{(.*?)\n    \},", move_text, re.S):
        key, body = match.groups()
        if key not in move_ids:
            continue

        def field(name: str) -> str:
            found = re.search(rf"\.{name}\s*=\s*([^,\n]+)", body)
            if not found:
                raise SystemExit(f"{key}: no .{name}")
            return found.group(1).strip()

        move_battle[move_ids[key]] = {
            "effect_id": effect_ids[field("effect")],
            "type_id": type_ids[field("type")[5:]],
            "secondary_chance": int(field("secondaryEffectChance")),
            "target": field("target"),
            "priority": int(field("priority")),
            "flags": c_int(field("flags"), consts),
        }

    # Level-up learnsets in table order: (level, move).
    learn_text = firered((REF / "src/data/pokemon/level_up_learnsets.h").read_text())
    tables = {}
    for name, body in re.findall(
            r"static const u16 (s\w+LevelUpLearnset)\[\] = \{(.*?)\};", learn_text, re.S):
        tables[name] = tuple(
            (int(level), move_ids[move])
            for level, move in re.findall(r"LEVEL_UP_MOVE\(\s*(\d+),\s*MOVE_(\w+)\)", body))
    pointers = firered((REF / "src/data/pokemon/level_up_learnset_pointers.h").read_text())
    learnsets = {
        species_ids[key]: tables[table]
        for key, table in re.findall(r"\[SPECIES_(\w+)\]\s*=\s*(s\w+),", pointers)
        if key != "NONE"
    }

    exp_text = (REF / "src/data/pokemon/experience_tables.h").read_text()
    curves = {"Medium Fast": "MEDIUM_FAST", "Erratic": "ERRATIC",
              "Fluctuating": "FLUCTUATING", "Medium Slow": "MEDIUM_SLOW",
              "Fast": "FAST", "Slow": "SLOW"}
    exp_tables = []
    for title, body in re.findall(r"\{ // ([^\n]+)\n(.*?)\n    \}", exp_text, re.S):
        curve = curves[title.split(" copy")[0]]
        row = []
        for line in body.splitlines():
            line = line.strip()
            macro_call = re.match(rf"EXP_{curve}\((\d+)\)", line)
            literal = re.match(r"(\d+),", line)
            if macro_call:
                row.append(exp_value(curve, int(macro_call.group(1))))
            elif literal:
                row.append(int(literal.group(1)))
        if len(row) != 101:
            raise SystemExit(f"experience table {title}: {len(row)} rows")
        exp_tables.append(tuple(row))

    evo_text = firered((REF / "src/data/pokemon/evolution.h").read_text())
    evolutions = {}
    for key, body in re.findall(r"\[SPECIES_(\w+)\]\s*=\s*\{(.*?)\}\},", evo_text, re.S):
        evolutions[species_ids[key]] = tuple(
            (method, c_int(param, consts), species_ids[target])
            for method, param, target in re.findall(
                r"\{EVO_(\w+),\s*([^,]+),\s*SPECIES_(\w+)", body + "}"))

    held_out = sorted(
        species_ids[line.strip()[len("SPECIES_"):]]
        for line in (PRET / "species_emerald_only.txt").read_text().splitlines()
        if line.strip())

    battle_main = (REF / "src/battle_main.c").read_text()
    block = re.search(r"const u8 gTypeEffectiveness\[336\]\s*=\s*\{(.*?)\n\};", battle_main, re.S)
    if not block:
        raise SystemExit("gTypeEffectiveness block not found")
    special = {"FORESIGHT": 0xFE, "ENDTABLE": 0xFF}
    mult = {"SUPER_EFFECTIVE": 20, "NORMAL": 10, "NOT_EFFECTIVE": 5, "NO_EFFECT": 0}
    effectiveness = tuple(
        (type_ids.get(a, special.get(a)), type_ids.get(d, special.get(d)), mult[m])
        for a, d, m in re.findall(r"TYPE_(\w+),\s*TYPE_(\w+),\s*TYPE_MUL_(\w+)", block.group(1)))

    lines = [
        "",
        "# --- Battle simulator tables (spike/gen_data.py battle_data_lines). ---",
        "# Type ids (include/constants/pokemon.h). Physical iff id < MYSTERY (9).",
        f"TYPE_IDS = {type_ids!r}",
        "TYPE_NAMES_BY_ID = {value: key for key, value in TYPE_IDS.items()}",
        "",
        "# Gen 3 ability ids, index = id (verified against the ROM by sim_battle_check).",
        f"ABILITY_NAMES = {tuple(ABILITY_NAMES)!r}",
        "",
        "# gSpeciesInfo battle fields. base_stats and ev_yield are (hp, atk, def, spe,",
        "# spa, spd); battle_types keeps both slots as the game stores them;",
        "# growth_rate indexes EXPERIENCE_TABLES; abilities are ids.",
        "SPECIES_BATTLE = {",
    ]
    for key in sorted(species_battle):
        lines.append(f"    {key}: {species_battle[key]!r},")
    lines += ["}", "", "# gBattleMoves fields not in MOVES (effect ids from battle_move_effects.h).",
              "MOVE_BATTLE = {"]
    for key in sorted(move_battle):
        lines.append(f"    {key}: {move_battle[key]!r},")
    lines += ["}", "", "# gLevelUpLearnsets, in table order: (level, move id).", "LEARNSETS = {"]
    for key in sorted(learnsets):
        lines.append(f"    {key}: {learnsets[key]!r},")
    lines += ["}", "", "# gExperienceTables[growth_rate][level], levels 0-100.",
              "EXPERIENCE_TABLES = ("]
    for row in exp_tables:
        lines.append(f"    {row!r},")
    lines += [")", "", "# gEvolutionTable: (method, param, target species).", "EVOLUTIONS = {"]
    for key in sorted(evolutions):
        lines.append(f"    {key}: {evolutions[key]!r},")
    lines += [
        "}",
        "",
        "# gTypeEffectiveness in table order: (attack type, defend type, x10 multiplier),",
        "# with the Foresight marker row (0xFE) and end row (0xFF) kept.",
        f"TYPE_EFFECTIVENESS = {effectiveness!r}",
        "",
        "# Species in Emerald but not obtainable in single-player FireRed",
        "# (scratch/pret/species_emerald_only.txt, rule in scratch/pret/SOURCES.md section 15).",
        "# Never used in training battles; held out for evaluation.",
        f"HELD_OUT_SPECIES = frozenset({held_out!r})",
        "",
        "for _key, _extra in SPECIES_BATTLE.items():",
        "    SPECIES[_key].update(_extra)",
        "for _key, _extra in MOVE_BATTLE.items():",
        "    MOVES[_key].update(_extra)",
        "del _key, _extra",
    ]
    return lines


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
    lines += ["}"]
    lines += battle_data_lines(species_ids, move_ids, item_ids)
    lines += [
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
