"""Gen 3 (FireRed, BPRE rev 0) battle system, ported line by line from pret.

Every function names the pret file and function it ports. Mechanics that are
not ported are refused (an exception, or excluded from what the simulator can
generate), never approximated. The ledger of what is ported and the check that
proves it is docs/design/sim-fidelity-ledger.md; the checks are in
spike/sim_battle_check.py.

Integer arithmetic follows the C types: `u8`/`u16` truncation is written out
with masks where the C code truncates, and C division of non-negative values
is Python `//`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..data import (ABILITY_NAMES, EVOLUTIONS, EXPERIENCE_TABLES,
                    HELD_OUT_SPECIES, ITEMS, LEARNSETS, MOVES, SPECIES,
                    TYPE_EFFECTIVENESS, TYPE_IDS)
from .rng import Rng

ABILITY = {name: index for index, name in enumerate(ABILITY_NAMES)}
TYPE_MYSTERY = TYPE_IDS["MYSTERY"]
TYPE_FORESIGHT = 0xFE
TYPE_ENDTABLE = 0xFF

MOVE_STRUGGLE = 165
MAX_LEVEL = 100

# Stat indices (include/constants/pokemon.h). statStages has 8 entries; HP's is unused.
STAT_HP, STAT_ATK, STAT_DEF, STAT_SPEED, STAT_SPATK, STAT_SPDEF, STAT_ACC, STAT_EVASION = range(8)
DEFAULT_STAT_STAGE = 6
MIN_STAT_STAGE = 0
MAX_STAT_STAGE = 12

# Mon.ivs / evs / base_stats order: hp, atk, def, spe, spa, spd.
STAT_KEYS = ("max_hp", "atk", "def", "spe", "spa", "spd")

STATUS1_SLEEP = 0x7
STATUS1_POISON = 1 << 3
STATUS1_BURN = 1 << 4
STATUS1_FREEZE = 1 << 5
STATUS1_PARALYSIS = 1 << 6
STATUS1_TOXIC_POISON = 1 << 7

# pokemon.c:1442 gStatStageRatios.
STAT_STAGE_RATIOS = (
    (10, 40), (10, 35), (10, 30), (10, 25), (10, 20), (10, 15), (10, 10),
    (15, 10), (20, 10), (25, 10), (30, 10), (35, 10), (40, 10),
)
# battle_script_commands.c:570 sAccuracyStageRatios.
ACCURACY_STAGE_RATIOS = (
    (33, 100), (36, 100), (43, 100), (50, 100), (60, 100), (75, 100), (1, 1),
    (133, 100), (166, 100), (2, 1), (233, 100), (133, 50), (3, 1),
)
# battle_script_commands.c:588 sCriticalHitChance.
CRITICAL_HIT_CHANCE = (16, 8, 4, 3, 2)

# pokemon.c:1360 sNatureStatTable: (atk, def, spe, spa, spd) per nature.
NATURE_STAT_TABLE = (
    (0, 0, 0, 0, 0), (1, -1, 0, 0, 0), (1, 0, -1, 0, 0), (1, 0, 0, -1, 0),
    (1, 0, 0, 0, -1), (-1, 1, 0, 0, 0), (0, 0, 0, 0, 0), (0, 1, -1, 0, 0),
    (0, 1, 0, -1, 0), (0, 1, 0, 0, -1), (-1, 0, 1, 0, 0), (0, -1, 1, 0, 0),
    (0, 0, 0, 0, 0), (0, 0, 1, -1, 0), (0, 0, 1, 0, -1), (-1, 0, 0, 1, 0),
    (0, -1, 0, 1, 0), (0, 0, -1, 1, 0), (0, 0, 0, 0, 0), (0, 0, 0, 1, -1),
    (-1, 0, 0, 0, 1), (0, -1, 0, 0, 1), (0, 0, -1, 0, 1), (0, 0, 0, -1, 1),
    (0, 0, 0, 0, 0),
)
NUM_NATURES = 25


class Refused(ValueError):
    """A mechanic the simulator does not port was needed."""


# ---------------------------------------------------------------------------
# Mons and stats (pokemon.c)
# ---------------------------------------------------------------------------

@dataclass
class Mon:
    species: int
    level: int
    personality: int
    ivs: tuple[int, ...]   # hp, atk, def, spe, spa, spd
    evs: tuple[int, ...]
    moves: list[int]
    pp: list[int]
    hp: int
    stats: dict[str, int]  # max_hp, atk, def, spe, spa, spd (from calc_stats)
    nickname: str = ""
    exp: int = 0
    status: int = 0        # status1 bits (STATUS1_*)
    held_item: int = 0
    pp_bonuses: int = 0
    is_player_ot: bool = True

    @property
    def name(self) -> str:
        return self.nickname or SPECIES[self.species]["name"]

    @property
    def ability(self) -> int:
        """CreateBoxMon sets abilityNum = personality & 1 only when the species
        has a second ability; GetAbilityBySpecies falls back to slot 0."""
        abilities = SPECIES[self.species]["abilities"]
        if abilities[1] and self.personality & 1:
            return abilities[1]
        return abilities[0]

    @property
    def nature(self) -> int:
        return self.personality % NUM_NATURES


def modify_stat_by_nature(nature: int, stat: int, stat_index: int) -> int:
    """pokemon.c ModifyStatByNature: u16 retVal, so stat*110 truncates to 16 bits
    before the division (unreachable with real base stats, kept for exactness)."""
    if stat_index <= STAT_HP or stat_index > 5:
        return stat
    modifier = NATURE_STAT_TABLE[nature][stat_index - 1]
    if modifier == 1:
        return ((stat * 110) & 0xFFFF) // 100
    if modifier == -1:
        return ((stat * 90) & 0xFFFF) // 100
    return stat


# The order CALC_STAT walks the stats, as (Mon.ivs index, STAT_* index).
_CALC_ORDER = ((1, STAT_ATK), (2, STAT_DEF), (3, STAT_SPEED), (4, STAT_SPATK), (5, STAT_SPDEF))


def calc_stats(species: int, level: int, ivs, evs, personality: int) -> dict[str, int]:
    """pokemon.c CalculateMonStats / CALC_STAT."""
    base = SPECIES[species]["base_stats"]
    if species == SPECIES_SHEDINJA:
        max_hp = 1
    else:
        n = 2 * base[0] + ivs[0]
        max_hp = ((n + evs[0] // 4) * level) // 100 + level + 10
    stats = {"max_hp": max_hp & 0xFFFF}
    nature = personality % NUM_NATURES
    for index, stat_index in _CALC_ORDER:
        n = ((2 * base[index] + ivs[index] + evs[index] // 4) * level) // 100 + 5
        stats[STAT_KEYS[index]] = modify_stat_by_nature(nature, n, stat_index) & 0xFFFF
    return stats


SPECIES_SHEDINJA = next(key for key, value in SPECIES.items() if value["name"] == "SHEDINJA")


def level_from_exp(species: int, exp: int) -> int:
    """pokemon.c GetLevelFromMonExp."""
    table = EXPERIENCE_TABLES[SPECIES[species]["growth_rate"]]
    level = 1
    while level <= MAX_LEVEL and table[level] <= exp:
        level += 1
    return level - 1


def exp_for_level(species: int, level: int) -> int:
    return EXPERIENCE_TABLES[SPECIES[species]["growth_rate"]][level]


def recalculate_stats(mon: Mon) -> None:
    """CalculateMonStats on an existing mon: level from experience, HP moves by
    the change in max HP (pokemon.c:2140-2160, BUGFIX off: may reach <= 0)."""
    old_max = mon.stats["max_hp"]
    mon.level = level_from_exp(mon.species, mon.exp)
    stats = calc_stats(mon.species, mon.level, mon.ivs, mon.evs, mon.personality)
    mon.stats = stats
    if mon.hp == 0 and old_max == 0:
        mon.hp = stats["max_hp"]
    elif mon.hp != 0:
        mon.hp = (mon.hp + stats["max_hp"] - old_max)


# ---------------------------------------------------------------------------
# In-battle state (struct BattlePokemon)
# ---------------------------------------------------------------------------

@dataclass
class BattleMon:
    """gBattleMons[battler]: a copy of the party mon plus battle-only fields."""
    mon: Mon
    side: int                       # 0 player, 1 opponent
    stages: list[int] = field(default_factory=lambda: [DEFAULT_STAT_STAGE] * 8)
    status2: int = 0
    ability_override: int | None = None  # gBattleMons[].ability when it differs from the species'

    @property
    def types(self) -> tuple[int, int]:
        names = SPECIES[self.mon.species]["battle_types"]
        return TYPE_IDS[names[0]], TYPE_IDS[names[1]]

    @property
    def ability(self) -> int:
        return self.mon.ability if self.ability_override is None else self.ability_override

    def has_type(self, type_id: int) -> bool:
        """IS_BATTLER_OF_TYPE."""
        return type_id in self.types


def apply_stat_mod(stat: int, stage: int) -> int:
    """pokemon.c APPLY_STAT_MOD: stat * num / den, truncating."""
    num, den = STAT_STAGE_RATIOS[stage]
    return stat * num // den


def is_type_physical(type_id: int) -> bool:
    return type_id < TYPE_MYSTERY


def base_damage(attacker: BattleMon, defender: BattleMon, move: int, *, crit: bool,
                badges: frozenset[int] = frozenset(), side_status: int = 0) -> int:
    """pokemon.c CalculateBaseDamage (2385-2649) for a single battle with no
    weather, no held items, no Flash Fire and no Mud/Water Sport (none of these
    can arise in the simulator: their sources are refused). `badges` are the
    player's badge numbers (1-8); boosts apply on the player's side only."""
    info = MOVES[move]
    power = info["power"]
    type_id = info["type_id"]
    a, d = attacker.mon, defender.mon
    attack = a.stats["atk"]
    defense = d.stats["def"]
    sp_attack = a.stats["spa"]
    sp_defense = d.stats["spd"]
    if a.held_item or d.held_item:
        raise Refused("held items are not ported")

    if attacker.ability in (ABILITY["HUGE_POWER"], ABILITY["PURE_POWER"]):
        attack = (attack * 2) & 0xFFFF
    if 1 in badges and attacker.side == 0:
        attack = (110 * attack // 100) & 0xFFFF
    if 5 in badges and defender.side == 0:
        defense = (110 * defense // 100) & 0xFFFF
    if 7 in badges and attacker.side == 0:
        sp_attack = (110 * sp_attack // 100) & 0xFFFF
    if 7 in badges and defender.side == 0:
        sp_defense = (110 * sp_defense // 100) & 0xFFFF
    if defender.ability == ABILITY["THICK_FAT"] and type_id in (TYPE_IDS["FIRE"], TYPE_IDS["ICE"]):
        sp_attack //= 2
    if attacker.ability == ABILITY["HUSTLE"]:
        attack = (150 * attack // 100) & 0xFFFF
    field_abilities = {attacker.ability, defender.ability}
    if attacker.ability == ABILITY["PLUS"] and ABILITY["MINUS"] in field_abilities:
        sp_attack = (150 * sp_attack // 100) & 0xFFFF
    if attacker.ability == ABILITY["MINUS"] and ABILITY["PLUS"] in field_abilities:
        sp_attack = (150 * sp_attack // 100) & 0xFFFF
    if attacker.ability == ABILITY["GUTS"] and a.status:
        attack = (150 * attack // 100) & 0xFFFF
    if defender.ability == ABILITY["MARVEL_SCALE"] and d.status:
        defense = (150 * defense // 100) & 0xFFFF
    third = a.stats["max_hp"] // 3
    for boost_type, ability in (("GRASS", "OVERGROW"), ("FIRE", "BLAZE"),
                                ("WATER", "TORRENT"), ("BUG", "SWARM")):
        if type_id == TYPE_IDS[boost_type] and attacker.ability == ABILITY[ability] and a.hp <= third:
            power = (150 * power // 100) & 0xFFFF
    if info["effect"] == "EFFECT_EXPLOSION":
        defense //= 2

    damage = 0
    if is_type_physical(type_id):
        if crit and attacker.stages[STAT_ATK] <= DEFAULT_STAT_STAGE:
            damage = attack
        else:
            damage = apply_stat_mod(attack, attacker.stages[STAT_ATK])
        damage = damage * power
        damage *= 2 * a.level // 5 + 2
        if crit and defender.stages[STAT_DEF] >= DEFAULT_STAT_STAGE:
            helper = defense
        else:
            helper = apply_stat_mod(defense, defender.stages[STAT_DEF])
        damage = damage // helper
        damage //= 50
        if a.status & STATUS1_BURN and attacker.ability != ABILITY["GUTS"]:
            damage //= 2
        if side_status:
            raise Refused("Reflect is not ported")
        if damage == 0:
            damage = 1
    if type_id == TYPE_MYSTERY:
        damage = 0
    if type_id > TYPE_MYSTERY:
        if crit and attacker.stages[STAT_SPATK] <= DEFAULT_STAT_STAGE:
            damage = sp_attack
        else:
            damage = apply_stat_mod(sp_attack, attacker.stages[STAT_SPATK])
        damage = damage * power
        damage *= 2 * a.level // 5 + 2
        if crit and defender.stages[STAT_SPDEF] >= DEFAULT_STAT_STAGE:
            helper = sp_defense
        else:
            helper = apply_stat_mod(sp_defense, defender.stages[STAT_SPDEF])
        damage = damage // helper
        damage //= 50
        if side_status:
            raise Refused("Light Screen is not ported")
    return damage + 2


def type_effect_steps(move_type: int, defender_types: tuple[int, int],
                      foresight: bool = False) -> list[int]:
    """The multipliers Cmd_typecalc applies, in table order
    (battle_script_commands.c:1300-1320)."""
    type1, type2 = defender_types
    steps = []
    index = 0
    while TYPE_EFFECTIVENESS[index][0] != TYPE_ENDTABLE:
        attack, defend, multiplier = TYPE_EFFECTIVENESS[index]
        if attack == TYPE_FORESIGHT:
            if foresight:
                break
        elif attack == move_type:
            if defend == type1:
                steps.append(multiplier)
            if defend == type2 and type1 != type2:
                steps.append(multiplier)
        index += 1
    return steps


# gMoveResultFlags bits (include/constants/battle.h).
MOVE_RESULT_MISSED = 1 << 0
MOVE_RESULT_SUPER_EFFECTIVE = 1 << 1
MOVE_RESULT_NOT_VERY_EFFECTIVE = 1 << 2
MOVE_RESULT_DOESNT_AFFECT_FOE = 1 << 3
MOVE_RESULT_FAILED = 1 << 5
MOVE_RESULT_NO_EFFECT = MOVE_RESULT_MISSED | MOVE_RESULT_DOESNT_AFFECT_FOE | MOVE_RESULT_FAILED


def modulate_by_type(damage: int, multiplier: int, flags: int, power: int) -> tuple[int, int]:
    """battle_script_commands.c ModulateDmgByType."""
    damage = damage * multiplier // 10
    if damage == 0 and multiplier != 0:
        damage = 1
    no_effect = MOVE_RESULT_NO_EFFECT
    if multiplier == 0:
        flags |= MOVE_RESULT_DOESNT_AFFECT_FOE
        flags &= ~MOVE_RESULT_NOT_VERY_EFFECTIVE
        flags &= ~MOVE_RESULT_SUPER_EFFECTIVE
    elif multiplier == 5:
        if power and not flags & no_effect:
            if flags & MOVE_RESULT_SUPER_EFFECTIVE:
                flags &= ~MOVE_RESULT_SUPER_EFFECTIVE
            else:
                flags |= MOVE_RESULT_NOT_VERY_EFFECTIVE
    elif multiplier == 20:
        if power and not flags & no_effect:
            if flags & MOVE_RESULT_NOT_VERY_EFFECTIVE:
                flags &= ~MOVE_RESULT_NOT_VERY_EFFECTIVE
            else:
                flags |= MOVE_RESULT_SUPER_EFFECTIVE
    return damage, flags


def type_calc(damage: int, attacker: BattleMon, defender: BattleMon, move: int,
              flags: int = 0) -> tuple[int, int]:
    """battle_script_commands.c Cmd_typecalc (1274-1343): STAB, then Levitate,
    then the type table. Returns (damage, gMoveResultFlags)."""
    if move == MOVE_STRUGGLE:
        return damage, flags
    info = MOVES[move]
    move_type = info["type_id"]
    if attacker.has_type(move_type):
        damage = damage * 15
        damage = damage // 10
    if defender.ability == ABILITY["LEVITATE"] and move_type == TYPE_IDS["GROUND"]:
        flags |= MOVE_RESULT_MISSED | MOVE_RESULT_DOESNT_AFFECT_FOE
    else:
        for multiplier in type_effect_steps(move_type, defender.types,
                                            bool(defender.status2 & STATUS2_FORESIGHT)):
            damage, flags = modulate_by_type(damage, multiplier, flags, info["power"])
    if defender.ability == ABILITY["WONDER_GUARD"]:
        raise Refused("Wonder Guard is not ported")
    return damage, flags


STATUS2_FORESIGHT = 1 << 29


def apply_random_multiplier(damage: int, roll: int) -> int:
    """battle_script_commands.c ApplyRandomDmgMultiplier: roll = Random() % 16."""
    percent = 100 - roll
    if damage != 0:
        damage *= percent
        damage //= 100
        if damage == 0:
            damage = 1
    return damage


def damage_stages(attacker: BattleMon, defender: BattleMon, move: int, *, crit: bool,
                  roll: int, badges: frozenset[int] = frozenset()) -> dict[str, int]:
    """gBattleMoveDamage after damagecalc, typecalc and adjustnormaldamage, and
    the move result flags, for one hit (dmgMultiplier 1; no Charge, no Helping Hand)."""
    after_calc = base_damage(attacker, defender, move, crit=crit, badges=badges) * (2 if crit else 1)
    after_type, flags = type_calc(after_calc, attacker, defender, move)
    final = apply_random_multiplier(after_type, roll)
    return {"damagecalc": after_calc, "typecalc": after_type, "final": final, "flags": flags}


def damage(attacker: Mon, defender: Mon, move: int, *, crit: bool, roll: int,
           attacker_side: int = 0, badges: frozenset[int] = frozenset()) -> int:
    """HP the defender loses from one hit, before the HP floor: Cmd_damagecalc,
    Cmd_typecalc and Cmd_adjustnormaldamage with neutral stat stages. `roll` is
    Random() % 16 as the game draws it (0 = full damage, 15 = 85%)."""
    if not 0 <= roll <= 15:
        raise ValueError("roll is Random() % 16")
    stages = damage_stages(BattleMon(attacker, attacker_side), BattleMon(defender, 1 - attacker_side),
                           move, crit=crit, roll=roll, badges=badges)
    if stages["flags"] & MOVE_RESULT_DOESNT_AFFECT_FOE:
        return 0
    return stages["final"]
