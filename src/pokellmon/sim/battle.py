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

import functools
import math
import os
from dataclasses import dataclass, field

from ..data import (ABILITY_NAMES, EVOLUTIONS, EXPERIENCE_TABLES,
                    HELD_OUT_SPECIES, ITEMS, LEARNSETS, MOVES, SPECIES,
                    TYPE_EFFECTIVENESS, TYPE_IDS)
from ..battle_ai_scripts import AI_SCRIPT, AI_SCRIPT_ENTRIES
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
STATUS1_TOXIC_COUNTER = 0xF << 8
STATUS1_PSN_ANY = STATUS1_POISON | STATUS1_TOXIC_POISON
STATUS1_ANY = (STATUS1_SLEEP | STATUS1_POISON | STATUS1_BURN | STATUS1_FREEZE
               | STATUS1_PARALYSIS | STATUS1_TOXIC_POISON)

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


# sText_GotAwaySafely starts with {PLAY_SE SE_FLEE}; read_state's text shows
# the control code's bytes as "ŒÙ " (measured on the emulator, both after RUN
# and after NO to "Use next POKéMON?").
GOT_AWAY = "ŒÙ Got away safely!\\p"


# ---------------------------------------------------------------------------
# Mons and stats (pokemon.c)
# ---------------------------------------------------------------------------

@dataclass
class Mon:
    """A party mon. It has no Pokérus field: a Mon is assumed never to have
    had Pokérus (see mon_gain_evs)."""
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

    @functools.cached_property
    def ability(self) -> int:
        """CreateBoxMon sets abilityNum = personality & 1 only when the species
        has a second ability; GetAbilityBySpecies falls back to slot 0.
        Cached: species and personality never change on a Mon."""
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
    return dict(_calc_stats_cached(species, level, tuple(ivs), tuple(evs),
                                   personality))


@functools.cache
def _calc_stats_cached(species: int, level: int, ivs: tuple, evs: tuple,
                       personality: int) -> dict[str, int]:
    return _calc_stats(species, level, ivs, evs, personality)


def _calc_stats(species: int, level: int, ivs, evs, personality: int) -> dict[str, int]:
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
SPECIES_DITTO = next(key for key, value in SPECIES.items() if value["name"] == "DITTO")
SPECIES_CUBONE = next(key for key, value in SPECIES.items() if value["name"] == "CUBONE")
SPECIES_MAROWAK = next(key for key, value in SPECIES.items() if value["name"] == "MAROWAK")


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
    """gBattleMons[battler]: a copy of the party mon plus battle-only fields.
    `status1` is the battle copy of the status (CopyPlayerPartyMonToBattleData
    reads the party's); the party mon's `status` changes only where the game
    emits REQUEST_STATUS_BATTLE (Battle._emit_status), so the toxic counter,
    which DoBattlerEndTurnEffects raises without an emit, stays in battle."""
    mon: Mon
    side: int                       # 0 player, 1 opponent
    stages: list[int] = field(default_factory=lambda: [DEFAULT_STAT_STAGE] * 8)
    status2: int = 0
    ability_override: int | None = None  # gBattleMons[].ability when it differs from the species'
    status1: int | None = None      # None: taken from the party mon
    # Battle bookkeeping (gHitMarker faint bits, gBattleStruct->givenExpMons).
    fainted_shown: bool = False
    exp_given: bool = False
    faint_handled: bool = False
    # gBattleResources->flags->flags[battler] & RESOURCE_FLAG_FLASH_FIRE: set
    # by absorbing a Fire move, cleared on switch-in (a new BattleMon) and faint.
    flash_fire: bool = False

    def __post_init__(self) -> None:
        if self.status1 is None:
            self.status1 = self.mon.status

    @functools.cached_property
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
                badges: frozenset[int] = frozenset(), side_status: int = 0,
                mud_sport: bool = False, water_sport: bool = False) -> int:
    """pokemon.c CalculateBaseDamage (2385-2649) for a single battle with no
    weather (its sources are refused). `badges` are the player's badge numbers
    (1-8); boosts apply on the player's side only. Held items use the effects
    in ITEM_HOLD_EFFECTS (an unsupported item is refused). `mud_sport` /
    `water_sport`: a battler on the field has STATUS3_MUDSPORT/WATERSPORT."""
    info = MOVES[move]
    power = info["power"]
    type_id = info["type_id"]
    a, d = attacker.mon, defender.mon
    attack = a.stats["atk"]
    defense = d.stats["def"]
    sp_attack = a.stats["spa"]
    sp_defense = d.stats["spd"]
    atk_hold, atk_param = hold_effect(a.held_item)
    def_hold, _def_param = hold_effect(d.held_item)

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
    for hold, type_name in HOLD_EFFECT_TO_TYPE:
        if atk_hold == hold and type_id == TYPE_IDS[type_name]:
            if is_type_physical(type_id):
                attack = (attack * (atk_param + 100) // 100) & 0xFFFF
            else:
                sp_attack = (sp_attack * (atk_param + 100) // 100) & 0xFFFF
            break
    if def_hold == "METAL_POWDER" and d.species == SPECIES_DITTO:
        defense = (defense * 2) & 0xFFFF
    if atk_hold == "THICK_CLUB" and a.species in (SPECIES_CUBONE, SPECIES_MAROWAK):
        attack = (attack * 2) & 0xFFFF
    if defender.ability == ABILITY["THICK_FAT"] and type_id in (TYPE_IDS["FIRE"], TYPE_IDS["ICE"]):
        sp_attack //= 2
    if attacker.ability == ABILITY["HUSTLE"]:
        attack = (150 * attack // 100) & 0xFFFF
    field_abilities = {attacker.ability, defender.ability}
    if attacker.ability == ABILITY["PLUS"] and ABILITY["MINUS"] in field_abilities:
        sp_attack = (150 * sp_attack // 100) & 0xFFFF
    if attacker.ability == ABILITY["MINUS"] and ABILITY["PLUS"] in field_abilities:
        sp_attack = (150 * sp_attack // 100) & 0xFFFF
    if attacker.ability == ABILITY["GUTS"] and attacker.status1:
        attack = (150 * attack // 100) & 0xFFFF
    if defender.ability == ABILITY["MARVEL_SCALE"] and defender.status1:
        defense = (150 * defense // 100) & 0xFFFF
    if type_id == TYPE_IDS["ELECTRIC"] and mud_sport:
        power //= 2  # ABILITYEFFECT_FIELD_SPORT: STATUS3_MUDSPORT on any battler
    if type_id == TYPE_IDS["FIRE"] and water_sport:
        power //= 2  # STATUS3_WATERSPORT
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
        if attacker.status1 & STATUS1_BURN and attacker.ability != ABILITY["GUTS"]:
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
        if attacker.flash_fire and type_id == TYPE_IDS["FIRE"]:
            damage = (15 * damage) // 10  # gBattleResources flags RESOURCE_FLAG_FLASH_FIRE
    return damage + 2


@functools.cache
def type_effect_steps(move_type: int, defender_types: tuple[int, int],
                      foresight: bool = False) -> tuple[int, ...]:
    """The multipliers Cmd_typecalc applies, in table order
    (battle_script_commands.c:1300-1320). Pure over static data, cached."""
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
    return tuple(steps)


# gMoveResultFlags bits (include/constants/battle.h).
MOVE_RESULT_MISSED = 1 << 0
MOVE_RESULT_SUPER_EFFECTIVE = 1 << 1
MOVE_RESULT_NOT_VERY_EFFECTIVE = 1 << 2
MOVE_RESULT_DOESNT_AFFECT_FOE = 1 << 3
MOVE_RESULT_FAILED = 1 << 5
MOVE_RESULT_FOE_HUNG_ON = 1 << 7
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
                  roll: int, badges: frozenset[int] = frozenset(),
                  mud_sport: bool = False, water_sport: bool = False) -> dict[str, int]:
    """gBattleMoveDamage after damagecalc, typecalc and adjustnormaldamage, and
    the move result flags, for one hit (dmgMultiplier 1; no Charge, no Helping Hand)."""
    after_calc = base_damage(attacker, defender, move, crit=crit, badges=badges,
                             mud_sport=mud_sport, water_sport=water_sport) * (2 if crit else 1)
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


# ===========================================================================
# A3: wild battles (battle_main.c turn loop, battle_script_commands.c)
# ===========================================================================
#
# The battle is a Python generator that runs the game's turn loop and stops
# (yields) wherever the real game waits for the player: action selection, the
# party screen after a faint, "Use next POKéMON?", a move to forget. Every
# Random() the battle logic draws comes from `rng` in the game's order (the
# draws VBlank makes every frame are not modelled: docs/design/sim-fidelity-
# ledger.md). Anything outside the ported set raises `Refused` before the
# battle starts, never mid-battle with a guess.

STATUS2_FLINCHED = 1 << 3
STATUS2_DEFENSE_CURL = 1 << 30

# include/constants/battle.h MOVE_EFFECT_*.
(MOVE_EFFECT_SLEEP, MOVE_EFFECT_POISON, MOVE_EFFECT_BURN, MOVE_EFFECT_FREEZE,
 MOVE_EFFECT_PARALYSIS, MOVE_EFFECT_TOXIC) = range(1, 7)
PRIMARY_STATUS_MOVE_EFFECT = MOVE_EFFECT_TOXIC
MOVE_EFFECT_CONFUSION = 7
MOVE_EFFECT_FLINCH = 8
# battle_script_commands.c sStatusFlagsForMoveEffects (the status1 entries).
STATUS1_FOR_MOVE_EFFECT = {
    MOVE_EFFECT_SLEEP: STATUS1_SLEEP, MOVE_EFFECT_POISON: STATUS1_POISON,
    MOVE_EFFECT_BURN: STATUS1_BURN, MOVE_EFFECT_FREEZE: STATUS1_FREEZE,
    MOVE_EFFECT_PARALYSIS: STATUS1_PARALYSIS, MOVE_EFFECT_TOXIC: STATUS1_TOXIC_POISON,
}
MOVE_EFFECT_RECOIL_25 = 14
MOVE_EFFECT_ATK_PLUS_1 = 15
MOVE_EFFECT_ATK_MINUS_1 = 22
MOVE_EFFECT_AFFECTS_USER = 1 << 6
FLAG_MAKES_CONTACT = 1 << 0  # include/constants/battle_move_effects.h gBattleMoves flags
MOVE_EFFECT_CERTAIN = 1 << 7
STAT_FROM_MOVE_EFFECT = {MOVE_EFFECT_ATK_PLUS_1 + i: (STAT_ATK + i, 1) for i in range(7)}
STAT_FROM_MOVE_EFFECT.update({MOVE_EFFECT_ATK_MINUS_1 + i: (STAT_ATK + i, -1) for i in range(7)})

# data/battle_scripts_1.s gBattleScriptsForMoveEffects, for the effects that are
# ported. ("hit", move effect byte) is BattleScript_EffectHit with
# `setmoveeffect`; ("stat", stat, change) is BattleScript_EffectStatUp/Down with
# `setstatchanger`. EFFECT_GUST is a plain hit while nothing can be in the air
# (Fly and Bounce are not ported); EFFECT_DEFENSE_CURL sets a bit only Rollout
# reads (not ported).
PORTED_EFFECTS: dict[str, tuple] = {
    "EFFECT_HIT": ("hit", 0),
    "EFFECT_HIGH_CRITICAL": ("hit", 0),
    "EFFECT_QUICK_ATTACK": ("hit", 0),
    "EFFECT_GUST": ("hit", 0),
    "EFFECT_RECOIL_STRUGGLE": ("hit", MOVE_EFFECT_RECOIL_25 | MOVE_EFFECT_AFFECTS_USER | MOVE_EFFECT_CERTAIN),
    "EFFECT_ATTACK_DOWN_HIT": ("hit", MOVE_EFFECT_ATK_MINUS_1),
    "EFFECT_DEFENSE_DOWN_HIT": ("hit", MOVE_EFFECT_ATK_MINUS_1 + 1),
    "EFFECT_SPEED_DOWN_HIT": ("hit", MOVE_EFFECT_ATK_MINUS_1 + 2),
    "EFFECT_SPECIAL_ATTACK_DOWN_HIT": ("hit", MOVE_EFFECT_ATK_MINUS_1 + 3),
    "EFFECT_SPECIAL_DEFENSE_DOWN_HIT": ("hit", MOVE_EFFECT_ATK_MINUS_1 + 4),
    "EFFECT_ACCURACY_DOWN_HIT": ("hit", MOVE_EFFECT_ATK_MINUS_1 + 5),
    "EFFECT_ATTACK_UP_HIT": ("hit", MOVE_EFFECT_ATK_PLUS_1 | MOVE_EFFECT_AFFECTS_USER),
    "EFFECT_DEFENSE_UP_HIT": ("hit", (MOVE_EFFECT_ATK_PLUS_1 + 1) | MOVE_EFFECT_AFFECTS_USER),
    "EFFECT_ATTACK_UP": ("stat", STAT_ATK, 1),
    "EFFECT_DEFENSE_UP": ("stat", STAT_DEF, 1),
    "EFFECT_SPECIAL_ATTACK_UP": ("stat", STAT_SPATK, 1),
    "EFFECT_EVASION_UP": ("stat", STAT_EVASION, 1),
    "EFFECT_ATTACK_UP_2": ("stat", STAT_ATK, 2),
    "EFFECT_DEFENSE_UP_2": ("stat", STAT_DEF, 2),
    "EFFECT_SPEED_UP_2": ("stat", STAT_SPEED, 2),
    "EFFECT_SPECIAL_ATTACK_UP_2": ("stat", STAT_SPATK, 2),
    "EFFECT_SPECIAL_DEFENSE_UP_2": ("stat", STAT_SPDEF, 2),
    "EFFECT_DEFENSE_CURL": ("stat", STAT_DEF, 1),
    "EFFECT_ATTACK_DOWN": ("stat", STAT_ATK, -1),
    "EFFECT_DEFENSE_DOWN": ("stat", STAT_DEF, -1),
    "EFFECT_SPEED_DOWN": ("stat", STAT_SPEED, -1),
    "EFFECT_ACCURACY_DOWN": ("stat", STAT_ACC, -1),
    "EFFECT_EVASION_DOWN": ("stat", STAT_EVASION, -1),
    "EFFECT_ATTACK_DOWN_2": ("stat", STAT_ATK, -2),
    "EFFECT_DEFENSE_DOWN_2": ("stat", STAT_DEF, -2),
    "EFFECT_SPEED_DOWN_2": ("stat", STAT_SPEED, -2),
    "EFFECT_SPECIAL_DEFENSE_DOWN_2": ("stat", STAT_SPDEF, -2),
    # A5: status. BattleScript_Effect{Poison,Burn,Freeze,Paralyze}Hit are
    # EffectHit with `setmoveeffect`; ("status", byte) are BattleScript_Effect
    # {Sleep,Poison,Toxic,Paralyze} (Battle._effect_status).
    "EFFECT_POISON_HIT": ("hit", MOVE_EFFECT_POISON),
    "EFFECT_BURN_HIT": ("hit", MOVE_EFFECT_BURN),
    "EFFECT_FREEZE_HIT": ("hit", MOVE_EFFECT_FREEZE),
    "EFFECT_PARALYZE_HIT": ("hit", MOVE_EFFECT_PARALYSIS),
    "EFFECT_SLEEP": ("status", MOVE_EFFECT_SLEEP),
    "EFFECT_POISON": ("status", MOVE_EFFECT_POISON),
    "EFFECT_TOXIC": ("status", MOVE_EFFECT_TOXIC),
    "EFFECT_PARALYZE": ("status", MOVE_EFFECT_PARALYSIS),
    # A5: volatile effects. BattleScript_EffectFlinchMinimizeHit doubles the
    # damage only against a Minimized target (Minimize is not ported, so it
    # is BattleScript_EffectFlinchHit).
    "EFFECT_FLINCH_HIT": ("hit", MOVE_EFFECT_FLINCH),
    "EFFECT_FLINCH_MINIMIZE_HIT": ("hit", MOVE_EFFECT_FLINCH),
    "EFFECT_FOCUS_ENERGY": ("focus_energy",),
    "EFFECT_ABSORB": ("absorb",),
    "EFFECT_FORESIGHT": ("foresight",),
    "EFFECT_MULTI_HIT": ("multi_hit",),
    "EFFECT_MUD_SPORT": ("sport", "mud"),
    "EFFECT_WATER_SPORT": ("sport", "water"),
}

# Abilities whose battle effects are ported, or which cannot act given what is
# ported (weather, items, OHKO moves, recoil moves other than
# Struggle and confusion cannot arise; status, flinching and the status contact
# abilities are ported, A5).
# Anything else is refused when a battle is built.
PORTED_ABILITIES = frozenset(ABILITY[name] for name in (
    "NONE", "KEEN_EYE", "HYPER_CUTTER", "CLEAR_BODY", "WHITE_SMOKE", "SHIELD_DUST",
    "RUN_AWAY", "OVERGROW", "BLAZE", "TORRENT", "SWARM", "THICK_FAT", "HUGE_POWER",
    "PURE_POWER", "HUSTLE", "COMPOUND_EYES", "BATTLE_ARMOR", "SHELL_ARMOR",
    "STURDY", "ROCK_HEAD", "INNER_FOCUS", "VITAL_SPIRIT", "INSOMNIA", "EARLY_BIRD",
    "CHLOROPHYLL", "SWIFT_SWIM", "SAND_VEIL", "OWN_TEMPO", "OBLIVIOUS", "LIMBER",
    "IMMUNITY", "MAGMA_ARMOR", "WATER_VEIL", "SUCTION_CUPS", "STICKY_HOLD", "DAMP",
    "ILLUMINATE", "GUTS", "MARVEL_SCALE", "SHED_SKIN", "NATURAL_CURE", "LIQUID_OOZE",
    "RAIN_DISH", "STENCH", "AIR_LOCK", "CLOUD_NINE", "PLUS", "MINUS", "SYNCHRONIZE",
    "SERENE_GRACE", "PICKUP",
    "STATIC", "POISON_POINT", "FLAME_BODY", "EFFECT_SPORE",  # A5: _on_damage_effect
    # A5: Lightning Rod only redirects in a double battle (battle_main.c
    # HandleAction_UseMove, battle_util.c GetMoveTarget): inert in singles.
    "LIGHTNING_ROD",
    # A6: Flash Fire absorbs a Fire move and boosts later Fire moves.
    "FLASH_FIRE",
))
# Pickup acts after a won wild battle for the player's party (Cmd_pickup draws
# Random()); not ported, so a player mon with it is refused.
PLAYER_REFUSED_ABILITIES = frozenset({ABILITY["PICKUP"]})

# Battle-usable HP items (src/data/items.json + item_effects: HP restored, 255 = full).
HP_ITEMS = {"POTION": 20, "SUPER POTION": 50, "HYPER POTION": 200, "MAX POTION": 255,
            "FRESH WATER": 50, "SODA POP": 60, "LEMONADE": 80, "MOOMOO MILK": 100}
ITEM_ID = {name: key for key, name in ITEMS.items()}
ITEM_NONE = 0


def catch_enabled() -> bool:
    """Whether the ported catching behaviour is switched on. Off by default:
    with POKELLMON_SIM_CATCH unset the simulator, worldgen and tools behave
    exactly as before the catching port (existing data stays valid)."""
    return os.environ.get("POKELLMON_SIM_CATCH") == "1"

# Poke Balls the simulator can throw (pret include/constants/items.h ids;
# battle_script_commands.c sBallCatchBonuses, the multiplier x10). Only the
# balls whose multiplier is a constant of the table are here: the Master
# Ball reads sBallCatchBonuses[-1] (out of bounds) and the other balls'
# multipliers depend on context (map type, dex flags, turn count), so they
# are refused. The names are the game's, with the ASCII E for é so a tool
# call's upper-cased argument matches.
BALL_CATCH_BONUSES = {4: 10, 3: 15, 2: 20}  # POKE, GREAT, ULTRA
BALL_NAMES = {4: "POKE BALL", 3: "GREAT BALL", 2: "ULTRA BALL"}
BALL_IDS = {name: item for item, name in BALL_NAMES.items()}
BALL_3_SHAKES_SUCCESS = 4
# battle_message.c gBallEscapeStringIds -> the four escape texts.
BALL_ESCAPE_TEXTS = ("Oh, no!\nThe POKéMON broke free!",
                     "Aww!\nIt appeared to be caught!",
                     "Aargh!\nAlmost had it!",
                     "Shoot!\nIt was so close, too!")
# sText_GotchaPkmnCaught's control codes after "was caught!"
# ({WAIT_SE}{PLAY_BGM MUS_CAUGHT}) as read_state decodes them (measured).
CAUGHT_TEXT_CODES = "\nこ\nÎぢÀ"
# pokemon_system.h / pokemon_storage_system.h: TOTAL_BOXES_COUNT 14,
# IN_BOX_ROWS 5 x IN_BOX_COLUMNS 6 = IN_BOX_COUNT 30.
PC_BOX_COUNT = 14
PC_BOX_SLOTS = 30


def box_name(box: int) -> str:
    """pokemon_storage_system_menu.c ResetPokemonStorageSystem: the box's name
    is gText_Box ("BOX") followed by its 1-based decimal number."""
    return f"BOX{box + 1}"


def pc_transfer_message(nickname: str, box: int, *, bills: bool,
                        old_box: int | None = None) -> str:
    """data/text/pc_transfer.inc Text_MonSentToBoxInSomeonesPC /
    Text_MonSentToBoxInBillsPC (and their BoxFull variants), chosen by
    Cmd_givecaughtmon's gCaughtMonStringIds and FLAG_SYS_NOT_SOMEONES_PC."""
    pc_name = "BILL'S PC" if bills else "Someone's PC"
    if old_box is not None:
        return (f"BOX “{box_name(old_box)}” on\n"
                f"{pc_name} was full.\\p"
                f"{nickname} was transferred to\n"
                f"BOX “{box_name(box)}.”")
    return (f"{nickname} was transferred to\n"
            f"{pc_name}.\\p"
            f"It was placed in \nBOX “{box_name(box)}.”")


def register_caught_species(species: int, dex_caught: set,
                            dex_seen: set) -> bool:
    """battle_script_commands.c Cmd_trysetcaughtmondexflags: if the caught
    flag was not set, print sText_PkmnDataAddedToDex and run displaydexinfo
    (DexScreen_RegisterMonToPokedex sets seen and caught); both flags then
    hold the species. Returns True when the species was newly registered
    (the "data was added" line is printed). The dex entry screen itself is
    skipped, as this port has always done."""
    new_caught = species not in dex_caught
    dex_caught.add(species)
    dex_seen.add(species)
    return new_caught


def send_mon_to_pc(mon: Mon, pc: list):
    """pokemon.c SendMonToPC: SetPCBoxToSendMon(VarGet(VAR_PC_BOX_TO_SEND_MON)),
    scan boxes from StorageGetCurrentBox() (box 0) round for the first empty
    slot (IN_BOX_COUNT 30 each), MonRestorePP(mon) -> BoxMonRestorePP restores
    the box copy's PP to CalculatePPWithBonus, store the box mon. ``pc`` is
    the world's flat list of boxed mons, slots filled in scan order. Returns
    (box number, True if the previous box was full) or None when all
    TOTAL_BOXES_COUNT boxes are full (MON_CANT_GIVE)."""
    if len(pc) >= PC_BOX_COUNT * PC_BOX_SLOTS:
        return None
    box = len(pc) // PC_BOX_SLOTS
    previous_full = len(pc) > 0 and len(pc) % PC_BOX_SLOTS == 0
    for slot in range(len(mon.moves)):
        if mon.moves[slot]:
            mon.pp[slot] = max_pp(mon, slot)
    pc.append(mon)
    return box, previous_full


def give_caught_mon(caught: Mon, party: list, pc: list, *,
                    bills: bool = False):
    """battle_script_commands.c Cmd_givecaughtmon -> pokemon.c
    GiveMonToPlayer then SendMonToPC. GiveMonToPlayer writes the player's
    OT name/gender/id and copies the enemy party mon into the first free
    party slot when fewer than PARTY_SIZE mons are in the party; otherwise
    SendMonToPC boxes it. The caught mon keeps its current HP, status,
    stats, level, moves and PP (the battle's REQUEST_HP_BATTLE /
    REQUEST_STATUS_BATTLE writes and Cmd_givecaughtmon's copy of
    gEnemyParty). Returns the gCaughtMonStringIds line when sent to the PC
    (BattleScript_SuccessBallThrow prints it when the party was full), else
    None."""
    caught.is_player_ot = True
    if len(party) < PARTY_SIZE:
        party.append(caught)
        return None
    placed = send_mon_to_pc(caught, pc)
    if placed is None:
        raise Refused("a caught mon with every PC box full (MON_CANT_GIVE) "
                      "is not ported")
    box, previous_full = placed
    return pc_transfer_message(caught.name, box, bills=bills,
                               old_box=box - 1 if previous_full else None)


def sqrt32(value: int) -> int:
    """The GBA BIOS Sqrt (SWI 0x08, integer square root): floor(sqrt(value))."""
    return math.isqrt(value)


def catch_odds(catch_rate: int, ball_multiplier: int, max_hp: int, hp: int,
               status1: int) -> int:
    """battle_script_commands.c Cmd_handleballthrow's `odds` (u32, truncating
    at each step): (catchRate * ballMultiplier / 10) * (maxHP * 3 - hp * 2)
    / (3 * maxHP), x2 for sleep or freeze, x15/10 for poison, burn, paralysis
    or toxic."""
    odds = ((catch_rate * ball_multiplier // 10)
            * (max_hp * 3 - hp * 2) // (3 * max_hp))
    if status1 & (STATUS1_SLEEP | STATUS1_FREEZE):
        odds *= 2
    if status1 & (STATUS1_POISON | STATUS1_BURN | STATUS1_PARALYSIS
                  | STATUS1_TOXIC_POISON):
        odds = odds * 15 // 10
    return odds


def shake_threshold(odds: int) -> int:
    """The per-shake threshold: 1048560 / Sqrt(Sqrt(16711680 / odds))."""
    return 1048560 // sqrt32(sqrt32(16711680 // odds))


def ball_shakes(odds: int, rng) -> int:
    """Cmd_handleballthrow's shake loop: 4 (caught) at once when odds > 254;
    else up to four Random() draws, each under the threshold counting a
    shake."""
    if odds > 254:
        return BALL_3_SHAKES_SUCCESS
    threshold = shake_threshold(odds)
    shakes = 0
    while shakes < BALL_3_SHAKES_SUCCESS and rng.next() < threshold:
        shakes += 1
    return shakes


def catch_probability(catch_rate: int, ball_multiplier: int, max_hp: int,
                      hp: int, status1: int) -> float:
    """Exact probability that ``_throw_ball`` catches this mon with this ball:
    the ported odds and shake threshold from Cmd_handleballthrow. One shake
    succeeds with probability threshold / 65536 (Random() returns 16 bits),
    four independent shakes catch; odds > 254 catches outright, odds 0 never
    catches (the labeller refuses a throw it cannot make; _throw_ball itself
    refuses odds 0)."""
    odds = catch_odds(catch_rate, ball_multiplier, max_hp, hp, status1)
    if odds <= 0:
        return 0.0
    if odds > 254:
        return 1.0
    return (shake_threshold(odds) / 65536.0) ** 4

# Held-item battle effects. pret src/data/items.h gItems holdEffect/holdEffectParam
# for every item a battle here can see: the wild held items of worldgen's
# LAND_SPECIES (SetWildMonHeldItem). An item not listed is refused when a
# battle mon holds it, so only items whose effects are ported appear. The
# effect names are pret's HOLD_EFFECT_* without the prefix.
ITEM_HOLD_EFFECTS: dict[str, tuple[str, int]] = {
    "ORAN BERRY": ("RESTORE_HP", 10), "SITRUS BERRY": ("RESTORE_HP", 30),
    "BERRY JUICE": ("RESTORE_HP", 20), "RAWST BERRY": ("CURE_BRN", 0),
    "ASPEAR BERRY": ("CURE_FRZ", 0),
    "SHARP BEAK": ("FLYING_POWER", 10), "TWISTEDSPOON": ("PSYCHIC_POWER", 10),
    "MAGNET": ("ELECTRIC_POWER", 10), "SILVERPOWDER": ("BUG_POWER", 10),
    "POISON BARB": ("POISON_POWER", 10), "NEVERMELTICE": ("ICE_POWER", 10),
    "SPELL TAG": ("GHOST_POWER", 10), "HARD STONE": ("ROCK_POWER", 10),
    "THICK CLUB": ("THICK_CLUB", 0), "METAL POWDER": ("METAL_POWDER", 0),
    "FOCUS BAND": ("FOCUS_BAND", 10), "LUCKY EGG": ("LUCKY_EGG", 0),
    "MOON STONE": ("NONE", 0), "TINYMUSHROOM": ("NONE", 0), "BIG MUSHROOM": ("NONE", 0),
    "NUGGET": ("NONE", 0),
}
# pokemon.c sHoldEffectToType: the type each power-boosting hold effect raises.
HOLD_EFFECT_TO_TYPE = (
    ("BUG_POWER", "BUG"), ("STEEL_POWER", "STEEL"), ("GROUND_POWER", "GROUND"),
    ("ROCK_POWER", "ROCK"), ("GRASS_POWER", "GRASS"), ("DARK_POWER", "DARK"),
    ("FIGHTING_POWER", "FIGHTING"), ("ELECTRIC_POWER", "ELECTRIC"),
    ("WATER_POWER", "WATER"), ("FLYING_POWER", "FLYING"), ("POISON_POWER", "POISON"),
    ("ICE_POWER", "ICE"), ("GHOST_POWER", "GHOST"), ("PSYCHIC_POWER", "PSYCHIC"),
    ("FIRE_POWER", "FIRE"), ("DRAGON_POWER", "DRAGON"), ("NORMAL_POWER", "NORMAL"),
)


@functools.cache
def hold_effect(item: int) -> tuple[str, int]:
    """(hold effect, parameter) of an item in battle (ItemId_GetHoldEffect)."""
    if item == ITEM_NONE:
        return ("NONE", 0)
    effect = ITEM_HOLD_EFFECTS.get(ITEMS.get(item, ""))
    if effect is None:
        raise Refused(f"held item {item} ({ITEMS.get(item, '?')}) is not ported")
    return effect


def held_item_supported(item: int) -> bool:
    """Whether a battle mon may hold this item: its effect is ported (or none)."""
    return item == ITEM_NONE or ITEMS.get(item) in ITEM_HOLD_EFFECTS

STAT_NAMES = ("HP", "ATTACK", "DEFENSE", "SPEED", "SP. ATK", "SP. DEF", "accuracy", "evasiveness")


# src/data/text/abilities.h gAbilityNames where it is not the constant's name
# with spaces.
_ABILITY_TEXT = {ABILITY["NONE"]: "-------", ABILITY["COMPOUND_EYES"]: "COMPOUNDEYES",
                 ABILITY["LIGHTNING_ROD"]: "LIGHTNINGROD"}


def _ability_text(ability: int) -> str:
    """gAbilityNames[ability] (B_*_ABILITY in battle text)."""
    return _ABILITY_TEXT.get(ability, ABILITY_NAMES[ability].replace("_", " "))


def _effect_of(move: int) -> str:
    """The move's effect, with Struggle's (EFFECT_RECOIL) told apart: only
    Struggle's recoil is ported."""
    effect = MOVES[move]["effect"]
    if move == MOVE_STRUGGLE:
        return "EFFECT_RECOIL_STRUGGLE"
    return effect


def learnable_moves() -> frozenset[int]:
    """Moves whose effects are ported: the only moves a simulated mon may know."""
    return frozenset(move for move in MOVES if move != MOVE_STRUGGLE
                     and _effect_of(move) in PORTED_EFFECTS)


def level_up_moves(species: int, level: int) -> list[int]:
    """pokemon.c GiveBoxMonInitialMoveset: walk the learnset in table order up
    to `level`; a fifth move drops slot 0 (DeleteFirstMoveAndGiveMoveToBoxMon);
    a move already known is skipped."""
    moves: list[int] = []
    for learn_level, move in LEARNSETS[species]:
        if learn_level > level:
            break
        if move in moves:
            continue
        if len(moves) == 4:
            moves.pop(0)
        moves.append(move)
    return moves


def species_supported(species: int, max_level: int, *, player: bool = False) -> bool:
    """Whether a mon of this species up to `max_level` stays inside the ported
    set: its abilities and every move it can learn by level-up on the way.
    (Evolution is not ported, so the species stays as it is.)"""
    if species in HELD_OUT_SPECIES:
        return False
    abilities = {a for a in SPECIES[species]["abilities"] if a} or {0}
    allowed = PORTED_ABILITIES - (PLAYER_REFUSED_ABILITIES if player else frozenset())
    if not abilities <= allowed:
        return False
    learnable = learnable_moves()
    return all(move in learnable for lv, move in LEARNSETS[species] if lv <= max_level)


# GetEvolutionTargetSpecies(EVO_MODE_NORMAL)'s level methods (evolution_target).
LEVEL_EVOLUTIONS = ("LEVEL", "LEVEL_NINJASK", "LEVEL_ATK_GT_DEF", "LEVEL_ATK_EQ_DEF",
                    "LEVEL_ATK_LT_DEF", "LEVEL_SILCOON", "LEVEL_CASCOON")
MAX_MON_MOVES = 4


def species_allowed(species: int, max_level: int, *, player: bool = False) -> bool:
    """Whether every property a mon of this species can show up to
    `max_level` is ported, so a world may generate it: species_supported (not
    held out, both abilities ported, every level-up move up to `max_level`
    ported) and every wild held item ported (pokemon.c SetWildMonHeldItem
    draws from the species' two held items; a trainer's or a gift's mon holds
    none, but one set serves wild and trainer mons; an item whose battle
    effect is not ported is refused at battle start). A player's mon (a start
    party or a gift) also levels up and evolves: no Pickup
    (PLAYER_REFUSED_ABILITIES), no evolution by `max_level` (evolution_target:
    a friendship method is refused at any level) and at most four distinct
    level-up moves by `max_level` (a fifth opens the forget-a-move prompt,
    which is refused). A name the ported charmap cannot write (NIDORAN♂,
    NIDORAN♀) is refused when a battle shows it (`_game_text`), so such a
    species is not generated."""
    if not species_supported(species, max_level, player=player):
        return False
    try:
        _game_text(SPECIES[species]["name"])
    except Refused:
        return False
    if not all(held_item_supported(item) for item in SPECIES[species]["held_items"]):
        return False
    if not player:
        return True
    for method, param, _target in EVOLUTIONS.get(species, ()):
        if method == "FRIENDSHIP" or method in LEVEL_EVOLUTIONS and param <= max_level:
            return False
    return len({move for lv, move in LEARNSETS[species] if lv <= max_level}) <= MAX_MON_MOVES


def make_wild(species: int, level: int, rng: Rng, *, allow_held_out: bool = False) -> Mon:
    """wild_encounter.c GenerateWildMon -> pokemon.c CreateMonWithNature and
    CreateBoxMon: nature = Random() % 25, then Random32() until the
    personality has that nature, then two Random() for the IVs (5 bits each:
    hp, atk, def from the first; spe, spa, spd from the second). Moves from
    GiveBoxMonInitialMoveset. Held-out species are refused unless asked for."""
    if species in HELD_OUT_SPECIES and not allow_held_out:
        raise Refused(f"species {species} ({SPECIES[species]['name']}) is held out")
    nature = rng.next() % NUM_NATURES
    while True:
        personality = rng.next32()
        if personality % NUM_NATURES == nature:
            break
    first = rng.next()
    second = rng.next()
    ivs = (first & 0x1F, (first >> 5) & 0x1F, (first >> 10) & 0x1F,
           second & 0x1F, (second >> 5) & 0x1F, (second >> 10) & 0x1F)
    evs = (0,) * 6
    stats = calc_stats(species, level, ivs, evs, personality)
    moves = level_up_moves(species, level)
    return Mon(species=species, level=level, personality=personality, ivs=ivs, evs=evs,
               moves=moves, pp=[MOVES[m]["pp"] for m in moves], hp=stats["max_hp"],
               stats=stats, exp=exp_for_level(species, level))


USE_RANDOM_IVS = 32
MAX_PER_STAT_IVS = 31
SHINY_ODDS = 8
# CreateNPCTrainerParty's starting personality (a single battle): more likely
# a male or a female mon, by the trainer's encounterMusic_gender.
TRAINER_PERSONALITY_MALE = 0x88
TRAINER_PERSONALITY_FEMALE = 0x78


def create_mon(species: int, level: int, rng: Rng, *, personality: int | None = None,
               fixed_iv: int = USE_RANDOM_IVS, trainer: bool = False) -> Mon:
    """pokemon.c CreateMon -> CreateBoxMon: personality Random32() unless
    fixed; the OT ID (the player's, or for a trainer's mon OT_ID_RANDOM_NO_SHINY:
    Random32() until the mon is not shiny); IVs all ``fixed_iv``, or two
    Random() (hp, atk, def; spe, spa, spd); the species name as nickname;
    GiveBoxMonInitialMoveset; CalculateMonStats (full HP). Used by
    ScriptGiveMon (CreateMon(species, level, USE_RANDOM_IVS, ...,
    OT_ID_PLAYER_ID)) and CreateNPCTrainerParty."""
    if personality is None:
        personality = rng.next32()
    if trainer:
        while True:
            ot_id = rng.next32()
            shiny = ((ot_id >> 16) ^ (ot_id & 0xFFFF) ^ (personality >> 16)
                     ^ (personality & 0xFFFF))
            if shiny >= SHINY_ODDS:
                break
    if fixed_iv < USE_RANDOM_IVS:
        ivs = (fixed_iv,) * 6
    else:
        first = rng.next()
        second = rng.next()
        ivs = (first & 0x1F, (first >> 5) & 0x1F, (first >> 10) & 0x1F,
               second & 0x1F, (second >> 5) & 0x1F, (second >> 10) & 0x1F)
    evs = (0,) * 6
    stats = calc_stats(species, level, ivs, evs, personality)
    moves = level_up_moves(species, level)
    return Mon(species=species, level=level, personality=personality, ivs=ivs, evs=evs,
               moves=moves, pp=[MOVES[m]["pp"] for m in moves], hp=stats["max_hp"],
               stats=stats, exp=exp_for_level(species, level), is_player_ot=not trainer)


def _game_text(text: str) -> list[int]:
    """The game's character codes of a name (charmap.txt: space, digits and
    letters, as state.CHARS reads them)."""
    from ..state import CHARS
    codes = {char: code for code, char in CHARS.items()}
    missing = sorted({char for char in text if char not in codes})
    if missing:
        raise Refused(f"name {text!r}: characters {missing} are not in the ported charmap")
    return [codes[char] for char in text]


def trainer_party(trainer_name: str, female: bool,
                  entries: tuple[tuple[int, int, int], ...], rng: Rng) -> list[Mon]:
    """battle_main.c CreateNPCTrainerParty for a single battle with partyFlags
    0 (TrainerMonNoItemDefaultMoves): ``entries`` are (species, level, iv). The
    name hash adds the trainer's name and the mon's species name once per mon
    and is never reset; personality = 0x88 (0x78 for F_TRAINER_FEMALE) +
    (hash << 8); every IV is iv * 31 / 255."""
    name_hash = 0
    party = []
    for species, level, iv in entries:
        name_hash = (name_hash + sum(_game_text(trainer_name))
                     + sum(_game_text(SPECIES[species]["name"]))) & 0xFFFFFFFF
        start = TRAINER_PERSONALITY_FEMALE if female else TRAINER_PERSONALITY_MALE
        personality = (start + (name_hash << 8)) & 0xFFFFFFFF
        party.append(create_mon(species, level, rng, personality=personality,
                                fixed_iv=iv * MAX_PER_STAT_IVS // 255, trainer=True))
    return party


def evolution_target(mon: Mon) -> int:
    """pokemon.c GetEvolutionTargetSpecies(EVO_MODE_NORMAL), as TryEvolvePokemon
    calls it after a won battle for each mon that levelled up: the last
    matching entry's species, or 0. No held items (no Everstone); beauty is
    0. Friendship is not ported, so a species that evolves by it is refused;
    the day and night methods never fire in FireRed (no RTC)."""
    target = 0
    upper = mon.personality >> 16
    for method, param, species in EVOLUTIONS.get(mon.species, ()):
        if method == "FRIENDSHIP":
            raise Refused(f"{mon.name}: friendship (EVO_FRIENDSHIP) is not ported")
        level_ok = param <= mon.level
        atk, defense = mon.stats["atk"], mon.stats["def"]
        if (method in ("LEVEL", "LEVEL_NINJASK") and level_ok
                or method == "LEVEL_ATK_GT_DEF" and level_ok and atk > defense
                or method == "LEVEL_ATK_EQ_DEF" and level_ok and atk == defense
                or method == "LEVEL_ATK_LT_DEF" and level_ok and atk < defense
                or method == "LEVEL_SILCOON" and level_ok and upper % 10 <= 4
                or method == "LEVEL_CASCOON" and level_ok and upper % 10 > 4
                or method == "BEAUTY" and param <= 0):
            target = species
    return target


def max_pp(mon: Mon, slot: int) -> int:
    """pokemon.c CalculatePPWithBonus."""
    base = MOVES[mon.moves[slot]]["pp"]
    return base + base * ((mon.pp_bonuses >> (2 * slot)) & 3) // 5


def check_supported(mon: Mon, *, player: bool, moves: bool = True) -> None:
    """Refuse a mon that needs anything not ported. ``moves`` False lets a
    battle that will never use them start with an unported move in the moveset
    (the move itself still refuses when used, ``_use_move``)."""
    if mon.species in HELD_OUT_SPECIES:
        raise Refused(f"{mon.name}: held-out species")
    hold_effect(mon.held_item)  # refuses an item whose battle effect is not ported
    if not mon.is_player_ot and player:
        raise Refused(f"{mon.name}: traded mons (obedience, boosted exp) are not ported")
    allowed = PORTED_ABILITIES - (PLAYER_REFUSED_ABILITIES if player else frozenset())
    if mon.ability not in allowed:
        raise Refused(f"{mon.name}: ability {ABILITY_NAMES[mon.ability]} is not ported")
    for move in mon.moves:
        if move not in learnable_moves() and moves:
            raise Refused(f"{mon.name}: move {MOVES[move]['name']} ({MOVES[move]['effect']}) is not ported")
    if player:
        for lv, move in LEARNSETS[mon.species]:
            if lv > mon.level and move not in learnable_moves():
                # Not refused yet: refused at the level-up that would teach it.
                break


class Battle:
    """A single battle, player battler 0 against opponent battler 1.

    `choices()` lists what the player may do now; `act(choice)` runs the game
    until it next waits for the player and returns the text shown on the way.
    Choice strings: "fight:<slot>", "fight:struggle", "item:<NAME>" (on the
    active mon) or "item:<NAME>:<party index>", "switch:<party index>", "run",
    "learn:<slot to forget>" / "learn:no", and "keep" / "switch:<index>" for a
    SHIFT question. Party indexes are positions in `player` (the list given).
    """

    trainer = False

    play_on = False  # SimGame.play_on

    def __init__(self, player: list[Mon], enemy_party: list[Mon], bag: dict[int, int], rng,
                 *, badges: frozenset[int] = frozenset(), player_name: str = "RED",
                 resume: bool = False, run_tries: int = 0,
                 enemy_choice: int | str | None = None,
                 allow_unported_moves: bool = False,
                 dex_caught: frozenset[int] = frozenset(),
                 dex_seen: frozenset[int] = frozenset(),
                 pc: list | None = None,
                 not_someones_pc: bool = False) -> None:
        if resume and enemy_choice is None:
            raise ValueError("resume needs enemy_choice: the move slot the opponent already "
                             "chose (gBattleStruct->chosenMovePositions[1]) or 'struggle'")
        if not player or not enemy_party:
            raise ValueError("both sides need a mon")
        for mon in player:
            check_supported(mon, player=True, moves=not allow_unported_moves)
        for mon in enemy_party:
            check_supported(mon, player=False, moves=not allow_unported_moves)
        if resume and any(mon.status & STATUS1_TOXIC_POISON for mon in (player[0], enemy_party[0])):
            # gBattleMons[].status1 holds the toxic counter, the party copy does not.
            raise Refused("resuming a battle with a badly poisoned battler is not ported")
        self.party = player
        self.enemy_party = enemy_party
        self.bag = bag
        self.rng = rng
        self.badges = frozenset(badges)
        self.player_name = player_name
        # Species the Pokedex has caught and seen (SaveBlock2's dex flags).
        # A catch of a new species registers both flags and skips the dex
        # entry screen; the game layer owns the flags and syncs them back.
        self.dex_caught = set(dex_caught)
        self.dex_seen = set(dex_seen) | set(dex_caught)
        # The world's PC boxes (a flat list, see send_mon_to_pc) and whether
        # FLAG_SYS_NOT_SOMEONES_PC is set (BILL'S PC rather than Someone's PC).
        self.pc = [] if pc is None else pc
        self.not_someones_pc = not_someones_pc
        self.outcome: str | None = None
        self.run_tries = run_tries
        # On resume: the opponent's move slot already chosen (None: Struggle).
        self._resume_enemy_choice = None if enemy_choice == "struggle" else enemy_choice
        self.leveled_up: set[int] = set()
        self.lines: list[str] = []
        self.opening_lines: list[str] = []
        active = next(i for i, mon in enumerate(player) if mon.hp > 0)
        self.active = [BattleMon(player[active], 0), BattleMon(enemy_party[0], 1)]
        self.active_index = [active, 0]
        # gSentPokesToOpponent: party indexes that fought the current foe.
        self.sent_in = 1 << active
        self.hp_on_switchout = [player[active].hp, enemy_party[0].hp]
        # gLastMoves, gLastLandedMoves, gLastHitBy, gCurrentMove, gMoveResultFlags
        # (read by the trainer AI).
        self.last_moves = [0, 0]
        self.last_landed = [0, 0]
        self.last_hit_by = [0xFF, 0xFF]
        self.current_move = 0
        self.result_flags = 0
        self.turn_order = [0, 1]  # gBattlerByTurnOrder
        self.action_number = 0    # gCurrentTurnActionNumber
        # gStatuses3[].STATUS3_MUDSPORT / STATUS3_WATERSPORT, per battler
        # position and kept across switches (SwitchInClearSetData keeps both).
        self.mud_sport = [False, False]
        self.water_sport = [False, False]
        # gHitMarker's HITMARKER_PLAYER_FAINTED: set when the player's battler
        # faints, cleared by resetplayerfainted (a trainer send-out) or by
        # TurnValuesCleanUp at the end of the turn. The SHIFT question reads it.
        self.player_fainted = False
        self._choices: list[str] = []
        self._answer: str | None = None
        # The replacement screen the battle waits on (None at the action menu
        # or a move to forget): "next" ("Use next POKéMON?", wild), "shift"
        # (the SHIFT-style question, trainer) or "send_out" (the party screen
        # that must send a mon out). The game layer draws the screen.
        self.prompt: str | None = None
        self._gen = self._run(resume)
        self._step(None)
        self.opening_lines = self._take_lines()

    # -- public interface ----------------------------------------------------

    def choices(self) -> list[str]:
        return [] if self.outcome else list(self._choices)

    def act(self, choice: str) -> list[str]:
        if self.outcome:
            raise ValueError("the battle is over")
        choice = self._normalize_choice(choice)
        if choice not in self._choices:
            raise ValueError(f"{choice!r} is not one of {self._choices}")
        self._step(choice)
        return self._take_lines()

    def _normalize_choice(self, choice: str) -> str:
        """fight(<slot>) is Struggle when every move is out of PP: the game
        never opens the move list then (pret battle_main.c
        AreAllMovesUnusable), so any valid slot is the same choice."""
        if not choice.startswith("fight:") or choice == "fight:struggle":
            return choice
        mon = self.active[0].mon
        if not mon.pp or not all(pp == 0 for pp in mon.pp):
            return choice
        try:
            slot = int(choice.partition(":")[2])
        except ValueError:
            return choice
        return "fight:struggle" if 0 <= slot < len(mon.moves) else choice

    def battle_state(self) -> dict:
        """The shape of state.read_battle(): gBattleMons[0] with moves (PP with
        the party mon's PP bonuses), gBattleMons[1] without."""
        from ..state import pp_with_bonus, status_label
        result = {}
        for side, key in ((0, "player"), (1, "enemy")):
            mon = self.active[side].mon
            info = SPECIES[mon.species]
            moves = []
            if side == 0:
                for slot, move in enumerate(mon.moves):
                    data = MOVES[move]
                    moves.append({"id": move, "name": data["name"], "type": data["type"],
                                  "power": data["power"], "pp": mon.pp[slot],
                                  "max_pp": pp_with_bonus(data["pp"], mon.pp_bonuses, slot),
                                  "pp_ups": (mon.pp_bonuses >> (2 * slot)) & 0x3})
            result[key] = {"species": mon.species, "name": info["name"], "types": info["types"],
                           "level": mon.level, "hp": mon.hp, "max_hp": mon.stats["max_hp"],
                           "status": self.active[side].status1,
                           "status_label": status_label(self.active[side].status1),
                           "moves": moves}
        return result

    # -- generator plumbing ---------------------------------------------------

    def _step(self, choice: str | None) -> None:
        try:
            request = self._gen.send(choice) if choice is not None else next(self._gen)
        except StopIteration:
            self._choices = []
            return
        self._choices = request

    def _take_lines(self) -> list[str]:
        lines, self.lines = self.lines, []
        return lines

    def say(self, text: str) -> None:
        self.lines.append(text)

    # -- names -----------------------------------------------------------------

    def name_with_prefix(self, side: int) -> str:
        """B_ATK_NAME_WITH_PREFIX: "Wild " / "Foe " for the opponent's side."""
        name = self.active[side].mon.name
        if side == 0:
            return name
        return ("Foe " if self.trainer else "Wild ") + name

    # -- the turn loop (battle_main.c) ------------------------------------------

    def _run(self, resume: bool):
        """The opponent chooses in HandleTurnActionSelectionState before the
        player's menu waits, so a state saved at the menu already holds that
        choice: `resume` takes it as `enemy_choice` instead of drawing."""
        if not resume:
            self._before_first_turn()
            enemy_slot = self._enemy_choose()
        else:
            enemy_slot = self._resume_enemy_choice
        while self.outcome is None:
            choice = yield self._action_choices()
            yield from self._turn(choice, enemy_slot)
            if self.outcome is None:
                yield from self._battle_turn_passed()
            if self.outcome is None:
                enemy_slot = self._enemy_choose()
        self._finish()

    def _before_first_turn(self) -> None:
        """TryDoEventsBeforeFirstTurn: turn order for switch-in effects (a speed
        tie draws), then gRandomTurnNumber = Random()."""
        self._strikes_first(0, 1, None, None)
        self.rng.next()  # gRandomTurnNumber

    def _battle_turn_passed(self):
        """BattleTurnPassed: end-of-turn effects while no outcome is set,
        fainted-mon actions (experience is given even after an outcome),
        then gRandomTurnNumber = Random()."""
        if self.outcome is None:
            for bm in self.active:  # HandleEndTurn_ContinueBattle
                bm.status2 &= ~STATUS2_FLINCHED
            self._end_turn_effects()
        yield from self._fainted_mon_actions()
        # TurnValuesCleanUp(FALSE) clears HITMARKER_PLAYER_FAINTED (its only
        # reader, the SHIFT question, ran inside the faint actions above).
        self.player_fainted = False
        if self.outcome is None:
            self.rng.next()  # gRandomTurnNumber

    def _end_turn_effects(self) -> None:
        """battle_util.c DoBattlerEndTurnEffects for each battler in
        gBattlerByTurnOrder, in tracker order: ENDTURN_ABILITIES (Shed Skin:
        Random() % 3 == 0 cures any status; Rain Dish needs rain, none is
        ported), ENDTURN_POISON (maxHP / 8), ENDTURN_BAD_POISON (maxHP / 16
        times the counter, which rises first and stops at 15), ENDTURN_BURN
        (maxHP / 8); each at least 1. A damage script ends in tryfaintmon
        and checkteamslost; an outcome stops the rest (BattleTurnPassed
        checks gBattleOutcome before re-entering). Every other tracker has
        no source ported (FieldEndTurnEffects likewise: no weather, screens
        or Safeguard)."""
        for battler in self.turn_order:
            bm = self.active[battler]
            name = self.name_with_prefix(battler)
            if (bm.ability == ABILITY["SHED_SKIN"] and bm.mon.hp != 0 and bm.status1 & STATUS1_ANY
                    and self.rng.next() % 3 == 0):
                text = ""  # the last match wins, as in the source
                for bits, word in ((STATUS1_PSN_ANY, "poison"), (STATUS1_SLEEP, "sleep"),
                                   (STATUS1_PARALYSIS, "paralysis"), (STATUS1_BURN, "burn"),
                                   (STATUS1_FREEZE, "ice")):
                    if bm.status1 & bits:
                        text = word
                bm.status1 = 0
                self._emit_status(battler)
                self.say(f"{name}'s {_ability_text(bm.ability)} cured its {text} problem!")
            self._end_turn_item_effects(battler, move_turn=False)
            self._end_turn_item_effects(battler, move_turn=True)
            for bits, divisor, message in ((STATUS1_POISON, 8, "is hurt by poison!"),
                                           (STATUS1_TOXIC_POISON, 16, "is hurt by poison!"),
                                           (STATUS1_BURN, 8, "is hurt by its burn!")):
                if not bm.status1 & bits or bm.mon.hp == 0:
                    continue
                dmg = max(1, bm.mon.stats["max_hp"] // divisor)
                if bits == STATUS1_TOXIC_POISON:
                    if bm.status1 & STATUS1_TOXIC_COUNTER != STATUS1_TOXIC_COUNTER:
                        bm.status1 += 1 << 8
                    dmg *= (bm.status1 & STATUS1_TOXIC_COUNTER) >> 8
                self.say(f"{name} {message}")
                bm.mon.hp = max(0, bm.mon.hp - dmg)  # Cmd_datahpupdate
                self._try_faint(battler)
                if self._check_teams_lost():
                    return

    def _consume_held_item(self, battler: int) -> None:
        """Cmd_removeitem: the battle mon and its party mon lose the item."""
        self.active[battler].mon.held_item = ITEM_NONE

    def _end_turn_item_effects(self, battler: int, *, move_turn: bool) -> None:
        """battle_util.c ItemBattleEffects(ITEMEFFECT_NORMAL) at ENDTURN_ITEMS1
        (moveTurn FALSE) and ENDTURN_ITEMS2 (TRUE), for the held items that can
        arise: a berry heals (Oran 10, Sitrus 30, Berry Juice 20) when the
        holder is at half HP or less and it is not a move turn, or cures burn
        (Rawst) or freeze (Aspear) with no moveTurn guard. The berry's script
        prints its line, applies the change and removes the item."""
        bm = self.active[battler]
        if bm.mon.hp == 0:
            return
        hold, param = hold_effect(bm.mon.held_item)
        if hold == "NONE":
            return
        item_name = ITEMS[bm.mon.held_item]
        name = self.name_with_prefix(battler)
        max_hp = bm.mon.stats["max_hp"]
        if hold == "RESTORE_HP":
            if bm.mon.hp <= max_hp // 2 and not move_turn:
                heal = param
                if bm.mon.hp + param > max_hp:
                    heal = max_hp - bm.mon.hp
                bm.mon.hp += heal
                self.say(f"{name}'s {item_name}\nrestored health!")
                self._consume_held_item(battler)
        elif hold == "CURE_BRN" and bm.status1 & STATUS1_BURN:
            bm.status1 &= ~STATUS1_BURN
            self._emit_status(battler)
            self.say(f"{name}'s {item_name}\nhealed its burn!")
            self._consume_held_item(battler)
        elif hold == "CURE_FRZ" and bm.status1 & STATUS1_FREEZE:
            bm.status1 &= ~STATUS1_FREEZE
            self._emit_status(battler)
            self.say(f"{name}'s {item_name}\ndefrosted it!")
            self._consume_held_item(battler)

    def _action_choices(self) -> list[str]:
        mon = self.active[0].mon
        choices = []
        usable = [slot for slot in range(len(mon.moves)) if mon.pp[slot] > 0]
        if usable:
            choices += [f"fight:{slot}" for slot in usable]
        else:
            choices.append("fight:struggle")
        for name, amount in HP_ITEMS.items():
            if self.bag.get(ITEM_ID[name], 0) > 0:
                for index, target in enumerate(self.party):
                    if 0 < target.hp < target.stats["max_hp"]:
                        choices.append(f"item:{name}" if index == self.active_index[0]
                                       else f"item:{name}:{index}")
        if catch_enabled():
            for name, item in BALL_IDS.items():
                if self.bag.get(item, 0) > 0:
                    choices.append(f"item:{name}")
        choices += [f"switch:{index}" for index in self._switch_targets()]
        if not self.trainer:
            choices.append("run")
        return choices

    def _switch_targets(self) -> list[int]:
        return [index for index, mon in enumerate(self.party)
                if mon.hp > 0 and index != self.active_index[0]]

    def _enemy_choose(self) -> int | None:
        """battle_main.c HandleTurnActionSelectionState for the opponent: a
        battler whose moves are all unusable (AreAllMovesUnusable: no PP) uses
        Struggle without a draw (None); otherwise the controller chooses."""
        mon = self.active[1].mon
        if all(mon.pp[slot] == 0 for slot in range(len(mon.moves))):
            return None
        return self._opponent_choose_move()

    def _opponent_choose_move(self) -> int:
        """battle_controller_opponent.c OpponentHandleChooseMove (wild): draw
        Random() & 3 until the slot holds a move. PP is not looked at."""
        mon = self.active[1].mon
        while True:
            slot = self.rng.next() & 3
            if slot < len(mon.moves) and mon.moves[slot]:
                return slot

    def _turn(self, choice: str, enemy_slot: int | None):
        """One turn after selection: SetActionsAndBattlersTurnOrder, the
        actions, with HandleFaintedMonActions after each (B_ACTION_TRY_FINISH)."""
        kind, _, arg = choice.partition(":")
        if choice == "fight:struggle":
            self.say(f"{self.name_with_prefix(0)} has no moves left!")  # selection script
        if kind == "item" and arg not in BALL_IDS:
            self._use_item(arg)   # applied in the bag/party menu, before the turn
        if isinstance(enemy_slot, tuple):  # a trainer's AI chose to switch
            actions = {0: (kind, arg), 1: enemy_slot}
        else:
            actions = {0: (kind, arg), 1: ("fight", "struggle" if enemy_slot is None else str(enemy_slot))}
        order = [0, 1]  # a run, item or switch goes first; two moves compare
        if kind == "fight" and actions[1][0] == "switch":
            order = [1, 0]
        elif kind == "fight":
            if self._strikes_first(0, 1, self._move_of(0, actions[0][1]), self._move_of(1, actions[1][1])):
                order = [1, 0]
        self.turn_order = order  # gBattlerByTurnOrder
        cancelled = False
        for number, battler in enumerate(order):
            if self.outcome is not None or cancelled:
                break
            self.action_number = number  # gCurrentTurnActionNumber
            action, arg = actions[battler]
            if action == "run":
                self._handle_run()
            elif action == "switch" and battler == 1:
                self._handle_enemy_switch(int(arg))
            elif action == "switch":
                self._handle_switch(int(arg))
            elif action == "item":
                if arg in BALL_IDS:
                    ended = yield from self._throw_ball(arg)
                    if ended:
                        return  # finishturn: the ball's script ends the turn
                # else BattleScript_PlayerUseItem: nothing more in battle
            else:
                self._use_move(battler, arg)
            if self.outcome is None:
                replaced = yield from self._fainted_mon_actions()
                cancelled = replaced  # cancelallactions after a replacement

    def _move_of(self, battler: int, arg: str) -> int:
        if arg == "struggle":
            return MOVE_STRUGGLE
        return self.active[battler].mon.moves[int(arg)]

    def _speed(self, battler: int) -> int:
        """GetWhoStrikesFirst's speed: stage ratio, Thunder Badge x1.1 on the
        player's side (FLAG_BADGE03_GET), then paralysis /4 (u32, after the
        badge); no weather or items."""
        bm = self.active[battler]
        num, den = STAT_STAGE_RATIOS[bm.stages[STAT_SPEED]]
        speed = bm.mon.stats["spe"] * num // den
        if battler == 0 and 3 in self.badges:
            speed = speed * 110 // 100
        if bm.status1 & STATUS1_PARALYSIS:
            speed //= 4
        return speed

    def _strikes_first(self, b1: int, b2: int, move1: int | None, move2: int | None) -> int:
        """battle_main.c GetWhoStrikesFirst: 0 if b1 goes first. An exact speed
        tie draws Random() & 1 (and only then)."""
        speed1, speed2 = self._speed(b1), self._speed(b2)
        p1 = MOVES[move1]["priority"] if move1 else 0
        p2 = MOVES[move2]["priority"] if move2 else 0
        if p1 != p2:
            return 0 if p1 > p2 else 1
        if speed1 == speed2 and self.rng.next() & 1:
            return 2
        if speed1 < speed2:
            return 1
        return 0

    # -- run (battle_main.c TryRunFromBattle) ------------------------------------

    def _try_run(self) -> bool:
        """battle_main.c TryRunFromBattle for the player: Run Away always
        escapes; else if slower, u8 speedVar = speed*128/foe + runTries*30 and
        escape iff speedVar > Random() & 0xFF. runTries counts every attempt
        that reaches the speed test. Speeds are raw gBattleMons speeds."""
        bm = self.active[0]
        if bm.ability == ABILITY["RUN_AWAY"]:
            return True
        mine = bm.mon.stats["spe"]
        theirs = self.active[1].mon.stats["spe"]
        escaped = True
        if mine < theirs:
            speed_var = (mine * 128 // theirs + self.run_tries * 30) & 0xFF
            escaped = speed_var > (self.rng.next() & 0xFF)
        self.run_tries += 1
        return escaped

    def _handle_run(self) -> None:
        """HandleAction_Run (not a link battle)."""
        if self._try_run():
            self.outcome = "ran"
            self.say(self._flee_text())
        else:
            self.say("Can't escape!\\p")

    def _flee_text(self) -> str:
        """HandleEndTurn_RanFromBattle: the text by gProtectStructs[].fleeType.
        Held items are refused, so only Run Away (FLEE_ABILITY) or the plain
        escape (default) can arise."""
        if self.active[0].ability == ABILITY["RUN_AWAY"]:
            # sText_PkmnFledUsing: {PLAY_SE SE_FLEE}{B_ATK_NAME_WITH_PREFIX}
            # fled\nusing {B_ATK_ABILITY}!
            return (f"ŒÙ {self.name_with_prefix(0)} fled\n"
                    f"using {_ability_text(ABILITY['RUN_AWAY'])}!\\p")
        return GOT_AWAY

    # -- items -------------------------------------------------------------------

    def _use_item(self, arg: str) -> None:
        """party_menu.c ItemUseCB_Medicine for an HP item: heal min(amount,
        missing HP) on the chosen mon in the party menu; the bag loses one."""
        name, _, index = arg.partition(":")
        target = self.party[int(index) if index else self.active_index[0]]
        amount = HP_ITEMS[name]
        missing = target.stats["max_hp"] - target.hp
        healed = missing if amount == 255 else min(amount, missing)
        target.hp += healed
        self._take_bag_item(ITEM_ID[name])
        self.say(f"{target.name}'s HP was restored by {healed} point(s).")

    def _take_bag_item(self, item: int) -> None:
        """RemoveBagItem(item, 1): the bag loses one, its slot goes at 0."""
        self.bag[item] -= 1
        if self.bag[item] == 0:
            del self.bag[item]

    def _throw_ball(self, name: str):
        """data/battle_scripts_2.s BattleScript_ThrowBall and the ball scripts;
        battle_script_commands.c Cmd_handleballthrow. Returns True when the
        turn is over (finishturn: caught in a wild battle), False when the foe
        still acts (finishaction: a failed throw, or the trainer's block)."""
        if not catch_enabled():
            raise Refused("catching (POKELLMON_SIM_CATCH) is switched off")
        item = BALL_IDS[name]
        self._take_bag_item(item)
        self.say(f"{self.player_name} used\n{ITEMS[item]}!")
        if self.trainer:
            self.say("The TRAINER blocked the BALL!")
            self.say("Don't be a thief!\\p")
            return False
        enemy = self.active[1]
        odds = catch_odds(SPECIES[enemy.mon.species]["catch_rate"],
                          BALL_CATCH_BONUSES[item], enemy.mon.stats["max_hp"],
                          enemy.mon.hp, enemy.status1)
        if odds == 0:
            # The shake formula divides by odds; what the GBA's division by
            # zero returns there is not measured.
            raise Refused("a catch odds of 0 (a division by zero in the "
                          "shake formula) is not ported")
        shakes = ball_shakes(odds, self.rng)
        if shakes != BALL_3_SHAKES_SUCCESS:
            self.say(BALL_ESCAPE_TEXTS[shakes])
            return False
        self.say(f"Gotcha!\n{enemy.mon.name} was caught!{CAUGHT_TEXT_CODES}\\p")
        # Cmd_trysetcaughtmondexflags: a species not yet caught prints
        # sText_PkmnDataAddedToDex and registers (Cmd_displaydexinfo's
        # screen is skipped; DexScreen_RegisterMonToPokedex sets seen and
        # caught).
        if register_caught_species(enemy.mon.species, self.dex_caught,
                                   self.dex_seen):
            self.say(f"{enemy.mon.name}'s data was\nadded to the POKéDEX.\\p")
        self.say(f"Give a nickname to the\ncaptured {enemy.mon.name}?")
        self.prompt = "nickname"
        answer = yield ["nickname:yes", "nickname:no"]
        self.prompt = None
        if answer == "nickname:yes":
            raise Refused("the naming screen (YES to a nickname) is not ported")
        # Cmd_givecaughtmon copies the enemy party mon: it keeps its current
        # HP and status (battle_controller_opponent.c SetOpponentMonData
        # REQUEST_HP_BATTLE / REQUEST_STATUS_BATTLE), and stats, level,
        # moves and PP from CreateMonWithNature (GenerateWildMon). A full
        # party sends it to the PC (GiveMonToPlayer -> SendMonToPC) and the
        # script prints the transfer message.
        caught = self.enemy_party[0]
        message = give_caught_mon(caught, self.party, self.pc,
                                  bills=self.not_someones_pc)
        if message is not None:
            self.say(message)
        self.outcome = "caught"
        return True

    # -- switching (BattleScript_ActionSwitch) -----------------------------------

    def _handle_switch(self, index: int) -> None:
        """BattleScript_ActionSwitch: hpthresholds2 picks the "come back" line
        (no Pursuit: not ported)."""
        name = self.active[0].mon.name
        scale = self._hp_scale_on_switchout()
        self.say((f"{name}, that's enough! Come back!", f"{name}, come back!",
                  f"{name}, OK! Come back!", f"{name}, good! Come back!")[scale])
        self._switch_out_abilities(0)
        self._send_out(0, index)

    def _switch_out_abilities(self, battler: int) -> None:
        """Cmd_switchoutabilities: Natural Cure clears status1 and emits it
        to the party mon leaving."""
        bm = self.active[battler]
        if bm.ability == ABILITY["NATURAL_CURE"]:
            bm.status1 = 0
            self._emit_status(battler)

    def _hp_scale_on_switchout(self) -> int:
        """Cmd_hpthresholds2 for the player's battler (hpOnSwitchout is read as u8)."""
        foe = self.active[1].mon
        before = self.hp_on_switchout[1] & 0xFF
        if foe.hp >= before:
            return 0
        result = (before - foe.hp) * 100 // before
        return 1 if result <= 29 else 2 if result <= 69 else 3

    def _hp_scale(self) -> int:
        """Cmd_hpthresholds for the player's battler."""
        foe = self.active[1].mon
        result = foe.hp * 100 // foe.stats["max_hp"] or 1
        if result > 69 or foe.hp == 0:
            return 0
        return 1 if result > 39 else 2 if result > 9 else 3

    def _send_out(self, side: int, index: int) -> None:
        """getswitchedmondata / switchindataupdate (CopyPlayerPartyMonToBattleData:
        stat stages and status2 reset, UpdateSentPokesToOpponentValue), the
        STRINGID_SWITCHINMON line, switchineffects (hpOnSwitchout for both)."""
        party = self.party if side == 0 else self.enemy_party
        self.active[side] = BattleMon(party[index], side)
        self.active_index[side] = index
        self._clear_last_moves(side)
        if side == 0:
            self.sent_in |= 1 << index
            name = party[index].name
            self.say((f"Go! {name}!", f"Do it! {name}!", f"Go for it, {name}!",
                      f"Your foe's weak! Get 'em, {name}!")[self._hp_scale()])
        else:
            self.sent_in = 1 << self.active_index[0] if self.active[0].mon.hp else 0
            self.say(f"{self._trainer_title()} sent out {party[index].name}!")
        self.hp_on_switchout = [self.active[0].mon.hp, self.active[1].mon.hp]

    def _trainer_title(self) -> str:
        return ""

    # -- using a move --------------------------------------------------------------

    def _use_move(self, attacker: int, arg: str) -> None:
        """HandleAction_UseMove then the move's battle script."""
        target = 1 - attacker
        a = self.active[attacker]
        if a.mon.hp == 0:
            return  # Cmd_attackcanceler: a fainted battler's action does nothing
        if arg == "struggle":
            move, slot = MOVE_STRUGGLE, None
        else:
            slot = int(arg)
            move = a.mon.moves[slot]
        kind = PORTED_EFFECTS.get(_effect_of(move))
        if kind is None:  # only reachable with allow_unported_moves
            raise Refused(f"{MOVES[move]['name']} ({_effect_of(move)}) is not ported")
        self.current_move = move
        self.result_flags = 0
        # Per-action state (HandleAction_UseMove, gSpecialStatuses, gHitMarker
        # bits cleared by HandleAction_ActionFinished).
        self.obeys = False
        self.special_dmg = [0, 0]
        self.physical_dmg = [0, 0]
        self.sync_pending = False
        self.sync_effect = 0
        self.move_end_done = False  # a script ending with `end` runs its own moveend
        if MOVES[move]["target"] == "MOVE_TARGET_USER":
            target = attacker
        if self._atk_canceller(attacker, move):
            pass  # the canceller's script ends in BattleScript_MoveEnd
        # Cmd_attackcanceler: no PP (a wild mon can choose an empty move).
        elif slot is not None and a.mon.pp[slot] == 0:
            self.say(f"{self.name_with_prefix(attacker)} used {MOVES[move]['name']}!")
            self.say("But there was no PP left for the move!")
            self.result_flags |= MOVE_RESULT_MISSED
        else:
            self.obeys = True  # HITMARKER_OBEYS (traded mons are refused)
            if kind[0] == "hit":
                self._effect_hit(attacker, 1 - attacker, move, slot, kind[1])
            elif kind[0] == "status":
                self._effect_status(attacker, 1 - attacker, move, slot, kind[1])
            elif kind[0] == "focus_energy":
                self._effect_focus_energy(attacker, move, slot)
            elif kind[0] == "absorb":
                self._effect_absorb(attacker, 1 - attacker, move, slot)
            elif kind[0] == "foresight":
                self._effect_foresight(attacker, 1 - attacker, move, slot)
            elif kind[0] == "multi_hit":
                self._effect_multi_hit(attacker, 1 - attacker, move, slot)
            elif kind[0] == "sport":
                self._effect_sport(attacker, move, slot, kind[1])
            elif kind[2] > 0:
                self._effect_stat_up(attacker, move, slot, kind[1], kind[2])
            else:
                self._effect_stat_down(attacker, 1 - attacker, move, slot, kind[1], -kind[2])
        if not self.move_end_done:
            self._move_end(attacker, target, move)

    def _move_end(self, attacker: int, target: int, move: int, *, tail: bool = False) -> None:
        """Cmd_moveend (moveendall) for the cases that can act: MOVEEND_DEFROST,
        MOVEEND_SYNCHRONIZE_TARGET, MOVEEND_IMMUNITY_ABILITIES,
        MOVEEND_SYNCHRONIZE_ATTACKER, then MOVEEND_UPDATE_LAST_MOVES
        (HITMARKER_OBEYS: an attacker stopped before it obeyed records
        MOVE_UNAVAILABLE; the target's HITMARKER_FAINTED stops gLastHitBy).
        MOVEEND_ON_DAMAGE_ABILITIES comes between the two Synchronize steps
        and the immunity cures. Rage, items and the rest cannot act. `tail`
        is the multi-hit script's trailing `moveendcase
        MOVEEND_SYNCHRONIZE_TARGET` / `moveendfrom MOVEEND_IMMUNITY_ABILITIES`,
        which skips the on-damage abilities (already run for the last hit)."""
        t = self.active[target]
        if (t.status1 & STATUS1_FREEZE and t.mon.hp != 0 and attacker != target
                and self.special_dmg[target] and not self.result_flags & MOVE_RESULT_NO_EFFECT
                and MOVES[move]["type_id"] == TYPE_IDS["FIRE"]):
            t.status1 &= ~STATUS1_FREEZE
            self._emit_status(target)
            self.say(f"{self.name_with_prefix(target)} was defrosted!")  # BattleScript_DefrostedViaFireMove
        self._synchronize(target, attacker, target, affects_user=True)
        if not tail:
            effect = self._on_damage_effect(attacker, target, move)
            if effect:  # BattleScript_ApplySecondaryEffect: seteffectsecondary
                self._set_move_effect(attacker, target, effect, 0, by_ability=True)
        while self._immunity_abilities():
            pass  # MOVEEND_IMMUNITY_ABILITIES runs again until no battler is cured
        self._synchronize(attacker, attacker, target, affects_user=False)
        while self._item_effects_move_end():
            pass  # MOVEEND_ITEM_EFFECTS_ALL repeats until no berry cures anyone
        self.last_moves[attacker] = move if self.obeys else MOVE_UNAVAILABLE
        if not self.active[target].fainted_shown:
            self.last_hit_by[target] = attacker
        if self.obeys and not self.result_flags & MOVE_RESULT_NO_EFFECT:
            self.last_landed[target] = move
        else:
            self.last_landed[target] = MOVE_UNAVAILABLE

    def _item_effects_move_end(self) -> bool:
        """battle_script_commands.c Cmd_moveend MOVEEND_ITEM_EFFECTS_ALL:
        ItemBattleEffects(ITEMEFFECT_MOVE_END, 0, FALSE) loops over the battlers
        in order and cures the first status a held berry cures (Rawst burn,
        Aspear freeze), removing the item; the state repeats until it acts on
        nobody."""
        for battler in (0, 1):
            bm = self.active[battler]
            hold, _ = hold_effect(bm.mon.held_item)
            if hold == "CURE_BRN" and bm.status1 & STATUS1_BURN:
                bits, text = STATUS1_BURN, "healed its burn!"
            elif hold == "CURE_FRZ" and bm.status1 & STATUS1_FREEZE:
                bits, text = STATUS1_FREEZE, "defrosted it!"
            else:
                continue
            bm.status1 &= ~bits
            self._emit_status(battler)
            self.say(f"{self.name_with_prefix(battler)}'s {ITEMS[bm.mon.held_item]}\n{text}")
            self._consume_held_item(battler)
            return True
        return False

    def _on_damage_effect(self, attacker: int, target: int, move: int) -> int:
        """AbilityBattleEffects ABILITYEFFECT_ON_DAMAGE for the target's
        Static, Poison Point, Flame Body and Effect Spore: with the move not
        NO_EFFECT, the attacker alive (no confusion self-hit is ported), the
        target damaged this action (TARGET_TURN_DAMAGED) and a contact move,
        Random() % 3 == 0 (Effect Spore: Random() % 10 == 0, then Random() & 3
        until non-zero, 3 (burn) becoming 5 (paralysis)). Returns the move
        effect byte for the attacker (MOVE_EFFECT_AFFECTS_USER), 0 for none;
        the status is set by seteffectsecondary (SetMoveEffect, neither
        primary nor certain, HITMARKER_STATUS_ABILITY_EFFECT). Rough Skin,
        Color Change and Cute Charm are refused (not in PORTED_ABILITIES)."""
        ability = self.active[target].ability
        chance = {ABILITY["STATIC"]: 3, ABILITY["POISON_POINT"]: 3, ABILITY["FLAME_BODY"]: 3,
                  ABILITY["EFFECT_SPORE"]: 10}.get(ability)
        if (chance is None or self.result_flags & MOVE_RESULT_NO_EFFECT
                or self.active[attacker].mon.hp == 0
                or not (self.physical_dmg[target] or self.special_dmg[target])
                or not MOVES[move]["flags"] & FLAG_MAKES_CONTACT
                or self.rng.next() % chance != 0):
            return 0
        if ability == ABILITY["EFFECT_SPORE"]:
            effect = 0
            while effect == 0:
                effect = self.rng.next() & 3
            if effect == MOVE_EFFECT_BURN:
                effect += 2
        else:
            effect = {ABILITY["STATIC"]: MOVE_EFFECT_PARALYSIS, ABILITY["POISON_POINT"]: MOVE_EFFECT_POISON,
                      ABILITY["FLAME_BODY"]: MOVE_EFFECT_BURN}[ability]
        return effect | MOVE_EFFECT_AFFECTS_USER

    def _synchronize(self, holder: int, attacker: int, target: int, *, affects_user: bool) -> None:
        """AbilityBattleEffects ABILITYEFFECT_SYNCHRONIZE (holder = target,
        the effect goes to the attacker: MOVE_EFFECT_AFFECTS_USER) and
        ABILITYEFFECT_ATK_SYNCHRONIZE (holder = attacker, the effect goes to
        the target), then BattleScript_SynchronizeActivates: seteffectprimary
        with HITMARKER_STATUS_ABILITY_EFFECT. Toxic is passed on as poison."""
        if self.active[holder].ability != ABILITY["SYNCHRONIZE"] or not self.sync_pending:
            return
        self.sync_pending = False
        effect = self.sync_effect
        if effect == MOVE_EFFECT_TOXIC:
            effect = MOVE_EFFECT_POISON
        if affects_user:
            effect |= MOVE_EFFECT_AFFECTS_USER
        self._set_move_effect(attacker, target, effect, 0, primary=True, by_ability=True)

    def _immunity_abilities(self) -> bool:
        """AbilityBattleEffects ABILITYEFFECT_IMMUNITY: a battler whose ability
        forbids its status loses it (BattleScript_AbilityCuredStatus): the
        first battler found per call; Cmd_moveend calls it again until it
        cures nobody. B_BUFF1 holds a Japanese
        status name that TryGetStatusString shows as gText_Poison etc."""
        cures = (("IMMUNITY", STATUS1_PSN_ANY | STATUS1_TOXIC_COUNTER, "poison"),
                 ("LIMBER", STATUS1_PARALYSIS, "paralysis"),
                 ("INSOMNIA", STATUS1_SLEEP, "sleep"), ("VITAL_SPIRIT", STATUS1_SLEEP, "sleep"),
                 ("WATER_VEIL", STATUS1_BURN, "burn"), ("MAGMA_ARMOR", STATUS1_FREEZE, "ice"))
        for battler in (0, 1):
            bm = self.active[battler]
            for ability, bits, text in cures:
                if bm.ability == ABILITY[ability] and bm.status1 & bits:
                    bm.status1 = 0
                    self._emit_status(battler)
                    self.say(f"{self.name_with_prefix(battler)}'s {_ability_text(bm.ability)} "
                             f"cured its {text} problem!")
                    return True
        return False

    def _emit_status(self, battler: int) -> None:
        """BtlController_EmitSetMonData(REQUEST_STATUS_BATTLE): the battle
        copy of status1 reaches the party mon."""
        self.active[battler].mon.status = self.active[battler].status1

    # -- Cmd_attackcanceler: AtkCanceller_UnableToUseMove (battle_util.c) -------

    def _atk_canceller(self, attacker: int, move: int) -> bool:
        """AtkCanceller_UnableToUseMove for the cases that can arise, in its
        order: asleep (the counter drops, by 2 with Early Bird; waking up
        lets the move go on), frozen (Random() % 5: thaws on 0), paralysed
        (Random() % 4 == 0: can't move). Returns True when the move ends
        here. effect == 2 emits the status to the party. A flinch
        (CANCELLER_FLINCH) clears itself and stops the move. Truant, recharge,
        Disable, Taunt, Imprison, confusion, infatuation, Bide and
        thaw-by-move cannot arise (their sources are not ported)."""
        bm = self.active[attacker]
        name = self.name_with_prefix(attacker)
        if bm.status1 & STATUS1_SLEEP:  # no Uproar
            to_sub = 2 if bm.ability == ABILITY["EARLY_BIRD"] else 1
            if bm.status1 & STATUS1_SLEEP < to_sub:
                bm.status1 &= ~STATUS1_SLEEP
            else:
                bm.status1 -= to_sub
            self._emit_status(attacker)
            if bm.status1 & STATUS1_SLEEP:  # no Snore or Sleep Talk is ported
                self.say(f"{name} is fast asleep.")
                return True
            self.say(f"{name} woke up!")
        if bm.status1 & STATUS1_FREEZE:
            if self.rng.next() % 5:
                if MOVES[move]["effect"] == "EFFECT_THAW_HIT":
                    raise Refused("a frozen mon's thawing move is not ported")
                self._emit_status(attacker)
                self.say(f"{name} is frozen solid!")
                return True
            bm.status1 &= ~STATUS1_FREEZE
            self._emit_status(attacker)
            self.say(f"{name} was defrosted!")
        if bm.status2 & STATUS2_FLINCHED:  # CANCELLER_FLINCH (no Truant, no recharge)
            bm.status2 &= ~STATUS2_FLINCHED
            self.say(f"{name} flinched!")
            return True
        if bm.status1 & STATUS1_PARALYSIS and self.rng.next() % 4 == 0:
            self.say(f"{name} is paralyzed! It can't move!")
            return True
        return False

    def _clear_last_moves(self, battler: int) -> None:
        """SwitchInClearSetData / FaintClearSetData."""
        self.last_moves[battler] = 0
        self.last_landed[battler] = 0
        self.last_hit_by[battler] = 0xFF

    def _record_ability(self, battler: int) -> None:
        """RecordAbilityBattle: only the trainer AI reads it."""

    def _attack_string(self, attacker: int, move: int, slot: int | None) -> None:
        """Cmd_attackstring + Cmd_ppreduce (no Pressure: refused)."""
        self.say(f"{self.name_with_prefix(attacker)} used {MOVES[move]['name']}!")
        if slot is not None:
            mon = self.active[attacker].mon
            if mon.pp[slot]:
                mon.pp[slot] -= 1

    def _accuracy_hits(self, attacker: int, target: int, move: int) -> bool:
        """battle_script_commands.c Cmd_accuracycheck with ACC_CURR_MOVE."""
        a, d = self.active[attacker], self.active[target]
        if MOVES[move]["effect"] in ("EFFECT_ALWAYS_HIT", "EFFECT_VITAL_THROW"):
            return True
        if d.status2 & STATUS2_FORESIGHT:
            buff = a.stages[STAT_ACC]
        else:
            buff = a.stages[STAT_ACC] + DEFAULT_STAT_STAGE - d.stages[STAT_EVASION]
        buff = max(MIN_STAT_STAGE, min(MAX_STAT_STAGE, buff))
        calc = accuracy_calc(move, buff, a.ability)
        return self.rng.next() % 100 + 1 <= calc

    def _crit(self, attacker: int, target: int, move: int) -> bool:
        """Cmd_critcalc: no items; Battle Armor / Shell Armor skip the draw."""
        a, d = self.active[attacker], self.active[target]
        if d.ability in (ABILITY["BATTLE_ARMOR"], ABILITY["SHELL_ARMOR"]):
            return False
        stage = min(crit_stage_of(a, move), len(CRITICAL_HIT_CHANCE) - 1)
        return self.rng.next() % CRITICAL_HIT_CHANCE[stage] == 0

    def _focus_band(self, target: int, dealt: int) -> tuple[int, bool]:
        """Cmd_adjustnormaldamage's Focus Band, after the random multiplier:
        the holder draws Random() % 100 and, below holdEffectParam, hangs on
        if the hit would faint it (gBattleMoveDamage becomes hp - 1 and
        MOVE_RESULT_FOE_HUNG_ON is set). No False Swipe or Endure is ported."""
        hold, param = hold_effect(self.active[target].mon.held_item)
        if hold != "FOCUS_BAND" or not self.rng.next() % 100 < param:
            return dealt, False
        if self.active[target].mon.hp <= dealt:
            self.result_flags |= MOVE_RESULT_FOE_HUNG_ON
            return self.active[target].mon.hp - 1, True
        return dealt, False

    def _absorbing_ability(self, target: int, move: int) -> bool:
        """battle_util.c AbilityBattleEffects ABILITYEFFECT_ABSORBING, reached
        from Cmd_accuracycheck -> JumpIfMoveFailed after the move hits:
        Flash Fire absorbs a Fire move unless the holder is frozen, setting
        RESOURCE_FLAG_FLASH_FIRE the first time (the boost message) or saying
        the move is ineffective. The move ends (PP spent, attack string
        printed, then BattleScript_MoveEnd). Volt/Water Absorb cannot arise
        (their abilities are not in PORTED_ABILITIES)."""
        bm = self.active[target]
        if (bm.ability != ABILITY["FLASH_FIRE"] or MOVES[move]["type_id"] != TYPE_IDS["FIRE"]
                or bm.status1 & STATUS1_FREEZE):
            return False
        self._record_ability(target)
        name = self.name_with_prefix(target)
        if not bm.flash_fire:
            bm.flash_fire = True
            self.say(f"{name}'s {_ability_text(bm.ability)}\nraised its FIRE power!")
        else:
            self.say(f"{name}'s {_ability_text(bm.ability)}\nmade {MOVES[move]['name']} ineffective!")
        return True

    def _effect_hit(self, attacker: int, target: int, move: int, slot: int | None,
                    move_effect: int) -> None:
        """data/battle_scripts_1.s BattleScript_EffectHit (and EffectRecoil for
        Struggle): accuracycheck, attackstring, ppreduce, critcalc, damagecalc,
        typecalc, adjustnormaldamage, datahpupdate, critmessage, resultmessage,
        seteffectwithchance, tryfaintmon."""
        a, d = self.active[attacker], self.active[target]
        if not self._accuracy_hits(attacker, target, move):
            self._attack_string(attacker, move, slot)
            self.say(f"{self.name_with_prefix(attacker)}'s attack missed!")
            self.result_flags |= MOVE_RESULT_MISSED
            return
        if self._absorbing_ability(target, move):
            self._attack_string(attacker, move, slot)
            return
        self._attack_string(attacker, move, slot)
        crit = self._crit(attacker, target, move)
        roll = self.rng.next() % 16
        stages = damage_stages(a, d, move, crit=crit, roll=roll,
                               badges=self.badges if attacker == 0 else frozenset(),
                               mud_sport=any(self.mud_sport), water_sport=any(self.water_sport))
        dealt, hung_on = self._focus_band(target, stages["final"])
        flags = stages["flags"] | (MOVE_RESULT_FOE_HUNG_ON if hung_on else 0)
        self.result_flags |= flags
        hp_dealt = 0
        if not flags & MOVE_RESULT_NO_EFFECT:
            hp_dealt = min(d.mon.hp, dealt)
            d.mon.hp -= hp_dealt
            if not is_type_physical(MOVES[move]["type_id"]):
                self.special_dmg[target] = hp_dealt  # Cmd_datahpupdate: gSpecialStatuses
            else:
                self.physical_dmg[target] = hp_dealt
        if crit and not flags & MOVE_RESULT_NO_EFFECT:
            self.say("A critical hit!")
        result = self._result_message(flags, target)
        if result:
            self.say(result)
        self._set_effect_with_chance(attacker, target, move, move_effect, flags, hp_dealt)
        self._try_faint(target)

    def _effect_absorb(self, attacker: int, target: int, move: int, slot: int | None) -> None:
        """BattleScript_EffectAbsorb (Absorb, Mega Drain, Giga Drain, Leech
        Life): BattleScript_EffectHit up to resultmessage, with no
        seteffectwithchance (no secondary draw); then negativedamage
        (-(gHpDealt / 2), or -1 if that is 0); jumpifability BS_TARGET
        LIQUID_OOZE (records the ability, then DMG_CHANGE_SIGN); datahpupdate
        BS_ATTACKER (skipped with MOVE_RESULT_NO_EFFECT; a heal stops at max
        HP); the message unless the move had no effect; tryfaintmon the
        attacker, then the target."""
        a, d = self.active[attacker], self.active[target]
        if not self._accuracy_hits(attacker, target, move):
            self._attack_string(attacker, move, slot)
            self.say(f"{self.name_with_prefix(attacker)}'s attack missed!")
            self.result_flags |= MOVE_RESULT_MISSED
            return
        if self._absorbing_ability(target, move):
            self._attack_string(attacker, move, slot)
            return
        self._attack_string(attacker, move, slot)
        crit = self._crit(attacker, target, move)
        roll = self.rng.next() % 16
        stages = damage_stages(a, d, move, crit=crit, roll=roll,
                               badges=self.badges if attacker == 0 else frozenset(),
                               mud_sport=any(self.mud_sport), water_sport=any(self.water_sport))
        dealt, hung_on = self._focus_band(target, stages["final"])
        flags = stages["flags"] | (MOVE_RESULT_FOE_HUNG_ON if hung_on else 0)
        self.result_flags |= flags
        hp_dealt = 0
        if not flags & MOVE_RESULT_NO_EFFECT:
            hp_dealt = min(d.mon.hp, dealt)
            d.mon.hp -= hp_dealt
            if not is_type_physical(MOVES[move]["type_id"]):
                self.special_dmg[target] = hp_dealt
            else:
                self.physical_dmg[target] = hp_dealt  # Leech Life (Bug) is physical
        if crit and not flags & MOVE_RESULT_NO_EFFECT:
            self.say("A critical hit!")
        result = self._result_message(flags, target)
        if result:
            self.say(result)
        drain = -(hp_dealt // 2) or -1
        ooze = d.ability == ABILITY["LIQUID_OOZE"]
        if ooze:
            self._record_ability(target)
            drain = -drain
        if not flags & MOVE_RESULT_NO_EFFECT:
            if drain < 0:
                a.mon.hp = min(a.mon.stats["max_hp"], a.mon.hp - drain)
            else:
                lost = min(a.mon.hp, drain)
                a.mon.hp -= lost
                if not is_type_physical(MOVES[move]["type_id"]):
                    self.special_dmg[attacker] = lost
                else:
                    self.physical_dmg[attacker] = lost
            self.say("It sucked up the LIQUID OOZE!" if ooze
                     else f"{self.name_with_prefix(target)} had its energy drained!")
        self._try_faint(attacker)
        self._try_faint(target)

    def _result_message(self, flags: int, target: int, attacker: int | None = None) -> str:
        """Cmd_resultmessage for the flags that can arise (MISS_TYPE is
        always B_MSG_MISSED: no doubles, no Levitate)."""
        if flags & MOVE_RESULT_MISSED and not flags & MOVE_RESULT_DOESNT_AFFECT_FOE:
            return f"{self.name_with_prefix(1 - target if attacker is None else attacker)}'s attack missed!"
        rest = flags & ~MOVE_RESULT_MISSED & 0xFF
        if rest == MOVE_RESULT_SUPER_EFFECTIVE:
            return "It's super effective!"
        if rest == MOVE_RESULT_NOT_VERY_EFFECTIVE:
            return "It's not very effective…"
        if rest & MOVE_RESULT_DOESNT_AFFECT_FOE:
            return f"It doesn't affect {self.name_with_prefix(target)}…"
        if rest & MOVE_RESULT_FOE_HUNG_ON:
            return (f"{self.name_with_prefix(target)} hung on\n"
                    f"using its {ITEMS[self.active[target].mon.held_item]}!")
        if rest & MOVE_RESULT_FAILED:
            return "But it failed!"
        return ""

    def _set_effect_with_chance(self, attacker: int, target: int, move: int, move_effect: int,
                                flags: int, hp_dealt: int) -> None:
        """Cmd_seteffectwithchance: Random() % 100 <= chance is drawn first for
        every move without MOVE_EFFECT_CERTAIN, even with no effect byte; a
        chance of 100 or more (Serene Grace included) calls SetMoveEffect
        with MOVE_EFFECT_CERTAIN."""
        chance = MOVES[move]["secondary_chance"]
        if self.active[attacker].ability == ABILITY["SERENE_GRACE"]:
            chance *= 2
        if move_effect & MOVE_EFFECT_CERTAIN and not flags & MOVE_RESULT_NO_EFFECT:
            self._set_move_effect(attacker, target, move_effect & ~MOVE_EFFECT_CERTAIN, hp_dealt,
                                  certain=True)
        elif self.rng.next() % 100 <= chance and move_effect and not flags & MOVE_RESULT_NO_EFFECT:
            self._set_move_effect(attacker, target, move_effect, hp_dealt, certain=chance >= 100)

    def _set_move_effect(self, attacker: int, target: int, move_effect: int, hp_dealt: int, *,
                         primary: bool = False, certain: bool = False,
                         by_ability: bool = False) -> None:
        """battle_script_commands.c SetMoveEffect for the ported bytes.
        `primary` is seteffectprimary, `certain` MOVE_EFFECT_CERTAIN and
        `by_ability` HITMARKER_STATUS_ABILITY_EFFECT (Synchronize, contact
        abilities). `certain` never reaches the stat changes: they call
        ChangeStatBuffs(value, stat, affectsUser, 0), so Clear Body, White
        Smoke, Keen Eye and Hyper Cutter always block a secondary drop. No
        Safeguard, Substitute or Uproar (not ported)."""
        affects_user = bool(move_effect & MOVE_EFFECT_AFFECTS_USER)
        effect = move_effect & ~MOVE_EFFECT_AFFECTS_USER
        battler = attacker if affects_user else target
        scripting = target if affects_user else attacker  # gBattleScripting.battler
        bm = self.active[battler]
        if bm.ability == ABILITY["SHIELD_DUST"] and not by_ability and not primary and effect <= 9:
            return
        if bm.mon.hp == 0:
            return
        if effect <= PRIMARY_STATUS_MOVE_EFFECT:
            self._set_status1(battler, scripting, attacker, target, effect,
                              primary=primary, certain=certain, by_ability=by_ability)
            return
        if effect == MOVE_EFFECT_FLINCH:
            # status2 branch: already flinched does nothing; Inner Focus
            # prints only for a primary or certain effect; a battler flinches
            # only if it acts later this turn (GetBattlerTurnOrderNum >
            # gCurrentTurnActionNumber).
            if bm.status2 & STATUS2_FLINCHED:
                return
            if bm.ability == ABILITY["INNER_FOCUS"]:
                if primary or certain:
                    self._record_ability(battler)
                    self.say(f"{self.name_with_prefix(battler)}'s {_ability_text(bm.ability)} "
                             "prevents flinching!")
                return
            if self.turn_order.index(battler) > self.action_number:
                bm.status2 |= STATUS2_FLINCHED
            return
        if effect == MOVE_EFFECT_RECOIL_25:
            # BattleScript_MoveEffectRecoil: Struggle ignores Rock Head.
            recoil = max(1, hp_dealt // 4)
            bm.mon.hp = max(0, bm.mon.hp - recoil)
            self.say(f"{self.name_with_prefix(attacker)} is hit with recoil!")
            self._try_faint(attacker)
            return
        stat, change = STAT_FROM_MOVE_EFFECT[effect]
        message = self._change_stat_buffs(battler, attacker, target, stat, change,
                                          certain=False, allow_ptr=False)
        if message is not None:
            self.say(message)

    def _set_status1(self, battler: int, scripting: int, attacker: int, target: int, effect: int,
                     *, primary: bool, certain: bool, by_ability: bool) -> None:
        """SetMoveEffect's status1 branch (MOVE_EFFECT_SLEEP..TOXIC): type and
        ability immunities (Immunity, Water Veil and Limber print only for a
        primary or certain effect; a Poison/Steel or Fire type prints only
        for an ability's effect), then the status (sleep: 2-5 turns from
        (Random() & 3) + 2), its message and the emit; poison, toxic,
        paralysis and burn arm Synchronize (HITMARKER_SYNCHRONISE_EFFECT)."""
        bm = self.active[battler]
        name = self.name_with_prefix(battler)
        loud = primary or certain
        changed = False
        fire, poison, steel, ice = (TYPE_IDS[t] for t in ("FIRE", "POISON", "STEEL", "ICE"))

        def prevented(kind: str, ability: int | None) -> None:
            """BattleScript_{PSN,BRN,PRLZ}Prevention."""
            if ability is not None and not by_ability:
                self._record_ability(battler)
                self.say({"psn": f"{name}'s {_ability_text(ability)} prevents poisoning!",
                          "brn": f"{name}'s {_ability_text(ability)} prevents burns!",
                          "prlz": f"{name}'s {_ability_text(ability)} prevents paralysis!"}[kind])
            elif ability is not None:  # B_MSG_ABILITY_PREVENTS_ABILITY_STATUS
                self._record_ability(battler)
                self.say(f"{self.name_with_prefix(attacker)}'s {_ability_text(self.active[attacker].ability)} "
                         f"prevents {self.name_with_prefix(target)}'s "
                         f"{_ability_text(self.active[target].ability)} from working!")
            else:  # B_MSG_STATUS_HAD_NO_EFFECT
                self.say(f"{self.name_with_prefix(scripting)}'s "
                         f"{_ability_text(self.active[scripting].ability)} had no effect on {name}!")

        if effect == MOVE_EFFECT_SLEEP:
            if not bm.status1 and bm.ability not in (ABILITY["VITAL_SPIRIT"], ABILITY["INSOMNIA"]):
                changed = True
        elif effect in (MOVE_EFFECT_POISON, MOVE_EFFECT_TOXIC):
            typed = bm.has_type(poison) or bm.has_type(steel)
            if bm.ability == ABILITY["IMMUNITY"] and loud:
                prevented("psn", bm.ability)
                return
            if typed and by_ability and loud:
                prevented("psn", None)
                return
            if effect == MOVE_EFFECT_POISON:
                changed = not typed and not bm.status1 and bm.ability != ABILITY["IMMUNITY"]
            elif not bm.status1:
                if not typed:
                    changed = bm.ability != ABILITY["IMMUNITY"]
                else:
                    self.result_flags |= MOVE_RESULT_DOESNT_AFFECT_FOE
        elif effect == MOVE_EFFECT_BURN:
            if bm.ability == ABILITY["WATER_VEIL"] and loud:
                prevented("brn", bm.ability)
                return
            if bm.has_type(fire) and by_ability and loud:
                prevented("brn", None)
                return
            changed = (not bm.has_type(fire) and bm.ability != ABILITY["WATER_VEIL"]
                       and not bm.status1)
        elif effect == MOVE_EFFECT_FREEZE:  # no sun
            changed = (not bm.has_type(ice) and not bm.status1
                       and bm.ability != ABILITY["MAGMA_ARMOR"])
        elif effect == MOVE_EFFECT_PARALYSIS:
            if bm.ability == ABILITY["LIMBER"]:
                if loud:
                    prevented("prlz", bm.ability)
                return
            changed = not bm.status1
        if not changed:
            return
        if effect == MOVE_EFFECT_SLEEP:
            bm.status1 |= (self.rng.next() & 3) + 2
        else:
            bm.status1 |= STATUS1_FOR_MOVE_EFFECT[effect]
        self._emit_status(battler)
        by = f"{self.name_with_prefix(scripting)}'s {_ability_text(self.active[scripting].ability)}"
        self.say({
            MOVE_EFFECT_SLEEP: f"{by} made {name} sleep!" if by_ability else f"{name} fell asleep!",
            MOVE_EFFECT_POISON: f"{by} poisoned {name}!" if by_ability else f"{name} was poisoned!",
            MOVE_EFFECT_BURN: f"{by} burned {name}!" if by_ability else f"{name} was burned!",
            MOVE_EFFECT_FREEZE: f"{by} froze {name} solid!" if by_ability else f"{name} was frozen solid!",
            MOVE_EFFECT_PARALYSIS: (f"{by} paralyzed {name}! It may be unable to move!" if by_ability
                                    else f"{name} is paralyzed! It may be unable to move!"),
            MOVE_EFFECT_TOXIC: f"{name} is badly poisoned!",
        }[effect])
        if effect in (MOVE_EFFECT_POISON, MOVE_EFFECT_TOXIC, MOVE_EFFECT_PARALYSIS, MOVE_EFFECT_BURN):
            self.sync_effect = effect
            self.sync_pending = True

    def _change_stat_buffs(self, battler: int, attacker: int, target: int, stat: int,
                           change: int, *, certain: bool, allow_ptr: bool) -> str | None:
        """battle_script_commands.c ChangeStatBuffs (no Mist, Protect or
        Substitute: not ported). Returns the message printed, or None when the
        change silently did not work (STAT_CHANGE_DIDNT_WORK). Without
        STAT_CHANGE_ALLOW_PTR (the secondary path) a drop at -6 is silent too:
        B_MSG_STAT_WONT_DECREASE equals B_MSG_STAT_WONT_INCREASE (2), so the
        "won't go higher" early return also catches it."""
        bm = self.active[battler]
        name = self.name_with_prefix(battler)
        if change < 0:
            if bm.ability in (ABILITY["CLEAR_BODY"], ABILITY["WHITE_SMOKE"]) and not certain:
                if allow_ptr:
                    self._record_ability(battler)
                    return (f"{name}'s {_ability_text(bm.ability)}"
                            " prevents stat loss!")
                return None
            if bm.ability == ABILITY["KEEN_EYE"] and not certain and stat == STAT_ACC:
                if allow_ptr:
                    self._record_ability(battler)
                return (f"{name}'s KEEN EYE prevents {STAT_NAMES[stat]} loss!" if allow_ptr else None)
            if bm.ability == ABILITY["HYPER_CUTTER"] and not certain and stat == STAT_ATK:
                if allow_ptr:
                    self._record_ability(battler)
                return (f"{name}'s HYPER CUTTER prevents {STAT_NAMES[stat]} loss!" if allow_ptr else None)
            if bm.ability == ABILITY["SHIELD_DUST"] and not allow_ptr:
                return None
            if bm.stages[stat] == MIN_STAT_STAGE:
                if not allow_ptr:
                    return None
                self.result_flags |= MOVE_RESULT_MISSED
                return f"{name}'s {STAT_NAMES[stat]} won't go lower!"
            bm.stages[stat] = max(MIN_STAT_STAGE, bm.stages[stat] + change)
            return f"{name}'s {STAT_NAMES[stat]} {'harshly ' if change == -2 else ''}fell!"
        if bm.stages[stat] == MAX_STAT_STAGE:
            if not allow_ptr:
                return None
            self.result_flags |= MOVE_RESULT_MISSED
            return f"{name}'s {STAT_NAMES[stat]} won't go higher!"
        bm.stages[stat] = min(MAX_STAT_STAGE, bm.stages[stat] + change)
        return f"{name}'s {STAT_NAMES[stat]} {'sharply ' if change == 2 else ''}rose!"

    def _effect_status(self, attacker: int, target: int, move: int, slot: int | None,
                       effect: int) -> None:
        """data/battle_scripts_1.s BattleScript_EffectSleep, EffectPoison,
        EffectToxic and EffectParalyze, each in its own order: attackstring
        and ppreduce, the ability, status and type tests (so whether the
        accuracy is drawn depends on the target), accuracycheck (a miss jumps
        to BattleScript_ButItFailed, which prints the miss), then
        setmoveeffect and seteffectprimary (and resultmessage, except for
        sleep). No Substitute or Safeguard (not ported)."""
        d = self.active[target]
        name = self.name_with_prefix(target)
        self._attack_string(attacker, move, slot)

        def status(bits: int) -> bool:
            return bool(d.status1 & bits) and d.mon.hp != 0  # Cmd_jumpifstatus

        def fail(flag: int = MOVE_RESULT_FAILED) -> None:
            """BattleScript_ButItFailed / BattleScript_NotAffected."""
            self.result_flags |= flag
            self.say(self._result_message(self.result_flags, target, attacker))

        typed = d.has_type(TYPE_IDS["POISON"]) or d.has_type(TYPE_IDS["STEEL"])
        if effect == MOVE_EFFECT_SLEEP:
            if status(STATUS1_SLEEP):
                self.say(f"{name} is already asleep!")
                return
            if d.ability in (ABILITY["INSOMNIA"], ABILITY["VITAL_SPIRIT"]):
                self._record_ability(target)
                self.say(f"{name} stayed awake using its {_ability_text(d.ability)}!")
                return
            if status(STATUS1_ANY):
                return fail()
        elif effect in (MOVE_EFFECT_POISON, MOVE_EFFECT_TOXIC):
            if d.ability == ABILITY["IMMUNITY"]:  # BattleScript_ImmunityProtected
                self._record_ability(target)
                self.say(f"{name}'s {_ability_text(d.ability)} prevents poisoning!")
                return
            if status(STATUS1_POISON) or status(STATUS1_TOXIC_POISON):
                self.say(f"{name} is already poisoned.")
                return
            if effect == MOVE_EFFECT_TOXIC and status(STATUS1_ANY):
                return fail()
            if typed:
                return fail(MOVE_RESULT_DOESNT_AFFECT_FOE)
            if status(STATUS1_ANY):
                return fail()
        else:  # paralysis
            if d.ability == ABILITY["LIMBER"]:  # BattleScript_LimberProtected
                self._record_ability(target)
                self.say(f"{name}'s {_ability_text(d.ability)} prevents paralysis!")
                return
            _, flags = type_calc(0, self.active[attacker], d, move)
            self.result_flags |= flags
            if self.result_flags & MOVE_RESULT_NO_EFFECT:
                return fail()
            if status(STATUS1_PARALYSIS):
                self.say(f"{name} is already paralyzed!")
                return
            if status(STATUS1_ANY):
                return fail()
        if not self._accuracy_hits(attacker, target, move):
            self.result_flags |= MOVE_RESULT_MISSED
            return fail()
        self._set_move_effect(attacker, target, effect, 0, primary=True)
        if effect != MOVE_EFFECT_SLEEP:
            result = self._result_message(self.result_flags, target, attacker)
            if result:
                self.say(result)

    def _effect_focus_energy(self, attacker: int, move: int, slot: int | None) -> None:
        """BattleScript_EffectFocusEnergy: attackstring, ppreduce, already
        pumped -> BattleScript_ButItFailed, else setfocusenergy (no accuracy
        check)."""
        bm = self.active[attacker]
        self._attack_string(attacker, move, slot)
        if bm.status2 & STATUS2_FOCUS_ENERGY:
            self.result_flags |= MOVE_RESULT_FAILED
            self.say("But it failed!")
            return
        bm.status2 |= STATUS2_FOCUS_ENERGY
        self.say(f"{self.name_with_prefix(attacker)} is getting pumped!")

    def _effect_foresight(self, attacker: int, target: int, move: int, slot: int | None) -> None:
        """BattleScript_EffectForesight: accuracycheck (a miss runs
        BattleScript_PrintMoveMissed: attackstring, ppreduce, miss),
        attackstring, ppreduce, setforesight (STATUS2_FORESIGHT on the
        target; its evasion is ignored from then on), the identified text."""
        if not self._accuracy_hits(attacker, target, move):
            self._attack_string(attacker, move, slot)
            self.say(f"{self.name_with_prefix(attacker)}'s attack missed!")
            self.result_flags |= MOVE_RESULT_MISSED
            return
        self._attack_string(attacker, move, slot)
        self.active[target].status2 |= STATUS2_FORESIGHT
        self.say(f"{self.name_with_prefix(attacker)} identified\n"
                 f"{self.name_with_prefix(target)}!")

    def _effect_multi_hit(self, attacker: int, target: int, move: int, slot: int | None) -> None:
        """data/battle_scripts_1.s BattleScript_EffectMultiHit: accuracycheck
        (a miss runs BattleScript_PrintMoveMissed: attackstring, ppreduce,
        miss), attackstring, ppreduce, setmultihitcounter (Random() & 3: 0 or
        1 give 2 or 3 hits, 2 or 3 draw again for 2-5), then the hit loop: per
        hit movevaluescleanup, critcalc, damagecalc, typecalc,
        adjustnormaldamage (Focus Band), datahpupdate, critmessage and a full
        moveend (moveendto MOVEEND_NEXT_TARGET), then decrementmultihit; a
        fainted attacker or target, sleep, or a type immunity ends the loop.
        Then resultmessage, "Hit N time(s)!" unless no effect,
        seteffectwithchance (always draws), tryfaintmon and the trailing
        partial moveend."""
        a, d = self.active[attacker], self.active[target]
        if not self._accuracy_hits(attacker, target, move):
            self._attack_string(attacker, move, slot)
            self.say(f"{self.name_with_prefix(attacker)}'s attack missed!")
            self.result_flags |= MOVE_RESULT_MISSED
            return
        self._attack_string(attacker, move, slot)
        count = self.rng.next() & 3
        if count > 1:
            count = (self.rng.next() & 3) + 2
        else:
            count += 2
        hits = 0
        while True:
            if a.mon.hp == 0 or d.mon.hp == 0 or a.status1 & STATUS1_SLEEP:
                break
            self.result_flags = 0  # movevaluescleanup
            crit = self._crit(attacker, target, move)
            roll = self.rng.next() % 16
            stages = damage_stages(a, d, move, crit=crit, roll=roll,
                                   badges=self.badges if attacker == 0 else frozenset(),
                                   mud_sport=any(self.mud_sport), water_sport=any(self.water_sport))
            dealt, hung_on = self._focus_band(target, stages["final"])
            flags = stages["flags"] | (MOVE_RESULT_FOE_HUNG_ON if hung_on else 0)
            self.result_flags |= flags
            if flags & MOVE_RESULT_NO_EFFECT:  # jumpifmovehadnoeffect
                break
            hp_dealt = min(d.mon.hp, dealt)
            d.mon.hp -= hp_dealt
            if not is_type_physical(MOVES[move]["type_id"]):
                self.special_dmg[target] = hp_dealt
            else:
                self.physical_dmg[target] = hp_dealt
            hits += 1
            if crit:
                self.say("A critical hit!")
            self._move_end(attacker, target, move)
            count -= 1
            if count == 0:
                break
        result = self._result_message(self.result_flags, target)
        if result:
            self.say(result)
        if not self.result_flags & MOVE_RESULT_NO_EFFECT:
            self.say(f"Hit {hits} time(s)!")
        self._set_effect_with_chance(attacker, target, move, 0, self.result_flags, 0)
        self._try_faint(target)
        self._move_end(attacker, target, move, tail=True)
        self.move_end_done = True

    def _effect_sport(self, attacker: int, move: int, slot: int | None, kind: str) -> None:
        """BattleScript_EffectMudSport / EffectWaterSport (they share one
        body): attackstring, ppreduce, settypebasedhalvers (the battler's
        STATUS3_MUDSPORT or WATERSPORT bit; ButItFailed when already set),
        then the table message: "Electricity's power was weakened!" or
        "Fire's power was weakened!"."""
        self._attack_string(attacker, move, slot)
        sports = self.mud_sport if kind == "mud" else self.water_sport
        if sports[attacker]:
            self.say("But it failed!")
            return
        sports[attacker] = True
        self.say("Electricity's power was\nweakened!" if kind == "mud"
                 else "Fire's power was\nweakened!")

    def _effect_stat_up(self, attacker: int, move: int, slot: int | None, stat: int,
                        change: int) -> None:
        """BattleScript_EffectStatUp (and EffectDefenseCurl): no accuracy check."""
        self._attack_string(attacker, move, slot)
        message = self._change_stat_buffs(attacker, attacker, attacker, stat, change,
                                          certain=False, allow_ptr=True)
        if message:
            self.say(message)

    def _effect_stat_down(self, attacker: int, target: int, move: int, slot: int | None,
                          stat: int, amount: int) -> None:
        """BattleScript_EffectStatDown: accuracycheck, attackstring, ppreduce,
        statbuffchange."""
        if not self._accuracy_hits(attacker, target, move):
            self._attack_string(attacker, move, slot)
            self.say(f"{self.name_with_prefix(attacker)}'s attack missed!")
            self.result_flags |= MOVE_RESULT_MISSED
            return
        self._attack_string(attacker, move, slot)
        message = self._change_stat_buffs(target, attacker, target, stat, -amount,
                                          certain=False, allow_ptr=True)
        if message:
            self.say(message)

    # -- fainting, experience, replacement ------------------------------------------

    def _try_faint(self, battler: int) -> None:
        """Cmd_tryfaintmon -> BattleScript_FaintTarget / FaintAttacker
        (cleareffectsonfaint: status1 = 0, emitted)."""
        bm = self.active[battler]
        if bm.mon.hp == 0 and not bm.fainted_shown:
            bm.fainted_shown = True
            if battler == 0:
                self.player_fainted = True  # HITMARKER_PLAYER_FAINTED
            bm.status1 = 0
            self._emit_status(battler)
            bm.flash_fire = False  # FaintClearSetData clears the resource flags
            self.mud_sport[battler] = self.water_sport[battler] = False  # and gStatuses3
            self._clear_last_moves(battler)
            self.say(f"{self.name_with_prefix(battler)} fainted!\\p")

    def _fainted_mon_actions(self):
        """battle_util.c HandleFaintedMonActions: experience for each fainted
        opponent (BattleScript_GiveExp), then BattleScript_HandleFaintedMon for
        each fainted battler (checkteamslost, replacement). Returns True if a
        mon was sent out to replace a fainted one (the remaining actions of the
        turn are then cancelled)."""
        bm = self.active[1]
        if bm.mon.hp == 0 and not bm.exp_given:
            bm.exp_given = True
            yield from self._get_exp()
        replaced = False
        for battler in (0, 1):
            if self.active[battler].mon.hp == 0 and not self.active[battler].faint_handled:
                self.active[battler].faint_handled = True
                if self._check_teams_lost():
                    return replaced
                replaced = (yield from self._replace_fainted(battler)) or replaced
                if self.outcome is not None:
                    return replaced
        return replaced

    def _check_teams_lost(self) -> bool:
        """Cmd_checkteamslost."""
        lost = sum(mon.hp for mon in self.party) == 0
        won = sum(mon.hp for mon in self.enemy_party) == 0
        if lost:
            self.outcome = "lost"
        elif won:
            self.outcome = "won"
        return lost or won

    def _replace_fainted(self, battler: int):
        """BattleScript_HandleFaintedMon for the player's side in a wild battle:
        "Use next POKéMON?"; No tries to run (jumpifplayerran ->
        TryRunFromBattle), and on failure the party screen opens anyway."""
        if battler == 1:
            raise Refused("a wild battle has one opponent")
        self.say("Use next POKéMON?")
        choices = [f"switch:{i}" for i in self._switch_targets()]
        self.prompt = "next"
        answer = yield choices + (["run"] if not self.trainer else [])
        self.prompt = None
        if answer == "run":
            if self._try_run():
                self.outcome = "ran"
                self.say(self._flee_text())
                return False
            self.say("Can't escape!\\p")
            self.prompt = "send_out"
            answer = yield choices
            self.prompt = None
        self._send_out(0, int(answer.partition(":")[2]))
        self._reset_player_fainted()
        return True

    def _reset_player_fainted(self) -> None:
        """BattleScript_FaintedMonSendOutNew's resetplayerfainted
        (VARIOUS_RESET_PLAYER_FAINTED): in a single trainer battle, once both
        active mons are alive the player's faint bit is cleared."""
        if self.trainer and self.active[0].mon.hp != 0 and self.active[1].mon.hp != 0:
            self.player_fainted = False

    def _get_exp(self):
        """battle_script_commands.c Cmd_getexp for the fainted opponent."""
        foe = self.active[1].mon
        participants = [i for i, mon in enumerate(self.party)
                        if mon.hp and self.sent_in & (1 << i)]
        calculated = (SPECIES[foe.species]["exp_yield"] * foe.level // 7) & 0xFFFF
        share = calculated // len(participants) if participants else calculated
        if share == 0:
            share = 1
        for index, mon in enumerate(self.party):
            if not self.sent_in & (1 << index) or mon.level == MAX_LEVEL or not mon.hp:
                continue
            gained = share
            hold, _ = hold_effect(mon.held_item)
            if hold == "LUCKY_EGG":
                gained = gained * 150 // 100
            if self.trainer:
                gained = gained * 150 // 100
            if gained > 0x7FFF:
                raise Refused("experience above 32767 (s16 in Task_GiveExpToMon)")
            self.say(f"{mon.name} gained {gained} EXP. Points!\\p")
            mon_gain_evs(mon, foe.species)
            yield from self._give_exp(index, gained)

    def _give_exp(self, index: int, gained: int):
        """battle_controller_player.c Task_GiveExpToMon, one level at a time,
        each level running BattleScript_LevelUp."""
        mon = self.party[index]
        while gained > 0 and mon.level < MAX_LEVEL:
            next_exp = exp_for_level(mon.species, mon.level + 1)
            if mon.exp + gained >= next_exp:
                gained -= next_exp - mon.exp
                mon.exp = next_exp
                recalculate_stats(mon)
                self.leveled_up.add(index)
                self.say(f"{mon.name} grew to LV. {mon.level}!")
                yield from self._learn_level_moves(index)
            else:
                mon.exp += gained
                gained = 0

    def _learn_level_moves(self, index: int):
        """Cmd_handlelearnnewmove / pokemon.c MonTryLearningNewMove: every move
        at exactly the new level, in table order. A full moveset asks."""
        mon = self.party[index]
        for learn_level, move in LEARNSETS[mon.species]:
            if learn_level != mon.level or move in mon.moves:
                continue
            if move not in learnable_moves():
                if self.play_on:
                    continue
                raise Refused(f"{mon.name} would learn {MOVES[move]['name']} "
                              f"({MOVES[move]['effect']}), not ported")
            name = MOVES[move]["name"]
            if len(mon.moves) < 4:
                mon.moves.append(move)
                mon.pp.append(MOVES[move]["pp"])
                self.say(f"{mon.name} learned {name}!")
                continue
            self.say(f"{mon.name} is trying to learn {name}.")
            self.say(f"But, {mon.name} can't learn more than four moves.")
            self.say(f"Delete a move to make room for {name}?")
            answer = yield [f"learn:{slot}" for slot in range(4)] + ["learn:no"]
            if answer == "learn:no":
                self.say(f"Stop learning {name}?")
                self.say(f"{mon.name} did not learn {name}.")
                continue
            slot = int(answer.partition(":")[2])
            old = MOVES[mon.moves[slot]]["name"]
            mon.moves[slot] = move
            mon.pp[slot] = MOVES[move]["pp"]
            mon.pp_bonuses &= ~(3 << (2 * slot))
            self.say("1, 2, and… … … Poof!")
            self.say(f"{mon.name} forgot {old}.")
            self.say("And…")
            self.say(f"{mon.name} learned {name}!")

    def _finish(self) -> None:
        """HandleEndTurn_BattleWon / BattleLost (text only; money, whiteout and
        evolution belong to the game layer)."""
        if self.outcome == "lost":
            self.say(f"{self.player_name} is out of usable POKéMON!")
            self.say(f"{self.player_name} whited out!")


def accuracy_calc(move: int, buff: int, attacker_ability: int) -> int:
    """Cmd_accuracycheck's `calc` (u16): sAccuracyStageRatios, then Compound
    Eyes x1.3 and Hustle x0.8 (physical types), truncating each step."""
    num, den = ACCURACY_STAGE_RATIOS[buff]
    calc = (num * MOVES[move]["accuracy"]) & 0xFFFF
    calc //= den
    if attacker_ability == ABILITY["COMPOUND_EYES"]:
        calc = (calc * 130 // 100) & 0xFFFF
    if attacker_ability == ABILITY["HUSTLE"] and is_type_physical(MOVES[move]["type_id"]):
        calc = (calc * 80 // 100) & 0xFFFF
    return calc


def crit_stage_of(attacker: BattleMon, move: int) -> int:
    """Cmd_critcalc's critChance before clamping (Scope Lens and Lucky Punch
    are held items no species here holds)."""
    effect = MOVES[move]["effect"]
    return (2 * bool(attacker.status2 & STATUS2_FOCUS_ENERGY)
            + (effect == "EFFECT_HIGH_CRITICAL") + (effect == "EFFECT_SKY_ATTACK")
            + (effect == "EFFECT_BLAZE_KICK") + (effect == "EFFECT_POISON_TAIL"))


STATUS2_FOCUS_ENERGY = 1 << 20
MAX_TOTAL_EVS = 510
MAX_PER_STAT_EVS = 255


def mon_gain_evs(mon: Mon, defeated_species: int) -> None:
    """pokemon.c MonGainEVs (no Macho Brace: no species here holds one). A Mon
    has no Pokérus (CheckPartyHasHadPokerus doubles the EVs): FireRed never
    infects a mon (RandomlyGivePartyPokerus and PartySpreadPokerus are
    stubs), so only a mon that caught it in another game could have it, and
    a Mon must not be built from such a mon."""
    evs = list(mon.evs)
    total = sum(evs)
    yields = SPECIES[defeated_species]["ev_yield"]  # hp, atk, def, spe, spa, spd
    for i in range(6):
        if total >= MAX_TOTAL_EVS:
            break
        increase = yields[i]
        if total + increase > MAX_TOTAL_EVS:
            increase = increase + MAX_TOTAL_EVS - (total + increase)
        if evs[i] + increase > MAX_PER_STAT_EVS:
            increase = (increase + MAX_PER_STAT_EVS) - (evs[i] + increase)
        evs[i] += increase
        total += increase
    mon.evs = tuple(evs)


class WildBattle(Battle):
    """A wild battle. The constructor runs what the game does before the first
    action menu: SetWildMonHeldItem's Random() % 100, then
    TryDoEventsBeforeFirstTurn. `resume=True` starts at the action menu of
    a battle already under way (for checks from saved states)."""

    def __init__(self, player: list[Mon], enemy: Mon, bag: dict[int, int], rng, **kwargs) -> None:
        if not kwargs.get("resume"):
            self._wild_held_item(enemy, rng)
        super().__init__(player, [enemy], bag, rng, **kwargs)

    @staticmethod
    def _wild_held_item(enemy: Mon, rng) -> None:
        """pokemon.c SetWildMonHeldItem (a wild, non-PokeDude, non-legendary
        battle): one Random() % 100, then common == rare gives that item, else
        > 44 common and > 94 rare. An item whose effect is not ported is
        refused by check_supported when the battle is built."""
        rnd = rng.next() % 100
        common, rare = SPECIES[enemy.species]["held_items"]
        if common == rare:
            enemy.held_item = common
        elif rnd > 44:
            enemy.held_item = common if rnd <= 94 else rare

    def _run(self, resume: bool):
        if not resume:
            self.say(f"Wild {self.active[1].mon.name} appeared!")
            self.say(f"Go! {self.active[0].mon.name}!")
        return (yield from super()._run(resume))


# ---------------------------------------------------------------------------
# A4: trainer battles
# ---------------------------------------------------------------------------

AI_SCRIPT_CHECK_BAD_MOVE = 1 << 0
AI_SCRIPT_CHECK_VIABILITY = 1 << 1
AI_SCRIPT_TRY_TO_FAINT = 1 << 2
PORTED_AI_FLAGS = AI_SCRIPT_CHECK_BAD_MOVE | AI_SCRIPT_CHECK_VIABILITY | AI_SCRIPT_TRY_TO_FAINT
AI_USER = 1
MAX_MON_MOVES = 4
PARTY_SIZE = 6
MOVE_UNAVAILABLE = 0xFFFF
NO_BATTLER = 0xFF
MOVE_POWER_DISCOURAGED, MOVE_NOT_MOST_POWERFUL, MOVE_MOST_POWERFUL = 0, 1, 2
AI_EFFECTIVENESS = {240: 160, 120: 80, 30: 20, 15: 10}  # Cmd_if_type_effectiveness remaps (STAB)
# battle_ai_script_commands.c sDiscouragedPowerfulMoveEffects.
DISCOURAGED_POWERFUL_EFFECTS = frozenset((
    "EFFECT_EXPLOSION", "EFFECT_DREAM_EATER", "EFFECT_RAZOR_WIND", "EFFECT_SKY_ATTACK",
    "EFFECT_RECHARGE", "EFFECT_SKULL_BASH", "EFFECT_SOLAR_BEAM", "EFFECT_SPIT_UP",
    "EFFECT_FOCUS_PUNCH", "EFFECT_SUPERPOWER", "EFFECT_ERUPTION", "EFFECT_OVERHEAT"))
EFFECT_IDS = {info["effect"]: info["effect_id"] for info in MOVES.values()}
ABSORBING_ABILITY = {TYPE_IDS["FIRE"]: ABILITY["FLASH_FIRE"], TYPE_IDS["WATER"]: ABILITY["WATER_ABSORB"],
                     TYPE_IDS["ELECTRIC"]: ABILITY["VOLT_ABSORB"]}
# battle_main.c gTrainerMoneyTable: prize = 4 * last party mon's level * value.
TRAINER_MONEY = {"LEADER": 25, "ELITE_FOUR": 25, "PKMN_PROF": 25, "RIVAL_EARLY": 4, "RIVAL_LATE": 9, "CHAMPION": 25, "YOUNGSTER": 4, "BUG_CATCHER": 3, "HIKER": 9, "BIRD_KEEPER": 6, "PICNICKER": 5, "SUPER_NERD": 6, "FISHERMAN": 9, "TEAM_ROCKET": 8, "LASS": 4, "BEAUTY": 18, "BLACK_BELT": 6, "CUE_BALL": 6, "CHANNELER": 8, "ROCKER": 6, "GENTLEMAN": 18, "BURGLAR": 22, "SWIMMER_M": 1, "ENGINEER": 12, "JUGGLER": 10, "SAILOR": 8, "COOLTRAINER": 9, "POKEMANIAC": 12, "TAMER": 10, "CAMPER": 5, "PSYCHIC": 5, "BIKER": 5, "GAMER": 18, "SCIENTIST": 12, "CRUSH_GIRL": 6, "TUBER": 1, "PKMN_BREEDER": 7, "PKMN_RANGER": 9, "AROMA_LADY": 7, "RUIN_MANIAC": 12, "LADY": 50, "PAINTER": 4, "TWINS": 3, "YOUNG_COUPLE": 7, "SIS_AND_BRO": 1, "COOL_COUPLE": 6, "CRUSH_KIN": 6, "SWIMMER_F": 1, "PLAYER": 1}  # noqa: E501 (FireRed classes; the Ruby/Sapphire rows are left out)


def _if_effect_jumps(script: dict) -> dict[int, tuple[dict, int]]:
    """Each `if_effect` pc -> (effect -> branch pc, fallthrough pc) for the run
    of consecutive `if_effect` commands starting there.  `if_effect` only
    compares the considered move's effect (no result, RNG or score), so a run
    is one lookup: the first match in order wins, built back to front so an
    earlier pc overrides a later one.  Every pc gets a table, as a branch can
    land inside a run.  AI_CheckBadMove's two runs (109 and 121 commands) were
    most of the interpreter's work."""
    jumps: dict[int, tuple[dict, int]] = {}
    for pc in sorted(script, reverse=True):
        entry = script[pc]
        if entry[0] != "if_effect":
            continue
        later, fallthrough = jumps.get(pc + 1, ({}, pc + 1))
        jumps[pc] = ({**later, entry[1]: entry[-1][1]}, fallthrough)
    return jumps


AI_IF_EFFECT_JUMPS = _if_effect_jumps(AI_SCRIPT)


def _s8(value: int) -> int:
    value &= 0xFF
    return value - 0x100 if value & 0x80 else value


def ai_type_calc(move: int, species: int, ability: int) -> int:
    """battle_script_commands.c AI_TypeCalc: result flags of `move` against a
    species' types (Foresight row skipped). Levitate and Wonder Guard targets
    cannot occur (abilities refused)."""
    if move == MOVE_STRUGGLE:
        return 0
    if ability in (ABILITY["LEVITATE"], ABILITY["WONDER_GUARD"]):
        raise Refused("AI_TypeCalc against Levitate / Wonder Guard is not ported")
    names = SPECIES[species]["battle_types"]
    flags = 0
    for multiplier in type_effect_steps(MOVES[move]["type_id"], (TYPE_IDS[names[0]], TYPE_IDS[names[1]]), False):
        _, flags = modulate_by_type(40, multiplier, flags, MOVES[move]["power"])
    return flags


class TrainerBattle(Battle):
    """A single trainer battle: no run; the trainer's AI (battle_ai_script_
    commands.c, data/battle_ai_scripts.s) chooses moves, may switch
    (battle_ai_switch_items.c ShouldSwitch) and picks the next mon after a
    faint (GetMostSuitableMonToSwitchInto); prize money on a win.

    `ai_flags` is gTrainers[].aiFlags; only AI_SCRIPT_CHECK_BAD_MOVE,
    AI_SCRIPT_CHECK_VIABILITY and AI_SCRIPT_TRY_TO_FAINT are ported. `items`
    is gTrainers[].items: AI_TrySwitchOrUseItem calls ShouldUseItem in every
    trainer battle, whatever the AI flags, and that is not ported, so a
    trainer with items is refused (with none it uses nothing and draws
    nothing). Double battles and the first (Oak's lab) battle are not ported.
    `trainer_class` is the TRAINER_CLASS_* suffix (money), `class_name` the
    displayed class. `shift=True` is the SHIFT battle style (the game's
    default): after the trainer's mon faints the game may ask the SHIFT
    question (see `_replace_fainted`)."""

    trainer = True

    def __init__(self, player: list[Mon], party: list[Mon], ai_flags: int, bag: dict[int, int], rng,
                 *, trainer_class: str, trainer_name: str, class_name: str | None = None,
                 lose_text: tuple[str, ...] = (), shift: bool = True, items: tuple[int, ...],
                 **kwargs) -> None:
        if any(items):
            raise Refused("trainer items (ShouldUseItem) are not ported")
        if ai_flags & ~PORTED_AI_FLAGS:
            raise Refused(f"AI flags {ai_flags:#x}: only CHECK_BAD_MOVE, CHECK_VIABILITY and "
                          "TRY_TO_FAINT are ported")
        if trainer_class not in TRAINER_MONEY:
            raise Refused(f"trainer class {trainer_class!r} is not in gTrainerMoneyTable")
        if not 1 <= len(party) <= PARTY_SIZE:
            raise ValueError("a trainer party has 1-6 mons")
        self.ai_flags = ai_flags
        self.trainer_class = trainer_class
        self.trainer_name = trainer_name
        self.class_name = class_name or trainer_class.replace("_", " ")
        self.lose_text = tuple(lose_text)
        self.shift = shift
        self.prize_money = 0
        # BATTLE_HISTORY->abilities[B_SIDE_PLAYER] (RecordAbilityBattle, one per side).
        self.known_player_ability = 0
        self.ai_scores: list[int] = []
        self.ai_simulated_rng: list[int] = []
        self._switched_this_turn = False
        super().__init__(player, party, bag, rng, **kwargs)

    def _trainer_title(self) -> str:
        return f"{self.class_name} {self.trainer_name}"

    def _run(self, resume: bool):
        if not resume:
            self.say(f"{self._trainer_title()} would like to battle!")
            self.say(f"{self._trainer_title()} sent out {self.active[1].mon.name}!")
            self.say(f"Go! {self.active[0].mon.name}!")
        yield from super()._run(resume)

    def _before_first_turn(self) -> None:
        """battle_controllers.c SetUpBattleVars -> BattleAI_HandleItemUseBeforeAISetup
        -> BattleAI_SetupAIData (four simulatedRNG draws) at battle start, then
        TryDoEventsBeforeFirstTurn. (CreateNPCTrainerParty's OT-id draws happen
        before; the party is given, so they are not drawn here.)"""
        for _ in range(MAX_MON_MOVES):
            self.rng.next()
        super()._before_first_turn()

    # -- action selection (battle_main.c HandleTurnActionSelectionState) ----------

    def _enemy_choose(self):
        """OpponentHandleChooseAction (AI_TrySwitchOrUseItem: ShouldSwitch,
        then ShouldUseItem, which with no trainer items returns FALSE without
        a draw), then AreAllMovesUnusable (Struggle, no AI) or
        OpponentHandleChooseMove (the AI)."""
        self._switched_this_turn = False
        target = self._ai_should_switch()
        if target is not None:
            self._switched_this_turn = True
            return ("switch", target)
        return super()._enemy_choose()

    def _opponent_choose_move(self) -> int:
        slot = self._ai_choose_move()
        if slot >= len(self.active[1].mon.moves):
            # The tie-break has no empty-slot guard: with every score 0 it can
            # pick a slot with no move (MOVE_NONE), which is not ported.
            raise Refused("the AI chose an empty move slot")
        return slot

    # -- BattleAI_SetupAIData / BattleAI_ChooseMoveOrAction -------------------------

    def _ai_choose_move(self) -> int:
        bm = self.active[1]
        mon = bm.mon
        moves = mon.moves + [0] * (MAX_MON_MOVES - len(mon.moves))
        pp = mon.pp + [0] * (MAX_MON_MOVES - len(mon.pp))
        scores = [100] * MAX_MON_MOVES
        self._ai_damage_cache = {}
        self._ai_effect_cache = {}
        self._ai_power_damages = None
        simulated = []
        for slot in range(MAX_MON_MOVES):
            if moves[slot] == 0 or pp[slot] == 0:  # CheckMoveLimitations
                scores[slot] = 0
            simulated.append(100 - self.rng.next() % 16)
        self.ai_simulated_rng = simulated
        self._ai_result = 0  # BattleAI_SetupAIData clears the thinking struct
        logic = 0
        flags = self.ai_flags
        while flags:
            if flags & 1:
                for slot in range(MAX_MON_MOVES):
                    considered = moves[slot] if pp[slot] else 0
                    if considered == 0:
                        scores[slot] = 0
                        continue
                    self._ai_run_script(AI_SCRIPT_ENTRIES[1 << logic], slot, considered, moves, scores)
            flags >>= 1
            logic += 1
        self.ai_scores = list(scores)
        # The tie-break counts a new best twice (pret quirk, kept).
        best = scores[0]
        considered_slots = [0]
        for slot in range(1, MAX_MON_MOVES):
            if best < scores[slot]:
                best = scores[slot]
                considered_slots = [slot]
            if best == scores[slot]:
                considered_slots.append(slot)
        return considered_slots[self.rng.next() % len(considered_slots)]

    def _ai_run_script(self, pc: int, slot: int, considered: int, moves: list[int],
                       scores: list[int]) -> None:
        """BattleAI_DoAIProcessing for one move: run commands until `end`."""
        a, t = self.active[1], self.active[0]  # gBattlerAttacker, gBattlerTarget
        result = self._ai_result  # funcResult: kept across moves and scripts
        effect = MOVES[considered]["effect"]

        while True:
            run = AI_IF_EFFECT_JUMPS.get(pc)
            if run is not None:
                pc = run[0].get(effect, run[1])
                continue
            entry = AI_SCRIPT[pc]
            op = entry[0]
            jump = None
            if op == "end":
                break
            if op == "goto":
                pc = entry[1][1]
                continue
            if op == "score":
                scores[slot] = max(0, _s8(scores[slot] + entry[1]))
            elif op == "if_random_less_than":
                jump = self.rng.next() % 256 < entry[1]
            elif op in ("if_hp_less_than", "if_hp_more_than", "if_hp_equal",
                        "if_hp_not_equal"):
                bm = a if entry[1] == AI_USER else t
                value = 100 * bm.mon.hp // bm.mon.stats["max_hp"]
                target = entry[2]
                if op == "if_hp_less_than":
                    jump = value < target
                elif op == "if_hp_more_than":
                    jump = value > target
                elif op == "if_hp_equal":
                    jump = value == target
                else:
                    jump = value != target
            elif op in ("if_status", "if_not_status"):
                bm = a if entry[1] == AI_USER else t
                jump = bool(bm.status1 & entry[2]) == (op == "if_status")
            elif op in ("if_status2", "if_not_status2"):
                bm = a if entry[1] == AI_USER else t
                jump = bool(bm.status2 & entry[2]) == (op == "if_status2")
            elif op in ("if_status3", "if_not_status3"):
                jump = op == "if_not_status3"  # gStatuses3: nothing ported sets a bit
            elif op in ("if_side_affecting", "if_not_side_affecting"):
                jump = op == "if_not_side_affecting"  # gSideStatuses: none ported
            elif op in ("if_less_than", "if_more_than", "if_equal", "if_not_equal",
                        "if_equal_", "if_not_equal_"):
                byte = entry[1] & 0xFF
                if op == "if_less_than":
                    jump = result < byte
                elif op == "if_more_than":
                    jump = result > byte
                elif op in ("if_equal", "if_equal_"):
                    jump = result == byte
                else:
                    jump = result != byte
            elif op in ("if_move", "if_not_move"):
                jump = (considered == entry[1]) == (op == "if_move")
            elif op in ("if_in_bytes", "if_not_in_bytes"):
                found = False
                for value in entry[1]:
                    if value == -1 or value == 0xFF:
                        break
                    if isinstance(value, str):
                        if value.startswith("?") or value not in EFFECT_IDS:
                            raise Refused(f"AI table entry {value} is not ported")
                        value = EFFECT_IDS[value]
                    if result == value:
                        found = True
                        break
                jump = found == (op == "if_in_bytes")
            elif op == "get_type":
                which = entry[1]
                if which == 0:
                    result = t.types[0]
                elif which == 1:
                    result = a.types[0]
                elif which == 2:
                    result = t.types[1]
                elif which == 3:
                    result = a.types[1]
                else:
                    result = MOVES[considered]["type_id"]
            elif op == "get_how_powerful_move_is":
                result = self._ai_how_powerful(slot, considered, moves)
            elif op == "get_last_used_move":
                result = self.last_moves[1 if entry[1] == AI_USER else 0]
            elif op == "if_would_go_first":
                jump = self._strikes_first(1, 0, None, None) == entry[1]
            elif op == "get_ability":
                result = self._ai_get_ability(entry[1])
            elif op == "if_type_effectiveness":
                damage = self._ai_effect_cache.get(considered)
                if damage is None:
                    damage, _ = type_calc(40, a, t, considered)
                    self._ai_effect_cache[considered] = damage
                jump = (AI_EFFECTIVENESS.get(damage, damage) & 0xFF) == entry[1]
            elif op in ("if_effect", "if_not_effect"):
                jump = (effect == entry[1]) == (op == "if_effect")
            elif op in ("if_stat_level_less_than", "if_stat_level_more_than",
                        "if_stat_level_equal", "if_stat_level_not_equal"):
                bm = a if entry[1] == AI_USER else t
                stage = bm.stages[entry[2]]
                target = entry[3]
                if op == "if_stat_level_less_than":
                    jump = stage < target
                elif op == "if_stat_level_more_than":
                    jump = stage > target
                elif op == "if_stat_level_equal":
                    jump = stage == target
                else:
                    jump = stage != target
            elif op in ("if_can_faint", "if_cant_faint"):
                if MOVES[considered]["power"] < 2:
                    jump = False
                else:
                    faints = t.mon.hp <= self._ai_damage(considered, self.ai_simulated_rng[slot])
                    jump = faints == (op == "if_can_faint")
            elif op == "if_has_move_with_effect":
                # Cmd_if_has_move_with_effect: AI_TARGET always jumps (BUGFIX
                # off: the loop's result is never looked at).
                jump = entry[1] != AI_USER or any(
                    m and MOVES[m]["effect"] == entry[2] for m in a.mon.moves)
            elif op in ("if_user_has_no_attacking_moves", "if_user_has_attacking_move"):
                attacking = any(m and MOVES[m]["power"] != 0 for m in a.mon.moves)
                jump = attacking == (op == "if_user_has_attacking_move")
            elif op == "get_move_power_from_result":
                result = MOVES[result]["power"] if result in MOVES else 0
            elif op == "get_move_type_from_result":
                result = MOVES[result]["type_id"] if result in MOVES else 0
            elif op == "get_move_effect_from_result":
                result = MOVES[result]["effect_id"] if result in MOVES else 0
            else:
                raise Refused(f"AI command {op} is not ported")
            if jump is None:
                pc += 1
            elif jump:
                pc = entry[-1][1]
            else:
                pc += 1
        self._ai_result = result

    def _ai_damage(self, move: int, simulated_rng: int) -> int:
        """AI_CalcDmg + TypeCalc, times simulatedRNG / 100, at least 1."""
        cache = self._ai_damage_cache
        key = (move, simulated_rng)
        hit = cache.get(key)
        if hit is None:
            a, t = self.active[1], self.active[0]
            damage = base_damage(a, t, move, crit=False, badges=self.badges,
                                 mud_sport=any(self.mud_sport), water_sport=any(self.water_sport))
            damage, _ = type_calc(damage, a, t, move)
            hit = max(1, damage * simulated_rng // 100)
            cache[key] = hit
        return hit

    def _ai_how_powerful(self, slot: int, considered: int, moves: list[int]) -> int:
        """Cmd_get_how_powerful_move_is."""
        if MOVES[considered]["power"] <= 1 or MOVES[considered]["effect"] in DISCOURAGED_POWERFUL_EFFECTS:
            return MOVE_POWER_DISCOURAGED
        damages = self._ai_power_damages
        if damages is None:
            damages = []
            for checked in range(MAX_MON_MOVES):
                move = moves[checked]
                if (move and MOVES[move]["effect"] not in DISCOURAGED_POWERFUL_EFFECTS
                        and MOVES[move]["power"] > 1):
                    damages.append(self._ai_damage(move, self.ai_simulated_rng[checked]))
                else:
                    damages.append(0)
            self._ai_power_damages = damages
        if any(damage > damages[slot] for damage in damages):
            return MOVE_NOT_MOST_POWERFUL
        return MOVE_MOST_POWERFUL

    def _ai_get_ability(self, who: int) -> int:
        """Cmd_get_ability (BUGFIX off: one recorded ability for the player's
        side; otherwise a guess, Random() % 2 when the species has two)."""
        if who == AI_USER:
            return self.active[1].ability
        if self.known_player_ability:
            return self.known_player_ability
        bm = self.active[0]
        abilities = SPECIES[bm.mon.species]["abilities"]
        if abilities[0]:
            if abilities[1]:
                return abilities[0] if self.rng.next() % 2 else abilities[1]
            return abilities[0]
        return abilities[1]

    def _record_ability(self, battler: int) -> None:
        if battler == 0:
            self.known_player_ability = self.active[0].ability

    # -- battle_ai_switch_items.c ------------------------------------------------------

    def _ai_should_switch(self) -> int | None:
        """ShouldSwitch for a single battle. Wrapping, Ingrain, Shadow Tag,
        Arena Trap, Magnet Pull, Perish Song and Wonder Guard cannot arise
        from what is ported; a sleeping Natural Cure holder (ShouldSwitchIf
        NaturalCure) is refused."""
        available = [i for i, mon in enumerate(self.enemy_party)
                     if mon.hp and i != self.active_index[1]]
        if not available:
            return None
        # FindMonThatAbsorbsOpponentsMove: only when no super-effective move
        # exists (a draw), after the last landed move; one Random() & 1 per
        # candidate with the absorbing ability (the mon is switched in).
        if not (self._ai_has_super_effective(no_rng=True) and self.rng.next() % 3):
            landed = self.last_landed[1]
            if landed not in (0, MOVE_UNAVAILABLE) and MOVES[landed]["power"]:
                absorbing = ABSORBING_ABILITY.get(MOVES[landed]["type_id"])
                if absorbing is not None and self.active[1].ability != absorbing:
                    for index in available:
                        if self.enemy_party[index].ability == absorbing and self.rng.next() & 1:
                            return index
        bm = self.active[1]
        if (bm.status1 & STATUS1_SLEEP and bm.ability == ABILITY["NATURAL_CURE"]
                and bm.mon.hp >= bm.mon.stats["max_hp"] // 2):
            # ShouldSwitchIfNaturalCure: its draws, switch target
            # (GetMostSuitableMonToSwitchInto for a live battler) and the
            # gBattleMoves[0xFFFF] read are not ported.
            raise Refused("the AI's Natural Cure switch is not ported")
        if self._ai_has_super_effective(no_rng=False) or self._ai_stats_raised():
            return None
        for flags, modulo in ((MOVE_RESULT_DOESNT_AFFECT_FOE, 2), (MOVE_RESULT_NOT_VERY_EFFECTIVE, 3)):
            target = self._ai_find_mon_with_flags(flags, modulo, available)
            if target is not None:
                return target
        return None

    def _ai_has_super_effective(self, *, no_rng: bool) -> bool:
        """HasSuperEffectiveMoveAgainstOpponents."""
        player = self.active[0]
        for move in self.active[1].mon.moves:
            if move and ai_type_calc(move, player.mon.species, player.ability) & MOVE_RESULT_SUPER_EFFECTIVE:
                if no_rng or self.rng.next() % 10:
                    return True
        return False

    def _ai_stats_raised(self) -> bool:
        """AreStatsRaised: u8 sum of stages above 6, more than 3."""
        return sum(stage - DEFAULT_STAT_STAGE for stage in self.active[1].stages
                   if stage > DEFAULT_STAT_STAGE) & 0xFF > 3

    def _ai_find_mon_with_flags(self, flags: int, modulo: int, available: list[int]) -> int | None:
        """FindMonWithFlagsAndSuperEffective."""
        landed = self.last_landed[1]
        hit_by = self.last_hit_by[1]
        if landed in (0, MOVE_UNAVAILABLE) or hit_by == NO_BATTLER or MOVES[landed]["power"] == 0:
            return None
        for index in available:
            mon = self.enemy_party[index]
            if not ai_type_calc(landed, mon.species, mon.ability) & flags:
                continue
            hitter = self.active[hit_by]
            for move in mon.moves:
                if (move and ai_type_calc(move, hitter.mon.species, hitter.ability) & MOVE_RESULT_SUPER_EFFECTIVE
                        and self.rng.next() % modulo == 0):
                    return index
        return None

    def _most_suitable_mon(self) -> int:
        """GetMostSuitableMonToSwitchInto for a fainted opponent: best type
        matchup against the player's battle types that also has a
        super-effective move; else the most "damage" (computed with the stale
        gCurrentMove and the fainted battler's data, u8 best: pret quirks kept)."""
        if self._switched_this_turn:
            raise Refused("a mon switched in by the AI fainted the same turn "
                          "(stale monToSwitchIntoId) is not ported")
        player = self.active[0]
        fainted = self.active[1]
        candidates = [i for i, mon in enumerate(self.enemy_party)
                      if mon.hp and i != self.active_index[1]]
        invalid = set()
        while True:
            best_dmg, best = 0, PARTY_SIZE
            for index in candidates:
                if index in invalid:
                    continue
                names = SPECIES[self.enemy_party[index].species]["battle_types"]
                types = (TYPE_IDS[names[0]], TYPE_IDS[names[1]])
                type_dmg = 10
                for attack_type in player.types:
                    for multiplier in type_effect_steps(attack_type, types, False):
                        type_dmg = (type_dmg * multiplier // 10) & 0xFF
                if best_dmg < type_dmg:
                    best_dmg, best = type_dmg, index
            if best == PARTY_SIZE:
                break
            for move in self.enemy_party[best].moves:
                if move and type_calc(40, fainted, player, move)[1] & MOVE_RESULT_SUPER_EFFECTIVE:
                    return best
            invalid.add(best)
        best_dmg, best = 0, PARTY_SIZE
        for index in candidates:
            for move in self.enemy_party[index].moves + [0] * (MAX_MON_MOVES - len(self.enemy_party[index].moves)):
                damage = 0
                if move and MOVES[move]["power"] != 1:
                    damage = base_damage(fainted, player, self.current_move, crit=False, badges=self.badges)
                    damage, _ = type_calc(damage, fainted, player, move)
                if best_dmg < damage:
                    best_dmg, best = damage & 0xFF, index
        if best == PARTY_SIZE:
            raise Refused("GetMostSuitableMonToSwitchInto found no mon")
        return best

    # -- fainting, switching, the end ----------------------------------------------------

    def _replace_fainted(self, battler: int):
        """BattleScript_HandleFaintedMon in a trainer battle: the player picks
        a mon (no "Use next POKéMON?"); the trainer's AI picks its next mon,
        and in SHIFT style the player may switch first."""
        if battler == 0:
            self.prompt = "send_out"
            answer = yield [f"switch:{i}" for i in self._switch_targets()]
            self.prompt = None
            self._send_out(0, int(answer.partition(":")[2]))
            self._reset_player_fainted()
            return True
        index = self._most_suitable_mon()
        if self.shift and not self.player_fainted and self._switch_targets():
            # The SHIFT block: jumpifword HITMARKER_PLAYER_FAINTED,
            # jumpifbyte sBATTLE_STYLE, jumpifcantswitch all passed.
            # printstring STRINGID_ENEMYABOUTTOSWITCHPKMN (two pages, \p),
            # then yesnobox: YES opens the party screen (the game layer),
            # whose pick switches the player's mon first; NO keeps it.
            self.say(f"{self._trainer_title()} is\n"
                     f"about to use {self.enemy_party[index].name}."
                     f"\\pWill {self.player_name} change\nPOKéMON?")
            self.prompt = "shift"
            answer = yield ["keep"] + [f"switch:{i}"
                                       for i in self._switch_targets()]
            self.prompt = None
            if answer != "keep":
                self._handle_switch(int(answer.partition(":")[2]))
        self._send_out(1, index)
        self._reset_player_fainted()
        return True

    def _handle_enemy_switch(self, index: int) -> None:
        """BattleScript_ActionSwitch for the opponent (no Pursuit)."""
        self.say(f"{self._trainer_title()} withdrew {self.active[1].mon.name}!")
        self._switch_out_abilities(1)
        self._send_out(1, index)

    def _finish(self) -> None:
        """BattleScript_LocalTrainerBattleWon: defeat line, lose text, then
        Cmd_getmoneyreward (4 * last party mon's level * class value;
        moneyMultiplier 1, Amulet Coin being a held item). A loss is left to
        the game layer (money lost and white-out are not ported here)."""
        if self.outcome == "won":
            self.say(f"Player defeated {self._trainer_title()}!")
            for line in self.lose_text:
                self.say(line)
            self.prize_money = 4 * self.enemy_party[-1].level * TRAINER_MONEY[self.trainer_class]
            self.say(f"{self.player_name} got ¥{self.prize_money} for winning!")
        else:
            super()._finish()

