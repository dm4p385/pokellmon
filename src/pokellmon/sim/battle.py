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
GOT_AWAY = "ŒÙ Got away safely!"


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
    # Battle bookkeeping (gHitMarker faint bits, gBattleStruct->givenExpMons).
    fainted_shown: bool = False
    exp_given: bool = False
    faint_handled: bool = False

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
MOVE_EFFECT_RECOIL_25 = 14
MOVE_EFFECT_ATK_PLUS_1 = 15
MOVE_EFFECT_ATK_MINUS_1 = 22
MOVE_EFFECT_AFFECTS_USER = 1 << 6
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
}

# Abilities whose battle effects are ported, or which cannot act given what is
# ported (weather, status, items, contact effects, OHKO moves, recoil moves
# other than Struggle, flinching and confusion cannot arise). Anything else is
# refused when a battle is built.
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
))
# Pickup acts after a won wild battle for the player's party (Cmd_pickup draws
# Random()); not ported, so a player mon with it is refused.
PLAYER_REFUSED_ABILITIES = frozenset({ABILITY["PICKUP"]})

# Battle-usable HP items (src/data/items.json + item_effects: HP restored, 255 = full).
HP_ITEMS = {"POTION": 20, "SUPER POTION": 50, "HYPER POTION": 200, "MAX POTION": 255,
            "FRESH WATER": 50, "SODA POP": 60, "LEMONADE": 80, "MOOMOO MILK": 100}
ITEM_ID = {name: key for key, name in ITEMS.items()}

STAT_NAMES = ("HP", "ATTACK", "DEFENSE", "SPEED", "SP. ATK", "SP. DEF", "accuracy", "evasiveness")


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
    ported) and no wild held item (pokemon.c SetWildMonHeldItem draws from
    the species' two held items; a trainer's or a gift's mon holds none, but
    one set serves wild and trainer mons). A player's mon (a start party or
    a gift) also levels up and evolves: no Pickup (PLAYER_REFUSED_ABILITIES),
    no evolution by `max_level` (evolution_target: a friendship method is
    refused at any level) and at most four distinct level-up moves by
    `max_level` (a fifth opens the forget-a-move prompt, which is refused)."""
    if not species_supported(species, max_level, player=player):
        return False
    if any(SPECIES[species]["held_items"]):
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


def check_supported(mon: Mon, *, player: bool) -> None:
    """Refuse a mon that needs anything not ported."""
    if mon.species in HELD_OUT_SPECIES:
        raise Refused(f"{mon.name}: held-out species")
    if mon.held_item:
        raise Refused(f"{mon.name}: held items are not ported")
    if mon.status:
        raise Refused(f"{mon.name}: status conditions are not ported")
    if not mon.is_player_ot and player:
        raise Refused(f"{mon.name}: traded mons (obedience, boosted exp) are not ported")
    allowed = PORTED_ABILITIES - (PLAYER_REFUSED_ABILITIES if player else frozenset())
    if mon.ability not in allowed:
        raise Refused(f"{mon.name}: ability {ABILITY_NAMES[mon.ability]} is not ported")
    for move in mon.moves:
        if move not in learnable_moves():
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
    "learn:<slot to forget>" / "learn:no", and after a trainer's faint in SHIFT
    style "keep". Party indexes are positions in `player` (the list given).
    """

    trainer = False

    def __init__(self, player: list[Mon], enemy_party: list[Mon], bag: dict[int, int], rng,
                 *, badges: frozenset[int] = frozenset(), player_name: str = "RED",
                 resume: bool = False, run_tries: int = 0,
                 enemy_choice: int | str | None = None) -> None:
        if resume and enemy_choice is None:
            raise ValueError("resume needs enemy_choice: the move slot the opponent already "
                             "chose (gBattleStruct->chosenMovePositions[1]) or 'struggle'")
        if not player or not enemy_party:
            raise ValueError("both sides need a mon")
        for mon in player:
            check_supported(mon, player=True)
        for mon in enemy_party:
            check_supported(mon, player=False)
        self.party = player
        self.enemy_party = enemy_party
        self.bag = bag
        self.rng = rng
        self.badges = frozenset(badges)
        self.player_name = player_name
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
        if choice not in self._choices:
            raise ValueError(f"{choice!r} is not one of {self._choices}")
        self._step(choice)
        return self._take_lines()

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
                           "status": mon.status, "status_label": status_label(mon.status),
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
        """BattleTurnPassed: end-of-turn effects (none are ported, none can
        arise), fainted-mon actions, then gRandomTurnNumber = Random()."""
        yield from self._fainted_mon_actions()
        if self.outcome is None:
            self.rng.next()  # gRandomTurnNumber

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
        if kind == "item":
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
        cancelled = False
        for battler in order:
            if self.outcome is not None or cancelled:
                break
            action, arg = actions[battler]
            if action == "run":
                self._handle_run()
            elif action == "switch" and battler == 1:
                self._handle_enemy_switch(int(arg))
            elif action == "switch":
                self._handle_switch(int(arg))
            elif action == "item":
                pass  # BattleScript_PlayerUseItem: nothing more in battle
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
        player's side (FLAG_BADGE03_GET), no weather, items or paralysis."""
        bm = self.active[battler]
        num, den = STAT_STAGE_RATIOS[bm.stages[STAT_SPEED]]
        speed = bm.mon.stats["spe"] * num // den
        if battler == 0 and 3 in self.badges:
            speed = speed * 110 // 100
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
            if self.active[0].ability == ABILITY["RUN_AWAY"]:
                self.say(f"{self.name_with_prefix(0)} fled using its {ABILITY_NAMES[ABILITY['RUN_AWAY']].replace('_', ' ')}!")
            else:
                self.say(GOT_AWAY)
        else:
            self.say("Can't escape!")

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
        item = ITEM_ID[name]
        self.bag[item] -= 1
        if self.bag[item] == 0:
            del self.bag[item]
        self.say(f"{target.name}'s HP was restored by {healed} point(s).")

    # -- switching (BattleScript_ActionSwitch) -----------------------------------

    def _handle_switch(self, index: int) -> None:
        """BattleScript_ActionSwitch: hpthresholds2 picks the "come back" line
        (no Pursuit: not ported)."""
        name = self.active[0].mon.name
        scale = self._hp_scale_on_switchout()
        self.say((f"{name}, that's enough! Come back!", f"{name}, come back!",
                  f"{name}, OK! Come back!", f"{name}, good! Come back!")[scale])
        self._send_out(0, index)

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
        kind = PORTED_EFFECTS[_effect_of(move)]
        self.current_move = move
        self.result_flags = 0
        if MOVES[move]["target"] == "MOVE_TARGET_USER":
            target = attacker
        # Cmd_attackcanceler: no PP (a wild mon can choose an empty move).
        if slot is not None and a.mon.pp[slot] == 0:
            self.say(f"{self.name_with_prefix(attacker)} used {MOVES[move]['name']}!")
            self.say("But there was no PP left for the move!")
            self.result_flags |= MOVE_RESULT_MISSED
        elif kind[0] == "hit":
            self._effect_hit(attacker, 1 - attacker, move, slot, kind[1])
        elif kind[2] > 0:
            self._effect_stat_up(attacker, move, slot, kind[1], kind[2])
        else:
            self._effect_stat_down(attacker, 1 - attacker, move, slot, kind[1], -kind[2])
        self._move_end(attacker, target, move)

    def _move_end(self, attacker: int, target: int, move: int) -> None:
        """Cmd_moveend MOVEEND_UPDATE_LAST_MOVES (the attacker obeys; the
        target's HITMARKER_FAINTED stops gLastHitBy)."""
        self.last_moves[attacker] = move
        if not self.active[target].fainted_shown:
            self.last_hit_by[target] = attacker
        self.last_landed[target] = MOVE_UNAVAILABLE if self.result_flags & MOVE_RESULT_NO_EFFECT else move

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
        self._attack_string(attacker, move, slot)
        crit = self._crit(attacker, target, move)
        roll = self.rng.next() % 16
        stages = damage_stages(a, d, move, crit=crit, roll=roll,
                               badges=self.badges if attacker == 0 else frozenset())
        flags = stages["flags"]
        self.result_flags |= flags
        hp_dealt = 0
        if not flags & MOVE_RESULT_NO_EFFECT:
            hp_dealt = min(d.mon.hp, stages["final"])
            d.mon.hp -= hp_dealt
        if crit and not flags & MOVE_RESULT_NO_EFFECT:
            self.say("A critical hit!")
        result = self._result_message(flags, target)
        if result:
            self.say(result)
        self._set_effect_with_chance(attacker, target, move, move_effect, flags, hp_dealt)
        self._try_faint(target)

    def _result_message(self, flags: int, target: int) -> str:
        """Cmd_resultmessage (the cases reachable here)."""
        if flags & MOVE_RESULT_DOESNT_AFFECT_FOE:
            return f"It doesn't affect {self.name_with_prefix(target)}…"
        if flags == MOVE_RESULT_SUPER_EFFECTIVE:
            return "It's super effective!"
        if flags == MOVE_RESULT_NOT_VERY_EFFECTIVE:
            return "It's not very effective…"
        return ""

    def _set_effect_with_chance(self, attacker: int, target: int, move: int, move_effect: int,
                                flags: int, hp_dealt: int) -> None:
        """Cmd_seteffectwithchance: Random() % 100 <= chance is drawn first for
        every move without MOVE_EFFECT_CERTAIN, even with no effect byte."""
        chance = MOVES[move]["secondary_chance"]
        if self.active[attacker].ability == ABILITY["SERENE_GRACE"]:
            chance *= 2
        if move_effect & MOVE_EFFECT_CERTAIN and not flags & MOVE_RESULT_NO_EFFECT:
            self._set_move_effect(attacker, target, move_effect & ~MOVE_EFFECT_CERTAIN, hp_dealt)
        elif self.rng.next() % 100 <= chance and move_effect and not flags & MOVE_RESULT_NO_EFFECT:
            self._set_move_effect(attacker, target, move_effect, hp_dealt)

    def _set_move_effect(self, attacker: int, target: int, move_effect: int, hp_dealt: int) -> None:
        """battle_script_commands.c SetMoveEffect (secondary, the ported bytes).
        Its `certain` argument (a 100% chance, Serene Grace included) never
        reaches the stat changes: they call ChangeStatBuffs(value, stat,
        affectsUser, 0), so Clear Body, White Smoke, Keen Eye and Hyper
        Cutter always block a secondary drop."""
        affects_user = bool(move_effect & MOVE_EFFECT_AFFECTS_USER)
        effect = move_effect & ~MOVE_EFFECT_AFFECTS_USER
        battler = attacker if affects_user else target
        bm = self.active[battler]
        if bm.ability == ABILITY["SHIELD_DUST"] and effect <= 9:
            return
        if bm.mon.hp == 0:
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
                    return (f"{name}'s {ABILITY_NAMES[bm.ability].replace('_', ' ')}"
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
        """Cmd_tryfaintmon -> BattleScript_FaintTarget / FaintAttacker."""
        bm = self.active[battler]
        if bm.mon.hp == 0 and not bm.fainted_shown:
            bm.fainted_shown = True
            self._clear_last_moves(battler)
            self.say(f"{self.name_with_prefix(battler)} fainted!")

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
                self.say(GOT_AWAY)
                return False
            self.say("Can't escape!")
            self.prompt = "send_out"
            answer = yield choices
            self.prompt = None
        self._send_out(0, int(answer.partition(":")[2]))
        return True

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
            if self.trainer:
                gained = gained * 150 // 100
            if gained > 0x7FFF:
                raise Refused("experience above 32767 (s16 in Task_GiveExpToMon)")
            self.say(f"{mon.name} gained {gained} EXP. Points!")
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
    """Cmd_critcalc's critChance before clamping (no held items)."""
    effect = MOVES[move]["effect"]
    return (2 * bool(attacker.status2 & STATUS2_FOCUS_ENERGY)
            + (effect == "EFFECT_HIGH_CRITICAL") + (effect == "EFFECT_SKY_ATTACK")
            + (effect == "EFFECT_BLAZE_KICK") + (effect == "EFFECT_POISON_TAIL"))


STATUS2_FOCUS_ENERGY = 1 << 20
MAX_TOTAL_EVS = 510
MAX_PER_STAT_EVS = 255


def mon_gain_evs(mon: Mon, defeated_species: int) -> None:
    """pokemon.c MonGainEVs (no Macho Brace: held items are refused). A Mon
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
    action menu: SetWildMonHeldItem's Random() % 100 (a held item is refused),
    then TryDoEventsBeforeFirstTurn. `resume=True` starts at the action menu of
    a battle already under way (for checks from saved states)."""

    def __init__(self, player: list[Mon], enemy: Mon, bag: dict[int, int], rng, **kwargs) -> None:
        if not kwargs.get("resume"):
            self._wild_held_item(enemy, rng)
        super().__init__(player, [enemy], bag, rng, **kwargs)

    @staticmethod
    def _wild_held_item(enemy: Mon, rng) -> None:
        """pokemon.c SetWildMonHeldItem."""
        rnd = rng.next() % 100
        common, rare = SPECIES[enemy.species]["held_items"]
        if common == rare:
            enemy.held_item = common
        elif rnd > 44:
            enemy.held_item = common if rnd <= 94 else rare
        if enemy.held_item:
            raise Refused(f"wild {enemy.name} holds item {enemy.held_item}; held items are not ported")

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
    default): after the trainer's mon faints the player may switch ("keep" or
    "switch:<i>")."""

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

        def battler(who: int) -> BattleMon:
            return a if who == AI_USER else t

        def hp_percent(who: int) -> int:
            bm = battler(who)
            return 100 * bm.mon.hp // bm.mon.stats["max_hp"]

        while True:
            op, *args = AI_SCRIPT[pc]
            jump = None
            if op == "end":
                break
            if op == "goto":
                pc = args[0][1]
                continue
            if op == "score":
                scores[slot] = max(0, _s8(scores[slot] + args[0]))
            elif op == "if_random_less_than":
                jump = self.rng.next() % 256 < args[0]
            elif op in ("if_hp_less_than", "if_hp_more_than", "if_hp_equal", "if_hp_not_equal"):
                value = hp_percent(args[0])
                jump = {"if_hp_less_than": value < args[1], "if_hp_more_than": value > args[1],
                        "if_hp_equal": value == args[1], "if_hp_not_equal": value != args[1]}[op]
            elif op in ("if_status", "if_not_status"):
                jump = bool(battler(args[0]).mon.status & args[1]) == (op == "if_status")
            elif op in ("if_status2", "if_not_status2"):
                jump = bool(battler(args[0]).status2 & args[1]) == (op == "if_status2")
            elif op in ("if_status3", "if_not_status3"):
                jump = op == "if_not_status3"  # gStatuses3: nothing ported sets a bit
            elif op in ("if_side_affecting", "if_not_side_affecting"):
                jump = op == "if_not_side_affecting"  # gSideStatuses: none ported
            elif op in ("if_less_than", "if_more_than", "if_equal", "if_not_equal", "if_equal_",
                        "if_not_equal_"):
                byte = args[0] & 0xFF
                jump = {"if_less_than": result < byte, "if_more_than": result > byte,
                        "if_equal": result == byte, "if_equal_": result == byte,
                        "if_not_equal": result != byte, "if_not_equal_": result != byte}[op]
            elif op in ("if_move", "if_not_move"):
                jump = (considered == args[0]) == (op == "if_move")
            elif op in ("if_in_bytes", "if_not_in_bytes"):
                found = False
                for value in args[0]:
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
                result = {0: t.types[0], 1: a.types[0], 2: t.types[1], 3: a.types[1],
                          4: MOVES[considered]["type_id"]}[args[0]]
            elif op == "get_how_powerful_move_is":
                result = self._ai_how_powerful(slot, considered, moves)
            elif op == "get_last_used_move":
                result = self.last_moves[1 if args[0] == AI_USER else 0]
            elif op == "if_would_go_first":
                jump = self._strikes_first(1, 0, None, None) == args[0]
            elif op == "get_ability":
                result = self._ai_get_ability(args[0])
            elif op == "if_type_effectiveness":
                damage, _ = type_calc(40, a, t, considered)
                jump = (AI_EFFECTIVENESS.get(damage, damage) & 0xFF) == args[0]
            elif op in ("if_effect", "if_not_effect"):
                jump = (effect == args[0]) == (op == "if_effect")
            elif op in ("if_stat_level_less_than", "if_stat_level_more_than",
                        "if_stat_level_equal", "if_stat_level_not_equal"):
                stage = battler(args[0]).stages[args[1]]
                jump = {"if_stat_level_less_than": stage < args[2],
                        "if_stat_level_more_than": stage > args[2],
                        "if_stat_level_equal": stage == args[2],
                        "if_stat_level_not_equal": stage != args[2]}[op]
            elif op in ("if_can_faint", "if_cant_faint"):
                if MOVES[considered]["power"] < 2:
                    jump = False
                else:
                    faints = t.mon.hp <= self._ai_damage(considered, self.ai_simulated_rng[slot])
                    jump = faints == (op == "if_can_faint")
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
                pc = args[-1][1]
            else:
                pc += 1
        self._ai_result = result

    def _ai_damage(self, move: int, simulated_rng: int) -> int:
        """AI_CalcDmg + TypeCalc, times simulatedRNG / 100, at least 1."""
        a, t = self.active[1], self.active[0]
        damage = base_damage(a, t, move, crit=False, badges=self.badges)
        damage, _ = type_calc(damage, a, t, move)
        return max(1, damage * simulated_rng // 100)

    def _ai_how_powerful(self, slot: int, considered: int, moves: list[int]) -> int:
        """Cmd_get_how_powerful_move_is."""
        if MOVES[considered]["power"] <= 1 or MOVES[considered]["effect"] in DISCOURAGED_POWERFUL_EFFECTS:
            return MOVE_POWER_DISCOURAGED
        damages = []
        for checked in range(MAX_MON_MOVES):
            move = moves[checked]
            if (move and MOVES[move]["effect"] not in DISCOURAGED_POWERFUL_EFFECTS
                    and MOVES[move]["power"] > 1):
                damages.append(self._ai_damage(move, self.ai_simulated_rng[checked]))
            else:
                damages.append(0)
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
        Arena Trap, Magnet Pull, Perish Song, Wonder Guard, the absorbing
        abilities and sleep (Natural Cure) cannot arise from what is ported."""
        available = [i for i, mon in enumerate(self.enemy_party)
                     if mon.hp and i != self.active_index[1]]
        if not available:
            return None
        # FindMonThatAbsorbsOpponentsMove: draws only when a super-effective move exists.
        if not (self._ai_has_super_effective(no_rng=True) and self.rng.next() % 3):
            landed = self.last_landed[1]
            if landed not in (0, MOVE_UNAVAILABLE) and MOVES[landed]["power"]:
                absorbing = ABSORBING_ABILITY.get(MOVES[landed]["type_id"])
                if absorbing is not None and any(self.enemy_party[i].ability == absorbing
                                                 for i in available):
                    raise Refused("absorbing abilities are not ported")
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
            return True
        index = self._most_suitable_mon()
        player_fainted = self.active[0].mon.hp == 0
        if self.shift and not player_fainted and self._switch_targets():
            # STRINGID_ENEMYABOUTTOSWITCHPKMN, one string of two pages.
            name = self.enemy_party[index].name
            self.say(f"{self._trainer_title()} is\nabout to use {name}.")
            self.say(f"Will {self.player_name} change\nPOKéMON?")
            self.prompt = "shift"
            answer = yield ["keep"] + [f"switch:{i}" for i in self._switch_targets()]
            self.prompt = None
            if answer != "keep":
                self._handle_switch(int(answer.partition(":")[2]))
                self.sent_in = 1 << self.active_index[0]  # resetsentmonsvalue
        self._send_out(1, index)
        return True

    def _handle_enemy_switch(self, index: int) -> None:
        """BattleScript_ActionSwitch for the opponent (no Pursuit)."""
        self.say(f"{self._trainer_title()} withdrew {self.active[1].mon.name}!")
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

