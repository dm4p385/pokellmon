"""Conformance checks for the battle simulator (Track A: A1-A4).

Each check compares src/pokellmon/sim against pret data or the real game in
the emulator and prints PASS/FAIL lines; the script exits non-zero on any
failure.

    .venv/bin/python spike/sim_battle_check.py            # all checks
    .venv/bin/python spike/sim_battle_check.py --only damage_matches_emulator

Emulator method. While a battle is on screen the game calls Random() twice per
frame (VBlank) and runs one battle-script command per frame. Writing a seed
into gRngValue at the frame boundary just before a command runs therefore makes
that command's draw the third output of the seed (measured: rng_frame_model).
The per-seed checks use that to compare draws exactly; rates are compared
against the bound below as well.
"""

from __future__ import annotations

import argparse
import math
import random
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mgba._pylib import ffi  # noqa: E402

from pokellmon.data import (EVOLUTIONS, EXPERIENCE_TABLES,  # noqa: E402
                            HELD_OUT_SPECIES, LEARNSETS, MOVES, SPECIES,
                            TYPE_EFFECTIVENESS, TYPE_IDS)
from pokellmon.emu import Emu  # noqa: E402
from pokellmon.sim import battle as sim  # noqa: E402
from pokellmon.sim.rng import Rng, advance  # noqa: E402
from pokellmon.state import (BATTLE_MON_SIZE, BATTLE_MONS, PLAYER_PARTY,  # noqa: E402
                             POKEMON_SIZE, SUBSTRUCT_ORDER, decrypted_secure,
                             read_live_party, read_state, u16, u32)

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"

# ---------------------------------------------------------------------------
# Pre-set statistical bound (written before any rate check first ran).
# A rate check passes when the emulator's success count k over n trials lies
# inside the two-sided 99% binomial interval around the simulator's exact
# probability p: |k - n*p| <= Z_99 * sqrt(n*p*(1-p)) + 0.5 (normal
# approximation with continuity correction).
Z_99 = 2.576
RATE_TRIALS = 600           # A3: >= 500 seeded trials per case
AI_TRIALS = 300             # A4: >= 300 seeded turns per case
# ---------------------------------------------------------------------------

# RAM (US v1.0 / BPRE rev 0; scratch/pret/BPRE.ld, and gRngValue from the
# literal pool of Random() at 0x08044EC8).
G_RNG_VALUE = 0x03005000
G_BATTLE_TYPE_FLAGS = 0x02022B4C
G_BATTLE_EXEC_FLAGS = 0x02023BC8
G_BATTLE_MOVE_DAMAGE = 0x02023D50
G_BATTLER_ATTACKER = 0x02023D6B
G_CRIT_MULTIPLIER = 0x02023D71
G_BATTLESCRIPT_CURR_INSTR = 0x02023D74
G_MOVE_RESULT_FLAGS = 0x02023DCC
G_BATTLE_COMMUNICATION = 0x02023E82
G_BATTLE_OUTCOME = 0x02023E8A
G_MOVE_SELECTION_CURSOR = 0x02023FFC
G_BATTLE_STRUCT_PTR = 0x02023FE8
G_CURRENT_ACTION_FUNC_ID = 0x02023BE3
G_ENEMY_PARTY = 0x0202402C
SAVE_BLOCK1_PTR = 0x03005008
SB1_FLAGS = 0x0EE0
FLAG_BADGE01_GET = 0x820

# struct BattlePokemon offsets (include/pokemon.h).
BM_SPECIES, BM_ATK, BM_DEF, BM_SPE, BM_SPA, BM_SPD = 0x00, 0x02, 0x04, 0x06, 0x08, 0x0A
BM_MOVES, BM_STAGES, BM_ABILITY, BM_TYPE1, BM_TYPE2 = 0x0C, 0x18, 0x20, 0x21, 0x22
BM_PP, BM_HP, BM_LEVEL, BM_MAX_HP, BM_ITEM = 0x24, 0x28, 0x2A, 0x2C, 0x2E
BM_PERSONALITY, BM_STATUS1, BM_STATUS2 = 0x48, 0x4C, 0x50

# Battle script opcodes (battle_script_commands.c gBattleScriptingCommandsTable).
OP_ACCURACYCHECK, OP_CRITCALC, OP_DAMAGECALC, OP_TYPECALC, OP_ADJUSTNORMALDAMAGE = 1, 4, 5, 6, 7
OP_DATAHPUPDATE, OP_SETEFFECTWITHCHANCE = 0x0C, 0x15
VBLANK_DRAWS = 2  # Random() calls per battle frame before the frame's command

# ROM tables located by content (file offsets).
ROM_SPECIES_INFO = 0x254784   # gSpeciesInfo (BPRE.ld gBaseStats), 28 bytes each
ROM_BATTLE_MOVES = 0x250C04   # gBattleMoves, 12 bytes each
ROM_TYPE_EFFECTIVENESS = 0x24F050
ROM_EXPERIENCE_TABLES = 0x253AE4
ROM_LEARNSET_POINTERS = 0x25D7B4  # gLevelUpLearnsets
ROM_EVOLUTION_TABLE = 0x259754    # BPRE.ld gEvolutionTable

RESULTS: list[tuple[str, bool, str]] = []


def report(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)
    return ok


def within_bound(k: int, n: int, p: float) -> tuple[bool, str]:
    expected = n * p
    margin = Z_99 * math.sqrt(n * p * (1 - p)) + 0.5
    ok = abs(k - expected) <= margin
    return ok, f"emulator {k}/{n} ({k / n:.3f}), sim p={p:.4f} expects {expected:.1f} +- {margin:.1f}"


# ---------------------------------------------------------------------------
# Emulator helpers
# ---------------------------------------------------------------------------

class Game:
    def __init__(self) -> None:
        self.emu = Emu(ROM, states_dir=Path("/tmp/sim_battle_check_states"))

    def load(self, name: str) -> None:
        self.emu.load_state_from(STATES / f"{name}.state")

    def snapshot(self) -> bytes:
        return bytes(ffi.buffer(self.emu.core.save_raw_state()))

    def restore(self, data: bytes) -> None:
        self.emu.restore(data)

    def w8(self, address: int, value: int) -> None:
        self.emu.write_u8(address, value & 0xFF)

    def w16(self, address: int, value: int) -> None:
        self.emu.write_u16(address, value & 0xFFFF)

    def w32(self, address: int, value: int) -> None:
        core = self.emu.core._core
        core.busWrite32(core, address, value & 0xFFFFFFFF)

    def opcode(self) -> int:
        pointer = self.emu.read_u32(G_BATTLESCRIPT_CURR_INSTR)
        if not 0x08000000 <= pointer < 0x0A000000:
            return -1
        return self.emu.read_u8(pointer)

    def attacker(self) -> int:
        return self.emu.read_u8(G_BATTLER_ATTACKER)

    def set_seed(self, seed: int) -> None:
        self.w32(G_RNG_VALUE, seed)

    def write_battle_mon(self, battler: int, mon: sim.Mon, *, stages=None, ability=None,
                         status1: int | None = None, max_hp: int | None = None,
                         hp: int | None = None, speed: int | None = None) -> None:
        base = BATTLE_MONS + battler * BATTLE_MON_SIZE
        info = SPECIES[mon.species]
        self.w16(base + BM_SPECIES, mon.species)
        for offset, key in ((BM_ATK, "atk"), (BM_DEF, "def"), (BM_SPE, "spe"),
                            (BM_SPA, "spa"), (BM_SPD, "spd")):
            self.w16(base + offset, mon.stats[key])
        if speed is not None:
            self.w16(base + BM_SPE, speed)
        for index in range(4):
            move = mon.moves[index] if index < len(mon.moves) else 0
            self.w16(base + BM_MOVES + 2 * index, move)
            self.w8(base + BM_PP + index, mon.pp[index] if index < len(mon.pp) else 0)
        for index, stage in enumerate(stages or [6] * 8):
            self.w8(base + BM_STAGES + index, stage)
        self.w8(base + BM_ABILITY, mon.ability if ability is None else ability)
        self.w8(base + BM_TYPE1, TYPE_IDS[info["battle_types"][0]])
        self.w8(base + BM_TYPE2, TYPE_IDS[info["battle_types"][1]])
        self.w16(base + BM_MAX_HP, mon.stats["max_hp"] if max_hp is None else max_hp)
        self.w16(base + BM_HP, mon.hp if hp is None else hp)
        self.w8(base + BM_LEVEL, mon.level)
        self.w16(base + BM_ITEM, 0)
        self.w32(base + BM_PERSONALITY, mon.personality)
        self.w32(base + BM_STATUS1, mon.status if status1 is None else status1)
        self.w32(base + BM_STATUS2, 0)

    def set_badges(self, badges: frozenset[int]) -> None:
        save1 = self.emu.read_u32(SAVE_BLOCK1_PTR)
        for number in range(1, 9):
            flag = FLAG_BADGE01_GET + number - 1
            address = save1 + SB1_FLAGS + (flag >> 3)
            value = self.emu.read_u8(address)
            if number in badges:
                value |= 1 << (flag & 7)
            else:
                value &= ~(1 << (flag & 7))
            self.w8(address, value)

    def wait_comm(self, value: int, limit: int = 600) -> bool:
        for _ in range(limit):
            if self.emu.read_u8(G_BATTLE_COMMUNICATION) == value:
                return True
            self.emu.step(1)
        return False


def seed_for(predicate, start: int, index: int = VBLANK_DRAWS + 1) -> int:
    """A seed whose `index`-th Random() output satisfies `predicate`."""
    seed = start & 0xFFFFFFFF
    while not predicate(advance(seed, index) >> 16):
        seed = (seed + 0x9E3779B1) & 0xFFFFFFFF
    return seed


def command_draw(seed: int) -> int:
    return advance(seed, VBLANK_DRAWS + 1) >> 16


# ---------------------------------------------------------------------------
# A1: data
# ---------------------------------------------------------------------------

def check_data(rom: bytes) -> None:
    report("bulbasaur_base_stats", SPECIES[1]["base_stats"] == (45, 49, 49, 45, 65, 65),
           f"SPECIES[1] base_stats {SPECIES[1]['base_stats']}")
    names = {SPECIES[key]["name"] for key in HELD_OUT_SPECIES}
    hoenn = {"TREECKO", "TORCHIC", "MUDKIP"}
    report("held_out_species", hoenn <= names and "PIDGEY" not in names
           and len(HELD_OUT_SPECIES) == 129,
           f"{len(HELD_OUT_SPECIES)} species; Hoenn starters in: {hoenn <= names}; "
           f"Pidgey in: {'PIDGEY' in names}")

    bad = []
    for species, info in SPECIES.items():
        raw = rom[ROM_SPECIES_INFO + 28 * species: ROM_SPECIES_INFO + 28 * species + 28]
        ev = u16(raw, 10)
        rom_view = {
            "base_stats": tuple(raw[0:6]),
            "battle_types": (TYPE_NAME[raw[6]], TYPE_NAME[raw[7]]),
            "catch_rate": raw[8], "exp_yield": raw[9],
            "ev_yield": tuple((ev >> (2 * i)) & 3 for i in range(6)),
            "held_items": (u16(raw, 12), u16(raw, 14)),
            "gender_ratio": raw[16], "growth_rate": raw[19],
            "abilities": (raw[22], raw[23]), "safari_flee_rate": raw[24],
        }
        for key, value in rom_view.items():
            if info[key] != value:
                bad.append((species, key, info[key], value))
    report("species_data_matches_rom", not bad,
           f"{len(SPECIES)} species x 11 fields vs ROM gSpeciesInfo"
           + (f"; first mismatches {bad[:3]}" if bad else ""))

    bad = []
    for move, info in MOVES.items():
        raw = rom[ROM_BATTLE_MOVES + 12 * move: ROM_BATTLE_MOVES + 12 * move + 12]
        view = (raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], struct.unpack("b", raw[7:8])[0], raw[8])
        mine = (info["effect_id"], info["power"], info["type_id"], info["accuracy"], info["pp"],
                info["secondary_chance"], info["priority"], info["flags"])
        if view != mine:
            bad.append((move, mine, view))
    report("move_data_matches_rom", not bad,
           f"{len(MOVES)} moves x 8 fields vs ROM gBattleMoves" + (f"; {bad[:3]}" if bad else ""))

    flat = bytes(value for row in TYPE_EFFECTIVENESS for value in row)
    report("type_chart_matches_rom",
           rom[ROM_TYPE_EFFECTIVENESS:ROM_TYPE_EFFECTIVENESS + len(flat)] == flat,
           f"{len(TYPE_EFFECTIVENESS)} rows in table order incl. Foresight marker")

    bad = 0
    for table, row in enumerate(EXPERIENCE_TABLES):
        for level, value in enumerate(row):
            offset = ROM_EXPERIENCE_TABLES + 4 * (101 * table + level)
            bad += struct.unpack_from("<I", rom, offset)[0] != value
    report("experience_tables_match_rom", bad == 0,
           f"{len(EXPERIENCE_TABLES)} tables x 101 levels, {bad} mismatches")

    bad = []
    for species, learnset in LEARNSETS.items():
        pointer = struct.unpack_from("<I", rom, ROM_LEARNSET_POINTERS + 4 * species)[0] - 0x08000000
        rom_set = []
        while True:
            value = struct.unpack_from("<H", rom, pointer)[0]
            if value == 0xFFFF:
                break
            rom_set.append((value >> 9, value & 0x1FF))
            pointer += 2
        if tuple(rom_set) != learnset:
            bad.append(species)
    report("learnsets_match_rom", not bad, f"{len(LEARNSETS)} learnsets" + (f"; bad {bad[:5]}" if bad else ""))

    methods = ["", "FRIENDSHIP", "FRIENDSHIP_DAY", "FRIENDSHIP_NIGHT", "LEVEL", "TRADE",
               "TRADE_ITEM", "ITEM", "LEVEL_ATK_GT_DEF", "LEVEL_ATK_EQ_DEF", "LEVEL_ATK_LT_DEF",
               "LEVEL_SILCOON", "LEVEL_CASCOON", "LEVEL_NINJASK", "LEVEL_SHEDINJA", "BEAUTY"]
    bad = []
    for species in SPECIES:
        rom_evos = []
        for slot in range(5):
            method, param, target, _ = struct.unpack_from(
                "<HHHH", rom, ROM_EVOLUTION_TABLE + 40 * species + 8 * slot)
            if method:
                rom_evos.append((methods[method], param, target))
        if tuple(rom_evos) != EVOLUTIONS.get(species, ()):
            bad.append(species)
    report("evolutions_match_rom", not bad, f"{len(SPECIES)} species" + (f"; bad {bad[:5]}" if bad else ""))


TYPE_NAME = {value: key for key, value in TYPE_IDS.items()}


# ---------------------------------------------------------------------------
# A2: RNG, stats, damage
# ---------------------------------------------------------------------------

def check_rng(game: Game) -> None:
    game.load("wild_menu")
    rng = Rng(game.emu.read_u32(G_RNG_VALUE))
    matched = 0
    for _ in range(50):
        game.emu.step(1)
        expected = []
        for _ in range(VBLANK_DRAWS):
            expected.append(rng.next())
        actual = game.emu.read_u32(G_RNG_VALUE)
        matched += VBLANK_DRAWS if actual == rng.seed else 0
        if actual != rng.seed:
            break
    report("rng_matches_emulator", matched == 100,
           f"{matched}/100 Random() states equal stepping Rng beside the emulator "
           f"({VBLANK_DRAWS} VBlank draws per idle battle frame, 50 frames)")


def party_mon_record(raw: bytes) -> dict:
    personality, secure = decrypted_secure(raw)
    order = SUBSTRUCT_ORDER[personality % 24]
    growth, evs_index, misc = order[0], order[2], order[3]
    iv_word = u32(secure, misc * 12 + 4)
    return {
        "species": u16(secure, growth * 12),
        "exp": u32(secure, growth * 12 + 4),
        "personality": personality,
        "ivs": tuple((iv_word >> (5 * i)) & 0x1F for i in range(6)),
        "evs": tuple(secure[evs_index * 12 + i] for i in range(6)),
        "level": raw[0x54],
        "stats": {"max_hp": u16(raw, 0x58), "atk": u16(raw, 0x5A), "def": u16(raw, 0x5C),
                  "spe": u16(raw, 0x5E), "spa": u16(raw, 0x60), "spd": u16(raw, 0x62)},
    }


def check_stats(game: Game) -> None:
    compared = 0
    bad = []
    seen = set()
    for path in sorted(STATES.glob("*.state")):
        try:
            game.emu.load_state_from(path)
        except RuntimeError:
            continue
        party = read_live_party(game.emu)
        if not party:
            continue
        state_hp = [mon["max_hp"] for mon in party]
        for index in range(len(party)):
            raw = game.emu.read_bytes(PLAYER_PARTY + index * POKEMON_SIZE, POKEMON_SIZE)
            record = party_mon_record(raw)
            key = (record["personality"], record["level"], tuple(record["stats"].values()))
            if key in seen:
                continue
            seen.add(key)
            stats = sim.calc_stats(record["species"], record["level"], record["ivs"],
                                   record["evs"], record["personality"])
            level = sim.level_from_exp(record["species"], record["exp"])
            compared += 1
            if stats != record["stats"] or state_hp[index] != stats["max_hp"] or level != record["level"]:
                bad.append((path.name, record["species"], record["level"], stats, record["stats"]))
    report("stats_match_party", compared > 0 and not bad,
           f"{compared} distinct party mons in states/*.state: calc_stats and level_from_exp equal the "
           f"game's stats and read_state max HP" + (f"; {bad[:2]}" if bad else ""))


def make_mon(rand: random.Random, species: int, level: int, moves: list[int],
             evs: tuple[int, ...] | None = None) -> sim.Mon:
    personality = rand.getrandbits(32)
    ivs = tuple(rand.randrange(32) for _ in range(6))
    evs = evs or tuple(0 for _ in range(6))
    stats = sim.calc_stats(species, level, ivs, evs, personality)
    return sim.Mon(species=species, level=level, personality=personality, ivs=ivs, evs=evs,
                   moves=list(moves), pp=[MOVES[m]["pp"] for m in moves], hp=stats["max_hp"],
                   stats=stats, exp=sim.exp_for_level(species, level))


SPECIES_ID = {info["name"]: key for key, info in SPECIES.items()}
MOVE_ID = {info["name"]: key for key, info in MOVES.items()}


def damage_cases() -> list[dict]:
    """>= 40 attacker/defender/move cases: STAB, super effective, not very
    effective, immune, 4x and 1/4x, physical/special by type, level 2-60,
    abilities that act inside the damage formula, stat stages, burn, badges and crits."""
    s, m = SPECIES_ID, MOVE_ID
    plan = [
        # attacker, level, defender, level, move, extras
        ("RATTATA", 5, "PIDGEY", 4, "TACKLE", {}),                    # STAB physical, neutral
        ("PIDGEY", 7, "CATERPIE", 6, "GUST", {}),                     # STAB special? Gust is Flying: physical; SE vs bug
        ("CHARMANDER", 9, "BULBASAUR", 9, "EMBER", {}),               # STAB special, SE
        ("CHARMANDER", 12, "SQUIRTLE", 12, "EMBER", {}),              # NVE
        ("SQUIRTLE", 10, "GEODUDE", 10, "WATER GUN", {}),             # 4x
        ("BULBASAUR", 14, "CHARMANDER", 13, "VINE WHIP", {}),         # NVE special
        ("BULBASAUR", 20, "CHARIZARD", 36, "VINE WHIP", {}),          # 1/4x
        ("RATTATA", 6, "GASTLY", 18, "TACKLE", {}),                   # immune (Normal vs Ghost)
        ("MANKEY", 15, "GASTLY", 20, "KARATE CHOP", {}),              # immune fighting; high crit
        ("DIGLETT", 18, "GASTLY", 20, "MAGNITUDE", {"skip": True}),   # placeholder replaced below
        ("SANDSHREW", 22, "GASTLY", 24, "SAND-ATTACK", {"skip": True}),
        ("PIKACHU", 8, "PIDGEY", 8, "THUNDERSHOCK", {}),              # SE special, STAB
        ("PIKACHU", 30, "DIGLETT", 25, "THUNDERSHOCK", {}),           # immune electric vs ground
        ("SPEAROW", 11, "MANKEY", 12, "PECK", {}),                    # SE physical
        ("NIDORAN♂", 9, "ODDISH", 9, "POISON STING", {}),             # SE poison STAB
        ("GEODUDE", 15, "CHARMANDER", 15, "ROCK THROW", {}),          # SE rock
        ("ONIX", 14, "PIDGEOTTO", 18, "ROCK THROW", {}),
        ("ODDISH", 15, "PARAS", 15, "ABSORB", {"skip": True}),
        ("PARAS", 13, "ODDISH", 13, "SCRATCH", {}),
        ("ZUBAT", 10, "BULBASAUR", 10, "LEECH LIFE", {}),              # bug vs grass/poison: 2x*0.5
        ("PIDGEY", 2, "RATTATA", 2, "TACKLE", {}),                    # level 2
        ("KRABBY", 25, "ONIX", 25, "BUBBLE", {}),                     # 4x water vs rock/ground
        ("PSYDUCK", 33, "MACHOP", 33, "CONFUSION", {}),               # SE psychic
        ("ABRA", 20, "KOFFING", 30, "CONFUSION", {"skip": True}),
        ("GROWLITHE", 40, "PARAS", 40, "EMBER", {}),                  # fire vs bug/grass 4x
        ("VULPIX", 28, "PSYDUCK", 26, "EMBER", {}),
        ("MACHOP", 45, "PIDGEOT", 50, "KARATE CHOP", {}),             # NVE fighting vs flying
        ("SNORLAX", 50, "CHARMANDER", 30, "BODY SLAM", {}),           # big numbers
        ("CHARIZARD", 60, "SNORLAX", 60, "FLAMETHROWER", {}),         # Thick Fat halves sp. attack
        ("JYNX", 55, "SNORLAX", 55, "ICE PUNCH", {}),                 # Thick Fat, ice
        ("MARILL", 30, "RATTATA", 30, "TACKLE", {}),                  # Huge Power
        ("BULBASAUR", 12, "RATTATA", 12, "VINE WHIP", {"low_hp": True}),   # Overgrow
        ("CHARMANDER", 15, "PIDGEY", 15, "EMBER", {"low_hp": True}),       # Blaze
        ("SQUIRTLE", 15, "RATTATA", 15, "BUBBLE", {"low_hp": True}),       # Torrent
        ("RATTATA", 20, "PIDGEY", 20, "QUICK ATTACK", {"burn": True}),     # burn halves physical
        ("RATICATE", 30, "PIDGEY", 25, "TACKLE", {"burn": True, "guts": True}),  # Guts
        ("NIDORINO", 30, "PIDGEOTTO", 30, "HORN ATTACK", {"stages": (8, 4)}),   # +2 atk vs -2 def
        ("NIDORINO", 30, "PIDGEOTTO", 30, "HORN ATTACK", {"stages": (8, 4), "crit": True}),
        ("NIDORINO", 30, "PIDGEOTTO", 30, "HORN ATTACK", {"stages": (3, 9), "crit": True}),  # crit ignores -3 atk, +3 def
        ("NIDORINO", 30, "PIDGEOTTO", 30, "HORN ATTACK", {"stages": (3, 9)}),
        ("KADABRA", 35, "MACHOKE", 35, "PSYBEAM", {"crit": True}),
        ("GASTLY", 25, "HAUNTER", 25, "LICK", {"crit": True}),        # ghost vs ghost SE
        ("RATTATA", 10, "PIDGEY", 10, "TACKLE", {"badges": frozenset({1})}),   # Boulder badge atk
        ("PIDGEY", 10, "RATTATA", 10, "GUST", {"badges": frozenset({7})}),     # gust is normal-phys? flying physical
        ("PIKACHU", 25, "PIDGEOTTO", 25, "THUNDERSHOCK", {"badges": frozenset({7})}),  # Volcano spatk
        ("MAGIKARP", 15, "RATTATA", 15, "TACKLE", {}),
        ("EKANS", 12, "NIDORAN♀", 12, "WRAP", {"skip": True}),
        ("CATERPIE", 3, "WEEDLE", 3, "TACKLE", {"crit": True}),
        ("WEEDLE", 5, "CATERPIE", 5, "POISON STING", {}),
        ("SANDSHREW", 20, "PIKACHU", 20, "SCRATCH", {"crit": True}),
        ("DRATINI", 30, "DRAGONAIR", 30, "TWISTER", {}),               # dragon SE vs dragon
        ("SEEL", 35, "DRATINI", 35, "AURORA BEAM", {}),                # ice vs dragon SE
        ("MEOWTH", 18, "ONIX", 18, "PAY DAY", {}),                     # normal vs rock/ground NVE
    ]
    rand = random.Random(20261207)
    cases = []
    for attacker, a_level, defender, d_level, move, extras in plan:
        if extras.get("skip"):
            continue
        move_id = m[move]
        a = make_mon(rand, s[attacker], a_level, [move_id])
        d = make_mon(rand, s[defender], d_level, [m["SPLASH"]])
        cases.append({"attacker": a, "defender": d, "move": move_id, **extras,
                      "crit": extras.get("crit", False),
                      "roll": len(cases) % 16,  # every roll value is exercised
                      "label": f"{attacker} L{a_level} {move} -> {defender} L{d_level}"})
    return cases


def run_player_hit(game: Game, base: bytes, case: dict, *, first_battle: bool) -> dict:
    """Set up gBattleMons, pick FIGHT and the move, seed the accuracy, crit and
    roll draws, and record gBattleMoveDamage after each damage command."""
    game.restore(base)
    a: sim.Mon = case["attacker"]
    d: sim.Mon = case["defender"]
    a_stage, d_stage = case.get("stages", (6, 6))
    a_stages = [6] * 8
    a_stages[sim.STAT_ATK] = a_stage
    a_stages[sim.STAT_SPATK] = a_stage
    d_stages = [6] * 8
    d_stages[sim.STAT_DEF] = d_stage
    d_stages[sim.STAT_SPDEF] = d_stage
    status = sim.STATUS1_BURN if case.get("burn") else 0
    a_ability = sim.ABILITY["GUTS"] if case.get("guts") else a.ability
    a_hp = a.stats["max_hp"] // 3 if case.get("low_hp") else a.stats["max_hp"]
    a.moves = [case["move"]] * 4
    a.pp = [10] * 4
    game.write_battle_mon(0, a, stages=a_stages, ability=a_ability, status1=status, hp=a_hp, speed=999)
    game.write_battle_mon(1, d, stages=d_stages, max_hp=999, hp=999, speed=1)
    game.set_badges(case.get("badges", frozenset()))
    game.emu.press("a", 2)
    if not game.wait_comm(2):
        return {"error": "move menu did not open"}
    game.emu.step(20)
    game.emu.press("a", 2)
    want_crit = case["crit"]
    roll = case["roll"]
    record = {"crit_seed": None, "roll_seed": None}
    hp_before = 999
    for _ in range(3000):
        op = game.opcode()
        attacker = game.attacker()
        if attacker == 0 and game.emu.read_u32(G_BATTLE_EXEC_FLAGS) == 0:
            if op == OP_ACCURACYCHECK:
                game.set_seed(seed_for(lambda r: r % 100 == 0, 0x1234))   # always hits
            elif op == OP_CRITCALC:
                seed = seed_for(lambda r: (r % sim.CRITICAL_HIT_CHANCE[record.setdefault(
                    "crit_stage", crit_stage(case["move"]))] == 0) == want_crit, 0xC0FFEE + roll)
                record["crit_seed"] = seed
                game.set_seed(seed)
            elif op == OP_ADJUSTNORMALDAMAGE:
                seed = seed_for(lambda r: r % 16 == roll, 0xBEEF + roll)
                record["roll_seed"] = seed
                game.set_seed(seed)
        game.emu.step(1)
        if attacker == 0:
            if op in (OP_DAMAGECALC, OP_TYPECALC, OP_ADJUSTNORMALDAMAGE):
                key = {OP_DAMAGECALC: "damagecalc", OP_TYPECALC: "typecalc",
                       OP_ADJUSTNORMALDAMAGE: "final"}[op]
                record[key] = game.emu.read_u32(G_BATTLE_MOVE_DAMAGE)
                record["flags"] = game.emu.read_u8(G_MOVE_RESULT_FLAGS)
            if op == OP_CRITCALC and game.opcode() != OP_CRITCALC:
                record["crit"] = game.emu.read_u8(G_CRIT_MULTIPLIER) == 2
        if (attacker == 1 and "final" in record) or game.emu.read_u8(G_BATTLE_OUTCOME):
            break
    record["hp_lost"] = hp_before - game.emu.read_u16(BATTLE_MONS + BATTLE_MON_SIZE + BM_HP)
    record["first_battle"] = first_battle
    return record


def crit_stage(move: int) -> int:
    return 1 if MOVES[move]["effect"] in ("EFFECT_HIGH_CRITICAL", "EFFECT_SKY_ATTACK",
                                          "EFFECT_BLAZE_KICK", "EFFECT_POISON_TAIL") else 0


def check_damage(game: Game) -> None:
    cases = damage_cases()
    game.load("wild_menu")
    wild = game.snapshot()
    game.load("battle_menu")
    first = game.snapshot()
    exact = 0
    failures = []
    for index, case in enumerate(cases):
        first_battle = index % 6 == 5 and not case["crit"]  # some on the rival battle state
        record = run_player_hit(game, first if first_battle else wild, case, first_battle=first_battle)
        if "error" in record:
            failures.append((case["label"], record["error"]))
            continue
        a, d = case["attacker"], case["defender"]
        a_bm = sim.BattleMon(a, 0)
        d_bm = sim.BattleMon(d, 1)
        a_stage, d_stage = case.get("stages", (6, 6))
        a_bm.stages[sim.STAT_ATK] = a_bm.stages[sim.STAT_SPATK] = a_stage
        d_bm.stages[sim.STAT_DEF] = d_bm.stages[sim.STAT_SPDEF] = d_stage
        a.status = sim.STATUS1_BURN if case.get("burn") else 0
        if case.get("guts"):
            a_bm.ability_override = sim.ABILITY["GUTS"]
        if case.get("low_hp"):
            a.hp = a.stats["max_hp"] // 3
        # The game's crit and roll: from the seeds written before critcalc and
        # adjustnormaldamage (the third draw of each frame).
        crit_draw = command_draw(record["crit_seed"])
        game_crit = crit_draw % sim.CRITICAL_HIT_CHANCE[crit_stage(case["move"])] == 0 and not first_battle
        roll = command_draw(record["roll_seed"]) % 16
        stages = sim.damage_stages(a_bm, d_bm, case["move"], crit=game_crit, roll=roll,
                                   badges=case.get("badges", frozenset()))
        sim_hp_lost = 0 if stages["flags"] & sim.MOVE_RESULT_DOESNT_AFFECT_FOE else stages["final"]
        emu_view = (record.get("crit"), record.get("damagecalc"), record.get("typecalc"),
                    record.get("final"), record["hp_lost"])
        sim_view = (game_crit, stages["damagecalc"], stages["typecalc"], stages["final"], sim_hp_lost)
        if emu_view == sim_view:
            exact += 1
        else:
            failures.append((case["label"], "emu", emu_view, "sim", sim_view))
    for failure in failures:
        print("   ", failure)
    crits = sum(1 for case in cases if case["crit"])
    report("damage_matches_emulator", not failures and len(cases) >= 40,
           f"{exact}/{len(cases)} cases exact (crit flag, damage after damagecalc, typecalc, "
           f"adjustnormaldamage and HP lost); {crits} forced crits, "
           f"{sum(1 for i, c in enumerate(cases) if i % 6 == 5 and not c['crit'])} on the rival battle state")


# ---------------------------------------------------------------------------
# A3: wild battles
# ---------------------------------------------------------------------------

def mon_from_party(raw: bytes) -> sim.Mon:
    """A simulator Mon from a 100-byte party struct in RAM."""
    record = party_mon_record(raw)
    personality, secure = decrypted_secure(raw)
    order = SUBSTRUCT_ORDER[personality % 24]
    growth, attacks = order[0], order[1]
    if secure[order[3] * 12]:  # PokemonSubstruct3.pokerus
        raise sim.Refused("Pokérus is not ported (a Mon assumes none)")
    moves = [u16(secure, attacks * 12 + 2 * i) for i in range(4)]
    pp = [secure[attacks * 12 + 8 + i] for i in range(4)]
    count = sum(1 for move in moves if move)
    return sim.Mon(species=record["species"], level=record["level"], personality=personality,
                   ivs=record["ivs"], evs=record["evs"], moves=moves[:count], pp=pp[:count],
                   hp=u16(raw, 0x56), stats=record["stats"], exp=record["exp"],
                   status=u32(raw, 0x50), held_item=u16(secure, growth * 12 + 2),
                   pp_bonuses=secure[growth * 12 + 8])


def shape(value):
    """Keys and value types, recursively (list items by their shapes)."""
    if isinstance(value, dict):
        return {key: shape(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(shape(item) for item in value))
    return type(value).__name__


def check_held_out() -> None:
    from pokellmon.sim.worldgen import generate_world
    refused = 0
    for species in sorted(HELD_OUT_SPECIES):
        try:
            sim.make_wild(species, 5, Rng(species))
        except sim.Refused:
            refused += 1
    allowed = sum(1 for species in HELD_OUT_SPECIES
                  if sim.make_wild(species, 5, Rng(species), allow_held_out=True).species == species)
    unsupported = sum(1 for species in HELD_OUT_SPECIES if not sim.species_supported(species, 100))
    seen = []
    worlds = 0
    for seed in range(200):
        for gates in (False, True):
            world = generate_world(seed, battle_gates=gates)
            worlds += 1
            species = [entry[0] for table in world.encounters.values() for entry in table]
            species += [entry[0] for entry in world.start_party]
            for person in world.people.values():
                if person.gives and person.gives.startswith("mon:"):
                    species.append(SPECIES_ID[person.gives[4:].rsplit(":", 1)[0]])
                species += [entry[0] for entry in person.party]
            seen += [(seed, gates, s) for s in species if s in HELD_OUT_SPECIES]
    report("held_out_never_trained",
           refused == allowed == unsupported == len(HELD_OUT_SPECIES) and not seen,
           f"make_wild refused {refused}/{len(HELD_OUT_SPECIES)} held-out species, built "
           f"{allowed} with allow_held_out=True, species_supported false for {unsupported}; "
           f"{worlds} worlds (seeds 0-199, with and without battle gates): "
           f"{len(seen)} held-out encounters, starters, gifts or trainer mons" + (f" {seen[:3]}" if seen else ""))


def check_evolution_target() -> None:
    """pokemon.c GetEvolutionTargetSpecies(EVO_MODE_NORMAL) cases read off
    pret: level thresholds, Wurmple's split on (personality >> 16) % 10 <= 4,
    beauty 0 never evolving Feebas, friendship refused."""
    cases = [("BULBASAUR", 15, 0, 0), ("BULBASAUR", 16, 0, SPECIES_ID["IVYSAUR"]),
             ("WURMPLE", 6, 4 << 16, 0), ("WURMPLE", 7, 4 << 16, SPECIES_ID["SILCOON"]),
             ("WURMPLE", 7, 5 << 16, SPECIES_ID["CASCOON"]), ("FEEBAS", 30, 0, 0)]
    bad = []
    for name, level, personality, expected in cases:
        mon = sim.create_mon(SPECIES_ID[name], level, Rng(level), personality=personality)
        got = sim.evolution_target(mon)
        if got != expected:
            bad.append((name, level, personality, got, expected))
    try:
        sim.evolution_target(sim.create_mon(SPECIES_ID["GOLBAT"], 30, Rng(0)))
        refused = False
    except sim.Refused:
        refused = True
    report("evolution_target_cases", not bad and refused,
           f"{len(cases) - len(bad)}/{len(cases)} level, Wurmple-split and beauty cases; "
           f"Golbat (friendship) refused: {refused}" + (f"; bad {bad}" if bad else ""))


def check_battle_state_shape(game: Game) -> None:
    from pokellmon.state import read_battle
    game.load("battle_moves")
    real = read_battle(game.emu)
    active = game.emu.read_u8(0x02023BCE)  # gBattlerPartyIndexes[0]
    player = [mon_from_party(game.emu.read_bytes(PLAYER_PARTY + i * POKEMON_SIZE, POKEMON_SIZE))
              for i in range(game.emu.read_u8(0x02024029))]
    enemy = mon_from_party(game.emu.read_bytes(G_ENEMY_PARTY, POKEMON_SIZE))
    battle = sim.WildBattle(player[active:] + player[:active], enemy, {}, Rng(0), resume=True,
                            enemy_choice=0)
    mine = battle.battle_state()
    same_shape = shape(mine) == shape(real)
    report("battle_state_shape", same_shape and mine == real,
           f"WildBattle.battle_state() vs read_battle() on states/battle_moves.state: "
           f"keys and types {'equal' if same_shape else 'differ'}, values "
           f"{'equal' if mine == real else 'differ: ' + str((mine, real))}")


class InterruptedRng(Rng):
    """Rng with one extra draw before draw number `at` (0-based): an
    interrupt (VBlankIntr) calling Random() in the middle of the logic."""

    def __init__(self, seed: int, at: int | None) -> None:
        super().__init__(seed)
        self.at = at
        self.count = 0

    def next(self) -> int:
        if self.count == self.at:
            super().next()
        self.count += 1
        return super().next()


def rebuild_wild(target: dict, first: int, second: int, max_back: int = 140):
    """The interrupt position (None: no interrupt) at which make_wild, from
    some seed before the personality draws `first` then `second`, rebuilds
    the target exactly; False if none does."""
    from pokellmon.sim.rng import previous
    want = (target["personality"], target["ivs"], target["stats"])
    for low in range(0x10000):
        after_first = (first << 16) | low
        if advance(after_first) >> 16 != second:
            continue
        start = previous(after_first)
        for back in range(1, max_back):
            start = previous(start)
            for at in [None, *range(back + 4)]:
                mon = sim.make_wild(target["species"], target["level"],
                                    InterruptedRng(start, at), allow_held_out=True)
                if (mon.personality, mon.ivs, mon.stats) == want:
                    return at
    return False


def check_make_wild(game: Game) -> None:
    """Wild mons in saved battle states: find the seed after the personality
    (low half drawn first), step back to a seed before the nature draw and
    rebuild the mon with make_wild, allowing at most one interrupt draw
    anywhere in the sequence (VBlankIntr draws once a frame and can land
    inside GenerateWildMon; the simulator does not model frames). Compares
    personality, IVs and stats exactly."""
    compared, matched, swapped_found = 0, 0, 0
    interrupts = []
    seen = set()
    for path in sorted(STATES.glob("*.state")):
        try:
            game.emu.load_state_from(path)
        except RuntimeError:
            continue
        if game.emu.read_u32(G_BATTLE_TYPE_FLAGS) & 0x8 or not game.emu.read_u8(0x03003529) & 2:
            continue
        raw = game.emu.read_bytes(G_ENEMY_PARTY, POKEMON_SIZE)
        target = party_mon_record(raw)
        if target["species"] == 0 or target["personality"] in seen:
            continue
        seen.add(target["personality"])
        compared += 1
        low_first = (target["personality"] & 0xFFFF, target["personality"] >> 16)
        found = rebuild_wild(target, *low_first)
        swapped_found += rebuild_wild(target, *reversed(low_first)) is not False
        if found is not False:
            matched += 1
            interrupts.append(found)
    report("make_wild_matches_emulator", compared > 0 and matched == compared and swapped_found == 0,
           f"{matched}/{compared} distinct wild mons in states/*.state rebuilt exactly by make_wild "
           f"(personality, IVs, stats) from a seed before the nature draw, with one VBlankIntr "
           f"draw interleaved before draw {interrupts} (None = no interrupt); with the "
           f"Random32 halves swapped {swapped_found} found")


G_BATTLE_MAIN_FUNC = 0x03004F84
G_ACTION_SELECTION_CURSOR = 0x02023FF8
BS_RUN_TRIES = 0x6C              # include/battle.h struct BattleStruct
B_OUTCOME_RAN = 4
MOVE_RESULT_MISSED = 1


class Draw:
    """An rng whose next Random() is a given value (to enumerate all 65536)."""

    def __init__(self, value: int) -> None:
        self.value = value

    def next(self) -> int:
        return self.value


def exact_p(decide) -> float:
    """The simulator's exact probability: `decide(rng)` over every Random() value."""
    return sum(1 for value in range(0x10000) if decide(Draw(value))) / 0x10000


def draws_between(before: int, after: int, limit: int = 64) -> int:
    seed = before
    for count in range(limit):
        if seed == after:
            return count
        seed = advance(seed)
    return -1


def rate_case_mons(spec: dict) -> tuple[sim.Mon, sim.Mon]:
    rand = random.Random(spec["label"])
    player = make_mon(rand, SPECIES_ID[spec.get("player", "BULBASAUR")], spec.get("level", 20),
                      [MOVE_ID[spec.get("move", "TACKLE")]])
    enemy = make_mon(rand, SPECIES_ID[spec.get("enemy", "PIDGEY")], spec.get("level", 20),
                     [MOVE_ID["TACKLE"]])
    if "speeds" in spec:
        player.stats["spe"], enemy.stats["spe"] = spec["speeds"]
    else:
        player.stats["spe"], enemy.stats["spe"] = 999, 1
    enemy.stats["max_hp"] = enemy.hp = 999
    return player, enemy


def rate_case_battle(spec: dict, player: sim.Mon, enemy: sim.Mon) -> sim.Battle:
    battle = sim.WildBattle([player], enemy, {}, Rng(0), resume=True, enemy_choice=0,
                            run_tries=spec.get("run_tries", 0))
    battle.active[0].stages[sim.STAT_ACC] = spec.get("acc", 6)
    battle.active[1].stages[sim.STAT_EVASION] = spec.get("eva", 6)
    battle.active[1].stages[sim.STAT_ACC] = spec.get("enemy_acc", 6)
    battle.active[0].ability_override = spec.get("ability")
    battle.active[1].ability_override = spec.get("enemy_ability")
    return battle


def rate_case_base(game: Game, spec: dict, player: sim.Mon, enemy: sim.Mon) -> bytes | str:
    """Write the case into wild_menu and run to the frame boundary before the
    command (or TryRunFromBattle) whose draw is measured; return that state."""
    game.load("wild_menu")
    p_stages, e_stages = [6] * 8, [6] * 8
    p_stages[sim.STAT_ACC] = spec.get("acc", 6)
    e_stages[sim.STAT_EVASION] = spec.get("eva", 6)
    e_stages[sim.STAT_ACC] = spec.get("enemy_acc", 6)
    game.write_battle_mon(0, player, stages=p_stages, ability=spec.get("ability"))
    game.write_battle_mon(1, enemy, stages=e_stages, ability=spec.get("enemy_ability"))
    battle_struct = game.emu.read_u32(G_BATTLE_STRUCT_PTR)
    if spec["kind"] == "run":
        game.w8(battle_struct + BS_RUN_TRIES, spec.get("run_tries", 0))
        game.w8(G_ACTION_SELECTION_CURSOR, 3)
        game.emu.press("a", 2)
        for _ in range(600):
            before = game.snapshot()
            tries = game.emu.read_u8(battle_struct + BS_RUN_TRIES)
            game.emu.step(1)
            if game.emu.read_u8(battle_struct + BS_RUN_TRIES) != tries:
                return before
        return "TryRunFromBattle never ran"
    game.emu.press("a", 2)
    if not game.wait_comm(2):
        return "move menu did not open"
    game.emu.step(20)
    game.emu.press("a", 2)
    for _ in range(3000):
        ready = game.attacker() == 0 and game.emu.read_u32(G_BATTLE_EXEC_FLAGS) == 0
        if ready and game.opcode() == OP_ACCURACYCHECK:
            if spec["kind"] == "hit":
                return game.snapshot()
            game.set_seed(seed_for(lambda r: r % 100 == 0, 0x1234))  # always hits
        if ready and game.opcode() == OP_CRITCALC and spec["kind"] == "crit":
            return game.snapshot()
        if ready and game.opcode() == OP_SETEFFECTWITHCHANCE and spec["kind"] == "secondary":
            return game.snapshot()
        game.emu.step(1)
    return "command never reached"


RATE_CASES = [
    {"kind": "hit", "label": "Tackle (95), no stages"},
    {"kind": "hit", "label": "Tackle, accuracy -1", "acc": 5},
    {"kind": "hit", "label": "Mega Punch (85), evasion +2", "move": "MEGA PUNCH", "eva": 8},
    {"kind": "hit", "label": "Mega Kick (75), accuracy -2, Compound Eyes", "move": "MEGA KICK",
     "acc": 4, "ability": sim.ABILITY["COMPOUND_EYES"]},
    {"kind": "hit", "label": "Tackle (95), Hustle (x0.8, physical)", "ability": sim.ABILITY["HUSTLE"]},
    {"kind": "hit", "label": "Water Gun (100), evasion +1, Hustle (special: no x0.8)",
     "move": "WATER GUN", "eva": 7, "ability": sim.ABILITY["HUSTLE"]},
    {"kind": "crit", "label": "Tackle crit, stage 0"},
    {"kind": "crit", "label": "Karate Chop crit, stage 1", "move": "KARATE CHOP"},
    {"kind": "crit", "label": "Tackle vs Battle Armor (no draw)", "enemy": "KABUTO",
     "enemy_ability": sim.ABILITY["BATTLE_ARMOR"]},
    {"kind": "run", "label": "run, speed 10 vs 20, runTries 0", "speeds": (10, 20)},
    {"kind": "run", "label": "run, speed 10 vs 20, runTries 1", "speeds": (10, 20), "run_tries": 1},
    {"kind": "run", "label": "run, speed 19 vs 20, runTries 5 (u8 wraps to 15)",
     "speeds": (19, 20), "run_tries": 5},
    {"kind": "run", "label": "run, speed 20 vs 20 (no draw)", "speeds": (20, 20)},
    # Secondary stat drops (seteffectwithchance -> SetMoveEffect -> ChangeStatBuffs,
    # never certain): the foe's stage and whether BattleScript_StatDown runs.
    {"kind": "secondary", "label": "Mud-Slap (100%) vs Keen Eye (blocked)", "move": "MUD-SLAP",
     "enemy": "RATTATA", "enemy_ability": sim.ABILITY["KEEN_EYE"]},
    {"kind": "secondary", "label": "Icy Wind (100%) vs Clear Body (blocked)", "move": "ICY WIND",
     "enemy": "RATTATA", "enemy_ability": sim.ABILITY["CLEAR_BODY"]},
    {"kind": "secondary", "label": "Icy Wind (100%), no blocking ability", "move": "ICY WIND",
     "enemy": "RATTATA"},
    {"kind": "secondary", "label": "Mud-Slap (100%) vs accuracy -6 (silent)", "move": "MUD-SLAP",
     "enemy": "RATTATA", "enemy_acc": 0},
    {"kind": "secondary", "label": "Bubble (10%), Serene Grace (20%)", "move": "BUBBLE",
     "enemy": "RATTATA", "ability": sim.ABILITY["SERENE_GRACE"]},
    {"kind": "secondary", "label": "Rock Smash (50%), Serene Grace (100%) vs Clear Body (blocked)",
     "move": "ROCK SMASH", "enemy": "RATTATA", "ability": sim.ABILITY["SERENE_GRACE"],
     "enemy_ability": sim.ABILITY["CLEAR_BODY"]},
]


def secondary_start(spec: dict, move: int) -> tuple[list[int], int, int]:
    """The foe's stages at the start of a secondary case, the move's effect
    byte and the stat it lowers."""
    stages = [6] * 8
    stages[sim.STAT_EVASION] = spec.get("eva", 6)
    stages[sim.STAT_ACC] = spec.get("enemy_acc", 6)
    move_effect = sim.PORTED_EFFECTS[sim._effect_of(move)][1]
    return stages, move_effect, sim.STAT_FROM_MOVE_EFFECT[move_effect][0]


def secondary_outcome(battle: sim.Battle, spec: dict, move: int, rng) -> tuple[int, bool]:
    """The simulator's seteffectwithchance from the case's start: the foe's
    stage of the stat the move lowers, and whether a message was printed."""
    stages, move_effect, stat = secondary_start(spec, move)
    battle.rng = rng
    battle.lines = []
    battle.active[1].stages = stages
    battle._set_effect_with_chance(0, 1, move, move_effect, 0, 1)
    return battle.active[1].stages[stat], bool(battle.lines)


def check_rates(game: Game) -> None:
    """Hit, crit, run and secondary-effect rates: RATE_TRIALS random seeds per
    case written to gRngValue at the frame boundary before the draw. Per seed
    the emulator's result (for a secondary: the foe's stage and whether a
    message runs) must equal the simulator's on the same third output (and the
    number of draws in that frame must agree); the rate must lie in the
    pre-set 99% bound around the simulator's exact p."""
    rand = random.Random(20261208)
    all_ok = True
    lines = []
    for spec in RATE_CASES:
        player, enemy = rate_case_mons(spec)
        base = rate_case_base(game, spec, player, enemy)
        if isinstance(base, str):
            all_ok = False
            lines.append(f"{spec['label']}: {base}")
            continue
        move = player.moves[0]

        battle = rate_case_battle(spec, player, enemy)

        def outcome(rng, spec=spec, battle=battle, move=move):
            battle.rng = rng
            battle.run_tries = spec.get("run_tries", 0)
            if spec["kind"] == "hit":
                return battle._accuracy_hits(0, 1, move)
            if spec["kind"] == "crit":
                return battle._crit(0, 1, move)
            if spec["kind"] == "secondary":
                return secondary_outcome(battle, spec, move, rng)
            return battle._try_run()

        # The outcome when nothing happens: a miss, no crit, no escape, or
        # the foe's stage unchanged with no message.
        quiet = False
        if spec["kind"] == "secondary":
            stages, _, stat = secondary_start(spec, move)
            quiet = (stages[stat], False)

        def decide(rng, outcome=outcome, quiet=quiet):
            return outcome(rng) != quiet

        def sim_draws(decide=decide):
            counter = CountingRng(0)
            decide(counter)
            return counter.count

        p = exact_p(decide)
        expected_draws = VBLANK_DRAWS + sim_draws()
        battle_struct = game.emu.read_u32(G_BATTLE_STRUCT_PTR)
        k = agree = draw_ok = 0
        for _ in range(RATE_TRIALS):
            game.restore(base)
            seed = rand.getrandbits(32)
            game.set_seed(seed)
            instruction = game.emu.read_u32(G_BATTLESCRIPT_CURR_INSTR)
            game.emu.step(1)
            if spec["kind"] == "hit":
                result = not game.emu.read_u8(G_MOVE_RESULT_FLAGS) & MOVE_RESULT_MISSED
            elif spec["kind"] == "crit":
                result = game.emu.read_u8(G_CRIT_MULTIPLIER) == 2
            elif spec["kind"] == "secondary":
                # SetMoveEffect jumps to BattleScript_StatDown (a message)
                # unless the change did not work (the script moves on by one).
                printed = game.emu.read_u32(G_BATTLESCRIPT_CURR_INSTR) != instruction + 1
                stage = game.emu.read_u8(BATTLE_MONS + BATTLE_MON_SIZE + BM_STAGES + stat)
                result = (stage, printed)
            else:
                result = game.emu.read_u8(G_BATTLE_OUTCOME) == B_OUTCOME_RAN
            k += result != quiet
            agree += result == outcome(Rng(advance(seed, VBLANK_DRAWS)))
            draw_ok += draws_between(seed, game.emu.read_u32(G_RNG_VALUE)) == expected_draws
        ok, detail = within_bound(k, RATE_TRIALS, p) if 0 < p < 1 else (k == RATE_TRIALS * p, f"emulator {k}/{RATE_TRIALS}, sim p={p}")
        ok = ok and agree == RATE_TRIALS and draw_ok == RATE_TRIALS
        all_ok = all_ok and ok
        lines.append(f"{'ok  ' if ok else 'FAIL'} {spec['label']}: {detail}; per-seed {agree}/{RATE_TRIALS} "
                     f"equal; frame draws {expected_draws} in {draw_ok}/{RATE_TRIALS}")
    for line in lines:
        print("   ", line)
    report("rates_match_emulator", all_ok,
           f"{len(RATE_CASES)} cases (hit, crit, run, secondary stat drop) x {RATE_TRIALS} seeded trials")


class CountingRng(Rng):
    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.count = 0

    def next(self) -> int:
        self.count += 1
        return super().next()


# ---------------------------------------------------------------------------
# A4: trainer AI
# ---------------------------------------------------------------------------

G_TRAINER_BATTLE_OPPONENT_A = 0x020386AE  # found by value in battle_menu (rival 328)
G_BATTLE_RESOURCES = 0x02023FF4
G_BATTLE_BUFFER_B = 0x020233C4            # 0x200 bytes per battler
G_LAST_MOVES = 0x02023D98                 # BPRE.ld gLastUsedMoves = pret gLastMoves
ROM_TRAINERS = 0x23EAC8                   # BPRE.ld gTrainers, 40 bytes each, aiFlags at +28
TRAINER_FLAGS_1 = 89                      # TRAINER_YOUNGSTER_BEN: AI_SCRIPT_CHECK_BAD_MOVE
TRAINER_FLAGS_7 = 329                     # TRAINER_RIVAL_ROUTE22_EARLY_SQUIRTLE: 1 | 2 | 4
AI_SPECIES = ("PIDGEY", "RATTATA", "SPEAROW", "GEODUDE", "ONIX", "MANKEY", "SQUIRTLE", "PIKACHU",
              "CATERPIE", "METAPOD", "SANDSHREW", "NIDORAN♂", "NIDORAN♀", "JIGGLYPUFF", "PARAS",
              "ZUBAT", "GASTLY", "MACHOP", "KRABBY", "DIGLETT", "EKANS", "MEOWTH", "PSYDUCK")


def ai_case(rand: random.Random, flags: int) -> dict:
    """A random AI decision: two mons with ported moves, abilities and random
    HP, stat stages, speeds and the player's last move."""
    learnable = sorted(sim.learnable_moves())
    while True:
        names = [rand.choice(AI_SPECIES) for _ in range(2)]
        mons = []
        for name in names:
            moves = rand.sample(learnable, rand.randint(1, 4))
            mon = make_mon(rand, SPECIES_ID[name], rand.randint(5, 30), moves)
            mon.pp = [rand.choice((0, 1, 5, MOVES[m]["pp"])) if rand.random() < 0.15 else MOVES[m]["pp"]
                      for m in moves]
            mon.hp = rand.randint(1, mon.stats["max_hp"])
            mons.append(mon)
        if all(mon.ability in sim.PORTED_ABILITIES for mon in mons) and any(mons[1].pp):
            break
    if rand.random() < 0.2:
        mons[1].stats["spe"] = mons[0].stats["spe"]  # speed tie: if_target_faster draws
    stages = [[rand.choice((6, 6, 6, 5, 7, 4, 8, 3, 9, 0, 12)) if i else 6 for i in range(8)]
              for _ in range(2)]
    return {"player": mons[0], "enemy": mons[1], "stages": stages, "flags": flags,
            "last_move": rand.choice([0, 0] + learnable),
            "trainer": TRAINER_FLAGS_1 if flags == 1 else TRAINER_FLAGS_7}


def fixed_ai_case(rand: random.Random, player: str, enemy: str, moves: list[str], *,
                  enemy_hp: float, player_hp: float, speed: str, last_move: str) -> dict:
    """A flags-7 decision set up to reach the stat-move scripts' branches:
    a speed tie, target faster or slower, type effectiveness x2 and x4 with
    and without STAB, and get_last_used_move with a damaging last move."""
    by_name = {MOVES[m]["name"]: m for m in MOVES}
    mons = [make_mon(rand, SPECIES_ID[player], 15, [by_name["TACKLE"]]),
            make_mon(rand, SPECIES_ID[enemy], 15, [by_name[name] for name in moves])]
    for mon, share in zip(mons, (player_hp, enemy_hp)):
        mon.hp = max(1, int(mon.stats["max_hp"] * share))
    if speed == "tie":
        mons[1].stats["spe"] = mons[0].stats["spe"]
    else:
        mons[0].stats["spe"], mons[1].stats["spe"] = (40, 20) if speed == "target" else (20, 40)
    return {"player": mons[0], "enemy": mons[1], "stages": [[6] * 8, [6] * 8], "flags": 7,
            "last_move": by_name[last_move], "trainer": TRAINER_FLAGS_7}


FIXED_AI_CASES = (
    # Water Gun: STAB x4 (240 -> 160); a speed tie draws in GetWhoStrikesFirst.
    dict(player="GEODUDE", enemy="SQUIRTLE", moves=["AGILITY", "WATER GUN", "HARDEN", "GROWL"],
         enemy_hp=0.55, player_hp=0.6, speed="tie", last_move="TACKLE"),
    # Water Gun: STAB x2 (120 -> 80); the target is faster.
    dict(player="SANDSHREW", enemy="SQUIRTLE", moves=["AGILITY", "WATER GUN", "WITHDRAW", "TAIL WHIP"],
         enemy_hp=0.5, player_hp=0.5, speed="target", last_move="SCRATCH"),
    # Rock Throw x2 and Water Gun x1 without STAB; the AI is faster.
    dict(player="PIDGEY", enemy="RATTATA", moves=["WATER GUN", "ROCK THROW", "AGILITY", "GROWL"],
         enemy_hp=0.6, player_hp=0.65, speed="ai", last_move="WATER GUN"),
    # Water Gun and Vine Whip x4 without STAB.
    dict(player="GEODUDE", enemy="RATTATA", moves=["WATER GUN", "VINE WHIP", "SWORDS DANCE", "LEER"],
         enemy_hp=0.45, player_hp=0.8, speed="tie", last_move="ROCK THROW"),
)


def ai_base(game: Game) -> bytes | str:
    """battle_menu (the rival's trainer battle; its idle frames draw only the
    two VBlank values, unlike debug_before_brock, which draws a third value
    on most frames): both sides get 999 HP, FIGHT and the first move run one
    turn, and the state is kept at the frame boundary before the next turn's
    OpponentHandleChooseMove (the first frame with the four simulatedRNG
    draws). The AI flags come from gTrainers[gTrainerBattleOpponent_A], which
    each case writes."""
    game.load("battle_menu")
    for battler in (0, 1):
        base = BATTLE_MONS + battler * BATTLE_MON_SIZE
        game.w16(base + BM_MAX_HP, 999)
        game.w16(base + BM_HP, 999)
    game.emu.press("a", 2)
    if not game.wait_comm(2):
        return "move menu did not open"
    game.emu.step(20)
    game.emu.press("a", 2)
    game.emu.step(30)
    for _ in range(4000):
        before = game.snapshot()
        seed = game.emu.read_u32(G_RNG_VALUE)
        game.emu.step(1)
        if draws_between(seed, game.emu.read_u32(G_RNG_VALUE), 200) >= VBLANK_DRAWS + 4:
            return before
    return "the AI frame was not found"


def write_ai_case(game: Game, case: dict) -> None:
    game.write_battle_mon(0, case["player"], stages=case["stages"][0])
    game.write_battle_mon(1, case["enemy"], stages=case["stages"][1])
    game.w16(G_TRAINER_BATTLE_OPPONENT_A, case["trainer"])
    game.w16(G_LAST_MOVES, case["last_move"])
    history = game.emu.read_u32(game.emu.read_u32(G_BATTLE_RESOURCES) + 0x18)
    game.w8(history + 0x20, 0)   # BattleHistory.abilities[B_SIDE_PLAYER]: none recorded


def sim_ai(case: dict, seed: int) -> tuple:
    import copy
    player, enemy = copy.deepcopy(case["player"]), copy.deepcopy(case["enemy"])
    battle = sim.TrainerBattle([player], [enemy], case["flags"], {}, Rng(0), resume=True, items=(),
                               enemy_choice=0, trainer_class="YOUNGSTER", trainer_name="X")
    for side in (0, 1):
        battle.active[side].stages = list(case["stages"][side])
    battle.last_moves[0] = case["last_move"]
    tape = TapeRng(seed)
    battle.rng = tape
    try:
        slot = battle._ai_choose_move()
    except IndexError:
        return None, (), (), "tape ran out"
    left = 0 if tape.values is None else len(tape.values) - tape.used
    return slot, tuple(battle.ai_scores), tuple(battle.ai_simulated_rng), left


class TapeRng:
    """Replays the logic draws recorded from the emulator (`values`), or a
    plain Rng stream when given a seed."""

    def __init__(self, source) -> None:
        self.values = list(source) if isinstance(source, list) else None
        self.rng = None if self.values is not None else Rng(source)
        self.used = 0

    def next(self) -> int:
        if self.values is None:
            return self.rng.next()
        value = self.values[self.used]
        self.used += 1
        return value


RANDOM_FUNCTION = (0x08044EC8, 0x08044EDA)  # Random(): ldr, ldr [gRngValue], ..., str, lsr, bx
VBLANK_RANDOM_CALLERS = {0x080116FB, 0x0800078D}  # return addresses in VBlankCB_Battle, VBlankIntr
ARM_MODE_MASK, ARM_MODE_IRQ = 0x1F, 0x12
PIPELINE_OFFSETS = (2, 4)  # r15 and lr_irq run ahead of the next instruction (Thumb)
STEPPED_FRAMES = {"frames": 0, "races": 0}  # frames single-stepped, and how many had the race


def frame_logic_draws(game: Game, current: int) -> tuple[list[int], int]:
    """Run one frame and return the Random() outputs the main loop got.

    VBlankIntr runs at the start of each frame (scanline 160) and draws
    twice (VBlankCB_Battle, then VBlankIntr itself), so normally the
    frame's first two draws are VBlank's. When the main loop was inside
    Random() at that moment (gRngValue loaded, not yet stored), the
    interrupted Random() then stores the successor of the value it loaded,
    erasing VBlank's two draws, and the AI gets VBlank's first value. Such
    a frame is single-stepped and each store is attributed by its caller."""
    core = game.emu.core
    in_irq = core.cpu._native.cpsr.packed & ARM_MODE_MASK == ARM_MODE_IRQ
    resume = core.cpu.lr if in_irq else core.cpu.pc  # lr_irq: where the main loop resumes
    if not any(RANDOM_FUNCTION[0] <= resume - offset < RANDOM_FUNCTION[1]
               for offset in PIPELINE_OFFSETS):
        game.emu.step(1)
        after = game.emu.read_u32(G_RNG_VALUE)
        values, state = [], current
        for index in range(draws_between(current, after, 400)):
            state = advance(state)
            if index >= VBLANK_DRAWS:
                values.append(state >> 16)
        return values, after
    values, state, frame = [], current, core.frame_counter
    STEPPED_FRAMES["frames"] += 1
    while core.frame_counter == frame:
        core.step()
        stored = game.emu.read_u32(G_RNG_VALUE)
        if stored != state:
            if stored != advance(state):
                STEPPED_FRAMES["races"] += 1  # a store that is not the successor
            state = stored
            if core.cpu.lr not in VBLANK_RANDOM_CALLERS:
                values.append(stored >> 16)
    return values, state


def emulator_ai(game: Game, seed: int, limit: int = 30) -> tuple:
    """Run from the base until the opponent's move choice is in
    gBattleBufferB[1] and gather the main loop's Random() outputs (the
    tape). The AI can take more than a frame of CPU time, so VBlank
    interrupts it mid-script; this tape, not a single seed position, is
    what the AI consumed."""
    game.set_seed(seed)
    tape = []
    current = seed
    for _ in range(limit):
        values, current = frame_logic_draws(game, current)
        tape += values
        ai = game.emu.read_u32(game.emu.read_u32(G_BATTLE_RESOURCES) + 0x14)
        raw = game.emu.read_bytes(ai, 0x1C)
        buffer = game.emu.read_bytes(G_BATTLE_BUFFER_B + 0x200, 4)
        if buffer[1] == 10 and struct.unpack_from("<I", raw, 12)[0] == 0:
            return (buffer[2], tuple(struct.unpack_from("4b", raw, 4)), tuple(raw[0x18:0x1C])), tape
    return None, tape


def check_trainer_ai(game: Game) -> None:
    """Per seed: the move slot the AI chooses, the four scores and the four
    simulatedRNG values read from gBattleResources->ai, and the frame's draw
    count must equal the simulator's. AI_TRIALS seeds per case."""
    rom = ROM.read_bytes()
    flags_in_rom = {tid: struct.unpack_from("<I", rom, ROM_TRAINERS + 40 * tid + 28)[0]
                    for tid in (TRAINER_FLAGS_1, TRAINER_FLAGS_7)}
    base = ai_base(game)
    if isinstance(base, str):
        report("trainer_ai_matches_emulator", False, base)
        return
    rand = random.Random(20261209)
    cases = []
    for flags, count in ((1, 3), (7, 5)):
        cases += [ai_case(rand, flags) for _ in range(count)]
    cases += [fixed_ai_case(rand, **spec) for spec in FIXED_AI_CASES]
    lines = []
    all_ok = flags_in_rom == {TRAINER_FLAGS_1: 1, TRAINER_FLAGS_7: 7}
    total = exact_total = 0
    for number, case in enumerate(cases):
        emu_counts = [0] * 4
        exact = 0
        first_bad = None
        for _ in range(AI_TRIALS):
            game.restore(base)
            write_ai_case(game, case)
            seed = rand.getrandbits(32)
            result, tape = emulator_ai(game, seed)
            if result is None:
                first_bad = first_bad or (hex(seed), "no AI result in 30 frames")
                continue
            emu_view = (*result, 0)  # 0: every logic draw on the tape was used
            sim_view = sim_ai(case, tape)
            emu_counts[emu_view[0] & 3] += 1
            if emu_view == sim_view:
                exact += 1
            elif first_bad is None:
                first_bad = (hex(seed), "emu", emu_view, "sim", sim_view)
        # Distribution: the simulator's own choice frequencies over 4000 seeds.
        sim_counts = [0] * 4
        sim_rand = random.Random(number)
        for _ in range(4000):
            sim_counts[sim_ai(case, sim_rand.getrandbits(32))[0]] += 1
        top = max(range(4), key=lambda slot: sim_counts[slot])
        in_bound, detail = within_bound(emu_counts[top], AI_TRIALS, sim_counts[top] / 4000) \
            if 0 < sim_counts[top] < 4000 else (emu_counts[top] in (0, AI_TRIALS), "deterministic")
        ok = exact == AI_TRIALS and in_bound
        all_ok = all_ok and ok
        total += AI_TRIALS
        exact_total += exact
        moves = [MOVES[m]["name"] for m in case["enemy"].moves]
        lines.append(f"{'ok  ' if ok else 'FAIL'} case {number} flags {case['flags']} "
                     f"{SPECIES[case['enemy'].species]['name']} {moves} vs "
                     f"{SPECIES[case['player'].species]['name']}: per-seed {exact}/{AI_TRIALS}; "
                     f"slots emu {emu_counts}; top slot {detail}"
                     + (f"; first mismatch {first_bad}" if first_bad else ""))
    for line in lines:
        print("   ", line)
    report("trainer_ai_matches_emulator", all_ok,
           f"{len(cases)} cases x {AI_TRIALS} seeds, {exact_total}/{total} exact (slot, scores, "
           f"simulatedRNG, full logic-draw tape); {STEPPED_FRAMES['frames']} frames began with the "
           f"main loop inside Random() and were single-stepped, {STEPPED_FRAMES['races']} with "
           f"VBlank's draws erased; aiFlags in ROM {flags_in_rom}")


# ---------------------------------------------------------------------------

CHECKS = {
    "data": lambda game, rom: check_data(rom),
    "rng_matches_emulator": lambda game, rom: check_rng(game),
    "stats_match_party": lambda game, rom: check_stats(game),
    "damage_matches_emulator": lambda game, rom: check_damage(game),
    "held_out_never_trained": lambda game, rom: check_held_out(),
    "evolution_target_cases": lambda game, rom: check_evolution_target(),
    "battle_state_shape": lambda game, rom: check_battle_state_shape(game),
    "make_wild_matches_emulator": lambda game, rom: check_make_wild(game),
    "rates_match_emulator": lambda game, rom: check_rates(game),
    "trainer_ai_matches_emulator": lambda game, rom: check_trainer_ai(game),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=sorted(CHECKS))
    args = parser.parse_args()
    rom = ROM.read_bytes()
    if rom[0xAC:0xB0] != b"BPRE" or rom[0xBC] != 0:
        report("rom_revision", False, "expected BPRE revision 0")
        sys.exit(1)
    game = Game()
    for name in args.only or CHECKS:
        CHECKS[name](game, rom)
    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
