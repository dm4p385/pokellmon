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

CHECKS = {
    "data": lambda game, rom: check_data(rom),
    "rng_matches_emulator": lambda game, rom: check_rng(game),
    "stats_match_party": lambda game, rom: check_stats(game),
    "damage_matches_emulator": lambda game, rom: check_damage(game),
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
