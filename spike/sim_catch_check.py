"""Conformance checks for catching (Task I6).

    .venv/bin/python spike/sim_catch_check.py [--only formula|bag|flow|controls]

Each check compares the simulator (src/pokellmon/sim) with the real game in
mGBA (states/wild_menu.state, with the bag's Poke Balls, the enemy's HP and
status and the Pokedex flags written in as setup - state injection, logged
here), or with the pret source where noted.

- formula (catch_formula_matches_emulator): a real Poke Ball throw with a
  seed written into gRngValue on the frame boundary before the catch command
  runs; the command's Random() draws are then the seed's 3rd outputs onward
  (two VBlank draws per frame, as in sim_battle_check). Per case (ball, HP,
  status, species) and seed: the number of shakes and the draws taken must
  equal sim.ball_shakes(catch_odds(...), Rng(seed + 2 VBlank draws)). Seeds
  are random ones plus ones whose next draw is exactly the shake threshold
  -1, 0 and +1, which pin the threshold itself.
- bag (bag_flow_matches_emulator): a recorded key sequence through the battle
  bag on both sides; after every key, gBagMenuState's pocket, cursors and
  itemsAbove equal the simulator's BagScreen fields, and the read_state
  situation agrees. The sequence switches pockets, moves the cursor, opens
  and cancels the item menu, and ends by cancelling the bag.
- flow (catch_flow_matches_emulator): Tools.use_item("POKE BALL") then
  Tools.choose("no") at the nickname box, on the real game and on a SimGame
  built from the same fixture; every call's result and read_state fields must
  agree on a simulator seed that follows the real flow (the dice differ).
- controls: red variants that must fail: a rounded shake threshold, the RNG
  read without the VBlank offset, a bag that opens 8 frames late, a bag whose
  pocket order is wrong, and a simulator that does not skip the dex screen.
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from outcome_table import ROM, STATES  # noqa: E402
from pokellmon.emu import Emu  # noqa: E402
from pokellmon.sim import battle as sim  # noqa: E402
from pokellmon.sim import screens  # noqa: E402
from pokellmon.sim.game import (SimGame, SimUnsupported,  # noqa: E402
                              start_wild_battle)
from pokellmon.sim.rng import Rng, advance  # noqa: E402
from pokellmon.sim.runner import SimEmu, read_state as sim_read_state  # noqa: E402
from pokellmon.sim.worldgen import generate_world, register, unregister  # noqa: E402
from pokellmon.state import (MON_HP, read_state, PLAYER_PARTY, u16)  # noqa: E402
from pokellmon.text import BATTLE_TEXT, decode_page  # noqa: E402
from pokellmon.tools import Tools  # noqa: E402
from sim_battle_check import mon_from_party  # noqa: E402

G_RNG_VALUE = 0x03005000
G_BM = 0x02023BE4 + 0x58          # gBattleMons[1] (the foe)
BM_HP, BM_MAX_HP, BM_STATUS1, BM_SPECIES = 0x28, 0x2C, 0x4C, 0x00
BAG = 0x0203ACFC                  # gBagMenuState (BPRE.ld)
BAG_POCKET, BAG_ITEMS_ABOVE, BAG_CURSOR = 6, 8, 14
G_ENEMY_PARTY = 0x0202402C
VBLANK_DRAWS = 2
# Poke Balls pocket, items pocket: (item id, quantity).
POKE_BALL, GREAT_BALL, ULTRA_BALL, POTION = 4, 3, 2, 13
PIDGEY = 16

class Real:
    """The emulator fixture: a wild battle at the action menu."""

    def __init__(self) -> None:
        self.emu = Emu(ROM, states_dir=STATES)

    def setup(self, *, balls=((POKE_BALL, 10),), items=(), hp=None, status=0,
               species=PIDGEY, dex=()) -> None:
        emu = self.emu
        emu.load_state_from(STATES / "wild_menu.state")
        sb1 = emu.read_u32(0x03005008)
        sb2 = emu.read_u32(0x0300500C)
        key = u16(emu.read_bytes(sb2, 0xF24), 0xF20)
        for base, slots in ((0x430, balls), (0x310, items)):
            for i, (item, quantity) in enumerate(slots):
                emu.write_u16(sb1 + base + i * 4, item)
                emu.write_u16(sb1 + base + i * 4 + 2, quantity ^ key)
            emu.write_u16(sb1 + base + len(slots) * 4, 0)
        if hp is not None:
            emu.write_u16(G_BM + BM_HP, hp)
            # the party record the caught mon is copied from (MON_HP)
            emu.write_u16(G_ENEMY_PARTY + MON_HP, hp)
        emu.write_u16(G_BM + BM_SPECIES, species)
        emu.write_u16(G_BM + BM_STATUS1, status & 0xFFFF)
        emu.write_u16(G_BM + BM_STATUS1 + 2, status >> 16)
        for caught in dex:
            # DexScreen_GetSetPokedexFlag: index (dexNo-1)/8, bit (dexNo-1)%8,
            # the owned and seen flags plus SaveBlock1's anticheat mirrors.
            index, mask = (caught - 1) // 8, 1 << ((caught - 1) % 8)
            for address in (sb2 + 0x28 + index, sb2 + 0x5C + index,
                            sb1 + 0x5F8 + index, sb1 + 0x3A18 + index):
                emu.write_u8(address, emu.read_u8(address) | mask)

    def snapshot(self) -> bytes:
        return self.emu.snapshot()

    def restore(self, data: bytes) -> None:
        self.emu.restore(data)


def first_logic_draw(seed: int) -> int:
    return advance(seed, VBLANK_DRAWS + 1) >> 16


def boundary_seeds(threshold: int, limit: int = 4_000_000) -> list[int]:
    """Seeds that pin the shake threshold: the first logic draw at threshold
    -1, 0 and +1, and one where the first draw passes and the second is at
    the threshold."""
    wanted = {threshold - 1: None, threshold: None, threshold + 1: None}
    second = None
    seed = 0x13579BDF
    for _ in range(limit):
        first = first_logic_draw(seed)
        if first in wanted and wanted[first] is None:
            wanted[first] = seed
        if second is None and first < threshold \
                and (advance(seed, VBLANK_DRAWS + 2) >> 16) == threshold:
            second = seed
        if second is not None and all(value is not None for value in wanted.values()):
            break
        seed = (seed + 0x9E3779B1) & 0xFFFFFFFF
    seeds = [value for value in wanted.values() if value is not None]
    if second is not None:
        seeds.append(second)
    return seeds


def logic_rng(seed: int) -> Rng:
    """The simulator's view of the same stream: past the two VBlank draws."""
    rng = Rng(seed)
    for _ in range(VBLANK_DRAWS):
        rng.next()
    return rng


def sim_shakes(odds: int, seed: int) -> int:
    return sim.ball_shakes(odds, logic_rng(seed))


def real_throw(real: Real, seed: int, max_frames: int = 2500) -> dict:
    """One throw from the action menu with the seed written before the catch
    command; returns the logic draws and the shakes."""
    emu = real.emu
    emu.step(60)
    for key in ("up", "left", "right"):
        emu.press(key)
        emu.step(24)
    emu.press("a")
    emu.step(120)
    for _ in range(2):
        emu.press("left")
        emu.step(60)
    for _ in range(2):
        emu.press("right")
        emu.step(120)
    emu.press("up")
    emu.step(40)
    emu.press("a")
    emu.step(120)
    emu.press("up")
    emu.step(40)
    emu.press("a")
    # Write the seed at every frame boundary; the shake loop's frame is the
    # first whose RNG steps by more than the two VBlank draws.
    draws = None
    for _ in range(max_frames):
        emu.write_u16(G_RNG_VALUE, seed & 0xFFFF)
        emu.write_u16(G_RNG_VALUE + 2, seed >> 16)
        emu.step(1)
        after = emu.read_u32(G_RNG_VALUE)
        for k in range(1, 9):
            if after == advance(seed, VBLANK_DRAWS + k):
                draws = k
                break
        if draws is not None:
            break
    if draws is None:
        return {"error": "the catch command never ran"}
    escapes = {"Oh, no": 0, "Aww": 1, "Aargh": 2, "Shoot": 3, "Gotcha": 4}
    shakes = text = None
    for frame in range(900):
        emu.step(1)
        if frame % 3 == 0:
            raw = emu.read_bytes(BATTLE_TEXT, 32)
            end = raw.find(b"\xff")
            shown = decode_page(raw[:end if end >= 0 else 32])[0]
            for prefix, count in escapes.items():
                if shown.startswith(prefix):
                    shakes, text = count, shown
        if shakes is not None:
            break
        if frame % 30 == 29:  # speed the text up
            emu.press("a")
    return {"seed": seed, "draws": draws, "shakes": shakes, "text": text}


# ---------------------------------------------------------------------------
# formula
# ---------------------------------------------------------------------------

# (label, ball, hp, status, species)
FORMULA_CASES = (
    ("poke_full", POKE_BALL, 16, 0, PIDGEY),
    ("poke_half", POKE_BALL, 8, 0, PIDGEY),
    ("poke_one", POKE_BALL, 1, 0, PIDGEY),
    ("great_full", GREAT_BALL, 16, 0, PIDGEY),
    ("ultra_full", ULTRA_BALL, 16, 0, PIDGEY),
    ("poke_sleep", POKE_BALL, 16, 0x1, PIDGEY),
    ("poke_poison", POKE_BALL, 16, 0x8, PIDGEY),
    ("poke_paralyzed", POKE_BALL, 16, 0x40, PIDGEY),
    ("poke_abra", POKE_BALL, 15, 0, 63),
)
FORMULA_RANDOM_SEEDS = 10


def check_formula() -> dict:
    real = Real()
    failures = []
    total = 0
    for label, ball, hp, status, species in FORMULA_CASES:
        real.setup(balls=((ball, 99),), hp=hp, status=status, species=species)
        base = real.snapshot()
        max_hp = real.emu.read_u16(G_BM + BM_MAX_HP)
        catch_rate = sim.SPECIES[species]["catch_rate"]
        odds = sim.catch_odds(catch_rate, sim.BALL_CATCH_BONUSES[ball],
                              max_hp, hp, status)
        if odds > 254:
            seeds = [random.Random(label).getrandbits(32) for _ in range(3)]
        else:
            seeds = boundary_seeds(sim.shake_threshold(odds))
        rand = random.Random(label)
        seeds += [rand.getrandbits(32) for _ in range(FORMULA_RANDOM_SEEDS)]
        for seed in seeds:
            real.restore(base)
            row = real_throw(real, seed)
            total += 1
            if "draws" not in row:
                failures.append((label, seed, row))
                continue
            expected = sim_shakes(odds, seed)
            if row["shakes"] != expected:
                failures.append((label, seed, "shakes", row["shakes"],
                                 expected, "draws", row["draws"]))
            expected_draws = (0 if odds > 254 else
                              (4 if expected == 4 else expected + 1))
            if row["draws"] != expected_draws:
                failures.append((label, seed, "draws", row["draws"],
                                 expected_draws))
    return {"throws": total, "failures": failures}


# ---------------------------------------------------------------------------
# bag
# ---------------------------------------------------------------------------

# (wait before the key, key, frames after it before the read). The waits keep
# every key outside the measured bands (the bag takes input from 52..57 frames
# after BAG, a pocket switch ends by 14, the item menu takes A from 6); the
# read after the bag's close waits past it (67).
BAG_SEQUENCE = (
    (60, "up", 60), (24, "left", 60), (24, "right", 60), (120, "a", 60),
    # 60 frames after BAG: the bag takes input from 52..57, so this right is
    # taken (it pins the opening time).
    (0, "right", 60),
    (60, "left", 60), (60, "left", 60), (60, "left", 60), (60, "left", 60),
    (60, "right", 60), (60, "right", 60),                  # to Poke Balls
    (40, "down", 60), (24, "down", 60), (24, "up", 60), (24, "up", 60),
    (40, "a", 60), (24, "down", 60), (24, "a", 60),        # item menu: CANCEL
    (40, "up", 60), (24, "up", 60), (24, "b", 130),        # cursor, close
)


def bag_trace_real(real: Real, sequence) -> list[dict]:
    emu = real.emu
    rows = []
    for wait, key, settle in sequence:
        emu.step(wait)
        emu.press(key)
        emu.step(settle)
        state = read_state(emu)
        rows.append({
            "key": key, "sit": state["situation"],
            "pocket": emu.read_u16(BAG + BAG_POCKET),
            "cursor": [emu.read_u16(BAG + BAG_CURSOR + 2 * i) for i in range(3)],
            "above": [emu.read_u16(BAG + BAG_ITEMS_ABOVE + 2 * i) for i in range(3)],
        })
    return rows


def bag_trace_sim(real: Real, sequence, seed: int = 0) -> list[dict]:
    world = generate_world(0)
    register(world)
    try:
        game = SimGame(world, Rng(seed))
        game.mons = [mon_from_party(real.emu.read_bytes(PLAYER_PARTY, 0x64))]
        game.bag = {"items": [{"item": POTION, "name": sim.ITEMS[POTION],
                               "quantity": 3}],
                    "key_items": [],
                    "poke_balls": [{"item": POKE_BALL, "name": sim.ITEMS[POKE_BALL],
                                    "quantity": 10}],
                    "tm_hm": [], "berries": []}
        game._sync_party()
        enemy = mon_from_party(real.emu.read_bytes(G_ENEMY_PARTY, 0x64))
        game.begin_battle(lambda bag: sim.WildBattle(
            game.mons, enemy, bag, game.rng, **game.battle_kwargs()))
        game.battle_lines = []
        game._battle_text_done()
        rows = []
        for wait, key, settle in sequence:
            game.advance(wait)
            try:
                game.press(key)
                game.advance(settle)
                screen = game.bag_screen
                rows.append({
                    "key": key, "sit": game.state()["situation"],
                    "pocket": None if screen is None else screen.pocket,
                    "cursor": None if screen is None else list(screen.cursor),
                    "above": None if screen is None else list(screen.items_above),
                })
            except SimUnsupported as exc:
                rows.append({"key": key, "sit": f"refused: {exc}",
                             "pocket": None, "cursor": None, "above": None})
                break
        return rows
    finally:
        unregister(world)


def check_bag() -> dict:
    real = Real()
    real.setup(balls=((POKE_BALL, 10),), items=((POTION, 3),), dex=(PIDGEY,))
    real_rows = bag_trace_real(real, BAG_SEQUENCE)
    sim_rows = bag_trace_sim(real, BAG_SEQUENCE)
    mismatches = []
    for index, (want, got) in enumerate(zip(real_rows, sim_rows)):
        if want["sit"] != got["sit"]:
            mismatches.append((index, want["key"], "sit", want["sit"],
                               got["sit"]))
        if want["sit"] != "bag_menu":
            continue
        for field in ("pocket", "cursor", "above"):
            if want[field] != got[field]:
                mismatches.append((index, want["key"], field, want[field],
                                   got[field]))
    return {"keys": len(BAG_SEQUENCE), "mismatches": mismatches,
            "real": real_rows}


# ---------------------------------------------------------------------------
# flow
# ---------------------------------------------------------------------------

FLOW_SEEDS = 16


def brief(state: dict) -> dict:
    battle = state["battle"]
    return {"sit": state["situation"], "comm": state["battle_communication"],
            "cb2": hex(state["callback2"]), "text": state["text"],
            "ready": state["text_ready"], "page": state["text_page"],
            "ib": state["in_battle"], "out": state["battle_outcome"],
            "party": [(m["name"], m["hp"]) for m in state["party"]],
            "bat": battle and ((battle["player"] or {}).get("name"),
                               (battle["player"] or {}).get("hp"),
                               (battle["enemy"] or {}).get("name"),
                               (battle["enemy"] or {}).get("hp"))}


def check_flow() -> dict:
    real = Real()
    real.setup(balls=((POKE_BALL, 10),), hp=8, dex=(PIDGEY,))
    party = [mon_from_party(real.emu.read_bytes(PLAYER_PARTY, 0x64))]
    enemy = mon_from_party(real.emu.read_bytes(G_ENEMY_PARTY, 0x64))
    name = read_state(real.emu)["player_name"]
    tools = Tools(real.emu)
    real_rows = []
    for call in ('use_item("POKE BALL")', "wait(240)", 'choose("no")'):
        if call.startswith("wait"):
            real.emu.step(240)
            result = "wait"
        else:
            result = eval("tools." + call)
        real_rows.append((call, result, brief(read_state(real.emu))))
    followed, mismatches, refused = 0, [], []
    for seed in range(FLOW_SEEDS):
        try:
            rows = flow_sim(party, enemy, name, seed)
        except SimUnsupported as exc:
            refused.append(str(exc))
            continue
        count, bad, diverged = compare_calls(real_rows, rows)
        if not diverged:
            followed += 1
        mismatches.extend((seed,) + item for item in bad)
    return {"calls": len(real_rows), "followed": followed,
            "mismatches": mismatches, "refused": refused}


def flow_sim(party, enemy, name: str, seed: int) -> list[dict]:
    world = generate_world(0)
    register(world)
    try:
        game = SimGame(world, Rng(seed))
        game.mons = copy.deepcopy(party)
        game.player_name = name
        game.bag = {"items": [], "key_items": [],
                    "poke_balls": [{"item": POKE_BALL, "name": sim.ITEMS[POKE_BALL],
                                    "quantity": 10}],
                    "tm_hm": [], "berries": []}
        game.caught_species = {PIDGEY}
        game._sync_party()
        foe = copy.deepcopy(enemy)
        game.begin_battle(lambda bag: sim.WildBattle(
            game.mons, foe, bag, game.rng, **game.battle_kwargs()))
        game.battle_lines = []
        game._battle_text_done()
        emu = SimEmu(game)
        tools = Tools(emu)
        rows = []
        for call in ('use_item("POKE BALL")', "wait(240)", 'choose("no")'):
            if call.startswith("wait"):
                game.advance(240)
                result = "wait"
            else:
                result = eval("tools." + call)
            rows.append((call, result, brief(sim_read_state(emu))))
        return rows
    finally:
        unregister(world)


def compare_calls(real_rows, sim_rows):
    mismatches = []
    for index, (rrow, srow) in enumerate(zip(real_rows, sim_rows)):
        if rrow[1] != srow[1]:
            # The item name's accent and the shake text are exact; any
            # difference is a divergence.
            return index, mismatches, True
        want, got = rrow[2], srow[2]
        for field in ("sit", "comm", "cb2", "text", "ready", "page", "party",
                      "bat", "ib", "out"):
            if field in ("text", "page", "ready") and not want["ready"]:
                continue
            if field in ("comm", "cb2") and not want["ib"]:
                continue
            if want[field] != got[field]:
                mismatches.append((index, rrow[0], field, want[field],
                                   got[field]))
    return len(real_rows), mismatches, False


def failed_throw_turn() -> tuple[bool, str]:
    """A failed throw lets the foe act (BattleScript_ShakeBallThrow ends in
    finishaction, not finishturn) on the real game and in the simulator."""
    real = Real()
    real.setup(balls=((POKE_BALL, 10),), hp=16, dex=(PIDGEY,))
    odds = sim.catch_odds(255, 10, 16, 16, 0)
    seed = boundary_seeds(sim.shake_threshold(odds))[2]  # threshold + 1
    row = real_throw(real, seed)
    if row.get("shakes") != 0:
        return False, f"the seed gave {row.get('shakes')} shakes, not 0"
    seen = None
    for _ in range(2000):
        real.emu.step(1)
        state = read_state(real.emu)
        if state["text"] and state["text"].startswith("Wild "):
            seen = state["text"]
            if "used" in seen and state["text_ready"]:
                break
        if state["text_ready"] and state["text"]:
            real.emu.press("a")
    if not seen or "used" not in seen:
        return False, f"the real foe did not act after a failed throw: {seen!r}"
    world = generate_world(0)
    register(world)
    try:
        game = SimGame(world, Rng(0))
        game.mons = [mon_from_party(real.emu.read_bytes(PLAYER_PARTY, 0x64))]
        game._sync_party()
        foe = mon_from_party(real.emu.read_bytes(G_ENEMY_PARTY, 0x64))
        game.bag["poke_balls"] = [{"item": POKE_BALL,
                                   "name": sim.ITEMS[POKE_BALL],
                                   "quantity": 10}]
        game.begin_battle(lambda bag: sim.WildBattle(
            game.mons, foe, bag, game.rng, **game.battle_kwargs()))
        game.battle_lines = []
        game._battle_text_done()
        battle = game.battle
        battle.rng = HighRng(battle.rng)
        lines = battle.act("item:POKE BALL")
    finally:
        unregister(world)
    foe_lines = [line for line in lines if line.startswith("Wild ")]
    if not foe_lines or "used" not in foe_lines[0]:
        return False, f"the simulator's foe did not act: {lines}"
    return True, f"real {seen!r}, sim {foe_lines[0]!r}"


class HighRng:
    """An Rng wrapper whose first draws are 0xFFFF (a throw with no shakes),
    then the real stream: the foe's move choice and hit still run."""

    def __init__(self, real, count: int = 4) -> None:
        self.real = real
        self.left = count
        self.seed = real.seed

    def next(self) -> int:
        if self.left:
            self.left -= 1
            return 0xFFFF
        return self.real.next()


# ---------------------------------------------------------------------------
# a catchable world (sim only)
# ---------------------------------------------------------------------------

def catchable_world() -> dict:
    """generate_world(catchable=True): the start bag has balls and the wild
    species are in the dex; a wild encounter caught through the Tools adds
    the mon and ends the battle with gBattleOutcome = caught (7)."""
    world = generate_world(3, catchable=True)
    if not world.bag.get("poke_balls") or not world.caught_species:
        return {"ok": False, "why": "the catchable world has no balls or dex"}
    register(world)
    try:
        for seed in range(60):
            game = SimGame(world, Rng(seed))
            if game.mons is None:
                return {"ok": False, "why": "no start party"}
            entry = next(iter(next(iter(game.encounters.values()))))
            mon = sim.make_wild(entry[0], entry[1], game.rng)
            mon.hp = 1
            start_wild_battle(game, mon, 0)
            emu = SimEmu(game)
            tools = Tools(emu)
            try:
                for _ in range(60):
                    state = game.state()
                    if state["situation"] == "battle_menu":
                        break
                    if state["situation"] == "battle":
                        tools.advance()
                    elif state["situation"] == "choice":
                        tools.choose("no")
                    else:
                        break
                before = len(game.party)
                result = tools.use_item("POKE BALL")
                if not result.startswith("ok:"):
                    return {"ok": False, "why": result}
                for _ in range(40):
                    state = game.state()
                    if state["situation"] == "choice":
                        tools.choose("no")
                    elif state["situation"] in ("battle", "battle_menu"):
                        if state["text"] and state["text_ready"]:
                            tools.advance()
                        else:
                            game.advance(120)
                    else:
                        break
                state = game.state()
                if state["battle_outcome"] == 7:
                    return {"ok": len(game.party) == before + 1,
                            "why": f"seed {seed}, party {len(game.party)}, "
                                   f"outcome {state['battle_outcome']}"}
            except SimUnsupported as exc:
                last = str(exc)
                continue
        return {"ok": False, "why": f"no seed caught; last refusal {last}"}
    finally:
        unregister(world)


# ---------------------------------------------------------------------------
# controls
# ---------------------------------------------------------------------------

def broken_threshold():
    """Sqrt rounded to the nearest integer instead of the BIOS's floor."""
    original = sim.sqrt32
    sim.sqrt32 = lambda value: round(math.sqrt(value))
    return lambda: setattr(sim, "sqrt32", original)


def broken_vblank():
    """The RNG read one draw early (the VBlank draws not skipped)."""
    original = sim_shakes
    globals()["sim_shakes"] = lambda odds, seed: sim.ball_shakes(odds, Rng(seed))
    return lambda: globals().__setitem__("sim_shakes", original)


def broken_bag_open():
    """The bag takes input 8 frames later than measured."""
    original = screens.BAG_OPEN_ACCEPT
    screens.BAG_OPEN_ACCEPT = (original[0] + 8, original[1] + 8)
    return lambda: setattr(screens, "BAG_OPEN_ACCEPT", original)


def broken_bag_pockets():
    """The pockets in the wrong order (key items and Poke Balls swapped)."""
    original = screens.BAG_POCKETS
    screens.BAG_POCKETS = ("items", "poke_balls", "key_items")
    return lambda: setattr(screens, "BAG_POCKETS", original)


def broken_dex():
    """The dex screen is never skipped: the battle forgets the caught flags
    and refuses to register a new species (the pre-step-2 refusal)."""
    original_init = sim.Battle.__init__
    original_register = sim.register_caught_species

    def init(self, *args, **kwargs):
        kwargs["dex_caught"] = frozenset()
        original_init(self, *args, **kwargs)

    def register(species, dex_caught, dex_seen):
        raise sim.Refused("the Pokedex registration screen is not ported")

    sim.Battle.__init__ = init
    sim.register_caught_species = register

    def restore():
        sim.Battle.__init__ = original_init
        sim.register_caught_species = original_register
    return restore


CONTROLS = {
    "rounded shake threshold": (broken_threshold, "formula"),
    "RNG without the VBlank offset": (broken_vblank, "formula"),
    "bag opens 8 frames late": (broken_bag_open, "bag"),
    "bag pockets in the wrong order": (broken_bag_pockets, "bag"),
    "dex screen not skipped": (broken_dex, "flow"),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    failed = False
    only = set(args.only.split(",")) if args.only else {"formula", "bag",
                                                       "flow", "turn", "world",
                                                       "controls"}
    if "formula" in only:
        result = check_formula()
        ok = not result["failures"]
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} catch_formula_matches_emulator: "
              f"{result['throws']} seeded throws, {len(result['failures'])} "
              "mismatches")
        for row in result["failures"][:6]:
            print("    ", row)
    if "bag" in only:
        result = check_bag()
        ok = not result["mismatches"]
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} bag_flow_matches_emulator: "
              f"{result['keys']} keys, {len(result['mismatches'])} mismatches")
        for row in result["mismatches"][:6]:
            print("    ", row)
    if "flow" in only:
        result = check_flow()
        ok = result["followed"] > 0 and not result["mismatches"]
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} catch_flow_matches_emulator: "
              f"{result['calls']} calls, {result['followed']}/{FLOW_SEEDS} "
              f"seeds follow, {len(result['mismatches'])} mismatches, "
              f"{len(result['refused'])} refused")
        for row in result["mismatches"][:6]:
            print("    ", row)
        for row in result["refused"][:3]:
            print("     refused:", row)
    if "turn" in only:
        ok, detail = failed_throw_turn()
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} failed_throw_turn: {detail}")
    if "world" in only:
        result = catchable_world()
        ok = result["ok"]
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} catchable_world: {result['why']}")
    if "controls" in only:
        for label, (install, part) in CONTROLS.items():
            restore = install()
            try:
                if part == "formula":
                    result = check_formula()
                    broke = bool(result["failures"])
                elif part == "bag":
                    result = check_bag()
                    broke = bool(result["mismatches"])
                else:
                    result = check_flow()
                    broke = bool(result["mismatches"]) or result["followed"] == 0
            finally:
                restore()
            ok = broke
            failed |= not ok
            print(f"{'PASS' if ok else 'FAIL'} red control '{label}': "
                  f"{'caught' if broke else 'not caught'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
