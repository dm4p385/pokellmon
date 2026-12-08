"""Faint, "Use next POKéMON?", SHIFT and party-screen flows against mGBA (I4).

    .venv/bin/python spike/sim_faint_check.py [--only rollouts|keys|sweep|controls] [--seeds N]

Real side: FireRed states with bench mons written into RAM (state
injection: ``states/wild_menu.state``, ``states/debug_before_brock.state``),
the harness's own ``Tools`` driving the emulator. Sim side: a ``SimGame``
built from the same ``battle.Mon`` records, the same ``Tools`` calls through
``SimEmu``. Nothing of the harness's tool code is copied.

Checks:

- rollouts: each recorded tool-call list is replayed on the simulator under
  simulator seeds 0..N-1 (the real game's dice are not the simulator's, so
  a seed whose battle goes another way, seen as a different call result,
  is a divergence, not a mismatch). Every seed that follows the real
  flow must agree at every call on the situation, battle communication,
  callback2, the text (compared where the real text is fully typed; while it
  types, only the page's frame-by-frame progress is modelled, not compared),
  its ready, page, valid and source fields, the party's names and HP, the
  battle's two mons, the outcome and the call's result. The enemy's HP is
  compared exactly at 0 and otherwise as "alive" (damage rolls are battle.py's,
  proved by sim_battle_check). A case passes when at least one seed follows
  the real flow and none mismatches. Only the recorded call list is compared:
  the oracle continuation the check used to append is ordinary random play
  whose call count differs by seed, so it can never match exactly. Since the
  battle yes/no box reads as ``choice`` (state.classify), the fight, switch,
  run and use_item calls made at it are compared as the game's answers,
  refusals included; the choice flows themselves are sim_faint_switch_check's.
- unit: sim-only cases (no emulator): both mons fainting in one turn asks
  no SHIFT question (HITMARKER_PLAYER_FAINTED), and the party screen
  refuses TrySwitchInPokemon's egg, already-selected, ability-prevented and
  can't-switch failures.
- keys (key_fuzz): random key presses with random gaps from six starts
  (the yes/no boxes, the forced party screen, the action menu), real
  against simulator, compared at every read. A sequence passes when one
  simulator seed agrees at every read up to the end or a refusal. Battle
  text is compared only where it is settled; a sequence stops at the first
  answer that leaves the box, whose text then types over the next frames.
- sweep (entry_sweep): the opening A, a D-pad press and two As, the D-pad
  press at every second frame from 30 to 98 after the opening A.
- controls: four red controls (the box opens on NO, the party shown in the
  save order, the screen opening 4 frames late, close_menu reading at the
  old 120-frame wait) must each fail something.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from outcome_table import ROM, STATES  # noqa: E402
from pokellmon.data import SPECIES  # noqa: E402
from pokellmon.emu import Emu  # noqa: E402
from pokellmon.sim import battle as sim  # noqa: E402
from pokellmon.sim import game as game_module  # noqa: E402
from pokellmon.sim import screens  # noqa: E402
from pokellmon.sim.game import SimGame, SimUnsupported, party_record  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import SimEmu, read_state as sim_read_state  # noqa: E402
from pokellmon.sim.worldgen import generate_world, register, unregister  # noqa: E402
from pokellmon.state import (BATTLE_MON_HP, BATTLE_MON_SIZE, BATTLE_MONS,  # noqa: E402
                             CHARS, MON_HP, PLAYER_PARTY, SUBSTRUCT_ORDER,
                             decrypted_secure, read_state, u16, u32)
from pokellmon.tools import Tools  # noqa: E402
from sim_battle_check import mon_from_party  # noqa: E402

ENEMY_PARTY = 0x0202402C
PLAYER_COUNT = 0x02024029
TACKLE = 33
SLOW = 2000  # an enemy speed that always moves last and fails most runs
ENCODE = {value: key for key, value in CHARS.items()}
BM, BMS = BATTLE_MONS, BATTLE_MON_SIZE


def by(name: str) -> int:
    return next(s for s, v in SPECIES.items() if v["name"] == name)


def encode_name(text: str, size: int) -> bytes:
    out = bytes(ENCODE[c] for c in text)[:size]
    return out + b"\xff" * (size - len(out))


def encode_mon(mon, template: bytes) -> bytes:
    """A 100-byte party struct for a sim Mon, OT data from ``template``."""
    raw = bytearray(template)
    ot_id = u32(template, 4)
    raw[0:4] = mon.personality.to_bytes(4, "little")
    raw[8:18] = encode_name(mon.name, 10)
    raw[0x13] = 0x02  # hasSpecies
    subs = [bytearray(12) for _ in range(4)]
    growth, attacks, evs, misc = subs
    growth[0:2] = mon.species.to_bytes(2, "little")
    growth[2:4] = mon.held_item.to_bytes(2, "little")
    growth[4:8] = mon.exp.to_bytes(4, "little")
    growth[8] = mon.pp_bonuses
    growth[9] = 70
    for i, move in enumerate(mon.moves):
        attacks[2 * i:2 * i + 2] = move.to_bytes(2, "little")
        attacks[8 + i] = mon.pp[i]
    for i, ev in enumerate(mon.evs):
        evs[i] = ev
    ivword = sum(iv << (5 * i) for i, iv in enumerate(mon.ivs))
    if SPECIES[mon.species]["abilities"][1] and mon.personality & 1:
        ivword |= 1 << 31
    misc[2:4] = (5 | (4 << 7) | (4 << 11)).to_bytes(2, "little")
    misc[4:8] = ivword.to_bytes(4, "little")
    plain = bytearray(48)
    for kind, pos in enumerate(SUBSTRUCT_ORDER[mon.personality % 24]):
        plain[pos * 12:pos * 12 + 12] = subs[kind]
    checksum = sum(u16(plain, i) for i in range(0, 48, 2)) & 0xFFFF
    raw[0x1C:0x1E] = checksum.to_bytes(2, "little")
    key = mon.personality ^ ot_id
    for i in range(0, 48, 4):
        raw[0x20 + i:0x24 + i] = (u32(plain, i) ^ key).to_bytes(4, "little")
    raw[0x50:0x54] = mon.status.to_bytes(4, "little")
    raw[0x54] = mon.level
    raw[0x56:0x58] = mon.hp.to_bytes(2, "little")
    for off, k in ((0x58, "max_hp"), (0x5A, "atk"), (0x5C, "def"),
                   (0x5E, "spe"), (0x60, "spa"), (0x62, "spd")):
        raw[off:off + 2] = mon.stats[k].to_bytes(2, "little")
    return bytes(raw)


# -- the real fixtures -------------------------------------------------------


class Real:
    """The emulator with the fixtures' setups; ``mons`` and ``enemy`` are
    the sim Mon records of what was written."""

    def __init__(self) -> None:
        self.emu = Emu(ROM, states_dir=STATES)
        self.tools = Tools(self.emu)
        self.mons: list = []
        self.enemy: list = []
        self.trainer = False
        self.fixture: dict = {}  # read_state at the fixture's action menu

    def write(self, addr: int, data: bytes) -> None:
        for i, byte in enumerate(data):
            self.emu.write_u8(addr + i, byte)

    def bench(self, template: bytes, count: int) -> None:
        rng = Rng(5)
        for i, name in enumerate(("RATTATA", "PIDGEY", "SPEAROW", "RATTATA",
                                  "PIDGEY")[:count], 1):
            mon = sim.create_mon(by(name), 8, rng)
            self.mons.append(mon)
            self.write(PLAYER_PARTY + i * 0x64, encode_mon(mon, template))
        self.emu.write_u8(PLAYER_COUNT, 1 + count)

    def lead_hp(self, hp: int) -> None:
        self.emu.write_u16(BM + BATTLE_MON_HP, hp)
        self.emu.write_u16(PLAYER_PARTY + MON_HP, hp)
        self.mons[0].hp = hp

    def tackle_only(self) -> None:
        for i in range(4):
            self.emu.write_u16(BM + BMS + 0x0C + 2 * i, TACKLE)
            self.emu.write_u8(BM + BMS + 0x24 + i, 35)
        self.enemy[0].moves, self.enemy[0].pp = [TACKLE] * 4, [35] * 4

    def slow_enemy(self) -> None:
        self.emu.write_u16(BM + BMS + 6, SLOW)
        self.enemy[0].stats["spe"] = SLOW

    def wild(self, bench: int = 3, lead_hp: int | None = 1) -> None:
        self.trainer = False
        self.emu.load_state_from(STATES / "wild_menu.state")
        template = self.emu.read_bytes(PLAYER_PARTY, 0x64)
        self.mons = [mon_from_party(template)]
        self.bench(template, bench)
        self.enemy = [mon_from_party(self.emu.read_bytes(ENEMY_PARTY, 0x64))]
        self.enemy[0].hp = self.emu.read_u16(BM + BMS + BATTLE_MON_HP)
        if lead_hp is not None:
            self.lead_hp(lead_hp)
        self.tackle_only()
        self.fixture = read_state(self.emu)

    def trainer_battle(self, enemy_hp=None, lead_hp=None, bench: int = 2,
                       slow: bool = False) -> None:
        self.trainer = True
        self.emu.load_state_from(STATES / "debug_before_brock.state")
        template = self.emu.read_bytes(PLAYER_PARTY, 0x64)
        lead = mon_from_party(template)
        lead.exp = sim.exp_for_level(lead.species, lead.level)
        lead.moves, lead.pp = [TACKLE], [35]  # LEECH SEED is not ported
        for i in range(1, 4):
            self.emu.write_u16(BM + 0x0C + 2 * i, 0)
            self.emu.write_u8(BM + 0x24 + i, 0)
        self.write(PLAYER_PARTY, encode_mon(lead, template)[:0x50]
                   + template[0x50:])
        self.mons = [lead]
        self.bench(template, bench)
        etemplate = self.emu.read_bytes(ENEMY_PARTY, 0x64)
        first = mon_from_party(etemplate)
        foe = sim.create_mon(by("SPEAROW"), 10, Rng(9), trainer=True)
        foe.moves, foe.pp = [TACKLE] * 4, [35] * 4
        self.write(ENEMY_PARTY + 0x64, encode_mon(foe, etemplate))
        self.enemy = [first, foe]
        if lead_hp is not None:
            self.lead_hp(lead_hp)
        if enemy_hp is not None:
            self.emu.write_u16(BM + BMS + BATTLE_MON_HP, enemy_hp)
            self.enemy[0].hp = enemy_hp
        self.tackle_only()
        if slow:
            self.slow_enemy()
        self.fixture = read_state(self.emu)

    def game(self, seed: int):
        """A SimGame at the same action menu with the same mons and bag."""
        world = generate_world(0)
        register(world)
        try:
            return self._game(seed, world), world
        except BaseException:
            unregister(world)
            raise

    def _game(self, seed: int, world):
        state = self.fixture
        game = SimGame(world, Rng(seed))
        game.mons = copy.deepcopy(self.mons)
        game.player_name = state["player_name"]
        game.bag = {pocket: copy.deepcopy(items)
                    for pocket, items in state["bag"].items()}
        for mon, shown in zip(game.mons, state["party"]):
            if shown["nickname"] != shown["name"]:
                mon.nickname = shown["nickname"]
        game._sync_party()
        enemy = copy.deepcopy(self.enemy)
        if self.trainer:
            game.begin_battle(lambda bag: sim.TrainerBattle(
                game.mons, enemy, 0, bag, game.rng, trainer_class="CAMPER",
                trainer_name="LIAM", items=(),
                **game.battle_kwargs()))
        else:
            game.begin_battle(lambda bag: sim.WildBattle(
                game.mons, enemy[0], bag, game.rng,
                **game.battle_kwargs()))
        game.battle_lines = []  # the fixture starts at the action menu
        game._battle_text_done()
        return game


def brief(state: dict) -> dict:
    battle = state["battle"]
    return {"sit": state["situation"], "comm": state["battle_communication"],
            "cb2": hex(state["callback2"]), "text": state["text"],
            "ready": state["text_ready"], "page": state["text_page"],
            "valid": state["text_valid"], "src": state["text_source"],
            "ib": state["in_battle"], "out": state["battle_outcome"],
            "party": [(m["name"], m["hp"]) for m in state["party"]],
            "bat": battle and ((battle["player"] or {}).get("name"),
                               (battle["player"] or {}).get("hp"),
                               (battle["enemy"] or {}).get("name"),
                               (battle["enemy"] or {}).get("hp"))}


# -- the cases ---------------------------------------------------------------

# name: (setup, calls, extra policy calls, mid-call setup index and code)
CASES = {
    "wild_fight": ("wild()", ["fight(1)", "fight(1)"]),
    "wild_switch_escape": ("wild()", ["fight(1)", "switch(3)"]),
    "wild_switch_fail": ("wild(); slow()", ["fight(1)", "switch(3)"]),
    "wild_run_fail_six": ("wild(5); slow()", ["fight(1)", "run()"]),
    "wild_run_escape": ("wild()", ["fight(1)", "run()"]),
    "wild_run_fail": ("wild(); slow()", ["fight(1)", "run()"]),
    "wild_item": ("wild()", ["fight(1)", "use_item('POTION')"]),
    "wild_item_party": ("wild()", ["fight(1)", "use_item('POTION', 2)"]),
    "wild_voluntary": ("wild(lead_hp=None)",
                       ["switch(3)", "switch(1)", "switch(4)"]),
    "wild_voluntary_5": ("wild(5, lead_hp=None)",
                         ["switch(5)", "switch(2)", "switch(6)"]),
    "wild_one_bench": ("wild(1)", ["fight(1)", "fight(1)", "advance()"]),
    "wild_five_bench": ("wild(5)", ["fight(1)", "switch(4)", "switch(6)"]),
    "trainer_shift_fight": ("trainer(enemy_hp=1)",
                            ["fight(1)", "wait", "fight(1)", "fight(1)"]),
    "trainer_shift_switch": ("trainer(enemy_hp=1)",
                             ["fight(1)", "wait", "switch(2)"]),
    "trainer_shift_unsettled": ("trainer(enemy_hp=1)",
                                ["fight(1)", "switch(2)"]),
    "trainer_forced": ("trainer(lead_hp=1, slow=True)", ["fight(1)"]),
    "trainer_forced_slow": ("trainer(lead_hp=1)", ["fight(1)"]),
    "trainer_shift_no": ("trainer(enemy_hp=1)",
                         ["fight(1)", "wait", "switch(2)", "switch(2)"]),
    "trainer_shift_six": ("trainer(enemy_hp=1, bench=5)",
                          ["fight(1)", "wait", "switch(5)"]),
    # close_menu on the SHIFT screen: B cancels, and the next read must be the
    # reshown battle screen, not a frame inside its 167-frame close. Raw keys
    # open the screen (the box's A is YES), so this case does not depend on
    # the "Use next POKéMON?" reading.
    "trainer_shift_close": ("trainer(enemy_hp=1)",
                            ["fight(1)", "wait", "a", "wait", "a", "wait",
                             "close_menu()"]),
}
# Only the recorded call list is compared. After it the check would play on
# with the oracle (fight/advance), but that continuation is ordinary random
# play: its call count differs by seed (a faint, a miss or a crit changes the
# number of calls), so it can never be compared exactly and adds no coverage
# the wild cases do not already have.
EXTRA_CALLS = 0
SETTLE_FRAMES = 180


def policy(state: dict) -> str | None:
    if state["situation"] in ("battle_menu", "battle_moves"):
        return "fight(1)"
    if state["situation"] == "battle":
        return "advance()"
    return None


def run_call(tools, call: str):
    """A tool call, or "wait" (the printer finishes the line) or a bare key
    (pressed, then 20 frames), which return None."""
    if call == "wait":
        tools.emu.step(SETTLE_FRAMES)
    elif call in ("a", "b", "up", "down"):
        tools.emu.press(call)
        tools.emu.step(20)
    else:
        return eval("tools." + call)


def drive(tools, read, calls: list[str], extra: int = EXTRA_CALLS):
    rows = []
    for call in calls:
        if call in ("wait", "a", "b", "up", "down"):
            run_call(tools, call)
            continue
        result = eval("tools." + call)
        rows.append((call, result, brief(read(tools.emu))))
    for _ in range(extra):
        state = read(tools.emu)
        if not state["in_battle"]:
            break
        call = policy(state)
        if call is None:
            break
        result = eval("tools." + call)
        rows.append((call, result, brief(read(tools.emu))))
    return rows


def sim_rollout(real: Real, setup: str, calls: list[str], seed: int,
                extra: int = EXTRA_CALLS):
    game, world = real.game(seed)
    try:
        if "slow()" in setup:
            for mon in game.battle.enemy_party:
                mon.stats["spe"] = SLOW
        emu = SimEmu(game)
        return drive(Tools(emu), sim_read_state, calls, extra=extra)
    finally:
        unregister(world)


def normal(result: str) -> str:
    """A call result without the enemy's damage number (a roll)."""
    return re.sub(r"enemy HP (\d+)->(?!0\b)\d+", r"enemy HP \1->alive", result)


# Cases where the enemy hits a mon that survives: its damage is a roll.
HIT_CASES = ("wild_voluntary", "wild_voluntary_5", "wild_five_bench",
             "wild_switch_fail")


def mask(row: dict, hits: bool) -> dict:
    row = dict(row)
    bat = row["bat"]
    if bat and bat[3]:
        row["bat"] = bat[:3] + ("alive",)
    if hits:
        if bat and bat[1]:
            row["bat"] = row["bat"][:1] + ("alive",) + row["bat"][2:]
        row["party"] = [(name, "alive" if hp else 0)
                        for name, hp in row["party"]]
    return row


def compare(real_rows, sim_rows, hits: bool = False):
    """(follows, mismatches): the number of calls the sim followed the real
    flow for, and the (index, field, real, sim) differences at calls whose
    result matched."""
    mismatches = []
    for index, (rrow, srow) in enumerate(zip(real_rows, sim_rows)):
        if normal(rrow[1]) != normal(srow[1]):
            return index, mismatches, True
        real, got = mask(rrow[2], hits), mask(srow[2], hits)
        for field, value in real.items():
            if field in ("text", "page", "valid", "src") and not real["ready"]:
                continue
            if field in ("comm", "cb2") and not real["ib"]:
                continue  # stale after the battle: the sim's free-state placeholders
            if field == "ready" and not value:
                continue  # mid-typing: the generic text typing gap (I2)
            if got[field] != value:
                mismatches.append((index, rrow[0], field, value, got[field]))
    diverged = len(real_rows) != len(sim_rows)
    return len(real_rows), mismatches, diverged


def run_cases(real: Real, seeds: int, only: tuple = ()):
    summary = {}
    for name, (setup, calls) in CASES.items():
        if only and name not in only:
            continue
        env = {"wild": real.wild, "trainer": real.trainer_battle,
               "slow": real.slow_enemy}
        exec(setup, env)
        real_rows = drive(real.tools, read_state, calls)
        followed, bad, refused = 0, [], []
        for seed in range(seeds):
            try:
                rows = sim_rollout(real, setup, calls, seed)
            except SimUnsupported as exc:
                refused.append(str(exc))
                continue
            count, mismatches, diverged = compare(real_rows, rows, name in HIT_CASES)
            if not diverged:
                followed += 1
            bad.extend((seed,) + m for m in mismatches)
        summary[name] = {"calls": len(real_rows), "followed": followed,
                         "mismatches": bad, "refused": refused}
    return summary


# -- sim-only unit cases (no emulator) ---------------------------------------

def _trainer_battle(seed: int = 7, *, struggle: bool = False) -> sim.TrainerBattle:
    """A trainer battle whose mons know one ported move each; with
    ``struggle`` the lead has no PP left (chosen before the action menu)."""
    rng = Rng(seed)
    player = [sim.create_mon(by("RATTATA"), 6, rng) for _ in range(3)]
    enemy = [sim.create_mon(by("RATTATA"), 6, rng) for _ in range(2)]
    tackle = next(m for m, v in sim.MOVES.items() if v["name"] == "TACKLE")
    growl = next(m for m, v in sim.MOVES.items() if v["name"] == "GROWL")
    for mon in player:
        mon.moves, mon.pp = [tackle], [sim.MOVES[tackle]["pp"]]
    for mon in enemy:
        mon.moves, mon.pp = [growl], [sim.MOVES[growl]["pp"]]
    if struggle:
        player[0].pp = [0]
    return sim.TrainerBattle(player, enemy, 0, {}, rng,
                             trainer_class="CAMPER", trainer_name="LIAM", items=())


def both_faint_case() -> tuple[bool, str]:
    """Both mons faint in one turn (Struggle kills the foe, its recoil the
    user): BattleScript_HandleFaintedMon asks no SHIFT question
    (HITMARKER_PLAYER_FAINTED stays set until the replacements). Control:
    clearing the marker first asks it."""
    battle = _trainer_battle(struggle=True)
    battle.active[0].mon.hp = 1
    battle.active[1].mon.hp = 1
    lines = battle.act("fight:struggle")
    if battle.prompt != "send_out":
        return False, f"first prompt {battle.prompt!r}, not send_out"
    if "keep" in battle.choices():
        return False, "the SHIFT question's keep choice was offered"
    lines += battle.act(battle.choices()[0])
    if battle.prompt is not None or any("about to use" in line for line in lines):
        return False, f"SHIFT text or prompt after the replacements: {lines}"
    if battle.player_fainted:
        return False, "HITMARKER_PLAYER_FAINTED not cleared by the send-out"
    control = _trainer_battle(struggle=True)
    control.active[0].mon.hp = 1
    control.active[1].mon.hp = 1
    control.act("fight:struggle")
    control.player_fainted = False  # as if the faint had not been tracked
    control.act(control.choices()[0])
    if "keep" not in control.choices():
        return False, "the control did not ask the SHIFT question"
    return True, "no SHIFT question after both fainted; the control asks it"


def run_text_case() -> tuple[bool, str]:
    """A run from the faint question ends with HandleEndTurn_RanFromBattle's
    text: the Run Away message (battle_message.c sText_PkmnFledUsing) when
    the lead has it, else the got-away text."""
    rng = Rng(11)
    growl = next(m for m, v in sim.MOVES.items() if v["name"] == "GROWL")
    tackle = next(m for m, v in sim.MOVES.items() if v["name"] == "TACKLE")
    expected = {"RUN_AWAY": "ŒÙ RATTATA fled\nusing RUN AWAY!\\p",
                "GUTS": sim.GOT_AWAY}
    for ability_name, speed in (("RUN_AWAY", 1), ("GUTS", 999)):
        player = [sim.create_mon(by("RATTATA"), 6, rng) for _ in range(2)]
        enemy = [sim.create_mon(by("RATTATA"), 6, rng)]
        player[0].moves, player[0].pp = [growl], [sim.MOVES[growl]["pp"]]
        enemy[0].moves, enemy[0].pp = [tackle], [sim.MOVES[tackle]["pp"]]
        battle = sim.WildBattle(player, enemy[0], {}, rng)
        battle.active[0].mon.hp = 1
        battle.active[0].ability_override = sim.ABILITY[ability_name]
        battle.active[0].mon.stats["spe"] = speed
        battle.active[1].mon.stats["spe"] = 50
        for _ in range(4):  # Tackle can miss
            battle.act("fight:0")
            if battle.prompt == "next":
                break
        else:
            return False, f"{ability_name}: the lead never fainted"
        lines = battle.act("run")
        if not lines or lines[-1] != expected[ability_name]:
            return False, f"{ability_name}: {lines[-1:]!r}, not {expected[ability_name]!r}"
    return True, "Run Away prints its ability message; otherwise got away safely"


def screen_failure_cases() -> list[tuple[str, bool, str]]:
    """TrySwitchInPokemon's egg, already-selected, ability-prevented and
    can't-switch failures refuse; a plain send still goes through."""
    def printer(message, started):
        return None

    def choose(**kwargs):
        screen = screens.PartyScreen(
            "menu", kwargs.pop("action", "choose"), 0, [0, 1],
            kwargs.pop("alive", [True, True]), ["AAA", "BBB"], printer, **kwargs)
        screen.mode = "list"
        screen.cursor = 1
        screen.press("a", 10, 2)     # open the submenu
        return screen.press("a", 16, 2)  # its first entry (A accepted from +6)
    rows = []
    for label, kwargs in (("egg", {"eggs": [False, True]}),
                          ("already selected", {"selected": 1}),
                          ("ability prevents", {"action": "ability_prevents"}),
                          ("can't switch", {"action": "cant_switch"})):
        try:
            choose(**kwargs)
        except SimUnsupported as exc:
            rows.append((label, True, str(exc)))
        else:
            rows.append((label, False, "the mon was sent"))
    try:
        outcome = choose()
    except SimUnsupported as exc:
        rows.append(("plain send", False, str(exc)))
    else:
        rows.append(("plain send", outcome == ("send", 1), repr(outcome)))
    return rows


# -- key-level fuzz ----------------------------------------------------------

# Where a fuzz sequence starts: (fixture setup, tool calls that bring both
# games to the screen under test, tag).
STARTS = {
    "wild yes/no box": ("wild()", ["fight(1)"]),
    "wild yes/no box, bench 5": ("wild(5)", ["fight(1)"]),
    "trainer SHIFT box": ("trainer(enemy_hp=1)",
                          ["fight(1)", "wait", "a", "wait"]),
    "forced trainer party": ("trainer(lead_hp=1, slow=True)", ["fight(1)"]),
    "action menu": ("wild(lead_hp=None)", []),
    "action menu, POKéMON": ("wild(lead_hp=None)", ["down"]),
}
FUZZ_KEYS = ("a", "a", "b", "b", "up", "down", "left", "right")
FUZZ_GAPS = (1, 2, 4, 8, 14, 25, 40, 64, 100, 130, 170)
FUZZ_STEPS = 10
TEXT_SETTLE_FRAMES = 72
FUZZ_FIELDS = ("sit", "comm", "cb2", "text", "ready", "page", "party", "bat",
               "ib", "out")


TASK_LIST_INPUT = 0x0811FB29  # the party screen's list task (gTasks func)
TASKS = 0x03005090
TASK_SIZE = 0x28


def real_in_list(emu) -> bool:
    return any(emu.read_u32(TASKS + i * TASK_SIZE) == TASK_LIST_INPUT
               for i in range(16))


def to_list(real_emu=None, game=None) -> None:
    """Press A (the tools' 90 frames apart) until the party screen is on
    its list: the tools' own A presses stop after 40, so the hidden mode
    depends on how many came before the screen (the I2 text gap)."""
    for _ in range(8):
        if real_emu is not None:
            if real_in_list(real_emu):
                return
            real_emu.press("a")
            real_emu.step(90)
        else:
            if game.screen is None or game.screen.mode == "list":
                return
            game.press("a", 2)
            game.advance(2 + 90)


def in_box(row: dict) -> bool:
    """A settled yes/no prompt is showing."""
    return bool(row["ready"] and row["text"] and row["text"].startswith(
        ("Use next", "Will ")))


def in_action(row: dict) -> bool:
    """The action menu is showing (A on FIGHT, BAG or RUN is I2's)."""
    return bool(row.get("text") and row["text"].startswith("What will"))


def in_domain(row: dict) -> bool:
    """A read the fuzz follows: the party screen, a prompt or the menus."""
    if row["sit"] == "party_menu":
        return True
    return bool(row["ready"] and row["text"] and row["text"].startswith(
        ("Use next", "Will ", "What will")))


def sim_sequence(real: Real, setup: str, calls: list[str], sequence, rows,
                 seed: int, tag: str = "", start: dict | None = None):
    """Run ``sequence`` on a sim game: (steps compared, why it stopped,
    detail): "done", "refused" (a read or key the model refuses) or
    "mismatch"."""
    game, world = real.game(seed)
    try:
        if "slow()" in setup:
            for mon in game.battle.enemy_party:
                mon.stats["spe"] = SLOW
        emu = SimEmu(game)
        tools = Tools(emu)
        try:
            for call in calls:
                run_call(tools, call)
            if "forced" in tag:
                to_list(game=game)
        except SimUnsupported as exc:
            return 0, "refused", str(exc)
        previous = start
        for index, ((key, gap), real_row) in enumerate(zip(sequence, rows)):
            try:
                emu.press(key)
                emu.step(gap)
                got = brief(sim_read_state(emu))
            except SimUnsupported as exc:
                return index, "refused", str(exc)
            real_row, got = mask(real_row, True), mask(got, True)
            screen = real_row["sit"] == "party_menu"
            # An answer that leaves the box for battle text: the text
            # types and the battle state moves on over the next ~70
            # frames in the game, at once in the simulator (I2's settled
            # lines). Only that the answer led there is compared.
            answered = (key in ("a", "b") and previous is not None
                        and (in_box(previous) or in_action(previous))
                        and not screen
                        and got["sit"] != "party_menu")
            # Leaving the party screen (a mon sent, or cancelled) reshows
            # the battle text over the same ~70 frames.
            left_screen = (key in ("a", "b") and previous is not None
                           and previous["sit"] == "party_menu" and not screen
                           and got["sit"] != "party_menu")
            answered = answered or left_screen
            fields = (("party",) if left_screen or in_action(previous or {})
                      else ("party", "out")) if answered else FUZZ_FIELDS
            moves = real_row["sit"] == "battle_moves"  # I2's move menu
            for field in fields:
                # Battle text types and changes over ~70 frames after an
                # answer: its text is compared where the real one is
                # settled, and the party screen's, typed by the printer
                # rule, always.
                if field in ("text", "page", "ready"):
                    if not real_row["ready"] or not (
                            screen or gap >= TEXT_SETTLE_FRAMES):
                        continue
                if moves and field in ("sit", "comm", "cb2", "text", "page",
                                       "ready"):
                    continue
                if field in ("comm", "cb2") and not real_row["ib"]:
                    continue
                if real_row[field] != got[field]:
                    return index, "mismatch", (key, gap, field,
                                               real_row[field], got[field])
            if answered or not in_domain(real_row):
                return index + 1, "left", None
            previous = real_row
        return len(rows), "done", None
    finally:
        unregister(world)


def fuzz(real: Real, per_start: int, seeds: int, starts=None,
         fuzz_seed: int = 1234, sweep=None):
    """Random key presses with random gaps from each start, real against
    simulator: a sequence passes when one simulator seed agrees at every
    read up to the end or to a refusal (the dice differ by seed)."""
    import random
    import tempfile
    rng = random.Random(fuzz_seed)
    snapshot = Path(tempfile.mkdtemp()) / "start.state"
    stats = {"sequences": 0, "steps": 0, "refused": 0, "failures": [],
             "per_start": {}}
    for tag, (setup, calls) in (starts or STARTS).items():
        env = {"wild": real.wild, "trainer": real.trainer_battle,
               "slow": real.slow_enemy}
        exec(setup, env)
        for call in calls:
            run_call(real.tools, call)
        if "forced" in tag:
            to_list(real_emu=real.emu)
        real.emu.save_state_to(snapshot)
        counts = {"sequences": 0, "steps": 0, "refused": 0, "failed": 0}
        for number in range(len(sweep) if sweep else per_start):
            sequence = (sweep[number] if sweep else
                        [(rng.choice(FUZZ_KEYS), rng.choice(FUZZ_GAPS))
                         for _ in range(FUZZ_STEPS)])
            real.emu.load_state_from(snapshot)
            start_row = mask(brief(read_state(real.emu)), True)
            rows = []
            for key, gap in sequence:
                real.emu.press(key)
                real.emu.step(gap)
                rows.append(brief(read_state(real.emu)))
            outcomes = [sim_sequence(real, setup, calls, sequence, rows, seed, tag,
                                     start_row)
                        for seed in range(seeds)]
            good = [o for o in outcomes if o[1] != "mismatch"]
            counts["sequences"] += 1
            if good:
                best = max(good, key=lambda o: o[0])
                counts["steps"] += best[0]
                counts["refused"] += best[1] == "refused"
            else:
                counts["failed"] += 1
                counts["steps"] += max(o[0] for o in outcomes)
                stats["failures"].append(
                    (tag, sequence[:max(o[0] for o in outcomes) + 1],
                     max(outcomes, key=lambda o: o[0])))
        stats["per_start"][tag] = counts
        for name in ("sequences", "steps", "refused"):
            stats[name] += counts[name]
    return stats


# The screen's opening A, then a D-pad press and an A at every gap around
# the frames the screen starts taking input (they differ by kind and size).
SWEEP_STARTS = {tag: STARTS[tag] for tag in (
    "wild yes/no box", "wild yes/no box, bench 5", "trainer SHIFT box",
    "action menu, POKéMON")}
SWEEP = [[("a", gap), ("down", 40), ("a", 40), ("a", 100)]
         for gap in range(30, 100, 2)]


def broken_cursor():
    """The yes/no box opens on NO (each key press on it sees the cursor on
    NO, wherever the box was opened)."""
    original = SimGame._battle_press

    def battle_press(self, key, frames=2):
        if self.battle_ui == "yesno":
            self.yesno_cursor = 1
        return original(self, key, frames)
    SimGame._battle_press = battle_press
    return lambda: setattr(SimGame, "_battle_press", original)


def broken_order():
    """The party screen shows the save order, never the battle order."""
    original = screens.PartyScreen.fields

    def fields(self, now):
        shown = original(self, now)
        if getattr(shown, "order", None) == "battle":
            shown = copy.copy(shown)
            shown.order = "save"
        return shown
    screens.PartyScreen.fields = fields
    return lambda: setattr(screens.PartyScreen, "fields", original)


def broken_timing():
    """Every party screen opens 4 frames late."""
    import dataclasses
    original = dict(screens.ENTRIES)
    for name, entry in original.items():
        screens.ENTRIES[name] = dataclasses.replace(
            entry, visible=_later(entry.visible), accept=_later(entry.accept),
            flip=entry.flip + 4)
    return lambda: screens.ENTRIES.update(original)


def broken_close_wait():
    """close_menu's old wait: a read 120 frames after B, inside the SHIFT
    screen's 167-frame close (the simulator refuses it)."""
    from pokellmon import tools as tools_module
    original = tools_module.PARTY_CLOSE_WAIT
    tools_module.PARTY_CLOSE_WAIT = 120
    return lambda: setattr(tools_module, "PARTY_CLOSE_WAIT", original)


def _later(value):
    if isinstance(value, dict):
        return {key: _later(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_later(item) for item in value)
    return value + 4


CONTROLS = {"yes/no cursor starts on NO": broken_cursor,
            "party shown in the save order": broken_order,
            "party screen opens 4 frames late": broken_timing,
            "close_menu reads 120 frames after B": broken_close_wait}


def failing(summary: dict) -> list[str]:
    bad = []
    for name, row in summary.items():
        if row["mismatches"] or row["followed"] == 0:
            bad.append(name)
    return bad


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--case", default="")
    parser.add_argument("--control-per-start", type=int, default=25)
    parser.add_argument("--fuzz-seed", type=int, default=1234)
    parser.add_argument("--per-start", type=int, default=40)
    args = parser.parse_args()
    failed = False
    if args.only in ("", "unit"):
        ok, detail = both_faint_case()
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} both_faint_no_shift: {detail}")
        ok, detail = run_text_case()
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} run_text: {detail}")
        for label, ok, detail in screen_failure_cases():
            failed |= not ok
            print(f"{'PASS' if ok else 'FAIL'} screen_failure '{label}': {detail}")
        if args.only == "unit":
            return 1 if failed else 0
    real = Real()
    if args.only in ("", "sweep"):
        stats = fuzz(real, 0, args.seeds, SWEEP_STARTS, sweep=SWEEP)
        ok = not stats["failures"] and stats["steps"] > 0
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} entry_sweep: {stats['sequences']} "
              f"sequences (the opening A, a D-pad press and two As, at "
              f"{len(SWEEP)} gaps from each of {len(SWEEP_STARTS)} starts), "
              f"{stats['steps']} compared reads, {stats['refused']} stopped "
              f"at a refusal, {len(stats['failures'])} failed")
        for item in stats["failures"][:6]:
            print("    ", json.dumps(item, default=str)[:400])
    if args.only in ("", "rollouts"):
        only = tuple(args.case.split(",")) if args.case else ()
        summary = run_cases(real, args.seeds, only)
        for name, row in summary.items():
            ok = row["followed"] > 0 and not row["mismatches"]
            failed |= not ok
            print(f"{'PASS' if ok else 'FAIL'} {name}: {row['calls']} calls, "
                  f"{row['followed']}/{args.seeds} seeds follow the real "
                  f"flow, {len(row['mismatches'])} mismatches")
            for item in row["mismatches"][:6]:
                print("    ", json.dumps(item, default=str)[:300])
    if args.only in ("", "keys"):
        stats = fuzz(real, args.per_start, args.seeds,
                     fuzz_seed=args.fuzz_seed)
        ok = not stats["failures"] and stats["steps"] > 0
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} key_fuzz: {stats['sequences']} "
              f"sequences, {stats['steps']} compared reads, "
              f"{stats['refused']} stopped at a refusal, "
              f"{len(stats['failures'])} failed; {stats['per_start']}")
        for item in stats["failures"][:6]:
            print("    ", json.dumps(item, default=str)[:400])
    if args.only in ("", "controls"):
        for label, install in CONTROLS.items():
            restore = install()
            try:
                broken = failing(run_cases(real, 3, ()))
                stats = fuzz(real, args.control_per_start, 2)
                stats["failures"] += fuzz(real, 0, 2, SWEEP_STARTS,
                                          sweep=SWEEP)["failures"]
            finally:
                restore()
            ok = bool(broken) or bool(stats["failures"])
            failed |= not ok
            print(f"{'PASS' if ok else 'FAIL'} red control '{label}': "
                  f"{len(broken)} rollout cases fail {broken[:4]}, "
                  f"{len(stats['failures'])} of {stats['sequences']} key "
                  f"sequences fail")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
