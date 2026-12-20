"""Checks for what happens after a successful catch in the simulator (step 2).

    POKELLMON_SIM_CATCH=1 .venv/bin/python spike/sim_catch_party_check.py [--only room|pc|dex|controls]

Sim-only sections, built from pret/pokefirered (commit ce6406d8):

- room (caught_with_room): a wild mon caught with fewer than PARTY_SIZE mons
  in the party joins the first free slot (pokemon.c GiveMonToPlayer). It keeps
  the current HP and status from the battle (battle_script_commands.c
  Cmd_givecaughtmon copies the enemy party mon; battle_controller_opponent.c
  SetOpponentMonData writes REQUEST_HP_BATTLE / REQUEST_STATUS_BATTLE back to
  gEnemyParty), and its stats, level, moves and PP are those the wild
  generator gave it (wild_encounter.c GenerateWildMon -> pokemon.c
  CreateMonWithNature / CreateBoxMon). The battle ends with
  gBattleOutcome = B_OUTCOME_CAUGHT (7) without EXP or evolution.
- pc (caught_with_full_party): with six in the party the caught mon goes to
  PC storage box 1 (pokemon.c SendMonToPC, MonRestorePP -> BoxMonRestorePP),
  the party is unchanged, and BattleScript_SuccessBallThrow prints the
  gCaughtMonStringIds line: data/text/pc_transfer.inc
  Text_MonSentToBoxInSomeonesPC / Text_MonSentToBoxInBillsPC, selected by
  FLAG_SYS_NOT_SOMEONES_PC. The box name is ResetPokemonStorageSystem's
  "BOX" + 1 (BOX1 for box 1).
- dex (dex_flags_set): a wild battle marks the foe seen (battle_main.c
  BattleIntroPrintOpponentSendsOut -> HandleSetPokedexFlag FLAG_SET_SEEN); a
  catch of a new species prints sText_PkmnDataAddedToDex, sets the caught
  flag (Cmd_trysetcaughtmondexflags) and, with the registration screen
  skipped (Cmd_displaydexinfo / DexScreen_RegisterMonToPokedex), both
  SimGame.caught_species and SimGame.seen_species hold it.
- controls: one red variant per section (a healed/restatted caught mon, a
  full-party catch appended to the party, and a caught flag not stored) must
  each fail its section.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.sim import battle as sim  # noqa: E402
from pokellmon.sim.game import SimGame, start_wild_battle  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import SimEmu  # noqa: E402
from pokellmon.sim.worldgen import generate_world, register, unregister  # noqa: E402
from pokellmon.tools import Tools  # noqa: E402

PIDGEY = 16
POKE_BALL = 4
RNG_SEED = 12345
# data/text/pc_transfer.inc Text_MonSentToBoxInSomeonesPC and
# Text_MonSentToBoxInBillsPC with box 1 named "BOX1" (STR_VAR_1 = box name,
# STR_VAR_2 = nickname, ResetPokemonStorageSystem box names "BOX" + number).
SOMEONES_PC_MESSAGE = (f"PIDGEY was transferred to\nSomeone's PC.\\p"
                       f"It was placed in \nBOX “BOX1.”")
BILLS_PC_MESSAGE = (f"PIDGEY was transferred to\nBILL'S PC.\\p"
                    f"It was placed in \nBOX “BOX1.”")
DATA_ADDED_MESSAGE = "PIDGEY's data was\nadded to the POKéDEX.\\p"


def snapshot_mon(mon) -> dict:
    """The fields a caught wild mon must keep from GenerateWildMon/CreateMon."""
    return {
        "species": mon.species, "level": mon.level,
        "personality": mon.personality, "ivs": tuple(mon.ivs),
        "evs": tuple(mon.evs), "stats": dict(mon.stats),
        "moves": list(mon.moves), "exp": mon.exp,
    }


def check_fields(got, want: dict, label: str) -> list[str]:
    failures = []
    for key, value in want.items():
        if getattr(got, key) != value:
            failures.append(f"{label}: {key} {getattr(got, key)!r} != {value!r}")
    return failures


def make_game(seed: int, party: list | None = None):
    """A catchable world's SimGame, with an optional replacement party. The
    caller unregisters the returned world."""
    world = generate_world(3, catchable=True)
    register(world)
    game = SimGame(world, Rng(seed))
    if party is not None:
        game.mons = copy.deepcopy(party)
        game._sync_party()
    return world, game


def to_battle_menu(game, tools) -> bool:
    for _ in range(80):
        state = game.state()
        if state["situation"] == "battle_menu":
            return True
        if state["situation"] == "battle":
            tools.advance()
        elif state["situation"] == "choice":
            tools.choose("no")
        else:
            return False
    return False


def catch_with_tools(game, foe, *, pre_started: bool = False):
    """Start a wild battle (unless pre_started), throw one Poke Ball through
    the harness Tools, answer NO to the nickname question and settle. Returns
    (ok, detail, state)."""
    if not pre_started:
        start_wild_battle(game, foe, 0)
    emu = SimEmu(game)
    tools = Tools(emu)
    if not to_battle_menu(game, tools):
        return False, f"never reached the action menu: {game.state()['situation']}", game.state()
    result = tools.use_item("POKE BALL")
    if not result.startswith("ok:"):
        return False, f"use_item: {result}", game.state()
    for _ in range(60):
        state = game.state()
        if state["situation"] == "choice":
            answer = tools.choose("no")
            if not answer.startswith("ok:"):
                return False, f"choose: {answer}", state
        elif state["situation"] in ("battle", "battle_menu"):
            if state["text"] and state["text_ready"]:
                if state["situation"] == "battle":
                    tools.advance()
                else:
                    # After answering a prompt the lines read as battle_menu
                    # (communication byte 1); advance the message directly.
                    tools._tap("a", 90)
            else:
                game.advance(120)
        else:
            break
    state = game.state()
    if state["battle_outcome"] != 7:
        return False, f"outcome {state['battle_outcome']}, not 7", state
    if game.battle is not None:
        return False, "the battle did not end", state
    return True, "", state


# ---------------------------------------------------------------------------
# room
# ---------------------------------------------------------------------------

def check_room() -> dict:
    world, game = make_game(7)
    try:
        # A fresh wild mon generated by the wild generator (make_wild), then
        # weakened and statused before the catch: the caught mon must keep
        # the weakened HP and the status, and the generated stats/moves.
        foe = sim.make_wild(PIDGEY, 5, Rng(77))
        expected = snapshot_mon(foe)
        foe.hp = 8
        foe.status = 0x8  # STATUS1_POISON; current HP and status kept
        if foe.stats["max_hp"] <= 8:
            return {"ok": False, "failures": ["fixture max_hp <= 8"]}
        before = len(game.mons)
        ok, detail, state = catch_with_tools(game, foe)
        if not ok:
            return {"ok": False, "failures": [detail]}
        failures = []
        if len(game.mons) != before + 1:
            failures.append(f"party size {len(game.mons)} != {before + 1}")
            return {"ok": False, "failures": failures}
        caught = game.mons[-1]
        failures += check_fields(caught, expected,
                                 "stats/moves/level/personality")
        if caught.hp != 8:
            failures.append(f"current HP {caught.hp} != 8 (kept from the battle)")
        if caught.status != 0x8:
            failures.append(f"status {caught.status:#x} != 0x8 (kept from the battle)")
        # The rest of the Mon: PP are the wild mon's level-up move PP,
        # full stats equal CalculateMonStats at its level, and the party
        # record read_state shows is the same mon.
        want_pp = [sim.MOVES[m]["pp"] for m in expected["moves"]]
        if caught.pp != want_pp:
            failures.append(f"pp {caught.pp!r} != {want_pp!r}")
        want_stats = sim.calc_stats(caught.species, caught.level, caught.ivs,
                                    caught.evs, caught.personality)
        if caught.stats != want_stats:
            failures.append(f"stats {caught.stats!r} != {want_stats!r}")
        record = game.party[-1]
        if (record["species"], record["level"], record["hp"],
                record["max_hp"], record["status"]) != (
                PIDGEY, 5, 8, expected["stats"]["max_hp"], 0x8):
            failures.append(f"party record {record!r}")
        if record["moves"] and [m["id"] for m in record["moves"]] != expected["moves"]:
            failures.append(f"party record moves {record['moves']!r}")
        if state["battle_outcome"] != 7:
            failures.append(f"outcome code {state['battle_outcome']} != 7")
        return {"ok": not failures, "failures": failures}
    finally:
        unregister(world)


# ---------------------------------------------------------------------------
# full party -> PC
# ---------------------------------------------------------------------------

def check_pc() -> dict:
    failures = []
    # Direct Battle: exact battle script lines and the PC box.
    foe = sim.make_wild(PIDGEY, 5, Rng(78))
    expected = snapshot_mon(foe)
    foe.hp = 6
    foe.status = 0x40  # paralysis
    party = [sim.create_mon(1, 5, Rng(100 + i)) for i in range(6)]
    pc = []
    battle = sim.WildBattle(party, foe, {POKE_BALL: 1}, Rng(RNG_SEED),
                            dex_caught=frozenset({PIDGEY}), pc=pc)
    lines = battle.act("item:POKE BALL")
    if battle.prompt != "nickname":
        failures.append(f"expected the nickname question, prompt={battle.prompt!r}")
    if battle.choices() != ["nickname:yes", "nickname:no"]:
        failures.append(f"nickname choices {battle.choices()!r}")
    trailing = battle.act("nickname:no")
    if trailing != [SOMEONES_PC_MESSAGE]:
        failures.append(f"Someone's PC message {trailing!r} != "
                        f"{[SOMEONES_PC_MESSAGE]!r}")
    if battle.outcome != "caught":
        failures.append(f"outcome {battle.outcome!r}")
    if len(party) != 6:
        failures.append(f"full party changed to {len(party)}")
    if len(pc) != 1:
        failures.append(f"PC holds {len(pc)} mons, not 1")
    else:
        boxed = pc[0]
        # BoxPokemon copy: species, level, stats, moves, personality/IVs;
        # MonRestorePP (BoxMonRestorePP) restores each move's PP to max.
        for key in ("species", "level", "personality", "ivs", "evs",
                    "stats", "moves", "exp"):
            if getattr(boxed, key) != expected[key]:
                failures.append(f"boxed {key} {getattr(boxed, key)!r} != "
                                f"{expected[key]!r}")
        max_pp = [sim.MOVES[m]["pp"] for m in expected["moves"]]
        if boxed.pp != max_pp:
            failures.append(f"boxed pp {boxed.pp!r} != restored {max_pp!r}")
    # BILL'S PC text when FLAG_SYS_NOT_SOMEONES_PC is set.
    foe2 = sim.make_wild(PIDGEY, 5, Rng(79))
    party2 = [sim.create_mon(1, 5, Rng(200 + i)) for i in range(6)]
    pc2 = []
    bills = sim.WildBattle(party2, foe2, {POKE_BALL: 1}, Rng(RNG_SEED),
                           dex_caught=frozenset({PIDGEY}), pc=pc2,
                           not_someones_pc=True)
    bills.act("item:POKE BALL")
    bills_trailing = bills.act("nickname:no")
    if bills_trailing != [BILLS_PC_MESSAGE]:
        failures.append(f"BILL's PC message {bills_trailing!r} != "
                        f"{[BILLS_PC_MESSAGE]!r}")

    # SimGame: the party is unchanged, game.pc gets the mon, outcome 7.
    full_party = [sim.create_mon(1, 5, Rng(300 + i)) for i in range(6)]
    world, game = make_game(9, full_party)
    try:
        before_party = copy.deepcopy(game.party)
        before_mons = list(game.mons)
        game.caught_species = {PIDGEY}
        foe3 = sim.make_wild(PIDGEY, 5, Rng(555))
        expected3 = snapshot_mon(foe3)
        foe3.hp = 7
        foe3.status = 0x40
        ok, detail, state = catch_with_tools(game, foe3)
        if not ok:
            failures.append(f"game catch: {detail}")
        else:
            if game.mons != before_mons or len(game.mons) != 6:
                failures.append("the full-party game mons changed")
            if game.party != before_party:
                failures.append("the full-party read_state party changed")
            if len(game.pc) != 1:
                failures.append(f"game.pc has {len(game.pc)} mons, not 1")
            else:
                boxed = game.pc[0]
                for key in ("species", "level", "personality", "ivs", "evs",
                            "stats", "moves", "exp"):
                    if getattr(boxed, key) != expected3[key]:
                        failures.append(f"game.pc {key} "
                                        f"{getattr(boxed, key)!r} != "
                                        f"{expected3[key]!r}")
            if state["battle_outcome"] != 7:
                failures.append(f"game outcome {state['battle_outcome']} != 7")
    finally:
        unregister(world)
    # The BILL'S PC text through SimGame's flags.
    world_b, game_b = make_game(10, full_party)
    try:
        game_b.caught_species = {PIDGEY}
        game_b.flags["not_someones_pc"] = True
        battle_b = sim.WildBattle(
            game_b.mons, sim.make_wild(PIDGEY, 5, Rng(556)),
            {POKE_BALL: 1}, Rng(RNG_SEED), **game_b.battle_kwargs())
        battle_b.act("item:POKE BALL")
        if battle_b.act("nickname:no") != [BILLS_PC_MESSAGE]:
            failures.append("SimGame flag not_someones_pc did not pick "
                            "BILL'S PC")
    finally:
        unregister(world_b)
    return {"ok": not failures, "failures": failures}


# ---------------------------------------------------------------------------
# dex flags
# ---------------------------------------------------------------------------

def check_dex() -> dict:
    failures = []
    # Direct Battle: a new species prints the data-added line (screen
    # skipped) and registers both flags.
    foe = sim.make_wild(PIDGEY, 5, Rng(90))
    foe.hp = 1
    battle = sim.WildBattle(
        [sim.create_mon(1, 5, Rng(1))], foe, {POKE_BALL: 1}, Rng(RNG_SEED))
    lines = battle.act("item:POKE BALL")
    if DATA_ADDED_MESSAGE not in lines:
        failures.append(f"new species lines lack the data-added line: {lines!r}")
    battle.act("nickname:no")
    if PIDGEY not in battle.dex_caught:
        failures.append("new species not in dex_caught")
    if PIDGEY not in battle.dex_seen:
        failures.append("new species not in dex_seen")
    # An already-caught species does not print the data-added line.
    foe2 = sim.make_wild(PIDGEY, 5, Rng(91))
    foe2.hp = 1
    known = sim.WildBattle(
        [sim.create_mon(1, 5, Rng(1))], foe2, {POKE_BALL: 1}, Rng(RNG_SEED),
        dex_caught=frozenset({PIDGEY}), dex_seen=frozenset({PIDGEY}))
    known_lines = known.act("item:POKE BALL")
    if DATA_ADDED_MESSAGE in known_lines:
        failures.append("already-caught species printed the data-added line")

    # SimGame: seen at battle start, caught at the catch, both flags set.
    world, game = make_game(11)
    try:
        game.caught_species = set()
        game.seen_species = set()
        foe3 = sim.make_wild(PIDGEY, 5, Rng(92))
        foe3.hp = 1
        start_wild_battle(game, foe3, 0)
        if PIDGEY not in game.seen_species:
            failures.append("wild battle start did not mark the foe seen")
        if PIDGEY in game.caught_species:
            failures.append("a wild battle start marked the foe caught")
        ok, detail, state = catch_with_tools(game, foe3, pre_started=True)
        if not ok:
            failures.append(f"game dex catch: {detail}")
        else:
            if PIDGEY not in game.caught_species:
                failures.append("game.caught_species lacks the caught species")
            if PIDGEY not in game.seen_species:
                failures.append("game.seen_species lacks the caught species")
            if state["battle_outcome"] != 7:
                failures.append(f"outcome {state['battle_outcome']} != 7")
    finally:
        unregister(world)
    return {"ok": not failures, "failures": failures}


# ---------------------------------------------------------------------------
# red controls
# ---------------------------------------------------------------------------

def broken_room():
    """The caught mon is healed and cured before it joins the party."""
    original = sim.give_caught_mon

    def give(caught, party, pc, **kwargs):
        caught.hp = caught.stats["max_hp"]
        caught.status = 0
        return original(caught, party, pc, **kwargs)

    sim.give_caught_mon = give
    return lambda: setattr(sim, "give_caught_mon", original)


def broken_pc():
    """A full-party catch is appended to the party (party of seven) instead
    of being sent to the PC, with no transfer message."""
    original = sim.give_caught_mon

    def give(caught, party, pc, **kwargs):
        if len(party) >= sim.PARTY_SIZE:
            party.append(caught)
            return None
        return original(caught, party, pc, **kwargs)

    sim.give_caught_mon = give
    return lambda: setattr(sim, "give_caught_mon", original)


def broken_dex():
    """A catch marks the species seen but does not store the caught flag."""
    original = sim.register_caught_species

    def register(species, dex_caught, dex_seen):
        new = species not in dex_caught
        dex_seen.add(species)
        return new

    sim.register_caught_species = register
    return lambda: setattr(sim, "register_caught_species", original)


CONTROLS = {
    "caught mon healed on catch": (broken_room, check_room),
    "full party appended not sent to PC": (broken_pc, check_pc),
    "caught dex flag not stored": (broken_dex, check_dex),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    only = set(args.only.split(",")) if args.only else {
        "room", "pc", "dex", "controls"}
    failed = False
    if "room" in only:
        result = check_room()
        ok = result["ok"]
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} caught_with_room")
        for line in result["failures"]:
            print("    ", line)
    if "pc" in only:
        result = check_pc()
        ok = result["ok"]
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} caught_with_full_party")
        for line in result["failures"]:
            print("    ", line)
    if "dex" in only:
        result = check_dex()
        ok = result["ok"]
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} dex_flags_set")
        for line in result["failures"]:
            print("    ", line)
    if "controls" in only:
        for label, (install, check) in CONTROLS.items():
            restore = install()
            try:
                result = check()
            finally:
                restore()
            broke = not result["ok"]
            ok = broke
            failed |= not ok
            print(f"{'PASS' if ok else 'FAIL'} red control '{label}': "
                  f"{'caught' if broke else 'not caught'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
