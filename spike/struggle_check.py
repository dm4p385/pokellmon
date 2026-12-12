#!/usr/bin/env python3
"""Struggle when every move is out of PP.

pret battle_main.c STATE_WAIT_ACTION_CHOSEN: after FIGHT,
``AreAllMovesUnusable()`` (battle_util.c: every move has 0 PP) runs the
selection script and uses Struggle; the move list is never opened. So any
valid fight slot means Struggle, in the live tool, the simulator and every
reply reader, and the word form ``fight(struggle)`` stays accepted.

    .venv/bin/python spike/struggle_check.py

Set POKELLMON_STRUGGLE_STATE to a FireRed save state whose active mon has 0 PP
for every move to also check the live tool on the real game.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from eval_battle_sim import reply_action  # noqa: E402
from gen_sft_battle import (ChoiceLog, build_battle, checked_label,  # noqa: E402
                            make_scenario, open_runner)
from pokellmon.sim.worldgen import (generate_world, register,  # noqa: E402
                                    unregister)

ROM = ROOT / "rom/Pokemon - FireRed Version (USA, Europe).gba"
SEED = 1000
# A scenario mon has at most four moves; slot 2 exists at this seed.
RESULTS: list[tuple[str, bool, str]] = []
SKIPS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))


def empty_pp(scenario: dict, left: int = 0) -> None:
    """Every move of the lead at 0 PP, except ``left`` moves kept at 1."""
    pp = scenario["player"][0]["pp"]
    for slot in range(len(pp)):
        pp[slot] = 1 if slot < left else 0


def sim_struggle() -> None:
    """Battle.act: fight(1) and fight(struggle) both use Struggle."""
    for choice in ("fight:0", "fight:struggle"):
        scenario = make_scenario(SEED)
        empty_pp(scenario)
        battle = build_battle(scenario)
        offered = battle.choices()
        before = list(battle.active[0].mon.pp)
        lines = battle.act(choice)
        used = [line for line in lines if "has no moves left" in line]
        check(f"sim {choice} uses Struggle",
              offered[0] == "fight:struggle" and bool(used)
              and battle.active[0].mon.pp == before,
              f"offered {offered[:2]}, {used[:1]}")


def sim_partial() -> None:
    """With one move left, a 0-PP slot is refused (the game refuses it too)."""
    scenario = make_scenario(SEED)
    empty_pp(scenario, left=1)
    battle = build_battle(scenario)
    try:
        battle.act("fight:1")
    except ValueError as exc:
        check("sim refuses a 0-PP move while another has PP", True, str(exc))
    else:
        check("sim refuses a 0-PP move while another has PP", False,
              "fight:1 was accepted")
    fresh = build_battle(scenario)
    fresh.act("fight:0")
    check("sim still uses the move with PP", True, "fight:0 ran")


def live_tool() -> None:
    """Tools.fight through the simulator's buttons: fight(1) and
    fight(struggle) press FIGHT and the game chooses Struggle; a 0-PP slot
    with PP elsewhere is refused."""
    for reply in ("fight(1)", "fight(struggle)"):
        scenario = make_scenario(SEED)
        empty_pp(scenario)
        world = generate_world(SEED)
        register(world)
        runner = None
        try:
            runner, game = open_runner(scenario, world)
            turn = runner.next_turn()
            with ChoiceLog(game.battle) as log:
                result = runner.apply_executor_reply(reply)
            last = runner.harness.history[-1]
            check(f"live tool {reply} uses Struggle",
                  turn["kind"] == "executor" and result["valid"]
                  and log.choices == ["fight:struggle"]
                  and "ok: used Struggle" in last,
                  f"valid {result['valid']}, choices {log.choices}, "
                  f"{last[-70:]}")
        finally:
            if runner is not None:
                runner.close()
            unregister(world)
    scenario = make_scenario(SEED)
    empty_pp(scenario, left=1)
    world = generate_world(SEED)
    register(world)
    runner = None
    try:
        runner, game = open_runner(scenario, world)
        runner.next_turn()
        with ChoiceLog(game.battle) as log:
            runner.apply_executor_reply("fight(2)")
        last = runner.harness.history[-1]
        check("live tool refuses a 0-PP move while another has PP",
              not log.choices and "has no PP" in last,
              f"choices {log.choices}, {last[-70:]}")
    finally:
        if runner is not None:
            runner.close()
        unregister(world)


def reply_readers() -> None:
    """E5's reader (eval_battle_sim.reply_action) maps fight(1) to Struggle
    only when Struggle is what the menu offers."""
    struggle = {"situation": "battle_menu", "actions": ["fight:struggle", "run"],
                "active_index": 0}
    normal = {"situation": "battle_menu", "actions": ["fight:1", "run"],
              "active_index": 0}
    check("E5 reads fight(1) as Struggle in a Struggle state",
          reply_action("fight(1)", struggle) == "fight:struggle",
          str(reply_action("fight(1)", struggle)))
    check("E5 keeps fight(struggle) accepted",
          reply_action("fight(struggle)", struggle) == "fight:struggle",
          str(reply_action("fight(struggle)", struggle)))
    check("E5 keeps fight(1) a move when PP remains",
          reply_action("fight(1)", normal) == "fight:1",
          str(reply_action("fight(1)", normal)))


def labels() -> None:
    """A Struggle training label renders as fight(1) and reads back."""
    import gen_sft_battle as gen
    label = checked_label("fight:struggle", "battle_menu")
    match = getattr(gen, "labels_match", lambda *_: False)(
        "fight:struggle", label)
    check("Struggle label renders as fight(1)", label == "fight(1)", label)
    check("Struggle label reads back to the action", match, label)


def firered() -> None:
    """The live tool on a real save state, when one is given."""
    path = os.environ.get("POKELLMON_STRUGGLE_STATE")
    if not path:
        SKIPS.append("FireRed state: set POKELLMON_STRUGGLE_STATE to an "
                     "all-0-PP battle state (none is known in states/)")
        return
    if not ROM.exists():
        SKIPS.append(f"FireRed state: no ROM at {ROM}")
        return
    from pokellmon.emu import Emu
    from pokellmon.state import read_state
    from pokellmon.tools import Tools
    emu = Emu(ROM, load_save=True, states_dir=ROOT / "states", strict=True)
    emu.load_state_from(path)
    state = read_state(emu)
    moves = (state.get("battle") or {}).get("player", {}).get("moves", [])
    result = Tools(emu).fight(1)
    check("FireRed fight(1) uses Struggle",
          bool(moves) and all(move["pp"] <= 0 for move in moves)
          and result.startswith("ok: used Struggle"), result)


def main() -> int:
    for name, group in (("sim", sim_struggle), ("sim partial", sim_partial),
                        ("live tool", live_tool),
                        ("reply readers", reply_readers),
                        ("labels", labels), ("FireRed", firered)):
        try:
            group()
        except Exception as exc:  # noqa: BLE001 - one group, reported
            check(name, False, f"{type(exc).__name__}: {exc}")
    for name, ok, detail in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
    for skip in SKIPS:
        print(f"SKIP {skip}")
    failed = [name for name, ok, _ in RESULTS if not ok]
    if failed:
        print(f"{len(failed)} failed of {len(RESULTS)}")
        return 1
    print(f"ALL PASS ({len(RESULTS)} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
