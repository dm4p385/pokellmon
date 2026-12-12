#!/usr/bin/env python3
"""RunConfig.field_items: the planner's use_item line and the field item tool.

(a) In the simulator: damage a party mon, send a planner reply with
    ``use_item("POTION", 1)`` before ``set_target``, and check the HP rose, the
    POTION count fell by one and the menus closed. Then the error cases.
(b) In FireRed: load a save state out of battle with a damaged mon and a
    POTION, use it through ``Tools.use_field_item``, and check the same, that
    the menus are closed and that the player can walk afterwards.

    .venv/bin/python spike/field_item_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.output import validate_planner_reply  # noqa: E402
from pokellmon.runner import RunConfig  # noqa: E402
from pokellmon.sim.game import SimGame  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import SimRunner  # noqa: E402
from pokellmon.sim.worldgen import (generate_world, register,  # noqa: E402
                                    unregister)
from pokellmon.state import read_state  # noqa: E402
from pokellmon.tools import Tools  # noqa: E402

ROM = ROOT / "rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
# Out of battle, SQUIRTLE 3/25, POTION x1: a recorded new-game run.
FIRERED_STATE = STATES / "tables/deepseek_flash_v031_newgame_seed2/snap/step_254.state"
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))


def potions(state: dict) -> int:
    return next((slot["quantity"] for slot in state["bag"]["items"]
                 if slot["name"] == "POTION"), 0)


def sim_checks() -> None:
    world = generate_world(5001, battle_gates=False, first_stage_starter=True)
    register(world)
    try:
        game = SimGame(world, Rng(world.seed))
        mon = game.party[0]
        mon["hp"] = max(1, mon["max_hp"] // 3)
        if game.mons is not None:
            game.mons[0].hp = mon["hp"]
            game._sync_party()
        game.bag["items"] = [{"item": 13, "name": "POTION", "quantity": 2}]
        config = RunConfig(policy_name="llm", max_steps=3, max_model_calls=20,
                           max_tokens=10**9, max_seconds=10**6,
                           store_prompts=False, game_clock="pause", fps=60,
                           field_items=True)
        sim = SimRunner(game, config=config)
        sim.start()
        before = sim.emu.sim_game.state()
        prompt, _ = sim.planner_prompt()
        check("sim: the planner prompt documents use_item",
              'use_item("<ITEM NAME>", <party slot 1-6>)' in prompt)
        label = next(item["label"] for item in sim.harness.world.points(before)
                     if item["kind"] != "edge")
        reply = (f'Heal before the next fight.\nuse_item("POTION", 1)\n'
                 f'set_target("{label}")')
        outcome = sim.apply_reply(reply)
        after = sim.emu.sim_game.state()
        check("sim: the planner reply is accepted", outcome["valid"],
              outcome["refused"])
        check("sim: HP rose", after["party"][0]["hp"] > before["party"][0]["hp"],
              f'{before["party"][0]["hp"]}->{after["party"][0]["hp"]}')
        check("sim: the POTION count fell by one",
              potions(after) == potions(before) - 1,
              f"{potions(before)}->{potions(after)}")
        check("sim: the menus closed", after["situation"] == "free",
              after["situation"])
        thread = sim.harness._thread_lines()
        check("sim: the result is in the planner's thread",
              bool(thread) and "use_item" in thread[-1]
              and "HP" in thread[-1], str(thread[-1:]))
        full = sim.harness.tools.use_field_item("POTION", 1)
        check("sim: full HP is refused",
              full.startswith("error: party slot 1") and "full HP" in full,
              full)
        game.bag["items"].append({"item": 14, "name": "ANTIDOTE",
                                  "quantity": 1})
        game.party[0]["status"] = 0x8
        game.party[0]["status_label"] = "POISON"
        if game.mons is not None:
            game.mons[0].status = 0x8
            game._sync_party()
        cured = sim.harness.tools.use_field_item("ANTIDOTE", 1)
        check("sim: a status item cures and is consumed",
              cured.startswith("ok: used ANTIDOTE") and
              sim.emu.sim_game.state()["party"][0]["status"] == 0,
              cured)
        empty = len(game.party) + 1
        check("sim: an empty slot is refused",
              "is empty" in sim.harness.tools.use_field_item("POTION", empty))
        check("sim: an item not in the bag is refused",
              "not in the bag" in sim.harness.tools.use_field_item(
                  "ANTIDOTE", 1))
        fainted = game.party[0].copy()
        game.party[0]["hp"] = 0
        if game.mons is not None:
            game.mons[0].hp = 0
            game._sync_party()
        check("sim: a fainted mon is refused",
              "has fainted" in sim.harness.tools.use_field_item("POTION", 1))
        game.party[0].update(fainted)
        if game.mons is not None:
            game.mons[0].hp = fainted["hp"]
            game._sync_party()
        sim.close()
    finally:
        unregister(world)


def firered_checks() -> None:
    if not ROM.exists() or not FIRERED_STATE.exists():
        check("firered: the ROM and a damaged+POTION state are present",
              False, f"{ROM} exists={ROM.exists()}, {FIRERED_STATE} "
              f"exists={FIRERED_STATE.exists()}")
        return
    emu = Emu(ROM, states_dir=STATES, strict=True)
    emu.load_state_from(FIRERED_STATE)
    emu.step(10)
    before = read_state(emu)
    tools = Tools(emu)
    result = tools.use_field_item("POTION", 1)
    after = read_state(emu)
    check("firered: use_field_item succeeds", result.startswith("ok: used POTION"),
          result)
    check("firered: HP rose",
          after["party"][0]["hp"] > before["party"][0]["hp"],
          f'{before["party"][0]["hp"]}->{after["party"][0]["hp"]}')
    check("firered: the POTION count fell by one",
          potions(after) == potions(before) - 1,
          f"{potions(before)}->{potions(after)}")
    check("firered: the menus closed", after["situation"] == "free",
          after["situation"])
    start = (after["x"], after["y"])
    walked = ""
    for direction in ("up", "down", "left", "right"):
        emu.press(direction, 16)
        emu.step(32)
        now = read_state(emu)
        if (now["x"], now["y"]) != start:
            walked = f"{direction} {start}->{(now['x'], now['y'])}"
            break
    check("firered: the player can walk afterwards", bool(walked), walked)
    check("firered: the item is gone, so a second use is refused",
          "not in the bag" in tools.use_field_item("POTION", 1))
    battle = Emu(ROM, states_dir=STATES, strict=True)
    battle.load_state("battle_menu")
    battle.step(10)
    check("firered: using a field item in battle is refused",
          Tools(battle).use_field_item("POTION", 1)
          .startswith("error: use_field_item is only legal outside battle"))
    dialogue = Emu(ROM, states_dir=STATES, strict=True)
    dialogue.load_state("fixture_dialogue")
    dialogue.step(10)
    check("firered: using a field item in dialogue is refused",
          "needs free movement" in Tools(dialogue).use_field_item("POTION", 1))


def prompt_checks() -> None:
    from pokellmon.prompts import planner_system
    off = "\n".join(planner_system())
    on = "\n".join(planner_system(field_items=True))
    check("prompt: off has no use_item line", "use_item(" not in off)
    check("prompt: on adds one use_item line",
          on.count("use_item(") == 1 and on.startswith(off), "")
    points = [{"label": "D1", "kind": "door", "tile": (5, 8)}]
    reply = 'use_item("POTION", 1)\nset_target("D1")'
    parsed, error = validate_planner_reply(reply, points=points,
                                          field_items=True)
    check("parse: on reads the item line", error is None and parsed
          and parsed["field_item"] == {"item": "POTION", "slot": 1}, str(error))
    old, error = validate_planner_reply(reply, points=points)
    check("parse: off ignores it as prose", error is None and old
          and old["field_item"] is None, str(error))


def main() -> int:
    prompt_checks()
    sim_checks()
    firered_checks()
    for name, ok, detail in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {name}"
              + (f"  [{detail}]" if detail else ""))
    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\nALL PASS ({len(RESULTS)} checks)" if not failed
          else f"\nFAILED ({len(failed)} of {len(RESULTS)}): {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
