#!/usr/bin/env python3
"""RunConfig.show_status: status conditions on the party and enemy lines.

A simulator battle starts with the player poisoned and the enemy paralysed
(the battle's own gBattleMons copies, not the party records), and a second
battle starts the player asleep. With the flag on, the battle (executor) prompt
and the planner prompt must carry PSN / PAR / SLP on the right lines and the
system block must explain the tokens; with the flag off, none of it appears
and the prompts are the recorded format unchanged.

    .venv/bin/python spike/status_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from gen_sft_battle import make_scenario, new_game  # noqa: E402
from pokellmon.emu import Emu  # noqa: E402
from pokellmon.journal import Journal  # noqa: E402
from pokellmon.observation import Observation, STATUS_TOKENS  # noqa: E402
from pokellmon.sim import battle as sim  # noqa: E402
from pokellmon.sim.worldgen import generate_world, register, unregister  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon.world import WorldMemory  # noqa: E402

ROM = ROOT / "rom/Pokemon - FireRed Version (USA, Europe).gba"
# Real save states found to carry a status-afflicted mon: a poisoned party in
# the field, and a poisoned enemy in a battle (gBattleMons status1).
FIRERED = [("states/conformance/field_poison/survive.state", "Party: ", "PSN"),
           ("states/synth2_nidoking_moves.state", "Enemy: ", "PSN")]
RESULTS: list[tuple[str, bool, str]] = []
TOKENS = set(STATUS_TOKENS.values()) | {"FNT"}


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))


def battle(seed: int, player_status: int, enemy_status: int,
           player_hp: int | None = None, enemy_hp: int | None = None):
    """A simulator battle with the given gBattleMons status1 values.

    The party records keep their own status (0), so the check also proves the
    in-battle lines read the battle struct while a battle runs.
    """
    scenario = make_scenario(seed)
    world = generate_world(seed)
    register(world)
    game = new_game(scenario, world)
    game.battle.active[0].status1 = player_status
    game.battle.active[1].status1 = enemy_status
    if player_hp is not None:
        game.battle.active[0].mon.hp = player_hp
    if enemy_hp is not None:
        game.battle.active[1].mon.hp = enemy_hp
    return game, world


def prompt(game, show: bool, planner: bool) -> str:
    state = game.state()
    world = WorldMemory().update(state)
    obs = Observation.from_state(state, world, Journal(), 0,
                                 show_status=show)
    return obs.render_planner("start").text if planner else obs.render().text


def line(text: str, prefix: str) -> str:
    return next((row for row in text.splitlines() if row.startswith(prefix)), "")


def tokens(line_text: str) -> set[str]:
    return {word for word in line_text.split() if word in TOKENS}


def case(name: str, seed: int, player_status: int, enemy_status: int,
         player_token: str, enemy_token: str, **hp) -> None:
    game, world = battle(seed, player_status, enemy_status, **hp)
    try:
        for planner in (False, True):
            kind = "planner" if planner else "battle"
            on = prompt(game, True, planner)
            off = prompt(game, False, planner)
            party = line(on, "Party: ")
            enemy = line(on, "Enemy: ")
            if player_token:
                check(f"[{name}/{kind}/on] player token {player_token}",
                      player_token in tokens(party), party)
            if enemy_token:
                check(f"[{name}/{kind}/on] enemy token {enemy_token}",
                      enemy_token in tokens(enemy), enemy)
            check(f"[{name}/{kind}/on] system prompt explains the tokens",
                  "Status tokens after HP" in on, "")
            check(f"[{name}/{kind}/off] no token on the party line",
                  not tokens(line(off, "Party: ")), line(off, "Party: "))
            check(f"[{name}/{kind}/off] no token on the enemy line",
                  not tokens(line(off, "Enemy: ")), line(off, "Enemy: "))
            check(f"[{name}/{kind}/off] no token key in the system prompt",
                  "Status tokens after HP" not in off, "")
    finally:
        game.battle = None
        unregister(world)


def firered() -> None:
    """The same lines from real FireRed save states with a status."""
    if not ROM.exists():
        print(f"SKIP FireRed states: no ROM at {ROM}")
        return
    for relative, prefix, token in FIRERED:
        path = ROOT / relative
        if not path.exists():
            print(f"SKIP FireRed state {relative}: missing")
            continue
        emu = Emu(ROM, load_save=True, states_dir=ROOT / "states", strict=True)
        emu.load_state_from(path)
        state = read_state(emu)
        world = WorldMemory().update(state)
        on = Observation.from_state(state, world, Journal(), 0,
                                    show_status=True).render().text
        off = Observation.from_state(state, world, Journal(), 0,
                                     show_status=False).render().text
        check(f"[FireRed {relative}/on] {token} on {prefix.strip()}",
              token in tokens(line(on, prefix)), line(on, prefix))
        check(f"[FireRed {relative}/off] no token on {prefix.strip()}",
              not tokens(line(off, prefix)), line(off, prefix))


def main() -> int:
    case("poison-vs-paralysis", 11, sim.STATUS1_POISON,
         sim.STATUS1_PARALYSIS, "PSN", "PAR")
    case("sleep", 12, 2, 2, "SLP", "SLP")
    case("fainted-enemy", 13, 0, 0, "", "FNT", enemy_hp=0)
    firered()
    for name, ok, detail in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
    failed = [name for name, ok, _ in RESULTS if not ok]
    if failed:
        print(f"{len(failed)} failed of {len(RESULTS)}")
        return 1
    print(f"ALL PASS ({len(RESULTS)} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
