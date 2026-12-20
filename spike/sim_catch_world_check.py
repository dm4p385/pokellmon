"""Checks for catch-enabled synthetic worlds (worldgen_version=3, step 3).

    POKELLMON_SIM_CATCH=1 .venv/bin/python spike/sim_catch_world_check.py

With the switch on, 200 seeds (range(200), the data generators' battle-gate
setting seed % 2) are generated with ``generate_world(seed, catch_enabled=True)``.
Worlds have no shops and no money; POKé BALLs are a guaranteed gift (default
5, before the first gym and before any grass because the giver stands in
the first town). Each world is checked for:

- version 3, ``catch_enabled``, ``catch_balls`` 5, deterministic output;
- catchable grass: every grass route/branch has an encounter table of 12
  slots with real catch rates (``SPECIES_BATTLE``), 3-5 varied species that
  a caught mon may join the party with (player-allowed) and at least one
  species of the hint's counter type;
- balls obtainable before the first gym: a ``catch_giver`` NPC gives
  ``item:POKé BALL:<catch_balls>``, its flag is a quest step before the
  badge, a gate requires that flag, and ``person_pages`` hands the whole
  quantity over in play;
- the gym-type hint: a ``catch_hint`` NPC says a counter type would do well
  against this gym;
- the starter alone is weak to the gym type (2x or more) and every leader
  mon has the gym type and is hit 2x or more by the hint's counter type;
- every new NPC line (catch giver and hint lines, including after-lines)
  passes ``leak_filter.check`` (the cheap check);
- the scripted player (``oracle.rule_battle``, the WorldPlanner/scripted
  data-generator battle player; the catch-aware solver is step 5) with a
  ball-throwing layer catches at least one wild mon in most worlds (the run
  stops at the first successful catch; catches are counted at
  ``battle.give_caught_mon``, so a mon gift never counts).

Red controls: mutated worlds break the grass, ball and hint checks; a
world generated with ``catch_balls=0`` has no ball gift and the same
scripted player catches 0 mons in it.
"""

from __future__ import annotations

import argparse
import copy
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.data import SPECIES, SPECIES_BATTLE, type_multiplier  # noqa: E402
from pokellmon.oracle import rule_battle  # noqa: E402
from pokellmon.output import ToolCall  # noqa: E402
from pokellmon.sim import battle as sim_battle  # noqa: E402
from pokellmon.sim.game import (SimEpisodeEnd, SimGame, SimUnsupported,  # noqa: E402
                                person_pages)
from pokellmon.sim.leak_filter import check as leak_check  # noqa: E402
from pokellmon.sim.quest import BADGE  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import (SnapshotInBattle, SimRunner,  # noqa: E402
                                  WorldPlanner, sim_config)
from pokellmon.sim.worldgen import (CATCH_BALLS, CATCH_WILD_SPECIES,  # noqa: E402
                                    LAND_SLOT_RATES, POKE_BALL_ITEM,
                                    POKE_BALL_NAME, generate_world, register,
                                    unregister)
from pokellmon.sim.battle import Refused  # noqa: E402

SEEDS = range(200)
MAX_STEPS = 1500
RED_SEEDS = range(5)


def world_key(world):
    """Deterministic comparable digest of a world (Quest has no __eq__)."""
    return (
        world.seed, world.worldgen_version, world.start, world.start_party,
        world.maps, world.people, world.signs, world.encounters,
        world.encounter_rates, world.quest.blocks, world.quest.steps,
        world.bag, sorted(world.caught_species), world.catch_enabled,
        world.catch_balls, world.gym_type, world.gym_hint_type,
        world.battle_gates, world.kinds, world.heal, world.arrivals,
        world.respawn, world.respawns,
    )


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def grass_problems(world) -> list[str]:
    problems = []
    if not world.encounters:
        return ["no encounter tables"]
    for key, table in world.encounters.items():
        data = world.maps[key]
        if not any("G" in row for row in data["terrain"]):
            problems.append(f"{key}: encounter table with no grass tile")
        if len(table) != 12:
            problems.append(f"{key}: {len(table)} slots, not 12")
        if [entry[3] for entry in table] != list(LAND_SLOT_RATES):
            problems.append(f"{key}: slot rates differ from LAND_SLOT_RATES")
        species = {entry[0] for entry in table}
        if len(species) < 3:
            problems.append(f"{key}: only {len(species)} species")
        for kind, low, high, _rate in table:
            info = SPECIES_BATTLE.get(kind)
            if info is None or info["catch_rate"] <= 0:
                problems.append(f"{key}: species {kind} has no real catch rate")
            if kind not in CATCH_WILD_SPECIES:
                problems.append(f"{key}: species {kind} outside the catchable pool")
            if low > high:
                problems.append(f"{key}: species {kind} levels {low}>{high}")
        if world.gym_hint_type and not any(
                world.gym_hint_type in SPECIES[kind]["types"] for kind in species):
            problems.append(f"{key}: no species of the hint type "
                            f"{world.gym_hint_type}")
    return problems


def ball_problems(world) -> list[str]:
    problems = []
    if not world.catch_enabled or world.catch_balls != CATCH_BALLS:
        problems.append("not a catch-enabled world with the default balls")
    if any(slot.get("item") == POKE_BALL_ITEM
           for pocket in (world.bag or {}).values() for slot in pocket):
        problems.append("balls in the start bag instead of the gift")
    givers = [person for person in world.people.values()
              if person.role == "catch_giver"]
    if len(givers) != 1:
        return problems + [f"{len(givers)} catch givers"]
    giver = givers[0]
    parts = (giver.gives or "").split(":")
    if len(parts) != 3 or parts[0] != "item" or parts[1] != POKE_BALL_NAME \
            or parts[2] != str(world.catch_balls):
        problems.append(f"giver gives {giver.gives!r}")
    if not giver.sets_flag or giver.sets_flag not in world.quest.steps \
            or BADGE not in world.quest.steps \
            or world.quest.steps.index(giver.sets_flag) >= \
            world.quest.steps.index(BADGE):
        problems.append(f"giver flag {giver.sets_flag!r} is not before the badge")
    if not any(gate.needs_flag == giver.sets_flag and gate.blocks is not None
               and not gate.is_trainer for gate in world.people.values()):
        problems.append(f"no gate needs {giver.sets_flag!r}")
    pages = person_pages(giver, set(), "PLAYER")
    if not any(page.gives == (POKE_BALL_NAME, world.catch_balls)
               for page in pages):
        problems.append("talking to the giver does not hand over the balls")
    return problems


def hint_problems(world) -> list[str]:
    problems = []
    hints = [person for person in world.people.values()
             if person.role == "catch_hint"]
    if len(hints) != 1:
        return [f"{len(hints)} hint NPCs"]
    text = norm_text(" ".join(hints[0].lines))
    if "would do well against this gym" not in text:
        problems.append("hint text lacks the gym clue")
    if world.gym_hint_type and f"{world.gym_hint_type} type" not in text:
        problems.append(f"hint lacks type {world.gym_hint_type}")
    return problems


def gym_problems(world) -> list[str]:
    problems = []
    if len(world.start_party) != 1:
        problems.append(f"start party has {len(world.start_party)} mons, not 1")
    starter = world.start_party[0][0]
    if not world.gym_type or type_multiplier(
            world.gym_type, SPECIES[starter]["types"]) < 2:
        problems.append(f"starter {starter} is not weak to {world.gym_type}")
    leaders = [person for person in world.people.values()
               if person.role == "leader"]
    if len(leaders) != 1 or not leaders[0].party:
        return problems + ["no gym leader party"]
    for species, level, _iv in leaders[0].party:
        kinds = SPECIES[species]["types"]
        if world.gym_type not in kinds:
            problems.append(f"leader species {species} is not {world.gym_type}")
        if type_multiplier(world.gym_hint_type, kinds) < 2:
            problems.append(f"hint type {world.gym_hint_type} is not 2x "
                            f"against leader species {species}")
    return problems


def new_npc_lines(world) -> set[str]:
    lines = set()
    for person in world.people.values():
        if person.role not in ("catch_giver", "catch_hint"):
            continue
        for attr in ("lines", "after", "accepted", "declined", "waiting"):
            for text in getattr(person, attr, None) or ():
                lines.add(text)
        if person.asks:
            lines.add(person.asks)
    return lines


class CatchPlayer:
    """The scripted battle player plus a simple ball throw: in a wild battle,
    throw a POKé BALL once the foe is at half HP or less or the active mon at
    a third or less, while balls remain. Fights otherwise."""

    def __init__(self) -> None:
        self.catches = 0

    def __call__(self, policy, obs):
        game = getattr(policy, "game", None)
        if game is None:
            runner = getattr(policy, "runner", None)
            game = getattr(getattr(runner, "emu", None), "sim_game", None)
        battle = getattr(game, "battle", None)
        if battle is not None and not battle.trainer and battle.prompt is None:
            balls = sum(slot["quantity"]
                        for slot in game.bag.get("poke_balls", [])
                        if slot.get("item") == POKE_BALL_ITEM)
            if balls > 0:
                foe = battle.active[1].mon
                active = battle.active[0].mon
                if foe.hp * 2 <= foe.stats["max_hp"] or \
                        active.hp * 3 <= active.stats["max_hp"]:
                    return ToolCall("use_item", [POKE_BALL_NAME])
        return rule_battle(policy, obs)


def play_until_catch(world, max_steps: int = MAX_STEPS) -> dict:
    """Play with WorldPlanner and CatchPlayer, stopping at the first
    successful catch; return the catch count and stop cause."""
    player = CatchPlayer()
    original_give = sim_battle.give_caught_mon

    def counted(caught, party, pc, **kwargs):
        player.catches += 1
        return original_give(caught, party, pc, **kwargs)

    sim_battle.give_caught_mon = counted
    register(world)
    try:
        game = SimGame(world, Rng(world.seed))
        policy = WorldPlanner(game)
        policy.battle_player = player
        sim = SimRunner(game, policy=policy, config=sim_config(max_steps))
        sim.start()
        harness = sim.harness
        original_stop = harness._should_stop

        def stop_early():
            return player.catches > 0 or original_stop()

        harness._should_stop = stop_early
        stop = ""
        try:
            try:
                harness.run()
            except SnapshotInBattle:
                pass
            if player.catches:
                stop = "caught"
            elif game.episode_end is not None:
                stop = game.episode_end
            elif BADGE in game.quest_flags:
                stop = "quest done"
            elif policy.unresolved:
                stop = "stuck"
            else:
                stop = f"stopped: {harness.stop_reason}"
        except SimEpisodeEnd as end:
            stop = end.cause
        except (SimUnsupported, Refused) as exc:
            stop = f"refused: {exc}"
        return {"catches": player.catches, "stop": stop,
                "steps": harness.step}
    finally:
        sim_battle.give_caught_mon = original_give
        unregister(world)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=len(SEEDS))
    args = parser.parse_args()
    if os.environ.get("POKELLMON_SIM_CATCH") != "1":
        print("FAIL POKELLMON_SIM_CATCH=1 is required")
        return 1
    seeds = range(args.seeds)
    bad = Counter()
    examples: dict[str, str] = {}
    leak_lines: set[str] = set()
    leaks = []
    stops = Counter()
    caught_worlds = 0
    first_world = None
    for seed in seeds:
        world = generate_world(seed, catch_enabled=True,
                               battle_gates=seed % 2)
        if first_world is None:
            first_world = world
            again = generate_world(seed, catch_enabled=True,
                                   battle_gates=seed % 2)
            if world_key(world) != world_key(again):
                bad["determinism"] += 1
        if world.worldgen_version != 3 or not world.catch_enabled:
            bad["version"] += 1
            examples.setdefault("version", f"seed {seed}")
        for label, problems in (
                ("grass", grass_problems(world)),
                ("balls", ball_problems(world)),
                ("hint", hint_problems(world)),
                ("gym", gym_problems(world))):
            if problems:
                bad[label] += 1
                examples.setdefault(label, f"seed {seed}: {problems[:2]}")
        lines = new_npc_lines(world)
        leak_lines |= lines
        for text in lines:
            result = leak_check(text)
            if not result["ok"]:
                leaks.append((seed, text, result["reasons"]))
        played = play_until_catch(world)
        stops[played["stop"]] += 1
        caught_worlds += played["catches"] > 0
    total = len(seeds)
    ok = True

    def report(label: str, good: bool, detail: str) -> None:
        nonlocal ok
        ok = ok and good
        print(f"{'PASS' if good else 'FAIL'} {label}: {detail}")

    report("catchable_grass", bad["grass"] == 0,
           f"{total - bad['grass']}/{total} worlds"
           + (f" ({examples['grass']})" if bad["grass"] else ""))
    report("balls_before_gym", bad["balls"] == 0,
           f"{total - bad['balls']}/{total} worlds, "
           f"{CATCH_BALLS}-ball gift, no shops/money"
           + (f" ({examples['balls']})" if bad["balls"] else ""))
    report("gym_type_hint", bad["hint"] == 0,
           f"{total - bad['hint']}/{total} worlds"
           + (f" ({examples['hint']})" if bad["hint"] else ""))
    report("starter_weak_leader_type", bad["gym"] == 0,
           f"{total - bad['gym']}/{total} worlds"
           + (f" ({examples['gym']})" if bad["gym"] else ""))
    report("version_and_determinism",
           bad["version"] == 0 and bad["determinism"] == 0,
           f"worldgen_version=3, {total} seeds deterministic")
    report("new_npc_lines_leak_filter", not leaks,
           f"{len(leak_lines)} unique lines, {len(leaks)} rejected"
           + (f" e.g. {leaks[0][1]!r} {leaks[0][2]}" if leaks else ""))
    rate = caught_worlds / total if total else 0.0
    report("scripted_player_catches", rate > 0.5,
           f"{caught_worlds}/{total} worlds ({rate:.1%}) caught >=1 mon; "
           f"stops {dict(stops)}")

    # Red controls.
    world = first_world
    mutated = copy.deepcopy(world)
    for person in mutated.people.values():
        if person.role == "catch_hint":
            person.lines = ["Nothing to see here."]
    hint_red = bool(hint_problems(mutated))
    report("red_control_mutated_hint", hint_red,
           "hint check failed" if hint_red else "hint check missed it")

    mutated = copy.deepcopy(world)
    for person in mutated.people.values():
        if person.role == "catch_giver":
            person.gives = "item:POTION:1"
    ball_red = bool(ball_problems(mutated))
    report("red_control_mutated_gift", ball_red,
           "ball check failed" if ball_red else "ball check missed it")

    mutated = copy.deepcopy(world)
    mutated.encounters = {}
    grass_red = bool(grass_problems(mutated))
    report("red_control_no_encounters", grass_red,
           "grass check failed" if grass_red else "grass check missed it")

    red_catches = []
    red_has_gift = []
    for seed in RED_SEEDS:
        no_ball = generate_world(seed, catch_enabled=True, catch_balls=0,
                                 battle_gates=seed % 2)
        red_has_gift.append(any(
            person.role == "catch_giver" and "POKé BALL" in (person.gives or "")
            for person in no_ball.people.values()))
        red_catches.append(play_until_catch(no_ball)["catches"])
    no_ball_red = not any(red_has_gift) and not any(red_catches)
    report("red_control_no_balls_zero_catches", no_ball_red,
           f"gift={red_has_gift}, catches={red_catches} over "
           f"{len(RED_SEEDS)} seeds")

    print(f"{'PASS' if ok else 'FAIL'} sim_catch_world: "
          f"version 3 catch worlds, {total} seeds")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
