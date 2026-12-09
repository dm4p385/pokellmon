"""Checks for spike/eval_executor.py and spike/gen_sft_executor.py.

    .venv/bin/python spike/eval_executor_check.py

- progress_rule: hand-made cases of the dialogue/menu/choice progress rule.
- distance_rule: walking distance over SEEN tiles on a generated map: a goal
  behind unseen tiles has no distance until the tiles are seen.
- determinism: the same world gives the same executor turns and the same
  candidate effects twice.
- eval_seed_guard: the SFT sampler refuses held-out eval seeds.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_executor as base  # noqa: E402
import gen_sft_executor as sft  # noqa: E402
from pokellmon.sim.game import SimGame  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import SimRunner, WorldPlanner, sim_config  # noqa: E402
from pokellmon.sim.worldgen import (generate_world, register,  # noqa: E402
                                    unregister)


def before(situation: str, text: str = "", party=()) -> dict:
    return {"situation": situation, "text": text, "party": list(party)}


def after(situation: str, text: str = "", party=()) -> dict:
    return {"situation": situation, "text": text, "party": list(party)}


def progress_cases() -> list[tuple[str, bool, bool]]:
    cases = [
        # (name, expected, got)
        ("dialogue advances text",
         True, base.dialogue_progress(before("dialogue", "one"),
                                     after("dialogue", "two"), "advance()")),
        ("dialogue unchanged",
         False, base.dialogue_progress(before("dialogue", "one"),
                                      after("dialogue", "one"), "advance()")),
        ("dialogue ends",
         True, base.dialogue_progress(before("dialogue", "one"),
                                     after("free", ""), "advance()")),
        ("choice yes closes the box",
         True, base.dialogue_progress(before("choice", "Heal?"),
                                     after("dialogue", "ok"),
                                     'choose("yes")', declined=False)),
        ("choice no declines",
         False, base.dialogue_progress(before("choice", "Heal?"),
                                      after("dialogue", "bye"),
                                      'choose("no")', declined=True)),
        ("nickname no is the answer",
         True, base.dialogue_progress(before("choice", "Give a nickname?"),
                                     after("dialogue", "ok"),
                                     'choose("no")', declined=True)),
        ("nickname yes is not",
         False, base.dialogue_progress(before("choice", "Give a nickname?"),
                                      after("naming", ""),
                                      'choose("yes")', declined=False)),
        ("choice still open",
         False, base.dialogue_progress(before("choice", "Heal?"),
                                      after("choice", "Heal?"),
                                      'choose("yes")', declined=False)),
        ("menu closes",
         True, base.dialogue_progress(before("menu"), after("free"),
                                     "close_menu()")),
        ("menu stays",
         False, base.dialogue_progress(before("menu"), after("menu"),
                                      "close_menu()")),
        ("party switch",
         True, base.dialogue_progress(
             before("party_menu", party=[(1, 10)]),
             after("party_menu", party=[(2, 10)]), "switch(2)")),
        ("naming ends",
         True, base.dialogue_progress(before("naming"), after("free"),
                                     'type_name("MON")')),
    ]
    return cases


def distance_case() -> tuple[bool, str]:
    seed = 6000
    world = generate_world(seed)
    register(world)
    try:
        game = SimGame(world, Rng(world.seed))
        policy = WorldPlanner(game)
        sim = SimRunner(game, policy=policy, config=sim_config(0))
        sim.start()
        state = game.state()
        mapdata = base.MAPS[(state["map_group"], state["map_num"])]
        start = (state["x"], state["y"])
        # A walkable tile far enough to need a path, in the same map.
        goal = max(((x, y) for y in range(mapdata["height"])
                    for x in range(mapdata["width"])
                    if mapdata["collision"][y][x] == "0"),
                   key=lambda tile: abs(tile[0] - start[0])
                   + abs(tile[1] - start[1]))
        full = {(x, y) for y in range(mapdata["height"])
                for x in range(mapdata["width"])
                if mapdata["collision"][y][x] == "0"}
        short = base.walk_distance(state, {start}, {goal}, sim.harness.world)
        revealed = base.walk_distance(state, full, {goal}, sim.harness.world)
        ok = revealed is not None and short is None
        return ok, (f"start {start} goal {goal}: only the start seen "
                    f"{short}, all seen {revealed}")
    finally:
        unregister(world)


def determinism_case(folder: Path) -> tuple[bool, str]:
    first = base.play_seed(6000)
    second = base.play_seed(6000)
    keys = ("step", "situation", "call", "prompt")
    same_turns = [tuple(turn[key] for key in keys) for turn in first["turns"]] \
        == [tuple(turn[key] for key in keys) for turn in second["turns"]]
    if not same_turns:
        return False, "the two episodes' executor turns differ"
    shutil.rmtree(folder, ignore_errors=True)
    one_episode, one = base.sample_seed(6000, 2, folder / "a")
    two_episode, two = base.sample_seed(6000, 2, folder / "b")
    one_effects = [{call: (effect["accepted"], effect["progress"])
                    for call, effect in record["candidates"].items()}
                   for record in one]
    two_effects = [{call: (effect["accepted"], effect["progress"])
                    for call, effect in record["candidates"].items()}
                   for record in two]
    same_effects = one_effects == two_effects
    detail = (f"{len(first['turns'])} turns twice; {len(one)} prompts, "
              f"{sum(len(e) for e in one_effects)} candidate effects twice")
    return same_effects, detail


def seed_guard_case() -> tuple[bool, str]:
    try:
        sft.parse_seeds("900100")
    except ValueError as exc:
        ok = "held out" in str(exc)
        return ok, str(exc)[:80]
    return False, "900100 was accepted"


def main() -> int:
    ok = True
    print("progress_rule:")
    for name, expected, got in progress_cases():
        good = expected == got
        ok &= good
        print(f"  {'PASS' if good else 'FAIL'} {name}: expected {expected}, "
              f"got {got}")
    good, detail = distance_case()
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} distance_rule: {detail}")
    folder = ROOT / "scratch" / "eval_executor_check"
    good, detail = determinism_case(folder)
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} determinism: {detail}")
    shutil.rmtree(folder, ignore_errors=True)
    good, detail = seed_guard_case()
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} eval_seed_guard: {detail}")
    print("ALL PASS" if ok else "SOME FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
