"""Checks for spike/eval_executor.py and spike/gen_sft_executor.py.

    .venv/bin/python spike/eval_executor_check.py

- progress_rule: hand-made cases of the dialogue/menu/choice progress rule.
- distance_rule: walking distance over SEEN tiles on a generated map: a goal
  behind unseen tiles has no distance until the tiles are seen.
- determinism: the same world gives the same executor turns and the same
  candidate effects twice.
- stratified: quotas on a hand-made turn list (a failed call, a non-walk
  screen, a talk and an unseen area each kept; walks at most half), a
  walk-heavy selection rejected by the same rule, and on real worlds the
  selection is deterministic, default mode still equals the old even spread,
  and the walk share holds.
- eval_seed_guard: the SFT sampler refuses held-out eval seeds.
"""
from __future__ import annotations

import json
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


def fake_turn(step: int, situation: str = "free", kind: str = "region",
              failed: bool = False) -> dict:
    return {"step": step, "situation": situation,
            "target": {"kind": kind} if kind else None,
            "last_failed": failed}


def stratified_case() -> tuple[bool, str]:
    """Quotas on a list with every group, and the same rule rejecting a
    walk-heavy pick (a check that cannot go red is not a check)."""
    turns = ([fake_turn(step, kind="door") for step in range(12)]
             + [fake_turn(20, kind="region"), fake_turn(21, kind="region"),
                fake_turn(22, kind="region")]
             + [fake_turn(30, kind="npc"), fake_turn(31, kind="sign")]
             + [fake_turn(40, situation="dialogue"),
                fake_turn(41, situation="choice"),
                fake_turn(42, situation="menu")]
             + [fake_turn(50, kind="npc", failed=True)])
    count = 4
    picked = sft.stratified_turns(turns, count)

    def good(selected: list[dict]) -> bool:
        groups = [sft.turn_group(turn)[0] for turn in selected]
        steps = [turn["step"] for turn in selected]
        return (len(selected) <= count and len(set(steps)) == len(steps)
                and all(groups.count(group) >= 1 for group in
                        ("failed", "screen", "talk", "area"))
                and sum(group in sft.WALK_GROUPS for group in groups)
                <= int(count * sft.WALK_SHARE))

    green = good(picked)
    red = not good(turns[:4])  # four walks: no quotas, over the walk share
    # A pool with only walks and areas: the walk cap must hold even when the
    # quotas leave free slots (this is the case a walk-share change breaks).
    walks = ([fake_turn(step, kind="door") for step in range(8)]
             + [fake_turn(20, kind="region")])
    picked_walks = sft.stratified_turns(walks, count)
    walk_groups = [sft.turn_group(turn)[0] for turn in picked_walks]
    share = sum(group in sft.WALK_GROUPS for group in walk_groups)
    share_ok = share <= int(count * sft.WALK_SHARE) and len(picked_walks) < count
    groups = [sft.turn_group(turn)[0] for turn in picked]
    return green and red and share_ok, (
        f"{groups} from {len(turns)} turns; walk-heavy pick rejected: {red}; "
        f"walk-only pool kept {walk_groups} (share {share})")


def selection_case(seeds=(6000, 6001, 6002)) -> tuple[bool, str]:
    """On real worlds: deterministic, default mode is the old even spread,
    and the walk share holds."""
    ok = True
    details = []
    for seed in seeds:
        turns = base.play_seed(seed)["turns"]
        for count in (1, 2, 4):
            picked = sft.stratified_turns(turns, count)
            same = picked == sft.stratified_turns(turns, count)
            default = ([json.dumps(turn, sort_keys=True) for turn in
                        sft.select_turns(turns, count)]
                       == [json.dumps(turn, sort_keys=True) for turn in
                           base.evenly(turns, count)])
            groups = [sft.turn_group(turn)[0] for turn in picked]
            walks = sum(group in sft.WALK_GROUPS for group in groups)
            quota = walks <= int(count * sft.WALK_SHARE)
            ok = ok and same and default and quota
            details.append(f"{seed}/{count}: same {same}, default {default}, "
                           f"walks {walks}")
    return ok, "; ".join(details)


def replay_version_case() -> tuple[bool, str]:
    """A reply outside the stored candidates is replayed on the record's own
    world version (E7 v4 900100-00: go_to("N1") on a v1 world crashed)."""
    asked = []
    real = base.replay
    base.replay = lambda *args, **kwargs: (asked.append(
        kwargs.get("worldgen_version")), {"reason": "stub"})[1]
    try:
        for version in (2, None):
            record = {"seed": 900100, "snapshot": "unused", "candidates": {}}
            if version is not None:
                record["worldgen_version"] = version
            base.evaluate_reply(record, 'go_to("N1")')
    finally:
        base.replay = real
    return asked == [2, 1], f"versions replayed {asked}, expected [2, 1]"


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
    good, detail = stratified_case()
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} stratified: {detail}")
    good, detail = selection_case()
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} selection: {detail}")
    good, detail = seed_guard_case()
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} eval_seed_guard: {detail}")
    good, detail = replay_version_case()
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} replay_version: {detail}")
    print("ALL PASS" if ok else "SOME FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
