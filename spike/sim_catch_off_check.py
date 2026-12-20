"""Regression check: with the catching switch off, nothing changes.

    .venv/bin/python spike/sim_catch_off_check.py [--base <worktree>]

The catching port is behind ``POKELLMON_SIM_CATCH=1``. This check runs a
worker in the current tree and in a temporary worktree of the base commit
``9d95395`` with ``POKELLMON_SIM_CATCH`` unset, and requires the outputs to
be identical:

- world JSON: ``generate_world`` for fixed seeds across its flags
  (default, battle gates, worldgen_version=1, all starters);
- scripted play: ``sim.runner.play_world`` on fixed seeds, without and with
  battle gates (stop, rows, results, flags);
- battle logs and rendered prompts: ``spike/gen_sft_battle.py``'s
  ``make_scenario``/``build_battle`` played by its scripted ``rule_choice``
  (the battle log lines) and through its ``open_runner`` with
  ``scripted_reply`` (the prompts the harness renders);
- a ball in the battle bag offers no ball choice when the switch is off.

The temporary base worktree is removed afterwards. Exit 0 iff all sections
are identical.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import fields, is_dataclass
from pathlib import Path

BASE_COMMIT = "9d95395"
WORLD_SEEDS = (0, 1, 2, 3, 5, 8, 13, 21, 34, 55)
PLAY_SEEDS = (0, 1, 2, 3, 4, 5)
BATTLE_SEEDS = (0, 1, 2, 3, 4, 5, 100, 101, 50000, 50001)
PROMPT_TURNS = 12


def norm(value):
    """A canonical JSON-able value that keeps types and sorts mappings."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return ["list" if isinstance(value, list) else "tuple",
                [norm(item) for item in value]]
    if isinstance(value, (set, frozenset)):
        items = [norm(item) for item in value]
        return ["set", sorted(items, key=lambda item: json.dumps(
            item, sort_keys=True, separators=(",", ":")))]
    if isinstance(value, dict):
        pairs = [[norm(key), norm(item)] for key, item in value.items()]
        pairs.sort(key=lambda pair: json.dumps(
            pair[0], sort_keys=True, separators=(",", ":")))
        return ["dict", pairs]
    if is_dataclass(value):
        pairs = []
        for f in fields(value):
            if f.name == "world":
                continue
            item = getattr(value, f.name)
            # The catching port's two new world fields are empty when the
            # switch is off: compare the pre-port world JSON, which they do
            # not change.
            if type(value).__name__ == "SimWorld" and \
                    f.name in ("bag", "caught_species", "catch_enabled",
                               "catch_balls", "gym_type", "gym_hint_type") \
                    and not item:
                continue
            pairs.append([f.name, norm(item)])
        return ["dataclass", type(value).__name__, pairs]
    if hasattr(value, "__dict__"):
        pairs = [[name, norm(item)] for name, item in sorted(vars(value).items())
                 if name != "world" and not name.startswith("_")]
        return ["object", type(value).__name__, pairs]
    return ["repr", repr(value)]


TIMING_KEYS = frozenset({"latency_ms", "planner_latency_ms", "run_seconds",
                         "avg_think_ms"})


def strip_timing(value):
    """Drop wall-clock fields (the only nondeterministic part of a row)."""
    if isinstance(value, dict):
        return {key: strip_timing(item) for key, item in value.items()
                if key not in TIMING_KEYS}
    if isinstance(value, (list, tuple)):
        return [strip_timing(item) for item in value]
    return value


def worker(root: Path) -> dict:
    root = root.resolve()
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root / "spike"))
    from pokellmon.sim import battle as sim
    from pokellmon.sim import worldgen
    from pokellmon.sim.game import SimEpisodeEnd, SimUnsupported
    from pokellmon.sim.rng import Rng
    from pokellmon.sim.runner import play_world
    import gen_sft_battle as gsb

    if getattr(worldgen, "catch_enabled", lambda: False)() or \
            getattr(sim, "catch_enabled", lambda: False)():
        raise RuntimeError("POKELLMON_SIM_CATCH must be unset for this check")

    worlds = []
    for seed in WORLD_SEEDS:
        for label, kwargs in (
                ("default", {}),
                ("gates", {"battle_gates": True}),
                ("v1", {"worldgen_version": 1}),
                ("all_starters", {"first_stage_starter": False})):
            world = worldgen.generate_world(seed, **kwargs)
            if getattr(world, "bag", None) or \
                    getattr(world, "caught_species", None):
                raise RuntimeError("off-switch world has catching fields set")
            worlds.append([seed, label, norm(world)])

    played = []
    for seed in PLAY_SEEDS:
        for gates in (False, True):
            world = worldgen.generate_world(seed, battle_gates=gates)
            played.append([seed, gates,
                           norm(strip_timing(play_world(world)))])

    battles = []
    for seed in BATTLE_SEEDS:
        scenario = gsb.make_scenario(seed)
        battle = gsb.build_battle(scenario)
        log = []
        for _ in range(200):
            if battle.outcome is not None:
                break
            choice = gsb.rule_choice(battle)
            if choice is None:
                break
            log.append([choice, battle.act(choice)])
        battle_log = {"seed": seed, "outcome": battle.outcome, "log": log}
        prompts = []
        stop = ""
        world = worldgen.generate_world(seed)
        worldgen.register(world)
        sim_runner = None
        try:
            sim_runner, game = gsb.open_runner(scenario, world)
            for _ in range(PROMPT_TURNS):
                turn = sim_runner.next_turn()
                if turn["kind"] != "executor":
                    break
                prompts.append(turn["prompt"])
                situation = game.state()["situation"]
                reply = gsb.scripted_reply(game, situation)
                sim_runner.apply_executor_reply(reply)
                if game.battle is None:
                    break
        except (SimEpisodeEnd, SimUnsupported, sim.Refused) as exc:
            stop = f"refused: {exc}"
        finally:
            if sim_runner is not None:
                sim_runner.close()
            worldgen.unregister(world)
        battles.append([seed, norm(battle_log), norm(prompts), stop])

    mon = sim.create_mon(16, 5, Rng(1))
    mon.hp -= 1
    foe = sim.make_wild(16, 5, Rng(2))
    probe = sim.WildBattle([mon], foe, {4: 1, 13: 1}, Rng(3))
    probe_choices = probe.choices()

    return {
        "worlds": worlds,
        "played": played,
        "battles": battles,
        "probe_choices": probe_choices,
    }


def run_worker(script: Path, root: Path, out: Path) -> dict:
    env = os.environ.copy()
    env.pop("POKELLMON_SIM_CATCH", None)
    env["PYTHONHASHSEED"] = "0"
    subprocess.run([sys.executable, str(script), "--worker", str(out),
                    "--root", str(root)], cwd=str(root), env=env, check=True)
    return json.loads(out.read_text())


def first_diff(a, b, path="") -> str:
    if type(a) is not type(b):
        return f"{path}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        if set(a) != set(b):
            return f"{path}: keys {sorted(set(a) ^ set(b))[:5]}"
        for key in sorted(a):
            diff = first_diff(a[key], b[key], f"{path}.{key}")
            if diff:
                return diff
        return ""
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for index, (left, right) in enumerate(zip(a, b)):
            diff = first_diff(left, right, f"{path}[{index}]")
            if diff:
                return diff
        return ""
    return "" if a == b else f"{path}: {a!r} != {b!r}"


def link_gitignored(root: Path, target: Path) -> None:
    for name in ("states", "scratch", ".venv", "rom", "roms"):
        source = root / name
        if source.exists() and not (target / name).exists():
            (target / name).symlink_to(source.resolve())


def make_base(root: Path) -> Path:
    parent = Path(tempfile.mkdtemp(prefix="pokellmon-base-"))
    worktree = parent / "wt"
    subprocess.run(["git", "worktree", "add", "--detach", str(worktree),
                    BASE_COMMIT], cwd=str(root), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    link_gitignored(root, worktree)
    return worktree


def remove_base(root: Path, worktree: Path) -> None:
    subprocess.run(["git", "worktree", "remove", "--force", str(worktree)],
                   cwd=str(root), stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    shutil.rmtree(worktree.parent, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", default="")
    parser.add_argument("--root", default="")
    parser.add_argument("--base", default="")
    args = parser.parse_args()
    if args.worker:
        root = Path(args.root) if args.root else Path(__file__).resolve().parents[1]
        data = worker(root)
        Path(args.worker).write_text(json.dumps(
            data, sort_keys=True, separators=(",", ":")))
        return 0

    root = Path(__file__).resolve().parents[1]
    script = Path(__file__).resolve()
    temp = Path(tempfile.mkdtemp(prefix="pokellmon-off-"))
    base_worktree = None
    try:
        if args.base:
            base_worktree = Path(args.base).resolve()
        else:
            base_worktree = make_base(root)
        current = run_worker(script, root, temp / "current.json")
        base = run_worker(script, base_worktree, temp / "base.json")
        ok = True
        sections = [
            ("worlds", "world JSON", len(current["worlds"])),
            ("played", "scripted play", len(current["played"])),
            ("battles", "battle logs and prompts", len(current["battles"])),
            ("probe_choices", "ball-in-bag choices", 1),
        ]
        for key, label, count in sections:
            same = current[key] == base[key]
            ok &= same
            detail = "identical" if same else first_diff(
                base[key], current[key], key)
            print(f"{'PASS' if same else 'FAIL'} {label}: {count} "
                  f"{'cases' if count != 1 else 'case'}, {detail}")
        has_ball = any(choice.startswith("item:POKE")
                       for choice in current["probe_choices"])
        print(f"{'PASS' if not has_ball else 'FAIL'} ball in bag offers "
              f"no ball choice when off")
        ok &= not has_ball
        print(f"{'PASS' if ok else 'FAIL'} sim_catch_off: "
              f"{'all sections identical to ' + BASE_COMMIT if ok else 'DIFFERS from ' + BASE_COMMIT}")
        return 0 if ok else 1
    finally:
        shutil.rmtree(temp, ignore_errors=True)
        if base_worktree is not None and not args.base:
            remove_base(root, base_worktree)


if __name__ == "__main__":
    raise SystemExit(main())
