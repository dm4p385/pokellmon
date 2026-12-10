"""Which SFT mix rows the target fixes change (RunConfig.target_fixes).

For every world behind a planner or executor row of the mix, the world is
replayed twice, with the fixes off and on, and the row's prompt is compared
byte for byte with the prompt the replay shows at the same decision:

    same          the fixed harness shows exactly this prompt: keep the row
    changed       the old harness reproduces the row, the fixed one does not:
                  the row needs a new prompt (and a re-checked label)
    unreproduced  the old harness does not reproduce the row either (another
                  cause, for example the battle solver's wall-clock cap), so
                  the replay cannot judge it

Executor worlds are played by the quest oracle and the scripted executor
(as gen_sft_executor did; no teacher call); planner worlds feed the recorded
SubQ replies back (planner_key_audit.Replay). Each row also gets the text
invariants a generator should have refused: its TARGET missing from its own
CHECKLIST, or a stale-area "unknown label" error in its history.

    .venv/bin/python spike/data_regen_count.py [MIX] [WORKERS]

Writes MIX/regen_count.jsonl (one line per row) and prints the counts.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

MIX = ROOT / "states/sft/mix/v2"
SFT = ROOT / "states/sft"
STALE = re.compile(r'go_to\("(E[NSEW])"\) -> error: unknown label')


def mix_rows(mix: Path) -> list[dict]:
    meta = [json.loads(line) for line in (mix / "meta.jsonl").open()]
    texts = [json.loads(line) for split in ("train", "val")
             for line in (mix / f"{split}.jsonl").open()]
    assert len(meta) == len(texts), "meta and rows differ in length"
    rows = []
    for info, text in zip(meta, texts):
        info = dict(info)
        info["prompt"] = text["messages"][0]["content"]
        rows.append(info)
    return rows


def invariants(row: dict) -> list[str]:
    prompt = row["prompt"]
    broken = []
    target = re.search(r"TARGET: (\S+) ·", prompt)
    if "== CHECKLIST ==" in prompt and target:
        checklist = prompt.split("== CHECKLIST ==")[1].split("\n==")[0]
        labels = set(re.findall(r"^\s*([A-Z][A-Z0-9]*)\b", checklist, re.M))
        if target.group(1).startswith("E") and target.group(1) not in labels:
            broken.append("target not on its checklist")
    if STALE.search(prompt):
        broken.append("stale-area error in history")
    return broken


# -- executor worlds -----------------------------------------------------------

def executor_world(origin: str, seed: int) -> dict:
    """The world line of an executor source, with how it was played."""
    folder = SFT / origin / "prompts"
    lines = (folder / f"{seed}.jsonl").read_text().splitlines()
    world = json.loads(lines[-1])
    return world


def play_executor(seed: int, version: int, first_stage: bool, battle: str,
                  fixes: bool, last_step: int) -> dict[int, str]:
    """step -> executor prompt, oracle planner and scripted executor."""
    os.environ["POKELLMON_TARGET_FIXES"] = "1" if fixes else "0"
    import eval_executor as base
    from pokellmon.oracle import rule_battle
    from pokellmon.sim.game import SimGame, SimEpisodeEnd, SimUnsupported
    from pokellmon.sim.battle import Refused
    from pokellmon.sim.rng import Rng
    from pokellmon.sim.runner import SimRunner, sim_config
    from pokellmon.sim.worldgen import generate_world, register, unregister
    world = generate_world(seed, battle_gates=base.world_setting(seed),
                           first_stage_starter=first_stage,
                           worldgen_version=version)
    register(world)
    try:
        game = SimGame(world, Rng(world.seed))
        policy = base.CollectingPlanner(game)
        if battle == "solver_fast":
            import gen_sft_executor as sft
            policy.battle_player = sft.default_battle_player()
        else:
            policy.battle_player = rule_battle
        sim = SimRunner(game, policy=policy, config=sim_config(last_step + 1))
        sim.start()
        try:
            sim.harness.run()
        except (StopIteration, SimEpisodeEnd, SimUnsupported, Refused):
            pass
        except Exception as exc:  # noqa: BLE001 - e.g. SnapshotInBattle
            if type(exc).__name__ != "SnapshotInBattle":
                raise
        return {turn["step"]: turn["prompt"] for turn in policy.turns}
    finally:
        unregister(world)


def executor_job(origin: str, seed: int, rows: list[dict]) -> list[dict]:
    world = executor_world(origin, seed)
    version = world.get("worldgen_version", 1)
    battle = world.get("battle_player", "rule_battle")
    last = max(row["step"] for row in rows)
    # Lines written before the first-stage starter pool lack the flag; try
    # the pool that reproduces the old run.
    off = on = None
    for first_stage in (True, False):
        off = play_executor(seed, version, first_stage, battle, False, last)
        if any(off.get(row["step"]) == row["prompt"] for row in rows):
            break
    on = play_executor(seed, version, first_stage, battle, True, last)
    return [verdict(row, off.get(row["step"]), on.get(row["step"]))
            for row in rows]


# -- planner worlds ------------------------------------------------------------

def planner_job(origin: str, seed: int, rows: list[dict]) -> list[dict]:
    import planner_key_audit as audit
    entry = audit.load_worlds(SFT / origin / "worlds")[seed]
    seen = {}
    for fixes in (False, True):
        os.environ["POKELLMON_TARGET_FIXES"] = "1" if fixes else "0"
        replay = audit.Replay(seed, entry)
        prompts: dict[int, str] = {}
        original = audit.Replay.prompt_seen

        def prompt_seen(self, prompt, record, prompts=prompts):
            prompts.setdefault(record["step"], prompt)
            return original(self, prompt, record)
        replay.prompt_seen = prompt_seen.__get__(replay)
        try:
            replay.run()
        except Exception:  # noqa: BLE001 - a diverged replay ends early
            pass
        finally:
            replay.cleanup()
        seen[fixes] = prompts
    return [verdict(row, seen[False].get(row["step"]),
                    seen[True].get(row["step"])) for row in rows]


def verdict(row: dict, off: str | None, on: str | None) -> dict:
    if off != row["prompt"]:
        status = "unreproduced"
    elif on == row["prompt"]:
        status = "same"
    else:
        status = "changed"
    return {"source": row["source"], "origin": row["origin"],
            "seed": row["seed"], "step": row["step"], "split": row["split"],
            "status": status, "invariants": invariants(row)}


def main() -> int:
    mix = Path(sys.argv[1]) if len(sys.argv) > 1 else MIX
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    rows = mix_rows(mix)
    worlds: dict[tuple, list[dict]] = defaultdict(list)
    results = []
    for row in rows:
        if row["source"] in ("executor", "planner"):
            worlds[(row["source"], row["origin"], row["seed"])].append(row)
        else:
            results.append({"source": row["source"], "origin": row["origin"],
                            "seed": row["seed"], "step": row.get("step"),
                            "split": row["split"], "status": "not affected",
                            "invariants": []})
    print(f"{len(rows)} rows, {len(worlds)} worlds to replay twice, "
          f"{workers} workers", flush=True)
    done = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(executor_job if source == "executor"
                               else planner_job, origin, seed, part):
                   (source, origin, seed, part)
                   for (source, origin, seed), part in worlds.items()}
        for future in as_completed(futures):
            source, origin, seed, part = futures[future]
            try:
                results += future.result()
            except Exception as exc:  # noqa: BLE001 - counted, not fatal
                results += [dict(verdict(row, None, None),
                                 status=f"error: {type(exc).__name__}")
                            for row in part]
            done += 1
            if done % 100 == 0:
                print(f"{done}/{len(worlds)} worlds", flush=True)
    with (mix / "regen_count.jsonl").open("w") as handle:
        for result in results:
            handle.write(json.dumps(result) + "\n")
    table = Counter((r["source"], r["status"]) for r in results)
    print("\nrows by source and status:")
    for source in ("planner", "executor", "battle"):
        part = {status: n for (s, status), n in table.items() if s == source}
        print(f"  {source:9s} {sum(part.values()):5d}  {part}")
    broken = Counter((r["source"], name) for r in results
                     for name in r["invariants"])
    print("invariants broken:", dict(broken))
    return 0


if __name__ == "__main__":
    sys.exit(main())
