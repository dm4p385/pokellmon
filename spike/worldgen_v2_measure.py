"""Old vs new world generation on 400 training worlds (worldgen_version 1 vs 2).

    .venv/bin/python spike/worldgen_v2_measure.py run [WORKERS]
    .venv/bin/python spike/worldgen_v2_measure.py report

Seeds 8000-8199, each with and without battle gates (as
``gen_sft_planner.world_setting``: gates on odd seeds), played by the oracle
planner (``sim.runner.WorldPlanner``) and the scripted executor, exactly as
``sim_play_check`` plays them, once per world version. ``rule_battle`` plays
the battles in both runs, so only the world differs. Every battle's start is
recorded (``whiteout_diagnosis.RecordedGame``: kind, party, enemy, outcome).

The report is the old-vs-new table: stop causes (whiteout, quest done, stuck,
refused), gym leader losses by the player's party size, whiteouts by battle
kind, and the mean wall time per episode, with paired bootstrap CIs for the
main rates.

Results are cached under ``states/wg_v2`` (git-ignored) as
``v<version>_<seed>_<gates>.json``; no eval seed is touched.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "src"))

import whiteout_diagnosis as wd  # noqa: E402

from pokellmon.sim.worldgen import generate_world  # noqa: E402

OUT = ROOT / "states" / "wg_v2"
SEEDS = (8000, 8199)
VERSIONS = (1, 2)
BOOTSTRAP = 10_000


SNAPSHOT_IN_BATTLE = "refused: a snapshot during a battle is not ported"


def stop_cause(stop: str) -> str:
    if stop == "quest done":
        return "quest done"
    if stop == "whiteout":
        return "whiteout"
    if stop == SNAPSHOT_IN_BATTLE:
        # Harness bookkeeping (final_ram_hash while a battle runs), counted
        # apart by sim_play_check too - not a mechanic refusal.
        return "snapshot in battle"
    if stop.startswith("stuck"):
        return "stuck"
    if stop.startswith("refused"):
        return "refused"
    return stop.split(" [")[0]


def play(seed: int, gates: bool, version: int) -> dict:
    from pokellmon.oracle import rule_battle
    from pokellmon.sim.battle import Refused
    from pokellmon.sim.game import SimUnsupported

    started = time.monotonic()
    try:
        world = generate_world(seed, battle_gates=gates,
                               worldgen_version=version)
        # The rule explicitly: RecordingPlanner's own fallback leaves the
        # battle player None, which the scripted executor then calls.
        result = wd.play_recorded(world, battle_player=rule_battle)
    except (SimUnsupported, Refused) as exc:
        result = {"stop": f"refused: {exc}", "records": []}
    except Exception as exc:  # noqa: BLE001 - one world's bug, recorded
        return {"seed": seed, "gates": gates, "version": version,
                "error": f"{type(exc).__name__}: {exc}"}
    result.update(seed=seed, gates=gates, version=version,
                  stop_cause=stop_cause(result["stop"]),
                  seconds=round(time.monotonic() - started, 2))
    return result


def job(seed: int, gates: bool, version: int) -> dict:
    path = OUT / f"v{version}_{seed}_{int(gates)}.json"
    if path.exists():
        row = json.loads(path.read_text())
        if "error" not in row:
            return row
    row = play(seed, gates, version)
    path.write_text(json.dumps(row))
    return row


def run(workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(seed, gates, version) for version in VERSIONS
            for gates in (False, True)
            for seed in range(SEEDS[0], SEEDS[1] + 1)]
    print(f"{len(jobs)} world plays, {workers} workers", flush=True)
    done = 0
    with cf.ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(job, *item): item for item in jobs}
        for future in cf.as_completed(futures):
            row = future.result()
            done += 1
            if done % 20 == 0 or "error" in row:
                print(f"[{done}/{len(jobs)}] v{row['version']} seed {row['seed']} "
                      f"gates {int(row['gates'])}: "
                      f"{row.get('stop', row.get('error'))} "
                      f"{row.get('seconds')} s", flush=True)


# -- report --------------------------------------------------------------------

def load() -> dict[int, dict[tuple[int, bool], dict]]:
    rows = {version: {} for version in VERSIONS}
    for path in sorted(OUT.glob("v*_*_*.json")):
        row = json.loads(path.read_text())
        if "error" in row:
            continue
        row["stop_cause"] = stop_cause(row["stop"])
        rows[row["version"]][(row["seed"], row["gates"])] = row
    return rows


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def paired_ci(rows: dict, a: int, b: int, pick) -> tuple[float, float, float, int]:
    """(mean difference a - b, 2.5%, 97.5%, n) over the worlds both versions
    played, 10,000 paired bootstrap resamples, seed 0."""
    shared = sorted(set(rows[a]) & set(rows[b]))
    diffs = [float(pick(rows[a][key])) - float(pick(rows[b][key]))
             for key in shared]
    n = len(diffs)
    if not n:
        return 0.0, 0.0, 0.0, 0
    rng = random.Random(0)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(BOOTSTRAP))
    return (sum(diffs) / n, means[int(0.025 * BOOTSTRAP)],
            means[int(0.975 * BOOTSTRAP) - 1], n)


def report() -> None:
    rows = load()
    if any(not rows[version] for version in VERSIONS):
        print("no results: run first")
        return
    print(f"WORLDS: seeds {SEEDS[0]}-{SEEDS[1]}, both gate settings, oracle "
          "planner + scripted executor, rule battle")
    causes = sorted({row["stop_cause"] for version in VERSIONS
                     for row in rows[version].values()})
    print(f"\n{'stop':32} {'v1':>10} {'v2':>10}   paired v2 - v1 (95% CI)")
    for cause in causes:
        n = len(rows[1])
        a = sum(row["stop_cause"] == cause for row in rows[1].values()) / n
        b = sum(row["stop_cause"] == cause for row in rows[2].values()) / n
        diff, low, high, shared = paired_ci(
            rows, 2, 1, lambda row: row["stop_cause"] == cause)
        print(f"{cause[:32]:32} {a:9.1%} {b:9.1%}   {diff:+.1%} "
              f"[{low:+.1%}, {high:+.1%}] n={shared}")
    print(f"\n{'seconds per episode':32} {'v1':>10} {'v2':>10}")
    for version in VERSIONS:
        values = [row["seconds"] for row in rows[version].values()]
        print(f"  version {version}: mean {mean(values):.2f} s over "
              f"{len(values)} worlds")
    diff, low, high, shared = paired_ci(rows, 2, 1, lambda row: row["seconds"])
    print(f"  paired v2 - v1: {diff:+.2f} s [{low:+.2f}, {high:+.2f}] "
          f"n={shared}")

    for version in VERSIONS:
        records = [record for row in rows[version].values()
                   for record in row["records"]]
        lost = [record for record in records if record["outcome"] == 2]
        kinds = Counter(wd.kind_of(record) for record in records)
        lost_kinds = Counter(wd.kind_of(record) for record in lost)
        print(f"\nBATTLES version {version}: {len(records)} played, "
              f"{len(lost)} lost ({len(lost) / len(records):.1%})")
        print("  whiteout battles by kind (of all of that kind):")
        for kind, count in lost_kinds.most_common():
            print(f"    {kind:12} {count:4}  {count / kinds[kind]:6.1%}  "
                  f"(all {kinds[kind]})")
        leader = [record for record in records
                  if wd.kind_of(record) == "gym leader"]
        by_size = Counter(len(record["party"]) for record in leader)
        won = Counter(len(record["party"]) for record in leader
                      if record["outcome"] != 2)
        print("  gym leader losses by party size:")
        for size in sorted(by_size):
            print(f"    party {size}: {by_size[size] - won[size]:3d} lost of "
                  f"{by_size[size]:3d} ({1 - won[size] / by_size[size]:6.1%})")


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    run_p = sub.add_parser("run")
    run_p.add_argument("workers", nargs="?", type=int, default=3)
    sub.add_parser("report")
    args = parser.parse_args()
    if args.command == "run":
        run(args.workers)
    else:
        report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
