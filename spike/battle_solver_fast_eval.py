"""Whole-battle comparison of the battle solver's settings (docs/eval-v3.md E5).

The same held-out battles ``battle_solver_eval.py`` uses (the gen_sft_battle
sampler, seeds 920000-920299) played to the end by:

  rule     oracle.rule_battle
  heal     the heal rule (a potion at a third of HP or less, else the rule)
  <name>   the solver at one named setting: ``fast25d1`` (25 paired draws,
           depth 1), ``fast50d1``, ``fast20d2``, ``full`` (DRAWS=100, DEPTH=2)

Every arm plays the scenario's own battle seed; the solver's actions are chosen
over N paired RNG offsets at each decision.  Metrics per battle: won, the
fought-HP fraction, items used and turns.  Win rates come with 95% percentile
bootstrap CIs (10,000 resamples, seed 0) over the scenarios and paired
differences against the rule.  Seconds per solver decision are recorded per
call (mean, p95, max) and per battle (max).

    .venv/bin/python spike/battle_solver_fast_eval.py play [CONFIGS] [SEEDS] [WORKERS]
    .venv/bin/python spike/battle_solver_fast_eval.py report

Per-seed results are cached (git-ignored) under
states/eval/battle_solver_fast/<config>/<seed>.json, so a rerun resumes and a
config never overwrites another's rows.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import random
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "src"))

from gen_sft_battle import make_scenario  # noqa: E402

OUT = ROOT / "states" / "eval" / "battle_solver_fast"
SEED_RANGE = (920000, 920299)
# name -> solver settings, or None for a fixed policy arm
_GREEDY_HEAL = ("greedy", "heal")
CONFIGS = {
    "rule": None,
    "heal": None,
    "fast10d1p2": {"draws": 10, "depth": 1, "policies": _GREEDY_HEAL},
    "fast25d1p4": {"draws": 25, "depth": 1},
    "fast50d1p4": {"draws": 50, "depth": 1},
    "fast20d2p4": {"draws": 20, "depth": 2},
    "full": {"draws": 100, "depth": 2},
}
POLICY = {"rule": "greedy", "heal": "heal"}
BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 0
BOOTSTRAP_LEVEL = 0.95


def code_id(config: str) -> str:
    digest = hashlib.sha1()
    for name in ("spike/battle_solver.py", "spike/gen_sft_battle.py",
                 "spike/battle_solver_fast_eval.py",
                 "src/pokellmon/sim/battle.py", "src/pokellmon/sim/game.py",
                 "src/pokellmon/sim/battle_start.py"):
        digest.update((ROOT / name).read_bytes())
    digest.update(json.dumps(CONFIGS[config], default=str).encode())
    return digest.hexdigest()[:12]


def play_one(seed: int, config: str) -> dict:
    import battle_solver as bs
    scenario = make_scenario(seed)
    row = {"seed": seed, "config": config, "trainer": bool(scenario["trainer"]),
           "player": scenario["player"], "enemy": scenario["enemy"]}
    settings = CONFIGS[config]
    if settings is None:
        row["arm"] = bs.play_policy(scenario, POLICY[config])
        row["times"] = []
        return row
    draws, depth = settings["draws"], settings["depth"]
    policies = tuple(settings.get("policies", bs.PORTFOLIO))
    times: list[float] = []
    real = bs.solve_state

    def timed(*args, **kwargs):
        started = time.monotonic()
        try:
            return real(*args, **kwargs)
        finally:
            times.append(time.monotonic() - started)

    bs.solve_state = timed
    try:
        row["arm"] = bs.play_policy(scenario, "solver", draws=draws,
                                    depth=depth, policies=policies)
    finally:
        bs.solve_state = real
    row["times"] = times
    row["draws"], row["depth"] = draws, depth
    row["policies"] = list(policies)
    return row


def _job(seed: int, config: str, force: bool = False) -> dict:
    folder = OUT / config
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{seed}.json"
    code = code_id(config)
    if path.exists() and not force:
        row = json.loads(path.read_text())
        if row.get("code") == code and "error" not in row:
            return row
    started = time.monotonic()
    try:
        row = play_one(seed, config)
    except Exception:  # noqa: BLE001 - one battle's bug, recorded
        return {"seed": seed, "config": config,
                "error": traceback.format_exc()[-500:]}
    row["code"] = code
    row["seconds"] = round(time.monotonic() - started, 1)
    partial = path.with_suffix(".json.tmp")
    partial.write_text(json.dumps(row))
    partial.rename(path)
    return row


def parse_configs(text: str | None) -> list[str]:
    if text is None:
        return [name for name in CONFIGS if CONFIGS[name] is not None]
    names = text.split(",")
    unknown = [name for name in names if name not in CONFIGS]
    if unknown:
        raise SystemExit(f"unknown configs {unknown}: {', '.join(CONFIGS)}")
    return names


def parse_seeds(text: str | None) -> list[int]:
    if text is None:
        return list(range(SEED_RANGE[0], SEED_RANGE[1] + 1))
    seeds = []
    for part in text.split(","):
        low, _, high = part.partition("-")
        seeds += list(range(int(low), int(high or low) + 1))
    return seeds


def play(configs: list[str], seeds: list[int], workers: int) -> None:
    for config in configs:
        todo = [seed for seed in seeds
                if not (OUT / config / f"{seed}.json").exists()
                or json.loads((OUT / config / f"{seed}.json").read_text()).get(
                    "code") != code_id(config)]
        print(f"{config}: {len(seeds) - len(todo)} cached, {len(todo)} to play, "
              f"{workers} workers", flush=True)
        with cf.ProcessPoolExecutor(workers) as pool:
            futures = {pool.submit(_job, seed, config): seed for seed in todo}
            for done, future in enumerate(cf.as_completed(futures), 1):
                result = future.result()
                print(f"  [{done}/{len(todo)}] {config} seed "
                      f"{futures[future]}: {result.get('seconds')} s "
                      f"won={result.get('arm', {}).get('won')} "
                      f"decisions={result.get('arm', {}).get('decisions')}",
                      flush=True)


# -- report --------------------------------------------------------------------

def percentile(sorted_values: list[float], q: float) -> float:
    return sorted_values[int(q * (len(sorted_values) - 1))]


def bootstrap(values: list[float], diffs: list[float]) -> dict:
    n = len(values)
    rng = random.Random(BOOTSTRAP_SEED)
    means, diff_means = [], []
    for _ in range(BOOTSTRAP):
        index = [rng.randrange(n) for _ in range(n)]
        means.append(sum(map(values.__getitem__, index)) / n)
        diff_means.append(sum(map(diffs.__getitem__, index)) / n)
    means.sort()
    diff_means.sort()
    tail = (1 - BOOTSTRAP_LEVEL) / 2
    return {"n": n, "mean": sum(values) / n,
            "lo": percentile(means, tail), "hi": percentile(means, 1 - tail),
            "diff": sum(diffs) / n,
            "diff_lo": percentile(diff_means, tail),
            "diff_hi": percentile(diff_means, 1 - tail)}


def load(config: str) -> dict[int, dict]:
    rows = {}
    for path in sorted((OUT / config).glob("*.json")):
        row = json.loads(path.read_text())
        if row.get("code") == code_id(config) and "error" not in row \
                and "arm" in row:
            rows[row["seed"]] = row
    return rows


def report() -> None:
    loaded = {config: load(config) for config in CONFIGS}
    names = [name for name, rows in loaded.items() if rows]
    if not names:
        print("no results: run play first")
        return
    base_rows = loaded.get("rule") or {}
    seeds = sorted(set(base_rows) & set.intersection(
        *[set(rows) for rows in loaded.values()])) if base_rows else []
    if not seeds:
        print("no seed shared by every arm")
        return
    print(f"WHOLE BATTLES: {len(seeds)} scenarios shared by every arm, "
          f"seeds {seeds[0]}-{seeds[-1]}, 95% bootstrap CIs (10,000, seed 0)")
    print(f"\n{'arm':10} {'wins':>5} {'win rate':>9} {'95% CI':>18} "
          f"{'vs rule':>8} {'95% CI':>18}")
    rule_wins = [float(loaded["rule"][seed]["arm"]["won"]) for seed in seeds]
    for name in names:
        won = [float(loaded[name][seed]["arm"]["won"]) for seed in seeds]
        result = bootstrap(won, [a - b for a, b in zip(won, rule_wins)])
        print(f"{name:10} {sum(won):5.0f} {result['mean']:9.1%} "
              f"[{result['lo']:7.1%}, {result['hi']:7.1%}] "
              f"{result['diff']:+8.1%} "
              f"[{result['diff_lo']:+7.1%}, {result['diff_hi']:+7.1%}]")
    print(f"\n{'arm':10} {'s/decision':>10} {'p95':>7} {'max':>7} "
          f"{'decisions':>9} {'max s/battle':>12} {'battles':>7}")
    for name in names:
        times = [t for seed in seeds for t in loaded[name][seed].get("times", [])]
        per_battle = [sum(loaded[name][seed].get("times", [])) for seed in seeds]
        ordered = sorted(times)
        print(f"{name:10} "
              f"{(sum(times) / len(times) if times else 0):10.3f} "
              f"{(percentile(ordered, 0.95) if times else 0):7.3f} "
              f"{(ordered[-1] if times else 0):7.3f} "
              f"{len(times):9} {max(per_battle, default=0):12.1f} "
              f"{sum(bool(loaded[name][seed].get('times')) for seed in seeds):7}")


def main() -> int:
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "play":
        play(parse_configs(sys.argv[2] if len(sys.argv) > 2 else None),
             parse_seeds(sys.argv[3] if len(sys.argv) > 3 else None),
             int(sys.argv[4] if len(sys.argv) > 4 else 3))
    else:
        report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
