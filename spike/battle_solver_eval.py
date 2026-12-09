"""Whole-battle validation of the battle solver (docs/eval-v3.md, E5).

300 held-out scenarios from the gen_sft_battle sampler (seeds 920000-920299;
seeds from 900000 are held out from training, so the sampler is called
directly, not gen_sft_battle.parse_seeds) are each played to the end by three
arms:

  rule   oracle.rule_battle (the harness's scripted move choice)
  heal   the heal rule (a potion at a third of HP or less, else the rule)
  solver the battle solver's best action at every menu decision

Every arm plays the scenario's own battle seed; the solver's actions are
chosen over N paired RNG offsets at each decision, the same offsets for every
action.  Metrics per battle: won, the fought-HP fraction (mons ever on the
field, final HP over HP at the start, capped at 1), items used and turns.
Means come with 95% percentile bootstrap CIs (10,000 resamples, seed 0) over
the scenarios, and paired differences against the rule.

The strategy split: at every solver decision where the solver's action
differs from the rule's, both actions are forced over 200 paired offsets and
the battle is finished with the rule; a scenario is split when the solver's
action wins at least 30 points more often than the rule's at some decision.

    .venv/bin/python spike/battle_solver_eval.py play [SEED_RANGE] [WORKERS]
    .venv/bin/python spike/battle_solver_eval.py report

Per-seed results are cached (git-ignored) under
states/eval/battle_solver/seeds/<seed>.json, so a rerun resumes.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from battle_solver import DEPTH, DRAWS, play_policy  # noqa: E402
from gen_sft_battle import make_scenario  # noqa: E402

from pokellmon.data import MOVES, SPECIES  # noqa: E402
from pokellmon.sim.worldgen import EVAL_SEEDS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "states" / "eval" / "battle_solver"
CACHE = OUT / "seeds"
SEED_RANGE = (920000, 920299)
ARMS = ("rule", "heal", "solver")
POLICY = {"rule": "greedy", "heal": "heal", "solver": "solver"}
SPLIT_DRAWS = 200       # the 200 paired offsets of the strategy split
SPLIT_GAP = 0.30        # "wins at least 30 points more often"
BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 0
BOOTSTRAP_LEVEL = 0.95


# -- one scenario ------------------------------------------------------------

def _split_rows(scenario: dict, record: list[dict]) -> list[dict]:
    """Force the solver's and the rule's action at each recorded decision
    over SPLIT_DRAWS paired offsets, finish with the rule, and keep the
    decisions where the two differ, with both win rates."""
    from eval_battle_sim import draw_outcome
    rows = []
    for row in record:
        if row["rule_choice"] is None or row["choice"] == row["rule_choice"]:
            continue
        taken = {}
        for raw in (row["choice"], row["rule_choice"]):
            draws = [draw_outcome(scenario, row["prefix"], raw, offset)
                     for offset in range(SPLIT_DRAWS)]
            errors = sum("error" in draw for draw in draws)
            taken[raw] = (sum(draw.get("outcome") in ("won", "caught")
                             for draw in draws), errors)
        solver_wins = taken[row["choice"]][0] / SPLIT_DRAWS
        rule_wins = taken[row["rule_choice"]][0] / SPLIT_DRAWS
        rows.append({"index": row["index"], "solver": row["action"],
                     "rule": row["rule"], "solver_wins": solver_wins,
                     "rule_wins": rule_wins,
                     "errors": taken[row["choice"]][1]
                     + taken[row["rule_choice"]][1]})
    return rows


def play_seed(seed: int, draws: int = DRAWS, depth: int = DEPTH) -> dict:
    """Play one scenario with every arm and measure its strategy split."""
    scenario = make_scenario(seed)
    result = {"seed": seed, "draws": draws, "depth": depth,
              "trainer": bool(scenario["trainer"]),
              "player": scenario["player"], "enemy": scenario["enemy"],
              "arms": {}}
    record: list[dict] = []
    result["arms"]["rule"] = play_policy(scenario, "greedy")
    result["arms"]["heal"] = play_policy(scenario, "heal")
    result["arms"]["solver"] = play_policy(scenario, "solver", draws=draws,
                                          depth=depth, record=record)
    rows = _split_rows(scenario, record)
    result["split"] = rows
    result["split_max"] = max((row["solver_wins"] - row["rule_wins"]
                               for row in rows), default=0.0)
    result["solver_vs_rule"] = result["split_max"] >= SPLIT_GAP
    return result


def code_id() -> str:
    """A short hash of everything that shapes a cached result (the solver,
    the simulator, the sampler, the split's draws and gap; not the report
    code), so a rerun after any change never mixes old and new rows."""
    import hashlib
    import inspect
    digest = hashlib.sha1()
    for name in ("spike/battle_solver.py", "spike/gen_sft_battle.py",
                 "src/pokellmon/sim/battle.py", "spike/eval_battle_sim.py"):
        digest.update((ROOT / name).read_bytes())
    for function in (play_seed, _split_rows):
        digest.update(inspect.getsource(function).encode())
    digest.update(f"split:{SPLIT_DRAWS}:{SPLIT_GAP}".encode())
    return digest.hexdigest()[:12]


def _cached(seed: int, draws: int, depth: int) -> dict | None:
    path = CACHE / f"{seed}.json"
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    if (row.get("code") == code_id() and row.get("draws") == draws
            and row.get("depth") == depth and "error" not in row):
        return row
    return None


def _job(seed: int, draws: int, depth: int) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{seed}.json"
    code = code_id()
    cached = _cached(seed, draws, depth)
    if cached is not None:
        return cached
    started = time.monotonic()
    try:
        result = play_seed(seed, draws, depth)
    except Exception:  # noqa: BLE001 - one battle's bug, recorded
        traceback.print_exc()
        return {"seed": seed, "error": traceback.format_exc()[-500:],
                "seconds": round(time.monotonic() - started, 1)}
    result["code"] = code
    result["seconds"] = round(time.monotonic() - started, 1)
    partial = path.with_suffix(".json.tmp")
    partial.write_text(json.dumps(result))
    partial.rename(path)
    return result


# -- the table ---------------------------------------------------------------

def parse_range(text: str | None) -> list[int]:
    if text is None:
        low, high = SEED_RANGE
        return list(range(low, high + 1))
    seeds = []
    for part in text.split(","):
        low, _, high = part.partition("-")
        seeds += list(range(int(low), int(high or low) + 1))
    outside = [seed for seed in seeds if seed not in EVAL_SEEDS]
    if outside:
        raise ValueError(f"seeds {outside[:5]} are not held-out eval seeds")
    return seeds


def load(seeds: list[int]) -> list[dict]:
    code = code_id()
    rows = []
    for seed in seeds:
        path = CACHE / f"{seed}.json"
        if not path.exists():
            continue
        row = json.loads(path.read_text())
        if row.get("code") != code or "error" in row:
            continue
        rows.append(row)
    return rows


def percentile(sorted_values: list[float], q: float) -> float:
    return sorted_values[int(q * (len(sorted_values) - 1))]


def bootstrap(values: list[float], diffs: list[float]) -> dict:
    """Mean and 95% percentile CI of ``values`` and of the paired ``diffs``
    (10,000 resamples, seed 0)."""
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


def ratio_bootstrap(items: list[int], wins: list[int]) -> dict:
    """Total items over total wins, with a percentile bootstrap CI."""
    n = len(items)
    rng = random.Random(BOOTSTRAP_SEED)
    values = []
    for _ in range(BOOTSTRAP):
        index = [rng.randrange(n) for _ in range(n)]
        used = sum(map(items.__getitem__, index))
        won = sum(map(wins.__getitem__, index))
        values.append(used / won if won else math.nan)
    values = sorted(v for v in values if not math.isnan(v))
    if not values:
        return {"ratio": math.nan, "lo": math.nan, "hi": math.nan}
    total_wins = sum(wins)
    tail = (1 - BOOTSTRAP_LEVEL) / 2
    return {"ratio": sum(items) / total_wins if total_wins else math.nan,
            "lo": percentile(values, tail), "hi": percentile(values,
                                                             1 - tail)}


def report(seeds: list[int]) -> None:
    rows = [row for row in load(seeds) if "arms" in row and "error" not in row]
    dropped = len(seeds) - len(rows)
    if not rows:
        print("WHOLE BATTLES: no results")
        return
    print(f"WHOLE BATTLES: {len(rows)} scenarios ({dropped} missing/errored), "
          f"seeds {seeds[0]}-{seeds[-1]}, solver {rows[0]['draws']} draws, "
          f"depth {rows[0]['depth']}, {SPLIT_DRAWS} draws for the split")
    rule = [row["arms"]["rule"] for row in rows]
    print(f"\n{'arm':8} {'wins':>5} {'win rate':>9} {'95% CI':>18} "
          f"{'vs rule':>8} {'95% CI':>18}")
    for arm in ARMS:
        won = [float(row["arms"][arm]["won"]) for row in rows]
        base = [float(row["won"]) for row in rule]
        result = bootstrap(won, [a - b for a, b in zip(won, base)])
        print(f"{arm:8} {sum(won):5.0f} {result['mean']:9.1%} "
              f"[{result['lo']:7.1%}, {result['hi']:7.1%}] "
              f"{result['diff']:+8.1%} "
              f"[{result['diff_lo']:+7.1%}, {result['diff_hi']:+7.1%}]")
    print(f"\n{'arm':8} {'fought-HP':>10} {'95% CI':>18} {'items/win':>10} "
          f"{'95% CI':>14} {'turns':>7} {'95% CI':>18}")
    for arm in ARMS:
        values = [row["arms"][arm] for row in rows]
        hp = bootstrap([a["fought_hp"] for a in values],
                       [a["fought_hp"] - r["fought_hp"]
                        for a, r in zip(values, rule)])
        turns = bootstrap([float(a["turns"]) for a in values],
                          [a["turns"] - r["turns"] for a, r in zip(values, rule)])
        ratio = ratio_bootstrap([a["items"] for a in values],
                                [int(a["won"]) for a in values])
        print(f"{arm:8} {hp['mean']:10.2f} "
              f"[{hp['lo']:7.2f}, {hp['hi']:7.2f}] "
              f"{ratio['ratio']:10.1f} "
              f"[{ratio['lo']:4.1f},{ratio['hi']:5.1f}] "
              f"{turns['mean']:7.1f} "
              f"[{turns['lo']:7.1f}, {turns['hi']:7.1f}]")

    print("\npaired differences against the rule (mean [95% CI]):")
    for arm in ("heal", "solver"):
        values = [row["arms"][arm] for row in rows]
        parts = []
        for name, field in (("wins", "won"), ("HP", "fought_hp"),
                            ("items", "items"), ("turns", "turns")):
            pair = [(float(a[field]) - float(r[field])) for a, r in
                    zip(values, rule)]
            result = bootstrap(pair, [0.0] * len(pair))
            parts.append(f"{name} {result['mean']:+.3f} "
                         f"[{result['lo']:+.3f}, {result['hi']:+.3f}]")
        print(f"  {arm:6} " + "; ".join(parts))

    split = [row for row in rows if row.get("solver_vs_rule")]
    print(f"\nSTRATEGY SPLIT: {len(split)} of {len(rows)} scenarios where the "
          f"solver wins >= {SPLIT_GAP:.0%} more often than the rule at some "
          f"decision ({SPLIT_DRAWS} paired draws)")
    for row in split[:3]:
        best = max(row["split"],
                   key=lambda r: r["solver_wins"] - r["rule_wins"])
        print(f"  seed {row['seed']}: {describe(row['player'][0])} vs "
              f"{describe(row['enemy'][0])}; decision {best['index']}: "
              f"{best['solver']} {best['solver_wins']:.0%} vs "
              f"{best['rule']} {best['rule_wins']:.0%}")
    verdict = []
    for arm in ("heal", "solver"):
        won = [float(row["arms"][arm]["won"]) for row in rows]
        base = [float(row["arms"]["rule"]["won"]) for row in rows]
        result = bootstrap(won, [a - b for a, b in zip(won, base)])
        separated = result["diff_lo"] > 0 or result["diff_hi"] < 0
        verdict.append(f"{arm} {result['diff']:+.1%} "
                       f"[{result['diff_lo']:+.1%}, "
                       f"{result['diff_hi']:+.1%}] "
                       f"{'separated' if separated else 'not separated'}")
    print("\nACCEPTANCE (win-rate paired difference vs the rule): "
          + "; ".join(verdict))


def describe(spec: dict) -> str:
    species = SPECIES[spec["species"]]["name"]
    moves = "/".join(MOVES[move]["name"] for move in spec["moves"])
    return f"{species} L{spec['level']} ({moves}) HP{spec['hp']}"


# -- command -----------------------------------------------------------------

def play(seeds: list[int], workers: int, draws: int, depth: int) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [seed for seed in seeds if _cached(seed, draws, depth) is None]
    print(f"{len(seeds) - len(todo)} cached, {len(todo)} to play, {workers} "
          f"workers, {draws} draws, depth {depth}", flush=True)
    if todo:
        with cf.ProcessPoolExecutor(workers) as pool:
            futures = {pool.submit(_job, seed, draws, depth): seed
                       for seed in todo}
            for done, future in enumerate(cf.as_completed(futures), 1):
                result = future.result()
                print(f"[{done}/{len(todo)}] seed {futures[future]}: "
                      f"{result.get('seconds')} s "
                      f"split={result.get('solver_vs_rule')}", flush=True)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "play":
        play(parse_range(sys.argv[2] if len(sys.argv) > 2 else None),
             int(sys.argv[3]) if len(sys.argv) > 3 else 4,
             int(sys.argv[4]) if len(sys.argv) > 4 else DRAWS,
             int(sys.argv[5]) if len(sys.argv) > 5 else DEPTH)
    else:
        report(parse_range(sys.argv[2] if len(sys.argv) > 2 else None))
