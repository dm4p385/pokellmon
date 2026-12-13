"""Track B: how much adaptive draws save and whether the label agrees.

For every sampled stored decision this solves it once at its full draw count
(the reference label), then replays the stopping rule of
``battle_solver._can_stop`` over the prefixes of the very same draws: the
draws are paired offsets in a fixed order, so a prefix is exactly what an
adaptive run would have collected. No battle is replayed.

Reported per batch size: the mean share of draws run (the speedup), and the
agreement of the prefix's ``judge`` with the full one (best action, wrong
actions, informative), plus agreement of ``solver_verdict``'s label split by
the full label's kind (fight / switch / item / run).

    .venv/bin/python spike/battle_solver_adaptive_study.py --per-pool 10
    .venv/bin/python spike/battle_solver_adaptive_study.py \
        --per-pool 3 --draws 50 --cache scratch/adaptive-dev.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from battle_solver import _can_stop, is_win, judge, solve_state  # noqa: E402
from battle_solver_identity_check import _decisions  # noqa: E402
from gen_sft_battle import make_scenario, solver_verdict  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _solve(entry: dict) -> dict:
    scenario = make_scenario(entry["seed"])
    started = time.perf_counter()
    result = solve_state(scenario, entry["prefix"], draws=entry["draws"],
                         depth=entry["depth"])
    return {"key": entry["key"], "seconds": time.perf_counter() - started,
            "result": result}


def _cache_rows(path: Path) -> dict:
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # a torn last line from a killed run
            rows[row["key"]] = row
    return rows


def _stop_at(taken: dict, total: int, batch: int, min_draws: int) -> int:
    for done in range(batch, total, batch):
        if _can_stop(taken, total, done, min_draws):
            return done
    return total


def _stat_stop_at(taken: dict, total: int, batch: int, min_draws: int,
                  alpha: float = 0.05) -> int:
    """The same stopping question under a Hoeffding bound instead of the
    worst case: the prefix estimates the mean paired win difference, and a
    lower confidence bound on the remaining draws must keep the leader ahead.

    For the leader b against a rival c, d = wins_b - wins_c over n draws is
    the prefix sum of x = 1[b won] - 1[c won] in [-1, 1].  With the prefix
    mean mu = d / n:
      mu >= mu - sqrt(log(1/d1) / 2n)                       (Hoeffding, d1)
      sum of R remaining >= R * mu_low - sqrt(R log(1/d2) / 2)  (Hoeffding, d2)
    so the final difference is above d + R mu_low - sqrt(R log(1/d2) / 2).
    d1 and d2 are Bonferroni shares over looks and rivals.  It is a heuristic
    guarantee (it treats the paired offsets as iid draws, as the sign tests
    do); the worst-case rule needs no such assumption.
    """
    looks = max(1, total // batch)
    rivals = max(1, len(taken) - 1)
    share = alpha / (2 * looks * rivals)
    log_term = math.log(1 / share)
    for done in range(batch, total, batch):
        if done < min_draws:
            continue
        remaining = total - done
        wins = {name: sum(is_win(draw) for draw in rows[:done])
                for name, rows in taken.items()}
        leader = max(wins.values())
        if sum(1 for value in wins.values() if value == leader) > 1:
            continue
        best = max(wins, key=wins.get)
        ok = True
        for name, value in wins.items():
            if name == best:
                continue
            difference = wins[best] - value
            mean = difference / done
            mu_low = mean - math.sqrt(log_term / (2 * done))
            bound = (difference + remaining * mu_low
                     - math.sqrt(remaining * log_term / 2))
            if bound <= 0:
                ok = False
                break
        if ok:
            return done
    return total


def _kind(action: str | None) -> str:
    return (action or "").split(":")[0] or "none"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-pool", type=int, default=10)
    parser.add_argument("--pools", nargs="+",
                        default=["battle_solver", "battle_solver_hard",
                                 "battle_solver_v4", "battle_solver_v5"])
    parser.add_argument("--draws", type=int, default=None,
                        help="override the stored draw count (default: stored)")
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--batches", type=int, nargs="+", default=[10, 25, 50])
    parser.add_argument("--rules", nargs="+", default=["bound", "stat"])
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--min-draws", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2,
                        help="solve processes (keep at most 2 while other "
                             "runs share the machine)")
    parser.add_argument("--cache", default=None)
    parser.add_argument("--states", default=str(ROOT / "states" / "sft"))
    args = parser.parse_args(argv)

    entries = _decisions(args.pools, args.per_pool, args.draws, args.depth,
                         Path(args.states))
    for entry in entries:
        entry["key"] = f"{entry['pool']}/{entry['file']}#{entry['index']}"
    cache = Path(args.cache) if args.cache else None
    rows = _cache_rows(cache) if cache else {}
    todo = [entry for entry in entries if entry["key"] not in rows]
    print(f"{len(entries)} decisions, {len(todo)} to solve "
          f"({args.workers} processes)", flush=True)
    if todo:
        with cf.ProcessPoolExecutor(max(1, min(args.workers, len(todo)))) as pool:
            futures = {pool.submit(_solve, entry): entry for entry in todo}
            handle = cache.open("a") if cache else None
            for index, future in enumerate(cf.as_completed(futures), 1):
                row = future.result()
                rows[row["key"]] = row
                if handle is not None:
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
                print(f"  {index}/{len(todo)} {row['key']} {row['seconds']:.1f} s",
                      flush=True)
            if handle is not None:
                handle.close()

    usable = [entry for entry in entries if "best" in rows[entry["key"]]["result"]]
    print(f"{len(usable)}/{len(entries)} decisions solved with a label",
          flush=True)
    for rule in args.rules:
        for batch in args.batches:
            shares = []
            best_agree = wrong_agree = info_agree = 0
            kinds: Counter = Counter()
            kind_agree: Counter = Counter()
            stored_agree = stored_n = 0
            for entry in usable:
                result = rows[entry["key"]]["result"]
                actions = result["actions"]
                taken = result["draws_by_action"]
                total = len(taken[actions[0]])
                if rule == "bound":
                    stopped = _stop_at(taken, total, batch, args.min_draws)
                else:
                    stopped = _stat_stop_at(taken, total, batch, args.min_draws,
                                            args.alpha)
                shares.append(stopped / total)
                partial = judge(actions, {name: draws[:stopped]
                                          for name, draws in taken.items()})
                best_agree += partial["best"] == result["best"]
                wrong_agree += set(partial["wrong"]) == set(result["wrong"])
                info_agree += partial["informative"] == result["informative"]
                wild = not entry.get("trainer", False)
                full_verdict = solver_verdict(actions, taken, wild=wild,
                                              run_labels=True)
                part_verdict = solver_verdict(
                    actions, {name: draws[:stopped]
                              for name, draws in taken.items()},
                    wild=wild, run_labels=True)
                kind = _kind(full_verdict["best"])
                kinds[kind] += 1
                kind_agree[kind] += part_verdict["best"] == full_verdict["best"]
                if entry.get("best") is not None:
                    stored_n += 1
                    stored_agree += full_verdict["best"] == entry["best"]
            count = len(usable)
            print(f"{rule} batch {batch}: draws run {sum(shares) / count:.3f} "
                  f"(speedup {count / sum(shares):.2f}x)  "
                  f"best {best_agree}/{count}  wrong-set {wrong_agree}/{count}  "
                  f"informative {info_agree}/{count}", flush=True)
            print("  verdict agreement by full label kind: "
                  + ", ".join(f"{kind} {kind_agree[kind]}/{kinds[kind]}"
                              for kind in sorted(kinds)), flush=True)
            print(f"  full verdict vs stored label: {stored_agree}/{stored_n}",
                  flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
