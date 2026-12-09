"""Replay a sample of battle timelines and report whether each verified.

    .venv/bin/python -m explorer.verify_battle_sample [--n 20] [--seed 0] [--fresh]

For every arm of e5 (random, rule, heal, solver where precomputed, qwen) it
replays ``n`` randomly chosen seeds (always including a duplicate-row seed and a
refusal when the arm has any) through the adapter, and does the same for ``n``
scenarios of each SFT set. A timeline passes when ``verified.ok`` is true: the
replayed aggregate equals the recorded one (E5), or every stored prompt is
byte-identical and the offered actions / battle prefix match (SFT). Exit code 1
on any failure.
"""
from __future__ import annotations

import argparse
import random
import sys
import time

from . import cache, paths  # noqa: F401
from .adapters.battle import adapters


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fresh", action="store_true", help="ignore and do not write the timeline cache: replay every pick")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    if args.fresh:
        cache.cached = lambda parts, build, refresh=False: build()
    failures = 0
    for adapter in adapters():
        if adapter.sid == "e5h":
            continue
        data = adapter.data() if hasattr(adapter, "data") else None
        if adapter.sid == "e5":
            seeds = sorted(data["by_seed"])
            for arm in adapter.arms_present():
                pool = [s for s in seeds if arm in ("random", "rule", "heal", "solver") or s in data["models"].get(arm, {})]
                if arm == "solver":
                    pool = [s for s in pool if s in adapter.solver_arm.get()]
                special = []
                if arm in data["models"]:
                    special += [s for s in pool if len(data["battles"][arm][s]) > 1][:1]
                    special += [s for s in pool if data["models"][arm][s].get("error")][:1]
                pick = list(dict.fromkeys(special + rng.sample(pool, min(args.n - len(special), len(pool)))))
                started = time.monotonic()
                bad, sha = [], [0, 0]
                for seed in pick:
                    t = adapter.timeline(str(seed), arm)
                    if not t["verified"]["ok"]:
                        bad.append((seed, [c for c in t["verified"]["checks"] if not c["ok"]]))
                print(f"e5/{arm:7} {len(pick) - len(bad):3}/{len(pick):3} verified "
                      f"({time.monotonic() - started:.1f} s; pool {len(pool)})" + ("" if not bad else f"  FAIL {bad[:2]}"))
                failures += len(bad)
        else:
            seeds = sorted(data["cases"])
            pick = rng.sample(seeds, min(args.n, len(seeds)))
            bad = []
            started = time.monotonic()
            for seed in pick:
                t = adapter.timeline(str(seed), "label")
                if not t["verified"]["ok"]:
                    bad.append((seed, [c for c in t["verified"]["checks"] if not c["ok"]]))
            print(f"{adapter.sid:24} {len(pick) - len(bad):3}/{len(pick):3} verified "
                  f"({time.monotonic() - started:.1f} s; pool {len(seeds)})" + ("" if not bad else f"  FAIL {bad[:2]}"))
            failures += len(bad)
    print("FAILURES:", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
