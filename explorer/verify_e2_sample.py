"""Verify E2's replay on a sample of points: the rebuilt prompt must be byte-identical.

    .venv/bin/python -m explorer.verify_e2_sample [--n 30] [--seed 0] [--fresh]
                                                 [--out explorer/tests/e2_verify_sample.results.txt]

One point per seed, seeds drawn with ``--seed`` (random.Random). Each seed is
replayed exactly as the E2 build played it (pinned to worldgen version 1, see
explorer/adapters/battle_e2.py) and the prompt at the chosen point's index is
compared with the stored one. ``--fresh`` ignores and does not write the replay
cache. The per-point result is printed and written to ``--out``. Exit code 1 on
any mismatch.
"""
from __future__ import annotations

import argparse
import random
import time
from datetime import date

from . import cache, paths  # noqa: F401
from .adapters.battle_e2 import WORLDGEN, E2Adapter, replay_seed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fresh", action="store_true",
                        help="replay every seed now (ignore and do not write the cache)")
    parser.add_argument("--out", default="explorer/tests/e2_verify_sample.results.txt")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    adapter = E2Adapter()
    by_seed: dict[int, list[dict]] = {}
    for point in adapter.points():
        by_seed.setdefault(point["seed"], []).append(point)
    seeds = rng.sample(sorted(by_seed), min(args.n, len(by_seed)))
    lines = [f"E2 replay sample: {len(seeds)} points, one per seed (random.Random({args.seed})),",
             f"worldgen version {WORLDGEN}, {date.today().isoformat()}", ""]
    failures = 0
    started = time.monotonic()
    for seed in sorted(seeds):
        point = rng.choice(by_seed[seed])
        t0 = time.monotonic()
        replay = (replay_seed(seed, adapter._seed_points(seed)) if args.fresh
                  else adapter.replay(seed))
        entry = (replay.get("points") or {}).get(str(point["index"]))
        ok = bool(entry and entry["prompt_ok"])
        failures += not ok
        lines.append(
            f"seed {seed} point {point['id']}: prompt "
            f"{'identical' if ok else 'MISMATCH'} ({entry['prompt_len'] if entry else '-'} chars "
            f"replayed, {len(point['prompt'])} stored) in {time.monotonic() - t0:.1f} s"
            + ("" if ok else f"  replay error: {replay.get('error') or 'no entry'}"))
    lines += ["", f"{len(seeds) - failures}/{len(seeds)} prompts identical, "
                  f"{time.monotonic() - started:.1f} s total, FAILURES: {failures}"]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    with open(paths.ROOT / args.out, "w") as handle:
        handle.write(text)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
