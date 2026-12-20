"""Calibrate the catch solver's one team-value parameter by paired rollouts.

    POKELLMON_SIM_CATCH=1 .venv/bin/python spike/calibrate_catch_value.py \
        [--seeds 80] [--start 0] [--workers 6] [--out FILE]

Each world seed is played twice from the same catch-enabled generated world
(worldgen_version=3, ``generate_world(seed, catch_enabled=True,
battle_gates=seed % 2)``):

- never: the existing fast solver player (``battle_solver.battle_call``,
  which never throws a ball) with the quest oracle planner, to the badge,
  whiteout or step cap;
- catch: the same player and planner, except on the first wild battle menu
  where a Poké Ball is in the bag it throws one Poké Ball first, then the
  fast solver plays on.

The paired difference in badge rate is the observed value of "catching the
first wild mon". The solver's utility values a caught mon as
``team_value * quality(mon)`` (battle_solver.mon_quality); dividing each
caught pair's badge difference by the caught mon's quality and pooling gives
``team_value`` in badge-probability units per unit of quality:

    team_value = sum(delta_i) / sum(quality_i)      over pairs that caught

with a paired bootstrap 95% CI (10,000 resamples, seed 0). The median of the
per-pair ratios and the mean paired delta over all pairs are reported too.
The chosen value is recorded in docs/catching-labels-design.md §5 and as
``CATCH_TEAM_VALUE`` in spike/battle_solver.py. No hidden leader data is
read: only the badge outcome and the caught mon's own species-independent
HP/level quality.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spike"))
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "states" / "sft" / "battle_catch_pilot" / "calibration.json"
BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 0


class _CatchFirstWild:
    """The fast solver player, but throw one Poké Ball at the first wild
    battle menu while a ball is in the bag, then play on with the solver."""

    def __init__(self) -> None:
        import battle_solver as bs
        self.bs = bs
        self.thrown = False
        self.game = None
        self.recorded = []

    def __call__(self, policy, obs):
        from pokellmon.output import ToolCall
        from pokellmon.sim import battle as sim
        from pokellmon.sim.worldgen import POKE_BALL_ITEM
        bs = self.bs
        game = bs.game_of(policy)
        self.game = game
        battle = getattr(game, "battle", None)
        if (not self.thrown and battle is not None and not battle.trainer
                and battle.prompt is None
                and obs.situation in ("battle_menu", "battle_moves")):
            balls = sum(slot["quantity"]
                        for slot in game.bag.get("poke_balls", [])
                        if slot.get("item") == POKE_BALL_ITEM)
            if balls > 0 and any(choice.startswith("fight:")
                                 for choice in battle.choices()):
                self.thrown = True
                return ToolCall("use_item", ["POKE BALL"])
        return bs.battle_call(policy, obs)


def _quality(mon) -> float:
    from battle_solver import mon_quality
    return mon_quality(mon)


def play_pair(seed: int) -> dict:
    """One paired rollout on world ``seed``."""
    if os.environ.get("POKELLMON_SIM_CATCH") != "1":
        raise RuntimeError("POKELLMON_SIM_CATCH=1 is required")
    os.environ.pop("POKELLMON_SOLVER_CATCH", None)
    import battle_solver as bs
    from pokellmon.sim import battle as sim
    from pokellmon.sim.quest import BADGE
    from pokellmon.sim.runner import play_world
    from pokellmon.sim.worldgen import generate_world

    kwargs = {"catch_enabled": True, "battle_gates": seed % 2}

    def badge(result):
        return int("quest done" in result["stop"]
                   or BADGE in result["flags"])

    never = play_world(generate_world(seed, **kwargs),
                       battle_player=bs.battle_call)
    player = _CatchFirstWild()
    caught = []
    original = sim.give_caught_mon

    def hooked(caught_mon, party, pc, **extra):
        live = getattr(player.game, "battle", None) if player.game else None
        if live is not None and caught_mon is live.active[1].mon:
            caught.append({"species": caught_mon.species,
                           "level": caught_mon.level,
                           "hp": caught_mon.hp,
                           "max_hp": caught_mon.stats["max_hp"],
                           "quality": round(_quality(caught_mon), 6)})
        return original(caught_mon, party, pc, **extra)

    sim.give_caught_mon = hooked
    try:
        catch = play_world(generate_world(seed, **kwargs), battle_player=player)
    finally:
        sim.give_caught_mon = original
    first = caught[0] if caught else None
    return {"seed": seed,
            "never": {"badge": badge(never), "stop": never["stop"],
                      "battles": never["battles"], "steps": never["steps"],
                      "flags": len(never["flags"])},
            "catch": {"badge": badge(catch), "stop": catch["stop"],
                      "battles": catch["battles"], "steps": catch["steps"],
                      "flags": len(catch["flags"]), "thrown": player.thrown},
            "delta_badge": badge(catch) - badge(never),
            "delta_flags": len(catch["flags"]) - len(never["flags"]),
            "caught": first,
            "quality": first["quality"] if first else 0.0}


def bootstrap_ratio(rows: list[dict], resamples: int = BOOTSTRAP,
                    seed: int = BOOTSTRAP_SEED) -> dict:
    """Paired bootstrap of sum(delta)/sum(quality) over caught pairs, plus
    the mean paired delta over all pairs and over caught pairs."""
    all_delta = [row["delta_badge"] for row in rows]
    caught = [row for row in rows if row["quality"] > 0]
    rng = random.Random(seed)

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    point = (sum(row["delta_badge"] for row in caught)
             / sum(row["quality"] for row in caught)
             if caught and sum(row["quality"] for row in caught) else 0.0)
    per_pair = [row["delta_badge"] / row["quality"] for row in caught]
    samples = []
    if caught:
        for _ in range(resamples):
            picked = [caught[rng.randrange(len(caught))]
                      for _ in range(len(caught))]
            q_sum = sum(row["quality"] for row in picked)
            samples.append(sum(row["delta_badge"] for row in picked) / q_sum
                           if q_sum else 0.0)
    samples.sort()

    def quantile(alpha):
        if not samples:
            return 0.0
        index = min(len(samples) - 1,
                    max(0, int(alpha * (len(samples) - 1))))
        return samples[index]

    delta_caught = [row["delta_badge"] for row in caught]
    delta_samples = []
    if all_delta:
        base = []
        for _ in range(resamples):
            picked = [all_delta[rng.randrange(len(all_delta))]
                      for _ in range(len(all_delta))]
            base.append(mean(picked))
        base.sort()
    else:
        base = []
    return {
        "n_pairs": len(rows),
        "n_caught": len(caught),
        "never_badge_rate": round(mean([row["never"]["badge"]
                                        for row in rows]), 4),
        "catch_badge_rate": round(mean([row["catch"]["badge"]
                                        for row in rows]), 4),
        "mean_paired_delta_all": round(mean(all_delta), 4),
        "mean_paired_delta_caught": round(mean(delta_caught), 4),
        "mean_quality_caught": round(mean([row["quality"] for row in caught]),
                                     4),
        "team_value": round(point, 4),
        "ci95_bootstrap": [round(quantile(0.025), 4),
                           round(quantile(0.975), 4)],
        "median_pair_ratio": round(statistics.median(per_pair), 4)
        if per_pair else 0.0,
        "delta_ci95": ([round(base[int(0.025 * (len(base) - 1))], 4),
                        round(base[int(0.975 * (len(base) - 1))], 4)]
                       if base else [0.0, 0.0]),
        "resamples": resamples, "seed": BOOTSTRAP_SEED,
    }


def calibrate(seeds: list[int], workers: int = 4) -> dict:
    started = time.monotonic()
    rows: list[dict] = []
    if workers > 1 and len(seeds) > 1:
        with cf.ProcessPoolExecutor(workers) as pool:
            for row in pool.map(play_pair, seeds):
                rows.append(row)
                print(f"seed {row['seed']}: delta badge "
                      f"{row['delta_badge']:+d}, caught "
                      f"{row['caught']['species'] if row['caught'] else None} "
                      f"q={row['quality']:.3f}", flush=True)
    else:
        for seed in seeds:
            row = play_pair(seed)
            rows.append(row)
            print(f"seed {seed}: delta badge {row['delta_badge']:+d}, "
                  f"caught {row['caught']['species'] if row['caught'] else None} "
                  f"q={row['quality']:.3f}", flush=True)
    summary = bootstrap_ratio(rows)
    summary.update({"seeds": seeds, "runtime_seconds":
                    round(time.monotonic() - started, 2),
                    "workers": workers})
    return {"summary": summary, "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=80)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    seeds = list(range(args.start, args.start + args.seeds))
    data = calibrate(seeds, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=1) + "\n")
    print(json.dumps(data["summary"], indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
