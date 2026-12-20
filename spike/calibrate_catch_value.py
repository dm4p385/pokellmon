"""Calibrate the catch solver's one team-value parameter by paired rollouts.

    POKELLMON_SIM_CATCH=1 .venv/bin/python spike/calibrate_catch_value.py \
        [--seeds 2000] [--start 0] [--workers 8] [--out FILE]

Step 5b (docs/catching-labels-design.md section 5): each world seed is played
three times:

- never: the fast solver player (``battle_solver.battle_call``, which never
  throws a ball) with the quest oracle planner, to badge, whiteout or step
  cap, on the catch-enabled world (worldgen v3,
  ``generate_world(seed, catch_enabled=True, battle_gates=seed % 2)``);
- catch: the same planner and fast solver player, except while no mon has
  been caught yet every wild battle is played by the catch-aware rule oracle
  (``catch_rule.catch_rule_label``): weaken/status when confident, throw a
  ball when its HP/party/type/ball-reserve conditions hold. Once one mon is
  caught the fast solver takes over again. This is the realistic catch arm:
  it plays across all wild encounters until a catch or the balls run low;
- v2: the same fast solver player on the ordinary v2 world for the same seed
  (``generate_world(seed, battle_gates=seed % 2)``), to check whether catch
  worlds are much harder than ordinary worlds for this player.

The paired difference in badge rate (catch minus never) is the observed value
of "catching a wild mon". The solver's utility values a caught mon as
``team_value * quality(mon)`` (battle_solver.mon_quality); dividing each
caught pair's badge difference by the caught mon's quality and pooling gives
``team_value`` in badge-probability units per unit of quality:

    team_value = sum(delta_i) / sum(quality_i)      over pairs that caught

with a paired bootstrap 95% CI (10,000 resamples, seed 0). The badge rate of
each arm gets a Wilson 95% CI, and the paired delta gets its own bootstrap
CI over all pairs. The median of the per-pair ratios is reported too. The
chosen value is recorded in docs/catching-labels-design.md section 5 and as
``CATCH_TEAM_VALUE`` in spike/battle_solver.py. No hidden leader data is
read: only the badge outcome and the caught mon's own species-independent
HP/level quality.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spike"))
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "states" / "sft" / "battle_catch_pilot" / "calibration.json"
BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 0


class _CatchRuleArm:
    """Fast solver player, with the catch rule oracle on wild battles until
    one mon is caught (throws, status and weaken actions all come from
    ``catch_rule.catch_rule_label``). After the catch the fast solver plays.
    When the world has a gym-type hint (catch-enabled worlds), the arm behaves
    like a player who read the hint NPC: it only catches a wild mon of the
    hinted counter type, and lets the fast solver handle other wild battles."""

    def __init__(self, counter_type: str = "") -> None:
        import battle_solver as bs
        self.bs = bs
        self.counter_type = counter_type
        self.game = None
        self.caught = False
        self.in_solver = False
        self.throws = 0
        self.rule_actions = 0
        self.wild_decisions = 0
        self.hint_skips = 0

    def __call__(self, policy, obs):
        from pokellmon.data import SPECIES
        from pokellmon.output import ToolCall
        import catch_rule as cr
        bs = self.bs
        game = bs.game_of(policy)
        self.game = game
        battle = getattr(game, "battle", None)
        if (not self.caught and battle is not None and not battle.trainer
                and obs.situation in ("battle_menu", "battle_moves")):
            self.wild_decisions += 1
            if self.counter_type:
                foe = battle.active[1].mon.species
                if self.counter_type not in SPECIES[foe]["types"]:
                    self.hint_skips += 1
                    self.in_solver = True
                    try:
                        return bs.battle_call(policy, obs)
                    finally:
                        self.in_solver = False
            label = cr.catch_rule_label(battle)
            action = label.get("action") if label.get("confident") else None
            if action:
                self.rule_actions += 1
                if action.startswith("item:"):
                    name = action[len("item:"):].partition(":")[0]
                    self.throws += 1
                    return ToolCall("use_item", [name])
                if action == "fight:struggle":
                    return ToolCall("fight", [1])
                if action.startswith("fight:"):
                    slot = int(action.split(":", 1)[1])
                    return ToolCall("fight", [slot + 1])
                if action.startswith("switch:"):
                    slot = int(action.split(":", 1)[1])
                    return ToolCall("switch", [slot + 1])
        self.in_solver = True
        try:
            return bs.battle_call(policy, obs)
        finally:
            self.in_solver = False


_CatchRuleArm.battle_name = "catch_rule_fast"


def _quality(mon) -> float:
    from battle_solver import mon_quality
    return mon_quality(mon)


def _badge(result: dict) -> int:
    from pokellmon.sim.quest import BADGE
    return int("quest done" in result["stop"] or BADGE in result["flags"])


def play_pair(seed: int) -> dict:
    """One paired rollout (never / catch rule / v2 world) on ``seed``."""
    if os.environ.get("POKELLMON_SIM_CATCH") != "1":
        raise RuntimeError("POKELLMON_SIM_CATCH=1 is required")
    os.environ.pop("POKELLMON_SOLVER_CATCH", None)
    os.environ["POKELLMON_BATTLE_BALLS"] = "1"
    import battle_solver as bs
    from pokellmon.sim import battle as sim
    from pokellmon.sim.runner import play_world
    from pokellmon.sim.worldgen import generate_world

    kwargs = {"battle_gates": seed % 2}
    catch_kwargs = dict(kwargs, catch_enabled=True)

    never_world = generate_world(seed, **catch_kwargs)
    never = play_world(never_world, battle_player=bs.battle_call)
    player = _CatchRuleArm(never_world.gym_hint_type)
    caught = []
    original = sim.give_caught_mon

    def hooked(caught_mon, party, pc, **extra):
        live = getattr(player.game, "battle", None) if player.game else None
        if (live is not None and not player.in_solver
                and caught_mon is live.active[1].mon):
            caught.append({"species": caught_mon.species,
                           "level": caught_mon.level,
                           "hp": caught_mon.hp,
                           "max_hp": caught_mon.stats["max_hp"],
                           "quality": round(_quality(caught_mon), 6)})
            player.caught = True
        return original(caught_mon, party, pc, **extra)

    sim.give_caught_mon = hooked
    try:
        catch = play_world(generate_world(seed, **catch_kwargs),
                           battle_player=player)
    finally:
        sim.give_caught_mon = original
    v2 = play_world(generate_world(seed, **kwargs),
                    battle_player=bs.battle_call)
    first = caught[0] if caught else None
    return {"seed": seed,
            "never": {"badge": _badge(never), "stop": never["stop"],
                      "battles": never["battles"], "steps": never["steps"],
                      "flags": len(never["flags"])},
            "catch": {"badge": _badge(catch), "stop": catch["stop"],
                      "battles": catch["battles"], "steps": catch["steps"],
                      "flags": len(catch["flags"]),
                      "throws": player.throws,
                      "rule_actions": player.rule_actions,
                      "wild_decisions": player.wild_decisions,
                      "hint_skips": player.hint_skips,
                      "caught": bool(caught)},
            "v2": {"badge": _badge(v2), "stop": v2["stop"],
                   "battles": v2["battles"], "steps": v2["steps"],
                   "flags": len(v2["flags"])},
            "delta_badge": _badge(catch) - _badge(never),
            "delta_v2_badge": _badge(v2) - _badge(never),
            "delta_flags": len(catch["flags"]) - len(never["flags"]),
            "caught": first,
            "quality": first["quality"] if first else 0.0}


def wilson(successes: int, n: int, z: float = 1.959963984540054) -> list[float]:
    """Wilson score 95% interval for a binomial proportion."""
    if n == 0:
        return [0.0, 1.0]
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4),
            round(min(1.0, centre + half), 4)]


def _ratio(values: list[int], weights: list[float]) -> float:
    total = sum(weights)
    return sum(values) / total if total else 0.0


def bootstrap_ratio(rows: list[dict], resamples: int = BOOTSTRAP,
                    seed: int = BOOTSTRAP_SEED) -> dict:
    """Paired bootstrap of sum(delta)/sum(quality) over caught pairs, plus
    the mean paired delta over all pairs and over caught pairs, Wilson CIs
    for each arm's badge rate and the v2-world badge rate."""
    all_delta = [row["delta_badge"] for row in rows]
    caught = [row for row in rows if row["quality"] > 0]
    rng = random.Random(seed)

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    point = (_ratio([row["delta_badge"] for row in caught],
                    [row["quality"] for row in caught]) if caught else 0.0)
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

    def boot_mean(values):
        if not values:
            return []
        out = []
        for _ in range(resamples):
            picked = [values[rng.randrange(len(values))]
                      for _ in range(len(values))]
            out.append(mean(picked))
        out.sort()
        return out

    base = boot_mean(all_delta)
    v2_deltas = [row["delta_v2_badge"] for row in rows]
    v2_base = boot_mean(v2_deltas)
    caught_base = boot_mean(delta_caught)

    def interval(samples_):
        if not samples_:
            return [0.0, 0.0]
        return [round(samples_[int(0.025 * (len(samples_) - 1))], 4),
                round(samples_[int(0.975 * (len(samples_) - 1))], 4)]

    n = len(rows)
    never_badges = sum(row["never"]["badge"] for row in rows)
    catch_badges = sum(row["catch"]["badge"] for row in rows)
    v2_badges = sum(row["v2"]["badge"] for row in rows)
    caught_n = len(caught)
    stops = {
        "never": dict(Counter(row["never"]["stop"].split(" [")[0][:60]
                              for row in rows).most_common()),
        "catch": dict(Counter(row["catch"]["stop"].split(" [")[0][:60]
                              for row in rows).most_common()),
        "v2": dict(Counter(row["v2"]["stop"].split(" [")[0][:60]
                           for row in rows).most_common()),
    }
    throws = [row["catch"]["throws"] for row in rows]
    return {
        "n_pairs": n,
        "n_caught": caught_n,
        "catch_success_rate": round(caught_n / n, 4) if n else 0.0,
        "catch_success_wilson95": wilson(caught_n, n),
        "never_badges": never_badges,
        "catch_badges": catch_badges,
        "v2_badges": v2_badges,
        "never_badge_rate": round(mean([row["never"]["badge"]
                                        for row in rows]), 4),
        "never_wilson95": wilson(never_badges, n),
        "catch_badge_rate": round(mean([row["catch"]["badge"]
                                        for row in rows]), 4),
        "catch_wilson95": wilson(catch_badges, n),
        "v2_badge_rate": round(mean([row["v2"]["badge"] for row in rows]), 4),
        "v2_wilson95": wilson(v2_badges, n),
        "mean_paired_delta_all": round(mean(all_delta), 4),
        "delta_ci95": interval(base),
        "delta_wins_losses_ties": {
            "catch_better": sum(d > 0 for d in all_delta),
            "tie": sum(d == 0 for d in all_delta),
            "catch_worse": sum(d < 0 for d in all_delta)},
        "v2_minus_catchworld_never_mean": round(mean(v2_deltas), 4),
        "v2_minus_catchworld_never_ci95": interval(v2_base),
        "mean_paired_delta_caught": round(mean(delta_caught), 4),
        "delta_caught_ci95": interval(caught_base),
        "mean_quality_caught": round(mean([row["quality"] for row in caught]),
                                     4) if caught else 0.0,
        "mean_throws_per_pair": round(mean(throws), 3),
        "mean_throws_caught": round(mean(
            [row["catch"]["throws"] for row in caught]), 3) if caught else 0.0,
        "catching_unknown_quality_pair_quality_sum": round(
            sum(row["quality"] for row in caught), 3),
        "team_value": round(point, 4),
        "ci95_bootstrap": [round(quantile(0.025), 4),
                           round(quantile(0.975), 4)],
        "median_pair_ratio": round(statistics.median(per_pair), 4)
        if per_pair else 0.0,
        "resamples": resamples, "seed": BOOTSTRAP_SEED,
        "stops": stops,
    }


def calibrate(seeds: list[int], workers: int = 4) -> dict:
    started = time.monotonic()
    rows: list[dict] = []
    if workers > 1 and len(seeds) > 1:
        with cf.ProcessPoolExecutor(workers) as pool:
            for row in pool.map(play_pair, seeds):
                rows.append(row)
                if len(rows) % 100 == 0 or len(rows) == len(seeds):
                    print(f"seed {row['seed']}: delta badge "
                          f"{row['delta_badge']:+d}, v2 {row['v2']['badge']}, "
                          f"caught {row['caught']['species'] if row['caught'] else None} "
                          f"q={row['quality']:.3f} "
                          f"({len(rows)}/{len(seeds)})", flush=True)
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
    parser.add_argument("--seeds", type=int, default=2000)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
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
