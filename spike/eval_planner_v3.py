"""Planner eval v3: the fair mistake veto on real FireRed states, rescored.

Section E4 of docs/eval-v3.md. Each v2 point's offered labels are judged
only by their own rollout, the ``first`` tier of every stored draw, never by
the greedy follow-up (``best``): a label is a mistake when it is refused,
when it finds nothing new while another label does, or when it blacks out in
a draw while another label finds something new without one. Points where no
offered label is a mistake carry no signal and are dropped. The stored v2
replies are rescored; no model or emulator is called.

    .venv/bin/python spike/eval_planner_v3.py report
"""
from __future__ import annotations

import glob
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import eval_v2  # noqa: E402  (its reply-to-label mapping is reused unchanged)
from sim_key import NEW_TILES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "states" / "eval"
KEYS = OUT / "key_v2"
POINTS = OUT / "v2_points.jsonl"
RESAMPLES = 10_000
SEED = 0
REFUSED, BLACKOUT = -2, -1
SPLITS = ("seen", "held_out")


def load_points() -> dict[str, dict]:
    lines = POINTS.read_text().splitlines()
    return {p["id"]: p for p in map(json.loads, lines)}


def load_keys() -> dict[str, dict]:
    """Every stored key row by its ``where`` (the v2 point id)."""
    rows = {}
    for path in sorted(glob.glob(str(KEYS / "key_*.jsonl"))):
        for line in open(path):
            row = json.loads(line)
            rows[row["where"]] = row
    return rows


def own_tiers(row: dict | None,
              labels: list[str]) -> tuple[dict | None, str]:
    """{label: [first tier per draw]}, or (None, why it cannot be matched).

    Only the label's own rollout is read. A label the key lacks, has no
    draws for, or whose draws lack ``first`` drops the whole point."""
    if row is None:
        return None, "no key row"
    tiers = {}
    for label in labels:
        entry = row["key"].get(label)
        if entry is None:
            return None, f"{label}: not in key"
        if "unsupported" in entry:
            return None, f"{label}: unsupported"
        draws = entry.get("draws") or []
        if not draws:
            return None, f"{label}: no draws"
        if any("first" not in draw for draw in draws):
            return None, f"{label}: draw without first"
        tiers[label] = [draw["first"] for draw in draws]
    return tiers, ""


def mistakes(tiers: dict[str, list[int]]) -> set[str]:
    """The fair veto (docs/eval-v3.md E4), on own-rollout tiers alone.

    A label is a mistake if any draw refused it, if its mean first tier is
    below NEW_TILES (finds nothing new) while another label's is at or above
    it, or if a draw blacked out while another label finds something new
    with no blackout. The follow-up tier (``best``) is never consulted."""
    mean = {label: sum(draws) / len(draws) for label, draws in tiers.items()}
    finds_new = {label for label, value in mean.items() if value >= NEW_TILES}
    safe_new = {label for label in finds_new if BLACKOUT not in tiers[label]}
    bad = set()
    for label, draws in tiers.items():
        refused = any(tier == REFUSED for tier in draws)
        nothing_new = mean[label] < NEW_TILES and bool(finds_new)
        risky = BLACKOUT in draws and bool(safe_new)
        if refused or nothing_new or risky:
            bad.add(label)
    return bad


def scored_points(points: dict[str, dict],
                  keys: dict[str, dict]) -> tuple[dict[str, set[str]],
                                                 Counter]:
    """{point id: vetoed offered labels} for points that have one, plus the
    reasons the other points were dropped."""
    scored, dropped = {}, Counter()
    for point_id, point in points.items():
        labels = list(point["variants"]["plain"]["labels"])
        tiers, why = own_tiers(keys.get(point_id), labels)
        if tiers is None:
            dropped[why] += 1
            continue
        bad = mistakes(tiers)
        if bad:
            scored[point_id] = bad
    return scored, dropped


def rate(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def bootstrap_ci(values: list[float], resamples: int = RESAMPLES,
                 seed: int = SEED) -> tuple[float, float]:
    """95% percentile CI of the mean, resampling states with replacement."""
    if not values:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(resamples):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return means[int(0.025 * resamples)], means[int(0.975 * resamples)]


def cell(values: list[float]) -> str:
    if not values:
        return "-"
    low, high = bootstrap_ci(values)
    return f"{rate(values):.0%} [{low:.0%}-{high:.0%}] n={len(values)}"


def arm_rows(points: dict[str, dict], scored: dict[str, set[str]]
             ) -> dict[str, dict[str, list[tuple[bool, bool]]]]:
    """{arm: {point id: [(mistake-free, invalid) per sample]}}.

    Model arms are the stored replies, mapped back to real labels by
    eval_v2.score; logged arms are the runs' own picks, as eval_v2.report
    adds them."""
    tables: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for point_id, point in points.items():
        offered = set(point["variants"]["plain"]["labels"])
        for run, label in point["logged_picks"]:
            arm = ("logged_deepseek" if run.startswith("deepseek")
                   else "logged_9b")
            tables[arm][point_id].append(
                (label in offered and label not in scored.get(point_id, set()),
                 label not in offered))
    for path in sorted(OUT.glob("v2_results_*.jsonl")):
        name = path.stem.removeprefix("v2_results_")
        arm, variant = name.split("_", 1)
        for line in open(path):
            row = json.loads(line)
            if row["error"] or row["id"] not in points:
                continue  # a provider error is never scored
            point = points[row["id"]]
            offered = set(point["variants"]["plain"]["labels"])
            answer = eval_v2.score(point, row["reply"], arm, variant)["answer"]
            tables[f"{arm}/{variant}"][row["id"]].append(
                (answer in offered
                 and answer not in scored.get(row["id"], set()),
                 answer not in offered))
    return tables


def report() -> None:
    points = load_points()
    scored, dropped = scored_points(points, load_keys())
    matched = len(points) - sum(dropped.values())
    split = Counter(points[point_id]["split"] for point_id in scored)
    print(f"fair veto (own rollouts, never the follow-up): {matched}/"
          f"{len(points)} points matched; dropped {sum(dropped.values())}"
          + (f" ({dict(dropped)})" if dropped else ""))
    print(f"scored set (a vetoed offered label): {len(scored)} points "
          f"(seen {split['seen']}, held_out {split['held_out']})")

    rows = arm_rows(points, scored)
    chance = {}
    for name in SPLITS:
        rates = []
        for point_id in scored:
            point = points[point_id]
            if point["split"] != name:
                continue
            offered = len(point["variants"]["plain"]["labels"])
            rates.append((offered - len(scored[point_id])) / offered)
        chance[name] = f"{rate(rates):.0%} n={len(rates)}"

    print(f"\n{'arm/variant':24} {'seen (scored)':24} "
          f"{'held_out (scored)':24} invalid seen/held_out (all points)")
    print(f"{'random pick (expected)':24} {chance['seen']:24} "
          f"{chance['held_out']:24} -")
    for arm, per_point in rows.items():
        cells, invalid, counts = [], [], []
        for name in SPLITS:
            values = [rate([fine for fine, _ in samples])
                      for point_id, samples in per_point.items()
                      if points[point_id]["split"] == name
                      and point_id in scored]
            cells.append(cell(values))
            bad = [rate([wrong for _, wrong in samples])
                   for point_id, samples in per_point.items()
                   if points[point_id]["split"] == name]
            invalid.append(f"{rate(bad):.0%}" if bad else "-")
            counts.append(len(bad))
        print(f"{arm:24} {cells[0]:24} {cells[1]:24} "
              f"{invalid[0]}/{invalid[1]} n={counts[0]}/{counts[1]}")


if __name__ == "__main__":
    report()
