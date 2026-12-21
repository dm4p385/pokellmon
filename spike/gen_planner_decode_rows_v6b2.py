#!/usr/bin/env python3
"""Top-up quest-driven planner SFT rows (v6b2): fresh seeds 7200-7799.

Runs the same generator as ``gen_planner_decode_rows.py`` (imported unchanged)
with the additional NPC-names prompt switch ON, selects up to ~600 new kept
rows under per-kind and none-share caps applied to the COMBINED set
(states/sft/planner_decode_new_v6 406 rows + this new set), and writes a
folder in the same layout as the 406-row set:

    states/sft/planner_decode_new_v6b2/{worlds,logs,rows.jsonl,train.jsonl,
        meta.jsonl,dropped.jsonl,report.json,report.txt,run_log.jsonl}

Usage:
    .venv/bin/python -u spike/gen_planner_decode_rows_v6b2.py play \
        [--workers 4] [--target 600] [--batch 4] [--seeds 7200-7799]
    .venv/bin/python spike/gen_planner_decode_rows_v6b2.py report
    .venv/bin/python spike/gen_planner_decode_rows_v6b2.py audit
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import math
import os
import sys
import time
import traceback
from collections import Counter, defaultdict, deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _path in (str(HERE), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import gen_planner_decode_rows as g  # noqa: E402
from subq_client import API_TRANSPORT, SubqClient, api_spend  # noqa: E402
from pokellmon.sim.worldgen import generate_world  # noqa: E402

OUT = ROOT / "states/sft/planner_decode_new_v6b2"
OLD = ROOT / "states/sft/planner_decode_new_v6"
DEFAULT_SEEDS = "7200-7799"
WORKERS = 4
TARGET = 600
SHORT_GYM_SEEDS = 8
SHORT_CAP = 40
BULK_CAP = 30

# Patch the imported generator's module-level settings (file untouched).
g.DATA_SWITCHES = {**g.DATA_SWITCHES, "npc_names": True}
g.SWITCH_ENV = {**g.SWITCH_ENV, "npc_names": "POKELLMON_NPC_NAMES"}
g.OUT = OUT
g.WORLDS = OUT / "worlds"
g.LOGS = OUT / "logs"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines()
            if line.strip()]


# -- seed ordering -----------------------------------------------------------

def _map_dists(world) -> dict:
    adj = defaultdict(set)
    for key, data in world.maps.items():
        k = tuple(key)
        for warp in data.get("warps", []):
            t = tuple(warp["to"])
            adj[k].add(t)
            adj[t].add(k)
        for conn in data.get("connections", []):
            t = tuple(conn["to"])
            adj[k].add(t)
            adj[t].add(k)
    start = tuple(world.start[0])
    dist = {start: 0}
    queue = deque([start])
    while queue:
        here = queue.popleft()
        for there in adj[here]:
            if there not in dist:
                dist[there] = dist[here] + 1
                queue.append(there)
    return dist


def seed_plan(seeds: list[int]) -> tuple[list[int], dict[int, int], dict]:
    g.validate_seeds(seeds, OUT)
    stats = {}
    for seed in seeds:
        world = generate_world(seed, battle_gates=seed % 2 == 1)
        roles = Counter(person.role for person in world.people.values())
        blocks = set(world.quest.blocks)
        towns = sum(1 for kind in world.kinds.values() if kind == "town")
        dists = _map_dists(world)
        gym_dist = min((dists.get(tuple(k), 99)
                        for k, v in world.kinds.items() if v == "gym"),
                       default=99)
        stats[seed] = {
            "steps": len(world.quest.steps),
            "receiver": roles.get("receiver", 0),
            "clue": roles.get("clue", 0),
            "battle": "battle" in blocks,
            "towns": towns,
            "gym_dist": gym_dist,
        }
    # Gym priority: short chains (ideally 3 steps: one gate + badge), no
    # battle gates, close gym, few towns.
    short = sorted(
        (s for s in seeds if stats[s]["steps"] <= 3),
        key=lambda s: (stats[s]["battle"], stats[s]["gym_dist"],
                       stats[s]["towns"], s))[:SHORT_GYM_SEEDS]
    short_set = set(short)
    # Fetch priority: receiver-chain worlds (kind 4 receiver waiting clue),
    # ranked with the generator's own diverse_seed_order.
    receiver = [s for s in seeds if s not in short_set
                and stats[s]["receiver"] > 0]
    receiver_order = g.diverse_seed_order(receiver)
    covered = short_set | set(receiver_order)
    rest = [s for s in seeds if s not in covered]
    rest_order = g.diverse_seed_order(rest)
    ordered = short + receiver_order + rest_order
    caps = {s: (SHORT_CAP if s in short_set else BULK_CAP) for s in ordered}
    meta = {
        "short_gym_seeds": short,
        "receiver_seeds_total": len(receiver),
        "receiver_seeds_ordered_first": receiver_order[:40],
        "caps": {"short": SHORT_CAP, "bulk": BULK_CAP},
        "seed_stats": stats,
    }
    return ordered, caps, meta


# -- combined selection ------------------------------------------------------

def select_combined(records: list[dict], old_rows: list[dict],
                    target: int) -> tuple[list[dict], dict, dict]:
    """Select up to ``target`` new kept rows; caps apply to old + new."""
    old_counts = Counter(int(r.get("decode_kind", 0)) for r in old_rows)
    old_total = len(old_rows)
    old_none = old_counts.get(0, 0)
    old_active = old_total - old_none
    old_prompts = {r.get("prompt", "") for r in old_rows}

    seen_prompts = set()
    eligible = []
    dropped = Counter()
    for record in sorted(records, key=lambda r: (r["seed"], r["step"])):
        if not record.get("kept"):
            continue
        kind = int(record.get("decode_kind", 0))
        if kind in g.HELD_OUT_KINDS or kind not in (set(g.ACTIVE_KINDS) | {0}):
            dropped["held_out_or_disallowed_kind"] += 1
            continue
        prompt = record.get("prompt", "")
        if prompt in old_prompts:
            dropped["duplicate_old_prompt"] += 1
            continue
        if prompt in seen_prompts:
            dropped["duplicate_prompt"] += 1
            continue
        seen_prompts.add(prompt)
        eligible.append(record)

    none_pool = g.round_robin_by_seed(
        [r for r in eligible if int(r.get("decode_kind", 0)) == 0])
    pools: dict[int, list[dict]] = {}
    for kind in sorted({int(r["decode_kind"]) for r in eligible
                        if int(r["decode_kind"]) != 0}):
        pools[kind] = g.round_robin_by_seed(
            [r for r in eligible if int(r["decode_kind"]) == kind])
    priority = {kind: idx for idx, kind in enumerate(g.PREFERRED_KINDS)}

    selected: list[dict] = []
    chosen_kind_cap = 0
    chosen_counts: dict[int, int] = {}
    chosen_none = chosen_active = 0
    for total in range(target, -1, -1):
        max_none = int(math.floor(
            g.NONE_SHARE * (old_total + total) - old_none + 1e-9))
        max_none = max(0, min(len(none_pool), max_none))
        if max_none > total:
            max_none = total
        none_total = max_none
        active_total = total - none_total
        if active_total <= 0 and total > 0:
            continue
        combined_active = old_active + active_total
        if combined_active <= 0:
            kind_cap = 0
        else:
            kind_cap = int(combined_active * g.KIND_CAP_SHARE)
        limits = {}
        for kind, pool in pools.items():
            quota = max(0, kind_cap - old_counts.get(kind, 0))
            limits[kind] = min(len(pool), quota)
        if sum(limits.values()) < active_total:
            continue
        counts = {kind: 0 for kind in pools}
        remaining = active_total
        while remaining > 0:
            avail = [kind for kind in pools if counts[kind] < limits[kind]]
            if not avail:
                break
            kind = min(avail, key=lambda k: (
                counts[k], priority.get(k, 100 + k), k))
            counts[kind] += 1
            remaining -= 1
        if remaining:
            continue
        world_counts: Counter = Counter()
        trial: list[dict] = []
        ok = True

        def take(pool: list[dict], quota: int) -> bool:
            taken = 0
            for row in pool:
                if taken >= quota:
                    return True
                if world_counts[row["seed"]] >= g.PER_WORLD_CAP:
                    continue
                trial.append(row)
                world_counts[row["seed"]] += 1
                taken += 1
            return taken >= quota

        if not take(none_pool, none_total):
            continue
        for kind in sorted((k for k, v in counts.items() if v),
                           key=lambda k: (priority.get(k, 100 + k), k)):
            if not take(pools[kind], counts[kind]):
                ok = False
                break
        if not ok or len(trial) != total:
            continue
        selected = trial
        chosen_kind_cap = kind_cap
        chosen_counts = dict(counts)
        chosen_none = none_total
        chosen_active = active_total
        break

    selected.sort(key=lambda r: (r["seed"], r["step"]))
    new_counts = Counter(int(r.get("decode_kind", 0)) for r in selected)
    combined_counts = old_counts + new_counts
    combined_active = sum(v for k, v in combined_counts.items() if k != 0)
    combined_none = combined_counts.get(0, 0)
    combined_total = sum(combined_counts.values())
    combined_cap = int(combined_active * g.KIND_CAP_SHARE)
    kind_counts = {str(k): new_counts.get(k, 0)
                   for k in sorted(new_counts)}
    stats = {
        "target": target,
        "eligible_kept": len(eligible),
        "selected": len(selected),
        "none_selected": chosen_none,
        "active_selected": chosen_active,
        "none_share_selected": round(
            chosen_none / len(selected), 4) if selected else None,
        "active_kind_cap": chosen_kind_cap,
        "kind_counts": kind_counts,
        "kind_names": {str(k): g.KIND_NAMES.get(k, str(k))
                       for k in sorted(new_counts)},
        "selection_drops": dict(dropped),
        "worlds_represented": len({r["seed"] for r in selected}),
        "per_world_max": max(Counter(r["seed"] for r in selected).values(),
                             default=0),
    }
    if len(eligible) > len(selected):
        stats["selection_drops"]["not_selected_quota_or_cap"] = (
            len(eligible) - len(selected))
    combined_stats = {
        "old_rows": old_total,
        "old_kind_counts": {str(k): v for k, v in sorted(old_counts.items())},
        "old_none_share": round(old_none / old_total, 4) if old_total else None,
        "new_selected": len(selected),
        "new_kind_counts": kind_counts,
        "combined_selected": combined_total,
        "combined_active": combined_active,
        "combined_none": combined_none,
        "combined_none_share": round(combined_none / combined_total, 4)
        if combined_total else None,
        "combined_active_kind_cap": combined_cap,
        "combined_kind_counts": {str(k): v for k, v in
                                 sorted(combined_counts.items())},
        "combined_kind_names": {str(k): g.KIND_NAMES.get(k, str(k))
                                for k in sorted(combined_counts)},
        "combined_max_kind": max((v for k, v in combined_counts.items()
                                  if k != 0), default=0),
        "combined_none_ok": (combined_none / combined_total <= g.NONE_SHARE
                             + 1e-12) if combined_total else False,
        "combined_kind_cap_ok": all(
            v <= combined_cap for k, v in combined_counts.items() if k != 0),
    }
    return selected, stats, combined_stats


# -- report / output ---------------------------------------------------------

def subq_routes(all_decisions: list[dict]) -> dict:
    routes = Counter()
    models = Counter()
    cached = 0
    for row in all_decisions:
        for key in ("subq", "subq_repair"):
            rec = row.get(key)
            if not isinstance(rec, dict):
                continue
            if rec.get("cached"):
                cached += 1
                continue
            transport = rec.get("transport") or ""
            if transport == API_TRANSPORT:
                routes["api"] += 1
            else:
                routes["opencode"] += 1
            models[rec.get("model") or ""] += 1
    return {"fresh_by_route": dict(routes), "fresh_by_model": dict(models),
            "cached_records": cached}


def build_report(out_dir: Path = OUT, target: int = TARGET,
                 examples: int = 15) -> tuple[dict, list[dict], list[dict]]:
    out_dir = Path(out_dir)
    old_rows = read_jsonl(OLD / "rows.jsonl")
    base = g.build_report(target, out_dir, examples=examples, write=False)
    worlds = g.load_worlds(out_dir / "worlds")
    all_decisions = [d for w in worlds for d in w["decisions"]]
    selected, sel_stats, combined_stats = select_combined(
        all_decisions, old_rows, target)
    new_counts = Counter(int(r.get("decode_kind", 0)) for r in selected)
    base["selected"] = len(selected)
    base["selection"] = sel_stats
    base["combined_selection"] = combined_stats
    base["kinds_selected"] = {
        str(k): {"name": g.KIND_NAMES.get(k, str(k)), "count": v}
        for k, v in sorted(new_counts.items())}
    missing = [k for k in g.EXPECTED_ACTIVE_KINDS
               if new_counts.get(k, 0) == 0]
    base["missing_expected_kinds"] = missing
    unproducible = {}
    for kind, note in g.UNPRODUCIBLE_NOTES.items():
        if new_counts.get(kind, 0) == 0:
            unproducible[str(kind)] = note
    for kind, name in g.HELD_OUT_KINDS.items():
        unproducible[str(kind)] = f"held-out kind ({name}) excluded"
    base["unproducible_kinds"] = unproducible
    base["name_check"] = {
        "rejected_decisions": sum(
            1 for r in all_decisions if r.get("name_rule_ok") is False),
        "rejected_selected": sum(
            1 for r in selected if r.get("name_rule_ok") is False),
        "rule": "every proper-name / ALL-CAPS token in goal and need "
                "must occur in the prompt, except mechanics words",
    }
    base["history_decode"] = {
        "rows_with_history_decode": sum(
            1 for r in selected if int(r.get("history_decode_lines") or 0) > 0),
        "sum_history_decode_lines": sum(
            int(r.get("history_decode_lines") or 0) for r in selected),
        "max_history_decode_lines": max(
            [int(r.get("history_decode_lines") or 0) for r in selected],
            default=0),
    }
    base["switches"] = dict(g.DATA_SWITCHES)
    ex_rows = g.choose_examples(selected, examples)
    base["examples"] = [{
        "seed": r["seed"], "step": r["step"],
        "kind": r.get("decode_kind"),
        "kind_name": r.get("decode_kind_name"),
        "prompt_excerpt": g.prompt_excerpt(r["prompt"], r),
        "decode": r["decode"], "subq_target": r.get("label"),
        "acts_on_decode": r.get("acts_on_decode"),
        "act_reason": r.get("act_reason"),
    } for r in ex_rows]
    routes = subq_routes(all_decisions)
    base["subq"]["by_route"] = routes["fresh_by_route"]
    base["subq"]["fresh_by_model"] = routes["fresh_by_model"]
    base["subq"]["cached_records"] = routes["cached_records"]
    for name in ("spend_start.json", "spend_end.json"):
        path = out_dir / name
        if path.is_file():
            try:
                base["paid_spend_" + name.split("_")[1].split(".")[0]] = \
                    json.loads(path.read_text())
            except ValueError:
                pass
    return base, selected, all_decisions


def combined_text(report: dict) -> str:
    c = report["combined_selection"]
    lines = [
        "",
        "COMBINED caps (old 406 + new):",
        f"  combined rows={c['combined_selected']} active={c['combined_active']} "
        f"none={c['combined_none']} none_share={c['combined_none_share']} "
        f"(<= {g.NONE_SHARE})",
        f"  combined active kind cap={c['combined_active_kind_cap']} "
        f"max_kind={c['combined_max_kind']} "
        f"none_ok={c['combined_none_ok']} kind_cap_ok={c['combined_kind_cap_ok']}",
        "  combined per-kind counts: " + json.dumps(c["combined_kind_counts"]),
        "  old per-kind counts: " + json.dumps(c["old_kind_counts"]),
        "  new per-kind counts: " + json.dumps(c["new_kind_counts"]),
    ]
    if "paid_spend_start" in report or "paid_spend_end" in report:
        start = (report.get("paid_spend_start") or {}).get("usd")
        end = (report.get("paid_spend_end") or {}).get("usd")
        delta = None if start is None or end is None else round(end - start, 6)
        lines.append(
            f"  paid spend (shared file): start={start} end={end} "
            f"delta={delta} (includes any concurrent process)")
    return "\n".join(lines) + "\n"


def write_outputs(out_dir: Path = OUT, target: int = TARGET) -> dict:
    out_dir = Path(out_dir)
    report, selected, all_decisions = build_report(out_dir, target)
    g.write_rows_and_report(out_dir, selected, all_decisions, report)
    with (out_dir / "report.txt").open("a") as handle:
        handle.write(combined_text(report))
    return report


# -- play driver -------------------------------------------------------------

def _play_job(args_tuple) -> dict:
    seed, base_dir, max_decisions = args_tuple
    base_dir = Path(base_dir)
    # Re-apply the module patches in a fresh worker process.
    g.DATA_SWITCHES = {**g.DATA_SWITCHES, "npc_names": True}
    g.SWITCH_ENV = {**g.SWITCH_ENV, "npc_names": "POKELLMON_NPC_NAMES"}
    log_path = base_dir / "logs" / f"{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log_file:
        def log(line: str) -> None:
            log_file.write(line + "\n")
            log_file.flush()
        try:
            client = SubqClient()
            summary = g.play_seed(seed, client=client,
                                  out_dir=base_dir / "worlds", log=log,
                                  max_decisions=max_decisions)
            log(f"WORLD DONE seed={seed} stop={summary.get('stop')} "
                f"decisions={summary.get('decisions')} "
                f"kept={summary.get('kept')} seconds={summary.get('seconds')} "
                f"rate_waits={client.stats.get('rate_waits')} "
                f"retries={client.stats.get('retries')}")
            return summary
        except Exception:  # noqa: BLE001 - one world's bug, recorded
            log(traceback.format_exc())
            return {"seed": seed, "stop": "error (see log)"}


def play(seeds: list[int], workers: int = WORKERS, target: int = TARGET,
         batch: int = 4) -> dict:
    for variable, name in (("target_fixes", "target_fixes"),
                           ("facts_not_verdicts", "facts_not_verdicts"),
                           ("show_status", "show_status"),
                           ("show_move_types", "show_move_types"),
                           ("field_items", "field_items"),
                           ("npc_names", "npc_names")):
        os.environ[g.SWITCH_ENV[variable]] = "1"
    g.enable_data_switches()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "worlds").mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    if not (OUT / "spend_start.json").is_file():
        (OUT / "spend_start.json").write_text(
            json.dumps(api_spend(), indent=2) + "\n")
    ordered, caps, plan_meta = seed_plan(seeds)
    (OUT / "seed_plan.json").write_text(json.dumps(plan_meta, indent=2) + "\n")
    worlds_dir = OUT / "worlds"
    todo = [s for s in ordered
            if not (worlds_dir / f"{s}.jsonl").exists()]
    print(f"seeds={len(seeds)} done={len(ordered) - len(todo)} "
          f"todo={len(todo)} target={target} workers={workers} batch={batch} "
          f"short_gym={plan_meta['short_gym_seeds']} "
          f"receiver_total={plan_meta['receiver_seeds_total']}", flush=True)
    started = time.monotonic()
    played_batches = []
    old_rows = read_jsonl(OLD / "rows.jsonl")
    # Streaming pool: worlds wait on SubQ most of the time, so keep
    # ``workers`` worlds in flight; submit a new seed as each finishes and
    # stop submitting once the combined selection reaches the target.
    pool = cf.ProcessPoolExecutor(max_workers=workers)
    todo_iter = iter(todo)
    in_flight = {}

    def submit_next() -> bool:
        try:
            seed = next(todo_iter)
        except StopIteration:
            return False
        future = pool.submit(_play_job, (seed, str(OUT),
                                         caps.get(seed, BULK_CAP)))
        in_flight[future] = seed
        return True

    for _ in range(workers):
        if not submit_next():
            break
    stop_submitting = False
    try:
        while in_flight:
            done, _ = cf.wait(in_flight, return_when=cf.FIRST_COMPLETED)
            results = []
            for future in done:
                in_flight.pop(future, None)
                results.append(future.result())
            for result in sorted(results, key=lambda r: r.get("seed", 0)):
                print(f"seed {result.get('seed')}: stop={result.get('stop')} "
                      f"decisions={result.get('decisions')} "
                      f"kept={result.get('kept')} seconds={result.get('seconds')}",
                      flush=True)
            for result in results:
                played_batches.append([result.get("seed")])
            worlds = g.load_worlds(worlds_dir)
            all_decisions = [d for w in worlds for d in w["decisions"]]
            selected, sel_stats, combined_stats = select_combined(
                all_decisions, old_rows, target)
            print(f"after batch: worlds={len(worlds)} "
                  f"decisions={len(all_decisions)} "
                  f"kept_candidates={sum(1 for d in all_decisions if d.get('kept'))} "
                  f"selected={len(selected)}/{target} "
                  f"new_kinds={sel_stats['kind_counts']} "
                  f"combined={combined_stats['combined_selected']} "
                  f"none_share={combined_stats['combined_none_share']} "
                  f"kind_ok={combined_stats['combined_kind_cap_ok']} "
                  f"spend=${api_spend().get('usd', 0):.4f}", flush=True)
            if len(selected) >= target:
                if not stop_submitting:
                    print(f"target reached: {len(selected)} new selected rows; "
                          f"stopping new submissions, {len(in_flight)} in flight",
                          flush=True)
                stop_submitting = True
            if not stop_submitting:
                for _ in range(len(results)):
                    if not submit_next():
                        break
    finally:
        pool.shutdown(wait=True)
    wall = round(time.monotonic() - started, 2)
    end_spend = api_spend()
    (OUT / "spend_end.json").write_text(
        json.dumps(end_spend, indent=2) + "\n")
    entry = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": "play", "target": target, "workers": workers,
        "batch": batch, "max_decisions_bulk": BULK_CAP,
        "max_decisions_short_gym": SHORT_CAP,
        "short_gym_seeds": plan_meta["short_gym_seeds"],
        "seeds_played": [s for b in played_batches for s in b],
        "batches": played_batches,
        "wall_seconds": wall,
        "spend_end": end_spend,
    }
    g.append_run_log(OUT, entry)
    report = write_outputs(OUT, target)
    print(f"wrote {report['selected']} selected rows to {OUT} "
          f"(wall {wall}s)", flush=True)
    return report


# -- audit sample ------------------------------------------------------------

def evenly(items: list, count: int) -> list:
    if count <= 0:
        return []
    if len(items) <= count:
        return list(items)
    return [items[int((i + 0.5) * len(items) / count)]
            for i in range(count)]


def write_audit_sample(out_dir: Path = OUT) -> None:
    rows = read_jsonl(out_dir / "rows.jsonl")
    by_kind: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_kind[int(row.get("decode_kind", 0))].append(row)
    for kind in by_kind:
        by_kind[kind].sort(key=lambda r: (r["seed"], r["step"]))
    chosen: list[dict] = []
    seen = set()

    def take(row: dict) -> None:
        key = (row["seed"], row["step"])
        if key in seen or len(chosen) >= 30:
            return
        seen.add(key)
        chosen.append(row)

    # All gym rows when fewer than 6; otherwise 6 spread over the gym rows.
    gym = by_kind.get(17, [])
    for row in (gym if len(gym) < 6 else evenly(gym, 6)):
        take(row)
    # At least 6 fetch rows, spread over the fetch rows.
    for row in evenly(by_kind.get(4, []), 6):
        take(row)
    # Spread the remaining slots over every other kind (equal share, then
    # top up from the kinds with spare rows).
    remaining_slots = 30 - len(chosen)
    other = {k: list(v) for k, v in by_kind.items() if k not in (4, 17)}
    if remaining_slots > 0 and other:
        base = remaining_slots // len(other)
        extra = remaining_slots - base * len(other)
        alloc = {}
        for idx, kind in enumerate(sorted(other)):
            alloc[kind] = min(len(other[kind]),
                              base + (1 if idx < extra else 0))
        # Redistribute any shortfall from kinds with fewer rows.
        used = sum(alloc.values())
        for kind in sorted(other, key=lambda k: -len(other[k])):
            if used >= remaining_slots:
                break
            room = len(other[kind]) - alloc[kind]
            if room > 0:
                add = min(room, remaining_slots - used)
                alloc[kind] += add
                used += add
        for kind in sorted(other):
            for row in evenly(other[kind], alloc[kind]):
                take(row)
    # Top up from all remaining rows if still short.
    if len(chosen) < 30:
        rest = [r for r in rows if (r["seed"], r["step"]) not in seen]
        for row in evenly(rest, 30 - len(chosen)):
            take(row)
    out = []
    for row in chosen[:30]:
        item = {key: row.get(key) for key in (
            "id", "seed", "step", "map", "trigger", "decode", "decode_truth",
            "decode_kind", "decode_kind_name", "decode_source", "act_reason",
            "acts_on_decode", "valid_first", "prompt_matches", "switches",
            "history_decode_lines", "name_rule_ok", "subq", "label",
            "decode_phase")}
        item["subq_target"] = row.get("label")
        item["prompt_excerpt"] = g.prompt_excerpt(row.get("prompt", ""), row)
        item["prompt"] = row.get("prompt", "")
        item["raw"] = row.get("raw", "")
        out.append(item)
    with (out_dir / "audit_sample.jsonl").open("w", encoding="utf-8") as handle:
        for item in out:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"wrote audit_sample.jsonl: {len(out)} rows; kinds="
          f"{dict(sorted(Counter(int(r['decode_kind']) for r in out).items()))}",
          flush=True)

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command")
    p_play = sub.add_parser("play")
    p_play.add_argument("--seeds", default=DEFAULT_SEEDS)
    p_play.add_argument("--workers", type=int, default=WORKERS)
    p_play.add_argument("--target", type=int, default=TARGET)
    p_play.add_argument("--batch", type=int, default=4)
    p_rep = sub.add_parser("report")
    p_rep.add_argument("--target", type=int, default=TARGET)
    p_aud = sub.add_parser("audit")
    p_aud.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    if args.command == "play":
        play(g.parse_seeds(args.seeds), max(1, args.workers),
             args.target, args.batch)
        return 0
    if args.command == "report":
        report = write_outputs(OUT, args.target)
        print(g.render_report_text(report) + combined_text(report))
        return 0
    if args.command == "audit":
        write_audit_sample(args.out)
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
