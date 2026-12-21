#!/usr/bin/env python3
"""Direct-target quest planner rows (v6b3): fresh seeds 7798-7999.

Same generator/settings as v6b2 (all six prompt switches incl. NPC_NAMES,
all filters, name rule, held-out kinds, eval guards, decode in every reply)
but selects ONLY direct kept active decisions:
  (a) decode step object is a person label N# on the CURRENT CHECKLIST; or
  (b) object is a door label D# on the checklist whose line has a
      destination (`-> Dest`) and Dest names a place or person named by the
      decode goal or the cited clue's body text (quotes only, not the clue's
      source-map header). Token match is case/accent-insensitive on
      meaningful tokens (generic place words like town/city/house/route/
      pokemon/center/gym excluded), plus the exact phrase "pokemon center"
      in both destination and goal/clue (covers heal doors).
None rows, signs, explore and edge steps are excluded.
Selection: up to 150 direct rows, no kind > 35% of selected direct rows,
per-world cap 24.

Usage:
    .venv/bin/python -u spike/gen_planner_decode_rows_v6b3.py play \
        [--workers 40] [--target 150] [--seeds 7798-7999]
    .venv/bin/python spike/gen_planner_decode_rows_v6b3.py report
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import math
import os
import re
import sys
import time
import traceback
import unicodedata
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

OUT = ROOT / "states/sft/planner_decode_new_v6b3"
DEFAULT_SEEDS = "7798-7999"
WORKERS = 40
TARGET = 150
SHORT_GYM_SEEDS = 8
SHORT_CAP = 40
BULK_CAP = 30
DIRECT_KIND_CAP_SHARE = 0.35

g.DATA_SWITCHES = {**g.DATA_SWITCHES, "npc_names": True}
g.SWITCH_ENV = {**g.SWITCH_ENV, "npc_names": "POKELLMON_NPC_NAMES"}
g.OUT = OUT
g.WORLDS = OUT / "worlds"
g.LOGS = OUT / "logs"

STOP = set("""the and for you your with from this that have will can are not but
his her its into some where when what who how house houses town city route pokemon
poke center centre gym badge leader item person people someone somewhere waiting
deliver find look see them take come back closed road ahead done needed whats near
past exit north south east west door area unseen tiles nearby building good trainer
trainers party heal enter get blocker notice lives give please thank thanks again
here there my im an to in on of is it at as be or if so we me he she they us was
were has had do does did no yes one two all any out up down left right only just
know looks happy already received nickname want would like""".split())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines()
            if line.strip()]


# -- direct-target classifier ------------------------------------------------

def _norm_tokens(text: str) -> list[str]:
    t = unicodedata.normalize("NFKD", str(text)).encode(
        "ascii", "ignore").decode().lower()
    return re.findall(r"[a-z][a-z0-9']+", t)


def _meaningful(tokens: list[str]) -> set[str]:
    return {x for x in tokens if len(x) >= 4 and x not in STOP}


def door_dest(checklist_line: str) -> str:
    m = re.search(r"->\s*([^·]+)", checklist_line or "")
    return m.group(1).strip() if m else ""


def clue_body(line: str) -> str:
    """Quoted clue text only; excludes the [map] / source header."""
    m = re.match(r'^C\d+\s+\[[^\]]*\]\s+.*?:\s*"(.*)"', line or "")
    return m.group(1) if m else (line or "")


def classify_direct(row: dict) -> dict | None:
    """Return direct metadata when this kept active row is a direct step."""
    if not row.get("kept") or row.get("acts_on_decode") is not True:
        return None
    truth = row.get("decode_truth") or {}
    if truth.get("verb") == "none" or row.get("decode_kind", 0) == 0:
        return None
    obj = str(truth.get("object") or "")
    cm = g.checklist_map(row.get("prompt", ""))
    if obj not in cm:
        return None
    kind_word, line = cm[obj]
    from_id = truth.get("from") or "-"
    clues = [cl for cid, cl in g.clue_lines_prompt(row.get("prompt", ""))
             if cid == from_id]
    clue_line = clues[0] if clues else ""
    clue_text = clue_body(clue_line)
    if re.fullmatch(r"N\d+", obj) and kind_word == "person":
        return {"direct_type": "person", "direct_reason": "person_on_checklist",
                "direct_checklist_line": line, "direct_clue": clue_line,
                "direct_clue_body": clue_text, "direct_dest": ""}
    if re.fullmatch(r"D\d+", obj) and kind_word == "door":
        dest = door_dest(line)
        if not dest:
            return None
        corpus = " ".join([str(truth.get("goal") or ""), clue_text])
        dn = " ".join(_norm_tokens(dest))
        cn = " ".join(_norm_tokens(corpus))
        reason = ""
        if "pokemon center" in dn and "pokemon center" in cn:
            reason = "door_names_pokemon_center"
        elif _meaningful(_norm_tokens(dest)) & _meaningful(_norm_tokens(corpus)):
            reason = "door_names_place_or_person"
        if not reason:
            return None
        return {"direct_type": "door", "direct_reason": reason,
                "direct_checklist_line": line, "direct_clue": clue_line,
                "direct_clue_body": clue_text, "direct_dest": dest}
    return None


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
    short = sorted(
        (s for s in seeds if stats[s]["steps"] <= 3),
        key=lambda s: (stats[s]["battle"], stats[s]["gym_dist"],
                       stats[s]["towns"], s))[:SHORT_GYM_SEEDS]
    short_set = set(short)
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


# -- direct selection --------------------------------------------------------

def select_direct(records: list[dict], target: int = TARGET
                  ) -> tuple[list[dict], dict]:
    seen_prompts = set()
    eligible = []
    dropped = Counter()
    for record in sorted(records, key=lambda r: (r["seed"], r["step"])):
        if not record.get("kept"):
            continue
        meta = classify_direct(record)
        if meta is None:
            if record.get("decode_kind", 0) == 0:
                dropped["none_row"] += 1
            elif (record.get("decode_truth") or {}).get("verb") == "none":
                dropped["none_row"] += 1
            else:
                dropped["not_direct"] += 1
            continue
        prompt = record.get("prompt", "")
        if prompt in seen_prompts:
            dropped["duplicate_prompt"] += 1
            continue
        seen_prompts.add(prompt)
        row = dict(record)
        row.update(meta)
        eligible.append(row)
    pools: dict[int, list[dict]] = {}
    for kind in sorted({int(r["decode_kind"]) for r in eligible}):
        pools[kind] = g.round_robin_by_seed(
            [r for r in eligible if int(r["decode_kind"]) == kind])
    priority = {kind: idx for idx, kind in enumerate(g.PREFERRED_KINDS)}
    selected: list[dict] = []
    chosen_cap = 0
    chosen_counts: dict[int, int] = {}
    for total in range(target, 0, -1):
        cap = int(math.floor(total * DIRECT_KIND_CAP_SHARE + 1e-9))
        if cap <= 0:
            continue
        limits = {kind: min(len(pool), cap)
                  for kind, pool in pools.items()}
        if sum(limits.values()) < total:
            continue
        counts = {kind: 0 for kind in pools}
        remaining = total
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
        for kind in sorted((k for k, v in counts.items() if v),
                           key=lambda k: (priority.get(k, 100 + k), k)):
            taken = 0
            for row in pools[kind]:
                if taken >= counts[kind]:
                    break
                if world_counts[row["seed"]] >= g.PER_WORLD_CAP:
                    continue
                trial.append(row)
                world_counts[row["seed"]] += 1
                taken += 1
            if taken < counts[kind]:
                ok = False
                break
        if not ok or len(trial) != total:
            continue
        selected = trial
        chosen_cap = cap
        chosen_counts = dict(counts)
        break
    selected.sort(key=lambda r: (r["seed"], r["step"]))
    kind_counts = Counter(int(r["decode_kind"]) for r in selected)
    type_counts = Counter(r["direct_type"] for r in selected)
    kind_type = Counter((int(r["decode_kind"]), r["direct_type"])
                        for r in selected)
    max_kind = max(kind_counts.values(), default=0)
    stats = {
        "target": target,
        "eligible_kept": len(eligible),
        "direct_eligible": len(eligible),
        "selected": len(selected),
        "none_selected": 0,
        "active_selected": len(selected),
        "none_share_selected": 0.0,
        "active_kind_cap": chosen_cap,
        "kind_counts": {str(k): v for k, v in sorted(kind_counts.items())},
        "kind_names": {str(k): g.KIND_NAMES.get(k, str(k))
                       for k in sorted(kind_counts)},
        "object_type_counts": dict(sorted(type_counts.items())),
        "kind_object_type_counts": {
            f"{k}:{t}": v for (k, t), v in sorted(kind_type.items())},
        "max_kind": max_kind,
        "max_kind_share": round(max_kind / len(selected), 4)
        if selected else None,
        "kind_cap_ok": all(v <= int(math.floor(
            len(selected) * DIRECT_KIND_CAP_SHARE + 1e-9))
            for v in kind_counts.values()),
        "selection_drops": dict(dropped),
        "worlds_represented": len({r["seed"] for r in selected}),
        "per_world_max": max(Counter(r["seed"] for r in selected).values(),
                             default=0),
    }
    if len(eligible) > len(selected):
        stats["selection_drops"]["not_selected_quota_or_kind_cap"] = (
            len(eligible) - len(selected))
    return selected, stats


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
    base = g.build_report(target, out_dir, examples=examples, write=False)
    worlds = g.load_worlds(out_dir / "worlds")
    all_decisions = [d for w in worlds for d in w["decisions"]]
    selected, sel_stats = select_direct(all_decisions, target)
    new_counts = Counter(int(r["decode_kind"]) for r in selected)
    base["selected"] = len(selected)
    base["selection"] = sel_stats
    base["direct_selection"] = sel_stats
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
        "direct_type": r.get("direct_type"),
        "direct_reason": r.get("direct_reason"),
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


def direct_text(report: dict) -> str:
    s = report["direct_selection"]
    lines = [
        "",
        "DIRECT-target selection (N# person on checklist or D# door matching goal/clue):",
        f"  direct eligible kept={s['direct_eligible']} selected={s['selected']}"
        f" cap_share={DIRECT_KIND_CAP_SHARE} max_kind={s['max_kind']}"
        f" max_kind_share={s['max_kind_share']} kind_cap_ok={s['kind_cap_ok']}",
        "  object types: " + json.dumps(s["object_type_counts"]),
        "  kind x object type: " + json.dumps(s["kind_object_type_counts"]),
        "  kind counts: " + json.dumps(s["kind_counts"]),
        "  selection drops: " + json.dumps(s["selection_drops"]),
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
        handle.write(direct_text(report))
    return report


# -- play driver -------------------------------------------------------------

def _play_job(args_tuple) -> dict:
    seed, base_dir, max_decisions = args_tuple
    base_dir = Path(base_dir)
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


def play(seeds: list[int], workers: int = WORKERS, target: int = TARGET) -> dict:
    for variable in g.SWITCH_ENV:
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
          f"todo={len(todo)} target={target} workers={workers} "
          f"short_gym={plan_meta['short_gym_seeds']} "
          f"receiver_total={plan_meta['receiver_seeds_total']}", flush=True)
    started = time.monotonic()
    played_batches = []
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
            selected, sel_stats = select_direct(all_decisions, target)
            print(f"after batch: worlds={len(worlds)} "
                  f"decisions={len(all_decisions)} "
                  f"kept_candidates={sum(1 for d in all_decisions if d.get('kept'))} "
                  f"direct_selected={len(selected)}/{target} "
                  f"kinds={sel_stats['kind_counts']} "
                  f"types={sel_stats['object_type_counts']} "
                  f"max_share={sel_stats['max_kind_share']} "
                  f"spend=${api_spend().get('usd', 0):.4f}", flush=True)
            if len(selected) >= target:
                if not stop_submitting:
                    print(f"target reached: {len(selected)} direct rows; "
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
        "max_decisions_bulk": BULK_CAP,
        "max_decisions_short_gym": SHORT_CAP,
        "short_gym_seeds": plan_meta["short_gym_seeds"],
        "seeds_played": [s for b in played_batches for s in b],
        "batches": played_batches,
        "wall_seconds": wall,
        "spend_end": end_spend,
    }
    g.append_run_log(OUT, entry)
    report = write_outputs(OUT, target)
    print(f"wrote {report['selected']} selected direct rows to {OUT} "
          f"(wall {wall}s)", flush=True)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command")
    p_play = sub.add_parser("play")
    p_play.add_argument("--seeds", default=DEFAULT_SEEDS)
    p_play.add_argument("--workers", type=int, default=WORKERS)
    p_play.add_argument("--target", type=int, default=TARGET)
    p_rep = sub.add_parser("report")
    p_rep.add_argument("--target", type=int, default=TARGET)
    args = parser.parse_args(argv)
    if args.command == "play":
        play(g.parse_seeds(args.seeds), max(1, args.workers), args.target)
        return 0
    if args.command == "report":
        report = write_outputs(OUT, args.target)
        print(g.render_report_text(report) + direct_text(report))
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
