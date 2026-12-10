"""Precompute the slow solver valuations the explorer joins into battle timelines.

    .venv/bin/python -m explorer.precompute_battle run [--workers 4] [--only qwen|solver|honest]
    .venv/bin/python -m explorer.precompute_battle status

Three resumable JSONL files under states/explorer/precomputed/ (append-only, one
line per finished unit; rerunning skips what is there):

  battle_e5_qwen_path.jsonl   one line per (seed, decision index) of the 9B's own
        E5 battles: ``battle_solver.solve_state(scenario, prefix, draws=100,
        depth=2)`` at the state the model faced. The prefix is rebuilt by
        replaying the model's stored actions (explorer.adapters.battle_engine).
        Config = E5's solver arm (draws 100, depth 2, the 4-policy portfolio),
        so the values are comparable with the solver arm's own. They are
        CLAIRVOYANT (best leaf policy per draw), like every solver value here.
  battle_e5_solver_arm.jsonl  one line per E5 seed: the solver arm's whole
        battle with every decision's valuation (a copy of play_policy's loop that
        keeps what play_policy discards). Its aggregate is compared with the
        stored states/eval/battle_whole/seeds/<seed>.json arms.solver.
  battle_honest.jsonl         one line per labelled SFT decision: the honest
        (open-loop) per-action win counts that scratch/research/clair_*.json
        did not keep (see explorer/precompute_honest in this file).

Heavy work: workers run at nice 15, at most 4 processes.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import paths  # noqa: F401

QWEN_PATH = paths.PRECOMPUTED / "battle_e5_qwen_path.jsonl"
SOLVER_ARM = paths.PRECOMPUTED / "battle_e5_solver_arm.jsonl"
HONEST = paths.PRECOMPUTED / "battle_honest.jsonl"
VERSION = 1
PRIORITY_SEEDS = (910001, 910009, 910000, 910002, 910003, 910004, 910005, 910006, 910007, 910008)


def commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(paths.ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue  # a half-written last line
    return out


def prefix_sha(prefix: list[str]) -> str:
    return hashlib.sha1("|".join(prefix).encode()).hexdigest()[:12]


# -- worker side -------------------------------------------------------------------------

def _init_worker() -> None:
    os.nice(15)


def _solve_job(seed: int, index: int, prefix: list[str], actions: list[str], draws: int, depth: int) -> dict:
    import battle_solver as BS
    from explorer.adapters.battle_engine import slim_solve
    from gen_sft_battle import make_scenario
    started = time.monotonic()
    result = BS.solve_state(make_scenario(seed), prefix, draws=draws, depth=depth)
    line = {"v": VERSION, "seed": seed, "index": index, "actions": actions, "prefix_len": len(prefix),
            "prefix_sha": prefix_sha(prefix), "draws": draws, "depth": depth,
            "policies": list(BS.PORTFOLIO), "secs": round(time.monotonic() - started, 2)}
    if "best" not in result:
        line["unsupported"] = result.get("unsupported", "no best")
    else:
        line |= slim_solve(result)
        if result["actions"] != actions:
            line["actions_mismatch"] = result["actions"]
    return line


def _solver_arm_job(seed: int, draws: int, depth: int) -> dict:
    from explorer.adapters.battle_engine import solver_trace_run
    from gen_sft_battle import make_scenario
    started = time.monotonic()
    out = solver_trace_run(make_scenario(seed), draws=draws, depth=depth)
    return {"v": VERSION, "seed": seed, "draws": draws, "depth": depth, "result": out["result"],
            "trace": out["trace"], "secs": round(time.monotonic() - started, 2)}


def _honest_job(args: tuple) -> dict:
    from explorer.honest import honest_decision
    return honest_decision(*args)


# -- scheduling ---------------------------------------------------------------------------

def qwen_jobs(draws: int, depth: int) -> list[tuple]:
    """(seed, index, prefix, actions) for every stored 9B decision of E5 (first
    battle row per seed, as the report counts), cheapest-first by seed order
    with a few priority seeds ahead."""
    import eval_battle_whole as EBW
    from explorer.adapters.battle_engine import replay_model_e5
    from gen_sft_battle import make_scenario
    rows = EBW._read_rows(EBW.OUT / "results_qwen.jsonl")
    stored: dict[int, list[dict]] = {}
    first: set[int] = set()
    for row in rows:
        if row["kind"] == "decision":
            stored.setdefault(row["seed"], []).append(row)
        else:
            first.add(row["seed"])
    seeds = sorted(first)
    seeds.sort(key=lambda s: (s not in PRIORITY_SEEDS, PRIORITY_SEEDS.index(s) if s in PRIORITY_SEEDS else s))
    jobs = []
    for seed in seeds:
        out = replay_model_e5(make_scenario(seed), stored.get(seed, []), "")
        for rec in out["decisions"]:
            jobs.append((seed, rec["index"], rec["prefix"], rec["actions"]))
    return jobs


def run(workers: int, only: str | None, draws: int, depth: int, seeds: set[int] | None = None) -> None:
    paths.PRECOMPUTED.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(4, workers))
    done_q = {(r["seed"], r["index"]) for r in read_jsonl(QWEN_PATH)}
    done_s = {r["seed"] for r in read_jsonl(SOLVER_ARM)}
    todo: list[tuple] = []
    if only in (None, "qwen"):
        for seed, index, prefix, actions in qwen_jobs(draws, depth):
            if (seed, index) not in done_q and (seeds is None or seed in seeds):
                todo.append(("qwen", seed, index, prefix, actions))
    if only in (None, "solver"):
        import eval_battle_whole as EBW
        order = sorted(range(910000, 910500), key=lambda s: (s not in PRIORITY_SEEDS, s))
        for seed in order:
            if (seed not in done_s and (seeds is None or seed in seeds)
                    and (EBW.CACHE / f"{seed}.json").exists()):
                todo.append(("solver", seed))
    if only in (None, "honest"):
        from explorer.honest import honest_jobs
        done_h = {(r["sid"], r["seed"], r["index"]) for r in read_jsonl(HONEST)}
        todo += [("honest", job) for job in honest_jobs()
                 if (job[0], job[1], job[2]) not in done_h and (seeds is None or job[1] in seeds)]
    print(f"{len(todo)} jobs, {workers} workers, draws {draws} depth {depth}, commit {commit()}", flush=True)
    started = time.monotonic()
    finished = 0
    path_for = {"qwen": QWEN_PATH, "solver": SOLVER_ARM, "honest": HONEST}
    with cf.ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
        pending: dict = {}
        queue = iter(todo)

        def submit_next() -> bool:
            job = next(queue, None)
            if job is None:
                return False
            if job[0] == "qwen":
                fut = pool.submit(_solve_job, job[1], job[2], job[3], job[4], draws, depth)
            elif job[0] == "solver":
                fut = pool.submit(_solver_arm_job, job[1], draws, depth)
            else:
                fut = pool.submit(_honest_job, job[1])
            pending[fut] = job
            return True

        for _ in range(workers):
            submit_next()
        while pending:
            done, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for fut in done:
                job = pending.pop(fut)
                try:
                    line = fut.result()
                except Exception as exc:  # noqa: BLE001 - one unit's failure, logged, not fatal
                    print(f"FAILED {job[:3]}: {type(exc).__name__}: {exc}", flush=True)
                    submit_next()
                    continue
                line["commit"] = commit()
                with path_for[job[0]].open("a") as handle:
                    handle.write(json.dumps(line, separators=(",", ":")) + "\n")
                finished += 1
                if finished % 25 == 0 or finished == len(todo):
                    rate = finished / (time.monotonic() - started)
                    print(f"[{finished}/{len(todo)}] {rate * 3600:.0f}/h, eta "
                          f"{(len(todo) - finished) / rate / 3600:.2f} h", flush=True)
                submit_next()


def status() -> None:
    import eval_battle_whole as EBW
    q = read_jsonl(QWEN_PATH)
    s = read_jsonl(SOLVER_ARM)
    h = read_jsonl(HONEST)
    n_q = len(qwen_jobs(100, 2))
    print(f"qwen path: {len(q)}/{n_q} decisions, mean {sum(r['secs'] for r in q) / max(1, len(q)):.2f} s")
    n_s = len(list(EBW.CACHE.glob("*.json")))
    print(f"solver arm: {len(s)}/{n_s} seeds, mean {sum(r['secs'] for r in s) / max(1, len(s)):.1f} s")
    print(f"honest: {len(h)} decisions")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("run", "status"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", choices=("qwen", "solver", "honest"))
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--seeds", help="comma list; only these seeds (testing)")
    args = parser.parse_args()
    if args.cmd == "run":
        run(args.workers, args.only, args.draws, args.depth,
            {int(x) for x in args.seeds.split(",")} if args.seeds else None)
    else:
        status()


if __name__ == "__main__":
    sys.path.insert(0, str(paths.ROOT))
    main()
