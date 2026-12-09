"""Sample check: build timelines for a spread of cases and report verification.

    nice -n 15 .venv/bin/python -m explorer.check_world_sample [--e3 20] [--e7 20] [--sft 10] [--workers 3]

E3: N worlds (evenly spread over the seeds, odd and even) x every arm that
played them. E7: N points evenly spread, x every arm. SFT: N planner worlds
spread over the sft_planner_* sources, plus executor points from the executor
SFT sources. Prints one line per timeline that fails and a summary with
timings; writes states/explorer/world_sample_check.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool

from . import paths


def _evenly(items: list, n: int) -> list:
    if len(items) <= n:
        return list(items)
    return [items[int((i + 0.5) * len(items) / n)] for i in range(n)]


def _work(job: tuple) -> dict:
    from .adapters import load
    sid, case, arm, refresh = job
    adapters = _work.adapters
    if adapters is None:
        adapters = _work.adapters = load()
    started = time.monotonic()
    try:
        t = adapters[sid].timeline(case, arm)
        failed = [c for c in t["verified"]["checks"] if not c["ok"]]
        return {"sid": sid, "case": case, "arm": arm, "ok": t["verified"]["ok"],
                "seconds": round(time.monotonic() - started, 2),
                "steps": len(t["steps"]), "failed": failed}
    except Exception as exc:  # noqa: BLE001
        return {"sid": sid, "case": case, "arm": arm, "ok": False,
                "seconds": round(time.monotonic() - started, 2), "steps": 0,
                "failed": [{"name": "exception", "recorded": "",
                            "replayed": f"{type(exc).__name__}: {exc}", "ok": False}]}


_work.adapters = None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--e3", type=int, default=20)
    parser.add_argument("--e7", type=int, default=20)
    parser.add_argument("--sft", type=int, default=10)
    parser.add_argument("--exec-sft", type=int, default=20)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    from .adapters import load
    adapters = load()
    jobs = []
    e3 = adapters["e3"]
    data = e3._load()
    for seed in _evenly(e3.seeds(), args.e3):
        for arm in e3.cfg["arms"]:
            if arm["id"] in data and seed in data[arm["id"]]:
                jobs.append(("e3", str(seed), arm["id"], False))
    e7 = adapters["e7"]
    for pid in _evenly(e7.ids(), args.e7):
        for arm in e7.arms():
            jobs.append(("e7", pid, arm, False))
    sft_sids = [s for s in adapters if s.startswith("sft_planner_")]
    per = max(1, args.sft // max(1, len(sft_sids)))
    extra = args.sft - per * len(sft_sids)
    for k, sid in enumerate(sft_sids):
        a = adapters[sid]
        take = per + (1 if k < extra else 0)
        for seed in _evenly(a.seeds(), take):
            for arm in a._arms():
                jobs.append((sid, str(seed), arm["id"], False))
    for sid in [s for s in adapters if s.startswith("sft_executor_")]:
        a = adapters[sid]
        for pid in _evenly(a.ids(), args.exec_sft // 3 or 1):
            for arm in a.arms():
                jobs.append((sid, pid, arm, False))
    print(f"{len(jobs)} timelines, {args.workers} workers", flush=True)
    started = time.monotonic()
    results = []
    with Pool(args.workers) as pool:
        for res in pool.imap_unordered(_work, jobs):
            results.append(res)
            if not res["ok"]:
                print("FAIL", res["sid"], res["case"], res["arm"], json.dumps(res["failed"])[:400], flush=True)
    total = time.monotonic() - started
    by = {}
    for r in results:
        d = by.setdefault(r["sid"], {"n": 0, "ok": 0, "seconds": 0.0, "max": 0.0})
        d["n"] += 1
        d["ok"] += r["ok"]
        d["seconds"] += r["seconds"]
        d["max"] = max(d["max"], r["seconds"])
    print(f"done in {total:.0f} s")
    for sid, d in by.items():
        print(f"{sid:24} {d['ok']}/{d['n']} verified, mean {d['seconds'] / d['n']:.1f} s, max {d['max']:.1f} s")
    out = paths.STATES / "explorer"
    out.mkdir(parents=True, exist_ok=True)
    (out / "world_sample_check.json").write_text(json.dumps(
        {"seconds": round(total, 1), "by_source": by, "results": results}, indent=1))
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
