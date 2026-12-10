"""Static export of the explorer: the same JSON the server answers, written as files, plus the built web app.

    .venv/bin/python -m explorer.export --out /path/to/folder [--limit 5] [--sources e3,e7] [--workers 4]

Every PUBLIC source (``public: true``) gets, at the same paths as the server (relative to the folder):

    api/overview.json
    api/source/<sid>.json
    api/case/<sid>/<case_id>.json
    api/timeline/<sid>/<case_id>/<arm>.json        (every case and arm)
    api/world/<sid>/<version>/<seed>.json
    api/compare/<sid>/<case_id>/<a>/<b>.json       (every ordered arm pair: the pairs the UI offers)
    api/export-manifest.json                       (what was written, and every timeline that failed, with the reason)

plus the contents of explorer/web/dist, so any static host can serve the folder (the app reads relative ``api/`` paths).

FireRed-derived sources (``public: false``) are never written; this is asserted before and after the run.

Resumable: a file that already exists and parses is skipped, so a re-run continues where an interrupted one stopped.
Work is split per case over at most 4 niced worker processes. A timeline that fails is logged with its reason and
skipped (the app then shows the server's 404 for it); the run goes on.

Full runs are slow (timelines are rebuilt from seeds on a cold cache): use ``--limit N`` (first N cases per source)
to test on a small subset.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import paths

MAX_WORKERS = 4
NICE = 10
UNSAFE = re.compile(r"[/\\]|^\.\.?$|\x00")


def _safe(part: object) -> str:
    text = str(part)
    if UNSAFE.search(text):
        raise ValueError(f"id {text!r} is not safe to use as a file name")
    return text


def _write(out: Path, rel: str, payload: object) -> bool:
    """Write ``payload`` as compact JSON at ``out/rel`` unless a valid file is already there. True if written."""
    target = out / rel
    if target.is_file() and target.stat().st_size > 0:
        try:
            json.loads(target.read_text())
            return False
        except ValueError:
            pass  # a truncated file from an interrupted run: rewrite it
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload, separators=(",", ":")))
    os.replace(tmp, target)
    return True


# ---- worker side -------------------------------------------------------------------------------

_ADAPTERS: dict = {}


def _init_worker() -> None:
    os.nice(NICE)
    from .adapters import load

    _ADAPTERS.update(load())


def _export_case(out_dir: str, sid: str, case_id: str) -> dict:
    """Write one case with every arm's timeline, its world and the arm-pair comparisons."""
    from .compare import compare

    out = Path(out_dir)
    adapter = _ADAPTERS[sid]
    assert adapter.public, f"refusing to export non-public source {sid}"
    stats = {"sid": sid, "case": case_id, "files": 0, "failures": []}
    case = adapter.case(case_id)
    stats["files"] += _write(out, f"api/case/{_safe(sid)}/{_safe(case_id)}.json", case)
    world_ref = case.get("world_ref")
    if world_ref:
        m = re.fullmatch(r"/api/world/([^/]+)/(\d+)/(\d+)\.json", world_ref)
        if not m or m.group(1) != sid:
            stats["failures"].append({"what": "world", "reason": f"unexpected world_ref {world_ref!r}"})
        else:
            rel = f"api/world/{_safe(sid)}/{m.group(2)}/{m.group(3)}.json"
            if not (out / rel).is_file():
                try:
                    stats["files"] += _write(out, rel, adapter.world(int(m.group(2)), int(m.group(3))))
                except Exception as exc:
                    stats["failures"].append({"what": "world", "reason": f"{type(exc).__name__}: {exc}"})
    good: list[str] = []
    for arm in case["arms"]:
        try:
            timeline = adapter.timeline(case_id, arm)
            stats["files"] += _write(out, f"api/timeline/{_safe(sid)}/{_safe(case_id)}/{_safe(arm)}.json", timeline)
            good.append(arm)
        except Exception as exc:
            stats["failures"].append({"what": f"timeline {arm}", "reason": f"{type(exc).__name__}: {exc}",
                                      "trace": traceback.format_exc(limit=3)})
    for a in case["arms"]:
        for b in case["arms"]:
            if a == b or a not in good or b not in good:
                continue
            try:
                stats["files"] += _write(out, f"api/compare/{_safe(sid)}/{_safe(case_id)}/{_safe(a)}/{_safe(b)}.json",
                                         compare(adapter, case_id, a, b))
            except Exception as exc:
                stats["failures"].append({"what": f"compare {a} {b}", "reason": f"{type(exc).__name__}: {exc}"})
    return stats


# ---- driver ------------------------------------------------------------------------------------


def _assert_only_public(out: Path, public_sids: set[str], private_sids: set[str]) -> None:
    api = out / "api"
    for kind in ("source", "case", "timeline", "compare", "world"):
        base = api / kind
        if not base.is_dir():
            continue
        for entry in base.iterdir():
            name = entry.name[:-5] if entry.name.endswith(".json") else entry.name
            assert name not in private_sids, f"private source {name} found in the export: {entry}"
            assert name in public_sids, f"unknown source {name} in the export: {entry}"
    overview = json.loads((api / "overview.json").read_text())
    assert all(s["public"] for s in overview["sources"]), "a non-public source is listed in overview.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="output folder (created if missing; re-run to resume)")
    parser.add_argument("--limit", type=int, default=0, help="only the first N cases of each source (0 = all)")
    parser.add_argument("--sources", default="", help="comma-separated source ids (default: every public source)")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"worker processes (at most {MAX_WORKERS})")
    parser.add_argument("--skip-web", action="store_true", help="do not copy the built web app")
    args = parser.parse_args(argv)
    workers = max(1, min(MAX_WORKERS, args.workers))
    out = Path(args.out).resolve()

    from . import server
    from .adapters import load

    server.ADAPTERS.update(load())
    adapters = server.ADAPTERS
    public = {sid: a for sid, a in adapters.items() if a.public}
    private = {sid for sid, a in adapters.items() if not a.public}
    wanted = {s for s in args.sources.split(",") if s}
    unknown = wanted - set(public)
    if unknown:
        print(f"export: not a public source: {', '.join(sorted(unknown))}"
              f" (public: {', '.join(public)}; private ones are never exported)", file=sys.stderr)
        return 2
    chosen = {sid: a for sid, a in public.items() if not wanted or sid in wanted}
    print(f"export: {len(chosen)} public sources -> {out}; private, never written: {', '.join(sorted(private)) or 'none'}")

    started = time.time()
    # overview (public sources only) and the source pages
    overview = server.route("/api/overview.json")
    overview["sources"] = [s for s in overview["sources"] if s["public"] and s["id"] in chosen]
    assert not any(s["id"] in private for s in overview["sources"])
    (out / "api").mkdir(parents=True, exist_ok=True)
    (out / "api" / "overview.json").write_text(json.dumps(overview, separators=(",", ":")))
    jobs: list[tuple[str, str]] = []
    for sid, adapter in chosen.items():
        page = adapter.page()
        _write(out, f"api/source/{_safe(sid)}.json", page)
        ids = [c["case_id"] for c in page["cases"]]
        jobs += [(sid, cid) for cid in (ids[: args.limit] if args.limit else ids)]
    print(f"export: {len(jobs)} cases to write ({workers} workers, nice {NICE})")

    files = 0
    failures: list[dict] = []
    done = 0
    log = out / "api" / "export-failures.log"
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        futures = {pool.submit(_export_case, str(out), sid, cid): (sid, cid) for sid, cid in jobs}
        for fut in as_completed(futures):
            sid, cid = futures[fut]
            done += 1
            try:
                res = fut.result()
            except Exception as exc:  # the whole case failed
                res = {"sid": sid, "case": cid, "files": 0,
                       "failures": [{"what": "case", "reason": f"{type(exc).__name__}: {exc}"}]}
            files += res["files"]
            for f in res["failures"]:
                row = {"sid": sid, "case": cid, **f}
                failures.append(row)
                with log.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
            if done % 25 == 0 or done == len(jobs):
                print(f"export: {done}/{len(jobs)} cases, {files} new files, {len(failures)} failures, "
                      f"{time.time() - started:.0f}s")

    manifest = {
        "sources": sorted(chosen),
        "cases_requested": len(jobs),
        "limit": args.limit or None,
        "new_files_this_run": files,
        "failures": [{k: v for k, v in f.items() if k != "trace"} for f in failures],
        "never_exported": sorted(private),
    }
    (out / "api" / "export-manifest.json").write_text(json.dumps(manifest, indent=1))
    _assert_only_public(out, set(public), private)

    if not args.skip_web:
        dist = paths.WEB_DIST
        if not (dist / "index.html").is_file():
            print("export: the web app is not built (cd explorer/web && npm run build); not copying it", file=sys.stderr)
            return 1
        shutil.copytree(dist, out, dirs_exist_ok=True)
    print(f"export: done in {time.time() - started:.0f}s, {len(failures)} failures (see api/export-failures.log)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
