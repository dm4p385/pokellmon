"""Track A identity check: the solver before and after an optimisation must
give byte-identical results on stored decisions.

The baseline side is a git ref extracted to a temporary tree (``git archive``),
so it runs the old ``spike/battle_solver.py``, ``spike/gen_sft_battle.py`` and
``src/pokellmon`` (including ``sim/battle.py``) exactly as committed. The
current side runs this working tree. Both sides are separate processes (one
each, run concurrently) so each measurement sees the same machine load, and
the full result per decision is compared: ``scores``, ``rank``, ``best``,
``wrong``, ``informative``, ``margin`` and every draw in ``draws_by_action``.

    .venv/bin/python spike/battle_solver_identity_check.py --baseline HEAD
    .venv/bin/python spike/battle_solver_identity_check.py --baseline HEAD \
        --per-pool 3 --draws 30          # quick development run

Decisions are read from ``states/sft/<pool>/scenarios/*.jsonl`` and sampled
across the stored ``seconds`` range (cheap and slow alike), at their stored
draws and depth unless ``--draws`` / ``--depth`` override them.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POOLS = ("battle_solver", "battle_solver_hard", "battle_solver_v4",
                 "battle_solver_v5")


# -- decisions ---------------------------------------------------------------

def _decisions(pools, per_pool: int, draws: int | None, depth: int | None,
               states: Path) -> list[dict]:
    picked = []
    for pool in pools:
        folder = states / pool / "scenarios"
        if not folder.is_dir():
            print(f"skip {pool}: no {folder}", flush=True)
            continue
        rows = []
        for path in sorted(folder.glob("*.jsonl")):
            for index, line in enumerate(path.read_text().splitlines()):
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if record.get("kind") != "decision":
                    continue
                solver = record.get("solver") or {}
                rows.append({
                    "pool": pool, "file": path.name, "index": index,
                    "seed": record["seed"], "prefix": record["choices_before"],
                    "draws": draws or solver.get("draws", 200),
                    "depth": depth if depth is not None else solver.get("depth", 2),
                    "seconds": record.get("seconds", 0.0),
                    "trainer": record.get("trainer", False),
                    "actions": record.get("actions"),
                    "best": record.get("action"),
                })
        rows.sort(key=lambda row: (row["seconds"], row["seed"], row["index"]))
        if not rows:
            continue
        count = min(per_pool, len(rows))
        indexes = sorted({round(i * (len(rows) - 1) / max(1, count - 1))
                          for i in range(count)}) if count > 1 else [0]
        picked.extend(rows[i] for i in indexes)
    return picked


# -- worker ------------------------------------------------------------------

def _worker(args) -> int:
    from battle_solver import solve_state
    from gen_sft_battle import make_scenario

    entries = json.loads(Path(args.decisions).read_text())
    with open(args.results, "w") as out:
        for entry in entries:
            scenario = make_scenario(entry["seed"])
            started = time.perf_counter()
            try:
                result = solve_state(scenario, entry["prefix"],
                                     draws=entry["draws"],
                                     depth=entry["depth"])
            except Exception as exc:  # noqa: BLE001 - reported, not hidden
                result = {"exception": f"{type(exc).__name__}: {exc}"}
            seconds = time.perf_counter() - started
            out.write(json.dumps({"key": entry["key"], "seconds": seconds,
                                  "result": result}) + "\n")
            out.flush()
    return 0


# -- driver ------------------------------------------------------------------

def _run_side(script: Path, decisions: Path, results: Path, cwd: Path,
              python: str = sys.executable, pythonpath: str | None = None):
    env = dict(os.environ)
    if pythonpath:
        env["PYTHONPATH"] = pythonpath
    return subprocess.Popen(
        [python, str(script), "--worker",
         "--decisions", str(decisions), "--results", str(results)],
        cwd=str(cwd), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        text=True, env=env)


def _load_results(path: Path) -> dict:
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        rows[row["key"]] = row
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default=None,
                        help="git ref of the unoptimised tree (default: HEAD "
                             "while the tree is dirty, else HEAD~1)")
    parser.add_argument("--per-pool", type=int, default=10)
    parser.add_argument("--pools", nargs="+", default=list(DEFAULT_POOLS))
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--states", default=str(ROOT / "states" / "sft"))
    parser.add_argument("--keep", action="store_true",
                        help="keep the temporary baseline tree")
    parser.add_argument("--current-python", default=None,
                        help="interpreter for the current side (e.g. PyPy); "
                             "the baseline side always runs this one")
    parser.add_argument("--current-pythonpath", default=None,
                        help="PYTHONPATH for the current side only")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--decisions")
    parser.add_argument("--results")
    args = parser.parse_args(argv)
    if args.worker:
        return _worker(args)

    baseline_ref = args.baseline
    if baseline_ref is None:
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                               capture_output=True, text=True).stdout.strip()
        baseline_ref = "HEAD" if dirty else "HEAD~1"

    entries = _decisions(args.pools, args.per_pool, args.draws, args.depth,
                         Path(args.states))
    for number, entry in enumerate(entries):
        entry["key"] = f"{entry['pool']}/{entry['file']}#{entry['index']}"
    print(f"{len(entries)} decisions: "
          + ", ".join(f"{pool} {sum(1 for e in entries if e['pool'] == pool)}"
                      for pool in args.pools), flush=True)

    work = Path(tempfile.mkdtemp(prefix="solver-identity-"))
    baseline = work / "baseline"
    baseline.mkdir()
    try:
        archive = subprocess.run(
            ["git", "-C", str(ROOT), "archive", baseline_ref],
            check=True, capture_output=True)
        subprocess.run(["tar", "-x", "-C", str(baseline)], input=archive.stdout,
                       check=True)
        script = baseline / "spike" / "_identity_worker.py"
        shutil.copy2(Path(__file__), script)
        decisions = work / "decisions.json"
        decisions.write_text(json.dumps(entries))
        old_results = work / "old.jsonl"
        new_results = work / "new.jsonl"
        started = time.perf_counter()
        old = _run_side(script, decisions, old_results, baseline)
        new = _run_side(Path(__file__), decisions, new_results, ROOT,
                        args.current_python or sys.executable,
                        args.current_pythonpath)
        old_err = old.communicate()[1]
        new_err = new.communicate()[1]
        wall = time.perf_counter() - started
        if old.returncode != 0:
            print(f"baseline worker failed:\n{old_err}", flush=True)
            return 1
        if new.returncode != 0:
            print(f"current worker failed:\n{new_err}", flush=True)
            return 1
        old_rows = _load_results(old_results)
        new_rows = _load_results(new_results)
        mismatched = []
        old_time = new_time = 0.0
        for entry in entries:
            key = entry["key"]
            old_row, new_row = old_rows.get(key), new_rows.get(key)
            old_time += (old_row or {}).get("seconds", 0.0)
            new_time += (new_row or {}).get("seconds", 0.0)
            if old_row is None or new_row is None:
                mismatched.append((key, "missing"))
            elif old_row["result"] != new_row["result"]:
                mismatched.append((key, "result differs"))
        print(f"{len(entries) - len(mismatched)}/{len(entries)} identical "
              f"({wall:.1f} s wall, baseline {old_time:.1f} s, "
              f"current {new_time:.1f} s, "
              f"speedup {old_time / new_time if new_time else 0:.2f}x)",
              flush=True)
        for key, why in mismatched:
            print(f"MISMATCH {key}: {why}", flush=True)
        # Sanity: does the reconstructed scenario reproduce the stored key?
        reproduced = 0
        for entry in entries:
            row = new_rows.get(entry["key"]) or {}
            result = row.get("result") or {}
            if (entry["actions"] is not None
                    and result.get("actions") == entry["actions"]):
                reproduced += 1
        print(f"stored actions reproduced by the scenario: "
              f"{reproduced}/{len(entries)}", flush=True)
        if args.keep:
            print(f"kept {work}", flush=True)
            work = None
        return 1 if mismatched else 0
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
