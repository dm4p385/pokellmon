"""Regression check: with both catching switches off, the solver and its
battle labels are byte-identical to the base commit f361dbf.

    .venv/bin/python spike/solver_catch_off_check.py [--base <worktree>]

Both ``POKELLMON_SIM_CATCH`` and ``POKELLMON_SOLVER_CATCH`` are unset in a
worker run in the current tree and in a temporary worktree of base commit
``f361dbf``. The check compares:

- scenario JSON: gen_sft_battle.make_scenario for fixed seeds;
- solver output: solve_state for fixed seeds (draws, depth, every score,
  rank, wrong actions, draws_by_action);
- solver labels: play_solver_seed for a fixed seed and small draws/depth,
  with wall-clock fields stripped (decision rows, prompts, summaries).

Exit 0 iff all sections are identical to the base commit.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BASE_COMMIT = "f361dbf"
SCENARIO_SEEDS = (0, 1, 100, 50000, 50001)
SOLVE_SEEDS = (0, 1, 50000, 50001)
LABEL_SEED = 50001
TIMING_KEYS = frozenset({"seconds", "solver_seconds", "latency_ms"})


def strip_timing(value):
    if isinstance(value, dict):
        return {key: strip_timing(item) for key, item in value.items()
                if key not in TIMING_KEYS}
    if isinstance(value, (list, tuple)):
        return [strip_timing(item) for item in value]
    return value


def worker(root: Path) -> dict:
    root = root.resolve()
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root / "spike"))
    from pokellmon.sim import battle as sim
    import battle_solver as bs
    import gen_sft_battle as gsb

    if os.environ.get("POKELLMON_SIM_CATCH") == "1" or \
            os.environ.get("POKELLMON_SOLVER_CATCH") == "1":
        raise RuntimeError("both catching switches must be unset")
    solver_gate = getattr(bs, "solver_catch_enabled", lambda: False)()
    gen_gate = getattr(gsb, "solver_catch_mode", lambda: False)()
    if solver_gate or gen_gate:
        raise RuntimeError("solver catch gate is on with the switches unset")

    scenarios = {}
    for seed in SCENARIO_SEEDS:
        scenarios[seed] = gsb.make_scenario(seed)

    solved = {}
    for seed in SOLVE_SEEDS:
        result = bs.solve_state(scenarios[seed], [], draws=8, depth=1)
        solved[seed] = result

    tmp = Path(tempfile.mkdtemp(prefix="solver-off-"))
    try:
        summary = gsb.play_solver_seed(
            LABEL_SEED, draws=5, depth=1, max_decisions=2, time_cap=60,
            out_dir=tmp, log=lambda line: None)
        rows = [json.loads(line) for line in
                (tmp / f"{LABEL_SEED}.jsonl").read_text().splitlines()]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"scenarios": scenarios, "solved": solved,
            "label_summary": strip_timing(summary),
            "label_rows": strip_timing(rows),
            "flags": {"solver_catch": solver_gate,
                      "gen_catch": gen_gate,
                      "sim_catch": sim.catch_enabled()}}


def run_worker(script: Path, root: Path, out: Path) -> dict:
    env = os.environ.copy()
    env.pop("POKELLMON_SIM_CATCH", None)
    env.pop("POKELLMON_SOLVER_CATCH", None)
    env["PYTHONHASHSEED"] = "0"
    subprocess.run([sys.executable, str(script), "--worker", str(out),
                    "--root", str(root)], cwd=str(root), env=env, check=True)
    return json.loads(out.read_text())


def first_diff(a, b, path=""):
    if type(a) is not type(b):
        return f"{path}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        if set(a) != set(b):
            return f"{path}: keys {sorted(set(a) ^ set(b))[:5]}"
        for key in sorted(a):
            diff = first_diff(a[key], b[key], f"{path}.{key}")
            if diff:
                return diff
        return ""
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for index, (left, right) in enumerate(zip(a, b)):
            diff = first_diff(left, right, f"{path}[{index}]")
            if diff:
                return diff
        return ""
    return "" if a == b else f"{path}: {a!r} != {b!r}"


def link_gitignored(root: Path, target: Path) -> None:
    for name in ("states", "scratch", ".venv", "rom", "roms"):
        source = root / name
        if source.exists() and not (target / name).exists():
            (target / name).symlink_to(source.resolve())


def make_base(root: Path) -> Path:
    parent = Path(tempfile.mkdtemp(prefix="pokellmon-solver-base-"))
    worktree = parent / "wt"
    subprocess.run(["git", "worktree", "add", "--detach", str(worktree),
                    BASE_COMMIT], cwd=str(root), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    link_gitignored(root, worktree)
    return worktree


def remove_base(root: Path, worktree: Path) -> None:
    subprocess.run(["git", "worktree", "remove", "--force", str(worktree)],
                   cwd=str(root), stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    shutil.rmtree(worktree.parent, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", default="")
    parser.add_argument("--root", default="")
    parser.add_argument("--base", default="")
    args = parser.parse_args()
    if args.worker:
        root = Path(args.root) if args.root else Path(__file__).resolve().parents[1]
        data = worker(root)
        Path(args.worker).write_text(json.dumps(
            data, sort_keys=True, separators=(",", ":")))
        return 0

    root = Path(__file__).resolve().parents[1]
    script = Path(__file__).resolve()
    temp = Path(tempfile.mkdtemp(prefix="pokellmon-solver-off-"))
    base_worktree = None
    try:
        if args.base:
            base_worktree = Path(args.base).resolve()
        else:
            base_worktree = make_base(root)
        current = run_worker(script, root, temp / "current.json")
        base = run_worker(script, base_worktree, temp / "base.json")
        ok = True
        sections = [
            ("scenarios", "scenario JSON", len(current["scenarios"])),
            ("solved", "solver output on fixed scenarios",
             len(current["solved"])),
            ("label_summary", "solver label battle summary", 1),
            ("label_rows", "solver label rows and prompts", 1),
        ]
        for key, label, count in sections:
            same = current[key] == base[key]
            ok &= same
            detail = "identical" if same else first_diff(
                base[key], current[key], key)
            print(f"{'PASS' if same else 'FAIL'} {label}: {count} "
                  f"{'cases' if count != 1 else 'case'}, {detail}")
        off = not any(current["flags"].values())
        print(f"{'PASS' if off else 'FAIL'} both switches off "
              f"(flags {current['flags']})")
        ok &= off
        print(f"{'PASS' if ok else 'FAIL'} solver_catch_off: "
              f"{'all sections identical to ' + BASE_COMMIT if ok else 'DIFFERS from ' + BASE_COMMIT}")
        return 0 if ok else 1
    finally:
        shutil.rmtree(temp, ignore_errors=True)
        if base_worktree is not None and not args.base:
            remove_base(root, base_worktree)


if __name__ == "__main__":
    raise SystemExit(main())
