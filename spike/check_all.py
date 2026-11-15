"""Run every project check and write spike/check_results.txt.

The individual checks use Emu(strict=True); the 4-minute route replay is skipped
unless --full is passed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "spike/check_results.txt"
STATES = ROOT / "states"


def run(script: str, *args: str, timeout: int = 900) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, str(ROOT / script), *args],
        cwd=ROOT, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, timeout=timeout)
    return proc.returncode, proc.stdout


def key_line(output: str, pattern: str) -> str:
    for line in output.splitlines():
        if re.search(pattern, line):
            return line.strip()
    return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true",
                        help="also replay the 4-minute continuous route")
    args = parser.parse_args()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            text=True, stdout=subprocess.PIPE).stdout.strip()
    lines = [
        f"timestamp: {dt.datetime.now().isoformat(timespec='seconds')}",
        f"commit: {commit}",
        f"python: {sys.version.split()[0]}",
        f"full: {args.full}",
    ]
    passed = True

    def record(name: str, ok: bool, key: str) -> None:
        nonlocal passed
        passed = passed and ok
        lines.append(f"{name}: {'PASS' if ok else 'FAIL'}  {key}")

    if not (STATES / "synth_menu.state").exists():
        code, out = run("spike/make_fixtures.py")
        lines.append(f"fixture_setup: {'PASS' if code == 0 else 'FAIL'}  non-strict setup")

    code, out = run("spike/nav_check.py")
    count = sum(1 for line in out.splitlines() if " True " in line)
    record("nav_check", code == 0 and "T3 gate: PASS" in out,
           f"T3 gate PASS, {count} checks")

    code, out = run("spike/tool_check.py")
    true_count = sum(1 for line in out.splitlines() if " True " in line)
    record("tool_check", code == 0 and " False" not in out
           and "strict mode blocks writes and snapshots True" in out,
           f"{true_count} checks, no False")

    code, out = run("spike/eval_battle.py", "--policy", "first")
    line = key_line(out, r"policy first:")
    record("eval_battle", code == 0 and "legal 5/5" in line, line)

    code, out = run("spike/determinism.py", "--replay", "both", "--runs", "1",
                    "--out", str(STATES / "check_determinism.json"))
    battle = key_line(out, r"^battle:")
    intro = key_line(out, r"^intro:")
    record("determinism", code == 0 and "identical True" in battle
           and "identical True" in intro, f"{battle} | {intro}")

    for script, label, marker in [
            ("spike/text_check.py", "text_check", "T5 text: PASS"),
            ("spike/world_check.py", "world_check", "H1 world: PASS"),
            ("spike/journal_check.py", "journal_check", "H2 journal: PASS"),
            ("spike/observation_check.py", "observation_check",
             "H3 observation: PASS")]:
        code, out = run(script)
        record(label, code == 0 and marker in out, marker)

    code, out = run("spike/route_breakdown.py")
    line = key_line(out, r"^rows ")
    record("route_breakdown", code == 0, line)

    if args.full:
        code, out = run("spike/replay_route.py", timeout=900)
        line = key_line(out, r"^checks:")
        record("route_replay", code == 0 and "False" not in line, line)
    else:
        lines.append("route_replay: SKIP (use --full)")

    lines.append(f"summary: {'PASS' if passed else 'FAIL'}")
    RESULTS.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
