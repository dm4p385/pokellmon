"""Checks for spike/eval_episodes.py (E3).

    .venv/bin/python spike/eval_episodes_check.py

PASS/FAIL lines, exit 1 on any FAIL:

- deterministic: the random and explorer arms replay a seed identically
  (the same reply, label, validity and quest progress per decision).
- refused_invalid: a reply the harness refuses is recorded as an invalid
  decision with no final label (after its one repair retry).
- eval_seeds: eval_episodes accepts only 900000-999999, and
  gen_sft_planner.parse_seeds still refuses those seeds for training.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "src"))

import eval_episodes as ee  # noqa: E402
import gen_sft_planner as gen  # noqa: E402

SEED = 900000
SHORT = 5


class BadArm(ee.Arm):
    """A reply the harness must refuse: ZZZ is never a CHECKLIST label."""

    name = "bad"

    def __call__(self, prompt: str, role: str, thinking: bool) -> str:
        return 'set_target("ZZZ")'


def rows_of(folder: Path, arm: str, seed: int) -> list[dict]:
    path = folder / arm / f"{seed}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def decisions(rows: list[dict]) -> list[tuple]:
    return [(row["reply"], row["label"], row["valid"], row["quest_progress"])
            for row in rows if row["kind"] == "decision"]


def replay(arm: ee.Arm, seed: int = SEED, max_decisions: int = SHORT) -> list:
    folder = Path(tempfile.mkdtemp(prefix=f"e3check_{arm.name}_"))
    try:
        ee.play_one(arm, seed, out_dir=folder, max_decisions=max_decisions,
                    log=lambda _: None)
        return decisions(rows_of(folder, arm.name, seed))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def main() -> int:
    ok = True

    def check(label: str, good: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and good
        print(f"{label:20} {'PASS' if good else 'FAIL'} {detail}")

    for name in ("random", "explorer"):
        first = replay(ee.make_arm(name))
        second = replay(ee.make_arm(name))
        check(f"deterministic {name}", first == second and bool(first),
              f"{len(first)} decisions")

    folder, arm, seed = _bad_run()
    try:
        rows = rows_of(folder, arm, seed)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    bad = [row for row in rows if row["kind"] == "decision"]
    world = next(row for row in rows if row["kind"] == "world")
    detail = bad[0]["final_rejected"][:50] if bad else ""
    check("refused_invalid",
          bool(bad) and all(not row["valid"] and row["final_label"] is None
                            and row["final_rejected"] for row in bad),
          f"{len(bad)} decisions, stop {world['stop']!r}, {detail}")

    good = ee.parse_seeds("900000-900001") == [900000, 900001]
    rejected = 0
    for text in ("899999", "1000000", "900000-1000000"):
        try:
            ee.parse_seeds(text)
        except ValueError:
            rejected += 1
    guard = 0
    for text in ("900000", "900000-900001"):
        try:
            gen.parse_seeds(text)
        except ValueError:
            guard += 1
    check("eval_seeds", good and rejected == 3 and guard == 2,
          f"accepted 900000-900001; rejected {rejected}/3 outside; "
          f"training guard refused {guard}/2")

    print("ALL PASS" if ok else "SOME FAIL")
    return 0 if ok else 1


def _bad_run() -> tuple[Path, str, int]:
    folder = Path(tempfile.mkdtemp(prefix="e3check_bad_"))
    ee.play_one(BadArm(), SEED, out_dir=folder, max_decisions=2,
                log=lambda _: None)
    return folder, "bad", SEED


if __name__ == "__main__":
    sys.exit(main())
