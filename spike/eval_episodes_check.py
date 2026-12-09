"""Checks for spike/eval_episodes.py (E3).

    .venv/bin/python spike/eval_episodes_check.py

PASS/FAIL lines, exit 1 on any FAIL:

- deterministic: the random and explorer arms replay a seed identically
  (the same reply, label, validity and quest progress per decision).
- refused_invalid: a reply the harness refuses is recorded as an invalid
  decision with no final label (after its one repair retry).
- refusal_cause: a world that ran dry after a refused reply is reported as a
  refusal stop (and a refused world is counted), not as plain exhaustion.
- explorer_fallback: on a seed where the old explorer (which only tried
  not-done labels) stopped after 3 decisions, the fixed explorer keeps
  playing to the decision cap instead of stopping while labels are valid.
- settings_recorded: every world line records the battle player and the
  whiteout continuation setting; an unsupported continuation is recorded as
  requested but not applied; the solver player fails clearly when
  spike/battle_solver.py is absent.
- battle_default: the default battle player is the fast solver for E3 and
  both data generators, the rule stays selectable, and the E3 world line
  records the player and the world version.
- full_mode: E3-full drives the live model path (planner and executor turns
  through BridgePolicy) and records the executor metrics.
- eval_seeds: eval_episodes accepts only 900000-999999, its default ranges
  are held out, and gen_sft_planner.parse_seeds still refuses those seeds
  for training.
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


def world_of(rows: list[dict]) -> dict:
    return next(row for row in rows if row["kind"] == "world")


def decisions(rows: list[dict]) -> list[tuple]:
    return [(row["reply"], row["label"], row["valid"], row["quest_progress"])
            for row in rows if row["kind"] == "decision"]


def replay(arm: ee.Arm, seed: int = SEED, max_decisions: int = SHORT,
           **kwargs) -> list:
    folder = Path(tempfile.mkdtemp(prefix=f"e3check_{arm.name}_"))
    try:
        ee.play_one(arm, seed, out_dir=folder, max_decisions=max_decisions,
                    log=lambda _: None, **kwargs)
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
    world = world_of(rows)
    detail = bad[0]["final_rejected"][:50] if bad else ""
    check("refused_invalid",
          bool(bad) and all(not row["valid"] and row["final_label"] is None
                            and row["final_rejected"] for row in bad),
          f"{len(bad)} decisions, stop {world['stop']!r}, {detail}")

    # A world that ran dry after a refused reply is a refusal stop, and the
    # world counts as refused.
    synthetic = ee.e3_records([
        {"kind": "decision", "step": 0, "map": "M", "trigger": "start",
         "raw": 'set_target("ZZZ")', "label": "ZZZ", "valid_first": False,
         "first_rejected": "error: not a target",
         "repair_raw": 'set_target("ZZZ")',
         "final_rejected": "error: not a target", "quest_progress": 0},
        {"kind": "world", "stop": "stopped: policy exhausted", "steps": 4,
         "decisions": 1, "battles": 0, "final_progress": 0,
         "quest_flags": []},
    ], "x", SEED)
    end = world_of(synthetic)
    check("refusal_cause",
          end["stop_cause"] == "refusal" and end["refusals"] == 1
          and end["refusal_stop"] and ee.refused_world({"world": end}),
          f"stop {end['stop']!r} -> {end['stop_cause']}, "
          f"refusals {end['refusals']}")

    # The old explorer stopped on seed 900029 after 3 decisions; the fixed one
    # keeps going while the harness has valid labels.
    folder = Path(tempfile.mkdtemp(prefix="e3check_explorer_"))
    try:
        ee.play_one(ee.make_arm("explorer"), 900029, out_dir=folder,
                    max_decisions=10, log=lambda _: None)
        rows = rows_of(folder, "explorer", 900029)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    end = world_of(rows)
    check("explorer_fallback",
          end["stop_cause"] != "exhausted" and end["decisions"] == 10,
          f"{end['decisions']} decisions, stop {end['stop_cause']}, "
          f"progress {end['progress_fraction']:.3f}")

    folder = Path(tempfile.mkdtemp(prefix="e3check_settings_"))
    try:
        ee.play_one(ee.make_arm("random"), SEED, out_dir=folder,
                    max_decisions=2, log=lambda _: None,
                    continue_after_whiteout=True)
        end = world_of(rows_of(folder, "random", SEED))
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    applied = ee.sim_options(True)[1]
    solver_error = ""
    if not ee.SOLVER_PATH.exists():
        try:
            ee.load_battle_player("solver_fast")
        except SystemExit as exc:
            solver_error = str(exc)
    check("settings_recorded",
          end["battle_player"] == "rule_battle"
          and end["continue_after_whiteout"] is True
          and end["continue_after_whiteout_applied"] is applied
          and (ee.SOLVER_PATH.exists() or "battle_solver.py" in solver_error),
          f"battle {end['battle_player']}, continuation "
          f"{end['continue_after_whiteout']} applied {applied}, solver "
          f"error {solver_error[:40]!r}")

    # The default battle player is the fast solver for E3 and for both data
    # generators, it is recorded in the lines, and the rule stays selectable.
    import inspect
    import gen_sft_executor as ge
    from pokellmon.oracle import rule_battle
    from pokellmon.sim.runner import battle_player_name
    e3_default = inspect.signature(ee.play).parameters["battle_player"].default
    planner_default = battle_player_name(gen.default_battle_player())
    executor_default = battle_player_name(ge.default_battle_player())
    rule_name = battle_player_name(rule_battle)
    folder = Path(tempfile.mkdtemp(prefix="e3check_default_"))
    try:
        ee.play_one(ee.make_arm("random"), SEED, out_dir=folder,
                    max_decisions=1, log=lambda _: None,
                    battle_player="solver_fast")
        end = world_of(rows_of(folder, "random", SEED))
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    check("battle_default",
          ee.DEFAULT_BATTLE_PLAYER == "solver_fast"
          and e3_default == "solver_fast"
          and planner_default == "solver_fast"
          and executor_default == "solver_fast"
          and rule_name == "rule_battle"
          and end["battle_player"] == "solver_fast"
          and end["worldgen_version"] == 2,
          f"E3 {e3_default!r}, planner {planner_default}, executor "
          f"{executor_default}, rule {rule_name}; world line "
          f"{end['battle_player']} worldgen v{end['worldgen_version']}")

    folder = Path(tempfile.mkdtemp(prefix="e3check_full_"))
    try:
        summary = ee.play_full_one(ee.make_full_arm("random", SEED), SEED,
                                   out_dir=folder, max_decisions=3,
                                   max_steps=150, log=lambda _: None)
        rows = rows_of(folder, "random", SEED)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    roles = {row.get("role") for row in rows if row["kind"] == "decision"}
    check("full_mode",
          roles == {"planner", "executor"} and summary["mode"] == "full"
          and summary["battle_player"] == "model"
          and "executor_invalid_rate" in summary
          and summary["model_calls"] > summary["decisions"],
          f"{summary['decisions']} planner, {summary['executor_calls']} "
          f"executor, {summary['model_calls']} model calls, stop "
          f"{summary['stop']!r}")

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
    defaults = (all(seed in ee.EVAL_SEEDS for seed in ee.E3_SEEDS)
                and ee.E3_FULL_SEEDS == ee.E3_SEEDS[:40])
    check("eval_seeds", good and rejected == 3 and guard == 2 and defaults,
          f"accepted 900000-900001; rejected {rejected}/3 outside; "
          f"training guard refused {guard}/2; default ranges held out "
          f"{defaults}")

    print("ALL PASS" if ok else "SOME FAIL")
    return 0 if ok else 1


def _bad_run() -> tuple[Path, str, int]:
    folder = Path(tempfile.mkdtemp(prefix="e3check_bad_"))
    ee.play_one(BadArm(), SEED, out_dir=folder, max_decisions=2,
                log=lambda _: None)
    return folder, "bad", SEED


if __name__ == "__main__":
    sys.exit(main())
