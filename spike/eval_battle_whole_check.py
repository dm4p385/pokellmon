"""Checks for eval_battle_whole (E5): seeds, the bootstrap, the calibration
arms on one scenario, reply parsing, and the LLM arm's replay/resume with a
stubbed client (no model is called).

    .venv/bin/python spike/eval_battle_whole_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import eval_battle_whole as e  # noqa: E402
from battle_solver import play_policy  # noqa: E402
from gen_sft_battle import make_scenario  # noqa: E402

SCRATCH = Path(__file__).resolve().parents[1] / "scratch" / "battle_whole_check"
PASSED = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASSED
    if not condition:
        raise AssertionError(f"{name} failed{f': {detail}' if detail else ''}")
    PASSED += 1
    print(f"ok {name}")


def check_seeds() -> None:
    check("seeds: the E5 range expands",
          e.parse_range("910000-910002") == [910000, 910001, 910002])
    for bad in ("899999-910001", "1000000", "0-5"):
        try:
            e.parse_range(bad)
        except ValueError:
            check(f"seeds: {bad} is refused", True)
        else:
            check(f"seeds: {bad} is refused", False)


def check_bootstrap() -> None:
    values = [0.0, 0.0, 1.0, 1.0]
    result = e.bootstrap(values, [0.0] * len(values))
    check("bootstrap: the mean", abs(result["mean"] - 0.5) < 1e-9)
    check("bootstrap: the CI brackets the mean",
          result["lo"] <= result["mean"] <= result["hi"])
    paired = e.bootstrap(values, [1.0, 2.0, 3.0, 4.0])
    check("bootstrap: the paired difference",
          abs(paired["diff"] - 2.5) < 1e-9)


def check_arms() -> None:
    scenario = make_scenario(910000)
    played = {arm: play_policy(scenario, policy)
              for arm, policy in (("rule", "greedy"), ("heal", "heal"),
                                  ("random", "random"))}
    for arm, metrics in played.items():
        check(f"arms: {arm} returns finite metrics",
              0.0 <= metrics["fought_hp"] <= 1.0 and metrics["turns"] >= 0
              and isinstance(metrics["won"], bool))
    check("arms: random is reproducible",
          play_policy(scenario, "random") == played["random"])
    check("split: an empty record has no rows",
          e._split_rows(scenario, []) == [])
    point = {"situation": "battle_menu", "actions": ["fight:1", "run"],
             "active_index": 0}
    check("replies: an offered action maps",
          e.reply_action("fight(1)", point) == "fight:1")
    check("replies: an unoffered action does not",
          e.reply_action("switch(2)", point) is None)


def check_model_replay() -> None:
    """One whole battle with a stubbed client, then a resume: the stored
    decisions replay and the stub is never asked again.

    Seed 910010 is used because its battle completes through the harness with
    the rule's replies (most scenarios open the party screen, which the
    simulator cannot read during its fade, so they end refused).
    """
    seed = 910010
    SCRATCH.mkdir(parents=True, exist_ok=True)
    path = SCRATCH / "results_stub.jsonl"
    path.unlink(missing_ok=True)
    calls = []

    def stub(prompt: str, arm: str) -> tuple[str, str]:
        calls.append(prompt)
        return "", ""

    original = e.ask
    e.ask = stub
    try:
        row = e.play_model(seed, "stub", path)
        check("model arm: one battle finishes with the stub",
              row["kind"] == "battle" and not row["error"], str(row))
        check("model arm: an empty reply is counted as invalid",
              row["invalid"] == row["decisions"] and row["decisions"] > 0,
              str(row))
        check("model arm: the stub was asked at least once", len(calls) > 0)
        stored = [line for line in path.read_text().splitlines()
                  if json.loads(line)["kind"] == "decision"]
        # Drop the battle row: a resume replays the stored decisions.
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        path.write_text("".join(
            json.dumps(r) + "\n" for r in rows if r["kind"] != "battle"))

        def never(prompt: str, arm: str) -> tuple[str, str]:
            raise AssertionError("the resume asked the model again")

        e.ask = never
        resumed = e.play_model(seed, "stub", path)
        check("model arm: the resume replays every stored decision",
              len(stored) == resumed["decisions"]
              and not resumed["error"], str(resumed))
    finally:
        e.ask = original


def check_invalid_reply() -> None:
    """An unparsed reply is counted and the battle goes on by the rule."""
    path = SCRATCH / "results_bad.jsonl"
    path.unlink(missing_ok=True)
    original = e.ask
    e.ask = lambda prompt, arm: ("banana", "")
    try:
        row = e.play_model(910008, "bad", path)
        check("model arm: an invalid reply is counted, not fatal",
              row["kind"] == "battle" and row["invalid"] > 0, str(row))
    finally:
        e.ask = original


def main() -> None:
    check_seeds()
    check_bootstrap()
    check_arms()
    check_model_replay()
    check_invalid_reply()
    print(f"\n{PASSED} checks passed")


if __name__ == "__main__":
    main()
