"""Checks for eval_battle_whole (E5): seeds, the bootstrap, the calibration
arms on one scenario, reply parsing, and the LLM arm's replay/resume with a
stubbed client (no model is called).

    .venv/bin/python spike/eval_battle_whole_check.py
"""
from __future__ import annotations

import contextlib
import io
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
    heal_run = play_policy(scenario, "heal_run")
    check("arms: heal_run returns finite metrics",
          0.0 <= heal_run["fought_hp"] <= 1.0 and heal_run["turns"] >= 0)
    check("arms: survived is a win or a run, not a loss",
          e.survived({"won": True}) == 1.0
          and e.survived({"won": False, "outcome": "ran"}) == 1.0
          and e.survived({"won": False, "outcome": "lost"}) == 0.0)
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


def check_split_stats() -> None:
    """The strategy split's per-arm table: only split scenarios count, the
    paired differences are against the rule and the solver, and an arm with
    one seed reports n=1."""
    def seed(number: int, split: bool, won: dict[str, bool]) -> dict:
        arms = {arm: {"won": value, "fought_hp": 0.5, "items": 0, "turns": 2}
                for arm, value in won.items()}
        return {"seed": number, "arms": arms, "solver_vs_rule": split,
                "split": []}

    rows = [
        seed(1, True, {"random": False, "rule": False, "heal": True,
                       "solver": True}),
        seed(2, True, {"random": True, "rule": False, "heal": True,
                       "solver": True}),
        seed(3, False, {"random": False, "rule": False, "heal": False,
                        "solver": False})]
    models = {"llm": {1: {"won": True}, 2: {"won": False}}}
    stats = {stat["arm"]: stat for stat in e.split_stats(rows, models)}
    check("split stats: only split scenarios count",
          stats["random"]["n"] == 2 and stats["rule"]["n"] == 2)
    check("split stats: solver vs rule paired diff is 100%",
          abs(stats["solver"]["rule"]["diff"] - 1.0) < 1e-9)
    check("split stats: the LLM arm pairs on both seeds",
          stats["llm"]["n"] == 2 and abs(stats["llm"]["mean"] - 0.5) < 1e-9)
    check("split stats: survived counts a run as survival",
          abs(stats["random"]["surv_mean"] - 0.5) < 1e-9
          and abs(stats["heal"]["surv_mean"] - 1.0) < 1e-9
          and stats["heal"]["surv_rule"] is not None)
    stats = {stat["arm"]: stat
             for stat in e.split_stats(rows, {"llm": {1: {"won": True}}})}
    check("split stats: a one-seed LLM arm reports n=1",
          stats["llm"]["n"] == 1 and stats["llm"]["rule"] is not None)


def check_partial_report() -> None:
    """The report runs on a partly finished play: two of four seeds cached,
    one cached row of another code id, and an LLM arm on one seed."""
    root = SCRATCH / "partial"
    cache = root / "seeds"
    cache.mkdir(parents=True, exist_ok=True)
    scenario = make_scenario(910000)

    def seed_row(seed: int, split: bool, code: str = "synthetic") -> dict:
        arms = {arm: {"won": won, "fought_hp": 0.5, "items": 0, "turns": 2}
                for arm, won in (("random", False), ("rule", False),
                                 ("heal", True), ("solver", True))}
        rows = [{"index": 0, "solver": "fight:2", "rule": "fight:1",
                 "solver_wins": 0.8 if split else 0.45, "rule_wins": 0.4,
                 "errors": 0}]
        return {"seed": seed, "code": code, "draws": 10, "depth": 2,
                "trainer": False, "player": scenario["player"],
                "enemy": scenario["enemy"], "arms": arms, "split": rows,
                "split_max": 0.4 if split else 0.05,
                "solver_vs_rule": split}

    for seed, split, code in ((910000, True, "synthetic"),
                              (910001, False, "synthetic"),
                              (910002, False, "other")):
        (cache / f"{seed}.json").write_text(json.dumps(seed_row(seed, split,
                                                               code)))
    (root / "results_llm.jsonl").write_text(json.dumps(
        {"kind": "battle", "seed": 910000, "arm": "llm", "sample": 0,
         "won": True, "fought_hp": 0.8, "items": 0, "turns": 2,
         "error": ""}) + "\n")
    old_cache, old_out = e.CACHE, e.OUT
    e.CACHE, e.OUT = cache, root
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            e.report([910000, 910001, 910002, 910003])
    finally:
        e.CACHE, e.OUT = old_cache, old_out
    text = buffer.getvalue()
    check("partial report: a missing seed is skipped, not an error",
          "2 of 4 requested scenarios (partial run)" in text, text)
    check("partial report: another code id is skipped",
          "cached rows of another code id are skipped" in text, text)
    check("partial report: the strategy split is per arm",
          "STRATEGY SPLIT: 1 of 2" in text and "llm" in text, text)


def main() -> None:
    check_seeds()
    check_bootstrap()
    check_arms()
    check_split_stats()
    check_partial_report()
    check_model_replay()
    check_invalid_reply()
    print(f"\n{PASSED} checks passed")


if __name__ == "__main__":
    main()
