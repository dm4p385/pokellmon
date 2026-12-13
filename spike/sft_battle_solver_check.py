"""Red/green checks for the solver label mode (gen_sft_battle.py play-solver).

    .venv/bin/python spike/sft_battle_solver_check.py

PASS/FAIL lines, exit 1 on any FAIL:

- labels: three short scenarios played by the solver (30 draws, 2 decisions)
  into a temp folder. Every written decision's label is a tool call the
  harness accepts and it reads back as the stored action; the action is the
  label best; the stored scores, rank and best recompute from the decision's
  prefix; the prompt re-renders byte for byte; every record is informative,
  and an item label only wins through the wins test.
- potion_gate: on a battle where every action wins every draw and the potion
  ends with more HP, the ungated rank puts the potion first (red control) but
  the label is not an item, and the potion is not wrong through HP. On paired
  draws where the potion leads by 10 points but the sign test does not reject
  (red control: the plain judge picks it), it is demoted; where it leads by 40
  points with one-sided discordance it stays.
- resumability: a battle interrupted after its first decision (the solver
  raises) leaves no final file; a rerun replays it and writes the same
  decisions as a clean run.
- strategic_export: synthetic decision records (no simulation) check the
  export flags: run-only is not strategic, a wrong fight action is, an
  HP-only label is flagged and a significant win lead is not, and the
  run-only sample is capped at 20% and deterministic.

Nothing is written outside temp folders.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gen_sft_battle as gen  # noqa: E402
from battle_solver import judge, rank_of, solve_battle, win_rule  # noqa: E402
from battle_solver_check import POTION, trainer  # noqa: E402

from pokellmon.output import validate_tool_call  # noqa: E402
from pokellmon.prompts import TOOL_SETS  # noqa: E402

CHECK_SEEDS = (21000, 21001, 21002)   # not used by any training set
CHECK_DRAWS = 30                     # small: the check runs in seconds
RESULTS: list[tuple[str, bool]] = []


def report(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, ok))
    print(f"{'PASS' if ok else 'FAIL'} {name}"
          f"{': ' + detail if detail else ''}", flush=True)
    return ok


# -- labels ------------------------------------------------------------------

def label_check() -> None:
    folder = Path(tempfile.mkdtemp(prefix="solverlabels_"))
    problems: list[str] = []
    try:
        for seed in CHECK_SEEDS:
            gen.play_solver_seed(seed, draws=CHECK_DRAWS, max_decisions=2,
                                 out_dir=folder, log=lambda _: None)
        decisions, battles = gen.load_solver(folder)
        if not decisions:
            report("labels", False, f"no decisions written in {folder}")
            return
        for record in decisions:
            where = f"seed {record['seed']} index {record['index']}"
            solver = record["solver"]
            if solver["draws"] != CHECK_DRAWS or solver["depth"] != 2:
                problems.append(f"{where}: settings {solver['draws']} draws, "
                                f"depth {solver['depth']}")
            _, error = validate_tool_call(
                record["label"], situation=record["situation"],
                offered=TOOL_SETS[record["situation"]])
            if error is not None:
                problems.append(f"{where}: label rejected: {error}")
                continue
            if not gen.labels_match(record["action"], record["label"]):
                problems.append(f"{where}: label reads back as "
                                f"{gen.label_action(record['label'])}")
            if record["action"] != solver["label_best"]:
                problems.append(f"{where}: action is not the label best")
            if not record["informative"] or not solver["wrong"]:
                problems.append(f"{where}: written but not informative")
            # The stored solver result recomputes from the decision's prefix.
            result = gen.solve_decision(gen.make_scenario(record["seed"]),
                                        record["choices_before"],
                                        CHECK_DRAWS, 2)
            verdict = gen.solver_verdict(result["actions"],
                                         result["draws_by_action"])
            if result["rank"] != solver["rank"] or \
                    result["best"] != solver["best"]:
                problems.append(f"{where}: stored rank/best differ")
            if verdict["best"] != record["action"]:
                problems.append(f"{where}: recomputed label "
                                f"{verdict['best']} differs")
            scores = {action: dict(stats, win_rate=round(
                          stats["wins"] / max(1, stats["draws"]), 4))
                      for action, stats in result["scores"].items()}
            if scores != solver["scores"]:
                problems.append(f"{where}: stored scores differ")
            if record["action"].startswith("item:"):
                non_items = [action for action in result["rank"]
                             if not action.startswith("item:")]
                if non_items and win_rule(non_items[0], record["action"],
                                          result["draws_by_action"]) is None:
                    problems.append(f"{where}: item label is not "
                                    "significantly better on wins")
            if gen.replay_prompt(gen.make_scenario(record["seed"]),
                                 record["replies_before"]) != record["prompt"]:
                problems.append(f"{where}: prompt does not re-render")
        report("labels", not problems,
               f"{len(decisions)} decisions from {len(battles)} battles"
               + (f"; {problems[:3]}" if problems else ""))
    finally:
        shutil.rmtree(folder)


# -- the potion gate ---------------------------------------------------------

def draw(win: bool) -> dict:
    return {"outcome": "won" if win else "lost", "fought_hp": 0.5,
            "turns": 3, "items": 0}


def paired(shared: int, potion_only: int, move_only: int,
           draws: int = 100) -> dict:
    """Paired draws by outcome: ``shared`` draws both win, then
    ``potion_only`` draws only the potion wins, then ``move_only`` draws only
    the move wins, the rest both lose."""
    potion = set(range(shared + potion_only))
    move = set(range(shared)) | set(range(shared + potion_only,
                                         shared + potion_only + move_only))
    return {"fight:1": [draw(i in move) for i in range(draws)],
            "item:POTION": [draw(i in potion) for i in range(draws)]}


def potion_gate() -> None:
    # (a) A battle where every action wins every draw and the potion ends
    # with more HP: the HP tie-break alone would make it best.
    factory = trainer([("SQUIRTLE", 14, ["TACKLE"], 20)],
                      [("RATTATA", 10, ["TACKLE"])], bag={POTION: 2})
    result = solve_battle(factory, (), draws=50, depth=2)
    actions = result["actions"]
    position = {action: index for index, action in enumerate(actions)}
    ungated = sorted(actions,
                     key=lambda a: rank_of(result["scores"][a], position[a]),
                     reverse=True)
    verdict = gen.solver_verdict(actions, result["draws_by_action"])
    item = next(action for action in actions if action.startswith("item:"))
    report("potion_gate (HP only)", ungated[0] == item
           and not verdict["best"].startswith("item:")
           and "hp" not in (verdict["wrong"].get(item) or {}),
           f"ungated first {ungated[0]}, label {verdict['best']}, potion "
           f"wrong {verdict['wrong'].get(item)}")

    # (b) A 10 point win lead the sign test does not confirm: demoted. The
    # plain judge is the red control (it picks the potion).
    draws = paired(shared=50, potion_only=30, move_only=20)
    raw = judge(["fight:1", "item:POTION"], draws)
    gated = gen.solver_verdict(["fight:1", "item:POTION"], draws)
    report("potion_gate (not significant)",
           raw["best"] == "item:POTION" and gated["best"] == "fight:1",
           f"judge best {raw['best']}, label {gated['best']}")

    # (c) A 40 point lead with one-sided discordance: the potion stays.
    draws = paired(shared=40, potion_only=40, move_only=0)
    gated = gen.solver_verdict(["fight:1", "item:POTION"], draws)
    report("potion_gate (significant wins)", gated["best"] == "item:POTION",
           f"label {gated['best']}")


# -- the strategic export ----------------------------------------------------

def synthetic(seed: int, index: int = 0, label: str = "fight:1",
              wins: dict | None = None, wrong: dict | None = None,
              hp: dict | None = None, draws: int = 200) -> dict:
    """A solver decision record shaped like the stored ones, no simulation:
    per-action wins (default: the fighting actions win every draw), fought HP
    and the solver's wrong map."""
    wins = wins or {"fight:1": draws, "fight:2": draws, "run": 0}
    hp = hp or {}
    scores = {action: {"draws": draws, "wins": won,
                       "hp": hp.get(action, 0.5),
                       "win_rate": won / draws}
              for action, won in wins.items()}
    return {"kind": "decision", "seed": seed, "index": index,
            "actions": list(scores), "action": label,
            "label": gen.render_action(label), "kept": True,
            "informative": bool(wrong),
            "solver": {"draws": draws, "scores": scores,
                       "wrong": wrong or {}, "best": label,
                       "label_best": label}}


def strategic_export() -> None:
    run_wrong = {"run": {"wins": {}}}
    # Only run is wrong: teaches "do not run", not strategy.
    flags = gen.decision_flags(synthetic(1, wrong=run_wrong))
    report("strategic (run only)", not flags["strategic"]
           and flags["run_only"], str(flags))
    # A fight action is wrong: a real choice.
    flags = gen.decision_flags(synthetic(
        2, wrong={"fight:2": {"wins": {}}, **run_wrong}))
    report("strategic (fight wrong)", flags["strategic"]
           and not flags["run_only"], str(flags))
    # Every fighting action wins 200/200 and the label is the highest HP:
    # the pick is HP-only.
    flags = gen.decision_flags(synthetic(
        3, label="switch:2", wins={"fight:1": 200, "fight:2": 200,
                                   "switch:2": 200, "run": 0},
        hp={"fight:1": 0.83, "fight:2": 0.85, "switch:2": 0.90},
        wrong=run_wrong))
    report("hp_only_pick (HP decides)", flags["hp_only_pick"], str(flags))
    # The label wins 100 draws more than the next action: a real win lead.
    flags = gen.decision_flags(synthetic(
        4, wins={"fight:1": 200, "fight:2": 100, "run": 0},
        wrong=run_wrong))
    report("hp_only_pick (wins decide)", not flags["hp_only_pick"], str(flags))
    # 8 strategic and 20 run-only records: at most 20% of the file is
    # run-only, sorted by (seed, index) and taken every k-th, so the same
    # input in any order gives the same file.
    records = ([synthetic(seed, wrong={"fight:2": {"wins": {}}})
                for seed in range(8)]
               + [synthetic(seed, wrong=run_wrong)
                  for seed in range(100, 120)])
    first = gen.strategic_train_set(records)
    again = gen.strategic_train_set(list(reversed(records)))
    picked = [d["seed"] for d in first
              if gen.decision_flags(d)["run_only"]]
    share = len(picked) / max(1, len(first))
    report("strategic cap (20%)",
           len(picked) == 2 and share <= gen.RUN_ONLY_SHARE
           and picked == [100, 110]
           and [d["seed"] for d in first] == [d["seed"] for d in again],
           f"{len(picked)} run-only of {len(first)} ({share:.0%}), picked "
           f"{picked}, deterministic "
           f"{[d['seed'] for d in first] == [d['seed'] for d in again]}")


# -- resumability ------------------------------------------------------------

def _decisions(lines: list[str]) -> list[dict]:
    rows = [json.loads(line) for line in lines]
    return [{k: v for k, v in row.items() if k != "seconds"}
            for row in rows if row["kind"] == "decision"]


def resumability() -> None:
    root = Path(tempfile.mkdtemp(prefix="solverresume_"))
    seed = 21000   # writes 3 decisions at these settings
    try:
        clean_dir, resume_dir = root / "clean", root / "resume"
        gen.play_solver_seed(seed, draws=20, max_decisions=3,
                             out_dir=clean_dir, log=lambda _: None)
        clean = _decisions(
            (clean_dir / f"{seed}.jsonl").read_text().splitlines())
        real = gen.solve_decision
        calls = {"n": 0}

        def interrupted(*args, **kwargs):
            if calls["n"] >= 1:
                raise RuntimeError("interrupted for the check")
            calls["n"] += 1
            return real(*args, **kwargs)

        gen.solve_decision = interrupted
        was_interrupted = False
        try:
            gen.play_solver_seed(seed, draws=20, max_decisions=3,
                                 out_dir=resume_dir, log=lambda _: None)
        except RuntimeError:
            was_interrupted = True
        finally:
            gen.solve_decision = real
        no_final = not (resume_dir / f"{seed}.jsonl").exists()
        leftovers = sorted(path.name for path in resume_dir.iterdir())
        gen.play_solver_seed(seed, draws=20, max_decisions=3,
                             out_dir=resume_dir, log=lambda _: None)
        replayed = _decisions(
            (resume_dir / f"{seed}.jsonl").read_text().splitlines())
        report("resumability",
               was_interrupted and no_final and bool(clean)
               and replayed == clean,
               f"interrupted {was_interrupted}, final before rerun "
               f"{not no_final}, leftovers {leftovers}, "
               f"{len(replayed)} replayed vs {len(clean)} clean decisions, "
               f"same {replayed == clean}")
    finally:
        shutil.rmtree(root)


if __name__ == "__main__":
    label_check()
    potion_gate()
    strategic_export()
    resumability()
    failed = [name for name, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)
