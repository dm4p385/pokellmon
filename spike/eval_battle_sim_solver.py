"""E2 rekeyed by the battle solver (docs/eval-v3.md Amendment 1).

The 449 E2 states were built by ``eval_battle_sim.build`` with battle key v2's
one-step continuation as the key.  This script keeps the same 449 states and
their prompts (the same scenario, the same decision index, the same prefix
choices) and values every offered action again with the battle solver
(``battle_solver.solve_state``, 200 paired offsets, depth 2, the fixed
portfolio), judged by the solver's E1 rules with the potion gate.  Stored
model replies are rescored against the new key; no model is called.

To reach a stored decision again without trusting the solver's own play, the
battle is replayed exactly as the original build played it: the old key picks
the action at every decision (the same code), and at the stored indexes the
prompt is checked byte for byte against the stored point before the solver
runs.  A state whose prompt or offered actions differ is dropped and counted.

  rekey SEED_RANGE [WORKERS]   replay and solve the stored states (resumable,
                               one cache file per seed)
  assemble                    gather the cache into points.jsonl
  report                      old key vs new key, stored replies rescored,
                               wasted items per arm
  check                       unit checks of the scoring helpers (no game)

Output (git-ignored): states/eval/battle_sim_solver/.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from battle_solver import DEPTH, solve_state  # noqa: E402
from eval_battle_sim import (DRAWS, KEEP_PER_SCENARIO, MAX_TURNS,  # noqa: E402
                             bootstrap, hard_rows, key_state, load_points,
                             reply_action, is_correct)
from gen_sft_battle import (MAX_DECISIONS, ChoiceLog, checked_label,  # noqa: E402
                            make_scenario, normal_decision, open_runner,
                            scripted_reply)
from pokellmon.sim.game import SimEpisodeEnd, SimUnsupported  # noqa: E402
from pokellmon.sim.worldgen import generate_world, register, unregister  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "states" / "eval" / "battle_sim_solver"
CACHE = OUT / "seeds"
POINTS = OUT / "points.jsonl"
RESULTS_DIR = ROOT / "states" / "eval"
CALIBRATION = ("random (expected)", "fight(1)", "rule_battle")


# -- the key comparison -------------------------------------------------------

def wasted_item(action: str | None, scores: dict) -> bool:
    """An item reply where a non-item action has at least the same win rate
    (Amendment 1's wasted-items rule; the potion gate is not consulted, the
    raw win rate is)."""
    if action is None or not action.startswith("item:") \
            or action not in scores:
        return False
    wins = scores[action]["wins"]
    return any(stats["wins"] >= wins for name, stats in scores.items()
               if not name.startswith("item:"))


def over_cautious(action: str | None, row: dict) -> bool:
    """A reply is over-cautious when the reply's action is an offered action
    that does not start with ``fight:`` (so ``item:...``, ``switch:...`` or
    ``run``), the solver's ``row["best"]`` starts with ``fight:``, and the
    reply's action is in ``row["wrong"]`` (the solver's significantly-worse
    list)."""
    if action is None or action.startswith("fight:") \
            or action not in row["actions"]:
        return False
    return row["best"].startswith("fight:") and action in row["wrong"]


def rescore(action: str | None, point: dict, wrong: list[str]) -> bool:
    """A reply is correct under a key when it is an offered action and not
    one of the key's wrong actions (eval_battle_sim.is_correct)."""
    return (action is not None and action in point["actions"]
            and action not in set(wrong))


# -- replay one seed ----------------------------------------------------------

def rekey_state(scenario: dict, prefix: list[str], point: dict,
                prompt: str) -> dict:
    """The solver's key of one stored state, or the reason it is dropped."""
    row = {"kind": "rekey", "id": point["id"], "seed": point["seed"],
           "index": point["index"], "trainer": point["trainer"],
           "party_size": point["party_size"],
           "enemy_party_size": point["enemy_party_size"],
           "situation": point["situation"], "prompt": prompt,
           "prompt_matches": prompt == point["prompt"],
           "actions": point["actions"], "old": {
               "scores": point["scores"], "rank": point["rank"],
               "best": point["best"], "wrong": point["wrong"]}}
    if not row["prompt_matches"]:
        row["status"] = "prompt mismatch"
        return row
    started = time.monotonic()
    result = solve_state(scenario, prefix, draws=DRAWS, depth=DEPTH)
    row["seconds"] = round(time.monotonic() - started, 1)
    if "best" not in result:
        row["status"] = f"unsupported: {result.get('unsupported')}"
        return row
    if list(result["actions"]) != list(point["actions"]):
        row["status"] = (f"actions mismatch: solver {result['actions']} != "
                         f"stored {point['actions']}")
        return row
    row.update(status="ok", scores=result["scores"], rank=result["rank"],
               best=result["best"], wrong=sorted(result["wrong"]),
               wrong_detail=result["wrong"], draws=result["draws"],
               depth=result["depth"], policies=result["policies"],
               informative=result["informative"])
    return row


def replay_seed(seed: int, points: list[dict]) -> tuple[list[dict], dict]:
    """Replay one E2 scenario as its build did and rekey its stored states."""
    by_index = {point["index"]: point for point in points}
    scenario = make_scenario(seed)
    world = generate_world(seed)
    register(world)
    rows: list[dict] = []
    summary = {"kind": "summary", "seed": seed, "decisions": 0,
               "stored": len(points), "rekeyed": 0, "dropped": Counter()}
    sim_runner = None
    started = time.monotonic()
    try:
        sim_runner, game = open_runner(scenario, world, max_turns=MAX_TURNS)
        with ChoiceLog(game.battle) as log_choices:
            stuck = 0
            while True:
                turn = sim_runner.next_turn()
                if turn["kind"] != "executor":
                    break
                if stuck > 4:
                    break
                situation = game.state()["situation"]
                consumed = len(log_choices.choices)
                label = None
                if normal_decision(game, situation) and \
                        summary["decisions"] < MAX_DECISIONS:
                    index = summary["decisions"]
                    summary["decisions"] += 1
                    prefix = list(log_choices.choices)
                    if index in by_index:
                        row = rekey_state(scenario, prefix, by_index[index],
                                          turn["prompt"])
                        rows.append(row)
                        if row.get("status") == "ok":
                            summary["rekeyed"] += 1
                        else:
                            summary["dropped"][row.get("status", "?")] += 1
                    key = key_state(scenario, prefix, DRAWS)
                    if "scores" in key and key["best"] != "fight:struggle":
                        label = checked_label(key["best"], situation)
                feed = (label if label is not None
                        and label.split("(")[0] in ("fight", "run", "switch")
                        else scripted_reply(game, situation))
                if len(log_choices.choices) != consumed:
                    raise RuntimeError("the label ran a turn before it was fed")
                sim_runner.apply_executor_reply(feed)
                stuck = stuck + 1 if len(log_choices.choices) == consumed else 0
                if game.battle is None:
                    break
                if summary["decisions"] >= MAX_DECISIONS:
                    break
    except (SimUnsupported, SimEpisodeEnd) as exc:  # a refusal, not a bug
        summary["stop"] = f"refused: {exc}"
    finally:
        if sim_runner is not None:
            sim_runner.close()
        unregister(world)
    summary["seconds"] = round(time.monotonic() - started, 1)
    summary["dropped"] = dict(summary["dropped"])
    return rows, summary


def seed_job(seed: int, points: list[dict]) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{seed}.jsonl"
    if path.exists():
        return {"seed": seed, "cached": True}
    try:
        rows, summary = replay_seed(seed, points)
    except Exception:  # noqa: BLE001 - one battle's bug, recorded
        traceback.print_exc()
        summary = {"kind": "summary", "seed": seed, "stop": "error",
                   "error": traceback.format_exc()[-500:]}
        rows = []
    partial = path.with_suffix(".jsonl.tmp")
    with partial.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
        handle.write(json.dumps(summary) + "\n")
    partial.rename(path)
    return summary


# -- commands -----------------------------------------------------------------

def parse_seed_range(text: str | None) -> list[int]:
    if text is None:
        return sorted({point["seed"] for point in load_points()})
    seeds = []
    for part in text.split(","):
        low, _, high = part.partition("-")
        seeds += list(range(int(low), int(high or low) + 1))
    return seeds


def rekey(seeds: list[int], workers: int) -> None:
    points = load_points()
    by_seed: dict[int, list[dict]] = {}
    for point in points:
        by_seed.setdefault(point["seed"], []).append(point)
    seeds = [seed for seed in seeds if seed in by_seed]
    todo = [seed for seed in seeds if not (CACHE / f"{seed}.jsonl").exists()]
    print(f"{len(seeds) - len(todo)} cached, {len(todo)} to replay, "
          f"{workers} workers, {DRAWS} draws, depth {DEPTH}", flush=True)
    if not todo:
        return
    with cf.ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(seed_job, seed, by_seed[seed]): seed
                   for seed in todo}
        for done, future in enumerate(cf.as_completed(futures), 1):
            try:
                result = future.result()
            except Exception:  # noqa: BLE001 - one seed's failure, logged
                traceback.print_exc()
                continue
            print(f"[{done}/{len(todo)}] seed {futures[future]}: "
                  f"rekeyed {result.get('rekeyed')} dropped "
                  f"{result.get('dropped')} {result.get('seconds')} s",
                  flush=True)


def assemble() -> list[dict]:
    rows = []
    for path in sorted(CACHE.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["kind"] == "rekey":
                rows.append(row)
    rows.sort(key=lambda row: (row["seed"], row["index"]))
    OUT.mkdir(parents=True, exist_ok=True)
    POINTS.write_text("".join(json.dumps(row) + "\n" for row in rows))
    ok = [row for row in rows if row.get("status") == "ok"]
    dropped = Counter(row.get("status", "?").split(":")[0] for row in rows
                      if row.get("status") != "ok")
    print(f"{len(ok)} rekeyed of {len(rows)} stored states, dropped "
          f"{dict(dropped)} -> {POINTS}")
    return rows


def stored_replies() -> dict[str, dict[str, list[dict]]]:
    """arm -> state id -> the stored reply rows of that arm.

    Every ``battle_sim_results_<arm>.jsonl`` under ``states/eval`` is read
    (subq, qwen, deepseek, ...), so a newly collected arm appears without a
    code change.  A provider error is not an answer and is skipped.
    """
    rows: dict[str, dict[str, list[dict]]] = {}
    for path in sorted(RESULTS_DIR.glob("battle_sim_results_*.jsonl")):
        arm = path.stem.removeprefix("battle_sim_results_")
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if not row.get("error"):
                rows.setdefault(arm, {}).setdefault(row["id"], []).append(row)
    return rows


def reply_summary(replies: dict) -> list[str]:
    """One line per stored arm: states, samples and the commits it ran at."""
    lines = []
    for arm in sorted(replies):
        by_id = replies[arm]
        samples = sum(len(taken) for taken in by_id.values())
        commits = sorted({row.get("commit", "?")
                          for taken in by_id.values() for row in taken})
        lines.append(f"  replies {arm}: {len(by_id)} states, {samples} "
                     f"replies, commit {commits}")
    return lines


def _pick(point: dict, arm: str) -> str | None:
    """A named calibration pick, with the scripted executor's fallback to the
    first offered fight action."""
    if arm == "rule_battle":
        return point.get("rule_pick")
    fights = [action for action in point["actions"]
              if action.startswith("fight:")]
    if "fight:1" in point["actions"]:
        return "fight:1"
    return fights[0] if fights else None


def arm_table(subset: list[dict], original: dict,
              replies: dict) -> dict[str, dict[str, dict[str, float]]]:
    """old/new -> arm -> state id -> score (the mean over a model arm's
    samples; one value for the calibration arms)."""
    arms = list(CALIBRATION) + sorted(replies)
    table: dict[str, dict[str, dict[str, float]]] = {
        "old": {arm: {} for arm in arms},
        "new": {arm: {} for arm in arms}}
    for row in subset:
        point = original[row["id"]]
        for arm in arms:
            if arm in replies:
                taken = replies[arm].get(row["id"]) or []
                if not taken:
                    continue
                actions = [reply_action(reply["reply"], point)
                           for reply in taken]
                table["old"][arm][row["id"]] = sum(
                    float(rescore(a, point, row["old"]["wrong"]))
                    for a in actions) / len(actions)
                table["new"][arm][row["id"]] = sum(
                    float(rescore(a, point, row["wrong"]))
                    for a in actions) / len(actions)
            elif arm == "random (expected)":
                table["old"][arm][row["id"]] = sum(
                    float(rescore(a, point, row["old"]["wrong"]))
                    for a in point["actions"]) / len(point["actions"])
                table["new"][arm][row["id"]] = sum(
                    float(rescore(a, point, row["wrong"]))
                    for a in point["actions"]) / len(point["actions"])
            else:
                pick = _pick(point, arm)
                table["old"][arm][row["id"]] = float(
                    rescore(pick, point, row["old"]["wrong"]))
                table["new"][arm][row["id"]] = float(
                    rescore(pick, point, row["wrong"]))
    return table


def print_table(title: str, subset: list[dict],
                table: dict[str, dict[str, dict[str, float]]]) -> None:
    print(f"\n{title} (n={len(subset)})")
    print(f"{'arm':20} {'n':>4} {'old key':>8} {'solver':>8} {'diff':>8} "
          f"{'95% CI':>18}")
    for arm in list(CALIBRATION) + sorted(
            name for name in table["new"] if name not in CALIBRATION):
        old, new = table["old"][arm], table["new"][arm]
        ids = [state for state in new if state in old]
        if not ids:
            continue
        result = bootstrap([new[state] for state in ids],
                           [new[state] - old[state] for state in ids])
        print(f"{arm:20} {len(ids):4} "
              f"{sum(old[state] for state in ids) / len(ids):8.1%} "
              f"{result['mean']:8.1%} {result['diff']:+8.1%} "
              f"[{result['diff_lo']:+7.1%}, {result['diff_hi']:+7.1%}]")


def item_waste(ids: list[str], rows_by_id: dict, replies: dict,
               arm: str) -> tuple[int, int]:
    """(wasted, item) replies of one arm on these states, solver key."""
    wasted = items = 0
    for state in ids:
        for reply in replies.get(arm, {}).get(state) or []:
            action = reply_action(reply["reply"], rows_by_id[state]["point"])
            if action is not None and action.startswith("item:"):
                items += 1
                wasted += wasted_item(action,
                                      rows_by_id[state]["row"]["scores"])
    return wasted, items


def caution_count(ids: list[str], rows_by_id: dict, replies: dict,
                  arm: str) -> tuple[int, int]:
    """(over-cautious, cautious) replies of one arm on these states, solver
    key; a cautious reply picks a non-fight action."""
    over = cautious = 0
    for state in ids:
        for reply in replies.get(arm, {}).get(state) or []:
            action = reply_action(reply["reply"], rows_by_id[state]["point"])
            if action is not None and not action.startswith("fight:"):
                cautious += 1
                over += over_cautious(action, rows_by_id[state]["row"])
    return over, cautious


def print_hard_table(title: str, subset: list[dict], original: dict,
                     replies: dict) -> None:
    """One arm per line on the hard subset: the solver score with its CI,
    the paired differences against fight(1) and rule_battle with their CIs,
    the arm's wasted items, and its over-cautious picks among the cautious
    replies."""
    print(f"\n{title} (n={len(subset)})")
    if not subset:
        print("  no states")
        return
    scores = arm_table(subset, original, replies)["new"]
    rows_by_id = {row["id"]: {"row": row, "point": original[row["id"]]}
                  for row in subset}
    order = list(CALIBRATION)
    order += sorted(arm for arm in scores if arm not in order)
    print(f"{'arm':20} {'n':>4} {'score':>7} {'95% CI':>16} "
          f"{'vs fight(1)':>11} {'95% CI':>16} {'vs rule':>8} {'95% CI':>16} "
          f"{'items':>7} {'cautious':>9}")
    for arm in order:
        by_id = scores.get(arm, {})
        ids = [state for state in by_id if state in scores["fight(1)"]
               and state in scores["rule_battle"]]
        if not ids:
            continue
        values = [by_id[state] for state in ids]
        fight = bootstrap(values, [by_id[state] - scores["fight(1)"][state]
                                   for state in ids])
        rule = bootstrap(values, [by_id[state] - scores["rule_battle"][state]
                                  for state in ids])
        if arm in replies:
            wasted, items = item_waste(ids, rows_by_id, replies, arm)
            items_text = f"{wasted}/{items}"
            over, cautious = caution_count(ids, rows_by_id, replies, arm)
            caution_text = f"{over}/{cautious}"
        else:
            items_text = "-"
            caution_text = "-"
        print(f"{arm:20} {len(ids):4} {fight['mean']:7.1%} "
              f"[{fight['lo']:6.1%}, {fight['hi']:6.1%}] "
              f"{fight['diff']:+11.1%} "
              f"[{fight['diff_lo']:+6.1%}, {fight['diff_hi']:+6.1%}] "
              f"{rule['diff']:+8.1%} "
              f"[{rule['diff_lo']:+6.1%}, {rule['diff_hi']:+6.1%}] "
              f"{items_text:>7} {caution_text:>9}")


def report() -> None:
    rows = [json.loads(line) for line in POINTS.read_text().splitlines()] \
        if POINTS.exists() else []
    ok = [row for row in rows if row.get("status") == "ok"]
    if not ok:
        print("no rekeyed states yet")
        return
    replies = stored_replies()
    original = {point["id"]: point for point in load_points()}
    print(f"E2 rekeyed with the solver: {len(ok)} of {len(rows)} stored "
          f"states ({len(rows) - len(ok)} dropped), {ok[0]['draws']} draws, "
          f"depth {ok[0]['depth']}, policies {ok[0]['policies']}")
    for line in reply_summary(replies):
        print(line)
    old_inf = sum(bool(row["old"]["wrong"]) for row in ok)
    new_inf = sum(bool(row["wrong"]) for row in ok)
    same_best = sum(row["best"] == row["old"]["best"] for row in ok)
    same_wrong = sum(set(row["wrong"]) == set(row["old"]["wrong"]) for row in ok)
    print(f"  informative: old key {old_inf}, solver {new_inf} "
          f"(of {len(ok)})")
    print(f"  best action agrees {same_best}/{len(ok)}; wrong set agrees "
          f"{same_wrong}/{len(ok)}")
    informative = [row for row in ok if row["wrong"]]
    for title, subset in (("ALL stored states", ok),
                          ("INFORMATIVE under the solver", informative)):
        print_table(title, subset, arm_table(subset, original, replies))
    # The hard subsets: the states where a named pick is wrong under the
    # solver's rule.  Defined from the stored results only, no new solving.
    for pick in ("fight(1)", "rule_battle"):
        hard = hard_rows(ok, original, pick)
        print_hard_table(f"HARD: the {pick} pick is wrong under the solver",
                         hard, original, replies)

    rows_by_id = {row["id"]: {"row": row, "point": original[row["id"]]}
                  for row in ok}
    print("\nwasted items under the solver, per stored arm:")
    for arm in sorted(replies):
        wasted, items = item_waste([row["id"] for row in ok], rows_by_id,
                                   replies, arm)
        print(f"  {arm}: {items} item replies; {wasted} wasted "
              f"({wasted / max(1, len(ok)):.1%} of the {len(ok)} states)")


# -- check --------------------------------------------------------------------

def check() -> None:
    scores = {"fight:1": {"wins": 100}, "item:POTION": {"wins": 100},
              "run": {"wins": 0}, "item:SUPER POTION": {"wins": 120}}
    assert wasted_item("item:POTION", scores)
    assert wasted_item("item:SUPER POTION", scores) is False
    assert wasted_item("fight:1", scores) is False
    assert wasted_item(None, scores) is False
    point = {"actions": ["fight:1", "run"]}
    assert rescore("fight:1", point, ["run"])
    assert not rescore("run", point, ["run"])
    assert not rescore("switch:2", point, [])
    row = {"actions": ["fight:1", "fight:2", "item:POTION", "switch:2", "run"],
           "best": "fight:1", "wrong": ["fight:2", "item:POTION", "run"]}
    assert over_cautious("item:POTION", row)
    assert over_cautious("run", row)
    assert over_cautious("item:POTION", dict(row, best="switch:2")) is False
    assert over_cautious("item:POTION", dict(row, wrong=["run"])) is False
    assert over_cautious("fight:2", row) is False
    assert over_cautious(None, row) is False
    print("ok wasted item: an item with no win-rate edge is wasted")
    print("ok wasted item: a strictly better item is kept")
    print("ok rescore: offered and not wrong")
    print("ok over-cautious: a wrong non-fight pick when fighting is best")
    print("ok over-cautious: not when best is not a fight, the pick is not "
          "wrong, the pick is a fight, or there is no pick")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "rekey":
        rekey(parse_seed_range(sys.argv[2] if len(sys.argv) > 2 else None),
              int(sys.argv[3]) if len(sys.argv) > 3 else 3)
    elif command == "assemble":
        assemble()
    elif command == "check":
        check()
    else:
        report()
