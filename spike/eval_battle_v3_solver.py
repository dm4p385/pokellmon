"""E1 rekeyed by the battle solver (docs/eval-v3.md Amendment 1).

The 96 E1 states are real FireRed battle moments (``states/eval/
battle_v3_points.jsonl``).  The solver runs in the simulator only, so each
snapshot is rebuilt as a SimGame exactly as ``sim_battle_screen_check`` does
(the construction that matched 97/97 points), the battle is resumed at the
menu, and every offered action is valued by the solver over the 40 paired
offsets of E1 (idle-frame offsets 0, 3, ..., 117 become RNG positions: the
simulator has no per-frame RNG).  The E1 wrong-action test is unchanged,
applied to the solver's draws, with the potion gate.

States the simulator refuses (SimUnsupported, a trainer entry it cannot
build, ...) are dropped and counted.  Stored replies are rescored against the
new key (the v3 SubQ replies and the v2 replies by byte-identical prompt:
qwen, subq, deepseek); no model is called.  Calibration arms are scored the
same way.

    .venv/bin/python spike/eval_battle_v3_solver.py solve
    .venv/bin/python spike/eval_battle_v3_solver.py report
    .venv/bin/python spike/eval_battle_v3_solver.py check

Output (git-ignored): states/eval/battle_v3_solver/.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from battle_solver import DEPTH, solve_battle  # noqa: E402
from eval_battle_sim import hard_rows  # noqa: E402
from eval_battle_v2 import action_of  # noqa: E402
from eval_battle_v3 import (OFFSETS, POINTS, bootstrap_ci,  # noqa: E402
                            read_jsonl)
from sim_battle_screen_check import Snapshot, pret_maps  # noqa: E402
from outcome_table import ROM, STATES  # noqa: E402
from pokellmon.emu import Emu  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "states" / "eval" / "battle_v3_solver"
REKEY = OUT / "points.jsonl"
DRAWS = len(OFFSETS)


# -- one state ---------------------------------------------------------------

def solver_key(snap: Snapshot, draws: int = DRAWS,
               depth: int = DEPTH) -> dict:
    """The solver's key of one snapshot: a fresh battle from the snapshot at
    every rollout, the 40 offsets of E1 as RNG positions."""
    def factory():
        game = snap.game(0)
        if game.battle is None:
            raise ValueError("no battle at the snapshot")
        return game.battle
    return solve_battle(factory, (), draws=draws, depth=depth,
                        offsets=OFFSETS)


def rekey_point(emu: Emu, point: dict, maps: dict) -> dict:
    """One E1 point rekeyed, or the reason it is dropped."""
    row = {"kind": "rekey", "id": point["id"], "situation":
           point["situation"], "trainer": point["trainer"],
           "actions": point["actions"], "old": {
               "best": point["best"], "wrong": point["wrong"],
               "stats": point.get("stats"), "rule_pick":
               point.get("rule_pick")}}
    started = time.monotonic()
    try:
        snap = Snapshot(emu, point, maps)
        result = solver_key(snap)
    except Exception as exc:  # noqa: BLE001 - a refused state, counted
        row["status"] = f"refused: {type(exc).__name__}"
        row["detail"] = str(exc)[:300]
        row["seconds"] = round(time.monotonic() - started, 1)
        return row
    row["seconds"] = round(time.monotonic() - started, 1)
    if "best" not in result:
        row["status"] = f"unsupported: {str(result.get('unsupported'))[:120]}"
        return row
    if set(result["actions"]) != set(point["actions"]):
        row["status"] = (f"actions mismatch: solver {result['actions']} != "
                         f"stored {point['actions']}")
        return row
    # The menu order can differ between the emulator and the simulator (item
    # and run swapped); the set is what the reply rule reads, the order is
    # only the rank's last tie-break, which the solver already applied.
    row["actions_order_changed"] = list(result["actions"]) != list(
        point["actions"])
    row.update(status="ok", scores=result["scores"], rank=result["rank"],
               best=result["best"], wrong=sorted(result["wrong"]),
               wrong_detail=result["wrong"], draws=result["draws"],
               depth=result["depth"], policies=result["policies"],
               informative=result["informative"])
    return row


def solve() -> None:
    points = read_jsonl(POINTS)
    if not points:
        raise SystemExit(f"{POINTS} is empty")
    OUT.mkdir(parents=True, exist_ok=True)
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    maps = pret_maps()
    done = {row["id"] for row in read_jsonl(REKEY)}
    rows = []
    for index, point in enumerate(points, 1):
        if point["id"] in done:
            continue
        row = rekey_point(emu, point, maps)
        rows.append(row)
        print(f"[{index}/{len(points)}] {point['id']}: {row['status']} "
              f"{row.get('seconds')} s", flush=True)
        with REKEY.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
    if not rows:
        print("nothing to do")
    print(f"-> {REKEY}")


# -- scoring -----------------------------------------------------------------

def correct(action: str | None, actions: list[str], wrong: list[str]) -> bool:
    """A reply is correct under a key when it is an offered action and not
    one of the key's wrong actions (eval_battle_v3's own rule)."""
    return action is not None and action in actions and action not in set(wrong)


def wasted_item(action: str | None, scores: dict) -> bool:
    """An item reply where a non-item action has at least the same win rate
    (Amendment 1's wasted-items rule, on the raw win rate)."""
    if action is None or not action.startswith("item:") \
            or action not in scores:
        return False
    wins = scores[action]["wins"]
    return any(stats["wins"] >= wins for name, stats in scores.items()
               if not name.startswith("item:"))


def v2_replies(arm: str) -> dict[str, list[dict]]:
    rows = defaultdict(list)
    for row in read_jsonl(ROOT / "states" / "eval" /
                          f"battle_v2_results_{arm}.jsonl"):
        if not row.get("error"):
            rows[row["id"]].append(row)
    return rows


def arm_replies(arm: str, points: list[dict]) -> dict[str, list[str]]:
    """Replies per point: the v3 results file first, then the stored v2
    replies by byte-identical prompt (eval_battle_v3.arm_replies)."""
    by_id = defaultdict(list)
    for row in read_jsonl(ROOT / "states" / "eval" /
                          f"battle_v3_results_{arm}.jsonl"):
        if not row.get("error"):
            by_id[row["id"]].append(row["reply"])
    stored = v2_replies(arm)
    for point in points:
        if by_id.get(point["id"]) or not point.get("v2_id"):
            continue
        if point["v2_id"] in stored:
            by_id[point["id"]] = [row["reply"] for row in stored[point["v2_id"]]]
    return dict(by_id)


def calibration(point: dict, wrong: list[str]) -> dict[str, float]:
    offered = point["actions"]
    ok = [action for action in offered if action not in set(wrong)]
    fight1 = ("fight:1" if "fight:1" in offered
              else next((a for a in offered if a.startswith("fight:")), None))
    non_run = [action for action in offered if action != "run"]
    picks = {"fight(1)": fight1, "rule_battle": point.get("rule_pick")}
    scores = {"random (expected)": len(ok) / len(offered),
              "never-run (expected)": (sum(a not in wrong for a in non_run)
                                       / len(non_run) if non_run else 0.0)}
    for name, pick in picks.items():
        scores[name] = float(correct(pick, offered, wrong))
    return scores


def _score_tables(rows: list[dict], points: dict) -> tuple[dict, dict]:
    """old/new -> arm -> state id -> score, plus the item replies per arm."""
    old_table: dict[str, dict[str, float]] = defaultdict(dict)
    new_table: dict[str, dict[str, float]] = defaultdict(dict)
    item_old: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    item_new: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        point = points[row["id"]]
        for name, value in calibration(point, row["old"]["wrong"]).items():
            old_table[name][row["id"]] = value
        for name, value in calibration(point, row["wrong"]).items():
            new_table[name][row["id"]] = value
    for arm in ("qwen", "subq", "deepseek", "qwen_think"):
        replies = arm_replies(arm, list(points.values()))
        if not replies:
            continue
        for row in rows:
            taken = replies.get(row["id"]) or []
            if not taken:
                continue
            point = points[row["id"]]
            old_values, new_values = [], []
            for reply in taken:
                action = action_of(reply, point["situation"])
                old_values.append(float(correct(action, point["actions"],
                                                 row["old"]["wrong"])))
                new_values.append(float(correct(action, point["actions"],
                                                 row["wrong"])))
                if action is not None and action.startswith("item:"):
                    item_old[arm][1] += 1
                    item_old[arm][0] += wasted_item(action,
                                                   row["old"]["stats"] or {})
                    item_new[arm][1] += 1
                    item_new[arm][0] += wasted_item(action, row["scores"])
            old_table[arm][row["id"]] = sum(old_values) / len(old_values)
            new_table[arm][row["id"]] = sum(new_values) / len(new_values)
    return old_table, new_table, item_old, item_new


def _print_table(title: str, rows: list[dict], points: dict) -> dict:
    old_table, new_table, item_old, item_new = _score_tables(rows, points)
    order = ["random (expected)", "fight(1)", "never-run (expected)",
             "rule_battle"]
    order += [arm for arm in new_table if arm not in order
              and arm not in ("qwen_think",)]
    print(f"\n{title} (n={len(rows)})")
    print(f"{'arm':26} {'n':>3} {'old key':>8} {'solver':>8} "
          f"{'diff':>8} {'95% CI':>16} {'items wasted':>13}")
    for name in order:
        new_by_id = new_table.get(name, {})
        old_by_id = old_table.get(name, {})
        ids = [state for state in new_by_id if state in old_by_id]
        if not ids:
            continue
        new = [new_by_id[state] for state in ids]
        diff = [new_by_id[state] - old_by_id[state] for state in ids]
        low, high = bootstrap_ci(diff)
        wasted = item_new.get(name)
        waste = (f"{wasted[0]}/{wasted[1]}" if wasted else "-")
        print(f"{name:26} {len(ids):3} "
              f"{sum(old_by_id[s] for s in ids) / len(ids):8.3f} "
              f"{sum(new) / len(new):8.3f} {sum(diff) / len(diff):+8.3f} "
              f"[{low:+6.3f}, {high:+6.3f}] {waste:>13}")
    return new_table


def _print_hard(title: str, rows: list[dict], points: dict) -> None:
    """One arm per line on the hard subset: the solver score with its CI,
    the paired differences against fight(1) and rule_battle with their CIs,
    and the arm's wasted items."""
    print(f"\n{title} (n={len(rows)})")
    if not rows:
        print("  no points")
        return
    _, new_table, _, item_new = _score_tables(rows, points)
    order = ["random (expected)", "fight(1)", "never-run (expected)",
             "rule_battle"]
    order += sorted(name for name in new_table
                    if name not in order and name != "qwen_think")
    print(f"{'arm':26} {'n':>3} {'score':>7} {'95% CI':>16} "
          f"{'vs fight(1)':>11} {'95% CI':>16} {'vs rule':>8} {'95% CI':>16} "
          f"{'items':>7}")
    for name in order:
        by_id = new_table.get(name, {})
        ids = [state for state in by_id
               if state in new_table.get("fight(1)", {})
               and state in new_table.get("rule_battle", {})]
        if not ids:
            continue
        values = [by_id[state] for state in ids]
        low, high = bootstrap_ci(values)
        fight_low, fight_high = bootstrap_ci(
            [by_id[state] - new_table["fight(1)"][state] for state in ids])
        rule_low, rule_high = bootstrap_ci(
            [by_id[state] - new_table["rule_battle"][state] for state in ids])
        fight_diff = (sum(values) - sum(new_table["fight(1)"][state]
                                        for state in ids)) / len(ids)
        rule_diff = (sum(values) - sum(new_table["rule_battle"][state]
                                       for state in ids)) / len(ids)
        wasted = item_new.get(name)
        items = f"{wasted[0]}/{wasted[1]}" if wasted else "-"
        print(f"{name:26} {len(ids):3} {sum(values) / len(values):7.3f} "
              f"[{low:6.3f}, {high:6.3f}] {fight_diff:+11.3f} "
              f"[{fight_low:+6.3f}, {fight_high:+6.3f}] {rule_diff:+8.3f} "
              f"[{rule_low:+6.3f}, {rule_high:+6.3f}] {items:>7}")


def report() -> None:
    rows = [row for row in read_jsonl(REKEY) if row.get("status") == "ok"]
    all_rows = read_jsonl(REKEY)
    if not rows:
        print("no rekeyed states yet")
        return
    points = {point["id"]: point for point in read_jsonl(POINTS)}
    dropped = Counter(row["status"].split(":")[0] for row in all_rows
                      if row.get("status") != "ok")
    print(f"E1 rekeyed with the solver: {len(rows)} of {len(all_rows)} points "
          f"kept; dropped {dict(dropped)}; {rows[0]['draws']} draws, depth "
          f"{rows[0]['depth']}, policies {rows[0]['policies']}")
    old_inf = sum(bool(row["old"]["wrong"]) for row in rows)
    new_inf = sum(bool(row["wrong"]) for row in rows)
    same_best = sum(row["best"] == row["old"]["best"] for row in rows)
    print(f"  informative: old key {old_inf}, solver {new_inf} (of "
          f"{len(rows)}); best action agrees {same_best}/{len(rows)}")
    _print_table("ALL rekeyed points", rows, points)
    new_table = _print_table("INFORMATIVE under the solver",
                             [row for row in rows if row["wrong"]], points)
    # The hard subsets: the points where a named pick is wrong under the
    # solver's rule.  Defined from the stored rekey only, no new solving.
    for pick in ("fight(1)", "rule_battle"):
        _print_hard(f"HARD: the {pick} pick is wrong under the solver",
                    hard_rows(rows, points, pick), points)
    fight = new_table.get("fight(1)", {})
    if fight:
        _, high = bootstrap_ci(list(fight.values()))
        if high >= 1.0:
            print("\nalways fight(1) is within CI of the key's best: the "
                  "eval cannot measure battle skill on these states.")


# -- check -------------------------------------------------------------------

def check() -> None:
    actions = ["fight:1", "item:POTION", "run"]
    assert correct("fight:1", actions, ["run"])
    assert not correct("run", actions, ["run"])
    assert not correct("switch:2", actions, [])
    scores = {"fight:1": {"wins": 5}, "item:POTION": {"wins": 5},
              "run": {"wins": 0}}
    assert wasted_item("item:POTION", scores)
    scores["item:POTION"]["wins"] = 6
    assert not wasted_item("item:POTION", scores)
    point = {"actions": actions, "rule_pick": "fight:1"}
    values = calibration(point, ["run"])
    assert abs(values["random (expected)"] - 2 / 3) < 1e-9
    assert abs(values["never-run (expected)"] - 1.0) < 1e-9
    assert values["rule_battle"] == 1.0 and values["fight(1)"] == 1.0
    print("ok correct: offered and not wrong")
    print("ok wasted item: same win rate is wasted, a better item is not")
    print("ok calibration: expected values and named picks")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "solve":
        solve()
    elif command == "check":
        check()
    else:
        report()
