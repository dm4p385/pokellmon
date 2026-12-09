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
                             bootstrap, key_state, load_points, reply_action,
                             is_correct)
from gen_sft_battle import (MAX_DECISIONS, ChoiceLog, checked_label,  # noqa: E402
                            make_scenario, normal_decision, open_runner,
                            scripted_reply)
from pokellmon.sim.game import SimEpisodeEnd, SimUnsupported  # noqa: E402
from pokellmon.sim.worldgen import generate_world, register, unregister  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "states" / "eval" / "battle_sim_solver"
CACHE = OUT / "seeds"
POINTS = OUT / "points.jsonl"
RESULTS = ROOT / "states" / "eval" / "battle_sim_results_subq.jsonl"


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


def stored_replies() -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {}
    if not RESULTS.exists():
        return rows
    for line in RESULTS.read_text().splitlines():
        row = json.loads(line)
        if not row.get("error"):
            rows.setdefault(row["id"], []).append(row)
    return rows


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
    old_inf = sum(bool(row["old"]["wrong"]) for row in ok)
    new_inf = sum(bool(row["wrong"]) for row in ok)
    same_best = sum(row["best"] == row["old"]["best"] for row in ok)
    same_wrong = sum(set(row["wrong"]) == set(row["old"]["wrong"]) for row in ok)
    print(f"  informative: old key {old_inf}, solver {new_inf} "
          f"(of {len(ok)})")
    print(f"  best action agrees {same_best}/{len(ok)}; wrong set agrees "
          f"{same_wrong}/{len(ok)}")

    # Stored replies, scored under both keys on the same states.
    old_scores, new_scores, diffs = [], [], []
    old_waste = new_waste = item_replies = 0
    per_state: dict[str, dict] = {}
    for row in ok:
        per_state[row["id"]] = row
    for point_id, taken in replies.items():
        row = per_state.get(point_id)
        if row is None:
            continue
        point = original[point_id]
        old_values, new_values = [], []
        for reply in taken:
            action = reply_action(reply["reply"], point)
            old_values.append(float(rescore(action, point,
                                            row["old"]["wrong"])))
            new_values.append(float(rescore(action, point, row["wrong"])))
            if action is not None and action.startswith("item:"):
                item_replies += 1
                old_waste += wasted_item(action, row["old"]["scores"])
                new_waste += wasted_item(action, row["scores"])
        old = sum(old_values) / len(old_values)
        new = sum(new_values) / len(new_values)
        old_scores.append(old)
        new_scores.append(new)
        diffs.append(new - old)
    if old_scores:
        result_old = bootstrap(old_scores, [0.0] * len(old_scores))
        result_new = bootstrap(new_scores, diffs)
        print(f"\nstored replies (subq, {len(old_scores)} states with a "
              f"rekeyed point):")
        print(f"  old key: {result_old['mean']:.1%} "
              f"[{result_old['lo']:.1%}, {result_old['hi']:.1%}]")
        print(f"  solver : {result_new['mean']:.1%} "
              f"[{result_new['lo']:.1%}, {result_new['hi']:.1%}]  "
              f"diff {result_new['diff']:+.1%} "
              f"[{result_new['diff_lo']:+.1%}, {result_new['diff_hi']:+.1%}]")
        print(f"  item replies {item_replies}: wasted under the old key "
              f"{old_waste}, under the solver {new_waste} "
              f"(share of replies {old_waste / max(1, len(old_scores)):.1%} "
              f"-> {new_waste / max(1, len(new_scores)):.1%})")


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
    print("ok wasted item: an item with no win-rate edge is wasted")
    print("ok wasted item: a strictly better item is kept")
    print("ok rescore: offered and not wrong")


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
