"""E2 of docs/eval-v3.md: the synthetic battle eval on held-out scenarios.

Standalone battle scenarios from ``gen_sft_battle.make_scenario`` (seeds
900000-900299, held out by ``worldgen.EVAL_SEEDS``) are played by the battle
key itself (the ``play-key`` trajectory).  At every decision each offered
action is forced over 200 paired RNG offsets (0-199) and the battle is
finished with the scripted rule; a draw records its outcome and the
fought-HP fraction of the mons that were on the field, over their HP at the
decision (not their max HP), capped at 1.  The E1 rules of docs/eval-v3.md
then rank the actions (battle key v2's order) and mark an action wrong when
its win rate is >= 10 points below the best's with a significant exact sign
test, or when its fought-HP on draws both won is >= 0.15 below the best's
with a significant sign test.  A state with a wrong action is informative;
at most 2 informative states per scenario are kept, evenly spaced, each with
the harness prompt SimRunner rendered.

  build SEED_RANGE [WORKERS]   e.g. build 900000-900299 4
  run ARM N [WORKERS]          ARM: eval_decisions.ARMS; N samples per state
  report                       per-arm scores with bootstrap CIs

Output (git-ignored): states/eval/battle_sim_points.jsonl,
states/eval/battle_sim_results_<arm>.jsonl, and a per-seed cache under
states/eval/battle_sim/seeds/.

The wrong-action rule (``judge`` and its helpers) is deliberately
self-contained: it takes plain draw dicts and knows nothing about the game,
so E1 (real FireRed states) can share the same function.
"""
from __future__ import annotations

import concurrent.futures as cf
import functools
import json
import math
import random
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eval_decisions import ARMS, OUT, strip_thinking  # noqa: E402
from gen_sft_battle import (MAX_DECISIONS, MAX_FINISH_TURNS,  # noqa: E402
                            ChoiceLog, _RuleView, action_id, build_battle,
                            checked_label, key_offsets, make_scenario,
                            normal_decision, open_runner, rule_choice,
                            scripted_reply)

from pokellmon.oracle import (best_move_slot, parse_enemy,  # noqa: E402
                              parse_party, rule_battle)
from pokellmon.output import validate_tool_call  # noqa: E402
from pokellmon.prompts import TOOL_SETS  # noqa: E402
from pokellmon.sim import battle as sim  # noqa: E402
from pokellmon.sim.game import SimEpisodeEnd, SimUnsupported  # noqa: E402
from pokellmon.sim.worldgen import (EVAL_SEEDS, generate_world,  # noqa: E402
                                    register, unregister)

ROOT = Path(__file__).resolve().parents[1]
CACHE = OUT / "battle_sim" / "seeds"
POINTS = OUT / "battle_sim_points.jsonl"
RESULTS = "battle_sim_results_{arm}.jsonl"

DRAWS = 200            # E2: 200 paired offsets per action
KEEP_PER_SCENARIO = 2   # E2: at most 2 informative states per scenario
MAX_TURNS = 600        # play_key_seed's runner cap
BATTLE_TOOLS = ("fight", "switch", "use_item", "run")
# Provider retries (gen_sft_battle.PROVIDER_ATTEMPTS' pattern): a provider
# error is never scored.
PROVIDER_ATTEMPTS = 6
PROVIDER_BACKOFF = (5, 15, 30, 60, 120)

# The E1 pre-registered constants.
ALPHA = 0.05
WIN_GAP = 0.10     # win-rate gap, in points
HP_GAP = 0.15     # fought-HP gap on draws both won
BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 0
BOOTSTRAP_LEVEL = 0.95
WIN_OUTCOMES = ("won", "caught")


@functools.cache
def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              cwd=ROOT, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=10
                              ).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# -- the wrong-action rule (self-contained: E1 shares it) --------------------
#
# A draw is a dict with "outcome" (won / caught / lost / ran / anything else),
# "fought_hp" (0..1) and "turns".  ``draws[action]`` is the list of draws for
# that action, index i the same RNG offset for every action (paired).

def is_win(draw: dict) -> bool:
    return draw["outcome"] in WIN_OUTCOMES


def draw_stats(taken: list[dict]) -> dict:
    """One action's draws under the key: wins, losses, runs, the mean
    fought-HP and turns over won draws."""
    won = [draw for draw in taken if is_win(draw)]
    return {"draws": len(taken), "wins": len(won),
            "losses": sum(draw["outcome"] == "lost" for draw in taken),
            "runs": len(taken) - len(won)
            - sum(draw["outcome"] == "lost" for draw in taken),
            "hp": (sum(draw["fought_hp"] for draw in won) / len(won)
                   if won else 0.0),
            "turns": (sum(draw["turns"] for draw in won) / len(won)
                      if won else 0.0)}


def rank_key(stats: dict, position: int) -> tuple:
    """Battle key v2's order: most wins; then fought-HP on won draws; then
    fewest turns per win; then fewest losses; then the menu's own order."""
    return (stats["wins"], stats["hp"], -stats["turns"], -stats["losses"],
            -position)


def sign_test_p(worse: int, better: int) -> float:
    """Exact one-sided sign test: P(X >= worse) under Bin(n, 1/2), n =
    worse + better.  Ties are not passed in."""
    n = worse + better
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(worse, n + 1))
    return min(1.0, tail / 2 ** n)


def win_rule(candidate: str, best: str, draws: dict[str, list[dict]],
             alpha: float = ALPHA, gap: float = WIN_GAP) -> dict | None:
    """E1 rule 1: the candidate's win rate is at least ``gap`` below the
    best's, and an exact sign test on the draws where exactly one of the two
    won rejects "equal" at ``alpha`` (one-sided)."""
    n = len(draws[best])
    wins = {name: sum(is_win(draw) for draw in draws[name])
            for name in (candidate, best)}
    if (wins[best] - wins[candidate]) / n < gap - 1e-12:
        return None
    best_only = sum(is_win(db) and not is_win(dc) for dc, db in
                    zip(draws[candidate], draws[best]))
    cand_only = sum(is_win(dc) and not is_win(db) for dc, db in
                    zip(draws[candidate], draws[best]))
    p = sign_test_p(best_only, cand_only)
    if p >= alpha:
        return None
    return {"gap": round((wins[best] - wins[candidate]) / n, 4), "p": p,
            "discordant": {"candidate_won": cand_only, "best_won": best_only}}


def hp_rule(candidate: str, best: str, draws: dict[str, list[dict]],
            alpha: float = ALPHA, gap: float = HP_GAP) -> dict | None:
    """E1 rule 2: not the best, both win at least half their draws, the
    candidate's mean fought-HP on draws both won is at least ``gap`` below
    the best's, and a paired sign test on those draws rejects at ``alpha``
    (one-sided, ties dropped)."""
    n = len(draws[best])
    wins = {name: sum(is_win(draw) for draw in draws[name])
            for name in (candidate, best)}
    if wins[candidate] < n / 2 or wins[best] < n / 2:
        return None
    both = [(dc, db) for dc, db in zip(draws[candidate], draws[best])
            if is_win(dc) and is_win(db)]
    if not both:
        return None
    mean = {name: sum(draw["fought_hp"] for draw in taken) / len(taken)
            for name, taken in (("candidate", [dc for dc, _ in both]),
                                ("best", [db for _, db in both]))}
    if mean["candidate"] > mean["best"] - gap:
        return None
    best_higher = sum(db["fought_hp"] > dc["fought_hp"] for dc, db in both)
    cand_higher = sum(dc["fought_hp"] > db["fought_hp"] for dc, db in both)
    p = sign_test_p(best_higher, cand_higher)
    if p >= alpha:
        return None
    return {"hp": round(mean["candidate"], 4),
            "best_hp": round(mean["best"], 4), "p": p, "pairs": len(both)}


def judge(actions: list[str], draws: dict[str, list[dict]],
          alpha: float = ALPHA, win_gap: float = WIN_GAP,
          hp_gap: float = HP_GAP) -> dict:
    """E1's pre-registered judgement of one state, from paired draws.

    Returns the per-action scores, the key v2 rank (menu order as the last
    tie-break), the best action and the wrong actions with the rule and
    p-value that fired.  ``informative`` is true when some action is wrong.
    """
    if not actions:
        raise ValueError("a state needs at least one action")
    lengths = {len(draws[action]) for action in actions}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("actions must be paired draw by draw (same non-zero "
                         f"length), got {sorted(lengths)}")
    stats = {action: draw_stats(draws[action]) for action in actions}
    position = {action: index for index, action in enumerate(actions)}
    rank = sorted(actions, key=lambda action: rank_key(stats[action],
                                                      position[action]),
                  reverse=True)
    best = rank[0]
    wrong = {}
    for action in actions:
        if action == best:
            continue
        found = {}
        by_wins = win_rule(action, best, draws, alpha, win_gap)
        if by_wins is not None:
            found["wins"] = by_wins
        by_hp = hp_rule(action, best, draws, alpha, hp_gap)
        if by_hp is not None:
            found["hp"] = by_hp
        if found:
            wrong[action] = found
    return {"scores": stats, "rank": rank, "best": best, "wrong": wrong,
            "informative": bool(wrong)}


# -- draws in the simulator ---------------------------------------------------

def draw_outcome(scenario: dict, prefix: list[str], action: str,
                 offset: int) -> dict:
    """Force ``action`` after ``prefix`` and ``offset`` idle draws, finish
    with the rule, and record the outcome, turns and fought-HP fraction: the
    mons on the field at any point, over their HP at the decision (not max
    HP), capped at 1 (a potion can heal above it)."""
    battle = build_battle(scenario)
    try:
        for choice in prefix:
            battle.act(choice)
        hp_at_decision = [mon.hp for mon in battle.party]
        for _ in range(offset):
            battle.rng.next()  # an idle frame's Random() draw
        fought = {battle.active_index[0]}
        battle.act(action)
        turns = 1
        while battle.outcome is None:
            turns += 1
            if turns > MAX_FINISH_TURNS:
                return {"error": f"unfinished after {MAX_FINISH_TURNS} turns"}
            choice = rule_choice(battle)
            if choice is None:
                return {"error": "unfinished: the battle waits on nothing"}
            battle.act(choice)
            fought.add(battle.active_index[0])
    except (sim.Refused, ValueError, IndexError, SimUnsupported) as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}
    hp = sum(battle.party[index].hp for index in fought)
    base = sum(hp_at_decision[index] for index in fought)
    return {"outcome": battle.outcome, "turns": turns,
            "fought_hp": min(1.0, hp / base) if base else 0.0}


def key_state(scenario: dict, prefix: list[str],
              draws: int = DRAWS) -> dict:
    """Every offered action over ``draws`` paired offsets, judged by E1.

    Returns ``unsupported`` when the prefix cannot be replayed or any draw
    cannot be finished (eval v3: the state is dropped).
    """
    battle = build_battle(scenario)
    try:
        for choice in prefix:
            battle.act(choice)
        raw = list(battle.choices())
        active = battle.active_index[0]
        view = _RuleView(battle)
        call = rule_battle(None, view)
        party, enemy = parse_party(view), parse_enemy(view)
        slot = best_move_slot(party[0], enemy) if party and enemy else None
    except (sim.Refused, ValueError, IndexError) as exc:
        return {"unsupported": f"replay: {type(exc).__name__}: "
                               f"{str(exc)[:120]}"}
    names = [action_id(choice) for choice in raw]
    taken: dict[str, list[dict]] = {}
    for choice, name in zip(raw, names):
        rows = [draw_outcome(scenario, prefix, choice, offset)
                for offset in key_offsets(draws)]
        broken = next((row["error"] for row in rows if "error" in row), None)
        if broken is not None:
            return {"unsupported": f"{name}: {broken}"}
        taken[name] = rows
    judged = judge(names, taken)
    fights = [action for action in names if action.startswith("fight:")]
    rule_pick = f"fight:{call.args[0]}" if call is not None else None
    if rule_pick not in names:  # the scripted executor's own fallback
        rule_pick = fights[0] if fights else None
    best_move = f"fight:{slot}" if slot is not None else None
    if best_move not in names:
        best_move = fights[0] if fights else None
    return {"draws": draws, "active_index": active,
            "rule_pick": rule_pick, "best_move": best_move, **judged}


# -- build -------------------------------------------------------------------

def parse_seed_range(text: str) -> list[int]:
    """Seeds from "A-B" / "A" / comma-separated, each held out for eval.

    Unlike gen_sft_battle.parse_seeds this does not go through
    worldgen.training_seeds: the E2 build uses eval seeds on purpose, so it
    only checks that they are inside worldgen.EVAL_SEEDS.
    """
    seeds = []
    for part in text.split(","):
        low, _, high = part.partition("-")
        seeds += list(range(int(low), int(high or low) + 1))
    outside = [seed for seed in seeds if seed not in EVAL_SEEDS]
    if outside:
        raise ValueError(f"seeds {outside[:5]}... are not held-out eval seeds "
                         f"({EVAL_SEEDS.start}-{EVAL_SEEDS.stop - 1})")
    return seeds


def evenly_spaced(count: int, keep: int) -> list[int]:
    """Up to ``keep`` positions out of ``count``, evenly spaced (the middle
    of each equal bucket), so a long battle does not dominate."""
    if count <= keep:
        return list(range(count))
    return [int((index + 0.5) * count / keep) for index in range(keep)]


def build_seed(seed: int, draws: int = DRAWS,
               max_decisions: int = MAX_DECISIONS) -> tuple[dict, list[dict]]:
    """Play one scenario by the key; return its summary and kept states."""
    scenario = make_scenario(seed)
    world = generate_world(seed)
    register(world)
    counts = Counter()
    candidates: list[dict] = []
    stop = ""
    sim_runner = None
    started = time.monotonic()
    try:
        sim_runner, game = open_runner(scenario, world, max_turns=MAX_TURNS)
        with ChoiceLog(game.battle) as log_choices:
            replies: list[str] = []
            stuck = 0
            while True:
                turn = sim_runner.next_turn()
                if turn["kind"] != "executor":
                    stop = f"runner {turn['kind']}"
                    break
                if stuck > 4:
                    stop = "stuck (no battle choice for 5 turns)"
                    break
                situation = game.state()["situation"]
                consumed = len(log_choices.choices)
                label = None
                if normal_decision(game, situation) and \
                        counts["decisions"] < max_decisions:
                    index = counts["decisions"]
                    counts["decisions"] += 1
                    key = key_state(scenario, list(log_choices.choices), draws)
                    live = [action_id(choice)
                            for choice in game.battle.choices()]
                    if "scores" in key and set(key["scores"]) != set(live):
                        raise RuntimeError(
                            f"key replay actions {sorted(key['scores'])} != "
                            f"live {sorted(live)}")
                    if "scores" in key:
                        counts["keyed"] += 1
                        counts["informative"] += key["informative"]
                        if key["informative"]:
                            candidates.append(point_record(
                                seed, index, scenario, situation,
                                turn["prompt"], key))
                        # Struggle has no tool call (fight takes a slot), so
                        # the scripted reply plays it, like an item.
                        if key["best"] != "fight:struggle":
                            label = checked_label(key["best"], situation)
                    else:
                        counts["unsupported"] += 1
                if label is not None and \
                        label.split("(")[0] in ("fight", "run", "switch"):
                    feed = label
                else:
                    feed = scripted_reply(game, situation)
                if len(log_choices.choices) != consumed:
                    raise RuntimeError("the label ran a turn before it was fed")
                sim_runner.apply_executor_reply(feed)
                replies.append(feed)
                stuck = stuck + 1 if len(log_choices.choices) == consumed \
                    else 0
                if game.battle is None:
                    stop = f"battle over ({game.battle_outcome})"
                    break
                if counts["decisions"] >= max_decisions:
                    stop = "decision cap"
                    break
    except (SimUnsupported, SimEpisodeEnd, sim.Refused) as exc:
        stop = f"refused: {exc}"
    finally:
        if sim_runner is not None:
            sim_runner.close()
        unregister(world)
    kept = [candidates[position]
            for position in evenly_spaced(len(candidates), KEEP_PER_SCENARIO)]
    summary = {"kind": "build", "seed": seed, "stop": stop,
               "decisions": counts["decisions"], "keyed": counts["keyed"],
               "informative": counts["informative"],
               "unsupported": counts["unsupported"], "kept": len(kept),
               "seconds": round(time.monotonic() - started, 1)}
    return summary, kept


def point_record(seed: int, index: int, scenario: dict, situation: str,
                 prompt: str, key: dict) -> dict:
    """One informative state, with the prompt and everything the report and
    the arms need (no raw draws: the aggregates and the test that fired)."""
    return {"kind": "point", "id": f"{seed}:{index}", "seed": seed,
            "index": index, "trainer": bool(scenario["trainer"]),
            "party_size": len(scenario["player"]),
            "enemy_party_size": len(scenario["enemy"]),
            "situation": situation, "prompt": prompt,
            "active_index": key["active_index"], "draws": key["draws"],
            "actions": list(key["scores"]), "scores": key["scores"],
            "rank": key["rank"], "best": key["best"],
            "wrong": sorted(key["wrong"]),
            "wrong_detail": key["wrong"], "rule_pick": key["rule_pick"],
            "best_move": key["best_move"], "commit": git_commit()}


def build_job(seed: int) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    try:
        summary, points = build_seed(seed)
    except Exception:  # noqa: BLE001 - one battle's bug, recorded
        traceback.print_exc()
        summary, points = {"kind": "build", "seed": seed, "stop": "error",
                           "decisions": 0, "kept": 0}, []
    # An errored battle is not cached, so a rerun tries it again.
    stem = f"{seed}.error" if summary["stop"] == "error" else f"{seed}"
    partial = CACHE / f"{stem}.jsonl.tmp"
    with partial.open("w") as handle:
        for point in points:
            handle.write(json.dumps(point) + "\n")
        handle.write(json.dumps(summary) + "\n")
    partial.rename(CACHE / f"{stem}.jsonl")
    return summary


def assemble(seeds: list[int]) -> tuple[list[dict], list[dict]]:
    points, summaries = [], []
    for seed in seeds:
        path = CACHE / f"{seed}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            (points if row["kind"] == "point" else summaries).append(row)
    points.sort(key=lambda point: (point["seed"], point["index"]))
    POINTS.parent.mkdir(parents=True, exist_ok=True)
    POINTS.write_text("".join(json.dumps(point) + "\n" for point in points))
    return points, summaries


def build(seeds: list[int], workers: int) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [seed for seed in seeds if not (CACHE / f"{seed}.jsonl").exists()]
    print(f"{len(seeds) - len(todo)} cached, {len(todo)} to play, "
          f"{workers} workers, {DRAWS} draws", flush=True)
    if todo:
        with cf.ProcessPoolExecutor(workers) as pool:
            futures = {pool.submit(build_job, seed): seed for seed in todo}
            for done, future in enumerate(cf.as_completed(futures), 1):
                result = future.result()
                print(f"[{done}/{len(todo)}] seed {futures[future]}: "
                      f"{result.get('stop')} decisions "
                      f"{result.get('decisions')} informative "
                      f"{result.get('informative')} kept {result.get('kept')} "
                      f"{result.get('seconds')} s", flush=True)
    points, summaries = assemble(seeds)
    print_counts(seeds, points, summaries)


def print_counts(seeds: list[int], points: list[dict],
                 summaries: list[dict]) -> None:
    played = {summary["seed"] for summary in summaries}
    missing = len(seeds) - len(played)
    refused = sum(s["stop"].startswith("refused") for s in summaries)
    stops = Counter(s["stop"].split(" [")[0][:60] for s in summaries)
    mix = Counter(point["best"].split(":")[0] for point in points)
    per_scenario = Counter(Counter(point["seed"] for point in points).values())
    print(f"\nBUILD COUNTS ({git_commit()}): {len(summaries)} scenarios "
          f"({refused} refused, {missing} missing/errored); decisions "
          f"{sum(s.get('decisions', 0) for s in summaries)}; keyed "
          f"{sum(s.get('keyed', 0) for s in summaries)}; unsupported "
          f"{sum(s.get('unsupported', 0) for s in summaries)}; informative "
          f"{sum(s.get('informative', 0) for s in summaries)}; kept "
          f"{len(points)} states (target 200)")
    print(f"  stop causes: {dict(stops.most_common())}")
    print(f"  best-action mix (kept): {dict(mix.most_common())}")
    print(f"  kept per scenario: {dict(sorted(per_scenario.items()))}")
    print(f"  -> {POINTS}")


def load_points() -> list[dict]:
    return [json.loads(line) for line in POINTS.read_text().splitlines()]


# -- run -----------------------------------------------------------------------

def ask(prompt: str, arm: str) -> tuple[str, str]:
    """One arm's reply, provider errors and empty replies retried.  Returns
    (reply, error); error is "" on success."""
    call, thinking = ARMS[arm]
    errors: list[str] = []
    for attempt in range(PROVIDER_ATTEMPTS):
        try:
            reply = call(prompt, "executor", thinking)
        except Exception as exc:  # noqa: BLE001 - a provider error
            errors.append(str(exc)[:300])
        else:
            if reply.strip():
                return reply, ""
            errors.append("empty reply")
        if attempt < len(PROVIDER_BACKOFF):
            time.sleep(PROVIDER_BACKOFF[attempt])
    return "", errors[-1] if errors else "no reply"


def reply_action(reply: str, point: dict) -> str | None:
    """The point's action id for a reply, under the live executor's own rule
    (eval_battle_v2.action_of, with the item target the key names).

    Items: the menu names the active mon's target with no suffix and another
    party slot by its 0-based index; the tool takes a 1-based party slot, so
    the reply is read back into the menu's spelling.
    """
    call, error = validate_tool_call(
        strip_thinking(reply), situation=point["situation"],
        offered=TOOL_SETS[point["situation"]])
    if error is not None or call.name not in BATTLE_TOOLS:
        return None
    offered = point["actions"]
    if call.name == "run":
        return "run" if "run" in offered else None
    if call.name in ("fight", "switch"):
        action = f"{call.name}:{call.args[0]}"
        if action in offered:
            return action
        # Every move out of PP: the only fight action is Struggle, and any
        # valid slot in the FIGHT menu means it (the list is never opened).
        if call.name == "fight" and "fight:struggle" in offered:
            return "fight:struggle"
        return None
    name = str(call.args[0]).upper()
    target = call.args[1] if len(call.args) > 1 else "active"
    if target == "active":
        index = point["active_index"]
    else:
        try:
            index = int(target) - 1
        except (TypeError, ValueError):
            return None
    for action in (f"item:{name}" if index == point["active_index"]
                   else f"item:{name}:{index + 1}", f"item:{name}:{index}"):
        if action in offered:
            return action
    return None


def hard_rows(rows: list[dict], points: dict, pick: str) -> list[dict]:
    """The rows where a named pick is one of the key's wrong actions.

    ``pick`` is ``"fight(1)"`` (the literal first move, so a state that does
    not offer it is never hard) or ``"rule_battle"`` (the rule's own pick).
    This is the hard subset: the states where that arm scores 0.
    """
    if pick == "fight(1)":
        return [row for row in rows if "fight:1" in row["wrong"]]
    if pick == "rule_battle":
        return [row for row in rows
                if points[row["id"]].get("rule_pick") in row["wrong"]]
    raise ValueError(f"unknown pick {pick!r}")


def is_correct(action: str | None, point: dict) -> bool:
    return (action is not None and action in point["actions"]
            and action not in set(point["wrong"]))


def run(arm: str, samples: int, workers: int) -> None:
    points = load_points()
    path = OUT / RESULTS.format(arm=arm)
    done: Counter = Counter()
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            # A provider error is not an answer: it is retried, never scored.
            done[row["id"]] += not row["error"]
    jobs = [(point, sample) for point in points
            for sample in range(samples - done[point["id"]])]
    print(f"{arm}: {len(points)} states, {len(jobs)} calls, {workers} workers",
          flush=True)

    def one(job: tuple[dict, int]) -> dict:
        point, sample = job
        started = time.monotonic()
        reply, error = ask(point["prompt"], arm)
        action = reply_action(reply, point) if reply else None
        return {"id": point["id"], "arm": arm, "sample": sample,
                "reply": reply, "action": action,
                "correct": is_correct(action, point), "error": error,
                "seconds": round(time.monotonic() - started, 1),
                "commit": git_commit()}

    with cf.ThreadPoolExecutor(workers) as pool, path.open("a") as handle:
        for index, result in enumerate(pool.map(one, jobs), 1):
            handle.write(json.dumps(result) + "\n")
            handle.flush()
            if index % 10 == 0 or index == len(jobs):
                print(f"{arm}: {index}/{len(jobs)}", flush=True)
    print(f"-> {path}")


# -- report --------------------------------------------------------------------

def calibration(point: dict) -> dict[str, float]:
    """The E1 calibration arms as per-state scores in [0, 1]: random pick
    (expected), always fight(1), never-run uniform (expected), rule_battle's
    pick, the best damaging move, and the key's best (1 by construction).

    A named pick that the menu does not offer (a 0-PP move, say) falls back
    to the first offered fight action, as the harness's scripted executor
    does; with no fight action it scores 0.
    """
    offered = point["actions"]
    wrong = set(point["wrong"])
    ok = [action for action in offered if action not in wrong]
    fight1 = ("fight:1" if "fight:1" in offered
              else next((a for a in offered if a.startswith("fight:")), None))
    non_run = [action for action in offered if action != "run"]
    picks = {"fight(1)": fight1, "rule_battle": point.get("rule_pick"),
             "best damaging": point.get("best_move"), "key best": point["best"]}
    scores = {"random (expected)": len(ok) / len(offered),
              "never-run (expected)": (sum(a not in wrong for a in non_run)
                                       / len(non_run) if non_run else 0.0)}
    for name, pick in picks.items():
        scores[name] = float(pick is not None and pick in offered
                             and pick not in wrong)
    return scores


def percentile(sorted_values: list[float], q: float) -> float:
    return sorted_values[int(q * (len(sorted_values) - 1))]


def bootstrap(values: list[float], diffs: list[float]) -> dict:
    """Mean and 95% percentile CI of ``values``, and of the paired
    ``diffs``, over states (10,000 resamples, seed 0)."""
    n = len(values)
    rng = random.Random(BOOTSTRAP_SEED)
    means, diff_means = [], []
    for _ in range(BOOTSTRAP):
        index = [rng.randrange(n) for _ in range(n)]
        means.append(sum(map(values.__getitem__, index)) / n)
        diff_means.append(sum(map(diffs.__getitem__, index)) / n)
    means.sort()
    diff_means.sort()
    tail = (1 - BOOTSTRAP_LEVEL) / 2
    return {"n": n, "mean": sum(values) / n,
            "lo": percentile(means, tail), "hi": percentile(means, 1 - tail),
            "diff": sum(diffs) / n,
            "diff_lo": percentile(diff_means, tail),
            "diff_hi": percentile(diff_means, 1 - tail)}


def arm_tables() -> tuple[dict[str, dict[str, list[float]]], dict[str, str]]:
    """arm -> state id -> per-state scores (a list: one per sample)."""
    points = load_points()
    tables: dict[str, dict[str, list[float]]] = {}
    for point in points:
        for arm, score in calibration(point).items():
            tables.setdefault(arm, {}).setdefault(point["id"], []).append(score)
    commits = {}
    index = {point["id"]: point for point in points}
    for path in sorted(OUT.glob("battle_sim_results_*.jsonl")):
        arm = path.stem.removeprefix("battle_sim_results_")
        by_state: dict[str, list[float]] = {}
        errors = 0
        for line in path.read_text().splitlines():
            row = json.loads(line)
            commits.setdefault(arm, set()).add(row.get("commit", "?"))
            if row["error"]:
                errors += 1
                continue
            point = index[row["id"]]
            reply = row["reply"]
            if arm == "qwen_think" and "</think>" not in reply:
                reply = ""  # cut off mid-thought: no answer was given
            action = reply_action(reply, point)
            by_state.setdefault(row["id"], []).append(
                float(is_correct(action, point)))
        tables[arm] = by_state
        commits[arm] = (f"{sorted(commits.get(arm, []))} with {errors} "
                        "provider errors")
    return tables, commits


SPLITS = {"ALL": lambda point: True,
          "WILD": lambda point: not point["trainer"],
          "TRAINER": lambda point: point["trainer"],
          "PARTY 1": lambda point: point["party_size"] == 1,
          "PARTY 2": lambda point: point["party_size"] == 2,
          "PARTY 3": lambda point: point["party_size"] == 3}


def report() -> None:
    points = load_points()
    tables, commits = arm_tables()
    order = ["random (expected)", "fight(1)", "never-run (expected)",
             "rule_battle", "best damaging", "key best"]
    order += [arm for arm in tables if arm not in order]
    print(f"E2 synthetic battle eval: {len(points)} states from "
          f"{len({p['seed'] for p in points})} scenarios, {DRAWS} draws, "
          f"commit {sorted({p.get('commit') for p in points})}")
    for arm in order:
        if arm in commits:
            print(f"  {arm}: {commits[arm]}")
    fight1 = {state: sum(scores) / len(scores)
              for state, scores in tables["fight(1)"].items()}
    for title, keep in SPLITS.items():
        ids = [point["id"] for point in points if keep(point)]
        if not ids:
            continue
        print(f"\n{title} (n={len(ids)})")
        print(f"{'arm':22} {'n':>4} {'score':>7} {'95% CI':>18} "
              f"{'vs fight(1)':>8} {'95% CI':>18}")
        for arm in order:
            table = tables.get(arm, {})
            present = [state for state in ids if state in table]
            if not present:
                continue
            values = [sum(table[state]) / len(table[state])
                      for state in present]
            diffs = [value - fight1[state]
                     for value, state in zip(values, present)]
            result = bootstrap(values, diffs)
            print(f"{arm:22} {result['n']:4} {result['mean']:7.1%} "
                  f"[{result['lo']:6.1%}, {result['hi']:6.1%}] "
                  f"{result['diff']:+8.1%} "
                  f"[{result['diff_lo']:+6.1%}, {result['diff_hi']:+6.1%}]")
    fight = bootstrap([sum(scores) / len(scores)
                       for scores in tables["fight(1)"].values()],
                      [0.0] * len(tables["fight(1)"]))
    if fight["lo"] <= 1.0 <= fight["hi"]:
        print("\nthe eval cannot measure battle skill on these states: "
              "fight(1) is within CI of the key's best")
    else:
        print("\nkey best is 100% by construction; fight(1)'s CI "
              f"[{fight['lo']:.1%}, {fight['hi']:.1%}] excludes it")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "build":
        build(parse_seed_range(sys.argv[2]),
              int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif command == "run":
        run(sys.argv[2], int(sys.argv[3]),
            int(sys.argv[4]) if len(sys.argv) > 4 else 3)
    else:
        report()
