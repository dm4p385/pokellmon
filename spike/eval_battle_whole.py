"""E5 of docs/eval-v3.md: whole held-out battles, every decision played.

A scenario is one battle from the gen_sft_battle sampler (seeds
910000-910499, held out by worldgen.EVAL_SEEDS).  The arm plays every menu
decision of the battle to its end; prompts and send-out / shift / text turns
are answered by the scripted rule, as in a live run.

Arms:

  random   uniform over the offered actions at every menu
  rule     oracle.rule_battle (the harness's scripted move choice)
  heal     the heal rule (a potion at a third of HP or less, else the rule)
  solver   the battle solver's best action at every menu decision
           (battle_solver.solve_state: paired offsets, depth 2, the
           portfolio), the ceiling
  <model>  an LLM arm (subq, qwen, deepseek, ...) through the same client
           code as eval_battle_sim: at every menu the harness prompt is sent,
           the reply is read by the executor's own rule, and an invalid reply
           is answered by the scripted rule (counted).  Resumable JSONL.

Metrics per battle, with paired 95% percentile bootstrap CIs (10,000
resamples over scenarios, seed 0): won, the fought-HP fraction (mons ever on
the field, final HP over HP at the start, capped at 1), items used per win
and turns. Beside the win rate the report gives the **survived** rate (won or
ran, i.e. not lost) with the same CIs, overall and on the strategy split: in a
wild battle a flee that saves the party is not a win, but it is not a blackout
either. The ``heal_run`` calibration arm (the heal rule, and in a wild battle
flee at a third of HP or less with no healing item) is the scripted reference
for it; it is played by ``heal-run`` into its own results file.

The strategy split (Amendment 1): at every solver decision whose action
differs from the rule's, both actions are forced over 200 paired offsets and
the battle is finished with the rule; a scenario is split when the solver's
action wins at least 30 points more often than the rule's at some decision.
Split scenarios are reported on their own.

    .venv/bin/python spike/eval_battle_whole.py play SEED_RANGE [WORKERS]
    .venv/bin/python spike/eval_battle_whole.py run ARM SEED_RANGE [SAMPLES]
    .venv/bin/python spike/eval_battle_whole.py heal-run [SEED_RANGE]
    .venv/bin/python spike/eval_battle_whole.py report [SEED_RANGE]
    .venv/bin/python spike/eval_battle_whole.py check

Output (git-ignored): states/eval/battle_whole/.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import inspect
import json
import random
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from battle_solver import DEPTH, DRAWS, play_policy  # noqa: E402
from battle_solver_eval import (SPLIT_DRAWS, SPLIT_GAP, _split_rows,  # noqa: E402
                                bootstrap, describe, ratio_bootstrap)
from eval_battle_sim import ask, reply_action  # noqa: E402
from eval_decisions import ARMS as MODEL_ARMS  # noqa: E402
from gen_sft_battle import (MAX_TURNS, ChoiceLog, action_id,  # noqa: E402
                            checked_label, make_scenario, normal_decision,
                            open_runner, scripted_reply)
from pokellmon.progress import OUTCOME_WORDS  # noqa: E402
from pokellmon.sim.game import SimEpisodeEnd, SimUnsupported  # noqa: E402
from pokellmon.sim.worldgen import EVAL_SEEDS, generate_world, register, \
    unregister  # noqa: E402
import eval_switches  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE_OUT = ROOT / "states" / "eval" / "battle_whole"
# Results carry the prompt switches in their rows and go to a tagged folder;
# the scenario cache does not depend on prompt display, so it stays shared.
OUT = eval_switches.out_dir(BASE_OUT)
CACHE = BASE_OUT / "seeds"
SEED_RANGE = (910000, 910499)
ARMS = ("random", "rule", "heal", "solver")
POLICY = {"random": "random", "rule": "greedy", "heal": "heal",
          "solver": "solver"}
HEAL_RUN = "heal_run"   # the survived-rate calibration arm (results file)
BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 0
BOOTSTRAP_LEVEL = 0.95
MAX_MODEL_TURNS = 400   # harness turns before a model battle is abandoned


def switches() -> dict[str, bool]:
    """The prompt switches of this run (eval_switches), read at call time."""
    return eval_switches.read()



def survived(value: dict) -> float:
    """A battle row's survived outcome: won (won / caught) or ran, i.e. not
    lost. A row without an outcome falls back to its ``won`` flag."""
    return float(bool(value.get("won")) or value.get("outcome") == "ran")


# -- one scenario -------------------------------------------------------------

def play_seed(seed: int, draws: int = DRAWS, depth: int = DEPTH) -> dict:
    """Play one scenario with every calibration arm and measure its split."""
    scenario = make_scenario(seed)
    result = {"seed": seed, "draws": draws, "depth": depth,
              "trainer": bool(scenario["trainer"]),
              "player": scenario["player"], "enemy": scenario["enemy"],
              "arms": {}}
    result["arms"]["random"] = play_policy(scenario, "random")
    result["arms"]["rule"] = play_policy(scenario, "greedy")
    result["arms"]["heal"] = play_policy(scenario, "heal")
    record: list[dict] = []
    result["arms"]["solver"] = play_policy(scenario, "solver", draws=draws,
                                          depth=depth, record=record)
    rows = _split_rows(scenario, record)
    result["split"] = rows
    result["split_max"] = max((row["solver_wins"] - row["rule_wins"]
                               for row in rows), default=0.0)
    result["solver_vs_rule"] = result["split_max"] >= SPLIT_GAP
    return result


def code_id() -> str:
    """A short hash of everything that shapes a cached result, so a rerun
    after any change never mixes old and new rows."""
    digest = hashlib.sha1()
    for name in ("spike/eval_battle_whole.py", "spike/battle_solver.py",
                 "spike/gen_sft_battle.py", "src/pokellmon/sim/battle.py",
                 "spike/eval_battle_sim.py"):
        digest.update((ROOT / name).read_bytes())
    for function in (play_seed, _split_rows):
        digest.update(inspect.getsource(function).encode())
    digest.update(f"split:{SPLIT_DRAWS}:{SPLIT_GAP}".encode())
    return digest.hexdigest()[:12]


def _cached(seed: int, draws: int, depth: int) -> dict | None:
    path = CACHE / f"{seed}.json"
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    if (row.get("code") == code_id() and row.get("draws") == draws
            and row.get("depth") == depth and "error" not in row):
        return row
    return None


def _job(seed: int, draws: int, depth: int) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{seed}.json"
    cached = _cached(seed, draws, depth)
    if cached is not None:
        return cached
    started = time.monotonic()
    try:
        result = play_seed(seed, draws, depth)
    except Exception:  # noqa: BLE001 - one battle's bug, recorded
        traceback.print_exc()
        return {"seed": seed, "error": traceback.format_exc()[-500:],
                "seconds": round(time.monotonic() - started, 1)}
    result["code"] = code_id()
    result["seconds"] = round(time.monotonic() - started, 1)
    partial = path.with_suffix(".json.tmp")
    partial.write_text(json.dumps(result))
    partial.rename(path)
    return result


# -- LLM arms -----------------------------------------------------------------

def parse_range(text: str | None) -> list[int]:
    if text is None:
        low, high = SEED_RANGE
        return list(range(low, high + 1))
    seeds = []
    for part in text.split(","):
        low, _, high = part.partition("-")
        seeds += list(range(int(low), int(high or low) + 1))
    outside = [seed for seed in seeds if seed not in EVAL_SEEDS]
    if outside:
        raise ValueError(f"seeds {outside[:5]} are not held-out eval seeds")
    return seeds


def _read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def _commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse",
                               "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def open_battle(scenario: dict, world, max_turns: int = MAX_MODEL_TURNS):
    """open_runner with every prompt switch applied (eval_switches).

    gen_sft_battle's open_runner takes the two display switches as
    arguments; the rest are set on the harness's config here, with the
    effects Runner.__init__ gives them (world facts, no-route reporting,
    field items)."""
    current = switches()
    sim_runner, game = open_runner(
        scenario, world, max_turns=max_turns, battle_stall=False,
        show_status=current["show_status"],
        show_move_types=current["show_move_types"])
    config = sim_runner.harness.config
    config.target_fixes = current["target_fixes"]
    config.facts_not_verdicts = current["facts_not_verdicts"]
    config.field_items = current["field_items"]
    sim_runner.harness.world.facts = current["facts_not_verdicts"]
    sim_runner.harness.nav.report_no_route = current["target_fixes"]
    sim_runner.policy.field_items = current["field_items"]
    game.field_items = current["field_items"]
    return sim_runner, game


def play_model(seed: int, arm: str, path: Path, sample: int = 0) -> dict:
    """One battle played by an LLM arm, resuming from the stored decisions of
    this seed: the battle is replayed with the stored actions (the simulator
    is deterministic), then new decisions are asked.
    Decision rows are appended as they happen; the battle row closes the
    seed.  A provider error aborts the battle before its row is written, so
    the retry asks that decision again.
    """
    stored = [row for row in _read_rows(path)
              if row.get("seed") == seed and row.get("sample", 0) == sample
              and row["kind"] == "decision"]
    current = switches()
    scenario = make_scenario(seed)
    world = generate_world(seed)
    register(world)
    sim_runner = None
    game = None
    started = time.monotonic()
    fought: set[int] = set()
    hp_at_start: list[int] = []
    items = invalid = turns = index = 0
    error = ""
    outcome = "unfinished"
    try:
        sim_runner, game = open_battle(scenario, world)
        hp_at_start = [mon.hp for mon in game.mons]
        with ChoiceLog(game.battle), path.open("a") as handle:
            turn = sim_runner.next_turn()
            while turn["kind"] == "executor":
                situation = game.state()["situation"]
                action = None
                if normal_decision(game, situation):
                    fought.add(game.battle.active_index[0])
                    if index < len(stored):
                        action = stored[index]["action"]
                        invalid += action is None
                    else:
                        point = {"situation": situation,
                                 "actions": [action_id(choice) for choice
                                             in game.battle.choices()],
                                 "active_index": game.battle.active_index[0]}
                        reply, ask_error = ask(turn["prompt"], arm)
                        if ask_error:
                            raise RuntimeError(f"provider: {ask_error}")
                        action = reply_action(reply, point) if reply else None
                        invalid += action is None
                        row = {"kind": "decision", "seed": seed, "arm": arm,
                               "sample": sample, "index": index,
                               "prompt_sha":
                                   hashlib.sha1(turn["prompt"].encode()
                                               ).hexdigest()[:16],
                               "actions": point["actions"], "reply": reply,
                               "action": action, "error": "",
                               "commit": _commit(),
                               **eval_switches.header(current)}
                        handle.write(json.dumps(row) + "\n")
                        handle.flush()
                    index += 1
                if action is None:
                    feed = scripted_reply(game, situation)
                else:
                    try:
                        feed = checked_label(action, situation)
                    except RuntimeError:  # not accepted now: the rule goes on
                        feed = scripted_reply(game, situation)
                        invalid += 1
                if feed.startswith("use_item"):
                    items += 1
                sim_runner.apply_executor_reply(feed)
                turns += 1
                if game.battle is None:
                    outcome = OUTCOME_WORDS.get(game.battle_outcome,
                                                "unknown")
                    break
                turn = sim_runner.next_turn()
    except (SimUnsupported, SimEpisodeEnd) as exc:  # a refusal, not a bug
        error = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 - one battle, recorded
        error = f"{type(exc).__name__}: {exc}"
    finally:
        if sim_runner is not None:
            sim_runner.close()
        unregister(world)
    hp = sum(game.mons[i].hp for i in fought
             if i < len(game.mons)) if fought and game is not None else 0
    base = sum(hp_at_start[i] for i in fought
               if i < len(hp_at_start)) if fought else 0
    won = outcome in ("won", "caught")
    row = {"kind": "battle", "seed": seed, "arm": arm, "sample": sample,
           "outcome": outcome, "won": won,
           "fought_hp": round(min(1.0, hp / base), 6) if base else 0.0,
           "items": items, "turns": turns, "invalid": invalid,
           "decisions": index, "error": error,
           "seconds": round(time.monotonic() - started, 1),
           "commit": _commit(),
           **eval_switches.header(current)}
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()
    return row


def run(arm: str, seeds: list[int], samples: int = 1) -> None:
    if arm not in ARMS and arm not in MODEL_ARMS:
        raise SystemExit(f"{arm}: not a calibration arm and not an LLM arm "
                         f"({sorted(MODEL_ARMS)})")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"results_{arm}.jsonl"
    done = {(row["seed"], row.get("sample", 0)) for row in _read_rows(path)
            if row["kind"] == "battle" and not row.get("error")}
    todo = [(seed, sample) for seed in seeds for sample in range(samples)
            if (seed, sample) not in done]
    print(f"{arm}: {len(todo)} battles to play ({len(done)} done)", flush=True)
    for index, (seed, sample) in enumerate(todo, 1):
        row = play_model(seed, arm, path, sample)
        print(f"[{index}/{len(todo)}] seed {seed}: {row['outcome']} "
              f"won={row['won']} items {row['items']} turns {row['turns']} "
              f"invalid {row['invalid']} {row['seconds']} s", flush=True)


def play_heal_run(seeds: list[int]) -> None:
    """Play the ``heal_run`` calibration arm over ``seeds`` and append its
    battle rows to results_heal_run.jsonl (resumable). No model and no
    solver: the policy plays each scenario directly, on the CPU."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"results_{HEAL_RUN}.jsonl"
    done = {row["seed"] for row in _read_rows(path)
            if row["kind"] == "battle" and not row.get("error")}
    todo = [seed for seed in seeds if seed not in done]
    print(f"{HEAL_RUN}: {len(todo)} battles to play ({len(done)} done)",
          flush=True)
    with path.open("a") as handle:
        for index, seed in enumerate(todo, 1):
            value = play_policy(make_scenario(seed), HEAL_RUN)
            row = {"kind": "battle", "seed": seed, "arm": HEAL_RUN,
                   "sample": 0, "outcome": value["outcome"],
                   "won": value["won"], "fought_hp": value["fought_hp"],
                   "items": value["items"], "turns": value["turns"],
                   "invalid": 0, "decisions": value["decisions"],
                   "error": value["error"], "commit": _commit(),
                   **eval_switches.header()}
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            print(f"[{index}/{len(todo)}] seed {seed}: {row['outcome']} "
                  f"won={row['won']} survived={bool(survived(row))}", flush=True)


# -- the table ----------------------------------------------------------------

def load(seeds: list[int]) -> list[dict]:
    """The cached scenarios of the dominant code id among these seeds.

    A partial run is reported as it is: missing seeds are skipped, and when
    the cache holds rows from more than one code id the majority one is
    reported (the others are counted in a note) so a finished run is never
    mixed with an older one.
    """
    rows = []
    for seed in seeds:
        path = CACHE / f"{seed}.json"
        if not path.exists():
            continue
        row = json.loads(path.read_text())
        if row.get("error") or "arms" not in row:
            continue
        rows.append(row)
    if not rows:
        return []
    codes = Counter(row.get("code") for row in rows)
    code, kept = codes.most_common(1)[0]
    if len(codes) > 1:
        print(f"note: {len(rows) - kept} cached rows of another code id are "
              f"skipped; {code} is reported")
    return [row for row in rows if row.get("code") == code]


def result_switches(seeds: list[int] | None = None) -> dict[str, bool]:
    """The switch set of the stored E5 battle rows (the dominant one)."""
    rows = [row for path in sorted(OUT.glob("results_*.jsonl"))
            for row in _read_rows(path)
            if row["kind"] == "battle"
            and (seeds is None or row["seed"] in seeds)]
    switches, _ = eval_switches.dominant(rows)
    return switches


def model_rows(seeds: list[int] | None = None) -> dict[str, dict[int, dict]]:
    """arm -> seed -> the battle row of the first sample.

    Rows from another switch set than the dominant one are skipped (a report
    never compares arms run under different prompts)."""
    arms: dict[str, dict[int, dict]] = {}
    all_rows = [row for path in sorted(OUT.glob("results_*.jsonl"))
                for row in _read_rows(path) if row["kind"] == "battle"]
    switches, kept = eval_switches.dominant(all_rows)
    eval_switches.note_mixed(all_rows, switches, "E5 result rows")
    for path in sorted(OUT.glob("results_*.jsonl")):
        arm = path.stem.removeprefix("results_")
        for row in _read_rows(path):
            if row["kind"] != "battle" \
                    or eval_switches.row_switches(row) != switches:
                continue
            if seeds is not None and row["seed"] not in seeds:
                continue
            arms.setdefault(arm, {}).setdefault(row["seed"], row)
    return arms


def split_stats(rows: list[dict],
                models: dict[str, dict[int, dict]]) -> list[dict]:
    """One row per arm on the strategy-split scenarios: n, wins, win rate
    with its 95% CI, and the paired difference against the rule and the
    solver with their 95% CIs.  The survived rate (won or ran) is reported
    the same way (``surv_*``, paired against the rule's).

    An arm is paired on the scenarios where both it and the reference are
    present, so a partly played LLM arm is reported on its own seeds only.
    """
    split = {row["seed"]: row for row in rows if row.get("solver_vs_rule")}
    values: dict[str, dict[int, float]] = {}
    survives: dict[str, dict[int, float]] = {}
    for seed, row in split.items():
        for arm, value in row["arms"].items():
            values.setdefault(arm, {})[seed] = float(value["won"])
            survives.setdefault(arm, {})[seed] = survived(value)
    for arm, per_seed in models.items():
        for seed, value in per_seed.items():
            if seed in split:
                values.setdefault(arm, {})[seed] = float(value["won"])
                survives.setdefault(arm, {})[seed] = survived(value)
    stats = []
    for arm, won in values.items():
        ids = sorted(won)
        result = bootstrap([won[seed] for seed in ids], [0.0] * len(ids))
        stat = {"arm": arm, "n": len(ids),
                "wins": sum(won[seed] for seed in ids),
                "mean": result["mean"], "lo": result["lo"],
                "hi": result["hi"]}
        for ref in ("rule", "solver"):
            base = values.get(ref, {})
            paired = [seed for seed in ids if seed in base]
            stat[ref] = (bootstrap([won[seed] for seed in paired],
                                   [won[seed] - base[seed] for seed in paired])
                         if paired else None)
        kept = survives.get(arm, {})
        ids = sorted(kept)
        alive = bootstrap([kept[seed] for seed in ids], [0.0] * len(ids))
        stat.update({"surv_mean": alive["mean"], "surv_lo": alive["lo"],
                     "surv_hi": alive["hi"]})
        base = survives.get("rule", {})
        paired = [seed for seed in ids if seed in base]
        stat["surv_rule"] = (bootstrap(
            [kept[seed] for seed in paired],
            [kept[seed] - base[seed] for seed in paired]) if paired else None)
        stats.append(stat)
    order = {arm: index for index, arm in
             enumerate(("random", "rule", "heal", "solver"))}
    stats.sort(key=lambda stat: (order.get(stat["arm"], len(order)),
                                 stat["arm"]))
    return stats


def play(seeds: list[int], workers: int, draws: int, depth: int) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [seed for seed in seeds if _cached(seed, draws, depth) is None]
    print(f"{len(seeds) - len(todo)} cached, {len(todo)} to play, {workers} "
          f"workers, {draws} draws, depth {depth}", flush=True)
    if todo:
        with cf.ProcessPoolExecutor(workers) as pool:
            futures = {pool.submit(_job, seed, draws, depth): seed
                       for seed in todo}
            for done, future in enumerate(cf.as_completed(futures), 1):
                try:
                    result = future.result()
                except Exception:  # noqa: BLE001 - one seed's failure, logged
                    traceback.print_exc()
                    continue
                print(f"[{done}/{len(todo)}] seed {futures[future]}: "
                      f"{result.get('seconds')} s "
                      f"split={result.get('solver_vs_rule')}", flush=True)


def report(seeds: list[int]) -> None:
    rows = load(seeds)
    if not rows:
        print("WHOLE BATTLES: no results")
        return
    models = model_rows(set(seeds))
    arms = list(ARMS) + [arm for arm in models if arm not in ARMS]
    rule_by_seed = {row["seed"]: row["arms"]["rule"] for row in rows}
    partial = " (partial run)" if len(rows) < len(seeds) else ""
    print(f"WHOLE BATTLES: {len(rows)} of {len(seeds)} requested scenarios"
          f"{partial}, seeds {seeds[0]}-{seeds[-1]}, code "
          f"{rows[0].get('code')}, solver {rows[0]['draws']} draws, depth "
          f"{rows[0]['depth']}, {SPLIT_DRAWS} draws for the split; switches "
          f"{eval_switches.describe(result_switches(set(seeds)))}")

    def arm_pairs(arm: str) -> list[tuple[int, dict]]:
        if arm in ARMS:
            return [(row["seed"], row["arms"][arm]) for row in rows]
        return [(seed, models[arm][seed]) for seed in sorted(models[arm])
                if seed in rule_by_seed]

    print(f"\n{'arm':10} {'wins':>5} {'win rate':>9} {'95% CI':>18} "
          f"{'vs rule':>8} {'95% CI':>18}")
    for arm in arms:
        pairs = arm_pairs(arm)
        won = [float(value["won"]) for _, value in pairs]
        base = [float(rule_by_seed[seed]["won"]) for seed, _ in pairs]
        result = bootstrap(won, [a - b for a, b in zip(won, base)])
        print(f"{arm:10} {sum(won):5.0f} {result['mean']:9.1%} "
              f"[{result['lo']:7.1%}, {result['hi']:7.1%}] "
              f"{result['diff']:+8.1%} "
              f"[{result['diff_lo']:+7.1%}, {result['diff_hi']:+7.1%}]")
    print(f"\n{'arm':10} {'survived':>9} {'95% CI':>18} "
          f"{'vs rule':>8} {'95% CI':>18}")
    for arm in arms:
        pairs = arm_pairs(arm)
        alive = [survived(value) for _, value in pairs]
        base = [survived(rule_by_seed[seed]) for seed, _ in pairs]
        result = bootstrap(alive, [a - b for a, b in zip(alive, base)])
        print(f"{arm:10} {result['mean']:9.1%} "
              f"[{result['lo']:7.1%}, {result['hi']:7.1%}] "
              f"{result['diff']:+8.1%} "
              f"[{result['diff_lo']:+7.1%}, {result['diff_hi']:+7.1%}]")
    print(f"\n{'arm':10} {'fought-HP':>10} {'95% CI':>18} {'items/win':>10} "
          f"{'95% CI':>14} {'turns':>7} {'95% CI':>18}")
    for arm in arms:
        pairs = arm_pairs(arm)
        values = [value for _, value in pairs]
        hp = bootstrap([a["fought_hp"] for a in values],
                       [a["fought_hp"] - rule_by_seed[seed]["fought_hp"]
                        for seed, a in pairs])
        turns = bootstrap([float(a["turns"]) for a in values],
                          [a["turns"] - rule_by_seed[seed]["turns"]
                           for seed, a in pairs])
        ratio = ratio_bootstrap([a["items"] for a in values],
                                [int(a["won"]) for a in values])
        print(f"{arm:10} {hp['mean']:10.2f} "
              f"[{hp['lo']:7.2f}, {hp['hi']:7.2f}] "
              f"{ratio['ratio']:10.1f} "
              f"[{ratio['lo']:4.1f},{ratio['hi']:5.1f}] "
              f"{turns['mean']:7.1f} "
              f"[{turns['lo']:7.1f}, {turns['hi']:7.1f}]")

    split = [row for row in rows if row.get("solver_vs_rule")]
    print(f"\nSTRATEGY SPLIT: {len(split)} of {len(rows)} scenarios where the "
          f"solver wins >= {SPLIT_GAP:.0%} more often than the rule at some "
          f"decision ({SPLIT_DRAWS} paired draws)")
    for row in split[:5]:
        best = max(row["split"],
                   key=lambda r: r["solver_wins"] - r["rule_wins"])
        print(f"  seed {row['seed']}: {describe(row['player'][0])} vs "
              f"{describe(row['enemy'][0])}; decision {best['index']}: "
              f"{best['solver']} {best['solver_wins']:.0%} vs "
              f"{best['rule']} {best['rule_wins']:.0%}")
    if split:
        stats = split_stats(rows, models)
        print(f"  {'arm':10} {'n':>4} {'wins':>5} {'win rate':>9} "
              f"{'95% CI':>18} {'vs rule':>9} {'95% CI':>18} "
              f"{'vs solver':>10} {'95% CI':>18}")
        for stat in stats:
            cells = []
            for ref in ("rule", "solver"):
                diff = stat[ref]
                cells.append(f"{'-':>9} {'':>18}" if diff is None else
                             f"{diff['diff']:+9.1%} "
                             f"[{diff['diff_lo']:+6.1%}, "
                             f"{diff['diff_hi']:+6.1%}]")
            print(f"  {stat['arm']:10} {stat['n']:4} {stat['wins']:5.0f} "
                  f"{stat['mean']:9.1%} [{stat['lo']:6.1%}, "
                  f"{stat['hi']:6.1%}] {cells[0]} {cells[1]}")
        print(f"  survived (won or ran):")
        print(f"  {'arm':10} {'n':>4} {'survived':>9} {'95% CI':>18} "
              f"{'vs rule':>9} {'95% CI':>18}")
        for stat in stats:
            diff = stat["surv_rule"]
            cell = (f"{'-':>9} {'':>18}" if diff is None else
                    f"{diff['diff']:+9.1%} "
                    f"[{diff['diff_lo']:+6.1%}, {diff['diff_hi']:+6.1%}]")
            print(f"  {stat['arm']:10} {stat['n']:4} "
                  f"{stat['surv_mean']:9.1%} [{stat['surv_lo']:6.1%}, "
                  f"{stat['surv_hi']:6.1%}] {cell}")
    verdict = []
    for arm in ("heal", "solver"):
        won = [float(row["arms"][arm]["won"]) for row in rows]
        base = [float(row["arms"]["rule"]["won"]) for row in rows]
        result = bootstrap(won, [a - b for a, b in zip(won, base)])
        separated = result["diff_lo"] > 0 or result["diff_hi"] < 0
        verdict.append(f"{arm} {result['diff']:+.1%} "
                       f"[{result['diff_lo']:+.1%}, "
                       f"{result['diff_hi']:+.1%}] "
                       f"{'separated' if separated else 'not separated'}")
    print("\nACCEPTANCE (win-rate paired difference vs the rule): "
          + "; ".join(verdict))


def split_seeds(seeds: list[int]) -> str:
    """The strategy-split seeds of the cached scenarios, as a comma range
    list (e.g. ``910001,910005-910007``) for ``run`` to play first."""
    ids = sorted(row["seed"] for row in load(seeds)
                 if row.get("solver_vs_rule"))
    parts: list[str] = []
    for seed in ids:
        if parts and parts[-1].endswith(f"-{seed - 1}"):
            low = parts[-1].split("-")[0]
            parts[-1] = f"{low}-{seed}"
        elif parts and parts[-1] == str(seed - 1):
            parts[-1] = f"{seed - 1}-{seed}"
        else:
            parts.append(str(seed))
    text = ",".join(parts)
    print(text)
    return text


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "play":
        play(parse_range(sys.argv[2] if len(sys.argv) > 2 else None),
             int(sys.argv[3]) if len(sys.argv) > 3 else 3,
             int(sys.argv[4]) if len(sys.argv) > 4 else DRAWS,
             int(sys.argv[5]) if len(sys.argv) > 5 else DEPTH)
    elif command == "run":
        run(sys.argv[2],
            parse_range(sys.argv[3] if len(sys.argv) > 3 else None),
            int(sys.argv[4]) if len(sys.argv) > 4 else 1)
    elif command == "heal-run":
        play_heal_run(parse_range(sys.argv[2] if len(sys.argv) > 2 else None))
    elif command == "split-seeds":
        split_seeds(parse_range(sys.argv[2] if len(sys.argv) > 2 else None))
    elif command == "check":
        sys.argv = [sys.argv[0]]
        import eval_battle_whole_check
        eval_battle_whole_check.main()
    else:
        report(parse_range(sys.argv[2] if len(sys.argv) > 2 else None))
