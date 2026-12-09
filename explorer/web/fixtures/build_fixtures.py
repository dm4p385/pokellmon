"""Build the DEV-ONLY fixtures for the explorer web app from real rows.

    .venv/bin/python explorer/web/fixtures/build_fixtures.py

Writes explorer/web/fixtures/api/... (same paths as the real /api/...json).
Everything here is read from states/ and scratch/research/ or replayed through
the same simulator code the evals used (spike/ and src/). Nothing is invented:
numbers are computed from the recorded rows, timelines are replays whose
outcome is checked against the recorded run. It is a stand-in for the real
backend (explorer/server.py) so the frontend can be built and screenshotted
without it. The app shows a DEV FIXTURE DATA banner when it reads these.
"""
from __future__ import annotations

import json
import math
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "spike"))
sys.path.insert(0, str(ROOT / "src"))

OUT = Path(__file__).resolve().parent / "api"
STATES = ROOT / "states"

import numpy as np  # noqa: E402

import eval_battle_whole as E5  # noqa: E402
import eval_episodes as EE  # noqa: E402
import gen_sft_planner as GEN  # noqa: E402
import battle_solver as BS  # noqa: E402
from pokellmon.data import MOVES, SPECIES  # noqa: E402
from pokellmon.sim.game import SimGame, party_record  # noqa: E402
from pokellmon.sim.worldgen import generate_world  # noqa: E402
from pokellmon import runner as RUNNER  # noqa: E402

COMMIT = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                        text=True).stdout.strip()


def put(rel: str, obj) -> None:
    path = OUT / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")))


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate_stat(k: int, n: int, file: str, rows_note: str, rule: str | None = None) -> dict:
    lo, hi = wilson(k, n)
    src = {"file": file, "rows": rows_note, "commit": COMMIT, "note": "95% Wilson interval, computed by build_fixtures.py"}
    if rule:
        src["rule"] = rule
    return {"value": k / n if n else 0, "lo": lo, "hi": hi, "n": n, "unit": "rate", "source": src}


def paired_diff(a: dict[str, int], b: dict[str, int]) -> dict:
    keys = sorted(set(a) & set(b))
    x = np.array([a[k] for k in keys], float)
    y = np.array([b[k] for k in keys], float)
    d = x - y
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(d), size=(5000, len(d)))
    boots = d[idx].mean(axis=1)
    return {"n": len(keys), "both": int(((x == 1) & (y == 1)).sum()), "only_a": int(((x == 1) & (y == 0)).sum()),
            "only_b": int(((x == 0) & (y == 1)).sum()), "neither": int(((x == 0) & (y == 0)).sum()),
            "mean": float(d.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5))}


def comparison(a: str, b: str, ra: dict, rb: dict, names: dict, metric: str, file: str, rowsnote: str) -> dict:
    p = paired_diff(ra, rb)
    excl = p["lo"] > 0 or p["hi"] < 0
    if excl:
        better = names[a] if p["mean"] > 0 else names[b]
        verdict = f"{better} {metric} more often; the 95% interval excludes 0."
    else:
        verdict = "The interval includes 0, so these data cannot say either is better."
    return {"a": a, "b": b, "metric": metric, "n": p["n"], "both": p["both"], "only_a": p["only_a"],
            "only_b": p["only_b"], "neither": p["neither"],
            "diff": {"value": p["mean"] * 100, "lo": p["lo"] * 100, "hi": p["hi"] * 100, "n": p["n"], "unit": "points",
                     "source": {"file": file, "rows": rowsnote, "commit": COMMIT,
                                "rule": "An arm beats another only if the 95% bootstrap CI of the paired difference "
                                        "excludes 0 (5,000 resamples here, seed 0; the report uses 10,000).",
                                "note": "paired bootstrap over cases, computed by build_fixtures.py"}},
            "verdict": verdict}


# ---------------------------------------------------------------- battles

def name_of(sp: int) -> str:
    return SPECIES[sp]["name"]


def mon_from_record(rec: dict) -> dict:
    status = rec.get("status_label")
    return {"species": rec["name"], "level": rec["level"], "hp": rec["hp"], "max_hp": rec["max_hp"],
            **({"status": status} if status and status != "OK" else {}),
            "moves": [{"name": m["name"], "pp": m["pp"], "max_pp": m["max_pp"], "type": m["type"], "power": m["power"]}
                      for m in rec["moves"]]}


def mon_from_spec(spec: dict) -> dict:
    """A scenario mon spec (species id, move ids) as a Mon. Max HP is not in the spec, so the setup shows
    HP only (max_hp = hp at start, which is how the sample is described: hp is the current HP)."""
    info = SPECIES[spec["species"]]
    return {"species": info["name"], "level": spec["level"], "hp": spec["hp"], "max_hp": spec.get("max_hp", spec["hp"]),
            "moves": [{"name": MOVES[m]["name"], "pp": spec["pp"][i], "type": MOVES[m]["type"], "power": MOVES[m]["power"]}
                      for i, m in enumerate(spec["moves"])]}


def mon_live(mon) -> dict:
    rec = party_record(mon)
    out = mon_from_record(rec)
    return out


def bag_items(game) -> list[dict]:
    items = game.state()["bag"]["items"]
    return [{"name": i["name"], "count": i["quantity"]} for i in items]


def solver_judgement(sd: dict, chosen: str | None, method_name: str = "clairvoyant portfolio",
                     honest: dict | None = None) -> dict:
    actions = []
    for a, s in sd["scores"].items():
        n = s["draws"]
        lo, hi = wilson(s["wins"], n)
        wr = s.get("win_rate", s["wins"] / n if n else 0.0)
        actions.append({"action": a, "label": action_label(a), "wins": s["wins"], "draws": n,
                        "win_rate": wr, "lo": lo, "hi": hi})
    best = sd["best"]
    wrong = sd.get("wrong") or {}
    top = max((a["wins"] for a in actions if not a["action"].startswith("item:")), default=0)
    mine = next((a for a in actions if a["action"] == chosen), None)
    if chosen is None:
        verdict = "unknown"
    elif chosen == best or (mine is not None and mine["wins"] >= top):
        verdict = "best"
    elif chosen in wrong:
        verdict = "wrong"
    else:
        verdict = "ok"
    out = {"kind": "solver",
           "method": {"name": method_name, "clairvoyant": True, "draws": sd["draws"], "depth": sd["depth"],
                      "policies": sd.get("policies")},
           "actions": actions, "best": best, "chosen": chosen, "verdict": verdict,
           "rule": "A choice is wrong when its win rate is at least 10 points below the best action's and a sign test "
                   "over paired draws rejects at 0.05 (docs/eval-v3.md). Items are never best."}
    if honest:
        out["honest"] = honest
    return out


def action_label(a: str) -> str:
    if a == "run":
        return "run"
    kind, _, rest = a.partition(":")
    if kind == "item":
        return f"use {rest.split(':')[0].title()}"
    return f"{kind}({rest})"


def honest_overlay(sd: dict, clair_row: dict | None) -> dict | None:
    if not clair_row:
        return None
    infl = clair_row["inflation"]
    actions = []
    for a, s in sd["scores"].items():
        n = s["draws"]
        wr = max(0.0, s.get("win_rate", s["wins"] / n) - infl.get(a, 0.0))
        lo, hi = wilson(round(wr * n), n)
        actions.append({"action": a, "label": action_label(a), "wins": round(wr * n), "draws": n,
                        "win_rate": wr, "lo": lo, "hi": hi})
    hb = clair_row["honest"]
    stored = clair_row["stored"]
    verdict = "best" if stored == hb else ("wrong" if clair_row["stored_wrong_honest"] else "ok")
    return {"method": {"name": "honest open loop (one fixed policy per action)", "clairvoyant": False,
                       "draws": sd["draws"], "depth": sd["depth"]},
            "actions": actions, "best": hb, "verdict": verdict, "significantly_worse": bool(clair_row["stored_wrong_honest"])}


def replay_battle(scenario: dict, picks, judge, source_file: str, rows_hint, world_version: int | None = None) -> tuple[list[dict], dict]:
    """Replay one battle through the simulator. picks(i) gives the arm's action id at decision i (None: the
    scripted rule answers). judge(i, prefix, chosen) returns a Judgement or None."""
    world = (generate_world(scenario["seed"], worldgen_version=world_version) if world_version
             else E5.generate_world(scenario["seed"]))
    E5.register(world)
    sim_runner, game = E5.open_runner(scenario, world, max_turns=E5.MAX_MODEL_TURNS, battle_stall=False)
    steps: list[dict] = []
    index = turns = invalid = 0
    outcome = "unfinished"
    error = ""
    pending: list[str] = []
    hp_start = [m.hp for m in game.mons]

    last_snap: dict = {}

    def finalize_previous() -> None:
        if steps and steps[-1]["decision"] and not steps[-1]["result"]["text"]:
            texts = [t for t in pending if t]
            evs = diff_events(steps[-1]["state"], last_snap) if last_snap else []
            evs += [{"type": "text", "text": t} for t in texts]
            steps[-1]["result"] = {"text": " ".join(e["text"] for e in evs) if evs else "Nothing visible changed.", "events": evs}

    def snapshot() -> dict:
        b = game.battle
        ai = b.active_index
        return {"kind": "battle", "turn": turns, "bag": bag_items(game),
                "player": {"name": "You", "active": ai[0], "party": [mon_live(m) for m in b.party]},
                "enemy": {"name": "Foe", "active": ai[1] if len(ai) > 1 else 0,
                          "party": [mon_live(m) for m in b.enemy_party]},
                "log": []}

    try:
        with E5.ChoiceLog(game.battle) as cl:
            turn = sim_runner.next_turn()
            while turn["kind"] == "executor":
                situation = game.state()["situation"]
                if E5.normal_decision(game, situation):
                    prefix = list(cl.choices)
                    st = snapshot()
                    finalize_previous()
                    st["log"] = [t for t in pending if t]
                    pending.clear()
                    chosen = picks(index)
                    err = None
                    if chosen is None:
                        feed = E5.scripted_reply(game, situation)
                        parsed = feed
                    else:
                        try:
                            feed = E5.checked_label(chosen, situation)
                            parsed = chosen
                        except RuntimeError as exc:
                            feed = E5.scripted_reply(game, situation)
                            parsed = None
                            err = str(exc)
                            invalid += 1
                    judgement = judge(index, prefix, chosen if chosen is not None else feed_to_action(feed))
                    ai = game.battle.active_index
                    eb = game.battle.enemy_party[ai[1] if len(ai) > 1 else 0]
                    hidden = [
                        {"label": "foe exact HP", "value": f"{eb.hp}/{eb.stats['max_hp']} (the prompt shows only a percentage)"},
                        {"label": "foe moves and PP", "value": ", ".join(f"{MOVES[m]['name']} {eb.pp[k]}" for k, m in enumerate(eb.moves))},
                    ]
                    if judgement and judgement["kind"] == "solver" and judgement["method"]["clairvoyant"]:
                        hidden.append({"label": "future RNG (clairvoyant solver)",
                                       "value": "the solver scores each action on draws whose random numbers are fixed in advance"})
                    steps.append({
                        "i": len(steps), "t_label": f"decision {index + 1}", "role": "battle", "decision": True,
                        "seen": {"prompt": turn["prompt"], "screen_text": screen_text(game, st)},
                        "reply": {"raw": feed, "reasoning": None,
                                  "reasoning_missing": "not recorded: battle replies are stored without reasoning",
                                  "parsed": parsed, "valid": err is None, **({"error": err} if err else {})},
                        "result": {"text": "", "events": []},
                        "state": st, "hidden": hidden,
                        **({"judgement": judgement} if judgement else {}),
                        "source": {"file": source_file, "rows": rows_hint(index), "commit": COMMIT},
                    })
                    index += 1
                else:
                    text = game.state().get("text") or ""
                    if text.strip():
                        pending.append(text.replace("\n", " "))
                    feed = E5.scripted_reply(game, situation)
                sim_runner.apply_executor_reply(feed)
                turns += 1
                if game.battle is None:
                    outcome = E5.OUTCOME_WORDS.get(game.battle_outcome, "unknown")
                    break
                last_snap.clear()
                last_snap.update(snapshot())
                turn = sim_runner.next_turn()
    except (E5.SimUnsupported, E5.SimEpisodeEnd) as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        finalize_previous()
        sim_runner.close()
        E5.unregister(world)
    return steps, {"outcome": outcome, "turns": turns, "decisions": index, "error": error, "invalid": invalid,
                   "tail": [t for t in pending if t], "hp_start": hp_start}


def feed_to_action(feed: str) -> str | None:
    """A harness call such as fight(2) or use_item("POTION", 2) as the solver's action id."""
    m = re.match(r'(fight|switch)\((\d+)\)', feed)
    if m:
        return f"{m.group(1)}:{m.group(2)}"
    if feed.startswith("run"):
        return "run"
    m = re.match(r'use_item\("(.+?)"(?:, *(\d+))?\)', feed)
    if m:
        return f"item:{m.group(1)}" + (f":{m.group(2)}" if m.group(2) and m.group(2) != "1" else "")
    return None


def diff_events(prev: dict, nxt: dict) -> list[dict]:
    """What visibly changed between two battle snapshots, in words (HP, faints, status, send-outs)."""
    out = []
    for side, who in (("player", "Your"), ("enemy", "Foe's")):
        a, b = prev[side], nxt[side]
        if a["active"] != b["active"] and b["active"] < len(b["party"]):
            out.append({"type": "switch", "text": f"{who} {b['party'][b['active']]['species']} is sent out."})
        for i, (m0, m1) in enumerate(zip(a["party"], b["party"])):
            if m1["hp"] != m0["hp"]:
                d = m1["hp"] - m0["hp"]
                out.append({"type": "hp", "text": f"{who} {m1['species']}: {m0['hp']} to {m1['hp']} HP ({'+' if d > 0 else ''}{d})." + (" It fainted." if m1["hp"] == 0 else "")})
            if m1.get("status") != m0.get("status"):
                out.append({"type": "status", "text": f"{who} {m1['species']}: status {m0.get('status') or 'none'} to {m1.get('status') or 'none'}."})
            for k0, k1 in zip(m0["moves"], m1["moves"]):
                if k1.get("pp") is not None and k0.get("pp") is not None and k1["pp"] < k0["pp"] and side == "player" and i == a["active"]:
                    out.append({"type": "move", "text": f"{m1['species']} used {k1['name']} (PP {k0['pp']} to {k1['pp']})."})
    pb, nb = {x["name"]: x["count"] for x in prev["bag"]}, {x["name"]: x["count"] for x in nxt["bag"]}
    for k in pb:
        if nb.get(k, 0) < pb[k]:
            out.append({"type": "item", "text": f"Used {k} (x{pb[k]} to x{nb.get(k, 0)})."})
    return out


def screen_text(game, st: dict) -> str:
    p = st["player"]["party"][st["player"]["active"]]
    e = st["enemy"]["party"][st["enemy"]["active"]]
    pct = round(100 * e["hp"] / max(1, e["max_hp"]))
    return "\n".join([f"{e['species']} Lv{e['level']}   [HP bar {pct}%]",
                      f"{p['species']} Lv{p['level']}   {p['hp']}/{p['max_hp']} HP", "",
                      (game.state().get("text") or "").replace("\n", " "),
                      "FIGHT   BAG   POKéMON   RUN"])


# ---------------------------------------------------------------- E5 whole battles

E5_DIR = STATES / "eval/battle_whole"
E5_FILE = "states/eval/battle_whole/results_qwen.jsonl"
SOLVER_SEEDS = {910001}
RULE_SEEDS = {910120}  # the rule replay does not match the recorded rule arm: kept as the red-banner example
_SOLVE_CACHE: dict = {}


def solve(scenario: dict, prefix) -> dict:
    key = (scenario["seed"], tuple(prefix))
    if key not in _SOLVE_CACHE:
        _SOLVE_CACHE[key] = BS.solve_state(scenario, tuple(prefix), draws=100, depth=2)
    return _SOLVE_CACHE[key]


def e5_title(sf: dict) -> str:
    p, e = sf["player"][0], sf["enemy"][0]
    who = "trainer" if sf["trainer"] else "wild"
    extra = f", {len(sf['player'])} vs {len(sf['enemy'])} mons" if len(sf["player"]) > 1 or len(sf["enemy"]) > 1 else ""
    return f"Lv{p['level']} {name_of(p['species'])} vs Foe Lv{e['level']} {name_of(e['species'])} ({who}{extra})"


def e5_summary(sf: dict, row: dict | None, arm: str) -> dict:
    a = sf["arms"].get(arm) if arm != "qwen" else None
    if arm == "qwen":
        if row is None:
            return None
        return {"outcome": row["outcome"], "ok": row["won"], "score": row["fought_hp"], "steps": row["decisions"],
                "bad_steps": row.get("invalid", 0), "flags": ([row["error"][:80]] if row.get("error") else []),
                **({"error": row["error"]} if row.get("error") else {})}
    return {"outcome": a["outcome"], "ok": a["won"], "score": a["fought_hp"], "steps": a["decisions"], "bad_steps": 0,
            "flags": []}


def build_e5() -> dict:
    qrows = rows(E5_DIR / "results_qwen.jsonl")
    first: dict[int, dict] = {}
    dup = Counter()
    decisions = defaultdict(list)
    for r in qrows:
        if r["kind"] == "battle":
            if r["seed"] in first:
                dup[r["seed"]] += 1
            else:
                first[r["seed"]] = r
        elif r["kind"] == "decision" and r.get("sample", 0) == 0:
            decisions[r["seed"]].append(r)
    srows = rows(E5_DIR / "results_subq.jsonl")
    sub_first = {r["seed"]: r for r in srows if r["kind"] == "battle"}
    seeds = {}
    for f in sorted((E5_DIR / "seeds").glob("*.json")):
        seeds[int(f.stem)] = json.loads(f.read_text())
    arm_ids = ["qwen", "subq", "solver", "rule", "heal", "random"]
    names = {"qwen": "Qwen 3.5 9B", "subq": "SubQ", "solver": "Solver", "rule": "Rule", "heal": "Heal rule", "random": "Random"}
    won: dict[str, dict[str, int]] = {a: {} for a in arm_ids}
    for s, sf in seeds.items():
        for a in ("random", "rule", "heal", "solver"):
            won[a][str(s)] = int(sf["arms"][a]["won"])
        if s in first:
            won["qwen"][str(s)] = int(first[s]["won"])
        if s in sub_first:
            won["subq"][str(s)] = int(sub_first[s]["won"])
    glosses = {
        "qwen": ("model", "The 9B model, prompted, choosing every battle menu action."),
        "subq": ("teacher", "A larger teacher LLM through the same prompts (only a 10-battle smoke run exists)."),
        "solver": ("reference", "Search over the simulator at every menu; the ceiling, not a fair opponent."),
        "rule": ("baseline", "The harness's scripted move choice."),
        "heal": ("baseline", "The scripted rule, but drinks a potion at a third of HP or less."),
        "random": ("baseline", "Picks uniformly among the offered actions at every menu."),
    }
    arms = []
    for a in arm_ids:
        n = len(won[a])
        k = sum(won[a].values())
        arms.append({"id": a, "label": names[a] + (" (prompted)" if a == "qwen" else ""), "role": glosses[a][0],
                     "gloss": glosses[a][1], "n": n,
                     "score": rate_stat(k, n, E5_FILE if a in ("qwen", "subq") else "states/eval/battle_whole/seeds/*.json",
                                        "first kind=battle row per seed" if a in ("qwen", "subq") else "arms." + a + ".won",
                                        "won = the battle ended in a win or catch")})
    summary = {"id": "e5", "title": "Whole battles",
               "group": "eval", "kind": "battle",
               "question": "Can the model play a whole battle, every menu decision, and win it?",
               "public": True, "n_cases": len(seeds), "arms": arms}
    comps = []
    for a, b in (("qwen", "random"), ("qwen", "rule"), ("qwen", "heal"), ("solver", "qwen"), ("solver", "rule")):
        comps.append(comparison(a, b, won[a], won[b], names, "wins", E5_FILE, "paired by seed"))
    # breakdown by trainer vs wild
    bk_rows = []
    for key, label, pred in (("wild", "Wild battle", lambda sf: not sf["trainer"]), ("trainer", "Trainer battle", lambda sf: sf["trainer"])):
        per = {}
        for a in arm_ids:
            ks = [s for s in won[a] if pred(seeds[int(s)])]
            if ks:
                per[a] = rate_stat(sum(won[a][k] for k in ks), len(ks), E5_FILE, f"{key} battles, win rate")
        bk_rows.append({"key": key, "label": label, "per_arm": per})
    breakdowns = [{"by": "kind of battle", "rows": bk_rows}]
    cases = []
    for s, sf in seeds.items():
        per_arm = {}
        for a in ("qwen", "solver", "rule", "heal", "random"):
            summ = e5_summary(sf, first.get(s), a)
            if summ:
                per_arm[a] = summ
        tags = ["trainer" if sf["trainer"] else "wild"]
        if sf["solver_vs_rule"]:
            tags.append("strategy split")
        if dup[s]:
            tags.append("duplicate battle row")
            if "qwen" in per_arm:
                per_arm["qwen"]["flags"].append("duplicate battle row (first kept)")
        cases.append({"case_id": str(s), "title": e5_title(sf), "tags": tags, "per_arm": per_arm})
    page = {"summary": summary,
            "explain": {
                "what": "Each case is one held-out battle. An arm plays every menu decision of the battle until it ends. "
                        "Send-outs, text and other non-menu turns are answered by the scripted rule, as in a live run.",
                "scoring_rule": "A battle counts as won if it ends in a win or a catch. Paired 95% percentile bootstrap "
                                "intervals over scenarios; an arm beats another only if the interval excludes 0.",
                "rule_source": {"file": "docs/eval-v3.md", "rows": "section E5", "commit": COMMIT,
                                "note": "scoring text paraphrased in the fixture; the real server quotes the file"},
                "cannot_show": [
                    "Unfinished battles (a refusal of the simulator, a whiteout) are not wins; they are not errors of the model either.",
                    "The solver sees the future random numbers; it is a ceiling, not a player.",
                    "Judged steps exist only for cases with a precomputed solver replay in this fixture; "
                    "the bad-step column elsewhere counts invalid replies only.",
                ]},
            "comparisons": comps, "breakdowns": breakdowns, "cases": cases}
    put("source/e5.json", page)

    # ---- timelines for a few cases
    for seed in (910120, 910053, 910001):
        build_e5_case(seed, seeds[seed], first.get(seed), decisions.get(seed, []), names, dup[seed])
    return summary


def build_e5_case(seed: int, sf: dict, qrow: dict | None, qdec: list[dict], names: dict, dup: int) -> None:
    scenario = E5.make_scenario(seed)
    arms_built = []
    # solver trajectory: its own best action at each menu
    with_solver = seed in SOLVER_SEEDS  # the solver replay takes minutes on bigger battles
    rec: list = []
    if with_solver:
        BS.play_policy(scenario, "solver", draws=100, depth=2, record=rec)
    solver_actions = {r["index"]: r["action"] for r in rec}

    def judge(i, prefix, chosen):
        return solver_judgement(solve(scenario, prefix), chosen)

    def run_arm(arm: str, picks, recorded: dict | None, commit: str | None, summary_row, notes: list[str]):
        hint = (lambda i: f"seed={seed}, arm={arm}, decision {i}") if arm != "qwen" else \
            (lambda i: f"seed={seed}, kind=decision, index={i}")
        file = E5_FILE if arm == "qwen" else f"states/eval/battle_whole/seeds/{seed}.json"
        steps, info = replay_battle(scenario, picks, judge, file, hint)
        # terminal step so the curve shows the end state
        steps.append(terminal_step(steps, info, file, seed))
        checks = []
        if recorded:
            checks = [
                {"name": "outcome", "recorded": str(recorded["outcome"]), "replayed": info["outcome"], "ok": recorded["outcome"] == info["outcome"]},
                {"name": "decisions", "recorded": str(recorded["decisions"]), "replayed": str(info["decisions"]), "ok": recorded["decisions"] == info["decisions"]},
            ]
            if "turns" in recorded and recorded["turns"] is not None:
                checks.append({"name": "turns", "recorded": str(recorded["turns"]), "replayed": str(info["turns"]), "ok": recorded["turns"] == info["turns"]})
        wrong = [s["i"] for s in steps if s.get("judgement") and s["judgement"].get("verdict") == "wrong"]
        rec_sum = {"outcome": info["outcome"], "ok": info["outcome"] in ("won", "caught"), "steps": info["decisions"],
                   "bad_steps": len(wrong) + info["invalid"], "flags": [],
                   **({"first_bad_step": wrong[0]} if wrong else {}),
                   **({"error": info["error"]} if info["error"] else {})}
        put(f"timeline/e5/{seed}/{arm}.json", {
            "sid": "e5", "case_id": str(seed), "arm": arm, "verified": {"ok": all(c["ok"] for c in checks) and bool(checks), "checks": checks},
            "commit": commit, "recorded": rec_sum, "steps": steps, "notes": notes})
        arms_built.append(arm)
        return steps, info

    notes_q = ["Replayed from the stored actions; no model was called.",
               "Reference verdicts are the solver's win rates over 100 paired draws at depth 2, computed for this fixture "
               "(the recorded eval stored no values along the model's own path).",
               "The recorded run stores the reply and parsed action only: no prompt text (the prompt is rebuilt by the replay) and no reasoning."]
    if dup:
        notes_q.append(f"This seed has {dup + 1} battle rows in the results file; the first is shown, the same rule the report uses.")
    if qrow:
        stored = {r["index"]: r for r in qdec}
        run_arm("qwen", lambda i: (stored[i]["action"] if i in stored else None), qrow, qrow.get("commit"), qrow, notes_q)
    a = sf["arms"]["rule"]
    if seed in RULE_SEEDS:
      run_arm("rule", lambda i: None, {"outcome": a["outcome"], "decisions": a["decisions"], "turns": a["turns"]}, COMMIT, a,
            ["Known mismatch, kept to show the failure state: this replay answers every menu with the scripted reply, which does not reproduce the recorded rule arm (a different policy), so the verification fails on purpose."])
    a = sf["arms"]["solver"]
    if with_solver:
        run_arm("solver", lambda i: solver_actions.get(i), {"outcome": a["outcome"], "decisions": a["decisions"], "turns": a["turns"]}, COMMIT, a,
                ["The solver plays its own best action (100 draws, depth 2, clairvoyant portfolio): the ceiling."])
    first_state = json.loads((OUT / f"timeline/e5/{seed}/{arms_built[0]}.json").read_text())["steps"][0]["state"]
    setup = setup_from(first_state, seed, (scenario.get("trainer_name") or "trainer") if sf["trainer"] else None)
    put(f"case/e5/{seed}.json", {"sid": "e5", "case_id": str(seed), "title": e5_title(sf), "setup": setup, "arms": arms_built})
    # compare files
    for a_, b_ in (("qwen", "rule"), ("qwen", "solver"), ("rule", "solver")):
        if a_ in arms_built and b_ in arms_built:
            put(f"compare/e5/{seed}/{a_}/{b_}.json", compare_files("e5", str(seed), a_, b_, names))


def setup_from(state: dict, seed: int, trainer) -> dict:
    return {"kind": "battle", "seed": seed, "trainer": trainer, "player": state["player"]["party"], "enemy": state["enemy"]["party"], "bag": state["bag"]}


def terminal_step(steps: list[dict], info: dict, file: str, seed: int) -> dict:
    last = steps[-1]["state"] if steps else None
    return {"i": len(steps), "t_label": "battle ended", "role": "auto", "decision": False,
            "seen": {"prompt": None, "prompt_missing": "no decision here: the battle is over", "screen_text": "\n".join(info["tail"]) or "(battle over)"},
            "reply": {"raw": None, "reasoning": None, "parsed": None, "valid": None},
            "result": {"text": f"Battle ended: {info['outcome']} after {info['turns']} turns.",
                       "events": [{"type": "end", "text": f"outcome: {info['outcome']}"}] + ([{"type": "refusal", "text": info["error"]}] if info["error"] else [])},
            "state": {**(last or {"kind": "battle", "turn": info["turns"], "player": {"name": "You", "active": 0, "party": []},
                                  "enemy": {"name": "Foe", "active": 0, "party": []}, "bag": []}),
                      "log": info["tail"], "outcome": info["outcome"], "turn": info["turns"]},
            "hidden": [], "source": {"file": file, "rows": f"seed={seed}", "commit": COMMIT}}


def compare_files(sid: str, case: str, a: str, b: str, names: dict) -> dict:
    ta = json.loads((OUT / f"timeline/{sid}/{case}/{a}.json").read_text())
    tb = json.loads((OUT / f"timeline/{sid}/{case}/{b}.json").read_text())
    da = [s["i"] for s in ta["steps"] if s["decision"]]
    db = [s["i"] for s in tb["steps"] if s["decision"]]
    aligned = []
    for k in range(max(len(da), len(db))):
        aligned.append([da[k] if k < len(da) else None, db[k] if k < len(db) else None])
    # a decision "diverges" when the parsed action differs
    first = None
    sa = {s["i"]: s for s in ta["steps"]}
    sb = {s["i"]: s for s in tb["steps"]}
    for k, (x, y) in enumerate(aligned):
        if x is None or y is None or (sa[x]["reply"]["parsed"] or "") != (sb[y]["reply"]["parsed"] or ""):
            first = k
            break
    n = len([1 for x, y in aligned if x is not None and y is not None])
    if first is None:
        summary = f"{names.get(a, a)} and {names.get(b, b)} chose the same action at all {n} aligned decisions."
    else:
        agree = first
        summary = (f"{names.get(a, a)} and {names.get(b, b)} agree on the first {agree} decision{'s' if agree != 1 else ''}; "
                   f"they first differ at decision {first + 1}. After that the two runs are no longer in the same state.")
    return {"sid": sid, "case_id": case, "a": a, "b": b, "aligned": aligned, "first_divergence": first, "summary": summary}


# ---------------------------------------------------------------- SFT battle labels + solver audit

SFT_DIR = STATES / "sft/battle_solver/scenarios"
CLAIR = ROOT / "scratch/research/clair_ordinary.json"
SFT_SIDS = ("sft_battle_solver", "solver_audit")
N_SFT_TIMELINES = 12


def build_sft_and_audit() -> list[dict]:
    clair = json.loads(CLAIR.read_text())
    clair_by = {(c["seed"], c["index"]): c for c in clair}
    seeds = sorted({c["seed"] for c in clair})
    cases, audit_cases = [], []
    n_wrong = n_dec = 0
    for seed in seeds:
        path = SFT_DIR / f"{seed}.jsonl"
        if not path.exists():
            continue
        rs = rows(path)
        decs = [r for r in rs if r["kind"] == "decision"]
        fin = [r for r in rs if r["kind"] != "decision"]
        final = fin[-1] if fin else {}
        bad = [d["index"] for d in decs if clair_by.get((seed, d["index"]), {}).get("stored_wrong_honest")]
        n_dec += sum(1 for d in decs if (seed, d["index"]) in clair_by)
        n_wrong += len(bad)
        sc = final.get("scenario")
        title = (f"Lv{sc['player'][0]['level']} {name_of(sc['player'][0]['species'])} vs Foe Lv{sc['enemy'][0]['level']} "
                 f"{name_of(sc['enemy'][0]['species'])} ({'trainer' if sc.get('trainer') else 'wild'})") if sc else f"Scenario {seed}"
        cases.append({"case_id": str(seed), "title": title, "tags": ["trainer" if decs and decs[0].get("trainer") else "wild"],
                      "situation": "battle_menu",
                      "per_arm": {"label": {"outcome": final.get("outcome") or "unfinished", "ok": None, "steps": len(decs),
                                            "bad_steps": len(bad), **({"first_bad_step": bad[0]} if bad else {}),
                                            "flags": ["label significantly worse under honest check"] if bad else []}}})
        for d in decs:
            c = clair_by.get((seed, d["index"]))
            if not c:
                continue
            idx = d["index"]
            audit_cases.append({
                "case_id": f"sft_battle_solver:{seed}:{idx}",
                "title": f"{title}, decision {idx + 1}",
                "tags": [f"link:#/s/sft_battle_solver/c/{seed}/a/label/step/{idx}"]
                        + (["label worse under honest check"] if c["stored_wrong_honest"] else []),
                "situation": d.get("situation", "battle_menu"),
                "per_arm": {
                    "stored": {"outcome": action_label(c["stored"]), "ok": not c["stored_wrong_honest"], "steps": 1,
                               "bad_steps": 1 if c["stored_wrong_honest"] else 0,
                               **({"first_bad_step": 0} if c["stored_wrong_honest"] else {}), "flags": []},
                    "honest": {"outcome": action_label(c["honest"]), "ok": True, "steps": 1, "bad_steps": 0, "flags": []},
                },
                "first_divergence": {"stored|honest": 0} if c["stored"] != c["honest"] else {},
            })
    sft_summary = {"id": "sft_battle_solver", "title": "Battle labels from the solver", "group": "dataset", "kind": "battle",
                   "question": "What action does the solver label at each battle decision, and are the labels sound?",
                   "public": True, "n_cases": len(cases),
                   "arms": [{"id": "label", "label": "Stored label (clairvoyant solver)", "role": "label_source",
                             "gloss": "The action the dataset trains on: the solver's best action at that state.",
                             "n": len(cases)}]}
    put("source/sft_battle_solver.json", {
        "summary": sft_summary,
        "explain": {"what": "Each case is one generated battle. At every menu the solver scored each offered action over 200 paired draws "
                            "and the best became the training label. This page replays those battles with the labels as the player.",
                    "scoring_rule": "A label is judged by the honest check: one fixed policy per action, chosen without peeking at the "
                                    "future random numbers. A label is flagged when it is significantly worse than the honest best.",
                    "rule_source": {"file": "scratch/research/clairvoyance_check.txt", "commit": COMMIT},
                    "cannot_show": ["Only the 81 scenarios that the clairvoyance check covered are listed here.",
                                    "The dataset itself is not regenerated; this page only reads and replays it."]},
        "comparisons": [], "breakdowns": [], "cases": cases})
    audit_summary = {"id": "solver_audit", "title": "Is the solver right?", "group": "audit", "kind": "battle_point",
                     "question": "At each labelled battle decision, does the stored (clairvoyant) label survive an honest, non-peeking check?",
                     "public": True, "n_cases": len(audit_cases),
                     "arms": [{"id": "stored", "label": "Stored label (clairvoyant)", "role": "label_source",
                               "gloss": "The solver's best action when it can see the future random numbers.", "n": len(audit_cases),
                               "score": rate_stat(n_dec - n_wrong, n_dec, "scratch/research/clair_ordinary.json", "stored_wrong_honest == false",
                                                  "wrong = significantly worse than the honest best (docs/eval-v3.md)")},
                              {"id": "honest", "label": "Honest solver", "role": "reference",
                               "gloss": "The best action when each action uses one fixed policy chosen without peeking.", "n": len(audit_cases)}]}
    put("source/solver_audit.json", {
        "summary": audit_summary,
        "explain": {"what": "Every labelled decision in the clairvoyance check, with the stored label next to the honest best.",
                    "scoring_rule": "A stored label counts as worse when it is significantly worse than the honest best action "
                                    "(10 points and a sign test at 0.05).",
                    "rule_source": {"file": "scratch/research/clairvoyance_check.py", "rows": "stored_wrong_honest", "commit": COMMIT},
                    "cannot_show": ["The honest values are one policy per action; a different portfolio could rank differently."]},
        "comparisons": [], "breakdowns": [], "cases": audit_cases})
    # timelines for the first seeds
    for seed in seeds[:N_SFT_TIMELINES]:
        build_sft_case(seed, clair_by)
    return [sft_summary, audit_summary]


def build_sft_case(seed: int, clair_by: dict) -> None:
    rs = rows(SFT_DIR / f"{seed}.jsonl")
    decs = {r["index"]: r for r in rs if r["kind"] == "decision"}
    final = [r for r in rs if r["kind"] != "decision"][-1]
    scenario = final["scenario"]
    sf = scenario
    def judge(i, prefix, chosen):
        d = decs.get(i)
        if not d:
            return None
        return solver_judgement(d["solver"], chosen, honest=honest_overlay(d["solver"], clair_by.get((seed, i))))

    steps, info = replay_battle(scenario, lambda i: decs[i]["action"] if i in decs else None, judge,
                                f"states/sft/battle_solver/scenarios/{seed}.jsonl", lambda i: f"seed={seed}, kind=decision, index={i}",
                                world_version=1)
    prompt_ok = [(s["seen"]["prompt"] == decs[s["i"]]["prompt"]) for s in steps if s["i"] in decs]
    checks = [{"name": "replayed prompts equal the stored prompts, byte for byte", "recorded": f"{len(decs)} stored decisions",
               "replayed": f"{len(prompt_ok)} replayed, {sum(prompt_ok)} identical", "ok": all(prompt_ok) and len(prompt_ok) > 0}]
    steps.append(terminal_step(steps, info, f"states/sft/battle_solver/scenarios/{seed}.jsonl", seed))
    bad = [s["i"] for s in steps if s.get("judgement") and s["judgement"].get("honest", {}).get("significantly_worse")]
    put(f"timeline/sft_battle_solver/{seed}/label.json", {
        "sid": "sft_battle_solver", "case_id": str(seed), "arm": "label",
        "verified": {"ok": all(c["ok"] for c in checks), "checks": checks}, "commit": COMMIT,
        "recorded": {"outcome": info["outcome"], "ok": None, "steps": info["decisions"], "bad_steps": len(bad),
                     **({"first_bad_step": bad[0]} if bad else {}), "flags": []},
        "steps": steps,
        "notes": ["The player here is the stored label: its action at each decision is what the dataset trains on.",
                  "The solver values are the stored ones (200 draws, depth 2, clairvoyant). Honest overlays come from "
                  "scratch/research/clair_ordinary.json (honest win rate = stored win rate minus the stored inflation)."]})
    setup = setup_from(steps[0]["state"], seed, (scenario.get("trainer_name") or "trainer") if scenario.get("trainer") else None)
    put(f"case/sft_battle_solver/{seed}.json", {"sid": "sft_battle_solver", "case_id": str(seed),
                                                  "title": [c for c in json.loads((OUT / 'source/sft_battle_solver.json').read_text())['cases'] if c['case_id'] == str(seed)][0]["title"],
                                                  "setup": setup, "arms": ["label"]})


# ---------------------------------------------------------------- worlds (E3, E7)

E3_DIR = STATES / "eval/episodes_v4"
E3_ARMS = ["qwen", "subq", "oracle", "explorer", "random"]
STEP_WORDS = {"got": "Receive the item", "open": "Open the way past the blocker", "badge": "Win the badge"}


def humanize_step(label: str) -> str:
    kind, _, rest = label.partition(":")
    return f"{STEP_WORDS.get(kind, kind)}{' (' + rest + ')' if rest else ''}"


def world_data(seed: int, version: int) -> dict:
    world = generate_world(seed, battle_gates=GEN.world_setting(seed), worldgen_version=version)
    key = lambda k: f"{k[0]}.{k[1]}"
    maps, conns = {}, []
    people_by_map = defaultdict(list)
    for (k, x, y), person in world.people.items():
        kind = "trainer" if person.is_trainer else (person.role or "person")
        people_by_map[k].append({"x": x, "y": y, "kind": kind, "name": person.name})
    for k, m in world.maps.items():
        maps[key(k)] = {
            "name": m["name"], "width": int(m["width"]), "height": int(m["height"]), "terrain": list(m["terrain"]),
            "warps": [{"x": w["x"], "y": w["y"], "to": key(w["to"])} for w in m["warps"]],
            "objects": people_by_map.get(k, []),
            "signs": [{"x": x, "y": y} for (x, y) in m["signs"]],
        }
        for c in m["connections"]:
            conns.append({"from": key(k), "to": key(c["to"]), "direction": c["direction"]})
    return {"seed": seed, "worldgen_version": version, "maps": maps, "connections": conns,
            "quest": {"steps": list(world.quest.steps)}}


class ReplayArm(EE.Arm):
    """Returns the stored planner replies by decision index (the repair reply when the prompt asks for one)."""

    def __init__(self, name: str, decisions: list[dict]) -> None:
        self.name = name
        self.decisions = decisions

    def __call__(self, prompt: str, role: str, thinking: bool) -> str:
        row = self.decisions[self.teacher.decision_index]
        if "== REJECTED ==" in prompt and row.get("repair_reply"):
            return row["repair_reply"]
        return row["reply"]


def screen_from(text: str | None) -> str | None:
    """What a player would see on the overworld screen: place, party, map, game text. Not the checklist, tools, goal."""
    if not text:
        return None
    keep = []
    m = re.search(r"== SITUATION ==\n(.*?)\n\n(map .*?)\nP you", text, re.S)
    if m:
        keep.append(m.group(1).split("\nProgress:")[0])
        keep.append(m.group(2))
    t = re.search(r"== TEXT READ ==\n(.*?)(\n== |\Z)", text, re.S)
    if t and t.group(1).strip():
        keep.append("TEXT: " + t.group(1).strip())
    return "\n\n".join(keep) or None


def replay_world(arm_name: str, seed: int, stored_world: dict, decisions: list[dict]) -> tuple[list[dict], dict, dict]:
    G: list = []
    PATH: list = []
    STEPS: list = []
    pending: dict = {}
    orig_init, orig_walk = SimGame.__init__, SimGame.walk
    orig_rec, orig_plan = RUNNER.Runner._record, EE.EpisodeTeacher.plan

    def ini(self, *a, **k):
        orig_init(self, *a, **k)
        G.append(self)

    def walk(self, d):
        orig_walk(self, d)
        PATH.append((self.key, self.x, self.y))

    def plan(self, obs):
        out = orig_plan(self, obs)
        pending.clear()
        pending.update(index=self.decision_index, prompt=self.planner_prompt, scores=dict(self.quest_scores or {}),
                       stay=self.quest_stay, label=getattr(self, "label", None),
                       raw=(self.chats[-1]["raw"] if self.chats else None))
        return out

    def rec(self, step, frame, situation, auto, call, result, *a, **k):
        g = G[-1]
        rendered = k.get("rendered", a[2] if len(a) > 2 else None)
        progress = k.get("progress", a[4] if len(a) > 4 else [])
        STEPS.append({"step": step, "situation": situation, "auto": auto, "call": call, "result": result,
                      "x": g.x, "y": g.y, "key": g.key, "map": g.map_name(), "text": getattr(rendered, "text", None),
                      "path": list(PATH), "flags": sorted(g.quest_flags), "party": [party_record_live(m) for m in g.mons],
                      "progress": progress, "decision": dict(pending) if pending else None})
        PATH.clear()
        pending.clear()
        return orig_rec(self, step, frame, situation, auto, call, result, *a, **k)

    SimGame.__init__, SimGame.walk = ini, walk
    RUNNER.Runner._record, EE.EpisodeTeacher.plan = rec, plan
    out = Path(tempfile.mkdtemp())
    try:
        arm = ReplayArm(arm_name, decisions) if arm_name in ("qwen", "subq") else EE.make_arm(arm_name)
        EE.play_one(arm, seed, out_dir=out, log=lambda *x: None, battle_player=stored_world["battle_player"])
    finally:
        SimGame.__init__, SimGame.walk = orig_init, orig_walk
        RUNNER.Runner._record, EE.EpisodeTeacher.plan = orig_rec, orig_plan
    replayed = rows(out / arm_name / f"{seed}.jsonl")
    return STEPS, [r for r in replayed if r["kind"] == "world"][0], {"decisions": [r for r in replayed if r["kind"] == "decision"]}


def party_record_live(mon) -> dict:
    return mon_from_record(party_record(mon))


def build_world_timeline(arm: str, seed: int, sid: str, stored_world: dict, stored_decisions: list[dict]) -> dict:
    steps_raw, rworld, rdec = replay_world(arm, seed, stored_world, stored_decisions)
    quest_steps = world_data(seed, stored_world["worldgen_version"])["quest"]["steps"]
    decision_by_step: dict[int, dict] = {}
    for sd, d in zip(stored_decisions, steps_raw and [s["decision"] for s in steps_raw if s["decision"]]):
        pass
    steps, prev_map, prev_xy = [], None, None
    dec_rows = {d["step"]: d for d in stored_decisions}
    for n, r in enumerate(steps_raw):
        dec = r["decision"]
        row = dec_rows.get(r["step"])
        key = r["key"]
        tiles = [(x, y) for (k, x, y) in r["path"] if k == key]
        if prev_xy and prev_map == key and tiles:
            tiles = [prev_xy] + tiles
        mapkey = f"{key[0]}.{key[1]}"
        progress = sum(1 for s in quest_steps if s in r["flags"]) / max(1, len(quest_steps))
        battle = r["situation"].startswith("battle")
        role = "planner" if dec else ("battle" if battle else ("auto" if r["auto"] else "scripted"))
        events = []
        for p in r["progress"] or []:
            events.append({"type": "progress", "text": p.get("text") or p.get("event") or json.dumps(p)[:100]})
        if battle:
            events.append({"type": "battle", "text": "in a battle"})
        if "whiteout" in r["result"].lower():
            events.append({"type": "whiteout", "text": "whiteout"})
        if r["result"].startswith("error:") or r["result"].startswith("refused"):
            events.append({"type": "rejection", "text": r["result"][:100]})
        step: dict = {
            "i": n, "t_label": (f"decision {dec['index'] + 1}" if dec else f"step {r['step']}"), "role": role, "decision": bool(dec),
            "seen": ({"prompt": dec["prompt"], "screen_text": screen_from(dec["prompt"]) or screen_from(r["text"])} if dec else
                     {"prompt": None, "prompt_missing": "no model was asked here: this step is answered by the scripted executor"
                                                          if not r["auto"] else "an automatic text advance: no one chose",
                      "screen_text": screen_from(r["text"])}),
            "reply": ({"raw": dec.get("raw"), "reasoning": None,
                       "reasoning_missing": "the planner reply carries its short rationale in the text above; no separate reasoning was recorded",
                       "parsed": (row or {}).get("final_label") or dec.get("label"), "valid": (row["valid"] if row else True),
                       **({"error": row["first_rejected"] or row["final_rejected"]} if row and (row["first_rejected"] or row["final_rejected"]) else {})}
                      if dec else {"raw": r["call"], "reasoning": None, "parsed": r["call"], "valid": not r["result"].startswith("error:"),
                                   "reasoning_missing": "scripted executor: there is no reasoning"}),
            "result": {"text": f"{r['call']} -> {r['result']}", "events": events},
            "state": {"kind": "world", "map": mapkey, "map_name": r["map"], "x": r["x"], "y": r["y"], "path": [list(t) for t in tiles],
                      "flags": r["flags"], "quest_progress": progress, "party": r["party"],
                      **({"target": dec["label"]} if dec and dec.get("label") else {}), "situation": r["situation"]},
            "hidden": [],
            "source": {"file": f"states/eval/episodes_v4/{arm}/{seed}.jsonl", "rows": (f"kind=decision, index={dec['index']}" if dec else f"harness step {r['step']} (replayed)"),
                       "commit": COMMIT},
        }
        if dec:
            scores = dec["scores"]
            best = max(scores, key=lambda k: (scores[k], k)) if scores else None
            step["hidden"].append({"label": "quest oracle scores", "value": ", ".join(f"{k}={v:g}" for k, v in sorted(scores.items())) or "none"})
            step["hidden"].append({"label": "value of staying put", "value": f"{dec['stay']:g}"})
            step["judgement"] = {"kind": "oracle", "scores": [{"label": k, "score": v} for k, v in sorted(scores.items(), key=lambda kv: -kv[1])],
                                 "chosen": step["reply"]["parsed"], "best": best,
                                 "accepted": (row["valid"] if row else None),
                                 **({"rejected_reason": row["first_rejected"] or row["final_rejected"]} if row and (row["first_rejected"] or row["final_rejected"]) else {})}
        steps.append(step)
        prev_map, prev_xy = key, (r["x"], r["y"])
    bad = [s["i"] for s in steps if s["decision"] and s["reply"].get("error")]
    checks = [
        {"name": "final quest progress", "recorded": str(stored_world["final_progress"]), "replayed": str(rworld["final_progress"]),
         "ok": stored_world["final_progress"] == rworld["final_progress"]},
        {"name": "harness steps", "recorded": str(stored_world["steps"]), "replayed": str(rworld["steps"]), "ok": stored_world["steps"] == rworld["steps"]},
        {"name": "stop cause", "recorded": stored_world["stop"], "replayed": rworld["stop"], "ok": stored_world["stop"] == rworld["stop"]},
        {"name": "planner labels", "recorded": f"{len(stored_decisions)} decisions",
         "replayed": f"{sum(1 for a, b in zip(stored_decisions, rdec['decisions']) if a['label'] == b['label'])} of {len(rdec['decisions'])} equal",
         "ok": [d['label'] for d in stored_decisions] == [d['label'] for d in rdec['decisions']]},
    ]
    timeline = {"sid": sid, "case_id": str(seed), "arm": arm, "verified": {"ok": all(c["ok"] for c in checks), "checks": checks},
                "commit": (stored_world.get("commit") or "")[:7] or None,
                "recorded": world_summary(stored_world, stored_decisions),
                "steps": steps, "notes": [
                    "Rebuilt by replaying the stored planner replies through the simulator; no model was called." if arm in ("qwen", "subq")
                    else "A deterministic arm: re-run in the simulator rather than read from a log.",
                    "Per-step positions and tiles walked come from the simulator; the recorded run stored only the planner decisions."]}
    put(f"timeline/{sid}/{seed}/{arm}.json", timeline)
    return timeline


def world_summary(w: dict, decs: list[dict]) -> dict:
    rej = [d for d in decs if d.get("first_rejected") or d.get("final_rejected")]
    flags = []
    if w["stop_cause"] == "whiteout":
        flags.append("whiteout")
    return {"outcome": w["stop_cause"], "ok": bool(w["badge"]), "score": w["progress_fraction"], "steps": w["steps"],
            "bad_steps": len(rej), **({"first_bad_step": rej[0]["step"]} if rej else {}), "flags": flags}


def build_e3() -> dict:
    per_arm_world: dict[str, dict[int, dict]] = {}
    per_arm_dec: dict[str, dict[int, list]] = {}
    for arm in E3_ARMS:
        per_arm_world[arm], per_arm_dec[arm] = {}, {}
        for f in sorted((E3_DIR / arm).glob("*.jsonl")):
            rs = rows(f)
            w = [r for r in rs if r["kind"] == "world"]
            if not w:
                continue
            per_arm_world[arm][int(f.stem)] = w[0]
            per_arm_dec[arm][int(f.stem)] = [r for r in rs if r["kind"] == "decision"]
    names = {"qwen": "Qwen 3.5 9B", "subq": "SubQ", "oracle": "Quest oracle", "explorer": "Scripted explorer", "random": "Random"}
    glosses = {"qwen": ("model", "The 9B model picks a target at each planner decision; a scripted executor walks there."),
               "subq": ("teacher", "A larger teacher LLM as planner (only a partial run exists)."),
               "oracle": ("reference", "Picks the target with the best exact quest score; sees the generator's quest."),
               "explorer": ("baseline", "Scripted: visits anything not yet done, then leaves through an exit."),
               "random": ("baseline", "Picks a valid target uniformly at random.")}
    seeds = sorted(set().union(*[set(v) for v in per_arm_world.values()]))
    arms = []
    for a in E3_ARMS:
        ws = per_arm_world[a]
        k = sum(1 for w in ws.values() if w["badge"])
        arms.append({"id": a, "label": names[a] + (" (prompted)" if a == "qwen" else ""), "role": glosses[a][0], "gloss": glosses[a][1],
                     "n": len(ws), "score": rate_stat(k, len(ws), f"states/eval/episodes_v4/{a}/*.jsonl", "kind=world rows, badge == true",
                                                       "reaching the badge within 60 planner decisions")})
    badge = {a: {str(s): int(w["badge"]) for s, w in per_arm_world[a].items()} for a in E3_ARMS}
    comps = [comparison(a, b, badge[a], badge[b], names, "reach the badge", "states/eval/episodes_v4", "paired by world seed")
             for a, b in (("qwen", "random"), ("qwen", "explorer"), ("oracle", "qwen"))]
    # breakdown: how each arm's episodes ended
    causes = sorted({w["stop_cause"] for ws in per_arm_world.values() for w in ws.values()})
    bk = []
    for c in causes:
        per = {}
        for a in E3_ARMS:
            ws = per_arm_world[a]
            per[a] = rate_stat(sum(1 for w in ws.values() if w["stop_cause"] == c), len(ws), f"states/eval/episodes_v4/{a}/*.jsonl", f"stop_cause == {c}")
        bk.append({"key": c, "label": {"badge": "Won the badge", "whiteout": "Whiteout (all mons fainted)", "decision cap": "Ran out of decisions (60)",
                                       "exhausted": "Nothing left to try", "refusal": "Harness refused", "step cap": "Step cap"}.get(c, c), "per_arm": per})
    cases = []
    for s in seeds:
        per_arm = {a: world_summary(per_arm_world[a][s], per_arm_dec[a][s]) for a in E3_ARMS if s in per_arm_world[a]}
        w0 = next(per_arm_world[a][s] for a in E3_ARMS if s in per_arm_world[a])
        cases.append({"case_id": str(s), "title": f"World {s}: {w0['chain_length']}-step quest" + (", gated battles" if w0["battle_gates"] else ""),
                      "tags": (["gated"] if w0["battle_gates"] else []) + [f"quest length {w0['chain_length']}"], "per_arm": per_arm})
    summary = {"id": "e3", "title": "Planning a whole quest", "group": "eval", "kind": "world",
               "question": "Given a generated world, can the model pick the right next target, over and over, until it earns the badge?",
               "public": True, "n_cases": len(seeds), "arms": arms}
    put("source/e3.json", {"summary": summary,
                           "explain": {"what": "Each case is a generated world with a quest (get items, open the way, win a badge). The planner "
                                               "picks one target at a time from what has been seen; a scripted executor carries it out.",
                                       "scoring_rule": "Reaching the badge within 60 planner decisions counts as a success; progress is the fraction of quest steps done. "
                                                       "Paired bootstrap intervals over world seeds.",
                                       "rule_source": {"file": "docs/eval-v3.md", "rows": "section E3", "commit": COMMIT,
                                                       "note": "paraphrased in the fixture; the real server quotes the file"},
                                       "cannot_show": ["The SubQ arm covers only 16 of 100 worlds, so it is not comparable.",
                                                       "The recorded run stores only planner decisions; per-step positions come from replay.",
                                                       "A battle inside a world is played by the fast solver for every arm, so battle skill is not measured here."]},
                           "comparisons": comps, "breakdowns": [{"by": "how the episode ended", "rows": bk}], "cases": cases})
    seed = 900004
    put(f"world/e3/2/{seed}.json", world_data(seed, 2))
    quest = world_data(seed, 2)["quest"]["steps"]
    arms_built = []
    for a in ("qwen", "oracle", "explorer", "random"):
        if seed in per_arm_world[a]:
            build_world_timeline(a, seed, "e3", per_arm_world[a][seed], per_arm_dec[a][seed])
            arms_built.append(a)
    w0 = per_arm_world["qwen"][seed]
    put(f"case/e3/{seed}.json", {"sid": "e3", "case_id": str(seed), "title": f"World {seed}: {w0['chain_length']}-step quest",
                                 "setup": {"kind": "world", "seed": seed, "worldgen_version": 2, "quest_steps": [humanize_step(q) for q in quest],
                                           "start_map": world_data(seed, 2)["maps"]["100.0"]["name"]},
                                 "arms": arms_built, "world_ref": f"/api/world/e3/2/{seed}.json"})
    for a_, b_ in (("qwen", "oracle"), ("qwen", "explorer"), ("oracle", "explorer")):
        put(f"compare/e3/{seed}/{a_}/{b_}.json", compare_files("e3", str(seed), a_, b_, names))
    return summary


# E7 executor points ------------------------------------------------------------------

E7_DIR = STATES / "eval/executor_v3b"


def build_e7() -> dict:
    prompts = {}
    for f in sorted((E7_DIR / "prompts").glob("*.jsonl")):
        for r in rows(f):
            if "id" in r and "prompt" in r:
                prompts[r["id"]] = r
    arms = ["qwen", "subq", "scripted", "random"]
    names = {"qwen": "Qwen 3.5 9B", "subq": "SubQ", "scripted": "Scripted executor", "random": "Random"}
    res = {a: {r["id"]: r for r in rows(E7_DIR / f"results/results_{a}.jsonl") if r["sample"] == 0} for a in arms}
    correct = {a: {i: int(bool(r["correct"])) for i, r in res[a].items()} for a in arms}
    glosses = {"qwen": ("model", "The 9B model, prompted, makes the next tool call."),
               "subq": ("teacher", "A larger teacher LLM, same prompt."),
               "scripted": ("reference", "The scripted executor: its call is the reference behaviour."),
               "random": ("baseline", "A random plausible tool call.")}
    arm_sums = [{"id": a, "label": names[a], "role": glosses[a][0], "gloss": glosses[a][1], "n": len(correct[a]),
                 "score": rate_stat(sum(correct[a].values()), len(correct[a]), f"states/eval/executor_v3b/results/results_{a}.jsonl",
                                    "sample == 0, correct == true", "correct = accepted by the harness and moved toward the target")}
                for a in arms]
    comps = [comparison(a, b, correct[a], correct[b], names, "make a correct call", "states/eval/executor_v3b/results", "paired by point id")
             for a, b in (("qwen", "random"), ("qwen", "subq"), ("scripted", "qwen"))]
    bysit = defaultdict(list)
    for i, p in prompts.items():
        bysit[p["situation"]].append(i)
    bk = [{"key": s, "label": s.replace("_", " "), "per_arm": {a: rate_stat(sum(correct[a].get(i, 0) for i in ids), len(ids), f"states/eval/executor_v3b/results/results_{a}.jsonl", f"situation == {s}") for a in arms}}
          for s, ids in sorted(bysit.items(), key=lambda kv: -len(kv[1]))]
    cases = []
    for i, p in prompts.items():
        per = {}
        for a in arms:
            r = res[a].get(i)
            if r:
                outcome = "correct" if r["correct"] else ("refused" if not r["accepted"] else "wrong")
                per[a] = {"outcome": outcome, "ok": bool(r["correct"]), "steps": 1, "bad_steps": 0 if r["correct"] else 1,
                          **({} if r["correct"] else {"first_bad_step": 0}), "flags": []}
        agree = len({res[a][i]["call"] for a in arms if i in res[a]}) == 1
        cases.append({"case_id": i, "title": f"{p['situation'].replace('_', ' ')}, world {p['seed']} step {p['step']}", "tags": [p["situation"]],
                      "situation": p["situation"], "per_arm": per, "first_divergence": {} if agree else {"qwen|scripted": 0}})
    summary = {"id": "e7", "title": "One executor call", "group": "eval", "kind": "executor_point",
               "question": "Given one game moment and a target, does the model make a tool call that works toward it?",
               "public": True, "n_cases": len(cases), "arms": arm_sums}
    put("source/e7.json", {"summary": summary,
                           "explain": {"what": "Each case is one moment from a generated world, frozen with its target. The arm makes one tool call; the harness runs it "
                                               "from the saved state and checks whether it was accepted and moved toward the target.",
                                       "scoring_rule": "A call is correct when the harness accepts it and it makes progress on the target (distance dropped, target reached, or the right dialogue step).",
                                       "rule_source": {"file": "spike/eval_executor.py", "rows": "replay()", "commit": COMMIT},
                                       "cannot_show": ["One call is not a whole episode: a correct call can still lead to a dead end later.",
                                                       "Reasoning was not recorded for these replies."]},
                           "comparisons": comps, "breakdowns": [{"by": "situation", "rows": bk}], "cases": cases})
    for pid in ("900100-00", "900100-02", "900101-01"):
        build_e7_point(pid, prompts[pid], res, arms, names)
    return summary


def build_e7_point(pid: str, p: dict, res: dict, arms: list[str], names: dict) -> None:
    seed = p["seed"]
    wd = world_data(seed, 1)
    put(f"world/e7/1/{seed}.json", wd)
    loc = re.search(r"Location: (.+?) \((\d+), (\d+)\)", p["prompt"])
    mapname, x, y = loc.group(1), int(loc.group(2)), int(loc.group(3))
    mapkey = next((k for k, m in wd["maps"].items() if m["name"] == mapname), "100.0")
    groups: dict = {}
    for a in arms:
        if pid in res[a]:
            r = res[a][pid]
            key = (r["call"] or r["reply"], r["accepted"], r["progress"], r["correct"], r["reason"])
            groups.setdefault(key, []).append(names[a])
    cands = [{"call": k[0], "accepted": k[1], "progress": k[2], "correct": k[3], "reason": f"{', '.join(v)}: {k[4]}"} for k, v in groups.items()]
    put(f"case/e7/{pid}.json", {"sid": "e7", "case_id": pid, "title": f"{p['situation'].replace('_', ' ')}, world {seed} step {p['step']}",
                                "setup": {"kind": "point", "seed": seed, "note": "One frozen game moment; each arm makes one call from it."},
                                "arms": arms, "world_ref": f"/api/world/e7/1/{seed}.json"})
    for a in arms:
        r = res[a][pid]
        step = {"i": 0, "t_label": "the point", "role": "executor", "decision": True,
                "seen": {"prompt": p["prompt"], "screen_text": screen_from(p["prompt"])},
                "reply": {"raw": r["reply"], "reasoning": None, "reasoning_missing": "not recorded for this eval", "parsed": r["call"],
                          "valid": r["accepted"], **({"error": r["reason"]} if not r["accepted"] else {})},
                "result": {"text": f"{'accepted' if r['accepted'] else 'refused'}: {r['reason']}",
                           "events": [{"type": "check", "text": f"progress: {r['progress']}, correct: {r['correct']}"}]},
                "state": {"kind": "world", "map": mapkey, "map_name": mapname, "x": x, "y": y, "path": [], "flags": [], "party": [],
                          "situation": p["situation"]},
                "hidden": [{"label": "reference calls", "value": "the harness checks the call against the target; the other arms' calls are shown in the reference panel"}],
                "judgement": {"kind": "candidates", "candidates": cands, "chosen": r["call"] or r["reply"], "correct": bool(r["correct"])},
                "source": {"file": f"states/eval/executor_v3b/results/results_{a}.jsonl", "rows": f"id={pid}", "commit": COMMIT}}
        put(f"timeline/e7/{pid}/{a}.json", {"sid": "e7", "case_id": pid, "arm": a,
                                             "verified": {"ok": True, "checks": [{"name": "recorded call, accepted, correct",
                                                                                   "recorded": f"{r['call']} / {r['accepted']} / {r['correct']}",
                                                                                   "replayed": f"{r['call']} / {r['accepted']} / {r['correct']}", "ok": True}]},
                                             "commit": COMMIT,
                                             "recorded": {"outcome": "correct" if r["correct"] else "wrong", "ok": bool(r["correct"]), "steps": 1,
                                                          "bad_steps": 0 if r["correct"] else 1, "flags": []},
                                             "steps": [step],
                                             "notes": ["Fixture note: this point's recorded result is shown as stored; the real server re-runs the call from the saved state to verify it."]})
    for a_, b_ in (("qwen", "scripted"), ("qwen", "subq")):
        put(f"compare/e7/{pid}/{a_}/{b_}.json", compare_files("e7", pid, a_, b_, names))


# ---------------------------------------------------------------- main

def main() -> None:
    """With no argument: rebuild everything. With names (e5 e3 e7 sft overview): rebuild only those (the
    overview is always rewritten from the source summaries on disk)."""
    import shutil
    only = set(sys.argv[1:])
    if not only and OUT.exists():
        shutil.rmtree(OUT)
    if not only or "e5" in only:
        build_e5()
    if not only or "e3" in only:
        build_e3()
    if not only or "e7" in only:
        build_e7()
    if not only or "sft" in only:
        build_sft_and_audit()
    order = ["e5", "e3", "e7", "sft_battle_solver", "solver_audit"]
    sums = [json.loads((OUT / f"source/{sid}.json").read_text())["summary"] for sid in order if (OUT / f"source/{sid}.json").exists()]
    put("overview.json", {"project": {
        "title": "pokellmon explorer",
        "blurb": [
            "A small open LLM (Qwen 3.5 9B) plays the early game of a Pokemon-style RPG through a text harness: it reads the game state as text and answers with tool calls.",
            "Training and most evals use synthetic worlds and battles that a Python simulator reproduces exactly (checked against the real game); a few evals run on Pokemon FireRed itself.",
            "Every model is compared on the same cases with reference players: a search solver (ceiling), scripted rules, a teacher LLM (SubQ) and random play. This explorer lets you replay any case step by step and check how it was scored."]},
        "sources": sums})
    print("fixtures written to", OUT)


if __name__ == "__main__":
    main()
