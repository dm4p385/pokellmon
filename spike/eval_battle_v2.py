"""Battle decision eval v2: executor battle prompts from real runs, answered
by the game.

Each point is a distinct battle moment from the logged runs (the battle action
or move menu), saved by ``spike/outcome_table.py battle-snapshot``. Every
action the menu offers was forced and the battle finished with the oracle's
move choice, over three RNG offsets (``battle-rollout``). An action's value is
the mean of: won 1 plus the party's HP fraction left, lost -1, anything else
(ran, enemy fled) 0. An action is acceptable when its value is within
TOLERANCE of the best action's. Moments where every offered action is
acceptable carry no signal and are dropped. Rules fixed before any arm runs,
in docs/eval-battle-v2.md.

  build                   write states/eval/battle_v2_points.jsonl
  run ARM N [WORKERS]     ARM: qwen | qwen_think | deepseek; N samples per point
  report                  score every battle v2 results file, per distinct state
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_decisions import ARMS, OUT, strip_thinking  # noqa: E402
from eval_v2 import SEEN_MAPS  # noqa: E402
from outcome_table import (ROM, STATES, TABLES, Emu,  # noqa: E402
                           battle_prompt)
from pokellmon.output import validate_tool_call  # noqa: E402
from pokellmon.prompts import TOOL_SETS  # noqa: E402

POINTS = OUT / "battle_v2_points.jsonl"
TOLERANCE = 0.25
WORST = -1.0  # the lowest value any action can have
BATTLE_TOOLS = ("fight", "switch", "use_item", "run")


def value(draw: dict) -> float:
    if draw["outcome"] in ("won", "caught"):
        return 1 + draw["hp"] / draw["max_hp"]
    return WORST if draw["outcome"] == "lost" else 0.0


def action_of(reply: str, situation: str) -> str | None:
    """The action id of a reply under the live executor's own rule: exactly
    one call, no prose, offered in the situation, arguments in range. None
    when the harness would reject it."""
    call, error = validate_tool_call(
        strip_thinking(reply), situation=situation,
        offered=TOOL_SETS[situation])
    if error is not None or call.name not in BATTLE_TOOLS:
        return None
    if call.name == "run":
        return "run"
    if call.name == "use_item":
        return f"item:{str(call.args[0]).upper()}"
    return f"{call.name}:{call.args[0]}"


def build() -> None:
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    metas: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(TABLES.glob("*/battle/step_*_meta.json")):
        meta = json.loads(path.read_text())
        metas[meta["key"]].append(meta | {"folder": str(path.parent)})
    keyed: dict[str, dict] = defaultdict(dict)
    for path in sorted(TABLES.glob("*/battle/outcomes_*.jsonl")):
        for row in map(json.loads, path.read_text().splitlines()):
            meta = next((m for m in metas.values() for m in m
                         if (m["run"], m["step"]) == (row["run"], row["step"])),
                        None)
            if meta is not None:
                keyed[meta["key"]][row["action"]] = row
    points, dropped = [], Counter()
    for key, actions in keyed.items():
        first = metas[key][0]
        draws = {a: row["draws"] for a, row in actions.items()}
        if any(d["invalid"] for ds in draws.values() for d in ds):
            dropped["tool refused an offered action"] += 1
            continue
        if any(d["outcome"] == "unfinished" for ds in draws.values()
               for d in ds):
            dropped["unfinished draw"] += 1
            continue
        if len(draws) < 2:
            dropped["one legal action"] += 1
            continue
        values = {a: sum(map(value, ds)) / len(ds) for a, ds in draws.items()}
        best = max(values.values())
        ok = sorted(a for a, v in values.items() if v >= best - TOLERANCE)
        if len(ok) == len(values):
            dropped["every action acceptable"] += 1
            continue
        prompt = battle_prompt(emu, Path(first["folder"]) / f"step_{first['step']}")
        points.append({
            "id": f"{first['run']}:{first['step']}", "map": first["map"],
            "split": "seen" if first["map"] in SEEN_MAPS else "held_out",
            # Some action other than run is unacceptable: the state tells
            # moves, items or switches apart, not just fight from run.
            "contested": any(a not in ok for a in values if a != "run"),
            "situation": first["situation"], "trainer": first["trainer"],
            "prompt": prompt, "acceptable": ok, "values": values,
            "outcomes": {a: [d["outcome"] for d in ds]
                         for a, ds in draws.items()},
            "logged_picks": [(m["run"], action_of(m["logged_call"], m["situation"]))
                             for m in metas[key]]})
    POINTS.write_text("".join(json.dumps(p) + "\n" for p in points))
    print(f"{len(points)} points ({dict(Counter(p['split'] for p in points))})"
          f"; dropped {dict(dropped)} -> {POINTS}")


def score(point: dict, reply: str, arm: str) -> dict:
    if arm == "qwen_think" and "</think>" not in reply:
        reply = ""  # cut off mid-thought: no answer was given
    action = action_of(reply, point["situation"])
    return {"answer": action, "parsed": action is not None,
            "correct": action in point["acceptable"],
            "regret": round(max(point["values"].values())
                            - point["values"].get(action, WORST), 2)}


def run(arm: str, samples: int, workers: int) -> None:
    call, thinking = ARMS[arm]
    points = [json.loads(line) for line in POINTS.read_text().splitlines()]
    path = OUT / f"battle_v2_results_{arm}.jsonl"
    done = Counter()
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            # A provider error is not an answer: it is retried, never scored.
            done[row["id"]] += not row["error"]
    jobs = [point for point in points
            for _ in range(samples - done[point["id"]])]

    def one(point: dict) -> dict:
        started = time.monotonic()
        try:
            reply, error = call(point["prompt"], "executor", thinking), ""
        except Exception as exc:  # noqa: BLE001 - recorded, not fatal
            reply, error = "", str(exc)[:300]
        return {"id": point["id"], "arm": arm, "reply": reply, "error": error,
                "seconds": round(time.monotonic() - started, 1),
                **score(point, reply, arm)}

    with cf.ThreadPoolExecutor(workers) as pool, path.open("a") as handle:
        for index, result in enumerate(pool.map(one, jobs), 1):
            handle.write(json.dumps(result) + "\n")
            handle.flush()
            if index % 10 == 0 or index == len(jobs):
                print(f"{arm}: {index}/{len(jobs)}", flush=True)


def report() -> None:
    points = {p["id"]: p for p in map(json.loads,
                                      POINTS.read_text().splitlines())}
    # The logged pick of every run that reached each state, as a free arm.
    logged = defaultdict(list)
    for point in points.values():
        for run_name, action in point["logged_picks"]:
            arm = "logged_deepseek" if run_name.startswith("deepseek") \
                else "logged_9b"
            logged[arm].append((point["id"], action in point["acceptable"]))
    tables = dict(logged)
    counts = {}
    for path in sorted(OUT.glob("battle_v2_results_*.jsonl")):
        name = path.stem.removeprefix("battle_v2_results_")
        # Rescore from the stored reply, so a parser or key change needs no
        # rerun.
        rows = [row for row in map(json.loads, path.read_text().splitlines())
                if row["id"] in points]
        scored = [(row, score(points[row["id"]], row["reply"], row["arm"]))
                  for row in rows if not row["error"]]
        tables[name] = [(row["id"], result["correct"])
                        for row, result in scored]
        counts[name] = (sum(not result["parsed"] for _, result in scored),
                        sum(bool(row["error"]) for row in rows))
    splits = {"seen": lambda p: p["split"] == "seen",
              "held_out": lambda p: p["split"] == "held_out",
              "contested": lambda p: p["contested"]}
    chance = []
    for keep in splits.values():
        rates = [len(p["acceptable"]) / len(p["values"])
                 for p in points.values() if keep(p)]
        chance.append(f"{sum(rates) / len(rates):.0%} n={len(rates)}"
                      if rates else "-")
    print(f"{'arm':28} " + " ".join(f"{name:>12}" for name in splits)
          + "   (mean per state, n states)")
    print(f"{'random pick (expected)':28} "
          + " ".join(f"{cell:>12}" for cell in chance))
    for arm, rows in tables.items():
        per_state = defaultdict(list)
        for point_id, correct in rows:
            per_state[point_id].append(correct)
        cells = []
        for keep in splits.values():
            scores = [sum(v) / len(v) for k, v in per_state.items()
                      if keep(points[k])]
            cells.append(f"{sum(scores) / len(scores):.0%} n={len(scores)}"
                         if scores else "-")
        unparsed, errors = counts.get(arm, (0, 0))
        extra = (f"   {len(rows)} replies, {unparsed} unparsed, {errors} "
                 "provider errors" if arm in counts else "")
        print(f"{arm:28} " + " ".join(f"{cell:>12}" for cell in cells) + extra)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "build":
        build()
    elif command == "run":
        run(sys.argv[2], int(sys.argv[3]),
            int(sys.argv[4]) if len(sys.argv) > 4 else 3)
    else:
        report()
