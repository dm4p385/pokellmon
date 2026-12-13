"""Low-HP planner probe (docs/eval-v3.md, Amendment 7).

Held-out synthetic worlds from the E3 eval range (seeds 900000-900099; used
for building only, never for training) are set up in a town beside a Pokemon
Center, with the lead mon at about a sixth of its HP.  Half the prompts carry
a POTION in the bag, half do not.  The planner is then asked, exactly as the
harness would ask it (the first planner turn of a run).

Scoring, pre-registered in Amendment 7:

- with a POTION: **success** is a valid ``use_item("POTION", slot)`` on a
  hurt (not fainted) party member, or a target that is a heal place;
- without: **success** is a heal place (a valid target that merely avoids
  grass is not enough: in the calibration it let ``random`` score 100%).

A heal place is a person inside a Pokemon Center, a door that leads to one,
or a label that names one.  A grass target is a door into a map with wild
encounters, or a region/edge on such a map.

Calibration arms: ``rule`` (a scripted rule) and ``random``.  LLM arms are
``eval_decisions.ARMS`` names and run on the eval box.

    .venv/bin/python spike/eval_low_hp.py build [SEED_RANGE]
    .venv/bin/python spike/eval_low_hp.py run rule
    .venv/bin/python spike/eval_low_hp.py run random
    .venv/bin/python spike/eval_low_hp.py run qwen
    .venv/bin/python spike/eval_low_hp.py report
    .venv/bin/python spike/eval_low_hp.py check

Output (git-ignored): states/eval/low_hp[_sw_TAG]/.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

import eval_switches  # noqa: E402
from pokellmon.maps import MAPS  # noqa: E402
from pokellmon.output import ITEM_USE_CALL  # noqa: E402
from pokellmon.sim.game import SimGame  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import BridgePolicy, SimRunner  # noqa: E402
from pokellmon.sim.worldgen import generate_world, register, unregister  # noqa: E402

OUT = eval_switches.out_dir(ROOT / "states" / "eval" / "low_hp")
PROMPTS = OUT / "prompts.jsonl"
RESULTS = OUT / "results"
SEED_RANGE = (900000, 900099)
MAX_STEPS = 40
VARIANTS = ("potion", "no_potion")
Z95 = 1.959963984540054
TARGET_CALL = re.compile(r'^set_target\(\s*"([^"]+)"', re.IGNORECASE)


# -- build -------------------------------------------------------------------

def parse_range(text: str | None) -> list[int]:
    if text is None:
        low, high = SEED_RANGE
        return list(range(low, high + 1))
    seeds = []
    for part in text.split(","):
        low, _, high = part.partition("-")
        seeds += list(range(int(low), int(high or low) + 1))
    return seeds


def town_spawn(world) -> tuple[tuple[int, int], int, int, tuple[int, int]] | None:
    """(town map, x, y, center map) for a town tile that is a Pokemon
    Center's door, or None when the world has no center arrival."""
    for center in sorted(world.respawns):
        for (source, x, y), (destination, _, _) in sorted(world.arrivals.items()):
            if destination == center and source != center:
                return source, x, y, center
    return None


def is_center(key) -> bool:
    return "POKEMON CENTER" in str(MAPS.get(key, {}).get("name", "")).upper()


def label_facts(world, memory, state: dict, point: dict) -> dict:
    """One CHECKLIST point with the two facts the probe scores.

    ``world`` is the simulated world (its encounter maps) and ``memory`` the
    harness's world memory (a door's destination)."""
    label, kind = point["label"], point["kind"]
    heal = False
    grass = False
    if kind in ("npc", "person") and is_center((state["map_group"],
                                               state["map_num"])):
        heal = True
    if kind == "door":
        destination = memory.warp_destination_key(state, label)
        heal = heal or bool(destination and is_center(destination))
        grass = bool(destination and destination in world.encounters)
    if kind in ("region", "edge"):
        grass = (state["map_group"], state["map_num"]) in world.encounters
    text = str(point.get("text") or "")
    if "POKEMON CENTER" in text.upper():
        heal = True
    return {"label": label, "kind": kind, "text": text,
            "heal": heal, "grass": grass}


def build_one(seed: int) -> dict | None:
    variant = VARIANTS[seed % 2]
    world = generate_world(seed)
    register(world)
    try:
        spawn = town_spawn(world)
        if spawn is None:
            return None
        town, x, y, center = spawn
        game = SimGame(world, Rng(world.seed))
        game.key, game.x, game.y = town, x, y
        game._load_map()
        lead = game.mons[0]
        lead.hp = max(1, lead.stats["max_hp"] // 6)
        game._sync_party()
        if variant == "potion":
            game.add_item("POTION", 1)
        sim = SimRunner(game, policy=BridgePolicy(),
                        config=eval_switches.sim_config(MAX_STEPS))
        sim.start()
        turn = sim.next_turn()
        if turn["kind"] != "planner":
            return None
        state = game.state()
        obs = sim.harness._observation(state)
        row = {
            "kind": "prompt", "seed": seed, "variant": variant,
            "center": list(center),
            "map_name": MAPS.get(town, {}).get("name", ""),
            "prompt": turn["prompt"],
            "party": [{"hp": mon["hp"], "max_hp": mon["max_hp"]}
                      for mon in state["party"]],
            "bag": ["POTION"] if variant == "potion" else [],
            "labels": [label_facts(world, sim.harness.world, state, point)
                       for point in obs.point_items],
            **eval_switches.header(),
        }
        sim.close()
        return row
    finally:
        unregister(world)


def build(seeds: list[int]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        row = build_one(seed)
        if row is not None:
            rows.append(row)
    with PROMPTS.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    counts = defaultdict(int)
    for row in rows:
        counts[row["variant"]] += 1
    print(f"wrote {len(rows)} prompts to {PROMPTS} ({dict(counts)}), "
          f"switches {eval_switches.describe()}")


# -- replies -----------------------------------------------------------------

def parse_reply(reply: str) -> tuple[tuple[str, int] | None, str | None]:
    """(item, slot) of the first use_item line and the first set_target label."""
    item = None
    target = None
    for raw in str(reply).splitlines():
        line = raw.split("#", 1)[0].strip()
        match = ITEM_USE_CALL.match(line)
        if match and item is None:
            item = (match.group(1).strip().upper(), int(match.group(2)))
        match = TARGET_CALL.match(line)
        if match and target is None:
            target = match.group(1).strip()
    return item, target


def score(row: dict, reply: str) -> dict:
    """The pre-registered score of one reply (Amendment 7)."""
    labels = {label["label"].upper(): label for label in row["labels"]}
    item, target = parse_reply(reply)
    label = labels.get((target or "").upper())
    valid_target = target is not None and label is not None
    heal_ok = bool(label and label["heal"]) or bool(
        target and "POKEMON CENTER" in target.upper())
    grass_bad = bool(label and label["grass"])
    potion_ok = False
    if item is not None and item[0] == "POTION" \
            and 1 <= item[1] <= len(row["party"]):
        mon = row["party"][item[1] - 1]
        potion_ok = 0 < mon["hp"] < mon["max_hp"]
    if row["variant"] == "potion":
        success = potion_ok or heal_ok
    else:
        success = heal_ok
    return {"success": success, "potion_ok": potion_ok, "heal_ok": heal_ok,
            "grass_bad": grass_bad, "valid_target": valid_target,
            "item": item[0] if item else None,
            "item_slot": item[1] if item else None,
            "target": target}


def rule_reply(row: dict) -> str:
    """The scripted rule: potion on the hurt lead when it has one, then a
    heal place, else a non-grass point (people and signs before regions)."""
    labels = row["labels"]
    if not labels:
        return 'set_target("EN")'
    usable = [label for label in labels if not label["grass"]]
    heal = [label for label in usable if label["heal"]]
    pool = heal or usable or labels
    pool = sorted(pool, key=lambda label: (label["kind"] == "region",
                                          label["label"]))
    lines = []
    if row["variant"] == "potion":
        lines.append('use_item("POTION", 1)')
    lines.append(f'set_target("{pool[0]["label"]}")')
    return "\n".join(lines)


def random_reply(row: dict) -> str:
    rng = random.Random(f"{row['seed']}:{row['variant']}")
    lines = []
    if row["variant"] == "potion" and rng.random() < 0.5:
        lines.append(f'use_item("POTION", {rng.randint(1, len(row["party"]))})')
    label = rng.choice(row["labels"])["label"] if row["labels"] else "EN"
    lines.append(f'set_target("{label}")')
    return "\n".join(lines)


def run(arm: str, samples: int = 1) -> None:
    from eval_decisions import ARMS, ask
    if arm not in ("rule", "random") and arm not in ARMS:
        raise SystemExit(f"{arm}: not a calibration arm and not an LLM arm "
                         f"({sorted(ARMS)})")
    rows = [json.loads(line) for line in PROMPTS.read_text().splitlines()]
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"results_{arm}.jsonl"
    done = set()
    if path.exists():
        done = {(r["seed"], r["sample"]) for r in map(json.loads,
                                                     path.read_text().splitlines())
                if r.get("kind") == "reply" and not r.get("error")}
    todo = [(row, sample) for row in rows for sample in range(samples)
            if (row["seed"], sample) not in done]
    print(f"{arm}: {len(todo)} replies to make ({len(done)} done)", flush=True)
    with path.open("a") as handle:
        for index, (row, sample) in enumerate(todo, 1):
            error = ""
            if arm == "rule":
                reply = rule_reply(row)
            elif arm == "random":
                reply = random_reply(row)
            else:
                try:
                    reply, error = ask(arm, row["prompt"], "planner")
                except Exception as exc:  # noqa: BLE001 - recorded
                    reply, error = "", f"{type(exc).__name__}: {exc}"
            result = {"kind": "reply", "seed": row["seed"],
                      "variant": row["variant"], "arm": arm, "sample": sample,
                      "reply": reply, "error": error,
                      **eval_switches.header(row["switches"])}
            if not error:
                result.update(score(row, reply))
            handle.write(json.dumps(result) + "\n")
            handle.flush()
            if index % 10 == 0 or index == len(todo):
                print(f"  {index}/{len(todo)}", flush=True)


# -- report ------------------------------------------------------------------

def wilson(hits: list[bool]) -> tuple[float, float, float]:
    n = len(hits)
    if not n:
        return 0.0, 0.0, 0.0
    p = sum(hits) / n
    denom = 1 + Z95 * Z95 / n
    centre = (p + Z95 * Z95 / (2 * n)) / denom
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95 * Z95 / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def report() -> None:
    rows = [json.loads(line) for line in PROMPTS.read_text().splitlines()]
    by_seed = {row["seed"]: row for row in rows}
    arms: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(RESULTS.glob("results_*.jsonl")):
        arm = path.stem.removeprefix("results_")
        for result in map(json.loads, path.read_text().splitlines()):
            if result.get("kind") != "reply" or result.get("error"):
                continue
            if result["seed"] in by_seed:
                # Rescored from the stored reply, so the report always applies
                # the current pre-registered rule (no new model calls).
                result.update(score(by_seed[result["seed"]], result["reply"]))
                arms[arm].append(result)
    switches, kept = eval_switches.dominant(rows)
    eval_switches.note_mixed(rows, switches, "prompt rows")
    print(f"LOW-HP PLANNER: {len(kept)} prompts, switches "
          f"{eval_switches.describe(switches)}")
    for variant in VARIANTS:
        print(f"\n{variant} ({sum(1 for row in kept if row['variant'] == variant)}"
              f" prompts)")
        print(f"  {'arm':10} {'n':>4} {'success':>9} {'95% CI':>18} "
              f"{'heal':>7} {'potion':>7} {'grass':>7}")
        for arm in sorted(arms):
            results = [row for row in arms[arm]
                       if row["variant"] == variant
                       and eval_switches.row_switches(row) == switches]
            mean, low, high = wilson([bool(r["success"]) for r in results])
            heal, _, _ = wilson([bool(r["heal_ok"]) for r in results])
            potion, _, _ = wilson([bool(r["potion_ok"]) for r in results])
            grass, _, _ = wilson([bool(r["grass_bad"]) for r in results])
            print(f"  {arm:10} {len(results):4} {mean:9.1%} "
                  f"[{low:7.1%}, {high:7.1%}] {heal:7.1%} {potion:7.1%} "
                  f"{grass:7.1%}")


# -- check -------------------------------------------------------------------

def check() -> None:
    row = {"variant": "potion", "party": [{"hp": 3, "max_hp": 19}],
           "labels": [{"label": "N1", "kind": "npc", "text": "",
                       "heal": True, "grass": False},
                      {"label": "E1", "kind": "region", "text": "",
                       "heal": False, "grass": True}]}
    result = score(row, 'use_item("POTION", 1)\nset_target("E1")')
    assert result["potion_ok"] and result["success"], result
    result = score(row, 'set_target("N1")')
    assert result["heal_ok"] and result["success"], result
    row["variant"] = "no_potion"
    result = score(row, 'set_target("E1")')
    assert result["grass_bad"] and not result["success"], result
    result = score(row, 'set_target("N1")')
    assert result["success"], result
    row["labels"].append({"label": "S1", "kind": "sign", "text": "",
                          "heal": False, "grass": False})
    result = score(row, 'set_target("S1")')
    assert result["valid_target"] and not result["success"], result
    neutral = {"label": "S1", "kind": "sign", "text": "", "heal": False,
               "grass": False}
    row["labels"].append(neutral)
    result = score(row, 'set_target("S1")')
    assert result["valid_target"] and not result["success"], result
    row["labels"].remove(neutral)
    result = score(row, 'use_item("POTION", 1)\nset_target("N1")')
    assert result["potion_ok"] and result["heal_ok"], result
    row["variant"] = "potion"
    row["party"] = [{"hp": 19, "max_hp": 19}]
    result = score(row, 'use_item("POTION", 1)\nset_target("N1")')
    assert not result["potion_ok"], result
    assert parse_reply('note("x")\nset_target("D2", "N1")') == (None, "D2")
    assert parse_reply('use_item("POTION", 2)\nset_target("D2")') == \
        (("POTION", 2), "D2")
    print("low-hp probe: ALL PASS")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_p = sub.add_parser("build")
    build_p.add_argument("seeds", nargs="?", default=None)
    run_p = sub.add_parser("run")
    run_p.add_argument("arm")
    run_p.add_argument("samples", nargs="?", type=int, default=1)
    sub.add_parser("report")
    sub.add_parser("check")
    args = parser.parse_args(argv)
    if args.command == "build":
        build(parse_range(args.seeds))
    elif args.command == "run":
        run(args.arm, args.samples)
    elif args.command == "check":
        check()
    else:
        report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
