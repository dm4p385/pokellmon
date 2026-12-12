"""Checks for the battle SFT set (spike/gen_sft_battle.py export).

    .venv/bin/python spike/sft_battle_check.py [--key-check N]
    .venv/bin/python spike/sft_battle_check.py --v2 [--key-check N]

PASS/FAIL lines, exit 1 on any FAIL:

- scenarios: every sampled mon is in worldgen's allowed pools (never a
  held-out species), at or below WORLD_MAX_LEVEL, and the scenario rebuilds
  from its seed alone.
- format: train.jsonl (the informative examples) is a subset of the full
  set train_all.jsonl; every example is one user message (the harness's
  executor prompt, system block included) and one assistant reply; meta
  lines align; no prompt twice; the reply's action is acceptable under the
  stored key and (main set) the key separates the actions.
- system_text: every prompt starts with the real executor system block for
  its situation (prompts.executor_system), "Pokemon FireRed" by design.
- prompt_rerender: replaying every example's replies through SimRunner
  renders its prompt byte for byte (with a positive control: one reply
  changed must change the prompt).
- no_real_names: outside that block, no FireRed/Emerald place or person
  name, route number, game title or region name, in any user or assistant
  message (sft_data_check's scanner).
- no_held_out_species: no held-out species name in any message.
- not_eval_v2: no exported prompt equals a battle eval v2 point's prompt.
- key_consistent (--key-check N, default 5): N decisions' keys recomputed
  from their action prefix equal the stored values.

--v2 checks the teacher-free key set (gen.play-key) instead of the DeepSeek
set: the same scenario, system-text, re-render, name and species checks, and
that every written record is informative with a valid label for the key's
best action (and the stored key recomputes on a sample).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gen_sft_battle as gen  # noqa: E402
from sft_data_check import Scanner, contamination  # noqa: E402

from pokellmon.data import HELD_OUT_SPECIES, SPECIES  # noqa: E402
from pokellmon.prompts import TOOL_SETS, executor_system  # noqa: E402
from pokellmon.sim.worldgen import (ENEMY_SPECIES, PLAYER_SPECIES,  # noqa: E402
                                    WORLD_MAX_LEVEL)

ROOT = Path(__file__).resolve().parents[1]
EVAL_POINTS = ROOT / "states" / "eval" / "battle_v2_points.jsonl"


class Check:
    def __init__(self) -> None:
        self.ok = True

    def add(self, label: str, good: bool, detail: str = "") -> None:
        self.ok = self.ok and good
        print(f"{label:20} {'PASS' if good else 'FAIL'} {detail}")


def system_text(situation: str) -> str:
    return "\n".join(executor_system(TOOL_SETS.get(situation, [])))


def eval_prompts() -> set[str]:
    if not EVAL_POINTS.exists():
        return set()
    return {hashlib.sha256(json.loads(line)["prompt"].encode()).hexdigest()
            for line in EVAL_POINTS.read_text().splitlines()}


def check_key_v2(check: Check) -> None:
    """The teacher-free key set: scenarios, prompts, names and labels."""
    from pokellmon.output import validate_tool_call

    decisions, battles = gen.load_key()
    if not decisions:
        check.add("key_set", False, f"no decisions in {gen.KEY_SCENARIOS}")
        return
    check.add("key_set", True,
              f"{len(decisions)} decisions in {len(battles)} battles from "
              f"{gen.KEY_SCENARIOS}")

    # -- scenarios ---------------------------------------------------------
    held = {SPECIES[number]["name"].lower() for number in HELD_OUT_SPECIES
            if number in SPECIES}
    problems = []
    for battle in battles:
        scenario = battle["scenario"]
        for spec in scenario["player"]:
            if spec["species"] not in PLAYER_SPECIES:
                problems.append(f"player species {spec['species']} not allowed")
        for spec in scenario["enemy"]:
            if spec["species"] not in ENEMY_SPECIES:
                problems.append(f"enemy species {spec['species']} not allowed")
        for spec in scenario["player"] + scenario["enemy"]:
            name = SPECIES[spec["species"]]["name"].lower()
            if name in held:
                problems.append(f"held-out species {name}")
            if spec["level"] > WORLD_MAX_LEVEL:
                problems.append(f"level {spec['level']} above {WORLD_MAX_LEVEL}")
        stored = dict(scenario)
        stored["bag"] = {int(item): count
                         for item, count in scenario["bag"].items()}
        if gen.make_scenario(scenario["seed"]) != stored:
            problems.append(f"seed {scenario['seed']} does not rebuild")
    check.add("scenarios", not problems,
              f"{len(battles)} battles, {len(problems)} problems "
              f"{problems[:3]}")

    # -- format and labels -------------------------------------------------
    errors = []
    prompts = [record["prompt"] for record in decisions]
    if len(set(prompts)) != len(prompts):
        errors.append("a prompt appears twice")
    for record in decisions:
        where = f"seed {record['seed']} index {record['index']}"
        key = record["key"]
        if record["situation"] not in ("battle_menu", "battle_moves"):
            errors.append(f"{where}: situation {record['situation']}")
        if set(key["scores"]) != set(record["actions"]):
            errors.append(f"{where}: scores do not match the actions")
            continue
        if key["draws"] != gen.KEY_DRAWS or key["margin"] != gen.key_margin():
            errors.append(f"{where}: draws/margin {key['draws']}/{key['margin']}")
        if not key["informative"]:
            errors.append(f"{where}: written but not informative")
        if record["action"] != key["best"]:
            errors.append(f"{where}: action {record['action']} is not the "
                          f"best {key['best']}")
        if record["action"] not in key["acceptable"]:
            errors.append(f"{where}: the best is not acceptable")
        ranked = sorted(key["scores"],
                        key=lambda a: gen.rank_of(
                            key["scores"][a], record["actions"].index(a)),
                        reverse=True)
        if ranked != key["rank"]:
            errors.append(f"{where}: rank is not the scores' order")
        _, error = validate_tool_call(record["label"],
                                      situation=record["situation"],
                                      offered=TOOL_SETS[record["situation"]])
        if error is not None:
            errors.append(f"{where}: label rejected: {error}")
        elif not gen.labels_match(record["action"], record["label"]):
            errors.append(f"{where}: label reads back as "
                          f"{gen.label_action(record['label'])}, not "
                          f"{record['action']}")
    check.add("format", not errors,
              f"{len(decisions)} informative decisions"
              + (f"; {errors[:3]}" if errors else ""))

    # -- system block ------------------------------------------------------
    wrong = [record["seed"] for record in decisions
             if not record["prompt"].startswith(
                 system_text(record["situation"]))]
    check.add("system_text", not wrong,
              f"{len(wrong)} prompts without their executor system block")

    # -- prompt re-render --------------------------------------------------
    bad, replayed = [], 0
    for record in decisions:
        try:
            rendered = gen.replay_prompt(gen.make_scenario(record["seed"]),
                                         record["replies_before"])
        except (RuntimeError, IndexError) as exc:
            bad.append((record["seed"], record["index"], str(exc)[:80]))
            continue
        replayed += 1
        if rendered != record["prompt"]:
            bad.append((record["seed"], record["index"], "prompt differs"))
    with_replies = [record for record in decisions
                    if record["replies_before"]]
    control = None
    if with_replies:
        record = with_replies[0]
        replies = list(record["replies_before"])
        replies[-1] = ("run()" if replies[-1].startswith("fight")
                       else "fight(1)")
        try:
            control = gen.replay_prompt(gen.make_scenario(record["seed"]),
                                        replies) != record["prompt"]
        except (RuntimeError, IndexError):
            control = True
    check.add("prompt_rerender", not bad and (control in (True, None)),
              f"{replayed - len(bad)}/{replayed} byte-identical, "
              f"control {'detects a changed reply' if control else 'N/A'}")

    # -- contamination -----------------------------------------------------
    scanner = Scanner()
    names, species = Counter(), Counter()
    for record in decisions:
        body = gen.prompt_body(record["prompt"])
        for hit in contamination(scanner, body, record["label"]):
            (species if "species:" in hit else names)[hit] += 1
    check.add("no_real_names", not names,
              f"{sum(names.values())} hits {dict(names.most_common(8))}")
    check.add("no_held_out_species", not species,
              f"{sum(species.values())} hits {dict(species.most_common(8))}")

    # -- the key -----------------------------------------------------------
    wanted = 5
    if "--key-check" in sys.argv:
        wanted = int(sys.argv[sys.argv.index("--key-check") + 1])
    sample = random.Random("key").sample(decisions, min(wanted, len(decisions)))
    differ = []
    for record in sample:
        key = gen.key_state_v2(gen.make_scenario(record["seed"]),
                               record["choices_before"])
        stored = record["key"].get("scores") or {}
        got = key.get("scores") or {}
        if set(stored) != set(got) or any(
                stored[a] != got[a] for a in stored):
            differ.append((record["seed"], record["index"],
                           stored, got, key.get("unsupported")))
    check.add("key_consistent", not differ,
              f"{len(sample)} decisions recomputed, {len(differ)} differ"
              + (f" {differ[0]}" if differ else ""))


def main() -> int:
    check = Check()
    if "--v2" in sys.argv:
        check_key_v2(check)
        print("ALL PASS" if check.ok else "FAILURES")
        return 0 if check.ok else 1
    decisions, battles = gen.load()
    by_place = {(d["seed"], d["index"]): d for d in decisions}
    if not gen.TRAIN_ALL.exists():
        check.add("format", False, f"{gen.TRAIN_ALL} missing: run export")
        return 1
    examples = [json.loads(line)
                for line in gen.TRAIN_ALL.read_text().splitlines()]
    metas = [json.loads(line)
             for line in gen.TRAIN_ALL_META.read_text().splitlines()]
    main_prompts = {json.loads(line)["messages"][0]["content"]
                    for line in gen.TRAIN.read_text().splitlines()}
    main_metas = [json.loads(line)
                  for line in gen.TRAIN_META.read_text().splitlines()]

    # -- scenarios ---------------------------------------------------------
    held = {SPECIES[number]["name"].lower() for number in HELD_OUT_SPECIES
            if number in SPECIES}
    problems = []
    for battle in battles:
        scenario = battle["scenario"]
        specs = scenario["player"] + scenario["enemy"]
        for spec in scenario["player"]:
            if spec["species"] not in PLAYER_SPECIES:
                problems.append(f"player species {spec['species']} not allowed")
        for spec in scenario["enemy"]:
            if spec["species"] not in ENEMY_SPECIES:
                problems.append(f"enemy species {spec['species']} not allowed")
        for spec in specs:
            name = SPECIES[spec["species"]]["name"].lower()
            if name in held:
                problems.append(f"held-out species {name}")
            if spec["level"] > WORLD_MAX_LEVEL:
                problems.append(f"level {spec['level']} above {WORLD_MAX_LEVEL}")
        stored = dict(scenario)
        stored["bag"] = {int(item): count
                         for item, count in scenario["bag"].items()}
        if gen.make_scenario(scenario["seed"]) != stored:
            problems.append(f"seed {scenario['seed']} does not rebuild")
    check.add("scenarios", not problems,
              f"{len(battles)} battles, {len(problems)} problems "
              f"{problems[:3]}")

    # -- format ------------------------------------------------------------
    errors = []
    if len(examples) != len(metas):
        errors.append("meta lines do not align")
    prompts = [ex["messages"][0]["content"] for ex in examples]
    if len(set(prompts)) != len(prompts):
        errors.append("a prompt appears twice")
    for ex, meta in zip(examples, metas):
        roles = [message["role"] for message in ex["messages"]]
        if roles != ["user", "assistant"]:
            errors.append(f"roles {roles}")
        if meta["situation"] not in ("battle_menu", "battle_moves"):
            errors.append(f"situation {meta['situation']} is not a battle menu")
        place = by_place.get((meta["seed"], meta["index"]))
        if place is None:
            errors.append(f"seed {meta['seed']} index {meta['index']} "
                          "missing from the scenario files")
            continue
        action = gen.teacher_action(ex["messages"][1]["content"],
                                    place["situation"],
                                    place["active_index"])
        if action is None:
            errors.append(f"seed {meta['seed']} index {meta['index']}: "
                          "the reply is not a valid battle tool call")
        if action != meta["action"]:
            errors.append(f"seed {meta['seed']} index {meta['index']}: "
                          f"reply action {action} != stored {meta['action']}")
        if meta["action"] not in meta["acceptable"]:
            errors.append(f"seed {meta['seed']} index {meta['index']}: "
                          f"{meta['action']} not acceptable")
    check.add("format", not errors,
              f"{len(examples)} examples from "
              f"{len({m['seed'] for m in metas})} battles"
              + (f"; {errors[:3]}" if errors else ""))
    uninformative = [m for m in main_metas if not m["informative"]]
    check.add("main_set", len(main_prompts) == len(main_metas)
              and not uninformative and main_prompts <= set(prompts),
              f"{len(main_prompts)} informative examples ({len(uninformative)}"
              f" do not separate actions), all in the full set of "
              f"{len(prompts)}")

    # -- system block ------------------------------------------------------
    wrong = [meta["situation"] for ex, meta in zip(examples, metas)
             if not ex["messages"][0]["content"].startswith(
                 system_text(meta["situation"]))]
    check.add("system_text", not wrong,
              f"{len(wrong)} prompts without their executor system block")

    # -- prompt re-render --------------------------------------------------
    bad, replayed = [], 0
    for ex, meta in zip(examples, metas):
        place = by_place.get((meta["seed"], meta["index"]))
        if place is None:
            continue
        try:
            rendered = gen.replay_prompt(gen.make_scenario(place["seed"]),
                                         place["replies_before"])
        except (RuntimeError, IndexError) as exc:
            bad.append((meta["seed"], meta["index"], str(exc)[:80]))
            continue
        replayed += 1
        if rendered != ex["messages"][0]["content"]:
            bad.append((meta["seed"], meta["index"], "prompt differs"))
    control = None
    with_replies = [(ex, meta) for ex, meta in zip(examples, metas)
                    if (by_place.get((meta["seed"], meta["index"])) or {})
                    .get("replies_before")]
    if with_replies:
        ex, meta = with_replies[0]
        place = by_place[(meta["seed"], meta["index"])]
        replies = list(place["replies_before"])
        replies[-1] = ("run()" if replies[-1].startswith("fight")
                       else "fight(1)")
        try:
            control = gen.replay_prompt(gen.make_scenario(place["seed"]),
                                        replies) != ex["messages"][0][
                                            "content"]
        except (RuntimeError, IndexError):
            # A changed reply can leave the battle or its turn: also a
            # difference (the control is not vacuous either way).
            control = True
    check.add("prompt_rerender", not bad and (control in (True, None)),
              f"{replayed - len(bad)}/{replayed} byte-identical, "
              f"control {'detects a changed reply' if control else 'N/A'}")

    # -- contamination -----------------------------------------------------
    scanner = Scanner()
    names, species = Counter(), Counter()
    for ex, meta in zip(examples, metas):
        prompt = ex["messages"][0]["content"]
        body = gen.prompt_body(prompt)
        for hit in contamination(scanner, body,
                                 ex["messages"][1]["content"]):
            (species if "species:" in hit else names)[hit] += 1
    check.add("no_real_names", not names,
              f"{sum(names.values())} hits {dict(names.most_common(8))}")
    check.add("no_held_out_species", not species,
              f"{sum(species.values())} hits {dict(species.most_common(8))}")

    # -- not the eval ------------------------------------------------------
    evals = eval_prompts()
    overlap = sum(hashlib.sha256(prompt.encode()).hexdigest() in evals
                  for prompt in prompts)
    check.add("not_eval_v2", bool(evals) and not overlap,
              f"{len(evals)} battle eval v2 prompts compared, {overlap} equal")

    # -- the key -----------------------------------------------------------
    wanted = 5
    if "--key-check" in sys.argv:
        wanted = int(sys.argv[sys.argv.index("--key-check") + 1])
    sample = random.Random("key").sample(decisions, min(wanted, len(decisions)))
    differ = []
    for record in sample:
        key = gen.key_state(gen.make_scenario(record["seed"]),
                            record["choices_before"])
        stored = record["key"].get("values") or {}
        got = key.get("values") or {}
        if set(stored) != set(got) or any(
                abs(stored[a] - got[a]) > 1e-9 for a in stored):
            differ.append((record["seed"], record["index"],
                           stored, got, key.get("unsupported")))
    check.add("key_consistent", not differ,
              f"{len(sample)} decisions recomputed, {len(differ)} differ"
              + (f" {differ[0]}" if differ else ""))

    print("ALL PASS" if check.ok else "FAILURES")
    return 0 if check.ok else 1


if __name__ == "__main__":
    sys.exit(main())
