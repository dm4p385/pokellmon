"""Executor SFT data from generated worlds (the E7 sampler, training seeds).

The model is the executor in live runs, so it needs examples of that job:
at each executor turn of a scripted episode (the quest-oracle planner and the
scripted executor, ``sim.runner.play_world``), the prompt is exactly what the
harness sends, and the label is the scripted executor's own call - kept only
when replaying it in the simulator shows the harness accepted it and it made
progress on the target (``eval_executor.replay``: the target reached, walking
distance over seen tiles dropped, or the dialogue/menu advanced).

``SFT_EXECUTOR_TEACHER`` can name another teacher instead (``subq``, the free
model through ``eval_decisions``): each reply is parsed and replayed by the
same check and kept only when it is correct. A provider error is recorded and
counted, never used as a label, and a reply that fails the check is not
silently replaced by the scripted call (``export --fallback scripted`` adds it
when asked). ``label`` relabels an existing prompts folder (default
``states/sft/executor_v1``) into OUT, reusing its prompts and snapshots
without touching it.

    play SEED_RANGE [WORKERS]   e.g. play 6000-6019 4
    label [SOURCE] [--workers N] [--verify N]
    report                      kept and full counts, situations, stops,
                                teacher agreement and tool mix
    examples [N]                teacher right/scripted wrong and the reverse
    export [--fallback scripted] chat JSONL: train.jsonl and train_meta.jsonl

Eval seeds are refused (``worldgen.training_seeds``: 900000-999999 are held
out), so no training example comes from a world the evals use. Output
(git-ignored, under states/sft/executor unless SFT_EXECUTOR_OUT is set):
prompts/<seed>.jsonl, snap/<id>.state/.json, train.jsonl and train_meta.jsonl.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, \
    as_completed
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_executor as base  # noqa: E402
from pokellmon.output import validate_tool_call  # noqa: E402
from pokellmon.sim.worldgen import training_seeds  # noqa: E402

OUT = Path(os.environ.get("SFT_EXECUTOR_OUT",
                          ROOT / "states" / "sft" / "executor"))
PROMPTS = OUT / "prompts"
SNAP = OUT / "snap"
TRAIN = OUT / "train.jsonl"
TRAIN_META = OUT / "train_meta.jsonl"
SOURCE = Path(os.environ.get("SFT_EXECUTOR_SOURCE",
                             ROOT / "states" / "sft" / "executor_v1"))
# scripted (the default, unchanged) or subq; the teacher labels a run.
TEACHER = os.environ.get("SFT_EXECUTOR_TEACHER", "scripted")
# At most four provider calls at once: the free provider is shared.
WORKERS = int(os.environ.get("SFT_EXECUTOR_WORKERS", "4"))
# What a replayed teacher call keeps from eval_executor.replay's effect.
EFFECT_KEYS = ("accepted", "progress", "correct", "reason", "result",
               "situation_before", "situation_after", "distance_before",
               "distance_after", "reached", "stop")


def parse_seeds(text: str) -> list[int]:
    """A seed range, refused if it touches the held-out eval seeds."""
    return training_seeds(base.parse_range(text))


def option(args: list[str], name: str, default):
    """The value after ``name`` in args, or default."""
    if name in args:
        index = args.index(name)
        if index + 1 < len(args):
            return args[index + 1]
    return default


def call_name(call: str) -> str:
    return call.split("(", 1)[0]


# -- teachers ----------------------------------------------------------------


def ask_subq(prompt: str) -> str:
    """One SubQ reply, provider errors retried (provider_retry)."""
    from eval_decisions import ARMS
    from provider_retry import retry
    call, thinking = ARMS["subq"]
    return retry(call, prompt, "executor", thinking)


TEACHERS = {"subq": ask_subq}


def ask_reply(ask, prompt: str) -> tuple[str, str]:
    """(reply, error): a provider failure is an error, never a reply."""
    try:
        return ask(prompt), ""
    except Exception as exc:  # noqa: BLE001 - recorded, not fatal
        return "", f"{type(exc).__name__}: {exc}"[:300]


def label_reply(record: dict, teacher: str, reply: str, error: str,
                replay_call=base.replay) -> dict:
    """Grade one teacher reply and record it on the prompt row.

    The scripted call's own verdict is kept under ``scripted_*`` first, so
    nothing is lost when the teacher's verdict replaces ``kept``. A reply is
    kept only when it parses to an offered call and the replay shows the
    harness accepted it and it made progress; a provider error is recorded
    and counted, never labelled.
    """
    record.setdefault("scripted_call", record["call"])
    record.setdefault("scripted_kept", bool(record.get("kept")))
    record.setdefault("scripted_reason", record.get("kept_reason", ""))
    record["teacher"] = teacher
    record["reply"] = reply
    record["teacher_error"] = error
    call, parse_error = (None, "")
    if not error:
        call, parse_error = validate_tool_call(
            reply, situation=record["situation"], offered=record["tools"])
        if (call is not None and call.name == "walk_to_map"
                and not base.named_map_allowed(record, call.args[0])):
            call, parse_error = None, "error: walk_to_map target not named"
    record["parse_error"] = parse_error
    if call is None:
        record["teacher_call"] = ""
        record["effect"] = {"accepted": False, "progress": False,
                            "correct": False,
                            "reason": ("provider error" if error
                                       else "unparsed")}
    else:
        record["teacher_call"] = call.render()
        effect = replay_call(record["seed"], Path(record["snapshot"]),
                             record["teacher_call"])
        record["effect"] = {key: effect.get(key) for key in EFFECT_KEYS}
    record["kept"] = bool(record["effect"]["correct"])
    record["kept_reason"] = record["effect"]["reason"]
    record["label_source"] = teacher if record["kept"] else ""
    return record


def label_records(records: list[dict], teacher: str, ask=None,
                  replay_call=base.replay) -> list[dict]:
    """Label rows in order with one teacher (the scripted teacher is a no-op:
    the sampled call and its stored verdict already are the label)."""
    if teacher == "scripted":
        return records
    if ask is None:
        ask = TEACHERS[teacher]
    for record in records:
        reply, error = ask_reply(ask, record["prompt"])
        label_reply(record, teacher, reply, error, replay_call)
    return records


def label_one(record: dict, teacher: str, ask,
              replay_call=base.replay) -> dict:
    reply, error = ask_reply(ask, record["prompt"])
    return label_reply(record, teacher, reply, error, replay_call)


# -- playing one world -------------------------------------------------------


def prompt_rows(seed: int) -> list[dict]:
    path = PROMPTS / f"{seed}.jsonl"
    if not path.exists():
        return []
    return [row for row in map(json.loads, path.read_text().splitlines())
            if row.get("kind") != "world"]


def default_battle_player():
    """The battle player new executor data is generated with: the battle
    solver's named fast setting."""
    from battle_solver import battle_call
    return battle_call


def play_seed(seed: int, count: int) -> dict:
    """Sample one world and write its decisions (kept flag per prompt)."""
    path = PROMPTS / f"{seed}.jsonl"
    if path.exists():
        return {"seed": seed, "skip": True}
    episode, records = base.sample_seed(seed, count, SNAP,
                                        battle_player=default_battle_player())
    for record in records:
        effect = record["candidates"].get(record["call"])
        record["kept"] = bool(effect and effect["correct"])
        record["kept_reason"] = effect["reason"] if effect else "no candidate"
    if TEACHER != "scripted":
        label_records(records, TEACHER)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".jsonl.tmp")
    summary = {"kind": "world", "seed": seed, "stop": episode["stop"],
               "steps": episode["steps"], "turns": len(episode["turns"]),
               "worldgen_version": episode["worldgen_version"],
               "battle_player": episode["battle_player"],
               "selected": len(records),
               "situations": dict(Counter(r["situation"] for r in records)),
               "kept": sum(record["kept"] for record in records)}
    if TEACHER != "scripted":
        summary.update(teacher=TEACHER, scripted_kept=sum(
            bool(record.get("scripted_kept")) for record in records),
            provider_errors=sum(bool(record.get("teacher_error"))
                                for record in records))
    with temp.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
        handle.write(json.dumps(summary) + "\n")
    temp.rename(path)
    return {"seed": seed, "stop": episode["stop"],
            "turns": len(episode["turns"]), "selected": len(records),
            "kept": sum(record["kept"] for record in records)}


def play(seeds: list[int], workers: int = 1) -> None:
    if TEACHER != "scripted" and workers > 1:
        raise SystemExit("a teacher run asks the provider from one process; "
                         f"use 1 worker, not {workers}")
    count = base.per_world(seeds)
    todo = [seed for seed in seeds if not (PROMPTS / f"{seed}.jsonl").exists()]
    print(f"{len(seeds) - len(todo)} done, {len(todo)} to play, "
          f"{count} turns a world, {workers} workers", flush=True)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            futures = [pool.submit(play_seed, seed, count) for seed in todo]
            for future in futures:
                result = future.result()
                print(f"seed {result['seed']}: {result.get('stop')} "
                      f"turns {result.get('turns')} kept {result.get('kept')}",
                      flush=True)
    else:
        for seed in todo:
            started = time.monotonic()
            result = play_seed(seed, count)
            print(f"seed {result['seed']}: {result.get('stop')} "
                  f"turns {result.get('turns')} kept {result.get('kept')} "
                  f"({time.monotonic() - started:.0f} s)", flush=True)


# -- relabel an existing prompts folder --------------------------------------


def verify_prompts(files: list[Path], count: int) -> None:
    """Re-render a spread sample of prompts from their snapshots and refuse
    if any differs from what the harness sends."""
    from pokellmon.sim.game import SimGame
    from pokellmon.sim.rng import Rng
    from pokellmon.sim.runner import (SimRunner, WorldPlanner, read_state,
                                      sim_config)
    from pokellmon.sim.worldgen import generate_world, register, unregister

    rows = []
    for path in files:
        rows += [row for row in map(json.loads, path.read_text().splitlines())
                 if row.get("kind") != "world"]
    sample = base.evenly(rows, count)
    if not sample:
        raise SystemExit("nothing to verify: no prompts")
    for row in sample:
        seed = row["seed"]
        world = generate_world(seed, battle_gates=base.world_setting(seed),
                               worldgen_version=row.get("worldgen_version", 1))
        register(world)
        try:
            game = SimGame(world, Rng(world.seed))
            sim = SimRunner(game, policy=WorldPlanner(game),
                            config=sim_config(0))
            sim.harness.load_memory(Path(row["snapshot"]))
            obs = sim.harness._observation(read_state(sim.emu))
            rendered = obs.render().text
            sim.close()
        finally:
            unregister(world)
        # new_tiles is not saved in harness memory, so that one number can
        # differ; everything else must re-render equal.
        def stable(text: str) -> str:
            import re
            return re.sub(r"new tiles this step \d+", "new tiles this step N",
                          text)
        if stable(rendered) != stable(row["prompt"]):
            raise SystemExit(f"{row['id']}: the prompt re-rendered from its "
                             "snapshot differs from the stored one")
    print(f"verified {len(sample)} of {len(rows)} prompts re-render identical",
          flush=True)


def write_seed(stem: str, world: dict | None, decisions: list[dict]) -> None:
    path = PROMPTS / f"{stem}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".jsonl.tmp")
    with temp.open("w") as handle:
        for row in decisions:
            handle.write(json.dumps(row) + "\n")
        if world is not None:
            world = dict(world)
            world.setdefault("scripted_kept", world.get("kept"))
            world["kept"] = sum(bool(row.get("kept")) for row in decisions)
            world["teacher"] = TEACHER
            world["provider_errors"] = sum(bool(row.get("teacher_error"))
                                           for row in decisions)
            handle.write(json.dumps(world) + "\n")
    temp.rename(path)


def label(source: Path = SOURCE, workers: int = WORKERS,
          verify: int = 0) -> None:
    """Relabel ``source``'s prompts with TEACHER into OUT (never in place).

    Prompts and snapshots are read, never rewritten: the rows go to OUT with
    the teacher's reply, parsed call, replay verdict and reason added. A seed
    file is written only when all its prompts are labelled, so a run resumes
    where it stopped.
    """
    teacher = TEACHER
    if teacher not in TEACHERS:
        raise SystemExit(f"no teacher {teacher!r}: set SFT_EXECUTOR_TEACHER "
                         f"to one of {', '.join(sorted(TEACHERS))}")
    if (source / "prompts").is_dir():  # the data folder, not its prompts
        source = source / "prompts"
    if source.resolve() in (OUT.resolve(), PROMPTS.resolve()):
        raise SystemExit(f"refusing to relabel {source} in place; set "
                         "SFT_EXECUTOR_OUT to a new folder")
    files = sorted(source.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no prompt files under {source}")
    if verify:
        verify_prompts(files, verify)
    done = {path.stem for path in PROMPTS.glob("*.jsonl")} \
        if PROMPTS.exists() else set()
    todo = [path for path in files if path.stem not in done]
    print(f"{len(files) - len(todo)} seeds done, {len(todo)} to label with "
          f"{teacher}, at most {workers} calls at once", flush=True)

    seeds: dict[str, tuple[dict | None, list[dict]]] = {}
    for path in todo:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        world = next((row for row in rows if row.get("kind") == "world"),
                     None)
        decisions = [row for row in rows if row.get("kind") != "world"]
        seeds[path.stem] = (world, decisions)
        if not decisions:
            write_seed(path.stem, world, decisions)
    jobs = [(stem, index, row)
            for stem, (_, decisions) in seeds.items()
            for index, row in enumerate(decisions)]
    pending = {stem: len(decisions) for stem, (_, decisions) in seeds.items()}
    ask = TEACHERS[teacher]
    started = time.monotonic()
    labelled = 0
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(ask_reply, ask, row["prompt"]): (stem, index)
                   for stem, index, row in jobs}
        for future in as_completed(futures):
            stem, index = futures[future]
            reply, error = future.result()
            world, decisions = seeds[stem]
            label_reply(decisions[index], teacher, reply, error,
                        partial(base.replay,
                                worldgen_version=(world or {}).get(
                                    "worldgen_version", 1)))
            pending[stem] -= 1
            labelled += 1
            if pending[stem] == 0:
                write_seed(stem, world, decisions)
                kept = sum(bool(row.get("kept")) for row in decisions)
                errors = sum(bool(row.get("teacher_error"))
                             for row in decisions)
                print(f"seed {stem}: kept {kept}/{len(decisions)}, "
                      f"provider errors {errors} "
                      f"({time.monotonic() - started:.0f} s)", flush=True)
            elif labelled % 25 == 0:
                print(f"labelled {labelled}/{len(jobs)}", flush=True)
    print(f"wrote {len(todo)} seeds under {PROMPTS}", flush=True)


# -- reading, report and export ---------------------------------------------


def load() -> tuple[list[dict], list[dict]]:
    decisions, worlds = [], []
    for path in sorted(PROMPTS.glob("*.jsonl")):
        for row in map(json.loads, path.read_text().splitlines()):
            (worlds if row.get("kind") == "world" else decisions).append(row)
    return decisions, worlds


def report() -> None:
    decisions, worlds = load()
    kept = [row for row in decisions if row.get("kept")]
    print(f"executor set: {len(kept)} kept of {len(decisions)} decisions "
          f"from {len(worlds)} worlds")
    print("situations:", dict(Counter(row["situation"] for row in decisions)))
    print("kept situations:", dict(Counter(row["situation"] for row in kept)))
    print("calls kept:", dict(Counter(call_name(row["call"])
                                      for row in kept).most_common()))
    print("reasons:", dict(Counter(
        row.get("kept_reason", "") for row in decisions
        if not row.get("kept")).most_common(8)))
    print("stops:", dict(Counter(
        str(world.get("stop", "")).split(" [")[0][:60]
        for world in worlds).most_common()))
    teacher = [row for row in decisions if row.get("teacher")]
    if not teacher:
        return
    total = len(teacher)
    errors = [row for row in teacher if row.get("teacher_error")]
    parsed = [row for row in teacher if row.get("teacher_call")]
    kept_by = [row for row in teacher if row.get("label_source")]
    scripted = [row for row in teacher if row.get("scripted_kept")]
    agree = [row for row in parsed
             if row["teacher_call"] == row["scripted_call"]]
    print(f"\nteacher {dict(Counter(row['teacher'] for row in teacher))}:")
    print(f"  provider errors: {len(errors)}/{total} (never labelled)")
    print(f"  kept: teacher {len(kept_by)}/{total} "
          f"({len(kept_by) / total:.1%}), scripted on the same prompts "
          f"{len(scripted)}/{total} ({len(scripted) / total:.1%})")
    print(f"  agreement: {len(agree)}/{len(parsed)} parsed "
          f"({len(agree) / max(1, len(parsed)):.1%})")
    for name, rows in (("teacher calls", parsed), ("teacher kept", kept_by)):
        print(f"  {name}:", dict(Counter(call_name(row["teacher_call"])
                                         for row in rows).most_common()))
    print("  scripted calls:", dict(Counter(
        call_name(row["scripted_call"]) for row in teacher).most_common()))


def examples(count: int = 3) -> None:
    decisions, _ = load()
    rows = [row for row in decisions if row.get("teacher")]
    pools = (("teacher right, scripted wrong",
              [row for row in rows if row["kept"]
               and not row.get("scripted_kept")]),
             ("scripted right, teacher wrong",
              [row for row in rows if not row["kept"]
               and row.get("scripted_kept")]))
    for title, pool in pools:
        print(f"\n{title}: {len(pool)}")
        for row in pool[:count]:
            target = row.get("target") or {}
            print(f"  {row['id']} seed {row['seed']} step {row['step']} "
                  f"{row['situation']} at {row['map']} {row['position']} "
                  f"target {target.get('label')} ({target.get('kind')})")
            print(f"    scripted: {row['scripted_call']} "
                  f"({row.get('scripted_reason', '')})")
            reply = row["teacher_call"] or f"raw {row.get('reply')!r}"
            print(f"    {row['teacher']}: {reply} "
                  f"({row.get('kept_reason', '')}"
                  + (f"; {row['parse_error']}" if row.get("parse_error")
                     else "") + ")")
            text = row["prompt"]
            for marker in ("TARGET:", "Situation:", "TEXT READ"):
                line = next((line for line in text.splitlines()
                             if line.startswith(marker)), "")
                if line:
                    print(f"    {line[:180]}")


def label_of(row: dict, fallback: str = "") -> tuple[str, str]:
    """(reply, source) for an exported example.

    A kept row exports its label: the teacher's parsed call, or the sampled
    call of a scripted set. A teacher row that failed the check exports
    nothing, unless ``--fallback scripted`` is asked for and the scripted call
    itself passed its check (a failed scripted call is never a label).
    """
    if row.get("kept"):
        if row.get("label_source") == "subq":
            return row["teacher_call"], "subq"
        return row["call"], row.get("label_source") or "scripted"
    if (fallback == "scripted" and row.get("label_source") is not None
            and row.get("scripted_kept") and row.get("call")):
        return row["call"], "scripted-fallback"
    return "", ""


def export(fallback: str = "") -> None:
    decisions, _ = load()
    seen = set()
    rows = []
    for row in decisions:
        reply, source = label_of(row, fallback)
        if not reply or row["prompt"] in seen:
            continue
        seen.add(row["prompt"])
        rows.append((row, reply, source))
    OUT.mkdir(parents=True, exist_ok=True)
    with TRAIN.open("w") as train, TRAIN_META.open("w") as meta:
        for row, reply, source in rows:
            # LLMPolicy sends the whole prompt (system block included) as one
            # user message; the example is what deployment sends.
            train.write(json.dumps({"messages": [
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": reply}]}) + "\n")
            meta.write(json.dumps({
                "seed": row["seed"], "step": row["step"],
                "situation": row["situation"], "target": row["target"],
                "call": reply, "label_source": source,
                "teacher": row.get("teacher", "scripted"),
                "reason": row.get("scripted_reason", "")
                if source == "scripted-fallback"
                else row.get("kept_reason", "")}) + "\n")
    counts = Counter(source for _, _, source in rows)
    print(f"wrote {len(rows)} examples to {TRAIN} (+ {TRAIN_META.name}): "
          f"{dict(counts)}")


def main() -> None:
    args = sys.argv[1:]
    command = args[0] if args else "report"
    if command == "play":
        if TEACHER != "scripted":
            print(f"teacher {TEACHER}: prompts are labelled as sampled",
                  flush=True)
        play(parse_seeds(args[1]),
             int(args[2]) if len(args) > 2 else 1)
    elif command == "label":
        source = Path(args[1]) if len(args) > 1 and not args[1].startswith(
            "--") else SOURCE
        label(source, int(option(args, "--workers", WORKERS)),
              int(option(args, "--verify", 0)))
    elif command == "export":
        export(option(args, "--fallback", ""))
    elif command == "examples":
        examples(int(args[1]) if len(args) > 1 else 3)
    else:
        report()


if __name__ == "__main__":
    main()
