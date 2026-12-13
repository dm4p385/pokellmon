"""Executor SFT data from generated worlds (the E7 sampler, training seeds).

The model is the executor in live runs, so it needs examples of that job:
at each executor turn of a scripted episode (the quest-oracle planner and the
scripted executor, ``sim.runner.play_world``), the prompt is exactly what the
harness sends, and the label is the scripted executor's own call - kept only
when replaying it in the simulator shows the harness accepted it and it made
progress on the target (``eval_executor.replay``: the target reached, walking
distance over seen tiles dropped, or the dialogue/menu advanced).

``SFT_EXECUTOR_TEACHER`` can name another teacher instead (``subq``, the free
model through ``eval_decisions``, an ``opencode run`` process per call, or
``subq_http``, the same model over one HTTP connection: subq_client): each reply is parsed and replayed by the
same check and kept only when it is correct. A provider error is recorded and
counted, never used as a label, and a reply that fails the check is not
silently replaced by the scripted call (``export --fallback scripted`` adds it
when asked). ``label`` relabels an existing prompts folder (default
``states/sft/executor_v1``) into OUT, reusing its prompts and snapshots
without touching it.

    play SEED_RANGE [WORKERS] [--select even|stratified] [--per-world K]
         [--only-target]
    label [SOURCE] [--workers N] [--verify N]
    report [SOURCE ...]          kept and full counts, situations, stops,
                                teacher agreement and tool mix
    examples [N] [CALL]         teacher right/scripted wrong and the reverse,
                                or N kept examples of one tool (CALL)
    rerender [SOURCE] [--out FOLDER] [--workers N]
                                re-render an existing prompts folder with the
                                prompt switches on (spike/sft_switches.py);
                                the label is unchanged, rows whose state does
                                not reproduce or whose call no longer fits are
                                dropped
    export [--fallback scripted] chat JSONL: train.jsonl and train_meta.jsonl

``--select stratified`` samples up to K turns a world by executor situation
instead of evenly: the situation of a turn is read from what the harness
shows (the target's kind: person, sign, door, edge or unseen area; the screen:
free walk, dialogue, yes/no box, menu; and whether the last call failed), and
quotas reserve slots for the rare ones (a failed call to recover from, a
non-walk screen, a talk, an unseen area) before walks fill the rest, at most
half of the slots. ``--only-target`` replays just the scripted call at each
sampled turn, which is all the label step needs; the default replays every
candidate call as before.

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
from collections import Counter, defaultdict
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
from sft_gates import gates, require_fixes  # noqa: E402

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
# Stratified sampling: the target kinds grouped as the executor's jobs, the
# quota buckets reserved first (in this order), and the most slots walks may
# take (walks and unseen areas together, since the scripted call for both is
# go_to).
TARGET_GROUPS = {"npc": "person", "sign": "sign", "door": "door",
                 "exit": "edge", "edge": "edge", "region": "area"}
STRATIFIED_QUOTAS = (("failed", 1), ("screen", 1), ("talk", 1), ("area", 1))
WALK_GROUPS = ("walk", "area")
WALK_SHARE = 0.5
STRATIFIED_PER_WORLD = 4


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


# -- choosing which executor turns to keep ----------------------------------


def turn_group(turn: dict) -> tuple[str, str]:
    """(quota group, situation name) of one executor turn.

    The situation is read from what the harness shows: the screen (free walk,
    dialogue, yes/no box, menu, ...) or, on a free walk, the target's kind
    (person, sign, door, edge, unseen area). A turn after a failed call is its
    own group, the recovery moment. ``group`` is what the quotas count;
    ``name`` is the finer label kept in the data and the report.
    """
    situation = str(turn.get("situation") or "")
    if turn.get("last_failed"):
        return "failed", f"{situation or 'turn'}_failed"
    if situation != "free":
        return "screen", situation or "other_screen"
    kind = (turn.get("target") or {}).get("kind")
    name = TARGET_GROUPS.get(kind or "", "other")
    if name in ("person", "sign"):
        return "talk", name
    if name == "area":
        return "area", name
    return "walk", name


def stratified_groups(turns: list[dict]) -> dict[str, list[int]]:
    pools: dict[str, list[int]] = defaultdict(list)
    for index, turn in enumerate(turns):
        pools[turn_group(turn)[0]].append(index)
    return pools


def stratified_turns(turns: list[dict], count: int) -> list[dict]:
    """Up to ``count`` turns a world, spread over the executor situations.

    Quotas are filled first (a failed call, a non-walk screen, a talk, an
    unseen area), each from an even spread over its pool; walks (and unseen
    areas, whose scripted call is also go_to) then take at most half the
    slots. Leftover slots go to the non-walk groups before more walks, so a
    world with only walk turns keeps half its slots empty rather than
    flooding the set. Deterministic: episode order and equal spreads only.
    """
    if count <= 0:
        return []
    pools = stratified_groups(turns)
    chosen: list[int] = []

    def take(group: str, number: int) -> None:
        if number <= 0:
            return
        free = [index for index in pools.get(group, []) if index not in chosen]
        chosen.extend(base.evenly(free, number))

    for group, quota in STRATIFIED_QUOTAS:
        if len(chosen) >= count:
            break
        take(group, min(quota, count - len(chosen)))
    walks = sum(1 for index in chosen if turn_group(turns[index])[0]
                in WALK_GROUPS)
    take("walk", min(int(count * WALK_SHARE) - walks, count - len(chosen)))
    for group in ("screen", "talk", "failed", "area"):
        if len(chosen) >= count:
            break
        room = count - len(chosen)
        if group in WALK_GROUPS:
            walks = sum(1 for index in chosen if turn_group(turns[index])[0]
                        in WALK_GROUPS)
            room = min(room, int(count * WALK_SHARE) - walks)
        take(group, room)
    return [turns[index] for index in sorted(chosen)]


def select_turns(turns: list[dict], count: int, select: str = "even") -> list:
    """The kept turns under a named sampling mode (default: evenly)."""
    if select == "stratified":
        return stratified_turns(turns, count)
    if select != "even":
        raise ValueError(f"no sampling mode {select!r}: even or stratified")
    return base.evenly(turns, count)


# -- teachers ----------------------------------------------------------------


def ask_subq(prompt: str) -> str:
    """One SubQ reply, provider errors retried (provider_retry)."""
    from eval_decisions import ARMS
    from provider_retry import retry
    call, thinking = ARMS["subq"]
    return retry(call, prompt, "executor", thinking)


def ask_subq_http(prompt: str) -> str:
    """One SubQ reply over HTTP (eval_decisions.subq_http, subq_client).
    It waits out rate limits itself; provider_retry is not used."""
    from eval_decisions import subq_http
    return subq_http(prompt, "executor", True)


TEACHERS = {"subq": ask_subq, "subq_http": ask_subq_http}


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
        if not gate(record):
            reply, error = ask_reply(ask, record["prompt"])
            label_reply(record, teacher, reply, error, replay_call)
    return records


def gate(record: dict) -> list[str]:
    """sft_gates on the prompt: a gated row is not kept and no teacher is
    asked for it."""
    record["gates"] = gates(record["prompt"])
    if record["gates"]:
        record["kept"] = False
        record["kept_reason"] = "gated: " + ", ".join(record["gates"])
    return record["gates"]


def label_one(record: dict, teacher: str, ask,
              replay_call=base.replay) -> dict:
    if gate(record):
        return record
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


def play_seed(seed: int, count: int, select: str = "even",
              only_target: bool = False) -> dict:
    """Sample one world and write its decisions (kept flag per prompt)."""
    path = PROMPTS / f"{seed}.jsonl"
    if path.exists():
        return {"seed": seed, "skip": True}
    episode, records = base.sample_seed(
        seed, count, SNAP, battle_player=default_battle_player(),
        select=None if select == "even" else (
            lambda turns, number: select_turns(turns, number, select)),
        only_target=only_target)
    by_step = {turn["step"]: turn for turn in episode["turns"]}
    for record in records:
        if select != "even":
            turn = by_step.get(record["step"], {})
            record["last_failed"] = bool(turn.get("last_failed"))
            record["exec_group"], record["exec_situation"] = turn_group(record)
        effect = record["candidates"].get(record["call"])
        record["kept"] = bool(effect and effect["correct"])
        record["kept_reason"] = effect["reason"] if effect else "no candidate"
        gate(record)
    if TEACHER != "scripted":
        label_records(records, TEACHER)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".jsonl.tmp")
    summary = {"kind": "world", "seed": seed, "stop": episode["stop"],
               "steps": episode["steps"], "turns": len(episode["turns"]),
               "worldgen_version": episode["worldgen_version"],
               "battle_player": episode["battle_player"],
               "target_fixes": os.environ.get("POKELLMON_TARGET_FIXES") == "1",
               "selected": len(records),
               "situations": dict(Counter(r["situation"] for r in records)),
               "kept": sum(record["kept"] for record in records)}
    if select != "even":
        summary.update(sampling=select, per_world=count, exec_situations=dict(
            Counter(r["exec_situation"] for r in records)))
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


def play(seeds: list[int], workers: int = 1, select: str = "even",
         per_world: int | None = None, only_target: bool = False) -> None:
    require_fixes()
    if TEACHER != "scripted" and workers > 1:
        raise SystemExit("a teacher run asks the provider from one process; "
                         f"use 1 worker, not {workers}")
    count = per_world or (base.per_world(seeds) if select == "even"
                          else STRATIFIED_PER_WORLD)
    todo = [seed for seed in seeds if not (PROMPTS / f"{seed}.jsonl").exists()]
    print(f"{len(seeds) - len(todo)} done, {len(todo)} to play, "
          f"{count} turns a world ({select}), {workers} workers", flush=True)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            futures = [pool.submit(play_seed, seed, count, select, only_target)
                       for seed in todo]
            for future in futures:
                result = future.result()
                print(f"seed {result['seed']}: {result.get('stop')} "
                      f"turns {result.get('turns')} kept {result.get('kept')}",
                      flush=True)
    else:
        for seed in todo:
            started = time.monotonic()
            result = play_seed(seed, count, select, only_target)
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


def stable_prompt(text: str) -> str:
    """A prompt with the one number that is not saved in harness memory
    (new_tiles) normalised, as verify_prompts compares them."""
    import re
    return re.sub(r"new tiles this step \d+", "new tiles this step N", text)


def _render_from_snapshot(world, snapshot: Path, config) -> str:
    """The executor prompt the harness renders at a saved snapshot."""
    from pokellmon.sim.game import SimGame
    from pokellmon.sim.rng import Rng
    from pokellmon.sim.runner import (SimRunner, WorldPlanner, read_state)

    game = SimGame(world, Rng(world.seed))
    sim = SimRunner(game, policy=WorldPlanner(game), config=config)
    sim.harness.load_memory(snapshot)
    return sim.harness._observation(read_state(sim.emu)).render().text


def call_fit(reply: str, prompt: str) -> list[str]:
    """Why an exported call no longer fits a re-rendered prompt (empty: it
    fits): its tool is not offered, or a label it names is not shown."""
    import re
    reasons = []
    name = reply.split("(", 1)[0].strip()
    if name and f"{name}(" not in prompt:
        reasons.append(f"tool {name} absent")
    for arg in re.findall(r'"([^"]+)"', reply):
        if re.fullmatch(r"[NSD]\d+|[XE][NSEW]", arg) and \
                not re.search(rf"(?<!\w){re.escape(arg)}(?!\w)", prompt):
            reasons.append(f"label {arg} absent")
    return reasons


def rerender_seed(path: str, out: str) -> dict:
    """Re-render one prompts file with the prompt switches on.

    Every row's snapshot is rendered twice: with the switches off, which must
    equal the stored prompt (else the row is dropped: the state does not
    reproduce), and with them on, which becomes the row's prompt. The label
    (call, teacher reply) is unchanged. Rows are dropped when the call no
    longer fits the new prompt.
    """
    from collections import Counter

    from sft_switches import apply_switches, record
    from pokellmon.sim.runner import sim_config
    from pokellmon.sim.worldgen import generate_world, register, unregister

    path = Path(path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    decisions = [row for row in rows if row.get("kind") != "world"]
    world_row = next((row for row in rows if row.get("kind") == "world"), None)
    counts: Counter = Counter()
    reasons: Counter = Counter()
    out_rows = []
    if decisions:
        seed = decisions[0]["seed"]
        target_fixes = bool((world_row or {}).get("target_fixes", True))
        os.environ["POKELLMON_TARGET_FIXES"] = "1" if target_fixes else "0"
        world = generate_world(
            seed, battle_gates=base.world_setting(seed),
            worldgen_version=decisions[0].get("worldgen_version", 1))
        register(world)
        try:
            for row in decisions:
                snapshot = Path(row.get("snapshot", ""))
                if not snapshot.with_suffix(".state").exists():
                    counts["snapshot missing"] += 1
                    continue
                try:
                    off = _render_from_snapshot(world, snapshot, sim_config(0))
                    on = _render_from_snapshot(
                        world, snapshot,
                        apply_switches(sim_config(0),
                                       target_fixes=target_fixes))
                except Exception:  # noqa: BLE001 - one row, counted
                    counts["render error"] += 1
                    continue
                if stable_prompt(off) != stable_prompt(row["prompt"]):
                    counts["state not reproduced"] += 1
                    continue
                label = row.get("teacher_call") if row.get("kept") else \
                    row.get("call")
                unfit = call_fit(label or "", on)
                if unfit:
                    counts["call no longer fits"] += 1
                    reasons.update(unfit)
                    continue
                new = dict(row)
                new["prompt"] = on
                new["switches"] = record({"target_fixes": target_fixes})
                new["rerender"] = {"state_reproduced": True}
                out_rows.append(new)
        finally:
            unregister(world)
    if out_rows:
        folder = Path(out) / "prompts"
        folder.mkdir(parents=True, exist_ok=True)
        summary = dict(world_row or {"kind": "world", "seed":
                                     out_rows[0]["seed"]})
        summary["switches"] = record({
            "target_fixes": bool((world_row or {}).get("target_fixes", True))})
        summary["rerender"] = {
            "source": str(path), "decisions": len(decisions),
            "rerendered": len(out_rows), "dropped": dict(counts),
            "reasons": dict(reasons)}
        text = "".join(json.dumps(row) + "\n" for row in out_rows)
        (folder / path.name).write_text(text + json.dumps(summary) + "\n")
    return {"file": path.name, "decisions": len(decisions),
            "kept": sum(bool(row.get("kept")) for row in decisions),
            "rerendered": len(out_rows),
            "rerendered_kept": sum(bool(row.get("kept")) for row in out_rows),
            "dropped": dict(counts), "reasons": dict(reasons)}


def rerender(source: Path = SOURCE, out: Path | None = None,
             workers: int = 4) -> int:
    """Re-render a whole executor data folder with the prompt switches on."""
    from concurrent.futures import ProcessPoolExecutor

    from sft_switches import SWITCHES
    prompts = source / "prompts" if (source / "prompts").is_dir() else source
    out = out or prompts.parent.with_name(prompts.parent.name + "_sw")
    files = sorted(prompts.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no prompt files under {prompts}")
    out.mkdir(parents=True, exist_ok=True)
    totals: dict[str, int] = defaultdict(int)
    reasons: dict[str, int] = defaultdict(int)
    rows = kept = kept_before = 0
    with ProcessPoolExecutor(workers) as pool:
        results = pool.map(rerender_seed, [str(path) for path in files],
                           [str(out)] * len(files))
        for result in results:
            rows += result["rerendered"]
            kept += result["rerendered_kept"]
            kept_before += result["kept"]
            for name, count in result["dropped"].items():
                totals[name] += count
            for name, count in result["reasons"].items():
                reasons[name] += count
    meta = {"source": str(source), "out": str(out), "files": len(files),
            "switches": SWITCHES, "rerendered": rows,
            "rerendered_kept": kept, "kept": kept_before,
            "dropped": dict(totals), "reasons": dict(reasons)}
    (out / "rerender_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"re-rendered {rows} executor prompts ({kept} kept, of "
          f"{kept_before} kept before) from {len(files)} files into {out}")
    if totals:
        print(f"  dropped: {dict(totals)}")
    if reasons:
        print(f"  reasons: {dict(reasons)}")
    return 0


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
    old = sorted(stem for stem, (world, _) in seeds.items()
                 if not (world or {}).get("target_fixes"))
    if old and os.environ.get("SFT_ALLOW_OLD_HARNESS") != "1":
        raise SystemExit(f"{len(old)} worlds were played without "
                         f"target_fixes (first {old[0]}); "
                         "SFT_ALLOW_OLD_HARNESS=1 overrides")
    jobs = [(stem, index, row)
            for stem, (_, decisions) in seeds.items()
            for index, row in enumerate(decisions) if not gate(row)]
    pending = Counter(stem for stem, _, _ in jobs)
    for stem, (world, decisions) in seeds.items():
        if decisions and not pending[stem]:
            write_seed(stem, world, decisions)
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


def load_folder(folder: Path) -> tuple[list[dict], list[dict]]:
    """(decisions, worlds) of one prompts folder or data folder."""
    prompts = folder / "prompts" if (folder / "prompts").is_dir() else folder
    decisions, worlds = [], []
    for path in sorted(prompts.glob("*.jsonl")):
        for row in map(json.loads, path.read_text().splitlines()):
            (worlds if row.get("kind") == "world" else decisions).append(row)
    return decisions, worlds


def load() -> tuple[list[dict], list[dict]]:
    return load_folder(OUT)


def exec_situation(row: dict) -> str:
    """The stored stratified situation, or the same rule on older rows."""
    if row.get("exec_situation"):
        return row["exec_situation"]
    return turn_group({"situation": row.get("situation", ""),
                       "target": row.get("target"),
                       "last_failed": row.get("last_failed", False)})[1]


def row_call(row: dict) -> str:
    """The label a row exports: the teacher's kept call, or the scripted one."""
    if row.get("kept"):
        return row.get("teacher_call") or row.get("call") or ""
    return ""


def folder_of(text: str) -> Path:
    path = Path(text)
    if path.is_dir():
        return path
    candidate = ROOT / "states" / "sft" / text
    if candidate.is_dir():
        return candidate
    raise SystemExit(f"no data folder {text}")


def report(folders: list[Path] | None = None) -> None:
    for folder in folders or [OUT]:
        decisions, worlds = load_folder(folder)
        kept = [row for row in decisions if row.get("kept")]
        print(f"\n== {folder}")
        print(f"executor set: {len(kept)} kept of {len(decisions)} decisions "
              f"from {len(worlds)} worlds")
        counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for row in decisions:
            cell = counts[exec_situation(row)]
            cell[0] += 1
            cell[1] += 1 if row.get("kept") else 0
        for name, (total, good) in sorted(
                counts.items(), key=lambda item: (-item[1][0], item[0])):
            print(f"  {name:16} {good:5}/{total:5} kept {good / total:6.1%}")
        print("  kept calls:", dict(Counter(call_name(row_call(row))
                                           for row in kept).most_common()))
        print("  stops:", dict(Counter(
            str(world.get("stop", "")).split(" [")[0][:60]
            for world in worlds).most_common(6)))
        teacher = [row for row in decisions if row.get("teacher")]
        if teacher:
            errors = sum(bool(row.get("teacher_error")) for row in teacher)
            print(f"  provider errors: {errors}/{len(teacher)}")


def print_row(row: dict) -> None:
    target = row.get("target") or {}
    print(f"  {row['id']} seed {row['seed']} step {row['step']} "
          f"{row['situation']} at {row['map']} {row['position']} "
          f"target {target.get('label')} ({target.get('kind')})")
    print(f"    scripted: {row.get('scripted_call') or row.get('call')} "
          f"({row.get('scripted_reason') or row.get('kept_reason', '')})")
    reply = row.get("teacher_call") or f"raw {row.get('reply')!r}"
    print(f"    {row.get('teacher')}: {reply} "
          f"({'kept' if row.get('kept') else 'not kept'}: "
          f"{row.get('kept_reason', '')}"
          + (f"; {row['parse_error']}" if row.get("parse_error") else "") + ")")
    text = row["prompt"]
    for marker in ("TARGET:", "Situation:", "TEXT READ"):
        line = next((line for line in text.splitlines()
                     if line.startswith(marker)), "")
        if line:
            print(f"    {line[:180]}")


def examples(count: int = 3, call: str = "") -> None:
    decisions, _ = load()
    rows = [row for row in decisions if row.get("teacher")]
    if call:
        pool = [row for row in rows
                if call_name(row.get("teacher_call") or "") == call]
        kept = [row for row in pool if row.get("kept")]
        print(f"\n{call}: {len(kept)} kept of {len(pool)} teacher calls")
        for row in (kept or pool)[:count]:
            print_row(row)
        return
    pools = (("teacher right, scripted wrong",
              [row for row in rows if row["kept"]
               and not row.get("scripted_kept")]),
             ("scripted right, teacher wrong",
              [row for row in rows if not row["kept"]
               and row.get("scripted_kept")]))
    for title, pool in pools:
        print(f"\n{title}: {len(pool)}")
        for row in pool[:count]:
            print_row(row)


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
        workers = int(args[2]) if len(args) > 2 and args[2].isdigit() else 1
        per_world = option(args, "--per-world", None)
        play(parse_seeds(args[1]), int(option(args, "--workers", workers)),
             option(args, "--select", "even"),
             int(per_world) if per_world else None,
             "--only-target" in args)
    elif command == "label":
        source = Path(args[1]) if len(args) > 1 and not args[1].startswith(
            "--") else SOURCE
        label(source, int(option(args, "--workers", WORKERS)),
              int(option(args, "--verify", 0)))
    elif command == "rerender":
        source = (folder_of(args[1]) if len(args) > 1
                  and not args[1].startswith("--") else SOURCE)
        out = Path(option(args, "--out", "")) if option(args, "--out", "") \
            else None
        rerender(source, out, int(option(args, "--workers", 4)))
    elif command == "export":
        export(option(args, "--fallback", ""))
    elif command == "examples":
        count = int(args[1]) if len(args) > 1 and args[1].isdigit() else 3
        call = next((item for item in args[1:] if not item.isdigit()), "")
        examples(count, call)
    else:
        folders = [folder_of(item) for item in args[1:]
                   if not item.startswith("--")]
        report(folders or None)


if __name__ == "__main__":
    main()
