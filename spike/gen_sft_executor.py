"""Executor SFT data from generated worlds (the E7 sampler, training seeds).

The model is the executor in live runs, so it needs examples of that job:
at each executor turn of a scripted episode (the quest-oracle planner and the
scripted executor, ``sim.runner.play_world``), the prompt is exactly what the
harness sends, and the label is the scripted executor's own call - kept only
when replaying it in the simulator shows the harness accepted it and it made
progress on the target (``eval_executor.replay``: the target reached, walking
distance over seen tiles dropped, or the dialogue/menu advanced).

    play SEED_RANGE [WORKERS]   e.g. play 6000-6019 4
    report                      kept and full counts, situations, stops
    export                      chat JSONL: train.jsonl and train_meta.jsonl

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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_executor as base  # noqa: E402
from pokellmon.sim.worldgen import training_seeds  # noqa: E402

OUT = Path(os.environ.get("SFT_EXECUTOR_OUT",
                          ROOT / "states" / "sft" / "executor"))
PROMPTS = OUT / "prompts"
SNAP = OUT / "snap"
TRAIN = OUT / "train.jsonl"
TRAIN_META = OUT / "train_meta.jsonl"


def parse_seeds(text: str) -> list[int]:
    """A seed range, refused if it touches the held-out eval seeds."""
    return training_seeds(base.parse_range(text))


def prompt_rows(seed: int) -> list[dict]:
    path = PROMPTS / f"{seed}.jsonl"
    if not path.exists():
        return []
    return [row for row in map(json.loads, path.read_text().splitlines())
            if row.get("kind") != "world"]


def play_seed(seed: int, count: int) -> dict:
    """Sample one world and write its decisions (kept flag per prompt)."""
    path = PROMPTS / f"{seed}.jsonl"
    if path.exists():
        return {"seed": seed, "skip": True}
    episode, records = base.sample_seed(seed, count, SNAP)
    for record in records:
        effect = record["candidates"].get(record["call"])
        record["kept"] = bool(effect and effect["correct"])
        record["kept_reason"] = effect["reason"] if effect else "no candidate"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".jsonl.tmp")
    with temp.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
        handle.write(json.dumps({
            "kind": "world", "seed": seed, "stop": episode["stop"],
            "steps": episode["steps"], "turns": len(episode["turns"]),
            "selected": len(records),
            "situations": dict(Counter(r["situation"] for r in records)),
            "kept": sum(record["kept"] for record in records)}) + "\n")
    temp.rename(path)
    return {"seed": seed, "stop": episode["stop"],
            "turns": len(episode["turns"]), "selected": len(records),
            "kept": sum(record["kept"] for record in records)}


def play(seeds: list[int], workers: int = 1) -> None:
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
    print("calls kept:", dict(Counter(row["call"].split("(")[0]
                                      for row in kept).most_common()))
    print("reasons:", dict(Counter(
        row.get("kept_reason", "") for row in decisions
        if not row.get("kept")).most_common(8)))
    print("stops:", dict(Counter(
        str(world.get("stop", "")).split(" [")[0][:60]
        for world in worlds).most_common()))


def export() -> None:
    decisions, _ = load()
    seen = set()
    rows = []
    for row in decisions:
        if not row.get("kept") or row["prompt"] in seen:
            continue
        seen.add(row["prompt"])
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    with TRAIN.open("w") as train, TRAIN_META.open("w") as meta:
        for row in rows:
            # LLMPolicy sends the whole prompt (system block included) as one
            # user message; the example is what deployment sends.
            train.write(json.dumps({"messages": [
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": row["call"]}]}) + "\n")
            meta.write(json.dumps({
                "seed": row["seed"], "step": row["step"],
                "situation": row["situation"], "target": row["target"],
                "call": row["call"],
                "reason": row.get("kept_reason", "")}) + "\n")
    print(f"wrote {len(rows)} examples to {TRAIN} (+ {TRAIN_META.name})")


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "play":
        play(parse_seeds(sys.argv[2]),
             int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    elif command == "export":
        export()
    else:
        report()


if __name__ == "__main__":
    main()
