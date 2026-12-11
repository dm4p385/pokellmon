"""Build the SFT training mix from the three generators' exports.

    .venv/bin/python spike/build_sft_mix.py [--out states/sft/mix/v1]

Each generator's own export is rerun first, into a scratch folder, because
every export writes into its live data folder by default (gen_sft_planner:
OUT/train*.jsonl, gen_sft_battle: SOLVER_DIR/train*, gen_sft_executor:
OUT/train.jsonl). The scratch folder gets the live inputs as symlinks
(worlds/, scenarios/ or prompts/) and the generator's *_OUT / *_DIR variable
pointed at it, so nothing is written beside the running jobs' data. Only
complete files are read: all three jobs write ``.jsonl.tmp`` and rename, so a
``*.jsonl`` glob never sees a partial world, battle or prompt file.

Sources and defaults (each can be capped; the default is all of it):

- planner: states/sft/planner_subq_v2 (SubQ teacher, seen-only navigation,
  seeds 4000-4199). ``--planner-set main`` is train.jsonl (kept and credited
  by outcome); ``all`` is train_all.jsonl (uncredited kept decisions too).
  states/sft/planner_subq_v1 is excluded by default (its navigation walked
  through unseen tiles, so its outcome credit is biased); --include-planner-v1
  adds it.
- battle: states/sft/battle_solver, ``--battle-set strategic`` is
  train_strategic.jsonl (solver-labelled, non-run wrong actions plus a capped
  run-only share); ``informative`` is train.jsonl; ``all`` is train_all.jsonl.
  ``--battle-extra-sets ordinary-nonstrategic,hard-honest`` adds the remaining
  informative ordinary rows and the hard set's rows whose label equals the
  honest open-loop best (``--battle-honest-file``); ``--battle-extra-dir``
  adds every informative decision of another solver export folder.
  ``--battle-max-fight1-share`` caps fight:1 and ``--battle-val-min`` moves
  whole battles to val until it holds that many rows.
- executor: states/sft/executor_v1, train.jsonl (accepted calls that made
  progress). ``--executor-source`` takes one or more SubQ-teacher sets instead
  (same export format), comma separated, e.g.
  ``executor_subq_v1,executor_subq_v2,executor_subq_v3``. ``--executor-max-goto-share``
  caps go_to at that share of the executor rows by dropping go_to examples
  evenly (unset: no cap).

Then it:

1. Merges into ``--out``: train.jsonl, val.jsonl, meta.jsonl (one line per
   example, with split, index in its file, source, origin folder, seed,
   world/scenario id, step/index, situation and label kind) and report.txt.
2. Dedupes exact (prompt, reply) pairs, keeping the first in source order.
3. Applies the per-source caps by an even spread over the source's rows, so a
   cap keeps every stage of the data rather than the first seeds.
4. Splits train/val by world or battle seed (a hash of source and seed, so one
   world is never in both and adding data does not move old examples),
   ``--val-pct`` 5 by default.
5. Measures prompt and reply tokens with the real tokenizer of
   ``--tokenizer`` (default Qwen/Qwen3.5-9B), downloaded to ``--hf-home``
   (default scratch/hf, inside the repo). Examples are rendered with the
   model's chat template as the eval client sends them
   (spike/eval_decisions.py qwen(): one user message and
   chat_template_kwargs {"enable_thinking": ...}); the 9B arm runs thinking
   off, match it with --thinking if that changes. Flags examples over 8192
   tokens (the serving context).

The audit of the result (eval seeds, real names, reply grammar, eval prompts,
train/val disjointness) is spike/sft_mix_check.py, run on the same folder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPIKE = Path(__file__).resolve().parent
sys.path.insert(0, str(SPIKE))
sys.path.insert(0, str(ROOT / "src"))

CONTEXT_LIMIT = 8192
SOURCE_ORDER = ("planner", "battle", "executor")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.strip()]


# -- exports into scratch ---------------------------------------------------

def run_export(script: str, command: str, live: Path, work: Path,
               env_key: str, links: tuple[str, ...], reuse: bool) -> None:
    """Rerun one generator's export with its output variable at ``work``.

    ``work`` holds symlinks to the live inputs (never copies), so the export
    reads the same complete files the job wrote and writes only to scratch.
    """
    marker = work / ".export_done"
    if reuse and marker.exists():
        print(f"reuse export {work}")
        return
    if work.exists():
        shutil.rmtree(work)  # removes the symlinks, not their targets
    work.mkdir(parents=True)
    for name in links:
        source = (live / name).resolve()
        if source.exists():
            (work / name).symlink_to(source,
                                     target_is_directory=source.is_dir())
    env = dict(os.environ)
    env[env_key] = str(work)
    print(f"export {script} {command} -> {work}")
    subprocess.run([sys.executable, str(SPIKE / script), command],
                   cwd=ROOT, env=env, check=True)
    marker.write_text("done\n")


# -- source rows ------------------------------------------------------------

def chat_example(row: dict) -> tuple[str, str]:
    messages = row["messages"]
    return messages[0]["content"], messages[1]["content"]


def example(source: str, origin: str, seed: int, ident: str, step: int,
            situation: str, label_kind: str, prompt: str, reply: str,
            extra: dict | None = None) -> dict:
    return {"source": source, "origin": origin, "seed": seed, "id": ident,
            "step": step, "situation": situation, "label_kind": label_kind,
            "prompt": prompt, "reply": reply, "extra": extra or {}}


BATTLE_LINE = ("enemy HP", "battle ended", "switched to")


def battle_stall(trigger: str, prompt: str) -> bool:
    """A stall replan raised by repeated battle moves (eval-v3 Amendment 5:
    the live harness counts them, so the planner was told of a stall that
    was a battle): one of the last 4 RECENT lines is a battle result."""
    if trigger != "stall":
        return False
    recent = prompt.rsplit("== RECENT ==", 1)[-1].strip().splitlines()[-4:]
    return any(word in line for line in recent for word in BATTLE_LINE)


def planner_examples(live: Path, work: Path, setname: str) -> list[dict]:
    from gen_sft_planner import label_kind
    if setname == "main":
        train, meta = work / "train.jsonl", work / "train_meta.jsonl"
    else:
        train, meta = work / "train_all.jsonl", work / "train_all_meta.jsonl"
    rows, metas = read_jsonl(train), read_jsonl(meta)
    if len(rows) != len(metas):
        raise SystemExit(f"{train}: {len(rows)} examples but "
                         f"{len(metas)} meta")
    out, stalls = [], 0
    for row, m in zip(rows, metas):
        prompt, reply = chat_example(row)
        if battle_stall(m["trigger"], prompt):
            stalls += 1
            continue
        out.append(example(
            "planner", live.name, m["seed"], f"world:{m['seed']}", m["step"],
            m["trigger"], label_kind({"label": m["label"], "prompt": prompt}),
            prompt, reply,
            {"credited": m.get("credited"), "map": m.get("map"),
             "label": m.get("label")}))
    print(f"{live.name}: {stalls} battle-stall planner rows dropped")
    return out


def battle_chosen(live: Path, work: Path, chosen: list[dict],
                  label: str) -> list[dict]:
    """Battle examples for ``chosen`` chat rows, meta joined by prompt from
    the full export (train_strategic.jsonl is written without a meta file)."""
    full, metas = read_jsonl(work / "train_all.jsonl"), \
        read_jsonl(work / "train_all_meta.jsonl")
    by_prompt = {chat_example(row)[0]: m for row, m in zip(full, metas)}
    out = []
    for row in chosen:
        prompt, reply = chat_example(row)
        m = by_prompt.get(prompt)
        if m is None:
            raise SystemExit(f"{live.name}: {label} row not in the "
                             "full export; rerun export-solver")
        out.append(example(
            "battle", live.name, m["seed"], f"battle:{m['seed']}", m["index"],
            m["situation"], (m.get("action") or "").split(":")[0] or "none",
            prompt, reply,
            {"action": m.get("action"), "trainer": m.get("trainer"),
             "informative": m.get("informative")}))
    return out


def battle_examples(live: Path, work: Path, setname: str) -> list[dict]:
    """The chosen battle set (see battle_chosen)."""
    names = {"strategic": "train_strategic.jsonl",
             "informative": "train.jsonl", "all": "train_all.jsonl"}
    return battle_chosen(live, work, read_jsonl(work / names[setname]),
                         names[setname])


def load_honest(path: Path) -> dict:
    """The honest open-loop value of every labelled battle decision, keyed by
    (folder, seed, index): the explorer's precompute (explorer/honest.py).
    ``folder`` is the states/sft folder name (sft_ stripped from the sid)."""
    if not path.exists():
        raise SystemExit(f"no honest values at {path}; run "
                         "explorer.precompute_battle --only honest")
    out = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[(row["sid"].removeprefix("sft_"), row["seed"], row["index"])] = row
    return out


def battle_extra_examples(live: Path, work: Path, specs: list[str],
                          hard_live: Path, hard_work: Path,
                          honest: dict) -> list[dict]:
    """Battle rows beyond the main --battle-set, from the same export:

    - ``ordinary-nonstrategic``: the informative decisions that are not in
      train_strategic.jsonl (attacking is usually right).
    - ``hard-honest``: the hard set's decisions whose solver label equals the
      honest open-loop best (the label survives a non-peeking check).
    """
    out = []
    if "ordinary-nonstrategic" in specs:
        strategic = {chat_example(row)[0]
                     for row in read_jsonl(work / "train_strategic.jsonl")}
        chosen = [row for row in read_jsonl(work / "train_all.jsonl")
                  if chat_example(row)[0] not in strategic]
        out += battle_chosen(live, work, chosen, "train_all minus strategic")
    if "hard-honest" in specs:
        full = read_jsonl(hard_work / "train_all.jsonl")
        metas = read_jsonl(hard_work / "train_all_meta.jsonl")
        by_prompt = {chat_example(row)[0]: m
                     for row, m in zip(full, metas)}
        chosen = []
        for row in full:
            meta = by_prompt[chat_example(row)[0]]
            h = honest.get((hard_live.name, meta["seed"], meta["index"]))
            if h is not None and h["stored"] == h["honest_best"]:
                chosen.append(row)
        out += battle_chosen(hard_live, hard_work, chosen, "hard honest")
    return out


def executor_examples(live: Path, work: Path) -> list[dict]:
    rows, metas = read_jsonl(work / "train.jsonl"), \
        read_jsonl(work / "train_meta.jsonl")
    if len(rows) != len(metas):
        raise SystemExit(f"{live.name}: {len(rows)} examples but "
                         f"{len(metas)} meta")
    out = []
    for row, m in zip(rows, metas):
        prompt, reply = chat_example(row)
        out.append(example(
            "executor", live.name, m["seed"], f"world:{m['seed']}", m["step"],
            m["situation"], reply.split("(")[0], prompt, reply,
            {"target": (m.get("target") or {}).get("label")
             if isinstance(m.get("target"), dict) else None,
             "reason": m.get("reason")}))
    return out


# -- mixing -----------------------------------------------------------------

def dedupe(rows: list[dict]) -> tuple[list[dict], Counter]:
    """Exact (prompt, reply) duplicates dropped, first in source order kept."""
    seen: dict[tuple[str, str], dict] = {}
    kept, dropped = [], Counter()
    for row in rows:
        key = (row["prompt"], row["reply"])
        if key in seen:
            dropped[f"{row['source']} (kept {seen[key]['source']})"] += 1
            continue
        seen[key] = row
        kept.append(row)
    return kept, dropped


def evenly(rows: list[dict], count: int | None) -> list[dict]:
    """``count`` rows spread evenly over ``rows`` (the middle of each of
    ``count`` equal slices), the same rule as gen_sft_planner.evenly."""
    if count is None or len(rows) <= count:
        return rows
    if count <= 0:
        return []
    return [rows[int((i + 0.5) * len(rows) / count)] for i in range(count)]


def is_val(source: str, seed: int, pct: int) -> bool:
    """A stable 5% draw per (source, seed): one world or battle is never cut
    between the splits, and new data does not move an old seed."""
    digest = hashlib.sha256(f"pokellmon-sft-mix:{source}:{seed}".encode())
    return int(digest.hexdigest(), 16) % 100 < pct


def cap_goto(rows: list[dict], share: float | None) -> tuple[list[dict], dict]:
    """Drop go_to executor examples evenly until at most ``share`` of the
    executor rows are go_to (None or 1: no cap; 0: no go_to at all).

    Keeps the pool's spread: an even draw over the go_to rows in source order,
    the same rule as the per-source cap.
    """
    goto = [row for row in rows
            if row["source"] == "executor" and row["label_kind"] == "go_to"]
    total = sum(1 for row in rows if row["source"] == "executor")
    before = len(goto)
    if share is None or share >= 1 or not goto:
        return rows, {"before": before, "after": before,
                      "total": total, "cap": share}
    others = total - before
    keep = int(others * share / (1 - share))
    kept = evenly(goto, keep)
    kept_ids = {id(row) for row in kept}
    kept_ids |= {id(row) for row in rows
                 if row["source"] != "executor" or row["label_kind"] != "go_to"}
    rows = [row for row in rows if id(row) in kept_ids]
    return rows, {"before": before, "after": len(kept),
                  "total": total - (before - len(kept)), "cap": share}


def cap_fight1(rows: list[dict], share: float | None) -> tuple[list[dict], dict]:
    """Drop fight:1 battle examples evenly until at most ``share`` of the
    battle rows are fight:1 (None or 1: no cap), keeping every other action."""
    fight1 = [row for row in rows
              if row["source"] == "battle"
              and (row["extra"].get("action") or "") == "fight:1"]
    total = sum(1 for row in rows if row["source"] == "battle")
    before = len(fight1)
    if share is None or share >= 1 or not fight1:
        return rows, {}
    others = total - before
    keep = int(others * share / (1 - share))
    kept = evenly(fight1, keep)
    kept_ids = {id(row) for row in kept}
    kept_ids |= {id(row) for row in rows if row["source"] != "battle"
                 or (row["extra"].get("action") or "") != "fight:1"}
    rows = [row for row in rows if id(row) in kept_ids]
    return rows, {"before": before, "after": len(kept),
                  "total": total - (before - len(kept)), "cap": share}


def battle_val_min(rows: list[dict], minimum: int | None) -> tuple[list[dict], dict]:
    """Move whole battles from train to val until val holds ``minimum`` battle
    rows (None or 0: off). Battles are picked by ascending seed digest, so the
    choice is stable and no battle is ever in both splits."""
    if not minimum:
        return rows, {}
    battle = [row for row in rows if row["source"] == "battle"]
    val = [row for row in battle if row["split"] == "val"]
    before = len(val)
    moved = []
    if before < minimum:
        train_seeds = sorted({row["seed"] for row in battle
                              if row["split"] == "train"},
                             key=lambda seed: hashlib.sha256(
                                 f"battle-val-min:{seed}".encode()).hexdigest())
        for seed in train_seeds:
            if len(val) >= minimum:
                break
            group = [row for row in battle if row["seed"] == seed]
            for row in group:
                row["split"] = "val"
            val += group
            moved.append(seed)
    return rows, {"before": before, "after": len(val), "battles": len(moved),
                  "min": minimum}


def planner_rare_upsample(rows: list[dict], multiplier: int,
                          below: int, cap: int) -> tuple[list[dict], dict]:
    """Duplicate rare planner situations in TRAIN up to ``multiplier`` copies
    in total, capped at ``cap`` rows per situation. A situation is rare when
    train holds fewer than ``below`` rows of it. Val is never touched."""
    if multiplier <= 1:
        return rows, {}
    train = [row for row in rows
             if row["source"] == "planner" and row["split"] == "train"]
    counts = Counter(row["situation"] for row in train)
    before = dict(counts)
    extra = []
    for situation, count in counts.items():
        if count >= below:
            continue
        add = min(max(0, cap - count), count * (multiplier - 1))
        group = [row for row in train if row["situation"] == situation]
        for index in range(add):
            extra.append(dict(group[index % len(group)]))
    after = Counter(row["situation"] for row in train + extra)
    return rows + extra, {"before": before, "after": dict(after),
                          "added": len(extra), "multiplier": multiplier,
                          "below": below, "cap": cap}



def load_tokenizer(name: str, hf_home: Path, thinking: bool):
    os.environ["HF_HOME"] = str(hf_home)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(name)

    def encode(messages: list[dict], generation: bool) -> list[int]:
        kwargs = {"add_generation_prompt": generation}
        try:
            out = tokenizer.apply_chat_template(
                messages, enable_thinking=thinking, **kwargs)
        except TypeError:  # a template without the thinking switch
            out = tokenizer.apply_chat_template(messages, **kwargs)
        ids = out["input_ids"] if hasattr(out, "__getitem__") else out
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return list(ids)

    return tokenizer, encode


def token_counts(row: dict, encode, tokenizer=None) -> dict:
    prompt_ids = encode([{"role": "user", "content": row["prompt"]}], True)
    full = encode([{"role": "user", "content": row["prompt"]},
                   {"role": "assistant", "content": row["reply"]}], False)
    if full[:len(prompt_ids)] == prompt_ids:
        reply_ids = full[len(prompt_ids):]
    elif tokenizer is not None:  # a template that does not repeat the prompt
        reply_ids = tokenizer(row["reply"],
                              add_special_tokens=False)["input_ids"]
    else:
        reply_ids = []
    return {"prompt": len(prompt_ids), "reply": len(reply_ids),
            "total": len(prompt_ids) + len(reply_ids)}


def spread(values: list[int]) -> dict:
    values = sorted(values)
    if not values:
        return {}
    n = len(values)
    return {"min": values[0], "median": values[n // 2],
            "p95": values[min(n - 1, int(0.95 * (n - 1)))], "max": values[-1],
            "sum": sum(values)}


def token_report(rows: list[dict], encode, tokenizer=None) -> dict:
    counts = [token_counts(row, encode, tokenizer) for row in rows]
    return {"examples": len(counts),
            "prompt": spread([c["prompt"] for c in counts]),
            "reply": spread([c["reply"] for c in counts]),
            "total": spread([c["total"] for c in counts]),
            "over_limit": [row for row, c in zip(rows, counts)
                           if c["total"] > CONTEXT_LIMIT]}


def line(name: str, stats: dict) -> str:
    if not stats:
        return f"  {name:8} n/a"
    return (f"  {name:8} min {stats['min']:5} median {stats['median']:5} "
            f"p95 {stats['p95']:5} max {stats['max']:5} "
            f"sum {stats['sum']}")


# -- main -------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path,
                        default=ROOT / "states" / "sft" / "mix" / "v1")
    parser.add_argument("--planner-dir", type=Path, action="append")
    parser.add_argument("--include-planner-v1", action="store_true")
    parser.add_argument("--planner-set", choices=("main", "all"),
                        default="main")
    parser.add_argument("--battle-dir", type=Path,
                        default=ROOT / "states" / "sft" / "battle_solver")
    parser.add_argument("--battle-set",
                        choices=("strategic", "informative", "all"),
                        default="strategic")
    parser.add_argument("--battle-extra-sets", default="",
                        help="comma separated extras from the same export: "
                             "ordinary-nonstrategic, hard-honest (default off)")
    parser.add_argument("--battle-extra-dir", type=Path, action="append",
                        help="extra solver export folder(s) to add whole "
                             "(informative decisions; repeatable)")
    parser.add_argument("--battle-hard-dir", type=Path,
                        default=ROOT / "states" / "sft" / "battle_solver_hard")
    parser.add_argument("--battle-honest-file", type=Path,
                        default=ROOT / "states" / "explorer" / "precomputed"
                        / "battle_honest.jsonl")
    parser.add_argument("--battle-max-fight1-share", type=float, default=None,
                        metavar="SHARE",
                        help="cap fight:1 at this share of the battle rows")
    parser.add_argument("--battle-val-min", type=int, default=None,
                        metavar="N",
                        help="move whole battles to val until it holds N rows")
    parser.add_argument("--planner-rare-upsample", type=int, default=1,
                        metavar="K",
                        help="copy rare planner situations in train up to K "
                             "times in total (default 1: off)")
    parser.add_argument("--planner-rare-below", type=int, default=100,
                        metavar="N",
                        help="a situation is rare under N train rows")
    parser.add_argument("--planner-rare-cap", type=int, default=100,
                        metavar="N",
                        help="cap a rare situation at N train rows")
    parser.add_argument("--executor-source", default="executor_v1",
                        help="executor data folder(s) under states/sft, "
                             "comma separated")
    parser.add_argument("--executor-dir", type=Path, action="append",
                        help="overrides --executor-source (repeatable)")
    parser.add_argument("--executor-max-goto-share", type=float, default=None,
                        metavar="SHARE",
                        help="cap go_to at this share of the executor rows")
    cap = lambda text: None if text == "all" else int(text)  # noqa: E731
    parser.add_argument("--planner-cap", type=cap, default=None,
                        metavar="N|all")
    parser.add_argument("--battle-cap", type=cap, default=None,
                        metavar="N|all")
    parser.add_argument("--executor-cap", type=cap, default=None,
                        metavar="N|all")
    parser.add_argument("--val-pct", type=int, default=5)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--hf-home", type=Path,
                        default=ROOT / "scratch" / "hf")
    parser.add_argument("--thinking", action="store_true",
                        help="render with enable_thinking=True (the 9B arm "
                             "runs thinking off)")
    parser.add_argument("--no-tokens", action="store_true")
    parser.add_argument("--reuse-export", action="store_true",
                        help="reuse the scratch exports of an earlier run")
    parser.add_argument("--shuffle-seed", type=int, default=0)
    args = parser.parse_args()

    planner_dirs = args.planner_dir or [ROOT / "states" / "sft" /
                                       "planner_subq_v2"]
    executor_dirs = args.executor_dir or [
        ROOT / "states" / "sft" / name.strip()
        for name in args.executor_source.split(",") if name.strip()]
    for folder in executor_dirs:
        if not folder.is_dir():
            raise SystemExit(f"no executor data folder {folder}")
    if args.include_planner_v1:
        planner_dirs.append(ROOT / "states" / "sft" / "planner_subq_v1")
    scratch = ROOT / "scratch" / "sft_mix" / args.out.name

    rows: list[dict] = []
    origins: list[tuple[str, Path]] = []
    for live in planner_dirs:
        work = scratch / "export" / live.name
        run_export("gen_sft_planner.py", "export", live, work,
                   "SFT_PLANNER_OUT", ("worlds", "progress.jsonl"),
                   args.reuse_export)
        rows += planner_examples(live, work, args.planner_set)
        origins.append(("planner", live))
    work = scratch / "export" / args.battle_dir.name
    run_export("gen_sft_battle.py", "export-solver", args.battle_dir, work,
               "SFT_BATTLE_SOLVER_DIR", ("scenarios",), args.reuse_export)
    battle = battle_examples(args.battle_dir, work, args.battle_set)
    extra_specs = [name.strip() for name in args.battle_extra_sets.split(",")
                   if name.strip()]
    unknown = set(extra_specs) - {"ordinary-nonstrategic", "hard-honest"}
    if unknown:
        raise SystemExit(f"unknown --battle-extra-sets: {sorted(unknown)}")
    if extra_specs:
        hard_work = scratch / "export" / args.battle_hard_dir.name
        if "hard-honest" in extra_specs:
            run_export("gen_sft_battle.py", "export-solver",
                       args.battle_hard_dir, hard_work,
                       "SFT_BATTLE_SOLVER_DIR", ("scenarios",),
                       args.reuse_export)
        battle += battle_extra_examples(
            args.battle_dir, work, extra_specs, args.battle_hard_dir,
            hard_work, load_honest(args.battle_honest_file)
            if "hard-honest" in extra_specs else {})
    for extra_dir in args.battle_extra_dir or []:
        extra_work = scratch / "export" / extra_dir.name
        run_export("gen_sft_battle.py", "export-solver", extra_dir, extra_work,
                   "SFT_BATTLE_SOLVER_DIR", ("scenarios",), args.reuse_export)
        battle += battle_chosen(extra_dir, extra_work,
                                read_jsonl(extra_work / "train_all.jsonl"),
                                "train_all")
    drops = {tuple(row) for row in json.loads(
        (ROOT / "spike/battle_label_drops.json").read_text())["rows"]}
    label_drops = [row for row in battle
                   if (row["origin"], row["seed"], row["step"]) in drops]
    rows += [row for row in battle if row not in label_drops]
    origins.append(("battle", args.battle_dir))
    for executor_dir in executor_dirs:
        work = scratch / "export" / executor_dir.name
        run_export("gen_sft_executor.py", "export", executor_dir, work,
                   "SFT_EXECUTOR_OUT", ("prompts",), args.reuse_export)
        rows += executor_examples(executor_dir, work)
        origins.append(("executor", executor_dir))

    from sft_gates import gates
    gated = Counter((row["source"], name) for row in rows
                    for name in gates(row["prompt"]))
    if gated:
        # Harness bugs that reached the data before (sft_gates): never mix.
        raise SystemExit("gated rows: " + ", ".join(
            f"{source} {name} {count}" for (source, name), count
            in sorted(gated.items())))
    available = Counter(row["source"] for row in rows)
    empty = [f"{source} {folder}" for source, folder in origins
             if not any(row["source"] == source for row in rows)]
    if empty:
        # A wrong path once wrote an empty mix without a word.
        raise SystemExit("no examples from: " + "; ".join(empty))
    rows, duplicates = dedupe(rows)
    after_dedupe = Counter(row["source"] for row in rows)
    caps = {"planner": args.planner_cap, "battle": args.battle_cap,
            "executor": args.executor_cap}
    by_source = defaultdict(list)
    for row in rows:
        by_source[row["source"]].append(row)
    capped, capped_counts = [], {}
    for source in SOURCE_ORDER:
        pool = sorted(by_source.get(source, []),
                      key=lambda r: (r["origin"], r["seed"], r["step"]))
        chosen = evenly(pool, caps[source])
        capped_counts[source] = (len(pool), len(chosen))
        capped += chosen
    rows = capped
    rows, goto = cap_goto(rows, args.executor_max_goto_share)
    rows, fight1 = cap_fight1(rows, args.battle_max_fight1_share)

    for row in rows:
        row["split"] = ("val" if is_val(row["source"], row["seed"],
                                       args.val_pct) else "train")
    rows, battle_val = battle_val_min(rows, args.battle_val_min)
    rows, rare = planner_rare_upsample(rows, args.planner_rare_upsample,
                                       args.planner_rare_below,
                                       args.planner_rare_cap)
    random.Random(args.shuffle_seed).shuffle(rows)
    train = [row for row in rows if row["split"] == "train"]
    val = [row for row in rows if row["split"] == "val"]

    args.out.mkdir(parents=True, exist_ok=True)
    for name, split in (("train", train), ("val", val)):
        with (args.out / f"{name}.jsonl").open("w") as handle:
            for row in split:
                handle.write(json.dumps({"messages": [
                    {"role": "user", "content": row["prompt"]},
                    {"role": "assistant", "content": row["reply"]}]}) + "\n")
    with (args.out / "meta.jsonl").open("w") as handle:
        for split_name, split in (("train", train), ("val", val)):
            for index, row in enumerate(split):
                handle.write(json.dumps({
                    "split": split_name, "index": index,
                    "source": row["source"], "origin": row["origin"],
                    "seed": row["seed"], "id": row["id"],
                    "step": row["step"], "situation": row["situation"],
                    "label_kind": row["label_kind"],
                    **row["extra"]}) + "\n")

    tokens = {}
    if not args.no_tokens:
        tokenizer, encode = load_tokenizer(args.tokenizer, args.hf_home,
                                           args.thinking)
        tokens["all"] = token_report(rows, encode, tokenizer)
        for source in SOURCE_ORDER:
            part = [row for row in rows if row["source"] == source]
            if part:
                tokens[source] = token_report(part, encode, tokenizer)

    lines = [f"SFT mix: {args.out}", ""]
    lines.append("sources:")
    for source, live in origins:
        lines.append(f"  {source:8} {live}")
    lines += [
        f"  planner set {args.planner_set}, battle set {args.battle_set}, "
        f"val {args.val_pct}%",
        "",
        f"{'source':9} {'exported':>8} {'deduped':>8} {'capped':>8} "
        f"{'train':>7} {'val':>4} {'share':>6}",
    ]
    total = max(1, len(rows))
    for source in SOURCE_ORDER:
        share = sum(row["source"] == source for row in rows) / total
        in_source = [row for row in rows if row["source"] == source]
        train_count = sum(row["split"] == "train" for row in in_source)
        val_count = sum(row["split"] == "val" for row in in_source)
        lines.append(
            f"{source:9} {available[source]:8} {after_dedupe[source]:8} "
            f"{capped_counts[source][1]:8} {train_count:7} {val_count:4} "
            f"{share:6.1%}")
    lines += [f"{'total':9} {sum(available.values()):8} {len(rows):8} "
              f"{len(rows):8} {len(train):7} {len(val):4} {1.0:6.1%}", ""]
    lines += [f"battle labels dropped (spike/battle_label_drops.json, "
              f"lose >= 10 honest win-rate points): {len(label_drops)}", ""]
    if duplicates:
        lines.append("dropped exact duplicates:")
        lines += [f"  {key}: {count}" for key, count in
                  sorted(duplicates.items())]
        lines.append("")
    lines.append(
        f"seeds: {len({(r['source'], r['seed']) for r in rows})} distinct, "
        f"train {len({(r['source'], r['seed']) for r in train})}, "
        f"val {len({(r['source'], r['seed']) for r in val})}")
    if goto["cap"] is not None:
        share = goto["after"] / max(1, goto["total"])
        lines.append(f"executor go_to cap {goto['cap']:.0%}: "
                     f"{goto['before']} go_to -> {goto['after']} "
                     f"({share:.1%} of {goto['total']} executor rows)")
    if fight1:
        lines.append(f"battle fight:1 cap {fight1['cap']:.0%}: "
                     f"{fight1['before']} -> {fight1['after']} fight:1 "
                     f"({fight1['after'] / max(1, fight1['total']):.1%} of "
                     f"{fight1['total']} battle rows)")
    if battle_val:
        lines.append(f"battle val min {battle_val['min']}: "
                     f"{battle_val['before']} -> {battle_val['after']} rows "
                     f"({battle_val['battles']} battles moved)")
    if rare:
        lines.append(f"planner rare upsample x{rare['multiplier']} "
                     f"(below {rare['below']}, cap {rare['cap']}): "
                     f"{rare['added']} rows added; before {rare['before']} "
                     f"after {rare['after']}")
    lines.append("")
    for source in SOURCE_ORDER:
        part = [row for row in rows if row["source"] == source]
        if not part:
            continue
        kinds = dict(Counter(row["label_kind"] for row in part).most_common())
        situations = dict(Counter(row["situation"] for row in part)
                          .most_common(12))
        lines.append(f"{source} label kinds: {kinds}")
        lines.append(f"{source} situations: {situations}")
        if source == "battle":
            for split_name in ("train", "val"):
                actions = Counter(
                    row["extra"].get("action") or "none" for row in part
                    if row["split"] == split_name)
                n = sum(actions.values())
                lines.append(
                    f"battle actions ({split_name}, {n}): "
                    + ", ".join(f"{a} {c} ({c / max(1, n):.1%})"
                                for a, c in actions.most_common()))
    lines.append("")
    if tokens:
        lines.append(f"tokens ({args.tokenizer}, chat template, thinking "
                     f"{'on' if args.thinking else 'off'}):")
        for key, stats in tokens.items():
            lines.append(f" {key} ({stats['examples']} examples):")
            for field in ("prompt", "reply", "total"):
                lines.append(line(field, stats[field]))
            over = stats["over_limit"]
            lines.append(f"  over {CONTEXT_LIMIT}: {len(over)}"
                         + ("" if not over else " e.g. " + ", ".join(
                             f"{r['source']} seed {r['seed']} "
                             f"{r['id']} step {r['step']}" for r in over[:5])))
    else:
        lines.append("tokens: skipped (--no-tokens)")
    report = "\n".join(lines) + "\n"
    (args.out / "report.txt").write_text(report)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
