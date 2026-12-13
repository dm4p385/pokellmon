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

Mix v5 options (all off by default, so a v4 build command reproduces v4):

- ``--battle-strategic-gap`` (default 20): tag each battle row strategic when
  the solver label beats fight:1 by at least this many win-rate points (the
  rule in scratch/battle_audit/audit.py, from each decision's solver scores).
- ``--battle-strategic-min-share 0.35``: drop non-strategic battle rows (plain
  fight:1 first) until strategic rows are at least that share of battle rows.
- ``--battle-bucket-min "item=8,run=4,partial-0-pp=8"``: top up scarce battle
  buckets from the pre-cap pool (the battle count may exceed its cap by the
  shortfall; the report says by how much).
- ``--planner-hp-upsample 2 --planner-hp-max-repeat 4``: copy low-HP planner
  train rows (HP band or a recorded ``low_hp`` flag, ``--planner-low-hp`` 25%)
  so each appears up to that many times in total, never more than the cap.
- ``--val-min-strategic N`` / ``--val-min-low-hp N``: move whole battles or
  worlds to val until it holds N rows of that slice (the meta row gets
  ``slice``: strategic | low_hp).
- ``--loss-per-row --source-weights battle=2``: also report each source's and
  each slice's share of the loss signal, with the trainer's arithmetic.
- ``--allow-mixed-switches``: override the refusal to mix rows rendered with
  different prompt switches (facts_not_verdicts, show_status, show_move_types,
  field_items). Settings are read per row from meta (``switches``/``settings``
  dict, a comma string, or the four names flat) or from a folder
  ``settings.json``; a row with none recorded counts as all off.

The new folders are plain sources: ``--planner-dir states/sft/planner_subq_heal``
(and ``planner_subq_v4_sw``), ``--battle-extra-dir states/sft/battle_solver_v5``,
``--executor-dir states/sft/executor_subq_v4_sw``.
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

from sft_mix_stats import (  # noqa: E402
    SWITCH_KEYS, active_hp_pct, any_switch_on, battle_buckets, hp_band,
    low_hp, parse_minimums, parse_weights, settings_key,
    settings_label, shares, signal_totals, strategic_gap, switch_settings)

CONTEXT_LIMIT = 8192
SOURCE_ORDER = ("planner", "battle", "executor")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.strip()]


# -- recorded prompt switches ----------------------------------------------

def folder_settings(live: Path) -> dict:
    """A data folder's settings.json, or {} when it has none."""
    path = live / "settings.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except ValueError:
        print(f"warning: unreadable settings in {path}; treating it as off")
        return {}


def recorded_settings(live: Path, meta: dict | None) -> dict[str, bool]:
    """The four switches a row was rendered with: the folder's settings plus
    the row's own record (either can be missing; missing is off)."""
    base = switch_settings(folder_settings(live))
    own = switch_settings(meta)
    return {key: base[key] or own[key] for key in SWITCH_KEYS}


def settings_extra(live: Path, meta: dict | None) -> dict:
    """The meta field to carry a row's switch settings, only when any is on
    (an all-off row stays exactly as v4 wrote it)."""
    settings = recorded_settings(live, meta)
    return {"switches": settings} if any_switch_on(settings) else {}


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


def planner_examples(live: Path, work: Path, setname: str,
                     low_hp_below: float = 25.0) -> list[dict]:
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
        pct = active_hp_pct(prompt)
        out.append(example(
            "planner", live.name, m["seed"], f"world:{m['seed']}", m["step"],
            m["trigger"], label_kind({"label": m["label"], "prompt": prompt}),
            prompt, reply,
            {"credited": m.get("credited"), "map": m.get("map"),
             "label": m.get("label"),
             "low_hp": low_hp(prompt, m, low_hp_below),
             "hp_pct": None if pct is None else round(pct, 1),
             "hp_band": hp_band(pct),
             **settings_extra(live, m)}))
    print(f"{live.name}: {stalls} battle-stall planner rows dropped")
    return out


def battle_chosen(live: Path, work: Path, chosen: list[dict],
                  label: str, strategic_gap_min: float = 20.0,
                  low_hp_below: float = 25.0) -> list[dict]:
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
        action = m.get("action") or ""
        gap = strategic_gap(action, m.get("scores") or {})
        pct = active_hp_pct(prompt)
        out.append(example(
            "battle", live.name, m["seed"], f"battle:{m['seed']}", m["index"],
            m["situation"], action.split(":")[0] or "none",
            prompt, reply,
            {"action": m.get("action"), "trainer": m.get("trainer"),
             "informative": m.get("informative"),
             "bucket": m.get("bucket"),
             "strategic": None if gap is None else gap >= strategic_gap_min,
             "strategic_gap": None if gap is None else round(gap, 1),
             "hp_pct": None if pct is None else round(pct, 1),
             "hp_band": hp_band(pct),
             **settings_extra(live, m)}))
    return out


def battle_examples(live: Path, work: Path, setname: str,
                    strategic_gap_min: float = 20.0,
                    low_hp_below: float = 25.0) -> list[dict]:
    """The chosen battle set (see battle_chosen)."""
    names = {"strategic": "train_strategic.jsonl",
             "informative": "train.jsonl", "all": "train_all.jsonl"}
    return battle_chosen(live, work, read_jsonl(work / names[setname]),
                         names[setname], strategic_gap_min, low_hp_below)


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
                          honest: dict, strategic_gap_min: float = 20.0,
                          low_hp_below: float = 25.0) -> list[dict]:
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
        out += battle_chosen(live, work, chosen, "train_all minus strategic",
                             strategic_gap_min, low_hp_below)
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
        out += battle_chosen(hard_live, hard_work, chosen, "hard honest",
                             strategic_gap_min, low_hp_below)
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
             "reason": m.get("reason"),
             **settings_extra(live, m)}))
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


def bucket_members(row: dict, below: float = 25.0) -> set[str]:
    return battle_buckets(row["extra"], row["prompt"],
                          row["extra"].get("action"), below)


def battle_bucket_min(rows: list[dict], pool: list[dict],
                      minimums: dict[str, int],
                      below: float = 25.0) -> tuple[list[dict], dict]:
    """Top up battle buckets below their minimum from the pre-cap pool.

    Rows are added, never removed, so the battle count can end above its cap
    by the shortfall (reported). The pool is the source's full list before the
    per-source cap, the same row objects.
    """
    if not minimums:
        return rows, {}
    battle = [row for row in rows if row["source"] == "battle"]
    chosen = {id(row) for row in battle}
    before = {name: sum(name in bucket_members(row, below) for row in battle)
              for name in minimums}
    added: dict[str, int] = {}
    extra = []
    for name, minimum in minimums.items():
        have = sum(name in bucket_members(row, below) for row in battle + extra)
        need = minimum - have
        if need <= 0:
            continue
        candidates = [row for row in pool if id(row) not in chosen
                      and name in bucket_members(row, below)]
        picked = evenly(candidates, need)
        for row in picked:
            chosen.add(id(row))
        extra += picked
        added[name] = len(picked)
    if extra:
        rows = rows + extra
    after = {name: sum(name in bucket_members(row, below)
                       for row in battle + extra) for name in minimums}
    return rows, {"before": before, "after": after, "added": added,
                  "short": {name: max(0, minimum - after[name])
                            for name, minimum in minimums.items()},
                  "min": minimums, "over_cap": len(extra)}


def cap_strategic_share(rows: list[dict], share: float | None,
                        minimums: dict[str, int] | None = None,
                        below: float = 25.0) -> tuple[list[dict], dict]:
    """Drop non-strategic battle rows until strategic rows are at least
    ``share`` of the battle rows.

    Every action loses the same fraction of its non-strategic rows, so the
    cut keeps their action mix (``--battle-max-fight1-share`` already caps
    fight:1; cutting it first would remove every fight:1 label). Rows that
    fill a ``--battle-bucket-min`` bucket are dropped only when nothing else
    is left. Row spread is kept: each action group is cut by an even draw,
    not from the front.
    """
    if share is None or share <= 0:
        return rows, {}
    battle = [row for row in rows if row["source"] == "battle"]
    strategic = [row for row in battle if row["extra"].get("strategic")]
    others = [row for row in battle if not row["extra"].get("strategic")]
    if not strategic or len(strategic) / max(1, len(battle)) >= share:
        return rows, {"strategic": len(strategic), "battle": len(battle),
                      "target": share, "dropped": 0}

    def protected(row: dict) -> bool:
        return bool(minimums) and bool(set(minimums) & bucket_members(row, below))

    keep_others = int(len(strategic) * (1 - share) / share)
    need = len(others) - keep_others
    dropped: list[dict] = []
    for tier in (False, True):
        pool = [row for row in others if protected(row) == tier]
        take = min(need - len(dropped), len(pool))
        if take <= 0:
            continue
        by_action: dict[str, list[dict]] = {}
        for row in pool:
            by_action.setdefault(row["extra"].get("action") or "", []).append(row)
        # Largest-remainder shares of ``take``, so the counts add up exactly.
        exact = {action: take * len(group) / len(pool)
                 for action, group in by_action.items()}
        counts = {action: int(value) for action, value in exact.items()}
        for action in sorted(exact, key=lambda a: (counts[a] - exact[a], a))[
                :take - sum(counts.values())]:
            counts[action] += 1
        for action, group in sorted(by_action.items()):
            kept = {id(row) for row in evenly(group, len(group) - counts[action])}
            dropped += [row for row in group if id(row) not in kept]
    drop_ids = {id(row) for row in dropped}
    rows = [row for row in rows if id(row) not in drop_ids]
    return rows, {"strategic": len(strategic),
                  "battle": len(battle) - len(dropped),
                  "target": share, "dropped": len(dropped)}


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


def planner_hp_upsample(rows: list[dict], copies: int, max_repeat: int,
                        below: float = 25.0) -> tuple[list[dict], dict]:
    """Copy low-HP planner TRAIN rows so each appears ``copies`` times in
    total, never more than ``max_repeat``. Val is never touched.

    Low HP is the row's recorded ``low_hp`` flag or its HP band at or under
    ``below`` percent. The report groups the added copies by HP band.
    """
    if copies <= 1:
        return rows, {}
    total = min(copies, max_repeat)
    low = [row for row in rows
           if row["source"] == "planner" and row["split"] == "train"
           and low_hp(row["prompt"], row["extra"], below)]
    extra = []
    bands: Counter = Counter()
    for row in low:
        for _ in range(total - 1):
            extra.append(dict(row))
        bands[row["extra"].get("hp_band") or "?"] += total - 1
    return rows + extra, {"rows": len(low), "added": len(extra),
                          "copies": total, "max_repeat": max_repeat,
                          "bands": dict(bands)}


def assign_slices(rows: list[dict]) -> None:
    """Tag the two slices the val minimums and the loss report measure:
    ``strategic`` battle rows and ``low_hp`` planner rows (one per row)."""
    for row in rows:
        row["slice"] = None
        if row["source"] == "battle" and row["extra"].get("strategic"):
            row["slice"] = "strategic"
        elif row["source"] == "planner" and row["extra"].get("low_hp"):
            row["slice"] = "low_hp"


def val_slice_min(rows: list[dict], name: str, minimum: int | None,
                  prefix: str) -> tuple[list[dict], dict]:
    """Move whole (source, seed) groups to val until val holds ``minimum``
    rows of slice ``name``. Seeds are picked by a stable hash, so the choice
    does not move between builds and no seed is ever in both splits."""
    if not minimum:
        return rows, {}
    val = [row for row in rows
           if row["split"] == "val" and row.get("slice") == name]
    before = len(val)
    moved = []
    if before < minimum:
        seeds = sorted({(row["source"], row["seed"]) for row in rows
                        if row["split"] == "train" and row.get("slice") == name},
                       key=lambda pair: hashlib.sha256(
                           f"{prefix}:{pair[0]}:{pair[1]}".encode()).hexdigest())
        for source, seed in seeds:
            if len(val) >= minimum:
                break
            group = [row for row in rows if row["source"] == source
                     and row["seed"] == seed and row["split"] == "train"]
            for row in group:
                row["split"] = "val"
            val += [row for row in group if row.get("slice") == name]
            moved.append((source, seed))
    return rows, {"before": before, "after": len(val), "seeds": len(moved),
                  "min": minimum}


def switch_consistency(rows: list[dict], allow_mixed: bool) -> Counter:
    """Count rows per recorded switch setting; refuse a mixed mix.

    A row without a recorded setting counts as all off. Mixing prompts
    rendered with different switches teaches the model to answer differently
    for the same state, so a build with more than one setting stops unless
    ``--allow-mixed-switches`` is given.
    """
    groups: Counter = Counter()
    for row in rows:
        groups[settings_key(row["extra"].get("switches") or {})] += 1
    if len(groups) > 1 and not allow_mixed:
        detail = "; ".join(
            f"{settings_label(dict(zip(SWITCH_KEYS, key)))}: {count} rows"
            for key, count in groups.most_common())
        raise SystemExit(
            "refusing to mix prompts rendered with different switch "
            f"settings ({detail}). Build each mix from one setting, or pass "
            "--allow-mixed-switches.")
    return groups


def loss_lines(rows: list[dict], weights: dict[str, float], per_row: bool,
               counts: dict[int, dict]) -> list[str]:
    """Loss-signal shares per source and per slice, the trainer's arithmetic.

    Token-mean mode needs the reply token counts (``counts`` keyed by id of
    the row); with --no-tokens only per-row mode can be reported.
    """
    train = [row for row in rows if row["split"] == "train"]
    if not per_row and not counts:
        return ["loss signal: skipped (token mean needs token counts; "
                "use --loss-per-row or drop --no-tokens)"]
    items = []
    for row in rows:
        if row["split"] != "train":
            continue
        count = counts.get(id(row))
        items.append({"source": row["source"], "slice": row.get("slice"),
                      "tokens": count["reply"] if count else 0})
    totals = signal_totals(items, weights, per_row)
    share = shares(totals)
    mode = "per-row mean" if per_row else "token mean"
    weight_text = (", weights " + ", ".join(f"{name}={value:g}"
                                           for name, value in
                                           sorted(weights.items()))
                   if weights else "")
    lines = [f"loss signal ({mode}{weight_text}, {len(train)} train rows):"]
    for source in SOURCE_ORDER:
        if source in share:
            lines.append(f"  {source:9} {share[source]:6.1%}")
    slice_source = {}
    for item in items:
        if item["slice"]:
            slice_source[item["slice"]] = item["source"]
    for name in sorted(slice_source):
        source = slice_source[name]
        of_source = (totals.get(f"slice:{name}", 0.0)
                     / totals.get(source, 1.0))
        lines.append(f"  slice {name:9} {share.get(f'slice:{name}', 0.0):6.1%}"
                     f" of all, {of_source:6.1%} of {source}")
    return lines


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


def token_report(rows: list[dict], counts: dict[int, dict]) -> dict:
    values = [counts[id(row)] for row in rows]
    return {"examples": len(values),
            "prompt": spread([c["prompt"] for c in values]),
            "reply": spread([c["reply"] for c in values]),
            "total": spread([c["total"] for c in values]),
            "over_limit": [row for row, c in zip(rows, values)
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
    parser.add_argument("--battle-strategic-gap", type=float, default=20.0,
                        metavar="PTS",
                        help="a battle row is strategic when its label beats "
                             "fight:1 by this many win-rate points")
    parser.add_argument("--battle-strategic-min-share", type=float, default=None,
                        metavar="SHARE",
                        help="cap non-strategic battle rows (plain fight:1 "
                             "first) so strategic rows are at least SHARE of "
                             "the battle rows")
    parser.add_argument("--battle-bucket-min", default="",
                        metavar="BUCKET=N,...",
                        help="top up scarce battle buckets, e.g. "
                             "item=8,run=4,partial-0-pp=8")
    parser.add_argument("--planner-low-hp", type=float, default=25.0,
                        metavar="PCT",
                        help="HP share at or under which a planner row is "
                             "low HP (unless the row records its own flag)")
    parser.add_argument("--planner-hp-upsample", type=int, default=1,
                        metavar="K",
                        help="copy low-HP planner train rows to K copies in "
                             "total (default 1: off)")
    parser.add_argument("--planner-hp-max-repeat", type=int, default=4,
                        metavar="N",
                        help="never let one row appear more than N times")
    parser.add_argument("--val-min-strategic", type=int, default=None,
                        metavar="N",
                        help="move whole battles to val until it holds N "
                             "strategic battle rows")
    parser.add_argument("--val-min-low-hp", type=int, default=None,
                        metavar="N",
                        help="move whole worlds to val until it holds N "
                             "low-HP planner rows")
    parser.add_argument("--loss-per-row", action="store_true",
                        help="report loss-signal shares the way "
                             "train/sft_lora.py --loss-per-row weights them")
    parser.add_argument("--source-weights", default="",
                        help="comma list like battle=2,planner=1 for the "
                             "loss-share report (same grammar as the trainer)")
    parser.add_argument("--allow-mixed-switches", action="store_true",
                        help="build even when rows were rendered with "
                             "different prompt switches (refused by default)")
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
        rows += planner_examples(live, work, args.planner_set,
                                 args.planner_low_hp)
        origins.append(("planner", live))
    work = scratch / "export" / args.battle_dir.name
    run_export("gen_sft_battle.py", "export-solver", args.battle_dir, work,
               "SFT_BATTLE_SOLVER_DIR", ("scenarios",), args.reuse_export)
    battle = battle_examples(args.battle_dir, work, args.battle_set,
                             args.battle_strategic_gap, args.planner_low_hp)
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
            if "hard-honest" in extra_specs else {},
            args.battle_strategic_gap, args.planner_low_hp)
    for extra_dir in args.battle_extra_dir or []:
        extra_work = scratch / "export" / extra_dir.name
        run_export("gen_sft_battle.py", "export-solver", extra_dir, extra_work,
                   "SFT_BATTLE_SOLVER_DIR", ("scenarios",), args.reuse_export)
        battle += battle_chosen(extra_dir, extra_work,
                                read_jsonl(extra_work / "train_all.jsonl"),
                                "train_all", args.battle_strategic_gap,
                                args.planner_low_hp)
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
    bucket_mins = parse_minimums(args.battle_bucket_min)
    rows, buckets = battle_bucket_min(rows, by_source.get("battle", []),
                                      bucket_mins, args.planner_low_hp)
    rows, strategic_cap = cap_strategic_share(
        rows, args.battle_strategic_min_share, bucket_mins, args.planner_low_hp)

    assign_slices(rows)
    for row in rows:
        row["split"] = ("val" if is_val(row["source"], row["seed"],
                                       args.val_pct) else "train")
    rows, battle_val = battle_val_min(rows, args.battle_val_min)
    rows, val_strategic = val_slice_min(rows, "strategic",
                                        args.val_min_strategic,
                                        "val-strategic")
    rows, val_low = val_slice_min(rows, "low_hp", args.val_min_low_hp,
                                  "val-low-hp")
    rows, rare = planner_rare_upsample(rows, args.planner_rare_upsample,
                                       args.planner_rare_below,
                                       args.planner_rare_cap)
    rows, hp_up = planner_hp_upsample(rows, args.planner_hp_upsample,
                                     args.planner_hp_max_repeat,
                                     args.planner_low_hp)
    switches = switch_consistency(rows, args.allow_mixed_switches)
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
                meta_row = {
                    "split": split_name, "index": index,
                    "source": row["source"], "origin": row["origin"],
                    "seed": row["seed"], "id": row["id"],
                    "step": row["step"], "situation": row["situation"],
                    "label_kind": row["label_kind"],
                    **row["extra"]}
                if row.get("slice"):
                    meta_row["slice"] = row["slice"]
                handle.write(json.dumps(meta_row) + "\n")

    counts: dict[int, dict] = {}
    tokens = {}
    if not args.no_tokens:
        tokenizer, encode = load_tokenizer(args.tokenizer, args.hf_home,
                                           args.thinking)
        counts = {id(row): token_counts(row, encode, tokenizer)
                  for row in rows}
        tokens["all"] = token_report(rows, counts)
        for source in SOURCE_ORDER:
            part = [row for row in rows if row["source"] == source]
            if part:
                tokens[source] = token_report(part, counts)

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
    if buckets:
        lines.append(
            f"battle bucket minimums {buckets['min']}: "
            + ", ".join(f"{name} {buckets['before'][name]} -> "
                        f"{buckets['after'][name]}" for name in buckets["min"])
            + (f"; short {buckets['short']}" if any(buckets["short"].values())
               else "")
            + f"; {buckets['over_cap']} rows added above the battle cap")
    if strategic_cap:
        lines.append(
            f"battle strategic min share {strategic_cap['target']:.0%}: "
            f"{strategic_cap['strategic']} strategic of "
            f"{strategic_cap['battle']} rows "
            f"({strategic_cap['strategic'] / max(1, strategic_cap['battle']):.1%}), "
            f"{strategic_cap['dropped']} non-strategic dropped")
    if battle_val:
        lines.append(f"battle val min {battle_val['min']}: "
                     f"{battle_val['before']} -> {battle_val['after']} rows "
                     f"({battle_val['battles']} battles moved)")
    if val_strategic:
        lines.append(f"val strategic min {val_strategic['min']}: "
                     f"{val_strategic['before']} -> {val_strategic['after']} "
                     f"rows ({val_strategic['seeds']} battles moved)")
    if val_low:
        lines.append(f"val low-HP planner min {val_low['min']}: "
                     f"{val_low['before']} -> {val_low['after']} rows "
                     f"({val_low['seeds']} worlds moved)")
    if rare:
        lines.append(f"planner rare upsample x{rare['multiplier']} "
                     f"(below {rare['below']}, cap {rare['cap']}): "
                     f"{rare['added']} rows added; before {rare['before']} "
                     f"after {rare['after']}")
    if hp_up:
        lines.append(f"planner low-HP upsample x{hp_up['copies']} "
                     f"(max repeat {hp_up['max_repeat']}): {hp_up['added']} "
                     f"rows added over {hp_up['rows']} low-HP rows; by band "
                     f"{hp_up['bands']}")
    lines.append("prompt switches: " + "; ".join(
        f"{settings_label(dict(zip(SWITCH_KEYS, key)))}: {count} rows"
        for key, count in switches.most_common()))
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
            members = Counter(name for row in part
                              for name in bucket_members(row,
                                                         args.planner_low_hp))
            strategic = [row for row in part if row["extra"].get("strategic")]
            lines.append(f"battle buckets (rows may be in several): "
                         f"{dict(members.most_common())}")
            lines.append(
                f"battle strategic (gap >= {args.battle_strategic_gap:g} pts): "
                f"{len(strategic)}/{len(part)} "
                f"({len(strategic) / max(1, len(part)):.1%}); train "
                f"{sum(row['split'] == 'train' for row in strategic)}, val "
                f"{sum(row['split'] == 'val' for row in strategic)}")
            for split_name in ("train", "val"):
                actions = Counter(
                    row["extra"].get("action") or "none" for row in part
                    if row["split"] == split_name)
                n = sum(actions.values())
                lines.append(
                    f"battle actions ({split_name}, {n}): "
                    + ", ".join(f"{a} {c} ({c / max(1, n):.1%})"
                                for a, c in actions.most_common()))
        if source == "planner":
            bands = Counter(row["extra"].get("hp_band") or "?"
                            for row in part)
            low = [row for row in part if row["extra"].get("low_hp")]
            lines.append(f"planner HP bands: {dict(bands.most_common())}")
            lines.append(
                f"planner low HP (<= {args.planner_low_hp:g}% or a recorded "
                f"flag): {len(low)}/{len(part)} "
                f"({len(low) / max(1, len(part)):.1%}); train "
                f"{sum(row['split'] == 'train' for row in low)}, val "
                f"{sum(row['split'] == 'val' for row in low)}")
    lines.append("")
    for name in ("strategic", "low_hp"):
        n = sum(1 for row in val if row.get("slice") == name)
        lines.append(f"val slice {name}: {n} rows")
    lines.append("")
    lines += loss_lines(rows, parse_weights(args.source_weights),
                        args.loss_per_row, counts)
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
