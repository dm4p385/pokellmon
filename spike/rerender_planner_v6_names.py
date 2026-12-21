#!/usr/bin/env python3
"""Re-render the v6 planner rows with NPC names ON, in two arms.

    .venv/bin/python spike/rerender_planner_v6_names.py [--workers 6] \
        [--verify 20] [--only old|new]

Inputs (never modified):
- states/sft/planner_decode_v6/rows.jsonl (2,087 decorated planner rows) and
  their source worlds states/sft/planner_subq_{v4_sw,heal}/worlds/<seed>.jsonl;
- states/sft/planner_decode_new_v6/rows.jsonl (406 quest-chain rows) and
  states/sft/planner_decode_new_v6/worlds/<seed>.jsonl.

Outputs:
- states/sft/planner_decode_v6_names/
- states/sft/planner_decode_new_v6_names/
Each has rows.jsonl (every original field + prompt_v6a, prompt_v6b,
reply_v6a, reply_v6b, names_shown, history_decode_lines_v6b), dropped.jsonl,
report.json, report.txt; the decorated folder also gets audit_sample.jsonl.

Variants per row:
- v6b: history quotes decode lines (replay with the decorated reply at every
  decorated decision, recorded replies elsewhere), all v5 switches + names ON.
- v6a: no decode lines anywhere (replay with the original reply; for the new
  rows their planner_reply without the decode line), all v5 switches + names
  ON; reply_v6a is that original reply without a decode line.

Replay safety (same as planner_replay_check): a decision is only kept with a
prompt from a state reproducing the recorded step/map/position/quest
progress; at the first mismatch that decision and the rest of its world are
dropped. A row whose reply no longer fits the new prompt (label/target/marker
absent or person called done) is dropped. Seeds of low-HP worlds get their
recorded injections reproduced, dropped decisions are filled from the parent
world stream, and heal seed 6010's missing first decision is reconstructed
from its next recorded prompt.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import sys
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPIKE = Path(__file__).resolve().parent
for _path in (str(SPIKE), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import gen_planner_decode_rows as gpdr  # noqa: E402
import planner_key_audit as audit  # noqa: E402
import planner_replay_check as prc  # noqa: E402
import planner_worlds as pw  # noqa: E402
from pokellmon.output import SAID_MAX  # noqa: E402
from pokellmon.sim.game import SimGame  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import ScriptedExecutor, SimRunner  # noqa: E402
from pokellmon.sim.worldgen import (generate_world, register,  # noqa: E402
                                    unregister)

SFT = ROOT / "states" / "sft"
OLD_ROWS = SFT / "planner_decode_v6" / "rows.jsonl"
NEW_ROWS = SFT / "planner_decode_new_v6" / "rows.jsonl"
OLD_OUT = SFT / "planner_decode_v6_names"
NEW_OUT = SFT / "planner_decode_new_v6_names"
OLD_WORLDS = {
    "planner_subq_v4_sw": SFT / "planner_subq_v4_sw" / "worlds",
    "planner_subq_heal": SFT / "planner_subq_heal" / "worlds",
}
NEW_WORLDS = SFT / "planner_decode_new_v6" / "worlds"
SWITCHES = {"target_fixes": True, "facts_not_verdicts": True,
            "show_status": True, "show_move_types": True,
            "field_items": True, "npc_names": True}
AIMED_RE = re.compile(r'You aimed to: "(.*?)"\. Since then:')


class Captured(Exception):
    pass


class CapturePlanner(ScriptedExecutor):
    def __init__(self) -> None:
        super().__init__("")
        self.captured_prompt = ""
        self.captured_names = 0

    def plan(self, obs):
        self.captured_prompt = (self.planner_prompt
                                or obs.render_planner("start").text)
        self.captured_names = int(getattr(self, "planner_names_shown",
                                          obs.names_shown) or 0)
        raise Captured(obs)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.strip()]


def strip_decode_lines(text: str) -> str:
    lines = [line for line in str(text or "").splitlines()
             if not line.strip().lower().startswith("decode:")]
    out = "\n".join(lines).strip()
    # A teacher note may mention the word "decode:"; v6a must not carry
    # that substring anywhere (same replacement the old arm-a stripping did).
    return re.sub(r"(?i)decode:\s*", "plan: ", out)


def prompt_section(prompt: str, name: str) -> str:
    marker = f"== {name} =="
    if marker not in prompt:
        return ""
    part = prompt.split(marker, 1)[1]
    return re.split(r"\n== [A-Z][A-Z _-]* ==", part, maxsplit=1)[0]


def history_decode_lines(prompt: str) -> int:
    section = prompt_section(prompt, "YOUR LAST PLANS")
    return sum(1 for line in section.splitlines()
               if "decode:" in line.lower())


def nondecode_aimed_lines(prompt: str) -> list[tuple[int | None, str]]:
    section = prompt_section(prompt, "YOUR LAST PLANS")
    out = []
    for line in section.splitlines():
        step_match = re.match(r"^\[step (\d+),", line)
        step = int(step_match.group(1)) if step_match else None
        for match in AIMED_RE.finditer(line):
            said = match.group(1)
            if not said.strip().lower().startswith("decode:"):
                out.append((step, said))
    return out


def thread_steps(prompt: str) -> list[int]:
    section = prompt_section(prompt, "YOUR LAST PLANS")
    return [int(match.group(1)) for match in
            re.finditer(r"^\[step (\d+),", section, re.M)]


def fresh_prompt_at_stem(seed: int, stem: Path, world_row: dict,
                         config) -> tuple[str, int]:
    world = generate_world(
        seed, battle_gates=bool(world_row["battle_gates"]),
        first_stage_starter=world_row.get("first_stage_starter", False),
        worldgen_version=world_row.get("worldgen_version", 1))
    register(world)
    try:
        game = SimGame(world, Rng(world.seed))
        policy = CapturePlanner()
        sim = SimRunner(game, policy=policy, config=config)
        sim.harness.load_memory(stem)
        try:
            sim.harness._step_once()
        except Captured:
            pass
        return policy.captured_prompt, policy.captured_names
    finally:
        unregister(world)


def replay_variant(seed: int, world_row: dict, timeline: list[dict],
                   variant: str, decorated: dict[int, dict], origin: str,
                   source_kind: str, verify_steps: set[int],
                   history_decorations: dict[int, dict] | None = None) -> dict:
    """One variant replay of one world. Returns captured prompts/names and
    keep/drop info for every decorated row of the world."""
    modified = []
    for decision in timeline:
        record = dict(decision)
        step = int(record["step"])
        row = decorated.get(step)
        if variant == "v6a":
            if source_kind == "new":
                record["raw"] = strip_decode_lines(record.get("raw", ""))
                if record.get("repair_raw"):
                    record["repair_raw"] = strip_decode_lines(
                        record["repair_raw"])
            else:
                record["raw"] = (
                    row.get("original_reply")
                    if row is not None and row.get("original_reply")
                    else record.get("raw", ""))
        else:
            if row is not None and row.get("reply"):
                record["raw"] = row["reply"]
            elif (history_decorations
                  and step in history_decorations):
                hist = history_decorations[step]
                # History-only decode: action fixed, accepted recorded reply
                # unchanged after the decode line.
                record["raw"] = (hist["decode"] + "\n"
                                 + hist["recorded_reply"])
                record["repair_raw"] = ""
                record["valid_first"] = True
                record["final_rejected"] = ""
        modified.append(record)
    config = pw.config_from_world(world_row, npc_names=True)
    hook = pw.heal_step_hook() if pw.has_heal_injection(timeline) else None
    replay = audit.Replay(
        seed, {"world": world_row, "decisions": modified},
        run_config=config, step_pre_hook=hook,
        save_decision_stems=bool(verify_steps),
        save_stem_steps=verify_steps if verify_steps else None)
    prompts, names, states = pw.collect_capture(replay, audit)
    diverged = {"index": None, "reason": ""}
    inner_enter = replay.decision_entered

    def guarded_enter(policy):
        inner_enter(policy)
        index = policy.index
        if index >= len(modified):
            return
        expected = pw.expected_state(modified[index])
        actual = states.get(index, {})
        if not pw.state_matches(actual, expected):
            diverged["index"] = index
            diverged["reason"] = (
                f"expected {expected} got {actual}")
            raise StopIteration

    replay.decision_entered = guarded_enter
    error = ""
    try:
        try:
            replay.run()
        except Exception as exc:  # noqa: BLE001 - reported per world
            error = f"{type(exc).__name__}: {exc}"
        step_to_index = {int(row["step"]): index
                         for index, row in enumerate(modified)}
        results: dict[int, dict] = {}
        for step, row in decorated.items():
            index = step_to_index.get(step)
            entry = {"kept": False, "reason": "", "prompt": "",
                     "names_shown": 0, "reply": ""}
            if index is None:
                entry["reason"] = "not_in_timeline"
            elif diverged["index"] is not None and index >= diverged["index"]:
                entry["reason"] = "state_not_reproduced"
            elif index not in prompts:
                entry["reason"] = "not_reached"
            else:
                prompt = prompts[index]
                reply = modified[index].get("raw", "")
                unfit = prc.reply_fit(reply, prompt)
                if unfit:
                    entry["reason"] = "reply:" + "; ".join(unfit)
                else:
                    entry["kept"] = True
                    entry["prompt"] = prompt
                    entry["names_shown"] = names.get(index, 0)
                    entry["reply"] = reply
            results[step] = entry
        # Fresh-sim re-render checks for sampled kept decisions.
        verify_checked = verify_mismatch = 0
        verify_checked_steps = []
        verify_details = []
        if verify_steps:
            from pokellmon.sim.worldgen import unregister as _unreg
            if getattr(replay, "registered", False):
                _unreg(replay.world)
                replay.registered = False
            stems = {int(modified[item["index"]]["step"]): item["stem"]
                     for item in replay.decision_stems
                     if item.get("stem") and item["index"] < len(modified)}
            for step in sorted(verify_steps):
                if step not in stems or not results.get(step, {}).get("kept"):
                    continue
                try:
                    fresh, fresh_names = fresh_prompt_at_stem(
                        seed, stems[step], world_row, config)
                except Exception as exc:  # noqa: BLE001
                    fresh, fresh_names = (
                        f"error: {type(exc).__name__}: {exc}", -1)
                verify_checked += 1
                verify_checked_steps.append(step)
                if (fresh != results[step]["prompt"]
                        or fresh_names != results[step]["names_shown"]):
                    verify_mismatch += 1
                    if len(verify_details) < 3:
                        verify_details.append({
                            "seed": seed, "step": step,
                            "fresh_names": fresh_names,
                            "stored_names": results[step]["names_shown"],
                            "prompt_equal": fresh == results[step]["prompt"]})
        return {"variant": variant, "seed": seed, "results": results,
                "dropped": {"state": bool(diverged["index"] is not None)},
                "diverged_index": diverged["index"],
                "diverged_reason": diverged["reason"],
                "stop": replay.stop, "error": error,
                "overran": bool(getattr(replay, "overran", False)),
                "verify_checked": verify_checked,
                "verify_checked_steps": verify_checked_steps,
                "verify_mismatch": verify_mismatch,
                "verify_details": verify_details,
                "timeline_len": len(modified),
                "decorated_steps": sorted(decorated)}
    finally:
        replay.cleanup()


def prepare_world(origin: str, seed: int, source_kind: str,
                  rows: list[dict]) -> tuple[dict, list[dict]]:
    folder = (NEW_WORLDS if source_kind == "new"
              else OLD_WORLDS[origin])
    world_row, stored = pw.split_world(folder / f"{seed}.jsonl")
    pw.set_world_switches(world_row, npc_names=True)
    config = pw.config_from_world(world_row, npc_names=True)
    timeline = pw.full_timeline(folder, seed, world_row, stored, config)
    return world_row, timeline


def rerender_world_job(payload: dict) -> dict:
    origin = payload["origin"]
    seed = payload["seed"]
    source_kind = payload["source_kind"]
    rows = payload["rows"]
    verify_steps = set(payload.get("verify_steps") or [])
    history_decorations = {
        int(key): value for key, value in
        (payload.get("history_decorations") or {}).items()}
    try:
        world_row, timeline = prepare_world(origin, seed, source_kind, rows)
        decorated = {int(row["step"]): row for row in rows}
        out = {"origin": origin, "seed": seed, "source_kind": source_kind,
               "variants": {}, "error": ""}
        for variant in ("v6a", "v6b"):
            res = replay_variant(
                seed, world_row, timeline, variant, decorated, origin,
                source_kind, verify_steps,
                history_decorations if variant == "v6b" else None)
            out["variants"][variant] = res
        return out
    except Exception as exc:  # noqa: BLE001 - one world's bug, reported
        return {"origin": origin, "seed": seed, "source_kind": source_kind,
                "variants": {}, "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc()[-1200:]}


def evenly(items: list, count: int) -> list:
    if count <= 0:
        return []
    if len(items) <= count:
        return list(items)
    return [items[int((i + 0.5) * len(items) / count)]
            for i in range(count)]


def process_folder(rows: list[dict], source_kind: str, out_dir: Path,
                   workers: int, verify: int, label: str,
                   history_decorations: dict | None = None) -> list[dict]:
    by_world: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        origin = (row.get("origin") if source_kind == "old"
                  else "planner_decode_new_v6")
        by_world[(origin, int(row["seed"]))].append(row)
    # Deterministic verify sample: spread over input rows (about half v6a/b
    # each? both variants are checked for every sampled row).
    hist_by_world: dict[tuple[str, int], dict[int, dict]] = defaultdict(dict)
    for (origin, seed, step), record in (history_decorations or {}).items():
        hist_by_world[(origin, int(seed))][int(step)] = record
    payloads = []
    for (origin, seed), world_rows in sorted(by_world.items()):
        payloads.append({
            "origin": origin, "seed": seed, "source_kind": source_kind,
            "rows": world_rows, "verify_steps": [],
            "history_decorations": hist_by_world.get((origin, seed), {})})
    print(f"{label}: {len(rows)} rows in {len(payloads)} worlds; "
          f"workers {workers}", flush=True)
    world_results = {}
    with ProcessPoolExecutor(workers) as pool:
        for done, result in enumerate(pool.map(rerender_world_job, payloads), 1):
            key = (result["origin"], int(result["seed"]))
            world_results[key] = result
            if result.get("error"):
                print(f"  world {key} error: {result['error']}", flush=True)
            elif done % 25 == 0:
                print(f"  {label}: {done}/{len(payloads)} worlds", flush=True)

    # Combine into rows, preserving input order and every original field.
    kept_rows = []
    dropped_rows = []
    variant_kept = {"v6a": 0, "v6b": 0}
    variant_drops = {"v6a": Counter(), "v6b": Counter()}
    both_drops = Counter()
    world_errors = 0
    verify_checked = {"v6a": 0, "v6b": 0}
    verify_mismatch = {"v6a": 0, "v6b": 0}
    verify_details = []
    sample_rows = []
    relabel_stats = Counter()
    for row in rows:
        origin = (row.get("origin") if source_kind == "old"
                  else "planner_decode_new_v6")
        key = (origin, int(row["seed"]))
        wr = world_results.get(key) or {}
        step = int(row["step"])
        if wr.get("error"):
            world_errors += 1
            variant_drops["v6a"][f"world_error"] += 1
            variant_drops["v6b"][f"world_error"] += 1
            both_drops["world_error"] += 1
            dropped_rows.append({"origin": origin, "seed": row["seed"],
                                 "step": step, "reason": "world_error",
                                 "detail": wr.get("error", "")})
            continue
        res_a = wr["variants"]["v6a"]["results"][step]
        res_b = wr["variants"]["v6b"]["results"][step]
        for variant, res in (("v6a", res_a), ("v6b", res_b)):
            if res["kept"]:
                variant_kept[variant] += 1
            else:
                variant_drops[variant][res["reason"]] += 1
        if not (res_a["kept"] and res_b["kept"]):
            reason = ("v6a:" + res_a["reason"] if not res_a["kept"] else "")
            reason += (" " if reason and not res_b["kept"] else "")
            reason += ("v6b:" + res_b["reason"] if not res_b["kept"] else "")
            both_drops[reason] += 1
            dropped_rows.append({
                "origin": origin, "seed": row["seed"], "step": step,
                "relabelled": bool(row.get("relabelled")),
                "v6a": res_a["reason"] or "kept",
                "v6b": res_b["reason"] or "kept"})
            if row.get("relabelled"):
                relabel_stats["dropped"] += 1
            continue
        if row.get("relabelled"):
            relabel_stats["kept"] += 1
        new = dict(row)
        switches = dict(row.get("switches") or {}) \
            if isinstance(row.get("switches"), dict) else {}
        switches.update(SWITCHES)
        new["switches"] = switches
        if isinstance(new.get("meta"), dict):
            meta = dict(new["meta"])
            meta["switches"] = switches
            new["meta"] = meta
        new["prompt_v6a"] = res_a["prompt"]
        new["prompt_v6b"] = res_b["prompt"]
        new["reply_v6a"] = res_a["reply"]
        new["reply_v6b"] = res_b["reply"]
        new["names_shown"] = int(res_b["names_shown"])
        if res_a["names_shown"] != res_b["names_shown"]:
            new["names_shown_v6a"] = int(res_a["names_shown"])
        new["history_decode_lines_v6b"] = history_decode_lines(
            res_b["prompt"])
        kept_rows.append(new)
    for variant in ("v6a", "v6b"):
        for wr in world_results.values():
            if wr.get("error"):
                continue
            verify_checked[variant] += wr["variants"][variant]["verify_checked"]
            verify_mismatch[variant] += wr["variants"][variant]["verify_mismatch"]
            verify_details.extend(wr["variants"][variant]["verify_details"][:1])
    # Fresh-sim verification on kept rows (exact --verify sample, topped up
    # if a sampled decision has no saved step-start state to re-render from).
    if verify and kept_rows:
        kept_unique = []
        seen_verify = set()
        for row in kept_rows:
            origin = (row.get("origin") if source_kind == "old"
                      else "planner_decode_new_v6")
            key = (origin, int(row["seed"]), int(row["step"]))
            if key in seen_verify:
                continue
            seen_verify.add(key)
            kept_unique.append(row)
        selected: list[dict] = []
        selected_keys = set()
        checked_keys = set()

        def add_rows(candidates: list[dict], count: int) -> None:
            for row in candidates:
                if len(selected) >= count:
                    break
                origin = (row.get("origin") if source_kind == "old"
                          else "planner_decode_new_v6")
                key = (origin, int(row["seed"]), int(row["step"]))
                if key in selected_keys:
                    continue
                selected_keys.add(key)
                selected.append(row)

        add_rows(evenly(kept_unique, verify), verify)
        while len(checked_keys) < verify and len(selected_keys) < len(kept_unique):
            verify_groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
            for row in selected:
                origin = (row.get("origin") if source_kind == "old"
                          else "planner_decode_new_v6")
                key = (origin, int(row["seed"]), int(row["step"]))
                if key in checked_keys:
                    continue
                verify_groups[(origin, int(row["seed"]))].append(row)
            if not verify_groups:
                break
            jobs = []
            for (origin, seed), world_rows in sorted(verify_groups.items()):
                jobs.append({
                    "origin": origin, "seed": seed,
                    "source_kind": source_kind,
                    "rows": by_world[(origin, seed)],
                    "verify_steps": sorted({int(r["step"])
                                            for r in world_rows}),
                    "history_decorations": hist_by_world.get(
                        (origin, seed), {})})
            with ProcessPoolExecutor(workers) as pool:
                world_results_verify = list(pool.map(rerender_world_job, jobs))
            for wr in world_results_verify:
                if wr.get("error"):
                    verify_details.append({"error": wr["error"]})
                    continue
                origin = wr["origin"]
                seed = int(wr["seed"])
                for row in verify_groups.get((origin, seed), []):
                    step = int(row["step"])
                    if all(step in wr["variants"][v]["verify_checked_steps"]
                           for v in ("v6a", "v6b")):
                        checked_keys.add((origin, seed, step))
                for variant in ("v6a", "v6b"):
                    verify_checked[variant] += wr["variants"][variant]["verify_checked"]
                    verify_mismatch[variant] += wr["variants"][variant]["verify_mismatch"]
                    verify_details.extend(
                        wr["variants"][variant]["verify_details"][:1])
            if len(checked_keys) >= verify:
                break
            need = verify - len(checked_keys)
            remaining = [row for row in kept_unique
                         if ((row.get("origin") if source_kind == "old"
                              else "planner_decode_new_v6"),
                             int(row["seed"]), int(row["step"]))
                         not in selected_keys]
            if not remaining:
                break
            add_rows(evenly(remaining, need), len(selected) + need)
        sample_rows = selected
    # Report details.
    names_rows = sum(1 for row in kept_rows if row["names_shown"] > 0)
    nondecode_rows = []
    nondecode_on_decorated_step = 0
    for row in kept_rows:
        lines = nondecode_aimed_lines(row["prompt_v6b"])
        if lines:
            origin = (row.get("origin") if source_kind == "old"
                      else "planner_decode_new_v6")
            decorated_steps = {int(r["step"]) for r in
                               by_world.get((origin, int(row["seed"])), [])}
            steps = thread_steps(row["prompt_v6b"])
            for step, _said in lines:
                if step is not None and step in decorated_steps:
                    nondecode_on_decorated_step += 1
            nondecode_rows.append({
                "origin": origin, "seed": row["seed"], "step": row["step"],
                "count": len(lines), "aimed": [said for _, said in lines[:2]],
                "thread_steps": steps})
    undecorated_explained = 0
    for item in nondecode_rows:
        origin = item["origin"]
        decorated_steps = {int(r["step"]) for r in
                           by_world.get((origin, int(item["seed"])), [])}
        if any(step not in decorated_steps for step in item["thread_steps"]):
            undecorated_explained += 1
    relabelled_worlds = {int(r["seed"]) for r in rows if r.get("relabelled")}
    relabel_worlds_in = sum(1 for r in rows if int(r["seed"]) in relabelled_worlds)
    relabel_worlds_kept = sum(1 for r in kept_rows
                              if int(r["seed"]) in relabelled_worlds)
    input_decode_lens = []
    for row in rows:
        line = ((row.get("reply") or "").splitlines() or [""])[0]
        if line.lower().startswith("decode:"):
            input_decode_lens.append(len(line))
    max_decode_input = max(input_decode_lens, default=0)
    max_decode_len = 0
    for row in kept_rows:
        line = (row["reply_v6b"].splitlines() or [""])[0]
        if line.lower().startswith("decode:"):
            max_decode_len = max(max_decode_len, len(line))
    report = {
        "folder": str(out_dir), "source_kind": source_kind,
        "rows_in": len(rows), "worlds": len(payloads),
        "world_errors": world_errors,
        "rows_kept_v6a": variant_kept["v6a"],
        "rows_kept_v6b": variant_kept["v6b"],
        "rows_kept_both": len(kept_rows),
        "rows_dropped_total": len(dropped_rows),
        "drops_v6a": dict(variant_drops["v6a"].most_common()),
        "drops_v6b": dict(variant_drops["v6b"].most_common()),
        "drops_combined": dict(both_drops.most_common()),
        "relabelled": dict(relabel_stats),
        "relabel_worlds": {
            "worlds": len(relabelled_worlds),
            "rows_in": relabel_worlds_in,
            "rows_kept": relabel_worlds_kept,
            "rows_lost": relabel_worlds_in - relabel_worlds_kept},
        "rows_with_name_shown": names_rows,
        "names_shown_sum": sum(r["names_shown"] for r in kept_rows),
        "max_names_shown": max((r["names_shown"] for r in kept_rows),
                               default=0),
        "names_shown_v6a_differs": sum(
            1 for r in kept_rows if r.get("names_shown_v6a") is not None),
        "history_decode_lines_v6b": {
            "rows": sum(1 for r in kept_rows
                        if r["history_decode_lines_v6b"] > 0),
            "sum": sum(r["history_decode_lines_v6b"] for r in kept_rows),
            "max": max((r["history_decode_lines_v6b"] for r in kept_rows),
                       default=0)},
        "history_nondecode_aimed": {
            "rows": len(nondecode_rows),
            "lines": sum(item["count"] for item in nondecode_rows),
            "rows_with_undecorated_thread_step": undecorated_explained,
            "lines_on_decorated_steps": nondecode_on_decorated_step,
            "examples": nondecode_rows[:8]},
        "max_decode_line_len": max_decode_len,
        "max_decode_line_len_input": max_decode_input,
        "said_max": SAID_MAX,
        "verify": {"sampled_rows": len(sample_rows),
                   "checked_v6a": verify_checked["v6a"],
                   "mismatch_v6a": verify_mismatch["v6a"],
                   "checked_v6b": verify_checked["v6b"],
                   "mismatch_v6b": verify_mismatch["v6b"],
                   "details": verify_details[:5]},
        "switches": SWITCHES,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "rows.jsonl").open("w", encoding="utf-8") as handle:
        for row in kept_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out_dir / "dropped.jsonl").open("w", encoding="utf-8") as handle:
        for row in dropped_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    lines = [
        f"v6 planner names re-render: {label} -> {out_dir}",
        f"rows in: {len(rows)}; worlds: {len(payloads)}; "
        f"world errors: {world_errors}",
        f"rows kept per variant: v6a {variant_kept['v6a']}, "
        f"v6b {variant_kept['v6b']}; kept in both (written): {len(kept_rows)}",
        f"rows dropped total: {len(dropped_rows)}",
        f"drops v6a: {dict(variant_drops['v6a'].most_common(10))}",
        f"drops v6b: {dict(variant_drops['v6b'].most_common(10))}",
        f"relabelled rows: {dict(relabel_stats)}; relabel worlds: "
        f"{report['relabel_worlds']}",
        f"rows with >=1 name shown: {names_rows} "
        f"(sum {report['names_shown_sum']}, max {report['max_names_shown']}); "
        f"names count differs v6a/v6b: {report['names_shown_v6a_differs']}",
        f"v6b history decode lines: rows {report['history_decode_lines_v6b']['rows']}, "
        f"sum {report['history_decode_lines_v6b']['sum']}, "
        f"max {report['history_decode_lines_v6b']['max']}",
        f"v6b history non-decode aimed-to lines: "
        f"rows {len(nondecode_rows)}, lines "
        f"{report['history_nondecode_aimed']['lines']} "
        f"(rows with an undecorated earlier thread step: "
        f"{undecorated_explained}; lines on decorated steps: "
        f"{nondecode_on_decorated_step})",
        f"max decode line length: kept {max_decode_len}, input "
        f"{max_decode_input} (SAID_MAX {SAID_MAX})",
        f"fresh-sim verify: sampled rows {len(sample_rows)}; "
        f"v6a checked {verify_checked['v6a']} mismatch {verify_mismatch['v6a']}; "
        f"v6b checked {verify_checked['v6b']} mismatch {verify_mismatch['v6b']}",
        f"switches: {SWITCHES}",
    ]
    (out_dir / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return kept_rows


def unified_changed(old: str, new: str, limit: int = 40) -> str:
    diff = list(difflib.unified_diff(old.splitlines(), new.splitlines(),
                                     lineterm="", n=0))
    changed = [line for line in diff[2:]
               if line.startswith(("@@", "+", "-"))]
    return "\n".join(changed[:limit])


def write_audit_sample(old_kept: list[dict], new_kept: list[dict],
                       out_dir: Path) -> None:
    old_rows = [dict(row, _sample_source="decorated") for row in old_kept]
    new_rows = [dict(row, _sample_source="new") for row in new_kept]
    all_rows = old_rows + new_rows
    chosen: list[dict] = []
    seen = set()

    def take(row: dict) -> None:
        key = (row.get("origin"), row.get("seed"), row.get("step"),
               row.get("_sample_source"))
        if key in seen or len(chosen) >= 30:
            return
        seen.add(key)
        chosen.append(row)

    # 5+ from the new quest-chain rows (prefer rows with a name shown).
    new_named = [r for r in new_rows if r["names_shown"] > 0]
    for row in evenly(new_named or new_rows, 5):
        take(row)
    # 3 relabelled survivors if any.
    relabel = [r for r in old_rows if r.get("relabelled")]
    if len(relabel) < 3:
        relabel = relabel + [r for r in old_rows if not r.get("relabelled")]
    for row in evenly(relabel, 3):
        take(row)
    # At least 12 with a name shown.
    named_old = [r for r in old_rows if r["names_shown"] > 0]
    for row in evenly(named_old, max(0, 12 - sum(
            1 for r in chosen if r["names_shown"] > 0))):
        take(row)
    # Fill the remaining evenly over everything with names first.
    named_all = [r for r in all_rows if r["names_shown"] > 0]
    for pool in (named_all, all_rows):
        need = 30 - len(chosen)
        if need <= 0:
            break
        remaining = [r for r in pool if (r.get("origin"), r.get("seed"),
                                         r.get("step"), r.get("_sample_source"))
                     not in seen]
        for row in evenly(remaining, need):
            take(row)
    out = []
    for row in chosen[:30]:
        old_prompt = row.get("prompt", "")
        item = {
            "sample_source": row["_sample_source"],
            "origin": (row.get("origin")
                       or ("planner_decode_new_v6"
                           if row["_sample_source"] == "new" else None)),
            "seed": row.get("seed"),
            "step": row.get("step"), "id": row.get("id"),
            "split": row.get("split"), "index": row.get("index"),
            "relabelled": row.get("relabelled"),
            "names_shown": row.get("names_shown"),
            "history_decode_lines_v6b": row.get("history_decode_lines_v6b"),
            "prompt_v6b": row.get("prompt_v6b"),
            "reply_v6b": row.get("reply_v6b"),
            "diff_vs_old_prompt": unified_changed(old_prompt,
                                                  row.get("prompt_v6b", "")),
        }
        out.append(item)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "audit_sample.jsonl").open("w", encoding="utf-8") as handle:
        for item in out:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"wrote audit_sample.jsonl: {len(out)} rows "
          f"(named {sum(1 for r in out if (r['names_shown'] or 0) > 0)}, "
          f"new {sum(1 for r in out if r['sample_source'] == 'new')}, "
          f"relabelled {sum(1 for r in out if r.get('relabelled'))})",
          flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify", type=int, default=20,
                        help="fresh-sim re-render sample rows per folder")
    parser.add_argument("--only", choices=("old", "new"), default=None)
    parser.add_argument("--old-out", type=Path, default=OLD_OUT)
    parser.add_argument("--old-rows", type=Path, default=OLD_ROWS)
    parser.add_argument("--history-decorations", type=Path, default=None,
                        help="JSONL of history-only decode decisions")
    args = parser.parse_args()
    workers = max(1, min(6, args.workers))
    history_decorations = None
    if args.history_decorations and args.history_decorations.is_file():
        history_decorations = {}
        for record in read_jsonl(args.history_decorations):
            key = (record["origin"], int(record["seed"]),
                   int(record["step"]))
            history_decorations[key] = record
        print(f"history decorations loaded: {len(history_decorations)}",
              flush=True)
    old_new_rows: list[dict] = []
    if args.only in (None, "old"):
        old_rows = read_jsonl(args.old_rows)
        old_kept = process_folder(
            old_rows, "old", args.old_out, workers, args.verify,
            "planner_decode_v6", history_decorations=history_decorations)
    else:
        old_kept = []
    if args.only in (None, "new"):
        new_rows = read_jsonl(NEW_ROWS)
        new_kept = process_folder(new_rows, "new", NEW_OUT, workers,
                                  args.verify, "planner_decode_new_v6")
    else:
        new_kept = []
    if old_kept and new_kept or args.only is None:
        if args.only is None:
            write_audit_sample(old_kept, new_kept, OLD_OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
