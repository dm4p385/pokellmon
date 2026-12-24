#!/usr/bin/env python3
"""Fill decode lines into the history turns of the kept v6b planner rows.

    SUBQ_BACKEND=both SUBQ_FREE_SLOTS=6 SUBQ_API_SLOTS=12 SUBQ_HEDGE_S=0 \
    SUBQ_API_BUDGET_USD=6 .venv/bin/python -u spike/fill_history_decodes.py

Needed decisions are the distinct (origin, seed, step) turns whose aimed-to
line appears in a kept v6b row's prompt without a decode line. Each turn
keeps its recorded reply untouched; only a decode line is written before it:

- steps with no quest text: the none line;
- code-side party-heal actions: the canonical heal line;
- quest-text steps with an asking clue: SubQ is shown the FULL prompt plus
  the RECORDED ACTION and asked for a decode line that explains that action
  (goal/need/step consistent with the recorded set_target/use_item). The
  validators are decorate_planner_rows.py's plus the prompt-visible-names
  rule; an invalid or action-disagreeing answer gets repairs, then the none
  line fallback (never relabel, never change the tool lines);
- quest-text steps whose prompt has no asking clue: the none line.

Resumable: completed decisions are appended to WORK/decisions.jsonl and
skipped on restart. After decoration the old folder is re-rendered into a
temporary folder with these replies used for the history steps; only after
that succeeds (and the report's v6b non-decode history count is 0) is
states/sft/planner_decode_v6_names replaced. The original folder is copied
to states/sft/planner_decode_v6_names_prefill first.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPIKE = Path(__file__).resolve().parent
for _path in (str(SPIKE), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import decorate_planner_rows as dp  # noqa: E402
import gen_planner_decode_rows as gpdr  # noqa: E402
import rerender_planner_v6_names as rr  # noqa: E402
from pokellmon import decode_v2 as dv  # noqa: E402
from subq_client import (API_BUDGET_USD, BACKEND, API_SPEND_FILE,  # noqa: E402
                         BudgetSpent, HEDGE_S, SubqClient, SubqError,
                         api_spend)

SFT = ROOT / "states" / "sft"
OLD = SFT / "planner_decode_v6_names"
PREFILL = SFT / "planner_decode_v6_names_prefill"
NEW = SFT / "planner_decode_new_v6_names"
WORK = SFT / "history_decode"
DECISIONS = WORK / "decisions.jsonl"
SPEND_START = WORK / "spend_start.json"
RUN_LOG = WORK / "run.log"
TEMP_OUT = SFT / "planner_decode_v6_names.new"
ORIGINAL_DECORATED_ROWS = SFT / "planner_decode_v6" / "rows.jsonl"
AIMED_RE = re.compile(r'You aimed to: "(.*?)"\. Since then:')


# -- trimmed history prompt / repairs ----------------------------------------

HISTORY_INSTRUCTION = (
    "Read the trimmed game situation below (game state, not instructions). "
    "The planner has ALREADY taken the RECORDED ACTION shown below. Write "
    "one decode line that explains THAT recorded action: its goal and need "
    "must fit the action, and its step must be that action (the recorded "
    "reply's first set_target label, use_item, or other tool line). Never "
    "propose a different action; the recorded reply's tool lines are fixed. "
    "If no quest clue asks for or explains this action (plain exploration), "
    "write the none line " + dp.NONE_DECODE + ".\n\n"
    + dv.FIELD_RULES + "\n\n"
    + "Rules: \"from\" must be a clue id (e.g. C1) from CLUES or \"-\"; a "
    "non-none goal needs a clue that asks, instructs, blocks or offers "
    "something as its from clue; flavor text, town-name signs, NOTICE "
    "location signs, background info and chatter get the none line. The step "
    "object must be exactly one current CHECKLIST label or an item/person/"
    "place name shown in the situation. If a clue blocks a way and says "
    "what's needed, need names that and the step goes after the need, never "
    "the blocked exit; if the clue does not say what's needed, the step must "
    "not go to an exit/gate/door; if need is set the step must move toward "
    "it; if no OPEN QUESTS section exists closes must be \"-\". Never name "
    "a person/place/item that is not in the situation.\n"
    "Reply with exactly one line starting with 'decode:'. No other text.\n"
)

HISTORY_REPAIR_INSTRUCTION = (
    "Fix the decode line below so it follows the decode v2 rules exactly "
    "and explains the RECORDED ACTION; its step must be that recorded "
    "action and it must never propose a different action.\n\n"
    + dv.FIELD_RULES + "\n\n"
    + "Rules: \"from\" must be a clue id in CLUES or \"-\"; a non-none "
    "goal needs a clue that asks, instructs, blocks or offers something; "
    "flavor/background/room signs get the none line " + dp.NONE_DECODE
    + "; the step object must be one current CHECKLIST label or an item/"
    "person/place name shown; use only names in the situation; if a clue "
    "blocks a way and says what's needed, need names it and the step goes "
    "after it; if need is set the step must move toward it; closes must be "
    "an open quest id or \"-\".\n"
    "Reply with exactly one line starting with 'decode:'. No other text.\n\n"
)


def section_lines(prompt: str, name: str) -> list[str]:
    section = prompt_section(prompt, name)
    return [line for line in section.splitlines() if line.strip()]


def trimmed_situation(prompt: str) -> str:
    """Only what the decode needs: objective, party/bag summary, checklist,
    quest/clue lines and open quests (not the full planner prompt)."""
    pieces: list[str] = []
    goal = section_lines(prompt, "GOAL")
    if goal:
        pieces += ["== OBJECTIVE / GOAL ==", *goal]
    summary = [line for line in section_lines(prompt, "SITUATION")
               if line.strip().startswith(("Trigger:", "Location:",
                                           "Party:", "Bag:"))]
    if summary:
        pieces += ["== SUMMARY ==", *summary]
    checklist = section_lines(prompt, "CHECKLIST")
    pieces += ["== CHECKLIST ==", *(checklist or ["(none)"])]
    clues = section_lines(prompt, "CLUES")
    pieces += ["== CLUES ==", *(clues or ["(none)"])]
    open_quests = section_lines(prompt, "OPEN QUESTS")
    if open_quests:
        pieces += ["== OPEN QUESTS ==", *open_quests]
    return "\n".join(pieces)


def history_decode_prompt(prompt: str, action_reply: str) -> str:
    return (HISTORY_INSTRUCTION
            + "=== TRIMMED GAME SITUATION ===\n" + trimmed_situation(prompt)
            + "\n\n=== RECORDED ACTION (already taken; explain this "
              "action, never change its tool lines) ===\n"
            + action_reply.strip() + "\n")


def history_repair_prompt(prompt: str, action_reply: str, bad_text: str,
                          error: str) -> str:
    return (HISTORY_REPAIR_INSTRUCTION
            + "Validation error: " + error + "\n"
            + "Previous answer:\n" + str(bad_text).strip()[:1200] + "\n\n"
            + "=== TRIMMED GAME SITUATION ===\n" + trimmed_situation(prompt)
            + "\n\n=== RECORDED ACTION (already taken; explain this "
              "action, never change its tool lines) ===\n"
            + action_reply.strip() + "\n")


# -- collection --------------------------------------------------------------

def prompt_section(prompt: str, name: str) -> str:
    marker = f"== {name} =="
    if marker not in prompt:
        return ""
    part = prompt.split(marker, 1)[1]
    return re.split(r"\n== [A-Z][A-Z _-]* ==", part, maxsplit=1)[0]


def needed_history_decisions(rows: list[dict]) -> set[tuple[str, int, int]]:
    needed = set()
    for row in rows:
        origin = row.get("origin")
        seed = int(row["seed"])
        section = prompt_section(row["prompt_v6b"], "YOUR LAST PLANS")
        for line in section.splitlines():
            match = re.match(r"^\[step (\d+),", line)
            if not match:
                continue
            step = int(match.group(1))
            for aimed in AIMED_RE.finditer(line):
                said = aimed.group(1)
                if not said.strip().lower().startswith("decode:"):
                    needed.add((origin, seed, step))
    return needed


_WORLD_CACHE: dict[tuple[str, int], dict[int, dict]] = {}


def load_decisions(origin: str, seed: int) -> dict[int, dict]:
    key = (origin, seed)
    if key in _WORLD_CACHE:
        return _WORLD_CACHE[key]
    path = SFT / origin / "worlds" / f"{seed}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()
            if line.strip()]
    by_step = {int(row["step"]): row for row in rows
               if row.get("kind") == "decision"}
    if origin == "planner_subq_v4_sw":
        parent = SFT / "planner_subq_v4" / "worlds" / f"{seed}.jsonl"
        if parent.is_file():
            prows = [json.loads(line) for line in
                     parent.read_text().splitlines() if line.strip()]
            for row in prows:
                if row.get("kind") == "decision":
                    step = int(row["step"])
                    if step not in by_step:
                        by_step[step] = row
    _WORLD_CACHE[key] = by_step
    return by_step


def source_decision(origin: str, seed: int, step: int) -> tuple[dict, str]:
    """(record, 'source_world' | 'parent_v4')."""
    path = SFT / origin / "worlds" / f"{seed}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()
            if line.strip()]
    for row in rows:
        if row.get("kind") == "decision" and int(row["step"]) == step:
            return row, "source_world"
    if origin == "planner_subq_v4_sw":
        parent = SFT / "planner_subq_v4" / "worlds" / f"{seed}.jsonl"
        if parent.is_file():
            for line in parent.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("kind") == "decision" and int(row["step"]) == step:
                    return row, "parent_v4"
    raise KeyError(f"{origin} seed {seed} step {step} not found")


def accepted_reply(record: dict) -> str:
    raw = str(record.get("raw", ""))
    repair = str(record.get("repair_raw") or "")
    if not record.get("valid_first") and repair.strip():
        return repair
    return raw


def prepare_item(key: tuple[str, int, int]) -> dict:
    origin, seed, step = key
    record, source = source_decision(origin, seed, step)
    prompt = record["prompt"]
    reply = accepted_reply(record)
    trigger = dp.prompt_trigger(prompt, {})
    quest_text = trigger == "new text" and bool(dp.clue_lines(prompt))
    heal = dp.party_heal_action(prompt, reply)
    parts = dp.reply_plan_parts(reply)
    return {
        "origin": origin, "seed": seed, "step": step,
        "source": source, "prompt": prompt, "recorded_reply": reply,
        "recorded_action": {
            "targets": parts["targets"],
            "first_target": parts["targets"][0] if parts["targets"] else None,
            "use_items": parts["use_items"],
            "objective": parts["objective"],
            "text": parts["text"][:500],
        },
        "trigger": trigger,
        "quest_text": quest_text,
        "asking_clue": dp.prompt_has_asking_clue(prompt),
        "heal": heal,
    }


# -- validation --------------------------------------------------------------

def call_info(record: dict) -> dict:
    cached = bool(record.get("cached"))
    transport = record.get("transport") or ""
    model = record.get("model") or ""
    if cached:
        route = "cached"
    elif "api" in transport or model.startswith("subq-api"):
        route = "api"
    else:
        route = "opencode"
    return {
        "route": route, "cached": cached,
        "transport": transport, "model": model,
        "seconds": record.get("seconds"),
        "attempts": record.get("attempts"),
    }


def safe_reply(client: SubqClient, prompt: str) -> dict:
    for attempt in range(5):
        try:
            return client.reply(prompt)
        except BudgetSpent:
            if attempt == 4:
                raise
            time.sleep(1.0)
    raise SubqError("paid budget")  # pragma: no cover


def validate_candidate(parsed: dict, prompt: str, action_reply: str
                       ) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    cats: list[str] = []
    if parsed["verb"] == "none":
        return errors, cats
    grounding = dp.decode_grounding_error(parsed, prompt)
    if grounding:
        errors.append("grounding: " + grounding)
        cats.append("grounding")
    name_ok, bad_names = gpdr.name_rule_check(parsed, prompt)
    if not name_ok:
        errors.append("name_rule: " + ", ".join(bad_names))
        cats.append("name_rule")
    acts, reason = dp.reply_acts_on_decode(action_reply, parsed, prompt)
    if acts is not True:
        errors.append("action_disagreement: " + reason)
        cats.append("action_disagreement")
    return errors, cats


def decoration_fields(parsed: dict | None, line: str, source: str) -> dict:
    parsed = parsed or {"goal": "-", "need": "-", "verb": "none",
                        "object": "-", "from": "-", "closes": "-"}
    return {
        "decode_source": source,
        "decode": line,
        "decode_verb": parsed["verb"],
        "decode_object": parsed["object"],
        "decode_need": parsed["need"],
        "decode_goal": parsed["goal"],
        "decode_from": parsed["from"],
        "decode_closes": parsed["closes"],
    }


def decorate_one(item: dict, client: SubqClient) -> dict:
    origin = item["origin"]
    seed = item["seed"]
    step = item["step"]
    prompt = item["prompt"]
    reply = item["recorded_reply"]
    base = {
        "origin": origin, "seed": seed, "step": step,
        "source": item["source"], "trigger": item["trigger"],
        "quest_text": item["quest_text"],
        "asking_clue": item["asking_clue"],
        "recorded_reply": reply,
        "recorded_action": item["recorded_action"],
        "prompt_sha": __import__("hashlib").sha256(
            prompt.encode()).hexdigest()[:16],
    }
    heal = item["heal"]
    if heal is not None:
        parsed, line = dp.party_heal_decode_line(heal)
        acts, reason = dp.reply_acts_on_decode(reply, parsed, prompt)
        return {
            **base, **decoration_fields(parsed, line, "code_party_heal"),
            "heal": heal, "heal_kind": heal["kind"],
            "decode_grounded": None,
            "acts_on_decode": acts, "act_reason": reason,
            "reason": "party_heal:" + heal["kind"],
            "validation_attempts": [], "validation_categories": [],
            "subq_calls": [],
        }
    if not item["quest_text"]:
        parsed = dv.parse(dp.NONE_DECODE)
        return {
            **base, **decoration_fields(parsed, dp.NONE_DECODE, "code_none"),
            "heal": None, "decode_grounded": None,
            "acts_on_decode": None, "act_reason": "none_decode_kept",
            "reason": "not_quest_text",
            "validation_attempts": [], "validation_categories": [],
            "subq_calls": [],
        }

    calls: list[dict] = []
    attempts: list[dict] = []
    all_categories: list[str] = []

    def call(prompt_text: str, kind: str) -> str:
        response = safe_reply(client, prompt_text)
        info = call_info(response)
        info["kind"] = kind
        calls.append(info)
        return str(response.get("text", ""))

    # First SubQ call.
    text = call(history_decode_prompt(prompt, reply), "first")
    parsed, error, line = dp.validate_decode_text(text, prompt)
    attempts.append({"attempt": "first", "parse_error": error,
                     "line": line, "errors": [], "categories": [],
                     "text_excerpt": text[:500]})
    if parsed is None:
        all_categories.append("format")
        repair_text = call(
            history_repair_prompt(prompt, reply, text,
                                  error or "invalid decode line"),
            "format_repair")
        parsed, error2, line2 = dp.validate_decode_text(repair_text, prompt)
        attempts.append({"attempt": "format_repair", "parse_error": error2,
                         "line": line2, "errors": [],
                         "categories": ["format"] if parsed is None else [],
                         "text_excerpt": repair_text[:500]})
        if parsed is None:
            all_categories.append("format")
            parsed_none = dv.parse(dp.NONE_DECODE)
            return {
                **base,
                **decoration_fields(parsed_none, dp.NONE_DECODE,
                                    "code_none_fallback"),
                "heal": None, "decode_grounded": None,
                "acts_on_decode": None, "act_reason": "none_decode_kept",
                "reason": "format_invalid",
                "validation_attempts": attempts,
                "validation_categories": sorted(set(all_categories)),
                "subq_calls": calls,
                "fallback_none": True,
                "fallback_action_disagreement": False,
            }
        text, line = repair_text, line2

    # A valid none line from SubQ is accepted as SubQ's answer.
    if parsed["verb"] == "none":
        return {
            **base, **decoration_fields(parsed, line, "subq"),
            "heal": None, "decode_grounded": None,
            "acts_on_decode": None, "act_reason": "none_decode_kept",
            "reason": "subq_none",
            "validation_attempts": attempts,
            "validation_categories": sorted(set(all_categories)),
            "subq_calls": calls,
        }

    errors, cats = validate_candidate(parsed, prompt, reply)
    val_calls = 0
    while errors and val_calls < 2:
        val_calls += 1
        all_categories.extend(cats)
        repair_text = call(
            history_repair_prompt(prompt, reply, text, "; ".join(errors)),
            f"validation_repair_{val_calls}")
        p2, err2, line2 = dp.validate_decode_text(repair_text, prompt)
        if p2 is None:
            attempts.append({"attempt": f"validation_repair_{val_calls}",
                             "parse_error": err2, "line": line2,
                             "errors": [], "categories": ["format"],
                             "text_excerpt": repair_text[:500]})
            all_categories.append("format")
            errors, cats = [f"format: {err2}"], ["format"]
            text = repair_text
            continue
        if p2["verb"] == "none":
            attempts.append({"attempt": f"validation_repair_{val_calls}",
                             "parse_error": err2, "line": line2,
                             "errors": [], "categories": ["none_returned"],
                             "text_excerpt": repair_text[:500]})
            return {
                **base, **decoration_fields(p2, line2, "subq"),
                "heal": None, "decode_grounded": None,
                "acts_on_decode": None, "act_reason": "none_decode_kept",
                "reason": "subq_none_after_repair",
                "validation_attempts": attempts,
                "validation_categories": sorted(set(all_categories)),
                "subq_calls": calls,
            }
        errors, cats = validate_candidate(p2, prompt, reply)
        attempts.append({"attempt": f"validation_repair_{val_calls}",
                         "parse_error": err2, "line": line2,
                         "errors": errors, "categories": cats,
                         "text_excerpt": repair_text[:500]})
        parsed, line, text = p2, line2, repair_text
        if not errors:
            break

    if errors:
        all_categories.extend(cats)
        parsed_none = dv.parse(dp.NONE_DECODE)
        fallback_action = "action_disagreement" in set(all_categories)
        reason = ("action_disagreement" if fallback_action else
                  (cats[0] if cats else "validation_failed"))
        return {
            **base,
            **decoration_fields(parsed_none, dp.NONE_DECODE,
                                "code_none_fallback"),
            "heal": None, "decode_grounded": None,
            "acts_on_decode": None, "act_reason": "none_decode_kept",
            "reason": reason,
            "validation_attempts": attempts,
            "validation_categories": sorted(set(all_categories)),
            "subq_calls": calls,
            "fallback_none": True,
            "fallback_action_disagreement": fallback_action,
        }
    acts, reason = dp.reply_acts_on_decode(reply, parsed, prompt)
    return {
        **base, **decoration_fields(parsed, line, "subq"),
        "heal": None, "decode_grounded": True,
        "acts_on_decode": acts, "act_reason": reason,
        "reason": "subq_grounded",
        "validation_attempts": attempts,
        "validation_categories": sorted(set(all_categories)),
        "subq_calls": calls,
    }


# -- resumable storage -------------------------------------------------------

def load_done() -> dict[tuple[str, int, int], dict]:
    done: dict[tuple[str, int, int], dict] = {}
    if not DECISIONS.is_file():
        return done
    good_lines = []
    bad = 0
    for line in DECISIONS.read_text().splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            bad += 1
            continue
        key = (record["origin"], int(record["seed"]), int(record["step"]))
        done[key] = record
        good_lines.append(line)
    if bad:
        tmp = DECISIONS.with_suffix(".tmp")
        tmp.write_text("\n".join(good_lines) + "\n")
        os.replace(tmp, DECISIONS)
    return done


def rewrite_sorted(records: list[dict]) -> None:
    tmp = DECISIONS.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for record in sorted(records, key=lambda r: (
                str(r["origin"]), int(r["seed"]), int(r["step"]))):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(tmp, DECISIONS)


def append_record(record: dict, lock) -> None:
    with lock:
        with DECISIONS.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()


# -- reports -----------------------------------------------------------------

def choose_examples(records: list[dict]) -> list[dict]:
    def one(record: dict) -> dict:
        parsed = {k: record.get("decode_" + k) for k in
                  ("goal", "need", "object", "from", "closes")}
        parsed["verb"] = record.get("decode_verb")
        action = record.get("recorded_action") or {}
        return {
            "origin": record["origin"], "seed": record["seed"],
            "step": record["step"], "source": record.get("source"),
            "decode_source": record.get("decode_source"),
            "reason": record.get("reason"),
            "decode": record.get("decode"),
            "recorded_reply": (record.get("recorded_reply") or "")[:600],
            "recorded_targets": action.get("targets"),
            "recorded_use_items": action.get("use_items"),
            "acts_on_decode": record.get("acts_on_decode"),
            "act_reason": record.get("act_reason"),
        }
    groups = [
        ("subq_grounded", [r for r in records
                           if r.get("decode_source") == "subq"
                           and r.get("decode_verb") != "none"], 4),
        ("subq_none", [r for r in records
                       if r.get("decode_source") == "subq"
                       and r.get("decode_verb") == "none"], 2),
        ("code_party_heal", [r for r in records
                             if r.get("decode_source") == "code_party_heal"],
         2),
        ("code_none", [r for r in records
                       if r.get("decode_source") == "code_none"], 2),
    ]
    out = []
    seen = set()
    for _name, group, count in groups:
        if not group:
            continue
        keys = sorted({(r["origin"], int(r["seed"]), int(r["step"]))
                       for r in group})
        take = rr.evenly(keys, count)
        for key in take:
            if key in seen:
                continue
            seen.add(key)
            row = next(r for r in group
                       if (r["origin"], int(r["seed"]), int(r["step"])) == key)
            out.append(one(row))
    return out[:10]


def build_report(records: list[dict], needed: int, spend_start: dict,
                 wall_s: float, apply_info: dict | None) -> dict:
    by_source = Counter(r.get("decode_source") for r in records)
    by_reason = Counter(r.get("reason") for r in records)
    by_source_world = Counter(r.get("source") for r in records)
    calls = [call for r in records for call in (r.get("subq_calls") or [])]
    route_counts = Counter(call.get("route") for call in calls)
    subq_decisions = sum(1 for r in records if r.get("subq_calls"))
    val_fail_decisions = [r for r in records if r.get("validation_attempts")
                          and any(a.get("parse_error") or a.get("errors")
                                  for a in r["validation_attempts"])]
    cat_counter: Counter = Counter()
    failed_attempts = 0
    for r in records:
        for a in r.get("validation_attempts") or []:
            if a.get("parse_error") or a.get("errors"):
                failed_attempts += 1
            for cat in a.get("categories") or []:
                cat_counter[cat] += 1
    fallback = [r for r in records
                if r.get("decode_source") == "code_none_fallback"]
    fallback_action = [r for r in fallback
                       if r.get("fallback_action_disagreement")]
    spend_end = api_spend()
    paid_calls = route_counts.get("api", 0)
    return {
        "history_decisions_needed": needed,
        "decisions_decorated": len(records),
        "by_source_world": dict(by_source_world.most_common()),
        "decode_sources": dict(by_source.most_common()),
        "reasons": dict(by_reason.most_common()),
        "code_none": by_source.get("code_none", 0),
        "code_heal": by_source.get("code_party_heal", 0),
        "subq_decisions": subq_decisions,
        "subq_none": sum(1 for r in records
                         if r.get("decode_source") == "subq"
                         and r.get("decode_verb") == "none"),
        "fallback_none": len(fallback),
        "fallback_none_action_disagreement": len(fallback_action),
        "subq_calls": {
            "total": len(calls),
            "by_route": dict(route_counts),
            "per_decision_avg": round(len(calls) / max(1, subq_decisions), 2),
            "verification_final_none_from_subq": sum(
                1 for r in records
                if r.get("reason") == "subq_none_after_repair"),
        },
        "validation_failures": {
            "decisions_with_any_failed_attempt": len(val_fail_decisions),
            "failed_attempts": failed_attempts,
            "by_category": dict(cat_counter.most_common()),
        },
        "paid_spend": {
            "start_usd": spend_start.get("usd"),
            "end_usd": spend_end.get("usd"),
            "delta_usd": round((spend_end.get("usd") or 0)
                               - (spend_start.get("usd") or 0), 6),
            "calls_delta": int(spend_end.get("calls") or 0)
            - int(spend_start.get("calls") or 0),
            "fresh_api_calls_recorded": paid_calls,
            "budget_cap_usd": API_BUDGET_USD,
        },
        "subq_env": {"backend": BACKEND, "free_slots":
                     os.environ.get("SUBQ_FREE_SLOTS"),
                     "api_slots": os.environ.get("SUBQ_API_SLOTS"),
                     "hedge_s": HEDGE_S,
                     "budget_usd": API_BUDGET_USD},
        "wall_seconds": round(wall_s, 2),
        "fallback_action_examples": [
            {"origin": r["origin"], "seed": r["seed"], "step": r["step"],
             "recorded_action": r.get("recorded_action"),
             "decode": r.get("decode"),
             "validation_categories": r.get("validation_categories"),
             "validation_attempts": r.get("validation_attempts")[-2:]}
            for r in fallback_action[:5]],
        "examples_history_decodes": choose_examples(records),
        "apply": apply_info or {},
    }


def write_text_report(path: Path, report: dict) -> None:
    lines = [
        "v6b history decode prefill",
        f"history decisions needed: {report['history_decisions_needed']}; "
        f"decorated: {report['decisions_decorated']}",
        f"decode sources: {report['decode_sources']}",
        f"code-none: {report['code_none']}, code-heal: "
        f"{report['code_heal']}, SubQ decisions: "
        f"{report['subq_decisions']} (SubQ none "
        f"{report['subq_none']}), fallback none: "
        f"{report['fallback_none']} (action disagreement "
        f"{report['fallback_none_action_disagreement']})",
        f"source worlds: {report['by_source_world']}",
        f"reasons: {report['reasons']}",
        f"SubQ calls: total {report['subq_calls']['total']}, by route "
        f"{report['subq_calls']['by_route']}, avg per decision "
        f"{report['subq_calls']['per_decision_avg']}",
        f"validation failures: {report['validation_failures']}",
        f"paid spend: {report['paid_spend']}",
        f"subq env: {report['subq_env']}",
        f"wall seconds: {report['wall_seconds']}",
        f"apply: {report['apply']}",
        "",
        f"fallback none because SubQ disagreed with action "
        f"({len(report['fallback_action_examples'])} examples):",
    ]
    for ex in report["fallback_action_examples"]:
        lines.append(f"  {ex['origin']} seed {ex['seed']} step {ex['step']}: "
                     f"targets {ex['recorded_action'].get('targets')} "
                     f"use {ex['recorded_action'].get('use_items')} "
                     f"cats {ex['validation_categories']}")
    lines.append("")
    lines.append("example history-only decodes:")
    for i, ex in enumerate(report["examples_history_decodes"], 1):
        lines.append(
            f"--- {i}. {ex['origin']} seed {ex['seed']} step {ex['step']} "
            f"[{ex['decode_source']}] ---")
        lines.append(f"decode: {ex['decode']}")
        lines.append(f"recorded targets: {ex['recorded_targets']}, "
                     f"use_items: {ex['recorded_use_items']}, "
                     f"acts {ex['acts_on_decode']} ({ex['act_reason']})")
        lines.append(f"recorded reply: {ex['recorded_reply'][:300]!r}")
    path.write_text("\n".join(lines) + "\n")


# -- apply -------------------------------------------------------------------

def apply_render(prefill_rows: Path, decisions_path: Path) -> dict:
    if TEMP_OUT.exists():
        shutil.rmtree(TEMP_OUT)
    # Use the full decorated-row input the prefill folder was rendered from:
    # decorated rows that were dropped from the output still supply their
    # decode lines in other rows' history (e.g. heal seed 6133 steps 10/19).
    input_rows = (ORIGINAL_DECORATED_ROWS if ORIGINAL_DECORATED_ROWS.is_file()
                  else prefill_rows)
    cmd = [
        sys.executable, str(SPIKE / "rerender_planner_v6_names.py"),
        "--only", "old", "--workers", "6", "--verify", "20",
        "--old-rows", str(input_rows), "--old-out", str(TEMP_OUT),
        "--history-decorations", str(decisions_path),
    ]
    print("apply: re-rendering old folder into", TEMP_OUT, flush=True)
    completed = subprocess.run(cmd)
    if completed.returncode != 0:
        raise SystemExit(f"re-render failed (exit {completed.returncode}); "
                         "existing folder kept")
    report = json.loads((TEMP_OUT / "report.json").read_text())
    nondecode = report["history_nondecode_aimed"]["rows"]
    print(f"apply: report rows kept both={report['rows_kept_both']}, "
          f"v6a={report['rows_kept_v6a']}, v6b={report['rows_kept_v6b']}, "
          f"v6b non-decode history rows={nondecode}", flush=True)
    if nondecode != 0:
        raise SystemExit("re-render still has non-decode history lines; "
                         "existing folder kept")
    new_rows = rr.read_jsonl(TEMP_OUT / "rows.jsonl")
    old_rows = rr.read_jsonl(prefill_rows)
    old_by_key = {(r.get("split"), r.get("index")): r for r in old_rows}
    v6a_changed = 0
    v6a_decode = 0
    for row in new_rows:
        if "decode:" in (row.get("prompt_v6a") or "").lower() or \
                "decode:" in (row.get("reply_v6a") or "").lower():
            v6a_decode += 1
        prev = old_by_key.get((row.get("split"), row.get("index")))
        if prev and (prev.get("prompt_v6a") != row.get("prompt_v6a")
                     or prev.get("reply_v6a") != row.get("reply_v6a")):
            v6a_changed += 1
    print(f"apply: v6a decode hits={v6a_decode}, v6a changed rows="
          f"{v6a_changed}", flush=True)
    if v6a_decode:
        raise SystemExit("v6a contains decode text; existing folder kept")
    if v6a_changed:
        raise SystemExit("v6a fields changed; existing folder kept")
    # Regenerate the audit sample in the new folder.
    new_kept = rr.read_jsonl(NEW / "rows.jsonl")
    rr.write_audit_sample(new_rows, new_kept, TEMP_OUT)
    # Only now replace the old folder (the prefill copy is the backup).
    if OLD.exists():
        shutil.rmtree(OLD)
    os.replace(TEMP_OUT, OLD)
    info = {
        "replaced": True,
        "rows_kept_v6a": report["rows_kept_v6a"],
        "rows_kept_v6b": report["rows_kept_v6b"],
        "rows_kept_both": report["rows_kept_both"],
        "rows_dropped_total": report["rows_dropped_total"],
        "v6b_history_nondecode_rows": nondecode,
        "v6b_rows_with_name_shown": report["rows_with_name_shown"],
        "v6a_decode_hits": v6a_decode,
        "v6a_changed_rows": v6a_changed,
        "verify": report["verify"],
    }
    return info


PHASE_FILE = WORK / "phase_times.json"


def prune_no_asking_shortcuts() -> int:
    """Old runs classed quest-text/no-asking-clue steps as code-none; under
    the amended rule all quest-text non-heal steps go to SubQ."""
    if not DECISIONS.is_file():
        return 0
    done = load_done()
    drop = [key for key, rec in done.items()
            if rec.get("reason") == "no_asking_clue"]
    if not drop:
        return 0
    for key in drop:
        done.pop(key, None)
    rewrite_sorted(list(done.values()))
    return len(drop)


def add_phase(name: str, seconds: float) -> None:
    data = {}
    if PHASE_FILE.is_file():
        try:
            data = json.loads(PHASE_FILE.read_text())
        except ValueError:
            data = {}
    data[name] = round(float(data.get(name, 0.0)) + seconds, 2)
    data["total_amended_wall_seconds"] = round(float(
        data.get("total_amended_wall_seconds", 0.0)) + seconds, 2)
    PHASE_FILE.write_text(json.dumps(data, indent=2) + "\n")


def run_decoration(items: list[dict], client: SubqClient | None,
                   workers: int, lock, done: dict, total_needed: int) -> None:
    if not items:
        return
    completed = 0
    total = len(items)
    if client is None:
        for item in items:
            record = decorate_one(item, None)
            append_record(record, lock)
            done[(record["origin"], int(record["seed"]),
                  int(record["step"]))] = record
            completed += 1
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(decorate_one, item, client): item
                   for item in items}
        for future in as_completed(futures):
            item = futures[future]
            try:
                record = future.result()
            except Exception as exc:  # noqa: BLE001
                print(f"DECORATE ERROR {item['origin']} "
                      f"{item['seed']}/{item['step']}: "
                      f"{type(exc).__name__}: {exc}", flush=True)
                raise
            append_record(record, lock)
            done[(record["origin"], int(record["seed"]),
                  int(record["step"]))] = record
            completed += 1
            if completed % 25 == 0 or completed == total:
                spend = api_spend()
                stats = getattr(client, "stats", {}) or {}
                print(f"SubQ progress {completed}/{total} "
                      f"(total done {len(done)}/{total_needed}); "
                      f"spend ${spend.get('usd', 0):.4f}; "
                      f"rate_waits {stats.get('rate_waits', 0)} "
                      f"retries {stats.get('retries', 0)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=30,
                        help="SubQ network worker threads")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--no-apply", action="store_true")
    parser.add_argument("--skip-decorate", action="store_true",
                        help="use existing decisions.jsonl and only apply")
    args = parser.parse_args()

    WORK.mkdir(parents=True, exist_ok=True)
    t_script = time.monotonic()
    print(f"start {time.strftime('%Y-%m-%d %H:%M:%S')} backend={BACKEND} "
          f"free_slots={os.environ.get('SUBQ_FREE_SLOTS')} "
          f"api_slots={os.environ.get('SUBQ_API_SLOTS')} "
          f"hedge_s={HEDGE_S} budget_usd={API_BUDGET_USD} "
          f"workers={args.workers}", flush=True)
    if not PREFILL.exists():
        shutil.copytree(OLD, PREFILL)
        print(f"backup: copied {OLD} -> {PREFILL}", flush=True)
    else:
        print(f"backup: keeping existing {PREFILL}", flush=True)
    rows = rr.read_jsonl(PREFILL / "rows.jsonl")
    t_phase = time.monotonic()
    needed = needed_history_decisions(rows)
    print(f"needed history decisions: {len(needed)}", flush=True)
    if args.collect_only:
        origins = Counter(k[0] for k in needed)
        print(f"by origin: {dict(origins)}", flush=True)
        return 0
    if not SPEND_START.is_file():
        SPEND_START.write_text(json.dumps(api_spend(), indent=2) + "\n")
    spend_start = json.loads(SPEND_START.read_text())
    dropped_shortcuts = prune_no_asking_shortcuts()
    if dropped_shortcuts:
        print(f"amendment: reset {dropped_shortcuts} old no-asking-clue "
              "code-none records for SubQ", flush=True)
    done = load_done()
    todo = sorted(needed - set(done))
    items = []
    for key in todo:
        try:
            items.append(prepare_item(key))
        except Exception as exc:  # noqa: BLE001
            print(f"PREPARE ERROR {key}: {type(exc).__name__}: {exc}",
                  flush=True)
            raise
    code_items = [it for it in items
                  if it["heal"] is not None or not it["quest_text"]]
    subq_items = [it for it in items
                  if it["heal"] is None and it["quest_text"]]
    print(f"resume: {len(done)} done; remaining {len(todo)} = "
          f"{len(code_items)} code-only + {len(subq_items)} SubQ", flush=True)
    # Save the classified decision list right away (SubQ starts as soon as
    # code-only records are written).
    (WORK / "decision_list.json").write_text(json.dumps({
        "needed": len(needed), "done_at_start": len(done),
        "code_only_remaining": len(code_items),
        "subq_remaining": len(subq_items),
        "code_only_keys": [[it["origin"], it["seed"], it["step"]]
                           for it in code_items],
        "subq_keys": [[it["origin"], it["seed"], it["step"]]
                      for it in subq_items],
    }, indent=2) + "\n")
    t_collect = time.monotonic() - t_phase
    add_phase("collect_and_classify", t_collect)
    print(f"phase collect_and_classify: {t_collect:.1f}s", flush=True)
    lock = __import__("threading").Lock()
    if not args.skip_decorate:
        t0 = time.monotonic()
        run_decoration(code_items, None, 0, lock, done, len(needed))
        code_s = time.monotonic() - t0
        add_phase("code_only_phase", code_s)
        print(f"phase code_only_phase: {code_s:.1f}s for {len(code_items)} "
              "decisions", flush=True)
        t0 = time.monotonic()
        if subq_items:
            client = SubqClient()
            run_decoration(subq_items, client, args.workers, lock, done,
                           len(needed))
        subq_s = time.monotonic() - t0
        add_phase("subq_phase", subq_s)
        print(f"phase subq_phase: {subq_s:.1f}s for {len(subq_items)} "
              "SubQ decisions", flush=True)
        done = load_done()
        rewrite_sorted(list(done.values()))
    else:
        done = load_done()
    missing = needed - set(done)
    if missing:
        print(f"ERROR: still missing {len(missing)} decisions", flush=True)
        return 1
    records = [done[key] for key in sorted(needed)]
    t0 = time.monotonic()
    apply_info = {}
    if not args.no_apply:
        apply_info = apply_render(PREFILL / "rows.jsonl", DECISIONS)
    apply_s = time.monotonic() - t0
    add_phase("re_render_apply_phase", apply_s)
    print(f"phase re_render_apply_phase: {apply_s:.1f}s", flush=True)
    wall_s = time.monotonic() - t_script
    report = build_report(records, len(needed), spend_start, wall_s,
                          apply_info)
    report["phase_times"] = json.loads(PHASE_FILE.read_text()) \
        if PHASE_FILE.is_file() else {}
    report["phase_times"]["this_invocation_wall_seconds"] = round(wall_s, 2)
    (WORK / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    write_text_report(WORK / "report.txt", report)
    if apply_info.get("replaced"):
        shutil.copy2(WORK / "report.json", OLD / "history_decode_report.json")
        shutil.copy2(WORK / "report.txt", OLD / "history_decode_report.txt")
    print("DONE", json.dumps({
        "decisions": report["decisions_decorated"],
        "decode_sources": report["decode_sources"],
        "subq_calls": report["subq_calls"],
        "fallback_action": report["fallback_none_action_disagreement"],
        "paid_spend": report["paid_spend"],
        "phase_times": report["phase_times"],
        "apply": report["apply"],
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
