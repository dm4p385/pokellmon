#!/usr/bin/env python3
"""Audit checks for decoded planner rows (step 4a output).

    .venv/bin/python spike/decorate_planner_rows_check.py \
        --mix states/sft/mix/v5 --out states/sft/planner_decode_v6

PASS/FAIL lines, exit 1 on any FAIL. Checks:
- rows are planner rows from the mix with prompt and original reply unchanged;
- every decorated reply starts with a parseable decode line using a closed
  verb; closes is '-' unless the prompt has that OPEN QUESTS id; from is '-'
  or a clue id in the prompt;
- no held-out quest kind and no eval seed 900000-900099 / 910000-910499;
- code-none rows have the exact none line; quest rows record SubQ
  transport/model and decode_source;
- relabelled rows pass the repo planner reply grammar and target a valid
  CHECKLIST label / named place in that prompt; old/new targets are
  consistent;
- no duplicate (split,index) rows; every dropped row has a reason.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPIKE = Path(__file__).resolve().parent
for path in (str(SPIKE), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from pokellmon import decode_v2 as dv  # noqa: E402
from pokellmon.output import _planner_lines, parse_tool_call  # noqa: E402
from sft_mix_check import planner_grammar  # noqa: E402

from decorate_planner_rows import (  # noqa: E402
    EVAL_SEED_RANGES, NONE_DECODE, PARTY_HEAL_GOAL, checklist_lines,
    clue_grounds_text, clue_lines, decode_grounding_error, held_out_kind,
    open_quest_ids, parse_planner_target, party_heal_action,
    party_heal_decode_line, prompt_has_asking_clue, reply_plan_parts,
    validate_decode_text, valid_target_labels)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.strip()]


def check_rows(rows: list[dict], mix_rows: dict[tuple[str, int], dict],
               dropped: list[dict], mix: Path, out: Path) -> bool:
    ok = True

    def add(label: str, good: bool, detail: str) -> None:
        nonlocal ok
        ok = ok and good
        print(f"{label:22} {'PASS' if good else 'FAIL'} {detail}")

    # Prompt / original reply map from the mix.
    mix_meta = {(m["split"], m["index"]): m for m in
                read_jsonl(mix / "meta.jsonl")}
    mix_examples = {}
    for split in ("train", "val"):
        for index, ex in enumerate(read_jsonl(mix / f"{split}.jsonl")):
            mix_examples[(split, index)] = ex["messages"]

    keys = [(r["split"], r["index"]) for r in rows]
    dupes = [k for k, n in Counter(keys).items() if n > 1]
    add("unique_rows", not dupes, f"{len(rows)} rows, {len(dupes)} dupes")

    missing_meta = [k for k in keys if k not in mix_meta]
    add("from_mix", not missing_meta,
        f"{len(missing_meta)} rows not in mix")

    prompt_bad, reply_bad, non_planner = [], [], []
    for row in rows:
        key = (row["split"], row["index"])
        meta = mix_meta.get(key)
        messages = mix_examples.get(key)
        if meta is None or messages is None:
            continue
        if meta.get("source") != "planner":
            non_planner.append(key)
        if row["prompt"] != messages[0]["content"]:
            prompt_bad.append(key)
        if row["original_reply"] != messages[1]["content"]:
            reply_bad.append(key)
    add("planner_only", not non_planner,
        f"{len(non_planner)} non-planner rows")
    add("prompt_unchanged", not prompt_bad,
        f"{len(prompt_bad)} changed prompts")
    add("original_reply_same", not reply_bad,
        f"{len(reply_bad)} changed original replies")

    # Decode line at the start and parseable; closes/from/grounding rules.
    bad_start, bad_decode, bad_verb, bad_closes, bad_from = [], [], [], [], []
    bad_ground, bad_party, bad_subq_rec = [], [], []
    ALLOWED_SOURCES = {"code_none", "code_none_fallback", "code_party_heal",
                       "subq"}
    for row in rows:
        prompt = row["prompt"]
        reply = row["reply"]
        first = reply.splitlines()[0] if reply.splitlines() else ""
        if not first.startswith("decode:"):
            bad_start.append((row["split"], row["index"]))
            continue
        parsed, error, canonical = validate_decode_text(first, prompt)
        if parsed is None:
            bad_decode.append(((row["split"], row["index"]), error))
            continue
        if parsed["verb"] not in dv.VERBS:
            bad_verb.append((row["split"], row["index"], parsed["verb"]))
        opens = open_quest_ids(prompt)
        if parsed["closes"] != "-" and parsed["closes"] not in opens:
            bad_closes.append((row["split"], row["index"], parsed["closes"]))
        clue_ids = {cid for cid, _ in clue_lines(prompt)}
        if parsed["from"] != "-" and parsed["from"] not in clue_ids:
            bad_from.append((row["split"], row["index"], parsed["from"]))
        if row["decode"] != first:
            bad_decode.append(((row["split"], row["index"]),
                               "decode field != first line"))
        source = row.get("decode_source")
        if source not in ALLOWED_SOURCES:
            bad_decode.append(((row["split"], row["index"]),
                               f"unknown source {source!r}"))
        expected_heal = party_heal_action(prompt, row["original_reply"])
        if bool(row.get("party_heal_action")) != (expected_heal is not None):
            bad_party.append(((row["split"], row["index"]),
                              "party_heal_action mismatch"))
        if row.get("party_heal") != expected_heal:
            bad_party.append(((row["split"], row["index"]),
                              "party_heal detail mismatch"))

        if source == "code_none":
            if first != NONE_DECODE:
                bad_decode.append(((row["split"], row["index"]),
                                   "code_none is not the none line"))
            if row["quest_text"] or expected_heal is not None:
                bad_party.append(((row["split"], row["index"]),
                                  "code_none on quest/heal row"))
        elif source == "code_none_fallback":
            if first != NONE_DECODE:
                bad_decode.append(((row["split"], row["index"]),
                                   "fallback is not the none line"))
            if not row["quest_text"] or prompt_has_asking_clue(prompt):
                bad_party.append(((row["split"], row["index"]),
                                  "fallback none with an asking clue"))
        elif source == "code_party_heal":
            if expected_heal is None:
                bad_party.append(((row["split"], row["index"]),
                                  "party heal decode without heal action"))
            else:
                exp_parsed, exp_line = party_heal_decode_line(expected_heal)
                if row["decode"] != exp_line or row["planner_reply"] != \
                        row["original_reply"]:
                    bad_party.append(((row["split"], row["index"]),
                                      "party heal decode/reply mismatch"))
            if row.get("relabelled"):
                bad_party.append(((row["split"], row["index"]),
                                  "relabelled a party heal decode"))
        elif source == "subq":
            rec = row.get("subq", {}).get("decode")
            if not rec:
                bad_decode.append(((row["split"], row["index"]),
                                   "missing subq decode record"))
            elif not rec.get("transport") or not rec.get("model"):
                bad_subq_rec.append((row["split"], row["index"]))
            if parsed["verb"] == "none":
                if row.get("decode_grounded") is not None:
                    bad_ground.append(((row["split"], row["index"]),
                                       "none decode marked grounded"))
            else:
                if row.get("decode_grounded") is not True:
                    bad_ground.append(((row["split"], row["index"]),
                                       "non-none subq decode not grounded"))
                gerr = decode_grounding_error(parsed, prompt)
                if gerr is not None:
                    bad_ground.append(((row["split"], row["index"]), gerr))
            if parsed["verb"] == "none" and row.get("relabelled"):
                bad_ground.append(((row["split"], row["index"]),
                                   "relabelled none decode"))
        # Party-state rule: heal-action rows are party-heal unless a quest
        # grounded clue exception applies and the reply acts on it.
        if expected_heal is not None and not row["quest_text"]:
            if source != "code_party_heal" or not row.get(
                    "party_state_applied"):
                bad_party.append(((row["split"], row["index"]),
                                  "no-quest heal action not party-heal"))
        if expected_heal is not None and row["quest_text"]:
            if row.get("party_state_exception"):
                if (source != "subq" or parsed["verb"] == "none"
                        or row.get("decode_grounded") is not True
                        or row.get("acts_on_decode") is not True):
                    bad_party.append(((row["split"], row["index"]),
                                      "bad party-state exception"))
            else:
                if source != "code_party_heal" or not row.get(
                        "party_state_applied"):
                    bad_party.append(((row["split"], row["index"]),
                                      "quest heal action not party-heal"))
        if row.get("party_state_exception") and not (
                expected_heal is not None and row["quest_text"]):
            bad_party.append(((row["split"], row["index"]),
                              "exception outside heal/quest row"))
    add("decode_at_start", not bad_start,
        f"{len(bad_start)} replies do not start with decode")
    add("decode_parses", not bad_decode,
        f"{len(bad_decode)} bad decodes {bad_decode[:2]}")
    add("decode_verbs", not bad_verb, f"{len(bad_verb)} bad verbs")
    add("decode_closes", not bad_closes,
        f"{len(bad_closes)} bad closes")
    add("decode_from", not bad_from, f"{len(bad_from)} bad from")
    add("decode_grounded", not bad_ground,
        f"{len(bad_ground)} grounded failures {bad_ground[:2]}")
    add("party_state_rule", not bad_party,
        f"{len(bad_party)} party-state failures {bad_party[:2]}")
    add("subq_records", not bad_subq_rec,
        f"{len(bad_subq_rec)} missing SubQ transport/model")

    # Quest text split and decode_source consistency.
    split_bad = []
    for row in rows:
        trigger = re.search(r"^Trigger:\s*(.+?)\s*$", row["prompt"], re.M)
        trigger = trigger.group(1) if trigger else row.get("situation", "")
        expected_quest = (trigger == "new text"
                          and bool(clue_lines(row["prompt"])))
        if bool(row["quest_text"]) != expected_quest:
            split_bad.append((row["split"], row["index"]))
        if not expected_quest and row["decode_source"] not in (
                "code_none", "code_party_heal"):
            split_bad.append((row["split"], row["index"]))
        if expected_quest and not row.get("subq", {}).get("decode"):
            split_bad.append((row["split"], row["index"]))
    add("quest_split", not split_bad,
        f"{len(split_bad)} quest/source mismatches; "
        f"{sum(r['quest_text'] for r in rows)} quest, "
        f"{sum(not r['quest_text'] for r in rows)} no-quest")

    # Held-out kinds and eval seeds.
    held_bad, seed_bad = [], []
    for row in rows:
        kind = held_out_kind(row["prompt"])
        if kind is not None:
            held_bad.append((row["split"], row["index"], kind))
        if any(lo <= row["seed"] <= hi for lo, hi in EVAL_SEED_RANGES):
            seed_bad.append((row["split"], row["index"], row["seed"]))
    add("no_heldout_kinds", not held_bad, f"{len(held_bad)} held-out rows")
    add("no_eval_seeds", not seed_bad, f"{len(seed_bad)} eval seeds")
    add("dropped_have_reason", all(r.get("reason") for r in dropped),
        f"{len(dropped)} dropped rows")

    # Reply grammar and target validity.
    grammar_bad, target_bad, relabel_bad = [], [], []
    for row in rows:
        body = row.get("planner_reply", "")
        errors = planner_grammar(body)
        if errors:
            grammar_bad.append(((row["split"], row["index"]), errors[:2]))
        targets, err = parse_planner_target(body)
        valid = valid_target_labels(row["prompt"])
        # Only the first label is executed in this prompt (queued labels are
        # resolved later, as validate_planner_reply does).
        if err or not targets or targets[0] not in valid:
            target_bad.append(((row["split"], row["index"]),
                               targets, err, sorted(valid)[:5]))
        parts = reply_plan_parts(body)
        old_parts = reply_plan_parts(row["original_reply"])
        if row.get("old_target") != old_parts["old_target"]:
            relabel_bad.append(((row["split"], row["index"]),
                                "old_target mismatch"))
        if row.get("new_target") != parts["old_target"]:
            relabel_bad.append(((row["split"], row["index"]),
                                "new_target mismatch"))
        if row["relabelled"]:
            if row["decode_source"] != "subq" \
                    or row.get("decode_grounded") is not True \
                    or row.get("decode_verb") == "none":
                relabel_bad.append(((row["split"], row["index"]),
                                    "relabel without grounded non-none subq"))
            if row.get("relabel_acts_on_decode") is not True:
                relabel_bad.append(((row["split"], row["index"]),
                                    "kept relabel does not act on decode"))
            if row.get("decode_verb") == "none":
                relabel_bad.append(((row["split"], row["index"]),
                                    "relabel on none decode"))
            if not row.get("relabel_kept"):
                relabel_bad.append(((row["split"], row["index"]),
                                    "relabelled but not kept"))
            if row["planner_reply"] == row["original_reply"]:
                relabel_bad.append(((row["split"], row["index"]),
                                    "relabelled but body unchanged"))
            if not row.get("subq", {}).get("relabel"):
                relabel_bad.append(((row["split"], row["index"]),
                                    "missing subq relabel record"))
            else:
                rec = row["subq"]["relabel"]
                if not rec.get("transport") or not rec.get("model"):
                    relabel_bad.append(((row["split"], row["index"]),
                                        "missing relabel transport/model"))
        elif row.get("acts_on_decode") is False:
            relabel_bad.append(((row["split"], row["index"]),
                                "ignores decode but not relabelled"))
        if row["relabelled"] and row.get("acts_on_decode") is not False:
            relabel_bad.append(((row["split"], row["index"]),
                                "relabel without ignores decode"))
        if row.get("relabel_attempted") and row.get("decode_verb") == "none":
            relabel_bad.append(((row["split"], row["index"]),
                                "relabel attempted on none decode"))
        # Every kept row with a grounded non-none decode must have a first
        # target that acts on it (original reply, or the kept relabel).
        if (row["decode_source"] == "subq"
                and row.get("decode_verb") not in (None, "none")
                and row.get("decode_grounded") is True):
            final_acts = (row.get("relabel_acts_on_decode")
                          if row["relabelled"]
                          else row.get("acts_on_decode"))
            if final_acts is not True:
                relabel_bad.append(((row["split"], row["index"]),
                                    "kept grounded decode not acted on"))
    add("reply_grammar", not grammar_bad,
        f"{len(grammar_bad)} bad replies {grammar_bad[:2]}")
    add("targets_valid", not target_bad,
        f"{len(target_bad)} bad targets {target_bad[:2]}")
    add("relabel_records", not relabel_bad,
        f"{len(relabel_bad)} bad relabel records")

    # Planted failures: the checks must reject bad rows.
    planted = [
        ("planted_eval_seed",
         any(lo <= 900001 <= hi for lo, hi in EVAL_SEED_RANGES)),
        ("planted_grammar",
         bool(planner_grammar("set_target("))),
        ("planted_decode_bad_verb",
         dv.parse("decode: goal=x; need=-; step=fly D1; from=-; closes=-")
         is None),
        ("planted_heldout",
         held_out_kind('== CLUES ==\nC1 [x] p N1: "Use FLASH in the dark cave."\n')
         == 13),
    ]
    for label, good in planted:
        add(label, good, "bad row rejected by check")

    # Report counts.
    print("")
    print(f"rows: {len(rows)} ({sum(r['quest_text'] for r in rows)} quest, "
          f"{sum(not r['quest_text'] for r in rows)} no-quest); "
          f"dropped: {len(dropped)}")
    print("decode verbs:", dict(Counter(
        r.get("decode_verb") for r in rows)))
    print("decode sources:", dict(Counter(r["decode_source"] for r in rows)))
    quest = [r for r in rows if r["quest_text"]]
    print("quest final decode:", dict(Counter(
        "none" if r.get("decode_verb") == "none" else
        "party_heal" if r.get("decode_source") == "code_party_heal" else
        "grounded_goal" for r in quest)))
    print("party-state no-quest/quest:",
          sum(r.get("party_state_applied") for r in rows
              if not r["quest_text"]),
          sum(r.get("party_state_applied") for r in quest))
    print("relabelled:", sum(r["relabelled"] for r in rows),
          "kept:", sum(bool(r.get("relabel_kept")) for r in rows))
    print("acts on decode:", dict(Counter(
        str(r.get("acts_on_decode")) for r in rows)))
    print("dropped reasons:", dict(Counter(r.get("reason") for r in dropped)))
    print(f"out: {out}")
    print("ALL PASS" if ok else "FAILURES")
    return ok


def self_check() -> int:
    """Quick check of a few helper invariants without reading output."""
    tests = [
        (validate_decode_text(
            "decode: goal=heal party; need=-; step=heal N1; from=C1; closes=-",
            '== CLUES ==\nC1 [x] p N1: "heal?"\n')[0] is not None, "valid"),
        (validate_decode_text(
            "decode: goal=x; need=-; step=nope N1; from=-; closes=-",
            "")[0] is None, "bad verb"),
        (validate_decode_text(
            "decode: goal=x; need=-; step=go D1; from=-; closes=Q1",
            '== CLUES ==\nC1 [x] p N1: "hi"\n')[0] is None, "closes absent"),
        (validate_decode_text(
            "decode: goal=-; need=-; step=none -; from=-; closes=-",
            '== CLUES ==\nC1 [x] p N1: "hi"\n')[0] is not None, "none"),
        (not clue_grounds_text(
            'C1 [x] sign S1: "ITSBY TOWN A bright town by the hills"'),
         "flavor ungrounded"),
        (clue_grounds_text(
            'C1 [x] person N1: "Could you take this PARCEL to OAK?"'),
         "ask grounded"),
    ]
    ok = True
    for good, name in tests:
        print(f"self_{name:16} {'PASS' if good else 'FAIL'}")
        ok = ok and good
    print("ALL PASS" if ok else "FAILURES")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mix", type=Path,
                        default=ROOT / "states/sft/mix/v5")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "states/sft/planner_decode_v6")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        return self_check()
    rows = read_jsonl(args.out / "rows.jsonl")
    dropped_path = args.out / "dropped.jsonl"
    dropped = read_jsonl(dropped_path) if dropped_path.exists() else []
    ok = check_rows(rows, {}, dropped, args.mix, args.out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
