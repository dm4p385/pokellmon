#!/usr/bin/env python3
"""Write a 30-row hand-audit sample from decorated planner rows.

    .venv/bin/python spike/write_planner_decode_audit_sample.py

Outputs states/sft/planner_decode_v6/audit_sample.jsonl with:
- 10 none-line rows (decode_verb == none),
- 10 grounded rows (including relabelled ones; 5 relabelled + 5 not when
  available),
- 10 party-heal rows (decode_source == code_party_heal).
Selection is deterministic: evenly spread over each group in mix order.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPIKE = Path(__file__).resolve().parent
if str(SPIKE) not in sys.path:
    sys.path.insert(0, str(SPIKE))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from decorate_planner_rows import prompt_excerpt  # noqa: E402
from pokellmon import decode_v2 as dv  # noqa: E402

OUT_DIR = ROOT / "states/sft/planner_decode_v6"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.strip()]


def evenly(rows: list[dict], count: int) -> list[dict]:
    if len(rows) <= count:
        return list(rows)
    return [rows[int((i + 0.5) * len(rows) / count)]
            for i in range(count)]


def main() -> int:
    rows = read_jsonl(OUT_DIR / "rows.jsonl")
    split_order = {"train": 0, "val": 1}
    rows.sort(key=lambda r: (split_order.get(r["split"], 2), r["index"]))

    none_rows = [r for r in rows if r.get("decode_verb") == "none"]
    grounded_all = [r for r in rows
                    if r.get("decode_source") == "subq"
                    and r.get("decode_verb") not in (None, "none")
                    and r.get("decode_grounded") is True]
    relabelled = [r for r in grounded_all if r.get("relabelled")]
    plain_grounded = [r for r in grounded_all if not r.get("relabelled")]
    party_rows = [r for r in rows
                  if r.get("decode_source") == "code_party_heal"]
    party_quest = [r for r in party_rows if r.get("quest_text")]
    party_noquest = [r for r in party_rows if not r.get("quest_text")]

    n_none = 10
    n_grounded = 10
    n_party = 10
    take_relabel = min(5, len(relabelled))
    take_plain = n_grounded - take_relabel
    # Party heal sample: 3 quest + 7 no-quest (matching the 182/468 split
    # roughly, while guaranteeing quest-split party-heal rows are audited).
    take_party_quest = min(3, len(party_quest))
    take_party_noquest = n_party - take_party_quest
    sample = []
    for kind, part in (
            ("none", evenly(none_rows, n_none)),
            ("grounded_relabelled", evenly(relabelled, take_relabel)),
            ("grounded", evenly(plain_grounded, take_plain)),
            ("party_heal", evenly(party_noquest, take_party_noquest)),
            ("party_heal", evenly(party_quest, take_party_quest))):
        for row in part:
            decode = dv.parse(row["decode"])
            sample.append({
                "sample_kind": kind,
                **{key: row.get(key) for key in (
                    "split", "index", "origin", "seed", "id", "step",
                    "situation", "label_kind", "quest_text", "decode",
                    "decode_source", "decode_verb", "decode_object",
                    "decode_goal", "decode_need", "decode_from",
                    "decode_closes", "decode_grounded",
                    "party_heal_action", "party_heal",
                    "party_state_applied", "party_state_exception",
                    "old_target", "new_target", "relabelled",
                    "relabel_kept", "relabel_acts_on_decode",
                    "acts_on_decode", "act_reason",
                    "original_reply", "planner_reply", "reply")},
                "prompt_excerpt": prompt_excerpt(row["prompt"], decode),
                "prompt": row["prompt"],
            })
    out = OUT_DIR / "audit_sample.jsonl"
    with out.open("w") as handle:
        for row in sample:
            handle.write(json.dumps(row) + "\n")
    print(f"wrote {len(sample)} audit rows to {out}")
    print("kinds:", dict(Counter(r["sample_kind"] for r in sample)))
    print("splits:", dict(Counter(r["split"] for r in sample)))
    print("quest text:", dict(Counter(r["quest_text"] for r in sample)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
