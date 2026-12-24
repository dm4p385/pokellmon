"""Audit checks for SFT mix v6a / v6b (spike/build_sft_mix_v6.py output).

    .venv/bin/python spike/sft_mix_check_v6.py --mix states/sft/mix/v6a \\
        --allow-mixed-switches --allow-missing-v2-hashes
    .venv/bin/python spike/sft_mix_check_v6.py --mix states/sft/mix/v6b \\
        --allow-mixed-switches --allow-missing-v2-hashes

Checks (PASS/FAIL, exit 1 on any FAIL):
- format: train/val/meta align 1:1, user+assistant messages, valid splits,
  unique indices;
- no_eval_seeds: no seed in 900000-999999 (covers 900000-900099 and
  910000-910499);
- no_real_names: sft_data_check's real-name / held-out-species scan;
- replies_parse: planner grammar for planner rows (decode line ignored by
  the planner parser), tool grammar for battle/executor rows, decode_v2.parse
  for decode-bank rows;
- decode_lines: v6b -> 100% of planner replies start with a parseable decode
  line; v6a -> 0 decode lines in planner replies;
- decode_bank_rows: decode rows (when present) parse 100% and equal shares per
  kind; v6a default has none;
- not_eval_prompt: no prompt equals an eval v2 prompt;
- split_disjoint: no (source, seed) / decode scenario in both train and val;
- heldout_kinds: no held-out decode-v2 kind in decode-bank rows or in planner
  prompt clues;
- heldout_hashes: no clue text hash from decode_v1 or decode_v2 held-out hash
  files appears in any row (v2 file required unless --allow-missing-v2-hashes);
- caps: planner share <= --planner-share (default 45% of acting mix), quest
  planner rows <= --quest-max-share (default 35% of planner rows);
- prompt_switches: one switch setting among planner/battle/executor rows
  (pass --allow-mixed-switches to allow the current off-switch new rows and
  print a warning);
- tokens: recomputes Qwen3.5-9B chat-template token counts, reports per-source
  stats and tokens per epoch; checks no row exceeds --max-seq-len.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPIKE = Path(__file__).resolve().parent
sys.path.insert(0, str(SPIKE))
sys.path.insert(0, str(ROOT / "src"))

from build_sft_mix_v6 import (  # noqa: E402
    ACTING_SOURCES, HELD_OUT_KINDS, PARTY_HEAL_GOAL, PLANNER_STYLE_INSTRUCTION,
    clue_texts_from_prompt,
    first_nonempty_line, is_eval_seed, is_new_origin, load_tokenizer,
    text_hash, token_counts)
from pokellmon import decode_v2 as dv  # noqa: E402
from pokellmon.output import (NOTE_CALL, OBJECTIVE_CALL, OutputError,  # noqa: E402
                              _planner_lines, parse_tool_call,
                              validate_tool_call)
from pokellmon.prompts import TOOL_SETS  # noqa: E402
from sft_data_check import Scanner, contamination, eval_prompts  # noqa: E402
from sft_mix_stats import (  # noqa: E402
    parse_weights, settings_key, settings_label, shares, signal_totals,
    switch_settings)

HELD_OUT_PATTERNS = {
    9: re.compile(r"\b(team\s+rocket|team\s+magma|team\s+aqua|silph|saffron|"
                  r"story\s+flag|event\s+flag|plot\s+event)\b", re.I),
    13: re.compile(r"\b(flash|hm0?5|dark\s+cave|pitch[- ]black)\b", re.I),
    21: re.compile(r"\b(safari\s+zone|safari\s+ball|articuno|zapdos|moltres|"
                   r"mewtwo|legendary|snorlax|poke\s*flute)\b", re.I),
    22: re.compile(r"\b(old\s+rod|good\s+rod|super\s+rod|fishing|fish\s+for)\b",
                   re.I),
    29: re.compile(r"\b(itemfinder|dowsing|hidden\s+item|item\s+finder)\b",
                   re.I),
    32: re.compile(r"\b(trade\s+your|trade\s+me|for\s+your\s+\w+|\bjynx\b|"
                   r"\bpoliwhirl\b|farfetch)\b", re.I),
    35: re.compile(r"\b(spin\s+tile|ice\s+slide|boulder\s+puzzle|"
                   r"switch\s+puzzle|puzzle\s+room)\b", re.I),
    38: re.compile(r"\b(time\s+of\s+day|daily\s+event|clock\s+set|"
                   r"plant\s+berries|harvest\s+berries|shoal\s+cave|tide)\b",
                   re.I),
    39: re.compile(r"\b(sandstorm|hailstorm|ash\s+cloud|weather\s+effect|"
                   r"go[- ]goggles|mirage\s+island)\b", re.I),
    43: re.compile(r"\b(pickup|illuminate|stench|synchronize|cleanse\s+tag|"
                   r"black\s+flute|white\s+flute)\b", re.I),
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def load(mix: Path) -> list[dict]:
    meta_rows = read_jsonl(mix / "meta.jsonl")
    metas = {(m["split"], m["index"]): m for m in meta_rows}
    if len(metas) != len(meta_rows):
        raise SystemExit(f"{mix}: duplicate (split, index) in meta.jsonl")
    rows = []
    for split in ("train", "val"):
        for index, example in enumerate(read_jsonl(mix / f"{split}.jsonl")):
            meta = metas.get((split, index))
            if meta is None:
                raise SystemExit(f"{mix}: no meta for {split} row {index}")
            messages = example.get("messages") or []
            rows.append({
                "split": split, "index": index,
                "source": meta.get("source"), "origin": meta.get("origin"),
                "seed": meta.get("seed"), "id": meta.get("id"),
                "prompt": messages[0]["content"] if messages else "",
                "reply": messages[1]["content"] if len(messages) > 1 else "",
                "messages": messages, "meta": meta,
            })
    if len(rows) != len(meta_rows):
        raise SystemExit(f"{mix}: {len(meta_rows)} meta lines for "
                         f"{len(rows)} rows")
    return rows


# -- audits -----------------------------------------------------------------

def format_audit(rows: list[dict], mix: Path) -> list:
    problems = []
    for row in rows:
        messages = row["messages"]
        if not isinstance(messages, list) or len(messages) != 2:
            problems.append((row["split"], row["index"], "messages != 2"))
            continue
        if [m.get("role") for m in messages] != ["user", "assistant"]:
            problems.append((row["split"], row["index"], "bad roles"))
        if not all(isinstance(m.get("content"), str) and m["content"].strip()
                   for m in messages):
            problems.append((row["split"], row["index"], "empty content"))
        meta = row["meta"]
        if meta.get("split") != row["split"] or meta.get("index") != row["index"]:
            problems.append((row["split"], row["index"], "meta split/index"))
        if meta.get("source") != row["source"]:
            problems.append((row["split"], row["index"], "meta source"))
    return problems


def seed_audit(rows: list[dict]) -> list:
    return [row["seed"] for row in rows if is_eval_seed(row["seed"])]


def name_audit(rows: list[dict], scanner: Scanner) -> list:
    problems = []
    for row in rows:
        body = row["prompt"].removeprefix(PLANNER_STYLE_INSTRUCTION)
        hits = contamination(scanner, body, row["reply"])
        if hits:
            problems.append((row["source"], row["seed"], hits[:5]))
    return problems


def planner_grammar(reply: str) -> list[str]:
    calls = []
    for raw in _planner_lines(reply):
        text = raw.strip()
        while text and text[-1] in ";.":
            text = text[:-1].rstrip()
        if text.startswith(("set_target(", "set_objective(")) \
                or NOTE_CALL.match(text):
            calls.append(text)
    notes = [text for text in calls if NOTE_CALL.match(text)]
    calls = [text for text in calls if not NOTE_CALL.match(text)]
    errors = []
    if notes and not (NOTE_CALL.match(notes[0]).group(1)
                      or NOTE_CALL.match(notes[0]).group(2) or "").strip():
        errors.append("empty note")
    if not calls:
        return errors + ["no set_target line"]
    if len(calls) > 2:
        return errors + ["more than set_objective then set_target"]
    if len(calls) == 2 and not OBJECTIVE_CALL.match(calls[0]):
        errors.append(f"bad set_objective: {calls[0][:60]}")
    if not calls[-1].startswith("set_target("):
        return errors + ["the last call is not set_target"]
    try:
        call = parse_tool_call(calls[-1])
    except OutputError as exc:
        return errors + [str(exc)]
    if call.name != "set_target":
        errors.append(f"expected set_target, got {call.name}")
    if not 1 <= len(call.args) <= 3:
        errors.append(f"set_target takes 1-3 labels, got {len(call.args)}")
    if not all(isinstance(arg, str) and arg.strip() for arg in call.args):
        errors.append("set_target takes quoted labels")
    return errors


def tool_grammar(reply: str, situation: str) -> list[str]:
    offered = TOOL_SETS.get(situation)
    if offered is None:
        return [f"unknown situation {situation!r}"]
    _, error = validate_tool_call(reply, situation=situation, offered=offered)
    return [] if error is None else [error]


def grammar_audit(rows: list[dict]) -> list:
    problems = []
    for row in rows:
        if row["source"] == "planner":
            errors = planner_grammar(row["reply"])
        elif row["source"] == "decode":
            errors = [] if dv.parse(row["reply"]) is not None else [
                "decode line does not parse"]
        else:
            errors = tool_grammar(row["reply"],
                                  row["meta"].get("situation", ""))
        if errors:
            problems.append((row["source"], row["seed"], errors[:3]))
    return problems


def decode_lines_audit(rows: list[dict], expect: str) -> list:
    """Planner replies violating the arm's decode-line contract."""
    bad = []
    for row in rows:
        if row["source"] != "planner":
            continue
        reply = row["reply"]
        has_line = any(line.strip().lower().startswith("decode:")
                       for line in reply.splitlines())
        parsed = dv.parse(reply) if has_line else None
        first_ok = first_nonempty_line(reply).lower().startswith("decode:") \
            and parsed is not None
        if expect == "b":
            if not first_ok:
                bad.append((row["source"], row["seed"], row["index"],
                            "missing/unparseable decode line"))
        else:
            if has_line or parsed is not None:
                bad.append((row["source"], row["seed"], row["index"],
                            "decode line present in v6a"))
    return bad


def decode_substring_audit(rows: list[dict]) -> list:
    """Any ``decode:`` substring in a v6a prompt, reply or meta value."""
    bad = []
    for row in rows:
        prompt_hit = "decode:" in row["prompt"].lower()
        reply_hit = "decode:" in row["reply"].lower()
        meta_hit = "decode:" in json.dumps(row["meta"]).lower()
        if prompt_hit or reply_hit or meta_hit:
            bad.append((row["split"], row["index"], row["source"],
                        "prompt" if prompt_hit else "",
                        "reply" if reply_hit else "",
                        "meta" if meta_hit else ""))
    return bad


def decode_rows_audit(rows: list[dict]) -> list:
    bad = []
    for row in rows:
        if row["source"] != "decode":
            continue
        parsed = dv.parse(row["reply"])
        if parsed is None or not first_nonempty_line(
                row["reply"]).lower().startswith("decode:"):
            bad.append((row["source"], row["seed"], "decode line does not parse"))
    return bad


def equal_kinds_audit(rows: list[dict]) -> dict:
    decode = [row for row in rows if row["source"] == "decode"]
    counts = Counter(row["meta"].get("kind") for row in decode)
    if not decode:
        return {"ok": True, "counts": {}, "n": 0, "per_kind": None}
    vals = set(counts.values())
    return {"ok": len(vals) == 1, "counts": dict(sorted(
        counts.items(), key=lambda kv: (str(kv[0])))), "n": len(decode),
        "per_kind": next(iter(vals)) if len(vals) == 1 else None}


def heldout_kinds_audit(rows: list[dict]) -> list:
    problems = []
    for row in rows:
        if row["source"] == "decode":
            kind = row["meta"].get("kind")
            if kind in HELD_OUT_KINDS:
                problems.append((row["id"], f"decode kind {kind}"))
        elif row["source"] == "planner":
            if row["meta"].get("held_out_kind") is not None:
                problems.append((row["id"], f"meta held_out_kind "
                                            f"{row['meta']['held_out_kind']}"))
            clues = " \n ".join(clue_texts_from_prompt(row["prompt"]))
            for kind, pattern in HELD_OUT_PATTERNS.items():
                if pattern.search(clues):
                    problems.append((row["id"], f"prompt held-out kind {kind}"))
                    break
    return problems


def eval_audit(rows: list[dict]) -> list:
    evals = eval_prompts()
    return [(row["source"], row["seed"]) for row in rows
            if hashlib.sha256(row["prompt"].encode()).hexdigest() in evals]


def split_audit(rows: list[dict]) -> list:
    train = {(row["source"], row["seed"]) for row in rows
             if row["split"] == "train"}
    val = {(row["source"], row["seed"]) for row in rows
           if row["split"] == "val"}
    leaks = sorted(train & val)
    # also scenario id for decode rows
    train_ids = {row["id"] for row in rows
                 if row["source"] == "decode" and row["split"] == "train"}
    val_ids = {row["id"] for row in rows
               if row["source"] == "decode" and row["split"] == "val"}
    leaks += sorted((("decode", sid) for sid in train_ids & val_ids))
    return leaks


def heldout_hash_audit(rows: list[dict], hashes: set[str]) -> list:
    problems = []
    for row in rows:
        texts = clue_texts_from_prompt(row["prompt"])
        hits = [h for h in (text_hash(t) for t in texts) if h in hashes]
        if hits:
            problems.append((row["source"], row["seed"], hits[:2]))
    return problems


def planner_share_audit(rows: list[dict], limit: float) -> float | None:
    acting = [row for row in rows if row["source"] in ACTING_SOURCES]
    if not acting:
        return 0.0
    share = sum(row["source"] == "planner" for row in acting) / len(acting)
    return share if share > limit + 1e-9 else None


def quest_share_audit(rows: list[dict], limit: float) -> float | None:
    planner = [row for row in rows if row["source"] == "planner"]
    if not planner:
        return 0.0
    quest = sum(bool(row["meta"].get("quest_text")) for row in planner)
    share = quest / len(planner)
    return share if share > limit + 1e-9 else None


def npc_names_audit(rows: list[dict]) -> list:
    """Planner rows that do not record NPC_NAMES=true in switch metadata."""
    bad = []
    for row in rows:
        if row["source"] != "planner":
            continue
        switches = row["meta"].get("switches") or {}
        if switches.get("npc_names") is not True:
            bad.append((row["source"], row["seed"], row["index"],
                        switches.get("npc_names")))
    return bad


def switch_audit(rows: list[dict]) -> list:
    acting = [row for row in rows if row["source"] != "decode"]
    counts = Counter(settings_key(switch_settings(row["meta"]))
                     for row in acting)
    if len(counts) <= 1:
        return []
    main = counts.most_common(1)[0][0]
    return [row for row in acting
            if settings_key(switch_settings(row["meta"])) != main]


class Check:
    def __init__(self) -> None:
        self.ok = True

    def add(self, label: str, good: bool, detail: str) -> None:
        self.ok = self.ok and good
        print(f"{label:18} {'PASS' if good else 'FAIL'} {detail}")


def planted(check: Check, label: str, audit, rows: list[dict], bad,
            say=lambda found: str(found[:3])) -> None:
    extra = bad if isinstance(bad, list) else [bad]
    real = audit(rows)
    red = audit(rows + extra)
    check.add(label, not real and bool(red),
              f"{len(real)} in the mix"
              + (f" {say(real)}" if real else "")
              + f"; planted: " + (say(red) if red else
                                  "MISSED (the check is broken)"))


def an_eval_prompt() -> str:
    # use the decode v1 sample / eval prompt fallback
    for line in (ROOT / "states/eval/v2_points.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        for variant in json.loads(line)["variants"].values():
            if variant.get("prompt"):
                return variant["prompt"]
    raise SystemExit("no eval prompt found")


def one_heldout_clue() -> str:
    path = ROOT / "states/eval/decode_v1/reworded.jsonl"
    row = json.loads(path.read_text().splitlines()[0])
    return row["line"]["text"]


def token_summary(rows: list[dict], args, check: Check) -> dict:
    tok, encode = load_tokenizer(args.tokenizer, args.hf_home, False)
    cache: dict[tuple[str, str], dict] = {}
    counts: list[dict] = []
    for row in rows:
        key = (row["prompt"], row["reply"])
        if key not in cache:
            cache[key] = token_counts(row["prompt"], row["reply"], encode, tok)
        counts.append(cache[key])
    stats: dict[str, dict] = {}
    for source in sorted({row["source"] for row in rows}):
        vals = [c for row, c in zip(rows, counts) if row["source"] == source]
        stats[source] = {
            "n": len(vals),
            "prompt_med": sorted(v["prompt"] for v in vals)[len(vals) // 2],
            "reply_med": sorted(v["reply"] for v in vals)[len(vals) // 2],
            "total_max": max(v["total"] for v in vals),
            "total_sum": sum(v["total"] for v in vals),
        }
    train_tokens = sum(c["total"] for row, c in zip(rows, counts)
                       if row["split"] == "train")
    all_max = max((c["total"] for c in counts), default=0)
    over = sum(c["total"] > args.max_seq_len for c in counts)
    steps = math.ceil(sum(row["split"] == "train" for row in rows)
                      / max(1, args.grad_accum))
    print("tokens per source (Qwen3.5-9B, thinking off):")
    for source, st in stats.items():
        print(f"  {source:9} n={st['n']:5} prompt_med={st['prompt_med']:5} "
              f"reply_med={st['reply_med']:4} max={st['total_max']:5} "
              f"sum={st['total_sum']:,}")
    hours = steps * args.sec_per_step / 3600.0
    usd = hours * args.gpu_usd_per_h
    print(f"tokens/epoch: train {train_tokens:,} | {steps} steps/epoch at "
          f"grad_accum {args.grad_accum}; {hours:.2f} h/epoch and "
          f"${usd:.2f}/epoch at {args.sec_per_step:g} s/step, "
          f"${args.gpu_usd_per_h:g}/h")
    check.add("tokens_fit", over == 0,
              f"max {all_max} tokens; {over} row(s) over --max-seq-len "
              f"{args.max_seq_len}")
    return {"train_tokens_per_epoch": train_tokens, "steps": steps,
            "hours": hours, "usd": usd, "max": all_max, "by_source": stats}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mix", type=Path,
                        default=ROOT / "states/sft/mix/v6b")
    parser.add_argument("--expect", choices=("auto", "a", "b"), default="auto")
    parser.add_argument("--allow-mixed-switches", action="store_true")
    parser.add_argument("--allow-missing-v2-hashes", action="store_true")
    parser.add_argument("--planner-share", type=float, default=0.45)
    parser.add_argument("--quest-max-share", type=float, default=0.35)
    parser.add_argument("--val-min-decode-bank", type=int, default=40)
    parser.add_argument("--heldout-v1", type=Path,
                        default=ROOT / "states/eval/decode_v1/heldout_hashes.txt")
    parser.add_argument("--heldout-v2", type=Path,
                        default=ROOT / "states/eval/decode_v2/heldout_hashes.txt")
    parser.add_argument("--source-weights", default="battle=1.5")
    parser.add_argument("--loss-per-row", action="store_true", default=True)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--hf-home", type=Path, default=ROOT / "scratch/hf")
    parser.add_argument("--no-tokens", action="store_true")
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--sec-per-step", type=float, default=5.6)
    parser.add_argument("--gpu-usd-per-h", type=float, default=0.446)
    args = parser.parse_args()

    rows = load(args.mix)
    decode_source_rows = [r for r in rows if r["source"] == "decode"]
    expect = args.expect
    if expect == "auto":
        planner_rows = [r for r in rows if r["source"] == "planner"]
        any_decode = any(first_nonempty_line(r["reply"]).lower()
                         .startswith("decode:") for r in planner_rows)
        expect = "b" if any_decode else "a"
    print(f"mix: {args.mix} ({expect}) {len(rows)} rows "
          f"({sum(r['split'] == 'train' for r in rows)} train, "
          f"{sum(r['split'] == 'val' for r in rows)} val)")
    print(f"{'source':9} {'rows':>6} {'train':>6} {'val':>5}")
    for source in ("planner", "battle", "executor", "decode"):
        part = [r for r in rows if r["source"] == source]
        if part:
            print(f"{source:9} {len(part):6} "
                  f"{sum(r['split'] == 'train' for r in part):6} "
                  f"{sum(r['split'] == 'val' for r in part):5}")
    acting = [r for r in rows if r["source"] in ACTING_SOURCES]
    if acting:
        print("acting shares: " + ", ".join(
            f"{s} {sum(r['source'] == s for r in acting) / len(acting):.1%}"
            for s in ACTING_SOURCES))
    planner = [r for r in rows if r["source"] == "planner"]
    if planner:
        quest = sum(bool(r["meta"].get("quest_text")) for r in planner)
        heal = sum(r["meta"].get("decode_goal") == PARTY_HEAL_GOAL
                   for r in planner)
        none = sum(r["meta"].get("decode_verb") == "none" for r in planner)
        decorated = [r for r in planner
                     if not is_new_origin(r["origin"])]
        dec_heal = sum(r["meta"].get("decode_goal") == PARTY_HEAL_GOAL
                       for r in decorated)
        print(f"planner: quest {quest}/{len(planner)} ({quest / len(planner):.1%}), "
              f"party-heal decode {heal}/{len(planner)} "
              f"({heal / len(planner):.1%}; decorated "
              f"{dec_heal}/{len(decorated)} "
              f"{dec_heal / max(1, len(decorated)):.1%}), "
              f"none-line {none}/{len(planner)} "
              f"({none / len(planner):.1%})")
    eq = equal_kinds_audit(rows)
    if eq["n"]:
        print(f"decode-bank: {eq['n']} rows, kinds {len(eq['counts'])}, "
              f"per kind {eq['per_kind'] if eq['ok'] else 'UNEQUAL'}")
    for name in ("strategic", "low_hp", "decode_bank"):
        sub = [r for r in rows if r["meta"].get("slice") == name]
        print(f"val slice {name}: all {len(sub)} train "
              f"{sum(r['split'] == 'train' for r in sub)} val "
              f"{sum(r['split'] == 'val' for r in sub)}")
    print("prompt switches (acting): " + "; ".join(
        f"{k}: {v}" for k, v in Counter(
            settings_label(switch_settings(r["meta"]))
            for r in acting).most_common()))
    if planner:
        npc = Counter((r["meta"].get("switches") or {}).get("npc_names")
                      for r in planner)
        print("NPC_NAMES (planner): " + "; ".join(
            f"{k}: {v}" for k, v in npc.most_common()))

    check = Check()
    # format
    fmt = format_audit(rows, args.mix)
    check.add("format", not fmt, f"{len(fmt)} format problem(s)"
              + (f" {fmt[:3]}" if fmt else ""))
    scanner = Scanner()
    planted(check, "no_eval_seeds", seed_audit, rows,
            {"source": "planner", "seed": 900001},
            say=lambda found: f"seeds {found[:3]}")
    planted(check, "no_real_names", lambda rs: name_audit(rs, scanner), rows,
            {"source": "planner", "seed": 0, "prompt": "probe",
             "reply": "Head to BROCK in Pewter City."})
    planted(check, "replies_parse", grammar_audit, rows,
            {"source": "battle", "seed": 0, "reply": "fight(",
             "meta": {"situation": "battle_menu"}})
    # decode line contract
    dl_bad = decode_lines_audit(rows, expect)
    check.add("decode_lines", not dl_bad,
              f"expect v6{expect}: {len(dl_bad)} violating planner reply/replies"
              + (f" {dl_bad[:3]}" if dl_bad else ""))
    if expect == "b":
        bad_row = dict(rows[0], source="planner", split="train", seed=0,
                       reply="no decode line\nset_target(\"N1\")")
        planted(check, "decode_lines_planted",
                lambda rs: decode_lines_audit(rs, "b"), rows, bad_row,
                say=lambda found: f"{len(found)} bad")
        if not decode_source_rows:
            check.add("decode_rows_present", False, "v6b needs decode-bank rows")
        else:
            check.add("decode_rows_present", True,
                      f"{len(decode_source_rows)} rows")
    else:
        bad_row = dict(rows[0], source="planner", split="train", seed=0,
                       reply="decode: goal=-; need=-; step=none -; from=-; "
                             "closes=-\nprose\nset_target(\"N1\")")
        planted(check, "decode_lines_planted",
                lambda rs: decode_lines_audit(rs, "a"), rows, bad_row,
                say=lambda found: f"{len(found)} bad")
        sub_bad = decode_substring_audit(rows)
        check.add("no_decode_text", not sub_bad,
                  f"{len(sub_bad)} row(s) with a 'decode:' substring in "
                  "prompt/reply/meta"
                  + (f" {sub_bad[:3]}" if sub_bad else ""))
        planted(check, "no_decode_text_planted",
                decode_substring_audit, rows,
                {"source": "planner", "split": "train", "index": 0,
                 "prompt": 'You aimed to: "decode: goal=-; need=-; step=none -; '
                           'from=-; closes=-".',
                 "reply": "ok", "meta": {}})
        if not decode_source_rows:
            check.add("decode_rows_absent", True,
                      "0 decode-bank rows (default v6a; use "
                      "--v6a-include-decode-bank for the other option)")
    if decode_source_rows:
        dr_bad = decode_rows_audit(rows)
        check.add("decode_rows_parse", not dr_bad,
                  f"{len(decode_source_rows)} decode-bank rows; "
                  f"{len(dr_bad)} bad")
        check.add("decode_kinds_equal", eq["ok"],
                  f"per-kind {eq['per_kind']} over {len(eq['counts'])} kinds")
        bad_kind = dict(decode_source_rows[0], meta=dict(
            decode_source_rows[0]["meta"],
            kind=next(k for k in sorted(eq["counts"]) if k !=
                      decode_source_rows[0]["meta"].get("kind"))))
        planted(check, "decode_kinds_planted",
                lambda rs: [] if equal_kinds_audit(rs)["ok"]
                else [equal_kinds_audit(rs)], rows, bad_kind,
                say=lambda res: f"unequal: {res[0]['per_kind']}")
    hk_bad = heldout_kinds_audit(rows)
    check.add("heldout_kinds", not hk_bad,
              f"{len(hk_bad)} violation(s)" + (f" {hk_bad[:3]}" if hk_bad else ""))
    planted(check, "heldout_kinds_planted", heldout_kinds_audit, rows,
            {"source": "decode", "id": "bad", "prompt": "",
             "meta": {"kind": 13}})
    planted(check, "not_eval_prompt", eval_audit, rows,
            {"source": "planner", "seed": 0, "prompt": an_eval_prompt()},
            say=lambda found: f"{found[:3]}")
    other = ("val" if rows and rows[0]["split"] == "train" else "train")
    planted(check, "split_disjoint", split_audit, rows,
            dict(rows[0], split=other) if rows else
            {"source": "planner", "seed": 0, "split": "train"})
    planted(check, "meta_fields", lambda rs: [
        r for r in rs if r["meta"].get("split") != r["split"]
        or r["meta"].get("source") != r["source"]], rows,
        dict(rows[0], meta={}) if rows else
        {"source": "planner", "seed": 0, "split": "train", "index": 0,
         "meta": {}},
        say=lambda found: f"{len(found)} bad meta rows")
    # heldout hashes
    hashes: set[str] = set()
    hash_status = []
    for label, path, required in (("v1", args.heldout_v1, True),
                                  ("v2", args.heldout_v2, False)):
        if path.is_file():
            found = {ln.strip().lower() for ln in path.read_text().splitlines()
                     if ln.strip()}
            hashes |= found
            hash_status.append(f"{label} {len(found)}")
        else:
            hash_status.append(f"{label} MISSING")
            if required:
                check.add("heldout_hash_file", False, f"missing {path}")
            elif not args.allow_missing_v2_hashes:
                check.add("heldout_hash_file", False,
                          f"missing {path} (pass --allow-missing-v2-hashes)")
    if args.heldout_v2.is_file() or args.allow_missing_v2_hashes:
        check.add("heldout_hash_file", True,
                  f"hashes: {', '.join(hash_status)}"
                  + (" (v2 missing allowed)" if not args.heldout_v2.is_file()
                     else ""))
    hh_bad = heldout_hash_audit(rows, hashes)
    check.add("heldout_hashes", not hh_bad,
              f"{len(hh_bad)} row(s) with a held-out clue hash"
              + (f" {hh_bad[:3]}" if hh_bad else ""))
    if hashes:
        clue = one_heldout_clue()
        planted(check, "heldout_hash_planted", lambda rs: heldout_hash_audit(
            rs, hashes), rows,
            {"source": "planner", "seed": 0,
             "prompt": f'== CLUES ==\nC1 [x] sign: "{clue}"'})
    # caps
    ps = planner_share_audit(rows, args.planner_share)
    check.add("planner_share", ps is None,
              "acting planner share "
              f"{sum(r['source'] == 'planner' for r in acting) / max(1, len(acting)):.1%} "
              f"(max {args.planner_share:.0%})"
              + (f" OVER {ps:.1%}" if ps else ""))
    qs = quest_share_audit(rows, args.quest_max_share)
    check.add("quest_share", qs is None,
              "quest/planner share "
              f"{sum(bool(r['meta'].get('quest_text')) for r in planner) / max(1, len(planner)):.1%} "
              f"(max {args.quest_max_share:.0%})"
              + (f" OVER {qs:.1%}" if qs else ""))
    # NPC names metadata
    npc_bad = npc_names_audit(rows)
    check.add("npc_names_meta", not npc_bad,
              f"{len(npc_bad)} planner row(s) without NPC_NAMES=true"
              + (f" {npc_bad[:3]}" if npc_bad else ""))
    # prompt switches
    sw_bad = switch_audit(rows)
    if args.allow_mixed_switches:
        counts = Counter(settings_label(switch_settings(r["meta"]))
                         for r in acting)
        check.add("prompt_switches", True,
                  "ALLOWED MIXED: " + "; ".join(
                      f"{k}: {v}" for k, v in counts.most_common())
                  + " (regenerate off-switch rows before final run)")
    else:
        planted(check, "prompt_switches", switch_audit, rows,
                {"source": "planner", "seed": 0, "prompt": "probe",
                 "reply": "ok", "split": "train",
                 "meta": {"switches": {"show_status": True}}},
                say=lambda found: f"{len(found)} rows differ")
    # val decode-bank slice
    if expect == "b" or decode_source_rows:
        val_dec = sum(r["split"] == "val" and r["source"] == "decode"
                      for r in rows)
        check.add("val_decode_bank", val_dec >= args.val_min_decode_bank,
                  f"{val_dec} val decode-bank rows "
                  f"(min {args.val_min_decode_bank})")
    # loss signal print
    items = [{"source": r["source"], "slice": r["meta"].get("slice"),
              "tokens": 0} for r in rows if r["split"] == "train"]
    totals = signal_totals(items, parse_weights(args.source_weights),
                           per_row=True)
    share = shares(totals)
    print("loss signal (per-row mean, weights "
          + (args.source_weights or "none") + "): "
          + ", ".join(f"{k} {v:.1%}" for k, v in share.items()
                      if not k.startswith("slice:")))
    if not args.no_tokens:
        token_summary(rows, args, check)
    print(f"{len(rows)} rows: "
          f"{sum(r['split'] == 'train' for r in rows)} train, "
          f"{sum(r['split'] == 'val' for r in rows)} val")
    print("ALL PASS" if check.ok else "FAILURES")
    return 0 if check.ok else 1


if __name__ == "__main__":
    sys.exit(main())
