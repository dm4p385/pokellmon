#!/usr/bin/env python3
"""Re-format the decode bank as planner-style prompts (v3_ps).

Input : states/sft/decode_bank_v3_labels/rows.jsonl (never modified)
Output: states/sft/decode_bank_v3_ps/rows.jsonl
        states/sft/decode_bank_v3_ps/audit_sample.jsonl
        states/sft/decode_bank_v3_ps/report.json / report.txt

80% of rows per (kind, split) stratum, selected deterministically by sha256 of
the row id, get a short planner-style prompt (short decode instruction + the
== SITUATION == / == OPEN QUESTS == / == CHECKLIST == / == CLUES == /
== RECENT == sections in planner format).  The other 20% keep the original
prompt byte-for-byte as decode-eval v1/v2 coverage.  Replies are never
changed.  A planner-style row is reverted to original style if the reformat
drops anything truth relies on (info rule).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from pokellmon import decode_v2 as dv  # noqa: E402

IN_PATH = ROOT / "states/sft/decode_bank_v3_labels/rows.jsonl"
OUT_DIR = ROOT / "states/sft/decode_bank_v3_ps"
OUT_PATH = OUT_DIR / "rows.jsonl"
V2_HASHES = ROOT / "states/eval/decode_v2/heldout_hashes.txt"
V1_HASHES = ROOT / "states/eval/decode_v1/heldout_hashes.txt"
HELDOUT_KINDS = {9, 13, 21, 22, 29, 32, 35, 38, 39, 43}
PLANNER_SHARE = 0.8

INSTRUCTION = (
    "Plan one step for an agent playing Pokemon FireRed. Reply with exactly "
    "one line: decode: goal=<what the game wants the player to do now, a few "
    "words>; need=<one precondition not met yet, or ->; step=<verb> <object>; "
    "from=<clue id or ->; closes=<open quest id or ->\n"
    "Verbs (one only): go, talk, interact, use, heal, fight, catch, switch, "
    "run, answer, pick, name, buy, store, withdraw, none. Copy the step object "
    "from the situation (a checklist label like N1 or D1, or a person, place, "
    "item, move or option as shown). from is a CLUES id only; closes is an "
    "OPEN QUESTS id only; use - when empty. need never names something already "
    "in the Bag or party.\n"
    "If nothing asks for anything, write: decode: goal=-; need=-; "
    "step=none -; from=-; closes=-\n"
)


# ------------------------------------------------------------------ helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checklist_display_name(entry: dict) -> str:
    """Name shown on a person checklist line: text after the coords, before
    any '· role' suffix."""
    text = str(entry.get("text") or "")
    m = re.match(r"^\([^)]*\)\s*(.*)$", text)
    rest = (m.group(1) if m else text).strip()
    return rest.split("·")[0].strip()


def _tokens_upper(text: str) -> set[str]:
    return set(dv.norm(text).split())


def match_person_label(speaker: str, checklist: list[dict]) -> str | None:
    """Checklist label of the person line whose display name matches the
    clue speaker (exact, or one token set is a subset of the other, e.g.
    'NURSE SNERDFES' vs 'SNERDFES')."""
    stoks = _tokens_upper(speaker)
    if not stoks:
        return None
    for entry in checklist:
        if entry.get("kind") != "person":
            continue
        name = checklist_display_name(entry)
        dtoks = _tokens_upper(name)
        if not dtoks:
            continue
        if stoks == dtoks or stoks <= dtoks or dtoks <= stoks:
            return entry.get("label")
    return None


def format_clue(clue: dict, checklist: list[dict], sign_labels: list[str]) -> str:
    cid = clue.get("id", "?")
    where = clue.get("where") or "?"
    speaker = clue.get("speaker")
    text = str(clue.get("text") or "")
    speaker = str(speaker).strip() if speaker not in (None, "") else ""
    if speaker.upper() == "SIGN":
        if sign_labels:
            return f'{cid} [{where}] sign {sign_labels[0]}: "{text}"'
        return f'{cid} [{where}] sign: "{text}"'
    if not speaker:
        return f'{cid} [{where}] person: "{text}"'
    name = speaker
    prefix = f"{name}:"
    body = text if text.startswith(prefix) else f"{name}: {text}"
    label = match_person_label(speaker, checklist)
    if label:
        return f'{cid} [{where}] person {label} ({name}): "{body}"'
    return f'{cid} [{where}] person ({name}): "{body}"'


def render_planner_prompt(context: dict) -> str:
    c = context
    checklist = c.get("checklist") or []
    sign_labels = [e.get("label") for e in checklist
                   if e.get("kind") == "sign" and e.get("label")]
    lines = [INSTRUCTION.rstrip("\n"), "", "== SITUATION =="]
    lines.append(f"Location: {c.get('place', '?')}")
    lines.append("Party: " + (" | ".join(c.get("party") or []) or "none"))
    lines.append("Bag: " + (", ".join(c.get("bag") or []) or "empty"))
    # The planner prompt has no Money line, so it is omitted here too.
    lines.append(f"Badges: {c.get('badges', 0)}")
    if c.get("open_quests"):
        lines += ["", "== OPEN QUESTS =="]
        lines += [f"{q['id']} {q['goal']} · need: {q.get('need') or '-'} · from {q.get('from') or '-'}"
                  for q in c["open_quests"]]
    if checklist:
        lines += ["", "== CHECKLIST =="]
        lines += [f"{p['label']:<3} {p['kind']:<8} {p.get('text', '')}".rstrip()
                  for p in checklist]
    lines += ["", "== CLUES =="]
    clue_lines = [format_clue(x, checklist, sign_labels)
                  for x in c.get("clues") or []]
    lines += clue_lines or ["none"]
    if c.get("recent"):
        lines += ["", "== RECENT =="] + list(c["recent"])
    return "\n".join(lines)


# ------------------------------------------------------------ planner choice
def planner_ids_by_stratum(rows: list[dict]) -> set[str]:
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        strata[(row.get("kind"), row.get("split"))].append(row)
    chosen: set[str] = set()
    for key, items in strata.items():
        ordered = sorted(items, key=lambda r: (
            hashlib.sha256(str(r.get("id")).encode()).hexdigest(), str(r.get("id"))))
        k = int(len(ordered) * PLANNER_SHARE + 0.5)
        chosen.update(r["id"] for r in ordered[:k])
    return chosen


# --------------------------------------------------------------- info rule
def context_name_tokens(context: dict) -> set[str]:
    """Lowercase tokens of names/labels/items the context introduces."""
    out: set[str] = set()

    def add(text: str):
        out.update(dv.norm(text).split())

    add(str(context.get("place") or ""))
    add(str(context.get("money") if context.get("money") is not None else ""))
    for item in context.get("bag") or []:
        add(re.sub(r"\s*x\d+$", "", str(item)))
    for member in context.get("party") or []:
        add(str(member))
    for entry in context.get("checklist") or []:
        add(str(entry.get("label") or ""))
        add(checklist_display_name(entry))
        add(str(entry.get("text") or ""))
    for clue in context.get("clues") or []:
        add(str(clue.get("id") or ""))
        add(str(clue.get("where") or ""))
        add(str(clue.get("speaker") or ""))
    for quest in context.get("open_quests") or []:
        add(str(quest.get("id") or ""))
        add(str(quest.get("from") or ""))
        add(str(quest.get("goal") or ""))
        add(str(quest.get("need") or ""))
    return {t for t in out if t}


def phrase_in(prompt_norm: str, value: str) -> bool:
    needle = dv.norm(value)
    if not needle:
        return True
    return f" {needle} " in f" {prompt_norm} "


def info_rule_ok(row: dict, prompt: str) -> list[str]:
    """Everything truth relies on (object, need, name tokens in goal, from and
    closes ids) must still appear in the new prompt."""
    c, t = row["context"], row["truth"]
    pnorm = dv.norm(prompt)
    ptoks = set(pnorm.split())
    names = context_name_tokens(c)
    missing: list[str] = []
    obj = t.get("object") or "-"
    if dv.norm(obj) not in ("", "-") and not phrase_in(pnorm, obj):
        # labels/items may appear with a role suffix or punctuation; fall back
        # to all tokens being present
        if not all(tok in ptoks for tok in dv.norm(obj).split()):
            missing.append(f"object:{obj}")
    need = t.get("need") or "-"
    if dv.norm(need) not in ("", "-") and not phrase_in(pnorm, need):
        if not all(tok in ptoks for tok in dv.norm(need).split()):
            missing.append(f"need:{need}")
    for tok in dv.norm(t.get("goal") or "").split():
        if tok in names and tok not in ptoks:
            missing.append(f"goal:{tok}")
    frm = t.get("from") or "-"
    if dv.norm(frm) not in ("", "-"):
        clue_ids = {x.get("id") for x in c.get("clues") or []}
        if frm not in clue_ids or not phrase_in(pnorm, frm):
            missing.append(f"from:{frm}")
    closes = t.get("closes") or "-"
    if dv.norm(closes) not in ("", "-"):
        quest_ids = {q.get("id") for q in c.get("open_quests") or []}
        if closes not in quest_ids or not phrase_in(pnorm, closes):
            missing.append(f"closes:{closes}")
    return missing


# ------------------------------------------------------------- eval guard
def clue_hash(text: str) -> str:
    normalised = " ".join(str(text or "").lower().split())
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def load_hashes(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {ln.strip().lower() for ln in path.read_text().splitlines() if ln.strip()}


def eval_guard(rows: list[dict], v2_hashes: set[str], v1_hashes: set[str]) -> dict:
    combined = v2_hashes | v1_hashes
    hits_v2 = hits_all = hashed_clues = 0
    for row in rows:
        for clue in (row.get("context") or {}).get("clues") or []:
            hashed_clues += 1
            h = clue_hash(clue.get("text", ""))
            if h in v2_hashes:
                hits_v2 += 1
            if h in combined:
                hits_all += 1
    kind_violations = sorted({int(r.get("kind")) for r in rows
                              if int(r.get("kind")) in HELDOUT_KINDS})
    rows_bad_kind = sum(1 for r in rows if int(r.get("kind")) in HELDOUT_KINDS)
    return {
        "rows": len(rows),
        "clues_hashed": hashed_clues,
        "v2_hash_count": len(v2_hashes),
        "v1_hash_count": len(v1_hashes),
        "combined_hash_count": len(combined),
        "v2_hash_hits": hits_v2,
        "combined_hash_hits": hits_all,
        "heldout_kinds": sorted(HELDOUT_KINDS),
        "layout_kind_violations": kind_violations,
        "rows_with_heldout_kind": rows_bad_kind,
        "ok": not (hits_v2 or hits_all or kind_violations),
    }


# -------------------------------------------------------------------- stats
def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    pos = 0.95 * (len(s) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def tok_est(text: str) -> float:
    return len(text) / 4.0


def token_stats(rows_before: list[dict], rows_after: list[dict]) -> dict:
    before = [tok_est(r["messages"][0]["content"]) for r in rows_before]
    after = [tok_est(r["messages"][0]["content"]) for r in rows_after]
    rep_before = sum(tok_est(r["messages"][1]["content"]) for r in rows_before)
    rep_after = sum(tok_est(r["messages"][1]["content"]) for r in rows_after)
    return {
        "method": "chars/4 (Qwen3.5-9B tokenizer not cached locally)",
        "prompt_tokens_before": {"median": round(statistics_median(before), 1),
                                 "p95": round(p95(before), 1),
                                 "total": round(sum(before), 1)},
        "prompt_tokens_after": {"median": round(statistics_median(after), 1),
                                "p95": round(p95(after), 1),
                                "total": round(sum(after), 1)},
        "reply_tokens": {"before": round(rep_before, 1), "after": round(rep_after, 1)},
        "bank_tokens_incl_reply_before": round(sum(before) + rep_before, 1),
        "bank_tokens_incl_reply_after": round(sum(after) + rep_after, 1),
        "reduction_pct_prompt_total": round(
            100.0 * (1 - sum(after) / sum(before)), 1) if sum(before) else 0.0,
    }


def statistics_median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    if not n:
        return 0.0
    mid = n // 2
    return s[mid] if n % 2 else 0.5 * (s[mid - 1] + s[mid])


# --------------------------------------------------------------------- main
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sha_before = sha256_file(IN_PATH)
    raw_text = IN_PATH.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    planner_ids = planner_ids_by_stratum(rows)

    out_rows: list[dict] = []
    reverted: list[dict] = []
    for row in rows:
        new_row = json.loads(json.dumps(row))
        user_msg, assistant_msg = new_row["messages"]
        reply_before = assistant_msg["content"]
        if row["id"] in planner_ids:
            prompt = render_planner_prompt(row["context"])
            missing = info_rule_ok(row, prompt)
            if missing:
                reverted.append({"id": row["id"], "kind": row["kind"],
                                 "missing": missing})
                new_row["prompt_style"] = "original"
            else:
                user_msg["content"] = prompt
                new_row["prompt_style"] = "planner"
        else:
            new_row["prompt_style"] = "original"
        out_rows.append(new_row)

    with OUT_PATH.open("w", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    sha_after = sha256_file(IN_PATH)

    # validation
    reply_errors = []
    parse_failures = []
    validate_failures = []
    parse_ok = 0
    for raw, out in zip(rows, out_rows):
        if raw["messages"][1]["content"] != out["messages"][1]["content"]:
            reply_errors.append(out["id"])
        reply = out["messages"][1]["content"]
        if dv.parse(reply) is None:
            parse_failures.append(out["id"])
        else:
            parse_ok += 1
        problems = dv.validate(out)
        if problems:
            validate_failures.append({"id": out["id"], "problems": problems})
    # info rule recheck on every final planner-style row
    style_info_fail = []
    for out in out_rows:
        if out["prompt_style"] == "planner":
            missing = info_rule_ok(out, out["messages"][0]["content"])
            if missing:
                style_info_fail.append({"id": out["id"], "missing": missing})

    v2_hashes, v1_hashes = load_hashes(V2_HASHES), load_hashes(V1_HASHES)
    guard_raw = eval_guard(rows, v2_hashes, v1_hashes)
    guard_out = eval_guard(out_rows, v2_hashes, v1_hashes)
    tokens = token_stats(rows, out_rows)

    style_counts = Counter(r["prompt_style"] for r in out_rows)
    strata = Counter()
    strata_planner = Counter()
    for r in rows:
        key = f"kind={r['kind']}|split={r['split']}"
        strata[key] += 1
    for r in out_rows:
        if r["prompt_style"] == "planner":
            strata_planner[f"kind={r['kind']}|split={r['split']}"] += 1
    per_kind = {}
    for k in sorted({r["kind"] for r in rows}):
        total = sum(1 for r in rows if r["kind"] == k)
        planned = sum(1 for r in out_rows
                      if r["kind"] == k and r["prompt_style"] == "planner")
        per_kind[k] = {"rows": total, "planner": planned,
                       "planner_share": round(planned / total, 3) if total else 0.0}
    per_split = {}
    for sp in sorted({r["split"] for r in rows}):
        total = sum(1 for r in rows if r["split"] == sp)
        planned = sum(1 for r in out_rows
                      if r["split"] == sp and r["prompt_style"] == "planner")
        per_split[sp] = {"rows": total, "planner": planned,
                         "planner_share": round(planned / total, 3) if total else 0.0}

    # audit sample: 10 planner-style across distinct kinds + 2 original-style
    audit_planner = []
    seen_kinds = set()
    for out, raw in zip(out_rows, rows):
        if out["prompt_style"] != "planner":
            continue
        if out["kind"] in seen_kinds:
            continue
        seen_kinds.add(out["kind"])
        audit_planner.append((out, raw))
        if len(audit_planner) >= 10:
            break
    audit_original = []
    for out, raw in zip(out_rows, rows):
        if out["prompt_style"] != "original":
            continue
        audit_original.append((out, raw))
        if len(audit_original) >= 2:
            break
    audit_rows = []
    for out, raw in audit_planner + audit_original:
        audit_rows.append({
            "id": out["id"], "kind": out["kind"], "split": out["split"],
            "prompt_style": out["prompt_style"],
            "prompt": out["messages"][0]["content"],
            "reply": out["messages"][1]["content"],
            "original_prompt": raw["messages"][0]["content"],
            "truth": out["truth"],
        })
    with (OUT_DIR / "audit_sample.jsonl").open("w", encoding="utf-8") as fh:
        for sample in audit_rows:
            fh.write(json.dumps(sample, ensure_ascii=False) + "\n")

    validation = {
        "input_sha256": sha_before,
        "input_unchanged": sha_before == sha_after,
        "rows": len(out_rows),
        "style_counts": dict(style_counts),
        "reverted_for_info_rule": reverted,
        "reverted_count": len(reverted),
        "info_rule_failures_on_final_planner": style_info_fail,
        "reply_hash_unchanged": not reply_errors,
        "reply_changed_rows": reply_errors,
        "parse_ok": parse_ok,
        "parse_failures": parse_failures,
        "decode_v2_validate_failures": validate_failures,
        "eval_guard_raw": guard_raw,
        "eval_guard_output": guard_out,
        "eval_guard_matches_labels_report": (
            guard_out["rows"] == 3539 and guard_out["clues_hashed"] == 4202
            and guard_out["v2_hash_hits"] == 0 and guard_out["combined_hash_hits"] == 0
            and guard_out["rows_with_heldout_kind"] == 0),
        "ok": (sha_before == sha_after and not reply_errors
               and not parse_failures and not validate_failures
               and not style_info_fail and guard_out["ok"]),
    }
    report = {
        "input": str(IN_PATH.relative_to(ROOT)),
        "output": str(OUT_PATH.relative_to(ROOT)),
        "validation": validation,
        "planner_share_target": PLANNER_SHARE,
        "per_kind": per_kind,
        "per_split": per_split,
        "per_stratum_share_min": round(min(
            strata_planner[k] / n for k, n in strata.items()), 3) if strata else 0,
        "per_stratum_share_max": round(max(
            strata_planner[k] / n for k, n in strata.items()), 3) if strata else 0,
        "tokens": tokens,
        "instruction": INSTRUCTION,
        "audit_sample": {
            "path": str((OUT_DIR / "audit_sample.jsonl").relative_to(ROOT)),
            "planner": len(audit_planner), "original": len(audit_original),
            "planner_ids": [o["id"] for o, _ in audit_planner],
            "original_ids": [o["id"] for o, _ in audit_original],
        },
    }
    (OUT_DIR / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Decode bank v3 -> planner-style prompt report",
        f"Input: {report['input']} (sha256 {sha_before[:16]}...; unchanged={sha_before == sha_after})",
        f"Output: {report['output']}",
        f"Rows: {len(out_rows)}; prompt_style: {dict(style_counts)}",
        f"Strata: {len(strata)}; planner share min {report['per_stratum_share_min']} max {report['per_stratum_share_max']}",
        f"Reverted for info rule: {len(reverted)}",
    ]
    if reverted:
        lines += [f"- {r['id']} kind={r['kind']} missing={r['missing']}" for r in reverted[:30]]
    lines += [
        "",
        "## Validation",
        f"- input_unchanged: {sha_before == sha_after}",
        f"- replies unchanged (hash/byte check): {not reply_errors}",
        f"- parse ok: {parse_ok} / {len(out_rows)} (failures {len(parse_failures)})",
        f"- decode_v2.validate failures: {len(validate_failures)}",
        f"- info-rule failures on final planner rows: {len(style_info_fail)}",
        f"- eval guard raw: {guard_raw}",
        f"- eval guard output: {guard_out}",
        f"- eval guard matches v3_labels report: {validation['eval_guard_matches_labels_report']}",
        f"- ok: {validation['ok']}",
        "",
        "## Tokens (chars/4; Qwen3.5-9B tokenizer not cached locally)",
        f"- prompt tokens/row before: median {tokens['prompt_tokens_before']['median']}, p95 {tokens['prompt_tokens_before']['p95']}",
        f"- prompt tokens/row after: median {tokens['prompt_tokens_after']['median']}, p95 {tokens['prompt_tokens_after']['p95']}",
        f"- prompt total before: {tokens['prompt_tokens_before']['total']} -> after: {tokens['prompt_tokens_after']['total']} ({tokens['reduction_pct_prompt_total']}% reduction)",
        f"- bank total incl reply before: {tokens['bank_tokens_incl_reply_before']} -> after: {tokens['bank_tokens_incl_reply_after']}",
        "",
        "## Per kind",
    ]
    for k, v in per_kind.items():
        lines.append(f"- kind {k}: planner {v['planner']}/{v['rows']} ({v['planner_share']})")
    lines += [
        "",
        f"Audit sample: {report['audit_sample']}",
    ]
    (OUT_DIR / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
