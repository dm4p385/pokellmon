#!/usr/bin/env python3
"""Convert decode_bank_v3 person/place targets to checklist labels.

Reads states/sft/decode_bank_v3/rows.jsonl (never modifies it), writes
states/sft/decode_bank_v3_labels/rows.jsonl plus report.json, report.txt and
audit_sample.jsonl. Also re-runs the eval held-out overlap guard and summarises
the finished generation gate.
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pokellmon import decode_v2  # noqa: E402

IN_PATH = ROOT / "states/sft/decode_bank_v3/rows.jsonl"
OUT_DIR = ROOT / "states/sft/decode_bank_v3_labels"
OUT_PATH = OUT_DIR / "rows.jsonl"
BANK_REPORT = ROOT / "states/sft/decode_bank_v3/report.json"
BATCHES_PATH = ROOT / "states/sft/decode_bank_v3/batches.jsonl"
V2_HASHES = ROOT / "states/eval/decode_v2/heldout_hashes.txt"
V1_HASHES = ROOT / "states/eval/decode_v1/heldout_hashes.txt"
HELDOUT_KINDS = {9, 13, 21, 22, 29, 32, 35, 38, 39, 43}
TARGET_VERBS = ("talk", "fight", "heal", "go", "interact")
PERSON_KINDS = ("person",)
PLACE_KINDS = ("door", "sign", "area", "exit", "edge")
ERA_SPLIT = 2705
RELAUNCH_IST = dt.datetime(2026, 12, 21, 10, 48,
                           tzinfo=dt.timezone(dt.timedelta(hours=5, minutes=30)))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(text: str | None) -> str:
    s = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(s.split())


def strip_coords(text: str) -> str:
    return re.sub(r"^\s*\(\s*-?\d+\s*,\s*-?\d+\s*\)\s*", "", text or "").strip()


def person_name(entry: dict) -> str:
    return strip_coords(entry.get("text", "")).split("·")[0].split("  ")[0].strip()


def place_display_name(entry: dict) -> str:
    text = strip_coords(entry.get("text", ""))
    kind = entry.get("kind")
    if kind in ("door", "exit") and "->" in text:
        text = text.split("->", 1)[1]
    text = re.split(r"\s*·|\s{2,}", text)[0].strip()
    text = re.sub(r"\s+read\s+\d+x$", "", text).strip()
    return text


def label_candidates(row: dict) -> dict[str, list[str]]:
    """Map checklist label -> list of evidence reasons, for target-like verbs."""
    truth = row["truth"]
    verb, old = truth.get("verb"), truth.get("object") or ""
    if verb not in TARGET_VERBS:
        return {}
    context = row.get("context") or {}
    checklist = context.get("checklist") or []
    clues = context.get("clues") or []
    accept_objs = (row.get("accept") or {}).get("objects") or []
    old_norm = norm(old)
    speakers = {norm(c.get("speaker")) for c in clues if c.get("speaker")}
    out: dict[str, list[str]] = {}
    for entry in checklist:
        label, kind = entry.get("label"), entry.get("kind")
        if not label:
            continue
        reasons: list[str] = []
        if kind in PERSON_KINDS:
            name = person_name(entry)
            if name and norm(name) == old_norm:
                reasons.append("person_checklist_text_name")
            if not name and old_norm and old_norm in speakers:
                reasons.append("clue_speaker_name")
        elif kind in PLACE_KINDS:
            disp = place_display_name(entry)
            if disp and norm(disp) == old_norm:
                reasons.append("displayed_name")
            elif disp and old_norm:
                dn = norm(disp)
                if (re.search(r"\b" + re.escape(old_norm) + r"\b", dn) or
                        re.search(r"\b" + re.escape(dn) + r"\b", old_norm)):
                    reasons.append("displayed_name_contains")
        if label in accept_objs and (kind in PERSON_KINDS or kind in PLACE_KINDS):
            reasons.append("accept_objects_label")
        if reasons:
            out[label] = reasons
    return out


def rewrite_reply(old_line: str, verb: str, old_obj: str, new_label: str) -> str:
    old_step = f"step={verb} {old_obj}"
    new_step = f"step={verb} {new_label}"
    if old_line.count(old_step) != 1:
        raise AssertionError(f"step fragment not unique: {old_step!r} in {old_line!r}")
    return old_line.replace(old_step, new_step, 1)


def convert_rows(rows: list[dict]) -> tuple[list[dict], list[dict], dict]:
    out_rows: list[dict] = []
    converted: list[dict] = []
    ambiguous: list[dict] = []
    for line_no, row in enumerate(rows, 1):
        new_row = copy.deepcopy(row)
        truth = new_row["truth"]
        old_obj = truth.get("object") or "-"
        labels = [p.get("label") for p in (new_row.get("context") or {}).get("checklist") or []]
        if old_obj in labels:
            out_rows.append(new_row)
            continue
        cands = label_candidates(new_row)
        if len(cands) == 1:
            label, reasons = next(iter(cands.items()))
            old_reply = new_row["messages"][-1]["content"]
            new_reply = rewrite_reply(old_reply, truth["verb"], old_obj, label)
            truth["object"] = label
            accept = new_row.setdefault("accept", {})
            objs = accept.setdefault("objects", [])
            if old_obj not in objs:
                objs.append(old_obj)
            new_row["messages"][-1]["content"] = new_reply
            converted.append({
                "line": line_no, "id": new_row["id"], "verb": truth["verb"],
                "old_object": old_obj, "new_object": label, "reasons": reasons,
                "era": "first_2705" if line_no <= ERA_SPLIT else "later",
            })
            out_rows.append(new_row)
        else:
            # Target-like rows with 0 or 2+ candidates are left unchanged and listed.
            if new_row["truth"].get("verb") in TARGET_VERBS:
                ambiguous.append({
                    "line": line_no, "id": new_row["id"], "verb": new_row["truth"]["verb"],
                    "object": old_obj, "candidate_count": len(cands),
                    "candidate_labels": sorted(cands), "era": "first_2705" if line_no <= ERA_SPLIT else "later",
                    "checklist": [
                        {"label": p.get("label"), "kind": p.get("kind"), "text": p.get("text", "")}
                        for p in (new_row.get("context") or {}).get("checklist") or []
                    ],
                })
            out_rows.append(new_row)
    return out_rows, converted, {"ambiguous": ambiguous}


def validate_conversion(raw_rows: list[dict], out_rows: list[dict]) -> dict:
    problems: list[dict] = []
    if len(raw_rows) != len(out_rows):
        problems.append({"error": "row_count_mismatch"})
    parse_errors = truth_mismatch = label_errors = diff_errors = validate_errors = 0
    for idx, (old, new) in enumerate(zip(raw_rows, out_rows), 1):
        rid = new.get("id")
        reply = new["messages"][-1]["content"]
        parsed = decode_v2.parse(reply)
        if parsed is None:
            parse_errors += 1
            problems.append({"line": idx, "id": rid, "error": "parse_failed"})
            continue
        truth = new["truth"]
        expected_truth = {k: (truth.get(k) if truth.get(k) is not None else "-")
                          for k in ("goal", "need", "verb", "object", "from", "closes")}
        if parsed != expected_truth:
            truth_mismatch += 1
            problems.append({"line": idx, "id": rid, "error": "truth_line_mismatch",
                             "parsed": parsed, "truth": expected_truth})
        labels = [p.get("label") for p in (new.get("context") or {}).get("checklist") or []]
        old_obj = old["truth"].get("object")
        obj = truth.get("object")
        if obj not in labels:
            # Left unchanged: must still have the old object and identical row.
            if old != new or obj != old_obj:
                label_errors += 1
                problems.append({"line": idx, "id": rid, "error": "nonlabel_object_changed",
                                 "old_object": old_obj, "new_object": obj})
        # diff must touch only truth.object, accept.objects and the assistant step object.
        if old == new:
            if old_obj not in labels:
                # unchanged row that is not already a label: must have no conversion and old == new
                pass
            else:
                if old_obj not in labels:
                    diff_errors += 1
                    problems.append({"line": idx, "id": rid, "error": "unexpected_noop_conversion"})
        else:
            before, after = copy.deepcopy(old), copy.deepcopy(new)
            old_obj_line = before["messages"][-1]["content"]
            new_obj_line = after["messages"][-1]["content"]
            before["truth"]["object"] = after["truth"]["object"]
            old_accept = before.setdefault("accept", {}).setdefault("objects", [])
            if old_obj_line != new_obj_line:
                before["messages"][-1]["content"] = new_obj_line
            # accept.objects can only gain the old object name
            expected_accept = list((old.get("accept") or {}).get("objects") or [])
            if old_obj not in expected_accept:
                expected_accept.append(old_obj)
            after_accept = after.get("accept", {}).get("objects", [])
            if after_accept != expected_accept:
                diff_errors += 1
                problems.append({"line": idx, "id": rid, "error": "accept_objects_diff",
                                 "old_accept": (old.get("accept") or {}).get("objects"),
                                 "new_accept": after_accept, "expected": expected_accept})
            before.setdefault("accept", {})["objects"] = after.get("accept", {}).get("objects")
            if before != after:
                diff_errors += 1
                problems.append({"line": idx, "id": rid, "error": "unexpected_field_change"})
            # verify assistant line only changed the step object
            old_reply = old["messages"][-1]["content"]
            new_reply = new["messages"][-1]["content"]
            expected_reply = rewrite_reply(old_reply, old["truth"]["verb"], old_obj, obj)
            if new_reply != expected_reply:
                diff_errors += 1
                problems.append({"line": idx, "id": rid, "error": "reply_changed_beyond_step_object"})
        if decode_v2.validate(new):
            validate_errors += 1
            problems.append({"line": idx, "id": rid, "error": "validate_failed",
                             "problems": decode_v2.validate(new)})
    return {
        "rows_checked": len(out_rows),
        "parse_ok": len(out_rows) - parse_errors,
        "parse_failures": parse_errors,
        "truth_line_matches": len(out_rows) - truth_mismatch,
        "truth_line_mismatches": truth_mismatch,
        "object_label_or_unchanged_nonlabel_ok": label_errors == 0,
        "object_errors": label_errors,
        "diff_errors": diff_errors,
        "validate_failures": validate_errors,
        "problems_sample": problems[:20],
        "ok": not (parse_errors or truth_mismatch or label_errors or diff_errors or validate_errors or problems),
    }


def clue_hash(text: str) -> str:
    normalised = " ".join(str(text or "").lower().split())
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def load_hashes(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {ln.strip().lower() for ln in path.read_text().splitlines() if ln.strip()}


def eval_guard(rows: list[dict], label: str, v2_hashes: set[str], v1_hashes: set[str]) -> dict:
    combined = v2_hashes | v1_hashes
    hits_v2: list[dict] = []
    hits_all: list[dict] = []
    hashed_clues = 0
    for row in rows:
        for clue in (row.get("context") or {}).get("clues") or []:
            hashed_clues += 1
            h = clue_hash(clue.get("text", ""))
            if h in v2_hashes:
                hits_v2.append({"id": row.get("id"), "clue_id": clue.get("id"), "hash": h})
            if h in combined:
                hits_all.append({"id": row.get("id"), "clue_id": clue.get("id"), "hash": h})
    kind_violations = sorted({int(r.get("kind")) for r in rows
                              if int(r.get("kind")) in HELDOUT_KINDS})
    rows_bad_kind = [r.get("id") for r in rows if int(r.get("kind")) in HELDOUT_KINDS]
    return {
        "rows": len(rows),
        "clues_hashed": hashed_clues,
        "v2_hash_count": len(v2_hashes),
        "v1_hash_count": len(v1_hashes),
        "combined_hash_count": len(combined),
        "v2_hash_hits": len(hits_v2),
        "combined_hash_hits": len(hits_all),
        "hit_examples": hits_all[:10],
        "heldout_kinds": sorted(HELDOUT_KINDS),
        "layout_kind_violations": kind_violations,
        "rows_with_heldout_kind": len(rows_bad_kind),
        "ok": not hits_v2 and not hits_all and not kind_violations,
    }


def scan_goal_need_names(rows: list[dict]) -> dict:
    def row_person_names(row: dict) -> set[str]:
        names: set[str] = set()
        for p in (row.get("context") or {}).get("checklist") or []:
            if p.get("kind") == "person":
                nm = person_name(p)
                if nm:
                    names.add(norm(nm))
                else:
                    for clue in (row.get("context") or {}).get("clues") or []:
                        if clue.get("speaker"):
                            names.add(norm(clue["speaker"]))
        return {n for n in names if n}
    counts = Counter()
    by_era = {"first_2705": Counter(), "later": Counter()}
    examples = {"goal": [], "need": []}
    for i, row in enumerate(rows, 1):
        names = row_person_names(row)
        goal, need = norm(row["truth"].get("goal")), norm(row["truth"].get("need"))
        goal_hit = any(re.search(r"\b" + re.escape(n) + r"\b", goal) for n in names)
        need_hit = any(re.search(r"\b" + re.escape(n) + r"\b", need) for n in names)
        if goal_hit:
            counts["goal_rows"] += 1
            if len(examples["goal"]) < 10:
                examples["goal"].append({"line": i, "id": row["id"], "goal": row["truth"].get("goal")})
        if need_hit:
            counts["need_rows"] += 1
            if len(examples["need"]) < 10:
                examples["need"].append({"line": i, "id": row["id"], "need": row["truth"].get("need")})
        if goal_hit or need_hit:
            counts["either_rows"] += 1
        era = "first_2705" if i <= ERA_SPLIT else "later"
        by_era[era]["goal_rows"] += int(goal_hit)
        by_era[era]["need_rows"] += int(need_hit)
        by_era[era]["either_rows"] += int(goal_hit or need_hit)
    return {
        "definition": "row checklist person display names (clue speakers when a person checklist entry has no name)",
        "total_rows": len(rows),
        "goal_rows": counts["goal_rows"],
        "need_rows": counts["need_rows"],
        "either_rows": counts["either_rows"],
        "by_era": {k: dict(v) for k, v in by_era.items()},
        "examples": examples,
    }


def label_vs_name(rows: list[dict], label_by_line: dict[int, str] | None = None) -> dict:
    """For requested verbs: label share vs non-label (name/item/etc)."""
    wanted = ("talk", "fight", "heal", "go", "interact", "use")
    counts = {v: Counter() for v in wanted}
    for i, row in enumerate(rows, 1):
        verb = row["truth"].get("verb")
        if verb not in counts:
            continue
        labels = [p.get("label") for p in (row.get("context") or {}).get("checklist") or []]
        obj = row["truth"].get("object")
        is_label = obj in labels
        counts[verb]["label" if is_label else "nonlabel"] += 1
        counts[verb]["total"] += 1
    out = {}
    for v in wanted:
        total = counts[v]["total"]
        lab = counts[v]["label"]
        non = counts[v]["nonlabel"]
        out[v] = {
            "total": total,
            "label": lab,
            "non_label": non,
            "label_share": round(lab / total, 4) if total else 0.0,
            "non_label_share": round(non / total, 4) if total else 0.0,
        }
    return out


def gate_summary(raw_rows: list[dict], out_rows: list[dict]) -> dict:
    report = json.loads(BANK_REPORT.read_text())
    stats = report.get("stats") or {}
    batches = [json.loads(line) for line in BATCHES_PATH.read_text().splitlines() if line.strip()]
    accepted = int(stats.get("accepted_rows") or 0)
    by_kind = stats.get("by_kind") or {}
    accepted_by_kind = {int(k): int(v.get("accepted", 0)) for k, v in by_kind.items()}
    min_k = min(accepted_by_kind, key=lambda k: accepted_by_kind[k])
    max_k = max(accepted_by_kind, key=lambda k: accepted_by_kind[k])
    overall_att = sum(int(b.get("counts", {}).get("blind_attempted", 0)) for b in batches)
    overall_cor = sum(int(b.get("counts", {}).get("blind_correct", 0)) for b in batches)
    cutoff = RELAUNCH_IST.timestamp()

    def batch_agg(bs):
        att = sum(int(b.get("counts", {}).get("blind_attempted", 0)) for b in bs)
        cor = sum(int(b.get("counts", {}).get("blind_correct", 0)) for b in bs)
        gen = sum(int(b.get("counts", {}).get("generated", 0)) for b in bs)
        acc = sum(int(b.get("counts", {}).get("accepted", 0)) for b in bs)
        return {"batches": len(bs), "generated": gen, "accepted": acc,
                "blind_attempted": att, "blind_correct": cor,
                "blind_agreement": round(cor / att, 4) if att else None}
    pre = batch_agg([b for b in batches if float(b.get("finished_at", 0)) < cutoff])
    post = batch_agg([b for b in batches if float(b.get("finished_at", 0)) >= cutoff])

    # map line ids to batches for the line-2705 boundary
    id_line = {r["id"]: i for i, r in enumerate(raw_rows, 1)}
    boundary_batch = None
    for b in batches:
        lines = [id_line.get(o.get("id")) for o in b.get("outcomes") or []]
        lines = [x for x in lines if x]
        if lines and min(lines) <= ERA_SPLIT <= max(lines):
            boundary_batch = {"batch": b.get("batch"), "min_line": min(lines), "max_line": max(lines),
                              "finished_at": b.get("finished_at")}
            break
    row_line_2705 = raw_rows[ERA_SPLIT - 1]["id"]
    row_line_2706 = raw_rows[ERA_SPLIT]["id"] if ERA_SPLIT < len(raw_rows) else None

    # row-based token proxy by kind (report gives role totals, not per-kind totals)
    kind_tokens: dict[int, list[float]] = defaultdict(list)
    kind_render: dict[int, list[float]] = defaultdict(list)
    kind_reply: dict[int, list[float]] = defaultdict(list)
    for row in out_rows:
        k = int(row["kind"])
        user = row["messages"][0]["content"]
        asst = row["messages"][1]["content"]
        kind_tokens[k].append((len(user) + len(asst)) / 4.0)
        kind_reply[k].append(len(asst) / 4.0)
        kind_render[k].append(len(decode_v2.render(row)) / 4.0)
    longest = []
    for k, vals in kind_tokens.items():
        longest.append({
            "kind": k,
            "accepted": accepted_by_kind.get(k, 0),
            "avg_row_est_tokens": round(statistics.mean(vals), 1),
            "avg_render_est_tokens": round(statistics.mean(kind_render[k]), 1),
            "avg_reply_est_tokens": round(statistics.mean(kind_reply[k]), 1),
        })
    longest.sort(key=lambda x: -x["avg_row_est_tokens"])
    kind_desc = {}
    try:
        sys.path.insert(0, str(ROOT / "spike"))
        import gen_decode_bank as gdb  # type: ignore
        kind_desc = {int(k): v for k, v in getattr(gdb, "KIND_LABELS", {}).items()}
    except Exception:
        pass
    for item in longest:
        item["category"] = kind_desc.get(item["kind"], "")

    return {
        "total_accepted": accepted,
        "accepted_none": stats.get("accepted_none"),
        "per_kind_accepted": {
            "kinds": len(accepted_by_kind),
            "min": accepted_by_kind[min_k], "min_kind": min_k,
            "max": accepted_by_kind[max_k], "max_kind": max_k,
        },
        "raw_blind_agreement": {
            "overall": {"correct": overall_cor, "attempted": overall_att,
                        "agreement": round(overall_cor / overall_att, 4) if overall_att else None},
            "before_relaunch": pre,
            "after_relaunch": post,
            "relaunch_ist": RELAUNCH_IST.isoformat(),
            "relaunch_epoch": cutoff,
            "line_2705_row_id": row_line_2705,
            "line_2706_row_id": row_line_2706,
            "boundary_batch": boundary_batch,
        },
        "validation_failures_accepted": stats.get("validate_failures_accepted"),
        "rechecked_accepted_row_validate_failures": sum(1 for r in out_rows if decode_v2.validate(r)),
        "consistency_stage_drops": (stats.get("funnel", {}).get("generated", 0) -
                                    stats.get("funnel", {}).get("consistency_ok", 0)),
        "tokens": {
            "est_tokens_per_accepted": stats.get("est_tokens_per_accepted"),
            "target_lt": 1000,
            "over_target_by": round((stats.get("est_tokens_per_accepted") or 0) - 1000, 1),
            "over_target_pct": round(((stats.get("est_tokens_per_accepted") or 0) / 1000 - 1) * 100, 1),
            "total_est_tokens": stats.get("est_tokens_total"),
            "cost_by_role": {
                role: {"est_tokens": c.get("est_tokens"),
                       "est_tokens_per_accepted": c.get("est_tokens_per_accepted"),
                       "calls": c.get("calls")}
                for role, c in (stats.get("cost_by_role") or {}).items()
            },
            "longest_kinds_proxy": longest[:10],
            "proxy_note": "report.json aggregates cost by role, not kind; kind ranking uses accepted-row message chars/4 and rendered-context chars/4.",
        },
    }


def pick_evenly(items: list[dict], n: int) -> list[dict]:
    if n <= 0:
        return []
    if len(items) <= n:
        return list(items)
    if n == 1:
        return [items[0]]
    idxs = sorted({round(i * (len(items) - 1) / (n - 1)) for i in range(n)})
    while len(idxs) < n:
        for j in range(len(items)):
            if j not in idxs:
                idxs.append(j)
                break
        idxs = sorted(set(idxs))
    return [items[j] for j in idxs[:n]]


def make_audit_sample(raw_rows: list[dict], out_rows: list[dict],
                      converted: list[dict], ambiguous: list[dict]) -> dict:
    converted_by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for c in converted:
        converted_by_key[(c["verb"], c["era"])].append(c)
    # 15 converted: talk 4 (2+2), fight 4 (2+2), heal 4 (2+2), go 3 (2 early + 1 late)
    plan = [("talk", "first_2705", 2), ("talk", "later", 2),
            ("fight", "first_2705", 2), ("fight", "later", 2),
            ("heal", "first_2705", 2), ("heal", "later", 2),
            ("go", "first_2705", 2), ("go", "later", 1)]
    chosen_converted: list[dict] = []
    for verb, era, n in plan:
        chosen_converted.extend(pick_evenly(converted_by_key.get((verb, era), []), n))
    if len(chosen_converted) < 15:
        already = {x["id"] for x in chosen_converted}
        rest = [c for c in converted if c["id"] not in already]
        chosen_converted.extend(pick_evenly(rest, 15 - len(chosen_converted)))

    # 10 unconverted: 5 already-label, 5 non-target (item/move/Pokemon/option/etc), spread eras/verbs.
    already_label = []
    non_target = []
    for i, (raw, _) in enumerate(zip(raw_rows, out_rows), 1):
        labels = [p.get("label") for p in (raw.get("context") or {}).get("checklist") or []]
        verb = raw["truth"].get("verb")
        item = {"line": i, "id": raw["id"], "verb": verb, "era": "first_2705" if i <= ERA_SPLIT else "later"}
        if raw["truth"].get("object") in labels:
            already_label.append(item)
        elif verb not in TARGET_VERBS:
            non_target.append(item)
    chosen_unconverted = []
    # spread already-label over a mix of verbs/eras
    for verb, era, n in [("talk", "first_2705", 1), ("fight", "later", 1),
                         ("go", "first_2705", 1), ("interact", "first_2705", 1),
                         ("heal", "first_2705", 1)]:
        pool = [x for x in already_label if x["verb"] == verb and x["era"] == era]
        if not pool:
            pool = [x for x in already_label if x["verb"] == verb]
        chosen_unconverted.extend(pick_evenly(pool, n))
    used = {x["id"] for x in chosen_unconverted}
    if len(chosen_unconverted) < 5:
        chosen_unconverted.extend(pick_evenly([x for x in already_label if x["id"] not in used],
                                              5 - len(chosen_unconverted)))
    # non-target: use, catch, answer, pick, buy/withdraw, across eras
    used = {x["id"] for x in chosen_unconverted}
    for verb, era, n in [("use", "first_2705", 1), ("catch", "first_2705", 1),
                         ("answer", "later", 1), ("pick", "first_2705", 1),
                         ("use", "later", 1)]:
        pool = [x for x in non_target if x["verb"] == verb and x["era"] == era and x["id"] not in used]
        if not pool:
            pool = [x for x in non_target if x["verb"] == verb and x["id"] not in used]
        picks = pick_evenly(pool, n)
        chosen_unconverted.extend(picks)
        used.update(x["id"] for x in picks)
    if len(chosen_unconverted) < 10:
        chosen_unconverted.extend(pick_evenly(
            [x for x in non_target if x["id"] not in used], 10 - len(chosen_unconverted)))

    # 5 ambiguous (0/2+ candidates): include talk + interact + 3 go spanning eras.
    amb_talk = [a for a in ambiguous if a["verb"] == "talk"]
    amb_inter = [a for a in ambiguous if a["verb"] == "interact"]
    amb_go_early = [a for a in ambiguous if a["verb"] == "go" and a["era"] == "first_2705"]
    amb_go_late = [a for a in ambiguous if a["verb"] == "go" and a["era"] == "later"]
    chosen_amb = []
    chosen_amb.extend(pick_evenly(amb_talk, 1))
    chosen_amb.extend(pick_evenly(amb_inter, 1))
    chosen_amb.extend(pick_evenly(amb_go_early, 2))
    chosen_amb.extend(pick_evenly(amb_go_late, 1))
    used_amb = {x["id"] for x in chosen_amb}
    if len(chosen_amb) < 5:
        chosen_amb.extend(pick_evenly([a for a in ambiguous if a["id"] not in used_amb],
                                      5 - len(chosen_amb)))

    raw_by_id = {r["id"]: r for r in raw_rows}
    out_by_id = {r["id"]: r for r in out_rows}

    def compact(rid: str) -> dict:
        row = out_by_id[rid]
        ctx = row.get("context") or {}
        return {
            "id": rid,
            "kind": row.get("kind"),
            "context": {
                "checklist": ctx.get("checklist") or [],
                "clues": ctx.get("clues") or [],
            },
            "old_line": raw_by_id[rid]["messages"][-1]["content"],
            "new_line": row["messages"][-1]["content"],
        }

    samples = []
    for c in chosen_converted:
        s = compact(c["id"])
        s.update({"category": "converted", "verb": c["verb"], "era": c["era"],
                  "old_object": c["old_object"], "new_object": c["new_object"]})
        samples.append(s)
    for u in chosen_unconverted:
        s = compact(u["id"])
        raw = raw_by_id[u["id"]]
        kind = ("already_label" if raw["truth"].get("object") in
                [p.get("label") for p in (raw.get("context") or {}).get("checklist") or []]
                else "non_target")
        s.update({"category": "unconverted", "unconverted_kind": kind,
                  "verb": u["verb"], "era": u["era"]})
        samples.append(s)
    for a in chosen_amb:
        s = compact(a["id"])
        s.update({"category": "ambiguous", "verb": a["verb"], "era": a["era"],
                  "candidate_count": a["candidate_count"],
                  "candidate_labels": a["candidate_labels"]})
        samples.append(s)
    return {"count": len(samples), "breakdown": {
                "converted": len(chosen_converted),
                "unconverted": len(chosen_unconverted),
                "ambiguous": len(chosen_amb)},
            "rows": samples}


def render_report_txt(report: dict) -> str:
    lines = []
    lines.append("# Decode bank v3 -> labels conversion report")
    lines.append("")
    lines.append(f"Input: {report['input']} (sha256 {report['input_sha256'][:16]}...; unchanged={report['input_unchanged']})")
    lines.append(f"Output: {report['output']}")
    lines.append(f"Rows: {report['total_rows']}; converted: {report['converted_total']}; unchanged: {report['total_rows'] - report['converted_total']}")
    lines.append("")
    lines.append("## Converted per verb")
    lines.append("")
    lines.append("| verb | converted | label after | non-label after | label share after | non-label share after |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    after = report["label_vs_name_after"]
    for verb in ("talk", "fight", "heal", "go", "interact", "use"):
        c = report["converted_per_verb"].get(verb, 0)
        a = after[verb]
        lines.append(f"| {verb} | {c} | {a['label']} | {a['non_label']} | {a['label_share']*100:.1f}% | {a['non_label_share']*100:.1f}% |")
    lines.append("")
    lines.append("## Converted per era / verb")
    lines.append("")
    epv = report["converted_per_verb_era"]
    lines.append("| verb | first 2705 lines | later lines |")
    lines.append("|---|---:|---:|")
    for verb in ("talk", "fight", "heal", "go", "interact", "use"):
        if verb in epv or verb in report["converted_per_verb"]:
            lines.append(f"| {verb} | {epv.get(verb, {}).get('first_2705_lines', 0)} | {epv.get(verb, {}).get('later', 0)} |")
    e = report["converted_per_era"]
    lines.append(f"| **all** | **{e['first_2705_lines']['total']}** | **{e['later']['total']}** |")
    lines.append("")
    lines.append("## Other truth fields mentioning person names (not changed)")
    g = report["goal_need_person_names"]
    lines.append(f"- goal rows mentioning a person name: {g['goal_rows']} / {g['total_rows']} ({g['goal_rows']/g['total_rows']*100:.1f}%)")
    lines.append(f"- need rows mentioning a person name: {g['need_rows']} / {g['total_rows']}")
    lines.append(f"- either field: {g['either_rows']}; by era: {g['by_era']}")
    lines.append(f"- definition: {g['definition']}")
    lines.append("")
    amb = report["ambiguous"]
    lines.append(f"## Ambiguous / unmapped target rows left unchanged: {amb['count']}")
    lines.append(f"- by verb: {amb['by_verb']}")
    lines.append(f"- candidate count: {amb['candidate_counts']}")
    ids_by_verb: dict[str, list[str]] = defaultdict(list)
    for row in amb["rows"]:
        ids_by_verb[row["verb"]].append(row["id"])
    for verb, ids in sorted(ids_by_verb.items()):
        lines.append(f"- {verb} ({len(ids)}): {', '.join(ids)}")
    lines.append("")
    lines.append("## Validation")
    v = report["validation"]
    lines.append(f"- rows checked: {v['rows_checked']}")
    lines.append(f"- parse ok: {v['parse_ok']} / {v['rows_checked']} (failures {v['parse_failures']})")
    lines.append(f"- truth-line matches: {v['truth_line_matches']} / {v['rows_checked']} (mismatches {v['truth_line_mismatches']})")
    lines.append(f"- object label-or-unchanged-nonlabel ok: {v['object_label_or_unchanged_nonlabel_ok']} (errors {v['object_errors']})")
    lines.append(f"- diff errors (only truth.object/accept.objects/step object changed): {v['diff_errors']}")
    lines.append(f"- decode_v2.validate failures: {v['validate_failures']}")
    lines.append(f"- ok: {v['ok']}")
    lines.append("")
    lines.append("## Eval overlap guard re-run")
    for which in ("raw", "converted"):
        eg = report["eval_guard"][which]
        lines.append(f"- {which}: rows={eg['rows']}, clues_hashed={eg['clues_hashed']}, "
                     f"v2_hash_hits={eg['v2_hash_hits']} (of {eg['v2_hash_count']}), "
                     f"combined_hash_hits={eg['combined_hash_hits']} (of {eg['combined_hash_count']} including v1={eg['v1_hash_count']}), "
                     f"held-out kind violations={eg['layout_kind_violations']} rows={eg['rows_with_heldout_kind']}, ok={eg['ok']}")
    lines.append("")
    gs = report["gate_summary"]
    lines.append("## Finished run gate summary")
    lines.append(f"- total accepted: {gs['total_accepted']} (none accepted: {gs['accepted_none']})")
    pk = gs["per_kind_accepted"]
    lines.append(f"- per-kind accepted: min {pk['min']} (kind {pk['min_kind']}), max {pk['max']} (kind {pk['max_kind']}), kinds {pk['kinds']}")
    rb = gs["raw_blind_agreement"]
    lines.append(f"- raw blind agreement overall: {rb['overall']['correct']}/{rb['overall']['attempted']} = {rb['overall']['agreement']*100:.1f}%")
    pre, post = rb["before_relaunch"], rb["after_relaunch"]
    lines.append(f"- before relaunch (finished before {rb['relaunch_ist']}): {pre['blind_correct']}/{pre['blind_attempted']} = {pre['blind_agreement']*100:.1f}% "
                 f"(batches {pre['batches']}, generated {pre['generated']}, accepted {pre['accepted']})")
    lines.append(f"- after relaunch: {post['blind_correct']}/{post['blind_attempted']} = {post['blind_agreement']*100:.1f}% "
                 f"(batches {post['batches']}, generated {post['generated']}, accepted {post['accepted']})")
    lines.append(f"- line boundary: line {ERA_SPLIT} id={rb['line_2705_row_id']}, line {ERA_SPLIT+1} id={rb['line_2706_row_id']}, boundary batch={rb['boundary_batch']}")
    lines.append(f"- validation failures among accepted: {gs['validation_failures_accepted']}; rechecked={gs['rechecked_accepted_row_validate_failures']}; consistency-stage drops={gs['consistency_stage_drops']}")
    tok = gs["tokens"]
    lines.append(f"- est tokens per accepted row: {tok['est_tokens_per_accepted']} (target <{tok['target_lt']}; over by {tok['over_target_by']} = {tok['over_target_pct']}%)")
    lines.append(f"- role costs: " + ", ".join(f"{k}={v['est_tokens_per_accepted']}" for k, v in tok["cost_by_role"].items()))
    lines.append("- longest kinds (accepted-row token proxy):")
    for item in tok["longest_kinds_proxy"][:8]:
        lines.append(f"  - kind {item['kind']} ({item.get('category', '')}): avg row {item['avg_row_est_tokens']} tok "
                     f"(render {item['avg_render_est_tokens']}, reply {item['avg_reply_est_tokens']}), accepted {item['accepted']}")
    lines.append(f"- note: {tok['proxy_note']}")
    lines.append("")
    au = report["audit_sample"]
    lines.append("## Audit sample")
    lines.append(f"- rows: {au['count']} ({au['breakdown']}) -> {report['audit_sample_path']}")
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    input_sha_before = sha256_file(IN_PATH)
    raw_rows = [json.loads(line) for line in IN_PATH.read_text().splitlines() if line.strip()]
    out_rows, converted, extra = convert_rows(raw_rows)

    # write rows before validation (validation reads in-memory)
    with OUT_PATH.open("w") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    input_sha_after = sha256_file(IN_PATH)
    validation = validate_conversion(raw_rows, out_rows)
    if not validation["ok"] or input_sha_before != input_sha_after:
        raise SystemExit(f"validation failed: {json.dumps(validation, indent=1)[:4000]}")

    # label vs name before/after
    label_after = label_vs_name(out_rows)

    # conversion counts
    conv_per_verb = Counter(c["verb"] for c in converted)
    conv_per_era_counts = Counter(c["era"] for c in converted)
    conv_verb_era = defaultdict(lambda: {"first_2705_lines": 0, "later": 0})
    for c in converted:
        key = "first_2705_lines" if c["era"] == "first_2705" else "later"
        conv_verb_era[c["verb"]][key] += 1
    conv_per_era = {
        "first_2705_lines": {
            "range": f"1..{ERA_SPLIT}",
            "total": conv_per_era_counts.get("first_2705", 0),
            "per_verb": {v: conv_verb_era[v]["first_2705_lines"]
                         for v in conv_verb_era if conv_verb_era[v]["first_2705_lines"]},
        },
        "later": {
            "range": f"{ERA_SPLIT + 1}..{len(raw_rows)}",
            "total": conv_per_era_counts.get("later", 0),
            "per_verb": {v: conv_verb_era[v]["later"]
                         for v in conv_verb_era if conv_verb_era[v]["later"]},
        },
    }
    # include all target verbs in per-verb era table
    conv_per_verb_era_full = {
        v: {"first_2705_lines": conv_verb_era[v]["first_2705_lines"],
            "later": conv_verb_era[v]["later"]}
        for v in ("talk", "fight", "heal", "go", "interact", "use")
    }

    ambiguous_rows = extra["ambiguous"]
    ambiguous_by_verb = Counter(a["verb"] for a in ambiguous_rows)
    candidate_counts = Counter("0" if a["candidate_count"] == 0 else "2+" for a in ambiguous_rows)

    v2_hashes = load_hashes(V2_HASHES)
    v1_hashes = load_hashes(V1_HASHES)
    guard_raw = eval_guard(raw_rows, "raw", v2_hashes, v1_hashes)
    guard_new = eval_guard(out_rows, "converted", v2_hashes, v1_hashes)

    goal_scan = scan_goal_need_names(out_rows)
    gate = gate_summary(raw_rows, out_rows)
    audit = make_audit_sample(raw_rows, out_rows, converted, ambiguous_rows)
    audit_path = OUT_DIR / "audit_sample.jsonl"
    with audit_path.open("w") as fh:
        for sample in audit["rows"]:
            fh.write(json.dumps(sample, ensure_ascii=False) + "\n")

    report = {
        "input": str(IN_PATH.relative_to(ROOT)),
        "output": str(OUT_PATH.relative_to(ROOT)),
        "input_sha256": input_sha_before,
        "input_unchanged": input_sha_before == input_sha_after,
        "total_rows": len(out_rows),
        "converted_total": len(converted),
        "converted_per_verb": dict(sorted(conv_per_verb.items())),
        "converted_per_era": conv_per_era,
        "converted_per_verb_era": conv_per_verb_era_full,
        "converted_examples": converted[:20],
        "goal_need_person_names": goal_scan,
        "label_vs_name_after": label_after,
        "ambiguous": {
            "count": len(ambiguous_rows),
            "by_verb": dict(sorted(ambiguous_by_verb.items())),
            "candidate_counts": dict(sorted(candidate_counts.items())),
            "rows": ambiguous_rows,
        },
        "validation": validation,
        "eval_guard": {"raw": guard_raw, "converted": guard_new},
        "gate_summary": gate,
        "audit_sample_path": str(audit_path.relative_to(ROOT)),
        "audit_sample": {"count": audit["count"], "breakdown": audit["breakdown"]},
    }
    report_path = OUT_DIR / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    report_txt = render_report_txt(report)
    (OUT_DIR / "report.txt").write_text(report_txt)
    print(report_txt)
    print(json.dumps({
        "converted_total": len(converted),
        "converted_per_verb": dict(conv_per_verb),
        "converted_per_era": conv_per_era,
        "validation_ok": validation["ok"],
        "guard_raw_ok": guard_raw["ok"],
        "guard_converted_ok": guard_new["ok"],
        "audit_breakdown": audit["breakdown"],
    }, indent=2))


if __name__ == "__main__":
    main()
