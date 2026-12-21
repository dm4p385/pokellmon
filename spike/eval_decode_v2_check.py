"""Offline checks for spike/eval_decode_v2.py and states/eval/decode_v2/.

    .venv/bin/python spike/eval_decode_v2_check.py

No network calls. Prints PASS/FAIL per check and ALL PASS when every check
passes. Never prints Emerald scenario text.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from pokellmon import decode_v2  # noqa: E402
import eval_decode_v2 as ev  # noqa: E402
import build_decode_eval_v2 as builder  # noqa: E402

DATA = ROOT / "states/eval/decode_v2"
V1 = ROOT / "states/eval/decode_v1"
FILES = ("seen", "heldout", "invented", "firered", "emerald")
HELDOUT_KINDS = {9, 13, 21, 22, 29, 32, 35, 38, 39, 43}
SEEN_FORBIDDEN = HELDOUT_KINDS | {44}
RESULTS = []


def check(name, ok):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name}")


def load_file(name):
    path = DATA / f"{name}.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def lower_norm(text):
    return " ".join(str(text).lower().split())


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_item(item, filename, seen_ids):
    errs = []
    if not isinstance(item, dict):
        return ["not dict"]
    for key in ("id", "kind", "split", "context", "truth"):
        if key not in item:
            errs.append(f"missing {key}")
    if errs:
        return errs
    if item["id"] in seen_ids:
        errs.append(f"duplicate id {item['id']}")
    if item.get("split") != filename:
        errs.append("split mismatch")
    kind = item["kind"]
    if not isinstance(kind, int) or not (1 <= kind <= 45) or kind == 44:
        errs.append(f"bad kind {kind}")
    if filename == "heldout" and kind not in HELDOUT_KINDS:
        errs.append(f"heldout kind {kind} not held out")
    if filename == "seen" and kind in SEEN_FORBIDDEN:
        errs.append(f"{filename} kind {kind} forbidden")
    ctx = item["context"]
    if not isinstance(ctx, dict):
        return errs + ["context not dict"]
    if not isinstance(ctx.get("place"), str) or not ctx["place"]:
        errs.append("bad place")
    for key in ("party", "bag", "clues", "checklist", "recent"):
        if not isinstance(ctx.get(key), list):
            errs.append(f"{key} not list")
    if ctx.get("open_quests") is not None and not isinstance(ctx.get("open_quests"), list):
        errs.append("open_quests not list")
    if ctx.get("money") is not None and not isinstance(ctx.get("money"), int):
        errs.append("money type")
    if not isinstance(ctx.get("badges"), int) or not (0 <= ctx["badges"] <= 8):
        errs.append("badges")
    clues = ctx.get("clues") or []
    if not 2 <= len(clues) <= 8:
        errs.append(f"clue count {len(clues)}")
    clue_ids = []
    for i, c in enumerate(clues, 1):
        if not isinstance(c, dict):
            errs.append("clue not dict")
            continue
        cid = f"C{i}"
        clue_ids.append(cid)
        if c.get("id") != cid:
            errs.append(f"clue id {c.get('id')} != {cid}")
        if not isinstance(c.get("text"), str) or not c["text"].strip():
            errs.append(f"{cid} text")
        if not isinstance(c.get("where"), str) or not c["where"]:
            errs.append(f"{cid} where")
        if c.get("speaker") is not None and not isinstance(c.get("speaker"), str):
            errs.append(f"{cid} speaker")
    labels = []
    for p in ctx.get("checklist") or []:
        if not isinstance(p, dict) or not isinstance(p.get("label"), str) \
                or not isinstance(p.get("kind"), str) or not isinstance(p.get("text", ""), str):
            errs.append("bad checklist entry")
            continue
        if p["label"] in labels:
            errs.append(f"duplicate label {p['label']}")
        labels.append(p["label"])
    quest_ids = []
    for q in ctx.get("open_quests") or []:
        if not isinstance(q, dict) or not isinstance(q.get("id"), str):
            errs.append("bad open quest")
            continue
        quest_ids.append(q["id"])
        for f in ("goal", "need", "from"):
            if not isinstance(q.get(f), str):
                errs.append(f"open quest {q['id']} {f}")
    truth = item["truth"]
    if not isinstance(truth, dict):
        return errs + ["truth not dict"]
    for f in ("goal", "need", "verb", "object", "from", "closes"):
        if f not in truth or not isinstance(truth[f], str):
            errs.append(f"truth {f}")
    verb = truth.get("verb")
    if verb not in decode_v2.VERBS:
        errs.append(f"verb {verb} not in VERBS")
    text = decode_v2.norm(decode_v2.render(item))
    obj = truth.get("object") or "-"
    if verb == "none":
        if any((truth.get(f) or "-") != "-" for f in ("goal", "need", "object", "from", "closes")):
            errs.append("none truth not all -")
    else:
        if decode_v2._empty(obj):
            errs.append("empty object for non-none")
        elif decode_v2.norm(obj) not in text:
            errs.append(f"step object {obj!r} not in rendered context")
        if truth.get("goal") in (None, "", "-"):
            errs.append("empty goal")
        from_ = truth.get("from") or "-"
        if from_ != "-" and decode_v2.norm(from_) not in text:
            errs.append(f"from {from_!r} not in rendered context")
    closes = truth.get("closes") or "-"
    if closes != "-" and closes not in quest_ids:
        errs.append(f"closes {closes} not an open quest")
    accept = item.get("accept")
    if accept is not None:
        if not isinstance(accept, dict):
            errs.append("accept not dict")
        else:
            for f in ("verbs", "objects", "needs", "closes"):
                if f in accept and not isinstance(accept[f], list):
                    errs.append(f"accept {f} not list")
                if f in accept and any(not isinstance(x, str) for x in accept[f]):
                    errs.append(f"accept {f} non-str")
            for v in accept.get("verbs", []):
                if v not in decode_v2.VERBS:
                    errs.append(f"accept verb {v} not in VERBS")
            for o in accept.get("objects", []):
                if not decode_v2._empty(o) and decode_v2.norm(o) not in text:
                    errs.append(f"accept object {o!r} not in rendered context")
            for c in accept.get("closes", []):
                if c not in ("-",) and c not in quest_ids:
                    errs.append(f"accept closes {c} not open quest")
    errs.extend(p for p in decode_v2.validate(item) if p not in errs)
    return errs


# 0. Scorer normalisation unit cases (need/object equivalence).
check("need: second badge == 2 badges",
      decode_v2.need_match("second badge", ["2 badges"], verb="go"))
check("need: 2nd badge == 2 badges",
      decode_v2.need_match("2nd badge", ["2 badges"], verb="go"))
check("need: two badges == 2 badges",
      decode_v2.need_match("two badges", ["2 badges"], verb="go"))
check("need: the 2nd Badge == 2 badges",
      decode_v2.need_match("the 2nd Badge", ["2 badges"], verb="go"))
check("need: 2 GYM badges == 2 badges",
      decode_v2.need_match("2 GYM badges", ["2 badges"], verb="go"))
check("need: 3 badges != 2 badges",
      not decode_v2.need_match("3 badges", ["2 badges"], verb="go"))
check("need: restating goal object equals -",
      decode_v2.need_match("LUMI CHIME", ["-"], verb="talk",
                           goal="receive a LUMI CHIME gift",
                           step_object="BRANNICK"))
check("need: restating step object equals -",
      decode_v2.need_match("BRANNICK", ["-"], verb="talk",
                           goal="receive a LUMI CHIME gift",
                           step_object="BRANNICK"))
check("need: restating checklist-labelled object equals -",
      decode_v2.need_match("FROSTGEAR DIAL", ["-"], verb="interact",
                           goal="Stop the sliding statue",
                           step_object="N1",
                           checklist=[{"label": "N1", "kind": "item",
                                       "text": "FROSTGEAR DIAL"}]))
check("need: unrelated missing item is not -",
      not decode_v2.need_match("POTION", ["-"], verb="talk",
                               goal="receive a LUMI CHIME gift",
                               step_object="BRANNICK"))
check("need: healthy party == - on heal step",
      decode_v2.need_match("healthy party", ["-"], verb="heal",
                           goal="heal the party", step_object="NURSE"))
check("need: - == healthy party on heal step",
      decode_v2.need_match("-", ["healthy party"], verb="heal",
                           goal="heal the party", step_object="NURSE"))
check("need: healthy party is not - on fight step",
      not decode_v2.need_match("healthy party", ["-"], verb="fight",
                               goal="beat the leader", step_object="LEADER"))
checklist = [
    {"label": "N1", "kind": "person", "text": "ORVANE"},
    {"label": "N2", "kind": "person", "text": "BRANNICK by the lantern rack"},
    {"label": "D1", "kind": "door", "text": "GLIMMER GATE"},
]
check("object: checklist label == person name",
      decode_v2.object_match("N1", ["ORVANE"], checklist=checklist))
check("object: person name == checklist label",
      decode_v2.object_match("ORVANE", ["N1"], checklist=checklist))
check("object: label matches name inside checklist text",
      decode_v2.object_match("N2", ["BRANNICK"], checklist=checklist))
check("object: door label == gate name",
      decode_v2.object_match("GLIMMER GATE", ["D1"], checklist=checklist))
check("object: unrelated checklist label does not match",
      not decode_v2.object_match("N1", ["GLIMMER GATE"], checklist=checklist))
check("object: HM01 CUT == CUT",
      decode_v2.object_match("CUT", ["HM01 CUT"]))
check("object: CUT == HM01 CUT",
      decode_v2.object_match("HM01 CUT", ["CUT"]))
check("object: TM34 SHOCK WAVE == SHOCK WAVE",
      decode_v2.object_match("SHOCK WAVE", ["TM34 SHOCK WAVE"]))
check("object: HM03 SURF != CUT",
      not decode_v2.object_match("SURF", ["CUT"]))
# End-to-end score path with the new equivalences.
def _scenario(**kw):
    base = {"context": {"place": "X", "party": ["M Lv5 HP 10/10"], "bag": [],
                        "money": None, "badges": 1, "open_quests": [],
                        "clues": [{"id": "C1", "where": "X", "speaker": "A",
                                   "text": "go"}],
                        "checklist": checklist, "recent": []},
            "truth": kw.get("truth", {"goal": "g", "need": "-", "verb": "go",
                                      "object": "X", "from": "C1", "closes": "-"}),
            "accept": kw.get("accept", {})}
    return base
sc = decode_v2.score(_scenario(
    truth={"goal": "pass gate", "need": "2 badges", "verb": "go",
           "object": "GLIMMER GATE", "from": "C1", "closes": "-"},
    accept={"verbs": ["go", "interact"], "objects": ["D1"],
            "needs": ["two badges"], "closes": []}),
    "decode: goal=pass the gate; need=second badge; step=go D1; from=C1; closes=-")
check("score: combined need/object equivalence passes", sc["correct"])
sc2 = decode_v2.score(_scenario(
    truth={"goal": "heal party", "need": "-", "verb": "heal",
           "object": "N1", "from": "C1", "closes": "-"}),
    "decode: goal=heal; need=healthy party; step=heal ORVANE; from=C1; closes=-")
check("score: heal healthy need and label/name object pass", sc2["correct"])

# 1. All five files exist and are non-empty.
data = {name: load_file(name) for name in FILES}
for name in FILES:
    check(f"{name}.jsonl exists and non-empty ({len(data[name])} items)",
          len(data[name]) > 0)

# 2. Schema valid for all items, unique ids.
all_items = []
seen_ids = set()
schema_errs = []
for name in FILES:
    for item in data[name]:
        all_items.append((name, item))
        errs = validate_item(item, name, seen_ids)
        seen_ids.add(item.get("id"))
        if errs:
            schema_errs.append((item.get("id"), errs))
check(f"schema valid for all {len(all_items)} items", not schema_errs)
if schema_errs:
    for item_id, errs in schema_errs[:20]:
        print(f"  {item_id}: {errs}")

# 3. Every step object appears in rendered context (explicit re-check over all items).
missing = []
for name, item in all_items:
    verb = item["truth"].get("verb")
    obj = item["truth"].get("object") or "-"
    if verb == "none":
        if obj != "-":
            missing.append(item.get("id"))
    elif decode_v2.norm(obj) not in decode_v2.norm(decode_v2.render(item)):
        missing.append(item.get("id"))
check("every step object appears in rendered context", not missing)

# 4. Verbs in VERBS (truth and accept).
bad_verbs = []
for name, item in all_items:
    if item["truth"].get("verb") not in decode_v2.VERBS:
        bad_verbs.append(item.get("id"))
    for v in (item.get("accept") or {}).get("verbs", []):
        if v not in decode_v2.VERBS:
            bad_verbs.append(item.get("id"))
check("verbs in VERBS", not bad_verbs)

# 4b. Contract validate() and FIELD_RULES in every prompt kind.
validate_errs = []
for name, item in all_items:
    probs = decode_v2.validate(item)
    if probs:
        validate_errs.append((item.get("id"), probs))
for ex in ev.EXAMPLES:
    probs = decode_v2.validate(ex)
    if probs:
        validate_errs.append((ex.get("id"), probs))
check(f"decode_v2.validate() passes for all {len(all_items)} items and examples",
      not validate_errs)
if validate_errs:
    for item_id, probs in validate_errs[:20]:
        print(f"  {item_id}: {probs}")
specs = [{"key": "1:0", "kind": 1, "none": False, "count": 10}]
dummy_chunk = [{"map": "Route3", "place": "Route 3", "stage": 1,
                "badge_hint": 1, "level_low": 8, "level_high": 14,
                "text": "Can you take this parcel to the next town?"}]
check("FIELD_RULES verbatim in eval prompt",
      decode_v2.FIELD_RULES in ev.INSTRUCTION)
check("FIELD_RULES verbatim in synthetic generator prompt",
      decode_v2.FIELD_RULES in builder.synth_prompt(specs))
check("FIELD_RULES verbatim in real-line generator prompt",
      decode_v2.FIELD_RULES in builder.real_annotate_prompt("firered", dummy_chunk))
check("FIELD_RULES verbatim in blind prompt",
      decode_v2.FIELD_RULES in builder.blind_prompt([ev.EXAMPLES[0]]))
check("FIELD_RULES verbatim in rejudge prompt",
      decode_v2.FIELD_RULES in builder.rejudge_prompt(
          [{"id": "x", "item": ev.EXAMPLES[0], "reply": "decode: step=none -"}]))

# 5. Held-out / seen split rules and per-file sizes.
seen_kinds = {it["kind"] for it in data["seen"]}
held_kinds = {it["kind"] for it in data["heldout"]}
check("seen kinds disjoint from held-out kinds", not (seen_kinds & HELDOUT_KINDS))
check("held-out kinds all covered", held_kinds == HELDOUT_KINDS)
check("seen has about 150 items", 130 <= len(data["seen"]) <= 170)
check("heldout has about 100 items", 90 <= len(data["heldout"]) <= 110)
check("invented has about 50 items", 42 <= len(data["invented"]) <= 58)
check("firered has about 60 items", 52 <= len(data["firered"]) <= 68)
check("emerald has about 60 items", 52 <= len(data["emerald"]) <= 68)

# 6. Hashes written and match sha256 of normalised clue texts of all five files.
hash_path = DATA / "heldout_hashes.txt"
check("heldout_hashes.txt exists", hash_path.is_file())
expected = sorted({sha(decode_v2.norm(c["text"]))
                   for name in FILES for item in data[name]
                   for c in item["context"]["clues"]})
actual = []
if hash_path.is_file():
    actual = [line.strip() for line in hash_path.read_text(encoding="utf-8").splitlines()
              if line.strip()]
check(f"hashes written for all {len(expected)} clue texts",
      actual == expected and len(actual) > 0)

# 7. No clue text overlaps decode_v1 (both normalisations).
v1_texts = set()
for path in sorted(V1.glob("*.jsonl")):
    if path.name.startswith("results_"):
        continue
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        texts = [row.get("line", {}).get("text", "")]
        texts += [c.get("text", "") for c in row.get("context", [])]
        for t in texts:
            if t:
                v1_texts.add(decode_v2.norm(t))
                v1_texts.add(lower_norm(t))
v1_norm = {decode_v2.norm(t) for t in v1_texts}
v1_lower = {lower_norm(t) for t in v1_texts}
overlap = []
for name, item in all_items:
    for c in item["context"]["clues"]:
        if decode_v2.norm(c["text"]) in v1_norm or lower_norm(c["text"]) in v1_lower:
            overlap.append(item.get("id"))
check("no clue text overlaps decode_v1", not overlap)

# 8. Emerald not scored unless --unseal.
check("load_items omits emerald without --unseal",
      all(it.get("split") != "emerald" for it in ev.load_items(files=None, unseal=False)))
check("load_items includes emerald with --unseal",
      any(it.get("split") == "emerald" for it in ev.load_items(files=None, unseal=True)))
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    em = dict(data["emerald"][0])
    em["id"] = "check-emerald"
    loaded = ev.load_items(files=["emerald"], unseal=False, base_dir=tmp)
    rows, path = ev.run(loaded, "deepseek", reply_fn=lambda p: decode_v2.truth_line(em["truth"]),
                        out_dir=tmp, workers=1)
    check("emerald not scored without --unseal (run produced 0 rows)", len(rows) == 0)
    # Report must hide an emerald row even if a results file contains one.
    with open(tmp / "results_fake_arm.jsonl", "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"id": em["id"], "file": "emerald", "kind": em["kind"],
                             "arm": "fake_arm", "parsed_ok": True, "correct": True,
                             "verb_ok": True, "object_ok": True, "need_ok": True,
                             "closes_ok": True, "error": None}) + "\n")
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ev.report(out_dir=tmp, unseal=False)
    check("report hides emerald without --unseal", "emerald" not in buf.getvalue())
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ev.report(out_dir=tmp, files=["emerald"], unseal=True)
    check("report shows emerald with --unseal", "emerald" in buf.getvalue())

# 9. Eval prompt contains format, verbs, four examples, and the rendered item.
sample = data["seen"][0]
prompt = ev.build_prompt(sample)
check("eval prompt has instruction and verbs",
      "decode:" in prompt and all(v in prompt for v in decode_v2.VERBS))
check("eval prompt has 4 fixed examples",
      sum(1 for e in ev.EXAMPLES if decode_v2.truth_line(e["truth"]) in prompt) == 4)
check("eval prompt contains rendered item", decode_v2.render(sample) in prompt)
example_ids = {e["id"] for e in ev.EXAMPLES}
check("examples not among eval items", not (example_ids & {it["id"] for _, it in all_items}))

failures = RESULTS.count(False)
if failures:
    print(f"\n{failures} FAILED")
    sys.exit(1)
print("\nALL PASS")
