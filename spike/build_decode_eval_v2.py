#!/usr/bin/env python3
"""Build the decode eval v2 sets (five JSONL files + heldout_hashes.txt).

Splits:
  seen.jsonl      ~150 deepseek-invented items over non-held-out kinds (+ ~15% none)
  heldout.jsonl   ~100 deepseek-invented items over the ten held-out kinds
  invented.jsonl  ~50 deepseek-invented items using invented (non-Pokemon) mechanics
  firered.jsonl   ~60 real FireRed lines in synthetic contexts, truth from the line
  emerald.jsonl   ~60 real Emerald lines, built the same way, SEALED (never printed)

Items 1-3 pass leak_filter.check_full; a blind SubQ decode checks each item,
DeepSeek re-judges disagreements once (truth right / truth wrong / ambiguous),
wrong truths are fixed and ambiguous items dropped. Every real line and
synthetic clue is checked against the decode_v1 hashes. Emerald text is never
written to stdout/stderr.

    .venv/bin/python spike/build_decode_eval_v2.py
    .venv/bin/python spike/build_decode_eval_v2.py --splits seen heldout --fresh
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from pokellmon import decode_v2  # noqa: E402
from pokellmon.sim import leak_filter  # noqa: E402

# Big batch generations take ~1-2 min; do not send a hedged duplicate request.
os.environ.setdefault("SUBQ_HEDGE_S", "0")
from subq_client import SubqClient  # noqa: E402  (password is read inside; never printed)

OUT = ROOT / "states/eval/decode_v2"
STATE_DIR = ROOT / "scratch/decode_v2_build"
V1_DIR = ROOT / "states/eval/decode_v1"
CORPUS = ROOT / "states/corpus/game_text.jsonl"

DEEPSEEK_MODEL = {"providerID": "opencode-go", "id": "deepseek-v4.1-flash"}
SUBQ_MODEL = {"providerID": "opencode-go", "id": "subq-savant-1.4-free"}
SPLITS = ("seen", "heldout", "invented", "firered", "emerald")
PREFIX = {"seen": "seen", "heldout": "held", "invented": "inv",
          "firered": "fr", "emerald": "em"}

HELDOUT_KINDS = [9, 13, 21, 22, 29, 32, 35, 38, 39, 43]
NON_HELDOUT_KINDS = [k for k in range(1, 46) if k not in HELDOUT_KINDS and k != 44]
SEEN_PRIORITY = [20, 27, 31, 33, 34, 30, 14, 8, 10, 7, 23, 24, 25, 1, 2, 3, 4, 5,
                 6, 17, 19, 12, 11, 28, 26, 36]
SEEN_NONE_KINDS = [1, 2, 4, 5, 6, 7, 8, 10, 11, 12, 14, 15, 16, 17, 18, 19, 23,
                   24, 25, 28, 30, 36]
INVENTED_KINDS = [30, 11, 8, 35, 4, 5, 12, 13, 1, 3]
CHECK_KIND_MAP = {
    "person": "person", "npc": "person", "character": "person",
    "door": "door", "sign": "sign", "area": "area", "place": "area",
    "location": "area", "exit": "exit", "edge": "edge",
    "item": "item", "object": "item", "option": "item", "menu": "item",
}

KIND_DESC = {
    1: "NPC request: deliver an item to someone",
    2: "NPC request: receive a gift item",
    3: "NPC request: receive a gift Pokemon / starter choice",
    4: "NPC request: fetch an item someone is waiting for",
    5: "NPC request: go to a person or place",
    6: "NPC trainer challenge / battle request",
    7: "heal request from a nurse",
    8: "blocker / gate: NPC blocks the way until a condition is met",
    9: "blocker / gate: event-flag or story-event blocker",
    10: "blocker / gate: badge gate requiring N badges",
    11: "HM obstacle: Cut tree, Rock Smash rock or Strength boulder",
    12: "HM obstacle: Surf / Waterfall / Dive across water",
    13: "HM obstacle: Flash for a dark cave",
    14: "sign / note / hint / Trainer Tips",
    15: "trainer line of sight challenge on a path",
    16: "gym trainer / gym gate battle",
    17: "gym leader / badge challenge",
    18: "rival or scripted event / cutscene choice",
    19: "wild encounter in grass / cave",
    20: "catching a Pokemon (weak/empty party, type coverage or catch quest)",
    21: "special catch: Safari Zone or legendary encounter",
    22: "fishing with a rod",
    23: "party state: low HP, fainted or status problem",
    24: "healing: Pokemon Center full heal",
    25: "healing: using a Potion or status item on a party member",
    26: "PP depletion / Ether / Elixir",
    27: "shop and money: buy an item at a Mart",
    28: "visible item ball on the ground",
    29: "hidden item found with an invented detector device (never use a real key item name)",
    30: "key item and field use",
    31: "PC storage: store or withdraw a Pokemon or item",
    32: "NPC trade offer",
    33: "move learning / forgetting / TM-HM teaching",
    34: "evolution (level or stone)",
    35: "puzzle: switches, spin tiles, boulders, ice or currents",
    36: "menu / yes-no prompt / naming screen",
    37: "blackout / whiteout recovery",
    38: "time-of-day or daily event",
    39: "weather or terrain effect",
    40: "story flag / team event",
    41: "double battle",
    42: "battle turn: fight / switch / use item / run / forced switch",
    43: "out-of-battle ability or lead effect",
    45: "Emerald early-route systems / special field obstacle",
}
KIND_COMPACT = "; ".join(f"{k}={KIND_DESC[k]}" for k in sorted(KIND_DESC))


# ------------------------------------------------------------------ hashes / shared


def lower_norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def sha_norm(text: str) -> str:
    return hashlib.sha256(decode_v2.norm(text).encode("utf-8")).hexdigest()


def load_forbidden_texts():
    """Normalised texts from decode_v1 (two normalisations) and fixed examples."""
    norm_set, lower_set = set(), set()
    for path in sorted(V1_DIR.glob("*.jsonl")):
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
                    norm_set.add(decode_v2.norm(t))
                    lower_set.add(lower_norm(t))
    import eval_decode_v2 as ev  # noqa: E402
    example_norm, example_lower = set(), set()
    for ex in ev.EXAMPLES:
        for c in ex["context"]["clues"]:
            norm_set.add(decode_v2.norm(c["text"]))
            lower_set.add(lower_norm(c["text"]))
            example_norm.add(decode_v2.norm(c["text"]))
            example_lower.add(lower_norm(c["text"]))
    return norm_set, lower_set, example_norm, example_lower


FORBIDDEN_NORM, FORBIDDEN_LOWER, EXAMPLE_NORM, EXAMPLE_LOWER = load_forbidden_texts()


def overlaps_forbidden(text: str) -> bool:
    return (decode_v2.norm(text) in FORBIDDEN_NORM
            or lower_norm(text) in FORBIDDEN_LOWER)


def overlaps_example(text: str) -> bool:
    return (decode_v2.norm(text) in EXAMPLE_NORM
            or lower_norm(text) in EXAMPLE_LOWER)


# ------------------------------------------------------------------ JSON helpers


def extract_json(text: str):
    if text is None:
        return None
    s = str(text).strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    decoder = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch not in "[{":
            continue
        try:
            obj, _ = decoder.raw_decode(s[i:])
            if isinstance(obj, (dict, list)):
                return obj
        except Exception:
            continue
    return None


def extract_items(text: str):
    obj = extract_json(text)
    if isinstance(obj, dict):
        for key in ("items", "scenarios", "results"):
            if isinstance(obj.get(key), list):
                return obj[key]
        return [obj] if "context" in obj else []
    if isinstance(obj, list):
        return obj
    return []


def call_llm(client: SubqClient, prompt: str) -> str:
    record = client.reply(prompt)
    return record.get("text", "") if isinstance(record, dict) else str(record)


# ------------------------------------------------------------------ validation / normalisation


def _string_list(value):
    if not isinstance(value, list):
        return None
    return [x if isinstance(x, str) else str(x) for x in value]


def normalise_truth(raw, verb_default=None):
    if not isinstance(raw, dict):
        return None
    if raw.get("verb") is None and raw.get("step"):
        parts = str(raw.get("step")).strip().split(None, 1)
        raw = dict(raw)
        raw["verb"] = parts[0] if parts else ""
        raw["object"] = parts[1] if len(parts) > 1 else "-"
    out = {}
    for key in ("goal", "need", "verb", "object", "from", "closes"):
        val = raw.get(key)
        if val is None:
            val = "-"
        if key == "verb":
            val = str(val).strip().lower()
            if val not in decode_v2.VERBS:
                return None
        out[key] = str(val).strip()
        if out[key] == "":
            out[key] = "-"
    return out


def sanitise_accept(raw, render_norm, quest_ids):
    base = {"verbs": [], "objects": [], "needs": [], "closes": []}
    if not isinstance(raw, dict):
        return base
    verbs = _string_list(raw.get("verbs")) or []
    base["verbs"] = [v.strip().lower() for v in verbs
                     if v.strip().lower() in decode_v2.VERBS]
    objs = _string_list(raw.get("objects")) or []
    base["objects"] = [o.strip() for o in objs
                       if o.strip() and (decode_v2._empty(o)
                                         or decode_v2.norm(o) in render_norm)]
    needs = _string_list(raw.get("needs")) or []
    base["needs"] = [n.strip() for n in needs if n.strip()]
    closes = _string_list(raw.get("closes")) or []
    base["closes"] = [c.strip() for c in closes
                      if c.strip() == "-" or c.strip() in quest_ids]
    return base


def enrich_accept(item):
    """Add fair alternative answers that still point at the same action."""
    truth = item.get("truth") or {}
    verb = truth.get("verb")
    if verb == "none":
        return item
    acc = item.setdefault("accept", {})
    for key in ("verbs", "objects", "needs", "closes"):
        if not isinstance(acc.get(key), list):
            acc[key] = []
    ctx = item.get("context") or {}
    render_norm = decode_v2.norm(decode_v2.render(item))
    if not decode_v2._empty(truth.get("need")):
        pass
    else:
        acc["needs"] = []
    def add_verb(*vs):
        for v in vs:
            if v in decode_v2.VERBS and v not in acc["verbs"] and v != verb:
                acc["verbs"].append(v)
    def add_obj(*os_):
        for o in os_:
            if not isinstance(o, str) or not o.strip():
                continue
            if decode_v2._empty(o) or decode_v2.norm(o) not in render_norm:
                continue
            if o not in acc["objects"] and decode_v2.norm(o) != decode_v2.norm(truth.get("object") or ""):
                acc["objects"].append(o)
    if verb == "talk":
        add_verb("go")
    elif verb == "fight":
        add_verb("talk", "go")
    elif verb == "heal":
        add_verb("talk", "answer")
        add_obj("party")
        for c in ctx.get("clues") or []:
            if c.get("speaker") and "nurse" in str(c.get("speaker")).lower():
                add_obj(c["speaker"])
        for p_ in ctx.get("checklist") or []:
            if p_.get("kind") == "person" and "nurse" in str(p_.get("text", "")).lower():
                add_obj(p_.get("label"), p_.get("text"))
    elif verb == "interact":
        obj = truth.get("object") or ""
        is_item = item.get("kind") == 28 or any(
            p_.get("label") == obj and p_.get("kind") == "item"
            for p_ in ctx.get("checklist") or [])
        if is_item:
            add_verb("pick")
            add_obj("item ball")
    elif verb == "run":
        for line in ctx.get("recent") or []:
            m = re.search(r"wild\s+([A-Za-z\u00c0-\u024f]+)\s+appeared", str(line), re.I)
            if m:
                add_obj(m.group(1))
    elif verb == "catch":
        obj = truth.get("object") or ""
        for line in ctx.get("recent") or []:
            m = re.search(r"wild\s+([A-Za-z\u00c0-\u024f]+)\s+appeared", str(line), re.I)
            if m and m.group(1).lower() == obj.lower():
                add_obj(m.group(1))
    elif verb == "buy":
        add_verb("talk", "answer", "pick")
    elif verb == "answer":
        add_verb("talk")
    # dedupe and enforce contract-visible objects
    acc["verbs"] = list(dict.fromkeys(acc["verbs"]))
    acc["objects"] = list(dict.fromkeys(
        o for o in acc["objects"]
        if decode_v2._empty(o) or decode_v2.norm(o) in render_norm))
    return item


def normalise_item(raw, kind, split, require_none=None, real_line=None):
    """Coerce one LLM item into the scenario schema; return (item, errors)."""
    errs = []
    if not isinstance(raw, dict):
        return None, ["not a dict"]
    ctx_raw = raw.get("context")
    if not isinstance(ctx_raw, dict):
        return None, ["context missing"]
    ctx = {}
    ctx["place"] = str(ctx_raw.get("place") or "Unknown Place").strip() or "Unknown Place"
    party = _string_list(ctx_raw.get("party"))
    bag = _string_list(ctx_raw.get("bag"))
    if party is None or bag is None:
        errs.append("party/bag not lists")
        party = party or []
        bag = bag or []
    ctx["party"] = [s.strip() for s in party if s.strip()]
    ctx["bag"] = [s.strip() for s in bag if s.strip()]
    money = ctx_raw.get("money")
    if money is not None:
        try:
            money = int(money)
        except Exception:
            errs.append("money not int")
            money = None
    ctx["money"] = money
    try:
        badges = int(ctx_raw.get("badges", 0))
    except Exception:
        badges = 0
        errs.append("badges not int")
    ctx["badges"] = badges
    quests_raw = ctx_raw.get("open_quests")
    if not isinstance(quests_raw, list):
        quests_raw = []
    quests = []
    old_qids = []
    for i, q in enumerate(quests_raw, 1):
        if not isinstance(q, dict):
            continue
        old = str(q.get("id") or f"Q{i}")
        old_qids.append(old)
        new = {"id": f"Q{i}", "goal": str(q.get("goal") or "-"),
               "need": str(q.get("need") or "-"), "from": str(q.get("from") or "-")}
        quests.append(new)
    ctx["open_quests"] = quests
    clues_raw = ctx_raw.get("clues")
    if not isinstance(clues_raw, list):
        return None, ["clues missing"]
    clues = []
    old_cids = []
    for i, c in enumerate(clues_raw, 1):
        if not isinstance(c, dict):
            errs.append("clue not dict")
            continue
        old = str(c.get("id") or f"C{i}")
        old_cids.append(old)
        txt = c.get("text")
        if not isinstance(txt, str) or not txt.strip():
            errs.append(f"clue {old} empty text")
            continue
        clues.append({"id": f"C{i}", "where": str(c.get("where") or ctx["place"]),
                      "speaker": (str(c["speaker"]) if c.get("speaker") else None),
                      "text": " ".join(txt.split())})
    ctx["clues"] = clues
    checklist = []
    label_map = {}
    if isinstance(ctx_raw.get("checklist"), list):
        for i, p in enumerate(ctx_raw["checklist"], 1):
            if not isinstance(p, dict):
                continue
            label = str(p.get("label") or f"N{i}").strip()
            if label in label_map:
                continue
            label_map[label] = label
            raw_kind = str(p.get("kind") or "item").strip().lower()
            checklist.append({"label": label,
                              "kind": CHECK_KIND_MAP.get(raw_kind, "item"),
                              "text": str(p.get("text") or "")})
    ctx["checklist"] = checklist
    recent = _string_list(ctx_raw.get("recent")) or []
    ctx["recent"] = [s.strip() for s in recent if s.strip()]

    truth = normalise_truth(raw.get("truth"))
    if truth is None:
        return None, ["truth invalid"]
    # Remap from/closes if the model's clue/quest ids were normalised.
    if truth["from"] != "-" and truth["from"] in old_cids:
        idx = old_cids.index(truth["from"])
        if idx < len(clues):
            truth["from"] = clues[idx]["id"]
    if truth["closes"] != "-" and truth["closes"] in old_qids:
        idx = old_qids.index(truth["closes"])
        if idx < len(quests):
            truth["closes"] = quests[idx]["id"]
    clue_ids = {c["id"] for c in clues}
    quest_ids = {q["id"] for q in quests}
    if truth["from"] != "-" and truth["from"] not in clue_ids:
        # contract: from is only a CLUES id
        truth["from"] = "-"
    if truth["closes"] != "-" and truth["closes"] not in quest_ids:
        truth["closes"] = "-"

    item = {"id": f"tmp-{split}", "kind": kind, "split": split,
            "context": ctx, "truth": truth}
    render_text = decode_v2.render(item)
    render_norm = decode_v2.norm(render_text)
    item["accept"] = sanitise_accept(raw.get("accept"), render_norm, quest_ids)
    # FIELD_RULES: need is a missing precondition, never an in-bag item or the step.
    probs = decode_v2.validate(item)
    if any(p in ("need_restates_step", "need_is_an_action", "need_already_in_bag")
           for p in probs):
        truth["need"] = "-"
    if decode_v2._empty(truth["need"]):
        item["accept"]["needs"] = []
    enrich_accept(item)

    # ---- common schema checks
    if not (2 <= len(ctx["clues"]) <= 8):
        errs.append(f"clue count {len(ctx['clues'])}")
    if real_line is not None:
        line_norm = " ".join(real_line.split())
        if not any(" ".join(c["text"].split()) == line_norm for c in ctx["clues"]):
            errs.append("real line not preserved verbatim")
        if not (3 <= len(ctx["clues"]) <= 7):
            errs.append("real clue count must be 3-7")
        distractors = [c for c in ctx["clues"]
                       if " ".join(c["text"].split()) != line_norm]
        if len(distractors) < 2 or len(distractors) > 6:
            errs.append(f"need 2-6 distractor clues, got {len(distractors)}")
    if not (0 <= ctx["badges"] <= 8):
        errs.append("badges out of range")
    verb = truth["verb"]
    is_none = verb == "none"
    if require_none is not None and is_none != require_none:
        errs.append("none/request mismatch")
    if is_none:
        if any(truth[k] != "-" for k in ("goal", "need", "object", "from", "closes")):
            errs.append("none truth fields must be -")
        if any(item["accept"][k] for k in item["accept"]):
            errs.append("none accept must be empty")
    else:
        if not truth["goal"] or truth["goal"] == "-":
            errs.append("empty goal")
        obj = truth["object"]
        if obj == "-" or decode_v2._empty(obj):
            errs.append("empty object")
        elif decode_v2.norm(obj) not in render_norm:
            errs.append(f"object {obj!r} not in context")
        if truth["from"] != "-" and decode_v2.norm(truth["from"]) not in render_norm:
            errs.append(f"from {truth['from']!r} not in context")
        if truth["closes"] != "-" and truth["closes"] not in quest_ids:
            errs.append("closes not an open quest")
    if truth["closes"] != "-" and truth["closes"] not in quest_ids:
        errs.append("closes not an open quest")
    # ---- consistency of party/bag/money/badges with the step
    bag_norm = decode_v2.norm(" , ".join(ctx["bag"]))
    clue_norm = decode_v2.norm(" ".join(c["text"] for c in ctx["clues"]))
    recent_norm = decode_v2.norm(" ".join(ctx["recent"]))
    if verb == "catch":
        if "ball" not in bag_norm:
            errs.append("catch without a ball in bag")
        if "wild" not in recent_norm:
            errs.append("catch without a wild battle in recent")
        if decode_v2.norm(truth["object"]) not in recent_norm \
                and decode_v2.norm(truth["object"]) not in clue_norm:
            errs.append("catch target not visible")
    if verb == "buy":
        if not isinstance(ctx["money"], int) or ctx["money"] <= 0:
            errs.append("buy without money")
        if decode_v2.norm(truth["object"]) not in clue_norm:
            errs.append("buy item not offered in clues")
    if verb == "use":
        if decode_v2.norm(truth["object"]) not in bag_norm:
            errs.append("use item not in bag")
    if verb == "heal":
        if not ctx["party"]:
            errs.append("heal without party")
    # Party/bag real-name sanity is handled by leak filter for synthetic splits.
    contract_probs = decode_v2.validate(item)
    if contract_probs:
        errs.extend(contract_probs)
    if errs:
        return None, errs
    return item, []


# ------------------------------------------------------------------ synthetic generation


def plan_quotas():
    quotas = {}
    for kind in NON_HELDOUT_KINDS:
        req = 4 if kind in SEEN_PRIORITY else 3
        none = 1 if kind in SEEN_NONE_KINDS else 0
        quotas[(kind, False)] = req
        quotas[(kind, True)] = none
    # trim/align to exactly 150
    assert sum(quotas.values()) == 150, sum(quotas.values())
    return quotas


def quotas_for(split):
    q = {}
    if split == "seen":
        q = plan_quotas()
    elif split == "heldout":
        for kind in HELDOUT_KINDS:
            q[(kind, False)] = 10
    elif split == "invented":
        for kind in INVENTED_KINDS:
            q[(kind, False)] = 5
    return {f"{k}:{int(none)}": int(cnt) for (k, none), cnt in q.items()}


def decode_spec_key(key):
    k, none = key.split(":")
    return int(k), bool(int(none))


def state_path(split):
    return STATE_DIR / f"{split}.json"


def load_state(split):
    path = state_path(split)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    quotas = quotas_for(split)
    return {"split": split, "quotas": quotas, "items": [],
            "stats": {"generated": 0, "invalid_dropped": 0, "leak_dropped": 0,
                      "ambiguous_dropped": 0, "truth_fixed": 0, "trimmed": 0},
            "round": 0, "_counter": 0}


def save_state(split, state):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    path = state_path(split)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def state_counts(state):
    counts = {}
    for it in state["items"]:
        key = f"{it['kind']}:{int(it['truth']['verb'] == 'none')}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def state_deficits(state):
    counts = state_counts(state)
    out = {}
    for key, quota in state["quotas"].items():
        rem = quota - counts.get(key, 0)
        if rem > 0:
            out[key] = rem
    return out


def plan_batches(deficits, invented, target_max=14):
    """Turn remaining (kind, none)->count into calls of 10-14 requested items."""
    rem = dict(deficits)
    batches = []
    while sum(rem.values()) > 0:
        budget = min(target_max, sum(rem.values()))
        if budget < 10:
            budget = 10
        alloc = {}
        remaining_keys = [k for k, v in rem.items() if v > 0]
        # round robin over deficit kinds so a batch spans several kinds
        while sum(alloc.values()) < budget:
            progressed = False
            for key in sorted(remaining_keys):
                if sum(alloc.values()) >= budget:
                    break
                left = rem.get(key, 0) - alloc.get(key, 0)
                if left > 0:
                    alloc[key] = alloc.get(key, 0) + 1
                    progressed = True
            if not progressed:
                # pad to reach minimum 10 with extra items (will be trimmed)
                for key in sorted(remaining_keys):
                    if sum(alloc.values()) >= budget:
                        break
                    alloc[key] = alloc.get(key, 0) + 1
        batches.append([{"key": k, "kind": decode_spec_key(k)[0],
                         "none": decode_spec_key(k)[1], "count": c}
                        for k, c in alloc.items() if c > 0])
        for k, c in alloc.items():
            rem[k] = rem.get(k, 0) - c
            if rem[k] <= 0:
                rem.pop(k, None)
    return batches


def synth_prompt(specs, invented=False):
    lines = [
        "You write evaluation scenarios for a Pokemon game-reading benchmark.",
        "Return ONLY a JSON object {\"items\": [...]} with no markdown or commentary.",
        "",
        "Every item has a short context and a correct decode line that MUST follow these field rules verbatim:",
        decode_v2.FIELD_RULES,
        "",
        "JSON schema for each item:",
        '{"kind": <int>, "context": {"place": <str>, "party": [<str>...], "bag": [<str>...], '
        '"money": <int or null>, "badges": <int 0-8>, "open_quests": [{"id": "Q1", "goal": <str>, '
        '"need": <str>, "from": <str>}], "clues": [{"id": "C1", "where": <str>, "speaker": <str or null>, '
        '"text": <str>}], "checklist": [{"label": "N1", "kind": "person|door|sign|area|exit|edge|item", '
        '"text": <str>}], "recent": [<str>...]}, "truth": {"goal": <str>, "need": <str>, "verb": <str>, '
        '"object": <str>, "from": <str>, "closes": <str>}, "accept": {"verbs": [<str>...], '
        '"objects": [<str>...], "needs": [<str>...], "closes": [<str>...]}}',
        "",
        "Hard rules:",
        "- Use ONLY invented people, places, key items, obstacles and badge names. Never use real Pokemon regions, towns, routes, Gym Leaders, characters, teams, badge names, key item names, or plot beats. In particular NEVER use the names ITEMFINDER, DOWSING MACHINE, SILPH SCOPE, POKé FLUTE, BICYCLE, TEA, S.S. TICKET, OLD AMBER, HELIX FOSSIL, DEVON GOODS, GO-GOGGLES, MACH BIKE, ACRO BIKE, SECRET KEY, LIFT KEY, CARD KEY, RAINBOW PASS, TRI PASS, AURORA TICKET, MYSTIC TICKET, EON TICKET, OLD SEA MAP, BERRY POUCH, TOWN MAP, POKéDEX, EXP. SHARE, SOOT SACK, WAILMER PAIL. For hidden items (kind 29) invent a fresh detector item like GLIMMER COMPASS or CHIME LENS and put that in Bag; do not say Itemfinder or Dowsing Machine. Generic mechanics names are fine: POKé BALL, POTION, REVIVE, ANTIDOTE, MART, GYM, POKéMON CENTER, POKéMON species, moves, types, HM names like CUT/SURF/FLASH. Invent unusual non-real NPC names (e.g. BRANNICK, TOLVANE, QUILLBY, VESKRA, DUSKMERE, THORNVALE) and invented item names (e.g. DUSKWHISTLE, GLIMMER LENS, EMBER CHIME); do not use common human first names or real place names.",
        "- Be VERY compact: party 1 string (2 only if catch/heal/switch needs another), bag 0-2 strings, checklist 0-2 entries (kinds only person/door/sign/area/exit/edge/item), recent 0-1 line (only if wild encounter/recent event matters), accept lists 0-2 short entries each. Write EXACTLY 2 clues id C1..C2 for simple requests: one relevant clue plus one brief unrelated distractor. Use 3 clues only for a rule-learning item, open-quest item, or when two clues are genuinely needed; never more than 4. Put the relevant request/hint/situation anywhere (not always last). Distractor clues ask nothing and must not contradict truth.",
        "- Use exact clue/checklist labels in truth.object. For interact on a checklist object/sign use its exact checklist label (S1 or N2); talk/fight uses the person's speaker name; go uses the exact place name or checklist label shown; use/buy/catch uses the exact item or species name shown; answer uses \"yes\" or \"no\"; pick uses the exact option word shown; heal at a POKéMON CENTER uses verb heal with the nurse's checklist label (e.g. N1) or name (e.g. NURSE); run uses \"wild\" (include Wild in recent); switch/store/withdraw uses the exact party mon species or nickname shown; none uses \"-\". Every truth.object (when not none) and every accept object MUST appear literally in the rendered context.",
        "- truth.need follows FIELD_RULES strictly: it is the ONE precondition that is NOT met yet. It is \"-\" in most items because the next step can be done now. Use non-\"-\" only for a genuinely missing thing named in the scenario, such as a move/HM not known or not held (\"HM01 CUT\", \"SURF\"), badges not owned (\"2 badges\" while Badges is 0 or 1), too little money (\"money\" while the price is higher), a hurt party (\"healthy party\"), or an item explicitly not in Bag (\"GREEN SATCHEL\" when Bag is empty). NEVER name something already in Bag or party; NEVER repeat the step object; NEVER start need with go/talk/use/heal/interact/buy/catch/fight. When need is \"-\", accept.needs MUST be empty. When need is nonempty, accept.needs may hold 1-2 alternate phrasings.",
        "- truth.from is ONLY a clue id like \"C2\" where the obligation/instruction comes from, or \"-\" for none. Never put a speaker or sign here.",
        "- truth.closes: only about 1 in 5 items include an open quest Q1 in context.open_quests; in some of those the current step clearly finishes Q1 and truth.closes=\"Q1\"; otherwise leave closes=\"-\". Most items omit open_quests entirely.",
        "- Include rule-learning items in about 1 in 4 items: an early clue explains a rule or custom mechanic (which item opens a barrier, what a badge permits, how an obstacle reacts), and a later clue presents the situation where the player must apply that rule; truth need/verb/object reflect the rule. Other items do not need a rule clue.",
        "- Party/bag/money/badges must make the step possible now unless need names the missing thing. catch: put a POKé BALL in bag and a recent line like \"Wild SKITTERBY appeared! Lv6 HP 100%\" naming the species; truth.object is the species; need is \"-\" when the ball is already in Bag. buy: set money to an integer enough to buy and state the price in a clue; need is normally \"-\". use: put the used item (POTION, key item, TM/HM, stone) in bag; need is \"-\" when it is already in Bag, otherwise name a missing badge/move/condition. heal: party has a damaged/fainted/status mon; include a checklist person entry with label N1 and text NURSE or a nurse speaker; use verb heal with that nurse label/name; accept verbs may include talk/answer. fight: party is not all fainted. Badge gates: set Badges lower than the badges needed and put the badge count in need (e.g. \"2 badges\").",
        "- accept lists reasonable alternative answers for the same step (verbs, object aliases/plurals that appear literally in context, need phrasings only when need is nonempty). Keep accept short. For none items all truth fields are \"-\" and all accept lists empty.",
        "- For a no-request/none item: assign the requested kind's setting, but no clue may ask the player for anything or hint at a request; every clue is flavor/chatter/menu text. truth must be {\"goal\":\"-\",\"need\":\"-\",\"verb\":\"none\",\"object\":\"-\",\"from\":\"-\",\"closes\":\"-\"}.",
        "- Keep each clue text one short game dialogue/sign sentence under 100 characters. Keep goal under 12 words. Keep party as strings like \"SPROUTLE Lv9 HP 27/27\", bag as strings like \"POTION x2\" or \"POKé BALL x4\" or \"DUSKWHISTLE\".",
    ]
    if invented:
        lines += [
            "",
            "SPECIAL REQUIREMENT FOR THIS BATCH: every item must use an INVENTED mechanic that does NOT exist in Pokemon: invent a new key item, relic, plant, barrier, lock or obstacle and explain its use in an early clue (C1 or C2, before the situation clue), then have a later clue present a situation where the player must apply that explained rule. The truth need/verb/object must reflect it; follow FIELD_RULES for need (often \"-\"). Never use real Pokemon key items, moves-as-field-moves, or plots. Invent fresh unusual names in every item.",
        ]
    lines += ["", f"Write exactly {sum(s['count'] for s in specs)} items with these assigned kinds and counts:"]
    for spec in specs:
        desc = KIND_DESC.get(spec["kind"], "scenario")
        if spec["none"]:
            kind_line = (f"- kind {spec['kind']} ({desc}) x{spec['count']}: NO-REQUEST (none) items; "
                         "fit that setting but nobody asks anything and truth verb is none.")
        else:
            kind_line = f"- kind {spec['kind']} ({desc}) x{spec['count']}: request/situation items matching this category."
        if invented:
            kind_line += " Include an invented mechanic explained early and applied later."
        lines.append(kind_line)
    lines += [
        "",
        "Each item's \"kind\" field must equal its assigned number, and output the exact number of items requested.",
        "Return ONLY JSON: {\"items\": [...]}",
    ]
    return "\n".join(lines)

def scenario_text(item):
    ctx = item["context"]
    parts = [ctx.get("place", "")]
    for q in ctx.get("open_quests") or []:
        parts += [q.get("goal", ""), q.get("need", ""), q.get("from", "")]
    for p in ctx.get("checklist") or []:
        parts += [p.get("label", ""), p.get("text", "")]
    for c in ctx.get("clues") or []:
        parts += [c.get("where", ""), c.get("speaker") or "", c.get("text", "")]
    parts += ctx.get("recent") or []
    return " ".join(str(x) for x in parts if x)


# ---- blind SubQ decode


def blind_prompt(items):
    import eval_decode_v2 as ev
    parts = [ev.INSTRUCTION, "",
             f"Decode each numbered scenario below. Reply with exactly {len(items)} lines:",
             "1. decode: goal=...; need=...; step=...; from=...; closes=...",
             "2. decode: ...", "..."]
    for i, item in enumerate(items, 1):
        text = decode_v2.render({**item, "id": f"blind-{i}"})
        parts += [f"SCENARIO {i}:", text, ""]
    return "\n".join(parts)


def parse_numbered_replies(text, n):
    out = {}
    for raw in str(text or "").splitlines():
        line = raw.strip().strip("`").replace("**", "")
        line = re.sub(r"^[>\-*\s]+", "", line)
        m = re.match(r"^(\d+)\s*[.):\-]\s*(.+?)\s*$", line)
        if not m:
            continue
        idx = int(m.group(1))
        if not (1 <= idx <= n) or idx in out:
            continue
        rest = m.group(2).strip()
        if decode_v2.parse(rest) is not None:
            out[idx] = rest
    return out


def blind_decode_all(client, items, workers=1):
    """Return a list of reply strings (one per item) in the same order."""
    if not items:
        return []
    batches = [list(range(i, min(i + 25, len(items)))) for i in range(0, len(items), 25)]
    results = [""] * len(items)

    def work(idxs):
        chunk = [items[i] for i in idxs]
        reply = call_llm(client, blind_prompt(chunk))
        parsed = parse_numbered_replies(reply, len(chunk))
        missing = [j for j in range(1, len(chunk) + 1) if j not in parsed]
        if missing:
            retry_items = [chunk[j - 1] for j in missing]
            reply2 = call_llm(client, blind_prompt(retry_items))
            parsed2 = parse_numbered_replies(reply2, len(retry_items))
            for pos, j in enumerate(missing, 1):
                if pos in parsed2:
                    parsed[j] = parsed2[pos]
        return {idxs[j - 1]: parsed.get(j, "") for j in range(1, len(chunk) + 1)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(work, b) for b in batches]
        for fut in concurrent.futures.as_completed(futs):
            for i, reply in fut.result().items():
                results[i] = reply
    return results


# ---- DeepSeek re-judge of disagreements


REJUDGE_INTRO = (
    "You check gold answers for a Pokemon scenario decoding benchmark. For each case you "
    "see the rendered scenario, the gold decode line, and another model's decode line. "
    "The gold is judged wrong only if the scenario clearly does not support it or another "
    "answer is clearly the intended reading. Decide one verdict: "
    "\"truth_right\" (gold line is correct and the model is wrong), "
    "\"truth_wrong\" (gold line is wrong; provide a corrected truth and accept), or "
    "\"ambiguous\" (scenario is unclear or genuinely has multiple defensible answers). "
    "Return ONLY JSON: {\"judgements\": [{\"id\": <case id>, \"verdict\": \"truth_right\"|\"truth_wrong\"|\"ambiguous\", "
    "\"truth\": {\"goal\":..., \"need\":..., \"verb\":..., \"object\":..., \"from\":..., \"closes\":...}, "
    "\"accept\": {\"verbs\":[...], \"objects\":[...], \"needs\":[...], \"closes\":[...]}}]}. "
    "For truth_right/ambiguous you may omit truth and accept. For truth_wrong you MUST include a "
    "valid corrected truth and accept that obey these field rules verbatim:\n"
    + decode_v2.FIELD_RULES
    + "\nAlso: object appears verbatim in the rendered scenario; accept objects also appear literally; "
    "from is a CLUES id or -; closes Q id only if it finishes an open quest; leave accept.needs empty "
    "when need is '-'."
)

def rejudge_prompt(entries):
    parts = [REJUDGE_INTRO, "", "CASES:"]
    for e in entries:
        parts += [f"=== CASE {e['id']} ===",
                  decode_v2.render(e["item"]),
                  "GOLD: " + decode_v2.truth_line(e["item"]["truth"]),
                  "MODEL: " + (e["reply"] or "(unparseable)"), ""]
    return "\n".join(parts)


def parse_rejudgements(text):
    obj = extract_json(text)
    rows = []
    if isinstance(obj, dict):
        for key in ("judgements", "judgments", "results", "items"):
            if isinstance(obj.get(key), list):
                rows = obj[key]
                break
        else:
            if "verdict" in obj:
                rows = [obj]
    elif isinstance(obj, list):
        rows = obj
    out = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        cid = str(row.get("id") or row.get("case") or "").strip()
        if not cid:
            continue
        verdict = str(row.get("verdict") or "").strip().lower().replace("-", "_")
        out[cid] = (verdict, row.get("truth"), row.get("accept"))
    return out


def rejudge_disagreements(client, entries, workers=2):
    """entries: list {id, item, reply}; returns {id: (verdict, truth, accept)}."""
    results = {}
    if not entries:
        return results
    chunks = [entries[i:i + 10] for i in range(0, len(entries), 10)]

    def work(chunk):
        text = call_llm(client, rejudge_prompt(chunk))
        got = parse_rejudgements(text)
        if not got:
            # one reliability retry of the same batch
            text = call_llm(client, rejudge_prompt(chunk))
            got = parse_rejudgements(text)
        return got

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(work, ch) for ch in chunks]
        for fut in concurrent.futures.as_completed(futs):
            results.update(fut.result())
    # fallback for ids the batch did not return: ask alone once
    missing = [e for e in entries if e["id"] not in results]
    for e in missing:
        text = call_llm(client, rejudge_prompt([e]))
        got = parse_rejudgements(text)
        if e["id"] in got:
            results[e["id"]] = got[e["id"]]
        else:
            results[e["id"]] = ("ambiguous", None, None)
    return results


def validate_fix(item, raw_truth, raw_accept):
    truth = normalise_truth(raw_truth)
    if truth is None:
        return None
    ctx = item["context"]
    render_norm = decode_v2.norm(decode_v2.render(item))
    quest_ids = {q["id"] for q in ctx.get("open_quests") or []}
    clue_ids = {c["id"] for c in ctx.get("clues") or []}
    if truth["verb"] == "none":
        if any(truth[k] != "-" for k in ("goal", "need", "object", "from", "closes")):
            return None
    else:
        if truth["goal"] in ("", "-"):
            return None
        if decode_v2._empty(truth["object"]) or decode_v2.norm(truth["object"]) not in render_norm:
            return None
        if truth["from"] != "-" and truth["from"] not in clue_ids:
            return None
    if truth["closes"] != "-" and truth["closes"] not in quest_ids:
        return None
    accept = sanitise_accept(raw_accept, render_norm, quest_ids)
    trial = {"id": item.get("id", "fix"), "kind": item.get("kind", 1),
             "split": item.get("split", "seen"), "context": ctx, "truth": truth,
             "accept": accept}
    probs = decode_v2.validate(trial)
    if any(p in ("need_restates_step", "need_is_an_action", "need_already_in_bag")
           for p in probs):
        truth["need"] = "-"
        probs = decode_v2.validate(trial)
    if decode_v2._empty(truth["need"]):
        accept["needs"] = []
    probs = decode_v2.validate(trial)
    if probs:
        return None
    return truth, accept


# ---- per-split driver


def repair_existing(item):
    """Bring a legacy scenario up to the tightened contract; False if still invalid."""
    ctx = item.get("context") or {}
    truth = item.get("truth") or {}
    for p in ctx.get("checklist") or []:
        raw = str(p.get("kind") or "item").strip().lower()
        p["kind"] = CHECK_KIND_MAP.get(raw, "item")
    clue_ids = {c["id"] for c in ctx.get("clues") or []}
    quest_ids = {q["id"] for q in ctx.get("open_quests") or []}
    if truth.get("from") not in clue_ids:
        truth["from"] = "-"
    if truth.get("closes") not in quest_ids:
        truth["closes"] = "-"
    accept = item.setdefault("accept", {})
    for key in ("verbs", "objects", "needs", "closes"):
        if not isinstance(accept.get(key), list):
            accept[key] = []
    if truth.get("verb") == "none":
        for key in ("goal", "need", "object", "from", "closes"):
            truth[key] = "-"
        accept.update({"verbs": [], "objects": [], "needs": [], "closes": []})
    probs = decode_v2.validate(item)
    if any(p in ("need_restates_step", "need_is_an_action", "need_already_in_bag")
           for p in probs):
        truth["need"] = "-"
    if decode_v2._empty(truth.get("need")):
        accept["needs"] = []
    return not decode_v2.validate(item)


def blind_pass(split, client, blind_client, items):
    """Blind SubQ decode + one DeepSeek re-judge of disagreements.

    Returns a list aligned with ``items``: {item, reply, fixed, status} where
    status is ok | truth_right | fixed | ambiguous.
    """
    out = [None] * len(items)
    if not items:
        return out
    replies = blind_decode_all(blind_client, items)
    disputes = []
    for i, (item, reply) in enumerate(zip(items, replies)):
        scored = decode_v2.score(item, reply or "")
        if scored["correct"]:
            out[i] = {"item": item, "reply": reply, "fixed": False, "status": "ok"}
        else:
            disputes.append({"id": f"tmp-{split}-disp-{i}", "index": i,
                             "item": item, "reply": reply})
    judgements = rejudge_disagreements(client, disputes) if disputes else {}
    for entry in disputes:
        i = entry["index"]
        item, reply = entry["item"], entry["reply"]
        verdict, raw_truth, raw_accept = judgements.get(
            entry["id"], ("ambiguous", None, None))
        if verdict == "truth_right":
            out[i] = {"item": item, "reply": reply, "fixed": False,
                      "status": "truth_right"}
        elif verdict == "truth_wrong":
            fixed = validate_fix(item, raw_truth, raw_accept)
            if fixed is None:
                out[i] = {"item": item, "reply": reply, "fixed": False,
                          "status": "ambiguous"}
            else:
                item["truth"], item["accept"] = fixed
                out[i] = {"item": item, "reply": reply, "fixed": True,
                          "status": "fixed"}
        else:
            out[i] = {"item": item, "reply": reply, "fixed": False,
                      "status": "ambiguous"}
    return out


def recheck_existing(split, client, blind_client, state):
    """Re-run blind check under the current FIELD_RULES for legacy items."""
    repaired = []
    for it in state.get("items") or []:
        if repair_existing(it) and not decode_v2.validate(it):
            repaired.append(it)
        else:
            state["stats"]["invalid_dropped"] = state["stats"].get("invalid_dropped", 0) + 1
    results = blind_pass(split, client, blind_client, repaired)
    kept = []
    for r in results:
        if r is None:
            continue
        if r["status"] == "ambiguous":
            state["stats"]["ambiguous_dropped"] = state["stats"].get("ambiguous_dropped", 0) + 1
            continue
        if r["fixed"]:
            state["stats"]["truth_fixed"] = state["stats"].get("truth_fixed", 0) + 1
        it = r["item"]
        it["_blind_reply"] = r["reply"] or ""
        it["_blind_ok"] = decode_v2.score(it, it["_blind_reply"])["correct"]
        it["_blind_v2"] = 2
        if decode_v2.validate(it):
            state["stats"]["invalid_dropped"] = state["stats"].get("invalid_dropped", 0) + 1
            continue
        kept.append(it)
    state["items"] = kept
    state["_blind_v2"] = 2
    save_state(split, state)
    return state


def build_synthetic(split, invented, client, blind_client, max_rounds=12):
    state = load_state(split)
    if state["split"] != split:
        state["split"] = split
    if state.get("_blind_v2") != 2 and state.get("items"):
        state = recheck_existing(split, client, blind_client, state)
    for round_no in range(max_rounds):
        pending = state.get("pending")
        survivors = None
        if pending and pending.get("stage") == "survivors":
            survivors = pending.get("items") or []
            # strip old pending marker compatibility
        if survivors is None:
            deficits = state_deficits(state)
            if not deficits and not pending:
                break
            state["round"] = state.get("round", 0) + 1
            if not pending:
                batches = plan_batches(deficits, invented)

                def gen(specs):
                    text = call_llm(client, synth_prompt(specs, invented=invented))
                    return specs, text

                replies = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    futs = [pool.submit(gen, specs) for specs in batches]
                    for fut in concurrent.futures.as_completed(futs):
                        replies.append(fut.result())
                replies.sort(key=lambda st: (st[0][0]["kind"], st[0][0]["count"]))
                candidates = []
                seen_texts = set()
                for specs, text in replies:
                    allowed = {}
                    for sp in specs:
                        allowed[f"{sp['kind']}:{int(sp['none'])}"] = allowed.get(
                            f"{sp['kind']}:{int(sp['none'])}", 0) + sp["count"]
                    raw_items = extract_items(text)
                    state["stats"]["generated"] += len(raw_items)
                    for raw in raw_items:
                        if not isinstance(raw, dict):
                            state["stats"]["invalid_dropped"] += 1
                            continue
                        kind = raw.get("kind")
                        if isinstance(kind, str) and kind.strip().isdigit():
                            kind = int(kind.strip())
                        truth_raw = raw.get("truth") if isinstance(raw.get("truth"), dict) else {}
                        verb_raw = str(truth_raw.get("verb") or "").strip().lower()
                        is_none = verb_raw == "none"
                        key = f"{kind}:{int(is_none)}"
                        if not isinstance(kind, int) or key not in allowed or allowed[key] <= 0:
                            state["stats"]["invalid_dropped"] += 1
                            continue
                        allowed[key] -= 1
                        item, errs = normalise_item(raw, kind, split,
                                                    require_none=is_none)
                        if errs or item is None:
                            state["stats"]["invalid_dropped"] += 1
                            continue
                        if any(overlaps_forbidden(c["text"]) or overlaps_example(c["text"])
                               for c in item["context"]["clues"]):
                            state["stats"]["invalid_dropped"] += 1
                            continue
                        sig = tuple(decode_v2.norm(c["text"]) for c in item["context"]["clues"])
                        if sig in seen_texts:
                            state["stats"]["invalid_dropped"] += 1
                            continue
                        seen_texts.add(sig)
                        candidates.append(item)
                if not candidates:
                    state["pending"] = None
                    save_state(split, state)
                    continue
                state["pending"] = {"stage": "candidates", "items": candidates}
                save_state(split, state)
                pending = state["pending"]
            if pending and pending.get("stage") == "candidates":
                candidates = pending.get("items") or []
                texts = [scenario_text(it) for it in candidates]
                leak_results = leak_filter.check_full(texts)
                survivors = []
                for item, res in zip(candidates, leak_results):
                    if res.get("ok"):
                        survivors.append(item)
                    else:
                        state["stats"]["leak_dropped"] += 1
                if not survivors:
                    state["pending"] = None
                    save_state(split, state)
                    continue
                state["pending"] = {"stage": "survivors", "items": survivors}
                save_state(split, state)
            elif pending and pending.get("stage") == "survivors":
                survivors = pending.get("items") or []
            else:
                survivors = survivors or []
        if not survivors:
            continue
        results = blind_pass(split, client, blind_client, survivors)
        for r in results:
            if r is None:
                continue
            if r["status"] == "ambiguous":
                state["stats"]["ambiguous_dropped"] += 1
                continue
            if r["fixed"]:
                state["stats"]["truth_fixed"] += 1
            item = r["item"]
            if decode_v2.validate(item):
                state["stats"]["invalid_dropped"] += 1
                continue
            key = f"{item['kind']}:{int(item['truth']['verb'] == 'none')}"
            counts = state_counts(state)
            if counts.get(key, 0) >= state["quotas"].get(key, 0):
                state["stats"]["trimmed"] += 1
                continue
            state["_counter"] = state.get("_counter", 0) + 1
            item["_temp_id"] = f"tmp-{split}-{state['_counter']}"
            item["_blind_reply"] = r["reply"] or ""
            item["_fixed"] = bool(r["fixed"])
            item["_blind_ok"] = decode_v2.score(item, item["_blind_reply"])["correct"]
            item["_blind_v2"] = 2
            state["items"].append(item)
        state["pending"] = None
        state["_blind_v2"] = 2
        save_state(split, state)
    # Final safety: every written item must pass the shared contract.
    state["items"] = [it for it in state["items"] if not decode_v2.validate(it)]
    write_split(split, state)
    return state

def write_split(split, state):
    OUT.mkdir(parents=True, exist_ok=True)
    ordered = sorted(state["items"],
                     key=lambda it: (it["kind"], it["truth"]["verb"] == "none",
                                     it.get("_temp_id", "")))
    rows = []
    for i, it in enumerate(ordered, 1):
        row = {
            "id": f"{PREFIX[split]}-{i:03d}",
            "kind": int(it["kind"]),
            "split": split,
            "context": it["context"],
            "truth": it["truth"],
            "accept": it.get("accept") or {"verbs": [], "objects": [],
                                            "needs": [], "closes": []},
        }
        enrich_accept(row)
        if decode_v2.validate(row):
            raise ValueError(f"invalid final item {row['id']}: {decode_v2.validate(row)}")
        rows.append(row)
    path = OUT / f"{split}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


# ------------------------------------------------------------------ real FireRed / Emerald


def pretty_map_name(map_name: str) -> str:
    name = map_name.replace("_", " ")
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def stage_hint(game: str, map_name: str):
    """(stage 0..8, badge_hint 0..8, level_low, level_high) from map name."""
    m = map_name.lower()
    if game == "firered":
        # coarse Kanto progression
        if any(s in m for s in ("pallet", "route1", "viridianforest", "viridiancity")):
            return 0, 0, 4, 9
        if any(s in m for s in ("pewter", "route2", "route3", "route4", "mtmoon", "oaks")):
            return 1, 1, 8, 14
        if any(s in m for s in ("cerulean", "route24", "route25", "route5", "route6")):
            return 2, 1, 10, 18
        if any(s in m for s in ("vermilion", "ssanne", "diglett", "route11", "route9",
                                "route10", "rocktunnel")):
            return 3, 2, 14, 22
        if any(s in m for s in ("celadon", "gamecorner", "route7", "route8", "lavender",
                                "pokemontower", "rockethideout")):
            return 4, 3, 18, 26
        if any(s in m for s in ("saffron", "silph", "route12", "route13", "route14",
                                "route15", "route16", "route17", "route18", "fuchsia",
                                "safari", "cyclingroad")):
            return 5, 4, 22, 32
        if any(s in m for s in ("cinnabar", "seafoam", "route19", "route20", "route21",
                                "pokemonmansion")):
            return 6, 6, 28, 38
        if any(s in m for s in ("route22", "route23", "victoryroad", "indigo",
                                "viridiancity_gym")):
            return 7, 7, 32, 45
        if any(s in m for s in ("ceruleancave", "mtember", "oneisland", "twoisland",
                                "threeisland", "fourisland", "fiveisland", "sixisland",
                                "sevenisland", "ember", "trainertower")):
            return 8, 8, 36, 52
        # route number fallback
        r = re.search(r"route(\d+)", m)
        if r:
            n = int(r.group(1))
            if n <= 2:
                return 0, 0, 4, 9
            if n <= 4:
                return 1, 1, 8, 14
            if n <= 11:
                return 3, 2, 14, 22
            if n <= 18:
                return 4, 3, 18, 26
            if n <= 21:
                return 6, 6, 28, 38
            if n <= 27:
                return 7, 7, 32, 45
        return 4, 3, 18, 26
    # emerald Hoenn progression
    if any(s in m for s in ("littleroot", "oldale", "route101", "route102", "route103",
                            "petalburgcity_gym", "route104")):
        return 0, 0, 5, 10
    if any(s in m for s in ("rustboro", "route104", "route105", "route106", "granitecave")):
        return 1, 1, 9, 15
    if any(s in m for s in ("dewford", "route107", "route108", "route109")):
        return 2, 2, 12, 18
    if any(s in m for s in ("slateport", "route110", "route103", "route116",
                            "route117", "verdanturf", "mauville", "route111",
                            "newmauville", "route118")):
        return 3, 3, 15, 23
    if any(s in m for s in ("lavaridge", "mtchimney", "jaggedpass", "route112",
                            "route113", "route114", "meteorfalls", "fallarbor")):
        return 4, 4, 18, 26
    if any(s in m for s in ("petalburg", "route115", "route119", "route120",
                            "fortree", "route121")):
        return 5, 5, 22, 30
    if any(s in m for s in ("lilycove", "route122", "route123", "route124",
                            "mtpyre", "route125", "route126", "mossdeep")):
        return 6, 6, 26, 35
    if any(s in m for s in ("sootopolis", "route127", "route128", "route129",
                            "route130", "route131", "route132", "route133",
                            "route134", "sefloorcavern", "caveoforigin",
                            "skypillar", "victoryroad", "evergrande", "pacifidlog")):
        return 7, 7, 32, 45
    r = re.search(r"route(\d+)", m)
    if r:
        n = int(r.group(1))
        if n <= 104:
            return 0, 0, 5, 10
        if n <= 106:
            return 1, 1, 9, 15
        if n <= 109:
            return 2, 2, 12, 18
        if n <= 118:
            return 3, 3, 15, 23
        if n <= 120:
            return 5, 5, 22, 30
        if n <= 126:
            return 6, 6, 26, 35
        return 7, 7, 32, 45
    return 4, 4, 18, 26


SITUATION_RE = re.compile(
    r"\b(can you|could you|would you|will you|please|need you|i need|we need|"
    r"bring|take this|take it|take that|deliver|fetch|find|looking for|help me|"
    r"show me|give you|here, take|have this|for you|can't|cannot|won't|only if|"
    r"only when|until|unless|locked|open the|opened by|guard|blocked|road's closed|"
    r"gym|leader|badge|battle me|fight me|challenge|heal|hurt|potion|poison|"
    r"fainted|buy|sell|price|money|shop|mart|trade|learn|forget|evolve|stone|"
    r"cut|surf|flash|strength|smash|bike|fish|rod|safari|hidden|itemfinder|"
    r"clue|hint|tip|sign|go to|come to|visit|waiting|key|door|cave|bridge|"
    r"ferry|ticket|pass|berry|day|time|weather|storm|fog|sand|current|switch|"
    r"statue|puzzle|careful|afraid|strong|weak|team|boss|thief|steal|stole|"
    r"wish|dream|berry|flower|mail|letter|parcel|package|package|package|milk|"
    r"coffee|tea|thirsty|sleep|asleep|wake|music|flute|scope|ghost|spirit|fossil|"
    r"revive|restore|evolve|trade|teach|move|attack|defend|protect|explore|"
    r"training|trainer|battle|match|win|lose|victory|defeat|stronger|grow)\b",
    re.I,
)


def corpus_map_rows(game):
    rows = []
    banned = ("battlefrontier", "battletower", "battledome", "battlearena",
              "battlepike", "battlepyramid", "battlefactory", "battletent",
              "trainerhill", "battlecolosseum", "battlepalace", "artisan")
    for line in CORPUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("game") != game:
            continue
        f = r.get("file", "")
        if not f.startswith("data/maps/"):
            continue
        parts = f.split("/")
        if len(parts) < 4:
            continue
        map_name = parts[2]
        if game == "emerald" and any(b in map_name.lower() for b in banned):
            continue
        text = " ".join(str(r.get("text", "")).replace("\f", " ").split())
        if not (18 <= len(text) <= 220):
            continue
        if len(text.split()) < 4:
            continue
        if any(ch in text for ch in "{}<>\\\x00"):
            continue
        if overlaps_forbidden(text) or overlaps_example(text):
            continue
        rows.append({"map": map_name, "text": text,
                     "label": r.get("label", ""), "file": f})
    return rows


def candidate_pool(game):
    rows = corpus_map_rows(game)
    seen = set()
    by_map = {}
    for r in rows:
        key = lower_norm(r["text"])
        if key in seen:
            continue
        if not SITUATION_RE.search(r["text"]):
            continue
        seen.add(key)
        by_map.setdefault(r["map"], []).append(r)
    # Build a stable round-robin across maps grouped by stage so the pool spans
    # the whole game, preferring clearer/longer lines.
    maps_by_stage = {}
    for map_name in sorted(by_map):
        stage, badge, low, high = stage_hint(game, map_name)
        maps_by_stage.setdefault(stage, []).append(map_name)
    stage_lists = {}
    for stage in sorted(maps_by_stage):
        map_names = sorted(maps_by_stage[stage])
        # keep up to 4 candidates per map, sorted by length closeness to 90
        per_map = {}
        for m in map_names:
            lines = sorted(by_map[m], key=lambda r: (abs(len(r["text"]) - 90), r["text"]))
            per_map[m] = lines[:4]
        lst = []
        idx = 0
        while True:
            added = False
            for m in map_names:
                if idx < len(per_map[m]):
                    r = per_map[m][idx]
                    st, badge, low, high = stage_hint(game, m)
                    lst.append({**r, "stage": st, "badge_hint": badge,
                                "level_low": low, "level_high": high,
                                "place": pretty_map_name(m)})
                    added = True
            if not added:
                break
            idx += 1
        stage_lists[stage] = lst
    # Interleave stages so every wave spans the whole game, not only early maps.
    pool = []
    idx = 0
    while any(idx < len(lst) for lst in stage_lists.values()):
        for stage in sorted(stage_lists):
            if idx < len(stage_lists[stage]):
                pool.append(stage_lists[stage][idx])
        idx += 1
    return pool


REAL_INTRO = """You annotate real Pokemon game lines for a reading benchmark.
Each input gives an index, a real line from {title}, its map/place, and an approximate progression hint (badge_hint, level_low, level_high).
The correct decode line MUST follow these field rules verbatim:
{field_rules}
For each line decide whether it clearly gives the player a next step (deliver/fetch/receive gift, go to a person/place, trainer or gym battle, blocker/badge gate, heal/whiteout, shop/buy, key item/field use, HM obstacle, item ball, sign/hint, move learning, evolution, PC, menu answer, wild encounter/catching, puzzle, weather/time, trade, etc.).
If yes, write one synthetic scenario item around the real line:
- Copy the REAL LINE VERBATIM (exact words and punctuation; only line breaks are already spaces) as ONE clue's text. Place that clue anywhere among the clues (not always last).
- Add EXACTLY 2 unrelated brief synthetic distractor clues (chatter/signs/observations) that ask for nothing and do not mention or contradict the real line's request. Keep each distractor under 100 characters.
- Use the provided Place for context.place and clue where fields. Clues: 3 total (real line + 2 distractors), ids C1..C3. Be VERY compact: party 1 string (2 only if needed), bag 0-3 strings, checklist 0-2 entries, recent 0-1 line, accept lists 0-2 short entries each, goal under 12 words.
- Checklist kinds may ONLY be person, door, sign, area, exit, edge, item. Labels like N1/S1/D1/E1. A nurse entry is label N1 with kind person and text NURSE.
- Invent party/bag/money/badges consistent with the progression hint: badges near badge_hint, party levels near level_low-level_high, plausible items and money for that stage. Party/bag are synthetic/invented, not from a real save. Put the real line's requested item/species/etc in the appropriate synthetic state so the step is supported.
- Truth is written FROM THE REAL LINE plus visible state and follows FIELD_RULES. Use JSON keys "goal", "need", "verb", "object", "from", "closes" (put the verb in "verb" and its object in "object" as separate fields, NOT a "step" string): goal free text under 12 words; need is ONLY a precondition NOT met yet (usually "-"; never an item already in Bag, never the step object, never starting with go/talk/use/heal/interact/buy/catch/fight); verb one of the closed verbs (never none); object exactly as shown in rendered context; from is the real line clue id; closes "Q1" only if open_quests has Q1 that this step finishes, else "-". If the line is pure flavor/ambiguous or does not support one concrete clear action, return {{"index": i, "skip": true}} instead.
- accept: short reasonable aliases for verbs/objects/closes, accepted objects appearing literally in rendered context; leave accept.needs empty when truth.need is "-", otherwise 0-2 alternate phrasings.
- kind is the inventory category integer 1..43 or 45 (never 44), best match.
- Distractor clues must be synthetic, unrelated, and original; do not quote other real game lines and do not introduce real Pokemon plot details. Do not put real key item names in distractors (ITEMFINDER, DOWSING MACHINE, SILPH SCOPE, POKé FLUTE, BICYCLE, TEA, TICKETS, FOSSILS, DEVON GOODS, GO-GOGGLES, KEYS, PASSES, POKéDEX, EXP. SHARE).
- State consistency: catch requires a POKé BALL in bag and a recent line containing "Wild SPECIES appeared!" (need "-"); buy requires integer money enough to buy and a price mentioned in a clue (need "-"); use requires the used item in bag (need "-" unless a missing badge/move/other precondition); heal requires a party member missing HP/status and verb heal with the nurse's checklist label (e.g. N1) or NURSE.
Inventory categories: {kinds}.
Inputs:
"""


def real_annotate_prompt(game, chunk, invented=False):
    title = "Pokemon FireRed" if game == "firered" else "Pokemon Emerald"
    parts = [REAL_INTRO.format(title=title, field_rules=decode_v2.FIELD_RULES,
                               kinds=KIND_COMPACT)]
    for i, c in enumerate(chunk, 1):
        parts.append(f"[{i}] map={c['map']} place={c['place']} stage={c['stage']} "
                     f"badge_hint={c['badge_hint']} levels={c['level_low']}-{c['level_high']}")
        parts.append(f"REAL LINE: {c['text']}")
    parts += ["",
              "Return ONLY JSON: {\"items\": [...]}. Include one entry per input index, either "
              "{\"index\": <i>, \"skip\": true} or an item object with \"index\": <i>, \"kind\": <int>, "
              "\"context\": {\"place\", \"party\", \"bag\", \"money\", \"badges\", \"open_quests\", \"clues\", \"checklist\", \"recent\"}, "
              "\"truth\": {\"goal\", \"need\", \"verb\", \"object\", \"from\", \"closes\"}, "
              "\"accept\": {\"verbs\", \"objects\", \"needs\", \"closes\"}. No markdown."]
    return "\n".join(parts)


def build_real(game, split, target=60, client=None):
    state_file = STATE_DIR / f"{split}.json"
    state = {"split": split, "items": [], "stats": {
        "generated": 0, "invalid_dropped": 0, "leak_dropped": 0,
        "ambiguous_dropped": 0, "truth_fixed": 0, "trimmed": 0},
        "pool_index": 0}
    if state_file.is_file():
        state = json.loads(state_file.read_text(encoding="utf-8"))
    pool = candidate_pool(game)
    # avoid any real line already used by built final files or this split
    used_lines = {lower_norm(it["context"]["clues"][-1]["text"]) for it in state["items"]}
    used_clue_norms = set()
    for path in OUT.glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                for c in row["context"]["clues"]:
                    used_clue_norms.add(decode_v2.norm(c["text"]))
    # Filter pool lines not used and not already sent; annotate in waves.
    rng = random.Random(20261222 + (0 if game == "firered" else 1))
    sent = state.get("sent", [])
    sent_set = {lower_norm(s) for s in sent}
    remaining_pool = [c for c in pool if lower_norm(c["text"]) not in sent_set]
    accepted = list(state["items"])
    used_maps = [it["context"]["place"] for it in accepted]
    wave_size = 60

    def accept_count():
        return len(accepted)

    while accept_count() < target and remaining_pool:
        # annotate wave_size lines in chunks of 10 in parallel
        wave = remaining_pool[:wave_size]
        remaining_pool = remaining_pool[wave_size:]
        chunks = [wave[i:i + 10] for i in range(0, len(wave), 10)]

        def work(chunk):
            text = call_llm(client, real_annotate_prompt(game, chunk))
            return chunk, text

        outputs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool_exec:
            futs = [pool_exec.submit(work, ch) for ch in chunks]
            for fut in concurrent.futures.as_completed(futs):
                outputs.append(fut.result())
        outputs.sort(key=lambda ct: (ct[0][0].get("stage", 0), ct[0][0]["map"],
                                     ct[0][0]["text"]))
        for chunk, text in outputs:
            by_index = {}
            for c in chunk:
                sent.append(c["text"])
                index = chunk.index(c) + 1
                by_index[index] = c
            raw_obj = extract_json(text)
            entries = []
            if isinstance(raw_obj, dict):
                for key in ("items", "scenarios", "results"):
                    if isinstance(raw_obj.get(key), list):
                        entries = raw_obj[key]
                        break
            elif isinstance(raw_obj, list):
                entries = raw_obj
            state["stats"]["generated"] += sum(
                1 for e in entries if isinstance(e, dict) and not e.get("skip"))
            for entry in entries:
                if not isinstance(entry, dict):
                    state["stats"]["invalid_dropped"] += 1
                    continue
                if entry.get("skip"):
                    continue
                try:
                    idx = int(entry.get("index") or entry.get("line_index"))
                except Exception:
                    state["stats"]["invalid_dropped"] += 1
                    continue
                if idx not in by_index:
                    state["stats"]["invalid_dropped"] += 1
                    continue
                src = by_index[idx]
                if len(accepted) >= target:
                    state["stats"]["trimmed"] += 1
                    continue
                kind = entry.get("kind")
                if isinstance(kind, str) and kind.strip().isdigit():
                    kind = int(kind.strip())
                if not isinstance(kind, int) or kind == 44 or not (1 <= kind <= 45):
                    state["stats"]["invalid_dropped"] += 1
                    continue
                raw = dict(entry)
                raw["context"] = dict(entry.get("context") or {})
                raw["context"]["place"] = src["place"]
                raw["truth"] = dict(entry.get("truth") or {})
                raw["truth"]["verb"] = str(raw["truth"].get("verb") or "").strip().lower()
                if raw["truth"]["verb"] == "none":
                    state["stats"]["invalid_dropped"] += 1
                    continue
                item, errs = normalise_item(raw, kind, split, require_none=False,
                                            real_line=src["text"])
                if errs or item is None:
                    state["stats"]["invalid_dropped"] += 1
                    continue
                if not (abs(item["context"]["badges"] - src["badge_hint"]) <= 1):
                    state["stats"]["invalid_dropped"] += 1
                    continue
                if not item["context"]["party"]:
                    state["stats"]["invalid_dropped"] += 1
                    continue
                # real clue id and truth.from = that clue id
                line_norm = " ".join(src["text"].split())
                real_clues = [c for c in item["context"]["clues"]
                              if " ".join(c["text"].split()) == line_norm]
                if len(real_clues) != 1:
                    state["stats"]["invalid_dropped"] += 1
                    continue
                real_id = real_clues[0]["id"]
                item["truth"]["from"] = real_id
                if decode_v2.validate(item):
                    state["stats"]["invalid_dropped"] += 1
                    continue
                distractors = [c for c in item["context"]["clues"]
                               if c["id"] != real_id]
                # synthetic distractors: original, pass cheap leak check, not v1/examples
                bad = False
                new_norms = set()
                for c in distractors:
                    if overlaps_forbidden(c["text"]) or overlaps_example(c["text"]):
                        bad = True
                        break
                    if decode_v2.norm(c["text"]) in used_clue_norms or \
                            decode_v2.norm(c["text"]) in new_norms:
                        bad = True
                        break
                    new_norms.add(decode_v2.norm(c["text"]))
                    if not leak_filter.check(c["text"])["ok"]:
                        bad = True
                        break
                if bad:
                    state["stats"]["invalid_dropped"] += 1
                    continue
                # also ensure no distractor accidentally copies another corpus line too closely
                if any(decode_v2.norm(c["text"]) in FORBIDDEN_NORM for c in
                       item["context"]["clues"]):
                    state["stats"]["invalid_dropped"] += 1
                    continue
                # accept validation after setting from (from not scored)
                item["_blind_reply"] = ""
                item["_fixed"] = False
                item["_blind_ok"] = None
                item["_temp_id"] = f"tmp-{split}-{len(accepted) + 1}"
                accepted.append(item)
                used_maps.append(item["context"]["place"])
                for c in item["context"]["clues"]:
                    used_clue_norms.add(decode_v2.norm(c["text"]))
                if len(accepted) >= target:
                    break
            state["items"] = accepted
            state["sent"] = sent
            save_state(split, state)
    state["items"] = accepted
    state["sent"] = sent
    write_split(split, state)
    return state


# ------------------------------------------------------------------ hashes / report


def write_hashes():
    hashes = set()
    for split in SPLITS:
        path = OUT / f"{split}.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for c in row["context"]["clues"]:
                hashes.add(sha_norm(c["text"]))
    (OUT / "heldout_hashes.txt").write_text(
        "".join(h + "\n" for h in sorted(hashes)), encoding="utf-8")
    return len(hashes)


def build_report(all_states):
    report = {}
    for split in SPLITS:
        state = all_states.get(split)
        if state is None:
            path = state_path(split)
            if path.is_file():
                state = json.loads(path.read_text(encoding="utf-8"))
        if state is None:
            continue
        items = state.get("items") or []
        final = len(items)
        stats = state.get("stats", {})
        real_split = split in ("firered", "emerald")
        agreed = None if real_split else sum(1 for it in items if it.get("_blind_ok"))
        report[split] = {
            "generated": stats.get("generated", 0),
            "invalid_dropped": stats.get("invalid_dropped", 0),
            "leak_dropped": stats.get("leak_dropped", 0),
            "ambiguous_dropped": stats.get("ambiguous_dropped", 0),
            "truth_fixed": stats.get("truth_fixed", 0),
            "trimmed": stats.get("trimmed", 0),
            "final": final,
            "subq_agreed": agreed,
            "subq_agreement": (None if real_split or not final
                               else round(agreed / final, 4)),
        }
    (OUT / "build_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", nargs="*", default=list(SPLITS))
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    if args.fresh:
        for split in args.splits:
            p = state_path(split)
            if p.is_file():
                p.unlink()
    deepseek = SubqClient(cache=None, model=DEEPSEEK_MODEL)
    subq = SubqClient(cache=None, model=SUBQ_MODEL)
    states = {}
    for split in args.splits:
        t0 = time.time()
        if split in ("seen", "heldout", "invented"):
            state = build_synthetic(split, split == "invented", deepseek, subq)
        elif split == "firered":
            state = build_real("firered", split, target=60, client=deepseek)
        elif split == "emerald":
            state = build_real("emerald", split, target=60, client=deepseek)
        else:
            raise SystemExit(f"unknown split {split}")
        states[split] = state
        stats = state.get("stats", {})
        final = len(state.get("items") or [])
        agreed = sum(1 for it in state.get("items") or [] if it.get("_blind_ok"))
        print(f"{split}: generated={stats.get('generated',0)} "
              f"invalid={stats.get('invalid_dropped',0)} "
              f"leak_dropped={stats.get('leak_dropped',0)} "
              f"ambiguous_dropped={stats.get('ambiguous_dropped',0)} "
              f"truth_fixed={stats.get('truth_fixed',0)} "
              f"trimmed={stats.get('trimmed',0)} final={final} "
              f"subq_agreement={agreed}/{final} ({time.time()-t0:.1f}s)")
    # write hashes only when all five files exist
    if all((OUT / f"{s}.jsonl").is_file() for s in SPLITS):
        n_hashes = write_hashes()
        print(f"heldout_hashes.txt: {n_hashes} hashes")
    report = build_report(states)
    print("report:", json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
