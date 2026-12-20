#!/usr/bin/env python3
"""Decode bank generator: invented decode-only scenarios, kept only when a
blind SubQ decode agrees with the generator's own truth.

    .venv/bin/python spike/gen_decode_bank.py --target 200
    .venv/bin/python spike/gen_decode_bank.py --report
    .venv/bin/python spike/gen_decode_bank.py --audit-only

Teacher: free SubQ (`subq-savant-1.4-free`), cache=None.  One generation call
makes 25 scenarios in the decode_v2 schema; a second call per batch decodes
all kept scenarios blind from render() alone; leak_filter.check_full runs on
every clue text.  Rows, rejected scenarios, call costs and batch completion
markers are written incrementally and resumed by batch index.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from pokellmon import decode_v2 as dv  # noqa: E402
from pokellmon.sim.leak_filter import check_full  # noqa: E402
from subq_client import SubqClient  # noqa: E402

OUT_DIR = ROOT / "states/sft/decode_bank_pilot"
MODEL = {"providerID": "opencode-go", "id": "subq-savant-1.4-free"}
BATCH_SIZE = 25
NONE_PER_BATCH = 2  # 8% of slots; none scenarios agree more often, so
# about 15% of accepted rows (observed pilot: 85% none vs 43% non-none agree)

# Held-out inventory categories (docs/decode-v2.md) plus 44 (Battle Frontier).
HELDOUT_KINDS = {9, 13, 21, 22, 29, 32, 35, 38, 39, 43}
OUT_OF_SCOPE_KINDS = {44}
ALL_KINDS = list(range(1, 46))
ALLOWED_KINDS = [k for k in ALL_KINDS
                 if k not in HELDOUT_KINDS and k not in OUT_OF_SCOPE_KINDS]

KIND_LABELS = {
    1: "NPC request: deliver an item to a person/place",
    2: "NPC request: receive a gift item",
    3: "NPC request: receive a gift Pokemon / starter choice",
    4: "NPC request: fetch something you must get first",
    5: "NPC request: go to a person or place",
    6: "NPC request: battle / trainer challenge",
    7: "NPC request: heal (nurse / heal party)",
    8: "Block/gate: NPC blocker or condition gate",
    10: "Block/gate: badge gate",
    11: "HM obstacle: Cut tree / Rock Smash rock / Strength boulder",
    12: "HM obstacle: Surf water / Waterfall / Dive",
    14: "Signs / notes / hints",
    15: "Trainer line of sight / visible trainer on the path",
    16: "Gym trainers / gym gate",
    17: "Gym leader / badge",
    18: "Rival / scripted event and cutscene",
    19: "Wild encounter",
    20: "Catching: weak/empty party, type coverage, catch quests",
    23: "Party state: low HP, fainted, status",
    24: "Healing: Pokemon Center full heal",
    25: "Healing: potions and status items",
    26: "Party state: PP depletion / Ether / Elixir",
    27: "Shops and money",
    28: "Items on the ground (visible item balls)",
    30: "Key items and field use",
    31: "PC storage (deposit / withdraw)",
    33: "Move learning / forgetting / TM-HM teaching",
    34: "Evolution",
    36: "Menus, yes/no choices, naming",
    37: "Blackout / whiteout recovery",
    40: "Story flags / team events",
    41: "Multi / double battles",
    42: "Battle turn: fight / switch / use item / run / forced switch",
    45: "Emerald-specific early route systems (PokeNav, contests, secret bases, etc.)",
}

STYLE_CARDS = [
    "pronoun references: refer to a person, item or place with a pronoun "
    "(he/she/they/it/that one) whose antecedent is earlier in the clues",
    "split speakers: split one request across two speakers or two clues",
    "buried in chatter: put the relevant line among several irrelevant lines "
    "about weather, food, gossip or the road",
    "indirect requests: hint at the need instead of asking directly",
    "negation: say what is NOT wanted or not needed, then what is wanted",
    "relevant clue far back: put the decisive clue early among older clues, "
    "with newer chatter after it",
    "rule explained early and applied later: one clue explains a mechanic or "
    "rule, and a later clue needs that rule applied",
    "open quest closed now: show an OPEN QUESTS entry Q1/Q2 and make the "
    "current clue finish one of them (truth closes=Q1)",
    "invented quest-specific names: fresh invented people, places, key items "
    "and badge names, with no real FireRed/Emerald names",
]

# One shared wording for training rows and the blind check (and later evals).
DECODE_INSTRUCTION = (
    "Read the game situation below. Write the decode line for what the game "
    "wants the player to do now.\n"
    "Reply with exactly one line:\n"
    "decode: goal=<what is wanted, or ->; need=<what must be true first, or ->; "
    "step=<verb> <object>; from=<clue id, person or sign, or ->; "
    "closes=<open quest id or ->\n"
    "step verb is one of: go, talk, interact, use, heal, fight, catch, switch, "
    "run, answer, pick, name, buy, store, withdraw, none.\n"
    "Use the shown label/name as <object>. If nothing asks for anything, write: "
    "decode: goal=-; need=-; step=none -; from=-; closes=-"
)

EXAMPLE_SCENARIOS = [
    {
        "id": "s1", "kind": 1, "split": "seen",
        "context": {
            "place": "Quillby Crossing",
            "party": ["SPROUTLE Lv9 HP 24/27"],
            "bag": ["LUMEN LENS x1", "POTION x1"],
            "money": 240, "badges": 0,
            "clues": [{
                "id": "C1", "where": "Quillby Crossing", "speaker": "MARN",
                "text": "Take this brass LUMEN LENS to my cousin TOLVANE in "
                        "Brindlehollow, please."}],
            "checklist": [{"label": "N2", "kind": "person",
                           "text": "MARN at the mill"}],
            "recent": ["Read sign: Quillby Crossing"],
        },
        "truth": {"goal": "deliver LUMEN LENS to TOLVANE",
                  "need": "have LUMEN LENS in bag",
                  "verb": "go", "object": "Brindlehollow",
                  "from": "C1", "closes": "-"},
        "accept": {"verbs": ["talk"], "objects": ["TOLVANE"],
                   "needs": [], "closes": []},
    },
    {
        "id": "s2", "kind": 14, "split": "seen",
        "context": {
            "place": "Brindlehollow",
            "party": ["SPROUTLE Lv9 HP 24/27"],
            "bag": ["POTION x1"],
            "money": 240, "badges": 0,
            "clues": [{
                "id": "C2", "where": "Brindlehollow", "speaker": "PELKA",
                "text": "Lovely weather over the bay today, isn't it? My knee "
                        "says rain by dusk."}],
            "checklist": [],
            "recent": ["Talked to PELKA"],
        },
        "truth": {"goal": "-", "need": "-", "verb": "none", "object": "-",
                  "from": "-", "closes": "-"},
        "accept": {"verbs": [], "objects": [], "needs": [], "closes": []},
    },
]

SCHEMA_TEXT = """{
  "id": "s1".."s25",
  "kind": <assigned int>,
  "split": "seen",
  "context": {
    "place": str,
    "party": [str],
    "bag": [str],
    "money": int or null,
    "badges": int,
    "open_quests": [{"id": "Q1", "goal": str, "need": str, "from": str}],
    "clues": [{"id": "C1", "where": str, "speaker": str or null, "text": str}],
    "checklist": [{"label": "N1", "kind": str, "text": str}],
    "recent": [str]
  },
  "truth": {"goal": str, "need": str, "verb": str, "object": str,
            "from": str, "closes": str},
  "accept": {"verbs": [str], "objects": [str], "needs": [str], "closes": [str]}
}"""


def kind_description(kind: int) -> str:
    return KIND_LABELS.get(kind, f"category {kind}")


# ------------------------------------------------------------------ hashing
def clue_hash(text: str) -> str:
    """Matches the decode_v1 held-out hash convention (lower + whitespace)."""
    normalised = " ".join(str(text or "").lower().split())
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def load_heldout_hashes() -> tuple[set[str], dict]:
    sources = [
        ROOT / "states/eval/decode_v2/heldout_hashes.txt",
        ROOT / "states/eval/decode_v1/heldout_hashes.txt",
    ]
    hashes: set[str] = set()
    status = {"files": [], "v2_present": sources[0].is_file(),
              "guard_rerun_required": not sources[0].is_file()}
    for path in sources:
        entry = {"path": str(path.relative_to(ROOT)), "present": path.is_file(),
                 "hashes": 0}
        if path.is_file():
            found = {ln.strip().lower() for ln in path.read_text().splitlines()
                     if ln.strip()}
            hashes.update(found)
            entry["hashes"] = len(found)
        status["files"].append(entry)
    status["total_hashes"] = len(hashes)
    if status["guard_rerun_required"]:
        status["message"] = (
            "states/eval/decode_v2/heldout_hashes.txt did not exist during "
            "generation; re-run the eval guard when decode_v2 hashes exist.")
    return hashes, status


# ------------------------------------------------------------------ batch plan
def batch_slots(batch_index: int, none_per_batch: int = NONE_PER_BATCH):
    """Deterministic slots for a batch: assigned kind + none flag + styles.

    Kinds cycle through a seed-shuffled ordering of all allowed kinds, so
    accepted rows spread evenly across kinds.  Each batch has
    ``none_per_batch`` none slots (default 2, tuned so about 15% of accepted
    rows are none cases because none scenarios agree blind more often).
    """
    kinds_order = list(ALLOWED_KINDS)
    random.Random(12345).shuffle(kinds_order)
    rng = random.Random(90000 + batch_index)
    none_slots = set(rng.sample(range(BATCH_SIZE),
                               max(0, min(BATCH_SIZE, none_per_batch))))
    primary = STYLE_CARDS[batch_index % len(STYLE_CARDS)]
    secondary = STYLE_CARDS[(batch_index + 3) % len(STYLE_CARDS)]
    slots = []
    for i in range(BATCH_SIZE):
        g = batch_index * BATCH_SIZE + i
        slots.append({
            "slot": i + 1,
            "kind": kinds_order[g % len(kinds_order)],
            "none": i in none_slots,
            "style": (primary if i % 2 == 0 else secondary),
        })
    return slots, primary, secondary


# ------------------------------------------------------------------ prompts
def build_generation_prompt(batch_index: int, slots,
                            none_per_batch: int = NONE_PER_BATCH) -> str:
    _, primary, secondary = batch_slots(batch_index, none_per_batch)
    slot_lines = []
    for s in slots:
        none_flag = "true" if s["none"] else "false"
        slot_lines.append(
            f"{s['slot']}. kind={s['kind']} ({kind_description(s['kind'])}) "
            f"none={none_flag}")
    examples = "\n".join(json.dumps(ex, ensure_ascii=False)
                         for ex in EXAMPLE_SCENARIOS)
    styles = "\n".join(f"- {st}" for st in STYLE_CARDS)
    return f"""You invent synthetic training scenarios for a Pokemon-like RPG decode task.
Return ONLY a JSON array of exactly {len(slots)} scenario objects, one per slot, in slot order. No prose, no markdown fences.

SCHEMA (decode_v2 contract):
{SCHEMA_TEXT}

WHAT THE SCENARIO IS:
- context is what the player can see: place, party, bag, money, badges, open_quests, checklist, clues (dialogue/sign lines with C-ids), recent tool results.
- truth is the single correct decode of the CURRENT situation: goal, need, verb, object, from, closes. Use "-" for empty goal/need/object/from/closes. "from" is a clue id (e.g. C1), a speaker, a sign, or "-". "closes" is an open quest id (e.g. Q1) only when this step finishes that quest, otherwise "-".
- verb is one of the closed set: go, talk, interact, use, heal, fight, catch, switch, run, answer, pick, name, buy, store, withdraw, none. For a situation with no request, verb is the literal string "none" (never "-").
- object is the short displayed label/name of the next action's target, copied verbatim from somewhere in the scenario context text.
- If the current situation has no request/obligation, truth is all "-" with verb "none" and object "-".
- accept lists optional alternative accepted answers (verbs/objects/needs/closes); use [] when none.

HARD RULES:
- Never use real FireRed/Emerald people, places, teams, key items, badge names or plots (for example no OAK, BROCK, MISTY, PALLET TOWN, VIRIDIAN, PEWTER, SILPH, TEAM ROCKET, OAK'S PARCEL, BOULDER BADGE, MT. MOON, SAFARI ZONE). Invent all quest-specific people, places, key items and badge names (e.g. MARN, TOLVANE, Quillby Crossing, Brindlehollow, LUMEN LENS, FOG BELL). Do not copy real game dialogue; write fresh short wording.
- Real Pokemon mechanics names ARE allowed and encouraged where natural: POKé BALL, GREAT BALL, POTION, ANTIDOTE, POKéMON CENTER, MART, GYM, TM/HM, CUT, SURF, species names, move names, generic badges.
- You may use invented mechanics (an invented key item or obstacle) when the rule is explained in a clue so the answer is readable from the text.
- Every scenario must satisfy these consistency rules:
  * truth.verb is one of the closed set above.
  * For every verb except none, truth.object is a non-empty label that appears verbatim in the rendered scenario context (place, party, bag, open_quests, checklist, clues, or recent).
  * verb=buy requires context.money to be an integer > 0.
  * verb=catch requires at least one ball in context.bag (e.g. "POKé BALL x3").
  * verb=heal at a POKéMON CENTER or by a NURSE requires the word CENTER (e.g. "POKéMON CENTER") to appear in a clue or checklist text.
  * For verb=none set verb to "none" and set truth.goal, truth.need, truth.object, truth.from and truth.closes all to "-". Never write verb "-".
- Keep each scenario compact: 1 to 3 clues, each 1 to 2 sentences; short party/bag/checklist/recent lists.

STYLE CARD FOR THIS CALL (rotate it across scenarios; also mix other styles):
- primary: {primary}
- secondary: {secondary}
All styles available:
{styles}
Apply the primary style to about half of the scenarios and the secondary style to much of the rest, except where a style does not fit the kind. Vary names, places, speakers, party, bag, wording and clue position across the batch. Some slots are assigned none=true: their situation must contain no request or obligation anywhere (truth verb=none, all other truth fields "-"), with the assigned kind only as background theme.

FEW-SHOT EXAMPLES (two schema objects):
{examples}

SLOTS FOR THIS CALL (use these exact kind numbers and none flags):
{chr(10).join(slot_lines)}

Return exactly the JSON array of {len(slots)} objects now."""


def build_blind_prompt(scenarios) -> str:
    parts = [
        DECODE_INSTRUCTION,
        "",
        f"Decode each of the following {len(scenarios)} situations blind. "
        f"Reply with exactly {len(scenarios)} lines, one per situation, in "
        "number order. Each line must start with '<number>. ' followed by the "
        "decode line, for example:",
        "1. decode: goal=-; need=-; step=none -; from=-; closes=-",
        "Do not include explanations or extra lines.",
        "",
    ]
    for i, sc in enumerate(scenarios, 1):
        parts += [f"=== SITUATION {i} ===", dv.render(sc), ""]
    return "\n".join(parts)


# ------------------------------------------------------------------ parsing
def _strip_fences(text: str) -> str:
    t = str(text or "").strip()
    t = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", t)
    t = re.sub(r"\s*```\s*$", "", t)
    return t.strip()


def _extract_json_array(text: str):
    """Try to parse the first JSON array in text; None on failure."""
    t = _strip_fences(text)
    start = t.find("[")
    if start == -1:
        return None
    try:
        value, _end = json.JSONDecoder().raw_decode(t[start:])
    except Exception:
        return None
    return value if isinstance(value, list) else None


def _scan_json_objects(text: str):
    """Balanced {...} substrings, for salvaging a batch with one broken item."""
    t = _strip_fences(text)
    found = []
    depth = 0
    start = None
    in_str = False
    esc = False
    for i, ch in enumerate(t):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                found.append(t[start:i + 1])
                start = None
    return found


def _slot_from_id(obj, chunk):
    m = re.search(r'"id"\s*:\s*"s(\d+)"', chunk or "")
    if m:
        n = int(m.group(1))
        return n - 1 if 1 <= n <= 25 else None
    return None


def parse_generated_batch(reply: str, n_expected: int = BATCH_SIZE):
    """Return list length n_expected of raw scenario dicts or None.

    A single broken item is dropped without losing the rest of the batch.
    Parses a JSON array first; on syntax failure scans individual objects and
    uses their "id":"sN" slot (or next free slot) to keep positions.
    """
    arr = _extract_json_array(reply)
    out = [None] * n_expected
    if arr is not None:
        for i, item in enumerate(arr[:n_expected]):
            out[i] = item if isinstance(item, dict) else None
        return out
    next_free = 0
    for chunk in _scan_json_objects(reply):
        try:
            item = json.loads(chunk)
        except Exception:
            # broken item: still consume its stated slot if it names one
            slot = _slot_from_id(None, chunk)
            if slot is not None and slot < n_expected and out[slot] is None:
                out[slot] = None
            continue
        if not isinstance(item, dict):
            continue
        slot = _slot_from_id(item, chunk)
        if slot is None or slot >= n_expected or out[slot] is not None:
            while next_free < n_expected and out[next_free] is not None:
                next_free += 1
            if next_free >= n_expected:
                continue
            slot = next_free
        out[slot] = item
    return out


NUMBERED_RE = re.compile(r"^\s*(?:[-*]\s*)?(\d+)\s*[.)\]:]\s*(.*)$")


def parse_blind_batch(reply: str, n_expected: int):
    """Parse numbered decode-line replies -> list length n of dict|None.

    Each numbered line's body is passed to decode_v2.parse (an optional
    leading ``decode:`` is required by the contract); first valid line wins.
    """
    out = [None] * n_expected
    for raw in str(reply or "").splitlines():
        m = NUMBERED_RE.match(raw)
        if not m:
            continue
        idx = int(m.group(1))
        if not (1 <= idx <= n_expected) or out[idx - 1] is not None:
            continue
        body = m.group(2).strip().strip("`").strip()
        parsed = dv.parse(body)
        if parsed is not None:
            out[idx - 1] = parsed
    return out


def _str_list(value):
    if not isinstance(value, list):
        return []
    return [str(x) for x in value if str(x).strip()]


def _money_value(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip())
        except Exception:
            return None
    return None


def normalize_scenario(raw, batch_index: int, slot: int, kind: int):
    """Validate shape and fill defaults. Returns (scenario, error)."""
    if not isinstance(raw, dict):
        return None, "not_object"
    ctx = raw.get("context")
    truth = raw.get("truth")
    if not isinstance(ctx, dict) or not isinstance(truth, dict):
        return None, "missing_context_or_truth"
    clues = []
    for i, c in enumerate(ctx.get("clues") or []):
        if not isinstance(c, dict):
            continue
        text = str(c.get("text") or "").strip()
        if not text:
            continue
        clues.append({
            "id": str(c.get("id") or f"C{i + 1}"),
            "where": str(c.get("where") or ctx.get("place") or "?"),
            "speaker": (str(c["speaker"]) if c.get("speaker") not in (None, "") else None),
            "text": text,
        })
    open_quests = []
    for i, q in enumerate(ctx.get("open_quests") or []):
        if not isinstance(q, dict):
            continue
        open_quests.append({
            "id": str(q.get("id") or f"Q{i + 1}"),
            "goal": str(q.get("goal") or "-"),
            "need": str(q.get("need") or "-"),
            "from": str(q.get("from") or "-"),
        })
    checklist = []
    for i, p in enumerate(ctx.get("checklist") or []):
        if not isinstance(p, dict):
            continue
        checklist.append({
            "label": str(p.get("label") or f"N{i + 1}"),
            "kind": str(p.get("kind") or "object"),
            "text": str(p.get("text") or ""),
        })
    context = {
        "place": str(ctx.get("place") or "?"),
        "party": _str_list(ctx.get("party")),
        "bag": _str_list(ctx.get("bag")),
        "money": _money_value(ctx.get("money")),
        "badges": int(ctx.get("badges") or 0)
                  if isinstance(ctx.get("badges"), (int, float))
                  and not isinstance(ctx.get("badges"), bool) else 0,
        "open_quests": open_quests,
        "clues": clues,
        "checklist": checklist,
        "recent": _str_list(ctx.get("recent")),
    }
    fields = ("goal", "need", "verb", "object", "from", "closes")
    tr = {}
    for key in fields:
        val = truth.get(key)
        if val is None:
            val = "-"
        val = str(val).strip() or "-"
        tr[key] = val
    tr["verb"] = tr["verb"].lower()
    # Tolerate teacher setting verb "-" for an otherwise empty none scenario.
    if (tr["verb"] in ("", "-")
            and all(tr[k] in ("", "-") for k in
                    ("goal", "need", "object", "from", "closes"))):
        tr["verb"] = "none"
    if tr["verb"] == "none":
        for key in ("goal", "need", "object", "from", "closes"):
            tr[key] = "-"
    accept_raw = raw.get("accept") if isinstance(raw.get("accept"), dict) else {}
    accept = {key: _str_list(accept_raw.get(key))
              for key in ("verbs", "objects", "needs", "closes")}
    scenario = {
        "id": f"db-{batch_index:04d}-{slot:02d}",
        "kind": int(kind),
        "split": "seen",
        "context": context,
        "truth": tr,
        "accept": accept,
    }
    return scenario, None


# ------------------------------------------------------------------ consistency
BALL_RE = re.compile(r"\bballs?\b", re.I)


def consistency_failures(scenario: dict) -> list[str]:
    """Code checks for a decode scenario. Returns drop reasons (empty = pass)."""
    truth = scenario.get("truth") or {}
    ctx = scenario.get("context") or {}
    verb = str(truth.get("verb") or "").lower()
    reasons: list[str] = []
    if verb not in dv.VERBS:
        reasons.append(f"verb_invalid:{verb or '-'}")
    if verb != "none":
        obj = str(truth.get("object") or "-")
        n_obj = dv.norm(obj)
        if not n_obj or n_obj in ("-", "none"):
            reasons.append("object_missing")
        elif n_obj not in dv.norm(dv.render(scenario)):
            reasons.append("object_not_in_render")
    if verb == "buy":
        money = ctx.get("money")
        if (not isinstance(money, (int, float)) or isinstance(money, bool)
                or money <= 0):
            reasons.append("buy_needs_money_gt_0")
    if verb == "catch":
        if not any(BALL_RE.search(dv.norm(b)) for b in (ctx.get("bag") or [])):
            reasons.append("catch_needs_ball_in_bag")
    if verb == "heal":
        trigger_text = dv.norm(" ".join([
            str(truth.get(k) or "") for k in ("goal", "need", "object", "from")
        ] + [str(ctx.get("place") or "")]))
        if "center" in trigger_text or "nurse" in trigger_text:
            other_texts = [str(x.get("text") or "")
                           for x in (ctx.get("clues") or [])]
            other_texts += [str(x.get("text") or "")
                            for x in (ctx.get("checklist") or [])]
            if not any("center" in dv.norm(t) for t in other_texts):
                reasons.append("heal_center_needs_center_in_clues_or_checklist")
    return reasons


# ------------------------------------------------------------------ output rows
def build_chat_row(scenario: dict) -> dict:
    return {
        "messages": [
            {"role": "user",
             "content": DECODE_INSTRUCTION + "\n\n" + dv.render(scenario)},
            {"role": "assistant", "content": dv.truth_line(scenario["truth"])},
        ]
    }


def accepted_row(scenario: dict) -> dict:
    row = dict(scenario)
    row["messages"] = build_chat_row(scenario)["messages"]
    return row


# ------------------------------------------------------------------ cost logging
class LoggedSubQ:
    """Wraps SubqClient.reply and logs every call's seconds/chars to JSONL."""

    def __init__(self, raw: SubqClient, path: Path, lock: threading.Lock):
        self.raw = raw
        self.path = path
        self.lock = lock
        self.seq = 0

    def reply(self, prompt: str, role: str = "call", batch=None, **meta):
        t0 = time.monotonic()
        error = None
        text = ""
        seconds = None
        try:
            rec = self.raw.reply(prompt)
            if isinstance(rec, dict):
                text = rec.get("text") or ""
                seconds = rec.get("seconds")
            else:
                text = str(rec)
            return rec
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if seconds is None:
                seconds = round(time.monotonic() - t0, 2)
            with self.lock:
                self.seq += 1
                entry = {
                    "seq": self.seq, "time": round(time.time(), 3),
                    "role": role, "batch": batch,
                    "seconds": seconds,
                    "prompt_chars": len(prompt),
                    "reply_chars": len(text),
                    "est_tokens": round((len(prompt) + len(text)) / 4, 1),
                    "error": error,
                }
                entry.update(meta)
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())


class ScopedClient:
    def __init__(self, logged: LoggedSubQ, role: str, batch):
        self.logged = logged
        self.role = role
        self.batch = batch

    def reply(self, prompt: str):
        return self.logged.reply(prompt, role=self.role, batch=self.batch)


# ------------------------------------------------------------------ batch pipeline
def leak_check_batch(scenarios, logged, batch_index, lock):
    """check_full on every clue text; returns {scenario_index: [reasons]},
    plus extra detail per scenario."""
    texts = []
    owners = []
    for idx, sc in enumerate(scenarios):
        for clue in (sc["context"].get("clues") or []):
            texts.append(clue["text"])
            owners.append((idx, clue.get("id")))
    per = {i: [] for i in range(len(scenarios))}
    detail = {i: [] for i in range(len(scenarios))}
    if not texts:
        return per, detail
    scoped = ScopedClient(logged, "leak_judge", batch_index)
    results = check_full(texts, client=scoped)
    for (idx, cid), res in zip(owners, results):
        if not res.get("ok"):
            for reason in res.get("reasons") or []:
                per[idx].append(f"clue:{cid}:{reason}")
            detail[idx].append({
                "clue": cid, "reasons": res.get("reasons"),
                "max_overlap": res.get("max_overlap"),
                "closest": res.get("closest"),
                "catalogue_id": res.get("catalogue_id"),
                "judge": res.get("judge"),
            })
    return per, detail


def process_batch(batch_index: int, logged: LoggedSubQ, raw_client: SubqClient,
                  out_paths: dict, lock: threading.Lock,
                  heldout_hashes: set[str],
                  none_per_batch: int = NONE_PER_BATCH):
    slots, primary, secondary = batch_slots(batch_index, none_per_batch)
    # 1. generation call
    gen_prompt = build_generation_prompt(batch_index, slots, none_per_batch)
    gen_reply = ""
    gen_error = None
    try:
        rec = logged.reply(gen_prompt, role="generate", batch=batch_index)
        gen_reply = (rec.get("text") if isinstance(rec, dict) else str(rec)) or ""
    except Exception as exc:  # noqa: BLE001
        gen_error = f"{type(exc).__name__}: {exc}"

    raw_items = parse_generated_batch(gen_reply, len(slots)) if not gen_error else [None] * len(slots)
    normalized = []
    broken = 0
    for i, raw in enumerate(raw_items):
        if raw is None:
            broken += 1
            normalized.append(None)
            continue
        sc, err = normalize_scenario(raw, batch_index, i + 1, slots[i]["kind"])
        if sc is None:
            broken += 1
            normalized.append(None)
        else:
            normalized.append(sc)

    generated_scenarios = [sc for sc in normalized if sc is not None]
    outcomes = []
    rejected_rows = []
    # map slot -> scenario/outcome
    by_slot = {}
    for i, sc in enumerate(normalized):
        if sc is None:
            outcomes.append({
                "slot": i + 1, "id": f"db-{batch_index:04d}-{i + 1:02d}",
                "kind": slots[i]["kind"], "slot_none": slots[i]["none"],
                "stage": "parse", "generated": False, "accepted": False,
                "reason": "broken_item"})
            continue
        by_slot[i] = sc
        outcomes.append({
            "slot": i + 1, "id": sc["id"], "kind": sc["kind"],
            "slot_none": slots[i]["none"], "none": sc["truth"]["verb"] == "none",
            "verb": sc["truth"]["verb"], "generated": True,
        })

    # 2. consistency
    consistent = []
    for i in range(len(slots)):
        if i not in by_slot:
            continue
        sc = by_slot[i]
        outcome = next(o for o in outcomes
                       if o.get("slot") == i + 1 and o.get("generated"))
        reasons = consistency_failures(sc)
        outcome["consistency_ok"] = not reasons
        if reasons:
            outcome["stage"] = "consistency"
            outcome["reasons"] = reasons
            outcome["accepted"] = False
            rejected_rows.append({
                "id": sc["id"], "kind": sc["kind"], "batch": batch_index,
                "stage": "consistency", "reasons": reasons, "scenario": sc,
            })
        else:
            consistent.append((i, sc))
            outcome["stage"] = "consistent"

    # 3. leak filter on all clue texts (consistent scenarios only)
    leak_per = {}
    leak_detail = {}
    if consistent:
        leak_per, leak_detail = leak_check_batch(
            [sc for _, sc in consistent], logged, batch_index, lock)
    leak_pass = []
    for pos, (i, sc) in enumerate(consistent):
        outcome = next(o for o in outcomes
                       if o.get("slot") == i + 1 and o.get("generated"))
        reasons = leak_per.get(pos, [])
        outcome["leak_ok"] = not reasons
        if reasons:
            outcome["stage"] = "leak"
            outcome["reasons"] = reasons
            outcome["leak_detail"] = leak_detail.get(pos, [])
            outcome["accepted"] = False
            rejected_rows.append({
                "id": sc["id"], "kind": sc["kind"], "batch": batch_index,
                "stage": "leak", "reasons": reasons,
                "leak_detail": leak_detail.get(pos, []), "scenario": sc,
            })
        else:
            leak_pass.append((i, sc))
            outcome["stage"] = "leak_ok"

    # 4. eval held-out guard on normalised clue hashes
    guarded = []
    for i, sc in leak_pass:
        outcome = next(o for o in outcomes
                       if o.get("slot") == i + 1 and o.get("generated"))
        hits = []
        for clue in sc["context"].get("clues") or []:
            h = clue_hash(clue["text"])
            if h in heldout_hashes:
                hits.append(f"heldout_hash:{clue.get('id')}:{h[:12]}")
        outcome["guard_ok"] = not hits
        if hits:
            outcome["stage"] = "guard"
            outcome["reasons"] = hits
            outcome["accepted"] = False
            rejected_rows.append({
                "id": sc["id"], "kind": sc["kind"], "batch": batch_index,
                "stage": "guard", "reasons": hits, "scenario": sc,
            })
        else:
            guarded.append((i, sc))
            outcome["stage"] = "guard_ok"

    # 5. blind agreement: one call for the kept scenarios of this batch
    if guarded:
        blind_prompt = build_blind_prompt([sc for _, sc in guarded])
        blind_reply = ""
        blind_error = None
        try:
            rec = logged.reply(blind_prompt, role="blind", batch=batch_index)
            blind_reply = (rec.get("text") if isinstance(rec, dict) else str(rec)) or ""
        except Exception as exc:  # noqa: BLE001
            blind_error = f"{type(exc).__name__}: {exc}"
        parsed_list = (parse_blind_batch(blind_reply, len(guarded))
                       if not blind_error else [None] * len(guarded))
        for pos, (i, sc) in enumerate(guarded):
            outcome = next(o for o in outcomes
                           if o.get("slot") == i + 1 and o.get("generated"))
            parsed = parsed_list[pos]
            score = dv.score(sc, blind_reply_line(parsed)) if parsed else {
                "parsed": False, "correct": False}
            outcome["blind_attempted"] = True
            outcome["blind_correct"] = bool(score.get("correct"))
            outcome["blind_score"] = score
            outcome["blind_parsed"] = parsed is not None
            if blind_error:
                outcome["blind_error"] = blind_error
            if outcome["blind_correct"]:
                outcome["stage"] = "accepted"
                outcome["accepted"] = True
            else:
                outcome["stage"] = "blind"
                outcome["accepted"] = False
                reasons = ["blind_disagree"] if parsed else ["blind_unparsed"]
                outcome["reasons"] = reasons
                rejected_rows.append({
                    "id": sc["id"], "kind": sc["kind"], "batch": batch_index,
                    "stage": "blind", "reasons": reasons,
                    "blind_score": score,
                    "blind_reply": blind_reply_line(parsed) if parsed else blind_reply[:1000],
                    "scenario": sc,
                })
    # outcomes not accepted (parse etc) ensure fields
    accepted = [by_slot[i] for i, sc in guarded
                if next(o for o in outcomes
                        if o.get("slot") == i + 1 and o.get("generated")
                        ).get("accepted")]
    rejected_rows.sort(key=lambda r: r["id"])
    accepted_rows = [accepted_row(sc) for sc in accepted]

    # 6. incremental atomic-ish writes under lock
    with lock:
        if accepted_rows:
            with open(out_paths["rows"], "a", encoding="utf-8") as fh:
                for row in accepted_rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        if rejected_rows:
            with open(out_paths["rejected"], "a", encoding="utf-8") as fh:
                for row in rejected_rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        batch_record = {
            "batch": batch_index, "ok": gen_error is None,
            "error": gen_error, "finished_at": round(time.time(), 3),
            "primary_style": primary, "secondary_style": secondary,
            "broken_items": broken,
            "counts": {
                "slots": len(slots),
                "generated": len(generated_scenarios),
                "consistency_ok": sum(1 for o in outcomes
                                      if o.get("consistency_ok")),
                "leak_ok": sum(1 for o in outcomes if o.get("leak_ok")),
                "guard_ok": sum(1 for o in outcomes if o.get("guard_ok")),
                "blind_attempted": sum(1 for o in outcomes
                                       if o.get("blind_attempted")),
                "blind_correct": sum(1 for o in outcomes
                                     if o.get("blind_correct")),
                "accepted": len(accepted_rows),
                "rejected": len(rejected_rows),
            },
            "outcomes": outcomes,
        }
        with open(out_paths["batches"], "a", encoding="utf-8") as fh:
            fh.write(json.dumps(batch_record, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    return batch_record


def blind_reply_line(parsed) -> str:
    """Re-render a parsed blind prediction as a decode line for score()."""
    if not parsed:
        return ""
    return (f"decode: goal={parsed.get('goal') or '-'}; "
            f"need={parsed.get('need') or '-'}; "
            f"step={parsed.get('verb')} {parsed.get('object') or '-'}; "
            f"from={parsed.get('from') or '-'}; "
            f"closes={parsed.get('closes') or '-'}")


# ------------------------------------------------------------------ resume helpers
def load_jsonl(path: Path):
    rows = []
    if path.is_file():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        pass
    return rows


def load_done_batches(path: Path) -> set[int]:
    return {row["batch"] for row in load_jsonl(path)
            if isinstance(row.get("batch"), int)}


# ------------------------------------------------------------------ reports
def wilson_ci(k, n):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    z = 1.96
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def compute_stats(out_dir: Path):
    batches = load_jsonl(out_dir / "batches.jsonl")
    calls = load_jsonl(out_dir / "calls.jsonl")
    rows = load_jsonl(out_dir / "rows.jsonl")
    rejected = load_jsonl(out_dir / "rejected.jsonl")
    overall = Counter()
    by_kind = {k: Counter() for k in ALLOWED_KINDS}
    rejects_by_reason = Counter()
    for b in batches:
        for o in b.get("outcomes") or []:
            kind = o.get("kind")
            kc = by_kind.setdefault(kind, Counter())
            if not o.get("generated"):
                overall["broken_items"] += 1
                kc["broken_items"] += 1
                continue
            overall["generated"] += 1
            kc["generated"] += 1
            if o.get("consistency_ok"):
                overall["consistency_ok"] += 1
                kc["consistency_ok"] += 1
            else:
                for r in o.get("reasons") or []:
                    rejects_by_reason[f"consistency:{r}"] += 1
            if o.get("consistency_ok") and o.get("leak_ok"):
                overall["leak_ok"] += 1
                kc["leak_ok"] += 1
            elif o.get("consistency_ok"):
                for r in o.get("reasons") or []:
                    rejects_by_reason[f"leak:{r.split(':')[-1]}"] += 1
            if o.get("consistency_ok") and o.get("leak_ok") and o.get("guard_ok"):
                overall["guard_ok"] += 1
                kc["guard_ok"] += 1
            elif o.get("consistency_ok") and o.get("leak_ok"):
                for r in o.get("reasons") or []:
                    rejects_by_reason["guard:heldout_hash"] += 1
            if o.get("blind_attempted"):
                overall["blind_attempted"] += 1
                kc["blind_attempted"] += 1
                if o.get("blind_correct"):
                    overall["blind_correct"] += 1
                    kc["blind_correct"] += 1
                else:
                    rejects_by_reason["blind:unparsed" if not o.get("blind_parsed")
                                      else "blind:disagree"] += 1
            if o.get("accepted"):
                overall["accepted"] += 1
                kc["accepted"] += 1
                if o.get("none"):
                    overall["none_accepted"] += 1
                    kc["none_accepted"] += 1
            elif o.get("stage") == "none_balance":
                rejects_by_reason["none_balance:pilot_none_balance"] += 1

    # cost by role
    cost_by_role = defaultdict(lambda: Counter())
    for c in calls:
        r = cost_by_role[c.get("role") or "call"]
        r["calls"] += 1
        r["seconds"] += float(c.get("seconds") or 0)
        r["prompt_chars"] += int(c.get("prompt_chars") or 0)
        r["reply_chars"] += int(c.get("reply_chars") or 0)
        if c.get("error"):
            r["errors"] += 1
    total_prompt_chars = sum(c["prompt_chars"] for c in cost_by_role.values())
    total_reply_chars = sum(c["reply_chars"] for c in cost_by_role.values())
    total_calls = sum(c["calls"] for c in cost_by_role.values())
    total_seconds = sum(c["seconds"] for c in cost_by_role.values())
    total_est_tokens = (total_prompt_chars + total_reply_chars) / 4.0
    accepted_n = len(rows)
    stats = {
        "batches_completed": len(batches),
        "funnel": dict(overall),
        "by_kind": {k: dict(v) for k, v in sorted(by_kind.items())},
        "rejects_by_reason": dict(rejects_by_reason),
        "accepted_rows": accepted_n,
        "accepted_none": sum(1 for r in rows if r["truth"]["verb"] == "none"),
        "calls": total_calls,
        "call_seconds": round(total_seconds, 2),
        "prompt_chars": total_prompt_chars,
        "reply_chars": total_reply_chars,
        "est_tokens_total": round(total_est_tokens, 1),
        "est_tokens_per_accepted": round(
            total_est_tokens / accepted_n, 1) if accepted_n else None,
        "cost_by_role": {
            role: {
                "calls": int(c["calls"]),
                "seconds": round(c["seconds"], 2),
                "prompt_chars": int(c["prompt_chars"]),
                "reply_chars": int(c["reply_chars"]),
                "est_tokens": round(
                    (c["prompt_chars"] + c["reply_chars"]) / 4.0, 1),
                "est_tokens_per_accepted": round(
                    (c["prompt_chars"] + c["reply_chars"]) / 4.0 / accepted_n, 1)
                    if accepted_n else None,
            } for role, c in sorted(cost_by_role.items())
        },
        "rejected_rows_recorded": len(rejected),
    }
    return stats


def render_report(stats: dict, guard_status: dict | None = None) -> str:
    f = stats["funnel"]
    lines = ["# Decode bank pilot report", ""]
    if guard_status:
        lines.append(
            f"Eval guard: v2 hashes present={guard_status.get('v2_present')}; "
            f"total hashes={guard_status.get('total_hashes')}. "
            + (guard_status.get("message") or "v2 guard present."))
        lines.append("")
    lines.append("## Acceptance funnel (overall)")
    lines.append("")
    lines.append("| stage | count | drop from previous |")
    lines.append("|---|---:|---:|")
    seq = [("generated", "generated"),
           ("consistency pass", "consistency_ok"),
           ("leak pass", "leak_ok"),
           ("guard pass (reported separately)", "guard_ok"),
           ("blind attempted", "blind_attempted"),
           ("blind agreement (accepted)", "accepted")]
    prev = None
    for label, key in seq:
        n = int(f.get(key, 0))
        drop = "-" if prev is None else n - prev
        lines.append(f"| {label} | {n} | {drop} |")
        prev = n
    lines.append("")
    accepted_n = int(stats["accepted_rows"])
    none_n = int(stats.get("accepted_none", 0))
    lines.append(f"Accepted none share: {none_n}/{accepted_n} = "
                 f"{(none_n / accepted_n * 100) if accepted_n else 0:.1f}%")
    lines.append("")

    lines.append("## Per-kind funnel and blind agreement")
    lines.append("")
    header = ("| kind | category | gen | consist | leak | guard | blind | "
              "blind ok | agree % | accepted |")
    lines.append(header)
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for kind in ALLOWED_KINDS:
        k = stats["by_kind"].get(str(kind)) or stats["by_kind"].get(kind, {})
        k = k if isinstance(k, dict) else {}
        ba = int(k.get("blind_attempted", 0))
        bc = int(k.get("blind_correct", 0))
        rate = f"{(bc / ba * 100):.0f}" if ba else "-"
        lines.append(
            f"| {kind} | {kind_description(kind)} | "
            f"{int(k.get('generated', 0))} | "
            f"{int(k.get('consistency_ok', 0))} | "
            f"{int(k.get('leak_ok', 0))} | "
            f"{int(k.get('guard_ok', 0))} | {ba} | {bc} | {rate} | "
            f"{int(k.get('accepted', 0))} |")
    ba_total = int(f.get("blind_attempted", 0))
    bc_total = int(f.get("blind_correct", 0))
    lines.append(
        f"| all | all kinds | {int(f.get('generated', 0))} | "
        f"{int(f.get('consistency_ok', 0))} | {int(f.get('leak_ok', 0))} | "
        f"{int(f.get('guard_ok', 0))} | {ba_total} | {bc_total} | "
        f"{(bc_total / ba_total * 100) if ba_total else 0:.1f} | {accepted_n} |")
    lines.append("")

    lines.append("## Rejections by reason")
    for reason, n in sorted(stats["rejects_by_reason"].items(),
                            key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"- {reason}: {n}")
    lines.append("")

    lines.append("## Cost (chars/4 estimated tokens; SubQ returns no usage)")
    lines.append("")
    lines.append("| role | calls | seconds | prompt chars | reply chars | "
                 "est tokens | est tokens/accepted |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for role, c in stats["cost_by_role"].items():
        lines.append(
            f"| {role} | {c['calls']} | {c['seconds']} | {c['prompt_chars']} | "
            f"{c['reply_chars']} | {c['est_tokens']} | "
            f"{c['est_tokens_per_accepted']} |")
    lines.append(
        f"| **all** | **{stats['calls']}** | **{stats['call_seconds']}** | "
        f"**{stats['prompt_chars']}** | **{stats['reply_chars']}** | "
        f"**{stats['est_tokens_total']}** | "
        f"**{stats['est_tokens_per_accepted']}** |")
    lines.append("")
    lines.append(f"Accepted rows: {accepted_n} (none={none_n}); "
                 f"est tokens per accepted row: "
                 f"{stats['est_tokens_per_accepted']}")
    lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------ audit sample
def make_audit_sample(rows_path: Path, out_path: Path, n: int = 50,
                      seed: int = 7) -> list[dict]:
    rows = load_jsonl(rows_path)
    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)
    for k in by_kind:
        by_kind[k].sort(key=lambda r: r["id"])
    available = {k: list(v) for k, v in by_kind.items()}
    rng = random.Random(seed)
    kinds = sorted(available)
    rng.shuffle(kinds)
    sample = []
    # one per kind first (even coverage), then extras over a fresh shuffle
    for k in kinds:
        if len(sample) >= n:
            break
        if available[k]:
            r = rng.choice(available[k])
            available[k].remove(r)
            sample.append(r)
    while len(sample) < n:
        candidates = [k for k in kinds if available[k]]
        if not candidates:
            break
        order = list(candidates)
        rng.shuffle(order)
        for k in order:
            if len(sample) >= n or not available[k]:
                continue
            r = rng.choice(available[k])
            available[k].remove(r)
            sample.append(r)
    sample.sort(key=lambda r: (r["kind"], r["id"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for row in sample:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return sample


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", type=int, default=200,
                    help="accepted rows to reach")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--none-per-batch", type=int, default=NONE_PER_BATCH,
                    help="none slots per 25-scenario batch (default 2)")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--audit-n", type=int, default=50)
    ap.add_argument("--audit-seed", type=int, default=7)
    ap.add_argument("--max-batches", type=int, default=200)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    guard_status_path = out_dir / "guard_status.json"
    out_paths = {
        "rows": out_dir / "rows.jsonl",
        "rejected": out_dir / "rejected.jsonl",
        "calls": out_dir / "calls.jsonl",
        "batches": out_dir / "batches.jsonl",
    }

    if args.report:
        stats = compute_stats(out_dir)
        guard_status = (json.loads(guard_status_path.read_text())
                        if guard_status_path.is_file() else None)
        report = render_report(stats, guard_status)
        (out_dir / "report.txt").write_text(report, encoding="utf-8")
        (out_dir / "report.json").write_text(
            json.dumps({"stats": stats, "guard_status": guard_status},
                       ensure_ascii=False, indent=2), encoding="utf-8")
        print(report)
        return 0

    if args.audit_only:
        sample = make_audit_sample(
            out_paths["rows"], out_dir / "audit_sample.jsonl",
            n=args.audit_n, seed=args.audit_seed)
        print(f"wrote {out_dir / 'audit_sample.jsonl'} ({len(sample)} rows)")
        return 0

    heldout_hashes, guard_status = load_heldout_hashes()
    # preserve first record of a missing v2 guard, plus refresh presence info
    prior_guard = (json.loads(guard_status_path.read_text())
                   if guard_status_path.is_file() else {})
    guard_status["first_recorded"] = prior_guard.get("first_recorded",
                                                      round(time.time(), 3))
    guard_status["v2_present_at_start"] = prior_guard.get(
        "v2_present_at_start", guard_status["v2_present"])
    guard_status_path.write_text(
        json.dumps(guard_status, ensure_ascii=False, indent=2),
        encoding="utf-8")
    if guard_status.get("guard_rerun_required"):
        print("NOTE: " + guard_status["message"], flush=True)

    lock = threading.Lock()
    raw_client = SubqClient(cache=None, model=MODEL)
    logged = LoggedSubQ(raw_client, out_paths["calls"], lock)

    done = load_done_batches(out_paths["batches"])

    def accepted_count():
        with lock:
            if not out_paths["rows"].is_file():
                return 0
            return sum(1 for ln in out_paths["rows"].read_text(
                encoding="utf-8").splitlines() if ln.strip())

    accepted = accepted_count()
    print(f"resume: {len(done)} batches done, {accepted} accepted rows",
          flush=True)
    max_batch_seen = max(done) if done else -1
    next_batch = max_batch_seen + 1
    try:
        try:
            import fcntl
            fcntl.flock(os.open(out_paths["calls"], os.O_CREAT | os.O_RDWR),
                         fcntl.LOCK_EX | fcntl.LOCK_NB)
        except Exception:
            pass
        pending = {}
        with cf.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            while accepted < args.target and next_batch < args.max_batches:
                # Keep enough batches in flight for the remaining target
                # without overshooting wildly (assuming ~12 accepts/batch).
                remaining = args.target - accepted
                want = max(1, math.ceil(remaining / 12))
                inflight_limit = min(args.workers, want)
                while (len(pending) < inflight_limit
                       and next_batch < args.max_batches):
                    b = next_batch
                    next_batch += 1
                    fut = pool.submit(
                        process_batch, b, logged, raw_client, out_paths,
                        lock, heldout_hashes, args.none_per_batch)
                    pending[fut] = b
                if not pending:
                    break
                done_futs, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
                for fut in done_futs:
                    b = pending.pop(fut)
                    try:
                        rec = fut.result()
                        c = rec.get("counts", {})
                        accepted += int(c.get("accepted", 0))
                        print(f"batch {b}: gen={c.get('generated')} "
                              f"accept={c.get('accepted')} "
                              f"total_accepted={accepted} "
                              f"blind={c.get('blind_correct')}/"
                              f"{c.get('blind_attempted')}", flush=True)
                    except Exception as exc:  # noqa: BLE001
                        print(f"batch {b}: ERROR {type(exc).__name__}: {exc}",
                              file=sys.stderr, flush=True)
            for fut in pending:
                try:
                    rec = fut.result()
                    b = rec.get("batch")
                    c = rec.get("counts", {})
                    accepted += int(c.get("accepted", 0))
                    print(f"batch {b}: gen={c.get('generated')} "
                          f"accept={c.get('accepted')} "
                          f"total_accepted={accepted}", flush=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"Flush batch error: {exc}", file=sys.stderr)
    finally:
        pass

    sample = make_audit_sample(out_paths["rows"],
                               out_dir / "audit_sample.jsonl",
                               n=args.audit_n, seed=args.audit_seed)
    print(f"wrote audit sample: {len(sample)} rows", flush=True)
    stats = compute_stats(out_dir)
    report = render_report(stats, guard_status)
    (out_dir / "report.txt").write_text(report, encoding="utf-8")
    (out_dir / "report.json").write_text(
        json.dumps({"stats": stats, "guard_status": guard_status},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
