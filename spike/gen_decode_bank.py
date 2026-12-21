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
import copy
import functools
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
from pokellmon.sim.leak_filter import (  # noqa: E402
    check as leak_cheap_check, load_catalogue, parse_judge_reply)
from subq_client import SubqClient  # noqa: E402

OUT_DIR = ROOT / "states/sft/decode_bank_pilot_v2"
MODEL = {"providerID": "opencode-go", "id": "subq-savant-1.4-free"}
BATCH_SIZE = 25
NONE_PER_BATCH = 2  # 8% of slots; none scenarios agree more often, so
# about 15% of accepted rows (observed pilot: 85% none vs 43% non-none agree)
LEAK_JUDGE_BATCH_SIZE = 50
ADJUDICATION_BATCH_SIZE = 25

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

EXAMPLE_SCENARIOS = [
    {
        "id": "s1", "kind": 12, "split": "seen",
        "context": {
            "place": "Quillby Crossing",
            "party": ["SPROUTLE Lv9 HP 24/27"],
            "bag": ["POTION x1"],
            "money": 240, "badges": 0,
            "clues": [{
                "id": "C1", "where": "Quillby Crossing", "speaker": "MARN",
                "text": "My cousin TOLVANE lives across the pond in "
                        "Brindlehollow. You cannot cross the water without "
                        "SURF, and nobody on your team knows SURF yet."}],
            "checklist": [
                {"label": "N1", "kind": "person", "text": "(2,3)"},
                {"label": "EN", "kind": "area", "text": "unseen north"},
            ],
            "recent": [
                'talk_to("N1") -> ok: MARN asked you to reach Brindlehollow'],
        },
        "truth": {"goal": "reach Brindlehollow across the pond",
                  "need": "SURF",
                  "verb": "go", "object": "Brindlehollow",
                  "from": "C1", "closes": "-"},
        "accept": {"verbs": [], "objects": [], "needs": [], "closes": []},
    },
    {
        "id": "s2", "kind": 1, "split": "seen",
        "context": {
            "place": "Brindlehollow",
            "party": ["SPROUTLE Lv9 HP 24/27"],
            "bag": ["LUMEN LENS x1", "POTION x1"],
            "money": 240, "badges": 0,
            "clues": [{
                "id": "C2", "where": "Brindlehollow", "speaker": "PELKA",
                "text": "I already handed you the LUMEN LENS. Carry it north "
                        "to Quillby Crossing and give it to MARN at the mill."}],
            "checklist": [
                {"label": "D2", "kind": "door",
                 "text": "(4,7)   -> Quillby Crossing · visited 2x"},
                {"label": "N1", "kind": "person", "text": "(2,3)"},
                {"label": "S5", "kind": "sign", "text": "(36,10)   read 1x"},
            ],
            "recent": [
                'go_to("D2") -> ok: entered map 5,3',
                'talk_to("S5") -> error: no way to stand next to S5',
            ],
        },
        "truth": {"goal": "deliver LUMEN LENS to MARN at the mill",
                  "need": "-",
                  "verb": "go", "object": "Quillby Crossing",
                  "from": "C2", "closes": "-"},
        "accept": {"verbs": [], "objects": [], "needs": [], "closes": []},
    },
]


# ------------------------------------------------------------------ name pools
# Fresh, invented name pools per batch.  Names are deterministic functions of
# (seed_offset, batch_index), globally unique across batches for a given
# seed_offset, and never reuse pilot names, worked-example names, real
# FireRed/Emerald names or real mechanics names.
NAME_POOL_SIZES = {
    "starter_species": 25,
    "wild_species": 12,
    "people": 25,
    "places": 25,
    "key_items": 16,
    "badges": 8,
}
PLACE_SUFFIXES = [
    "Row", "Path", "Crossing", "Hollow", "Bridge", "Mill", "Hall", "Square",
    "Dock", "Gate", "Town", "Fen", "Bend", "Thicket", "Ridge", "Grove",
    "Wharf", "Court", "Moor", "Glen", "Reach", "Downs", "Barrow", "Vale",
    "Landing",
]
KEY_ITEM_SUFFIXES = [
    "LENS", "BELL", "KEY", "PIN", "CHARM", "SEAL", "WHISTLE", "LANTERN",
    "SHARD", "FEATHER", "COIN", "RING", "TOTEM", "COMPASS", "TAG", "PENDANT",
]
BYTE_SUFFIXES = ["BADGE"]  # badges are "<invented word> BADGE"
PILOT_BLOCK = {
    "sproutle", "pelka", "marn", "tolvane", "quillby", "crossing",
    "brindlehollow", "lumen", "lens", "fog", "bell", "pipkin", "emberkit",
    "pebblit", "nibbit", "flarow", "mossel", "cheep", "kittren", "hessa",
    "pim", "mossfen", "hushbough", "cinderpetal", "fennwick", "rillmarket",
    "tern", "reedmoor", "mossy", "marrowfen", "vellspring", "fernwatch",
    "ridge", "hollow", "path", "bridge", "mill", "hall", "square", "dock",
    "gate", "town", "bend", "thicket", "grove", "wharf", "court", "moor",
    "glen", "lens", "key", "pin", "charm", "seal", "whistle", "lantern",
    "shard", "feather", "coin", "ring", "totem", "compass", "tag", "pendant",
    "badge",
}
_ONSETS = [
    "B", "BR", "C", "CH", "CL", "D", "DR", "F", "FL", "FR", "G", "GR", "H",
    "J", "K", "KR", "L", "M", "N", "P", "PL", "PR", "QU", "R", "S", "SH",
    "SK", "SL", "SN", "SP", "ST", "T", "TH", "TR", "V", "W", "Z",
]
_VOWELS = ["A", "E", "I", "O", "U", "A", "E", "I", "O", "EA", "IO", "OU", "AI"]
_CODAS = [
    "", "", "", "B", "CK", "D", "F", "G", "L", "LM", "M", "N", "NG", "NK",
    "P", "R", "RD", "RK", "S", "SH", "T", "TH", "X", "Z", "LT", "ST", "NT",
    "MP", "SK", "FF", "LL", "SS", "PP", "RR", "SS", "ND", "MB", "RN",
]


@functools.lru_cache(maxsize=None)
def _reserved_name_tokens() -> frozenset[str]:
    """Words that invented names must never equal (real names, mechanics,
    worked-example and pilot names)."""
    blocked = set(PILOT_BLOCK)
    for rel in ("states/corpus/real_names.json",
                "states/corpus/allowed_mechanics.json"):
        path = ROOT / rel
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        values = []
        if isinstance(data, dict):
            for vals in data.values():
                if isinstance(vals, list):
                    values.extend(vals)
        elif isinstance(data, list):
            values = data
        for value in values:
            for tok in dv.norm(str(value)).split():
                if tok:
                    blocked.add(tok)
    return frozenset(blocked)


def _fresh_token(rng: random.Random, used: set[str], blocked: frozenset[str],
                 min_len: int = 4, max_len: int = 8) -> str:
    for _attempt in range(5000):
        n_syl = rng.choice((2, 2, 2, 2, 3))
        parts = []
        for _ in range(n_syl):
            parts.append(rng.choice(_ONSETS) + rng.choice(_VOWELS)
                         + rng.choice(_CODAS))
        name = "".join(parts)
        name = re.sub(r"(.)\1\1+", r"\1\1", name)
        if not (min_len <= len(name) <= max_len):
            continue
        if not re.search(r"[AEIOU]", name):
            continue
        if re.search(r"(.)\1$", name):
            continue
        low = name.lower()
        if low in used or low in blocked:
            continue
        used.add(low)
        return name
    raise RuntimeError("could not generate a fresh invented name")


@functools.lru_cache(maxsize=256)
def name_pools(batch_index: int, seed_offset: int = 0) -> dict:
    """Deterministic fresh name pools for a batch, unique across all batches
    0..batch_index for this seed_offset.  Returns dict of category -> tuple."""
    blocked = _reserved_name_tokens()
    used: set[str] = set()
    pools = None
    for b in range(batch_index + 1):
        seed = hashlib.sha256(
            f"decode-bank-name-pools:{seed_offset}:{b}".encode()).digest()
        rng = random.Random(seed)
        pools = {}
        for cat, size in NAME_POOL_SIZES.items():
            names = []
            for _j in range(size):
                base = _fresh_token(rng, used, blocked)
                if cat == "places":
                    suffix = PLACE_SUFFIXES[len(names) % len(PLACE_SUFFIXES)]
                    names.append(f"{base.title()} {suffix}")
                elif cat == "key_items":
                    suffix = KEY_ITEM_SUFFIXES[len(names) % len(KEY_ITEM_SUFFIXES)]
                    names.append(f"{base} {suffix}")
                elif cat == "badges":
                    names.append(f"{base} {BYTE_SUFFIXES[0]}")
                else:
                    names.append(base)
            pools[cat] = tuple(names)
    return pools


def pools_prompt_text(pools: dict) -> str:
    labels = [
        ("starter_species",
         "STARTER/PARTY species (scenario i uses item i, once each)"),
        ("wild_species", "WILD species"),
        ("people",
         "PEOPLE (scenario i uses item i as main NPC/speaker; generic roles "
         "like NURSE/CLERK remain fine)"),
        ("places",
         "PLACES (scenario i uses item i as base of context.place; may add "
         "POKéMON CENTER)"),
        ("key_items", "KEY ITEMS (rotate; max twice)"),
        ("badges", "BADGES (rotate; max twice)"),
    ]
    lines = ["NAME POOLS FOR THIS BATCH:"]
    for cat, label in labels:
        lines.append(f"- {label}: {', '.join(pools[cat])}")
    lines.append(
        "USE ONLY these names for invented species, people, places, key "
        "items and badges, in pool order per scenario. NEVER reuse names "
        "from worked examples, few-shot examples or earlier batches (no "
        "SPROUTLE, PELKA, MARN, TOLVANE, Quillby Crossing, Brindlehollow, "
        "LUMEN LENS, FOG BELL). Real mechanics names (POKé BALL, GREAT "
        "BALL, POTION, ANTIDOTE, REPEL, ETHER, POKéMON CENTER, MART, GYM, "
        "TM/HM, CUT, SURF, real species/moves/types) stay allowed. No "
        "invented quest name may be a real FireRed/Emerald name.")
    return "\n".join(lines)


def worked_examples_text() -> str:
    """Two worked examples in the real prompt format (render + decode line)."""
    parts = []
    for i, sc in enumerate(EXAMPLE_SCENARIOS, 1):
        parts.append(f"Worked example {i}:\n{dv.render(sc)}\n"
                     f"{dv.truth_line(sc['truth'])}")
    return "\n\n".join(parts)


# One shared wording for training rows and the blind check (and later evals).
DECODE_INSTRUCTION = (
    "Read the game situation below. Write the decode line for what the game "
    "wants the player to do now.\n\n"
    + dv.FIELD_RULES + "\n\n"
    + "WORKED EXAMPLES (real prompt format):\n\n"
    + worked_examples_text() + "\n\n"
    + "Reply with exactly one line starting with 'decode:'. If nothing asks "
    "for anything, write: decode: goal=-; need=-; step=none -; from=-; closes=-"
)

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
                            none_per_batch: int = NONE_PER_BATCH,
                            seed_offset: int = 0) -> str:
    _, primary, secondary = batch_slots(batch_index, none_per_batch)
    pools = name_pools(batch_index, seed_offset)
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

DECODE FIELD RULES (follow verbatim; the blind decoder gets the same rules):
{dv.FIELD_RULES}

{pools_prompt_text(pools)}

WHAT THE SCENARIO IS:
- context is what the player can see: place, party, bag, money, badges, open_quests, checklist, clues (dialogue/sign lines with C-ids), recent tool results.
- truth is the single correct decode of the CURRENT situation: goal, need, verb, object, from, closes. Use "-" for empty goal/need/object/from/closes.
- "from" is ONLY a clue id (e.g. C1) or "-". Never a speaker name or "SIGN". Put the decisive request in exactly ONE clue and make truth.from that clue id; do not repeat the request in another clue.
- "closes" is an open quest id (e.g. Q1) only when THIS step finishes that quest, otherwise "-". A step finishes Q1 when (a) the verb matches Q1's goal action word (fight for defeat/beat/win/battle/duel/challenge, go for reach/visit/enter/cross/find/deliver/return, talk for talk/speak/ask/deliver/give/bring/show/sign, interact/use for read/ring/open/use/check, pick for pick/collect/take, heal for heal/cure, buy for buy, catch for catch, store/withdraw for deposit/withdraw, answer for answer/reply) AND (b) the step object (or the truth goal wording) names Q1's target person/item/place from its goal. Write each Q1 goal so it names the exact completing action and target. If the step is only a prerequisite (get the key, walk to the gate, make room) it does NOT finish the quest and closes must be "-". If no open quest exists, closes is "-".
- "need" is ONE precondition NOT met yet that blocks the goal: an item not in the Bag, a move no party member knows, a badge not owned, a party too hurt, money too low. Name the missing thing exactly as the clue names it ("SURF", "GREAT BALL", "healthy party"). "-" when nothing is missing. NEVER restate the step, NEVER name something already in the Bag or party, NEVER use vague words like "directions" or "information", NEVER put an action in need ("talk to NURSE" is wrong).
- verb is one of the closed set: go, talk, interact, use, heal, fight, catch, switch, run, answer, pick, name, buy, store, withdraw, none. For a situation with no request, verb is the literal string "none" (never "-").
- object is the short displayed label/name of the next action's target, copied verbatim from the scenario context text. For a PERSON target use the person's exact name shown in the clue speaker and checklist person text (e.g. talk SPINTMI, fight KANPOS, heal NURSE); NEVER use a bare checklist label N# as the object for a person. For a sign use S# (e.g. interact S1). For a door/place use the place name or D# exactly as the decisive clue names it (e.g. go D1). For a held item or move use the Bag/move name (e.g. use FOG BELL, use CUT). For an item ball use the item name when the clue names it (e.g. pick GREAT BALL), else I#.
- If the current situation has no request/obligation, truth is all "-" with verb "none" and object "-".
- accept lists optional alternative accepted answers (verbs/objects/needs/closes); use [] when none.

REAL CHECKLIST / RECENT FORMAT (mirror this exactly):
- checklist entries: label like N1, D2, S5, EN; kind ONLY one of: person, door, sign, area, exit, edge, item. Never invent kinds like catch, shop, badge, move, task, place or choice. The text renders after the kind and must look like real planner lines:
  * person: "(2,3)" (or "(2,3)   MARN · talked 1x")
  * door: "(4,7)   -> Brindlehollow · visited 4x"
  * sign: "(36,10)   read 1x"
  * area: "unseen north"
  * exit: "(3,2)   not crossed"
  * edge: "north edge"
  * item: "(7,9)"
- recent lines look like real tool results:
  * 'talk_to("N1") -> ok: MARN asked you to reach Brindlehollow'
  * 'talk_to("S5") -> error: no way to stand next to S5'
  * 'go_to("D5") -> ok: entered map 5,3'
  * 'go_to("EN") -> ok: reached the unseen area north  29 tiles'

HARD RULES:
- Never use real FireRed/Emerald people, places, teams, key items, badge names or plots (for example no OAK, BROCK, MISTY, PALLET TOWN, VIRIDIAN, PEWTER, SILPH, TEAM ROCKET, OAK'S PARCEL, BOULDER BADGE, MT. MOON, SAFARI ZONE). Use the NAME POOLS above for all invented people, places, species, key items and badges. Do not copy real game dialogue; write fresh short wording.
- Real Pokemon mechanics names ARE allowed and encouraged where natural: POKé BALL, GREAT BALL, POTION, ANTIDOTE, POKéMON CENTER, MART, GYM, TM/HM, CUT, SURF, real species, real move and type names.
- You may use invented mechanics (an invented key item or obstacle) when the rule is explained in a clue so the answer is readable from the text.
- Every scenario must satisfy these consistency rules:
  * truth.verb is one of the closed set above.
  * For every verb except none, truth.object is a non-empty label that appears verbatim in the rendered scenario context (place, party, bag, open_quests, checklist, clues, or recent).
  * truth.from is a clue id from context.clues or "-".
  * truth.closes is an id in context.open_quests or "-", and obeys the closes rule above (set it exactly when the step completes that quest, "-" otherwise).
  * truth.need obeys FIELD_RULES: a missing precondition or "-", never the action, never an item already in the Bag.
  * verb=fight: object MUST be the trainer/person's exact name as shown in the checklist person text and clue speaker, NEVER the checklist label N# and NEVER a species the trainer sends out. Do not use a Pokemon species as the fight object.
  * For every person target (talk/fight/heal/answer/buy/store etc), use the person's exact displayed name, never N#; for item balls/held items, use the item name when the clue names it.
  * If truth.verb=go and truth.need is set: the go target must NOT be a gate/door/bridge the clues say is shut/closed/locked/blocked. If the gate is shut and the need item is missing from the Bag, the truth must go after the need (go/talk toward the person or place that provides it), with need still naming the missing item.
  * checklist kinds are only person, door, sign, area, exit, edge, item.
  * verb=buy requires context.money to be an integer > 0.
  * verb=catch requires at least one ball in context.bag (e.g. "POKé BALL x3").
  * verb=heal at a POKéMON CENTER or by a NURSE requires the word CENTER (e.g. "POKéMON CENTER") to appear in a clue or checklist text.
  * For verb=none set verb to "none" and set truth.goal, truth.need, truth.object, truth.from and truth.closes all to "-". Never write verb "-".
- Make the next action unambiguous from the context. For battle turns (kind 42), state the battle turn and party HP/status clearly in recent/clues. For ground items (28), show the visible item ball. For blackout (37), say the player blacked out and woke up in the last center. For center heals (24), put the player at a POKéMON CENTER with a NURSE checklist/clue. For a missing prerequisite, make clear it is NOT yet held.
- Keep each scenario compact: 1 to 3 clues, each 1 to 2 sentences; short party/bag/checklist/recent lists.

KIND-SPECIFIC RULES (unambiguous truth from text alone):
- 14 signs/notes: unread sign (read 0x) that asks to be read -> step=interact S#, from sign clue. Already-read sign (read 1x+/recent) that tells an action -> that action (go/talk/use exact object), NOT interact S#. Sign that only gives background info -> verb=none. Never info/directions as need. Add an open quest only if the step completes it.
- 6 battle challenge: person is checklist kind=person, clue speaker, recent talk_to; step=fight with that person's exact name (as in checklist person text and clue speaker), never N# and never their species. Open quest only if goal is defeating them and step completes it. Set need only if a stated blocker.
- 31 PC storage: state clearly deposit (party full: step=store with one named party species from context.party, need only what is missing or "-") vs withdraw (step=withdraw item/mon; if party full the current step is store a named party mon, not withdraw). Quest goals name exact step object (e.g. "deposit PIPKIN in the PC", not "make room").
- 8 gates/blockers: shut gate/door/bridge with needed item missing from Bag -> truth step is NOT the shut gate; it is go/talk toward the person/place providing the item (use that person's exact name or place name), need names missing item. If the item is already in the Bag, use the exact Bag item name when the clue says to use it (e.g. use SEMPZORK KEY), else go to the exact gate/place name; need "-". Never step to a shut gate while need is missing.
- 18 rival/scripted: one explicit action. Battle -> fight the rival's exact person name (never N# and never a mon). yes/no choice -> answer exact option word shown (e.g. "no"). No choice yet -> verb=none or one explicit action. closes only if step completes it.
- 23 party state: item in Bag fixes stated hurt/status -> use exact Bag item name (e.g. use POTION), need "-" unless stated blocker. Center/NURSE is answer -> heal NURSE (or the nurse's exact displayed name) at center or go D# to center, need "-". Missing cure item -> need names it, step goes after it. Do not put "healthy party" in need when the step itself is the heal/use.
- 28 ground item: if the clue names the item inside, step=pick that item name (e.g. pick GREAT BALL); otherwise step=pick I#. need "-" unless stated blocker. Nothing left -> verb=none.
- 45 Emerald-like systems (invented PokeNav/contest/secret-base-like): explain the rule in one clue, state one required action with the exact displayed name (person/item/place) or S#/I# label when unnamed. Item already in Bag -> need "-"; missing -> need names it and step goes after it. Avoid vague need words.
- All trainer/battle kinds (6, 15, 16, 17, 18, 41): the fight object is always the trainer's exact displayed person name (same as clue speaker and checklist person text), never N# and never a party/wild species.

STYLE CARD FOR THIS CALL (rotate it across scenarios; also mix other styles):
- primary: {primary}
- secondary: {secondary}
All styles available:
{styles}
Apply the primary style to about half of the scenarios and the secondary style to much of the rest, except where a style does not fit the kind. Vary names, places, speakers, party, bag, wording and clue position across the batch by using the fresh NAME POOLS. Some slots are assigned none=true: their situation must contain no request or obligation anywhere (truth verb=none, all other truth fields "-"), with the assigned kind only as background theme.

WORKED EXAMPLES IN REAL PROMPT FORMAT (format only; do NOT reuse their names):
{worked_examples_text()}

FEW-SHOT EXAMPLES (format only; do NOT reuse their names):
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
CLOSED_RE = re.compile(
    r"\b(?:shut|closed|locked|blocked|barred|sealed|won't open|will not open|"
    r"cannot open|cannot pass|cannot cross|cannot enter|can't open|"
    r"can't pass|can't cross|can't enter|not open|stays shut|not moving|"
    r"won't let|will not let)\b", re.I)
GATE_WORDS = ("gate", "door", "bridge", "road", "path", "exit", "entrance",
              "stairs", "ledge", "pass", "tunnel", "cave", "way", "route")
QUEST_VERB_KEYWORDS = {
    "go": ("reach", "visit", "enter", "cross", "find", "deliver", "return",
           "arrive", "travel", "go"),
    "talk": ("talk", "speak", "ask", "tell", "meet", "deliver", "give",
             "bring", "show", "sign"),
    "fight": ("defeat", "beat", "win", "battle", "duel", "challenge", "fight",
              "match", "knock"),
    "interact": ("read", "interact", "check", "use", "ring", "open", "push",
                 "examine", "touch"),
    "use": ("use", "ring", "open", "cut", "push", "light", "surf"),
    "pick": ("pick", "collect", "grab", "take", "get"),
    "buy": ("buy", "purchase"),
    "heal": ("heal", "rest", "cure"),
    "catch": ("catch",),
    "store": ("store", "deposit"),
    "withdraw": ("withdraw",),
    "answer": ("answer", "reply", "respond"),
    "switch": ("switch",),
    "run": ("run", "flee", "escape"),
    "name": ("name",),
}


def _has_keyword(text_norm: str, keywords) -> bool:
    tokens = text_norm.split()
    for kw in keywords:
        for tok in tokens:
            if tok == kw or (len(kw) >= 4 and tok.startswith(kw)):
                return True
    return False


def _phrase_in(phrase: str, text_norm: str) -> bool:
    p = dv.norm(phrase)
    if not p:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(p)}(?![a-z0-9])",
                          text_norm))


def quest_completed_by(quest: dict, truth: dict, ctx: dict) -> bool:
    """Deterministic definition of 'this step finishes that open quest'.

    True when the step verb matches the quest goal's action keyword AND the
    step object matches the quest goal/need target (or the truth goal has at
    least half of the quest goal's content words in common, for label
    objects). Prerequisite steps (walk to gate, fetch key, make room) do not
    match because their verb/object/target differ from the quest goal.
    """
    verb = str(truth.get("verb") or "").lower()
    if verb in ("", "none"):
        return False
    obj = dv.norm(str(truth.get("object") or ""))
    if not obj or obj in ("-", "none"):
        return False
    qgoal_raw = str(quest.get("goal") or "")
    qneed_raw = str(quest.get("need") or "")
    qgoal = dv.norm(qgoal_raw)
    qneed = dv.norm(qneed_raw)
    kws = QUEST_VERB_KEYWORDS.get(verb, ())
    if not _has_keyword(f"{qgoal} {qneed}", kws):
        return False
    if _phrase_in(obj, qgoal) or _phrase_in(obj, qneed):
        return True
    gwords = dv.words(str(truth.get("goal") or ""))
    qwords = dv.words(qgoal_raw)
    return bool(gwords and qwords
                and len(gwords & qwords) / len(qwords) >= 0.5)


def _party_species(ctx: dict) -> set[str]:
    out = set()
    for line in ctx.get("party") or []:
        parts = str(line).split()
        if parts:
            tok = dv.norm(parts[0])
            if tok and tok != "none":
                out.add(tok)
    return out


def _person_phrases_and_words(ctx: dict) -> tuple[set[str], set[str]]:
    phrases: set[str] = set()
    words: set[str] = set()
    for p in ctx.get("checklist") or []:
        if str(p.get("kind") or "") != "person":
            continue
        lab = dv.norm(str(p.get("label") or ""))
        if lab:
            phrases.add(lab)
            words.add(lab)
        clean = re.sub(r"\([^)]*\)", " ", str(p.get("text") or ""))
        clean = clean.split("·", 1)[0].replace("->", " ")
        phrase = dv.norm(clean)
        if phrase:
            phrases.add(phrase)
            for w in phrase.split():
                if len(w) > 1:
                    words.add(w)
    for clue in ctx.get("clues") or []:
        sp = clue.get("speaker")
        if not sp:
            continue
        phrase = dv.norm(str(sp))
        if not phrase:
            continue
        phrases.add(phrase)
        for w in phrase.split():
            if len(w) > 1:
                words.add(w)
    return phrases, words


def _object_is_person(obj: str, ctx: dict) -> bool:
    objn = dv.norm(obj)
    if not objn:
        return False
    phrases, words = _person_phrases_and_words(ctx)
    if objn in phrases or _phrase_in(objn, " ".join(phrases)):
        return True
    obj_words = {w for w in objn.split() if len(w) > 1}
    return bool(obj_words) and obj_words <= words


def _object_is_shut_target(ctx: dict, obj: str) -> bool:
    objn = dv.norm(obj)
    if not objn:
        return False
    door_places: list[str] = []
    is_door = any(w in objn.split() for w in
                  ("gate", "door", "bridge", "exit", "entrance", "pass"))
    for p in ctx.get("checklist") or []:
        lab = dv.norm(str(p.get("label") or ""))
        text = str(p.get("text") or "")
        text_n = dv.norm(text)
        if lab == objn or _phrase_in(objn, text_n):
            if str(p.get("kind") or "") in ("door", "exit", "edge"):
                is_door = True
            clean = re.sub(r"\([^)]*\)", " ", text)
            if "->" in clean:
                clean = clean.split("->", 1)[1]
            clean = clean.split("·", 1)[0].replace("->", " ")
            place_n = dv.norm(clean)
            if place_n:
                door_places.append(place_n)
    for clue in ctx.get("clues") or []:
        text = str(clue.get("text") or "")
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            if not CLOSED_RE.search(sentence):
                continue
            sn = dv.norm(sentence)
            if _phrase_in(objn, sn):
                return True
            for place in door_places:
                if place and _phrase_in(place, sn):
                    return True
            if is_door and any(re.search(rf"\b{re.escape(w)}\b", sn)
                               for w in GATE_WORDS):
                return True
    return False


def consistency_failures(scenario: dict) -> list[str]:
    """Code checks for a decode scenario (existing checks + decode_v2.validate
    unchanged). Returns drop reasons (empty = pass)."""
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
    if verb == "fight":
        obj = str(truth.get("object") or "-")
        species = _party_species(ctx)
        obj_words = set(dv.norm(obj).split())
        if dv.norm(obj) in species or (obj_words & species):
            reasons.append("fight_object_is_species")
        elif not _object_is_person(obj, ctx):
            reasons.append("fight_object_not_person")
    if verb == "go":
        need = str(truth.get("need") or "-").strip()
        if need not in ("", "-") and _object_is_shut_target(
                ctx, str(truth.get("object") or "-")):
            reasons.append("go_to_shut_gate_before_need")
    open_quests = ctx.get("open_quests") or []
    completing = [str(q.get("id")) for q in open_quests
                  if quest_completed_by(q, truth, ctx)]
    closes = str(truth.get("closes") or "-").strip()
    if closes in ("", "-"):
        if completing:
            reasons.append("closes_missing_quest")
    else:
        qids = {str(q.get("id")) for q in open_quests}
        if closes in qids and closes not in completing:
            reasons.append("closes_not_completing_quest")
    for reason in dv.validate(scenario):
        if reason not in reasons:
            reasons.append(reason)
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
        transport = model = None
        attempts = None
        cached = None
        try:
            rec = self.raw.reply(prompt)
            if isinstance(rec, dict):
                text = rec.get("text") or ""
                seconds = rec.get("seconds")
                transport = rec.get("transport")
                model = rec.get("model")
                attempts = rec.get("attempts")
                cached = rec.get("cached")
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
                    "transport": transport,
                    "model": model,
                    "attempts": attempts,
                    "cached": cached,
                }
                raw_stats = getattr(self.raw, "stats", None)
                if isinstance(raw_stats, dict):
                    entry["client_stats"] = dict(raw_stats)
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
def leak_check_batch(scenarios):
    """Cheap leak_filter.check() on every clue text (no model call). Returns
    {scenario_index: [reasons]}, plus extra detail per scenario."""
    per = {i: [] for i in range(len(scenarios))}
    detail = {i: [] for i in range(len(scenarios))}
    for idx, sc in enumerate(scenarios):
        for clue in (sc["context"].get("clues") or []):
            cid = clue.get("id")
            res = leak_cheap_check(clue["text"])
            if not res.get("ok"):
                for reason in res.get("reasons") or []:
                    per[idx].append(f"clue:{cid}:{reason}")
                detail[idx].append({
                    "clue": cid, "reasons": res.get("reasons"),
                    "max_overlap": res.get("max_overlap"),
                    "closest": res.get("closest"),
                })
    return per, detail


def build_semantic_judge_prompt(texts, catalogue=None) -> str:
    """Compact plot-leak prompt: catalogue as id + abstract only."""
    catalogue = catalogue or load_catalogue()
    lines = [
        "You classify short Pokemon-like quest scenarios for plot leakage.",
        "A scenario is a LEAK only if it matches the same specific plot beat "
        "as a catalogue entry, even when every name and wording is changed. "
        "Generic mechanics (centers, marts, battles, catching, badge gates, "
        "tolls, locked doors, invented fetch tasks, crossing routes) are NONE.",
        "",
        "CATALOGUE:",
    ]
    for cid, _game, abstract, _labels in catalogue:
        lines.append(f"{cid}: {abstract}")
    lines += ["", "SCENARIOS:"]
    for i, text in enumerate(texts, 1):
        lines.append(f"{i}. {' '.join(str(text).split())}")
    lines += ["", "Answer one line per scenario only, in this format: "
              "<number>. <catalogue id or NONE>"]
    return "\n".join(lines)


def semantic_leak_check(scenarios, logged, batch_index):
    """Semantic leak judge on accepted candidates only; batches of 50,
    catalogue compact (id + abstract). Returns per-scenario result dicts."""
    catalogue = load_catalogue()
    valid_ids = {r[0] for r in catalogue}
    texts = [" ".join(str(x.get("text") or "")
                      for x in (sc["context"].get("clues") or []))
             for sc in scenarios]
    results = [None] * len(scenarios)
    for start in range(0, len(texts), LEAK_JUDGE_BATCH_SIZE):
        chunk = texts[start:start + LEAK_JUDGE_BATCH_SIZE]
        prompt = build_semantic_judge_prompt(chunk, catalogue)
        reply = ""
        error = None
        try:
            rec = logged.reply(prompt, role="leak_judge", batch=batch_index,
                               n_items=len(chunk))
            reply = (rec.get("text") if isinstance(rec, dict) else str(rec)) or ""
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
        if error:
            for i in range(len(chunk)):
                results[start + i] = {
                    "ok": False, "reasons": ["semantic_judge:error"],
                    "catalogue_id": None, "judge": "error"}
            continue
        parsed = parse_judge_reply(reply, list(range(1, len(chunk) + 1)),
                                   valid_ids)
        for i in range(len(chunk)):
            cid = parsed.get(i + 1, "UNKNOWN")
            if cid == "UNKNOWN" or (cid is not None and cid not in valid_ids):
                results[start + i] = {
                    "ok": False, "reasons": ["semantic_judge:unknown"],
                    "catalogue_id": None, "judge": "unknown"}
            elif cid is None:
                results[start + i] = {
                    "ok": True, "reasons": [], "catalogue_id": None,
                    "judge": "none"}
            else:
                results[start + i] = {
                    "ok": False, "reasons": [f"semantic_match:{cid}"],
                    "catalogue_id": cid, "judge": "matched"}
    return results


ADJ_RE = re.compile(r"^\s*(?:[-*]\s*)?(\d+)\s*[.)\]:]\s*(.*?)\s*$")


def build_adjudication_prompt(items) -> str:
    """items: list of {"scenario", "a", "b"} where a/b are decode lines."""
    parts = [
        "Adjudicate blind-decode disagreements for a Pokemon-like RPG. For "
        "each item, decide which decode line is better for the current "
        "situation: A, B, or AMBIGUOUS if both are plausibly correct or the "
        "context does not settle it.",
        "",
        dv.FIELD_RULES,
        "",
        "Answer with one line per item, in number order, nothing else:",
        "<number>. A|B|AMBIGUOUS",
        "",
    ]
    for i, item in enumerate(items, 1):
        parts += [
            f"=== ITEM {i} ===",
            dv.render(item["scenario"]),
            f"A (generator truth): {item['a']}",
            f"B (blind decode): {item['b']}",
            "",
        ]
    return "\n".join(parts)


def parse_adjudication_batch(reply: str, n_expected: int):
    """Parse '<n>. A|B|AMBIGUOUS' lines -> list length n of decision|None."""
    out = [None] * n_expected
    for raw in str(reply or "").splitlines():
        m = ADJ_RE.match(raw)
        if not m:
            continue
        idx = int(m.group(1))
        if not (1 <= idx <= n_expected) or out[idx - 1] is not None:
            continue
        body = m.group(2).strip().strip("`*_ .\"").upper()
        token = re.match(r"[A-Z]+", body)
        word = token.group(0) if token else ""
        if word in ("A", "B"):
            out[idx - 1] = word
        elif word in ("AMBIGUOUS", "AMBIG", "BOTH"):
            out[idx - 1] = "AMBIGUOUS"
        elif word in ("UNCLEAR", "NEITHER", "NONE", "UNKNOWN"):
            out[idx - 1] = "AMBIGUOUS"
    return out


def apply_adjudication(scenario, decision, parsed_b):
    """Apply an adjudication decision. Returns (scenario_or_None, reasons).

    A: keep original truth. B: replace truth with blind decode only if it
    passes the consistency/validate gate. AMBIGUOUS/None: drop.
    """
    if decision == "A":
        return scenario, []
    if decision == "B":
        if not parsed_b:
            return None, ["adjudication_B_unparsed"]
        new_sc = copy.deepcopy(scenario)
        new_sc["truth"] = {
            "goal": parsed_b.get("goal") or "-",
            "need": parsed_b.get("need") or "-",
            "verb": parsed_b.get("verb") or "none",
            "object": parsed_b.get("object") or "-",
            "from": parsed_b.get("from") or "-",
            "closes": parsed_b.get("closes") or "-",
        }
        new_sc["accept"] = {"verbs": [], "objects": [], "needs": [],
                            "closes": []}
        if new_sc["truth"]["verb"] == "none":
            for key in ("goal", "need", "object", "from", "closes"):
                new_sc["truth"][key] = "-"
        gate = consistency_failures(new_sc)
        if gate:
            return None, [f"adjudication_B_invalid:{r}" for r in gate]
        return new_sc, []
    return None, ["adjudication_ambiguous"]


def process_batch(batch_index: int, logged: LoggedSubQ, raw_client: SubqClient,
                  out_paths: dict, lock: threading.Lock,
                  heldout_hashes: set[str],
                  none_per_batch: int = NONE_PER_BATCH,
                  seed_offset: int = 0,
                  kind_override: list[int] | None = None):
    slots, primary, secondary = batch_slots(batch_index, none_per_batch)
    if kind_override:
        for s, k in zip(slots, kind_override):
            s["kind"] = int(k)
    # 1. generation call
    gen_prompt = build_generation_prompt(batch_index, slots, none_per_batch,
                                         seed_offset=seed_offset)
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
    by_slot = {}
    out_by_slot = {}
    for i, sc in enumerate(normalized):
        if sc is None:
            outcomes.append({
                "slot": i + 1, "id": f"db-{batch_index:04d}-{i + 1:02d}",
                "kind": slots[i]["kind"], "slot_none": slots[i]["none"],
                "stage": "parse", "generated": False, "accepted": False,
                "reason": "broken_item"})
            continue
        by_slot[i] = sc
        outcome = {
            "slot": i + 1, "id": sc["id"], "kind": sc["kind"],
            "slot_none": slots[i]["none"], "none": sc["truth"]["verb"] == "none",
            "verb": sc["truth"]["verb"], "generated": True,
            "accepted": False,
        }
        out_by_slot[i] = outcome
        outcomes.append(outcome)

    def reject(i, sc, stage, reasons, extra=None):
        outcome = out_by_slot[i]
        outcome["stage"] = stage
        outcome["accepted"] = False
        outcome["reasons"] = reasons
        row = {"id": sc["id"], "kind": sc["kind"], "batch": batch_index,
               "stage": stage, "reasons": reasons, "scenario": sc}
        if extra:
            row.update(extra)
        rejected_rows.append(row)

    # 2. consistency: existing code checks + decode_v2.validate (unchanged)
    consistent = []
    for i in sorted(by_slot):
        sc = by_slot[i]
        outcome = out_by_slot[i]
        reasons = consistency_failures(sc)
        outcome["consistency_ok"] = not reasons
        if reasons:
            reject(i, sc, "consistency", reasons)
        else:
            consistent.append((i, sc))
            outcome["stage"] = "consistent"

    # 3. cheap leak check() on all clue texts (no model call)
    per, detail = leak_check_batch([sc for _, sc in consistent])
    leak_pass = []
    for pos, (i, sc) in enumerate(consistent):
        outcome = out_by_slot[i]
        reasons = per.get(pos, [])
        outcome["leak_ok"] = not reasons
        if reasons:
            reject(i, sc, "leak", reasons,
                   {"leak_detail": detail.get(pos, [])})
        else:
            leak_pass.append((i, sc))
            outcome["stage"] = "leak_ok"

    # 4. eval held-out guard on normalised clue hashes
    guarded = []
    for i, sc in leak_pass:
        outcome = out_by_slot[i]
        hits = []
        for clue in sc["context"].get("clues") or []:
            h = clue_hash(clue["text"])
            if h in heldout_hashes:
                hits.append(f"heldout_hash:{clue.get('id')}:{h[:12]}")
        outcome["guard_ok"] = not hits
        if hits:
            reject(i, sc, "guard", hits)
        else:
            guarded.append((i, sc))
            outcome["stage"] = "guard_ok"

    # 5. blind decode: one call for the kept scenarios of this batch
    candidates = []   # (slot_index, scenario, source)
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
        disagreements = []
        for pos, (i, sc) in enumerate(guarded):
            outcome = out_by_slot[i]
            parsed = parsed_list[pos]
            line = blind_reply_line(parsed) if parsed else ""
            score = dv.score(sc, line) if parsed else {
                "parsed": False, "correct": False}
            outcome["blind_attempted"] = True
            outcome["blind_correct"] = bool(score.get("correct"))
            outcome["blind_score"] = score
            outcome["blind_parsed"] = parsed is not None
            if blind_error:
                outcome["blind_error"] = blind_error
            if outcome["blind_correct"]:
                outcome["stage"] = "blind_agree"
                outcome["accepted_via"] = "agreement"
                candidates.append((i, sc, "agreement"))
            elif parsed:
                outcome["stage"] = "blind_disagree"
                outcome["blind_reply"] = line
                disagreements.append((i, sc, parsed, line))
            else:
                reject(i, sc, "blind", ["blind_unparsed"],
                       {"blind_reply": blind_reply[:1000]})

        # 5b. adjudication of blind disagreements (one call per <=25)
        if disagreements:
            adjudicated = []
            for start in range(0, len(disagreements),
                               ADJUDICATION_BATCH_SIZE):
                chunk = disagreements[start:start + ADJUDICATION_BATCH_SIZE]
                items = [{
                    "scenario": sc,
                    "a": dv.truth_line(sc["truth"]),
                    "b": line,
                } for _i, sc, _parsed, line in chunk]
                prompt = build_adjudication_prompt(items)
                reply = ""
                adj_error = None
                try:
                    rec = logged.reply(prompt, role="adjudication",
                                       batch=batch_index, n_items=len(chunk))
                    reply = (rec.get("text") if isinstance(rec, dict)
                             else str(rec)) or ""
                except Exception as exc:  # noqa: BLE001
                    adj_error = f"{type(exc).__name__}: {exc}"
                decisions = (parse_adjudication_batch(reply, len(chunk))
                             if not adj_error else [None] * len(chunk))
                for (i, sc, parsed, line), decision in zip(chunk, decisions):
                    outcome = out_by_slot[i]
                    outcome["adjudication_attempted"] = True
                    outcome["adjudication_decision"] = decision
                    if decision is None:
                        reject(i, sc, "adjudication",
                               ["adjudication_unparsed"],
                               {"blind_reply": line, "blind_score":
                                outcome.get("blind_score")})
                        continue
                    if decision == "AMBIGUOUS":
                        reject(i, sc, "adjudication",
                               ["adjudication_ambiguous"],
                               {"blind_reply": line, "blind_score":
                                outcome.get("blind_score")})
                        continue
                    new_sc, problems = apply_adjudication(sc, decision, parsed)
                    if problems:
                        reject(i, sc, "adjudication", problems,
                               {"blind_reply": line, "blind_score":
                                outcome.get("blind_score")})
                        continue
                    if decision == "A":
                        outcome["stage"] = "adjudicated_A"
                        outcome["accepted_via"] = "adjudication_A"
                        adjudicated.append((i, new_sc, "adjudication_A"))
                    else:
                        by_slot[i] = new_sc
                        outcome["fixed_truth"] = new_sc["truth"]
                        outcome["stage"] = "adjudicated_B"
                        outcome["accepted_via"] = "fixed_B"
                        adjudicated.append((i, new_sc, "fixed_B"))
            candidates.extend(adjudicated)

    # 5c. semantic leak judge ONLY on rows that would be accepted
    accepted = []
    if candidates:
        sem = semantic_leak_check([sc for _i, sc, _via in candidates],
                                  logged, batch_index)
        for pos, (i, sc, via) in enumerate(candidates):
            outcome = out_by_slot[i]
            res = sem[pos]
            outcome["semantic_leak_ok"] = bool(res.get("ok"))
            outcome["accepted_via"] = via
            if res.get("ok"):
                outcome["stage"] = "accepted"
                outcome["accepted"] = True
                accepted.append(sc)
            else:
                reject(i, sc, "semantic_leak", res.get("reasons") or [],
                       {"catalogue_id": res.get("catalogue_id"),
                        "judge": res.get("judge"),
                        "blind_reply": outcome.get("blind_reply"),
                        "blind_score": outcome.get("blind_score")})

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
        accepted_via = Counter(o.get("accepted_via") for o in outcomes
                               if o.get("accepted"))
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
                "adjudication_attempted": sum(
                    1 for o in outcomes if o.get("adjudication_attempted")),
                "adjudication_ambiguous": sum(
                    1 for o in outcomes
                    if o.get("adjudication_decision") == "AMBIGUOUS"),
                "semantic_leak_ok": sum(
                    1 for o in outcomes if o.get("semantic_leak_ok")),
                "accepted": len(accepted_rows),
                "accepted_by_agreement": int(
                    accepted_via.get("agreement", 0)),
                "accepted_by_adjudication_A": int(
                    accepted_via.get("adjudication_A", 0)),
                "accepted_fixed_B": int(accepted_via.get("fixed_B", 0)),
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


GENERIC_ROLE_WORDS = {
    "nurse", "clerk", "sign", "note", "ranger", "gatekeeper", "spectator",
    "bystander", "guard", "gate", "youngster", "jogger", "peddler", "trekker",
    "hiker", "tutor", "warden", "scientist", "shopkeeper", "shop", "mart",
    "attendant", "receptionist", "worker", "old", "man", "woman", "kid",
    "boy", "girl", "fisher", "sailor", "helper", "villager", "farmer",
    "trainer", "leader", "gym", "rival", "contest", "pc", "system", "mom",
    "dad", "professor", "teacher", "captain", "cook", "baker", "merchant",
    "post", "postmaster", "scout", "guide", "elder", "brother", "sister",
    "friend", "stranger", "voice", "announcer", "doctor", "technician",
    "mechanic", "no", "speaker",
}
GENERIC_SPEAKERS = {
    "sign", "note", "nurse", "clerk", "contest clerk", "mart clerk",
    "gate guard", "shop clerk", "no speaker", "pc", "pc system", "ranger",
}


@functools.lru_cache(maxsize=None)
def _allowed_mechanics_norm() -> frozenset[str]:
    path = ROOT / "states/corpus/allowed_mechanics.json"
    out = set()
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            vals = []
            if isinstance(data, dict):
                for v in data.values():
                    if isinstance(v, list):
                        vals.extend(v)
            elif isinstance(data, list):
                vals = data
            for v in vals:
                n = dv.norm(str(v))
                if n:
                    out.add(n)
        except Exception:
            pass
    return frozenset(out)


def name_frequency_stats(rows, seed_offset: int = 0) -> dict:
    """Per-category name frequencies over accepted rows (rows sharing a name).
    Categories: species (party/wild pool names), person (pool people and
    non-role speakers), place (context.place), key_item (pool key items and
    non-mechanics Bag items).  Flags any name in more than 5% of rows."""
    allowed = _allowed_mechanics_norm()
    cats = {k: Counter() for k in ("species", "person", "place", "key_item")}
    off_pool = Counter()
    n_rows = len(rows)
    for row in rows:
        ctx = row.get("context") or {}
        m = re.match(r"db-(\d+)-", str(row.get("id") or ""))
        batch = int(m.group(1)) if m else 0
        pools = name_pools(batch, seed_offset)
        rnorm = dv.norm(dv.render(row)) if ctx else ""
        party_species = set()
        for line in ctx.get("party") or []:
            parts = str(line).split()
            if parts:
                tok = dv.norm(parts[0])
                if tok and tok != "none":
                    party_species.add(tok)
        species_norm = {dv.norm(x) for x in
                        pools["starter_species"] + pools["wild_species"]}
        sset = set(party_species)
        for nm in pools["starter_species"] + pools["wild_species"]:
            if _phrase_in(nm, rnorm):
                sset.add(dv.norm(nm))
        for tok in party_species:
            if tok not in species_norm:
                off_pool["species"] += 1
        for nm in sset:
            cats["species"][nm] += 1

        pset = set()
        for nm in pools["people"]:
            if _phrase_in(nm, rnorm):
                pset.add(dv.norm(nm))
        for clue in ctx.get("clues") or []:
            sp = clue.get("speaker")
            if not sp:
                continue
            spn = dv.norm(str(sp))
            if not spn or spn in GENERIC_SPEAKERS:
                continue
            if all(w in GENERIC_ROLE_WORDS for w in spn.split()):
                continue
            pset.add(spn)
        for nm in pset:
            cats["person"][nm] += 1

        place_n = dv.norm(str(ctx.get("place") or ""))
        if place_n:
            cats["place"][place_n] += 1
            place_pools = {dv.norm(x) for x in pools["places"]}
            if not any(_phrase_in(pn, place_n) for pn in place_pools):
                off_pool["place"] += 1

        kset = set()
        key_norm = {dv.norm(x) for x in pools["key_items"]}
        for nm in pools["key_items"]:
            if _phrase_in(nm, rnorm):
                kset.add(dv.norm(nm))
        for b in ctx.get("bag") or []:
            item = re.sub(r"\s*x\d+$", "", str(b)).strip()
            item_n = dv.norm(item)
            if (item_n and item_n not in allowed
                    and not item_n.startswith(("tm ", "hm "))
                    and item_n not in key_norm):
                kset.add(item_n)
                off_pool["key_item"] += 1
        for nm in kset:
            cats["key_item"][nm] += 1

    summary = {"n_rows": n_rows, "threshold": 0.05,
               "seed_offset": seed_offset, "categories": {},
               "off_pool_entries": dict(off_pool)}
    violations = {}
    for cat, counter in cats.items():
        top = []
        viol = []
        for nm, n in counter.most_common():
            share = round(n / n_rows, 4) if n_rows else 0.0
            entry = {"name": nm, "rows": n, "share": share}
            if len(top) < 8:
                top.append(entry)
            if n_rows and n / n_rows > 0.05:
                viol.append(entry)
        max_entry = (top[0] if top else
                     {"name": None, "rows": 0, "share": 0.0})
        summary["categories"][cat] = {
            "distinct": len(counter),
            "max_name": max_entry["name"],
            "max_rows": max_entry["rows"],
            "max_share": max_entry["share"],
            "violations": viol,
            "top": top,
        }
        violations[cat] = viol
    summary["violations"] = violations
    summary["ok"] = not any(violations.values())
    summary["pool_sizes"] = dict(NAME_POOL_SIZES)
    return summary


def compute_stats(out_dir: Path, seed_offset: int = 0):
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
            if o.get("adjudication_attempted"):
                overall["adjudication_attempted"] += 1
                kc["adjudication_attempted"] += 1
            decision = o.get("adjudication_decision")
            if decision in ("A", "B", "AMBIGUOUS"):
                key = {"A": "adjudication_A", "B": "adjudication_B",
                       "AMBIGUOUS": "adjudication_ambiguous"}[decision]
                overall[key] += 1
                kc[key] += 1
            if o.get("stage") == "adjudication":
                for r in o.get("reasons") or []:
                    rejects_by_reason[r] += 1
            if o.get("stage") == "blind":
                for r in o.get("reasons") or []:
                    rejects_by_reason[f"blind:{r}"] += 1
            if o.get("stage") == "semantic_leak":
                for r in o.get("reasons") or []:
                    rejects_by_reason[f"semantic_leak:{r}"] += 1
            if o.get("accepted"):
                overall["accepted"] += 1
                kc["accepted"] += 1
                via = o.get("accepted_via")
                if via == "agreement":
                    overall["accepted_agreement"] += 1
                    kc["accepted_agreement"] += 1
                elif via == "adjudication_A":
                    overall["accepted_adjudication_A"] += 1
                    kc["accepted_adjudication_A"] += 1
                elif via == "fixed_B":
                    overall["accepted_fixed_B"] += 1
                    kc["accepted_fixed_B"] += 1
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
    validate_failures = sum(len(dv.validate(r)) for r in rows)
    hard_keep = {}
    for k in (42, 28, 37, 24):
        kc = by_kind.get(k) or {}
        gen = int(kc.get("generated", 0))
        acc = int(kc.get("accepted", 0))
        hard_keep[str(k)] = {
            "generated": gen, "accepted": acc,
            "keep_rate": round(acc / gen, 3) if gen else None}
    ba_total = int(overall.get("blind_attempted", 0))
    bc_total = int(overall.get("blind_correct", 0))
    stats = {
        "batches_completed": len(batches),
        "funnel": dict(overall),
        "by_kind": {k: dict(v) for k, v in sorted(by_kind.items())},
        "rejects_by_reason": dict(rejects_by_reason),
        "accepted_rows": accepted_n,
        "accepted_none": sum(1 for r in rows if r["truth"]["verb"] == "none"),
        "raw_blind_agreement": round(bc_total / ba_total, 4) if ba_total else None,
        "validate_failures_accepted": validate_failures,
        "hard_kinds_keep": hard_keep,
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
        "seed_offset": seed_offset,
        "name_frequencies": name_frequency_stats(rows, seed_offset),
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
    ba = int(f.get("blind_attempted", 0))
    bc = int(f.get("blind_correct", 0))
    seq = [("generated", "generated"),
           ("consistency pass (code + validate)", "consistency_ok"),
           ("cheap leak check pass", "leak_ok"),
           ("guard pass", "guard_ok"),
           ("blind attempted", "blind_attempted"),
           ("raw blind agreement", "blind_correct"),
           ("adjudicated disagreements", "adjudication_attempted"),
           ("kept by agreement", "accepted_agreement"),
           ("kept by adjudication (A)", "accepted_adjudication_A"),
           ("fixed truth (B)", "accepted_fixed_B"),
           ("dropped ambiguous", "adjudication_ambiguous"),
           ("semantic leak pass / accepted", "accepted")]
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
    lines.append("## Targets")
    lines.append("")
    lines.append(f"- validate failures among accepted rows: "
                 f"{stats.get('validate_failures_accepted', 0)} (target 0)")
    agr = stats.get("raw_blind_agreement")
    lines.append(f"- raw blind agreement: {bc}/{ba} = "
                 f"{(agr * 100) if agr is not None else 0:.1f}% (target >=75%)")
    for k, hk in (stats.get("hard_kinds_keep") or {}).items():
        rate = hk.get("keep_rate")
        lines.append(f"- hard kind {k} keep after adjudication: "
                     f"{hk.get('accepted')}/{hk.get('generated')} = "
                     f"{(rate * 100) if rate is not None else 0:.1f}% "
                     f"(target >=50%)")
    lines.append(f"- est tokens per accepted row: "
                 f"{stats.get('est_tokens_per_accepted')} (target <1000)")
    lines.append("")

    nf = stats.get("name_frequencies") or {}
    lines.append("## Name variety (fresh pools per batch; threshold <=5% of "
                 "accepted rows per name)")
    lines.append("")
    if nf:
        lines.append(
            f"- seed_offset: {nf.get('seed_offset')}; pool sizes: "
            + ", ".join(f"{k}={v}" for k, v in
                        (nf.get("pool_sizes") or {}).items())
            + f"; rows checked: {nf.get('n_rows')}; all <=5%: "
            + ("YES" if nf.get("ok") else "NO"))
        off = nf.get("off_pool_entries") or {}
        if off:
            lines.append("- off-pool entries (model used names not in this "
                         "batch's pools): " + ", ".join(
                             f"{k}={v}" for k, v in sorted(off.items())))
        lines.append("")
        lines.append("| category | distinct | max rows | max share | "
                     ">5% violations | top names (rows, share) |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for cat in ("species", "person", "place", "key_item"):
            c = (nf.get("categories") or {}).get(cat) or {}
            top = ", ".join(
                f"{e['name']} ({e['rows']}, {e['share'] * 100:.1f}%)"
                for e in (c.get("top") or [])[:5]) or "-"
            viol = c.get("violations") or []
            viol_s = ("none" if not viol else ", ".join(
                f"{e['name']}({e['rows']})" for e in viol[:10]))
            lines.append(
                f"| {cat} | {c.get('distinct', 0)} | {c.get('max_rows', 0)} | "
                f"{(c.get('max_share') or 0) * 100:.1f}% | {viol_s} | {top} |")
        lines.append("")
    else:
        lines.append("- no name frequency data")
        lines.append("")

    lines.append("## Per-kind funnel, blind agreement and adjudication")
    lines.append("")
    header = ("| kind | category | gen | consist | leak | guard | blind | "
              "blind ok | agree % | agree kept | adj A kept | fixed B | "
              "ambig dropped | accepted |")
    lines.append(header)
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
                 "---:|---:|---:|")
    for kind in ALLOWED_KINDS:
        k = stats["by_kind"].get(str(kind)) or stats["by_kind"].get(kind, {})
        k = k if isinstance(k, dict) else {}
        kba = int(k.get("blind_attempted", 0))
        kbc = int(k.get("blind_correct", 0))
        rate = f"{(kbc / kba * 100):.0f}" if kba else "-"
        lines.append(
            f"| {kind} | {kind_description(kind)} | "
            f"{int(k.get('generated', 0))} | "
            f"{int(k.get('consistency_ok', 0))} | "
            f"{int(k.get('leak_ok', 0))} | "
            f"{int(k.get('guard_ok', 0))} | {kba} | {kbc} | {rate} | "
            f"{int(k.get('accepted_agreement', 0))} | "
            f"{int(k.get('accepted_adjudication_A', 0))} | "
            f"{int(k.get('accepted_fixed_B', 0))} | "
            f"{int(k.get('adjudication_ambiguous', 0))} | "
            f"{int(k.get('accepted', 0))} |")
    lines.append(
        f"| all | all kinds | {int(f.get('generated', 0))} | "
        f"{int(f.get('consistency_ok', 0))} | {int(f.get('leak_ok', 0))} | "
        f"{int(f.get('guard_ok', 0))} | {ba} | {bc} | "
        f"{(bc / ba * 100) if ba else 0:.1f} | "
        f"{int(f.get('accepted_agreement', 0))} | "
        f"{int(f.get('accepted_adjudication_A', 0))} | "
        f"{int(f.get('accepted_fixed_B', 0))} | "
        f"{int(f.get('adjudication_ambiguous', 0))} | {accepted_n} |")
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
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="name-pool seed offset; fresh pools per run")
    ap.add_argument("--rebalance-kinds", action="store_true",
                    help="on resume, steer new slots toward kinds below "
                         "their equal-share cap (default: cycle all kinds)")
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
        stats = compute_stats(out_dir, args.seed_offset)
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
    scheduled = set(done)

    def take_batch():
        """Resume exactly: first re-run any unfinished batch indices below the
        highest completed one, then continue with fresh indices."""
        nonlocal next_batch
        for b in range(max_batch_seen + 1):
            if b not in scheduled:
                scheduled.add(b)
                return b
        while next_batch < args.max_batches:
            b = next_batch
            next_batch += 1
            if b not in scheduled:
                scheduled.add(b)
                return b
        return None

    kind_queue = None
    if args.rebalance_kinds:
        existing = Counter()
        for row in load_jsonl(out_paths["rows"]):
            if isinstance(row.get("kind"), int):
                existing[row["kind"]] += 1
        base, rem = divmod(args.target, len(ALLOWED_KINDS))
        ordered = sorted(ALLOWED_KINDS, key=lambda k: (existing.get(k, 0), k))
        caps = {k: base + (1 if i < rem else 0)
                for i, k in enumerate(ordered)}
        kind_queue = []
        for k in ALLOWED_KINDS:
            deficit = max(0, caps[k] - existing.get(k, 0))
            if deficit:
                kind_queue.extend([k] * max(0, math.ceil(deficit * 3)))
        random.Random(int(args.seed_offset) * 1000003 + 17).shuffle(kind_queue)
        print(f"rebalance kinds: caps min/max={min(caps.values())}/"
              f"{max(caps.values())}, scheduled_slots={len(kind_queue)}, "
              f"deficits_sum="
              f"{sum(max(0, caps[k] - existing.get(k, 0)) for k in ALLOWED_KINDS)}",
              flush=True)

    try:
        try:
            import fcntl
            fcntl.flock(os.open(out_paths["calls"], os.O_CREAT | os.O_RDWR),
                         fcntl.LOCK_EX | fcntl.LOCK_NB)
        except Exception:
            pass
        pending = {}
        with cf.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            while accepted < args.target:
                # Keep enough batches in flight for the remaining target
                # without overshooting wildly (assuming ~16 accepts/batch).
                remaining = args.target - accepted
                want = max(1, math.ceil(remaining / 16))
                inflight_limit = min(args.workers, want)
                while len(pending) < inflight_limit:
                    b = take_batch()
                    if b is None:
                        break
                    kind_override = None
                    if kind_queue is not None:
                        kind_override = []
                        for slot_i in range(BATCH_SIZE):
                            if kind_queue:
                                kind_override.append(kind_queue.pop())
                            else:
                                kind_override.append(
                                    ALLOWED_KINDS[(b * BATCH_SIZE + slot_i)
                                                  % len(ALLOWED_KINDS)])
                    fut = pool.submit(
                        process_batch, b, logged, raw_client, out_paths,
                        lock, heldout_hashes, args.none_per_batch,
                        args.seed_offset, kind_override)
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
    stats = compute_stats(out_dir, args.seed_offset)
    report = render_report(stats, guard_status)
    (out_dir / "report.txt").write_text(report, encoding="utf-8")
    (out_dir / "report.json").write_text(
        json.dumps({"stats": stats, "guard_status": guard_status},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
