"""Leak filter for invented Pokemon-like quest scenarios.

Catches accidental reproduction of real FireRed / Emerald plots, people and
places.  Three independent checks, any of which rejects:

  (a) any real person / place / key-item / badge / team name from
      states/corpus/real_names.json as a whole word (case- and accent-
      insensitive, punctuation-insensitive);
  (b) word 5-gram overlap with any extracted in-game string from
      states/corpus/game_text.jsonl, as a fraction of the scenario's unique
      5-grams, above THRESHOLD;
  (c) hand-written plot-signature keyword co-occurrence rules.

General mechanics names (POKé BALL, POTION, species, moves, types, HM names
CUT/SURF, POKéMON CENTER, MART, GYM) are allowed and live in
states/corpus/allowed_mechanics.json; they are deliberately absent from
real_names.json.

Calibration of THRESHOLD (2026-12-21)
-------------------------------------
Corpus: 11,829 extracted strings (FireRed 4,417; Emerald 7,412).

  (i)  300 uniformly sampled corpus strings (seed 42): 300/300 rejected at
       THRESHOLD=0.4.  Every English corpus string overlaps itself at 1.0;
       the only strings not rejected are 6 pure-punctuation strings.
  (ii) Synthetic eval scenarios (60 template + 150 reworded = 210):
       210/210 accepted at THRESHOLD=0.4.  Maximum 5-gram overlap is 0.25
       (one reworded scenario echoes "Can I get you to take it to him?").
       The next-highest are 0.20 (three template scenarios echoing "Would you
       like to have" / "POKéMON"?), all others <= 0.12.

Threshold sweep: 0.25 rejects all 300 real strings but passes only 209/210
synthetic (99.5%); 0.30 through 0.50 reject 300/300 real and pass 210/210
synthetic.  0.4 is chosen: safely above the 0.25 synthetic maximum and far
below the 1.0 exact-overlap value of real lines.  Name and plot-signature
checks reject 0/210 synthetic scenarios at this corpus version.
"""
import json
import os
import re
import unicodedata

_ROWS = None
_NAME_INDEX = None
_GRAM_INDEX = None
_EXACT_INDEX = None
_NAME_CACHE = {}

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CORPUS_DIR = os.path.join(ROOT, "states", "corpus")
CORPUS_PATH = os.path.join(CORPUS_DIR, "game_text.jsonl")
NAMES_PATH = os.path.join(CORPUS_DIR, "real_names.json")

NGRAM = 5
THRESHOLD = 0.4  # calibrated in the module docstring

# ------------------------------------------------------------------ plot signatures
# Each rule is (name, [group, ...]); every group must match at least one phrase.
PLOT_RULES = [
    ("parcel_for_professor", [
        ["professor", "prof", "researcher", "scientist"],
        ["parcel", "package", "order", "delivery", "wrapped box", "sealed box"],
        ["shop", "store", "mart", "clerk", "counter", "cashier"],
    ]),
    ("old_man_blocks_road_until_coffee", [
        ["old man", "elder", "elderly man", "old gentleman", "old timer"],
        ["coffee", "tea", "drink", "caffeine", "thirsty"],
        ["road", "path", "route", "bridge", "gate", "block", "blocking",
         "blocks", "blocked", "asleep", "sleeping", "won't let"],
    ]),
    ("sleeping_snorlax_blocks_route", [
        ["snorlax"],
        ["sleep", "sleeping", "asleep"],
        ["block", "blocking", "blocks", "blocked", "road", "route", "path",
         "bridge", "lies", "lying"],
    ]),
    ("ghost_needs_silph_scope", [
        ["ghost", "ghosts", "ghostly", "spirit", "apparition", "specter"],
        ["silph scope", "scope", "special lens", "lens", "visor"],
        ["tower", "see", "reveal", "identify", "need", "needs", "without",
         "cannot", "can't", "only"],
    ]),
    ("ship_ticket_for_cruise", [
        ["ticket", "pass", "boarding pass", "voucher"],
        ["ship", "cruise", "ferry", "liner", "boat", "vessel"],
    ]),
    ("fossil_revived_in_lab", [
        ["fossil", "amber", "prehistoric"],
        ["revive", "revived", "reviving", "resurrect", "resurrected", "restore",
         "bring back", "clone", "cloned"],
        ["lab", "laboratory", "scientist", "researcher", "machine"],
    ]),
    ("devon_goods_stolen", [
        ["devon"],
        ["goods", "stolen", "stole", "rob", "robbed", "thief", "thieves",
         "steal", "package", "parcel", "parts", "shipment"],
    ]),
]

_APOSTROPHE_RE = re.compile(r"['’`]")
_NON_ALNUM_RE = re.compile(r"[\W_]+", re.UNICODE)


def norm_tokens(text):
    """Lowercase, strip accents, drop apostrophes, split on punctuation."""
    if not text:
        return []
    s = unicodedata.normalize("NFKD", str(text))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = _APOSTROPHE_RE.sub("", s)
    s = _NON_ALNUM_RE.sub(" ", s)
    return [t for t in s.split() if t]


def _ngrams(tokens, n=NGRAM):
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def _load():
    global _ROWS, _NAME_INDEX, _GRAM_INDEX, _EXACT_INDEX
    if _ROWS is not None:
        return
    rows = []
    gram_index = {}
    exact_index = {}
    with open(CORPUS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            toks = norm_tokens(r["text"])
            if not toks:
                continue
            idx = len(rows)
            rows.append(r)
            tup = tuple(toks)
            if tup not in exact_index:
                exact_index[tup] = idx
            grams = _ngrams(toks)
            for g in grams:
                if g not in gram_index:
                    gram_index[g] = idx

    names = json.load(open(NAMES_PATH, encoding="utf-8"))
    name_index = {}
    for category, values in names.items():
        for original in values:
            toks = tuple(norm_tokens(original))
            if not toks:
                continue
            key = (category, original)
            name_index.setdefault(toks[0], []).append((toks, key))
    # longest names first so the most specific reason is reported
    for k in name_index:
        name_index[k].sort(key=lambda x: -len(x[0]))

    _ROWS = rows
    _GRAM_INDEX = gram_index
    _EXACT_INDEX = exact_index
    _NAME_INDEX = name_index


def _check_names(tokens):
    hits = []
    seen = set()
    n = len(tokens)
    for i, tok in enumerate(tokens):
        candidates = _NAME_INDEX.get(tok)
        if not candidates:
            continue
        for name_toks, key in candidates:
            ln = len(name_toks)
            if i + ln > n:
                continue
            if tuple(tokens[i:i + ln]) == name_toks:
                if key not in seen:
                    seen.add(key)
                    hits.append(key)
    return hits


def _check_plots(tokens):
    padded = " " + " ".join(tokens) + " "
    matched = []
    for name, groups in PLOT_RULES:
        ok = True
        for group in groups:
            if not any((" " + " ".join(norm_tokens(alt)) + " ") in padded for alt in group):
                ok = False
                break
        if ok:
            matched.append(name)
    return matched


def check(text: str) -> dict:
    """Return {"ok", "reasons", "max_overlap", "closest"} for a scenario text."""
    _load()
    tokens = norm_tokens(text)
    reasons = []

    # (a) real names
    for category, original in _check_names(tokens):
        reasons.append(f"real_name:{category}:{original}")

    # (b) 5-gram overlap.  Strings shorter than 5 words have no 5-grams, so
    # an exact normalised match against a corpus string counts as overlap 1.0.
    grams = _ngrams(tokens)
    max_overlap = 0.0
    closest = None
    if grams:
        counts = {}
        matched = 0
        for g in grams:
            idx = _GRAM_INDEX.get(g)
            if idx is not None:
                matched += 1
                counts[idx] = counts.get(idx, 0) + 1
        if counts:
            best_idx, _ = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))
            max_overlap = matched / len(grams)
            r = _ROWS[best_idx]
            closest = {"game": r["game"], "label": r["label"], "text": r["text"]}
    elif tokens and tuple(tokens) in _EXACT_INDEX:
        max_overlap = 1.0
        r = _ROWS[_EXACT_INDEX[tuple(tokens)]]
        closest = {"game": r["game"], "label": r["label"], "text": r["text"]}
    if max_overlap >= THRESHOLD:
        reasons.append(f"ngram_overlap:{max_overlap:.3f}>={THRESHOLD}")

    # (c) plot signatures
    for sig in _check_plots(tokens):
        reasons.append(f"plot_signature:{sig}")

    return {
        "ok": not reasons,
        "reasons": reasons,
        "max_overlap": max_overlap,
        "closest": closest,
    }
