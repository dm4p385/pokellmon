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

`check_full` adds a semantic judge after these three: only scenarios that pass
`check()` are sent to SubQ in batches of up to 25 against
states/corpus/plot_catalogue.jsonl (120 abstract plot beats, 66 FireRed + 54
Emerald, each citing corpus labels). The judge prompt includes the full
catalogue once per batch and asks for `<n>. <catalogue id or NONE>`; missing
lines are re-asked alone once, and unresolved lines are rejected as unknown.
Generic RPG mechanics and generic badge gates stay ALLOWED (NONE) per
docs/decode-v2.md; only plots matching a specific catalogue beat are rejected.

Semantic calibration (2026-12-21, states/corpus/leak_calibration.jsonl:
60 paraphrased real plots spanning 30 FireRed + 30 Emerald beats, 60
original scenarios, 30 hard negatives; all 150 pass cheap check()):
  paraphrase recall 60/60 (100.0%, and 60/60 exact catalogue id);
  original false rejects 0/60 (0.0%);
  hard-negative false rejects 0/30 (0.0%, including badge gates, generic
  shops, heals, trainer battles, tolls and locked doors);
  ~4,586 prompt tokens per 25 scenarios (chars/4; 27,516 total over 6
  batches) and 915.7 s per 25 on a cold uncached run (219.8 s wall total,
  6 SubQ calls, no re-asks needed).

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

# ------------------------------------------------------------------ semantic judge
# Paraphrased real plots pass the cheap checks above, so scenarios that pass
# those are also sent to a small LLM judge against a plot-beat catalogue.
CATALOGUE_PATH = os.path.join(CORPUS_DIR, "plot_catalogue.jsonl")
JUDGE_MODEL = {"providerID": "opencode-go", "id": "subq-savant-1.4-free"}
JUDGE_BATCH_SIZE = 25
JUDGE_CACHE_DIR = os.path.join(CORPUS_DIR, "subq_leak_judge_cache")

_CATALOGUE = None
_CATALOGUE_IDS = None


def load_catalogue(path=CATALOGUE_PATH):
    """Return [(id, game, abstract, labels), ...] from the plot catalogue."""
    global _CATALOGUE, _CATALOGUE_IDS
    if _CATALOGUE is not None and path == CATALOGUE_PATH:
        return _CATALOGUE
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                rows.append((r["id"], r["game"], r["abstract"], r.get("labels", [])))
    if path == CATALOGUE_PATH:
        _CATALOGUE = rows
        _CATALOGUE_IDS = {r[0] for r in rows}
    return rows


def _judge_prompt(texts, catalogue=None):
    catalogue = catalogue or load_catalogue()
    lines = [
        "You classify short Pokémon-like quest scenarios for plot leakage.",
        "The catalogue below lists specific quest/plot beats from two commercial games.",
        "A scenario is a LEAK if it describes the same specific plot beat as a catalogue entry,",
        "even when every person, place and item name is changed, the wording is different,",
        "or it is a paraphrase of the core events.",
        "",
        "Match only when the scenario clearly shares the entry's specific beat (same key",
        "actor roles, action and outcome). Do not match on a shared generic element alone.",
        "Generic RPG/Pokémon mechanics are NOT leaks: healing at a center, buying balls or",
        "potions, a trainer asking for a battle, catching or trading creatures, badge gates,",
        "tolls, locked doors, generic fetch tasks for invented items, and crossing routes.",
        "An invented gym leader or invented badge challenge is NONE. If a scenario matches",
        "an entry, output that entry's id; otherwise output NONE.",
        "",
        "CATALOGUE:",
    ]
    for cid, _game, abstract, _labels in catalogue:
        lines.append(f"{cid}: {abstract}")
    lines += ["", "SCENARIOS:"]
    for i, text in enumerate(texts, 1):
        clean = " ".join(str(text).split())
        lines.append(f"{i}. {clean}")
    lines += [
        "",
        "Answer with one line per scenario, in this exact format and nothing else:",
        "<number>. <catalogue id or NONE>",
        "Example:",
        "1. NONE",
        "2. fr_parcel_delivery",
    ]
    return "\n".join(lines)


_LINE_RE = re.compile(r"^\s*[>\-*]*\s*(\d+)\s*(?:\.|\)|:|\-)\s*(.*?)\s*$")
_ID_RE = re.compile(r"[A-Za-z0-9_]+")


def parse_judge_reply(reply, indices, valid_ids):
    """Parse '<n>. <id or NONE>' lines.

    Returns {scenario_index: catalogue_id_or_None}.  Missing, malformed or
    out-of-order lines simply do not set a key; the caller treats absent keys
    as unknown.  Lines are keyed by their stated number, so out-of-order
    replies parse correctly; duplicate numbers are ignored after the first.
    Unknown ids are mapped to None only if literally NONE/empty; a non-NONE
    unknown token is returned as-is so callers can decide.
    """
    out = {}
    for raw in str(reply or "").splitlines():
        m = _LINE_RE.match(raw)
        if not m:
            continue
        n = int(m.group(1))
        if n not in indices or n in out:
            continue
        rest = m.group(2).strip()
        # Strip markdown/code fences and trailing punctuation/quotes.
        rest = rest.strip("`*_\"' \t.")
        m2 = _ID_RE.match(rest)
        token = m2.group(0) if m2 else ""
        low = token.lower()
        if low in ("", "none", "null", "no", "n/a", "na"):
            out[n] = None
        elif low in valid_ids:
            out[n] = low
        elif token in valid_ids:
            out[n] = token
        else:
            out[n] = None
    return out


def _default_client():
    from pathlib import Path
    import sys
    spike = os.path.join(ROOT, "spike")
    if spike not in sys.path:
        sys.path.insert(0, spike)
    from subq_client import SubqClient
    return SubqClient(cache=Path(JUDGE_CACHE_DIR), model=JUDGE_MODEL)


def _ask_judge(texts, client):
    catalogue = load_catalogue()
    valid_ids = {r[0] for r in catalogue}
    prompt = _judge_prompt(texts, catalogue)
    record = client.reply(prompt)
    reply = record.get("text", "") if isinstance(record, dict) else str(record)
    indices = list(range(1, len(texts) + 1))
    parsed = parse_judge_reply(reply, indices, valid_ids)
    return parsed, prompt, reply, record


def judge_batch(texts: list[str], client=None) -> list[dict]:
    """Judge scenarios against the plot catalogue with SubQ.

    One call per batch of up to 25 scenarios (full catalogue included once per
    call).  Missing lines are treated as unknown and re-asked alone once; if
    still missing they stay unknown and reject conservatively.
    """
    if client is None:
        client = _default_client()
    catalogue = load_catalogue()
    valid_ids = {r[0] for r in catalogue}
    results = []
    for start in range(0, len(texts), JUDGE_BATCH_SIZE):
        chunk = texts[start:start + JUDGE_BATCH_SIZE]
        parsed, _prompt, _reply, _record = _ask_judge(chunk, client)
        remaining = [i for i in range(1, len(chunk) + 1) if i not in parsed]
        # Re-ask each missing scenario alone, once.
        for i in remaining:
            lone, _p, _r, _rec = _ask_judge([chunk[i - 1]], client)
            parsed[i] = lone.get(1, "UNKNOWN")
        for i, text in enumerate(chunk, 1):
            cid = parsed.get(i, "UNKNOWN")
            if cid == "UNKNOWN" or (cid is not None and cid not in valid_ids):
                results.append({
                    "ok": False,
                    "reasons": ["semantic_judge:unknown"],
                    "catalogue_id": None,
                    "judge": "unknown",
                })
            elif cid is None:
                results.append({
                    "ok": True,
                    "reasons": [],
                    "catalogue_id": None,
                    "judge": "none",
                })
            else:
                results.append({
                    "ok": False,
                    "reasons": [f"semantic_match:{cid}"],
                    "catalogue_id": cid,
                    "judge": "matched",
                })
    return results


def check_full(texts: list[str], client=None) -> list[dict]:
    """Cheap check() on every text; semantic judge only on those passing it."""
    cheap = [check(t) for t in texts]
    pass_idx = [i for i, r in enumerate(cheap) if r["ok"]]
    if pass_idx:
        judged = judge_batch([texts[i] for i in pass_idx], client=client)
        for i, j in zip(pass_idx, judged):
            cheap[i] = cheap[i] | {
                "ok": j["ok"],
                "reasons": list(cheap[i]["reasons"]) + j["reasons"],
                "catalogue_id": j["catalogue_id"],
                "judge": j["judge"],
                "max_overlap": cheap[i]["max_overlap"],
                "closest": cheap[i]["closest"],
            }
    for i, r in enumerate(cheap):
        r.setdefault("catalogue_id", None)
        r.setdefault("judge", "skipped_cheap_reject")
    return cheap
