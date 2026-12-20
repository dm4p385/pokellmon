"""Decode v2 contract: scenario schema, renderer, decode-line parser, scorer.

Shared by the decode bank (training rows), decode eval v2 and, later, the
planner rows and the GRPO reward. See docs/decode-v2.md.

A scenario is a dict:

    {"id": str, "kind": int,            # docs/decode-v2-inventory.md category
     "split": "seen" | "heldout" | "invented" | "firered" | "emerald",
     "context": {
         "place": str,                   # map name
         "party": [str],                 # e.g. "SPROUTLE Lv9 HP 7/27 PSN"
         "bag": [str],                   # e.g. "POKé BALL x3"
         "money": int | None,
         "badges": int,
         "open_quests": [{"id": "Q1", "goal": str, "need": str, "from": str}],
         "clues": [{"id": "C12", "where": str, "speaker": str, "text": str}],
         "checklist": [{"label": "N2", "kind": "person", "text": str}],
         "recent": [str]},              # recent tool results, newest last
     "truth": {"goal": str, "need": str, "verb": str, "object": str,
               "from": str, "closes": str},
     "accept": {"verbs": [str], "objects": [str], "needs": [str],
                "closes": [str]}}        # extra accepted answers (optional)

"-" means empty in truth and in decode lines. A scenario with nothing to do
has verb "none" and object "-".

FIELD_RULES (below) is the one definition of the fields; every prompt that
asks a model for a decode line (generator, blind check, eval, training rows)
includes it verbatim. validate() enforces the parts code can check.
"""
from __future__ import annotations

import re
import unicodedata

VERBS = ("go", "talk", "interact", "use", "heal", "fight", "catch", "switch",
         "run", "answer", "pick", "name", "buy", "store", "withdraw", "none")
FIELDS = ("goal", "need", "step", "from", "closes")
FIELD_RULES = """\
The decode line: decode: goal=<...>; need=<...>; step=<verb> <object>; from=<...>; closes=<...>
- goal: what the game wants you to do now, in a few words. "-" if nothing asks for anything.
- need: ONE precondition that is NOT met yet in this context and blocks the goal: an item not in the Bag, a move no party member knows, a badge not owned, a party too hurt, money too low. Name the missing thing ("SURF", "GREAT BALL", "healthy party"). "-" when nothing is missing. Never restate the step; never name something already in the Bag or party.
- step: the next action, one verb from: go, talk, interact, use, heal, fight, catch, switch, run, answer, pick, name, buy, store, withdraw, none. Then its object, written as it appears in the context (a CHECKLIST label like N2 or D1, a person, place, item, move or option). "none -" when nothing asks for anything.
- Verb conventions: healing at a POKéMON CENTER is "heal" with the nurse's label or name; going to a person you then talk to is "talk"; reading a sign is "interact"; walking to a place, door or exit is "go"; using an item or a field move (CUT, SURF) is "use".
- from: the CLUES id (C3) the goal comes from, or "-". Only a clue id.
- closes: an id listed under OPEN QUESTS that this step finishes, or "-". Never invent an id."""
CHECKLIST_KINDS = ("person", "door", "sign", "area", "exit", "edge", "item")
DECODE_RE = re.compile(r"^\s*decode:\s*(.*)$", re.I | re.M)
STOP = {"the", "a", "an", "to", "of", "in", "on", "at", "for", "and", "or",
        "with", "from", "my", "your", "his", "her", "their", "it", "is", "be",
        "first", "then", "get", "go", "some", "this", "that"}


def render(scenario: dict) -> str:
    """The scenario as planner-prompt sections (same headers as the real
    planner prompt, so decode rows and planner rows look alike)."""
    c = scenario["context"]
    out = ["== SITUATION ==", f"Location: {c.get('place', '?')}",
           "Party: " + (" | ".join(c.get("party") or []) or "none"),
           "Bag: " + (", ".join(c.get("bag") or []) or "empty")]
    if c.get("money") is not None:
        out.append(f"Money: {c['money']}")
    out.append(f"Badges: {c.get('badges', 0)}")
    if c.get("open_quests"):
        out += ["", "== OPEN QUESTS =="]
        out += [f"{q['id']} {q['goal']} · need: {q.get('need') or '-'} · from {q.get('from') or '-'}"
                for q in c["open_quests"]]
    if c.get("checklist"):
        out += ["", "== CHECKLIST =="]
        out += [f"{p['label']:<3} {p['kind']:<8} {p.get('text', '')}".rstrip()
                for p in c["checklist"]]
    out += ["", "== CLUES =="]
    out += [f"{x['id']} [{x.get('where', '?')}] {x.get('speaker') or 'no speaker'}: \"{x['text']}\""
            for x in c.get("clues") or []] or ["none"]
    if c.get("recent"):
        out += ["", "== RECENT =="] + list(c["recent"])
    return "\n".join(out)


def truth_line(truth: dict) -> str:
    step = f"{truth['verb']} {truth.get('object') or '-'}"
    return (f"decode: goal={truth.get('goal') or '-'}; need={truth.get('need') or '-'}; "
            f"step={step}; from={truth.get('from') or '-'}; closes={truth.get('closes') or '-'}")


def parse(text: str) -> dict | None:
    """The first decode line in ``text`` as {goal, need, verb, object, from,
    closes}, or None if there is none or its verb is not in VERBS."""
    match = DECODE_RE.search(text or "")
    if not match:
        return None
    fields = {}
    for part in match.group(1).split(";"):
        if "=" in part:
            key, value = part.split("=", 1)
            fields[key.strip().lower()] = value.strip()
    step = fields.get("step", "").split(None, 1)
    if not step or step[0].lower() not in VERBS:
        return None
    return {"goal": fields.get("goal", "-") or "-",
            "need": fields.get("need", "-") or "-",
            "verb": step[0].lower(),
            "object": (step[1].strip() if len(step) > 1 else "-") or "-",
            "from": fields.get("from", "-") or "-",
            "closes": fields.get("closes", "-") or "-"}


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
    return " ".join(text.split())


def words(text: str) -> set[str]:
    return {w for w in norm(text).split() if w not in STOP and len(w) > 1}


def _empty(value: str) -> bool:
    return norm(value) in ("", "none", "nothing", "n a")


def object_match(pred: str, accepted: list[str]) -> bool:
    if all(_empty(a) for a in accepted):
        return _empty(pred)
    p = norm(pred)
    if not p or _empty(pred):
        return False
    for answer in accepted:
        a = norm(answer)
        if a and (a == p or re.search(rf"\b{re.escape(a)}\b", p)
                  or re.search(rf"\b{re.escape(p)}\b", a)):
            return True
    return False


def need_match(pred: str, accepted: list[str]) -> bool:
    """Empty must match empty; otherwise half of the truth's content words
    (or an accepted alias) must appear."""
    if all(_empty(a) for a in accepted):
        return _empty(pred)
    if _empty(pred):
        return False
    got = words(pred)
    return any(object_match(pred, [a]) or
               (words(a) and len(words(a) & got) / len(words(a)) >= 0.5)
               for a in accepted if not _empty(a))


def validate(scenario: dict) -> list[str]:
    """Rule violations in a scenario's truth and context (empty = valid)."""
    problems = []
    c, t = scenario["context"], scenario["truth"]
    if t.get("verb") not in VERBS:
        problems.append("verb_not_in_set")
    clue_ids = {x["id"] for x in c.get("clues") or []}
    quest_ids = {q["id"] for q in c.get("open_quests") or []}
    if not _empty(t.get("from") or "-") and t["from"] not in clue_ids:
        problems.append("from_not_a_clue_id")
    if not _empty(t.get("closes") or "-") and t["closes"] not in quest_ids:
        problems.append("closes_not_an_open_quest")
    need, step_object = t.get("need") or "-", t.get("object") or "-"
    if not _empty(need):
        if norm(need) == norm(step_object) or norm(need) == norm(f"{t.get('verb')} {step_object}"):
            problems.append("need_restates_step")
        if re.match(r"^(talk|go|use|heal|interact|buy|catch|fight)\b", norm(need)):
            problems.append("need_is_an_action")
        held = [norm(re.sub(r"\s*x\d+$", "", b)) for b in c.get("bag") or []]
        if norm(need) in held:
            problems.append("need_already_in_bag")
    for point in c.get("checklist") or []:
        if point.get("kind") not in CHECKLIST_KINDS:
            problems.append(f"checklist_kind_{point.get('kind')}")
            break
    if t.get("verb") != "none" and not object_match(t.get("object") or "-", [t.get("object") or "-"]):
        problems.append("empty_object")
    elif t.get("verb") != "none" and norm(t.get("object") or "") not in norm(render(scenario)):
        problems.append("object_not_in_context")
    return problems


def score(scenario: dict, reply: str) -> dict:
    truth, accept = scenario["truth"], scenario.get("accept") or {}
    pred = parse(reply)
    if pred is None:
        return {"parsed": False, "verb_ok": False, "object_ok": False,
                "need_ok": False, "closes_ok": False, "correct": False,
                "goal_overlap": 0.0}
    verbs = [truth["verb"], *accept.get("verbs", [])]
    objects = [truth.get("object") or "-", *accept.get("objects", [])]
    needs = [truth.get("need") or "-", *accept.get("needs", [])]
    closes = [truth.get("closes") or "-", *accept.get("closes", [])]
    verb_ok = pred["verb"] in verbs
    object_ok = object_match(pred["object"], objects)
    need_ok = need_match(pred["need"], needs)
    closes_ok = any(norm(pred["closes"]) == norm(c) or (_empty(pred["closes"]) and _empty(c))
                    for c in closes)
    goal_words = words(truth.get("goal") or "")
    overlap = (len(goal_words & words(pred["goal"])) / len(goal_words)
               if goal_words else float(_empty(pred["goal"])))
    return {"parsed": True, "verb_ok": verb_ok, "object_ok": object_ok,
            "need_ok": need_ok, "closes_ok": closes_ok,
            "correct": verb_ok and object_ok and need_ok and closes_ok,
            "goal_overlap": round(overlap, 3)}
