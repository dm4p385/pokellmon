#!/usr/bin/env python3
"""Build the decode-eval template set and the held-out line hash guard.

Writes:
  states/eval/decode_v1/template.jsonl   (~60 plain items from worldgen's own sentences)
  states/eval/decode_v1/heldout_hashes.txt  sha256 of normalised line texts from
      reworded.jsonl, firered.jsonl and emerald.jsonl that exist at run time

Run: .venv/bin/python spike/build_decode_items.py
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.sim.worldgen import (  # noqa: E402
    FLAVOUR,
    FETCH_ITEMS,
    GIFT_ITEMS,
    Names,
    PLAYER_SPECIES,
    _species_name,
)

OUT = ROOT / "states" / "eval" / "decode_v1"
SEED = 20261220

ITEM_ALIASES = {
    "POKé BALL": ["POKé BALL", "POKEBALL", "POKéBALL", "POKE BALL"],
    "PARLYZ HEAL": ["PARLYZ HEAL", "PARALYZE HEAL", "PARALYSIS HEAL"],
    "STARDUST": ["STARDUST", "STAR DUST"],
    "STAR PIECE": ["STAR PIECE", "STARPIECE"],
    "BIG PEARL": ["BIG PEARL", "LARGE PEARL"],
    "ESCAPE ROPE": ["ESCAPE ROPE", "ROPE"],
    "AWAKENING": ["AWAKENING", "AWAKEN"],
    "REPEL": ["REPEL", "REPELLENT"],
}


def item_aliases(item: str) -> list[str]:
    return list(dict.fromkeys(ITEM_ALIASES.get(item, [item])))


def mon_aliases(mon: str) -> list[str]:
    out = [mon, mon.replace("♂", "").replace("♀", "").strip()]
    return list(dict.fromkeys(a for a in out if a))


def truth(wants: str, *, object: str | None = None, to: str | None = None,
          where: str | None = None, condition: str | None = None) -> dict:
    return {"wants": wants, "object": object, "to": to, "where": where,
            "condition": condition}


def item(row_id: str, *, style: str, place: str, context: list, speaker: str,
         text: str, want_truth: dict, aliases: dict, bag: list | None = None) -> dict:
    return {
        "id": row_id,
        "source": "template",
        "style": style,
        "place": place,
        "bag": bag if bag is not None else [],
        "context": context,
        "line": {"speaker": speaker, "text": text},
        "truth": want_truth,
        "aliases": aliases,
    }


# An item, not a name: two CAPS words ("TIN CHARM") or one after an article
# or possessive ("a SEALED NOTE", "ORLAN's KEY"). Names are single CAPS words.
ITEM_IN_TEXT = re.compile(
    r"\b[A-Z]{2,}\.? [A-Z]{2,}\b|(?:\b(?:a|an|the|his|her|their)\s|'s\s)[A-Z]{3,}")


def add_alt_wants(row: dict) -> dict:
    """Second readings that lead to the same action, so a fair decode is not
    marked wrong: a block until someone has an ITEM is also a fetch, and a
    trainer who must be beaten to pass is also a block; deliver and fetch
    accept each other. Slots are still
    scored against the main truth. Idempotent."""
    truth_ = row["truth"]
    alt = []
    if truth_["wants"] == "blocked" and ITEM_IN_TEXT.search(
            truth_.get("condition") or ""):
        alt += ["fetch", "deliver"]
    # Deliver and fetch both end with the object in the person's hands; the
    # object and person slots are still scored.
    if truth_["wants"] == "deliver":
        alt.append("fetch")
    if truth_["wants"] == "fetch":
        alt.append("deliver")
    if truth_["wants"] == "battle":
        alt.append("blocked")
    if alt:
        truth_["alt_wants"] = alt
    return row


def main() -> int:
    rng = random.Random(SEED)
    names = Names(rng)

    towns = []
    for index in range(6):
        word = names.town()
        suffix = "City" if index % 3 == 1 else "Town"
        towns.append({"word": word, "name": f"{word} {suffix}",
                      "label": f"{word} {suffix}".upper()})

    def town() -> dict:
        return rng.choice(towns)

    def clue_where(t: dict) -> str:
        return rng.choice([
            f"in a house in {t['label']}",
            f"in {t['label']}",
            f"past the {rng.choice(('north', 'south', 'east', 'west'))} exit of {t['label']}",
            f"in a house somewhere in {t['label']}",
        ])

    def where_aliases(where: str, t: dict) -> list[str]:
        return list(dict.fromkeys([
            where, t["label"], t["name"], t["name"].lower(),
            where.replace(t["label"], t["name"]),
        ]))

    raw: list[dict] = []

    # 1-2. Item gift: "Oh, a TRAINER! You look like you could use this."
    for _ in range(2):
        giver = names.person()
        t = town()
        rng.choice(GIFT_ITEMS)  # keep the seeded sequence of later items
        # The line never names the item, so only `wants` is scored.
        raw.append(item(
            "", style="plain", place=t["name"], context=[], speaker=giver,
            text="Oh, a TRAINER! You look like you could use this.",
            want_truth=truth("receive"),
            aliases={},
        ))

    # 3-5. Pokemon gift offer: "I have a {mon} that needs a good TRAINER."
    for _ in range(3):
        giver = names.person()
        t = town()
        mon = _species_name(rng.choice(PLAYER_SPECIES))
        raw.append(item(
            "", style="plain", place=t["name"], context=[], speaker=giver,
            text=f"I have a {mon} that needs a good TRAINER.",
            want_truth=truth("receive", object=mon),
            aliases={"object": mon_aliases(mon)},
        ))

    # 6-8. Pokemon gift question: "Would you like to have my {mon}?"
    for _ in range(3):
        giver = names.person()
        t = town()
        mon = _species_name(rng.choice(PLAYER_SPECIES))
        raw.append(item(
            "", style="plain", place=t["name"], context=[], speaker=giver,
            text=f"Would you like to have my {mon}?",
            want_truth=truth("receive", object=mon),
            aliases={"object": mon_aliases(mon)},
        ))

    # 9-15. Delivery request: "Could you take this {item} to {receiver}?"
    for _ in range(7):
        giver = names.person()
        receiver = names.person()
        t = town()
        thing = rng.choice(FETCH_ITEMS)
        raw.append(item(
            "", style="plain", place=t["name"], context=[], speaker=giver,
            text=f"Could you take this {thing} to {receiver}?",
            want_truth=truth("deliver", object=thing, to=receiver),
            aliases={"object": item_aliases(thing), "to": [receiver]},
        ))

    # 16-19. Delivery to the blocker.
    for _ in range(4):
        giver = names.person()
        t = town()
        thing = rng.choice(FETCH_ITEMS)
        raw.append(item(
            "", style="plain", place=t["name"], context=[], speaker=giver,
            text=(f"Could you take this {thing} to the person who blocks "
                  "the way? They're waiting for it."),
            want_truth=truth("deliver", object=thing,
                             to="the person who blocks the way"),
            aliases={
                "object": item_aliases(thing),
                "to": ["the person who blocks the way", "person who blocks the way",
                       "blocker", "the blocker", "guard"],
            },
        ))

    # 20-23. Receiver waiting: "I'm waiting for a {item} from {giver}."
    for _ in range(4):
        giver = names.person()
        receiver = names.person()
        t = town()
        thing = rng.choice(FETCH_ITEMS)
        raw.append(item(
            "", style="plain", place=t["name"], context=[], speaker=receiver,
            text=f"I'm waiting for a {thing} from {giver}.",
            want_truth=truth("fetch", object=thing, to=receiver),
            aliases={"object": item_aliases(thing), "to": [receiver]},
        ))

    # 24-27. Clue: "{name} lives {where}. Go and see them."
    for _ in range(4):
        target = names.person()
        teller = names.person()
        t = town()
        where = clue_where(t)
        raw.append(item(
            "", style="plain", place=t["name"], context=[], speaker=teller,
            text=f"{target} lives {where}. Go and see them.",
            want_truth=truth("go_to", to=target, where=where),
            aliases={"to": [target], "where": where_aliases(where, t)},
        ))

    # 28-32. Gym gate block with "Come back with ...".
    for _ in range(5):
        kind = rng.choice(("item", "mon", "fetch", "word"))
        t = town()
        gate = names.person()
        if kind == "item":
            giver = names.person()
            thing = rng.choice(GIFT_ITEMS)
            need = f"the {thing} from {giver}"
            cond_aliases = item_aliases(thing) + [giver]
        elif kind == "mon":
            giver = names.person()
            mon = _species_name(rng.choice(PLAYER_SPECIES))
            need = f"{giver}'s {mon}"
            cond_aliases = mon_aliases(mon) + [giver]
        elif kind == "fetch":
            giver = names.person()
            thing = rng.choice(FETCH_ITEMS)
            need = f"the {thing} {giver} has"
            cond_aliases = item_aliases(thing) + [giver]
        else:
            receiver = names.person()
            need = f"a word from {receiver}"
            cond_aliases = [receiver, "word"]
        condition = f"come back with {need}"
        raw.append(item(
            "", style="plain", place=f"{t['name']} Gym", context=[], speaker=gate,
            text=f"Sorry, you can't go to the GYM yet. Come back with {need}.",
            want_truth=truth("blocked", condition=condition),
            aliases={"condition": list(dict.fromkeys([need] + cond_aliases))},
        ))

    # 33-35. Route gate block with "Come back with ...".
    for _ in range(3):
        kind = rng.choice(("item", "mon", "fetch", "word"))
        t = town()
        gate = names.person()
        if kind == "item":
            giver = names.person()
            thing = rng.choice(GIFT_ITEMS)
            need = f"the {thing} from {giver}"
            cond_aliases = item_aliases(thing) + [giver]
        elif kind == "mon":
            giver = names.person()
            mon = _species_name(rng.choice(PLAYER_SPECIES))
            need = f"{giver}'s {mon}"
            cond_aliases = mon_aliases(mon) + [giver]
        elif kind == "fetch":
            giver = names.person()
            thing = rng.choice(FETCH_ITEMS)
            need = f"the {thing} {giver} has"
            cond_aliases = item_aliases(thing) + [giver]
        else:
            receiver = names.person()
            need = f"a word from {receiver}"
            cond_aliases = [receiver, "word"]
        condition = f"come back with {need}"
        raw.append(item(
            "", style="plain", place=t["name"], context=[], speaker=gate,
            text=f"Sorry, the road ahead is closed. Come back with {need}.",
            want_truth=truth("blocked", condition=condition),
            aliases={"condition": list(dict.fromkeys([need] + cond_aliases))},
        ))

    # 36-39. Route trainer: "You want to get past? Battle me first!"
    for _ in range(4):
        trainer = names.person()
        t = town()
        raw.append(item(
            "", style="plain", place=t["name"], context=[], speaker=trainer,
            text="You want to get past? Battle me first!",
            want_truth=truth("battle", to=trainer),
            aliases={"to": [trainer]},
        ))

    # 40-41. Gym trainer: "To reach our LEADER, beat me first!"
    for _ in range(2):
        trainer = names.person()
        t = town()
        raw.append(item(
            "", style="plain", place=f"{t['name']} Gym", context=[], speaker=trainer,
            text="To reach our LEADER, beat me first!",
            want_truth=truth("battle", to=trainer),
            aliases={"to": [trainer]},
        ))

    # 42-44. Battle guard: "Sorry, you can't pass yet. Beat {trainer} first!"
    for _ in range(3):
        trainer = names.person()
        guard = names.person()
        t = town()
        raw.append(item(
            "", style="plain", place=t["name"], context=[], speaker=guard,
            text=f"Sorry, you can't pass yet. Beat {trainer} first!",
            want_truth=truth("battle", to=trainer),
            aliases={"to": [trainer]},
        ))

    # 45-47. Gym leader challenge.
    for _ in range(3):
        leader = names.person()
        t = town()
        raw.append(item(
            "", style="plain", place=f"{t['name']} Gym", context=[], speaker=leader,
            text=(f"I'm {leader}, the LEADER of this GYM! Show me what you "
                  "and your POKéMON can do!"),
            want_truth=truth("battle", to=leader),
            aliases={"to": [leader]},
        ))

    # 48-51. Nurse: heal.
    heal_texts = [
        ("Welcome to our POKéMON CENTER! Would you like me to heal your\n"
         "POKéMON back to perfect health?"),
        ("Would you like me to heal your\nPOKéMON back to perfect health?"),
        ("Welcome to our POKéMON CENTER! Would you like me to heal your\n"
         "POKéMON back to perfect health?"),
        ("Would you like me to heal your\nPOKéMON back to perfect health?"),
    ]
    for text in heal_texts:
        t = town()
        raw.append(item(
            "", style="plain", place=f"{t['name']} Pokemon Center", context=[],
            speaker="nurse", text=text,
            want_truth=truth("heal"), aliases={},
        ))

    # 52-60. FLAVOUR chatter: wants none.
    for flavour in rng.sample(FLAVOUR, 9):
        person = names.person()
        t = town()
        raw.append(item(
            "", style="plain", place=t["name"], context=[], speaker=person,
            text=flavour, want_truth=truth("none"), aliases={},
        ))

    rows = []
    for index, row in enumerate(raw, 1):
        row["id"] = f"tpl-{index:04d}"
        add_alt_wants(row)
        rows.append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    template_path = OUT / "template.jsonl"
    with template_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def normalise(text: str) -> str:
        return " ".join(text.lower().split())

    def digest(text: str) -> str:
        return hashlib.sha256(normalise(text).encode("utf-8")).hexdigest()

    hashes: list[str] = []
    for name in ("reworded.jsonl", "firered.jsonl", "emerald.jsonl"):
        path = OUT / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            hashes.append(digest(json.loads(line)["line"]["text"]))
    hashes = sorted(set(hashes))
    (OUT / "heldout_hashes.txt").write_text(
        "".join(h + "\n" for h in hashes), encoding="utf-8")

    print(f"wrote {template_path} ({len(rows)} items)")
    print(f"wrote {OUT / 'heldout_hashes.txt'} ({len(hashes)} hashes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
