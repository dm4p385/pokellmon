"""NPC display names the game has shown the player (POKELLMON_NPC_NAMES).

The harness normally shows a person only by the map's checklist label
(``N1``).  With ``RunConfig.npc_names`` on it remembers, per (map, person),
a name once the game itself showed it to the player:

- a dialogue page spoken by that person starting ``NAME: ...``;
- the trainer's own battle intro (``CLASS NAME would like to battle!``).

A name mentioned by somebody else ("bring this to MARN") is never bound: only
the speaking person's own page prefix or their own battle intro counts.
Names are per map and label, because labels are assigned per map.
"""
from __future__ import annotations

import re

# Same shape the talk memory already recognises as a speaker prefix.
DIALOGUE_NAME = re.compile(r"^\s*([A-Z][A-Za-z0-9 .'\-]{0,20}):")
# "YOUNGSTER BEN would like to battle!" (also "wants to battle!"); the
# title may wrap over lines, so the text is whitespace-normalised first.
BATTLE_INTRO = re.compile(
    r"^(.+?)\s+([A-Z][A-Za-z0-9'\-]{1,20})\s+"
    r"(?i:would like to battle|wants to battle)!?$")
PERSON_SOURCE = re.compile(r"^(person N\d+)(?: in (.*))?$")


def dialogue_name_from_pages(pages) -> str:
    """The name a person's own dialogue page starts with, or ''."""
    for page in pages or []:
        match = DIALOGUE_NAME.match(str(page))
        if match:
            return match.group(1).strip()
    return ""


def trainer_battle_name(text: str) -> str:
    """The trainer name in a trainer battle intro page, or ''."""
    text = " ".join(str(text or "").split())
    match = BATTLE_INTRO.match(text)
    return match.group(2) if match else ""


def named_clue_source(source: str, clue_map: str, world) -> str:
    """Annotate person labels in a CLUES source with names the player has
    been shown: ``person N1 (GRUFIR)`` or ``person N2 (NAME) in Map``."""
    if world is None or not getattr(world, "npc_names_on", False):
        return source
    parts = []
    for part in str(source).split(", "):
        match = PERSON_SOURCE.match(part)
        if not match:
            parts.append(part)
            continue
        label, where = match.group(1), match.group(2)
        name = world.render_name_for_map_name(where or clue_map,
                                              label.split(" ", 1)[1])
        if name:
            parts.append(f"{label} ({name})"
                         + (f" in {where}" if where else ""))
        else:
            parts.append(part)
    return ", ".join(parts)
