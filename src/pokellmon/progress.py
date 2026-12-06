"""H5 progress events for the Step 3 log, used by Step 4 triggers.

These are additional signals beside the hard subgoal checks. They are computed
from the game state before and after each step and never change a decision.
"""

from __future__ import annotations

BATTLE_CENTRE = "Pokemon Center"
WHITEOUT_PLACES = ("Pokemon Center", "Player's house")


def _bag(state: dict) -> dict[int, tuple[str, int]]:
    items: dict[int, tuple[str, int]] = {}
    for slots in state.get("bag", {}).values():
        for slot in slots:
            if slot["quantity"] > 0:
                item = slot["item"]
                name, quantity = items.get(item, (slot["name"], 0))
                items[item] = (slot["name"], quantity + slot["quantity"])
    return items


# pret include/constants/battle.h B_OUTCOME_*.
OUTCOME_WORDS = {1: "won", 2: "lost", 3: "drew", 4: "ran", 5: "teleported",
                 6: "enemy fled", 7: "caught", 9: "forfeited",
                 10: "enemy teleported"}


def battle_outcome(before: dict, after: dict) -> str | None:
    """The game's own outcome when a battle ends (gBattleOutcome); a guess
    from HP only for states that do not carry it."""
    if not before.get("in_battle") or after.get("in_battle"):
        return None
    if after.get("battle_outcome") in OUTCOME_WORDS:
        return OUTCOME_WORDS[after["battle_outcome"]]
    party = after.get("party", [])
    wiped = bool(party) and all(mon["hp"] <= 0 for mon in party)
    moved = after.get("map_name") != before.get("map_name")
    at_centre = any(place in after.get("map_name", "")
                    for place in WHITEOUT_PLACES)
    return "lost" if wiped or (moved and at_centre) else "won"


def is_whiteout(before: dict, after: dict) -> bool:
    """A return to a Pokemon Center after a battle/loss."""
    if not any(place in after.get("map_name", "")
               for place in WHITEOUT_PLACES):
        return False
    if after.get("map_name") == before.get("map_name"):
        return False
    if before.get("in_battle"):
        return True
    before_party = before.get("party", [])
    after_party = after.get("party", [])
    healed = bool(before_party) and bool(after_party) and all(
        new["hp"] >= old["hp"] for old, new in zip(before_party, after_party)
    ) and any(new["hp"] > old["hp"]
              for old, new in zip(before_party, after_party))
    return healed


def progress_events(before: dict, after: dict, *, new_entries=(),
                    visited_before: set | None = None,
                    visited_after: set | None = None) -> list[dict]:
    """Return the progress events for one step."""
    events: list[dict] = []
    before_key = (before["map_group"], before["map_num"])
    after_key = (after["map_group"], after["map_num"])
    if visited_before is not None and visited_after is not None:
        if after_key in visited_after and after_key not in visited_before:
            events.append({"type": "new_map", "map": after["map_name"],
                           "map_key": list(after_key)})

    badges_before = sum(1 for flag in before["badges"] if flag)
    badges_after = sum(1 for flag in after["badges"] if flag)
    if badges_after > badges_before:
        events.append({"type": "new_badge", "before": badges_before,
                       "after": badges_after})

    items_before = _bag(before)
    items_after = _bag(after)
    for item, (name, quantity) in sorted(items_after.items()):
        old_quantity = items_before.get(item, (name, 0))[1]
        if quantity > old_quantity:
            events.append({"type": "new_item", "item": name,
                           "before": old_quantity, "after": quantity})

    if new_entries:
        events.append({"type": "new_journal", "entries": [
            {"map": entry["map"], "text": entry["text"][:300]}
            for entry in new_entries]})

    outcome = battle_outcome(before, after)
    if outcome is not None:
        events.append({"type": "battle_result", "result": outcome,
                       "map": after["map_name"],
                       "party_hp": [mon["hp"] for mon in after.get("party", [])]})
    if is_whiteout(before, after):
        events.append({"type": "whiteout", "map": after["map_name"],
                       "party_hp": [mon["hp"] for mon in after.get("party", [])]})

    hp_changes = []
    level_changes = []
    for index, (old, new) in enumerate(zip(before.get("party", []),
                                           after.get("party", []))):
        if old["hp"] != new["hp"]:
            hp_changes.append({"slot": index + 1, "name": new["name"],
                               "before": old["hp"], "after": new["hp"]})
        if new["level"] > old["level"]:
            level_changes.append({"slot": index + 1, "name": new["name"],
                                  "before": old["level"], "after": new["level"]})
    if hp_changes:
        events.append({"type": "hp_change", "party": hp_changes})
    if level_changes:
        events.append({"type": "level_change", "party": level_changes})
    if before_key != after_key:
        events.append({"type": "map_change", "before": before["map_name"],
                       "after": after["map_name"]})
    return events
