"""Model-facing tools for FireRed.

Each method returns None on success and an error string on an illegal call.
Illegal calls do not touch the emulator, so the RAM hash is unchanged.
"""

from __future__ import annotations

from .data import ITEMS
from .emu import Emu
from .state import BATTLE_TYPE_FLAGS, read_state

BATTLE_TYPE_TRAINER = 1 << 3


class Tools:
    def __init__(self, emu: Emu) -> None:
        self.emu = emu

    # -- helpers ----------------------------------------------------------

    def _state(self) -> dict:
        return read_state(self.emu)

    def _tap(self, key: str, wait: int = 24) -> None:
        self.emu.press(key)
        self.emu.step(wait)

    def _reset_action_cursor(self) -> None:
        self._tap("up")
        self._tap("left")

    # -- battle -----------------------------------------------------------

    def fight(self, move_slot: int) -> str | None:
        state = self._state()
        if state["situation"] not in ("battle_menu", "battle_moves"):
            return "fight is only legal in the battle action or move menu"
        battle = state["battle"]
        moves = battle["player"]["moves"] if battle and battle.get("player") else []
        if not 1 <= move_slot <= len(moves):
            return f"move slot {move_slot} is not available"
        if moves[move_slot - 1]["pp"] <= 0:
            return f"move slot {move_slot} has no PP"
        if state["situation"] == "battle_menu":
            self._reset_action_cursor()
            self._tap("a", 60)
            if self._state()["situation"] != "battle_moves":
                return "could not open the move list"
        self._tap("up")
        self._tap("left")
        for _ in range(move_slot - 1):
            self._tap("down")
        self._tap("a", 90)
        return None

    def run(self) -> str | None:
        state = self._state()
        if state["situation"] != "battle_menu":
            return "run is only legal in the battle action menu"
        if self.emu.read_u32(BATTLE_TYPE_FLAGS) & BATTLE_TYPE_TRAINER:
            return "cannot run from a trainer battle"
        self._reset_action_cursor()
        self._tap("down")
        self._tap("right")
        self._tap("a", 120)
        return None

    def switch(self, party_slot: int) -> str | None:
        state = self._state()
        if state["situation"] != "battle_menu":
            return "switch is only legal in the battle action menu"
        party = state["party"]
        if not 1 <= party_slot <= len(party):
            return f"party slot {party_slot} is not available"
        target = party[party_slot - 1]
        if target["hp"] <= 0:
            return f"party slot {party_slot} has fainted"
        battle = state["battle"]
        player = battle.get("player") if battle else None
        active = 0
        if player:
            for index, mon in enumerate(party):
                if (mon["species"], mon["level"], mon["hp"], mon["max_hp"]) == (
                        player["species"], player["level"], player["hp"], player["max_hp"]):
                    active = index
                    break
        if party_slot - 1 == active:
            return "target is already active"
        self._reset_action_cursor()
        self._tap("down")  # POKeMON is bottom-left
        self._tap("a", 120)
        step = "down" if party_slot - 1 > active else "up"
        for _ in range(abs(party_slot - 1 - active)):
            self._tap(step)
        self._tap("a", 120)
        return None

    def use_item(self, item: int | str, target: str | int = "active") -> str | None:
        state = self._state()
        if state["situation"] != "battle_menu":
            return "use_item is only legal in the battle action menu"
        item_id = item
        if isinstance(item, str):
            wanted = item.upper()
            matches = [key for key, name in ITEMS.items() if name.upper() == wanted]
            if not matches:
                return f"unknown item {item!r}"
            item_id = matches[0]
        slots = state["bag"]["items"]
        index = next((i for i, slot in enumerate(slots) if slot["item"] == item_id), None)
        if index is None or slots[index]["quantity"] <= 0:
            return f"item {item_id} is not in the bag"
        if target not in ("active", "enemy") and not (isinstance(target, int) and 1 <= target <= 6):
            return f"invalid target {target!r}"
        self._reset_action_cursor()
        self._tap("right")  # BAG is top-right
        self._tap("a", 120)
        self._tap("up")
        for _ in range(index):
            self._tap("down")
        self._tap("a", 100)
        if isinstance(target, int):
            self._tap("up")
            for _ in range(target - 1):
                self._tap("down")
            self._tap("a", 100)
        return None

    # -- text and choices -------------------------------------------------

    def advance(self) -> str | None:
        state = self._state()
        if state["situation"] not in ("battle", "dialogue"):
            if state["situation"] == "choice":
                return "this is a choice prompt; use choose"
            return "advance is only legal on battle or dialogue text"
        self._tap("a", 90)
        return None

    def choose(self, answer: str) -> str | None:
        state = self._state()
        if state["situation"] != "choice":
            return "choose is only legal on a choice prompt"
        answer = answer.lower()
        if answer not in ("yes", "no"):
            return "answer must be yes or no"
        self._tap("up" if answer == "yes" else "down")
        self._tap("a", 90)
        return None
