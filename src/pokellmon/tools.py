"""Model-facing tools for FireRed.

Success returns a short ``ok:`` result string describing the observed effect.
An illegal call returns an ``error:`` string before touching the emulator, so
the RAM hash is unchanged.
"""

from __future__ import annotations

from .data import ITEMS
from .emu import Emu
from .state import BATTLE_TYPE_FLAGS, CB2_PARTY_MENU, read_state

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

    def _battle_moves(self, state: dict) -> list[dict]:
        battle = state.get("battle")
        player = battle.get("player") if battle else None
        return player["moves"] if player else []

    @staticmethod
    def _same_mon(left: dict, right: dict) -> bool:
        return (left["species"], left["level"], left["max_hp"]) == (
            right["species"], right["level"], right["max_hp"])

    def _settle_battle(self) -> dict:
        """Advance battle text until the next menu, choice, or free movement."""
        for _ in range(40):
            state = self._state()
            if state["situation"] in ("battle_menu", "battle_moves", "choice", "free"):
                return state
            if state["situation"] == "party_menu":
                # After an item is used, the party screen shows the result and
                # needs another A to return to the battle text.
                self._tap("a", 90)
                continue
            if state["situation"] != "battle":
                return state
            self._tap("a", 90)
        return self._state()

    # -- battle -----------------------------------------------------------

    def fight(self, move_slot: int) -> str:
        state = self._state()
        if state["situation"] not in ("battle_menu", "battle_moves"):
            return "error: fight is only legal in the battle action or move menu"
        moves = self._battle_moves(state)
        if not 1 <= move_slot <= len(moves):
            return f"error: move slot {move_slot} is not available"
        move = moves[move_slot - 1]
        if move["pp"] <= 0:
            return f"error: move slot {move_slot} has no PP"
        before_pp = move["pp"]
        battle = state["battle"]
        player = battle.get("player")
        party = state["party"]
        party_index = None
        if player:
            for index, mon in enumerate(party):
                if (mon["species"], mon["level"], mon["hp"], mon["max_hp"]) == (
                        player["species"], player["level"], player["hp"], player["max_hp"]):
                    party_index = index
                    break
        before_enemy = battle["enemy"]["hp"] if battle.get("enemy") else None

        if state["situation"] == "battle_menu":
            # The action menu can be visible for a few frames before it takes
            # input; a short settle avoids opening FIGHT too early.
            self.emu.step(30)
            self._reset_action_cursor()
            self._tap("a", 60)
            if self._state()["situation"] != "battle_moves":
                self.emu.step(40)
                self._tap("a", 60)
            if self._state()["situation"] != "battle_moves":
                return "error: could not open the move list"

        self._tap("up")
        self._tap("left")
        if move_slot in (2, 4):
            self._tap("right")
        if move_slot in (3, 4):
            self._tap("down")
        self._tap("a", 90)

        settled = self._settle_battle()
        after_moves = self._battle_moves(settled)
        if not after_moves:
            # The move can end the battle. Level-ups change level and max HP,
            # so use the party slot captured before the move, not identity.
            party = settled["party"]
            if party_index is not None and party_index < len(party):
                mon = party[party_index]
                if player and mon["species"] == player["species"]:
                    after_moves = mon["moves"]
            if not after_moves and player:
                for mon in party:
                    if mon["species"] == player["species"]:
                        after_moves = mon["moves"]
                        break
        if len(after_moves) < move_slot or after_moves[move_slot - 1]["pp"] >= before_pp:
            return f"error: move slot {move_slot} did not consume PP"

        enemy = settled["battle"]["enemy"] if settled.get("battle") else None
        after_enemy = enemy["hp"] if enemy else None
        enemy_text = f"{before_enemy}->{after_enemy}" if before_enemy is not None else "gone"
        return (
            f"ok: used {move['name']} (PP {after_moves[move_slot - 1]['pp']}/{move['max_pp']}); "
            f"enemy HP {enemy_text}; situation {settled['situation']}"
        )

    def run(self) -> str:
        state = self._state()
        if state["situation"] != "battle_menu":
            return "error: run is only legal in the battle action menu"
        if self.emu.read_u32(BATTLE_TYPE_FLAGS) & BATTLE_TYPE_TRAINER:
            return "error: cannot run from a trainer battle"
        self._reset_action_cursor()
        self._tap("down")
        self._tap("right")
        self._tap("a", 120)
        settled = self._settle_battle()
        return f"ok: selected RUN; situation {settled['situation']}"

    def switch(self, party_slot: int) -> str:
        state = self._state()
        if state["situation"] != "battle_menu":
            return "error: switch is only legal in the battle action menu"
        party = state["party"]
        if not 1 <= party_slot <= len(party):
            return f"error: party slot {party_slot} is not available"
        target = party[party_slot - 1]
        if target["hp"] <= 0:
            return f"error: party slot {party_slot} has fainted"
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
            return "error: target is already active"
        self._reset_action_cursor()
        self._tap("down")  # POKeMON is bottom-left
        self._tap("a", 120)
        screen = self._state()
        if screen["callback2"] != CB2_PARTY_MENU:
            return "error: the party screen did not open"
        # The battle party screen puts the active Pokémon in the summary panel
        # (cursor position 0) and the bench in save order below it.
        display = screen["party"]
        position = next(
            (i for i, mon in enumerate(display) if self._same_mon(mon, target)),
            None,
        )
        if position is None:
            return "error: could not find the target in the party screen"
        for _ in range(position):
            self._tap("down")
        self._tap("a", 120)
        # The selected Pokémon opens a SHIFT / SUMMARY / CANCEL menu; SHIFT is
        # the first entry.
        self._tap("a", 120)
        settled = self._settle_battle()
        after_player = settled["battle"]["player"] if settled.get("battle") else None
        if after_player and after_player["species"] == target["species"]:
            return f"ok: switched to {target['name']}"
        return "error: switch did not take effect"

    def use_item(self, item: int | str, target: str | int = "active") -> str:
        state = self._state()
        if state["situation"] != "battle_menu":
            return "error: use_item is only legal in the battle action menu"
        item_id = item
        if isinstance(item, str):
            wanted = item.upper()
            matches = [key for key, name in ITEMS.items() if name.upper() == wanted]
            if not matches:
                return f"error: unknown item {item!r}"
            item_id = matches[0]
        slots = state["bag"]["items"]
        index = next((i for i, slot in enumerate(slots) if slot["item"] == item_id), None)
        if index is None or slots[index]["quantity"] <= 0:
            return f"error: item {item_id} is not in the bag"
        if target not in ("active", "enemy") and not (isinstance(target, int) and 1 <= target <= 6):
            return f"error: invalid target {target!r}"
        before_quantity = slots[index]["quantity"]
        target_mon = None
        if isinstance(target, int):
            if target > len(state["party"]):
                return f"error: party slot {target} is not available"
            target_mon = state["party"][target - 1]
        self._reset_action_cursor()
        self._tap("right")  # BAG is top-right
        self._tap("a", 120)
        self._tap("up")
        for _ in range(index):
            self._tap("down")
        self._tap("a", 100)
        self._tap("up")  # USE is the first entry in the item submenu
        self._tap("a", 120)
        if target_mon is None:
            self._tap("a", 120)  # the active Pokémon is the default target
        else:
            screen = self._state()
            if screen["callback2"] != CB2_PARTY_MENU:
                return "error: the party target screen did not open"
            display = screen["party"]
            position = next(
                (i for i, mon in enumerate(display) if self._same_mon(mon, target_mon)),
                None,
            )
            if position is None:
                return "error: could not find the target in the party screen"
            for _ in range(position):
                self._tap("down")
            self._tap("a", 120)
        settled = self._settle_battle()
        after = self._state()
        after_slots = after["bag"]["items"]
        after_quantity = next((slot["quantity"] for slot in after_slots if slot["item"] == item_id), 0)
        if after_quantity < before_quantity:
            return f"ok: used {ITEMS.get(item_id, item_id)}; quantity {before_quantity}->{after_quantity}; situation {settled['situation']}"
        return "error: item was not consumed"

    # -- text and choices -------------------------------------------------

    def advance(self) -> str:
        state = self._state()
        before = state["situation"]
        if before not in ("battle", "dialogue"):
            if before == "choice":
                return "error: this is a choice prompt; use choose"
            return "error: advance is only legal on battle or dialogue text"
        self._tap("a", 90)
        after = self._state()["situation"]
        return f"ok: advanced {before} -> {after}"

    def target_blocked(self, reason: str) -> str:
        """The runner records the trigger; this keeps the tool callable."""
        return f"ok: target blocked recorded: {reason}"

    def step_blocked(self, reason: str) -> str:
        """The runner records the trigger; this keeps the tool callable."""
        return f"ok: step blocked recorded: {reason}"

    def close_menu(self) -> str:
        """Press B until an open menu is gone."""
        state = self._state()
        if state["situation"] not in ("menu", "free", "bag_menu",
                                      "party_menu"):
            return (f"error: close_menu is only for menus, not "
                    f"{state['situation']}")
        # A PC menu needs several backs (submenu, main menu, closing text).
        for _ in range(6):
            self._tap("b", 60)
        state = self._state()
        if state["situation"] in ("free", "dialogue", "battle"):
            return f"ok: closed the menu; situation {state['situation']}"
        return (f"error: the menu did not close (situation "
                f"{state['situation']})")

    def choose(self, answer: str) -> str:
        state = self._state()
        if state["situation"] != "choice":
            return "error: choose is only legal on a choice prompt"
        answer = answer.lower()
        if answer not in ("yes", "no"):
            return "error: answer must be yes or no"
        self._tap("up" if answer == "yes" else "down")
        self._tap("a", 90)
        after = self._state()["situation"]
        if after == "choice":
            return "error: choice prompt did not close"
        return f"ok: chose {answer}; situation {after}"
