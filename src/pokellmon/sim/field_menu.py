"""The field START menu, bag and party screens (RunConfig.field_items).

The minimum ported from pret for using a bag item on a party member outside
battle:

- src/start_menu.c: START opens the menu, the option order is
  ``SetUpStartMenu_NormalField`` (POKEDEX and POKeMON only after their flags,
  then BAG, PLAYER, SAVE, OPTION, EXIT) and the cursor wraps
  (``Menu_MoveCursor`` in src/menu.c).
- src/item_menu.c: left/right switch pockets and stop at the first pocket
  (``ProcessPocketSwitchInput``), the list cursor stops at the first and last
  row (``list_menu.c``), A opens the item's context menu with USE first, USE
  opens the party screen (``Task_ItemMenuAction_Use`` ->
  ``CB2_ShowPartyMenuForItemUse``), and the bag reopens after the item is used
  (``CB2_ReturnToBagMenu``).
- src/party_menu.c: the field party screen takes A on a mon as the target of
  ``PARTY_ACTION_USE_ITEM`` (``HandleChooseMonSelection``), the item's effect
  runs (``ItemUseCB_Medicine``/``ItemUseCB_MedicineStep``), its message waits
  for A, and the screen closes to the bag.

Only what the item tool needs is modelled: the other START options and the
bag's GIVE/TOSS are refused with ``SimUnsupported`` (the simulator's rule for
an unported mechanic).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..items import supported as item_supported

# gMain.callback2 values, as state.py reads them on the emulator.
CB2_BAG_MENU = 0x08107EE1
CB2_PARTY_MENU = 0x0811EBA1
# pret party_menu.h SLOT_CANCEL.
SLOT_CANCEL = 7
POCKETS = ("items", "key_items", "poke_balls", "tm_hm", "berries")
# Only these three switch with left/right in the bag (item_menu.c's
# ProcessPocketSwitchInput; TM case and berry pouch are separate menus).
SWITCHABLE_POCKETS = 3


def _unsupported(message: str):
    from .game import SimUnsupported
    return SimUnsupported(message)


@dataclass
class FieldMenu:
    """The open field menu: ``kind`` is ``start``, ``bag`` or ``party``."""

    kind: str = "start"
    context: bool = False
    context_cursor: int = 0
    item_index: int = 0
    item_name: str = ""
    message: str | None = None

    # -- reading ---------------------------------------------------------

    def situation(self) -> str:
        return {"start": "menu", "bag": "bag_menu",
                "party": "party_menu"}[self.kind]

    def callback2(self) -> int:
        return {"start": 0, "bag": CB2_BAG_MENU,
                "party": CB2_PARTY_MENU}[self.kind]

    def text(self) -> str | None:
        if self.kind != "party":
            return None
        return self.message or "Use on which POKéMON?"

    # -- input -----------------------------------------------------------

    def press(self, key: str, game) -> None:
        if self.kind == "start":
            self._press_start(key, game)
        elif self.kind == "bag":
            self._press_bag(key, game)
        else:
            self._press_party(key, game)

    def _press_start(self, key: str, game) -> None:
        options = game.start_options()
        if key == "up":
            game.start_cursor = (game.start_cursor - 1) % len(options)
        elif key == "down":
            game.start_cursor = (game.start_cursor + 1) % len(options)
        elif key in ("b", "start"):
            game.field_menu = None
        elif key == "a":
            chosen = options[game.start_cursor]
            if chosen == "BAG":
                self.kind = "bag"
            elif chosen == "EXIT":
                game.field_menu = None
            else:
                raise _unsupported(
                    f"the START menu's {chosen!r} screen is not ported")

    def _items(self, game) -> list[dict]:
        return game.bag[POCKETS[game.bag_pocket]]

    def _press_bag(self, key: str, game) -> None:
        items = self._items(game)
        if self.context:
            options = (["USE", "GIVE", "TOSS", "CANCEL"]
                       if game.bag_pocket == 0 else ["USE", "CANCEL"])
            if key == "up":
                self.context_cursor = max(0, self.context_cursor - 1)
            elif key == "down":
                self.context_cursor = min(len(options) - 1,
                                          self.context_cursor + 1)
            elif key == "b":
                self.context = False
            elif key == "a":
                choice = options[self.context_cursor]
                if choice == "USE":
                    if not item_supported(self.item_name):
                        raise _unsupported(
                            f"the bag's USE on {self.item_name!r} is not "
                            "ported")
                    self.kind = "party"
                    self.context = False
                    self.message = None
                elif choice == "CANCEL":
                    self.context = False
                else:
                    raise _unsupported(f"the bag's {choice} is not ported")
            return
        cursor = game.bag_cursors.get(game.bag_pocket, 0)
        if key == "up":
            game.bag_cursors[game.bag_pocket] = max(0, cursor - 1)
        elif key == "down":
            game.bag_cursors[game.bag_pocket] = min(len(items), cursor + 1)
        elif key == "left":
            game.bag_pocket = max(0, game.bag_pocket - 1)
        elif key == "right":
            game.bag_pocket = min(SWITCHABLE_POCKETS - 1,
                                  game.bag_pocket + 1)
        elif key == "b":
            self.kind = "start"
        elif key == "a":
            if cursor >= len(items):  # the CANCEL row
                self.kind = "start"
            else:
                self.context = True
                self.context_cursor = 0
                self.item_index = cursor
                self.item_name = items[cursor]["name"]

    def _press_party(self, key: str, game) -> None:
        count = len(game.party)
        if self.message is not None:
            if key in ("a", "b"):
                self.message = None
                self.kind = "bag"
            return
        slot = game.party_cursor
        if key in ("up", "down", "left", "right"):
            game.party_cursor = _move(slot, key, count)
        elif key == "b" or (key == "a" and slot == SLOT_CANCEL):
            self.kind = "bag"
        elif key == "a":
            self.message = game.field_use_item(self.item_name, slot)
            game.party_cursor = slot


def _move(slot: int, key: str, count: int) -> int:
    """party_menu.c UpdatePartySelectionSingleLayout: the slots in a column,
    CANCEL after the last one; left/right keep one column."""
    if key == "up":
        if slot == 0:
            return SLOT_CANCEL
        if slot == SLOT_CANCEL:
            return count - 1
        return slot - 1
    if key == "down":
        if slot == SLOT_CANCEL:
            return 0
        if slot == count - 1:
            return SLOT_CANCEL
        return slot + 1
    return slot


__all__ = ["FieldMenu", "CB2_BAG_MENU", "CB2_PARTY_MENU", "SLOT_CANCEL",
           "POCKETS"]
