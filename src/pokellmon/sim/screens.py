"""The battle's yes/no box and in-battle party screen (Task I4).

Ported from pret src/party_menu.c (Task_HandleChooseMonInput,
PartyMenuButtonHandler, UpdatePartySelectionSingleLayout,
HandleChooseMonSelection and HandleChooseMonCancel, Task_HandleSelectionMenuInput,
CursorCB_SendMon, TrySwitchInPokemon) with the frame timing measured on the
emulator (``spike/sim_faint_check.py``).

What is exact here: which key does what on each screen (the d-pad, A and B),
the hidden state those keys change (cursor, submenu, message), the party
order the screen shows, the frames the screen ignores input, and the
read_state fields while the screen is up. What is refused (``SimUnsupported``):
a read or a key inside a transition the measurements do not pin to the frame
(the fade between the battle and the party screen shows flickering fields and
its length varies by a frame or two with the game's frame phase), the SUMMARY
screen, and party sizes or screen paths nobody measured.

Times are frames since the key press that started the transition (the press
frame itself is 0, so a read after ``emu.press(key)`` is at 2).
"""

from __future__ import annotations

from dataclasses import dataclass, field




def SimUnsupported(message: str):
    """``game.SimUnsupported`` (imported late: game imports this module)."""
    from .game import SimUnsupported as refusal
    return refusal(message)


SLOT_CANCEL = 7  # pret SLOT_CANCEL
BATTLE_CALLBACK2 = 0x08011101  # gMain.callback2 in a battle
# gMain.callback2 values read on the emulator: the party menu, and the
# menu's initialisation while it fades in.
CB2_PARTY_MENU = 0x0811EBA1
CB2_PARTY_MENU_INIT = 0x0811EBD1
# A press on an open submenu is ignored for this many frames (measured: a
# second A at +5 does nothing, at +6 it chooses).
SUBMENU_ACCEPT_FRAMES = 6  # A, measured at offsets 2..8 from the opening A
SUBMENU_MOVE_ACCEPT_FRAMES = 4  # the D-pad and B, measured the same way
# The party screen's text printer is the game's (Page.printer); the message
# starts typing at the A press.
MESSAGE_START = 0


@dataclass(frozen=True)
class Entry:
    """How a party screen opens, measured per party size (2 to 6 mons).

    ``flip``: the frame ``callback2`` first changes (the fade starts);
    ``visible``: (earliest, latest) frame ``situation`` reads party_menu;
    ``accept``: (earliest, latest) frame an input press is taken. The
    pre-state shown before ``flip``: (situation, comm, text, text_page) with
    text "keep" (the text that was up) or None; the same text and page stay
    on the party screen; ``comm`` is its battle communication byte."""

    flip: int
    visible: dict[int, tuple[int, int]]
    accept: dict[int, tuple[int, int]]
    pre: tuple[str, int, str | None, int]
    pre_from: int  # the first frame the pre-state reads as ``pre``
    comm: int
    page: int
    text: str | None  # "keep" or None


ENTRIES: dict[str, Entry] = {
    # YES to "Use next POKéMON?" (wild; the party action is SEND_OUT).
    "yes_wild": Entry(
        flip=25,
        visible={2: (48, 48), 3: (50, 50), 4: (53, 53), 5: (55, 55), 6: (57, 57)},
        accept={2: (62, 62), 3: (64, 64), 4: (67, 67), 5: (69, 69), 6: (71, 71)},
        pre=("choice", 1, "keep", 1), pre_from=0, comm=1, page=1, text="keep"),
    # YES to the trainer's "Will X change POKéMON?" (action CHOOSE_MON).
    "yes_shift": Entry(
        flip=26,
        visible={2: (45, 46), 3: (47, 48), 4: (49, 49), 5: (51, 51), 6: (53, 53)},
        accept={2: (59, 60), 3: (62, 62), 4: (63, 63), 5: (65, 65), 6: (67, 67)},
        pre=("choice", 1, "keep", 2), pre_from=0, comm=1, page=2, text="keep"),
    # The last text page after the player's mon fainted in a trainer battle:
    # the party screen opens by itself (SEND_OUT).
    "forced_trainer": Entry(
        flip=47,
        visible={2: (65, 67), 3: (67, 69), 4: (69, 71), 5: (71, 73), 6: (73, 74)},
        accept={2: (79, 81), 3: (81, 83), 4: (83, 85), 5: (85, 87), 6: (87, 88)},
        pre=("battle", 4, None, 1), pre_from=7, comm=4, page=1, text=None),
    # "Can't escape!" after NO to "Use next POKéMON?" failed to run: the
    # party screen opens by itself (SEND_OUT).
    "forced_wild": Entry(
        flip=29,
        visible={2: (52, 52), 3: (54, 54), 4: (56, 56), 5: (58, 59), 6: (61, 62)},
        accept={2: (66, 66), 3: (68, 68), 4: (70, 70), 5: (72, 73), 6: (75, 76)},
        pre=("battle_menu", 1, None, 2), pre_from=7, comm=1, page=2, text=None),
    # POKéMON on the action menu (action CHOOSE_MON).
    "menu": Entry(
        flip=24,
        visible={2: (46, 47), 3: (48, 49), 4: (50, 52), 5: (53, 54), 6: (55, 56)},
        accept={2: (60, 61), 3: (62, 63), 4: (64, 66), 5: (67, 68), 6: (69, 70)},
        pre=("battle_moves", 2, "keep", 1), pre_from=2, comm=2, page=1, text="keep"),
}


@dataclass
class Fields:
    """What a screen overrides in read_state: ``text`` is "keep" (the
    battle's text as it was), None (nothing) or a string."""

    situation: str
    comm: int
    callback2: int
    text: str | None
    page: int | None
    ready: bool
    order: str = "save"  # "battle": the party in the screen's order


class PartyScreen:
    """The in-battle party screen, from the press that opens it until a mon
    is chosen or the screen is left.

    ``action`` is "send_out" (PARTY_ACTION_SEND_OUT: a mon must be sent
    out, B does nothing) or "choose" (PARTY_ACTION_CHOOSE_MON: SHIFT, and B
    leaves). ``order`` is gBattlePartyCurrentOrder: menu position -> party
    index, the active mon first. ``eggs`` (by party index) and ``selected``
    (gBattleStruct->playerPartyIdx) model TrySwitchInPokemon's other failure
    sources; a caller that leaves them None says the party has no egg and no
    already-selected mon (a `Mon` is never an egg)."""

    def __init__(self, entry: str, action: str, started: int,
                 order: list[int], alive: list[bool], names: list[str],
                 printer_page, eggs: list[bool] | None = None,
                 selected: int | None = None) -> None:
        size = len(order)
        timing = ENTRIES[entry]
        if size not in timing.visible:
            raise SimUnsupported(
                f"the party screen opened by {entry} with {size} mons was "
                "not measured")
        self.entry = entry
        self.timing = timing
        self.action = action
        self.started = started
        self.order = list(order)
        self.alive = alive      # by party index
        self.names = names      # by party index
        self.eggs = eggs        # by party index; None: none can be an egg
        self.selected = selected  # gBattleStruct->playerPartyIdx; None: PARTY_SIZE
        self.cursor = 0         # a menu position, or SLOT_CANCEL
        self.last_selected = 0  # sPartyMenuInternal->lastSelectedSlot
        self.mode = "opening"   # opening | list | submenu | message
        self.submenu: list[str] = []
        self.sub_cursor = 0
        self.sub_opened = 0
        self.message = None
        self._printer_page = printer_page

    # -- time ------------------------------------------------------------

    def elapsed(self, now: int) -> int:
        return now - self.started

    def _window(self, table: dict, now: int) -> tuple[int, int]:
        return table[len(self.order)]

    def _settle(self, now: int) -> None:
        """opening -> list once the screen takes input (a press in the
        uncertain band is refused by ``press``)."""
        if self.mode == "opening" and \
                self.elapsed(now) > self._window(self.timing.accept, now)[1]:
            self.mode = "list"

    # -- what read_state shows ---------------------------------------------

    def fields(self, now: int) -> Fields:
        """The fields before the fade (the pre-state), after it, or a
        refusal for a read inside it."""
        elapsed = self.elapsed(now)
        timing = self.timing
        if elapsed < timing.flip:
            if elapsed < timing.pre_from:
                raise SimUnsupported(
                    f"a read {elapsed} frames after the press that opened "
                    "the party screen is not modelled")
            situation, comm, text, page = timing.pre
            return Fields(situation, comm, BATTLE_CALLBACK2, text, page, True)
        visible = self._window(timing.visible, now)
        if elapsed < visible[1]:
            raise SimUnsupported(
                f"a read {elapsed} frames into the party screen's fade "
                "(its flickering fields are not modelled)")
        return Fields("party_menu", timing.comm, CB2_PARTY_MENU,
                      timing.text, timing.page, True, order="battle")

    # -- keys ----------------------------------------------------------------

    def press(self, key: str, now: int, frames: int):
        """A key tap at frame ``now``. Returns None, ("send", position),
        ("cancel",) or ("summary",)."""
        self._settle(now)
        elapsed = self.elapsed(now)
        if self.mode == "opening":
            accept = self._window(self.timing.accept, now)
            visible = self._window(self.timing.visible, now)
            if elapsed < visible[1]:
                raise SimUnsupported(
                    f"a {key} press {elapsed} frames into the party "
                    "screen's fade is not modelled")
            if elapsed < accept[0]:
                return None  # the screen ignores input until it is up
            raise SimUnsupported(
                f"a {key} press {elapsed} frames into the party screen is "
                "inside the frames its opening varies by")
        if self.mode == "list":
            return self._press_list(key, now)
        if self.mode == "submenu":
            return self._press_submenu(key, now)
        return self._press_message(key, now, frames)

    def _press_list(self, key: str, now: int):
        count = len(self.order)
        slot = self.cursor
        if key in ("up", "down", "left", "right"):
            self.cursor = self._move(key)
            return None
        if key == "a" and slot != SLOT_CANCEL:
            self._open_submenu(slot, now)
            return None
        if key in ("a", "b"):
            # A on CANCEL is handled as B (PartyMenuButtonHandler).
            if self.action == "send_out":
                return None  # SE_FAILURE
            return ("cancel",)
        return None

    def _move(self, key: str) -> int:
        """UpdatePartySelectionSingleLayout (no chooseMultiple)."""
        count = len(self.order)
        slot = self.cursor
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
        if key == "right":
            if count != 1 and slot == 0:
                return 1 if self.last_selected == 0 else self.last_selected
            return slot
        if slot not in (0, SLOT_CANCEL):  # left
            self.last_selected = slot
            return 0
        return slot

    def _open_submenu(self, slot: int, now: int) -> None:
        """CreateSelectionWindow: GetPartyMenuActionsTypeInBattle."""
        if len(self.order) < 2:
            raise SimUnsupported("the party screen's SUMMARY-only menu "
                                 "(a party of one) is not measured")
        first = "SEND OUT" if self.action == "send_out" else "SHIFT"
        self.submenu = [first, "SUMMARY", "CANCEL"]
        self.sub_cursor = 0
        self.sub_opened = now
        self.mode = "submenu"

    def _press_submenu(self, key: str, now: int):
        accept = (SUBMENU_ACCEPT_FRAMES if key == "a"
                  else SUBMENU_MOVE_ACCEPT_FRAMES)
        if now - self.sub_opened < accept:
            return None
        options = len(self.submenu)
        if key == "up":
            self.sub_cursor = max(0, self.sub_cursor - 1)
            return None
        if key == "down":
            self.sub_cursor = min(options - 1, self.sub_cursor + 1)
            return None
        if key == "b":
            choice = "CANCEL"
        elif key == "a":
            choice = self.submenu[self.sub_cursor]
        else:
            return None
        if choice == "CANCEL":
            self.mode = "list"
            return None
        if choice == "SUMMARY":
            return ("summary",)
        return self._send(now)

    def _send(self, now: int):
        """CursorCB_SendMon: TrySwitchInPokemon's checks in pret's order (HP,
        already in battle, egg, already selected, ability prevents, can't
        switch). The last four are refused: their messages and screens are
        not modelled."""
        position = self.cursor
        index = self.order[position]
        if not self.alive[index]:
            text = f"{self.names[index]} has no energy\nleft to battle!"
        elif position == 0:
            text = f"{self.names[index]} is already\nin battle!"
        elif self.eggs is not None and self.eggs[index]:
            raise SimUnsupported("the party screen's egg message is not ported")
        elif self.selected is not None and index == self.selected:
            raise SimUnsupported(
                "the party screen's already-selected message is not ported")
        elif self.action not in ("send_out", "choose"):
            # PARTY_ACTION_ABILITY_PREVENTS / PARTY_ACTION_CANT_SWITCH (a
            # trapped or wrapped lead): SetMonPreventsSwitchingString and the
            # can't-switch message are not ported.
            raise SimUnsupported(
                f"the party screen's action {self.action!r} (ability prevents "
                "switching / can't switch) is not ported")
        else:
            return ("send", position)
        self.message = self._printer_page(text, now)
        self.mode = "message"
        return None

    def _press_message(self, key: str, now: int, frames: int):
        page = self.message
        if key in ("a", "b"):
            shown, done = page.printer(now)
            if done is not None and now >= done:
                self.message = None
                self.mode = "list"
                return None
            page.presses.append((now, frames))
        return None


# ---------------------------------------------------------------------------
# The battle bag (pret src/item_menu.c, src/item_use.c; Task I6)
# ---------------------------------------------------------------------------

BAG_CALLBACK2 = 0x08107EE1        # gMain.callback2 while the bag is open
BAG_OPEN_VISIBLE = (28, 31)       # A on BAG -> situation bag_menu (refuse before)
BAG_OPEN_ACCEPT = (52, 57)        # input ignored before, refused inside
BAG_SWITCH_FRAMES = 13            # the pocket changes this many frames after a press
BAG_CONTEXT_ACCEPT = 6           # A on an item -> the context menu takes input
BAG_CLOSE_FRAMES = 67            # B/CANCEL -> the battle action menu
BAG_USE_FRAMES = 72              # USE on a ball -> the battle's used-item script
# gBagPockets 0..2 in battle (POCKET_ITEMS, KEY_ITEMS, POKE_BALLS); the TM
# case and berry pouch switch to their own screens.
BAG_POCKETS = ("items", "key_items", "poke_balls")
BAG_MAX_SHOWED = 6


@dataclass
class BagFields:
    situation: str
    comm: int
    callback2: int


class BagScreen:
    """The battle bag menu, from the A press on BAG until USE or CANCEL.

    Ported from pret src/item_menu.c: Task_BagMenu_HandleInput (list input,
    the context menu, closing), Task_AnimateSwitchPockets (a pocket switch
    restarts on another left/right press), ListMenu_ProcessInput with
    ListMenuUpdateSelectedRowIndexAndScrollOffset (no wrap, scrolling once
    the cursor is at the window's edge), and src/item_use.c
    BattleUseFunc_PokeBallEtc. ``bag`` is the game's bag (pocket -> slots of
    {"item", "name", "quantity"}). Not modelled: TOSS, REGISTER, GIVE, the
    item description and icons (they change no state the harness reads), the
    HP item's party target screen (refused), and the frames of the opening
    fade before the bag takes input (a press inside the band is refused).
    """

    def __init__(self, opened: int, bag: dict) -> None:
        self.opened = opened
        self.bag = bag
        # gBagMenuState.pocket (an array index) and cursorPos / itemsAbove
        # per pocket, kept across a close and reopen by the game.
        self.pocket = 0
        self.cursor = [0, 0, 0]
        self.items_above = [0, 0, 0]
        self.mode = "opening"  # opening | list | switching | submenu
        self.switch_started = 0
        self.switch_dir = 0
        self.switch_pending = 0
        self.submenu: list[str] = []
        self.sub_cursor = 0
        self.sub_opened = 0
        self.slot = 0  # the list position the context menu opened on

    # -- the pocket's list (Bag_BuildListMenuTemplate) ----------------------

    def slots(self, pocket: int | None = None) -> list[dict]:
        return list(self.bag.get(BAG_POCKETS[self.pocket if pocket is None
                                            else pocket], []))

    def total(self) -> int:
        """The list's entries: the items, then CANCEL."""
        return len(self.slots()) + 1

    def max_showed(self) -> int:
        return min(self.total(), BAG_MAX_SHOWED)

    # -- time ---------------------------------------------------------------

    def _settle(self, now: int) -> None:
        """Apply a finished pocket switch (Task_AnimateSwitchPockets state 1:
        the pocket changes and the list is rebuilt)."""
        if self.mode == "switching" and \
                now - self.switch_started >= BAG_SWITCH_FRAMES:
            self.pocket += self.switch_pending
            self.switch_pending = 0
            self.mode = "list"

    # -- what read_state shows ---------------------------------------------

    def fields(self, now: int) -> BagFields:
        elapsed = now - self.opened
        if elapsed < BAG_OPEN_VISIBLE[1]:
            raise SimUnsupported(
                f"a read {elapsed} frames after BAG was pressed is not "
                "modelled (the battle screen still shows)")
        self._settle(now)
        return BagFields("bag_menu", 2, BAG_CALLBACK2)

    # -- keys ---------------------------------------------------------------

    def press(self, key: str, now: int, frames: int):
        """A key tap at frame ``now``. Returns None, ("use", slot) or
        ("cancel",)."""
        elapsed = now - self.opened
        if self.mode == "opening":
            if elapsed < BAG_OPEN_ACCEPT[0]:
                return None
            if elapsed < BAG_OPEN_ACCEPT[1]:
                raise SimUnsupported(
                    f"a {key} press {elapsed} frames after BAG is inside the "
                    "frames the bag's opening varies by")
            self.mode = "list"
        self._settle(now)
        if self.mode == "switching":
            # Task_AnimateSwitchPockets reads only the pocket-switch input;
            # another left/right press moves the pocket and restarts it.
            if key in ("left", "right"):
                direction = -1 if key == "left" else 1
                if 0 <= self.pocket + direction <= len(BAG_POCKETS) - 1:
                    self.switch_pending = direction
                    self.switch_started = now
            return None
        if self.mode == "submenu":
            return self._press_submenu(key, now)
        return self._press_list(key, now)

    def _press_list(self, key: str, now: int):
        if key in ("left", "right"):
            direction = -1 if key == "left" else 1
            if 0 <= self.pocket + direction <= len(BAG_POCKETS) - 1:
                self.mode = "switching"
                self.switch_started = now
                self.switch_pending = direction
            return None
        if key in ("up", "down"):
            self._move(moving_down=key == "down")
            return None
        if key == "a" and self.cursor[self.pocket] + self.items_above[self.pocket] \
                != len(self.slots()):
            self.slot = self.cursor[self.pocket] + self.items_above[self.pocket]
            self._open_submenu(now)
            return None
        if key in ("a", "b"):
            return ("cancel",)
        return None

    def _move(self, moving_down: bool) -> None:
        """ListMenuUpdateSelectedRowIndexAndScrollOffset, then the
        ChangeSelection loop for one step (no headers in the bag list, so
        every entered while loop returns on its first step)."""
        pocket = self.pocket
        cursor, above = self.cursor[pocket], self.items_above[pocket]
        total, max_showed = self.total(), self.max_showed()
        if not moving_down:
            new_row = (0 if max_showed == 1 else
                       max_showed - (max_showed // 2 + max_showed % 2) - 1)
            if cursor == 0:
                if above != 0:
                    above -= 1  # return 1
            elif above > new_row:
                above -= 1  # return 1
            else:
                cursor -= 1
                above = new_row  # return 2
        else:
            new_row = (0 if max_showed == 1
                       else max_showed // 2 + max_showed % 2)
            if cursor == total - max_showed:
                if above < max_showed - 1:
                    above += 1  # return 1
            elif above < new_row:
                above += 1  # return 1
            else:
                cursor += 1
                above = new_row  # return 2
        self.cursor[pocket], self.items_above[pocket] = cursor, above

    def _open_submenu(self, now: int) -> None:
        """OpenContextMenu for ITEMMENULOCATION_BATTLE: USE/CANCEL when the
        item has a battle function, CANCEL alone otherwise. Only the items
        this simulator can use are ported."""
        slot = self.slots()[self.slot]
        name = slot["name"].upper().replace("É", "E")
        if name in ("POKE BALL", "GREAT BALL", "ULTRA BALL") or name in (
                "POTION", "SUPER POTION", "HYPER POTION", "MAX POTION",
                "FRESH WATER", "SODA POP", "LEMONADE", "MOOMOO MILK"):
            self.submenu = ["USE", "CANCEL"]
        else:
            raise SimUnsupported(
                f"the bag's context menu for {slot['name']} is not ported")
        self.sub_cursor = 0
        self.sub_opened = now
        self.mode = "submenu"

    def _press_submenu(self, key: str, now: int):
        if now - self.sub_opened < BAG_CONTEXT_ACCEPT:
            return None
        if key == "up":
            self.sub_cursor = max(0, self.sub_cursor - 1)
            return None
        if key == "down":
            self.sub_cursor = min(len(self.submenu) - 1, self.sub_cursor + 1)
            return None
        if key == "b":
            choice = "CANCEL"
        elif key == "a":
            choice = self.submenu[self.sub_cursor]
        else:
            return None
        if choice == "CANCEL":
            self.mode = "list"
            return None
        slot = self.slots()[self.slot]
        name = slot["name"].upper().replace("É", "E")
        if name not in ("POKE BALL", "GREAT BALL", "ULTRA BALL"):
            raise SimUnsupported(
                f"the bag's USE for {slot['name']} (its party target screen) "
                "is not ported")
        return ("use", dict(slot))
