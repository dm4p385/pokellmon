"""Model-facing tools for FireRed.

Success returns a short ``ok:`` result string describing the observed effect.
An illegal call returns an ``error:`` string before touching the emulator, so
the RAM hash is unchanged.
"""

from __future__ import annotations

from .data import ITEMS
from .emu import Emu
from .items import heal as item_heal, supported as item_supported
from .progress import OUTCOME_WORDS
from .sim.battle import catch_enabled
from .state import (BATTLE_ACTION_MENU_STATE, BATTLE_TYPE_FLAGS,
                    BATTLE_TYPE_TRAINER, CB2_NAMING_SCREEN, CB2_PARTY_MENU,
                    GMAIN_CALLBACK2, intro_menu, read_naming, read_state)

# Poke Ball item ids (pret include/constants/items.h: ULTRA 2, GREAT 3,
# POKE 4): using one in battle throws it at the foe, no party target screen.
BALL_ITEMS = frozenset({2, 3, 4})
# battle_message.c gBallEscapeStringIds, as read past the typewriter: the
# number of shakes before a failed throw is the escape text's index.
BALL_ESCAPE_PREFIXES = (("Oh, no!", 0), ("Aww!", 1), ("Aargh!", 2),
                        ("Shoot!", 3))
# Naming keyboard letter pages (pret naming_screen.c sKeyboardChars): rows of
# columns; the cursor starts on the upper page at (0, 0).
KEYBOARD_PAGES = {
    1: ("ABCDEF .", "GHIJKL ,", "MNOPQRS", "TUVWXYZ"),
    2: ("abcdef .", "ghijkl ,", "mnopqrs", "tuvwxyz"),
}
NAME_CHARS = "".join(
    char for rows in KEYBOARD_PAGES.values() for char in "".join(rows)
    if char.isalpha())
KEY_FRAMES = 10          # one d-pad or A press on the keyboard
PAGE_SWAP_FRAMES = 40    # the page-swap animation ignores input meanwhile
NAMING_EXIT_FRAMES = 300  # the keyboard fades out after OK
# Frames waited after B on the party screen before reading it again. The
# in-battle SHIFT screen's close is 167 frames measured from the press to the
# next battle message's first character (spike/sim_faint_check.py: B at frame
# 395246, the "CAMPER LIAM sent out SPEAROW!" text at 395413); the battle
# screen reshows stale fields until then, and the simulator refuses a read
# inside that band. 200 is past it with margin for the band's frame phase, and
# a read there is an ordinary battle read (communication 6, text typing).
PARTY_CLOSE_WAIT = 200

# _let_prompt_open: frames between two reads, and the most reads (a question
# prints in under 200 frames).
PROMPT_OPEN_FRAMES = 10
PROMPT_READS = 40


class Tools:
    def __init__(self, emu: Emu, battle_balls: bool | None = None) -> None:
        self.emu = emu
        # The live harness passes RunConfig.battle_balls explicitly; None
        # keeps the simulator's POKELLMON_SIM_CATCH default for callers such
        # as spike/sim_catch_check.py.
        self._battle_balls = battle_balls

    @property
    def battle_balls(self) -> bool:
        if self._battle_balls is None:
            return catch_enabled()
        return bool(self._battle_balls)

    # -- helpers ----------------------------------------------------------

    def _state(self) -> dict:
        return read_state(self.emu)

    @staticmethod
    def _ended(before: dict, after: dict) -> str:
        """'; battle ended: you <outcome>' when this call ended a battle,
        in the game's own outcome (gBattleOutcome)."""
        if not before.get("in_battle") or after.get("in_battle"):
            return ""
        word = OUTCOME_WORDS.get(after.get("battle_outcome"), "")
        return f"; battle ended: you {word}" if word else "; battle ended"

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

    @staticmethod
    def _active_party_index(party: list[dict], player: dict | None) -> int:
        """The party index of the battler on screen, or 0 if it is unknown."""
        if player:
            for index, mon in enumerate(party):
                if (mon["species"], mon["level"], mon["hp"], mon["max_hp"]) == (
                        player["species"], player["level"], player["hp"],
                        player["max_hp"]):
                    return index
        return 0

    @staticmethod
    def _faint(move: dict) -> str:
        """The result of a fight that stopped on a forced send-out screen."""
        return (f"ok: {move['name']} was not used; a party member "
                "fainted; choose the next one with switch(slot)")

    def _let_prompt_open(self, state: dict) -> dict:
        """Wait while battle text that may end in a yes/no box is printing.

        "Will you change POKéMON?" opens its box by itself on the frame after
        its last letter, and an A landing there answers YES for the player
        (spike/battle_prompt_check.py). Its text shares the action menu's
        communication byte, so only that text waits.
        """
        for _ in range(PROMPT_READS):
            if (state["situation"] != "battle" or state["battle_communication"]
                    != BATTLE_ACTION_MENU_STATE):
                break
            self.emu.step(PROMPT_OPEN_FRAMES)
            after = self._state()
            if (state["text_ready"] and after["text_ready"]
                    and after["text"] == state["text"]
                    and after["situation"] == "battle"):
                return after  # a finished page with no box: it waits for A
            state = after
        return state

    def _settle_battle(self, *, halt_party: bool = False) -> dict:
        """Advance battle text until the next menu, choice, or free movement.

        ``halt_party``: stop at the party screen instead of pressing A on it.
        A faint opens the forced send-out screen, which needs ``switch``; the
        A that an item's result screen needs would move its cursor instead.
        """
        for _ in range(40):
            state = self._let_prompt_open(self._state())
            if state["situation"] in ("battle_menu", "battle_moves", "choice", "free"):
                return state
            if state["situation"] == "party_menu":
                if halt_party:
                    return state
                # After an item is used, the party screen shows the result and
                # needs another A to return to the battle text.
                self._tap("a", 90)
                continue
            if state["situation"] != "battle":
                return state
            self._tap("a", 90)
        return self._state()

    # -- battle -----------------------------------------------------------

    def fight(self, move_slot: int | str) -> str:
        state = self._state()
        if state["situation"] not in ("battle_menu", "battle_moves"):
            return "error: fight is only legal in the battle action or move menu"
        moves = self._battle_moves(state)
        # pret battle_main.c STATE_WAIT_ACTION_CHOSEN: FIGHT when
        # AreAllMovesUnusable() runs the selection script and uses Struggle,
        # never opening the move list, so any valid slot means Struggle.
        no_pp = bool(moves) and all(move["pp"] <= 0 for move in moves)
        if move_slot == "struggle":
            if not no_pp:
                return "error: Struggle is only used when every move has 0 PP"
        elif isinstance(move_slot, int):
            if not 1 <= move_slot <= len(moves):
                return f"error: move slot {move_slot} is not available"
            if moves[move_slot - 1]["pp"] <= 0 and not no_pp:
                return f"error: move slot {move_slot} has no PP"
        else:
            return f"error: move slot {move_slot!r} is not available"
        if no_pp:
            return self._fight_struggle(state)
        move = moves[move_slot - 1]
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
                # The yes/no box normally reads as `choice` (state.classify),
                # but its box draws a few frames after the question text is
                # ready, and a read in that window still says battle_menu. If
                # the A above was taken as YES, the party screen is up: never
                # press another A there, it opens the mon's selection window
                # (SEND OUT / SUMMARY / CANCEL), and switch would then press
                # down onto SUMMARY.
                if self._state()["situation"] == "party_menu":
                    return self._faint(move)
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

        settled = self._settle_battle(halt_party=True)
        if settled["situation"] == "party_menu":
            # The move finished and the lead fainted: the game waits on the
            # forced send-out screen, which switch(slot) answers. The A that
            # finished the faint text can land on the opening screen and open
            # the selection window; B closes it (ignored on this screen
            # otherwise).
            self._tap("b", 60)
            return self._faint(move)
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
        ended = self._ended(state, settled)
        if len(after_moves) < move_slot or after_moves[move_slot - 1]["pp"] >= before_pp:
            if ended:  # fainted or fled before the move went off
                return (f"ok: {move['name']} was not used{ended}; "
                        f"situation {settled['situation']}")
            status = ((settled.get("battle") or {}).get("player") or {}).get(
                "status")
            if status in ("SLEEP", "PARALYSIS", "FREEZE"):
                # The turn passed: the mon could not move (pilot1225_ds_p1
                # steps 1110-1134, six turns shown as errors).
                return (f"ok: {move['name']} was not used, your POKeMON could "
                        f"not move this turn ({status}); "
                        f"situation {settled['situation']}")
            return f"error: move slot {move_slot} did not consume PP"

        enemy = settled["battle"]["enemy"] if settled.get("battle") else None
        after_enemy = enemy["hp"] if enemy else None
        enemy_text = f"{before_enemy}->{after_enemy}" if before_enemy is not None else "gone"
        return (
            f"ok: used {move['name']} (PP {after_moves[move_slot - 1]['pp']}/{move['max_pp']}); "
            f"enemy HP {enemy_text}{ended}; situation {settled['situation']}"
        )

    def _fight_struggle(self, state: dict) -> str:
        """FIGHT with every move out of PP. The game uses Struggle without
        opening the move list, so there is no slot to press: A on FIGHT is
        the whole choice (pret battle_main.c AreAllMovesUnusable)."""
        if state["situation"] == "battle_moves":
            self._tap("b", 60)  # back to the action menu
        self.emu.step(30)
        self._reset_action_cursor()
        self._tap("a", 60)
        if self._state()["situation"] == "battle_moves":
            self._tap("b", 60)
            return "error: the move list opened; no Struggle was used"
        settled = self._settle_battle(halt_party=True)
        if settled["situation"] == "party_menu":
            self._tap("b", 60)
            return ("ok: used Struggle; a party member fainted; choose the "
                    "next one with switch(slot)")
        ended = self._ended(state, settled)
        if ended or settled["situation"] != "battle":
            return (f"ok: used Struggle (every move had 0 PP){ended}; "
                    f"situation {settled['situation']}")
        return f"error: could not use Struggle; situation {settled['situation']}"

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

    def _choose_party_slot(self, target: dict) -> str:
        """Choose ``target`` on an open battle party screen.

        The screen's boxes are the party list in battle order (the active
        mon first) and the cursor starts on the first box. A opens the
        selected mon's menu: SEND OUT when a mon must be sent out after a
        faint, SHIFT when the screen was opened from the battle menu. SHIFT
        then asks where to move it, so the settle presses A once more.
        """
        # The screen reads as party_menu a few frames before it takes input.
        self.emu.step(30)
        screen = self._state()
        if screen["callback2"] != CB2_PARTY_MENU:
            return "error: the party screen did not open"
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
        self._tap("a", 120)
        settled = self._settle_battle()
        after_player = settled["battle"]["player"] if settled.get("battle") else None
        if after_player and after_player["species"] == target["species"]:
            return f"ok: switched to {target['name']}"
        return "error: switch did not take effect"

    def switch(self, party_slot: int) -> str:
        state = self._state()
        if state["situation"] not in ("battle_menu", "party_menu"):
            return ("error: switch is only legal in the battle action menu "
                    "or the battle party screen")
        if state["situation"] == "party_menu" and not state["in_battle"]:
            return ("error: switch is only legal in battle, not the field "
                    "party menu")
        party = state["party"]
        if not 1 <= party_slot <= len(party):
            return f"error: party slot {party_slot} is not available"
        target = party[party_slot - 1]
        if target["hp"] <= 0:
            return f"error: party slot {party_slot} has fainted"
        battle = state["battle"]
        player = battle.get("player") if battle else None
        if party_slot - 1 == self._active_party_index(party, player):
            return "error: target is already active"
        if state["situation"] == "party_menu":
            return self._choose_party_slot(target)
        self._reset_action_cursor()
        self._tap("down")  # POKeMON is bottom-left
        self._tap("a", 120)
        return self._choose_party_slot(target)

    # Bag pockets in the battle bag menu's order (state.BAG_POCKETS): the
    # battle bag shows the first three; the TM case and berry pouch are
    # separate screens.
    BAG_POCKETS = ("items", "key_items", "poke_balls")

    def use_item(self, item: int | str, target: str | int = "active") -> str:
        state = self._state()
        if state["situation"] != "battle_menu":
            return "error: use_item is only legal in the battle action menu"
        use_balls = self.battle_balls
        item_id = item
        if isinstance(item, str):
            if use_balls:
                # The game's item names keep an accent (POKé BALL): match either.
                wanted = item.upper().replace("É", "E")
                matches = [key for key, name in ITEMS.items()
                           if name.upper().replace("É", "E") == wanted]
            else:
                wanted = item.upper()
                matches = [key for key, name in ITEMS.items() if name.upper() == wanted]
            if not matches:
                return f"error: unknown item {item!r}"
            item_id = matches[0]
        if use_balls:
            pocket_index = None
            index = None
            for number, pocket in enumerate(self.BAG_POCKETS):
                slots = state["bag"][pocket]
                found = next((i for i, slot in enumerate(slots)
                              if slot["item"] == item_id), None)
                if found is not None and slots[found]["quantity"] > 0:
                    pocket_index, index = number, found
                    break
            if pocket_index is None:
                return f"error: item {item_id} is not in the bag"
        else:
            pocket_index = 0
            slots = state["bag"]["items"]
            index = next((i for i, slot in enumerate(slots) if slot["item"] == item_id), None)
            if index is None or slots[index]["quantity"] <= 0:
                return f"error: item {item_id} is not in the bag"
        if target not in ("active", "enemy") and not (isinstance(target, int) and 1 <= target <= 6):
            return f"error: invalid target {target!r}"
        is_ball = use_balls and item_id in BALL_ITEMS
        if is_ball and isinstance(target, int):
            return "error: a ball has no party target"
        if is_ball and state.get("battle", {}).get("trainer"):
            return ("error: cannot use a ball in a trainer battle; "
                    "the trainer blocks the ball")
        slots = state["bag"][self.BAG_POCKETS[pocket_index] if use_balls else "items"]
        before_quantity = slots[index]["quantity"]
        target_mon = None
        if isinstance(target, int):
            if target > len(state["party"]):
                return f"error: party slot {target} is not available"
            target_mon = state["party"][target - 1]
        self._reset_action_cursor()
        self._tap("right")  # BAG is top-right
        self._tap("a", 120)
        if use_balls:
            # The bag opens on the pocket it last showed: left to the first
            # pocket (left does nothing there), then right to the wanted one.
            for _ in range(len(self.BAG_POCKETS) - 1):
                self._tap("left", 40)
            for _ in range(pocket_index):
                self._tap("right", 40)
            # The cursor is remembered per pocket: up to its top, then down.
            for _ in range(len(slots) + 1):
                self._tap("up", 6)
        else:
            self._tap("up")
        for _ in range(index):
            self._tap("down")
        self._tap("a", 100)
        self._tap("up")  # USE is the first entry in the item submenu
        self._tap("a", 120)
        if is_ball:  # a ball goes straight to the throw (no party target)
            settled, texts = self._settle_ball()
            after = settled
            after_slots = after["bag"][self.BAG_POCKETS[pocket_index]]
            after_quantity = next((slot["quantity"] for slot in after_slots
                                   if slot["item"] == item_id), 0)
            if after_quantity >= before_quantity:
                return "error: item was not consumed"
            return self._ball_result(
                state, after, texts, ITEMS.get(item_id, item_id),
                before_quantity, after_quantity)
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
        after_slots = after["bag"][
            self.BAG_POCKETS[pocket_index] if use_balls else "items"]
        after_quantity = next((slot["quantity"] for slot in after_slots
                               if slot["item"] == item_id), 0)
        if after_quantity < before_quantity:
            return f"ok: used {ITEMS.get(item_id, item_id)}; quantity {before_quantity}->{after_quantity}; situation {settled['situation']}"
        return "error: item was not consumed"

    def _settle_ball(self) -> tuple[dict, list[str]]:
        """Advance a ball throw to the next battle menu or the end of battle.

        Handles the post-catch screens: the Pokedex registration screen (the
        DEX screen while gBattleCommunication[0] is 2..5 and no battle text
        is shown; classify sees the action-menu byte 2 as battle_moves with
        text_state 0), the nickname yes/no box (answered NO: the captured mon
        keeps its species name), and the full-party PC transfer message.
        Returns the state and the full battle text pages seen.
        """
        texts: list[str] = []
        for _ in range(1200):
            state = self._state()
            situation = state["situation"]
            text = state.get("text") or ""
            if text and state.get("text_ready") and text not in texts:
                texts.append(text)
            if situation in ("free", "battle_menu", "party_menu"):
                return state, texts
            if situation == "choice":
                # The battle yes/no box in a ball's post-catch flow is the
                # nickname prompt ("Give a nickname to the captured ...?");
                # answer NO. (With a new species it can open right after the
                # dex screen before the question reaches the text buffer.)
                self._tap("down")
                self._tap("a", 90)
                self.emu.step(30)
                continue
            if situation == "battle_moves":
                if not state.get("text_state"):
                    self._tap("a", 60)  # Pokedex entry registration screen
                    continue
                return state, texts
            if situation in ("battle", "dialogue"):
                if state.get("text") and not state.get("text_ready"):
                    self.emu.step(20)
                else:
                    self._tap("a", 50)
                continue
            self.emu.step(30)
        return self._state(), texts

    def _ball_result(self, before: dict, after: dict, texts: list[str],
                     name: str, before_quantity: int,
                     after_quantity: int) -> str:
        enemy = (before.get("battle") or {}).get("enemy") or {}
        enemy_name = enemy.get("name", "the foe")
        ended = self._ended(before, after)
        caught = (not after.get("in_battle")
                  and after.get("battle_outcome") == 7)
        if caught:
            before_party = len(before.get("party", []))
            after_party = len(after.get("party", []))
            if after_party <= before_party:
                where = "; sent to PC (party full)"
            else:
                where = f"; party {before_party}->{after_party}"
            return (f"ok: used {name}; caught {enemy_name}{where}; "
                    f"quantity {before_quantity}->{after_quantity}; "
                    f"situation {after['situation']}{ended}")
        shakes = None
        for page in texts:
            stripped = page.strip()
            for prefix, count in BALL_ESCAPE_PREFIXES:
                if stripped.startswith(prefix):
                    shakes = count
        detail = f"{enemy_name} broke free"
        if shakes is not None:
            detail += f" after {shakes} shake" + ("s" if shakes != 1 else "")
        return (f"ok: used {name}; {detail}{ended}; "
                f"quantity {before_quantity}->{after_quantity}; "
                f"situation {after['situation']}")

    # -- field items ------------------------------------------------------

    def _wait_until(self, wanted, frames: int, chunk: int = 20) -> dict:
        """Step until ``wanted(state)`` or ``frames`` pass; return the state."""
        state = self._state()
        waited = 0
        while not wanted(state) and waited < frames:
            self.emu.step(chunk)
            waited += chunk
            state = self._state()
        return state

    def _leave_menus(self) -> dict:
        """Back out of whatever menu is open, up to the overworld."""
        state = self._state()
        for _ in range(8):
            if state["situation"] == "free":
                return state
            self._tap("b", 80)
            state = self._state()
        return state

    def use_field_item(self, item: int | str, slot: int) -> str:
        """Use a bag item on a party member outside battle (START > BAG).

        Reads every menu step back from the state (situation, bag quantity,
        party HP) and leaves the menus closed. Only HP and status items are
        handled; their effects are the game's own.
        """
        state = self._state()
        if state["in_battle"]:
            return "error: use_field_item is only legal outside battle"
        if state["situation"] != "free":
            return (f"error: use_field_item needs free movement, not "
                    f"{state['situation']}")
        party = state["party"]
        if not isinstance(slot, int) or not 1 <= slot <= 6:
            return f"error: party slot {slot} is not 1 to 6"
        if slot > len(party):
            return f"error: party slot {slot} is empty"
        mon = party[slot - 1]
        if mon["hp"] <= 0:
            return f"error: party slot {slot} ({mon['name']}) has fainted; use a Revive"
        item_id = item
        if isinstance(item, str):
            wanted = item.upper()
            matches = [key for key, name in ITEMS.items() if name.upper() == wanted]
            if not matches:
                return f"error: unknown item {item!r}"
            item_id = matches[0]
        name = ITEMS.get(item_id, "?")
        if not item_supported(name):
            return f"error: {name} is not an HP or status item this tool can use"
        slots = state["bag"]["items"]
        index = next((i for i, entry in enumerate(slots)
                      if entry["item"] == item_id and entry["quantity"] > 0), None)
        if index is None:
            return f"error: {name} is not in the bag"
        before_quantity = slots[index]["quantity"]
        before_hp, before_status = mon["hp"], mon["status"]
        new_hp, _, healed, cured, usable = item_heal(
            name, before_hp, mon["max_hp"], before_status)
        if not usable:
            if before_hp >= mon["max_hp"]:
                return (f"error: party slot {slot} ({mon['name']}) is at full "
                        "HP")
            return (f"error: party slot {slot} ({mon['name']}) has no status "
                    f"{name} cures")

        def open_start():
            self._tap("start", 60)
            return self._wait_until(
                lambda s: (s["situation"] == "menu"
                           and s["start_menu_window"] != 0xFF), 180)
        opened = open_start()
        if opened["situation"] != "menu" or opened["start_menu_window"] == 0xFF:
            self._leave_menus()
            return "error: the START menu did not open"
        options = (5 + int(bool(opened["flags"]["pokedex"]))
                   + int(bool(opened["flags"]["starter"])))
        bag_index = (int(bool(opened["flags"]["pokedex"]))
                     + int(bool(opened["flags"]["starter"])))
        cursor = int(opened.get("start_menu_cursor") or 0)
        for _ in range((bag_index - cursor) % options):
            self._tap("down")
        self._tap("a", 90)
        bag = self._wait_until(lambda s: s["situation"] == "bag_menu", 300)
        if bag["situation"] != "bag_menu":
            self._leave_menus()
            return "error: the bag did not open"
        # The bag remembers its pocket and cursor: left clamps on ITEMS,
        # up clamps on the first row (item_menu.c ProcessPocketSwitchInput,
        # list_menu.c ListMenuUpdateSelectedRowIndexAndScrollOffset).
        for _ in range(5):
            self._tap("left")
        for _ in range(40):
            self._tap("up")
        for _ in range(index):
            self._tap("down")
        self._tap("a", 90)   # the item's context menu, USE first
        self._tap("a", 90)   # USE
        party_screen = self._wait_until(
            lambda s: s["situation"] == "party_menu", 300)
        if party_screen["situation"] != "party_menu":
            self._leave_menus()
            return "error: the party screen did not open"
        for _ in range(len(party) + 2):
            if party_screen.get("party_menu_slot") == slot - 1:
                break
            self._tap("down")
            party_screen = self._state()
            if party_screen["situation"] != "party_menu":
                break
        if party_screen.get("party_menu_slot") != slot - 1:
            self._leave_menus()
            return f"error: could not move the party cursor to slot {slot}"
        # A uses the item (an animation first), then its message waits for A;
        # dismiss it and the bag comes back.
        for _ in range(8):
            self._tap("a", 150)
            if self._state()["situation"] == "bag_menu":
                break
        else:
            self._leave_menus()
            return "error: the item use did not finish"
        self._tap("b", 90)   # bag -> START
        self._wait_until(lambda s: s["situation"] == "menu", 180)
        self._tap("b", 90)   # START -> overworld
        after = self._wait_until(lambda s: s["situation"] == "free", 180)
        if after["situation"] != "free":
            self._leave_menus()
            return "error: the menus did not close"
        after_mon = after["party"][slot - 1]
        after_quantity = next(
            (entry["quantity"] for entry in after["bag"]["items"]
             if entry["item"] == item_id), 0)
        if after_quantity != before_quantity - 1:
            return (f"error: {name} was not consumed "
                    f"({before_quantity}->{after_quantity})")
        if healed and after_mon["hp"] <= before_hp:
            return f"error: {name} did not restore HP ({before_hp}->{after_mon['hp']})"
        if cured and after_mon["status"] & cured:
            return f"error: {name} did not cure the status"
        status_text = ""
        if before_status or after_mon["status"]:
            status_text = (f"; status {mon['status_label']}->"
                           f"{after_mon['status_label']}")
        return (f"ok: used {name} on party slot {slot}; HP {before_hp}->"
                f"{after_mon['hp']}/{after_mon['max_hp']}{status_text}; "
                f"quantity {before_quantity}->{after_quantity}; situation free")

    # -- text and choices -------------------------------------------------

    def advance(self) -> str:
        state = self._state()
        before = state["situation"]
        if before not in ("battle", "dialogue"):
            if before == "choice":
                return "error: this is a choice prompt; use choose"
            return "error: advance is only legal on battle or dialogue text"
        waited = self._let_prompt_open(state)
        if (waited["situation"] == before
                and waited["text"] == state["text"]):
            self._tap("a", 90)  # else it moved on by itself: read that first
        settled = self._state()
        return (f"ok: advanced {before} -> {settled['situation']}"
                f"{self._ended(state, settled)}")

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
        if state["situation"] == "party_menu":
            # A voluntary party screen closes on B; the forced send-out
            # screen after a faint refuses it. The wait is the measured
            # close (PARTY_CLOSE_WAIT), so the next read is the battle
            # screen, never a frame inside its reshown stale fields.
            for wait in (PARTY_CLOSE_WAIT, 200, 200):
                self._tap("b", wait)
                state = self._state()
                if state["situation"] != "party_menu":
                    return (f"ok: closed the menu; situation "
                            f"{state['situation']}")
            return ("error: the party screen cannot be closed here; choose "
                    "a Pokémon with switch(slot)")
        # A PC menu needs several backs (submenu, main menu, closing text).
        for _ in range(6):
            self._tap("b", 60)
        state = self._state()
        if state["situation"] in ("free", "dialogue", "battle", "battle_menu"):
            return f"ok: closed the menu; situation {state['situation']}"
        return (f"error: the menu did not close (situation "
                f"{state['situation']})")

    def pick(self, option: str) -> str:
        """Choose an option of a list menu by its words."""
        options = intro_menu(self.emu)
        if not options:
            return "error: pick is only legal on a menu with options"
        wanted = option.strip().upper()
        if wanted not in options:
            return (f"error: {option!r} is not an option; options: "
                    f"{', '.join(options)}")
        # The game opens these menus with the cursor on the first option.
        for _ in range(options.index(wanted)):
            self._tap("down", KEY_FRAMES)
        self._tap("a", 90)
        after = self._state()
        if intro_menu(self.emu) == options:
            return "error: the menu did not close"
        return f"ok: picked {wanted}; situation {after['situation']}"

    @staticmethod
    def _key_position(char: str) -> tuple[int, int, int]:
        for page, rows in KEYBOARD_PAGES.items():
            for row, letters in enumerate(rows):
                if char in letters:
                    return page, letters.index(char), row
        raise ValueError(char)

    def type_name(self, name: str) -> str:
        """Type a name on the naming keyboard and press OK."""
        if self._state()["situation"] != "naming":
            return "error: type_name is only legal on the naming keyboard"
        keyboard = read_naming(self.emu)
        limit = keyboard["max_chars"]
        if not 1 <= len(name) <= limit:
            return f"error: a name here is 1 to {limit} characters"
        bad = sorted({char for char in name if char not in NAME_CHARS})
        if bad:
            return f"error: a name uses letters only, got {''.join(bad)!r}"
        for _ in keyboard["typed"]:  # clear any letters already there
            self._tap("b", KEY_FRAMES)
        for char in name:
            page, column, row = self._key_position(char)
            for _ in range(3):
                if read_naming(self.emu)["page"] == page:
                    break
                self._tap("select", PAGE_SWAP_FRAMES)
            here = read_naming(self.emu)
            if here["page"] != page:
                return "error: could not switch the keyboard page"
            x, y = here["cursor"]
            for _ in range(abs(column - x)):
                self._tap("right" if column > x else "left", KEY_FRAMES)
            for _ in range(abs(row - y)):
                self._tap("down" if row > y else "up", KEY_FRAMES)
            typed = read_naming(self.emu)["typed"]
            self._tap("a", KEY_FRAMES)
            if read_naming(self.emu)["typed"] != typed + char:
                return (f"error: typing {char!r} failed; the name shows "
                        f"{read_naming(self.emu)['typed']!r}")
        self._tap("start", KEY_FRAMES)  # moves the cursor to OK
        self._tap("a", KEY_FRAMES)
        for _ in range(NAMING_EXIT_FRAMES // KEY_FRAMES):
            if self.emu.read_u32(GMAIN_CALLBACK2) != CB2_NAMING_SCREEN:
                break
            self.emu.step(KEY_FRAMES)
        if self.emu.read_u32(GMAIN_CALLBACK2) == CB2_NAMING_SCREEN:
            return "error: the keyboard did not close after OK"
        return f"ok: entered {name!r}; situation {self._state()['situation']}"

    def choose(self, answer: str) -> str:
        state = self._state()
        if state["situation"] != "choice":
            return "error: choose is only legal on a choice prompt"
        answer = answer.lower()
        if answer not in ("yes", "no"):
            return "error: answer must be yes or no"
        self._tap("up" if answer == "yes" else "down")
        self._tap("a", 90)
        # In battle the box can stay up while the next message is drawn
        # (pilot1225_plan2_p1 step 1293: "no" had worked, yet read as failed).
        for _ in range(6):
            after = self._state()["situation"]
            if after != "choice":
                break
            self.emu.step(30)
        else:
            return "error: choice prompt did not close"
        return f"ok: chose {answer}; situation {after}"
