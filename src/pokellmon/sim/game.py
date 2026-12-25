"""The simulator's game layer: one overworld the harness reads as it reads
FireRed (``state()`` returns the ``state.read_state()`` format).

Only mechanics that match the real game exactly are here; each one has a row
in ``docs/design/sim-fidelity-ledger.md`` with its pret source and the check
that proves it (``spike/sim_runner_check.py``). Anything that cannot be made
exact is left out: wandering people, scripted cutscenes (the whiteout's
"scurried back home" text among them), menus, and
walk-into signposts (their text timing is unknown: opening one raises
``SimUnsupported``).

Battles are Track A's (``sim.battle``). A generated world's game holds its
party as ``battle.Mon`` records and runs a ``WildBattle`` for a wild
encounter (the default ``on_wild_encounter``) and a ``TrainerBattle`` when a
trainer is talked to. While a battle runs, ``state()`` shows the battle's
situations and the button taps the harness's battle tools make are read
against the battle's menus. What the simulator cannot make exact ends the
episode: a refusal raises ``SimUnsupported``, and a whiteout or the
leader's win (scripts that are not ported follow) raises ``SimEpisodeEnd``.

The game is driven by the harness's own executor code through
``sim.runner``: ``walk`` is one held d-pad step, ``hold`` a held direction
into a warp, ``press`` a button tap.
"""

from __future__ import annotations

import copy
import pickle
from dataclasses import dataclass, field

from .. import state as _state
from ..data import ITEMS, MOVES, SPECIES
from ..maps import MAPS
from .battle import catch_enabled
from .field_menu import FieldMenu
from .quest import BADGE
from .screens import (BAG_CLOSE_FRAMES, BAG_USE_FRAMES, SLOT_CANCEL,  # noqa: F401
                      BagScreen, PartyScreen)

DIRECTIONS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
# Facing as the object event stores it (pret DIR_SOUTH..DIR_EAST).
FACING_CODES = {"down": 1, "up": 2, "left": 3, "right": 4}
FACING_WORDS = {code: word for word, code in FACING_CODES.items()}
POCKETS = ("items", "key_items", "poke_balls", "tm_hm", "berries")
NO_MAP_NAME = "map {group},{num}"
LOCALID_PLAYER = 0xFF

# pret include/constants/metatile_behaviors.h
MB_SOUTH_ARROW_WARP = 0x65
ARROW_WARPS = {0x62: "right", 0x63: "left", 0x64: "up", 0x65: "down"}
STAIR_WARPS = {0x6C: "right", 0x6D: "left", 0x6E: "right", 0x6F: "left"}
MB_WARP_DOOR = 0x69
# pret field_control_avatar.c IsWarpMetatileBehavior: these warp the moment
# the player steps onto them (TryStartWarpEventScript, a step-based script).
STEP_WARPS = {0x60, 0x61, 0x69, 0x6A, 0x6B}
# MB_UP_ESCALATOR..MB_DOWN_ESCALATOR (pret MetatileBehavior_IsEscalator; the
# values as in STEP_WARPS): arriving on one, the player rides off it
# a tile (seen on the emulator: Viridian Pokemon Center 2F (1, 6) to (2, 6),
# facing east) on a timing not measured, so the arrival is refused.
ESCALATORS = {0x6A, 0x6B}
MB_SIGNPOST = 0x84
MB_COUNTER = 0x80  # pret metatile_behaviors.h: talk across it to the person beyond
# Directional walls and ledges (metatile_behaviors.h; metatile_behavior.c
# MetatileBehavior_Is{North,South,East,West}Blocked, IsJump*).
BLOCKED_SIDES = {0x30: {"right"}, 0x31: {"left"}, 0x32: {"up"},
                 0x33: {"down"}, 0x34: {"up", "right"}, 0x35: {"up", "left"},
                 0x36: {"down", "right"}, 0x37: {"down", "left"}}
LEDGES = {0x38: "right", 0x39: "left", 0x3A: "up", 0x3B: "down"}
OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}
# Elevations that never mismatch and that freeze an object's elevation
# (pret IsElevationMismatchAt, ObjectEventUpdateElevation).
ELEVATION_ANY = 0
ELEVATION_BRIDGE = 15
DEFAULT_ELEVATION = 3
MB_POKEMON_CENTER_SIGN = 0x87
MB_POKEMART_SIGN = 0x88
# Arrival facing after a warp, by the arrival tile's behaviour
# (pret overworld.c GetAdjustedInitialDirection).
ARRIVAL_FACING = {0x60: "down", 0x69: "down", 0x65: "up", 0x64: "down",
                  0x63: "right", 0x62: "left", 0x6C: "left", 0x6E: "left",
                  0x6D: "right", 0x6F: "right"}
# The door exit animation walks the player one tile south off a door
# (measured on the emulator: every door arrival in states/conformance).
DOOR_EXIT_STEP = {MB_WARP_DOOR: "down"}

# Text printing (pret text.c RenderText, options text speed MID: 4 frames a
# character). A page is typed from the frame its box opens; the harness reads
# it as text_ready once every character is typed. TEXT_START_FRAMES is the
# box's first frames before typing (measured: a page shows 22 characters 92
# frames after the A press that opened it, in states/conformance).
TEXT_FRAMES_PER_CHAR = 4
TEXT_START_FRAMES = 4
# Battle text uses the same printer and speed through BattlePutTextOnWindow
# (battle_message.c: GetTextSpeedSetting() for B_WIN_MSG, canABSpeedUpPrint
# TRUE). The first character of a message appears when its battle script
# command starts the printer; a page break (\p: RENDER_STATE_WAIT) takes an A
# or B, and the next page's first character comes the frame after the press.
BATTLE_TEXT_SPEED = TEXT_FRAMES_PER_CHAR
# Frames from a finished message to the next message's first character,
# measured on the emulator (spike/sim_faint_check.py's frame trace of the
# SHIFT flow): the battle script runs the commands between two prints (waits,
# health-bar, faint and exp animations) first. Keyed by the message's class;
# a message not in the table uses the battle script's plain command gap.
BATTLE_HOLD_DEFAULT = 8
BATTLE_HOLDS = {"used": 93, "effective": 150, "fainted": 13, "exp": 108,
                "cantescape": 24, "flee": 100}


def _hold_class(text: str) -> str:
    if text.startswith(("It's not very effective", "It's super effective")):
        return "effective"
    if " used" in text:
        return "used"
    if "fainted!" in text:
        return "fainted"
    if "EXP. Points!" in text:
        return "exp"
    if text.startswith("Can't escape"):
        return "cantescape"
    if "Got away safely" in text or "fled\nusing" in text:
        return "flee"
    return ""
# Object events load within this many tiles of the player and unload
# beyond it (pret TrySpawnObjectEvents, RemoveObjectEventIfOutsideView: the
# camera position minus 2 to plus MAP_OFFSET_W + 2 across and 0 to
# MAP_OFFSET_H + 2 down, in coordinates offset by MAP_OFFSET = 7).
MAP_OFFSET = 7
VIEW_LEFT = MAP_OFFSET + 2
VIEW_RIGHT = 2 * MAP_OFFSET + 1 + 2 - MAP_OFFSET
VIEW_UP = MAP_OFFSET
VIEW_DOWN = 2 * MAP_OFFSET + 2 - MAP_OFFSET
OBJECT_EVENTS_COUNT = 16
# Wild encounters (pret src/wild_encounter.c), land tables only (the
# simulator has no surfing, fishing or rock smash).
MB_TALL_GRASS = 0x02
TILE_ENCOUNTER_NONE = 0
TILE_ENCOUNTER_LAND = 1  # metatile attribute bits 24-26 (fieldmap.c)
MAX_ENCOUNTER_RATE = 1600
GLOBAL_DICE_PERCENT = 60      # DoGlobalWildEncounterDiceRoll
COOLDOWN_PERCENT = 5          # HandleWildEncounterCooldown: encRate 5 * 256 / 256
NO_COOLDOWN_RATE = 80         # GetMapBaseEncounterCooldown: rate >= 80 -> 0
MAX_COOLDOWN = 8
LAND_SLOT_RATES = (20, 20, 10, 10, 10, 10, 5, 5, 4, 4, 1, 1)
WILD_RNG_MULTIPLIER = 0x41C64E6D  # ISO_RANDOMIZE2: RAND_MULT * val + 12345
WILD_RNG_INCREMENT = 12345
ABILITY_STENCH = 1
ABILITY_ILLUMINATE = 35
# Whiteout (pret overworld.c DoWhiteOut, ComputeWhiteOutMoneyLoss): money
# lost is the party's highest level * 4 * this, by badge count, capped at the
# money held.
WHITEOUT_MONEY_MULTIPLIERS = (2, 4, 6, 9, 12, 16, 20, 25, 30)

# Overworld poison (pret field_control_avatar.c UpdatePoisonStepCounter,
# field_poison.c DoPoisonFieldEffect): VAR_POISON_STEP_COUNTER counts steps
# mod 5; on the wrap every poisoned party mon loses 1 HP (a mon at 0 or 1 HP
# faints) and the mosaic effect plays. A faint starts
# EventScript_FieldPoison; a whole party down, EventScript_FieldWhiteOut.
POISON_STEP_PERIOD = 5
# The message pages, measured per frame on mGBA (sim_poison_check): a page
# after a \p shows its first character 4 frames after the A press; a new
# msgbox 3 frames, or 5 when the script converts the money first; an empty
# page is ready 4 frames after it opens.
FIELD_PAGE_FIRST = 4
FIELD_MSG_FIRST = 3
FIELD_MONEY_MSG_FIRST = 5
# The whiteout text's last page is followed by a fade to black and
# CB2_WhiteOut's 120-frame wait before DoWhiteOut (the warp, heal, money
# loss). The warp's frame is not modelled: after the page waits for A the box
# hides and shows the same page again while the script runs its fades, so the
# warp depends on the press schedule (measured: 923 in one recording, 1277
# and 1390 with other press patterns). The sim ends the episode when the last
# page is done and applies DoWhiteOut's result (see SimGame._whiteout_apply).


@dataclass
class WildEncounterData:
    """pret sWildEncounterData (the fields the land encounter uses)."""
    rng_state: int = 0
    prev_behavior: int = 0
    rate_buff: int = 0        # u16
    steps: int = 0            # u8 stepsSinceLastEncounter

    def random(self) -> int:
        """WildEncounterRandom: its own generator, apart from Random()."""
        self.rng_state = (self.rng_state * WILD_RNG_MULTIPLIER
                          + WILD_RNG_INCREMENT) & 0xFFFFFFFF
        return self.rng_state >> 16


class SimUnsupported(BaseException):
    """A game or harness path the simulator does not model was reached.

    A BaseException so the harness's ``except Exception`` around a tool call
    (``runner.Runner._execute_target``) cannot turn a refusal into an
    "error: runner exception" result that a run, and its data, carry on
    with."""


class SimEpisodeEnd(BaseException):
    """The episode ends here because what follows is a script the simulator
    does not port: the whiteout's text and healer (``cause`` "whiteout") or
    the leader's post-battle badge script ("quest done"). Raised at the next
    button press or step after the battle's last line, or at the policy's
    next decision (``end_episode_if_due``), so the tool call that finished
    the battle returns and is recorded. A BaseException, as
    ``SimUnsupported``, so no tool call turns it into a result."""

    def __init__(self, cause: str) -> None:
        super().__init__(cause)
        self.cause = cause


# A battle's screen as read_state reads it (state.py classify): the values
# read on the emulator from states/battle_menu.state and battle_moves.state
# (gBattleMainFunc, gMain.callback2, the message-box byte); the text box's
# byte while a battle message shows is unverified (Task I2).
BATTLE_MAIN_FUNC = 134299713
BATTLE_CALLBACK2 = 134287617
BATTLE_TEXT_STATE = 42
BATTLE_SITUATIONS = {"text": "battle", "action": "battle_menu",
                     "moves": "battle_moves"}
BATTLE_COMMUNICATION = {"text": 0, "action": 1, "moves": 2}
# The party screen and the yes/no box have no ui of their own in these tables.
# Frames the battle screen takes to reshow after a party screen closes, which
# read_state shows as flickering fields (measured, spike/sim_faint_check.py):
# a read or a key before then is refused.
PARTY_SEND_FRAMES = 90      # a mon chosen (SHIFT / SEND OUT)
PARTY_CANCEL_FRAMES = 75    # leaving to the action menu
PARTY_SHIFT_CANCEL_FRAMES = 167  # CANCEL on the SHIFT party screen
# What the battle's text shows when the player answered a prompt or chose
# from the party screen (battle, comm 1) and after leaving the SHIFT
# party screen with CANCEL (battle, comm 6); every other turn's text is
# comm 4 ("battle").
ANSWER_COMM = 1
SHIFT_CANCEL_COMM = 6
# pret include/constants/battle.h B_OUTCOME_*.
OUTCOME_CODES = {"won": 1, "lost": 2, "ran": 4, "caught": 7}
# The action menu (battle_controller_player.c HandleInputChooseAction): FIGHT
# top-left, BAG top-right, POKéMON bottom-left, RUN bottom-right.
ACTION_MENU = (("fight", "bag"), ("pokemon", "run"))


def land_slot(roll: int) -> int:
    """ChooseWildMonIndex_Land: ``roll`` is Random() % 100."""
    total = 0
    for slot, rate in enumerate(LAND_SLOT_RATES):
        total += rate
        if roll < total:
            return slot
    return len(LAND_SLOT_RATES) - 1


# Walking north into a door (pret field_control_avatar.c TryDoorWarp,
# DoDoorWarp): the door opens, the player walks onto the door tile and the
# screen fades; the map changes 82 frames after the d-pad is first held, and
# the player is frozen until then. Measured on the emulator (Viridian City
# house door, deepseek_flash_v031_seed1 step 362, facing north and facing
# west: both on the door tile from frame 22, the house from frame 82).
DOOR_ENTRY_FRAMES = 82

# A mon gift, as the starter's (pret PalletTown_ProfessorOaksLab
# _EventScript_ChoseStarter, the only gift script fetched): givemon, then
# `message` "{PLAYER} received the {MON}\nfrom {GIVER}!", waitmessage,
# playfanfare MUS_OBTAIN_KEY_ITEM, waitfanfare, then msgbox
# Text_GiveNicknameToThisMon, MSGBOX_YESNO; YES opens the naming screen.
# Measured per frame on the emulator (three starter gifts:
# deepseek_flash_v031_newgame_seed1 SQUIRTLE, deepseek_flash_v031_seed1
# BULBASAUR and CHARMANDER): the mon is in the party 4 frames after the A
# press, before the text types (SimGame adds it at the press). The game's text printer (pret text.c
# RenderText) shows the first character 2 + 4 frames after the press that
# opened the page, then one every 4 frames (3 after a newline), and is done
# 4 frames after the last; an A or B newly pressed between two characters
# makes the next one come the frame after, and from then on (for that
# printer) every frame A or B is held prints at once. The nickname question
# starts 170 frames after the received text is done (the fanfare; nothing
# pressed meanwhile matters), is typed the same way, and its yes/no box
# shows 2 frames after it is done. These two pages are typed by that rule
# (Page.exact_typing); SimGame's other pages keep TEXT_START_FRAMES, which
# agrees with the game at the harness's reads, not frame by frame.
# sim_runner_check ``gift_mechanics_match``.
GAME_TEXT_START_FRAMES = 2
GAME_NEWLINE_FRAMES = 3
CHOICE_BOX_FRAMES = 2
# A message box shows two lines; the scroll that brings the third in waits for
# an A/B press, then moves 16 px at 2 px a frame (pret text.c, text speed MID).
SCROLL_FRAMES = 8
KEY_ITEM_FANFARE_FRAMES = 170
PARTY_SIZE = 6
# The Pokemon Center nurse's heal script (pret data/scripts/pkmn_center_nurse.inc
# EventScript_PkmnCenterNurse): the YES/NO is a multichoice box, a 4x4 window
# the harness reads as dialogue (measured on Viridian's nurse: window [4, 4],
# choice_box false), so A answers YES and up/down move its cursor; B is
# ignored (the script passes ignoreBPress). Its pages after YES are
# "Okay, I'll take your POKéMON..." (prints on its own), the FLDEFF_POKECENTER
# _HEAL animation, "Thank you for waiting...", the nurse's bow and
# "We hope to see you again!". The strings are the ROM's text (decoded by the
# harness, same as pret data/event_scripts.s).
OKAY_TAKE_TEXT = "Okay, I'll take your POKéMON for a\nfew seconds."
RESTORED_TEXT = ("Thank you for waiting.\nWe've restored your POKéMON to\n"
                 "full health.")
# Frames from the "Okay" page's printer done to the next page, one mon in the
# party: measured 210 on two Viridian heals (deepseek_flash_v031_seed1 step
# 417 and deepseek_flash_v031_newgame_seed3 step 369). The heal effect places
# one ball every 25 frames (pret field_effect.c PokeballGlowEffect_PlaceBalls)
# and everything after the placement waits on it, so each extra mon adds 25;
# a six-mon party measured 337 (2 more than the formula, the fanfare's sound
# queue is the likely cause, unverified) and both match at every harness read.
HEAL_WAIT_FRAMES = 210
HEAL_WAIT_PER_MON = 25
# Frames from a page's `started` to its first character on the nurse's
# ordinary pages (measured on the Viridian heal: 5; the shared default is 6).
NURSE_FIRST_FRAMES = 5
# Frames from the A that closes "Thank you..." to the next page: the nurse's
# bow (Movement_Bow, 16 frames) and the msgbox open. Measured 28 to the box,
# 30 to the first character; the page's first_frames is 2.
NURSE_BOW_FRAMES = 28

# Pocket of an item, by id (pret src/data/items.h pocket field), as far as
# the early game needs; anything else is an ITEMS POCKET item.
KEY_ITEMS = {"OAK'S PARCEL", "TOWN MAP", "BICYCLE", "OLD AMBER",
             "POKéDEX", "TEA"}
BALLS = {"MASTER BALL", "ULTRA BALL", "GREAT BALL", "POKé BALL",
         "SAFARI BALL"}
ITEM_IDS = {name: item for item, name in ITEMS.items()}


def pocket_of(name: str) -> str:
    if name in KEY_ITEMS:
        return "key_items"
    if name in BALLS:
        return "poke_balls"
    if name.startswith(("TM", "HM")) and name[2:].isdigit():
        return "tm_hm"
    if name.endswith(" BERRY"):
        return "berries"
    return "items"


@dataclass
class Page:
    """One page of a message box, as the harness reads it."""

    text: str
    page: int = 1              # text_page: the page's number in its message
    choice: bool = False       # a yes/no box follows the typed page
    # The box is the nurse's multichoice, which the harness reads as dialogue
    # (a 4x4 window, not the 6x4 yes/no one): answers work, `situation` stays
    # dialogue, and B is ignored (ignoreBPress).
    choice_dialogue: bool = False
    no_on_b: bool = True
    valid: bool = True         # every glyph decodable (text_valid)
    started: int = 0           # game frame its box opened (set when shown)
    # What pressing A on this page does to the game (a script command that
    # runs after the page): items given or taken, party added, flags set.
    gives: tuple[str, int] | None = None     # (item name, quantity)
    takes: tuple[str, int] | None = None
    party_add: dict | None = None
    sets_flag: str | None = None
    game_flags: dict | None = None  # read_state "flags" keys set (FireRed)
    # After a yes/no box: the pages that follow each answer.
    yes: list["Page"] = field(default_factory=list)
    no: list["Page"] = field(default_factory=list)
    heals: bool = False
    # A quest trainer whose battle starts when this page is acknowledged, and
    # a mon gift (``mon:<SPECIES>:<level>``, ScriptGiveMon; see gift_pages).
    trainer: object | None = None
    gives_mon: str | None = None
    # waitfanfare: once typed, the page stays this many frames, deaf to A
    # and B, then the next page opens by itself.
    fanfare: int = 0
    # A fanfare whose length is the nurse's heal effect: set from the party
    # size when the page is shown (HEAL_WAIT_FRAMES + HEAL_WAIT_PER_MON each).
    heal_wait: bool = False
    # Frames after the A that leaves this page before the next one starts
    # (the nurse's bow between "Thank you..." and "We hope...").
    next_delay: int = 0
    # YES on this yes/no box opens the naming screen (refused).
    names_mon: bool = False
    # Typed by the measured rule (see GAME_TEXT_START_FRAMES), with the
    # frames A or B was tapped while it was shown: (press frame, frames held).
    exact_typing: bool = False
    presses: list[tuple[int, int]] = field(default_factory=list)
    # Frames from `started` to the first character (None: the measured
    # press-opened page, GAME_TEXT_START_FRAMES + 4). A page opened by the
    # multichoice's A starts a frame sooner (4); on one that opens on its own
    # after the heal effect, or after the nurse's bow, the box is up 2 frames
    # before its first character.
    first_frames: int | None = None
    # pret text.c scroll: the message box shows two lines; the character
    # after this many printed ones starts the third line, so the game waits
    # for an A/B press (down arrow) and then scrolls SCROLL_FRAMES.
    scroll_after: int | None = None
    # A page that is shown with no text at all (the empty page after a \p in
    # "{nick} fainted…\p$"): _show does not skip it, and it is ready as soon
    # as its printer reaches the terminator.
    blank: bool = False
    # Script commands that run when this page is acknowledged (a field script
    # name, run by SimGame._field_script; a string keeps snapshots picklable).
    script: str | None = None
    # A press after this page is ready does nothing (the whiteout page, whose
    # box stays up while the screen fades).
    sticky: bool = False
    # The last whiteout page: once its printer is done, the warp follows
    # FIELD_WHITEOUT_WAIT frames later.
    whiteout: bool = False

    def shown(self, count: int) -> str:
        """The page as the harness reads it after ``count`` game characters
        (read_state decodes the raw message: fullwidth marks normalised)."""
        from ..text import PUNCTUATION
        return self.text[:count].translate(PUNCTUATION).strip()

    def done_frame(self) -> int:
        """The frame the printer finishes with no A/B taps (exact_typing),
        computed from the same rule as printer() without stepping frames."""
        if not self.exact_typing:
            return self.started + TEXT_START_FRAMES + len(self.text) * \
                TEXT_FRAMES_PER_CHAR
        frame = self.started + (GAME_TEXT_START_FRAMES + TEXT_FRAMES_PER_CHAR
                                if self.first_frames is None
                                else self.first_frames)
        for char in self.text[:-1]:
            frame += GAME_NEWLINE_FRAMES if char == "\n" \
                else TEXT_FRAMES_PER_CHAR
        return frame if not self.text else frame + TEXT_FRAMES_PER_CHAR

    def printer(self, now: int) -> tuple[int, int | None]:
        """By the measured rule: the characters shown at frame ``now`` and
        the frame the printer was done (None while it types)."""
        new, held = set(), set()
        for start, length in self.presses:
            new.add(start + 1)  # the game reads a tap from the next frame
            held.update(range(start + 1, start + length + 1))
        due = self.started + (GAME_TEXT_START_FRAMES + TEXT_FRAMES_PER_CHAR
                              if self.first_frames is None
                              else self.first_frames)
        sped, shown = False, 0
        waiting = scrolled = False
        scroll = 0
        for frame in range(self.started + 1, now + 1):
            if waiting:
                if frame in new:
                    waiting, scroll = False, SCROLL_FRAMES
                continue
            if scroll:
                scroll -= 1
                continue
            if frame >= due or sped and frame in held:
                if shown == len(self.text):
                    return shown, frame
                shown += 1
                due = frame + (GAME_NEWLINE_FRAMES if self.text[shown - 1] == "\n"
                               else TEXT_FRAMES_PER_CHAR)
                if self.scroll_after is not None and shown == self.scroll_after \
                        and not scrolled:
                    scrolled, waiting = True, True
            elif frame in new:
                sped, due = True, frame + 1
        return shown, None


def battle_printer(text: str, started: int, presses: list[tuple[int, int]],
                   now: int) -> tuple[int, int | None]:
    """pret src/text.c RenderText for one battle message page: the characters
    shown at frame ``now`` and the frame the printer finished the page (None
    while it types).

    In RENDER_STATE_HANDLE_CHAR a character prints when the delay counter is
    spent (textSpeed frames, 4 at MID) and sets it again; a newly pressed A or
    B (canABSpeedUpPrint) empties it, and while A or B is held after that every
    frame prints. A newline is RENDER_REPEAT: it prints no glyph and takes no
    frame of its own. A page break (\\p) is RENDER_STATE_WAIT: the page is
    done, waiting for A or B."""
    new = {start for start, _length in presses}
    held: set[int] = set()
    for start, length in presses:
        held.update(range(start, start + length))
    shown, due, sped = 0, started, False
    for frame in range(started, now + 1):
        if shown == len(text):
            return shown, due
        if frame >= due or sped and frame in held:
            while shown < len(text):
                char = text[shown]
                shown += 1
                if char != "\n":
                    break
            due = frame + BATTLE_TEXT_SPEED
        elif frame in new:
            sped, due = True, frame + 1
    return shown, None


@dataclass
class BattlePage:
    """One page of a battle message being typed: its text (one page, no page
    break), the frame the printer started it and the A/B taps since."""

    text: str
    started: int
    presses: list[tuple[int, int]] = field(default_factory=list)

    def progress(self, now: int) -> tuple[int, int | None]:
        return battle_printer(self.text, self.started, self.presses, now)


@dataclass
class SimObject:
    """One object event template (a person, a ball, a sign sprite) and, while
    the game has it loaded, its live object event.

    ``x``, ``y`` are in the object's own map's coordinates; ``home`` is its
    template tile there. While loaded, ``shift`` is what the game has added
    to its coordinates since it spawned (pret
    UpdateObjectEventCoordsForCameraUpdate, on a map connection), so the
    game reports it at ``(x + shift[0], y + shift[1])``."""

    local_id: int
    x: int
    y: int
    map_key: tuple[int, int]
    graphics: int = 0
    facing: int = 1
    index: int = 1
    elevation: int = 3
    invisible: bool = False
    # The sprite engine's off-screen flag is not ported (no harness module
    # reads it): None unless carried from a FireRed snapshot.
    off_screen: bool | None = None
    # Pages said when talked to: a fixed list (or a function giving the
    # next talk's pages), or a Person (quest rules).
    pages: list[Page] | None = None
    person: object | None = None
    home: tuple[int, int] | None = None
    spawn_facing: int | None = None
    loaded: bool = False
    shift: tuple[int, int] = (0, 0)

    def __post_init__(self) -> None:
        self.map_key = tuple(self.map_key)
        if self.home is None:
            self.home = (self.x, self.y)
        if self.spawn_facing is None:
            self.spawn_facing = self.facing

    def coords(self) -> tuple[int, int]:
        """Where the game reports it (the current map's coordinates)."""
        return self.x + self.shift[0], self.y + self.shift[1]


def person_pages(person, flags: set[str], player: str) -> list[Page]:
    """A quest ``Person``'s talk as pages, by the rules of ``Person.act``."""
    def page(text: str, number: int) -> Page:
        return Page(text=text.replace("{PLAYER}", player), page=number)

    if person.sets_flag is not None and person.sets_flag in flags:
        return [page(text, i + 1) for i, text in enumerate(
            person.after or person.lines)]
    if person.needs_flag is not None and person.needs_flag not in flags:
        return [page(text, i + 1) for i, text in enumerate(
            person.waiting or person.lines)]
    pages = [page(text, i + 1) for i, text in enumerate(person.lines)]
    effects = Page(text="")
    if getattr(person, "is_trainer", False):
        # trainerbattle_single: the intro, then the battle; the flag is set
        # only when it is won.
        effects.trainer = person
        _attach(pages[-1], effects)
        return pages
    if person.gives and person.gives.startswith("item:"):
        parts = person.gives.split(":")
        effects.gives = (parts[1], int(parts[2]) if len(parts) > 2 else 1)
    if person.takes and person.takes.startswith("item:"):
        effects.takes = (person.takes.split(":", 1)[1], 1)
    effects.sets_flag = person.sets_flag
    gift = (gift_pages(person.gives, person.name, player)
            if person.gives and person.gives.startswith("mon:") else [])
    extra_gift = getattr(person, "extra_gift", None)
    if extra_gift and extra_gift.startswith("mon:"):
        gift = gift + gift_pages(extra_gift, person.name, player)
    if person.asks is not None:
        ask = page(person.asks, len(pages) + 1)
        ask.choice = True
        if getattr(person, "heals", False):
            # EventScript_PkmnCenterNurse: the multichoice (read as dialogue),
            # then the heal script, then the same goodbye page on both answers.
            ask.choice_dialogue = True
            ask.no_on_b = False
            ask.exact_typing = True
            ask.first_frames = NURSE_FIRST_FRAMES
            for line_page in pages:
                line_page.exact_typing = True
                line_page.first_frames = NURSE_FIRST_FRAMES
            goodbye = [page(text, i + 1)
                       for i, text in enumerate(person.declined)]
            for goodbye_page in goodbye:
                goodbye_page.exact_typing = True
                goodbye_page.first_frames = 4  # after the multichoice's A
            ask.yes = nurse_heal_pages() + [
                Page(text=goodbye_page.text, page=goodbye_page.page,
                     exact_typing=True, first_frames=2)  # after the bow
                for goodbye_page in goodbye]
            ask.no = goodbye
            if ask.yes:
                _attach(ask.yes[-1], effects)
        else:
            ask.yes = [page(text, i + 1) for i, text in
                       enumerate(person.accepted)] + gift
            ask.no = [page(text, i + 1) for i, text in enumerate(person.declined)]
            _attach(ask, effects)
        pages.append(ask)
    elif pages:
        _attach(pages[-1], effects)
        pages += gift
    return pages


def nurse_heal_pages() -> list[Page]:
    """The nurse's script after YES (pret EventScript_PkmnCenterNurse
    _HealPkmn and _TakeAndHealPkmn): the "Okay" page, the heal effect (its
    length set from the party when shown), and "Thank you..."."""
    return [
        Page(text=OKAY_TAKE_TEXT, heal_wait=True, exact_typing=True,
             heals=True, first_frames=4),
        Page(text=RESTORED_TEXT, exact_typing=True, first_frames=2,
             scroll_after=RESTORED_TEXT.index(
                 "\n", RESTORED_TEXT.index("\n") + 1),
             next_delay=NURSE_BOW_FRAMES),
    ]


def gift_pages(gift: str, giver: str, player: str) -> list[Page]:
    """A mon gift's script after the giver's last page (see
    KEY_ITEM_FANFARE_FRAMES): givemon (an empty page, applied as it is
    shown), the received text through its fanfare, then the nickname
    question, whose NO ends the talk."""
    name = gift.split(":")[1]
    return [Page(text="", gives_mon=gift),
            Page(text=f"{player} received the {name}\nfrom {giver}!",
                 fanfare=KEY_ITEM_FANFARE_FRAMES, exact_typing=True),
            Page(text=f"Do you want to give a nickname to\nthis {name}?",
                 choice=True, names_mon=True, exact_typing=True)]


def _attach(page: Page, effects: Page) -> None:
    page.gives, page.takes = effects.gives, effects.takes
    page.sets_flag, page.heals = effects.sets_flag, effects.heals
    page.trainer = effects.trainer


def party_record(mon) -> dict:
    """A ``battle.Mon`` as ``state.parse_mon`` reads it from the party; the
    nickname is the species name (CreateBoxMon) unless one was given."""
    info = SPECIES[mon.species]
    return {
        "species": mon.species, "name": info["name"], "types": info["types"],
        "nickname": mon.nickname or info["name"], "level": mon.level,
        "hp": mon.hp, "max_hp": mon.stats["max_hp"], "status": mon.status,
        "status_label": _state.status_label(mon.status),
        "pp_bonuses": mon.pp_bonuses,
        "moves": [{"id": move, "name": MOVES[move]["name"],
                   "type": MOVES[move]["type"], "power": MOVES[move]["power"],
                   "pp": mon.pp[slot],
                   "max_pp": _state.pp_with_bonus(MOVES[move]["pp"],
                                                  mon.pp_bonuses, slot),
                   "pp_ups": (mon.pp_bonuses >> (2 * slot)) & 0x3}
                  for slot, move in enumerate(mon.moves)],
    }


def start_wild_battle(game: "SimGame", mon, slot: int) -> None:
    """The battle hook of a game with a ``battle.Mon`` party: a WildBattle."""
    from .battle import WildBattle
    if catch_enabled():
        # battle_main.c BattleIntroPrintOpponentSendsOut: the wild opponent's
        # species is marked seen in the Pokedex when the battle starts.
        game.seen_species.add(mon.species)
    game.begin_battle(lambda bag: WildBattle(
        game.mons, mon, bag, game.rng, **game.battle_kwargs()))


class SimGame:
    """The player in one world: position, party, bag, flags and the text box.

    ``world`` has ``maps`` (``MAPS`` format, keys registered in ``MAPS``),
    ``start`` ((map key, x, y)), ``people`` ({(map key, x, y): Person}) and
    ``signs`` ({(map key, x, y): [pages]}); optional ``objects`` (a list of
    ``SimObject``), ``party``, ``bag``, ``flags``, ``badges``, ``facing``,
    ``player_name``, ``rival_name``, ``gender``, ``old_man_var`` override
    the defaults (the FireRed fixture sets them from a snapshot).

    The battle hook ``on_wild_encounter`` is a callable ``(game, mon, slot)``
    run when a wild encounter starts (``game.wild_mon`` is ``mon``). A world
    with a ``start_party`` gets ``start_wild_battle`` (a live ``WildBattle``,
    see ``begin_battle``); any other world with encounters must set it: an
    encounter with no hook raises ``SimUnsupported`` rather than freezing the
    player. While ``wild_mon`` is set, ``walk``, ``hold`` and ``press`` do
    nothing (a live battle takes ``press``). When the battle ends a custom
    hook must
    - set ``game.battle_outcome`` to the pret ``B_OUTCOME_*`` code
      (gBattleOutcome: 1 won, 2 lost, 4 ran, 7 caught), which
      ``tools.py`` (``Tools._ended``) and ``progress.py``
      (``battle_outcome``) read;
    - on a loss call ``game.whiteout()`` (which clears ``wild_mon``),
      otherwise clear ``game.wild_mon`` itself.
    Without a live battle ``state()`` reports ``in_battle`` False.
    """

    def __init__(self, world, rng) -> None:
        self.world = world
        self.rng = rng
        # Made-up worlds with a model: go on where the port would stop. YES to
        # a gift's nickname keeps the species name (END on an empty naming
        # screen), a blackout goes on from the last Pokemon Center as in the
        # real game, a level-up move that is not ported is not learned, and
        # an evolution does not happen (B stops one).
        self.play_on = False
        self.blackouts = 0
        self.maps = world.maps
        key, x, y = world.start
        self.key, self.x, self.y = tuple(key), x, y
        self.facing = getattr(world, "facing", "down")
        self.player_name = getattr(world, "player_name", "PLAYER")
        self.rival_name = getattr(world, "rival_name", "RIVAL")
        self.gender = getattr(world, "gender", 0)
        self.old_man_var = getattr(world, "old_man_var", 2)
        self.party = copy.deepcopy(list(getattr(world, "party", [])))
        bag = getattr(world, "bag", None) or {}
        self.bag = {pocket: copy.deepcopy(list(bag.get(pocket, [])))
                    for pocket in POCKETS}
        # A generated world's party: battle.Mon records (the truth), created
        # as ScriptGiveMon creates a mon, after the wild generator's seed.
        self.mons = None
        self.flags = dict(getattr(world, "flags", None) or {
            "starter": False, "pokedex": False, "rival_completed": False,
            "defeated_brock": False, "brock_beaten": False})
        self.badges = list(getattr(world, "badges", None) or [False] * 8)
        # Species the Pokedex has caught and seen (a world property, like the
        # start party). Empty by default. The PC boxes are a flat world-level
        # list of boxed mons (pret SendMonToPC): box 1 first, 30 slots each.
        # Both are only populated by catches (behind POKELLMON_SIM_CATCH).
        if catch_enabled():
            self.caught_species = set(getattr(world, "caught_species", ()))
            self.seen_species = (set(getattr(world, "seen_species", ()))
                                 | self.caught_species)
            self.pc = copy.deepcopy(list(getattr(world, "pc", [])))
        else:
            self.caught_species = set()
            self.seen_species = set()
            self.pc = []
        self.quest_flags: set[str] = set(getattr(world, "quest_flags", ()))
        objects = getattr(world, "objects", None)
        self.objects: list[SimObject] = (copy.deepcopy(objects)
                                         if objects is not None
                                         else self._objects_from_people())
        self.player_graphics = getattr(world, "player_graphics", 0)
        self.player_index = getattr(world, "player_index", 0)
        self.player_elevation = getattr(world, "player_elevation",
                                        DEFAULT_ELEVATION)
        self.player_previous_elevation = getattr(
            world, "player_previous_elevation", self.player_elevation)
        # The player object keeps the map it was spawned on (a warp or a
        # load, pret InitPlayerAvatar); a map connection does not respawn it.
        self.player_map = tuple(getattr(world, "player_map", None) or self.key)
        # A world starts as a map load does, unless its objects carry their
        # load state (a FireRed snapshot fixture).
        if not getattr(world, "objects_loaded", False):
            self._load_map()
        self.signs = dict(getattr(world, "signs", {}) or {})
        # The open text box: pages still to show, the one shown, the yes/no
        # cursor and what ends the talk.
        self.pages: list[Page] = []
        self.page: Page | None = None
        self.cursor_yes = True
        # gBattleOutcome keeps the last battle's result until the next one.
        self.battle_outcome = getattr(world, "battle_outcome", 0)
        self.frames = 0
        # A door being walked into: (its warp, the frame the map changes).
        self.pending_warp: tuple[dict, int] | None = None
        # Wild encounters: each map's land table [(species, min level, max
        # level, rate)] and encounter rate; the wild generator's state (a
        # new game seeds it with one Random(), pret new_game.c
        # ResetMenuAndMonGlobals -> SeedWildEncounterRng).
        self.encounters = dict(getattr(world, "encounters", None) or {})
        self.encounter_rates = dict(
            getattr(world, "encounter_rates", None) or {})
        wild = getattr(world, "wild", None)
        self.wild = (copy.deepcopy(wild) if wild is not None
                     else WildEncounterData(rng_state=rng.next() if hasattr(
                         rng, "next") else 0))
        self.repel_steps = getattr(world, "repel_steps", 0)
        start_party = getattr(world, "start_party", None)
        if start_party and not self.party:
            from .battle import create_mon
            self.mons = [create_mon(species, level, rng)
                         for species, level in start_party]
            self._sync_party()
        # The battle hook (see the class docstring): Track A's WildBattle
        # runs the battle. Until the hook clears ``wild_mon`` the player is
        # frozen, as in the real game. Wiring, not game state: snapshot()
        # leaves it out.
        self.on_wild_encounter = (start_wild_battle if self.mons is not None
                                  else None)
        self.wild_mon = None
        # A live battle (Track A's WildBattle or TrainerBattle): its text
        # lines still to show, which screen is up ("text", "action",
        # "moves"), the menu cursors and the quest trainer being fought.
        self.battle = None
        self.battle_lines: list[str] = []
        self.battle_ui = "text"
        # The battle message printer (pret text.c RenderText): the pages of
        # the line being printed (split at \p), which one shows (1-based),
        # the page itself (started frame and A/B taps), the frame the next
        # line starts by itself, and whether a page break waits for A/B.
        self.battle_pages: list[str] = []
        self.battle_page: BattlePage | None = None
        self.battle_page_no = 1
        self.battle_next_at: int | None = None
        self.battle_waiting = False
        self.action_cursor = (0, 0)
        self.move_cursor = 0
        self.battle_person = None
        # The start of the battle in progress (sim.battle_start.BattleStart):
        # bookkeeping for a search that must replay the battle; no mechanic
        # reads it.
        self.battle_start = None
        # The yes/no box ("Use next POKéMON?", the SHIFT question) and the
        # in-battle party screen (sim.screens): the box's cursor, the
        # screen, gBattlePartyCurrentOrder (None when it was not measured),
        # when a closing screen is done and the ui it leaves, how many of
        # the battle text's last lines show with ANSWER_COMM, and the
        # communication byte of the others.
        self.yesno_cursor = 0
        self.screen: PartyScreen | None = None
        self.bag_screen: BagScreen | None = None
        self.battle_order: list[int] | None = None
        self.closing_until = 0
        self.closing_next = "action"
        # A battle answer held until the party screen's close is over: the
        # SHIFT screen's CANCEL starts the trainer's next message only after
        # the measured close (PARTY_SHIFT_CANCEL_FRAMES), so the text's own
        # clock starts then, not at the B press.
        self.closing_after: tuple[str, int, int] | None = None
        self.menu_tail = 0
        self.line_comm = 4
        # The field START/bag/party menus (RunConfig.field_items). Their
        # cursors persist in the game (start_menu.c sStartMenuCursorPos,
        # item_menu.c gBagMenuState, party_menu.c gPartyMenu.slotId).
        self.field_items = False
        self.field_menu: FieldMenu | None = None
        self.start_cursor = 0
        self.bag_pocket = 0
        self.bag_cursors: dict[int, int] = {}
        self.party_cursor = 0
        self.battles = 0  # battles begun, refused ones too (play_world's count)
        self.episode_end = None  # a SimEpisodeEnd cause, raised at the next input
        self.money = getattr(world, "money", 0)
        # Where a whiteout respawns the player (pret heal_location.c
        # SetWhiteoutRespawnWarpAndHealerNpc): (map key, x, y).
        self.respawn = getattr(world, "respawn", None)
        # Maps whose ON_TRANSITION script runs ``setrespawn`` (a world's
        # Pokemon Centers): map key -> respawn point.
        self.respawns = dict(getattr(world, "respawns", None) or {})
        # Overworld poison (pret field_poison.c): the step counter (its var
        # mod 5), the fainted mons still to announce, and the whiteout the
        # last whiteout page schedules.
        self.poison_steps = getattr(world, "poison_steps", 0)
        self.poison_queue: list[int] = []
        self.whiteout_applied = False
        text = getattr(world, "text", None)
        if text is not None:  # a snapshot taken with a box open
            self.page = text["page"]
            self.pages = list(text.get("rest", []))
            self.frames = text.get("frames", 0)

    def _objects_from_people(self) -> list[SimObject]:
        objects = []
        for index, ((key, x, y), person) in enumerate(
                sorted(self.world.people.items(),
                       key=lambda item: (item[0][0], item[0][1:]))):
            graphics = getattr(person, "graphics", None)
            objects.append(SimObject(
                local_id=getattr(person, "local_id", 0) or index + 1,
                x=x, y=y, map_key=tuple(key),
                graphics=0 if graphics is None else graphics,
                facing=FACING_CODES.get(getattr(person, "facing", "down"), 1),
                index=index + 1, person=person))
        return objects

    # -- reading ---------------------------------------------------------

    def typed(self) -> int:
        """Characters of the open page typed so far."""
        page = self.page
        if page.exact_typing:
            return page.printer(self.frames)[0]
        elapsed = self.frames - page.started - TEXT_START_FRAMES
        return max(0, elapsed // TEXT_FRAMES_PER_CHAR)

    def page_ready(self) -> bool:
        page = self.page
        if page is not None and page.exact_typing:
            return page.printer(self.frames)[1] is not None
        return page is not None and self.typed() >= len(page.text)

    @property
    def situation(self) -> str:
        if self.page is None:
            return "free"
        # The yes/no box opens once its question is typed.
        page = self.page
        if page.choice_dialogue:
            return "dialogue"
        if page.choice and page.exact_typing:
            done = page.printer(self.frames)[1]
            return "choice" if done is not None and \
                self.frames >= done + CHOICE_BOX_FRAMES else "dialogue"
        return "choice" if page.choice and self.page_ready() else "dialogue"

    def map_name(self, key=None) -> str:
        """The name read_state gives a map: ``state.MAP_NAMES`` (which
        ``worldgen.register`` extends), else ``map G,N``."""
        key = tuple(key or self.key)
        return _state.MAP_NAMES.get(key, NO_MAP_NAME.format(
            group=key[0], num=key[1]))

    def present(self) -> list[SimObject]:
        """Object events the game has loaded now, on any map (one left
        behind on the previous map stays until it is out of view)."""
        return [obj for obj in self.objects
                if obj.loaded and self._shown(obj)]

    def _shown(self, obj: SimObject) -> bool:
        person = obj.person
        return person is None or not hasattr(person, "present") \
            or person.present(self.quest_flags)

    def object_events(self) -> list[dict]:
        events = [{
            "index": self.player_index, "x": self.x, "y": self.y,
            "graphics": self.player_graphics, "local_id": LOCALID_PLAYER,
            "map_num": self.player_map[1], "map_group": self.player_map[0],
            "elevation": self.player_elevation,
            "facing": FACING_CODES[self.facing], "is_player": True,
            "invisible": False, "off_screen": False}]
        for obj in self.present():
            x, y = obj.coords()
            events.append({
                "index": obj.index, "x": x, "y": y,
                "graphics": obj.graphics, "local_id": obj.local_id,
                "map_num": obj.map_key[1], "map_group": obj.map_key[0],
                "elevation": self.object_elevation(obj), "facing": obj.facing,
                "is_player": False, "invisible": obj.invisible,
                "off_screen": obj.off_screen})
        return sorted(events, key=lambda event: event["index"])

    # -- object events (pret event_object_movement.c) ------------------------

    def _in_view(self, x: int, y: int) -> bool:
        """Inside the rectangle TrySpawnObjectEvents and
        RemoveObjectEventIfOutsideView use, in map tiles around the player."""
        return (self.x - VIEW_LEFT <= x <= self.x + VIEW_RIGHT
                and self.y - VIEW_UP <= y <= self.y + VIEW_DOWN)

    def _spawn_in_view(self) -> None:
        """TrySpawnObjectEvents: every template of this map in view, not
        hidden and not already loaded, takes the first free slot."""
        loaded = {(obj.map_key, obj.local_id) for obj in self.objects
                  if obj.loaded}
        for obj in sorted((obj for obj in self.objects
                           if obj.map_key == self.key),
                          key=lambda obj: obj.local_id):
            if (obj.map_key, obj.local_id) in loaded \
                    or not self._shown(obj) or not self._in_view(*obj.home):
                continue
            used = {self.player_index} | {other.index for other in
                                          self.objects if other.loaded}
            obj.index = next(slot for slot in range(OBJECT_EVENTS_COUNT)
                             if slot not in used)
            obj.x, obj.y = obj.home
            obj.facing = obj.spawn_facing
            obj.shift = (0, 0)
            obj.loaded = True
            loaded.add((obj.map_key, obj.local_id))

    def _remove_out_of_view(self) -> None:
        """RemoveObjectEventsOutsideView: an object goes when both where it
        stands and its template tile are out of view."""
        for obj in self.objects:
            if not obj.loaded:
                continue
            home = (obj.home[0] + obj.shift[0], obj.home[1] + obj.shift[1])
            if not self._in_view(*obj.coords()) and not self._in_view(*home):
                obj.loaded = False

    def _camera_moved(self) -> None:
        """UpdateObjectEventsForCameraUpdate, after every tile the camera
        moves with the player."""
        self._spawn_in_view()
        self._remove_out_of_view()

    def _load_map(self) -> None:
        """A warp or a map load: InitObjectEventsLocal (ResetObjectEvents,
        the player takes slot 0, then TrySpawnObjectEvents)."""
        for obj in self.objects:
            obj.loaded = False
        self.player_index = 0
        self.player_map = self.key
        # InitPlayerAvatar spawns the player at elevation 0; the first
        # frame's ObjectEventUpdateElevation sets the tile's.
        self.player_elevation = self.player_previous_elevation = ELEVATION_ANY
        self._settle_elevation(None)
        self._spawn_in_view()

    def state(self) -> dict:
        """The game as ``state.read_state()`` reports it."""
        menu = self.field_menu
        page = self.page
        if menu is not None:
            # The field menus (RunConfig.field_items) have no text box of
            # their own except the party screen's prompt and message.
            situation = menu.situation()
            text, source, ready = menu.text(), "field", True
            text_page, text_valid = 1, True
            callback2, start_window = menu.callback2(), 1
        else:
            ready = self.page_ready()
            text = None
            if page is not None:
                # A page still typing shows its typed part (read_state strips it).
                text = (page.shown(len(page.text)) if ready
                        else page.shown(self.typed())) or None
            source = "field" if page is not None else None
            if text and source == "field":
                # read_state: field text read while facing a sign is the sign's.
                dx, dy = DIRECTIONS[self.facing]
                if (self.x + dx, self.y + dy) in self.mapdata().get("signs", ()):
                    source = "sign"
            situation = self.situation
            text_page = page.page if page is not None else None
            text_valid = page is not None and page.valid
            callback2, start_window = 0, 0xFF
        return {
            "map_group": self.key[0], "map_num": self.key[1],
            "map_name": self.map_name(),
            "x": self.x, "y": self.y, "warp_x": 0, "warp_y": 0,
            "old_man_var": self.old_man_var,
            "player_name": self.player_name, "gender": self.gender,
            "rival_name": self.rival_name,
            "party": copy.deepcopy(self.party),
            "battle": None,
            "bag": copy.deepcopy(self.bag),
            "object_events": self.object_events(),
            "in_battle": False,
            "situation": situation,
            "battle_main_func": 0, "battle_communication": 0,
            "battle_outcome": self.battle_outcome,
            "start_menu_window": start_window,
            "start_menu_cursor": self.start_cursor,
            "party_menu_slot": (self.party_cursor
                                if menu is not None and menu.kind == "party"
                                else 0),
            "choice_box": situation == "choice",
            "callback2": callback2,
            "text_state": (1 if page is not None or menu is not None
                           and menu.kind == "party" else 0),
            "text_active": page is not None or menu is not None
                           and menu.kind == "party",
            "text": text, "text_source": source,
            "text_page": text_page,
            "text_valid": text_valid,
            "text_ready": ready,
            "flags": dict(self.flags),
            "badges": list(self.badges),
        } | self._battle_screen()

    def _battle_screen(self) -> dict:
        """The fields read_state reads differently while a battle runs."""
        if self.battle is None:
            return {}
        if self.battle_ui == "closing":
            if self.frames < self.closing_until:
                raise SimUnsupported(
                    "a read while the party screen closes (the battle "
                    "screen reshows on frames that are not modelled)")
            self._finish_closing()
        ui = self.battle_ui
        situation, comm = BATTLE_SITUATIONS.get(ui), BATTLE_COMMUNICATION.get(ui)
        callback2, party, page, ready = BATTLE_CALLBACK2, None, 1, True
        if ui == "text":
            self._battle_text_update(self.frames)
            text = None
            if self.battle_page is not None:
                shown, done = self.battle_page.progress(self.frames)
                text = self.battle_page.text[:shown].strip() or None
                page, ready = self.battle_page_no, done is not None
            answered = len(self.battle_lines) <= self.menu_tail
            # The prompt's own message is the last line; before it prints,
            # the battle text still shows as battle (the generator has
            # already set `prompt`, but its box is not up yet). The nickname
            # question keeps reading as battle while it types (comm 4): its
            # box opens only after the text is done (_battle_text_progress).
            prompt = (self.battle.prompt in ("next", "shift")
                      and len(self.battle_lines) == 1)
            comm = ANSWER_COMM if answered or prompt else self.line_comm
        elif ui == "yesno":
            text = self.battle_pages[-1] if self.battle_pages \
                else self.battle_lines[0]
            # The battle's yes/no box is a choice (the harness reads it as
            # one: the drawn box over the message window, not the action
            # menu, which shares the communication byte).
            situation, comm = "choice", ANSWER_COMM
            page = len(self.battle_pages) or 1
        elif ui == "action":
            text = f"What will\n{self.battle.active[0].mon.name} do?"
        elif ui == "party":
            shown = self.screen.fields(self.frames)
            situation, comm, callback2 = (shown.situation, shown.comm,
                                          shown.callback2)
            text = self.screen_text if shown.text == "keep" else shown.text
            page = shown.page
            if shown.order == "battle":
                party = [self.party[index] for index in self.screen.order]
        elif ui == "bag":
            shown = self.bag_screen.fields(self.frames)
            situation, comm, callback2 = (shown.situation, shown.comm,
                                          shown.callback2)
            text, page, ready = None, None, False
        else:
            text = None  # the move window's text (unverified, Task I2)
        screen = {
            "battle": self.battle.battle_state(), "in_battle": True,
            "situation": situation,
            "battle_main_func": BATTLE_MAIN_FUNC,
            "battle_communication": comm,
            "callback2": callback2, "choice_box": ui == "yesno",
            "text_state": BATTLE_TEXT_STATE, "text_active": True,
            "text": text, "text_source": "battle",
            "text_page": page if text or ui == "party" else None,
            # The action menu's prompt is not printed from the battle text
            # buffer: _visible_page finds the printer outside it (invalid).
            "text_valid": (text is not None and ui != "action")
                          or ui == "party",
            "text_ready": ready,
        }
        if self.battle.outcome == "ran":  # set when the escape resolves
            screen["battle_outcome"] = OUTCOME_CODES["ran"]
        if party is not None:
            screen["party"] = copy.deepcopy(party)
        return screen

    # -- map geometry ----------------------------------------------------

    def mapdata(self, key=None) -> dict:
        return self.maps.get(tuple(key or self.key)) or MAPS[tuple(key or self.key)]

    def behavior(self, x: int, y: int, key=None) -> int:
        """The tile's metatile behaviour. A map without a behaviour grid (a
        generated world) has its warps' behaviours, ``G`` tall grass and 0
        (MB_NORMAL) elsewhere: its signs are behaviour 0, face-and-press-A
        signs as 25 FireRed signs are, never walk-into signposts."""
        data = self.mapdata(key)
        grid = data.get("behaviors")
        if grid is not None:
            return grid[y][x]
        for warp in data["warps"]:
            if (warp["x"], warp["y"]) == (x, y):
                return _int(warp.get("behavior", 0))
        if data["terrain"][y][x] == "G":
            return MB_TALL_GRASS
        return 0

    def encounter_type(self, x: int, y: int, key=None) -> int:
        """The tile's metatile encounter type (a world's ``G`` is grass)."""
        data = self.mapdata(key)
        grid = data.get("encounter_types")
        if grid is not None:
            return grid[y][x]
        return (TILE_ENCOUNTER_LAND if data["terrain"][y][x] == "G"
                else TILE_ENCOUNTER_NONE)

    def elevation(self, x: int, y: int, key=None) -> int:
        """The tile's elevation (map block bits 12-15); a map without an
        elevation grid is all DEFAULT_ELEVATION."""
        grid = self.mapdata(key).get("elevations")
        return DEFAULT_ELEVATION if grid is None else grid[y][x]

    def _settle_elevation(self, before: tuple[int, int] | None) -> None:
        """ObjectEventUpdateElevation for the player, standing on its tile
        after a move from ``before`` (None: placed, as after a warp): the
        tile's elevation, unless either tile is a bridge (15); the last
        elevation other than 0 and 15 is kept as previousElevation."""
        here = self.elevation(self.x, self.y)
        if ELEVATION_BRIDGE in (here, self.elevation(*before)
                                if before is not None else here):
            return
        self.player_elevation = here
        if here != ELEVATION_ANY:
            self.player_previous_elevation = here

    def object_elevation(self, obj: SimObject) -> int:
        """A standing object's elevation: its tile's, unless that is a
        bridge (ObjectEventUpdateElevation runs every frame)."""
        x, y = obj.x, obj.y
        data = self.mapdata(obj.map_key)
        if not (0 <= x < data["width"] and 0 <= y < data["height"]):
            return obj.elevation
        here = self.elevation(x, y, obj.map_key)
        return obj.elevation if here == ELEVATION_BRIDGE else here

    def _collides(self, direction: str, tx: int, ty: int, key=None) -> bool:
        """GetCollisionAtCoords for the player stepping onto ``(tx, ty)`` of
        map ``key`` (the current map if None): the collision bits, a
        directional wall on either tile (IsMetatileDirectionallyImpassable),
        an elevation mismatch, or a loaded object on the tile ahead."""
        data = self.mapdata(key)
        if data["collision"][ty][tx] == "1":
            return True
        if direction in BLOCKED_SIDES.get(self.behavior(self.x, self.y), ()) \
                or OPPOSITE[direction] in BLOCKED_SIDES.get(
                    self.behavior(tx, ty, key), ()):
            return True
        elevation = self.elevation(tx, ty, key)
        if self.player_elevation != ELEVATION_ANY and elevation not in (
                ELEVATION_ANY, ELEVATION_BRIDGE) \
                and elevation != self.player_elevation:
            return True
        dx, dy = DIRECTIONS[direction]
        return any(obj.coords() == (self.x + dx, self.y + dy)
                   and _compatible(self.player_elevation,
                                   self.object_elevation(obj))
                   for obj in self.present())

    def object_at(self, x: int, y: int) -> SimObject | None:
        """The loaded object an A press facing ``(x, y)`` talks to
        (GetInFrontOfPlayerPosition, GetObjectEventIdByPosition; visibility
        is not checked)."""
        elevation = (self.player_previous_elevation
                     if self.elevation(self.x, self.y) != ELEVATION_ANY
                     else ELEVATION_ANY)
        return next((obj for obj in self.present()
                     if obj.coords() == (x, y)
                     and _compatible(elevation, self.object_elevation(obj))),
                    None)

    def _connection(self, direction: str) -> dict | None:
        return next((conn for conn in self.mapdata()["connections"]
                     if conn["direction"] == direction), None)

    # -- input -----------------------------------------------------------

    def walk(self, direction: str) -> None:
        """One held d-pad step: turn to face it, then move one tile if the
        way is open (pret field_player_avatar.c PlayerNotOnBikeMoving,
        CheckForObjectEventCollision; field_control_avatar.c)."""
        self.end_episode_if_due()
        if self.page is not None or self.pending_warp is not None \
                or self.wild_mon is not None or self.battle is not None:
            return
        turned = direction != self.facing
        self.facing = direction
        if turned:
            # Held from a standstill facing elsewhere, the player turns in
            # place first, and the turn ends on a tile centre: the signpost
            # and wild encounter checks run there too (FieldGetPlayerInput
            # sets checkStandardWildEncounter at T_TILE_CENTER; measured on
            # the emulator: two encounter checks for a reversing step). A
            # turn is no step: the step-count script (poison) does not run
            # (tookStep needs runningState MOVING).
            self._step_done(stepped=False)
            if self.page is not None or self.wild_mon is not None \
                    or self.battle is not None:
                return
        # Standing on an arrow or stair warp and pressing its way warps
        # (TryArrowWarp).
        here = self.behavior(self.x, self.y)
        if (ARROW_WARPS.get(here) == direction
                or STAIR_WARPS.get(here) == direction) and \
                self._warp_at(self.x, self.y):
            self._warp(self._warp_at(self.x, self.y))
            return
        dx, dy = DIRECTIONS[direction]
        nx, ny = self.x + dx, self.y + dy
        data = self.mapdata()
        if not (0 <= nx < data["width"] and 0 <= ny < data["height"]):
            self._cross(direction, nx, ny)
            return
        ahead = self.behavior(nx, ny)
        if direction == "up" and ahead == MB_WARP_DOOR and self._warp_at(nx, ny):
            before = (self.x, self.y)
            self.x, self.y = nx, ny
            self._camera_moved()
            self._settle_elevation(before)
            self.pending_warp = (self._warp_at(nx, ny),
                                 self.frames + DOOR_ENTRY_FRAMES)
            return
        if LEDGES.get(ahead) == direction:
            self._jump(direction)
            return
        if self._collides(direction, nx, ny):
            self._walk_into_sign()
            return
        before = (self.x, self.y)
        self.x, self.y = nx, ny
        self._camera_moved()
        self._settle_elevation(before)
        warp = self._warp_at(nx, ny)
        if warp is not None and self.behavior(nx, ny) in STEP_WARPS:
            self._warp(warp)
            return
        self._step_done()

    def _step_done(self, stepped: bool = True) -> None:
        """The player reached a tile centre after a step (pret
        ProcessPlayerFieldInput with checkStandardWildEncounter): on a step
        the step-count script first (poison), then a walk-into signpost,
        then the wild encounter check.

        ``stepped`` is False on a turn (tookStep needs runningState MOVING,
        so the step-count script does not run): the poison counter only
        counts real steps. A warp is handled before this and a ledge jump
        counts (see _jump)."""
        if stepped and self._poison_step():
            return  # EventScript_FieldPoison took over: no sign or encounter
        self._walk_into_sign()
        self._wild_step()

    # -- overworld poison (pret src/field_poison.c) ---------------------------

    def _party_structs(self) -> list:
        """The party as the game's mons: the battle.Mon records, or the
        party dicts of a FireRed fixture."""
        return self.mons if self.mons is not None else self.party

    def _mon_present(self, mon) -> bool:
        """IsMonValidSpecies / MON_DATA_SANITY_HAS_SPECIES: a real mon, not
        an egg or an empty slot."""
        if self.mons is not None:
            return True
        return mon.get("name") not in (None, "EGG")

    def _mon_hp(self, mon) -> int:
        return mon.hp if self.mons is not None else mon["hp"]

    def _mon_status(self, mon) -> int:
        return mon.status if self.mons is not None else mon["status"]

    def _mon_name(self, mon) -> str:
        """The nickname the faint text uses (GetMonData MON_DATA_NICKNAME,
        StringGet_Nickname)."""
        if self.mons is not None:
            return mon.nickname or SPECIES[mon.species]["name"]
        return mon.get("nickname") or mon.get("name") or "?"

    def _set_mon(self, mon, *, hp: int | None = None,
                 status: int | None = None) -> None:
        """SetMonData for HP or status, kept in the party read_state shows."""
        if self.mons is not None:
            if hp is not None:
                mon.hp = hp
            if status is not None:
                mon.status = status
            self._sync_party()
        else:
            if hp is not None:
                mon["hp"] = hp
            if status is not None:
                mon["status"] = status
                mon["status_label"] = _state.status_label(status)

    @staticmethod
    def _is_poisoned(status: int) -> bool:
        """GetAilmentFromStatus == AILMENT_PSN (poison or bad poison)."""
        from .battle import STATUS1_PSN_ANY
        return bool(status & STATUS1_PSN_ANY)

    def _poison_field_effect(self) -> tuple[int, int]:
        """DoPoisonFieldEffect: every party mon with a species whose ailment
        is poison loses 1 HP (0 or 1 HP: it faints). Returns (fainted,
        poisoned); the mosaic effect (fldeff_poison.c) is visual only."""
        fainted = poisoned = 0
        for mon in self._party_structs():
            if not self._mon_present(mon) or \
                    not self._is_poisoned(self._mon_status(mon)):
                continue
            hp = self._mon_hp(mon)
            hp = hp - 1 if hp else 0
            if hp == 0:
                fainted += 1
            self._set_mon(mon, hp=hp)
            poisoned += 1
        return fainted, poisoned

    def _poison_step(self) -> bool:
        """UpdatePoisonStepCounter: the counter runs on every step (no secret
        base in a world); on its wrap the field effect, and if that fainted a
        mon EventScript_FieldPoison starts (True, so the step's sign and wild
        encounter checks do not run).

        The mosaic effect is not modelled (no harness field changes)."""
        self.poison_steps = (self.poison_steps + 1) % POISON_STEP_PERIOD
        if self.poison_steps:
            return False
        fainted, _poisoned = self._poison_field_effect()
        if not fainted:
            return False
        self.poison_queue = [
            index for index, mon in enumerate(self._party_structs())
            if self._mon_present(mon) and self._mon_hp(mon) == 0
            and self._is_poisoned(self._mon_status(mon))]
        self._show(self._faint_pages(FIELD_PAGE_FIRST))
        return True

    def _faint_pages(self, first_frames: int) -> list[Page]:
        """The next "{nick} fainted…" box: FaintFromFieldPoison clears the
        mon's status and names it, then the two pages (the second empty,
        which its own A dismisses)."""
        index = self.poison_queue.pop(0)
        mon = self._party_structs()[index]
        self._set_mon(mon, status=0)
        return [
            Page(text=f"{self._mon_name(mon)} fainted…", page=1,
                 exact_typing=True, first_frames=first_frames),
            Page(text="", page=2, blank=True, exact_typing=True,
                 first_frames=FIELD_PAGE_FIRST, script="poison_next"),
        ]

    def _whiteout_pages(self) -> list[Page]:
        """white_out.inc EventScript_FieldWhiteOut: checkmoney picks the text
        (Text_WhitedOutLostMoney with the money loss in STR_VAR_1, else
        Text_WhitedOut); its last page then holds through the fade and the
        warp."""
        player = self.player_name
        if self.money >= 1:
            texts = [f"{player} is out of usable\nPOKéMON!",
                     f"{player} panicked and lost ¥{self._whiteout_money()}…",
                     "… … … …",
                     f"{player} whited out!"]
        else:
            texts = [f"{player} is out of usable\nPOKéMON!",
                     f"{player} whited out!"]
        pages = [
            Page(text=text, page=number + 1, exact_typing=True,
                 first_frames=(FIELD_MONEY_MSG_FIRST if number == 0
                               else FIELD_PAGE_FIRST))
            for number, text in enumerate(texts)]
        pages[-1].whiteout = True
        pages[-1].sticky = True
        return pages

    def _field_script(self, name: str) -> list[Page]:
        """The script commands after a page (Page.script), as the pages they
        put up: Task_TryFieldPoisonWhiteOut's next fainted mon, then
        EventScript_FieldWhiteOut when the whole party is down."""
        if name != "poison_next":
            raise SimUnsupported(f"the field script {name} is not ported")
        if self.poison_queue:
            return self._faint_pages(FIELD_MSG_FIRST)
        if all(not self._mon_present(mon) or self._mon_hp(mon) == 0
               for mon in self._party_structs()):
            return self._whiteout_pages()
        return []

    def _ability_effect(self) -> int:
        """GetAbilityEncounterRateModType: 1 for a lead with STENCH, 2 for
        ILLUMINATE. The party record has no personality bit, so a lead whose
        species may have either and something else is left out."""
        if not self.party:
            return 0
        abilities = SPECIES[self.party[0]["species"]]["abilities"]
        effects = {ABILITY_STENCH: 1, ABILITY_ILLUMINATE: 2}
        possible = {effects.get(ability, 0) for ability in abilities if ability}
        if len(possible) > 1:
            raise SimUnsupported(
                "a lead that may have STENCH or ILLUMINATE is not ported")
        return possible.pop() if possible else 0

    def _encounter_cooldown(self, encounter_type: int, rate: int | None,
                            ability: int) -> bool:
        """HandleWildEncounterCooldown (no flutes or CLEANSE TAG)."""
        if encounter_type != TILE_ENCOUNTER_LAND or rate is None:
            return False
        min_steps = (0 if rate >= NO_COOLDOWN_RATE else MAX_COOLDOWN
                     if rate < 10 else MAX_COOLDOWN - rate // 10)
        percent = COOLDOWN_PERCENT
        if ability == 1:
            min_steps, percent = min_steps * 2, percent // 2
        elif ability == 2:
            min_steps, percent = min_steps // 2, percent * 2
        if self.wild.steps >= min_steps:
            return True
        self.wild.steps = (self.wild.steps + 1) & 0xFF
        return self.rng.next() % 100 < percent

    def _rate_test(self, rate: int, ability: int) -> bool:
        """DoWildEncounterRateTest on foot (no bike, flute or CLEANSE TAG)."""
        rate = rate * 16 + self.wild.rate_buff * 16 // 200
        if ability == 1:
            rate //= 2
        elif ability == 2:
            rate *= 2
        rate = min(rate, MAX_ENCOUNTER_RATE)
        return self.wild.random() % MAX_ENCOUNTER_RATE < rate

    def _add_rate_buff(self, rate: int) -> None:
        """AddToWildEncounterRateBuff."""
        self.wild.rate_buff = (0 if self.repel_steps
                               else (self.wild.rate_buff + rate) & 0xFFFF)

    def _wild_step(self) -> None:
        """TryStandardWildEncounter on the tile stepped onto (land only; no
        roamers; REPEL's step counter and its wore-off script are not
        ported, so ``repel_steps`` must be 0)."""
        if self.repel_steps:
            raise SimUnsupported("REPEL steps are not ported")
        behavior = self.behavior(self.x, self.y)
        encounter_type = self.encounter_type(self.x, self.y)
        table = self.encounters.get(self.key)
        rate = self.encounter_rates.get(self.key) if table else None
        ability = (self._ability_effect()
                   if encounter_type == TILE_ENCOUNTER_LAND and rate is not None
                   else 0)  # read only past the cooldown's early returns
        started = False
        if self._encounter_cooldown(encounter_type, rate, ability):
            started = self._standard_wild_encounter(behavior, table, rate,
                                                    ability)
        if started:
            self.wild.rate_buff = 0
            self.wild.steps = 0
        self.wild.prev_behavior = behavior

    def _standard_wild_encounter(self, behavior: int, table: list,
                                 rate: int, ability: int) -> bool:
        """StandardWildEncounter for a land tile, then TryGenerateWildMon and
        GenerateWildMon (make_wild draws the nature, personality and IVs)."""
        from .battle import make_wild
        if self.wild.prev_behavior != behavior \
                and not self.rng.next() % 100 < GLOBAL_DICE_PERCENT:
            return False
        if not self._rate_test(rate, ability):
            self._add_rate_buff(rate)
            return False
        # A land table has one entry per slot of LAND_SLOT_RATES; each
        # entry's own rate field is ignored, as the game's slot rates are
        # fixed (pret ChooseWildMonIndex_Land).
        if len(table) != len(LAND_SLOT_RATES):
            raise ValueError(f"a land encounter table has {len(table)} "
                             f"entries, not {len(LAND_SLOT_RATES)}")
        slot = land_slot(self.rng.next() % 100)
        species, low, high, _ = table[slot]
        low, high = min(low, high), max(low, high)
        level = low + self.rng.next() % (high - low + 1)
        if self.on_wild_encounter is None:
            raise SimUnsupported(
                "a wild encounter started with no battle hook: set "
                "SimGame.on_wild_encounter before walking in grass")
        from .battle import Refused
        try:
            self.wild_mon = make_wild(species, level, self.rng)
        except Refused as exc:
            raise SimUnsupported(f"battle: {exc}") from exc
        self.on_wild_encounter(self, self.wild_mon, slot)
        return True

    def _whiteout_money(self) -> int:
        """ComputeWhiteOutMoneyLoss: the party's highest level * 4 * the
        badge multiplier, capped at the money held."""
        top = max([mon["level"] for mon in self.party] + [1])
        return min(self.money, top * 4 * WHITEOUT_MONEY_MULTIPLIERS[
            sum(map(bool, self.badges))])

    def _restore_party(self) -> None:
        """HealPlayerParty: full HP and PP, no status, in the party records
        and in read_state's party."""
        if self.mons is not None:
            self._heal_party()
        for mon in self.party:
            mon["hp"] = mon["max_hp"]
            mon["status"] = 0
            mon["status_label"] = _state.status_label(0)
            for move in mon["moves"]:
                move["pp"] = move["max_pp"]

    def _warp_respawn(self) -> None:
        """Warp to the respawn point (CB2_WhiteOut -> DoWhiteOut ->
        Overworld_SetWhiteoutRespawnPoint, WarpIntoMap)."""
        if self.respawn is None:
            raise SimUnsupported("no respawn point is known")
        key, x, y = self.respawn
        self.key, self.x, self.y = tuple(key), x, y
        self._load_map()

    def _whiteout_apply(self) -> None:
        """DoWhiteOut at the warp frame of a field whiteout: money, heal,
        warp. The box and facing stay until the box clears
        (FIELD_WHITEOUT_CLEAR)."""
        self.money -= self._whiteout_money()
        self._restore_party()
        self._warp_respawn()
        self._blackout_over()
        if self.play_on:
            self.page, self.pages, self.whiteout_applied = None, [], False

    def _blackout_over(self) -> None:
        self.blackouts += 1
        if not self.play_on:
            self.episode_end = "whiteout"

    def whiteout(self) -> int:
        """pret overworld.c DoWhiteOut after a lost battle: lose money
        (ComputeWhiteOutMoneyLoss), heal the party (HealPlayerParty), warp
        to the respawn point facing north (CB2_WhiteOut). Returns the money
        lost. The "scurried back home" text and the healer's script that
        follow are scripted cutscenes and not ported."""
        lost = self._whiteout_money()
        self.money -= lost
        self._restore_party()
        self.page, self.pages = None, []
        self.wild_mon = None
        self.pending_warp = None
        self._warp_respawn()
        self.facing = "up"
        return lost

    def _jump(self, direction: str) -> None:
        """A ledge facing the way the player walks: a two-tile jump
        (ShouldJumpLedge, PlayerJumpLedge; the landing tile is not
        checked). The camera moves a tile at a time. The jump still counts a
        step for the poison counter: DoForcedMovement sets runningState
        MOVING and the jump ends at a tile centre (the forced flag's state
        at that frame is not measured, so this is pret-read, not compared)."""
        dx, dy = DIRECTIONS[direction]
        before = (self.x, self.y)
        for _ in range(2):
            self.x, self.y = self.x + dx, self.y + dy
            self._camera_moved()
        self._settle_elevation(before)
        self._step_done()

    def hold(self, direction: str, steps: int) -> None:
        """A direction held for ``steps`` tile-walks: stops at a warp, a
        text box or a wall."""
        for _ in range(steps):
            before = (self.key, self.x, self.y)
            self.walk(direction)
            if self.page is not None or (self.key, self.x, self.y) == before \
                    or self.key != before[0]:
                return

    def advance(self, frames: int) -> None:
        """Game time passes; a door being walked into warps on time."""
        self.frames += frames
        if self.pending_warp is not None and \
                self.frames >= self.pending_warp[1]:
            warp, _ = self.pending_warp
            self.pending_warp = None
            self._warp(warp)
        if self.battle is not None:
            self._battle_text_update(self.frames)
        self._whiteout_progress()
        page = self.page
        done = page.printer(self.frames)[1] if page is not None \
            and page.fanfare else None
        if done is not None and self.frames >= done + page.fanfare:
            self._apply(page)
            self._show(self.pages, done + page.fanfare)

    def _whiteout_progress(self) -> None:
        """The field whiteout: once the last whiteout page is done,
        DoWhiteOut's result (money, heal, respawn) is applied and the
        episode ends at the next input. The fade and CB2_WhiteOut's
        120-frame wait before the warp are not modelled (their frame is not
        exact, see the constants)."""
        page = self.page
        if self.whiteout_applied or page is None or not page.whiteout:
            return
        if page.printer(self.frames)[1] is not None:
            self.whiteout_applied = True
            self._whiteout_apply()

    def press(self, key: str, frames: int = 2) -> None:
        """A button tap."""
        self.end_episode_if_due()
        if self.battle is not None:
            self._battle_press(key, frames)
            return
        if self.pending_warp is not None or self.wild_mon is not None:
            return  # frozen while a door warp or a wild battle runs
        if self.field_menu is not None:
            self.field_menu.press(key, self)
            return
        if key == "start" and self.field_items and self.page is None:
            self.field_menu = FieldMenu()
            return
        page = self.page
        if key in DIRECTIONS:
            if page is not None and page.choice and self.box_open():
                if key in ("up", "down"):
                    self.cursor_yes = key == "up"
            elif self.situation == "choice":
                self.cursor_yes = key == "up" if key in ("up", "down") \
                    else self.cursor_yes
            elif page is None:
                # A one-frame tap turns in place; turning north or south to
                # face a walk-into signpost opens it (measured on the
                # emulator), which is refused.
                self.facing = key
                self._walk_into_sign()
            return
        if key not in ("a", "b"):
            return
        if page is not None and page.exact_typing:
            page.presses.append((self.frames, frames))
        if page is None:
            if key == "a":
                self._interact()
            return
        if not self.page_ready() or page.fanfare or page.choice \
                and not self.box_open():
            # A while a page types only speeds it up for the press; through
            # a fanfare or before the yes/no box shows it does nothing.
            return
        if page.sticky:
            return  # the whiteout page: its box waits for the warp
        if page.choice:
            if key == "b" and not page.no_on_b:
                return
            answer_yes = self.cursor_yes and key == "a"
            self._apply(page)  if answer_yes else None
            self._show((page.yes if answer_yes else page.no) + self.pages)
            self.cursor_yes = True
            return
        delay = page.next_delay
        self._apply(page)
        if page.script:
            self.pages = self._field_script(page.script) + self.pages
        self._show(self.pages, self.frames + delay if delay else None)

    def box_open(self) -> bool:
        """The yes/no box is up: the page is typed and its box has shown
        (2 frames after the last character, measured; pret text.c's box
        appears then, and a key before it does nothing)."""
        page = self.page
        if page is None or not page.choice or not self.page_ready():
            return False
        if page.exact_typing:
            done = page.printer(self.frames)[1]
            return done is not None and self.frames >= done + CHOICE_BOX_FRAMES
        return True

    # -- effects ---------------------------------------------------------

    def _show(self, pages: list[Page], started: int | None = None) -> None:
        pages = list(pages)
        while pages and not pages[0].text and not pages[0].blank:
            self._apply(pages.pop(0))
        self.page = pages[0] if pages else None
        self.pages = pages[1:]
        if self.page is not None:
            self.page.started = self.frames if started is None else started
            if self.page.heal_wait:
                count = self.party_count()
                if count == 0:
                    # PlaceBalls never reaches sNumMons == 0 with no mons:
                    # the real effect never ends.
                    raise SimUnsupported(
                        "the nurse's heal effect with an empty party is not "
                        "ported")
                self.page.fanfare = HEAL_WAIT_FRAMES + HEAL_WAIT_PER_MON * (
                    count - 1)

    def party_count(self) -> int:
        """CalculatePlayerPartyCount: the party mons, eggs aside (an egg's
        name is EGG in the party record)."""
        return sum(1 for mon in self.party if mon.get("name") != "EGG")

    def _apply(self, page: Page) -> None:
        if page.heals:
            self._heal_party()
        if page.names_mon and not self.play_on:
            raise SimUnsupported(
                "the naming screen (YES to a nickname) is not ported")
        if page.gives_mon:
            self._give_mon(page.gives_mon)
        if page.trainer is not None:
            self._start_trainer_battle(page.trainer)
        if page.gives:
            self.add_item(*page.gives)
        if page.takes:
            self.remove_item(*page.takes)
        if page.party_add:
            self.party.append(copy.deepcopy(page.party_add))
        if page.sets_flag:
            self.quest_flags.add(page.sets_flag)
        if page.game_flags:
            self.flags.update(page.game_flags)

    def _give_mon(self, gift: str) -> None:
        """script_pokemon_util.c ScriptGiveMon: CreateMon (random IVs, the
        player's OT ID), then GiveMonToPlayer into the party."""
        from .battle import create_mon
        if self.mons is None:
            raise SimUnsupported("a mon gift needs the party's Mon records")
        if len(self.mons) >= PARTY_SIZE:
            raise SimUnsupported(
                "a mon gift with a full party (sent to the PC) is not ported")
        _, name, level = gift.split(":")
        species = next(number for number, info in SPECIES.items()
                       if info["name"] == name)
        self.mons.append(create_mon(species, int(level), self.rng))
        self._sync_party()

    def add_item(self, name: str, quantity: int) -> None:
        slots = self.bag[pocket_of(name)]
        slot = next((slot for slot in slots if slot["name"] == name), None)
        if slot is None:
            slots.append({"item": ITEM_IDS[name], "name": name,
                          "quantity": quantity})
        else:
            slot["quantity"] += quantity

    def remove_item(self, name: str, quantity: int) -> None:
        slots = self.bag[pocket_of(name)]
        slot = next(slot for slot in slots if slot["name"] == name)
        slot["quantity"] -= quantity
        if slot["quantity"] <= 0:
            slots.remove(slot)

    def start_options(self) -> list[str]:
        """start_menu.c SetUpStartMenu_NormalField: the flags decide which
        entries exist, then the fixed order."""
        options = []
        if self.flags.get("pokedex"):
            options.append("POKéDEX")
        if self.flags.get("starter"):
            options.append("POKéMON")
        return options + ["BAG", "PLAYER", "SAVE", "OPTION", "EXIT"]

    def field_use_item(self, name: str, slot: int) -> str:
        """party_menu.c ItemUseCB_MedicineStep for one party slot: apply the
        item, take one from the bag, return the message the screen shows."""
        from ..items import STATUS_ANY, heal as item_heal
        mon = self.party[slot]
        hp, max_hp, status = mon["hp"], mon["max_hp"], mon["status"]
        new_hp, new_status, healed, cured, usable = item_heal(
            name, hp, max_hp, status)
        if not usable:
            return "It won't have any effect."
        if self.mons is not None:
            target = self.mons[slot]
            target.hp, target.status = new_hp, new_status
            self._sync_party()
        else:
            mon["hp"], mon["status"] = new_hp, new_status
            mon["status_label"] = _state.status_label(new_status)
        self.remove_item(name, 1)
        nickname = self._mon_name(
            self.mons[slot] if self.mons is not None else mon)
        if healed:
            return f"{nickname}'s HP was restored\nby {healed} point(s)."
        if (cured & STATUS_ANY) == STATUS_ANY:
            return f"{nickname} became healthy."
        for bits, word in ((0x8 | 0x80, "poisoning"), (0x7, "sleep"),
                           (0x10, "burn"), (0x20, "freeze"),
                           (0x40, "paralysis")):
            if cured & bits:
                return f"{nickname} was cured of {word}."
        return f"{nickname} was cured."

    def _interact(self) -> None:
        """A pressed facing a person or a sign (TryStartInteractionScript)."""
        dx, dy = DIRECTIONS[self.facing]
        tx, ty = self.x + dx, self.y + dy
        obj = self.object_at(tx, ty)
        if obj is None and self.behavior(tx, ty) == MB_COUNTER:
            # GetInteractedObjectEventScript: a counter in front, look for the
            # person on its other side (the nurse behind the counter).
            obj = self.object_at(tx + dx, ty + dy)
        if obj is not None:
            pages = (obj.pages() if callable(obj.pages)
                     else obj.pages if obj.pages is not None
                     else person_pages(obj.person, self.quest_flags,
                                       self.player_name)
                     if obj.person is not None else [])
            self._show(copy.deepcopy(pages))
            return
        sign = self.signs.get((self.key, tx, ty))
        if sign is not None:
            self._show(copy.deepcopy(_pages(sign)))

    def _walk_into_sign(self) -> None:
        """A step, a push or a turn facing north or south into a signpost
        would open it (pret field_control_avatar.c
        TrySetUpWalkIntoSignpostScript). On the emulator its text starts on
        a free-running 32-frame countdown whose phase at map load is unknown
        (sim_runner_check ``sign_timing``), so the open cannot be timed
        exactly and is refused. Generated worlds have no such signposts."""
        if self.facing not in ("up", "down"):
            return
        dx, dy = DIRECTIONS[self.facing]
        tx, ty = self.x + dx, self.y + dy
        data = self.mapdata()
        if not (0 <= tx < data["width"] and 0 <= ty < data["height"]):
            return
        behavior = self.behavior(tx, ty)
        facing_sign = behavior == MB_SIGNPOST or (
            self.facing == "up"
            and behavior in (MB_POKEMON_CENTER_SIGN, MB_POKEMART_SIGN))
        if facing_sign and (self.key, tx, ty) in self.signs:
            raise SimUnsupported(
                f"walk-into signpost at {self.key} ({tx}, {ty}): its text "
                "timing is not exact, so it is not ported")

    def _warp_at(self, x: int, y: int) -> dict | None:
        return next((warp for warp in self.mapdata()["warps"]
                     if (warp["x"], warp["y"]) == (x, y)), None)

    def _warp(self, warp: dict) -> None:
        """Arrive at the destination warp's tile (pret SetupWarp: the
        destination map's warp ``dest_warp_id``)."""
        target = tuple(warp["to"])
        if "arrive" in warp:
            ax, ay = warp["arrive"]
        else:  # a generated world: SimWorld.arrivals holds dest_warp_id's tile
            _, ax, ay = self.world.arrivals[(self.key, warp["x"], warp["y"])]
        if self.behavior(ax, ay, target) in ESCALATORS:
            raise SimUnsupported(
                f"escalator arrival at {target} ({ax}, {ay}) is not ported")
        self.key, self.x, self.y = target, ax, ay
        self._load_map()
        if self.key in self.respawns:  # ON_TRANSITION setrespawn
            self.respawn = self.respawns[self.key]
        behavior = self.behavior(ax, ay)
        self.facing = ARRIVAL_FACING.get(behavior, self.facing)
        step = DOOR_EXIT_STEP.get(behavior)
        if step is not None:
            dx, dy = DIRECTIONS[step]
            self.x, self.y = ax + dx, ay + dy
            self.facing = step
            self._camera_moved()
            self._settle_elevation((ax, ay))

    def _cross(self, direction: str, nx: int, ny: int) -> None:
        """Walk off the map edge into the connected map (pret fieldmap.c
        GetMapConnectionAtPos; the offset shifts the other axis)."""
        conn = self._connection(direction)
        if conn is None or tuple(conn["to"]) not in self.maps \
                and tuple(conn["to"]) not in MAPS:
            return
        target = tuple(conn["to"])
        other = self.mapdata(target)
        offset = conn["offset"]
        if direction in ("up", "down"):
            x = nx - offset
            y = other["height"] - 1 if direction == "up" else 0
        else:
            y = ny - offset
            x = other["width"] - 1 if direction == "left" else 0
        if not (0 <= x < other["width"] and 0 <= y < other["height"]):
            return
        # The tile ahead is the next map's (the map grid holds the
        # connected map's blocks); collision is with the loaded objects in
        # this map's coordinates, as the next map's people load only once
        # the camera crosses.
        jump = LEDGES.get(self.behavior(x, y, target)) == direction
        if not jump and self._collides(direction, x, y, target):
            self._walk_into_sign()
            return
        before_elevation = self.elevation(self.x, self.y)
        # CameraMove: every loaded object's coordinates move into the next
        # map's (UpdateObjectEventCoordsForCameraUpdate).
        delta = (x - nx, y - ny)
        for obj in self.objects:
            if obj.loaded:
                obj.shift = (obj.shift[0] + delta[0], obj.shift[1] + delta[1])
        self.key, self.x, self.y = target, x, y
        self._camera_moved()
        if jump:
            dx, dy = DIRECTIONS[direction]
            self.x, self.y = x + dx, y + dy
            self._camera_moved()
        here = self.elevation(self.x, self.y)
        if ELEVATION_BRIDGE not in (here, before_elevation):
            self.player_elevation = here
            if here != ELEVATION_ANY:
                self.player_previous_elevation = here
        self._step_done()

    # -- save and load ---------------------------------------------------

    def snapshot(self) -> bytes:
        if self.battle is not None:
            raise SimUnsupported("a snapshot during a battle is not ported")
        state = {key: value for key, value in self.__dict__.items()
                 if key not in ("world", "rng", "maps", "on_wild_encounter")}
        return pickle.dumps((state, getattr(self.rng, "seed", None)))

    def restore(self, data: bytes) -> None:
        state, seed = pickle.loads(data)
        self.__dict__.update(state)
        if seed is not None and hasattr(self.rng, "seed"):
            self.rng.seed = seed

    # -- battles (Track A's sim.battle) ------------------------------------

    def _sync_party(self) -> None:
        """The party read_state shows, from the Mon records."""
        self.party = [party_record(mon) for mon in self.mons]
        self._sync_dex()

    def _sync_dex(self) -> None:
        """Copy the battle's Pokedex flags back to the save's flags (the
        battle only holds its own sets; caught_species/seen_species are the
        game state)."""
        battle = getattr(self, "battle", None)
        if battle is not None and catch_enabled():
            self.caught_species.update(battle.dex_caught)
            self.seen_species.update(battle.dex_seen)

    def _heal_party(self) -> None:
        """script_pokemon_util.c HealPlayerParty: full HP, every move's PP
        with its PP Ups, no status. The party records too when the game has
        only them (a FireRed fixture)."""
        from .battle import max_pp
        if self.mons is not None:
            for mon in self.mons:
                mon.hp = mon.stats["max_hp"]
                mon.pp = [max_pp(mon, slot) for slot in range(len(mon.moves))]
                mon.status = 0
            self._sync_party()
        for mon in self.party:
            mon["hp"] = mon["max_hp"]
            mon["status"] = 0
            mon["status_label"] = _state.status_label(0)
            for move in mon["moves"]:
                move["pp"] = move["max_pp"]

    def battle_kwargs(self) -> dict:
        """What every battle takes from the game: the badges (Thunder Badge
        speed), the player's name and the species the Pokedex has caught."""
        result = {"badges": frozenset(index + 1 for index, got
                                      in enumerate(self.badges) if got),
                  "player_name": self.player_name}
        if catch_enabled():
            result["dex_caught"] = frozenset(self.caught_species)
            result["dex_seen"] = frozenset(self.seen_species)
            result["pc"] = self.pc
            result["not_someones_pc"] = bool(
                self.flags.get("not_someones_pc", False))
        return result

    def begin_battle(self, make) -> None:
        """Start a battle: ``make(bag)`` builds it (the bag as {item id:
        quantity}). gBattleOutcome is cleared at the start (battle_main.c
        BattleStartClearSetData), and the poison step counter with it
        (battle_setup.c Task_BattleStart -> ClearPoisonStepCounter). A
        refusal ends the episode."""
        from .battle import Refused
        from .battle_start import BattleStart
        if catch_enabled():
            bag = {slot["item"]: slot["quantity"]
                   for pocket in self.bag.values() for slot in pocket}
        else:
            bag = {slot["item"]: slot["quantity"]
                   for slot in self.bag["items"]}
        start = BattleStart.capture(self, bag)
        self.battles += 1
        self.poison_steps = 0
        try:
            battle = make(bag)
        except Refused as exc:
            raise SimUnsupported(f"battle: {exc}") from exc
        battle.play_on = self.play_on
        self.battle = battle
        start.finish(battle)
        self.battle_start = start
        self.battle_outcome = 0
        self.battle_lines = list(battle.opening_lines)
        self.battle_ui = "text"
        self.battle_page, self.battle_pages = None, []
        self.battle_next_at, self.battle_waiting = None, False
        self.action_cursor, self.move_cursor = (0, 0), 0
        self.screen, self.menu_tail, self.line_comm = None, 0, 4
        # BufferBattlePartyCurrentOrder: the active mon first, the rest in
        # order. The measured case is the lead leading. Catch-enabled worlds
        # extend this to a non-lead active mon (the starter fainted and a
        # caught mon leads); ordinary worlds keep the old None behaviour so
        # old replays stay byte-identical with the catch switch off.
        if catch_enabled():
            active = battle.active_index[0]
            self.battle_order = ([active] + [
                index for index in range(len(self.mons)) if index != active]
                if len(self.mons) else None)
        else:
            self.battle_order = (list(range(len(self.mons)))
                                 if battle.active_index[0] == 0 else None)
        self._refuse_prompt()
        self._lines_changed(self.frames)

    def _start_trainer_battle(self, person) -> None:
        """trainerbattle_single, talked to: the party as
        CreateNPCTrainerParty builds it, then a TrainerBattle."""
        from .battle import TrainerBattle, trainer_party

        def make(bag):
            party = trainer_party(person.name, person.female, person.party,
                                  self.rng)
            return TrainerBattle(
                self.mons, party, person.ai_flags, bag, self.rng,
                trainer_class=person.trainer_class, trainer_name=person.name,
                lose_text=tuple(person.defeat), items=tuple(person.items),
                **self.battle_kwargs())
        self.battle_person = person
        self.begin_battle(make)

    def _refuse_prompt(self) -> None:
        """A battle waiting on a prompt the simulator does not port: the
        forget-a-move prompt. ("Use next POKéMON?", the SHIFT question and
        the forced party screen are ``battle.prompt``s, see
        ``_lines_changed``.)"""
        battle = self.battle
        if battle.outcome is not None or battle.prompt is not None:
            return
        choices = battle.choices()
        if any(choice.startswith("fight") for choice in choices):
            return
        if any(choice.startswith("learn") for choice in choices):
            raise SimUnsupported("learning a fifth move (the forget-a-move "
                                 "prompt) is not ported")
        raise SimUnsupported(f"the battle prompt with choices {choices} "
                             "is not ported")

    def _lines_changed(self, now: int) -> None:
        """The battle's text lines changed (a turn's lines, or one
        acknowledged): the next line starts printing; with no line left the
        forced party screen opens, or the battle's next menu (or end)
        follows once the printer has run out."""
        battle = self.battle
        if self.battle_lines:
            if self.battle_page is None and self.battle_next_at is None:
                self._battle_start_line(now)
            return
        if battle.outcome is None and battle.prompt == "send_out":
            self._open_party("forced_trainer" if battle.trainer
                             else "forced_wild", "send_out", now, None)
            return
        self._battle_text_done()

    # -- battle text printing (pret src/text.c RenderText) -------------------

    def _battle_start_line(self, now: int) -> None:
        """Start printing ``battle_lines[0]`` at frame ``now`` (its first
        page's first character)."""
        self.battle_pages = self.battle_lines[0].split("\\p")
        self.battle_page_no = 1
        self.battle_page = BattlePage(self.battle_pages[0], now)
        self.battle_waiting = False

    def _battle_hold(self, finished: str) -> int:
        """Frames from a message's last page finishing to the next message's
        first character, measured on the emulator (sim_faint_check's trace):
        the battle script runs the next commands (waits, animations) before
        it prints again. A message that ends waiting for A starts after the
        press instead (``battle_waiting``)."""
        return BATTLE_HOLDS.get(_hold_class(finished), BATTLE_HOLD_DEFAULT)

    def _battle_text_update(self, now: int) -> None:
        """Advance the printer to frame ``now``: a page break waits for A/B;
        a finished message starts the next one after its hold, or hands the
        battle its next screen once the last one is done. A read made while
        this runs (the screen it opens) does not advance it again."""
        if self.battle is None or getattr(self, "_battle_updating", False):
            return
        self._battle_updating = True
        try:
            self._battle_text_progress(now)
        finally:
            self._battle_updating = False

    def _battle_text_progress(self, now: int) -> None:
        while True:
            if self.battle_page is None:
                if self.battle_next_at is not None and now >= self.battle_next_at:
                    at, self.battle_next_at = self.battle_next_at, None
                    self._battle_start_line(at)
                    continue
                return
            _shown, done = self.battle_page.progress(now)
            if done is None:
                return
            if self.battle_page_no < len(self.battle_pages):
                self.battle_waiting = True  # RENDER_STATE_WAIT at \p
                return
            if self.battle_next_at is None:
                if not self.battle_lines:  # the box answered a prompt
                    return
                self.battle_next_at = done + self._battle_hold(
                    self.battle_lines[0])
            if now < self.battle_next_at:
                return
            finished, self.battle_next_at = self.battle_next_at, None
            self.battle_lines.pop(0)
            self.battle_page = None
            if not self.battle_lines:
                if self.battle.prompt in ("next", "shift", "nickname"):
                    # yesnobox runs once the message has finished.
                    self.battle_ui, self.yesno_cursor = "yesno", 0
                    return
                if self.battle.outcome is None and \
                        self.battle.prompt == "send_out":
                    self._open_party(
                        "forced_trainer" if self.battle.trainer
                        else "forced_wild", "send_out", finished, None)
                    return
                self._battle_text_done()
                return
            self._battle_start_line(finished)

    def _battle_page_press(self, key: str, frames: int, now: int) -> None:
        """A tap on the battle text: while the page types it speeds the
        printer up (RenderText's JOY_NEW A/B); at a page break it turns to
        the next page."""
        if key not in ("a", "b") or self.battle_page is None:
            return
        _shown, done = self.battle_page.progress(now)
        if done is None:
            self.battle_page.presses.append((now, frames))
        elif self.battle_waiting:
            self.battle_page_no += 1
            self.battle_page = BattlePage(
                self.battle_pages[self.battle_page_no - 1], now + 1)
            self.battle_waiting = False

    def _open_party(self, entry: str, action: str, now: int,
                    text: str | None) -> None:
        """The key at ``now`` opens the party screen; ``text`` is what the
        battle's text box shows meanwhile ("keep" entries)."""
        if self.battle_order is None:
            raise SimUnsupported(
                "the party screen of a battle whose lead did not lead "
                "(gBattlePartyCurrentOrder) is not measured")
        mons = self.mons
        self.screen = PartyScreen(
            entry, action, now, self.battle_order,
            [mon.hp > 0 for mon in mons], [mon.name for mon in mons],
            lambda message, started: Page(text=message, started=started,
                                          exact_typing=True))
        self.screen_text = text
        self.battle_ui = "party"

    def _battle_press(self, key: str, frames: int = 2) -> None:
        """A button tap on the battle screen: A pages the battle text; the
        action menu and the move list move their cursors on the d-pad (the
        move cursor only onto a move) and take A, B leaves the move list;
        the yes/no box and the party screen are ``sim.screens``."""
        now = self.frames
        if self.battle_ui == "closing":
            if now < self.closing_until:
                raise SimUnsupported(
                    f"a {key} press while the party screen closes is not "
                    "modelled")
            self._finish_closing()
        if self.battle_ui == "text":
            self._battle_text_update(now)
            self._battle_page_press(key, frames, now)
            return
        if self.battle_ui == "yesno":
            if key == "up":
                self.yesno_cursor = 0
            elif key == "down":
                self.yesno_cursor = 1
            elif key in ("a", "b"):
                yes = key == "a" and self.yesno_cursor == 0
                prompt = self.battle.prompt
                if yes:
                    if prompt == "nickname":
                        raise SimUnsupported(
                            "the naming screen (YES to a nickname) is not ported")
                    self._open_party(
                        "yes_wild" if prompt == "next" else "yes_shift",
                        "send_out" if prompt == "next" else "choose", now,
                        self.battle_pages[-1])
                else:
                    self._battle_choose(
                        "run" if prompt == "next"
                        else "keep" if prompt == "shift" else "nickname:no",
                        now, answered=True)
            return
        if self.battle_ui == "party":
            self._press_party(key, now, frames)
            return
        if self.battle_ui == "bag":
            self._press_bag(key, now, frames)
            return
        if self.battle_ui == "action":
            row, col = self.action_cursor
            if key in ("up", "down"):
                self.action_cursor = (0 if key == "up" else 1, col)
            elif key in ("left", "right"):
                self.action_cursor = (row, 0 if key == "left" else 1)
            elif key == "a":
                option = ACTION_MENU[row][col]
                if option == "fight":
                    if "fight:struggle" in self.battle.choices():
                        self._battle_choose("fight:struggle")
                    else:
                        self.battle_ui = "moves"
                elif option == "run" and not self.battle.trainer:
                    self._battle_choose("run")
                elif option == "pokemon":
                    if len(self.mons) < 2:
                        raise SimUnsupported(
                            "POKéMON with a single mon (SUMMARY only) is "
                            "not measured")
                    self._open_party("menu", "choose", now,
                                     self._battle_screen()["text"])
                elif option == "bag" and catch_enabled():
                    self.bag_screen = BagScreen(now, self.bag)
                    self.battle_ui = "bag"
                else:
                    raise SimUnsupported(
                        f"the battle {option.upper()} choice "
                        f"{'in a trainer battle ' if option == 'run' else ''}"
                        "is not ported")
            return
        moves = self.battle.active[0].mon.moves
        slot = self.move_cursor
        steps = {"up": -2, "down": 2, "left": -1, "right": 1}
        if key in steps:
            target = slot + steps[key]
            same_row = key in ("up", "down") or target // 2 == slot // 2
            if 0 <= target < len(moves) and same_row:
                self.move_cursor = target
        elif key == "b":
            self.battle_ui = "action"
        elif key == "a":
            if self.battle.active[0].mon.pp[slot] == 0:
                raise SimUnsupported("choosing a move with no PP (its "
                                     "message) is not ported")
            self._battle_choose(f"fight:{slot}")

    def _press_bag(self, key: str, now: int, frames: int) -> None:
        """A key on the battle bag; USE on a ball starts the battle's item
        action once the bag has closed, CANCEL returns to the action menu."""
        if not catch_enabled():
            raise SimUnsupported("the battle BAG choice is not ported")
        outcome = self.bag_screen.press(key, now, frames)
        if outcome is None:
            return
        self.bag_screen = None
        if outcome[0] == "cancel":
            self.closing_until = now + BAG_CLOSE_FRAMES
            self.closing_next = "action"
            self.battle_ui = "closing"
            return
        name = outcome[1]["name"].upper().replace("É", "E")
        # RemoveBagItem(item, 1): the bag menu takes the used item before the
        # battle script runs (the battle's own bag copy loses one too).
        for pocket in self.bag.values():
            entry = next((entry for entry in pocket
                          if entry["item"] == outcome[1]["item"]), None)
            if entry is not None:
                entry["quantity"] -= 1
                if entry["quantity"] <= 0:
                    pocket.remove(entry)
                break
        # The bag closes (a fade) and the battle runs the item action after it.
        self.closing_after = (f"item:{name}", now + BAG_USE_FRAMES, 4)
        self.closing_until = now + BAG_USE_FRAMES
        self.closing_next = "text"
        self.battle_ui = "closing"

    def _battle_choose(self, choice: str, now: int | None = None, *,
                       answered: bool = False, comm: int = 4) -> None:
        """Give the battle a choice. ``answered``: it answers a prompt or
        comes from the party screen, so the text that follows shows as
        comm 1, the action menu's own byte (state.classify tells them apart
        by gBattleMainFunc); otherwise it shows with communication byte
        ``comm`` (4, or 6 after the SHIFT party screen's CANCEL)."""
        from .battle import Refused
        active = self.battle.active_index[0]
        try:
            self.battle_lines = self.battle.act(choice)
        except Refused as exc:
            raise SimUnsupported(f"battle: {exc}") from exc
        if self.battle.active_index[0] != active:
            # pret battle_main.c HandleAction_Switch / SwitchInClearSetData:
            # a switched-in mon's menus open on their first entries.
            self.action_cursor, self.move_cursor = (0, 0), 0
        if self.battle_start is not None:
            self.battle_start.prefix.append(choice)
        self._sync_party()  # HP, PP and exp reach gPlayerParty in battle
        self.battle_ui = "text"
        self.battle_page, self.battle_pages = None, []
        self.battle_next_at, self.battle_waiting = None, False
        self.line_comm = comm
        # After answering a prompt (or picking from the party screen) the
        # lines that follow keep comm 1; a move's own turn lines do not.
        self.menu_tail = len(self.battle_lines) if answered else 0
        self._refuse_prompt()
        self._lines_changed(self.frames if now is None else now)

    def _press_party(self, key: str, now: int, frames: int) -> None:
        """A key on the party screen; a mon chosen or the screen left
        hands the battle its answer and starts the screen's close."""
        outcome = self.screen.press(key, now, frames)
        if outcome is None:
            return
        screen, self.screen = self.screen, None
        if outcome[0] == "summary":
            raise SimUnsupported("the SUMMARY screen is not ported")
        entry = screen.entry
        if outcome[0] == "send":
            position = outcome[1]
            index = screen.order[position]
            order = list(screen.order)
            order[0], order[position] = order[position], order[0]
            self.battle_order = order
            self.closing_until = now + PARTY_SEND_FRAMES
            self._battle_choose(f"switch:{index}", now,
                                answered=entry != "menu")
        elif entry == "menu":  # CANCEL: back to the action menu
            self.closing_until = now + PARTY_CANCEL_FRAMES
            self.battle_ui = "closing"
            self.closing_next = "action"
            return
        else:  # CANCEL from the SHIFT screen keeps the mon (answer NO)
            self.closing_until = now + PARTY_SHIFT_CANCEL_FRAMES
            # The trainer's next message starts when the close ends, not at
            # the B press: the real screen reshows stale fields until then
            # (measured: B at frame 395246, the "sent out SPEAROW!" text at
            # 395413, 167 frames later).
            self.closing_after = ("keep", now + PARTY_SHIFT_CANCEL_FRAMES,
                                  SHIFT_CANCEL_COMM)
            self.closing_next = "text"
            self.battle_ui = "closing"
            return
        self.closing_next = self.battle_ui
        self.battle_ui = "closing"

    def _finish_closing(self) -> None:
        """The party screen's close band is over: show the next ui, and run
        the battle answer that was held for the band's end."""
        self.battle_ui = self.closing_next
        pending, self.closing_after = self.closing_after, None
        if pending is not None:
            choice, at, comm = pending
            self._battle_choose(choice, at, answered=False, comm=comm)

    def _battle_text_done(self) -> None:
        """The last line of a turn was acknowledged: the action menu, or the
        battle's end (battle_main.c HandleEndTurn_FinishBattle: evolution
        after a win, TryEvolvePokemon; then back to the field)."""
        battle = self.battle
        if battle.outcome is None:
            self.battle_ui = "action"
            return
        from .battle import Refused, evolution_target
        if battle.outcome == "won" and not self.play_on:
            for index in sorted(battle.leveled_up):
                try:
                    target = evolution_target(self.mons[index])
                except Refused as exc:
                    raise SimUnsupported(f"battle: {exc}") from exc
                if target:
                    raise SimUnsupported(
                        f"evolution of {self.mons[index].name} into "
                        f"{SPECIES[target]['name']} is not ported")
        if catch_enabled():
            self.caught_species.update(battle.dex_caught)
            self.seen_species.update(battle.dex_seen)
        self.battle_outcome = OUTCOME_CODES[battle.outcome]
        person, self.battle_person = self.battle_person, None
        self.battle, self.battle_lines, self.wild_mon = None, [], None
        self._sync_party()
        if battle.outcome == "lost":
            self.whiteout()
            self._blackout_over()
            return
        if person is not None:
            assert person.sets_flag is not None, f"trainer {person.name} has no flag"
            self.money += battle.prize_money  # Cmd_getmoneyreward
            self.quest_flags.add(person.sets_flag)
            if person.sets_flag == BADGE:
                self.badges[0] = True
                self.episode_end = "quest done"

    def end_episode_if_due(self) -> None:
        """Raise the pending SimEpisodeEnd. Called at a button press, a step
        and a policy's next decision (``WorldPlanner.plan``,
        ``BridgePolicy``), not when frames pass: the tool call that read the
        battle's last line still steps frames while it settles, and must
        return so its row is recorded."""
        if self.episode_end is not None:
            raise SimEpisodeEnd(self.episode_end)

    # -- scripted executor ------------------------------------------------

    def carry_out(self, label: str, runner) -> list[dict]:
        """Force one label and carry it out with the scripted executor, as
        the outcome tables do; return the progress events of every step."""
        return runner.carry_out(label)


def _compatible(a: int, b: int) -> bool:
    """AreElevationsCompatible / ObjectEventDoesElevationMatch."""
    return a == ELEVATION_ANY or b == ELEVATION_ANY or a == b


def _pages(sign) -> list[Page]:
    if sign and isinstance(sign[0], Page):
        return list(sign)
    return [Page(text=text, page=i + 1) for i, text in enumerate(sign)]


def _int(value) -> int:
    if isinstance(value, str):
        try:
            return int(value, 0)
        except ValueError:
            return 0
    return int(value or 0)
