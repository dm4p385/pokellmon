"""Decoded FireRed game state, read from emulator memory.

Addresses and offsets come from pret/pokefirered's structures. The two
save-block pointers were located by content in this ROM (see
spike/FINDINGS.md); the save blocks themselves move at runtime, so always
read through the pointers.
"""

from __future__ import annotations

from .data import ITEMS, MOVES, SPECIES
from .emu import Emu
from .maps import MAPS
from .text import (FIELD_SIZE, FIELD_TEXT, PRINTER_ACTIVE, PRINTER_SIZE,
                   PRINTER_STATE, PRINTER_WAITING, SCREEN_PRINTER,
                   TEXT_PRINTERS, read_current_text)

# IWRAM globals, fixed for US v1.0.
SAVE_BLOCK1_PTR = 0x03005008
SAVE_BLOCK2_PTR = 0x0300500C

# SaveBlock1 offsets (include/global.h).
SB1_POS = 0x00
SB1_LOCATION = 0x04
SB1_FLAGS = 0x0EE0
SB1_VARS = 0x1000
SB1_RIVAL_NAME = 0x3A4C

# SaveBlock2 offsets.
SB2_PLAYER_NAME = 0x00
SB2_GENDER = 0x08
SB2_ENCRYPTION_KEY = 0xF20
# SaveBlock2.pokedex (pret include/global.h): struct Pokedex starts at 0x18,
# `owned[DEX_FLAGS_NO]` at +0x10 => SaveBlock2 + 0x28, `seen[DEX_FLAGS_NO]`
# at +0x44 => SaveBlock2 + 0x5C. SaveBlock1 mirrors seen at +0x5F8 (seen1)
# and +0x3A18 (seen2). DexScreen_GetSetPokedexFlag indexes byte
# (dexNo - 1) / 8, bit (dexNo - 1) % 8, with FLAG_GET_CAUGHT reading owned
# and FLAG_GET_SEEN reading seen (verified on states/wild_balls.state: caught
# BULBASAUR bit set in 0x28, battle-seen RATTATA bit set in 0x5C).
SB2_DEX_CAUGHT = 0x28
SB2_DEX_SEEN = 0x5C

PARTY_SIZE = 6
POKEMON_SIZE = 0x64
BATTLE_MONS = 0x02023BE4
BATTLE_MON_SIZE = 0x58
BATTLE_TYPE_FLAGS = 0x02022B4C
BATTLE_TYPE_TRAINER = 1 << 3  # pret include/constants/battle.h
MON_STATUS = 0x50
BATTLE_MON_MOVES = 0x0C
BATTLE_MON_PP = 0x24
BATTLE_MON_HP = 0x28
BATTLE_MON_LEVEL = 0x2A
BATTLE_MON_MAX_HP = 0x2C
BATTLE_MON_STATUS = 0x4C

# The live party lives outside the save block. SaveBlock1.playerParty stayed
# empty after the starter was received; read the live array during play.
OBJECT_EVENTS = 0x02036E38
OBJECT_SIZE = 0x24
PLAYER_PARTY = 0x02024284

# Offsets inside struct Pokemon (include/pokemon.h).
MON_PERSONALITY = 0x00
MON_OT_ID = 0x04
MON_NICKNAME = 0x08
MON_SECURE = 0x20
MON_LEVEL = 0x54
MON_HP = 0x56
MON_MAX_HP = 0x58

# GetSubstruct() order: personality % 24 -> (growth, attacks, evs, misc).
SUBSTRUCT_ORDER = [
    (0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3), (0, 3, 1, 2),
    (0, 2, 3, 1), (0, 3, 2, 1), (1, 0, 2, 3), (1, 0, 3, 2),
    (2, 0, 1, 3), (3, 0, 1, 2), (2, 0, 3, 1), (3, 0, 2, 1),
    (1, 2, 0, 3), (1, 3, 0, 2), (2, 1, 0, 3), (3, 1, 0, 2),
    (2, 3, 0, 1), (3, 2, 0, 1), (1, 2, 3, 0), (1, 3, 2, 0),
    (2, 1, 3, 0), (3, 1, 2, 0), (2, 3, 1, 0), (3, 2, 1, 0),
]

# Milestones.
FLAG_BEAT_RIVAL_IN_OAKS_LAB = 0x258
FLAG_BADGE01_GET = 0x820
FLAG_SYS_POKEMON_GET = 0x828
FLAG_SYS_POKEDEX_GET = 0x829
FLAG_DEFEATED_BROCK = 0x4B0
VAR_VIRIDIAN_OLD_MAN = 0x4051

MAP_NAMES = {
    (1, 0): "Viridian Forest",
    (3, 0): "Pallet Town",
    (3, 1): "Viridian City",
    (3, 2): "Pewter City",
    (3, 19): "Route 1",
    (3, 20): "Route 2",
    (4, 0): "Player's house 1F",
    (4, 1): "Player's house 2F",
    (4, 2): "Rival's house",
    (4, 3): "Oak's lab",
    (5, 1): "Viridian Gym",
    (5, 4): "Viridian Pokemon Center",
    (6, 2): "Pewter Gym",
    (6, 5): "Pewter Pokemon Center",
    (5, 0): "Viridian City house",
    (5, 2): "Viridian City school",
    (5, 5): "Viridian City Pokemon Center 2F",
    (6, 0): "Pewter Museum 1F",
    (6, 1): "Pewter Museum 2F",
    (6, 3): "Pewter City Mart",
    (6, 4): "Pewter City house 1",
    (6, 7): "Pewter City house 2",
    (6, 6): "Pewter City Pokemon Center 2F",
    (15, 1): "Route 2 house",
    (15, 2): "Route 2 east building",
    (3, 41): "Route 22",
    (28, 0): "Route 22 north gate",
    (3, 21): "Route 3",
    (10, 9): "Celadon Condominiums 3F",
}
# One name per map: the prompt's Location line said "map 5,3" in the Viridian
# Mart, and two names for a Pokemon Center kept its failures from lifting.
MAP_NAMES.update({key: data["name"] for key, data in MAPS.items()})

# Live globals, fixed in IWRAM/EWRAM for US v1.0.
IN_BATTLE = 0x03003529      # gMain + 0x439, bit 1
GMAIN = 0x030030F0
GMAIN_CALLBACK2 = GMAIN + 0x04
START_MENU_WINDOW = 0x0203ABE0    # sStartMenuWindowId; 0xFF when the START menu is closed
# The START menu's cursor (start_menu.c sStartMenuCursorPos) and the field
# party menu's cursor (party_menu.c gPartyMenu.slotId: 0-based slot, 7 =
# CANCEL). Both found by scanning EWRAM for the byte that cycles with the
# d-pad and runtime-verified on the US v1.0 ROM (spike/field_item_check.py).
START_MENU_CURSOR = 0x0203ADE6
PARTY_MENU_SLOT = 0x0203B0A9
BATTLE_MAIN_FUNC = 0x03004F84     # gBattleMainFunc
# HandleTurnActionSelectionState: the only phase that opens the action menu.
BATTLE_CHOOSING_ACTION = 0x08014041
BATTLE_COMMUNICATION = 0x02023E82  # gBattleCommunication[0] = MULTIUSE_STATE
BATTLE_OUTCOME = 0x02023E8A        # gBattleOutcome: 1 won, 2 lost, 4 ran, 7 caught
BATTLE_ACTION_MENU_STATE = 1       # FIGHT/BAG/POKeMON/RUN
BATTLE_MOVE_MENU_STATE = 2         # move list after FIGHT
GWINDOWS = 0x020204B4              # gWindows
WINDOW_STRIDE = 12
WINDOWS_MAX = 32
BG0CNT = 0x04000008                # REG_BG0CNT: BG0's map base and size
VRAM = 0x06000000
CB2_PARTY_MENU = 0x0811EBA1       # gMain.callback2 while the party menu is open
CB2_BAG_MENU = 0x08107EE1         # gMain.callback2 while the bag is open
CB2_ITEM_PC = 0x0810D471          # gMain.callback2 while a storage PC menu is open
TEXT_STATE = 0x02021849     # 0 no text; 2 field dialogue; 0x2A battle text

# New-game intro (pret oak_speech.c, naming_screen.c). Before the bedroom the
# save has no map, and the intro prints through the field buffer and printer 0
# without setting TEXT_STATE.
NEW_GAME = "New game"
CB2_OAK_SPEECH = 0x0812EB11       # gMain.callback2 during Oak's intro speech
CB2_NAMING_SCREEN = 0x0809FB71    # gMain.callback2 on the naming keyboard
NAMING_SCREEN_PTR = 0x0203998C    # sNamingScreen, located at runtime on v1.0
NAMING_TEXT_BUFFER = 0x1800       # NamingScreenData.textBuffer
NAMING_PAGE = 0x1E22              # currentPage: 0 symbols, 1 upper, 2 lower
NAMING_CURSOR_SPRITE = 0x1E23
NAMING_TEMPLATE = 0x1E28          # NamingScreenTemplate: maxChars at +1, title at +8
NAMING_TEMPLATE_NUM = 0x1E2C      # 0 player, 1 box, 2 caught mon, 3 mon, 4 rival
NAMING_MON_SPECIES = 0x1E34
MON_TEMPLATES = (2, 3)            # titles begin with the species name
GSPRITES = 0x0202063C
SPRITE_SIZE = 0x44
SPRITE_DATA = 0x2E                # data[0] = cursor column, data[1] = row
# Intro menus by window size (sIntro_WindowTemplates); their options are the
# game's own words, in the order the game lists them (FireRed tables).
INTRO_MENUS = {
    (9, 4): ("BOY", "GIRL"),
    (12, 10): ("NEW NAME", "GREEN", "GARY", "KAZ", "TORU"),
}
YES_NO_WINDOW = (6, 4)

# Bag pockets: (SaveBlock1 offset, name), each an array of {u16 itemId, u16 quantity}.
BAG_POCKETS = [
    (0x310, "items"),
    (0x3B8, "key_items"),
    (0x430, "poke_balls"),
    (0x464, "tm_hm"),
    (0x54C, "berries"),
]

# Gen 3 text values for the characters we need to read names.
CHARS = {0x00: " "}
CHARS.update({0xA1 + i: str(i) for i in range(10)})
CHARS.update({0xBB + i: chr(ord("A") + i) for i in range(26)})
CHARS.update({0xD5 + i: chr(ord("a") + i) for i in range(26)})
CHARS.update({0xB5: "♂", 0xB6: "♀"})


def u8(data: bytes, offset: int) -> int:
    return data[offset]


def u16(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 2], "little")


def u32(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 4], "little")


def decode_text(data: bytes) -> str:
    out = []
    for value in data:
        if value == 0xFF:
            break
        out.append(CHARS.get(value, "?"))
    return "".join(out).strip()


def read_save_block(emu: Emu, pointer_address: int) -> bytes:
    pointer = emu.read_u32(pointer_address)
    if not 0x02000000 <= pointer < 0x02040000:
        raise RuntimeError(f"implausible save-block pointer {pointer:#010x}")
    return emu.read_bytes(pointer, 0x4000)


def decrypted_secure(box: bytes) -> tuple[int, bytes]:
    personality = u32(box, MON_PERSONALITY)
    key = personality ^ u32(box, MON_OT_ID)
    words = [(u32(box, MON_SECURE + i * 4) ^ key).to_bytes(4, "little") for i in range(12)]
    return personality, b"".join(words)


def party_species(box: bytes) -> int:
    personality, secure = decrypted_secure(box)
    growth = SUBSTRUCT_ORDER[personality % 24][0]
    return u16(secure, growth * 12)


def status_label(status: int) -> str:
    if status & 0x7:
        return "SLEEP"
    for bit, label in (
        (0x8, "POISON"), (0x10, "BURN"), (0x20, "FREEZE"),
        (0x40, "PARALYSIS"), (0x80, "TOXIC"),
    ):
        if status & bit:
            return label
    return "OK"


def pp_with_bonus(base_pp: int, pp_bonuses: int, move_index: int) -> int:
    """Max PP with PP Ups, matching pret `CalculatePPWithBonus`.

    `ppBonuses` is one byte in the growth substruct: two bits per move slot,
    each holding 0-3 PP Ups. Each PP Up adds 20% of the base PP, rounded down.
    """
    bonus = (pp_bonuses >> (2 * move_index)) & 0x3
    return base_pp + (base_pp * 20 * bonus) // 100


def parse_mon(mon: bytes) -> dict:
    personality, secure = decrypted_secure(mon)
    order = SUBSTRUCT_ORDER[personality % 24]
    growth = order[0]
    species = u16(secure, growth * 12)
    pp_bonuses = u8(secure, growth * 12 + 8)
    attacks = order[1]
    moves = []
    for index in range(4):
        move_id = u16(secure, attacks * 12 + index * 2)
        if move_id == 0:
            continue
        move = MOVES.get(move_id, {})
        base_pp = move.get("pp", 0)
        moves.append({
            "id": move_id,
            "name": move.get("name", "?"),
            "type": move.get("type", ""),
            "power": move.get("power", 0),
            "pp": u8(secure, attacks * 12 + 8 + index),
            "max_pp": pp_with_bonus(base_pp, pp_bonuses, index),
            "pp_ups": (pp_bonuses >> (2 * index)) & 0x3,
        })
    status = u32(mon, MON_STATUS)
    info = SPECIES.get(species, {})
    return {
        "species": species,
        "name": info.get("name"),
        "types": info.get("types", ()),
        "nickname": decode_text(mon[MON_NICKNAME:MON_NICKNAME + 10]),
        "level": u8(mon, MON_LEVEL),
        "hp": u16(mon, MON_HP),
        "max_hp": u16(mon, MON_MAX_HP),
        "status": status,
        "status_label": status_label(status),
        "pp_bonuses": pp_bonuses,
        "moves": moves,
    }


def parse_battle_mon(emu: Emu, address: int, include_moves: bool,
                     pp_bonuses: int = 0) -> dict | None:
    species = emu.read_u16(address)
    if species == 0:
        return None
    info = SPECIES.get(species, {})
    moves = []
    if include_moves:
        for index in range(4):
            move_id = emu.read_u16(address + BATTLE_MON_MOVES + index * 2)
            if move_id == 0:
                continue
            move = MOVES.get(move_id, {})
            base_pp = move.get("pp", 0)
            moves.append({
                "id": move_id,
                "name": move.get("name", "?"),
                "type": move.get("type", ""),
                "power": move.get("power", 0),
                "pp": emu.read_u8(address + BATTLE_MON_PP + index),
                "max_pp": pp_with_bonus(base_pp, pp_bonuses, index),
                "pp_ups": (pp_bonuses >> (2 * index)) & 0x3,
            })
    status = emu.read_u32(address + BATTLE_MON_STATUS)
    return {
        "species": species,
        "name": info.get("name"),
        "types": info.get("types", ()),
        "level": emu.read_u8(address + BATTLE_MON_LEVEL),
        "hp": emu.read_u16(address + BATTLE_MON_HP),
        "max_hp": emu.read_u16(address + BATTLE_MON_MAX_HP),
        "status": status,
        "status_label": status_label(status),
        "moves": moves,
    }


def read_battle(emu: Emu, party: list[dict] | None = None) -> dict | None:
    if not (emu.read_u8(IN_BATTLE) & 0x02):
        return None
    if party is None:
        party = read_live_party(emu)
    species = emu.read_u16(BATTLE_MONS)
    level = emu.read_u8(BATTLE_MONS + BATTLE_MON_LEVEL)
    hp = emu.read_u16(BATTLE_MONS + BATTLE_MON_HP)
    max_hp = emu.read_u16(BATTLE_MONS + BATTLE_MON_MAX_HP)
    active = next(
        (mon for mon in party
         if (mon["species"], mon["level"], mon["hp"], mon["max_hp"])
         == (species, level, hp, max_hp)),
        None,
    )
    pp_bonuses = active.get("pp_bonuses", 0) if active else 0
    return {
        "player": parse_battle_mon(emu, BATTLE_MONS, True, pp_bonuses),
        "enemy": parse_battle_mon(emu, BATTLE_MONS + BATTLE_MON_SIZE, False),
    }


def read_object_events(emu: Emu) -> list[dict]:
    """Active object events, with map coordinates (RAM virtual coords - 7)."""
    objects = []
    for index in range(16):
        data = emu.read_bytes(OBJECT_EVENTS + index * OBJECT_SIZE, OBJECT_SIZE)
        if not (data[0] & 0x01):  # active
            continue
        objects.append({
            "index": index,
            "x": int.from_bytes(data[0x10:0x12], "little", signed=True) - 7,
            "y": int.from_bytes(data[0x12:0x14], "little", signed=True) - 7,
            "graphics": data[0x05],
            "local_id": data[0x08],
            "map_num": data[0x09],
            "map_group": data[0x0A],
            "elevation": data[0x0B] & 0x0F,
            "facing": data[0x18] & 0x0F,
            "is_player": bool(data[0x02] & 0x01),
            "invisible": bool(data[0x01] & 0x20),
            "off_screen": bool(data[0x01] & 0x40),
        })
    return objects


def read_live_party(emu: Emu) -> list[dict]:
    party = []
    for index in range(PARTY_SIZE):
        mon = emu.read_bytes(PLAYER_PARTY + index * POKEMON_SIZE, POKEMON_SIZE)
        # Empty slots can hold stale bytes; bit 1 of the box flags is the
        # game's own hasSpecies marker.
        if not any(mon) or not (mon[0x13] & 0x02):
            break
        party.append(parse_mon(mon))
    return party


def national_dex_no(species: int) -> int:
    """Species id -> National Dex number (pret pokemon.c
    SpeciesToNationalPokedexNum / sSpeciesToNationalPokedexNum). Kanto and
    Johto species ids equal their dex numbers; Hoenn species ids start at 277
    (after 25 unused old-Unown slots) and map to dex 252 onward."""
    if not species:
        return 0
    return species - 25 if species >= 277 else species


def dex_owned(save2: bytes, species: int) -> bool:
    dex_no = national_dex_no(species)
    if not dex_no:
        return False
    index = dex_no - 1
    return bool(save2[SB2_DEX_CAUGHT + index // 8] & (1 << (index % 8)))


def dex_seen(save2: bytes, species: int) -> bool:
    dex_no = national_dex_no(species)
    if not dex_no:
        return False
    index = dex_no - 1
    return bool(save2[SB2_DEX_SEEN + index // 8] & (1 << (index % 8)))


def read_flag(save1: bytes, flag_id: int) -> bool:
    return bool(save1[SB1_FLAGS + (flag_id >> 3)] & (1 << (flag_id & 7)))


def read_var(save1: bytes, var_id: int) -> int:
    # VAR_ ids index u16 entries directly from the start of the vars array.
    return u16(save1, SB1_VARS + (var_id & 0x3FFF) * 2)


def read_bag(save1: bytes, save2: bytes) -> dict[str, list[dict]]:
    # Item quantities are XORed with the low 16 bits of the save's
    # encryption key; item IDs are plain. Verified against the bag UI.
    key = u16(save2, SB2_ENCRYPTION_KEY)
    bag = {}
    for offset, name in BAG_POCKETS:
        slots = []
        for index in range(30):
            item = u16(save1, offset + index * 4)
            if item == 0:
                break
            quantity = u16(save1, offset + index * 4 + 2) ^ key
            slots.append({"item": item, "name": ITEMS.get(item, "?"), "quantity": quantity})
        bag[name] = slots
    return bag


def choice_box_open(emu: Emu) -> bool:
    """True when an active 6x4 window is present.

    Both yes/no prompts observed so far use a 6x4 window; plain field text
    uses a 26x4 window. This is a structural signal, not a dedicated yes/no
    flag, and is only consulted while field text is active.
    """
    for index in range(WINDOWS_MAX):
        base = GWINDOWS + index * WINDOW_STRIDE
        if emu.read_u8(base) == 0xFF:
            continue
        if emu.read_u8(base + 3) == 6 and emu.read_u8(base + 4) == 4:
            return True
    return False


def window_sizes(emu: Emu) -> set[tuple[int, int]]:
    """Sizes (width, height) of the windows now allocated."""
    sizes = set()
    for index in range(WINDOWS_MAX):
        base = GWINDOWS + index * WINDOW_STRIDE
        if emu.read_u8(base) != 0xFF:
            sizes.add((emu.read_u8(base + 3), emu.read_u8(base + 4)))
    return sizes


# The battle yes/no box: Cmd_yesnobox (pret battle_script_commands.c) calls
# HandleBattleWindow(23, 8, 29, 13), which writes the box's border tiles into
# the BG0 tilemap: 0x1022 top-left, 0x1024 top-right, 0x1028 bottom-left,
# 0x102A bottom-right. The box's window (B_WIN_YESNO) is allocated from the
# battle's start, so its shape does not tell the box apart from the action menu;
# the drawn tiles do. Measured on mGBA (spike/sim_faint_switch_check.py): all
# four corners are these values while the box waits, and the area is all 0 at
# the action menu, the move menu and ordinary battle text.
YES_NO_CORNERS = {(23, 8): 0x1022, (29, 8): 0x1024,
                  (23, 13): 0x1028, (29, 13): 0x102A}


def battle_yes_no_box_open(emu: Emu) -> bool:
    """True when the battle's YES/NO box is drawn on BG0."""
    control = emu.read_u16(BG0CNT)
    base = VRAM + ((control >> 8) & 0x1F) * 0x800
    return all(emu.read_u16(base + (y * 32 + x) * 2) == tile
               for (x, y), tile in YES_NO_CORNERS.items())


def pre_game(save1: bytes) -> bool:
    """True before the save has a map: the new-game intro."""
    return u8(save1, SB1_LOCATION) == 0 and u8(save1, SB1_LOCATION + 1) == 0


def intro_text_shown(emu: Emu) -> bool:
    """Oak's speech has put a message through printer 0's field buffer."""
    if emu.read_u32(GMAIN_CALLBACK2) != CB2_OAK_SPEECH:
        return False
    current = emu.read_u32(TEXT_PRINTERS + 0)
    if not FIELD_TEXT < current <= FIELD_TEXT + FIELD_SIZE:
        return False
    # A cleared page between messages is an animation, not text.
    return bool(read_current_text(emu, False, 2)[0])


def intro_menu(emu: Emu) -> tuple[str, ...]:
    """The options of the intro menu now open, or () if none is."""
    if emu.read_u32(GMAIN_CALLBACK2) != CB2_OAK_SPEECH:
        return ()
    for size in window_sizes(emu):
        if size in INTRO_MENUS:
            return INTRO_MENUS[size]
    return ()


def read_naming(emu: Emu) -> dict:
    """The naming keyboard: title, letters typed, page, cursor, limit."""
    screen = emu.read_u32(NAMING_SCREEN_PTR)
    template = emu.read_u32(screen + NAMING_TEMPLATE)
    sprite = GSPRITES + emu.read_u8(screen + NAMING_CURSOR_SPRITE) * SPRITE_SIZE
    title = decode_text(emu.read_bytes(emu.read_u32(template + 8), 24))
    if emu.read_u8(screen + NAMING_TEMPLATE_NUM) in MON_TEMPLATES:
        species = SPECIES.get(emu.read_u16(screen + NAMING_MON_SPECIES),
                              {}).get("name", "?")
        # The title starts with a species placeholder ("{STR_VAR_1}'s ...").
        title = f"{species}'{title.lstrip('?')}"
    return {
        "title": title,
        "typed": decode_text(emu.read_bytes(screen + NAMING_TEXT_BUFFER, 16)),
        "page": emu.read_u8(screen + NAMING_PAGE),
        "cursor": (emu.read_u16(sprite + SPRITE_DATA),
                   emu.read_u16(sprite + SPRITE_DATA + 2)),
        "max_chars": emu.read_u8(template + 1),
    }


def classify(save1: bytes, emu: Emu) -> str:
    """Return the situation the game is in.

    Labels: non_gameplay, battle, battle_menu, battle_moves, menu, party_menu,
    bag_menu, choice, dialogue, free.

    A yes/no box is `choice`. In the field it is detected by an active 6x4
    window while field text is shown; there is no stable dedicated yes/no flag
    on v1.0 because `sYesNoWindowId` is not reset when the menu closes (pret
    guards that with REVISION >= 0xA). The starter confirmation and nickname
    prompts both use this window shape. In battle the box is drawn into the
    BG0 tilemap instead (``battle_yes_no_box_open``): the battle action menu
    shares the same communication byte, so the byte alone cannot tell them
    apart.
    """
    callback = emu.read_u32(GMAIN_CALLBACK2)
    if callback == CB2_NAMING_SCREEN:
        # Before the text-state test: a nickname keyboard leaves it set.
        return "naming"
    if pre_game(save1):
        if intro_menu(emu):
            return "intro_menu"
        if callback == CB2_OAK_SPEECH and YES_NO_WINDOW in window_sizes(emu):
            return "choice"
        if intro_text_shown(emu):
            return "dialogue"
        return "non_gameplay"
    if emu.read_u8(IN_BATTLE) & 0x02:
        if callback == CB2_PARTY_MENU:
            return "party_menu"
        if callback == CB2_BAG_MENU:
            return "bag_menu"
        battle_state = emu.read_u8(BATTLE_COMMUNICATION)
        if battle_state == BATTLE_ACTION_MENU_STATE:
            # "Use next POKéMON?", the SHIFT question: a yes/no box drawn over
            # the message window, not the FIGHT/BAG/POKéMON/RUN menu.
            if battle_yes_no_box_open(emu):
                return "choice"
        # The communication byte keeps the last battle's value through a new
        # battle's opening, so it alone is not proof of an open menu.
        if emu.read_u32(BATTLE_MAIN_FUNC) == BATTLE_CHOOSING_ACTION:
            if battle_state == BATTLE_ACTION_MENU_STATE:
                return "battle_menu"
            if battle_state == BATTLE_MOVE_MENU_STATE:
                return "battle_moves"
        return "battle"
    if callback == CB2_ITEM_PC:
        return "menu"
    if emu.read_u8(START_MENU_WINDOW) != 0xFF:
        if callback == CB2_PARTY_MENU:
            return "party_menu"
        if callback == CB2_BAG_MENU:
            return "bag_menu"
        return "menu"
    if emu.read_u8(TEXT_STATE) != 0:
        if choice_box_open(emu):
            return "choice"
        return "dialogue"
    if screen_text_waiting(emu):
        return "dialogue"
    return "free"


def screen_text_waiting(emu: Emu) -> bool:
    """A full-screen message waits for A outside the message box.

    The blackout's "... scurried back home ..." is typed by text printer 1
    into the field buffer and leaves the message-box state at 0
    (qwen35_9b_v031 seeds 1 and 2 read it as free and never pressed A)."""
    printer = TEXT_PRINTERS + SCREEN_PRINTER * PRINTER_SIZE
    return bool(emu.read_u8(printer + PRINTER_ACTIVE)
                and emu.read_u8(printer + PRINTER_STATE) in PRINTER_WAITING)


def read_state(emu: Emu) -> dict:
    save1 = read_save_block(emu, SAVE_BLOCK1_PTR)
    save2 = read_save_block(emu, SAVE_BLOCK2_PTR)
    group = u8(save1, SB1_LOCATION)
    number = u8(save1, SB1_LOCATION + 1)
    text_state = emu.read_u8(TEXT_STATE)
    if (pre_game(save1) and intro_text_shown(emu)) or (
            not text_state and screen_text_waiting(emu)):
        text_state = 2  # field text outside the box, read like a dialogue
    in_battle = bool(emu.read_u8(IN_BATTLE) & 0x02)
    objects = read_object_events(emu)
    text, text_source, text_page, text_valid = read_current_text(
        emu, in_battle, text_state)
    if text and text_source == "field":
        player = next((obj for obj in objects if obj["is_player"]), None)
        signs = MAPS.get((group, number), {}).get("signs", ())
        if player and signs:
            dx, dy = {1: (0, 1), 2: (0, -1), 3: (-1, 0), 4: (1, 0)}.get(
                player["facing"], (0, 0))
            if (player["x"] + dx, player["y"] + dy) in signs:
                text_source = "sign"
    party = read_live_party(emu)
    battle = read_battle(emu, party)
    if battle is not None:
        battle["trainer"] = bool(emu.read_u32(BATTLE_TYPE_FLAGS)
                                 & BATTLE_TYPE_TRAINER)
        enemy = battle.get("enemy")
        if enemy:
            battle["enemy_caught"] = dex_owned(save2, enemy["species"])
    return {
        "map_group": group,
        "map_num": number,
        "map_name": (NEW_GAME if pre_game(save1) else
                     MAP_NAMES.get((group, number), f"map {group},{number}")),
        "x": u16(save1, SB1_POS),
        "y": u16(save1, SB1_POS + 2),
        "warp_x": u16(save1, SB1_LOCATION + 4),
        "warp_y": u16(save1, SB1_LOCATION + 6),
        "old_man_var": read_var(save1, VAR_VIRIDIAN_OLD_MAN),
        "player_name": decode_text(save2[SB2_PLAYER_NAME:SB2_PLAYER_NAME + 8]),
        "gender": u8(save2, SB2_GENDER),
        "rival_name": decode_text(save1[SB1_RIVAL_NAME:SB1_RIVAL_NAME + 8]),
        "party": party,
        "battle": battle,
        "bag": read_bag(save1, save2),
        "object_events": objects,
        "in_battle": in_battle,
        "situation": classify(save1, emu),
        "battle_main_func": emu.read_u32(BATTLE_MAIN_FUNC),
        "battle_communication": emu.read_u8(BATTLE_COMMUNICATION),
        "battle_outcome": emu.read_u8(BATTLE_OUTCOME),
        "start_menu_window": emu.read_u8(START_MENU_WINDOW),
        "start_menu_cursor": emu.read_u8(START_MENU_CURSOR),
        "party_menu_slot": emu.read_u8(PARTY_MENU_SLOT),
        "choice_box": (battle_yes_no_box_open(emu) if in_battle
                       else choice_box_open(emu)),
        "callback2": emu.read_u32(GMAIN_CALLBACK2),
        "text_state": text_state,
        "text_active": text_state != 0,
        "text": text,
        "text_source": text_source,
        "text_page": text_page,
        "text_valid": text_valid,
        # A page is ready once the printer waits for A or has stopped; state 0
        # with the printer active means letters are still being typed.
        "text_ready": bool(
            text_state != 0
            and (emu.read_u8(TEXT_PRINTERS + PRINTER_STATE) in PRINTER_WAITING
                 or not emu.read_u8(TEXT_PRINTERS + PRINTER_ACTIVE))),
        "flags": {
            "starter": read_flag(save1, FLAG_SYS_POKEMON_GET),
            "pokedex": read_flag(save1, FLAG_SYS_POKEDEX_GET),
            "rival_completed": read_flag(save1, FLAG_BEAT_RIVAL_IN_OAKS_LAB),
            "defeated_brock": read_flag(save1, FLAG_DEFEATED_BROCK),
            "brock_beaten": read_flag(save1, FLAG_BADGE01_GET),
        },
        "badges": [read_flag(save1, FLAG_BADGE01_GET + i) for i in range(8)],
    }
