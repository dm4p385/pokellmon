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
from .text import TEXT_PRINTERS, PRINTER_STATE, read_current_text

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

PARTY_SIZE = 6
POKEMON_SIZE = 0x64
BATTLE_MONS = 0x02023BE4
BATTLE_MON_SIZE = 0x58
BATTLE_TYPE_FLAGS = 0x02022B4C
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
    (10, 9): "Celadon Condominiums 3F",
}

# Live globals, fixed in IWRAM/EWRAM for US v1.0.
IN_BATTLE = 0x03003529      # gMain + 0x439, bit 1
GMAIN = 0x030030F0
GMAIN_CALLBACK2 = GMAIN + 0x04
START_MENU_WINDOW = 0x0203ABE0    # sStartMenuWindowId; 0xFF when the START menu is closed
BATTLE_MAIN_FUNC = 0x03004F84     # gBattleMainFunc
BATTLE_COMMUNICATION = 0x02023E82  # gBattleCommunication[0] = MULTIUSE_STATE
BATTLE_ACTION_MENU_STATE = 1       # FIGHT/BAG/POKeMON/RUN
BATTLE_MOVE_MENU_STATE = 2         # move list after FIGHT
GWINDOWS = 0x020204B4              # gWindows
WINDOW_STRIDE = 12
WINDOWS_MAX = 32
CB2_PARTY_MENU = 0x0811EBA1       # gMain.callback2 while the party menu is open
CB2_BAG_MENU = 0x08107EE1         # gMain.callback2 while the bag is open
CB2_ITEM_PC = 0x0810D471          # gMain.callback2 while a storage PC menu is open
TEXT_STATE = 0x02021849     # 0 no text; 2 field dialogue; 0x2A battle text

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


def classify(save1: bytes, emu: Emu) -> str:
    """Return the situation the game is in.

    Labels: non_gameplay, battle, battle_menu, battle_moves, menu, party_menu,
    bag_menu, choice, dialogue, free.

    A yes/no box is `choice`. It is detected by an active 6x4 window while field
    text is shown; there is no stable dedicated yes/no flag on v1.0 because
    `sYesNoWindowId` is not reset when the menu closes (pret guards that with
    REVISION >= 0xA). The starter confirmation and nickname prompts both use
    this window shape.
    """
    if u8(save1, SB1_LOCATION) == 0 and u8(save1, SB1_LOCATION + 1) == 0:
        return "non_gameplay"
    if emu.read_u8(IN_BATTLE) & 0x02:
        callback = emu.read_u32(GMAIN_CALLBACK2)
        if callback == CB2_PARTY_MENU:
            return "party_menu"
        if callback == CB2_BAG_MENU:
            return "bag_menu"
        battle_state = emu.read_u8(BATTLE_COMMUNICATION)
        if battle_state == BATTLE_ACTION_MENU_STATE:
            return "battle_menu"
        if battle_state == BATTLE_MOVE_MENU_STATE:
            return "battle_moves"
        return "battle"
    callback = emu.read_u32(GMAIN_CALLBACK2)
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
    return "free"


def read_state(emu: Emu) -> dict:
    save1 = read_save_block(emu, SAVE_BLOCK1_PTR)
    save2 = read_save_block(emu, SAVE_BLOCK2_PTR)
    group = u8(save1, SB1_LOCATION)
    number = u8(save1, SB1_LOCATION + 1)
    text_state = emu.read_u8(TEXT_STATE)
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
    return {
        "map_group": group,
        "map_num": number,
        "map_name": MAP_NAMES.get((group, number), f"map {group},{number}"),
        "x": u16(save1, SB1_POS),
        "y": u16(save1, SB1_POS + 2),
        "warp_x": u16(save1, SB1_LOCATION + 4),
        "warp_y": u16(save1, SB1_LOCATION + 6),
        "old_man_var": read_var(save1, VAR_VIRIDIAN_OLD_MAN),
        "player_name": decode_text(save2[SB2_PLAYER_NAME:SB2_PLAYER_NAME + 8]),
        "gender": u8(save2, SB2_GENDER),
        "rival_name": decode_text(save1[SB1_RIVAL_NAME:SB1_RIVAL_NAME + 8]),
        "party": party,
        "battle": read_battle(emu, party),
        "bag": read_bag(save1, save2),
        "object_events": objects,
        "in_battle": in_battle,
        "situation": classify(save1, emu),
        "battle_main_func": emu.read_u32(BATTLE_MAIN_FUNC),
        "battle_communication": emu.read_u8(BATTLE_COMMUNICATION),
        "start_menu_window": emu.read_u8(START_MENU_WINDOW),
        "choice_box": choice_box_open(emu),
        "callback2": emu.read_u32(GMAIN_CALLBACK2),
        "text_state": text_state,
        "text_active": text_state != 0,
        "text": text,
        "text_source": text_source,
        "text_page": text_page,
        "text_valid": text_valid,
        # The printer is done when its state byte is 0 and the box is open.
        "text_ready": bool(
            text_state != 0
            and emu.read_u8(TEXT_PRINTERS + PRINTER_STATE) in (0, 2)),
        "flags": {
            "starter": read_flag(save1, FLAG_SYS_POKEMON_GET),
            "pokedex": read_flag(save1, FLAG_SYS_POKEDEX_GET),
            "rival_completed": read_flag(save1, FLAG_BEAT_RIVAL_IN_OAKS_LAB),
            "defeated_brock": read_flag(save1, FLAG_DEFEATED_BROCK),
            "brock_beaten": read_flag(save1, FLAG_BADGE01_GET),
        },
        "badges": [read_flag(save1, FLAG_BADGE01_GET + i) for i in range(8)],
    }
