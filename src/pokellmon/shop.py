"""Poke Mart buy/sell tools for FireRed (US v1.0).

The shop menu is driven through the same button taps the player uses.  Every
successful transaction is then checked against RAM: the encrypted money field
in SaveBlock1 and the encrypted quantities in the bag pockets.

Addresses were proven against the running ROM (see docs/shop.md):

* ``sShopData`` at 0x02039934 was found by scanning EWRAM for a struct whose
  item-list pointer points into ROM at a NUL-terminated list of item ids and
  whose union of fields matches ``src/shop.c``.  In Pewter its itemCount is 8
  and its list is [4, 13, 14, 18, 17, 15, 85, 86]; in Viridian itemCount is 4
  and the list is [4, 13, 14, 18].
* Shop stages are classified from the active task function pointers in
  ``gTasks`` and the active callback in ``gMain.callback2``, both observed in
  the real menu screens (addresses in the constants below).
* Cursors come from the game's own variables: ``sMenu.cursorPos`` at
  0x0203ADE6 (the byte state.py already calls START_MENU_CURSOR), the two
  ListMenu scroll/row fields copied into sShopData by Task_BuyMenu, and
  ``gBagMenuState`` cursor/scroll fields while selling.

The runner offers these tools with ``RunConfig.shop``.
"""

from __future__ import annotations

import struct

from .data import ITEMS
from .emu import Emu
from .state import (BAG_POCKETS, GMAIN_CALLBACK2, SAVE_BLOCK1_PTR,
                    SAVE_BLOCK2_PTR, SB2_ENCRYPTION_KEY, read_save_block)

# -- addresses ---------------------------------------------------------------

# EWRAM struct ShopData (pret src/shop.c).  The two list fields are named
# selectedRow/scrollOffset in the struct, but Task_BuyMenu passes them to
# ListMenuGetScrollAndRow as (cursorPos, itemsAbove) in that order, so
# 0x0C holds itemsAbove and 0x0E holds cursorPos.  Their sum is the selected
# list index.
S_SHOP_DATA = 0x02039934
SHOP_CALLBACK = 0x00
SHOP_ITEM_LIST = 0x04
SHOP_ITEM_PRICE = 0x08      # u32 unit price, or unit price * count in quantity
SHOP_ITEMS_ABOVE = 0x0C     # u16 (struct selectedRow)
SHOP_CURSOR_ROW = 0x0E      # u16 (struct scrollOffset)
SHOP_ITEM_COUNT = 0x10      # u16
SHOP_ITEMS_SHOWED = 0x12    # u16
SHOP_MAX_QUANTITY = 0x14    # u16
SHOP_UNK16 = 0x16
SHOP_UNK18 = 0x18
SHOP_DATA_SIZE = 0x1A
SHOP_STOCK_LIMIT = 128

# gTasks: 16 tasks of 0x28 bytes: func u32, isActive u8, prev, next, priority,
# then s16 data[16].
G_TASKS = 0x03005090
TASK_SIZE = 0x28
TASK_COUNT = 16
TASK_DATA_OFFSET = 8
TASK_DATA_COUNT = 16

# Active task functions observed on v1.0 at each shop screen.
TASK_SHOP_MENU = 0x0809AC11                  # Task_ShopMenu
TASK_BUY_MENU = 0x0809BBC1                   # Task_BuyMenu
TASK_BUY_QUANTITY = 0x0809BD8D               # Task_BuyHowManyDialogueHandleInput
TASK_RETURN_TO_ITEM_LIST = 0x0809BF69        # Task_ReturnToItemListAfterItemPurchase
TASK_CONTINUE_MESSAGE = 0x080BF535           # Task_ContinueTaskAfterMessagePrints
TASK_YES_NO = 0x080BF561                     # Task_CallYesOrNoCallback
TASK_BAG_MENU_INPUT = 0x08108F0D             # Task_BagMenu_HandleInput
TASK_SELL_QUANTITY = 0x0810A85D             # Task_SelectQuantityToSell
TASK_WAIT_PRESS_AB_AFTER_SELL = 0x0810AAF5   # Task_WaitPressAB_AfterSell
TASK_DRAW_FIELD_MESSAGE = 0x08069371         # Task_DrawFieldMessageBox

# gMain.callback2 values while the shop/bag callbacks are active.
CB2_BUY_MENU = 0x0809ADE5          # CB2_BuyMenu
CB2_INIT_BUY_MENU = 0x0809AE15     # CB2_InitBuyMenu
CB2_BAG_MENU = 0x08107EE1          # CB2_BagMenuRun
CB2_FIELD = 0x080565B5             # field callback seen at the mart counter

# gBagMenuState (pret include/item_menu.h):
# MainCallback bagCallback; u8 location; bool8 bagOpen; u16 pocket;
# u16 itemsAbove[3]; u16 cursorPos[3];
G_BAG_MENU_STATE = 0x0203ACFC
BAG_LOCATION = 4
BAG_POCKET = 6
BAG_ITEMS_ABOVE = 8
BAG_CURSOR_POS = 14
BAG_STATE_SIZE = 20
ITEM_MENU_LOCATION_SHOP = 2

# struct Menu sMenu (pret src/menu.c): left, top, cursorPos, ...
# 0x0203ADE6 is the cursor byte state.py already uses for the START menu; it
# is the shared Menu cursor and is what Menu_InitCursor sets for the shop
# BUY/SELL/SEE YA menu and the yes/no box too.
S_MENU = 0x0203ADE4
S_MENU_CURSOR = 0x0203ADE6

# SaveBlock1.money at +0x290, XORed with SaveBlock2.encryptionKey (u32).
SB1_MONEY = 0x290

# -- item data ---------------------------------------------------------------

# FireRed item prices (item id -> price), generated from pret/pokefirered
# src/data/items.json at the same commit as the stock scripts.  Missing ids
# have price 0.
_PRICES = {
    2: 1200, 3: 600, 4: 200, 6: 1000, 7: 1000, 8: 1000, 9: 1000, 10: 1000,
    11: 1000, 12: 200, 13: 300, 14: 100, 15: 250, 16: 250, 17: 250,
    18: 200, 19: 3000, 20: 2500, 21: 1200, 22: 700, 23: 600, 24: 1500,
    25: 4000, 26: 200, 27: 300, 28: 350, 29: 500, 30: 500, 31: 800,
    32: 450, 33: 2800, 34: 1200, 35: 2000, 36: 3000, 37: 4500, 38: 200,
    39: 100, 40: 200, 41: 300, 42: 400, 43: 500, 44: 100, 45: 200,
    46: 20, 47: 20, 48: 200, 49: 200, 50: 200, 51: 200, 63: 9800, 64: 9800,
    65: 9800, 66: 9800, 67: 9800, 68: 4800, 69: 9800, 70: 9800, 71: 9800,
    73: 700, 74: 650, 75: 500, 76: 550, 77: 350, 78: 950, 79: 350,
    80: 1000, 81: 1000, 83: 500, 84: 700, 85: 550, 86: 350, 93: 2100,
    95: 2100, 96: 2100, 97: 2100, 98: 2100, 103: 500, 104: 5000, 106: 1400,
    107: 7500, 108: 2000, 109: 9800, 110: 10000, 111: 100, 121: 50,
    122: 50, 123: 50, 124: 50, 125: 50, 126: 50, 127: 50, 128: 50, 129: 50,
    130: 50, 131: 50, 132: 50, 133: 20, 134: 20, 135: 20, 136: 20, 137: 20,
    138: 20, 139: 20, 140: 20, 141: 20, 142: 20, 143: 20, 144: 20, 145: 20,
    146: 20, 147: 20, 148: 20, 149: 20, 150: 20, 151: 20, 152: 20, 153: 20,
    154: 20, 155: 20, 156: 20, 157: 20, 158: 20, 159: 20, 160: 20, 161: 20,
    162: 20, 163: 20, 164: 20, 165: 20, 166: 20, 167: 20, 168: 20, 169: 20,
    170: 20, 171: 20, 172: 20, 173: 20, 174: 20, 175: 20, 179: 10,
    180: 100, 181: 3000, 182: 3000, 183: 100, 184: 100, 185: 100, 186: 100,
    187: 100, 188: 100, 189: 100, 190: 200, 191: 200, 192: 200, 193: 200,
    194: 200, 195: 200, 196: 200, 197: 200, 198: 200, 199: 100, 200: 200,
    201: 2100, 202: 100, 203: 100, 204: 100, 205: 100, 206: 100, 207: 100,
    208: 100, 209: 100, 210: 100, 211: 100, 212: 100, 213: 100, 214: 100,
    215: 9800, 216: 100, 217: 100, 218: 2100, 219: 200, 220: 9600,
    221: 9600, 222: 10, 223: 10, 224: 500, 225: 200, 254: 100, 255: 100,
    256: 100, 257: 100, 258: 100, 289: 3000, 290: 3000, 291: 3000,
    292: 3000, 293: 1000, 294: 3000, 295: 3000, 296: 3000, 297: 3000,
    298: 3000, 299: 2000, 300: 3000, 301: 3000, 302: 5500, 303: 7500,
    304: 3000, 305: 3000, 306: 2000, 307: 3000, 308: 3000, 309: 1000,
    310: 3000, 311: 3000, 312: 3000, 313: 5500, 314: 3000, 315: 1000,
    316: 2000, 317: 2000, 318: 3000, 319: 3000, 320: 2000, 321: 3000,
    322: 3000, 323: 3000, 324: 1000, 325: 2000, 326: 5500, 327: 3000,
    328: 3000, 329: 3000, 330: 3000, 331: 3000, 332: 3000, 333: 3000,
    334: 3000, 335: 3000, 336: 3000, 337: 3000, 338: 3000,
}

# Bag pocket index (0 items, 1 key items, 2 poke balls, 3 TM/HM, 4 berries)
# for each item id, generated from pret src/data/items.json item pockets.
_POCKET_RANGES = (
    (0, 0, 0), (1, 12, 2), (13, 51, 0), (63, 71, 0), (73, 81, 0),
    (83, 86, 0), (93, 98, 0), (103, 104, 0), (106, 111, 0), (121, 132, 0),
    (133, 175, 4), (179, 225, 0), (254, 258, 0), (259, 266, 1),
    (268, 288, 1), (289, 346, 3), (349, 374, 1),
)
# Pocket capacities from pret include/constants/global.h, with the SaveBlock1
# offsets and names used by state.BAG_POCKETS.
POCKET_CAPACITIES = {0: 42, 1: 30, 2: 13, 3: 58, 4: 43}
POCKET_NAMES = {0: "items", 1: "key items", 2: "poke balls", 3: "TM/HM",
                4: "berries"}
_POCKET_OFFSETS = {0: 0x310, 1: 0x3B8, 2: 0x430, 3: 0x464, 4: 0x54C}
_POCKET_KEY_ITEMS = 1

MAX_QUANTITY = 99
MAX_STACK = 999
SELL_FRACTION_DIVISOR = 2  # FireRed sells at ItemId_GetPrice / 2


# -- small readers -----------------------------------------------------------

def _u16(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 2], "little")


def _u32(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 4], "little")


def _item_name(item_id: int | None) -> str:
    return ITEMS.get(item_id, str(item_id)) if item_id is not None else "?"


def _normalize_name(name: str) -> str:
    return str(name).strip().upper().replace("É", "E")


def _pocket_of(item_id: int) -> int:
    for low, high, pocket in _POCKET_RANGES:
        if low <= item_id <= high:
            return pocket
    return 0


def _item_id_by_name(name: str) -> int | None:
    wanted = _normalize_name(name)
    for item_id, item_name in ITEMS.items():
        if _normalize_name(item_name) == wanted:
            return item_id
    return None


def read_money(emu: Emu) -> int:
    """The player's money: SaveBlock1+0x290 XOR SaveBlock2 encryptionKey."""
    save1_ptr = emu.read_u32(SAVE_BLOCK1_PTR)
    save2_ptr = emu.read_u32(SAVE_BLOCK2_PTR)
    if not 0x02000000 <= save1_ptr < 0x02040000:
        raise RuntimeError(f"implausible SaveBlock1 pointer {save1_ptr:#010x}")
    if not 0x02000000 <= save2_ptr < 0x02040000:
        raise RuntimeError(f"implausible SaveBlock2 pointer {save2_ptr:#010x}")
    raw = emu.read_u32(save1_ptr + SB1_MONEY)
    key = emu.read_u32(save2_ptr + SB2_ENCRYPTION_KEY)
    return raw ^ key


def _active_tasks(emu: Emu) -> dict[int, tuple[int, tuple[int, ...]]]:
    """Active gTasks indexed by function pointer -> (task id, data tuple)."""
    raw = emu.read_bytes(G_TASKS, TASK_SIZE * TASK_COUNT)
    tasks: dict[int, tuple[int, tuple[int, ...]]] = {}
    for index in range(TASK_COUNT):
        base = index * TASK_SIZE
        func = _u32(raw, base)
        if raw[base + 4] == 0:
            continue
        data = struct.unpack_from(
            f"<{TASK_DATA_COUNT}h", raw, base + TASK_DATA_OFFSET)
        tasks.setdefault(func, (index, data))
    return tasks


def _task_data(emu: Emu, func: int) -> tuple[int, ...] | None:
    entry = _active_tasks(emu).get(func)
    return entry[1] if entry else None


def _task_index(emu: Emu, func: int) -> int | None:
    entry = _active_tasks(emu).get(func)
    return entry[0] if entry else None


def _wait_task(emu: Emu, func: int, frames: int = 1200,
               step: int = 10) -> tuple[int, ...] | None:
    waited = 0
    while waited <= frames:
        data = _task_data(emu, func)
        if data is not None:
            return data
        emu.step(step)
        waited += step
    return None


def _shop_struct(emu: Emu) -> dict:
    raw = emu.read_bytes(S_SHOP_DATA, SHOP_DATA_SIZE)
    item_ptr = _u32(raw, SHOP_ITEM_LIST)
    count = _u16(raw, SHOP_ITEM_COUNT)
    item_ids: list[int] = []
    if 0x08000000 <= item_ptr < 0x0A000000 and 0 < count <= SHOP_STOCK_LIMIT:
        for index in range(count):
            item_id = emu.read_u16(item_ptr + index * 2)
            if item_id == 0:
                break
            item_ids.append(item_id)
    return {
        "callback": _u32(raw, SHOP_CALLBACK),
        "item_ptr": item_ptr,
        "item_price": _u32(raw, SHOP_ITEM_PRICE),
        "items_above": _u16(raw, SHOP_ITEMS_ABOVE),
        "cursor_row": _u16(raw, SHOP_CURSOR_ROW),
        "item_count": count,
        "items_showed": _u16(raw, SHOP_ITEMS_SHOWED),
        "max_quantity": _u16(raw, SHOP_MAX_QUANTITY),
        "item_ids": item_ids,
    }


def _stock(shop_struct: dict) -> list[dict]:
    return [{
        "item": item_id,
        "name": _item_name(item_id),
        "price": _PRICES.get(item_id, 0),
    } for item_id in shop_struct["item_ids"]]


def _bag_state(emu: Emu) -> dict:
    raw = emu.read_bytes(G_BAG_MENU_STATE, BAG_STATE_SIZE)
    return {
        "callback": _u32(raw, 0),
        "location": raw[BAG_LOCATION],
        "open": raw[BAG_LOCATION + 1],
        "pocket": _u16(raw, BAG_POCKET),
        "items_above": [int.from_bytes(raw[BAG_ITEMS_ABOVE + i * 2:
                                          BAG_ITEMS_ABOVE + i * 2 + 2],
                                       "little") for i in range(3)],
        "cursor_pos": [int.from_bytes(raw[BAG_CURSOR_POS + i * 2:
                                          BAG_CURSOR_POS + i * 2 + 2],
                                      "little") for i in range(3)],
    }


def _save_blocks(emu: Emu) -> tuple[bytes, bytes]:
    return (read_save_block(emu, SAVE_BLOCK1_PTR),
            read_save_block(emu, SAVE_BLOCK2_PTR))


def _pocket_slots_from_blocks(save1: bytes, save2: bytes,
                              pocket: int) -> list[tuple[int, int]]:
    """Non-empty (item id, quantity) slots of a bag pocket, in list order."""
    offset = _POCKET_OFFSETS[pocket]
    capacity = POCKET_CAPACITIES[pocket]
    key = _u16(save2, SB2_ENCRYPTION_KEY)
    slots: list[tuple[int, int]] = []
    for index in range(capacity):
        base = offset + index * 4
        item_id = _u16(save1, base)
        if item_id == 0:
            continue
        quantity = _u16(save1, base + 2) ^ key
        if quantity > 0:
            slots.append((item_id, quantity))
    return slots


def _pocket_slots(emu: Emu, pocket: int) -> list[tuple[int, int]]:
    save1, save2 = _save_blocks(emu)
    return _pocket_slots_from_blocks(save1, save2, pocket)


def _bag_quantity(emu: Emu, item_id: int) -> int:
    save1, save2 = _save_blocks(emu)
    pocket = _pocket_of(item_id)
    return sum(quantity for iid, quantity in
               _pocket_slots_from_blocks(save1, save2, pocket)
               if iid == item_id)


def _slot_item_id(emu: Emu, pocket: int, slot_index: int) -> int | None:
    slots = _pocket_slots(emu, pocket)
    if 0 <= slot_index < len(slots):
        return slots[slot_index][0]
    return None


def _bag_full_reason(emu: Emu, item_id: int, quantity: int) -> str | None:
    save1, save2 = _save_blocks(emu)
    pocket = _pocket_of(item_id)
    capacity = POCKET_CAPACITIES[pocket]
    offset = _POCKET_OFFSETS[pocket]
    key = _u16(save2, SB2_ENCRYPTION_KEY)
    empty = False
    for index in range(capacity):
        base = offset + index * 4
        slot_item = _u16(save1, base)
        if slot_item == 0:
            empty = True
            continue
        if slot_item == item_id:
            current = _u16(save1, base + 2) ^ key
            if current + quantity > MAX_STACK:
                return (f"bag is full: {_item_name(item_id)} stack has "
                        f"{current} (max {MAX_STACK})")
            return None
    if not empty:
        return (f"bag is full: no empty slot in "
                f"{POCKET_NAMES[pocket]} ({capacity} slots)")
    return None


# -- read_shop / shop_open ---------------------------------------------------

def _shop_cursor_index(shop_struct: dict) -> int:
    return shop_struct["items_above"] + shop_struct["cursor_row"]


def read_shop(emu: Emu) -> dict | None:
    """Decode the shop screen from RAM, or None when no shop screen is open.

    Stages:
      buy_sell_menu  BUY / SELL / SEE YA menu (cursor 0 BUY, 1 SELL, 2 SEE YA)
      buy_list       mart item list (cursor is the stock index, itemCount=CANCEL)
      quantity       buying quantity prompt (extra: quantity, max_quantity, item)
      confirm        yes/no box (cursor 0 YES, 1 NO; extra: mode, quantity,
                     item, total)
      text           a shop message or between-screen wait (extra: mode)
      sell_bag       the bag opened from SELL (cursor is the bag list index)
      sell_quantity  selling quantity prompt (extra: quantity, max_quantity,
                     item)
    """
    cb2 = emu.read_u32(GMAIN_CALLBACK2)
    tasks = _active_tasks(emu)
    shop_struct = _shop_struct(emu)
    stock = _stock(shop_struct)
    money = read_money(emu)

    def result(stage: str, cursor: int = 0, **extra) -> dict:
        out = {
            "stage": stage,
            "items": stock,
            "cursor": int(cursor),
            "money": money,
        }
        out.update(extra)
        return out

    if TASK_SHOP_MENU in tasks:
        return result("buy_sell_menu", emu.read_u8(S_MENU_CURSOR))

    bag = _bag_state(emu)
    if cb2 == CB2_BAG_MENU and bag["location"] == ITEM_MENU_LOCATION_SHOP:
        pocket = bag["pocket"]
        if 0 <= pocket < 3:
            bag_cursor = bag["items_above"][pocket] + bag["cursor_pos"][pocket]
        else:
            bag_cursor = 0
        if TASK_BAG_MENU_INPUT in tasks:
            return result("sell_bag", bag_cursor, mode="sell", pocket=pocket)
        if TASK_SELL_QUANTITY in tasks:
            data = tasks[TASK_SELL_QUANTITY][1]
            quantity = max(0, data[8])
            max_quantity = max(0, data[2])
            slot = data[1]
            item_id = _slot_item_id(emu, pocket, slot)
            return result(
                "sell_quantity", bag_cursor, mode="sell", pocket=pocket,
                quantity=quantity, max_quantity=max_quantity, item=item_id,
                name=_item_name(item_id))
        if TASK_YES_NO in tasks:
            data = tasks[TASK_YES_NO][1]
            quantity = data[8] if data[8] > 0 else 1
            slot = data[1]
            item_id = _slot_item_id(emu, pocket, slot)
            unit_price = _PRICES.get(item_id, 0) if item_id else 0
            total = (unit_price // SELL_FRACTION_DIVISOR) * quantity
            return result(
                "confirm", emu.read_u8(S_MENU_CURSOR), mode="sell",
                pocket=pocket, quantity=quantity, item=item_id,
                name=_item_name(item_id), total=total)
        if TASK_WAIT_PRESS_AB_AFTER_SELL in tasks:
            data = tasks[TASK_WAIT_PRESS_AB_AFTER_SELL][1]
            quantity = data[8] if data[8] > 0 else None
            item_id = _slot_item_id(emu, pocket, data[1])
            return result(
                "text", bag_cursor, mode="sell", pocket=pocket,
                quantity=quantity, item=item_id, name=_item_name(item_id))
        if TASK_CONTINUE_MESSAGE in tasks:
            data = tasks[TASK_CONTINUE_MESSAGE][1]
            quantity = data[8] if data[8] > 0 else None
            item_id = _slot_item_id(emu, pocket, data[1])
            return result(
                "text", bag_cursor, mode="sell", pocket=pocket,
                quantity=quantity, item=item_id, name=_item_name(item_id))
        return result("text", bag_cursor, mode="sell", pocket=pocket)

    if cb2 in (CB2_BUY_MENU, CB2_INIT_BUY_MENU):
        list_cursor = _shop_cursor_index(shop_struct)
        if TASK_BUY_QUANTITY in tasks:
            data = tasks[TASK_BUY_QUANTITY][1]
            item_id = data[5]
            return result(
                "quantity", list_cursor, mode="buy", quantity=max(0, data[1]),
                max_quantity=shop_struct["max_quantity"], item=item_id,
                name=_item_name(item_id),
                unit_price=_PRICES.get(item_id, 0))
        if TASK_YES_NO in tasks:
            data = tasks[TASK_YES_NO][1]
            item_id = data[5]
            return result(
                "confirm", emu.read_u8(S_MENU_CURSOR), mode="buy",
                quantity=max(0, data[1]), item=item_id,
                name=_item_name(item_id), total=shop_struct["item_price"])
        if TASK_BUY_MENU in tasks:
            return result("buy_list", list_cursor)
        if TASK_RETURN_TO_ITEM_LIST in tasks:
            data = tasks[TASK_RETURN_TO_ITEM_LIST][1]
            item_id = data[5]
            return result(
                "text", list_cursor, mode="buy", quantity=max(0, data[1]),
                item=item_id, name=_item_name(item_id))
        if TASK_CONTINUE_MESSAGE in tasks:
            data = tasks[TASK_CONTINUE_MESSAGE][1]
            item_id = data[5]
            quantity = data[1] if data[1] > 0 else None
            return result(
                "text", list_cursor, mode="buy", quantity=quantity,
                item=item_id, name=_item_name(item_id))
        return result("text", list_cursor, mode="buy")

    return None


def shop_open(emu: Emu) -> bool:
    """Cheap test for an active shop interface (menu, list, or sub-screen).

    True while the BUY / SELL / SEE YA menu, the buy list, a shop quantity or
    yes/no screen, or the SELL bag screen is open.
    """
    cb2 = emu.read_u32(GMAIN_CALLBACK2)
    if cb2 in (CB2_BUY_MENU, CB2_INIT_BUY_MENU):
        return True
    tasks = _active_tasks(emu)
    if TASK_SHOP_MENU in tasks:
        return True
    if cb2 == CB2_BAG_MENU:
        bag = _bag_state(emu)
        if bag["location"] == ITEM_MENU_LOCATION_SHOP:
            return True
    # Transient shop tasks during a fade may still be active.
    if any(func in tasks for func in (
            TASK_BUY_MENU, TASK_BUY_QUANTITY, TASK_RETURN_TO_ITEM_LIST,
            TASK_SELL_QUANTITY, TASK_WAIT_PRESS_AB_AFTER_SELL)):
        return True
    return False


def at_menu(emu: Emu) -> bool:
    """True when the BUY / SELL / SEE YA menu waits for a choice."""
    shown = read_shop(emu) if shop_open(emu) else None
    return bool(shown) and shown["stage"] == "buy_sell_menu"


def screen_line(emu: Emu) -> str:
    """What the clerk sells, as the player would read it in the BUY list."""
    items = (read_shop(emu) or {}).get("items") or []
    return "Shop sells: " + ", ".join(
        f"{item['name']} {item['price']}" for item in items)


# -- driving helpers ---------------------------------------------------------

TAP_WAIT = 14
KEY_WAIT = 16
POLL_STEP = 10
# The buy list and the sell bag create their input task while the palette is
# still fading in; the task ignores input until gPaletteFade.active clears.
# Wait past the fade before tapping A or moving the cursor.
SETTLE_FRAMES = 60


def _tap(emu: Emu, key: str, wait: int = TAP_WAIT) -> None:
    emu.press(key)
    emu.step(wait)


def _wait_stage(emu: Emu, wanted: set[str],
                frames: int = 1200) -> dict | None:
    waited = 0
    while waited <= frames:
        shop = read_shop(emu)
        if shop is not None and shop["stage"] in wanted:
            return shop
        emu.step(POLL_STEP)
        waited += POLL_STEP
    return read_shop(emu)


def _move_menu_cursor(emu: Emu, target: int, limit: int = 8) -> bool:
    for _ in range(limit):
        cursor = emu.read_u8(S_MENU_CURSOR)
        if cursor == target:
            return True
        _tap(emu, "down" if target > cursor else "up", KEY_WAIT)
    return emu.read_u8(S_MENU_CURSOR) == target


def _stock_cursor(emu: Emu) -> int:
    raw = emu.read_bytes(S_SHOP_DATA + SHOP_ITEMS_ABOVE, 4)
    return _u16(raw, 0) + _u16(raw, 2)


def _move_stock_cursor(emu: Emu, target: int, limit: int = 80) -> bool:
    for _ in range(limit + 4):
        cursor = _stock_cursor(emu)
        if cursor == target:
            return True
        _tap(emu, "down" if target > cursor else "up", KEY_WAIT)
    return _stock_cursor(emu) == target


def _move_bag_cursor(emu: Emu, target: int, limit: int = 80) -> bool:
    for _ in range(limit + 4):
        bag = _bag_state(emu)
        pocket = bag["pocket"]
        if not 0 <= pocket < 3:
            return False
        cursor = bag["items_above"][pocket] + bag["cursor_pos"][pocket]
        if cursor == target:
            return True
        _tap(emu, "down" if target > cursor else "up", KEY_WAIT)
    bag = _bag_state(emu)
    pocket = bag["pocket"]
    if not 0 <= pocket < 3:
        return False
    return bag["items_above"][pocket] + bag["cursor_pos"][pocket] == target


def _adjust_quantity(emu: Emu, task_func: int, index: int,
                     target: int) -> bool:
    for _ in range(80):
        data = _task_data(emu, task_func)
        if data is None:
            return False
        current = data[index]
        if current == target:
            return True
        if task_func == TASK_SELL_QUANTITY:
            maximum = data[2]
        else:
            maximum = _u16(emu.read_bytes(S_SHOP_DATA + SHOP_MAX_QUANTITY, 2), 0)
        difference = target - current
        if difference >= 10:
            key = "right"
        elif difference > 0:
            key = "up"
        elif difference <= -10:
            key = "left"
        else:
            key = "down"
        _tap(emu, key, KEY_WAIT)
        after = _task_data(emu, task_func)
        if after is None:
            return False
        if after[index] == current:
            # One retry in case the first press landed during a frame skip,
            # then give up rather than spin at a clamp.
            _tap(emu, key, KEY_WAIT)
            after = _task_data(emu, task_func)
            if after is None or after[index] == current:
                return False
        if not 1 <= after[index] <= max(1, maximum):
            return False
    data = _task_data(emu, task_func)
    return data is not None and data[index] == target


def _set_bag_pocket(emu: Emu, target: int) -> bool:
    for _ in range(6):
        bag = _bag_state(emu)
        current = bag["pocket"]
        if current == target and _task_data(emu, TASK_BAG_MENU_INPUT) is not None:
            return True
        if current == target:
            if _wait_task(emu, TASK_BAG_MENU_INPUT, 300, POLL_STEP) is not None:
                return True
        key = "left" if target < current else "right"
        _tap(emu, key, KEY_WAIT)
        waited = 0
        while waited <= 400:
            bag = _bag_state(emu)
            if (bag["pocket"] == target
                    and _task_data(emu, TASK_BAG_MENU_INPUT) is not None):
                return True
            emu.step(POLL_STEP)
            waited += POLL_STEP
    return _bag_state(emu)["pocket"] == target


def _recover_to_menu(emu: Emu) -> dict | None:
    """Best effort: back out of shop sub-screens to BUY/SELL/SEE YA."""
    for _ in range(40):
        shop = read_shop(emu)
        stage = shop["stage"] if shop else None
        if stage == "buy_sell_menu":
            return shop
        if stage in ("buy_list", "quantity", "sell_quantity", "sell_bag"):
            _tap(emu, "b", 40)
        elif stage == "confirm":
            cursor = emu.read_u8(S_MENU_CURSOR)
            if cursor != 1:
                _tap(emu, "down" if cursor == 0 else "up", KEY_WAIT)
            _tap(emu, "a", 40)
        elif stage == "text":
            if _task_data(emu, TASK_RETURN_TO_ITEM_LIST) is not None \
                    or _task_data(emu, TASK_WAIT_PRESS_AB_AFTER_SELL) is not None:
                _tap(emu, "a", 40)
            else:
                emu.step(40)
        else:
            emu.step(40)
    return read_shop(emu)


def _find_stock_entry(stock: list[dict], item_name: str | int) -> dict | None:
    if isinstance(item_name, int) and not isinstance(item_name, bool):
        return next((entry for entry in stock if entry["item"] == item_name),
                    None)
    wanted = _normalize_name(item_name)
    for entry in stock:
        if _normalize_name(entry["name"]) == wanted:
            return entry
    item_id = _item_id_by_name(str(item_name))
    if item_id is not None:
        return next((entry for entry in stock if entry["item"] == item_id),
                    None)
    return None


# -- public actions ----------------------------------------------------------

def buy(emu: Emu, item_name: str, quantity: int) -> str:
    """Buy ``quantity`` of ``item_name`` at the open mart (1-99)."""
    shop = read_shop(emu)
    if shop is None:
        return "error: no shop is open"
    if shop["stage"] != "buy_sell_menu":
        return (f"error: buy is only legal at the BUY/SELL/SEE YA menu, "
                f"not {shop['stage']}")
    if (not isinstance(quantity, int) or isinstance(quantity, bool)
            or not 1 <= quantity <= MAX_QUANTITY):
        return f"error: quantity must be 1 to {MAX_QUANTITY}"

    stock = shop["items"]
    entry = _find_stock_entry(stock, item_name)
    if entry is None:
        sold = ", ".join(f"{item['name']} ({item['price']})" for item in stock)
        return f"error: {item_name!r} is not sold here; sold: {sold}"
    item_id = entry["item"]
    name = entry["name"]
    price = entry["price"]
    if price <= 0:
        return f"error: {name} has no price and cannot be bought"

    money = shop["money"]
    total = price * quantity
    if money < total:
        affordable = money // price
        return (f"error: not enough money for {quantity} {name}: price "
                f"{price} each, total {total}; you have {money} and can "
                f"afford {affordable}")
    full_reason = _bag_full_reason(emu, item_id, quantity)
    if full_reason:
        return f"error: {full_reason}"

    before_money = money
    before_quantity = _bag_quantity(emu, item_id)
    stock_index = next(index for index, item in enumerate(stock)
                       if item["item"] == item_id)

    def fail(message: str) -> str:
        _recover_to_menu(emu)
        return f"error: {message}"

    if not _move_menu_cursor(emu, 0):
        return fail("could not move the menu cursor to BUY")
    _tap(emu, "a", 24)
    state = _wait_stage(emu, {"buy_list"}, 800)
    if state is None or state["stage"] != "buy_list":
        stage = state["stage"] if state else "closed"
        return fail(f"the buy list did not open (stage {stage})")
    emu.step(SETTLE_FRAMES)
    if not _move_stock_cursor(emu, stock_index):
        return fail(f"could not move the list cursor to {name}")
    state = read_shop(emu)
    if state is None or state["cursor"] != stock_index:
        return fail(f"list cursor is not on {name}")
    _tap(emu, "a", 24)
    state = _wait_stage(emu, {"quantity"}, 1200)
    if state is None or state["stage"] != "quantity":
        stage = state["stage"] if state else "closed"
        return fail(f"the quantity screen did not open (stage {stage})")
    if not _adjust_quantity(emu, TASK_BUY_QUANTITY, 1, quantity):
        return fail(f"could not set the quantity to {quantity}")
    state = read_shop(emu)
    if state is None or state.get("quantity") != quantity:
        return fail(f"quantity screen does not show {quantity}")
    _tap(emu, "a", 24)
    state = _wait_stage(emu, {"confirm"}, 1200)
    if state is None or state["stage"] != "confirm":
        stage = state["stage"] if state else "closed"
        return fail(f"the purchase confirmation did not open "
                    f"(stage {stage})")
    if state.get("total") != total:
        return fail(f"confirmation total is {state.get('total')}, "
                    f"expected {total}")
    if not _move_menu_cursor(emu, 0):
        return fail("could not select YES")
    _tap(emu, "a", 24)
    if _wait_task(emu, TASK_RETURN_TO_ITEM_LIST, 1500, POLL_STEP) is None:
        return fail("the purchase did not finish")

    after_money = read_money(emu)
    after_quantity = _bag_quantity(emu, item_id)
    if after_quantity != before_quantity + quantity:
        return fail(f"{name} quantity {before_quantity}->{after_quantity}, "
                    f"expected {before_quantity + quantity}")
    if after_money != before_money - total:
        return fail(f"money {before_money}->{after_money}, "
                    f"expected {before_money - total}")

    _tap(emu, "a", 24)
    state = _wait_stage(emu, {"buy_list"}, 400)
    if state is None or state["stage"] != "buy_list":
        return fail("could not return to the item list after buying")
    emu.step(SETTLE_FRAMES)
    _tap(emu, "b", 24)
    state = _wait_stage(emu, {"buy_sell_menu"}, 1000)
    if state is None or state["stage"] != "buy_sell_menu":
        return fail("could not return to the BUY/SELL/SEE YA menu")

    final_money = read_money(emu)
    final_quantity = _bag_quantity(emu, item_id)
    if final_money != after_money or final_quantity != after_quantity:
        return fail(f"transaction did not hold after returning to the menu "
                    f"(money {final_money}, quantity {final_quantity})")
    return (f"ok: bought {quantity} {name} for {total}; money "
            f"{before_money}->{after_money}")


def sell(emu: Emu, item_name: str, quantity: int) -> str:
    """Sell ``quantity`` of a bag item (1-99) at the open mart."""
    shop = read_shop(emu)
    if shop is None:
        return "error: no shop is open"
    if shop["stage"] != "buy_sell_menu":
        return (f"error: sell is only legal at the BUY/SELL/SEE YA menu, "
                f"not {shop['stage']}")
    if (not isinstance(quantity, int) or isinstance(quantity, bool)
            or not 1 <= quantity <= MAX_QUANTITY):
        return f"error: quantity must be 1 to {MAX_QUANTITY}"

    if isinstance(item_name, int) and not isinstance(item_name, bool):
        item_id = item_name if item_name in ITEMS else None
    else:
        item_id = _item_id_by_name(str(item_name))
    if item_id is None:
        return f"error: unknown item {item_name!r}"
    name = _item_name(item_id)
    pocket = _pocket_of(item_id)
    if pocket == _POCKET_KEY_ITEMS:
        return f"error: {name} is a key item and cannot be sold"
    if pocket not in (0, 2):
        return (f"error: {name} is in the {POCKET_NAMES[pocket]} pocket, "
                "which this shop tool cannot sell from")
    price = _PRICES.get(item_id, 0)
    if price <= 0:
        return f"error: {name} cannot be sold"
    owned = _bag_quantity(emu, item_id)
    if owned <= 0:
        return f"error: {name} is not in the bag"
    if quantity > owned:
        return f"error: you only have {owned} {name}, cannot sell {quantity}"

    before_money = shop["money"]
    before_quantity = owned
    proceeds = (price // SELL_FRACTION_DIVISOR) * quantity

    def fail(message: str) -> str:
        _recover_to_menu(emu)
        return f"error: {message}"

    if not _move_menu_cursor(emu, 1):
        return fail("could not move the menu cursor to SELL")
    _tap(emu, "a", 24)
    state = _wait_stage(emu, {"sell_bag"}, 1000)
    if state is None or state["stage"] != "sell_bag":
        stage = state["stage"] if state else "closed"
        return fail(f"the bag did not open for selling (stage {stage})")
    emu.step(SETTLE_FRAMES)
    if not _set_bag_pocket(emu, pocket):
        return fail(f"could not switch the bag to the {POCKET_NAMES[pocket]} "
                    "pocket")
    slots = _pocket_slots(emu, pocket)
    slot_index = next((index for index, (iid, qty) in enumerate(slots)
                       if iid == item_id and qty > 0), None)
    if slot_index is None:
        return fail(f"{name} is no longer in the bag")
    if not _move_bag_cursor(emu, slot_index):
        return fail(f"could not move the bag cursor to {name}")
    state = read_shop(emu)
    if state is None or state["stage"] != "sell_bag":
        return fail("bag menu did not stay open")
    _tap(emu, "a", 24)
    state = _wait_stage(emu, {"sell_quantity", "confirm"}, 1000)
    if state is None or state["stage"] not in ("sell_quantity", "confirm"):
        stage = state["stage"] if state else "closed"
        return fail(f"the sell prompt did not open (stage {stage})")
    if state["stage"] == "sell_quantity":
        if not _adjust_quantity(emu, TASK_SELL_QUANTITY, 8, quantity):
            return fail(f"could not set the sell quantity to {quantity}")
        state = read_shop(emu)
        if state is None or state.get("quantity") != quantity:
            return fail(f"sell quantity screen does not show {quantity}")
        _tap(emu, "a", 24)
        state = _wait_stage(emu, {"confirm"}, 1000)
    if state is None or state["stage"] != "confirm":
        stage = state["stage"] if state else "closed"
        return fail(f"the sale confirmation did not open (stage {stage})")
    if state.get("total") != proceeds:
        return fail(f"confirmation total is {state.get('total')}, "
                    f"expected {proceeds}")
    if not _move_menu_cursor(emu, 0):
        return fail("could not select YES")
    _tap(emu, "a", 24)
    if _wait_task(emu, TASK_WAIT_PRESS_AB_AFTER_SELL, 1500,
                  POLL_STEP) is None:
        return fail("the sale did not finish")

    after_money = read_money(emu)
    after_quantity = _bag_quantity(emu, item_id)
    if after_quantity != before_quantity - quantity:
        return fail(f"{name} quantity {before_quantity}->{after_quantity}, "
                    f"expected {before_quantity - quantity}")
    if after_money != before_money + proceeds:
        return fail(f"money {before_money}->{after_money}, "
                    f"expected {before_money + proceeds}")

    _tap(emu, "a", 24)
    state = _wait_stage(emu, {"sell_bag"}, 500)
    if state is None or state["stage"] != "sell_bag":
        return fail("could not return to the bag after selling")
    emu.step(SETTLE_FRAMES)
    _tap(emu, "b", 24)
    state = _wait_stage(emu, {"buy_sell_menu"}, 1000)
    if state is None or state["stage"] != "buy_sell_menu":
        return fail("could not return to the BUY/SELL/SEE YA menu")

    final_money = read_money(emu)
    final_quantity = _bag_quantity(emu, item_id)
    if final_money != after_money or final_quantity != after_quantity:
        return fail(f"transaction did not hold after returning to the menu "
                    f"(money {final_money}, quantity {final_quantity})")
    return (f"ok: sold {quantity} {name} for {proceeds}; money "
            f"{before_money}->{after_money}")


def _only_default_tasks(emu: Emu) -> bool:
    """True when no task beyond the field's idle tasks is active."""
    active = _active_tasks(emu)
    return all(func in (0x08079E0D, 0x0806E811, 0x0806E83D)
               for func in active)


def leave_shop(emu: Emu) -> str:
    """Leave the mart conversation and return to free movement."""
    shop = read_shop(emu)
    if shop is None:
        return "error: no shop is open"
    reached_menu = False
    for _ in range(80):
        shop = read_shop(emu)
        if shop is None:
            # Between the bag/buy list closing and the "anything else?"
            # message recreating SEE YA the shop briefly reads as None.
            emu.step(40)
            continue
        stage = shop["stage"]
        if stage == "buy_sell_menu":
            reached_menu = True
            break
        if stage in ("buy_list", "quantity", "sell_quantity", "sell_bag"):
            _tap(emu, "b", 40)
        elif stage == "confirm":
            cursor = emu.read_u8(S_MENU_CURSOR)
            if cursor != 1:
                _tap(emu, "down" if cursor == 0 else "up", KEY_WAIT)
            _tap(emu, "a", 40)
        elif stage == "text":
            if _task_data(emu, TASK_RETURN_TO_ITEM_LIST) is not None \
                    or _task_data(emu, TASK_WAIT_PRESS_AB_AFTER_SELL) is not None:
                _tap(emu, "a", 40)
            else:
                emu.step(40)
        else:
            emu.step(40)
    if not reached_menu:
        return "error: could not reach the BUY/SELL/SEE YA menu"
    if not _move_menu_cursor(emu, 2):
        return "error: could not select SEE YA"
    _tap(emu, "a", 24)

    waited = 0
    while waited <= 1200:
        if (read_shop(emu) is None and emu.read_u32(GMAIN_CALLBACK2) == CB2_FIELD
                and _task_data(emu, TASK_DRAW_FIELD_MESSAGE) is None
                and _only_default_tasks(emu)):
            return "ok: left the shop; player free"
        emu.step(POLL_STEP)
        waited += POLL_STEP
    return "error: the shop conversation did not close"
