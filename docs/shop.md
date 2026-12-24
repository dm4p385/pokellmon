# Poke Mart shop tool (`src/pokellmon/shop.py`)

This module lets the harness buy and sell at a regular Poke Mart in Pokémon
FireRed (US v1.0, driven through mGBA from Python).  It only reads memory and
presses buttons, so it works with `Emu(strict=True)` and never writes game
memory.  Nothing is wired into the runner yet.

Run the live check with:

```bash
.venv/bin/python spike/shop_check.py
```

It drives the real game from `states/route_08_parcel_delivered` (walk to the
Viridian mart, parcel already delivered) and `states/route_16_pewter_healed`
(Pewter mart), and exits non-zero on any FAIL.

## API

All functions take the `Emu` instance:

- `read_shop(emu) -> dict | None`
  - `None` when no shop screen is open.
  - Otherwise: `{"stage", "items", "cursor", "money", ...}` where `items` is
    `[{"item": id, "name": name, "price": price}, ...]` in the clerk's actual
    stock order (read live from `sShopData.itemList`), `cursor` is the menu
    cursor or selected list index, and `money` is the decrypted wallet.
  - Stages observed:
    - `buy_sell_menu`: BUY / SELL / SEE YA; cursor 0 = BUY, 1 = SELL,
      2 = SEE YA.
    - `buy_list`: mart item list; cursor is the stock index (0..itemCount-1,
      itemCount = CANCEL).
    - `quantity`: buying quantity prompt; extras `quantity`, `max_quantity`,
      `item`, `name`, `unit_price`, `mode="buy"`.
    - `confirm`: yes/no box; cursor 0 = YES, 1 = NO; extras `mode`
      (`"buy"`/`"sell"`), `quantity`, `item`, `name`, `total`.
    - `text`: a shop message is printing or waiting (extras `mode` and,
      when known, `quantity`/`item`).
    - `sell_bag`: the bag opened from SELL; cursor is the bag list index;
      extras `mode="sell"`, `pocket`.
    - `sell_quantity`: selling quantity prompt; extras `quantity`,
      `max_quantity`, `item`, `name`, `mode="sell"`.
  - Note: the prompt named the five buy-flow stages; `sell_bag` and
    `sell_quantity` are added so a live sell screen is not misreported.
  - During brief fade transitions between screens `read_shop` can return
    `None` (for example after leaving the buy list while "Is there anything
    else I can help you with?" prints, before the menu is recreated).

- `shop_open(emu) -> bool`
  - Cheap check for the harness: true while the BUY / SELL / SEE YA menu,
    buy item list, quantity/confirm screen, or SELL bag screen is active.
    It reads the task list / callback / bag location, not SaveBlocks.

- `buy(emu, item_name, quantity) -> str`
  - Works from `buy_sell_menu`, leaves the player back at `buy_sell_menu`.
  - Accepts 1–99, item names matched case-insensitively (accents optional:
    `POKE BALL` matches `POKé BALL`).
  - Success: `ok: bought 3 POTION for 900; money 2888->1988` (verified from
    RAM: money and bag quantity must match the exact expected delta).
  - Errors (before any button press for precondition failures, so `ram_hash`
    is unchanged):
    - `error: 'ULTRA BALL' is not sold here; sold: ...`
    - `error: not enough money for 99 POTION: price 300 each, total 29700;
      you have 1638 and can afford 5`
    - `error: bag is full: ...` (no empty slot or stack would exceed 999)
    - `error: quantity must be 1 to 99`

- `sell(emu, item_name, quantity) -> str`
  - Works from `buy_sell_menu`, returns to `buy_sell_menu`.
  - FireRed sell price is `price // 2` per item.
  - Success: `ok: sold 1 POTION for 150; money 1638->1788`, verified from RAM.
  - Key items are refused before pressing anything: `error: TEACHY TV is a
    key item and cannot be sold`.  Also errors for unknown item, not in bag,
    quantity above owned, quantity outside 1–99, or a pocket this tool does
    not sell from (TM/HM, berries; items and Poké Balls are supported).

- `leave_shop(emu) -> str`
  - Navigates from any shop sub-screen back to SEE YA (or B-backs to the
    menu), selects SEE YA, waits for the field message task to finish and the
    player to be free.  Returns `ok: left the shop; player free`.
  - It refuses to press A once the menu is gone, so it cannot accidentally
    reopen the shop; the check then walks the player one tile to prove
    movement is unlocked.

## How the menus are driven

Buttons are held for 2 frames and released, with 14–16 frame settling pauses
(`Emu.press` + `emu.step`), the same style as `Tools.use_item` /
`use_field_item`.  Every visible screen is re-read from RAM rather than
trusted from button counts:

1. From `buy_sell_menu`, move the shared menu cursor (`sMenu.cursorPos`) to
   BUY or SELL and press A.
2. Wait for `gMain.callback2 == CB2_BuyMenu` / the buy task, then 60 frames
   for the palette fade (the buy task ignores input while
   `gPaletteFade.active`).
3. Buy list: read the absolute selected index from the two ListMenu fields
   in `sShopData`, tap up/down until it equals the target stock index, press A.
4. Quantity prompt: read/change the task's `data[1]` (buy) or `data[8]`
   (sell) using up/down (+1/-1) and right/left (+10/-10), stopping when RAM
   equals the requested quantity; check the displayed total in
   `sShopData.itemPrice` (`price * quantity`).
5. Confirm: the game's yes/no menu is the same `sMenu`; move cursor to YES
   (0) and press A, or NO/B to cancel.
6. Post-purchase: wait for `Task_ReturnToItemListAfterItemPurchase` (after
   it becomes active, money has been subtracted and the bag updated), verify
   both from RAM, press A to dismiss "Here you go! Thank you!", press B to
   exit the buy list, and wait for the "anything else?" message to recreate
   the BUY/SELL/SEE YA menu.
7. Selling: the bag opens via `GoToBagMenu(ITEMMENULOCATION_SHOP, ...)`.
   Switch pockets with left/right (`gBagMenuState.pocket` becomes the target,
   0 = items, 2 = Poké Balls), move the bag list cursor (sum of
   `itemsAbove[pocket]` and `cursorPos[pocket]` in `gBagMenuState`), press A
   on the item, set the quantity if asked, confirm YES, wait for
   `Task_WaitPressAB_AfterSell` (after the sale has added money and removed
   items), verify RAM, press A to dismiss, then B to close the bag and wait
   for the shop menu again.

## Addresses and evidence

All addresses are for FireRed US v1.0.  The check exercises every path live.

### Shop struct: `sShopData = 0x02039934` (EWRAM)

Source: `scratch/pret/full/.../src/shop.c` `struct ShopData`:

| offset | field | use |
| --- | --- | --- |
| 0x00 | callback | non-zero while shop script active (not used for detection) |
| 0x04 | itemList (ROM ptr) | u16 item ids, NUL-terminated |
| 0x08 | itemPrice (u32) | unit price, or unit price × count in quantity |
| 0x0C | `selectedRow` (u16) | **actually ListMenu `itemsAbove`** (see below) |
| 0x0E | `scrollOffset` (u16) | **actually ListMenu `cursorPos`** (see below) |
| 0x10 | itemCount (u16) | number of stock items |
| 0x12 | itemsShowed (u16) | rows shown (6 for regular mart) |
| 0x14 | maxQuantity (u16) | money / unit price, capped at 99 |
| 0x16 | flags bitfield | martType/fontId/itemSlot |
| 0x18 | unk18 | quantity scroll arrow state |

How 0x02039934 was found: EWRAM was scanned for a structure whose +0x04
word was a ROM pointer to a NUL-terminated list of item ids, whose +0x0C..0x18
fields fit the struct, and whose +0x10 count matched the list length.  In the
Pewter mart it resolved to pointer `0x0816A708` with
`[4, 13, 14, 18, 17, 15, 85, 86, 0]` and count 8; in Viridian it resolved to
`0x0816A298` with `[4, 13, 14, 18, 0]` and count 4.  Those match
`data/maps/PewterCity_Mart/scripts.inc` and
`data/maps/ViridianCity_Mart/scripts.inc` in pret.  (`scratch/pret/BPRE.ld`,
a symbol map from a newer expansion tree, also happens to list
`gShopData = 0x2039934`, but the runtime structure scan is the evidence used.)

The two ListMenu fields are easy to misread: `src/shop.c` line 878 calls
`ListMenuGetScrollAndRow(tListTaskId, &sShopData.scrollOffset,
&sShopData.selectedRow)`, and that function's parameters are
`(cursorPos, itemsAbove)`.  So offset 0x0E holds `cursorPos` (row on screen)
and 0x0C holds `itemsAbove` (scroll offset).  Live observation pressing down
on Pewter's list: offset 0x0C went 0,1,2,3,3,3,3,4,5 and offset 0x0E went
0,0,0,0,1,2,3,3,3; their sum is the absolute selected index (7 = REPEL).
`read_shop` and the tools use the sum.

### Menus and cursors

- `sMenu = 0x0203ADE4` (EWRAM), `sMenu.cursorPos = 0x0203ADE6`.
  The struct in `src/menu.c` is `{u8 left; u8 top; s8 cursorPos; s8
  minCursorPos; s8 maxCursorPos; u8 windowId; u8 fontId; u8 optionWidth; u8
  optionHeight; u8 columns; u8 rows; bool8 APressMuted}`.  At the mart menu
  the bytes at 0x0203ADE4 were `[0, 2, 0, 0, 2, 1, 2, 0, 16, 0, 0, 0]`:
  left 0, top 2, cursor 0, min 0, max 2 (three entries), optionHeight 16.
  Pressing down changed only 0x0203ADE6 (0→1→2).  The yes/no box created by
  `CreateYesNoMenuWithCallbacks` also uses `Menu_InitCursor`, and 0x0203ADE6
  read 0 at the purchase/sale confirmation.  This byte was already in
  `state.py` as `START_MENU_CURSOR` — it is the shared menu cursor, not a
  START-menu-only variable.

### Active tasks (`gTasks = 0x03005090`, 16 × 0x28 bytes)

`struct Task` is func u32 at +0, isActive u8 at +4, then s16 data[16] at +8.
Function pointers observed active in the real screens (all have the Thumb
bit set):

| address | function | screen |
| --- | --- | --- |
| 0x0809AC11 | Task_ShopMenu | BUY/SELL/SEE YA menu |
| 0x0809BBC1 | Task_BuyMenu | buy item list |
| 0x0809BD8D | Task_BuyHowManyDialogueHandleInput | buy quantity |
| 0x0809BF69 | Task_ReturnToItemListAfterItemPurchase | post-purchase "Here you go" wait (money already deducted) |
| 0x080BF535 | Task_ContinueTaskAfterMessagePrints | typing a shop message |
| 0x080BF561 | Task_CallYesOrNoCallback | confirm yes/no |
| 0x08108F0D | Task_BagMenu_HandleInput | SELL bag list |
| 0x0810A85D | Task_SelectQuantityToSell | sell quantity |
| 0x0810AAF5 | Task_WaitPressAB_AfterSell | post-sale message wait (money/items already changed) |
| 0x08069371 | Task_DrawFieldMessageBox | closure wait in `leave_shop` |

Task data observed: buy quantity count is `data[1]`, selected item id
`data[5]`; `sShopData.itemPrice` becomes `unit_price * count`; sell quantity
count is `data[8]`, max/owned `data[2]`, bag slot index `data[1]`.

### Callbacks and bag state

- `gMain.callback2`: `0x0809ADE5` (`CB2_BuyMenu`) while the buy list /
  quantity / confirm / shop messages are active; `0x0809AE15`
  (`CB2_InitBuyMenu`) during the initial buy-menu fade;
  `0x08107EE1` (`CB2_BagMenuRun`) while the SELL bag is open;
  `0x080565B5` at the field mart counter.
- `gBagMenuState = 0x0203ACFC`: bagCallback u32 @0, location u8 @4, bagOpen
  u8 @5, pocket u16 @6, itemsAbove[3] u16 @8/10/12, cursorPos[3] u16
  @14/16/18.  `location == 2` (`ITEMMENULOCATION_SHOP`) and
  `callback2 == CB2_BagMenuRun` identify the selling bag.  Before the bag
  opens these bytes hold stale values from other menus, so they are only
  read under that callback.  The selected bag list index is
  `itemsAbove[pocket] + cursorPos[pocket]`.
- `sShopMenuWindowId` and the window list are not used for detection;
  the task/callback combination was the stable signal across screens.

### Money and bag

- `SaveBlock1.money` is a u32 at SaveBlock1 + 0x290, stored XORed with
  SaveBlock2.encryptionKey (u32 at SaveBlock2 + 0xF20): `money = raw ^ key`
  (`src/money.c` `GetMoney`).  Verified on saved states (for example Viridian
  start reads 3080) and on every buy/sell in the check.
- Bag pockets: items @ SaveBlock1+0x310 (capacity 42), key items +0x3B8 (30),
  Poké Balls +0x430 (13), TM/HM +0x464 (58), berries +0x54C (43).  Each slot
  is `{u16 itemId, u16 quantity}`; quantity is XORed with the low 16 bits of
  the encryption key (`state.py` `read_bag`; `src/item.c`).  Capacities are
  from `include/constants/global.h`.  `shop.py` reads full capacities for
  bag-full checks; the live check cross-checks bag results through
  `state.read_bag`.
- Item prices in `shop.py` are embedded from pret
  `src/data/items.json` (same commit as `SOURCES.md`); item names come from
  `pokellmon.data.ITEMS`.  Stock ids/order are always read from the live
  `sShopData.itemList`, not hard-coded.

## Limits / not covered

- Only the regular Poke Mart shop menu (`pokemart` / `CreatePokemartMenu`)
  is handled.  Department store floors, TM/HM shops with the alternate
  `MART_TYPE_TMHM` layout, vending machines, and the Game Corner prize
  counter are different scripts/menus; not verified and not supported.
- Selling from the TM/HM case or berry pouch is refused by this tool; only
  the items (0) and Poké Balls (2) pockets are sold.  Key items are refused
  before pressing buttons (the game also refuses price-0 items).
- Quantity is limited to 1–99 (the game caps shop quantities at 99); stacks
  cap at 999.  Shop prices and the half-price sell rate are fixed FireRed
  values.
- Addresses are US v1.0 only; other ROM revisions/languages will differ.
- `read_shop` can return `None` for a few frames during palette fades or
  between the buy list closing and the menu recreating.
- Bag-full handling is implemented from the pocket capacities and stack cap
  and was verified by an in-memory filled-pocket test, not by filling a real
  bag through gameplay; the live check covers stock, scrolling, buy 1/buy 3,
  too expensive, not sold, sell 1, key item, and leave.
- No saving of game state or writes to memory are done by `shop.py` or the
  check.

## What the runner would need to offer it to a model

No runner edits were made (per task constraints).  To expose shop tools:

1. In `src/pokellmon/runner.py` (and prompt/schema tables), import
   `shop_open`, `read_shop`, `buy`, `sell`, `leave_shop`.
2. Only advertise the shop tools when `shop_open(emu)` is true; include a
   compact `read_shop(emu)` summary in the observation/prompt while in a
   shop: stage, money, stock with prices, cursor/selection, and current
   quantity/confirm details.  The model needs the exact stock names/prices
   to call `buy`/`sell` without guessing.
3. Add tool calls `buy(item_name, quantity)`, `sell(item_name, quantity)`,
   `leave_shop()` (optionally a read-only `shop` tool) mapped to these
   functions, keeping the existing `"ok: ..."` / `"error: ..."` result
   convention.  Precondition errors leave RAM untouched; successful calls
   are atomic and end back at BUY/SELL/SEE YA, except `leave_shop` which
   returns to free movement.
4. Consider recording the transaction in the journal/tool trace and adding
   `shop` to the situation/fact prompts; do not let other field tools run
   while a shop sub-screen is open, and call `leave_shop` before walking
   away.
