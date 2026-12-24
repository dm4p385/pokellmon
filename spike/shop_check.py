"""Live FireRed Poke Mart checks: stock, buy, sell, errors, leave.

    .venv/bin/python spike/shop_check.py

Drives the real mGBA emulator (FireRed US v1.0) from save states in states/:
- Viridian City Mart from route_08_parcel_delivered (parcel done, clerk sells),
  walking Oak's lab -> Pallet Town -> Route 1 -> Viridian City -> the mart.
- Pewter City Mart from route_16_pewter_healed.

Every expected stock list is parsed from the pret/pokefirered sources fetched
under scratch/shop/pret/ (same commit as scratch/pret/SOURCES.md), with the
hard-coded fallback values if those files are absent.  Every transaction is
verified from RAM through SaveBlock1/SaveBlock2 money and state.read_bag.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.navigation import Navigator  # noqa: E402
from pokellmon.shop import (buy, leave_shop, read_money, read_shop, sell,  # noqa: E402
                            shop_open)
from pokellmon.state import (SAVE_BLOCK1_PTR, SAVE_BLOCK2_PTR, read_save_block,  # noqa: E402
                             read_state)
from pokellmon.world import WorldMemory  # noqa: E402

ROM = ROOT / "rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
PRET = ROOT / "scratch/shop/pret"

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'} {name}"
          + (f": {detail}" if detail else ""))
    return ok


def new_emu() -> Emu:
    return Emu(ROM, states_dir=STATES)


# -- independent RAM checks --------------------------------------------------

def check_money(emu: Emu) -> int:
    save1 = read_save_block(emu, SAVE_BLOCK1_PTR)
    save2 = read_save_block(emu, SAVE_BLOCK2_PTR)
    raw = int.from_bytes(save1[0x290:0x294], "little")
    key = int.from_bytes(save2[0xF20:0xF24], "little")
    return raw ^ key


def bag_items(emu: Emu) -> list[tuple[int, int]]:
    return [(slot["item"], slot["quantity"])
            for slot in read_state(emu)["bag"]["items"]]


def budget_state(emu: Emu, expected_money: int,
                 expected_items: list[tuple[int, int]]) -> tuple[bool, str]:
    money = check_money(emu)
    same_reader = read_money(emu) == money
    items = bag_items(emu)
    ok = same_reader and money == expected_money and items == expected_items
    detail = (f"money={money} (want {expected_money}), "
              f"items={items} (want {expected_items})")
    if not same_reader:
        detail += f", read_money={read_money(emu)}"
    return ok, detail


def add_items(items: list[tuple[int, int]], item: int,
              quantity: int) -> list[tuple[int, int]]:
    out = list(items)
    for index, (iid, qty) in enumerate(out):
        if iid == item:
            out[index] = (iid, qty + quantity)
            return out
    out.append((item, quantity))
    return out


def remove_items(items: list[tuple[int, int]], item: int,
                 quantity: int) -> list[tuple[int, int]]:
    out = []
    for iid, qty in items:
        if iid == item:
            qty -= quantity
            if qty > 0:
                out.append((iid, qty))
        else:
            out.append((iid, qty))
    return out


# -- pret stock parser -------------------------------------------------------

_FALLBACK = {
    "ViridianCity_Mart": [4, 13, 14, 18],
    "PewterCity_Mart": [4, 13, 14, 18, 17, 15, 85, 86],
}
_FALLBACK_PRICES = {
    4: 200, 13: 300, 14: 100, 18: 200, 17: 250, 15: 250, 85: 550,
    86: 350,
}


def expected_stock(map_raw: str) -> list[dict]:
    """Stock list from pret data/maps/<map>/scripts.inc + items.json."""
    header = PRET / "include/constants/items.h"
    script = PRET / "data/maps" / map_raw / "scripts.inc"
    items_json = PRET / "src/data/items.json"
    try:
        ids = {
            match.group(1): int(match.group(2))
            for match in re.finditer(
                r"#define\s+(ITEM_\w+)\s+(\d+)", header.read_text())
        }
        text = script.read_text()
        label = f"{map_raw}_Items::"
        block = text.split(label, 1)[1]
        names = re.findall(r"\.2byte\s+(ITEM_\w+)", block)
        item_ids = []
        for name in names:
            if name == "ITEM_NONE":
                break
            item_ids.append(ids[name])
        data = json.loads(items_json.read_text())["items"]
        by_id = {entry["itemId"]: entry for entry in data}
        expected = []
        for item_id, name in zip(item_ids, names):
            entry = by_id[name]
            expected.append({
                "item": item_id,
                "name": entry["english"],
                "price": int(entry["price"]),
            })
        if expected:
            return expected
    except (OSError, KeyError, ValueError, IndexError):
        pass
    return [{"item": item_id,
             "name": __import__("pokellmon.data", fromlist=["ITEMS"]).ITEMS[item_id],
             "price": _FALLBACK_PRICES[item_id]}
            for item_id in _FALLBACK[map_raw]]


def stock_ids(expected: list[dict]) -> list[int]:
    return [entry["item"] for entry in expected]


# -- reaching the shop in the real game --------------------------------------

def go_free(emu: Emu) -> None:
    for _ in range(12):
        state = read_state(emu)
        if state["situation"] == "free":
            return
        if state["situation"] in ("dialogue", "choice"):
            emu.press("a")
            emu.step(60)
        else:
            emu.step(30)


def open_mart(state_name: str, path: list[str],
              map_raw: str) -> tuple[Emu, dict]:
    emu = new_emu()
    emu.load_state(state_name)
    go_free(emu)
    world = WorldMemory()
    nav = Navigator(emu, world=world, enforce_seen=False)
    for target in path:
        state = read_state(emu)
        world.update(state, 1)
        result = nav.walk_to_map(target)
        if not result.startswith("ok"):
            raise RuntimeError(f"walk_to_map({target!r}) -> {result}")
        go_free(emu)
    state = read_state(emu)
    world.update(state, 1)
    clerk = next((point["label"] for point in nav._point_list(state)
                  if point["kind"] == "npc"
                  and tuple(point["tile"]) == (2, 3)), None)
    if clerk is None:
        raise RuntimeError(f"no clerk label at (2, 3) in {state['map_name']}")
    result = nav.talk_to(clerk)
    if not result.startswith("ok"):
        raise RuntimeError(f"talk_to({clerk}) -> {result}")
    waited = 0
    while waited <= 1200:
        shop = read_shop(emu)
        if shop is not None and shop["stage"] == "buy_sell_menu":
            emu.step(20)
            return emu, read_shop(emu)
        emu.step(10)
        waited += 10
    raise RuntimeError(f"shop menu did not open in {map_raw}")


# -- checks ------------------------------------------------------------------

def check_viridian() -> None:
    expected = expected_stock("ViridianCity_Mart")
    emu, shop = open_mart(
        "route_08_parcel_delivered",
        ["Oak's lab", "Pallet Town", "Route 1", "Viridian City",
         "Viridian City Mart"],
        "ViridianCity_Mart",
    )
    ok = (shop["items"] == expected and shop["stage"] == "buy_sell_menu"
          and shop["cursor"] == 0 and shop_open(emu))
    check("viridian stock matches pret scripts", ok,
          f"stock={stock_ids(shop['items'])}, "
          f"expected={stock_ids(expected)}, money={shop['money']}")
    if not ok:
        check("viridian stock details", False,
              f"got {shop['items']} expected {expected}")
    leave = leave_shop(emu)
    check("viridian leave_shop", leave.startswith("ok") and
          read_shop(emu) is None and not shop_open(emu), leave)


def check_pewter() -> None:
    expected = expected_stock("PewterCity_Mart")
    emu, shop = open_mart(
        "route_16_pewter_healed", ["Pewter City Mart"], "PewterCity_Mart")
    initial_money = check_money(emu)
    initial_items = bag_items(emu)
    ok = (shop["items"] == expected and shop["stage"] == "buy_sell_menu"
          and shop["cursor"] == 0 and shop_open(emu)
          and shop["money"] == initial_money
          and initial_items == [])
    check("pewter stock matches pret scripts", ok,
          f"stock={stock_ids(shop['items'])}, "
          f"expected={stock_ids(expected)}, money={initial_money}")
    if not ok:
        check("pewter stock details", False,
              f"got items={shop['items']} money={shop['money']} "
              f"bag={initial_items} expected={expected}")

    # -- read_shop stage walk (no transaction) ------------------------------
    stage_ok = True
    stage_detail = []
    if shop["stage"] != "buy_sell_menu" or shop["cursor"] != 0:
        stage_ok = False
        stage_detail.append(f"menu={shop['stage']}/{shop['cursor']}")
    emu.press("down")
    emu.step(16)
    down = read_shop(emu)
    if down is None or down["cursor"] != 1:
        stage_ok = False
        stage_detail.append(f"menu down cursor={down and down['cursor']}")
    emu.press("up")
    emu.step(16)
    up = read_shop(emu)
    if up is None or up["cursor"] != 0:
        stage_ok = False
        stage_detail.append(f"menu up cursor={up and up['cursor']}")
    emu.press("a")
    emu.step(24)
    waited = 0
    while waited <= 800:
        cur = read_shop(emu)
        if cur and cur["stage"] == "buy_list":
            break
        emu.step(10)
        waited += 10
    emu.step(60)
    buy_list = read_shop(emu)
    if buy_list is None or buy_list["stage"] != "buy_list":
        stage_ok = False
        stage_detail.append(f"list={buy_list and buy_list['stage']}")
    emu.press("down")
    emu.step(16)
    moved = read_shop(emu)
    if moved is None or moved["cursor"] != 1:
        stage_ok = False
        stage_detail.append(f"list cursor={moved and moved['cursor']}")
    emu.press("a")
    emu.step(24)
    waited = 0
    while waited <= 1200:
        cur = read_shop(emu)
        if cur and cur["stage"] == "quantity":
            break
        emu.step(10)
        waited += 10
    quantity = read_shop(emu)
    if (quantity is None or quantity["stage"] != "quantity"
            or quantity["quantity"] != 1 or quantity["item"] != 13):
        stage_ok = False
        stage_detail.append(f"quantity={quantity}")
    emu.press("b")
    emu.step(24)
    waited = 0
    while waited <= 500:
        cur = read_shop(emu)
        if cur and cur["stage"] == "buy_list":
            break
        emu.step(10)
        waited += 10
    emu.press("a")
    emu.step(24)
    waited = 0
    while waited <= 1200:
        cur = read_shop(emu)
        if cur and cur["stage"] == "quantity":
            break
        emu.step(10)
        waited += 10
    emu.press("a")
    emu.step(24)
    waited = 0
    while waited <= 1200:
        cur = read_shop(emu)
        if cur and cur["stage"] == "confirm":
            break
        emu.step(10)
        waited += 10
    confirm = read_shop(emu)
    if (confirm is None or confirm["stage"] != "confirm"
            or confirm["cursor"] != 0):
        stage_ok = False
        stage_detail.append(f"confirm={confirm}")
    emu.press("b")
    emu.step(24)
    waited = 0
    while waited <= 500:
        cur = read_shop(emu)
        if cur and cur["stage"] == "buy_list":
            break
        emu.step(10)
        waited += 10
    back = read_shop(emu)
    if back is None or back["stage"] != "buy_list":
        stage_ok = False
        stage_detail.append(f"after confirm no={back and back['stage']}")
    emu.press("b")
    emu.step(24)
    waited = 0
    while waited <= 1000:
        cur = read_shop(emu)
        if cur and cur["stage"] == "buy_sell_menu":
            break
        emu.step(10)
        waited += 10
    menu = read_shop(emu)
    if menu is None or menu["stage"] != "buy_sell_menu":
        stage_ok = False
        stage_detail.append(f"back to menu={menu and menu['stage']}")
    econ_ok, econ_detail = budget_state(emu, initial_money, initial_items)
    if not econ_ok:
        stage_ok = False
        stage_detail.append(econ_detail)
    check("read_shop stages: menu/list/quantity/confirm", stage_ok,
          "; ".join(stage_detail) if stage_detail else
          "cursors and stages matched, no money spent")

    # -- buy 1 --------------------------------------------------------------
    expected_money = initial_money - 300
    expected_items = add_items(initial_items, 13, 1)
    result = buy(emu, "POTION", 1)
    econ_ok, econ_detail = budget_state(emu, expected_money, expected_items)
    menu = read_shop(emu)
    ok = (result.startswith("ok:") and econ_ok and menu is not None
          and menu["stage"] == "buy_sell_menu")
    check("buy 1 POTION", ok,
          f"{result}; {econ_detail}; stage={menu and menu['stage']}")

    # -- buy 3 --------------------------------------------------------------
    expected_money -= 900
    expected_items = add_items(expected_items, 13, 3)
    result = buy(emu, "POTION", 3)
    econ_ok, econ_detail = budget_state(emu, expected_money, expected_items)
    menu = read_shop(emu)
    ok = (result.startswith("ok:") and econ_ok and menu is not None
          and menu["stage"] == "buy_sell_menu"
          and "for 900" in result)
    check("buy 3 POTION", ok,
          f"{result}; {econ_detail}; stage={menu and menu['stage']}")

    # -- buy item needing scrolling (REPEL index 7, only 6 rows shown) ------
    stock_index = next(index for index, entry in enumerate(expected)
                       if entry["name"] == "REPEL")
    if stock_index < 6:
        check("REPEL is below the visible rows", False,
              f"stock index {stock_index} does not need scrolling")
    expected_money -= 350
    expected_items = add_items(expected_items, 86, 1)
    result = buy(emu, "REPEL", 1)
    econ_ok, econ_detail = budget_state(emu, expected_money, expected_items)
    menu = read_shop(emu)
    ok = (result.startswith("ok:") and econ_ok and menu is not None
          and menu["stage"] == "buy_sell_menu")
    check("buy REPEL (needs scrolling)", ok,
          f"stock index {stock_index}; {result}; {econ_detail}")

    # -- too expensive ------------------------------------------------------
    hash_before = emu.ram_hash()
    result = buy(emu, "POTION", 99)
    unchanged = emu.ram_hash() == hash_before
    econ_ok, econ_detail = budget_state(emu, expected_money, expected_items)
    affordable = expected_money // 300
    ok = (result.startswith("error:")
          and "not enough money" in result
          and "29700" in result and "300" in result
          and f"afford {affordable}" in result
          and unchanged and econ_ok)
    check("too expensive refused", ok,
          f"{result}; hash unchanged={unchanged}; {econ_detail}")

    # -- not sold here ------------------------------------------------------
    hash_before = emu.ram_hash()
    result = buy(emu, "ULTRA BALL", 1)
    unchanged = emu.ram_hash() == hash_before
    econ_ok, econ_detail = budget_state(emu, expected_money, expected_items)
    ok = (result.startswith("error:")
          and "not sold here" in result
          and "POTION" in result
          and unchanged and econ_ok)
    check("not sold refused", ok,
          f"{result}; hash unchanged={unchanged}; {econ_detail}")

    # -- sell 1 -------------------------------------------------------------
    expected_money += 150
    expected_items = remove_items(expected_items, 13, 1)
    result = sell(emu, "POTION", 1)
    econ_ok, econ_detail = budget_state(emu, expected_money, expected_items)
    menu = read_shop(emu)
    ok = (result.startswith("ok:") and "for 150" in result
          and econ_ok and menu is not None
          and menu["stage"] == "buy_sell_menu")
    check("sell 1 POTION", ok,
          f"{result}; {econ_detail}; stage={menu and menu['stage']}")

    # -- key item refused ---------------------------------------------------
    key_items = read_state(emu)["bag"]["key_items"]
    key_name = key_items[0]["name"] if key_items else "TEACHY TV"
    hash_before = emu.ram_hash()
    result = sell(emu, key_name, 1)
    unchanged = emu.ram_hash() == hash_before
    econ_ok, econ_detail = budget_state(emu, expected_money, expected_items)
    ok = (result.startswith("error:") and "key item" in result
          and unchanged and econ_ok)
    check("key item refused", ok,
          f"{result}; hash unchanged={unchanged}; {econ_detail}")

    # -- leave --------------------------------------------------------------
    before = read_state(emu)
    result = leave_shop(emu)
    after = read_state(emu)
    closed = read_shop(emu) is None and not shop_open(emu)
    emu.hold("right")
    emu.step(40)
    emu.release("right")
    emu.step(20)
    moved = read_state(emu)
    free = (moved["situation"] == "free"
            and (moved["x"], moved["y"]) != (after["x"], after["y"]))
    ok = result.startswith("ok:") and closed and free
    check("leave_shop returns player free", ok,
          f"{result}; shop closed={closed}; "
          f"pos ({before['x']},{before['y']})->({after['x']},{after['y']})"
          f"->({moved['x']},{moved['y']}); situation={moved['situation']}")


def main() -> int:
    print(f"ROM: {ROM}")
    try:
        check_viridian()
        check_pewter()
    except Exception as exc:  # keep the summary line even on setup failures
        check("shop_check setup", False, f"{type(exc).__name__}: {exc}")
    ok = all(passed for _, passed, _ in RESULTS)
    print(f"{'PASS' if ok else 'FAIL'} shop_check: "
          f"{'ALL PASS' if ok else 'FAILURES'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
