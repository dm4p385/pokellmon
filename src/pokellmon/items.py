"""Bag items the field (and battle) code can use on a party member.

The status bits are the game's ``status1`` bits (pret include/constants/
pokemon.h), the same values ``state.parse_mon`` reads from a party mon and
``sim.battle.Mon`` keeps. The HP amounts are pret src/data/items.h
``gItems`` heal amounts (255 means "all missing HP").
"""

from __future__ import annotations

STATUS_SLEEP = 0x7
STATUS_POISON = 1 << 3
STATUS_BURN = 1 << 4
STATUS_FREEZE = 1 << 5
STATUS_PARALYSIS = 1 << 6
STATUS_TOXIC = 1 << 7
STATUS_PSN_ANY = STATUS_POISON | STATUS_TOXIC
STATUS_ANY = (STATUS_SLEEP | STATUS_PSN_ANY | STATUS_BURN | STATUS_FREEZE
              | STATUS_PARALYSIS)

# HP restored, 255 = all missing HP. Full Restore also cures every status.
HP_ITEMS = {
    "POTION": 20, "SUPER POTION": 50, "HYPER POTION": 200,
    "MAX POTION": 255, "FRESH WATER": 50, "SODA POP": 60,
    "LEMONADE": 80, "MOOMOO MILK": 100, "BERRY JUICE": 20,
    "FULL RESTORE": 255,
}
# Status bits each item cures.
STATUS_ITEMS = {
    "ANTIDOTE": STATUS_PSN_ANY,
    "PARLYZ HEAL": STATUS_PARALYSIS,
    "AWAKENING": STATUS_SLEEP,
    "BURN HEAL": STATUS_BURN,
    "ICE HEAL": STATUS_FREEZE,
    "FULL HEAL": STATUS_ANY,
    "FULL RESTORE": STATUS_ANY,
    "LUM BERRY": STATUS_ANY,
    "HEAL POWDER": STATUS_ANY,
}
# The status bit each ailment label chooses, for a clear result line.
STATUS_WORDS = ((STATUS_SLEEP, "sleep"), (STATUS_PSN_ANY, "poison"),
                (STATUS_BURN, "burn"), (STATUS_FREEZE, "freeze"),
                (STATUS_PARALYSIS, "paralysis"))


def supported(name: str) -> bool:
    return name in HP_ITEMS or name in STATUS_ITEMS


def heal(name: str, hp: int, max_hp: int, status: int):
    """Apply an HP/status item.

    Returns ``(hp, status, healed, cured, usable)``: the new HP and status,
    HP restored, status bits cleared, and whether the item would do anything
    on this mon (False for a full-HP mon with no ailment to cure).
    """
    healed = cured = 0
    if name in HP_ITEMS and hp < max_hp:
        amount = HP_ITEMS[name]
        healed = max_hp - hp if amount == 255 else min(amount, max_hp - hp)
        hp += healed
    mask = STATUS_ITEMS.get(name, 0) & status
    if mask:
        cured = mask
        status &= ~mask
    usable = bool(healed or cured)
    return hp, status, healed, cured, usable
