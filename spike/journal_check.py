"""Verify H2 journal: message-box filtering, instruction pinning and retrieval."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.journal import Journal  # noqa: E402
from pokellmon.state import read_state  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
INSTRUCTION = "take it to him"


def main() -> None:
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    journal = Journal()
    ok = True

    def load(name: str) -> dict:
        emu.load_state(name)
        emu.step(30)
        return read_state(emu)

    def add(name: str, step: int) -> dict:
        state = load(name)
        entry = journal.add(state, step)
        if entry:
            print(f"entry {step:2} {entry.map:20} ({entry.x},{entry.y}) "
                  f"{entry.source:6} p{entry.page} {entry.text!r}")
        else:
            print(f"entry {step:2} {name:20} rejected ({state['situation']}, "
                  f"valid={state['text_valid']})")
        return state

    def retrieve(label: str, name: str, step: int,
                 field_only: bool = True) -> list[tuple[float, object]]:
        nonlocal ok
        state = load(name)
        first = journal.retrieve(state, step, field_only=field_only)
        second = journal.retrieve(state, step, field_only=field_only)
        stable = [(round(s, 6), e.text) for s, e in first] == [
            (round(s, 6), e.text) for s, e in second]
        tokens = sum(max(1, len(e.text) // 4) for _, e in first)
        battle_free = all(e.source != "battle" for _, e in first) if field_only else True
        ok = ok and stable and tokens <= 300 and battle_free
        print(f"retrieve {label}: {state['map_name']} step={step} stable={stable} "
              f"tokens={tokens} battle_free={battle_free}")
        for score, entry in first:
            print(f"  {score:5.2f} {entry.map:20} {entry.source:6} p{entry.page} "
                  f"{entry.text!r}")
        return first

    def instruction_position(result: list[tuple[float, object]], needle: str) -> int | None:
        for position, (_score, entry) in enumerate(result, start=1):
            if needle in entry.text.lower():
                return position
        return None

    # A run through the early game, with pages added in the order seen.
    add("sign_open", 0)
    sign_entry = journal.entries[0]
    ok = ok and sign_entry.source == "sign"
    print("sign source:", sign_entry.source)

    add("text_oldman", 1)
    add("text_oldman2", 2)
    add("text_mart", 3)
    add("text_parcel", 4)
    add("text_parcel2", 5)
    add("text_parcel_item", 6)
    add("lab_must_talented", 7)
    add("lab_delivery_offer", 8)
    add("lab_delivery_thanks", 9)
    add("battle_text", 10)

    # Menu text and undecodable pages are not journal entries.
    menu_state = load("menu_start")
    menu_entry = journal.add(menu_state, 11)
    menu_rejected = menu_entry is None
    print(f"reject menu: {menu_rejected} situation={menu_state['situation']}")
    ok = ok and menu_rejected

    moves_state = load("battle_moves")
    invalid_state = dict(moves_state, situation="dialogue")
    invalid_entry = journal.add(invalid_state, 12)
    invalid_rejected = invalid_entry is None and not moves_state["text_valid"]
    print(f"reject undecodable: {invalid_rejected} "
          f"valid={moves_state['text_valid']} text={moves_state['text']!r}")
    ok = ok and invalid_rejected

    # The parcel instruction stays in the top five from Route 1 through the
    # delivery text, regardless of the current map.
    for label, name, step in (
            ("Route 1", "route_1_parcel", 6),
            ("Pallet Town", "pallet_parcel", 6),
            ("Oak's lab parcel", "lab_parcel_received", 6)):
        result = retrieve(label, name, step)
        position = instruction_position(result, INSTRUCTION)
        print(f"  parcel instruction position: {position}")
        ok = ok and position is not None and position <= 5

    # At delivery, two instructions are pinned: "must be talented" and the
    # older parcel instruction. Neither is removed by the delivery text.
    for label, name, step in (
            ("delivery offer", "lab_delivery_offer", 8),
            ("delivery thanks", "lab_delivery_thanks", 9)):
        result = retrieve(label, name, step)
        parcel = instruction_position(result, INSTRUCTION)
        must = instruction_position(result, "must be talented")
        print(f"  pinned positions: parcel={parcel} must={must}")
        ok = ok and parcel is not None and parcel <= 5
        ok = ok and must is not None and must <= 5

    battle = retrieve("battle-field", "battle_text", 10, field_only=True)
    ok = ok and all(entry.source != "battle" for _score, entry in battle)

    # A newer battle instruction must not consume a field-retrieval pin.
    edge = Journal()
    edge_state = load("text_parcel2")
    edge.add(dict(edge_state, text="You must deliver this parcel.",
                  situation="dialogue", text_valid=True), 1)
    edge.add(dict(edge_state, text="You can't run from a trainer battle!",
                  situation="battle", text_source="battle", text_valid=True), 2)
    battle_pin = edge.instruction_indices(max_step=2, field_only=True) == [0]
    ok = ok and battle_pin
    print(f"battle pin filter: {battle_pin}  indices="
          f"{edge.instruction_indices(max_step=2, field_only=True)}")

    before = len(journal.entries)
    add("text_parcel", 13)
    deduped = len(journal.entries) == before
    ok = ok and deduped
    print(f"dedupe: {deduped} entries {before}")

    print("H2 journal:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
