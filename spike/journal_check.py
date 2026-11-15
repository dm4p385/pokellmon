"""Verify H2 journal: page entries, dedupe, retrieval and source filtering."""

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


def main() -> None:
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    journal = Journal()
    ok = True

    def add(name: str, step: int) -> dict:
        emu.load_state(name)
        emu.step(4)
        state = read_state(emu)
        entry = journal.add(state, step)
        if entry:
            print(f"entry {step} {entry.map} ({entry.x},{entry.y}) "
                  f"{entry.source} p{entry.page} {entry.text!r}")
        return state

    def retrieve(label: str, state: dict, step: int,
                 field_only: bool = True) -> list[tuple[float, object]]:
        nonlocal ok
        first = journal.retrieve(state, step, field_only=field_only)
        second = journal.retrieve(state, step, field_only=field_only)
        stable = [(round(s, 6), e.text) for s, e in first] == [
            (round(s, 6), e.text) for s, e in second]
        tokens = sum(max(1, len(e.text) // 4) for _, e in first)
        battle_free = all(e.source != "battle" for _, e in first) if field_only else True
        ok = ok and stable and tokens <= 300 and battle_free
        print(f"retrieve {label}: stable={stable} tokens={tokens} "
              f"battle_free={battle_free}")
        for score, entry in first:
            print(f"  {score:5.2f} {entry.map:22} {entry.source:6} p{entry.page} "
                  f"{entry.text!r}")
        return first

    add("sign_open", 0)
    sign_entry = journal.entries[0]
    ok = ok and sign_entry.source == "sign"
    print("sign source:", sign_entry.source)

    add("text_oldman", 1)
    oldman_state = add("text_oldman2", 2)
    oldman = retrieve("oldman", oldman_state, 2)
    ok = ok and any("private property" in e.text.lower() for _, e in oldman)

    mart_state = add("text_mart", 3)
    mart = retrieve("mart", mart_state, 3)
    ok = ok and any("PALLET TOWN" in e.text or "PROF. OAK" in e.text
                    for _, e in mart)

    add("text_parcel", 4)
    parcel_state = add("text_parcel2", 5)
    parcel = retrieve("parcel", parcel_state, 5)
    instruction = next((item for item in parcel
                        if "take it" in item[1].text.lower()), None)
    ok = ok and instruction is not None and instruction[0] >= 5.5

    # The item-received page resolves the parcel instruction.
    emu.load_state("text_parcel2")
    emu.step(4)
    emu.press("a")
    emu.step(600)
    item_state = read_state(emu)
    item = journal.add(item_state, 6)
    print(f"entry 6 {item.map} ({item.x},{item.y}) {item.source} "
          f"p{item.page} {item.text!r}")
    if not any(word in (item.text or "").lower()
               for word in ("received", "put the")):
        print("item page did not contain a completion word:", item.text)
        ok = False
    after = retrieve("item", item_state, 6)
    resolved = next((s for s, e in after if "take it" in e.text.lower()), None)
    ok = ok and resolved is not None and resolved < 5.5

    add("battle_text", 7)
    battle_state = read_state(emu)
    retrieve("battle-field", battle_state, 7, field_only=True)

    before = len(journal.entries)
    add("text_parcel", 8)
    deduped = len(journal.entries) == before
    ok = ok and deduped
    print(f"dedupe: {deduped} entries {before}")

    print("H2 journal:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
