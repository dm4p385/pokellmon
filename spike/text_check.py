"""Verify T5 text decoding against known states and screenshots.

Run from the project root. The old man and Mart states are recreated with
buttons only from the route checkpoints; their screenshots are written under
states/ (gitignored).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.navigation import Navigator  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon.text import TextTracker  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"


def main() -> None:
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    nav = Navigator(emu)
    ok = True

    def check(label: str, state: str, must: tuple[str, ...],
              source: str | None = None, settle: int = 90) -> dict:
        nonlocal ok
        emu.load_state(state)
        emu.step(settle)
        data = read_state(emu)
        text = data["text"] or ""
        good = all(needle.lower() in text.lower() for needle in must)
        if source is not None:
            good = good and data["text_source"] == source
        ok = ok and good
        print(f"{label:12} {good}  page={data['text_page']} source={data['text_source']!r} text={text!r}")
        emu.screenshot(f"text_{label}")
        return data

    check("sign", "sign_open", ("PALLET TOWN", "Shades of your journey await"))
    check("npc", "dialogue_yesno", ("nickname", "BULBASAUR"))
    check("battle", "battle_text", ("used", "TACKLE"), source="battle")
    check("wild", "wild_intro", ("Wild PIDGEY appeared"), source="battle")

    # Old man roadblock: walk into the coord event at (22, 11).
    emu.load_state("route_06_viridian")
    nav.walk_to(22, 12)
    emu.hold("up")
    emu.step(30)
    emu.release("up")
    emu.step(90)
    emu.press("a")
    emu.step(90)
    data = read_state(emu)
    text = data["text"] or ""
    roadblock = (
        "forbid" in text.lower()
        and "private property" not in text.lower()
        and data["text_page"] == 1
    )
    ok = ok and roadblock
    print(f"{'oldman':12} {roadblock}  page={data['text_page']} source={data['text_source']!r} text={text!r}")
    emu.save_state("text_oldman")
    emu.screenshot("text_oldman")
    emu.press("a")
    emu.step(180)
    second = read_state(emu)
    second_text = second["text"] or ""
    oldman_second = (
        "private property" in second_text.lower()
        and second["text_page"] == 2
    )
    ok = ok and oldman_second
    print(f"{'oldman2':12} {oldman_second}  page={second['text_page']} source={second['text_source']!r} text={second_text!r}")
    emu.save_state("text_oldman2")
    emu.screenshot("text_oldman2")

    # Mart parcel scene: entering the Mart starts the clerk scene.
    emu.load_state("route_06_viridian")
    nav.walk_to_map("Viridian City Mart")
    emu.step(180)
    data = read_state(emu)
    text = data["text"] or ""
    clerk = any(word in text.lower() for word in ("parcel", "prof. oak", "pallet"))
    ok = ok and clerk
    print(f"{'mart':12} {clerk}  page={data['text_page']} source={data['text_source']!r} text={text!r}")
    emu.save_state("text_mart")
    emu.screenshot("text_mart")

    # Advance the clerk scene to the parcel/item text.
    parcel_ok = False
    for _ in range(14):
        data = read_state(emu)
        text = data["text"] or ""
        if any(word in text.lower() for word in ("parcel", "prof. oak", "oak's")):
            emu.step(180)
            data = read_state(emu)
            text = data["text"] or ""
            parcel_ok = (
                data["text_page"] == 1
                and "order came in" not in text.lower()
            )
            print(f"{'parcel':12} {parcel_ok}  page={data['text_page']} source={data['text_source']!r} text={text!r}")
            emu.save_state("text_parcel")
            emu.screenshot("text_parcel")
            emu.press("a")
            emu.step(300)
            page2 = read_state(emu)
            page2_text = page2["text"] or ""
            parcel2_ok = (
                page2["text_page"] == 2
                and "order" in page2_text.lower()
                and "take it" in page2_text.lower()
            )
            ok = ok and parcel2_ok
            print(f"{'parcel2':12} {parcel2_ok}  page={page2['text_page']} "
                  f"source={page2['text_source']!r} text={page2_text!r}")
            emu.save_state("text_parcel2")
            emu.screenshot("text_parcel2")
            break
        if data["situation"] == "dialogue":
            emu.press("a")
            emu.step(90)
        else:
            break
    ok = ok and parcel_ok
    if not parcel_ok:
        print(f"{'parcel':12} False")

    # Same state decoded twice gives the same text.
    emu.load_state("sign_open")
    first = read_state(emu)["text"]
    second = read_state(emu)["text"]
    same = first == second and bool(first)
    ok = ok and same
    print(f"{'stable':12} {same}  {first!r}")

    # The tracker returns a box once and again only after it changes/reopens.
    tracker = TextTracker()
    emu.load_state("sign_open")
    first_new = tracker.update(read_state(emu))
    second_new = tracker.update(read_state(emu))
    emu.load_state("battle_text")
    third_new = tracker.update(read_state(emu))
    tracker_ok = bool(first_new) and second_new is None and bool(third_new)
    ok = ok and tracker_ok
    print(f"{'tracker':12} {tracker_ok}  first={first_new!r} second={second_new!r} third={third_new!r}")

    print("T5 text:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
