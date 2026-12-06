"""Check tool legality, hash stability and the main in-game flows.

Run from the project root. Instruments the emulator and writes evidence states
under states/ (gitignored).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon.tools import Tools  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"


def main() -> None:
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    tools = Tools(emu)

    guards = [
        ("write_u8", lambda: emu.write_u8(0x02000000, 0)),
        ("write_u16", lambda: emu.write_u16(0x02000000, 0)),
        ("snapshot", emu.snapshot),
        ("restore", lambda: emu.restore(b"")),
    ]
    blocked = True
    for label, call in guards:
        try:
            call()
        except RuntimeError:
            continue
        blocked = False
        print(f"strict {label:12} False")
    print(f"strict mode blocks writes and snapshots {blocked}")
    if not blocked:
        raise SystemExit(1)

    illegal = [
        ("wild_menu", "advance at action menu", lambda: tools.advance()),
        ("wild_menu", "fight slot 9", lambda: tools.fight(9)),
        ("wild_menu", "switch with one party member", lambda: tools.switch(2)),
        ("wild_menu", "use_item with empty bag", lambda: tools.use_item("POTION")),
        ("battle_menu", "run from trainer", lambda: tools.run()),
        ("dialogue_yesno", "advance at choice", lambda: tools.advance()),
        ("sign_open", "choose at plain dialogue", lambda: tools.choose("yes")),
    ]
    for state, label, call in illegal:
        emu.load_state(state)
        before = emu.ram_hash()
        result = call()
        after = emu.ram_hash()
        ok = result.startswith("error:") and before == after
        print(f"illegal {label:34} {ok}  {result!r}")

    legal = [
        ("wild_intro", "advance battle intro", lambda: tools.advance(), "tool_advance_battle"),
        ("sign_open", "advance dialogue", lambda: tools.advance(), "tool_advance_dialogue"),
        ("wild_menu", "fight from action menu", lambda: tools.fight(1), "tool_fight_open"),
        ("wild_moves", "fight from move list", lambda: tools.fight(1), "tool_fight_move"),
        ("wild_menu", "run wild", lambda: tools.run(), "tool_run"),
        ("dialogue_yesno", "choose no", lambda: tools.choose("no"), "tool_choose_no"),
        ("adv_3", "choose yes", lambda: tools.choose("yes"), "tool_choose_yes"),
    ]
    for state, label, call, evidence in legal:
        emu.load_state(state)
        result = call()
        situation = read_state(emu)["situation"]
        ok = result.startswith("ok:")
        print(f"legal   {label:34} {ok}  {result!r}")
        if ok:
            emu.save_state(evidence)
            emu.screenshot(evidence)

    # Regression: the move list is a 2-column grid. Check every available slot.
    emu.load_state("wild_moves")
    moves = read_state(emu)["party"][0]["moves"]
    for slot in range(1, len(moves) + 1):
        emu.load_state("wild_moves")
        before = {move["name"]: move["pp"] for move in read_state(emu)["party"][0]["moves"]}
        result = tools.fight(slot)
        after = {move["name"]: move["pp"] for move in read_state(emu)["party"][0]["moves"]}
        changed = [name for name in after if after[name] != before.get(name)]
        ok = result.startswith("ok:") and changed == [moves[slot - 1]["name"]]
        print(f"slot    {slot} uses {moves[slot - 1]['name']:7} {ok}  {result!r}")
        emu.screenshot(f"tool_fight_slot{slot}")

    print(
        "switch/use_item success paths use synthetic fixture states "
        "(party and Potion copied into a normal save); legality/error paths "
        "above use normal states."
    )

    # Synthetic fixture states: the fixture party and a Potion were copied into
    # a normal save state (see docs/agent-log.md). These are not normal play.
    emu.load_state("synth_menu")
    result = tools.switch(2)
    active = read_state(emu)["battle"]["player"]["name"]
    ok = result.startswith("ok:") and active == "VENUSAUR"
    print(f"synthetic switch to slot 2             {ok}  {result!r} active={active}")
    if ok:
        emu.save_state("tool_switch_party")
        emu.screenshot("tool_switch_party")

    emu.load_state("synth_switch2b")
    before = read_state(emu)["bag"]["items"][0]["quantity"]
    result = tools.use_item("POTION", target="active")
    after = read_state(emu)["bag"]["items"][0]["quantity"]
    ok = result.startswith("ok:") and after == before - 1
    print(f"synthetic Potion on active             {ok}  {result!r} {before}->{after}")
    if ok:
        emu.save_state("tool_use_item")
        emu.screenshot("tool_use_item")

    # Losing the rival battle (GROWL only) heals the party, and the last
    # fight() used to say "did not consume PP" (deepseek_flash_v030 step 243).
    emu.load_state("rival_battle")
    result = ""
    for _ in range(80):
        state = read_state(emu)
        if not state["in_battle"]:
            break
        result = (tools.fight(2) if state["situation"] == "battle_menu"
                  else tools.advance())
        if "battle ended" in result:
            break
    ok = result.startswith("ok:") and "battle ended: you lost" in result
    print(f"lost battle says so                    {ok}  {result!r}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
