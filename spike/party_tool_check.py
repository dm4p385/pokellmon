"""Check the in-battle party screen tool (``switch``) on the real game.

Run from the project root with ``.venv/bin/python spike/party_tool_check.py``.
Loads ``states/party_forced_faint`` (a battle played until the lead fainted,
buttons only, saved at the forced send-out screen) or makes it from
``states/synth_menu`` by playing until the lead faints. Evidence states and
screenshots go under ``states/`` (gitignored).

Checks: the prompt offers the tool and shows the party list it chooses from;
an out-of-range, fainted or already-active choice is refused before the
emulator is touched (the RAM hash is unchanged); B cannot leave the forced
screen but still leaves a voluntary one; the chosen mon is sent out and the
battle continues. Red controls: the same call is rejected with the old empty
tool list, and the fainted lead is no longer the active mon after the switch.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.journal import Journal  # noqa: E402
from pokellmon.observation import Observation  # noqa: E402
from pokellmon.output import validate_tool_call  # noqa: E402
from pokellmon.prompts import TOOL_SETS  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon.tools import Tools  # noqa: E402
from pokellmon.world import WorldMemory  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
FORCED = "party_forced_faint"


def make_forced(emu: Emu) -> bool:
    """Play ``synth_menu`` until the lead faints and the party screen opens.

    Buttons only: A on the action menu, GROWL (move 2) so the foe survives,
    A through the battle text. Saves the screen under ``states/``.
    """
    emu.load_state("synth_menu")
    emu.step(4)
    for _ in range(600):
        situation = read_state(emu)["situation"]
        if situation == "party_menu":
            emu.step(60)  # let the screen finish opening
            emu.save_state(FORCED)
            emu.screenshot(FORCED)
            return True
        if situation == "battle_menu":
            emu.press("a")
            emu.step(60)
        elif situation == "battle_moves":
            emu.press("right")  # GROWL: no damage, so the foe stays
            emu.step(24)
            emu.press("a")
            emu.step(90)
        elif situation in ("battle", "dialogue", "choice"):
            emu.press("a")
            emu.step(60)
        else:
            return False
    return False


def main() -> None:
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    tools = Tools(emu)
    ok = True

    def check(label: str, good: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and good
        print(f"{label:44} {good}  {detail}")

    if not (STATES / f"{FORCED}.state").exists():
        check("forced state can be made", make_forced(emu))
    emu.load_state(FORCED)
    emu.step(4)
    state = read_state(emu)
    check("forced send-out screen open",
          state["situation"] == "party_menu" and state["in_battle"],
          f"situation {state['situation']} in_battle {state['in_battle']}")

    obs = Observation.from_state(state, WorldMemory().update(state), Journal())
    rendered = obs.render().text
    party_line = next((line for line in rendered.splitlines()
                       if line.startswith("Party: ")), "")
    shown = all(mon["name"] in party_line for mon in state["party"])
    check("prompt offers switch and close_menu",
          obs.tools == ["switch", "close_menu"]
          and TOOL_SETS["party_menu"] == ["switch", "close_menu"],
          f"tools {obs.tools}")
    check("prompt shows the party list",
          shown and "switch(slot)" in rendered and "close_menu()" in rendered,
          f"{len(state['party'])} mons in the party line")

    count = len(state["party"])

    def refused(label: str, call, expected: str) -> None:
        before = emu.ram_hash()
        result = call()
        after = emu.ram_hash()
        check(label, result == expected and before == after,
              f"{result!r} hash_same {before == after}")

    refused("out of range is refused", lambda: tools.switch(count + 1),
            f"error: party slot {count + 1} is not available")
    fainted = next((slot for slot, mon in enumerate(state["party"], 1)
                    if mon["hp"] <= 0), None)
    if fainted is None:
        check("forced state has a fainted mon", False)
    else:
        refused("fainted mon is refused", lambda: tools.switch(fainted),
                f"error: party slot {fainted} has fainted")
    closed = tools.close_menu()
    check("B does not leave the forced screen",
          closed.startswith("error:")
          and read_state(emu)["situation"] == "party_menu", repr(closed))

    active = state["battle"]["player"] if state["battle"] else None
    target_slot = next(
        (slot for slot, mon in enumerate(state["party"], 1)
         if mon["hp"] > 0 and (active is None
                              or mon["species"] != active["species"])), None)
    if target_slot is None:
        check("forced state has another able mon", False)
    else:
        target = state["party"][target_slot - 1]
        result = tools.switch(target_slot)
        after = read_state(emu)
        sent = (after["battle"]["player"] if after["battle"] else None)
        check("chosen mon is sent out",
              result.startswith("ok: switched to")
              and sent is not None and sent["species"] == target["species"],
              f"{result!r} active {sent['name'] if sent else None}")
        check("battle continues after the send-out",
              after["in_battle"] and after["situation"] != "party_menu",
              f"situation {after['situation']}")
        # Red control: the fainted lead must no longer be the active mon.
        stale = sent is not None and active is not None \
            and sent["species"] == active["species"]
        check("red control: fainted lead not active", not stale,
              f"active {sent['name'] if sent else None} "
              f"(was {active['name'] if active else None})")

    # Red control: the same call is rejected with the old empty tool list.
    call, error = validate_tool_call('switch(2)', situation="party_menu",
                                     offered=[])
    check("red control: empty tool list rejects switch", call is None
          and error is not None and "not offered" in error, repr(error))
    call, error = validate_tool_call('switch(2)', situation="party_menu",
                                     offered=TOOL_SETS["party_menu"])
    check("new tool list accepts switch", call is not None and error is None,
          call.render() if call else repr(error))

    # A voluntary party screen, opened from the battle action menu.
    emu.load_state("synth_menu")
    emu.step(4)
    for key in ("up", "left", "down"):
        emu.press(key)
        emu.step(24)
    emu.press("a")
    emu.step(120)
    check("voluntary party screen open",
          read_state(emu)["situation"] == "party_menu",
          read_state(emu)["situation"])
    voluntary = read_state(emu)
    before = emu.ram_hash()
    result = tools.switch(1)
    check("already-active mon is refused",
          result == "error: target is already active"
          and emu.ram_hash() == before, repr(result))
    result = tools.close_menu()
    check("B leaves a voluntary party screen",
          result.startswith("ok:")
          and read_state(emu)["situation"] == "battle_menu", repr(result))
    target = voluntary["party"][2]
    result = tools.switch(3)
    after = read_state(emu)
    sent = after["battle"]["player"] if after["battle"] else None
    check("switch from the battle menu still works",
          result.startswith("ok: switched to") and sent is not None
          and sent["species"] == target["species"],
          f"{result!r} active {sent['name'] if sent else None}")

    # The field party menu keeps no tools.
    emu.load_state("menu_party")
    emu.step(4)
    field_state = read_state(emu)
    field_obs = Observation.from_state(field_state, WorldMemory().update(field_state),
                                       Journal())
    check("field party screen offers no tool",
          field_state["situation"] == "party_menu"
          and not field_state["in_battle"] and field_obs.tools == [],
          f"tools {field_obs.tools}")

    print("party tool:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
