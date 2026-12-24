"""The faint prompt is a yes/no choice, through the harness's own Tools (A).

    .venv/bin/python spike/sim_faint_switch_check.py [--seeds N]

A wild battle with a 1-HP lead and three bench mons. ``fight(1)`` faints the
lead and leaves FireRed's "Use next POKéMON?" YES/NO box on the message
window. The box shares the battle action menu's communication byte, so the
harness used to read it as ``battle_menu``: the model never saw the question
and ``fight`` answered YES for it. Now the drawn box is read (the BG0 tilemap
corners) and the box is situation ``choice``: ``choose("yes")`` opens the
party screen and ``choose("no")`` makes the run attempt.

The check drives the real emulator with the harness's own ``Tools`` for three
recorded call lists (YES then a switch, NO with a run that escapes, NO with a
run that fails), and replays each on a ``SimGame`` built from the same mons
(the fixture of ``sim_faint_check.py``), comparing every call's read
(situation, battle communication, callback2, text where settled, party, the
battle's mons and outcome). It also requires:

- the box to read as ``choice`` with its question before ``choose`` is called;
- YES to land on the party screen and the switch to send a mon;
- NO with a slow foe to print "Can't escape!" (still offerable), and NO with
  a fast foe to resolve the escape (gBattleOutcome 4);
- no press in any run to reach the SUMMARY screen's callback.

Red controls (deliberately wrong variants, each must fail): the box read as
the action menu (the old ``battle_yes_no_box_open`` always False), and
``choose`` that ignores its answer and always presses YES.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from sim_faint_check import Real, brief, compare, sim_rollout  # noqa: E402
from pokellmon import state as state_module  # noqa: E402
from pokellmon.emu import Emu  # noqa: E402
from pokellmon.sim.game import SimUnsupported  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon import tools as tools_module  # noqa: E402

SUMMARY_INPUT_CB2 = 0x08137EE9  # gMain.callback2 on the SUMMARY screen
QUESTION = "Use next POKéMON?"

# name: (real-side setup, calls, what the NO text must be)
FLOWS = {
    "yes": ("wild()", ["fight(1)", "choose('yes')", "switch(2)"], None),
    "no_escape": ("wild()", ["fight(1)", "choose('no')"], "escape"),
    "no_fail": ("wild(); slow()", ["fight(1)", "choose('no')"], "Can't escape!"),
}


def real_rollout(real: Real, calls: list[str]):
    """The calls on the emulator: (rows, the read before each call, presses)."""
    presses = []
    original = Emu.press

    def press(self, keys, frames=2):
        state = read_state(self)
        presses.append((self.frame_counter, keys, state["situation"],
                        state["callback2"]))
        original(self, keys, frames)

    Emu.press = press
    try:
        rows, befores = [], []
        for call in calls:
            befores.append(brief(read_state(real.emu)))
            rows.append((call, eval("real.tools." + call),
                         brief(read_state(real.emu))))
    finally:
        Emu.press = original
    return rows, befores, presses


def run_flow(real: Real, name: str, seeds: int) -> tuple[bool, str]:
    setup, calls, no_text = FLOWS[name]
    env = {"wild": real.wild, "slow": real.slow_enemy}
    exec(setup, env)
    real_rows, befores, presses = real_rollout(real, calls)

    reached = [row for row in presses if row[3] == SUMMARY_INPUT_CB2]
    no_summary = not reached
    results = [row[1] for row in real_rows]

    # The read right before the choose call is the box.
    box_read = (befores[1]["sit"] == "choice"
                and (befores[1].get("text") or "").startswith(QUESTION))
    if name == "yes":
        flow = (results[1].startswith("ok: chose yes")
                and real_rows[1][2]["sit"] == "party_menu"
                and results[2].startswith("ok: switched to "))
    else:
        after = real_rows[1][2]
        text = after.get("text") or ""
        flow = (results[1].startswith("ok: chose no")
                and after["sit"] == "battle"  # its text is up, no menu
                and ((no_text == "escape" and "Got away" in text)
                     or (no_text != "escape" and text.startswith(no_text))))

    followed, bad, refused = 0, [], []
    for seed in range(seeds):
        try:
            rows = sim_rollout(real, setup, calls, seed)
        except SimUnsupported as exc:
            refused.append(str(exc))
            continue
        _count, mismatches, diverged = compare(real_rows, rows)
        if not diverged:
            followed += 1
        bad.extend((seed,) + mismatch for mismatch in mismatches)
    matched = followed > 0 and not bad

    ok = no_summary and box_read and flow and matched
    detail = (f"no_summary {no_summary}, box choice {box_read}, flow {flow}, "
              f"sim {followed}/{seeds} seeds follow, {len(bad)} mismatches, "
              f"{len(refused)} refused")
    for item in bad[:6]:
        detail += "\n     " + json.dumps(item, default=str)[:300]
    return ok, detail


def run_all(seeds: int) -> dict[str, tuple[bool, str]]:
    return {name: run_flow(Real(), name, seeds) for name in FLOWS}


# -- red controls ------------------------------------------------------------

def broken_reading():
    """The old reading: the box is the action menu."""
    original = getattr(state_module, "battle_yes_no_box_open", None)
    state_module.battle_yes_no_box_open = lambda emu: False

    def restore():
        if original is None:
            del state_module.battle_yes_no_box_open
        else:
            state_module.battle_yes_no_box_open = original
    return restore


def broken_choose():
    """choose ignores its answer and always picks YES."""
    original = tools_module.Tools.choose

    def choose(self, answer):
        return original(self, "yes")
    tools_module.Tools.choose = choose
    return lambda: setattr(tools_module.Tools, "choose", original)


CONTROLS = {"box read as the action menu": broken_reading,
            "choose always answers YES": broken_choose}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    ok = True
    for name, (passed, detail) in run_all(args.seeds).items():
        if args.only and name != args.only:
            continue
        ok &= passed
        print(f"{'PASS' if passed else 'FAIL'} {name}: {detail}")
    if args.only:
        return 0 if ok else 1
    for label, install in CONTROLS.items():
        restore = install()
        try:
            summary = run_all(3)
        finally:
            restore()
        failed = [name for name, (passed, _detail) in summary.items()
                  if not passed]
        good = bool(failed)
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} red control '{label}': "
              f"{len(failed)} flows fail {failed[:4]}")
    print("ALL PASS" if ok else "SOME FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
