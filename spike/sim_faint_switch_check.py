"""Faint -> forced switch through the harness's own Tools, mGBA against the sim.

    .venv/bin/python spike/sim_faint_switch_check.py [--seeds N]

A wild battle with a 1-HP lead and three bench mons. ``fight(1)`` faints the
lead; the "Use next POKéMON?" prompt reads as the battle action menu (same
communication byte), so the executor calls ``fight(1)`` again and that call
answers YES. Its fallback A used to land on the opening party screen and open
the mon's selection window (SEND OUT / SUMMARY / CANCEL); ``switch(2)`` then
pressed down (SEND OUT -> SUMMARY) and A, and the run stopped on the SUMMARY
screen (``refused: the SUMMARY screen is not ported`` in ``sim_play_check``).

The check drives the real emulator with the harness's own ``Tools`` and
replays the same call list on a ``SimGame`` built from the same mons (the
same fixture as ``sim_faint_check.py``), then compares every call's read
(situation, battle communication, callback2, text where settled, party, the
battle's mons and outcome) and requires the real run to never reach the
SUMMARY screen's callback. The second call must report the faint and the
third must send the mon out; on the old tools the second call opens the
selection window, the third reaches SUMMARY, and no simulator seed follows
the flow (the SUMMARY screen is refused).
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
from pokellmon.emu import Emu  # noqa: E402
from pokellmon.sim.game import SimUnsupported  # noqa: E402
from pokellmon.state import read_state  # noqa: E402

CALLS = ["fight(1)", "fight(1)", "switch(2)"]
SUMMARY_INPUT_CB2 = 0x08137EE9  # gMain.callback2 on the SUMMARY screen
FAINT = "ok: TACKLE was not used; a party member fainted"


def real_rollout(real: Real):
    """The calls on the emulator: (rows, the read before every press)."""
    presses = []
    original = Emu.press

    def press(self, keys, frames=2):
        state = read_state(self)
        presses.append((self.frame_counter, keys, state["situation"],
                        state["callback2"]))
        original(self, keys, frames)

    Emu.press = press
    try:
        rows = [(call, eval("real.tools." + call),
                 brief(read_state(real.emu))) for call in CALLS]
    finally:
        Emu.press = original
    return rows, presses


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    args = parser.parse_args()
    ok = True

    real = Real()
    real.wild()  # 1-HP lead, three bench mons
    real_rows, presses = real_rollout(real)

    reached = [row for row in presses if row[3] == SUMMARY_INPUT_CB2]
    no_summary = not reached
    ok &= no_summary
    print(f"{'PASS' if no_summary else 'FAIL'} no_summary: the real run "
          f"pressed {len(presses)} times, "
          + ("never reached the SUMMARY screen"
             if no_summary else
             f"reached the SUMMARY screen {len(reached)} times "
             f"(first at frame {reached[0][0]} after {reached[0][1]})"))

    results = [row[1] for row in real_rows]
    expected = (results[0].startswith("ok: used TACKLE")
                and results[1].startswith(FAINT)
                and results[2].startswith("ok: switched to "))
    ok &= expected
    print(f"{'PASS' if expected else 'FAIL'} real_results: {results}")

    followed, bad, refused = 0, [], []
    for seed in range(args.seeds):
        try:
            rows = sim_rollout(real, "real.wild()", CALLS, seed)
        except SimUnsupported as exc:
            refused.append(str(exc))
            continue
        _count, mismatches, diverged = compare(real_rows, rows)
        if not diverged:
            followed += 1
        bad.extend((seed,) + mismatch for mismatch in mismatches)
    matched = followed > 0 and not bad
    ok &= matched
    print(f"{'PASS' if matched else 'FAIL'} sim_matches: {followed}/"
          f"{args.seeds} seeds follow the real flow, {len(bad)} mismatches, "
          f"{len(refused)} refused"
          + (f" (e.g. {refused[0]})" if refused else ""))
    for item in bad[:6]:
        print("    ", json.dumps(item, default=str)[:300])
    print("ALL PASS" if ok else "SOME FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
