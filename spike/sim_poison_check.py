"""Overworld poison against mGBA (I5).

    .venv/bin/python spike/sim_poison_check.py [--record] [--only NAME]

The port: ``SimGame`` carries the poison step counter (pret
``field_control_avatar.c`` ``UpdatePoisonStepCounter``: ``VAR_POISON_STEP_COUNTER``
+ 1 mod 5 per step, ``field_poison.c`` ``DoPoisonFieldEffect`` on the wrap: 1 HP
from every poisoned party mon, a faint at 0) and the faint script
(``EventScript_FieldPoison``: "{nick} fainted…", one box per fainted mon, then,
when the whole party is down, ``EventScript_FieldWhiteOut``'s text and
``DoWhiteOut``'s money, heal and respawn). The fade to black and
``CB2_WhiteOut``'s 120-frame wait are not modelled: the warp's frame is not
exact (after the last page waits for A the box hides and shows the same page
again while the script runs its fades), so the episode ends once the last page
is done, with the state the warp leaves.

Real side: a saved state with party HP/status written in RAM (setup: a
non-strict, logged emulator; ``Emu(strict=True)`` for every frame after it) is
driven by a fixed button timeline; every frame's ``read_state`` brief is kept.
Sim side: a ``SimGame`` fixture built from the same state, replayed on the
same timeline. Compared: every harness call, and every frame of each message
from the frame read_state first reports it (its ``TEXT_STATE`` byte lives in
sprite RAM and lags the printer by 16-28 frames, which is not modelled) to the
end, except the frames just after an A press (the page switch, 5 frames).
Red controls, deliberately wrong variants that must fail: cadence 4, damage
2, pages 40 frames late, whiteout not applied.

Recordings live in ``states/conformance/field_poison/`` (git-ignored, remade
by ``--record`` from the base states).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.state import (  # noqa: E402
    MON_HP, MON_STATUS, PLAYER_PARTY, POKEMON_SIZE, SAVE_BLOCK1_PTR,
    SAVE_BLOCK2_PTR, read_save_block, read_state, u32)

from pokellmon.sim import game as game_module  # noqa: E402
from pokellmon.sim.game import SimEpisodeEnd, SimGame  # noqa: E402

ROM = ROOT / "rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
OUT = STATES / "conformance/field_poison"

PARTY_COUNT = 0x02024029
# SaveBlock1 fields (include/global.h; the offsets sim_runner_check uses).
SB1_MONEY, SB2_MONEY_KEY, SB1_LAST_HEAL = 0x0290, 0x0F20, 0x1C
SB1_VARS = 0x1000
VAR_POISON_STEP_COUNTER = 0x4022  # include/constants/vars.h
POISON_COUNTER = SB1_VARS + (VAR_POISON_STEP_COUNTER & 0x3FFF) * 2

STATUS1_POISON = 1 << 3

# Frames a d-pad hold lasts (Navigator._step's model branch) and the release
# after it. The step completes 17 frames after the hold starts (16 + 1).
HOLD_FRAMES, RELEASE_FRAMES = 16, 20


def brief(state: dict, money: int | None = None) -> dict:
    """The parts of a read_state() dict a field-poison run changes."""
    player = next((obj for obj in state["object_events"]
                   if obj["is_player"]), None)
    out = {
        "map": [state["map_group"], state["map_num"]],
        "pos": [state["x"], state["y"]],
        "facing": player["facing"] if player else None,
        "situation": state["situation"],
        "text": state["text"], "page": state["text_page"],
        "ready": state["text_ready"], "valid": state["text_valid"],
        "source": state["text_source"], "active": state["text_active"],
        "party": [[mon["name"], mon["level"], mon["hp"], mon["max_hp"],
                   mon["status_label"]] for mon in state["party"]],
    }
    if money is not None:
        out["money"] = money
    return out


def setup(name: str, base: str, writes) -> dict:
    """Write party/game values into a state (setup, outside a run) and keep
    the log of every write with the saved state."""
    emu = Emu(ROM, states_dir=STATES)  # not strict: setup only
    emu.load_state_from(STATES / base)
    log = []

    def w8(address, value, note):
        emu.write_u8(address, value)
        log.append([hex(address), 1, value, note])

    def w16(address, value, note):
        emu.write_u16(address, value)
        log.append([hex(address), 2, value, note])

    def w32(address, value, note):
        core = emu.core._core
        core.busWrite32(core, address, value & 0xFFFFFFFF)
        log.append([hex(address), 4, value, note])

    writes(emu, w8, w16, w32)
    emu.save_state_to(OUT / f"{name}.state")
    emu.load_state_from(OUT / f"{name}.state")
    state = read_state(emu)
    save1 = emu.read_u32(SAVE_BLOCK1_PTR)
    facts = {
        "state": f"{name}.state", "base": base, "writes": log,
        "start": brief(state),
        "money": u32(read_save_block(emu, SAVE_BLOCK1_PTR), SB1_MONEY)
        ^ u32(read_save_block(emu, SAVE_BLOCK2_PTR), SB2_MONEY_KEY),
        "heal": [emu.read_u8(save1 + SB1_LAST_HEAL),
                 emu.read_u8(save1 + SB1_LAST_HEAL + 1)],
        "badges": state["badges"],
    }
    (OUT / f"{name}.setup.json").write_text(json.dumps(facts))
    return facts


def write_party(emu, w8, w16, hp: list[int], status: list[int]) -> None:
    """Set party slots' HP and status; a second slot is slot 0's struct
    copied, and the party count is raised to match."""
    first = emu.read_bytes(PLAYER_PARTY, POKEMON_SIZE)
    for slot in range(len(hp)):
        if slot:
            for offset, byte in enumerate(first):
                w8(PLAYER_PARTY + slot * POKEMON_SIZE + offset, byte,
                   f"party {slot} = party 0 copy")
        w16(PLAYER_PARTY + slot * POKEMON_SIZE + MON_HP, hp[slot],
            f"party {slot} HP")
        w8(PLAYER_PARTY + slot * POKEMON_SIZE + MON_STATUS, status[slot],
           f"party {slot} status")
    w8(PARTY_COUNT, len(hp), "gPlayerPartyCount")


CASES = {
    # One poisoned mon at HP 20: 12 ticks over 62 steps, no text.
    "survive": {
        "base": "route_06_viridian.state",
        "writes": lambda emu, w8, w16, w32: (
            w16(emu.read_u32(SAVE_BLOCK1_PTR) + POISON_COUNTER, 0,
                "VAR_POISON_STEP_COUNTER = 0"),
            write_party(emu, w8, w16, [20], [STATUS1_POISON])),
        "walk": ["up"] * 2 + ["left"] * 3 + ["up"] * 2 + ["left"] * 3
        + ["up"] * 2 + ["right"] * 20 + ["left"] * 20 + ["right"] * 10,
    },
    # A poisoned mon faints (HP 2), a healthy bench mon stays: one faint box,
    # then the player walks on.
    "faint_bench": {
        "base": "route_06_viridian.state",
        "writes": lambda emu, w8, w16, w32: (
            w16(emu.read_u32(SAVE_BLOCK1_PTR) + POISON_COUNTER, 0,
                "VAR_POISON_STEP_COUNTER = 0"),
            write_party(emu, w8, w16, [2, 20], [STATUS1_POISON, 0])),
        "walk": ["up"] * 2 + ["left"] * 3 + ["up"] * 2 + ["left"] * 3
        + ["right"] * 2,
    },
    # The whole party faints in one tick: a faint box each, then the whiteout
    # text, the fade and the warp.
    "party_faint": {
        "base": "route_06_viridian.state",
        "writes": lambda emu, w8, w16, w32: (
            w16(emu.read_u32(SAVE_BLOCK1_PTR) + POISON_COUNTER, 0,
                "VAR_POISON_STEP_COUNTER = 0"),
            write_party(emu, w8, w16, [1, 1], [STATUS1_POISON] * 2)),
        "walk": ["up"] * 2 + ["left"] * 3,
    },
    # The same with no money: the short whiteout text (Text_WhitedOut).
    "party_faint_no_money": {
        "base": "route_06_viridian.state",
        "writes": lambda emu, w8, w16, w32: (
            w16(emu.read_u32(SAVE_BLOCK1_PTR) + POISON_COUNTER, 0,
                "VAR_POISON_STEP_COUNTER = 0"),
            w32(emu.read_u32(SAVE_BLOCK1_PTR) + SB1_MONEY,
                u32(read_save_block(emu, SAVE_BLOCK2_PTR), SB2_MONEY_KEY),
                "money = 0 (XORed with the key)"),
            write_party(emu, w8, w16, [1, 1], [STATUS1_POISON] * 2)),
        "walk": ["up"] * 2 + ["left"] * 3,
    },
}


class Recorder:
    """One recording: a setup state, a button timeline and every read."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.emu = Emu(ROM, states_dir=STATES, strict=True)
        self.emu.load_state_from(OUT / f"{name}.state")
        self.base = self.emu.frame_counter
        self.save1 = self.emu.read_u32(SAVE_BLOCK1_PTR)
        self.save2 = self.emu.read_u32(SAVE_BLOCK2_PTR)
        self.start = self.read()
        self.calls: list[dict] = []
        self.trace: list[list] = []
        self.warp_frame: int | None = None

    def frame(self) -> int:
        return self.emu.frame_counter - self.base

    def counter(self) -> int:
        return self.emu.read_u16(self.save1 + POISON_COUNTER)

    def money(self) -> int:
        return self.emu.read_u32(self.save1 + SB1_MONEY) ^ \
            self.emu.read_u32(self.save2 + SB2_MONEY_KEY)

    def read(self, with_money: bool = True) -> dict:
        return brief(read_state(self.emu), self.money() if with_money else None)

    # -- timeline ----------------------------------------------------------

    def walk(self, direction: str) -> bool:
        """One d-pad step: hold, release, settle. Records the call and the
        frame the step completed (the poison var changed), or None when the
        way was blocked. A step that faints a mon is traced from its own
        frame on (the message box starts there)."""
        start = self.frame()
        before = self.counter()
        hp_before = [mon[2] for mon in self.read()["party"]]
        self.emu.hold(direction)
        step = None
        for offset in range(HOLD_FRAMES + RELEASE_FRAMES):
            if offset == HOLD_FRAMES:
                self.emu.release(direction)
            self.emu.step(1)
            if step is None and self.counter() != before:
                step = self.frame()
                hp_after = [mon[2] for mon in self.read()["party"]]
                if any(after == 0 and was > 0
                       for was, after in zip(hp_before, hp_after)):
                    self.emu.release(direction)
                    self.calls.append({"kind": "walk_traced",
                                       "dir": direction, "hold": start,
                                       "step": step})
                    self.trace_message()
                    return True
        read = self.read()
        self.calls.append({"kind": "walk", "dir": direction, "hold": start,
                           "step": step, "read_frame": self.frame(),
                           "read": read})
        if read["situation"] in ("dialogue", "choice"):
            self.trace_message()
        return step is not None

    def trace_message(self) -> None:
        """Follow an open message frame by frame until the box has been
        closed for 20 frames (or the map changes): every frame's brief and
        the key held on it, with an A tap as soon as a page is ready (the
        harness's advance)."""
        pressed: tuple | None = None
        pressed_at = -100
        here = read_state(self.emu)
        start_map = (here["map_group"], here["map_num"])
        free = 0
        opened = False
        limit = self.frame() + 4000
        while self.frame() < limit:
            state = read_state(self.emu)
            self.trace.append([self.frame(),
                               brief(state, self.money())])
            current = (state["text"], state["text_page"])
            if (state["map_group"], state["map_num"]) != start_map:
                self.warp_frame = self.frame()
                for _ in range(10):
                    self.emu.step(1)
                    self.trace.append([self.frame(),
                                       brief(read_state(self.emu), self.money()), None])
                return
            if state["situation"] in ("dialogue", "choice"):
                opened, free = True, 0
                if state["text_ready"] and (
                        current != pressed or self.frame() - pressed_at > 12):
                    pressed, pressed_at = current, self.frame()
                    self.emu.hold("a")
                    for _ in range(2):
                        self.emu.step(1)
                        self.trace.append([self.frame(),
                                           brief(read_state(self.emu), self.money()), "a"])
                    self.emu.release("a")
                    continue
            else:
                free += 1
                if opened and free > 20:
                    return
            self.emu.step(1)
        print(f"{self.name}: trace hit its frame limit at {self.frame()}",
              flush=True)

    def save(self) -> dict:
        data = {"name": self.name, "start": self.start,
                "calls": self.calls, "trace": self.trace,
                "warp_frame": self.warp_frame, "end_frame": self.frame()}
        (OUT / f"{self.name}.json").write_text(json.dumps(data))
        return data


def record(only: str = "") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, case in CASES.items():
        if only and only != name:
            continue
        facts = setup(name, case["base"], case["writes"])
        run = Recorder(name)
        for direction in case["walk"]:
            if not run.walk(direction):
                print(f"{name}: blocked {direction} at frame {run.frame()}, "
                      "stopping the walk")
                break
        data = run.save()
        print(f"{name}: {facts['start']['party']} {facts['money']} money, "
              f"{len(data['calls'])} calls, {len(data['trace'])} traced "
              f"frames, warp {data['warp_frame']}, end {data['end_frame']}",
              flush=True)


def load(name: str) -> tuple[dict, dict]:
    data = json.loads((OUT / f"{name}.json").read_text())
    setup_facts = json.loads((OUT / f"{name}.setup.json").read_text())
    return data, setup_facts


def game_at(name: str):
    """A SimGame fixture of the recording's setup state (the same party,
    map, objects, money and respawn the emulator has)."""
    from pokellmon.sim.rng import Rng
    from sim_runner_check import (fixture_game, object_homes, pret_maps,
                                  respawn_point)

    _data, facts = load(name)
    emu = Emu(ROM, states_dir=STATES, strict=True)
    emu.load_state_from(OUT / f"{name}.state")
    state = read_state(emu)
    game = fixture_game(state | {"object_homes": object_homes(emu)},
                        pret_maps())
    game.money = facts["money"]
    game.respawn = respawn_point(tuple(facts["heal"]))
    return game


# A key press's page switch is not modelled frame by frame: the frames from
# a press to the new page's first character (4, or a new msgbox's 3-5) are
# skipped.
PRESS_WINDOW = 5


def check_brief(recorded: dict, game) -> list[str]:
    """The brief fields that differ."""
    mine = brief(game.state(), game.money)
    return [key for key in recorded if recorded[key] != mine.get(key)]


def replay(name: str) -> dict:
    """Replay one recording on the simulator: the walk calls at their
    measured step frames (walk() runs when the step completes), the message
    trace frame by frame with the recorded A taps.

    Not compared: the frames before the real message first reads as text
    (read_state's TEXT_STATE byte lags the printer, see the module note) and
    the PRESS_WINDOW frames after an A press (the page switch)."""
    data, _facts = load(name)
    game = game_at(name)
    result = {"frames": 0, "compared": 0, "failed": [], "skipped": 0,
              "opening": 0, "ended_at": None}
    calls = data["calls"]
    trace = data["trace"]
    trace_at = 0

    def advance_to(frame: int) -> None:
        if frame < game.frames:
            raise AssertionError(f"backwards: {frame} < {game.frames}")
        game.advance(frame - game.frames)
        result["frames"] = max(result["frames"], frame)

    for number, call in enumerate(calls):
        advance_to(call["step"])
        game.walk(call["dir"])
        if call["kind"] == "walk":
            advance_to(call["read_frame"])
            wrong = check_brief(call["read"], game)
            result["compared"] += 1
            if wrong:
                result["failed"].append([call["read_frame"], wrong,
                                         call["read"], brief(game.state(), game.money)])
            continue
        # the message trace that follows this fainted step
        stop = calls[number + 1]["hold"] if number + 1 < len(calls) else 10**9
        previous = None
        press = None
        opened = False
        while trace_at < len(trace) and trace[trace_at][0] < stop:
            frame, recorded = trace[trace_at][0], trace[trace_at][1]
            keys = trace[trace_at][2] if len(trace[trace_at]) > 2 else None
            advance_to(frame)
            if game.whiteout_applied:
                # The sim ends the episode when the whiteout text is done;
                # the real game fades and warps later. The result is
                # compared at the warp below.
                result["ended_at"] = frame
                break
            if keys == "a" and previous != "a":
                game.press("a", 2)
                press = frame
            if not opened:
                # the box opens some frames before read_state reports it
                opened = recorded["situation"] in ("dialogue", "choice")
                result["opening"] += not opened
            elif press is not None and 0 <= frame - press <= PRESS_WINDOW:
                result["skipped"] += 1
            else:
                wrong = check_brief(recorded, game)
                result["compared"] += 1
                if wrong:
                    result["failed"].append([frame, wrong, recorded,
                                             brief(game.state(), game.money)])
            previous = keys
            trace_at += 1
        warp = data["warp_frame"]
        if warp is not None:
            real = next((entry[1] for entry in trace
                         if entry[0] >= warp), None)
            mine = brief(game.state(), game.money)
            if real is None:
                result["failed"].append([warp, ["no post-warp read"]])
            else:
                wrong = [key for key in ("map", "pos", "party", "money")
                         if real[key] != mine[key]]
                result["compared"] += 1
                if wrong:
                    result["failed"].append([warp, wrong, real, mine])
            # The episode ends at the next input, as the battle whiteout's.
            try:
                game.press("a")
                result["failed"].append([warp, ["no episode end"]])
            except SimEpisodeEnd as end:
                result["ended"] = end.cause
                if end.cause != "whiteout":
                    result["failed"].append([warp, ["episode end", end.cause]])
        elif game.episode_end is not None:
            result["failed"].append([stop, ["unexpected episode end",
                                            game.episode_end]])
    return result


def wrong_damage(self) -> tuple[int, int]:
    """A red control: DoPoisonFieldEffect taking 2 HP instead of 1."""
    fainted = poisoned = 0
    for mon in self._party_structs():
        if not self._mon_present(mon) or \
                not self._is_poisoned(self._mon_status(mon)):
            continue
        hp = max(self._mon_hp(mon) - 2, 0)
        if hp == 0:
            fainted += 1
        self._set_mon(mon, hp=hp)
        poisoned += 1
    return fainted, poisoned


def apply_control(name: str) -> list:
    """Deliberately wrong variants of the port; each must be caught. Returns
    what to restore."""
    if name == "cadence 4":
        old = game_module.POISON_STEP_PERIOD
        game_module.POISON_STEP_PERIOD = 4
        return [(game_module, "POISON_STEP_PERIOD", old)]
    if name == "damage 2":
        old = SimGame._poison_field_effect
        SimGame._poison_field_effect = wrong_damage
        return [(SimGame, "_poison_field_effect", old)]
    if name == "pages 40 frames late":
        olds = [(game_module, "FIELD_PAGE_FIRST"), (game_module, "FIELD_MSG_FIRST"),
                (game_module, "FIELD_MONEY_MSG_FIRST")]
        kept = [(module, attr, getattr(module, attr)) for module, attr in olds]
        for module, attr in olds:
            setattr(module, attr, getattr(module, attr) + 40)
        return kept
    if name == "whiteout not applied":
        old = SimGame._whiteout_apply

        def only_end(self):
            self.episode_end = "whiteout"

        SimGame._whiteout_apply = only_end
        return [(SimGame, "_whiteout_apply", old)]
    raise ValueError(name)


CONTROLS = ("cadence 4", "damage 2", "pages 40 frames late",
            "whiteout not applied")


def check(only: str = "") -> int:
    failed = False
    for name in CASES:
        if only and only != name:
            continue
        result = replay(name)
        ok = not result["failed"]
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: {result['compared']} frames "
              f"compared, {result['skipped']} in press windows, "
              f"{result['opening']} before the box reads as text, "
              f"{len(result['failed'])} mismatches")
        for failure in result["failed"][:5]:
            print("   ", str(failure)[:500])
    caught = {}
    for control in CONTROLS:
        restore = apply_control(control)
        try:
            caught[control] = sum(bool(replay(name)["failed"]) for name in CASES)
        finally:
            for target, attribute, old in restore:
                setattr(target, attribute, old)
    good = all(caught.values())
    failed |= not good
    print(f"{'PASS' if good else 'FAIL'} controls: recordings that fail under "
          f"each deliberately wrong variant: {caught}")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    if args.record:
        record(args.only)
        return 0
    return check(args.only)


if __name__ == "__main__":
    sys.exit(main())
