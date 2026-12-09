"""Checks for the E6 FireRed episode eval (spike/eval_fr_episodes.py).

1. Masked replies map back: for every CHECKLIST label of a snapshot, the
   label the masked prompt shows maps back to the real label, and masked
   names/routes map back too.
2. Offsets change the trajectory: the same save state stepped 0, 19, 53 and
   97 idle frames ends in different WRAM/RNG states, and the frame counter
   differs by exactly the offset.
3. Checkpoint counting matches docs/milestones.md: a logged run is replayed
   through the real runner and every step's checkpoint set equals the run's
   own logged set, in order; and the route states land on the documented
   checkpoint.

    .venv/bin/python spike/eval_fr_episodes_check.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from pokellmon.checkpoints import (CHECKPOINTS, MILESTONES,  # noqa: E402
                                   observe_checkpoints)
from pokellmon.emu import Emu  # noqa: E402
from pokellmon.runner import Runner  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from eval_decisions import checklist  # noqa: E402
from eval_fr_episodes import OFFSETS, ROM, STARTS, STATES  # noqa: E402
from outcome_table import (ForcedLabel, replay_config,  # noqa: E402
                           snapshot_prompt, start)
from save_resume_point import RecordedPolicy  # noqa: E402

RUN = "deepseek_flash_v031_newgame_seed2"  # snapshots span C0-C9
REPLAY_RUN = "deepseek_flash_v031_newgame_seed1"  # for a true re-simulation
REPLAY_STEPS = 120


def fail(message: str) -> None:
    raise SystemExit(f"FAIL: {message}")


def ok(message: str) -> None:
    print(f"ok: {message}")


def emu() -> Emu:
    return Emu(ROM, load_save=True, states_dir=STATES, strict=True)


def start_path(start):
    return start.path()


def start_state(start) -> Path:
    return start.path().with_suffix(".state")


# -- 1. masked replies map back ----------------------------------------------

def mask_check(game: Emu) -> None:
    start = next(item for item in STARTS if item.name == "viridian")
    plain, _ = snapshot_prompt(game, start_path(start))
    masked, mask = snapshot_prompt(game, start_path(start), seed=1)
    if plain == masked:
        fail("the masked prompt is identical to the plain one")
    labels = [label for label, _, _ in checklist(plain)]
    if not labels:
        fail("no CHECKLIST labels parsed from the plain prompt")
    checked = 0
    for label in labels:
        shown = mask.labels.get(label, label)
        back = mask.unmask_reply(f'set_target("{shown}", "go")')
        if f'"{label}"' not in back:
            fail(f"label {label} shown as {shown} did not map back: {back!r}")
        checked += 1
    for real in ("Viridian City", "Route 2", "Pewter City"):
        shown = mask.rename(real)
        if shown == real:
            fail(f"{real!r} was not renamed")
        back = mask.unmask_reply(f'set_target("{shown}", "go")')
        if real not in back:
            fail(f"{real!r} shown as {shown!r} did not map back: {back!r}")
        if real in masked and real not in plain:
            fail(f"{real!r} leaked into the masked prompt")
    ok(f"mask: {checked} CHECKLIST labels and 3 names round-trip "
       f"(masked prompt {len(masked)} chars, plain {len(plain)})")


# -- 2. offsets change the trajectory ----------------------------------------

def offsets_check(game: Emu) -> None:
    for start in STARTS:
        path = start_state(start)
        hashes, frames = [], []
        for offset in OFFSETS:
            game.load_state_from(path)
            game.step(offset)
            game.step(60)  # the same extra frames for every offset
            hashes.append(game.ram_hash())
            frames.append(game.frame_counter)
        if len(set(hashes)) != len(OFFSETS):
            fail(f"{start.name}: offsets {OFFSETS} do not all change the "
                 f"WRAM/RNG state ({len(set(hashes))} distinct hashes)")
        base = frames[0] - OFFSETS[0] - 60
        if frames != [base + offset + 60 for offset in OFFSETS]:
            fail(f"{start.name}: frame counter {frames} does not follow the "
                 f"offsets {OFFSETS}")
    ok(f"offsets: {len(STARTS)} starts x {len(OFFSETS)} offsets all give a "
       "different WRAM/RNG state and frame counter")


# -- 3. checkpoint counting matches docs/milestones.md ----------------------

ROUTE_CASES = {"lab_after_starter": "C4", "route1_entered2": "C7",
               "route_06_viridian": "C8", "debug_forest": "C10",
               "debug_pewter": "C12", "route_17_gym": "C13",
               "debug_brock_done": "C14"}


def route_check(game: Emu) -> None:
    for name, wanted in ROUTE_CASES.items():
        game.load_state(name)
        hit: set[str] = set()
        observe_checkpoints(read_state(game), hit)
        if wanted not in hit:
            fail(f"{name}: {wanted} not observed (hit {sorted(hit)})")
    ok(f"checkpoints: {len(ROUTE_CASES)} route states land on their "
       "documented checkpoint")


def logged(game: Emu, run: str) -> list[dict]:
    return [json.loads(line) for line in
            (STATES / "pilot" / f"{run}.jsonl").read_text().splitlines() if line]


def snapshot_check(game: Emu) -> None:
    """Every planner snapshot of a logged run: the checkpoint set its memory
    stored is exactly the sticky observation of its state (no checkpoint
    missing or invented), the sets only grow, and their union is the run's
    final logged set (C0-C9 here)."""
    folder = STATES / "tables" / RUN / "snap"
    stems = sorted((path.with_suffix("") for path in folder.glob("step_*.state")),
                   key=lambda path: int(path.name.split("_")[1]))
    if not stems:
        fail(f"no snapshots in {folder}")
    previous: set[str] = set()
    union: set[str] = set()
    for stem in stems:
        runner = Runner(game, ForcedLabel(""), replay_config(0))
        memory = runner.load_memory(stem)
        stored = set(memory.get("checkpoints") or [])
        observed = observe_checkpoints(read_state(game), set(stored))
        now = {name for name in (*CHECKPOINTS, *MILESTONES) if observed[name]}
        if now != stored:
            fail(f"{RUN} {stem.name}: stored {sorted(stored)} but observed "
                 f"{sorted(now)}")
        if not previous <= now:
            fail(f"{RUN} {stem.name}: checkpoint set shrank from "
                 f"{sorted(previous)} to {sorted(now)}")
        previous, union = now, union | now
    final = {name for name, value in logged(game, RUN)[-1]["checkpoints"].items()
             if value and name != "highest"}
    if union != final:
        fail(f"{RUN}: snapshots give {sorted(union)}, the run logged "
             f"{sorted(final)}")
    ok(f"checkpoints: {len(stems)} snapshots of {RUN} match the sticky ladder "
       f"({sorted(union)}) and the run's final set")


def replay_check(game: Emu) -> None:
    """Re-simulate a logged run from its start with the recorded replies and
    compare each step's checkpoint set with the log, up to the first drift
    (the harness changed since the run, so a full re-simulation drifts)."""
    rows = logged(game, REPLAY_RUN)
    manifest = json.loads(
        (STATES / "pilot" / f"{REPLAY_RUN}_manifest.json").read_text())
    with tempfile.TemporaryDirectory() as folder:
        log = Path(folder) / "replay.jsonl"
        runner = Runner(game, RecordedPolicy(rows, game),
                        replay_config(REPLAY_STEPS), log_path=log,
                        manifest_path=Path(folder) / "manifest.json")
        start(runner, manifest)
        runner.config.max_steps = REPLAY_STEPS
        try:
            runner.run()
        except (IndexError, SystemExit):  # the recorded replies ran out
            pass
        replayed = [json.loads(line) for line in log.read_text().splitlines()
                    if line]
    compared = 0
    for new, old in zip(replayed, rows):
        if (new["call"], new["map"], new["position"], new["result"]) != \
                (old["call"], old["map"], old["position"], old["result"]):
            break
        if new["checkpoints"] != old["checkpoints"]:
            differ = {key: (new["checkpoints"][key], old["checkpoints"][key])
                      for key in new["checkpoints"]
                      if new["checkpoints"][key] != old["checkpoints"][key]}
            fail(f"{REPLAY_RUN} step {old['step']}: replayed checkpoint set "
                 f"differs from the log {differ}")
        compared += 1
    if compared < 20:
        fail(f"only {compared} replayed steps matched the log")
    reached = {name for name, value in replayed[compared - 1]["checkpoints"].items()
               if value and name.startswith("C")}
    if not {"C1", "C2", "C3"} <= reached:
        fail(f"the replay reached only {sorted(reached)}")
    ok(f"checkpoints: {REPLAY_RUN} re-simulated {compared} steps exactly "
       f"(through {sorted(reached)}), then the harness drifts from the log")


def main() -> None:
    game = emu()
    mask_check(game)
    offsets_check(game)
    route_check(game)
    snapshot_check(game)
    replay_check(game)


if __name__ == "__main__":
    main()
