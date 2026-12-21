"""Self-check and re-render for a planner data folder.

CHECK (default): replay every world with its own recorded replies
(planner_key_audit.Replay) on the harness setting it was played with, and
compare each decision's stored prompt byte for byte with the prompt the replay
shows at that step. A mismatch means the stored row is not what the harness
sends, and the folder must not be used.

    .venv/bin/python spike/planner_replay_check.py FOLDER [WORKERS]

RERENDER (--rerender OUT): replay with the prompt switches ON
(spike/sft_switches.py: facts_not_verdicts, show_status, field_items,
show_move_types; target_fixes as the world recorded it) and write a new data
folder in the layout gen_sft_planner reads (OUT/worlds/<seed>.jsonl, plus
OUT/rerender_meta.json). The recorded teacher reply is kept unchanged; only
each prompt is replaced by what the harness renders at that decision with the
switches on. A decision is dropped, and nothing after it in its world is
written, when the switched replay does not reproduce the recorded state (its
step, map or quest progress differs from the row), so a prompt is never paired
with a state it was not rendered from. A kept decision is also dropped when
its reply no longer fits the new prompt (a cited label or marker is absent, or
a person is called done). Counts are reported per world and in total.

    .venv/bin/python spike/planner_replay_check.py FOLDER 8 \
        --rerender states/sft/planner_subq_v4_sw --verify 20

--verify N re-renders N sampled decisions from their saved pre state in a
fresh simulator (a new game and harness, the same switches) and requires the
result to equal the re-rendered prompt; a world whose sample differs is not
written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

TARGET_LINE = re.compile(r"set_target\(([^)]*)\)")
LABEL_TOKEN = re.compile(r"\b(?:[NSD]\d+|[XE][NSEW])\b")
LOCATION = re.compile(r"^Location: (.*) \((\d+), (\d+)\)$", re.M)
# Wording a reply can only have seen in a done/quiet marker of the old prompt.
MARKERS = ("same reply last 2 times", "nothing new since", "not entered yet",
           "· done")


def load_rows(folder: Path, seed: int):
    path = folder / f"{seed}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    world = next(row for row in rows if row["kind"] == "world")
    decisions = [row for row in rows if row["kind"] == "decision"]
    os.environ["POKELLMON_TARGET_FIXES"] = \
        "1" if world.get("target_fixes") else "0"
    return world, decisions, {"decisions": decisions, "world": world}


def collect_prompts(replay, audit) -> tuple[dict[int, str], dict[int, dict]]:
    """Hook a replay so every planner prompt and the state it started from
    are kept by decision index."""
    prompts: dict[int, str] = {}
    states: dict[int, dict] = {}
    original_prompt = audit.Replay.prompt_seen
    original_enter = audit.Replay.decision_entered

    def prompt_seen(self, prompt, record):
        prompts[self.policy.index] = prompt
        return original_prompt(self, prompt, record)

    def decision_entered(self, policy):
        original_enter(self, policy)
        states[policy.index] = {
            "step": self.harness.step,
            "map": self.game.state()["map_name"],
            "position": (self.game.x, self.game.y),
            "progress": audit.quest_progress(self.game)}

    replay.prompt_seen = prompt_seen.__get__(replay)
    replay.decision_entered = decision_entered.__get__(replay)
    return prompts, states


# -- check ------------------------------------------------------------------

def check_world(folder: str, seed: int) -> tuple[int, int, int, list]:
    """(seed, rows, matching, first mismatches).

    Replays the complete decision stream: a re-rendered folder's dropped
    decisions come from its parent (and heal seed 6010's missing first
    decision from the SubQ cache), and low-HP injections are reproduced at
    their recorded step boundaries. Only the folder's own stored decisions
    are compared, byte for byte.
    """
    import planner_key_audit as audit
    import planner_worlds as pw
    world_row, stored = pw.split_world(Path(folder) / f"{seed}.jsonl")
    pw.set_world_switches(world_row)
    config = pw.config_from_world(world_row)
    decisions = pw.full_timeline(Path(folder), seed, world_row, stored, config)
    hook = pw.heal_step_hook() if pw.has_heal_injection(stored) else None
    replay = audit.Replay(seed, {"world": world_row, "decisions": decisions},
                          run_config=config, step_pre_hook=hook)
    prompts, _names, _states = pw.collect_capture(replay, audit)
    try:
        replay.run()
    except Exception:  # noqa: BLE001 - a diverged replay ends early
        pass
    finally:
        replay.cleanup()
    index_by_step = {int(row["step"]): index
                     for index, row in enumerate(decisions)}
    bad = []
    matching = 0
    for row in stored:
        index = index_by_step.get(int(row["step"]))
        if index is not None and prompts.get(index) == row["prompt"]:
            matching += 1
        else:
            bad.append(row["step"])
    return seed, len(stored), matching, bad[:3]


# -- rerender ---------------------------------------------------------------

class Captured(Exception):
    """A planner call was reached: stop before any reply."""


def fresh_planner_prompt(seed: int, stem: Path, world_row: dict,
                        target_fixes: bool) -> str:
    """The planner prompt a fresh simulator renders from a saved pre state."""
    from sft_switches import apply_switches
    from pokellmon.sim.game import SimGame
    from pokellmon.sim.rng import Rng
    from pokellmon.sim.runner import (ScriptedExecutor, SimRunner, sim_config)
    from pokellmon.sim.worldgen import generate_world, register, unregister

    class CapturePlanner(ScriptedExecutor):
        def __init__(self) -> None:
            super().__init__("")

        def plan(self, obs):
            raise Captured(obs)

    world = generate_world(
        seed, battle_gates=bool(world_row["battle_gates"]),
        first_stage_starter=world_row.get("first_stage_starter", False),
        worldgen_version=world_row.get("worldgen_version", 1))
    register(world)
    try:
        game = SimGame(world, Rng(world.seed))
        policy = CapturePlanner()
        sim = SimRunner(game, policy=policy,
                        config=apply_switches(sim_config(0),
                                              target_fixes=target_fixes))
        sim.harness.load_memory(stem)
        try:
            sim.harness._step_once()
        except Captured:
            pass
        return policy.planner_prompt
    finally:
        unregister(world)


def reply_fit(reply: str, prompt: str) -> list[str]:
    """Why a recorded reply no longer fits a re-rendered prompt (empty: it
    fits). Only things the reply cites from the prompt are checked."""
    reasons = []
    lines = prompt.splitlines()
    for label in sorted(set(LABEL_TOKEN.findall(reply))):
        if not re.search(rf"(?<!\w){re.escape(label)}(?!\w)", prompt):
            reasons.append(f"label {label} absent")
    for match in TARGET_LINE.findall(reply):
        for named in re.findall(r'"([^"]+)"', match):
            if named not in prompt:
                reasons.append(f"target {named!r} absent")
    for marker in MARKERS:
        if marker in reply and marker not in prompt:
            reasons.append(f"marker {marker!r} absent")
    # A person called done: facts mode never marks a person done.
    for match in re.finditer(r"\b(N\d+)\b[^.\n]{0,40}?\bdone\b", reply):
        label = match.group(1)
        line = next((line for line in lines
                     if line.startswith(label + " ")), "")
        if "· done" not in line:
            reasons.append(f"{label} called done")
    return reasons


def rerender_world(folder: str, seed: int, out: str,
                   verify: int = 0) -> dict:
    import planner_key_audit as audit
    from sft_switches import apply_switches, record

    folder_path = Path(folder)
    world_row, decisions, entry = load_rows(folder_path, seed)
    target_fixes = bool(world_row.get("target_fixes"))
    config = apply_switches(audit.sim_config(audit.MAX_STEPS),
                            target_fixes=target_fixes)
    replay = audit.Replay(seed, entry, run_config=config,
                          save_decision_stems=verify > 0)
    prompts, states = collect_prompts(replay, audit)
    error = ""
    try:
        try:
            replay.run()
        except Exception as exc:  # noqa: BLE001 - one world's bug, reported
            error = f"{type(exc).__name__}: {exc}"
        # Decisions up to the first one the switched replay does not
        # reproduce are trusted; the rest are dropped.
        limit = len(decisions)
        for index, row in enumerate(decisions):
            state = states.get(index)
            if state is None or index not in prompts:
                limit = index
                break
            where = LOCATION.search(row["prompt"])
            position = ((int(where.group(2)), int(where.group(3)))
                        if where else None)
            if (state["step"] != row["step"] or state["map"] != row["map"]
                    or state["progress"] != row.get("quest_progress")
                    or (position is not None
                        and state["position"] != position)):
                limit = index
                break
        dropped = {"state": len(decisions) - limit}
        reasons: dict[str, int] = {}
        rows = []
        for index in range(limit):
            row = decisions[index]
            prompt = prompts[index]
            unfit = reply_fit(row["raw"], prompt)
            if unfit:
                dropped["reply"] = dropped.get("reply", 0) + 1
                if row.get("kept"):
                    dropped["reply_kept"] = dropped.get("reply_kept", 0) + 1
                for reason in unfit:
                    reasons[reason] = reasons.get(reason, 0) + 1
                continue
            new = dict(row)
            new["prompt"] = prompt
            new["prompt_matches"] = True
            new["switches"] = record({"target_fixes": target_fixes})
            new["rerender"] = {
                "state_reproduced": True,
                "original_prompt_sha256": hashlib.sha256(
                    row["prompt"].encode()).hexdigest()[:16],
                "original_prompt_chars": len(row["prompt"])}
            rows.append(new)
        verify_checked = verify_mismatch = 0
        if verify and rows:
            # The replay's world is still registered; a fresh world with the
            # same seed would clash, so let it go first (cleanup skips it).
            from pokellmon.sim.worldgen import unregister
            if getattr(replay, "registered", False):
                unregister(replay.world)
                replay.registered = False
            stems = {item["index"]: item["stem"]
                     for item in replay.decision_stems if item["stem"]}
            wanted = [index for index in range(limit) if index in stems]
            step = max(1, len(wanted) // verify)
            sample = wanted[::step][:verify]
            for index in sample:
                try:
                    fresh = fresh_planner_prompt(seed, stems[index],
                                                 world_row, target_fixes)
                except Exception as exc:  # noqa: BLE001 - counted, not fatal
                    fresh = f"error: {type(exc).__name__}: {exc}"
                verify_checked += 1
                if fresh != prompts[index]:
                    verify_mismatch += 1
        if verify_mismatch:
            dropped["verify"] = len(rows)
            rows = []
        if rows:
            worlds = Path(out) / "worlds"
            worlds.mkdir(parents=True, exist_ok=True)
            summary = dict(world_row)
            summary["switches"] = record({"target_fixes": target_fixes})
            summary["rerender"] = {
                "source": str(folder_path), "decisions": len(decisions),
                "rerendered": len(rows),
                "dropped_state": dropped.get("state", 0),
                "dropped_reply": dropped.get("reply", 0),
                "dropped_verify": dropped.get("verify", 0),
                "reply_reasons": reasons,
                "verify_checked": verify_checked,
                "verify_mismatch": verify_mismatch,
                "replay_stop": replay.stop, "replay_error": error}
            text = "".join(json.dumps(row) + "\n" for row in rows)
            (worlds / f"{seed}.jsonl").write_text(text + json.dumps(summary)
                                                 + "\n")
        return {"seed": seed, "decisions": len(decisions),
                "rerendered": len(rows), "dropped": dropped,
                "reply_reasons": reasons, "verify_checked": verify_checked,
                "verify_mismatch": verify_mismatch, "error": error,
                "stop": replay.stop}
    finally:
        replay.cleanup()


# -- main -------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("workers", nargs="?", type=int, default=4)
    parser.add_argument("--rerender", metavar="OUT",
                        help="write a re-rendered data folder here")
    parser.add_argument("--verify", type=int, default=0,
                        help="fresh-render N sampled decisions per world")
    args = parser.parse_args()
    folder = Path(args.folder)
    folder = folder / "worlds" if (folder / "worlds").is_dir() else folder
    seeds = sorted(int(path.stem) for path in folder.glob("*.jsonl")
                   if path.stem.isdigit())
    if args.rerender:
        return rerender(folder, seeds, Path(args.rerender), args.workers,
                        args.verify)
    total = same = 0
    failed = []
    with ProcessPoolExecutor(args.workers) as pool:
        for seed, rows, matching, bad in pool.map(
                check_world, [str(folder)] * len(seeds), seeds):
            total += rows
            same += matching
            if matching != rows:
                failed.append((seed, rows - matching, bad))
    print(f"{same} of {total} planner prompts re-render identical "
          f"({len(seeds)} worlds)")
    for seed, count, bad in failed:
        print(f"  seed {seed}: {count} differ, first steps {bad}")
    return 1 if failed else 0


def rerender(folder: Path, seeds: list[int], out: Path, workers: int,
             verify: int) -> int:
    from sft_switches import SWITCHES
    out.mkdir(parents=True, exist_ok=True)
    totals = {"decisions": 0, "rerendered": 0, "state": 0, "reply": 0,
              "reply_kept": 0, "verify": 0}
    reasons: dict[str, int] = {}
    checked = mismatched = 0
    worlds_written = 0
    with ProcessPoolExecutor(workers) as pool:
        results = pool.map(rerender_world, [str(folder)] * len(seeds), seeds,
                           [str(out)] * len(seeds), [verify] * len(seeds))
        for result in results:
            totals["decisions"] += result["decisions"]
            totals["rerendered"] += result["rerendered"]
            for name in ("state", "reply", "reply_kept", "verify"):
                totals[name] += result["dropped"].get(name, 0)
            for reason, count in result["reply_reasons"].items():
                reasons[reason] = reasons.get(reason, 0) + count
            checked += result["verify_checked"]
            mismatched += result["verify_mismatch"]
            worlds_written += bool(result["rerendered"])
            if (result["dropped"].get("state")
                    or result["dropped"].get("reply")):
                print(f"  seed {result['seed']}: kept "
                      f"{result['rerendered']}/{result['decisions']} "
                      f"{result['dropped']} stop {result['stop'][:50]!r}")
    meta = {"source": str(folder), "out": str(out), "worlds": len(seeds),
            "worlds_written": worlds_written, "switches": SWITCHES,
            "decisions": totals["decisions"],
            "rerendered": totals["rerendered"],
            "dropped_state": totals["state"],
            "dropped_reply": totals["reply"],
            "dropped_reply_kept": totals["reply_kept"],
            "dropped_verify": totals["verify"],
            "reply_reasons": reasons,
            "verify_checked": checked, "verify_mismatch": mismatched}
    (out / "rerender_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"re-rendered {totals['rerendered']} of {totals['decisions']} "
          f"planner decisions from {worlds_written} worlds into {out}")
    print(f"  dropped: state not reproduced {totals['state']}, "
          f"reply no longer fits {totals['reply']} "
          f"({totals['reply_kept']} were kept rows), "
          f"failed fresh-render check {totals['verify']}")
    if reasons:
        print(f"  reply reasons: {dict(sorted(reasons.items(),
                                             key=lambda item: -item[1]))}")
    if checked:
        print(f"  fresh render check: {checked - mismatched}/{checked} equal")
    return 0 if not mismatched else 1


if __name__ == "__main__":
    sys.exit(main())
