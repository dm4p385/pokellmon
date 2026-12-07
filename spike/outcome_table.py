"""Outcome tables: what the game does when each CHECKLIST label is chosen.

Phase A of the training-data plan. For every planner call in a logged run:

1. ``snapshot RUN`` replays the run once through the real runner (as
   ``save_resume_point.py`` does) and saves the game plus harness memory at
   the start of every step whose planner was called, with the logged planner
   prompt and reply. Steps after any drift from the log are discarded.
2. ``rollout RUN [STEP ...]`` loads each snapshot, forces every label the
   planner could have named (past the harness's done/failed/exhausted
   refusals, which are logged separately), carries it out with a scripted
   executor and records the raw events against the snapshot: checkpoints,
   party, items, maps, text, tiles, battles, whiteouts. No score is stored:
   the progress scale is applied when the tables are read.

The scripted executor walks to the label (``go_to``, or ``talk_to`` for a
person or sign), lets dialogue and battle text advance, picks the strongest
move, answers a yes/no box "yes" (a nickname prompt "no"), and closes menus.
A rollout ends when the player is free again and the forced target has ended,
or after ``--max-steps``. No GPU, no network.

    .venv/bin/python spike/outcome_table.py snapshot deepseek_flash_v031_seed1
    .venv/bin/python spike/outcome_table.py rollout deepseek_flash_v031_seed1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.llm import LLMPolicy  # noqa: E402
from pokellmon.mask import Mask  # noqa: E402
from pokellmon.oracle import latest_text, rule_battle  # noqa: E402
from pokellmon.output import (ToolCall, resolve_target,  # noqa: E402
                              validate_planner_reply)
from pokellmon.runner import Runner, RunConfig  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from save_resume_point import RecordedPolicy  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
PILOT = STATES / "pilot"
TABLES = STATES / "tables"
ROLLOUT_STEPS = 60
TALKED_KINDS = ("npc", "sign")
MENU_TOOLS = ("close_menu",)
NICKNAME = "MON"  # only if a nickname keyboard opens anyway


def run_rows(run: str) -> list[dict]:
    return [json.loads(line) for line in
            (PILOT / f"{run}.jsonl").read_text().splitlines() if line]


def replay_config(max_steps: int) -> RunConfig:
    return RunConfig(policy_name="llm", max_steps=max_steps,
                     max_model_calls=10_000, max_tokens=10**9,
                     max_seconds=10**6, store_prompts=False,
                     game_clock="pause", fps=60)


def start(runner: Runner, manifest: dict) -> None:
    """Load the run's own starting point, as save_resume_point does."""
    if manifest.get("resumed_from"):
        runner.load_memory(manifest["resumed_from"])
    else:
        runner.load_start(Path(manifest["start_state"]).stem)


# -- snapshots ----------------------------------------------------------------

class SnapshotRunner(Runner):
    """Saves game and harness memory before every logged planner step."""

    def __init__(self, *args, steps: set[int], folder: Path, **kwargs):
        super().__init__(*args, **kwargs)
        self.snapshot_steps = steps
        self.folder = folder

    def _step_once(self) -> None:
        if self.step in self.snapshot_steps:
            self.save_memory(self.folder / f"step_{self.step}")
        super()._step_once()

    def _policy_call(self, fn, obs):
        # RecordedPolicy plays the recorded think frames itself; report them
        # as idle frames, as the live runner does, so the runner re-reads the
        # screen after a planner call (qwen35_9b_v031_seed3 step 259: Oak
        # walked the player into the lab while the planner thought).
        result = fn(obs)
        return result, self.policy.reply[1]


def first_drift(replayed: list[dict], logged: list[dict]) -> int | None:
    for new, old in zip(replayed, logged):
        if (new["call"], new["map"], new["position"], new["result"]) != \
                (old["call"], old["map"], old["position"], old["result"]):
            return old["step"]
    if len(replayed) < len(logged):
        return logged[len(replayed)]["step"]
    return None


def snapshot(run: str) -> None:
    rows = run_rows(run)
    manifest = json.loads((PILOT / f"{run}_manifest.json").read_text())
    planner_rows = {row["step"]: row for row in rows if row.get("planner_called")}
    folder = TABLES / run / "snap"
    folder.mkdir(parents=True, exist_ok=True)
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    log = TABLES / run / "replay.jsonl"
    runner = SnapshotRunner(
        emu, RecordedPolicy(rows, emu), replay_config(rows[-1]["step"] + 1),
        log_path=log, manifest_path=TABLES / run / "replay_manifest.json",
        steps=set(planner_rows), folder=folder)
    start(runner, manifest)
    started = time.monotonic()
    try:
        runner.run()
    except (IndexError, SystemExit) as exc:  # the recorded replies ran out
        print(f"replay stopped: {exc!r}")
    replayed = [json.loads(line) for line in log.read_text().splitlines()
                if line]
    drift = first_drift(replayed, rows)
    kept = 0
    for step, row in sorted(planner_rows.items()):
        stem = folder / f"step_{step}"
        if not stem.with_suffix(".json").exists():
            continue
        if drift is not None and step >= drift:
            for path in (stem.with_suffix(".json"), stem.with_suffix(".state")):
                path.unlink(missing_ok=True)
            continue
        stem.with_name(f"step_{step}_prompt.json").write_text(json.dumps({
            "run": run, "step": step, "map": row["map"],
            "position": row["position"], "prompt": row.get("planner_prompt"),
            "raw": row.get("planner_raw"), "trigger": row.get("planner_trigger"),
        }))
        kept += 1
    print(f"{run}: replayed {len(replayed)}/{len(rows)} steps in "
          f"{time.monotonic() - started:.0f}s; drift at "
          f"{drift if drift is not None else 'none'}; {kept} of "
          f"{len(planner_rows)} planner snapshots kept")


# -- rollouts -----------------------------------------------------------------

class ForcedLabel(LLMPolicy):
    """Names one label at the first planner call, then carries it out."""

    def __init__(self, label: str, answer: str = "yes") -> None:
        super().__init__("forced", "", "forced")
        self.label = label
        self.answer = answer
        self.runner: Runner | None = None
        self.forced = False
        self.refused = ""
        self.unresolved = ""

    def plan(self, obs):
        if self.forced:
            return None  # no new target: the rollout is about this label
        self.forced = True
        context = dict(getattr(self, "objective_context", {}) or {})
        points = list(getattr(obs, "point_items", None) or [])
        named = set(getattr(obs, "named", None) or [])
        _, refusal = validate_planner_reply(
            f'set_target("{self.label}")', points=points, named=named,
            failed=getattr(self, "failed_targets", set()),
            done=getattr(self, "done_labels", {}),
            exhausted=getattr(self, "exhausted_targets", {}), **context)
        self.refused = refusal or ""
        spec, error = resolve_target(self.label, points=points, named=named,
                                     current_map=context.get("current_map", ""))
        if error is not None:
            self.unresolved = error
            raise StopIteration
        spec["intent"] = ""
        return {"note": None, "objective": None, "objective_error": "",
                "target": spec, "queued": [], "said": ""}

    def act(self, obs) -> ToolCall:
        situation = obs.situation
        if situation == "free":
            target = self.runner.target if self.runner else None
            if (target is None or target.label != self.label
                    or target.state != "open"):
                raise StopIteration
            tool = "talk_to" if target.kind in TALKED_KINDS else "go_to"
            return ToolCall(tool, [self.label])
        if situation == "choice":
            # The question is on screen before the journal has it.
            shown = (read_state(self.runner.emu).get("text") or ""
                     if self.runner else latest_text(obs))
            nickname = "nickname" in shown.lower()
            return ToolCall("choose", ["no" if nickname else self.answer])
        if situation == "naming":
            return ToolCall("type_name", [NICKNAME])
        if situation in ("battle_menu", "battle_moves"):
            return rule_battle(self, obs) or ToolCall("fight", [1])
        for tool in MENU_TOOLS:
            if tool in obs.tools:
                return ToolCall(tool, [])
        if "advance" in obs.tools:
            return ToolCall("advance", [])
        raise StopIteration


class Captured(Exception):
    """Carries a snapshot's planner observation out before any reply."""


class CapturePlanner(ForcedLabel):
    def plan(self, obs):
        raise Captured(obs)


def snapshot_prompt(emu: Emu, stem: Path, seed: int | None = None,
                    mirror: bool = False) -> tuple[str, Mask | None]:
    """The planner prompt a snapshot renders with the current harness, masked
    with ``seed`` (None: unmasked) and, with ``mirror``, flipped east-west.
    Returns it with the mask, whose
    ``unmask_reply`` maps a reply back to the real labels and names and whose
    ``to_dict`` is the mapping. The prompt can differ from the logged one
    where the harness changed since the run."""
    runner = Runner(emu, CapturePlanner(""), replay_config(0))
    runner.load_memory(stem)
    try:
        runner._step_once()
    except Captured as caught:
        obs = caught.args[0]
    except StopIteration:
        obs = None
    if obs is None:
        raise ValueError(f"{stem.name}: no planner call (the step took a "
                         "queued plan step)")
    if seed is None:
        return runner.policy.planner_prompt, None
    mask = Mask.for_state(seed, read_state(emu), mirror=mirror)
    return (mask.observation(obs).render_planner(
        runner.policy.planner_trigger).text, mask)


def facts(runner: Runner, state: dict) -> dict:
    """What the events are measured against."""
    return {
        "map": state["map_name"],
        "visited": sorted(map(list, runner.world.visited)),
        "party": [mon["name"] for mon in state.get("party", [])],
        "party_hp": [mon["hp"] for mon in state.get("party", [])],
        "items": sorted(item["name"] for item in
                        state.get("bag", {}).get("items", [])),
        "flags": {key: bool(value) for key, value in state["flags"].items()},
        "seen_tiles": sum(len(tiles) for tiles in runner.world.seen.values()),
        "clues": len(runner.journal.clues),
    }


def rollout_one(emu: Emu, stem: Path, label: str, max_steps: int,
                answer: str = "yes", save_to: Path | None = None,
                offset: int = 0) -> dict:
    policy = ForcedLabel(label, answer)
    log = stem.with_name(f"{stem.name}_{label}_{answer}.jsonl")
    log.unlink(missing_ok=True)
    runner = Runner(emu, policy, replay_config(0), log_path=log,
                    manifest_path=log.with_suffix(".manifest.json"))
    policy.runner = runner
    memory = runner.load_memory(stem)
    # Idle frames before acting move the game's RNG on, so wild encounters
    # differ between offsets; a saved state alone always replays one draw.
    emu.step(offset) if offset else None
    runner.config.max_steps = runner.step + max_steps
    before = facts(runner, read_state(emu))
    first_step = runner.step
    started = time.monotonic()
    runner.run()
    after_state = read_state(emu)
    after = facts(runner, after_state)
    if save_to is not None:
        runner.save_memory(save_to)
    rows = [json.loads(line) for line in log.read_text().splitlines() if line]
    events = [event for row in rows for event in row.get("progress", [])
              if event.get("type") != "hp_change"]
    checkpoints_before = set(memory.get("checkpoints", []) or [])
    reached = [key for key, value in (rows[-1].get("checkpoints", {}) if rows
                                      else {}).items()
               if value is True and key.startswith("C")
               and key not in checkpoints_before]
    log.unlink(missing_ok=True)
    log.with_suffix(".manifest.json").unlink(missing_ok=True)
    return {
        "label": label, "answer": answer, "refused": policy.refused,
        "unresolved": policy.unresolved, "steps": runner.step - first_step,
        "seconds": round(time.monotonic() - started, 2),
        "end": after_state["situation"], "stop": runner.stop_reason,
        "before": before, "after": after, "checkpoints_reached": reached,
        "events": [{key: value for key, value in event.items()
                    if key != "entries"}
                   | ({"texts": [entry.get("text", "") for entry in
                                 event["entries"]]} if event.get("entries")
                      else {})
                   for event in events],
    }


def labels_at(emu: Emu, stem: Path) -> list[str]:
    runner = Runner(emu, ForcedLabel(""), replay_config(0))
    runner.load_memory(stem)
    state = read_state(emu)
    # The snapshot is saved before the step marks the screen as seen; the
    # runner does this before planning, so the prompt lists those labels too.
    runner.world.update(state, runner.step)
    return [item["label"] for item in runner.world.points(state)]


def rollout(run: str, steps: list[int], max_steps: int, repeat: int) -> None:
    folder = TABLES / run / "snap"
    stems = sorted((path.with_suffix("") for path in folder.glob("step_*.state")),
                   key=lambda stem: int(stem.name.split("_")[1]))
    if steps:
        stems = [stem for stem in stems if int(stem.name.split("_")[1]) in steps]
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    out = TABLES / run / "outcomes.jsonl"
    done = set()
    if out.exists():
        done = {(row["step"], row["label"]) for row in map(
            json.loads, out.read_text().splitlines())}
    with out.open("a") as handle:
        for stem in stems:
            prompt = json.loads(stem.with_name(f"{stem.name}_prompt.json")
                                .read_text())
            for label in labels_at(emu, stem):
                if (prompt["step"], label) in done:
                    continue
                for attempt in range(repeat):
                    result = rollout_one(emu, stem, label, max_steps)
                    result |= {"run": run, "step": prompt["step"],
                               "attempt": attempt}
                    handle.write(json.dumps(result) + "\n")
                    handle.flush()
                    print(f"step {prompt['step']} {label:4} #{attempt} "
                          f"{result['steps']:3} steps {result['seconds']:6.1f}s "
                          f"end {result['end']:9} cp {result['checkpoints_reached']} "
                          f"{summary(result)}", flush=True)


def summary(result: dict) -> str:
    before, after = result["before"], result["after"]
    parts = []
    if after["party"] != before["party"]:
        parts.append(f"party {after['party']}")
    if after["items"] != before["items"]:
        parts.append("items " + ",".join(sorted(set(after["items"])
                                                - set(before["items"]))))
    new_maps = [map_ for map_ in after["visited"] if map_ not in before["visited"]]
    if new_maps:
        parts.append(f"new maps {new_maps}")
    if after["map"] != before["map"]:
        parts.append(f"now {after['map']}")
    texts = sum(len(event.get("texts", [])) for event in result["events"]
                if event["type"] == "new_journal")
    if texts:
        parts.append(f"{texts} texts")
    tiles = after["seen_tiles"] - before["seen_tiles"]
    if tiles:
        parts.append(f"{tiles} tiles")
    if result["refused"]:
        parts.append("(harness would refuse)")
    if result["unresolved"]:
        parts.append(f"UNRESOLVED {result['unresolved'][:40]}")
    return "; ".join(parts) or "nothing new"


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    snap = sub.add_parser("snapshot")
    snap.add_argument("run")
    roll = sub.add_parser("rollout")
    roll.add_argument("run")
    roll.add_argument("steps", nargs="*", type=int)
    roll.add_argument("--max-steps", type=int, default=ROLLOUT_STEPS)
    roll.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.command == "snapshot":
        snapshot(args.run)
    else:
        rollout(args.run, args.steps, args.max_steps, args.repeat)


if __name__ == "__main__":
    main()
