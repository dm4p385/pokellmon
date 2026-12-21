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

Battle tables (decision eval, docs/eval-battle-v2.md) work the same way on the
executor's battle moments: ``battle-snapshot RUN`` saves the game and harness
memory at every step that opens on the battle action or move menu (into
``states/tables/RUN/battle/``), and ``battle-rollout`` forces every action the
menu offers (each move with PP, run from a wild battle, a potion that can be
used, a switch), finishes the battle with the oracle's move choice and records
the outcome over three RNG offsets.

    .venv/bin/python spike/outcome_table.py snapshot deepseek_flash_v031_seed1
    .venv/bin/python spike/outcome_table.py rollout deepseek_flash_v031_seed1
    .venv/bin/python spike/outcome_table.py battle-snapshot deepseek_flash_v031_seed1
    .venv/bin/python spike/outcome_table.py battle-rollout --shard 0/6
"""

from __future__ import annotations

import argparse
import json
import os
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
from pokellmon.progress import OUTCOME_WORDS  # noqa: E402
from pokellmon.runner import Runner, RunConfig  # noqa: E402
from pokellmon.state import BATTLE_TYPE_FLAGS, read_state  # noqa: E402
from pokellmon.tools import BATTLE_TYPE_TRAINER  # noqa: E402
from save_resume_point import RecordedPolicy  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
PILOT = STATES / "pilot"
FACTS = os.environ.get("POKELLMON_FACTS_NOT_VERDICTS") == "1"
SHOW_STATUS = os.environ.get("POKELLMON_SHOW_STATUS") == "1"
FIELD_ITEMS = os.environ.get("POKELLMON_FIELD_ITEMS") == "1"
SHOW_MOVE_TYPES = os.environ.get("POKELLMON_SHOW_MOVE_TYPES") == "1"
NPC_NAMES = os.environ.get("POKELLMON_NPC_NAMES") == "1"
TABLES = STATES / "tables"
ROLLOUT_STEPS = 60
TALKED_KINDS = ("npc", "sign")
MENU_TOOLS = ("close_menu",)
NICKNAME = "MON"  # only if a nickname keyboard opens anyway
BATTLE_SITUATIONS = ("battle_menu", "battle_moves")
BATTLE_OFFSETS = (0, 19, 53)  # idle frames before acting, as lookahead.py
BATTLE_MAX_STEPS = 150


def run_rows(run: str) -> list[dict]:
    return [json.loads(line) for line in
            (PILOT / f"{run}.jsonl").read_text().splitlines() if line]


def replay_config(max_steps: int) -> RunConfig:
    """``POKELLMON_FACTS_NOT_VERDICTS=1`` replays with
    RunConfig.facts_not_verdicts; snapshots then go to ``snap_facts``."""
    return RunConfig(policy_name="llm", max_steps=max_steps,
                     max_model_calls=10_000, max_tokens=10**9,
                     max_seconds=10**6, store_prompts=False,
                     game_clock="pause", fps=60,
                     facts_not_verdicts=FACTS, show_status=SHOW_STATUS,
                     field_items=FIELD_ITEMS,
                     show_move_types=SHOW_MOVE_TYPES,
                     npc_names=NPC_NAMES)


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
    folder = TABLES / run / ("snap_facts" if FACTS else "snap")
    folder.mkdir(parents=True, exist_ok=True)
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    log = TABLES / run / ("replay_facts.jsonl" if FACTS else "replay.jsonl")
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


# -- battle tables ------------------------------------------------------------

def is_trainer_battle(emu: Emu) -> bool:
    return bool(emu.read_u32(BATTLE_TYPE_FLAGS) & BATTLE_TYPE_TRAINER)


def battle_key(state: dict, trainer: bool) -> str:
    """What makes two battle moments one decision: the screen, both active
    mons, the party's HP, the bag and whether running is allowed."""
    battle = state["battle"]
    player, enemy = battle["player"], battle["enemy"]
    return json.dumps([
        state["map_name"], state["situation"],
        [player["species"], player["level"], player["hp"], player["max_hp"],
         [(move["id"], move["pp"]) for move in player["moves"]]],
        [enemy["species"], enemy["level"], enemy["hp"]],
        [mon["hp"] for mon in state["party"]],
        sorted((item["name"], item["quantity"])
               for item in state["bag"]["items"]), trainer])


class BattleSnapshotRunner(SnapshotRunner):
    """Saves game and harness memory before every step that opens on a battle
    menu and no planner call (a planner call would change the screen)."""

    def _step_once(self) -> None:
        state = read_state(self.emu)
        if state["situation"] in BATTLE_SITUATIONS and state["battle"] \
                and not self.pending_triggers:
            stem = self.folder / f"step_{self.step}"
            trainer = is_trainer_battle(self.emu)
            self.save_memory(stem)
            stem.with_name(f"{stem.name}_meta.json").write_text(json.dumps({
                "step": self.step, "map": state["map_name"],
                "situation": state["situation"],
                "key": battle_key(state, trainer), "trainer": trainer}))
        super()._step_once()


def battle_snapshot(run: str) -> None:
    rows = run_rows(run)
    manifest = json.loads((PILOT / f"{run}_manifest.json").read_text())
    folder = TABLES / run / "battle"
    folder.mkdir(parents=True, exist_ok=True)
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    log = folder / "replay.jsonl"
    runner = BattleSnapshotRunner(
        emu, RecordedPolicy(rows, emu), replay_config(rows[-1]["step"] + 1),
        log_path=log, manifest_path=folder / "replay_manifest.json",
        steps=set(), folder=folder)
    start(runner, manifest)
    started = time.monotonic()
    try:
        runner.run()
    except (IndexError, SystemExit) as exc:  # the recorded replies ran out
        print(f"replay stopped: {exc!r}")
    replayed = [json.loads(line) for line in log.read_text().splitlines()
                if line]
    drift = first_drift(replayed, rows)
    logged = {row["step"]: row for row in rows}
    kept = found = 0
    for meta_path in sorted(folder.glob("step_*_meta.json")):
        found += 1
        meta = json.loads(meta_path.read_text())
        stem = folder / f"step_{meta['step']}"
        if drift is not None and meta["step"] >= drift:
            for path in (meta_path, stem.with_suffix(".json"),
                         stem.with_suffix(".state")):
                path.unlink(missing_ok=True)
            continue
        row = logged[meta["step"]]
        meta_path.write_text(json.dumps(meta | {
            "run": run, "logged_call": row["call"],
            "logged_result": row["result"]}))
        kept += 1
    print(f"{run}: replayed {len(replayed)}/{len(rows)} steps in "
          f"{time.monotonic() - started:.0f}s; drift at "
          f"{drift if drift is not None else 'none'}; {kept} of "
          f"{found} battle snapshots kept")


def battle_actions(state: dict, trainer: bool) -> list[str]:
    """Every action the open menu offers, as the harness's tools take them:
    ``fight:N`` per move with PP, ``run`` (wild only), ``item:NAME`` per
    potion that can be used, ``switch:N`` per other conscious party member.
    The move list offers only the moves."""
    player = state["battle"]["player"]
    actions = [f"fight:{slot}" for slot, move in enumerate(player["moves"], 1)
               if move["pp"] > 0]
    if not actions and player["moves"]:
        actions.append("fight:1")  # every move out of PP: FIGHT uses Struggle
    if state["situation"] != "battle_menu":
        return actions
    if not trainer:
        actions.append("run")
    if player["hp"] < player["max_hp"]:
        actions += [f"item:{item['name'].upper()}" for item in state["bag"]["items"]
                    if "POTION" in item["name"].upper()
                    and item["quantity"] > 0]
    active = next((slot for slot, mon in enumerate(state["party"], 1)
                   if (mon["species"], mon["level"], mon["hp"], mon["max_hp"])
                   == (player["species"], player["level"], player["hp"],
                       player["max_hp"])), 0)
    return actions + [f"switch:{slot}" for slot, mon in
                      enumerate(state["party"], 1)
                      if slot != active and mon["hp"] > 0]


def action_call(action: str) -> ToolCall:
    """The tool call for an action id from ``battle_actions``."""
    name, _, argument = action.partition(":")
    if name == "fight":
        return ToolCall("fight", [int(argument)])
    if name == "switch":
        return ToolCall("switch", [int(argument)])
    if name == "item":
        return ToolCall("use_item", [argument])
    return ToolCall("run", [])


class ForcedAction(ForcedLabel):
    """Makes one battle call at the first battle menu, then plays the battle
    out with the oracle's move choice."""

    def __init__(self, action: str) -> None:
        super().__init__("")
        self.call = action_call(action)
        self.turns = 0
        self.checked = False
        self.invalid = ""

    def plan(self, obs):
        return None

    def act(self, obs) -> ToolCall:
        if self.forced and not self.checked:
            # The tool refuses an illegal call before touching the game.
            self.checked = True
            if "-> error:" in self.runner.history[-1]:
                self.invalid = self.runner.history[-1]
                raise StopIteration
        if obs.situation not in BATTLE_SITUATIONS:
            return super().act(obs)
        self.turns += 1
        if not self.forced:
            self.forced = True
            return self.call
        return rule_battle(self, obs) or ToolCall("fight", [1])


class BattleRunner(Runner):
    """Stops at the first step after the forced action that finds the battle
    over, so the party's HP is what the battle left."""

    def _should_stop(self) -> bool:
        if self.policy.forced and not read_state(self.emu)["in_battle"]:
            self.stop_reason = "battle ended"
            return True
        return super()._should_stop()


class CaptureAct(ForcedLabel):
    def plan(self, obs):
        return None

    def act(self, obs):
        raise Captured(obs)


def battle_prompt(emu: Emu, stem: Path) -> str:
    """The executor prompt the current harness renders at a battle snapshot."""
    runner = Runner(emu, CaptureAct(""), replay_config(0))
    runner.load_memory(stem)
    try:
        runner._step_once()
    except Captured as caught:
        return caught.args[0].render().text
    raise ValueError(f"{stem.name}: no executor call at this step")


def battle_rollout_one(emu: Emu, stem: Path, action: str, offset: int) -> dict:
    """Force ``action`` at the snapshot after ``offset`` idle frames and play
    the battle out. Nothing carries over between calls but the emulator."""
    policy = ForcedAction(action)
    log = stem.with_name(f"{stem.name}_{action.replace(':', '_')}.jsonl")
    log.unlink(missing_ok=True)
    runner = BattleRunner(emu, policy, replay_config(0), log_path=log,
                          manifest_path=log.with_suffix(".manifest.json"))
    policy.runner = runner
    runner.load_memory(stem)
    if offset:
        emu.step(offset)
    runner.config.max_steps = runner.step + BATTLE_MAX_STEPS
    runner.run()
    state = read_state(emu)
    party = state["party"]
    log.unlink(missing_ok=True)
    log.with_suffix(".manifest.json").unlink(missing_ok=True)
    ended = runner.stop_reason == "battle ended"
    return {
        "offset": offset, "invalid": policy.invalid,
        "outcome": (OUTCOME_WORDS.get(state["battle_outcome"], "unknown")
                    if ended else "unfinished"),
        "hp": sum(mon["hp"] for mon in party),
        "max_hp": sum(mon["max_hp"] for mon in party),
        "turns": policy.turns, "party_wiped": all(mon["hp"] <= 0
                                                    for mon in party),
        "map": state["map_name"]}


def battle_rollout(runs: list[str], index: int, count: int) -> None:
    """Every distinct battle moment of ``runs`` (default: all), this shard's
    share. A moment another run's snapshot already covers is skipped."""
    owners: dict[str, Path] = {}
    for meta in sorted(TABLES.glob("*/battle/step_*_meta.json")):
        key = json.loads(meta.read_text())["key"]
        owners.setdefault(key, meta)
    jobs = []
    for key, meta in sorted(owners.items(), key=lambda item: str(item[1])):
        info = json.loads(meta.read_text())
        if not runs or info["run"] in runs:
            jobs.append((meta.parent, info))
    jobs = jobs[index::count]
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    for folder, info in jobs:
        out = folder / f"outcomes_{index}of{count}.jsonl"
        done = {(row["step"], row["action"]) for path in
                folder.glob("outcomes_*.jsonl")
                for row in map(json.loads, path.read_text().splitlines())}
        stem = folder / f"step_{info['step']}"
        runner = Runner(emu, ForcedLabel(""), replay_config(0))
        runner.load_memory(stem)
        state = read_state(emu)
        for action in battle_actions(state, info["trainer"]):
            if (info["step"], action) in done:
                continue
            started = time.monotonic()
            draws = [battle_rollout_one(emu, stem, action, offset)
                     for offset in BATTLE_OFFSETS]
            with out.open("a") as handle:
                handle.write(json.dumps({
                    "run": info["run"], "step": info["step"],
                    "action": action, "draws": draws}) + "\n")
            print(f"{info['run']}:{info['step']} {action:12} "
                  f"{[d['outcome'] for d in draws]} "
                  f"{time.monotonic() - started:.0f}s", flush=True)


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
    battle_snap = sub.add_parser("battle-snapshot")
    battle_snap.add_argument("run")
    battle_roll = sub.add_parser("battle-rollout")
    battle_roll.add_argument("runs", nargs="*")
    battle_roll.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    if args.command == "snapshot":
        snapshot(args.run)
    elif args.command == "battle-snapshot":
        battle_snapshot(args.run)
    elif args.command == "battle-rollout":
        index, count = map(int, args.shard.split("/"))
        battle_rollout(args.runs, index, count)
    else:
        rollout(args.run, args.steps, args.max_steps, args.repeat)


if __name__ == "__main__":
    main()
