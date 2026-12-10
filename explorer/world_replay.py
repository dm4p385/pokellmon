"""Replay a synthetic world episode or an executor point, one Step per harness step.

Nothing here regenerates data. A planner episode is rebuilt from the seed and
the recorded planner replies through ``gen_sft_planner.play_seed`` (the same
loop the eval and the data generators run), with hooks that watch the harness:

- ``harness._record`` gives one row per harness step (call, result, progress
  events, planner prompt and reply);
- ``harness.emu.step`` gives every tile the player stands on (the path);
- ``teacher._chat`` keeps each planner prompt and reply.

Hooks never touch ``SimGame`` itself: its ``__dict__`` is pickled by
``save_memory``, so an attribute added there would break the run.

Battles are played by the fast solver, which has a wall-clock cap, so the
battle calls are logged on the replay (``eval_executor.recorded_battles``).
The log is stored next to the timeline in the cache.
"""
from __future__ import annotations

import contextlib
import functools
import os
import re
import shutil
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

from . import paths  # noqa: F401  (puts src/ and spike/ on sys.path)

import eval_episodes as ee  # noqa: E402
import gen_sft_planner as gen  # noqa: E402
import eval_executor as ex  # noqa: E402
from pokellmon.sim.game import SimGame  # noqa: E402
from pokellmon.sim.quest import BADGE  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import (SimRunner, read_state,  # noqa: E402
                                  sim_config)
from pokellmon.sim.worldgen import (generate_world, register,  # noqa: E402
                                    unregister)

# register() rebinds process-wide tables, so only one world is live at a time.
REPLAY_LOCK = threading.RLock()

BATTLE_SITUATIONS = ("battle", "battle_menu", "battle_moves")
# progress events worth showing; hp_change and new_journal are too noisy.
EVENT_TEXT = {
    "new_map": lambda e: f"first visit to {e.get('map')}",
    "new_badge": lambda e: f"badge earned ({e.get('after')} total)",
    "new_item": lambda e: f"got {e.get('item')} (now {e.get('after')})",
    "battle_result": lambda e: f"battle {e.get('result')}",
    "whiteout": lambda e: "whiteout: the whole party fainted",
    "level_change": lambda e: "level up: " + ", ".join(
        f"{c['name']} {c['before']}->{c['after']}" for c in e.get("party", [])),
    "map_change": lambda e: f"went from {e.get('before')} to {e.get('after')}",
}


def map_key(key) -> str:
    return f"{key[0]}.{key[1]}"


def mon_json(mon: dict) -> dict:
    """A party record (``game.party``) as the contract's Mon."""
    status = mon.get("status_label") or ""
    return {
        "species": mon.get("name") or mon.get("nickname") or "?",
        "level": mon["level"], "hp": mon["hp"], "max_hp": mon["max_hp"],
        **({"status": status} if status and status not in ("none", "OK") else {}),
        "moves": [{"name": m["name"], "pp": m.get("pp"),
                   "max_pp": m.get("max_pp"), "type": str(m.get("type")),
                   "power": m.get("power")} for m in mon.get("moves", [])],
    }


def label_of_reply(reply: str) -> str | None:
    return ee.first_label(reply or "")


def parsed_plan(reply: str) -> str | None:
    """The accepted plan as ``set_target("A", "B")`` (labels as written)."""
    found = re.findall(r"set_target\(([^)]*)\)", reply or "")
    return f"set_target({found[-1].strip()})" if found else None


def split_reasoning(raw: str) -> tuple[str | None, str]:
    """Text before the tool call is the model's visible reasoning/plan prose."""
    if not raw:
        return None, ""
    match = re.search(r"^(.*?)(?:\n|^)(?:note\(|set_target\(|set_objective\()",
                      raw, re.S)
    prose = (match.group(1).strip() if match else "")
    return (prose or None), raw


class Collector:
    """Watches one harness; fills ``steps`` with one dict per ``_record``."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.teacher = None
        self.harness = None
        self.game = None
        self.steps: list[dict] = []
        self._walked: list[tuple] = []
        self._start: tuple | None = None
        self._chats_seen = 0
        self._flags_before: set[str] = set()
        self._battle_enemy: list[dict] | None = None
        self._battle_trainer = False

    # -- installed by the teacher's ``runner`` setter ---------------------
    def install(self, harness) -> None:
        self.harness = harness
        self.game = harness.emu.sim_game
        orig_record, orig_step, orig_emu = (harness._record, harness._step_once,
                                            harness.emu.step)
        collector, game = self, self.game

        def emu_step(frames: int = 1) -> None:
            orig_emu(frames)
            here = (game.key, game.x, game.y)
            if not collector._walked or collector._walked[-1] != here:
                collector._walked.append(here)

        def step_once() -> None:
            collector._walked = []
            collector._start = (game.key, game.x, game.y)
            collector._walked.append(collector._start)
            collector._flags_before = set(game.quest_flags)
            collector._pre = {
                "in_battle": game.battle is not None,
                "step": harness.step,
                "state_before": (game.key, game.x, game.y),
            }
            battle = game.battle
            if battle is not None and collector._battle_enemy is None:
                collector._battle_enemy = [
                    {"species": getattr(m, "name", None) or str(getattr(m, "species", "?")),
                     "level": getattr(m, "level", None)}
                    for m in getattr(battle, "enemy_party", [])]
                collector._battle_trainer = bool(getattr(battle, "trainer", False))
            orig_step()

        def record(step, frame, situation, auto, call, result, latency,
                   tokens_out, rendered, raw, progress, planner_called, *a, **k):
            orig_record(step, frame, situation, auto, call, result, latency,
                        tokens_out, rendered, raw, progress, planner_called,
                        *a, **k)
            collector._captured(step, situation, auto, call, result, rendered,
                                progress, planner_called)

        harness._record = record
        harness._step_once = step_once
        harness.emu.step = emu_step

    def _captured(self, step, situation, auto, call, result, rendered,
                  progress, planner_called) -> None:
        game, harness, teacher = self.game, self.harness, self.teacher
        chats = []
        if teacher is not None:
            chats = teacher.chats[self._chats_seen:]
            self._chats_seen = len(teacher.chats)
        end_key = game.key
        path = [(x, y) for key, x, y in self._walked if key == end_key]
        if path and (len(path) == 1):
            path = []   # stood still: no walking to draw
        pre = getattr(self, "_pre", {"in_battle": False})
        in_battle = (situation in BATTLE_SITUATIONS or pre["in_battle"]
                     or game.battle is not None)
        flags_now = set(game.quest_flags)
        target = harness.target
        self.steps.append({
            "harness_step": step,
            "situation": situation, "auto": auto,
            "call": call, "result": str(result),
            "prompt_rendered": rendered.text if rendered is not None else None,
            "progress": [e for e in (progress or [])],
            "planner_called": planner_called,
            "chats": [dict(c) for c in chats],
            "map": end_key, "x": game.x, "y": game.y, "facing": game.facing,
            "path": path,
            "flags": sorted(flags_now),
            "new_flags": sorted(flags_now - self._flags_before),
            "party": [mon_json(m) for m in game.party],
            "target": getattr(target, "label", None) if target else None,
            "target_kind": getattr(target, "kind", None) if target else None,
            "in_battle": in_battle,
            "battle_enemy": self._battle_enemy if in_battle else None,
            "battle_trainer": self._battle_trainer if in_battle else False,
            "battle_over": in_battle and game.battle is None,
            "map_name": game.map_name(),
            "row": dict(harness.rows[-1]) if harness.rows else {},
        })
        if not in_battle or game.battle is None:
            self._battle_enemy = None
            self._battle_trainer = False


def teacher_class(collector: Collector, replies: list[dict] | None):
    """``EpisodeTeacher`` whose planner calls are observed (and, for a model
    arm, answered from ``replies``: the stored first and repair replies per
    decision index)."""

    class ObservedTeacher(ee.EpisodeTeacher):
        def __init__(self, game, call):
            super().__init__(game, call)
            collector.teacher = self

        @property
        def runner(self):
            return self.__dict__.get("_runner")

        @runner.setter
        def runner(self, harness):
            self.__dict__["_runner"] = harness
            if harness is not None:
                collector.install(harness)

        def _ask(self, prompt: str) -> str:
            return self.call(prompt, "planner", False)

    return ObservedTeacher


class ReplayArm(ee.Arm):
    """Feeds the stored replies by decision index (first reply, then the
    repair reply when the harness asks again)."""

    def __init__(self, name: str, replies: list[dict]) -> None:
        self.name = name
        self.replies = replies

    overrun = 0

    def __call__(self, prompt: str, role: str, thinking: bool) -> str:
        index = self.teacher.decision_index
        if index >= len(self.replies):
            # the replay asked more often than the recording did: it has left
            # the recorded trajectory (verification will say so)
            self.overrun += 1
            return ""
        row = self.replies[index]
        if "== REJECTED ==" in prompt:
            return row.get("repair_reply") or ""
        return row.get("reply") or ""


_PLAYERS: dict[str, object] = {}


def battle_player(name: str):
    if name not in _PLAYERS:
        _PLAYERS[name] = ee.load_battle_player(name)
    return _PLAYERS[name]


@contextlib.contextmanager
def uncapped_solver(base, enabled: bool):
    """Run the fast solver without its wall-clock caps (0.3 s a decision, 30 s
    a battle). A cap that fires makes the solver fall back to the heal rule, so
    under CPU load a replay would drift from a run recorded on an idle machine;
    without the cap the replay does not depend on load. Only for the duration
    of one replay (the caller holds REPLAY_LOCK)."""
    configs = getattr(base, "__globals__", {}).get("FAST_CONFIGS")
    if not enabled or not configs or "fast" not in configs:
        yield
        return
    saved = dict(configs["fast"])
    configs["fast"].update(time_cap=None, battle_cap=float("inf"))
    try:
        yield
    finally:
        configs["fast"].clear()
        configs["fast"].update(saved)


@contextlib.contextmanager
def fixes_env(on: bool):
    """POKELLMON_TARGET_FIXES as the run was recorded (sim_config reads it)."""
    old = os.environ.get("POKELLMON_TARGET_FIXES")
    os.environ["POKELLMON_TARGET_FIXES"] = "1" if on else "0"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("POKELLMON_TARGET_FIXES", None)
        else:
            os.environ["POKELLMON_TARGET_FIXES"] = old


def run_planner_world(seed: int, arm: str, *, replies: list[dict] | None,
                      worldgen_version: int, first_stage_starter: bool,
                      battle_name: str, max_decisions: int,
                      battle_log: list | None = None,
                      uncapped: bool = False, target_fixes: bool = False) -> dict:
    """Replay one world. Returns the collector's steps, the rows play_seed
    wrote (decisions with prompt and quest scores, then the world line) and
    the battle call log."""
    collector = Collector(seed)
    log: list = [] if battle_log is None else battle_log
    base = battle_player(battle_name)
    if battle_log:  # replay the logged calls exactly
        player = ex.replayed_battles(list(battle_log), base)
    else:
        player = ex.recorded_battles(base, log)
    with REPLAY_LOCK, uncapped_solver(base, uncapped and not battle_log), \
            fixes_env(target_fixes):
        original = gen.generate_world
        def patched(seed, battle_gates=False, **kw):
            return original(seed, battle_gates=battle_gates,
                            first_stage_starter=first_stage_starter,
                            worldgen_version=worldgen_version)
        gen.generate_world = patched
        staging = Path(tempfile.mkdtemp(prefix=f"expl_{arm}_{seed}_"))
        started = time.monotonic()
        try:
            arm_obj = ReplayArm(arm, replies) if replies is not None \
                else ee.make_arm(arm)
            summary = gen.play_seed(
                seed, call=arm_obj, max_decisions=max_decisions,
                out_dir=staging, log=lambda *_: None, key_decisions=False,
                teacher_class=teacher_class(collector, replies),
                battle_player=player)
            produced = staging / f"{seed}.jsonl"
            import json
            rows = ([json.loads(line) for line in produced.read_text().splitlines()]
                    if produced.exists() else [])
        finally:
            gen.generate_world = original
            shutil.rmtree(staging, ignore_errors=True)
    return {"steps": collector.steps, "rows": rows, "summary": summary,
            "battle_log": log, "overrun": getattr(arm_obj, "overrun", 0), "seconds": round(time.monotonic() - started, 1)}


# -- turning raw captured steps into contract Steps -------------------------

def quest_len(world) -> int:
    return len(world.quest.steps)


def events_of(raw: dict, quest_total: int) -> list[dict]:
    events = []
    for event in raw["progress"]:
        make = EVENT_TEXT.get(event.get("type"))
        if make:
            events.append({"type": event["type"], "text": make(event)})
    for flag in raw["new_flags"]:
        events.append({"type": "quest", "text": f"quest flag set: {flag}"})
    return events


def contract_steps(raw_steps: list[dict], decision_rows: list[dict],
                   world, *, arm: str, hide_oracle: bool, source_file: str,
                   store_prompts: bool = True) -> list[dict]:
    """The Step list: one Step per harness step, so ``Step.i`` is the harness
    step number. ``decision_rows`` are play_seed's decision rows in order
    (prompt, raw, repair, label, quest scores): the k-th planner step takes the
    k-th row."""
    total = quest_len(world) or 1
    steps: list[dict] = []
    decision_no = 0

    def world_state(raw: dict) -> dict:
        done = sum(flag in world.quest.steps for flag in raw["flags"])
        state = {
            "kind": "world", "map": map_key(raw["map"]),
            "map_name": raw["map_name"], "x": raw["x"], "y": raw["y"],
            "facing": raw["facing"],
            "path": [[x, y] for x, y in raw["path"]],
            "flags": list(raw["flags"]), "quest_progress": done / total,
            "party": raw["party"],
            "situation": raw["situation"],
        }
        if raw.get("target"):
            state["target"] = f"{raw['target']} ({raw.get('target_kind')})"
        return state

    for raw in raw_steps:
        events = events_of(raw, total)
        index = raw["harness_step"] if raw["harness_step"] == len(steps) \
            else len(steps)
        if raw["planner_called"] and raw["chats"]:
            row = decision_rows[decision_no] if decision_no < len(decision_rows) \
                else {}
            decision_no += 1
            step = planner_step(raw, row, index, decision_no, world_state(raw),
                                events, arm=arm, hide_oracle=hide_oracle,
                                source_file=source_file,
                                store_prompts=store_prompts)
            step["t_label"] += f" (step {raw['harness_step']})"
            steps.append(step)
            continue
        if raw["in_battle"]:
            role, missing = "battle", (
                "battle menus are played by the simulator's battle solver "
                "(code), not by the arm under study")
        elif raw["auto"]:
            role, missing = "auto", "a text page advanced by the harness"
        else:
            role, missing = "scripted", (
                "executed by the scripted executor (code), not the arm "
                "under study")
        steps.append({
            "i": index, "t_label": f"step {raw['harness_step']}",
            "role": role, "decision": False,
            "seen": {"prompt": None, "prompt_missing": missing},
            "reply": {"raw": None, "reasoning": None,
                      "reasoning_missing": "not a model call",
                      "parsed": raw["call"], "valid": None},
            "result": {"text": f"{raw['call']}: {raw['result']}",
                       "events": events},
            "state": world_state(raw), "hidden": [],
            "source": {"file": source_file},
        })
    return steps


def planner_step(raw: dict, row: dict, index: int, number: int, state: dict,
                 events: list[dict], *, arm: str, hide_oracle: bool,
                 source_file: str, store_prompts: bool) -> dict:
    chats = raw["chats"]
    first = next((c for c in chats if not c["repair"]), chats[0])
    repair = next((c for c in chats if c["repair"]), None)
    final_rejected = row.get("final_rejected") or ""
    first_rejected = row.get("first_rejected") or ""
    accepted_reply = (repair["raw"] if repair else first["raw"])
    valid = not final_rejected and not (repair is None and first_rejected)
    parsed = parsed_plan(accepted_reply) if valid else None
    if repair:
        text = (first["raw"] + "\n\n--- the harness refused that and asked again"
                f" (REJECTED: {first_rejected}) ---\n\n" + repair["raw"])
    else:
        text = first["raw"]
    prose, _ = split_reasoning(first["raw"])
    reasoning_missing = None
    if prose is None:
        reasoning_missing = ("no reasoning text before the tool call"
                             if arm in ("qwen", "subq") else
                             "this arm picks a label by rule; it writes no reasoning")
    prompt_missing = None
    # a stored prompt (the text the arm actually saw) wins over the re-render
    prompt = (row.get("prompt") or first["prompt"]) if store_prompts else None
    if arm == "oracle":
        prompt_missing = None  # the rendered prompt is shown, with a hidden note
    if arm in ("random", "explorer"):
        pass
    scores = row.get("quest_scores") or {}
    chosen = ee.first_label(accepted_reply) if valid else None
    best = None
    if scores:
        top = max(scores.values())
        best = min(label for label, s in scores.items() if s == top)
    hidden = []
    if hide_oracle and scores:
        hidden.append({
            "label": "exact quest scores of every label (the oracle's answer key)",
            "value": ", ".join(f"{l}={s:g}" for l, s in sorted(
                scores.items(), key=lambda kv: -kv[1])[:12])})
        hidden.append({
            "label": "scripted oracle reads the quest graph",
            "value": "picks the best-scoring label directly; it never reads the "
                     "prompt below, which is what a model would have been shown"})
    reject = final_rejected or (first_rejected if not repair else "")
    judgement = {
        "kind": "oracle",
        "scores": [{"label": l, "score": s} for l, s in sorted(
            scores.items(), key=lambda kv: (-kv[1], kv[0]))],
        "chosen": chosen, "best": best,
        "accepted": bool(valid),
        **({"rejected_reason": reject} if reject else {}),
    } if scores else None
    step = {
        "i": index, "t_label": f"decision {number}", "role": "planner",
        "decision": True,
        "seen": {"prompt": prompt,
                 **({"prompt_missing": prompt_missing} if prompt_missing else {})},
        "reply": {"raw": text, "reasoning": prose,
                  **({"reasoning_missing": reasoning_missing}
                     if reasoning_missing else {}),
                  "parsed": parsed, "valid": bool(valid),
                  **({"error": reject or first_rejected} if (reject or first_rejected) else {})},
        "result": {"text": (f"plan {parsed or 'not accepted'}; then the scripted "
                            f"executor did {raw['call']}: {raw['result']}"),
                   "events": (
                       ([{"type": "rejection", "text": first_rejected}]
                        if first_rejected else []) + events)},
        "state": state, "hidden": hidden, "source": {
            "file": source_file,
            "rows": f"decision index {number - 1}, trigger {row.get('trigger', '?')}"},
    }
    if judgement is not None:
        step["judgement"] = judgement
    return step


# -- executor points ----------------------------------------------------------

def stable(text: str) -> str:
    """new_tiles is not saved in harness memory, so that one number can differ."""
    return re.sub(r"new tiles this step \d+", "new tiles this step N", text or "")


def exec_restore(world, stem: Path, seed: int) -> dict:
    """Load a saved executor point: the exact prompt and the game state.
    The caller holds REPLAY_LOCK and has registered ``world``."""
    game = SimGame(world, Rng(world.seed))
    sim = SimRunner(game, policy=ex.WorldPlanner(game), config=sim_config(0))
    try:
        sim.harness.load_memory(stem)
        state = read_state(sim.emu)
        obs = sim.harness._observation(state)
        target = sim.harness.target
        flags = sorted(game.quest_flags)
        total = quest_len(world) or 1
        return {
            "prompt": obs.render().text, "situation": obs.situation,
            "text": state.get("text") or "",
            "world_state": {
                "kind": "world", "map": map_key(game.key),
                "map_name": game.map_name(), "x": game.x, "y": game.y,
                "facing": game.facing, "path": [], "flags": flags,
                "quest_progress": sum(f in world.quest.steps for f in flags) / total,
                "party": [mon_json(m) for m in game.party],
                "situation": obs.situation,
                **({"target": f"{target.label} ({target.kind})"} if target else {}),
            },
        }
    finally:
        sim.close()
