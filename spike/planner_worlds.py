"""Shared replay helpers for planner world folders.

Used by planner_replay_check.py (CHECK / RERENDER) and the v6 NPC-names
re-render: switch environments from a world summary, the low-HP injection
boundary of planner_subq_heal worlds, the full decision stream of worlds whose
saved file dropped some decisions (planner_subq_v4_sw, recovered from its
parent; heal seed 6010's missing first decision, recovered from the SubQ
cache it was written from), and capturing prompts/names/states during a
Replay.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (str(Path(__file__).resolve().parent), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

SWITCH_ENV = {
    "target_fixes": "POKELLMON_TARGET_FIXES",
    "facts_not_verdicts": "POKELLMON_FACTS_NOT_VERDICTS",
    "show_status": "POKELLMON_SHOW_STATUS",
    "show_move_types": "POKELLMON_SHOW_MOVE_TYPES",
    "field_items": "POKELLMON_FIELD_ITEMS",
    "npc_names": "POKELLMON_NPC_NAMES",
}
LOCATION = re.compile(r"^Location: (.*) \((\d+), (\d+)\)$", re.M)
TRIGGER = re.compile(r"^Trigger:\s*(.+?)\s*$", re.M)
SUBQ_MODEL = "opencode-go/subq-savant-1.4-free"
SUBQ_CACHE = ROOT / "states" / "sft" / "subq_cache"


def set_world_switches(world_row: dict, npc_names: bool | None = None) -> dict:
    """Export the world's recorded prompt switches to the POKELLMON_* env
    vars sim_config reads. Returns the effective settings."""
    sw = world_row.get("switches")
    settings = {}
    if isinstance(sw, dict):
        for name in ("facts_not_verdicts", "show_status", "show_move_types",
                     "field_items"):
            settings[name] = bool(sw.get(name, False))
            os.environ[SWITCH_ENV[name]] = "1" if settings[name] else "0"
        settings["npc_names"] = bool(sw.get("npc_names", False))
    else:
        settings["npc_names"] = False
    if npc_names is not None:
        settings["npc_names"] = bool(npc_names)
    os.environ[SWITCH_ENV["npc_names"]] = "1" if settings["npc_names"] else "0"
    target_fixes = bool(world_row.get("target_fixes",
                                      (sw or {}).get("target_fixes", False)))
    settings["target_fixes"] = target_fixes
    os.environ[SWITCH_ENV["target_fixes"]] = "1" if target_fixes else "0"
    return settings


def config_from_world(world_row: dict, npc_names: bool | None = None,
                      max_steps: int | None = None):
    """RunConfig for replaying this world with its recorded switches."""
    from planner_key_audit import MAX_STEPS, sim_config
    sw = world_row.get("switches")
    config = sim_config(max_steps if max_steps is not None else MAX_STEPS)
    target_fixes = bool(world_row.get("target_fixes",
                                      (sw or {}).get("target_fixes", False)))
    if isinstance(sw, dict):
        config = replace(
            config,
            target_fixes=target_fixes,
            facts_not_verdicts=bool(sw.get("facts_not_verdicts", False)),
            show_status=bool(sw.get("show_status", False)),
            show_move_types=bool(sw.get("show_move_types", False)),
            field_items=bool(sw.get("field_items", False)),
            npc_names=bool(npc_names if npc_names is not None
                           else sw.get("npc_names", False)))
    else:
        from sft_switches import apply_switches
        config = apply_switches(config, target_fixes=target_fixes)
        if npc_names is not None:
            config = replace(config, npc_names=bool(npc_names))
    return config


def has_heal_injection(decisions: list[dict]) -> bool:
    return any("heal_injected" in row for row in decisions)


def heal_step_hook():
    """Reproduce HealTeacher.maybe_inject_step at every free step boundary."""
    state = {"injector": None}

    def hook(harness, game) -> None:
        if game.battle is not None:
            return
        if state["injector"] is None:
            import gen_sft_planner as gp
            state["injector"] = gp.HealTeacher(game, call=None)
        state["injector"].maybe_inject_step(harness.step)

    return hook


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.strip()]


def split_world(path: Path) -> tuple[dict, list[dict]]:
    rows = load_jsonl(path)
    summary = rows[-1]
    if summary.get("kind") != "world":
        raise SystemExit(f"{path}: no world summary line")
    return summary, [row for row in rows if row.get("kind") == "decision"]


def merge_parent_decisions(world_folder: Path, seed: int, world_row: dict,
                           stored: list[dict]) -> list[dict]:
    """The full decision stream when a re-rendered folder dropped rows:
    parent rows fill the gaps, stored rows win where they exist."""
    found = (world_row.get("rerender") or {}).get("source")
    candidates = []
    if found:
        candidates.append(Path(found))
    candidates.append(ROOT / "states" / "sft" / "planner_subq_v4" / "worlds")
    for folder in candidates:
        path = folder / f"{seed}.jsonl"
        if not path.is_file():
            continue
        _, parent = split_world(path)
        if stored and len(parent) <= len(stored):
            # Not a superset; keep looking / keep stored.
            continue
        by_step = {int(row["step"]): row for row in stored}
        merged = []
        seen = set()
        for row in parent:
            step = int(row["step"])
            if step in by_step:
                merged.append(by_step[step])
                seen.add(step)
            else:
                merged.append(row)
        for row in stored:
            if int(row["step"]) not in seen:
                merged.append(row)
        return merged
    return stored


def subq_cache_reply(prompt: str, cache: Path = SUBQ_CACHE) -> str:
    provider, model = SUBQ_MODEL.split("/", 1)
    key = hashlib.sha256(
        f"{provider}/{model}\0{prompt}".encode()).hexdigest()
    path = cache / key[:2] / f"{key}.json"
    if not path.is_file():
        return ""
    try:
        return str(json.loads(path.read_text()).get("text", ""))
    except (OSError, ValueError):
        return ""


class _Capture(Exception):
    pass


def initial_planner_capture(seed: int, world_row: dict, config) -> tuple[str, dict]:
    """The first planner prompt and its state from a fresh world start."""
    from pokellmon.sim.game import SimGame
    from pokellmon.sim.rng import Rng
    from pokellmon.sim.runner import ScriptedExecutor, SimRunner
    from pokellmon.sim.worldgen import generate_world, register, unregister
    import planner_key_audit as audit

    class CapturePlanner(ScriptedExecutor):
        def __init__(self) -> None:
            super().__init__("")
            self.captured_prompt = ""

        def plan(self, obs):
            self.captured_prompt = self.planner_prompt or obs.render_planner(
                "start").text
            raise _Capture(obs)

    world = generate_world(
        seed, battle_gates=bool(world_row["battle_gates"]),
        first_stage_starter=world_row.get("first_stage_starter", False),
        worldgen_version=world_row.get("worldgen_version", 1))
    register(world)
    try:
        game = SimGame(world, Rng(world.seed))
        policy = CapturePlanner()
        sim = SimRunner(game, policy=policy, config=config)
        sim.start()
        harness = sim.harness
        if not hasattr(harness, "no_target_fired"):
            harness.no_target_fired = False
        try:
            harness._step_once()
        except _Capture:
            pass
        state = {
            "step": harness.step,
            "map": game.state()["map_name"],
            "position": (game.x, game.y),
            "progress": audit.quest_progress(game),
        }
        return policy.captured_prompt, state
    finally:
        unregister(world)


def reply_from_next_prompt(prompt: str) -> str:
    """A missing leading reply reconstructed from the next prompt's NOTES and
    YOUR LAST PLANS lines (only used when a world file lost its first
    decision; the next prompt repeats what the reply said and planned)."""
    notes = []
    in_notes = False
    for line in prompt.splitlines():
        if line.strip() == "== NOTES ==":
            in_notes = True
            continue
        if in_notes and line.startswith("== "):
            in_notes = False
        if in_notes:
            match = re.match(r"^\[step 0, [^\]]*\] (.*)$", line.strip())
            if match and match.group(1) not in ("- none yet", ""):
                notes.append(match.group(1))
    aim = ""
    planned = []
    for line in prompt.splitlines():
        if line.startswith("[step 0, ") and "You planned:" in line:
            match = re.search(r"You aimed to: \"(.*?)\"\. Since then:",
                              line)
            if match:
                aim = match.group(1)
            match = re.search(r"You planned: ([^.]+)\.", line)
            if match:
                planned = [part.strip().strip('"')
                           for part in match.group(1).split(",")
                           if part.strip()]
    if not aim and not notes:
        return ""
    lines = [aim] if aim else []
    lines += [f'note("{note}")' for note in notes]
    refused = re.search(
        r'set_objective refused: "([^"]+)" has not appeared', prompt)
    if refused:
        lines.append(f'set_objective("{refused.group(1)}")')
    if planned:
        lines.append("set_target(" + ", ".join(
            f'"{label}"' for label in planned) + ")")
    return "\n".join(lines)


def recover_leading_decision(seed: int, world_row: dict, stored: list[dict],
                             config) -> list[dict]:
    """Recover missing leading decisions (heal seed 6010 lost step 0 from its
    file) from the next prompt's record of it, else the SubQ cache."""
    expected = int(world_row.get("decisions") or len(stored))
    if len(stored) >= expected or not stored:
        return stored
    if int(stored[0]["step"]) <= 0:
        return stored
    prompt, state = initial_planner_capture(seed, world_row, config)
    raw = reply_from_next_prompt(stored[0]["prompt"]) \
        or subq_cache_reply(prompt)
    if not raw:
        return stored
    location = LOCATION.search(prompt)
    trigger = TRIGGER.search(prompt)
    labels = __import__("planner_key_audit").plan_labels(raw)
    synthetic = {
        "kind": "decision", "seed": seed,
        "battle_gates": bool(world_row["battle_gates"]),
        "worldgen_version": world_row.get("worldgen_version", 1),
        "switches": world_row.get("switches"),
        "step": state["step"], "map": state["map"],
        "trigger": trigger.group(1) if trigger else "",
        "prompt": prompt, "raw": raw, "label": labels[0] if labels else "",
        "valid_first": True, "repair_raw": "", "final_rejected": "",
        "quest_progress": state["progress"],
        "kept": False, "keyed": False,
        "heal_injected": None, "low_hp": False,
        "recovered_from_cache": True,
    }
    return [synthetic] + stored


def full_timeline(folder: Path, seed: int, world_row: dict,
                  stored: list[dict], config) -> list[dict]:
    """The complete replay decision stream for a world folder."""
    decisions = merge_parent_decisions(folder, seed, world_row, stored)
    if len(decisions) < int(world_row.get("decisions") or len(decisions)):
        decisions = recover_leading_decision(seed, world_row, decisions, config)
    return decisions


def collect_capture(replay, audit):
    """Hook a replay to keep each planner prompt, names count and state."""
    prompts: dict[int, str] = {}
    names_shown: dict[int, int] = {}
    states: dict[int, dict] = {}
    original_prompt = audit.Replay.prompt_seen
    original_enter = audit.Replay.decision_entered

    def prompt_seen(self, prompt, record):
        index = self.policy.index
        prompts[index] = prompt
        names = getattr(self.policy, "planner_names_shown", None)
        if names is None:
            world = getattr(getattr(self, "harness", None), "world", None)
            names = getattr(world, "names_rendered", 0) if world else 0
        names_shown[index] = int(names or 0)
        return original_prompt(self, prompt, record)

    def decision_entered(self, policy):
        original_enter(self, policy)
        state = self.game.state()
        states[policy.index] = {
            "step": self.harness.step,
            "map": state["map_name"],
            "position": (self.game.x, self.game.y),
            "progress": audit.quest_progress(self.game),
        }

    replay.prompt_seen = prompt_seen.__get__(replay)
    replay.decision_entered = decision_entered.__get__(replay)
    return prompts, names_shown, states


def expected_state(record: dict) -> dict:
    prompt = record.get("prompt", "")
    where = LOCATION.search(prompt)
    map_name = where.group(1) if where else record.get("map", "")
    position = ((int(where.group(2)), int(where.group(3)))
                if where else None)
    progress = record.get("quest_progress")
    if progress is None:
        location = record.get("map")
        map_name = map_name or location or ""
    return {"step": int(record["step"]), "map": map_name,
            "position": position,
            "progress": (int(progress) if progress is not None else None)}


def state_matches(actual: dict, expected: dict) -> bool:
    if actual["step"] != expected["step"]:
        return False
    if expected["map"] and actual["map"] != expected["map"]:
        return False
    if (expected["position"] is not None
            and tuple(actual["position"]) != tuple(expected["position"])):
        return False
    if (expected["progress"] is not None
            and actual["progress"] != expected["progress"]):
        return False
    return True
