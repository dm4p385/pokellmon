"""E7 executor decision eval (docs/eval-v3.md, Amendment 1).

The model is the executor in live runs (``RunConfig.harness_walks=False``):
after the planner picks a target, the model makes every free-movement call
and every dialogue, menu and yes/no answer. This eval measures that job in
the simulator on held-out worlds.

    build [SEED_RANGE] [WORKERS]   sample executor prompts from scripted
                                  episodes and replay every candidate call
    run ARM [N] [WORKERS]         ARM: random | scripted | eval_decisions.ARMS
    report                        scores with a 95% bootstrap CI per prompt

For each world in the range (default 900100-900199, held out) the quest-oracle
planner (``WorldPlanner``) plays the episode with the scripted executor
(``ScriptedExecutor``, the training data's executor). Every executor turn the
live harness would give the model is a candidate - free movement with an open
target, dialogue, menus and yes/no choices, never a battle - and at most
``per_world`` of them are kept, evenly spaced. At each kept turn the game and
harness memory are saved and the prompt is ``obs.render().text``, the exact
text ``LLMPolicy.act`` sends.

Every candidate call (the target call, an explore in the target's direction,
a walk_to, a distractor label, interact, face, ...) is then replayed from the
saved state in a fresh simulator: the harness's own validation and tools run,
and the effect is stored: whether the harness accepted it, and whether it made
progress on the target:

- the target was reached (the harness finished it as done), or
- walking distance to it over SEEN tiles dropped, or
- the dialogue/menu/choice advanced as the screen asks (the yes/no box
  closed; a nickname prompt takes no; text changed or the situation moved
  on; a menu closed).

A reply is correct when the call is accepted and progressing. The
calibration arms are a uniformly random valid call and the scripted
executor's own call.

Files (git-ignored, under states/eval/executor): prompts/<seed>.jsonl (one
line per prompt, a "world" line at the end), snap/<id>.state/.json (the
saved state each prompt is replayed from), results_<arm>.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from pokellmon.maps import MAPS  # noqa: E402
from pokellmon.navigation import DIRS  # noqa: E402
from pokellmon.oracle import rule_battle  # noqa: E402
from pokellmon.output import (ToolCall, parse_tool_call,  # noqa: E402
                              validate_tool_call)
from pokellmon.sim.battle import Refused  # noqa: E402
from pokellmon.sim.game import SimEpisodeEnd, SimGame, SimUnsupported  # noqa: E402
from pokellmon.sim.quest import BADGE  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import (PLAY_STEPS, SimRunner, SnapshotInBattle,  # noqa: E402
                                  WorldPlanner, battle_player_name, read_state)
from pokellmon.sim.worldgen import generate_world, register, unregister  # noqa: E402
import eval_switches  # noqa: E402
from eval_switches import sim_config  # noqa: E402
from pokellmon.target import target_done  # noqa: E402
from pokellmon.world import DIRECTION_WORDS  # noqa: E402

OUT = eval_switches.out_dir(os.environ.get(
    "EXECUTOR_OUT", ROOT / "states" / "eval" / "executor"))
PROMPTS = OUT / "prompts"
SNAP = OUT / "snap"
RESULTS = OUT / "results"
EVAL_SEEDS = range(900100, 900200)
# Turns per world when the range has 100 worlds: 100 x 4 = 400.
PER_WORLD = 5
TOTAL_TARGET = 400
# Situations the model executor can be asked in. Battles have their own
# evals (E1, E2, E5) and are excluded.
SAMPLED_SITUATIONS = ("free", "dialogue", "choice", "menu", "party_menu",
                      "naming", "intro_menu", "bag_menu")
BATTLE_SITUATIONS = ("battle", "battle_menu", "battle_moves")
# A prompt's candidate calls: the target call, explore in the target's
# direction, explore toward it, walk_to, one distractor label, interact,
# face, close_menu. Enough to show what alternative calls do without
# replaying every seen tile.
MAX_CANDIDATES = 8


def world_setting(seed: int) -> bool:
    """Battle gates on odd seeds, off on even ones (gen_sft_planner)."""
    return seed % 2 == 1


def parse_range(text: str) -> list[int]:
    seeds = []
    for part in text.split(","):
        low, _, high = part.partition("-")
        seeds += list(range(int(low), int(high or low) + 1))
    return seeds


def evenly(rows: list, count: int) -> list:
    """``count`` rows spread evenly over ``rows`` (gen_sft_planner.evenly)."""
    if len(rows) <= count:
        return list(rows)
    return [rows[int((i + 0.5) * len(rows) / count)] for i in range(count)]


def per_world(seeds: list[int]) -> int:
    """At most PER_WORLD turns a world, and about TOTAL_TARGET in all."""
    return max(1, min(PER_WORLD, TOTAL_TARGET // max(1, len(seeds))))


# -- playing one world -------------------------------------------------------


def recorded_battles(player, log: list):
    """The battle player, logging each call it returns for an exact replay."""
    def recorded(policy, obs):
        call = player(policy, obs)
        log.append(call.render() if call is not None else "")
        return call
    recorded.battle_name = battle_player_name(player)
    return recorded


def replayed_battles(log: list, player):
    """The logged battle calls in order, then the player itself if the log
    runs out (a different trajectory, never expected)."""
    calls = iter(log)

    def replayed(policy, obs):
        text = next(calls, None)
        if text is None:
            return player(policy, obs)
        return parse_tool_call(text) if text else None
    replayed.battle_name = battle_player_name(player)
    return replayed


def samplable(obs, state: dict, target) -> bool:
    """A turn the live harness hands to the model executor."""
    if state.get("in_battle") or obs.situation in BATTLE_SITUATIONS:
        return False
    if obs.situation not in SAMPLED_SITUATIONS:
        return False
    if obs.situation == "free":
        return target is not None and target.state == "open"
    return True


class CollectingPlanner(WorldPlanner):
    """The quest-oracle planner and scripted executor, keeping every
    executor turn the model would have been asked."""

    def __init__(self, game: SimGame) -> None:
        super().__init__(game)
        self.turns: list[dict] = []

    def act(self, obs):
        state = read_state(self.runner.emu)
        target = self.runner.target
        if samplable(obs, state, target):
            last = next((item for item in reversed(self.runner.recent_calls)
                         if not item.get("auto")), None)
            failed = bool(last and str(last.get("result") or "").startswith(
                "error:"))
            call = super().act(obs)
            self.turns.append({
                "step": self.runner.step,
                "situation": obs.situation,
                "prompt": obs.render().text,
                "tools": list(obs.tools),
                "named": list(obs.named),
                "map": state["map_name"],
                "position": [state["x"], state["y"]],
                "text": state.get("text") or "",
                "target": target.to_dict() if target is not None else None,
                "last_failed": failed,
                "call": call.render(),
            })
            return call
        return super().act(obs)


def play_seed(seed: int, limit: int = PLAY_STEPS,
              battle_player=None, battle_log: list | None = None) -> dict:
    """One scripted episode; the executor turns it was asked. ``battle_player``
    plays the battle menus (default the oracle's ``rule_battle``; the data
    generators pass the fast solver). ``battle_log`` collects each battle call
    so ``capture_seed`` can replay the same episode exactly: the solver's
    wall-clock cap makes a second play differ under CPU load."""
    world = generate_world(seed, battle_gates=world_setting(seed))
    register(world)
    try:
        game = SimGame(world, Rng(world.seed))
        policy = CollectingPlanner(game)
        player = battle_player or rule_battle
        policy.battle_player = (recorded_battles(player, battle_log)
                                if battle_log is not None else player)
        sim = SimRunner(game, policy=policy, config=sim_config(limit))
        sim.start()
        stop = ""
        try:
            try:
                sim.harness.run()
            except SnapshotInBattle:
                pass
            if game.episode_end is not None:
                stop = game.episode_end
            elif BADGE in game.quest_flags:
                stop = "quest done"
            elif sim.harness.stop_reason == "max steps":
                stop = "step cap"
            else:
                stop = f"stopped: {sim.harness.stop_reason}"
        except SimEpisodeEnd as end:
            stop = end.cause
        except (SimUnsupported, Refused) as exc:
            stop = f"refused: {exc}"
        return {"seed": seed, "stop": stop, "steps": sim.harness.step,
                "worldgen_version": world.worldgen_version,
                "battle_player": battle_player_name(policy.battle_player),
                "turns": policy.turns}
    finally:
        unregister(world)


class CapturingPlanner(WorldPlanner):
    """Replays a world and saves the state at the chosen turns."""

    def __init__(self, game: SimGame, wanted: dict[int, dict],
                 folder: Path) -> None:
        super().__init__(game)
        self.wanted = wanted
        self.folder = folder
        self.saved: dict[int, dict] = {}

    def act(self, obs):
        step = self.runner.step
        wanted = self.wanted.get(step)
        record = None
        if wanted is not None and step not in self.saved:
            state = read_state(self.runner.emu)
            target = self.runner.target
            stem = self.folder / wanted["id"]
            stem.parent.mkdir(parents=True, exist_ok=True)
            self.runner.save_memory(stem)
            record = dict(wanted, snapshot=str(stem),
                          prompt=obs.render().text,
                          tools=list(obs.tools),
                          named=list(obs.named),
                          map=state["map_name"],
                          position=[state["x"], state["y"]],
                          text=state.get("text") or "",
                          target=target.to_dict() if target is not None else None)
        call = super().act(obs)
        if record is not None:
            record["call"] = call.render()
            self.saved[step] = record
        return call


def capture_seed(seed: int, chosen: list[dict], out_dir: Path,
                 limit: int = PLAY_STEPS, battle_player=None) -> list[dict]:
    """Replay the world and save the state at each chosen turn."""
    world = generate_world(seed, battle_gates=world_setting(seed))
    register(world)
    try:
        game = SimGame(world, Rng(world.seed))
        wanted = {turn["step"]: turn for turn in chosen}
        for index, turn in enumerate(chosen):
            turn["id"] = f"{seed}-{index:02d}"
            turn["seed"] = seed
        policy = CapturingPlanner(game, wanted, out_dir)
        policy.battle_player = battle_player or rule_battle
        sim = SimRunner(game, policy=policy, config=sim_config(limit))
        sim.start()
        try:
            sim.harness.run()
        except SnapshotInBattle:
            pass
        except (SimEpisodeEnd, SimUnsupported, Refused):
            pass
        missing = [turn["step"] for turn in chosen
                   if turn["step"] not in policy.saved]
        if missing:
            raise RuntimeError(f"seed {seed}: turns {missing} were not "
                               "reached on the replay")
        records = []
        for index, turn in enumerate(chosen):
            saved = policy.saved[turn["step"]]
            if saved["prompt"] != turn["prompt"]:
                raise RuntimeError(f"seed {seed} step {turn['step']}: the "
                                   "replay's prompt differs from the "
                                   "episode's")
            records.append({key: saved[key] for key in (
                "id", "seed", "step", "situation", "prompt", "tools", "named",
                "map", "position", "text", "target", "call", "snapshot")}
                | {"worldgen_version": world.worldgen_version})
        return records
    finally:
        unregister(world)


# -- candidate calls and their effects ---------------------------------------


def goal_tiles(target, state: dict) -> set[tuple[int, int]]:
    """Tiles to stand on to carry out ``target`` on this map."""
    if target is None:
        return set()
    key = (state["map_group"], state["map_num"])
    if tuple(target.map_key) != key:
        return set()
    mapdata = MAPS.get(key)
    if mapdata is None:
        return set()
    width, height = mapdata["width"], mapdata["height"]
    tile = tuple(target.tile) if target.tile else None
    if target.kind == "region":
        return {tile} if tile else set()
    if target.kind in ("npc", "sign", "door") and tile:
        goals = {(tile[0] + dx, tile[1] + dy) for dx, dy in DIRS.values()
                 if 0 <= tile[0] + dx < width and 0 <= tile[1] + dy < height
                 and mapdata["collision"][tile[1] + dy][tile[0] + dx] == "0"}
        return goals or {tile}
    if target.kind == "exit" and target.direction:
        goals = set()
        for connection in mapdata["connections"]:
            if DIRECTION_WORDS[connection["direction"]] == target.direction:
                goals |= set(connection_tiles(mapdata, connection))
        return goals
    return set()


def connection_tiles(mapdata: dict, connection: dict) -> list[tuple[int, int]]:
    """The map's edge tiles for one connection (WorldMemory's helper)."""
    direction, offset = connection["direction"], connection["offset"]
    target = MAPS.get(connection["to"])
    if direction in ("up", "down"):
        low, high = 0, mapdata["width"]
        if target:
            low = max(low, offset)
            high = min(high, offset + target["width"])
        edge = 0 if direction == "up" else mapdata["height"] - 1
        return [(x, edge) for x in range(low, high)]
    low, high = 0, mapdata["height"]
    if target:
        low = max(low, offset)
        high = min(high, offset + target["height"])
    edge = 0 if direction == "left" else mapdata["width"] - 1
    return [(edge, y) for y in range(low, high)]


def walk_distance(state: dict, seen: set, goals: set,
                  world) -> int | None:
    """Steps from the player to any goal tile over SEEN walkable tiles."""
    key = (state["map_group"], state["map_num"])
    mapdata = MAPS.get(key)
    if mapdata is None or not goals:
        return None
    people = set(world.dynamic.get(key, {}))
    warps = {(warp["x"], warp["y"]) for warp in mapdata["warps"]}
    start = (state["x"], state["y"])
    queue = [start]
    dist = {start: 0}
    while queue:
        x, y = queue.pop(0)
        if (x, y) in goals:
            return dist[(x, y)]
        for dx, dy in DIRS.values():
            nx, ny = x + dx, y + dy
            if (nx, ny) in dist or (nx, ny) not in seen:
                continue
            if not (0 <= nx < mapdata["width"] and 0 <= ny < mapdata["height"]):
                continue
            if mapdata["collision"][ny][nx] == "1" and (nx, ny) not in goals:
                continue
            if (nx, ny) in people:
                continue
            if (nx, ny) in warps and (nx, ny) not in goals:
                continue
            dist[(nx, ny)] = dist[(x, y)] + 1
            queue.append((nx, ny))
    return None


def toward(state: dict, target) -> str:
    """The screen direction from the player to the target's tile."""
    if target is None or not target.tile:
        return ""
    dx = target.tile[0] - state["x"]
    dy = target.tile[1] - state["y"]
    if abs(dx) > abs(dy):
        return "right" if dx > 0 else "left"
    if dy:
        return "down" if dy > 0 else "up"
    return "right" if dx > 0 else "left"


def candidates(obs, target, state: dict, world) -> list[str]:
    """The calls replayed at one prompt, in a fixed order, deduplicated."""
    calls: list[ToolCall] = []

    def add(name: str, *args) -> None:
        if name in obs.tools:
            calls.append(ToolCall(name, list(args)))

    situation = obs.situation
    if situation == "free" and target is not None:
        label, kind = target.label, target.kind
        add("talk_to" if kind in ("npc", "sign") else "go_to", label)
        if kind == "region":
            word = {"N": "up", "S": "down", "E": "right",
                    "W": "left"}.get(label[1:2])
            if word:
                add("explore", word)
        word = toward(state, target)
        if word:
            add("explore", word)
        goals = sorted(goal_tiles(target, state))
        seen_goals = [tile for tile in goals if world.is_seen(state, *tile)]
        if seen_goals:
            add("walk_to", *seen_goals[0])
        other = next((item for item in obs.point_items
                      if item["label"] != label and item["kind"] != "edge"),
                     None)
        if other is not None:
            add("talk_to" if other["kind"] in ("npc", "sign") else "go_to",
                other["label"])
        add("interact")
        if word:
            add("face", word)
        add("target_blocked", "checked")
    elif situation == "dialogue":
        add("advance")
    elif situation == "choice":
        add("choose", "yes")
        add("choose", "no")
    elif situation == "menu":
        add("close_menu")
    elif situation == "party_menu":
        active = active_slot(state)
        for slot, mon in enumerate(state.get("party", []), 1):
            if slot != active and mon["hp"] > 0:
                add("switch", slot)
        add("close_menu")
    elif situation == "naming":
        add("type_name", "MON")
    elif situation == "intro_menu":
        options = (obs.screen or "").removeprefix("Menu options: ").split(", ")
        if options and options[0]:
            add("pick", options[0])
    out = []
    for call in calls:
        text = call.render()
        if text not in out:
            out.append(text)
    return out[:MAX_CANDIDATES]


def active_slot(state: dict) -> int:
    """The party slot on the field (1-based), 0 if unknown."""
    battle = state.get("battle") or {}
    player = battle.get("player")
    if not player:
        return 0
    for slot, mon in enumerate(state.get("party", []), 1):
        if (mon["species"], mon["level"], mon["hp"], mon["max_hp"]) == (
                player["species"], player["level"], player["hp"],
                player["max_hp"]):
            return slot
    return 0


class CandidatePlanner(WorldPlanner):
    """The scripted planner/executor with one candidate call at the first
    executor turn."""

    def __init__(self, game: SimGame, call: str) -> None:
        super().__init__(game)
        self.call = parse_tool_call(call)
        self.used = False

    def act(self, obs):
        if not self.used:
            self.used = True
            return self.call
        return super().act(obs)


def facts(state: dict, harness) -> dict:
    target = harness.target
    return {
        "situation": state["situation"],
        "position": [state["x"], state["y"]],
        "map": state["map_name"],
        "text": state.get("text") or "",
        "target": target.to_dict() if target is not None else None,
        "history": len(harness.target_history.entries),
        "party": [(mon["species"], mon["hp"]) for mon in state.get("party", [])],
        "flags": sorted(harness.emu.sim_game.quest_flags)
        if getattr(harness.emu, "sim_game", None) is not None else [],
    }


def dialogue_progress(before: dict, after: dict, call_text: str,
                      declined: bool = False) -> bool:
    """Whether a non-movement call advanced the screen as it asks.

    ``before``/``after`` are ``facts`` dicts (situation, text, party); a yes/no
    box is heard out by the journal's declined flag: an offer answered no is
    not progress, except a nickname prompt, where no is the answer that goes
    on. A choice that stays open, a menu that stays open and text that does
    not change are not progress."""
    situation = before["situation"]
    if situation == "choice":
        if after["situation"] == "choice":
            return False
        nickname = "nickname" in str(before.get("text") or "").lower()
        said_no = bool(re.search(r'choose\(\s*"?no"?', call_text))
        return said_no if nickname else not declined
    if situation == "dialogue":
        return (after["situation"] != "dialogue"
                or after["text"] != before["text"])
    if situation == "menu":
        return after["situation"] != "menu"
    if situation == "party_menu":
        return (after["situation"] != "party_menu"
                or after["party"] != before["party"])
    if situation in ("naming", "intro_menu", "bag_menu"):
        return after["situation"] != situation
    return after["situation"] != situation


def replay(seed: int, stem: Path, call_text: str,
           world=None, worldgen_version: int = 1) -> dict:
    """Run one candidate from the saved state; its harness result and
    whether it progressed on the target. Without ``world`` the world is
    regenerated from the seed at ``worldgen_version`` (1 for recorded data
    that predates versioning)."""
    own = world is None
    world = world or generate_world(seed, battle_gates=world_setting(seed),
                                   worldgen_version=worldgen_version)
    if own:
        register(world)
    try:
        game = SimGame(world, Rng(world.seed))
        policy = CandidatePlanner(game, call_text)
        sim = SimRunner(game, policy=policy, config=sim_config(0))
        harness = sim.harness
        harness.load_memory(stem)
        state = read_state(sim.emu)
        before = facts(state, harness)
        target_before = harness.target
        done_before = bool(target_before is not None
                           and target_done(target_before, state,
                                           harness.world))
        goals = goal_tiles(target_before, state)
        seen = set(harness.world.seen.get((state["map_group"],
                                           state["map_num"]), set()))
        distance_before = walk_distance(state, seen, goals, harness.world)
        pending = bool(harness.pending_triggers)
        entries_before = list(harness.target_history.entries)
        harness.config.max_steps = harness.step + 1
        stop = ""
        try:
            harness.run()
        except SimEpisodeEnd as end:
            stop = end.cause
        except SnapshotInBattle:  # a subclass of SimUnsupported
            pass
        except (SimUnsupported, Refused) as exc:
            stop = f"refused: {exc}"
        rows = harness.rows
        row = rows[-1] if rows else {}
        after_state = read_state(sim.emu)
        after = facts(after_state, harness)
        seen_after = set(harness.world.seen.get(
            (after_state["map_group"], after_state["map_num"]), set()))
        distance_after = walk_distance(after_state, seen_after, goals,
                                       harness.world)
        accepted = bool(row) and not str(row.get("result", "")).startswith(
            "error:")
        # TargetHistory keeps the last 8 entries, so a new entry pushes the
        # oldest out: find the previous last entry and take what follows it.
        entries_after = harness.target_history.entries
        if entries_before:
            last = entries_before[-1]
            index = len(entries_after) - 1 - entries_after[::-1].index(last)
            entries = entries_after[index + 1:]
        else:
            entries = list(entries_after)
        reached = (not done_before) and any(
            target_before is not None
            and entry.get("label") == target_before.label
            and str(entry.get("outcome", "")).startswith("done")
            for entry in entries)
        opened = (target_before is not None
                  and target_before.kind in ("npc", "sign")
                  and policy.call.name == "talk_to"
                  and after["situation"] in ("dialogue", "choice"))
        dropped = (distance_before is not None and distance_after is not None
                   and distance_after < distance_before)
        revealed = (len(seen_after - seen)
                    if (after_state["map_group"], after_state["map_num"])
                    == (state["map_group"], state["map_num"]) else 0)
        region = (target_before is not None
                  and target_before.kind == "region")
        declined = harness.journal.conversation_declined
        if before["situation"] == "free":
            # A region target moves as it is explored, so walking to its
            # frontier (or into unseen area) is progress even when the
            # frontier label then moves away.
            region_walk = (region and accepted
                           and policy.call.name in ("go_to", "explore",
                                                    "walk_to")
                           and after["position"] != before["position"])
            progress = bool(reached or dropped or opened or region_walk
                            or (region and revealed > 0))
            reason = ("target reached" if reached else
                      "distance dropped" if dropped else
                      "dialogue opened" if opened else
                      f"revealed {revealed} tiles" if region and revealed else
                      "walked toward the area" if region_walk else
                      f"no progress (distance {distance_before} -> "
                      f"{distance_after})")
        else:
            progress = dialogue_progress(before, after, call_text, declined)
            reason = ("advanced" if progress else
                      f"stayed in {after['situation']}")
        return {"call": call_text, "accepted": accepted, "progress": progress,
                "correct": bool(accepted and progress), "reason": reason,
                "result": str(row.get("result", "")),
                "situation_before": before["situation"],
                "situation_after": after["situation"],
                "target_after": after["target"],
                "distance_before": distance_before,
                "distance_after": distance_after,
                "reached": bool(reached), "done_before": done_before, "revealed": revealed,
                "position_after": after["position"], "stop": stop,
                "planner_called_first": pending}
    finally:
        if own:
            unregister(world)


# -- build -------------------------------------------------------------------


def prompt_rows(seed: int) -> list[dict]:
    path = PROMPTS / f"{seed}.jsonl"
    if not path.exists():
        return []
    return [row for row in map(json.loads, path.read_text().splitlines())
            if row.get("kind") != "world"]


def sample_seed(seed: int, count: int, snap_dir: Path,
                battle_player=None, select=None,
                only_target: bool = False) -> tuple[dict, list[dict]]:
    """Play one world, keep up to ``count`` executor turns, save their state
    and replay candidate calls. Returns the episode and records.

    ``select`` picks the kept turns from the episode's (turns, count); the
    default is ``evenly`` (unchanged). ``only_target`` replays just the
    scripted call at each turn: enough for its own verdict, since a teacher's
    call is replayed by the label step itself."""
    battle_log = [] if battle_player is not None else None
    episode = play_seed(seed, battle_player=battle_player,
                        battle_log=battle_log)
    chosen = (select or evenly)(episode["turns"], count)
    if battle_log is not None:
        battle_player = replayed_battles(battle_log, battle_player)
    records = capture_seed(seed, chosen, snap_dir, battle_player=battle_player)
    world = generate_world(seed, battle_gates=world_setting(seed))
    register(world)
    try:
        for record in records:
            stem = Path(record["snapshot"])
            game = SimGame(world, Rng(world.seed))
            policy = WorldPlanner(game)
            sim = SimRunner(game, policy=policy, config=sim_config(0))
            sim.harness.load_memory(stem)
            state = read_state(sim.emu)
            obs = sim.harness._observation(state)
            # new_tiles is not saved in harness memory, so that one number
            # can differ; everything else must re-render equal.
            def stable(text: str) -> str:
                return re.sub(r"new tiles this step \d+",
                              "new tiles this step N", text)
            if stable(obs.render().text) != stable(record["prompt"]):
                raise RuntimeError(f"{record['id']}: the prompt re-rendered "
                                   "from the saved state differs")
            effects = {}
            calls = ([record["call"]] if only_target
                     else candidates(obs, sim.harness.target, state,
                                     sim.harness.world))
            for call in calls:
                effects[call] = replay(seed, stem, call, world)
            record["candidates"] = effects
            sim.close()
    finally:
        unregister(world)
    return episode, records


def build_seed(seed: int, count: int) -> dict:
    episode, records = sample_seed(seed, count, SNAP)
    path = PROMPTS / f"{seed}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".jsonl.tmp")
    with temp.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
        handle.write(json.dumps({
            "kind": "world", "seed": seed, "stop": episode["stop"],
            "steps": episode["steps"], "turns": len(episode["turns"]),
            "worldgen_version": episode["worldgen_version"],
            "battle_player": episode["battle_player"],
            "selected": len(records),
            "situations": dict(Counter(r["situation"] for r in records)),
            "candidates": sum(len(r["candidates"]) for r in records),
            **eval_switches.header()}) + "\n")
    temp.rename(path)
    return {"seed": seed, "stop": episode["stop"], "steps": episode["steps"],
            "turns": len(episode["turns"]), "selected": len(records)}


def build(seeds: list[int], workers: int = 1) -> None:
    count = per_world(seeds)
    todo = [seed for seed in seeds if not (PROMPTS / f"{seed}.jsonl").exists()]
    print(f"{len(seeds) - len(todo)} done, {len(todo)} to build, "
          f"{count} turns a world, {workers} workers", flush=True)
    if workers > 1:
        # MAPS is process-wide, so a world is registered in its own process.
        with ProcessPoolExecutor(workers) as pool:
            futures = [pool.submit(build_seed, seed, count) for seed in todo]
            for future in futures:
                result = future.result()
                print(f"seed {result['seed']}: {result['stop']} "
                      f"turns {result['turns']} kept {result['selected']}",
                      flush=True)
    else:
        for seed in todo:
            started = time.monotonic()
            result = build_seed(seed, count)
            print(f"seed {result['seed']}: {result['stop']} "
                  f"turns {result['turns']} kept {result['selected']} "
                  f"({time.monotonic() - started:.0f} s)", flush=True)


# -- run ---------------------------------------------------------------------


def load_prompts(seeds: list[int] | None = None) -> list[dict]:
    rows = []
    for path in sorted(PROMPTS.glob("*.jsonl")):
        if seeds is not None and int(path.stem) not in seeds:
            continue
        rows += prompt_rows(int(path.stem))
    return rows


def prompt_headers() -> list[dict]:
    """The world line (file header) of every prompt file."""
    rows = []
    for path in sorted(PROMPTS.glob("*.jsonl")):
        for row in map(json.loads, path.read_text().splitlines()):
            if row.get("kind") == "world":
                rows.append(row)
    return rows


def named_map_allowed(record: dict, name: str) -> bool:
    """LLMPolicy.named_map's rule on the stored named places."""
    return any(str(part).upper() == name.strip().upper()
               for part in record.get("named") or [])


def evaluate_reply(record: dict, call_text: str) -> dict:
    """A parsed call's stored effect, or a replay when it was not sampled."""
    effect = record["candidates"].get(call_text)
    if effect is None:
        # The record's world version: a v2 set replayed on a v1 world scored
        # the call on another map (E7 v4 900100-00 go_to("N1") crashed).
        effect = replay(record["seed"], Path(record["snapshot"]), call_text,
                        worldgen_version=record.get("worldgen_version", 1))
    return effect


def run(arm: str, samples: int, workers: int) -> None:
    from eval_decisions import ARMS
    prompts = load_prompts()
    if not prompts:
        raise SystemExit("nothing built: run build first")
    path = RESULTS / f"results_{arm}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        # A provider failure is unscored and asked again (a reclaimed box).
        done = {(row["id"], row["sample"])
                for row in map(json.loads, path.read_text().splitlines())
                if not row.get("provider_failed")}
    jobs = [(record, sample) for record in prompts
            for sample in range(samples) if (record["id"], sample) not in done]
    print(f"{arm}: {len(jobs)} calls to make, {workers} workers", flush=True)

    def ask(job) -> dict:
        record, sample = job
        started = time.monotonic()
        reply, error, provider_failed = "", "", False
        if arm == "random":
            choices = sorted(record["candidates"])
            if not choices:
                error = "no candidate call at this prompt"
                reply = ""
            else:
                rng = random.Random(f"{record['id']}:{sample}")
                reply = rng.choice(choices)
        elif arm == "scripted":
            reply = record["call"]
        else:
            from provider_retry import retry
            call, thinking = ARMS[arm]
            try:
                reply = retry(call, record["prompt"], "executor", thinking)
            except Exception as exc:  # noqa: BLE001 - recorded, not fatal
                error, provider_failed = str(exc)[:300], True
        return {"id": record["id"], "arm": arm, "sample": sample,
                "reply": reply, "error": error,
                "provider_failed": provider_failed,
                "seconds": round(time.monotonic() - started, 1),
                **eval_switches.header()}

    by_id = {record["id"]: record for record in prompts}
    with ThreadPoolExecutor(workers) as pool, path.open("a") as handle:
        for index, result in enumerate(pool.map(ask, jobs), 1):
            record = by_id[result["id"]]
            call, error = (None, result["error"])
            if not error:
                call, error = validate_tool_call(
                    result["reply"], situation=record["situation"],
                    offered=record["tools"])
                if call is not None and call.name == "walk_to_map" \
                        and not named_map_allowed(record, call.args[0]):
                    call, error = None, "error: walk_to_map target not named"
            result["parse_error"] = error
            result["call"] = call.render() if call is not None else ""
            if call is not None:
                effect = evaluate_reply(record, result["call"])
            else:
                effect = {"accepted": False, "progress": False,
                          "correct": False, "reason": "unparsed"}
            result.update({key: effect[key] for key in (
                "accepted", "progress", "correct", "reason")})
            handle.write(json.dumps(result) + "\n")
            handle.flush()
            if index % 20 == 0 or index == len(jobs):
                print(f"{arm}: {index}/{len(jobs)}", flush=True)


# -- report ------------------------------------------------------------------


def bootstrap(by_prompt: dict[str, list[float]], resamples: int = 10_000,
              seed: int = 0) -> tuple[float, float, float] | None:
    """Mean and 95% percentile CI of a mean over prompts."""
    values = [sum(rows) / len(rows) for _, rows in sorted(by_prompt.items())
              if rows]
    if not values:
        return None
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, mean, mean
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        draw = [values[rng.randrange(len(values))]
                for _ in range(len(values))]
        means.append(sum(draw) / len(draw))
    means.sort()
    return mean, means[int(0.025 * resamples)], means[int(0.975 * resamples)]


def line(by_prompt: dict[str, list[float]]) -> str:
    result = bootstrap(by_prompt)
    if result is None:
        return "n 0"
    mean, low, high = result
    return f"{mean:.3f} [{low:.3f}, {high:.3f}] n {len(by_prompt)}"


def report() -> None:
    prompt_set, kept = eval_switches.dominant(prompt_headers())
    eval_switches.note_mixed(prompt_headers(), prompt_set, "prompt files")
    keep_seeds = {row["seed"] for row in kept}
    prompts = {record["id"]: record for record in load_prompts()
               if record["seed"] in keep_seeds}
    if not prompts:
        raise SystemExit("nothing built: run build first")
    print(f"E7 executor prompts: {len(prompts)} from "
          f"{len({record['seed'] for record in prompts.values()})} worlds; "
          f"switches {eval_switches.describe(prompt_set)}; "
          f"situations {dict(Counter(r['situation'] for r in prompts.values()))}")
    results: dict[str, list[dict]] = defaultdict(list)
    dropped = 0
    for path in sorted(RESULTS.glob("results_*.jsonl")):
        for row in map(json.loads, path.read_text().splitlines()):
            if row.get("provider_failed"):
                continue
            if not eval_switches.same(row, {"switches": prompt_set}):
                dropped += 1
                continue
            results[row["arm"]].append(row)
    if dropped:
        print(f"note: {dropped} result rows of another switch set are "
              f"skipped; reporting {eval_switches.describe(prompt_set)}")
    order = ["random", "scripted", "subq", "qwen", "qwen_think", "deepseek"]
    arms = [arm for arm in order if arm in results] + \
        sorted(arm for arm in results if arm not in order)
    situations = sorted({prompts[row["id"]]["situation"]
                         for rows in results.values() for row in rows})
    print(f"\n{'arm':10} {'all':34} " + " ".join(f"{s:20}" for s in situations))
    for arm in arms:
        rows = [row for row in results[arm] if row["id"] in prompts]

        def grouped(rows: list[dict]) -> dict[str, list[float]]:
            by = defaultdict(list)
            for row in rows:
                by[row["id"]].append(1.0 if row.get("correct") else 0.0)
            return by

        cells = []
        for situation in situations:
            cells.append(line(grouped([row for row in rows if
                                       prompts[row["id"]]["situation"]
                                       == situation])))
        replies = Counter(row["id"] for row in rows)
        samples = len(rows) / max(1, len(replies))
        print(f"{arm:10} {line(grouped(rows)) + f' ({len(rows)} replies, '
              f'{samples:.1f}/prompt)':34} " + " ".join(
                  f"{cell:20}" for cell in cells))
    if "random" in results and "scripted" in results:
        for arm in arms:
            rows = [row for row in results[arm] if row["id"] in prompts]
            accepted = sum(row.get("accepted") for row in rows) / max(1, len(rows))
            errors = sum(bool(row.get("error")) for row in rows)
            print(f"{arm}: accepted {accepted:.1%}, "
                  f"progress {sum(row.get('progress') for row in rows) / max(1, len(rows)):.1%}, "
                  f"provider errors {errors}/{len(rows)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    command = parser.add_subparsers(dest="command", required=True)
    build_parser = command.add_parser("build")
    build_parser.add_argument("seeds", nargs="?", default="900100-900199")
    build_parser.add_argument("workers", nargs="?", type=int, default=1)
    run_parser = command.add_parser("run")
    run_parser.add_argument("arm")
    run_parser.add_argument("samples", nargs="?", type=int, default=1)
    run_parser.add_argument("workers", nargs="?", type=int, default=3)
    command.add_parser("report")
    args = parser.parse_args()
    if args.command == "build":
        build(parse_range(args.seeds), args.workers)
    elif args.command == "run":
        run(args.arm, args.samples, args.workers)
    else:
        report()


if __name__ == "__main__":
    main()
