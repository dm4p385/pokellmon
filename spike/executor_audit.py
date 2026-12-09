"""Audit: does the scripted executor walk through unseen tiles?

    .venv/bin/python spike/executor_audit.py [SEED ...]

Plays generated worlds with WorldPlanner (the quest-oracle planner) and the
scripted executor, recording every walking step onto a tile the player has
not seen, and every go_to target whose goal is reachable on the full map but
not over seen tiles only. Evidence for docs/executor-audit.md.
"""
from __future__ import annotations

import sys
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.sim.game import SimEpisodeEnd, SimGame, SimUnsupported  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import (SimRunner, WorldPlanner, sim_config,  # noqa: E402
                                  SnapshotInBattle)
from pokellmon.sim.worldgen import generate_world, register, unregister  # noqa: E402
from pokellmon.navigation import DIRS  # noqa: E402
from pokellmon.sim.runner import SimNav, read_state  # noqa: E402
from pokellmon.sim.battle import Refused  # noqa: E402

ORIG_STEP = SimNav._step
ORIG_ACT = WorldPlanner.act
ORIG_PLAN = WorldPlanner.plan


def seen_bfs(nav, state, goals):
    """BFS over SEEN walkable tiles from the player to any goal tile."""
    key = (state["map_group"], state["map_num"])
    mapdata = nav._map(state)
    if mapdata is None:
        return None
    seen = nav.world.seen.get(key, set())
    people = set(nav._dynamic_objects(state))
    start = (state["x"], state["y"])
    queue = deque([start])
    dist = {start: 0}
    while queue:
        x, y = queue.popleft()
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
            dist[(nx, ny)] = dist[(x, y)] + 1
            queue.append((nx, ny))
    return None


def play(seed: int, gates: bool, limit: int = 1500) -> dict:
    world = generate_world(seed, battle_gates=gates)
    register(world)
    try:
        game = SimGame(world, Rng(world.seed))
        policy = WorldPlanner(game)
        sim = SimRunner(game, policy=policy, config=sim_config(limit))
        sim.start()
        nav = sim.harness.nav
        unseen_steps = []
        only_unseen = []
        planner_triggers = []
        checked = 0

        def step(self, direction):
            before = self._state()
            dx, dy = DIRS[direction]
            dest = (before["x"] + dx, before["y"] + dy)
            key = (before["map_group"], before["map_num"])
            seen = dest in self.world.seen.get(key, set())
            result = ORIG_STEP(self, direction)
            if not seen and result == "ok":
                unseen_steps.append({"map": before["map_name"],
                                     "from": (before["x"], before["y"]),
                                     "to": dest})
            return result

        def act(self, obs):
            target = self.runner.target if self.runner else None
            state = read_state(self.runner.emu) if self.runner else None
            if (obs.situation == "free" and target is not None and state
                    and target.kind in ("door", "npc", "sign", "region")
                    and tuple(target.map_key) == (state["map_group"],
                                                  state["map_num"])):
                mapdata = nav._map(state)
                if target.kind == "region":
                    goals = {tuple(target.tile)}
                else:
                    tile = tuple(target.tile)
                    goals = {(tile[0] + dx, tile[1] + dy)
                             for dx, dy in DIRS.values()
                             if 0 <= tile[0] + dx < mapdata["width"]
                             and 0 <= tile[1] + dy < mapdata["height"]
                             and mapdata["collision"][tile[1] + dy][tile[0] + dx] == "0"}
                nonlocal checked
                checked += 1
                short = seen_bfs(nav, state, goals)
                full = [g for g in goals
                        if nav._path(mapdata, (state["x"], state["y"]), g,
                                     nav._dynamic_objects(state)) is not None]
                if short is None and full:
                    only_unseen.append({"map": state["map_name"],
                                        "label": target.label,
                                        "kind": target.kind,
                                        "pos": (state["x"], state["y"]),
                                        "goals": sorted(full)[:3]})
            return ORIG_ACT(self, obs)

        def plan(self, obs):
            # The trigger the harness passes the planner, recorded even when
            # the planner then ends the episode (no row is written then).
            planner_triggers.append(self.planner_trigger)
            return ORIG_PLAN(self, obs)

        SimNav._step = step
        WorldPlanner.act = act
        WorldPlanner.plan = plan
        stop = ""
        try:
            try:
                sim.harness.run()
            except SnapshotInBattle:
                pass
            stop = (game.episode_end or
                    ("quest done" if "badge" in game.quest_flags else
                     f"stopped: {sim.harness.stop_reason}"))
        except SimEpisodeEnd as end:
            stop = end.cause
        except (SimUnsupported, Refused) as exc:
            stop = f"refused: {exc}"
        finally:
            SimNav._step = ORIG_STEP
            WorldPlanner.act = ORIG_ACT
            WorldPlanner.plan = ORIG_PLAN
        return {"seed": seed, "gates": gates, "stop": stop,
                "steps": sim.harness.step,
                "unseen_steps": unseen_steps, "only_unseen": only_unseen,
                "checked": checked, "rows": sim.harness.rows,
                "planner_triggers": planner_triggers}
    finally:
        unregister(world)


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]] or [6000, 900100]
    total = Counter()
    for seed in seeds:
        for gates in (False, True):
            result = play(seed, gates)
            total["unseen_steps"] += len(result["unseen_steps"])
            total["only_unseen"] += len(result["only_unseen"])
            total["checked"] += result["checked"]
            print(f"seed {seed} gates={gates}: stop={result['stop']!r} "
                  f"steps={result['steps']} checked={result['checked']} "
                  f"unseen_steps={len(result['unseen_steps'])} "
                  f"only_unseen={len(result['only_unseen'])}")
            for case in result["only_unseen"][:3]:
                print("   only-unseen route:", case)
            for case in result["unseen_steps"][:3]:
                print("   stepped unseen:", case)
    print("TOTAL", dict(total))
