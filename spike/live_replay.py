"""Replay a finished runner log in the live page.

The page's slider and step buttons call `ReplayControl`, which resets to the
run's start state and replays the recorded calls to the target step. Play runs
at 1x with the same frame hook, audio and pacing as a live run. The recorded
prompt and raw output come from the log; frames are regenerated from the game
state, never from a snapshot taken mid-run.

    .venv/bin/python spike/live_replay.py --port 8766 \
        --run states/runner_check/scenario.jsonl \
        --manifest states/runner_check/scenario_manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.checkpoints import observe_checkpoints  # noqa: E402
from pokellmon.journal import Journal  # noqa: E402
from pokellmon.observation import Observation  # noqa: E402
from pokellmon.emu import Emu  # noqa: E402
from pokellmon.liveview import LiveView  # noqa: E402
from pokellmon.navigation import Navigator  # noqa: E402
from pokellmon.output import parse_tool_call  # noqa: E402
from pokellmon.plan import CheckContext, Plan  # noqa: E402
from pokellmon.runner import Pacer  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon.world import WorldMemory  # noqa: E402
from pokellmon.tools import Tools  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
BATTLE = {"battle", "battle_menu", "battle_moves"}


class ReplayControl:
    def __init__(self, emu: Emu, rows: list[dict], manifest: dict,
                 live: LiveView) -> None:
        self.emu = emu
        self.rows = rows
        self.manifest = manifest
        self.live = live
        self.plan = (Plan.from_dict(manifest["initial_plan"])
                     if manifest.get("initial_plan") else Plan())
        self.nav = Navigator(emu)
        self.tools = Tools(emu)
        self.index = 0
        self.playing = False
        self.thread = None
        self.pacer = Pacer(60)
        self.world = WorldMemory()
        self.journal = Journal()
        self.checkpoint_hit: set[str] = set()
        self.emu.enable_audio(48000)
        self.filters = self._filters()
        self.seek(0)

    def _filters(self) -> dict:
        errors, battles, checkpoints = [], [], []
        previous = ""
        for index, row in enumerate(self.rows):
            result = row.get("result", "")
            if result.startswith("error:"):
                errors.append(index)
            if (row.get("situation") in BATTLE
                    or any(event.get("type") == "battle_result"
                           for event in row.get("progress", []))):
                battles.append(index)
            highest = (row.get("checkpoints") or {}).get("highest", "")
            if highest and highest != previous:
                checkpoints.append(index)
                previous = highest
        return {"errors": errors[:200], "battles": battles[:200],
                "checkpoints": checkpoints[:50]}

    def info(self) -> dict:
        return {"steps": len(self.rows), "filters": self.filters,
                "mode": "replay"}

    def _hook(self, frame: int) -> None:
        try:
            self.live.push_frame(frame, self.emu.png_bytes())
            pcm = self.emu.read_audio()
            if pcm:
                self.live.push_audio(frame, pcm, self.emu.audio_rate)
        except Exception:
            pass
        self.pacer.wait()

    def _load_start(self) -> None:
        self.emu.frame_hook = None
        self.emu.load_state_from(self.manifest["start_state"])
        self.index = 0
        self.checkpoint_hit = set()
        self.world = WorldMemory().update(read_state(self.emu))
        self.journal = Journal()

    def _execute(self, row: dict) -> None:
        call = parse_tool_call(row["call"])
        name = call.name
        if name == "wait":
            self.emu.step(int(call.args[0]))
        elif name == "hold_step":
            self.emu.hold(call.args[0])
            try:
                self.emu.step(int(call.args[1]))
            finally:
                self.emu.release(call.args[0])
        elif name == "press_a":
            self.emu.press("a")
            self.emu.step(90)
        elif name in ("walk_to", "walk_to_map", "interact", "face"):
            getattr(self.nav, name)(*call.args)
        elif name in ("fight", "switch", "use_item", "run", "advance",
                      "choose"):
            getattr(self.tools, name)(*call.args)
        idle = int(row.get("idle_frames", 0) or 0)
        if idle:
            self.emu.step(idle)

    def _event(self, row: dict) -> dict:
        state = read_state(self.emu)
        ctx = CheckContext(state, None, battles_won=0,
                           maps_at_plan=self.plan.maps_at_plan)
        self.plan.refresh(ctx)
        subgoals = [
            {"text": subgoal.text, "check": subgoal.check,
             "arg": subgoal.arg, "done": subgoal.done,
             "advisory": subgoal.advisory}
            for subgoal in self.plan.subgoals
        ]
        party = [{
            "name": mon["name"], "nickname": mon.get("nickname"),
            "level": mon["level"], "hp": mon["hp"], "max_hp": mon["max_hp"],
            "moves": [{"name": move["name"], "pp": move["pp"],
                       "max_pp": move["max_pp"]}
                      for move in mon.get("moves", [])],
        } for mon in state.get("party", [])]
        recent = [
            {"step": item["step"], "call": item.get("call", ""),
             "result": item.get("result", ""), "auto": item.get("auto", False)}
            for item in self.rows[max(0, self.index - 9):self.index + 1]
        ]
        counters = {
            "model_calls": 0, "tokens_in": 0, "tokens_out": 0,
            "rendered_prompts": sum(1 for item in self.rows[:self.index + 1]
                                    if not item.get("auto")),
            "rendered_prompt_tokens": sum(
                item.get("prompt_tokens", 0)
                for item in self.rows[:self.index + 1]),
            "auto_steps": sum(1 for item in self.rows[:self.index + 1]
                              if item.get("auto")),
            "errors": sum(1 for item in self.rows[:self.index + 1]
                          if item.get("result", "").startswith("error:")),
            "battles_won": 0, "latency_ms": 0, "cost": 0, "avg_think_ms": 0,
        }
        checkpoints = row.get("checkpoints") or observe_checkpoints(
            state, self.checkpoint_hit)
        obs = Observation.from_state(state, self.world, self.journal,
                                     self.index, plan_obj=self.plan)
        latest = self.journal.entries[-1] if self.journal.entries else None
        return {
            "step": row["step"], "frame": row["frame"],
            "situation": row["situation"], "auto": row.get("auto", False),
            "map": row.get("map", state["map_name"]),
            "position": row.get("position", [state["x"], state["y"]]),
            "goal": self.plan.goal, "strategy": self.plan.strategy,
            "plan": list(self.plan.steps), "subgoals": subgoals,
            "tools": list(obs.tools), "call": row["call"], "result": row["result"],
            "prompt": row.get("prompt", ""), "raw": row.get("raw", ""),
            "journal": list(obs.journal),
            "latest_text": ({"map": latest.map, "text": latest.text,
                             "source": latest.source, "step": latest.step}
                            if latest is not None else None),
            "world_grid": obs.local_map,
            "seen_percent": round(self.world.percent(state), 1),
            "party": party, "progress": row.get("progress", []),
            "counters": counters, "checkpoints": checkpoints,
            "recent": recent, "triggers": ["start"], "planner_called": False,
            "planner_trigger": "", "idle_frames": row.get("idle_frames", 0),
            "debug": {"map_group": state["map_group"],
                      "map_num": state["map_num"],
                      "frame": self.emu.frame_counter,
                      "exact_party": [{"name": mon["name"], "hp": mon["hp"],
                                       "max_hp": mon["max_hp"],
                                       "level": mon["level"]}
                                      for mon in state.get("party", [])],
                      "flags": state.get("flags", {}),
                      "badges": state.get("badges", [])},
            "meta": self.manifest,
            "prompt_version": self.manifest.get("prompt_version", ""),
            "run_seconds": round(row["frame"] / 60, 1),
        }

    def seek(self, step: int, announce: bool = True) -> dict:
        self.playing = False
        step = max(0, min(int(step), len(self.rows) - 1))
        self._load_start()
        for index, row in enumerate(self.rows):
            state = read_state(self.emu)
            self.journal.add(state, index)
            self.world.update(state)
            self._execute(row)
            state = read_state(self.emu)
            self.world.update(state)
            self.journal.add(state, index)
            if index >= step:
                break
        self.index = step
        event = self._event(self.rows[step])
        if announce:
            self.emu.frame_hook = self._hook
            self.live.push_frame(self.emu.frame_counter, self.emu.png_bytes())
            self.live.push_event(event)
            self.live.set_status(state="replay", index=step,
                                 thinking=False)
        return event

    def _play_loop(self) -> None:
        self.emu.frame_hook = self._hook
        while self.playing and self.index < len(self.rows) - 1:
            self.index += 1
            row = self.rows[self.index]
            self._execute(row)
            self.live.push_event(self._event(row))
            self.live.set_status(state="replay", index=self.index)
        self.playing = False
        self.emu.frame_hook = None

    def play(self, on: bool) -> dict:
        if on and not self.playing:
            self.playing = True
            self.thread = threading.Thread(target=self._play_loop, daemon=True)
            self.thread.start()
        elif not on:
            self.playing = False
        return {"playing": self.playing, "index": self.index}

    def step(self, delta: int) -> dict:
        return self.seek(self.index + delta)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--hold", type=float, default=180.0)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.run).read_text().splitlines()
            if line]
    manifest = json.loads(Path(args.manifest).read_text())
    live = LiveView(port=args.port).start()
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    control = ReplayControl(emu, rows, manifest, live)
    live.control = control
    print(f"REPLAY http://127.0.0.1:{live.port}/", flush=True)
    time.sleep(max(0.0, args.hold))
    live.close()


if __name__ == "__main__":
    main()
