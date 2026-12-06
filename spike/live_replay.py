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
from pokellmon.monitor import RunMonitor  # noqa: E402
from pokellmon.navigation import Navigator  # noqa: E402
from pokellmon.output import parse_tool_call  # noqa: E402
from pokellmon.plan import CheckContext, Plan  # noqa: E402
from pokellmon.runner import Pacer, settle_after_warp  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon.world import WorldMemory  # noqa: E402
from pokellmon.tools import Tools  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
BATTLE = {"battle", "battle_menu", "battle_moves"}
NON_MODEL_POLICIES = {"", "scripted", "replay", "oracle", "exploding",
                      "random", "auto"}


def planner_strategy(row: dict) -> str:
    """The strategy text a planner proposed, even when its checks were rejected."""
    raw = row.get("planner_raw", "") or ""
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return ""
    if not isinstance(data, dict):
        return ""
    text = data.get("strategy", "")
    return text.strip() if isinstance(text, str) else ""


def replay_counters(rows: list[dict], index: int,
                    manifest: dict | None = None) -> dict:
    """Counters up to ``index`` from the recorded rows, not from the live run.

    A row is a model call when its policy is a model policy and it is not an
    AUTO text row; a planner call on the same row adds one more call. Scripted
    and oracle logs therefore report zero model calls, while the Qwen log
    reports its real calls, tokens and latency. ``prompt_tokens`` is the local
    estimate and is only a fallback when the server usage is absent.
    """
    manifest = manifest or {}
    window = rows[:index + 1]
    policy = manifest.get("policy") or (rows[0].get("policy") if rows else "")
    model_calls = tokens_in = tokens_out = 0
    latency = 0.0
    invalid = errors = battles = 0
    for row in window:
        row_policy = row.get("policy", policy)
        counted = row_policy not in NON_MODEL_POLICIES
        auto = bool(row.get("auto"))
        if row.get("call") == "invalid()":
            invalid += 1
        if str(row.get("result", "")).startswith("error:"):
            errors += 1
        for event in row.get("progress") or []:
            if event.get("type") == "battle_result" \
                    and event.get("result") == "won":
                battles += 1
        if counted and not auto:
            model_calls += 1
            tokens_in += int(row.get("tokens_in")
                             or row.get("prompt_tokens") or 0)
            tokens_out += int(row.get("tokens_out") or 0)
            latency += float(row.get("latency_ms") or 0)
        if counted and row.get("planner_called"):
            model_calls += 1
            tokens_in += int(row.get("planner_tokens_in")
                             or row.get("planner_tokens") or 0)
            tokens_out += int(row.get("planner_tokens_out") or 0)
            latency += float(row.get("planner_latency_ms") or 0)
    price_in = float(manifest.get("price_in_per_million") or 0)
    price_out = float(manifest.get("price_out_per_million") or 0)
    return {
        "model_calls": model_calls,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "rendered_prompts": sum(1 for row in window if not row.get("auto")),
        "rendered_prompt_tokens": sum(
            int(row.get("prompt_tokens") or 0) for row in window),
        "auto_steps": sum(1 for row in window if row.get("auto")),
        "errors": errors,
        "invalid_calls": invalid,
        "battles_won": battles,
        "latency_ms": latency,
        "avg_think_ms": (latency / model_calls) if model_calls else 0.0,
        "cost": (tokens_in / 1_000_000 * price_in
                 + tokens_out / 1_000_000 * price_out),
    }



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
        self.error = ""
        self.lock = threading.RLock()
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
        with self.lock:
            return {"steps": len(self.rows), "filters": self.filters,
                    "mode": "replay", "index": self.index,
                    "playing": self.playing, "error": self.error}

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

    def _execute(self, row: dict, animate_all: bool = True) -> None:
        # The runner renders the planner, thinks, then renders the executor
        # and thinks again, all before running the tool. Replay both idle
        # phases in the same order or the emulator state drifts from the log.
        # A seek steps the planner's think frames without pacing them; they
        # are several seconds of 1x play that a jump should not replay.
        planner_idle = int(row.get("planner_idle_frames", 0) or 0)
        if row.get("planner_called") and planner_idle:
            hook = self.emu.frame_hook
            if not animate_all:
                self.emu.frame_hook = None
            self.emu.step(planner_idle)
            if not animate_all:
                self.emu.frame_hook = hook
        idle = int(row.get("idle_frames", 0) or 0)
        if idle:
            self.emu.step(idle)
        call = parse_tool_call(row["call"])
        name = call.name
        before = read_state(self.emu)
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
        elif name in ("walk_to", "walk_to_map", "go_to", "talk_to",
                      "explore", "interact", "face"):
            getattr(self.nav, name)(*call.args)
        elif name in ("fight", "switch", "use_item", "run", "advance",
                      "choose", "close_menu", "target_blocked"):
            getattr(self.tools, name)(*call.args)
        after = read_state(self.emu)
        if (after["map_group"], after["map_num"]) != \
                (before["map_group"], before["map_num"]):
            # The runner settles a new map the same way.
            settle_after_warp(self.emu, self.manifest.get("warp_settle", ""))

    def _adopt_plan(self, row: dict) -> None:
        """Adopt the plan recorded with a successful planner call."""
        if not row.get("planner_called") or row.get("planner_rejected"):
            return
        data = row.get("planner_plan")
        if data:
            self.plan = Plan.from_dict(data)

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
        counters = replay_counters(self.rows, self.index, self.manifest)
        checkpoints = row.get("checkpoints") or observe_checkpoints(
            state, self.checkpoint_hit)
        obs = Observation.from_state(state, self.world, self.journal,
                                     self.index, plan_obj=self.plan)
        latest = self.journal.entries[-1] if self.journal.entries else None
        planner_called = bool(row.get("planner_called"))
        planner_trigger = row.get("planner_trigger", "")
        planner_reasons = list(row.get("planner_reasons") or [])
        planner_rejected = row.get("planner_rejected", "") or ""
        last_planner = next(
            (item for item in reversed(self.rows[:self.index + 1])
             if item.get("planner_called")), None)
        if (planner_called and planner_rejected) or (
                last_planner and last_planner.get("planner_rejected")):
            plan_note = "NO PLAN ADOPTED"
        elif (not self.plan.subgoals and not self.plan.steps
              and not self.plan.strategy.strip()):
            plan_note = "NO PLAN"
        else:
            plan_note = ""
        triggers = planner_reasons or (
            [planner_trigger] if planner_trigger else [])
        planner_history = []
        for item in self.rows[:self.index + 1]:
            if not item.get("planner_called"):
                continue
            planner_history.append({
                "step": item.get("step"),
                "trigger": item.get("planner_trigger", ""),
                "reasons": list(item.get("planner_reasons") or []),
                "rejected": item.get("planner_rejected", ""),
                "strategy": planner_strategy(item),
                "adopted": bool(item.get("planner_plan")
                                and not item.get("planner_rejected")),
            })
        return {
            "step": row["step"], "frame": row["frame"],
            "situation": row["situation"], "auto": row.get("auto", False),
            "map": row.get("map", state["map_name"]),
            "position": row.get("position", [state["x"], state["y"]]),
            "goal": self.plan.goal, "strategy": self.plan.strategy,
            "plan": [step.render("done" if step.done else
                                 ("now" if index == self.plan.step_index else ""))
                     for index, step in enumerate(self.plan.steps)],
            "current_step": self.plan.step_index, "subgoals": subgoals,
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
            "recent": recent, "triggers": triggers,
            "planner_called": planner_called,
            "planner_trigger": planner_trigger,
            "planner_reasons": planner_reasons,
            "planner_rejected": planner_rejected,
            "planner_strategy": planner_strategy(row),
            "planner_history": planner_history,
            "plan_note": plan_note, "playing": self.playing,
            "error": self.error,
            "idle_frames": row.get("idle_frames", 0),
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
            "monitor": self._monitor(row),
        }

    def _monitor(self, row: dict) -> dict:
        """The watcher's summary as it stood after this row."""
        monitor = RunMonitor()
        for earlier in self.rows:
            monitor.update(earlier)
            if earlier is row:
                break
        return monitor.snapshot()

    def seek(self, step: int, announce: bool = True) -> dict:
        # One replay at a time: the HTTP server is threaded and the play
        # thread shares the emulator, so concurrent seeks would interleave.
        with self.lock:
            return self._seek(step, announce)

    def _seek(self, step: int, announce: bool = True) -> dict:
        self.playing = False
        self.error = ""
        step = max(0, min(int(step), len(self.rows) - 1))
        self._load_start()
        # A seek is a state jump, not a viewing session: step the recorded
        # frames without the frame hook or the 60 fps pacer. Pushing every
        # frame here made a jump to step 50 take minutes and held the replay
        # lock, so +1/-1 appeared dead. PLAY still animates at 1x below.
        self.emu.frame_hook = None
        for index, row in enumerate(self.rows):
            state = read_state(self.emu)
            self.journal.add(state, index)
            self.world.update(state)
            self._execute(row, animate_all=False)
            self._adopt_plan(row)
            state = read_state(self.emu)
            self.world.update(state)
            self.journal.add(state, index)
            if index >= step:
                break
        self.index = step
        event = self._event(self.rows[step])
        if announce:
            self.live.push_frame(self.emu.frame_counter, self.emu.png_bytes())
            self.live.push_event(event)
            self.live.set_status(state="replay", index=step,
                                 thinking=False, playing=False, error="")
        return event

    def _play_loop(self) -> None:
        try:
            while True:
                with self.lock:
                    if not self.playing or self.index >= len(self.rows) - 1:
                        break
                    self.pacer = Pacer(60)
                    self.emu.frame_hook = self._hook
                    index = self.index + 1
                    row = self.rows[index]
                    self._execute(row)
                    self._adopt_plan(row)
                    self.index = index
                    self.live.push_event(self._event(row))
                    self.live.set_status(state="replay", index=index,
                                         playing=True, error="")
        except Exception as exc:  # a failed tool must not wedge the thread
            with self.lock:
                self.error = f"{type(exc).__name__}: {exc}"
                self.playing = False
        finally:
            with self.lock:
                self.playing = False
                self.emu.frame_hook = None
                self.live.set_status(state="replay", index=self.index,
                                     playing=False, error=self.error)

    def play(self, on: bool) -> dict:
        with self.lock:
            if on and not self.playing:
                if self.index >= len(self.rows) - 1:
                    self._seek(0)
                self.error = ""
                self.playing = True
                self.live.set_status(state="replay", index=self.index,
                                     playing=True, error="")
                self.thread = threading.Thread(target=self._play_loop,
                                               daemon=True)
                self.thread.start()
            elif not on:
                self.playing = False
                self.live.set_status(state="replay", index=self.index,
                                     playing=False, error=self.error)
            return {"playing": self.playing, "index": self.index,
                    "error": self.error}

    def step(self, delta: int) -> dict:
        with self.lock:
            if delta == 1 and self.index < len(self.rows) - 1:
                # Forward one step from the current state; a full reset and
                # replay would take seconds at a late step.
                self.playing = False
                index = self.index + 1
                row = self.rows[index]
                self.emu.frame_hook = None
                self._execute(row, animate_all=False)
                self._adopt_plan(row)
                state = read_state(self.emu)
                self.world.update(state)
                self.journal.add(state, index)
                self.index = index
                event = self._event(row)
                self.live.push_frame(self.emu.frame_counter,
                                     self.emu.png_bytes())
                self.live.push_event(event)
                self.live.set_status(state="replay", index=index,
                                     playing=False, error=self.error)
                return event
            return self._seek(self.index + delta)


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
    live.set_meta({"model": manifest.get("model"),
                   "policy": manifest.get("policy"),
                   "adapter_hash": manifest.get("adapter_hash"),
                   "seed": manifest.get("seed"),
                   "prompt_version": manifest.get("prompt_version"),
                   "game_clock": manifest.get("game_clock"),
                   "fps": manifest.get("fps")})
    control = ReplayControl(emu, rows, manifest, live)
    live.control = control
    print(f"REPLAY http://127.0.0.1:{live.port}/", flush=True)
    time.sleep(max(0.0, args.hold))
    live.close()


if __name__ == "__main__":
    main()
