"""H5 runner: loop, step log, manifest, memory save/load and replay support.

The loop follows harness-spec section 1. Policies supply every decision that
is not auto text. Runs are buttons-only: tools press buttons, and ``Emu`` is
used with ``strict=True``; the runner never writes memory, snapshots or
restores mid-run. Save/load exists for setup and checks only.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .checkpoints import observe_checkpoints
from .journal import Journal
from .maps import MAPS
from .navigation import Navigator
from .observation import Observation, estimate_tokens
from .plan import CheckContext, Plan, Subgoal
from .policy import Policy
from .progress import progress_events
from .prompts import PROMPT_VERSION, TOOL_SETS
from .state import read_state
from .tools import Tools
from .triggers import (StallGuard, Trigger, action_signature, choose_primary,
                       failed_twice, progress_triggers, stall_trigger,
                       subgoal_triggers, target_key, whiteout_from_call,
                       whiteout_trigger)
from .world import WorldMemory

ROOT = Path(__file__).resolve().parents[2]
AUTO_SITUATIONS = {"dialogue", "battle"}
MODEL_TOOLS = {"walk_to", "walk_to_map", "go_to", "talk_to", "explore",
               "interact", "fight", "switch", "use_item", "run", "choose",
               "close_menu"}
RAW_ACTIONS = {"wait", "hold_step", "press_a"}


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git_commit() -> str:
    try:
        proc = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              cwd=ROOT, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=10)
        return proc.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


@dataclass
class RunConfig:
    max_model_calls: int = 500
    max_tokens: int = 200_000
    max_steps: int | None = None
    auto: bool = True
    store_prompts: bool = True
    seed: int = 0
    model: str = "scripted"
    adapter_hash: str | None = None
    policy_name: str = "scripted"
    sampling: dict = field(default_factory=lambda: {
        "temperature": 0.0, "top_p": 1.0, "max_new_tokens": 256})
    real_time: bool = False
    fps: int = 60
    game_clock: str = "run"
    # Safety cap for a run; D11 has no formal budget yet.
    max_seconds: float | None = None
    endpoint: str = ""
    price_in_per_million: float = 0.0
    price_out_per_million: float = 0.0


@dataclass
class RunCounters:
    model_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    rendered_prompts: int = 0
    rendered_prompt_tokens: int = 0
    auto_steps: int = 0
    errors: int = 0
    battles_won: int = 0
    latency_ms: float = 0.0
    replans: int = 0
    stall_replans: int = 0
    whiteouts: int = 0


class Pacer:
    """Wall-clock pacing that never changes how many frames are stepped."""

    def __init__(self, fps: int = 60) -> None:
        self.fps = fps
        self.start = time.perf_counter()
        self.frames = 0
        self.late = 0

    def wait(self) -> None:
        self.frames += 1
        target = self.start + self.frames / self.fps
        now = time.perf_counter()
        if target > now:
            time.sleep(target - now)
        else:
            self.late += 1


class Runner:
    def __init__(self, emu, policy: Policy, config: RunConfig | None = None,
                 log_path: str | Path | None = None,
                 manifest_path: str | Path | None = None,
                 events_path: str | Path | None = None,
                 initial_plan: Plan | None = None,
                 live=None, frame_hook=None) -> None:
        self.emu = emu
        self.policy = policy
        self.config = config or RunConfig(policy_name=policy.name)
        self.tools = Tools(emu)
        self.world = WorldMemory()
        self.nav = Navigator(emu, self.world,
                             enforce_seen=policy.is_model)
        self.journal = Journal()
        self.initial_plan = (Plan.from_dict(initial_plan.to_dict())
                             if initial_plan is not None else None)
        self.plan = (Plan.from_dict(initial_plan.to_dict())
                     if initial_plan is not None else None)
        self.history: list[str] = []
        self.failures: dict[str, list[str]] = {}
        self.talked_to: set[str] = set()
        self.counters = RunCounters()
        self.step = 0
        self.model_calls_needed = 0
        self.ready = False
        self.stop_reason = ""
        self.rows: list[dict] = []
        self.log_path = Path(log_path) if log_path else None
        self.manifest_path = Path(manifest_path) if manifest_path else None
        self.events_path = Path(events_path) if events_path else None
        self.start_state: str | None = None
        self.start_state_sha = ""
        self.start_ram_hash = ""
        self.memory_sha = ""
        self.resumed_from: str | None = None
        self.harness_commit = _git_commit()
        self.pending_planner: dict | None = None
        self._log_file = None
        self._events_file = None
        self.live = live
        self.extra_frame_hook = frame_hook
        self.pacer = Pacer(self.config.fps)
        self.checkpoint_hit: set[str] = set()
        self.recent_calls: list[dict] = []
        self.triggers: list[str] = []
        self.last_planner_trigger = ""
        self.pending_triggers: list[Trigger] = []
        self.pending_trigger_step: int | None = None
        self.decision_history: list[dict] = []
        self.attempts: list[dict] = []
        self.stall_guard = StallGuard()
        self.stalled = False
        self.replans = 0
        self.whiteouts = 0
        self.planner_suppressed = ""
        self.new_tiles = 0

    # -- setup ------------------------------------------------------------

    def load_start(self, name: str) -> None:
        """Load a named state and apply the idle-frame seed (setup only)."""
        self.emu.load_state(name)
        if self.config.seed:
            self.emu.step(self.config.seed)
        self.start_state = str(self.emu.states_dir / f"{name}.state")
        self.start_state_sha = _sha256(self.start_state)
        self.start_ram_hash = self.emu.ram_hash()
        self._reset_memory()
        state = read_state(self.emu)
        self.world.update(state)
        self.checkpoint_hit = set()
        observe_checkpoints(state, self.checkpoint_hit)
        if self.plan is not None and not self.plan.maps_at_plan:
            self.plan.maps_at_plan = {
                MAPS[key]["name"] for key in self.world.visited if key in MAPS}
        if self.plan is not None:
            # Keep a start snapshot so the manifest records the plan as it was
            # adopted, not its statuses after the run.
            self.initial_plan = Plan.from_dict(self.plan.to_dict())
        self.ready = True

    def load_memory(self, stem: str | Path) -> dict:
        """Load a saved game state plus harness memory (setup only)."""
        stem = Path(stem)
        state_path = stem.with_suffix(".state")
        memory_path = stem.with_suffix(".json")
        data = json.loads(memory_path.read_text())
        self.emu.load_state_from(state_path)
        self.world = WorldMemory.from_dict(data["world"])
        self.nav.world = self.world
        self.journal = Journal.from_dict(data["journal"])
        self.plan = Plan.from_dict(data["plan"]) if data.get("plan") else None
        self.initial_plan = (Plan.from_dict(data["plan"])
                             if data.get("plan") else None)
        self.failures = {key: list(value)
                         for key, value in data.get("failures", {}).items()}
        self.talked_to = set(data.get("talked_to", []))
        self.history = list(data.get("recent", []))
        self.counters = RunCounters(**data.get("counters", {}))
        self.step = int(data.get("step", 0))
        self.checkpoint_hit = set(data.get("checkpoints", []))
        self.recent_calls = list(data.get("recent_calls", []))
        self.triggers = list(data.get("triggers", []))
        self.last_planner_trigger = data.get("last_planner_trigger", "")
        trigger_state = data.get("trigger_state", {})
        self.decision_history = list(trigger_state.get("decision_history", []))
        self.attempts = list(trigger_state.get("attempts", []))
        self.stall_guard.stall_replans = int(
            trigger_state.get("stall_replans", self.counters.stall_replans))
        self.stall_guard.progress_since_stall = bool(
            trigger_state.get("progress_since_stall", True))
        self.stall_guard.stalled = bool(
            trigger_state.get("stalled", self.stall_guard.stall_replans >= 2))
        self.stalled = self.stall_guard.stalled
        self.replans = int(trigger_state.get("replans", self.counters.replans))
        self.whiteouts = int(trigger_state.get("whiteouts", self.counters.whiteouts))
        self.pending_triggers = [
            Trigger(item["kind"], item["reason"], item["planner_value"],
                    item.get("detail", {}))
            for item in trigger_state.get("pending_triggers", [])]
        self.pending_trigger_step = trigger_state.get("pending_trigger_step")
        cursor = data.get("policy_cursor")
        if cursor is not None and hasattr(self.policy, "cursor"):
            self.policy.cursor = int(cursor)
        self.start_state = str(state_path)
        self.start_state_sha = _sha256(state_path)
        self.start_ram_hash = self.emu.ram_hash()
        self.memory_sha = _sha256(memory_path)
        self.resumed_from = str(stem)
        self.ready = True
        return data

    def save_memory(self, stem: str | Path) -> dict:
        """Save the game state plus harness memory. Setup only, never mid-run."""
        stem = Path(stem)
        state_path = self.emu.save_state_to(stem.with_suffix(".state"))
        data = {
            "format": "pokellmon-run-memory-v1",
            "prompt_version": PROMPT_VERSION,
            "step": self.step,
            "frame": self.emu.frame_counter,
            "counters": asdict(self.counters),
            "policy_cursor": getattr(self.policy, "cursor", None),
            "recent": list(self.history[-6:]),
            "failures": self.failures,
            "talked_to": sorted(self.talked_to),
            "world": self.world.to_dict(),
            "journal": self.journal.to_dict(),
            "plan": self.plan.to_dict() if self.plan is not None else None,
            "checkpoints": sorted(self.checkpoint_hit),
            "recent_calls": list(self.recent_calls),
            "triggers": list(self.triggers),
            "last_planner_trigger": self.last_planner_trigger,
            "trigger_state": {
                "decision_history": list(self.decision_history),
                "attempts": list(self.attempts),
                "stall_replans": self.stall_guard.stall_replans,
                "progress_since_stall": self.stall_guard.progress_since_stall,
                "stalled": self.stall_guard.stalled,
                "replans": self.replans,
                "whiteouts": self.whiteouts,
                "pending_triggers": [
                    {"kind": trigger.kind, "reason": trigger.reason,
                     "planner_value": trigger.planner_value,
                     "detail": trigger.detail}
                    for trigger in self.pending_triggers],
                "pending_trigger_step": self.pending_trigger_step,
            },
        }
        memory_path = stem.with_suffix(".json")
        memory_path.write_text(json.dumps(data, indent=2, sort_keys=True))
        return {"state": str(state_path), "memory": str(memory_path),
                "memory_sha256": _sha256(memory_path)}

    def _reset_memory(self) -> None:
        self.journal = Journal()
        self.history = []
        self.failures = {}
        self.talked_to = set()
        self.counters = RunCounters()
        self.step = 0
        self.model_calls_needed = 0
        self.stop_reason = ""
        self.rows = []
        self.pending_planner = None
        self.plan = self.initial_plan
        self.checkpoint_hit = set()
        self.recent_calls = []
        self.triggers = []
        self.last_planner_trigger = ""
        self.decision_history = []
        self.attempts = []
        self.stall_guard = StallGuard()
        self.stalled = False
        self.replans = 0
        self.whiteouts = 0
        self.pending_triggers = []
        self.pending_trigger_step = None
        self.planner_suppressed = ""
        self.new_tiles = 0

    # -- loop -------------------------------------------------------------

    def run(self) -> dict:
        if not self.ready:
            raise RuntimeError("load_start or load_memory before run")
        if self.live is not None:
            self.config.real_time = True
            self.emu.enable_audio(48000)
            self.emu.frame_hook = self._live_frame
            self.pacer = Pacer(self.config.fps)
            self.live.set_meta({
                "model": self.config.model,
                "policy": self.config.policy_name,
                "adapter_hash": self.config.adapter_hash,
                "seed": self.config.seed,
                "prompt_version": PROMPT_VERSION,
                "game_clock": self.config.game_clock,
                "fps": self.config.fps,
            })
            self.live.set_status(state="running")
        else:
            self.emu.frame_hook = self.extra_frame_hook
        self.run_started = time.time()
        self._open_outputs()
        self._write_manifest()
        try:
            while not self._should_stop():
                self._step_once()
        except StopIteration:
            self.stop_reason = self.stop_reason or "policy exhausted"
        except Exception as exc:  # keep the evidence and stop cleanly
            self.stop_reason = f"runner error: {exc}"
            raise
        finally:
            self.emu.frame_hook = None
            self._write_manifest(final=True)
            self._close_outputs()
            if self.live is not None:
                self.live.set_status(state="finished",
                                     summary=self.summary())
        return self.summary()

    def _should_stop(self) -> bool:
        if self.config.max_steps is not None and self.step >= self.config.max_steps:
            self.stop_reason = "max steps"
            return True
        if self.config.max_seconds is not None \
                and time.time() - self.run_started >= self.config.max_seconds:
            self.stop_reason = "safety wall clock"
            return True
        if self.counters.model_calls >= self.config.max_model_calls:
            self.stop_reason = "budget: model calls"
            return True
        if self.counters.tokens_in + self.counters.tokens_out >= self.config.max_tokens:
            self.stop_reason = "budget: tokens"
            return True
        return False

    def _budget_left(self) -> bool:
        if self.counters.model_calls >= self.config.max_model_calls:
            self.stop_reason = "budget: model calls"
            return False
        if self.counters.tokens_in + self.counters.tokens_out >= self.config.max_tokens:
            self.stop_reason = "budget: tokens"
            return False
        return True

    # -- live view and model clock ---------------------------------------

    def _live_frame(self, frame: int) -> None:
        """Read-only per-frame hook: encode the screen and drain audio."""
        if self.live is None:
            return
        try:
            self.live.push_frame(frame, self.emu.png_bytes())
            pcm = self.emu.read_audio()
            if pcm:
                self.live.push_audio(frame, pcm, self.emu.audio_rate)
        except Exception:
            self.live.stats["frame_errors"] = \
                self.live.stats.get("frame_errors", 0) + 1
        if self.config.real_time:
            self.pacer.wait()
            self.live.stats["late_frames"] = self.pacer.late

    def _policy_call(self, fn, obs):
        """Call a policy; with the run clock, step frames while it thinks."""
        if not self.policy.is_model:
            return fn(obs), 0
        if self.config.game_clock == "pause":
            if self.live is not None:
                self.live.set_thinking(True)
            try:
                return fn(obs), 0
            finally:
                if self.live is not None:
                    self.live.set_thinking(False)
        if self.live is not None:
            self.live.set_thinking(True)
        result = {"value": None, "error": None}

        def worker():
            try:
                result["value"] = fn(obs)
            except BaseException as exc:  # propagate on the runner thread
                result["error"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        clock = Pacer(self.config.fps)
        frames = 0
        while thread.is_alive():
            self.emu.step(1)
            clock.wait()
            frames += 1
        thread.join()
        if self.live is not None:
            self.live.set_thinking(False)
        if result["error"] is not None:
            raise result["error"]
        return result["value"], frames

    def _step_once(self) -> None:
        step = self.step
        before = read_state(self.emu)
        frame = self.emu.frame_counter
        visited_before = set(self.world.visited)
        entry = self.journal.add(before, step)
        new_entries = [{"map": entry.map, "text": entry.text}] if entry else []
        seen_before = sum(len(tiles) for tiles in self.world.seen.values())
        self.world.update(before, step)
        self.new_tiles = (sum(len(tiles) for tiles in self.world.seen.values())
                          - seen_before)
        situation = before["situation"]

        planner_called = False
        planner_idle = 0
        planner_trigger = ""
        planner_reasons: list[str] = []
        planner_trigger_step = None
        if self.plan is None and not self.pending_triggers:
            self.pending_triggers = [Trigger("start", "start", "start")]
            self.pending_trigger_step = step
        if self.pending_triggers:
            pending = self.pending_triggers
            self.pending_triggers = []
            planner_trigger_step = self.pending_trigger_step
            self.pending_trigger_step = None
            primary = choose_primary(pending)
            planner_trigger = primary.planner_value
            planner_reasons = [trigger.reason for trigger in pending]
            if self._budget_left():
                planner_called, planner_idle = self._replan_step(
                    step, before, primary, planner_reasons, planner_trigger_step)
            else:
                self.planner_suppressed = "budget"

        obs = self._observation(before)
        rendered = obs.render()
        peek = self.policy.peek()

        if self.config.auto and situation in AUTO_SITUATIONS \
                and peek in (None, "advance", "press_a"):
            call = self.policy.act(obs) if peek is not None else None
            rendered_call = call.render() if call is not None else "advance()"
            started = time.perf_counter()
            result = self.tools.advance()
            latency = time.perf_counter() - started
            after = read_state(self.emu)
            progress = progress_events(
                before, after, new_entries=new_entries,
                visited_before=visited_before,
                visited_after=set(self.world.visited))
            newly = self._refresh_plan(after)
            progress += self._subgoal_progress(newly)
            self._detect_triggers(step, before, after, progress, newly,
                                  None, None, True)
            self.counters.auto_steps += 1
            self._record(step, frame, situation, True, rendered_call, result,
                         latency, 0, None, None, progress,
                         planner_called=planner_called, idle_frames=0,
                         planner_idle_frames=planner_idle,
                         planner_trigger=planner_trigger,
                         planner_reasons=planner_reasons,
                         planner_trigger_step=planner_trigger_step)
            self.step += 1
            return

        if not self._budget_left():
            raise StopIteration
        started = time.perf_counter()
        call, idle_frames = self._policy_call(self.policy.act, obs)
        latency = time.perf_counter() - started
        self.counters.latency_ms += latency * 1000
        if call is None:
            self.stop_reason = "policy returned no call"
            raise StopIteration
        replay_idle = int(getattr(self.policy, "next_idle_frames", 0) or 0)
        if not self.policy.is_model and replay_idle:
            self.emu.step(replay_idle)
            idle_frames = replay_idle
        tokens_out = int(getattr(self.policy, "last_tokens_out", 0) or 0)
        tokens_in = int(getattr(self.policy, "last_tokens_in", 0) or 0)
        if not tokens_in:
            tokens_in = rendered.total_tokens
        if self.policy.is_model:
            self.counters.model_calls += 1
            self.counters.tokens_in += tokens_in
            self.counters.tokens_out += tokens_out
        self.counters.rendered_prompts += 1
        self.counters.rendered_prompt_tokens += rendered.total_tokens
        if call.name in MODEL_TOOLS:
            self.model_calls_needed += 1
        rejected = (getattr(self.policy, "rejected", "")
                    if self.policy.is_model else "")
        result = rejected or self._execute(call, situation)
        after = read_state(self.emu)
        self.history.append(f"{call.render()} -> {result}")
        self.history = self.history[-6:]
        if result.startswith("error:"):
            self.counters.errors += 1
            failed = self.failures.setdefault(before["map_name"], [])
            if call.render() not in failed:
                failed.append(call.render())
        progress = progress_events(
            before, after, new_entries=new_entries,
            visited_before=visited_before, visited_after=set(self.world.visited))
        newly = self._refresh_plan(after)
        progress += self._subgoal_progress(newly)
        for event in progress:
            if event["type"] == "battle_result" and event["result"] == "won":
                self.counters.battles_won += 1
        self._detect_triggers(step, before, after, progress, newly,
                              call, result, False)
        raw = getattr(self.policy, "last_raw", "") or call.render()
        self._record(step, frame, situation, False, call.render(), result,
                     latency, tokens_out, rendered, raw, progress,
                     planner_called=planner_called, idle_frames=idle_frames,
                     planner_idle_frames=planner_idle,
                     planner_trigger=planner_trigger,
                     planner_reasons=planner_reasons,
                     planner_trigger_step=planner_trigger_step,
                     tokens_in=tokens_in)
        self.step += 1

    def _replan_step(self, step: int, state: dict, primary: Trigger,
                     reasons: list[str], trigger_step: int | None):
        """Call the planner once for the current state; return (called, idle)."""
        planner_obs = self._observation(state)
        rendered = planner_obs.render_planner(primary.planner_value)
        self.policy.planner_prompt = rendered.text
        self.policy.planner_trigger = primary.planner_value
        started = time.perf_counter()
        plan, idle = self._policy_call(self.policy.plan, planner_obs)
        latency = time.perf_counter() - started
        self.policy.planner_trigger = ""
        self.counters.latency_ms += latency * 1000
        if plan is None:
            return False, 0
        plan = Plan.from_dict(plan.to_dict())
        plan.maps_at_plan = {
            MAPS[key]["name"] for key in self.world.visited if key in MAPS}
        plan.refresh(CheckContext(state, self.world, talked_to=self.talked_to,
                                  battles_won=self.counters.battles_won,
                                  maps_at_plan=plan.maps_at_plan))
        self.plan = plan
        tokens_out = int(getattr(self.policy, "last_tokens_out", 0) or 0)
        tokens_in = int(getattr(self.policy, "last_tokens_in", 0) or 0)
        if not tokens_in:
            tokens_in = rendered.total_tokens
        if self.policy.is_model:
            self.counters.model_calls += 1
            self.counters.tokens_in += tokens_in
            self.counters.tokens_out += tokens_out
        self.counters.rendered_prompts += 1
        self.counters.rendered_prompt_tokens += rendered.total_tokens
        self.model_calls_needed += 1
        self.replans += 1
        self.counters.replans += 1
        self.pending_planner = {
            "prompt": rendered.text,
            "tokens": rendered.total_tokens,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "latency_ms": round(latency * 1000, 3),
            "raw": getattr(self.policy, "last_raw", "")
                       or self.plan.to_dict().__repr__(),
            "rejected": getattr(self.policy, "rejected", ""),
            "repaired": bool(getattr(self.policy, "last_repaired", False)),
            "plan": self.plan.to_dict(),
            "trigger": primary.planner_value,
            "reasons": reasons,
            "trigger_step": trigger_step,
        }
        self.last_planner_trigger = primary.planner_value
        self.triggers.extend(reasons)
        self.triggers = self.triggers[-20:]
        if primary.planner_value == "start":
            self.initial_plan = Plan.from_dict(self.plan.to_dict())
            self._write_manifest()
        self.attempts = []
        if primary.planner_value == "stall":
            self.decision_history = []
        return True, idle

    def _subgoal_progress(self, newly: list[Subgoal]) -> list[dict]:
        return [{"type": "subgoal_done", "text": subgoal.text,
                 "check": subgoal.check} for subgoal in newly]

    def _detect_triggers(self, step: int, before: dict, after: dict,
                         progress: list[dict], newly: list[Subgoal],
                         call, result: str | None, auto: bool) -> None:
        triggers: list[Trigger] = []
        if not auto and call is not None and call.name in MODEL_TOOLS:
            signature = action_signature(before)
            decision = {"step": step, "signature": signature,
                        "target": target_key(call, before),
                        "result": result or ""}
            self.decision_history.append(decision)
            self.decision_history = self.decision_history[-12:]
            self.attempts.append(decision)
            self.attempts = self.attempts[-2:]
            previous = self.attempts[-2] if len(self.attempts) > 1 else None
            failed = failed_twice(previous, decision)
            if failed:
                triggers.append(failed)
            stall = stall_trigger(self.decision_history, step)
            if stall:
                triggers.append(stall)

        whiteout = whiteout_trigger(progress)
        if whiteout is None and not auto and call is not None \
                and whiteout_from_call(before, after, call):
            whiteout = Trigger("whiteout", f"whiteout: {after['map_name']}",
                               "whiteout", {"map": after["map_name"]})
        if whiteout:
            triggers.append(whiteout)
            self.whiteouts += 1
            self.counters.whiteouts += 1
        triggers += subgoal_triggers(newly)
        progress_events_found = progress_triggers(progress, after)
        triggers += progress_events_found

        if newly or progress_events_found or whiteout:
            self.stall_guard.on_progress()
        stall = next((trigger for trigger in triggers
                      if trigger.kind == "stall"), None)
        if stall is not None:
            if self.stall_guard.stalled:
                triggers.remove(stall)
            else:
                if self.stall_guard.on_stall():
                    self.stalled = True
                self.counters.stall_replans = self.stall_guard.stall_replans
                self.decision_history = []
                self.attempts = []
        if triggers:
            self.pending_triggers = triggers
            self.pending_trigger_step = step

    def _refresh_plan(self, state: dict) -> list[Subgoal]:
        if self.plan is None:
            return []
        ctx = CheckContext(state, self.world, talked_to=self.talked_to,
                           battles_won=self.counters.battles_won,
                           maps_at_plan=self.plan.maps_at_plan)
        return self.plan.refresh(ctx)

    def _progress_line(self, state: dict) -> str:
        key = (state["map_group"], state["map_num"])
        first = self.world.first_visit.get(key, self.step)
        badges = sum(1 for flag in state["badges"] if flag)
        return (f"Progress: first visit {state['map_name']} (step {first}) · "
                f"maps visited {len(self.world.visited)} · "
                f"new tiles this step {self.new_tiles} · badges {badges}")

    def _observation(self, state: dict) -> Observation:
        return Observation.from_state(
            state, self.world, self.journal, self.step,
            recent=list(self.history), failures=self.failures,
            plan_obj=self.plan, progress=self._progress_line(state))

    def _execute(self, call, situation: str) -> str:
        try:
            if call.name == "wait":
                frames = int(call.args[0])
                self.emu.step(frames)
                return f"ok: waited {frames} frames"
            if call.name == "hold_step":
                direction, frames = call.args[0], int(call.args[1])
                self.emu.hold(direction)
                try:
                    self.emu.step(frames)
                finally:
                    self.emu.release(direction)
                return f"ok: held {direction} for {frames} frames"
            if call.name == "press_a":
                self.emu.press("a")
                self.emu.step(90)
                return "ok: pressed A"
            if call.name in ("walk_to", "walk_to_map", "go_to", "talk_to",
                             "explore", "interact", "face"):
                return getattr(self.nav, call.name)(*call.args)
            if call.name in ("fight", "switch", "use_item", "run", "advance",
                             "choose", "close_menu"):
                return getattr(self.tools, call.name)(*call.args)
            return f"error: unknown tool {call.name}"
        except Exception as exc:  # a tool bug must not lose the log
            return f"error: runner exception: {exc}"

    # -- log, manifest and events ----------------------------------------

    def _plan_hash(self) -> str:
        if self.plan is None:
            return ""
        return _digest(json.dumps(self.plan.to_dict(), sort_keys=True))

    def _record(self, step: int, frame: int, situation: str, auto: bool,
                call: str, result: str, latency: float, tokens_out: int,
                rendered, raw, progress: list[dict], planner_called: bool,
                idle_frames: int = 0, planner_idle_frames: int = 0,
                planner_trigger: str = "",
                planner_reasons: list[str] | None = None,
                planner_trigger_step: int | None = None,
                tokens_in: int = 0) -> None:
        plan_hash = self._plan_hash()
        prompt = rendered.text if rendered is not None else ""
        state = read_state(self.emu)
        checkpoints = observe_checkpoints(state, self.checkpoint_hit)
        row = {
            "step": step,
            "frame": frame,
            "situation": situation,
            "auto": auto,
            "policy": self.config.policy_name,
            "prompt_version": PROMPT_VERSION,
            "prompt_tokens": rendered.total_tokens if rendered is not None else 0,
            "tokens_in": tokens_in,
            "obs_hash": _digest(prompt) if prompt else "",
            "call": call,
            "result": result,
            "latency_ms": round(latency * 1000, 3),
            "tokens_out": tokens_out,
            "planner_called": planner_called,
            "planner_trigger": planner_trigger,
            "planner_reasons": planner_reasons or [],
            "planner_trigger_step": planner_trigger_step,
            "stalled": self.stalled,
            "planner_suppressed": self.planner_suppressed,
            "oracle_rule": getattr(self.policy, "last_rule", ""),
            "oracle_fields": list(getattr(self.policy, "last_fields", ())),
            "oracle_scripted": bool(getattr(self.policy, "last_scripted", False)),
            "oracle_no_cue": bool(getattr(self.policy, "last_no_cue", False)),
            "plan_hash": plan_hash,
            "map": state["map_name"],
            "position": [state["x"], state["y"]],
            "idle_frames": idle_frames,
            "checkpoints": checkpoints,
            "progress": progress,
        }
        if self.config.store_prompts and prompt:
            row["prompt"] = prompt
        if raw:
            row["raw"] = raw
        if planner_called and self.pending_planner is not None:
            row["planner_prompt"] = self.pending_planner["prompt"]
            row["planner_tokens"] = self.pending_planner["tokens"]
            row["planner_tokens_in"] = self.pending_planner.get("tokens_in", 0)
            row["planner_tokens_out"] = self.pending_planner.get("tokens_out", 0)
            row["planner_latency_ms"] = self.pending_planner["latency_ms"]
            row["planner_raw"] = self.pending_planner["raw"]
            row["planner_rejected"] = self.pending_planner.get("rejected", "")
            row["planner_repaired"] = self.pending_planner.get("repaired", False)
            row["planner_idle_frames"] = planner_idle_frames
            row["planner_plan"] = self.pending_planner.get("plan")
        self.recent_calls.append({"step": step, "call": call,
                                  "result": result, "auto": auto})
        self.recent_calls = self.recent_calls[-10:]
        self.rows.append(row)
        if self._log_file is not None:
            self._log_file.write(json.dumps(row) + "\n")
            self._log_file.flush()
        if self._events_file is not None:
            self._events_file.write(json.dumps(
                self._event(row, rendered, raw)) + "\n")
            self._events_file.flush()
        if self.live is not None:
            self.live.push_event(self._event(row, rendered, raw))
        self.pending_planner = None
        self.planner_suppressed = ""

    def _meta(self) -> dict:
        return {
            "model": self.config.model,
            "policy": self.config.policy_name,
            "adapter_hash": self.config.adapter_hash,
            "seed": self.config.seed,
            "prompt_version": PROMPT_VERSION,
            "game_clock": self.config.game_clock,
            "fps": self.config.fps,
        }

    def _event(self, row: dict, rendered, raw) -> dict:
        state = read_state(self.emu)
        obs = self._observation(state)
        subgoals = []
        if self.plan is not None:
            subgoals = [
                {"text": subgoal.text, "check": subgoal.check,
                 "arg": subgoal.arg, "done": subgoal.done,
                 "advisory": subgoal.advisory}
                for subgoal in self.plan.subgoals
            ]
        party = []
        for mon in state.get("party", []):
            party.append({
                "name": mon.get("name"),
                "nickname": mon.get("nickname"),
                "level": mon["level"],
                "hp": mon["hp"],
                "max_hp": mon["max_hp"],
                "status": mon.get("status"),
                "moves": [{"name": move["name"], "pp": move["pp"],
                           "max_pp": move["max_pp"]}
                          for move in mon.get("moves", [])],
            })
        battle = state.get("battle") or {}
        enemy = battle.get("enemy")
        latest = self.journal.entries[-1] if self.journal.entries else None
        counters = asdict(self.counters)
        counters["cost"] = (
            self.counters.tokens_in / 1_000_000
            * self.config.price_in_per_million
            + self.counters.tokens_out / 1_000_000
            * self.config.price_out_per_million)
        counters["avg_think_ms"] = (
            self.counters.latency_ms / self.counters.model_calls
            if self.counters.model_calls else 0)
        debug = {
            "map_group": state["map_group"],
            "map_num": state["map_num"],
            "frame": state["frame"] if "frame" in state else self.emu.frame_counter,
            "exact_party": [{"name": mon["name"], "hp": mon["hp"],
                             "max_hp": mon["max_hp"], "level": mon["level"]}
                            for mon in state.get("party", [])],
            "enemy": enemy,
            "flags": state.get("flags", {}),
            "badges": state.get("badges", []),
        }
        return {
            "step": row["step"], "frame": row["frame"],
            "situation": row["situation"], "auto": row["auto"],
            "map": row.get("map", state["map_name"]),
            "position": row.get("position", [state["x"], state["y"]]),
            "goal": self.plan.goal if self.plan else "",
            "strategy": self.plan.strategy if self.plan else "",
            "plan": list(self.plan.steps) if self.plan else [],
            "subgoals": subgoals,
            "tools": list(obs.tools),
            "call": row["call"], "result": row["result"],
            "prompt": row.get("prompt", ""),
            "raw": raw or "",
            "journal": list(obs.journal),
            "latest_text": ({"map": latest.map, "text": latest.text,
                             "source": latest.source, "step": latest.step}
                            if latest is not None else None),
            "world_grid": obs.local_map,
            "seen_percent": round(self.world.percent(state), 1),
            "party": party,
            "progress": row["progress"],
            "counters": counters,
            "checkpoints": row.get("checkpoints")
                          or observe_checkpoints(state, self.checkpoint_hit),
            "recent": list(self.recent_calls[-10:]),
            "triggers": list(self.triggers[-6:]),
            "planner_called": row["planner_called"],
            "planner_trigger": row.get("planner_trigger", ""),
            "planner_reasons": row.get("planner_reasons", []),
            "planner_trigger_step": row.get("planner_trigger_step"),
            "stalled": row.get("stalled", False),
            "oracle_rule": row.get("oracle_rule", ""),
            "oracle_fields": row.get("oracle_fields", []),
            "oracle_scripted": row.get("oracle_scripted", False),
            "oracle_no_cue": row.get("oracle_no_cue", False),
            "replans": self.counters.replans,
            "stall_replans": self.counters.stall_replans,
            "whiteouts": self.counters.whiteouts,
            "idle_frames": row.get("idle_frames", 0),
            "debug": debug,
            "meta": self._meta(),
            "prompt_version": row["prompt_version"],
            "run_seconds": round(time.time() - getattr(self, "run_started",
                                                       time.time()), 1),
        }

    def _manifest(self, final: bool = False) -> dict:
        data = {
            "policy": self.config.policy_name,
            "start_state": self.start_state,
            "start_state_sha256": self.start_state_sha,
            "start_ram_hash": self.start_ram_hash,
            "harness_commit": self.harness_commit,
            "prompt_version": PROMPT_VERSION,
            "tools": {label: list(names) for label, names in TOOL_SETS.items()},
            "model": self.config.model,
            "adapter_hash": self.config.adapter_hash,
            "seed": self.config.seed,
            "sampling": self.config.sampling,
            "budget": {"max_model_calls": self.config.max_model_calls,
                       "max_tokens": self.config.max_tokens,
                       "max_steps": self.config.max_steps,
                       "max_seconds": self.config.max_seconds},
            "endpoint": self.config.endpoint,
            "initial_plan": (self.initial_plan.to_dict()
                             if self.initial_plan is not None else None),
            "resumed_from": self.resumed_from,
            "memory_sha256": self.memory_sha,
            "auto": self.config.auto,
            "live": self.live is not None,
            "game_clock": self.config.game_clock,
            "fps": self.config.fps,
            "real_time": self.config.real_time,
            "price_in_per_million": self.config.price_in_per_million,
            "price_out_per_million": self.config.price_out_per_million,
        }
        if final:
            data["summary"] = self.summary()
        return data

    def _write_manifest(self, final: bool = False) -> None:
        if self.manifest_path is None:
            return
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(self._manifest(final), indent=2, sort_keys=True))

    def _open_outputs(self) -> None:
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = self.log_path.open("w")
        if self.events_path is not None:
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            self._events_file = self.events_path.open("w")

    def _close_outputs(self) -> None:
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        if self._events_file is not None:
            self._events_file.close()
            self._events_file = None

    def summary(self) -> dict:
        state = read_state(self.emu)
        mon = state["party"][0] if state["party"] else None
        return {
            "steps": self.step,
            "model_calls": self.counters.model_calls,
            "model_calls_needed": self.model_calls_needed,
            "tokens_in": self.counters.tokens_in,
            "tokens_out": self.counters.tokens_out,
            "rendered_prompts": self.counters.rendered_prompts,
            "rendered_prompt_tokens": self.counters.rendered_prompt_tokens,
            "auto_steps": self.counters.auto_steps,
            "errors": self.counters.errors,
            "battles_won": self.counters.battles_won,
            "replans": self.counters.replans,
            "stall_replans": self.counters.stall_replans,
            "whiteouts": self.counters.whiteouts,
            "stalled": self.stalled,
            "latency_ms": round(self.counters.latency_ms, 3),
            "avg_think_ms": round(
                self.counters.latency_ms / self.counters.model_calls, 3)
                if self.counters.model_calls else 0,
            "cost": round(
                self.counters.tokens_in / 1_000_000
                * self.config.price_in_per_million
                + self.counters.tokens_out / 1_000_000
                * self.config.price_out_per_million, 6),
            "checkpoints": observe_checkpoints(state, self.checkpoint_hit),
            "run_seconds": round(time.time() - getattr(self, "run_started",
                                                       time.time()), 1),
            "stop_reason": self.stop_reason,
            "final_ram_hash": self.emu.ram_hash(),
            "final_map": state["map_name"],
            "final_position": [state["x"], state["y"]],
            "final_level": mon["level"] if mon else None,
            "final_hp": mon["hp"] if mon else None,
            "plan_hash": self._plan_hash(),
            "log": str(self.log_path) if self.log_path else None,
            "manifest": str(self.manifest_path) if self.manifest_path else None,
        }
