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
from .target import (FailureCounter, Objective, Target, TargetHistory,
                     target_done)
from .policy import Policy
from .progress import progress_events
from .prompts import PROMPT_VERSION, TOOL_SETS
from .state import read_state
from .tools import Tools
from .triggers import (LOOP_TILES, LOOP_WINDOW, TALK_REPEAT, StallGuard,
                       Trigger, action_signature, choose_primary, failed_twice,
                       loop_trigger, party_wiped, progress_triggers,
                       stall_trigger, target_key, whiteout_trigger)
from .target import TARGET_EXPIRY, TARGET_EXPIRY_PLACE, TARGET_HISTORY
from .world import WorldMemory

ROOT = Path(__file__).resolve().parents[2]
AUTO_SITUATIONS = {"dialogue", "battle"}
MODEL_TOOLS = {"walk_to", "walk_to_map", "go_to", "talk_to", "explore",
               "interact", "fight", "switch", "use_item", "run", "choose",
               "close_menu", "step_blocked", "target_blocked"}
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
    refuse_done_targets: bool = True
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
    interrupted: int = 0
    drift_errors: int = 0
    plan_steps_done: int = 0
    step_blocked: int = 0
    target_blocked: int = 0
    harness_exec_calls: int = 0
    harness_exec_errors: int = 0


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
        self.party_fainted = False
        self.failed_plans: list[dict] = []
        self.loop_history: list[dict] = []
        self.stall_counts = {"signature": 0, "movement": 0, "talk": 0}
        self.stall_steps: list[int] = []
        self.stall_recovered = 0
        self.step_blocked_reason = ""
        self.plan_done_fired = False
        self.planner_stall = False
        self.planner_first_ok = 0
        self.planner_first_total = 0
        self.target: Target | None = None
        self.objective: Objective | None = None
        self.objective_history: list[dict] = []
        self.objective_clue_count = 0
        self.objective_maps = 0
        self.objective_snapshot = ""
        self.targets_since_progress = 0
        self.done_places: set[str] = set()
        self.last_speaker = "no speaker"
        self.last_reject_key = ""
        self.reject_count = 0
        self.started = False
        self.target_history = TargetHistory()
        self.target_failures = FailureCounter()
        self.target_trigger = ""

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
        self.loop_history = list(data.get("loop_history", []))
        self.target = (Target.from_dict(data["target"])
                       if data.get("target") else None)
        self.objective = Objective.from_dict(data.get("objective"))
        self.objective_history = list(data.get("objective_history", []))
        self.objective_clue_count = int(data.get("objective_clue_count", 0))
        self.objective_maps = int(data.get("objective_maps", 0))
        self.objective_snapshot = str(data.get("objective_snapshot", ""))
        self.targets_since_progress = int(data.get("targets_since_progress", 0))
        self.target_history = TargetHistory.from_dict(
            data.get("target_history"))
        self.target_failures = FailureCounter.from_dict(
            data.get("target_failures") or {})
        self.no_target_fired = bool(data.get("no_target_fired", False))
        self.failed_plans = list(data.get("failed_plans", []))
        self.planner_stall = bool(data.get("planner_stall", False))
        self.stall_counts = dict(data.get("stall_counts")
                                 or {"signature": 0, "movement": 0,
                                     "talk": 0})
        self.stall_steps = list(data.get("stall_steps", []))
        self.stall_recovered = int(data.get("stall_recovered", 0))
        self.party_fainted = bool(data.get("party_fainted", False))
        first = data.get("planner_first") or [0, 0]
        self.planner_first_ok, self.planner_first_total = int(first[0]), int(first[1])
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
            "target": self.target.to_dict() if self.target is not None else None,
            "objective": (self.objective.to_dict()
                          if self.objective is not None else None),
            "objective_history": list(self.objective_history),
            "objective_clue_count": self.objective_clue_count,
            "objective_maps": self.objective_maps,
            "objective_snapshot": self.objective_snapshot,
            "targets_since_progress": self.targets_since_progress,
            "target_history": self.target_history.to_dict(),
            "target_failures": self.target_failures.to_dict(),
            "no_target_fired": self.no_target_fired,
            "loop_history": list(self.loop_history),
            "failed_plans": list(self.failed_plans),
            "planner_stall": self.planner_stall,
            "stall_counts": dict(self.stall_counts),
            "stall_steps": list(self.stall_steps),
            "stall_recovered": self.stall_recovered,
            "party_fainted": self.party_fainted,
            "planner_first": [self.planner_first_ok,
                              self.planner_first_total],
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
        self.target = None
        self.last_reject_key = ""
        self.reject_count = 0
        self.started = False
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
        self.party_fainted = False
        self.failed_plans = []
        self.loop_history = []
        self.stall_counts = {"signature": 0, "movement": 0, "talk": 0}
        self.stall_steps = []
        self.stall_recovered = 0
        self.step_blocked_reason = ""
        self.plan_done_fired = False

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
        self.journal.conversation_speaker = self.last_speaker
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
        if (self.plan is None and self.target is None
                and not self.pending_triggers and not self.started):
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
        if situation == "free" and self.policy.is_model:
            started = time.perf_counter()
            if self.target is None:
                if not self.pending_triggers:
                    self.pending_triggers = [Trigger(
                        "no target", "no target", "no target", {})]
                    self.pending_trigger_step = step
                result = "ok: waiting for the planner"
                call_text = "no target"
                self._record(step, frame, situation, True, call_text, result,
                             time.perf_counter() - started, 0, rendered, "",
                             [], planner_called=planner_called,
                             planner_trigger=planner_trigger,
                             planner_reasons=planner_reasons,
                             planner_trigger_step=planner_trigger_step)
                self.step += 1
                return
            call_text, result = self._execute_target(before)
            after = read_state(self.emu)
            if (after["map_group"], after["map_num"]) != \
                    (before["map_group"], before["map_num"]):
                for _ in range(12):
                    self.emu.step(1)
                    probe = read_state(self.emu)
                    if probe["situation"] in ("dialogue", "choice", "battle"):
                        break
                after = read_state(self.emu)
            target_trigger = self._advance_target(
                before, after, self._target_call(call_text), result)
            progress = progress_events(before, after, new_entries=[],
                                       visited_before=visited_before,
                                       visited_after=set(self.world.visited))
            self.counters.harness_exec_calls += 1
            if result.startswith("error:"):
                self.counters.harness_exec_errors += 1
            self._detect_triggers(step, before, after, progress, [],
                                  self._target_call(call_text), result,
                                  True, target_trigger=target_trigger)
            self._record(step, frame, situation, True, call_text, result,
                         time.perf_counter() - started, 0, rendered, "",
                         progress, planner_called=planner_called,
                         planner_trigger=planner_trigger,
                         planner_reasons=planner_reasons,
                         planner_trigger_step=planner_trigger_step)
            self.step += 1
            return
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
        observed_map = before["map_name"]
        observed_position = [before["x"], before["y"]]
        observed_target = (self.target.to_dict()
                           if self.target is not None else None)
        executed = read_state(self.emu)
        executed_map = executed["map_name"]
        executed_position = [executed["x"], executed["y"]]
        drift = ((executed["map_group"], executed["map_num"])
                 != (before["map_group"], before["map_num"]))
        if drift:
            result = (f"interrupted: map changed while thinking "
                      f"(now {executed['map_name']})")
            self.counters.interrupted += 1
        else:
            result = rejected or self._execute(call, situation)
        after = read_state(self.emu)
        if (after["map_group"], after["map_num"]) != \
                (executed["map_group"], executed["map_num"]):
            # Let the new map settle, but stop before any dialogue opens.
            for _ in range(12):
                self.emu.step(1)
                probe = read_state(self.emu)
                if probe["situation"] in ("dialogue", "choice", "battle"):
                    break
            after = read_state(self.emu)
        if result.startswith("ok") and call.name == "talk_to" and call.args:
            label = str(call.args[0])
            kind = next((item["kind"] for item in self.world.points(before)
                         if item["label"] == label), "npc")
            self.last_speaker = (f"sign {label}" if kind == "sign"
                                 else f"person {label}")
        elif call.name == "interact":
            self.last_speaker = "no speaker"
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
        target_trigger = self._advance_target(before, after, call, result)
        newly = []
        for event in progress:
            if event["type"] == "battle_result" and event["result"] == "won":
                self.counters.battles_won += 1
        self._detect_triggers(step, before, after, progress, newly,
                              call, result, False, drift=drift,
                              target_trigger=target_trigger)
        raw = getattr(self.policy, "last_raw", "") or call.render()
        self._record(step, frame, situation, False, call.render(), result,
                     latency, tokens_out, rendered, raw, progress,
                     planner_called=planner_called, idle_frames=idle_frames,
                     planner_idle_frames=planner_idle,
                     planner_trigger=planner_trigger,
                     planner_reasons=planner_reasons,
                     planner_trigger_step=planner_trigger_step,
                     tokens_in=tokens_in, observed_map=observed_map,
                     observed_target=observed_target,
                     observed_position=observed_position,
                     executed_map=executed_map,
                     executed_position=executed_position,
                     thinking_frames=max(
                         0, executed["frame"] - before["frame"])
                     if "frame" in executed and "frame" in before else 0)
        self.step += 1

    def _replan_step(self, step: int, state: dict, primary: Trigger,
                     reasons: list[str], trigger_step: int | None):
        """Call the planner once for the current state; return (called, idle)."""
        self.plan_done_fired = False
        self.planner_stall = primary.planner_value == "stall"
        self.policy.previous_targets = set()
        key = (state["map_group"], state["map_num"])
        self.policy.failed_targets = self.target_failures.blocked_targets(key)
        exhausted = {}
        for item in self.world.points(state):
            label, kind = item["label"], item["kind"]
            if kind == "npc" and self.world.same_reply(state, label) \
                    and self.world.nothing_new(state, label):
                exhausted[label] = ("the last two replies were the same and "
                                    "nothing changed since")
            elif kind == "sign" and self.world.read_same2(state, label) \
                    and self.world.read_nothing_new(state, label):
                exhausted[label] = ("the last two reads were the same text "
                                    "and nothing changed since")
        self.policy.exhausted_targets = exhausted
        done = {}
        for item in self.world.points(state):
            label, kind = item["label"], item["kind"]
            if kind == "npc" and self.world.talk_count(key, label):
                done[label] = "talked to"
            elif kind == "sign" and self.world.read_count(state, label):
                done[label] = "read"
            # Doors and edges are reusable traversal, not one-time points.
            elif kind == "region" and self.world.reached(state, label):
                done[label] = "reached"
        self.policy.done_labels = (done if self.config.refuse_done_targets
                                   else {})
        self.policy.done_places = set(self.done_places)
        objective_context = self._objective_context(state)
        self.policy.objective_context = objective_context
        self.policy.objective_context["objective_trigger"] = (
            objective_context["reason"] if objective_context["allow_objective"]
            else "")
        planner_obs = self._observation(state)
        rendered = planner_obs.render_planner(primary.planner_value)
        self.policy.planner_prompt = rendered.text
        self.policy.planner_trigger = primary.planner_value
        started = time.perf_counter()
        spec, idle = self._policy_call(self.policy.plan, planner_obs)
        latency = time.perf_counter() - started
        self.policy.planner_trigger = ""
        self.counters.latency_ms += latency * 1000
        if spec is None:
            print(f"planner rejected: {self.policy.rejected!r} "
                  f"raw={self.policy.last_raw[:400]!r}", flush=True)
            key = (getattr(self.policy, "last_raw", "") or "")[:80]
            if key and key == self.last_reject_key:
                self.reject_count += 1
            else:
                self.last_reject_key = key
                self.reject_count = 1
            if self.reject_count >= 3:
                self.stop_reason = (
                    "planner repeated the same rejected reply 3 times: "
                    + (getattr(self.policy, "rejected", "") or "no target"))
                raise StopIteration
            self.planner_stall = False
            self.pending_triggers = [Trigger("no target", "no target",
                                             "no target", {})]
            self.pending_trigger_step = step
            return False, idle
        objective_spec = (spec.get("objective")
                          if isinstance(spec, dict) else None)
        if objective_spec:
            self._adopt_objective(objective_spec, state,
                                  primary.planner_value)
        if isinstance(spec, dict) and "target" in spec:
            spec = spec.get("target")
        if isinstance(spec, Plan):  # old scripted/replay plans stay readable
            self.plan = spec
            self.planner_stall = False
            return True, idle

        target = Target(label=spec["label"], intent=spec.get("intent", ""),
                        map_key=key, kind=spec["kind"],
                        source_map_key=key,
                        source_map_name=state["map_name"],
                        via=spec.get("via"),
                        tile=tuple(spec["tile"]) if spec.get("tile") else None,
                        direction=spec.get("direction"),
                        place=spec.get("place"),
                        frontier=[list(tile) for tile in spec.get("frontier", [])],
                        object_id=spec.get("object_id"),
                        set_step=step)
        if target.kind == "place" and target_done(target, state, self.world):
            target.state = "done"
            target.outcome = "done"
            self.target_history.add(target, state["map_name"])
            if target.kind == "place" and target.place:
                self.done_places.add(target.place)
            self.target = None
            self.pending_triggers = [Trigger(
                "target done", f"target done: {target.label}", "target done",
                {"label": target.label})]
            self.pending_trigger_step = step
        else:
            self.target = target
        self.plan = None
        self.no_target_fired = False
        self.last_reject_key = ""
        self.reject_count = 0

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
        self.planner_first_total += 1
        if not getattr(self.policy, "last_repaired", False) \
                and not getattr(self.policy, "rejected", ""):
            self.planner_first_ok += 1
        self.pending_planner = {
            "prompt": rendered.text,
            "tokens": rendered.total_tokens,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "latency_ms": round(latency * 1000, 3),
            "raw": getattr(self.policy, "last_raw", ""),
            "rejected": getattr(self.policy, "rejected", ""),
            "repaired": bool(getattr(self.policy, "last_repaired", False)),
            "target": target.to_dict(),
            "trigger": primary.planner_value,
            "reasons": reasons,
            "trigger_step": trigger_step,
        }
        self.last_planner_trigger = primary.planner_value
        self.started = True
        self.triggers.extend(reasons)
        self.triggers = self.triggers[-20:]
        if primary.planner_value == "start":
            self._write_manifest()
        if primary.planner_value == "stall":
            self.attempts = []
            self.decision_history = []
            self.loop_history = []
        self.planner_stall = False
        return True, idle

    def _finish_target(self, outcome: str, state: dict,
                       trigger: Trigger | None) -> Trigger | None:
        target = self.target
        if target is None:
            return trigger
        target.state = (outcome.split(":")[0] if outcome.startswith(
            ("done", "expired", "ended", "blocked")) else "ended")
        target.outcome = outcome
        self.target_history.add(target, state["map_name"])
        if outcome.startswith(("expired", "blocked", "failed")):
            self.target_failures.bump(target.map_key, target.label)
        self.target = None
        return trigger

    def _objective_context(self, state: dict) -> dict:
        reasons = []
        if self.objective is None:
            reasons.append("no objective yet")
        else:
            if len(self.journal.clues) > self.objective_clue_count:
                reasons.append("a new clue was added")
            if len(self.world.visited) > self.objective_maps:
                reasons.append("a new map was visited")
            if self.world._snapshot(state) != self.objective_snapshot:
                reasons.append("a flag, item or party member changed")
            if self.targets_since_progress >= 3:
                reasons.append("3 targets without progress")
        return {"allow_objective": bool(reasons),
                "done_places": set(self.done_places),
                "place_links": self._place_links(state),
                "reason": "; ".join(reasons),
                "objective_text": (self.objective.text
                                   if self.objective else ""),
                "clues": list(self.journal.clues),
                "texts": [entry.text for entry in self.journal.entries],
                "visited_maps": [MAPS[key]["name"] for key in self.world.visited
                                 if key in MAPS],
                "current_map": state["map_name"]}

    def _objection_trigger_for(self, state: dict) -> str:
        context = self._objective_context(state)
        return context["reason"] if context["allow_objective"] else ""

    def _place_links(self, state: dict) -> dict[str, list[str]]:
        mapdata = self.world.mapdata(state)
        links: dict[str, list[str]] = {}
        if mapdata is None:
            return links
        door_order = sorted((w["x"], w["y"]) for w in mapdata["warps"])
        for warp in mapdata["warps"]:
            target = MAPS.get(warp["to"])
            if target is None:
                continue
            label = f"D{door_order.index((warp['x'], warp['y'])) + 1}"
            links.setdefault(target["name"], []).append(label)
        for connection in mapdata["connections"]:
            target = MAPS.get(connection["to"])
            if target is None:
                continue
            word = {"up": "north", "down": "south", "left": "west",
                    "right": "east"}[connection["direction"]]
            links.setdefault(target["name"], []).append(
                f"X{word[0].upper()}")
        return links

    def _adopt_objective(self, spec: dict, state: dict, trigger: str) -> None:
        objective = Objective(text=spec["text"],
                              clue_id=spec.get("clue_id", ""),
                              set_step=self.step, trigger=trigger,
                              source_map=state["map_name"])
        self.objective = objective
        self.objective_history.append(objective.to_dict())
        self.objective_clue_count = len(self.journal.clues)
        self.objective_maps = len(self.world.visited)
        self.objective_snapshot = self.world._snapshot(state)
        self.targets_since_progress = 0

    @staticmethod
    def _target_call(text: str):
        try:
            from .output import parse_tool_call
            return parse_tool_call(text)
        except Exception:
            return None

    def _execute_target(self, before: dict) -> tuple[str, str]:
        target = self.target
        label = target.label
        if target.kind in ("npc", "sign"):
            text = f'talk_to("{label}")'
            return text, self.nav.talk_to(label)
        if target.kind in ("door", "exit"):
            text = f'go_to("{label}")'
            return text, self.nav.go_to(label)
        if target.kind == "place" and target.__dict__.get("via"):
            via = target.__dict__["via"]
            text = f'go_to("{via}")'
            return text, self.nav.go_to(via)
        if target.kind == "region":
            word = {"N": "up", "S": "down", "E": "right",
                    "W": "left"}.get(label[1:2], "up")
            text = f'explore("{word}")'
            return text, self.nav.explore(word)
        return f'go_to("{label}")', f"error: cannot execute {target.kind} target"

    def _advance_target(self, before: dict, after: dict, call,
                        result: str) -> Trigger | None:
        """Update the target after one executed call; return a trigger."""
        target = self.target
        if target is None:
            return None
        key = (after["map_group"], after["map_num"])
        map_changed = ((before["map_group"], before["map_num"])
                       != key)
        if call is not None and before.get("situation") == "free" \
                and not getattr(call, "name", "").startswith("invalid"):
            target.calls += 1
            target.exec_calls += 1
        if (target.kind == "npc" and target.object_id
                and self.world.npc_object(key, target.object_id) is None):
            return self._finish_target(
                "blocked: object gone", after,
                Trigger("target_blocked",
                        f"target blocked: {target.label} disappeared",
                        "target_blocked", {"label": target.label,
                                           "reason": "object gone"}))
        if call is not None and call.name == "target_blocked":
            reason = str(call.args[0]) if call.args else "not stated"
            return self._finish_target(
                f"blocked: {reason}", after,
                Trigger("target_blocked", f"target blocked: {reason}",
                        "target_blocked", {"reason": reason, "label": target.label}))

        finished = None
        through = False
        if call is not None:
            if call.name == "go_to" and call.args \
                    and str(call.args[0]) == target.label:
                through = True
            elif call.name == "walk_to" and call.args and target.tile \
                    and (int(call.args[0]), int(call.args[1])) == target.tile:
                through = True

        if result.startswith("error:"):
            label = target.label
            related = False
            if call is not None and call.args:
                first = str(call.args[0])
                if call.name in ("talk_to", "go_to") and first == label:
                    related = True
                if call.name == "walk_to" and target.tile and len(call.args) == 2:
                    related = ((int(call.args[0]), int(call.args[1]))
                               == target.tile)
                if f"occupied by {label}" in result or label in result:
                    related = True
            if call is not None and call.name == "interact" \
                    and target.kind in ("npc", "sign"):
                related = True
            if related:
                self.target_failures.bump(target.map_key, label)
                if self.target_failures.count(target.map_key, label) >= 2:
                    return self._finish_target(
                        f"blocked: {result.split(':', 1)[-1].strip()[:60]}",
                        after,
                        Trigger("target_blocked",
                                f"target blocked: {label} failed twice",
                                "target_blocked",
                                {"label": label, "reason": result[:80]}))

        if target.kind == "place":
            if target_done(target, after, self.world):
                return self._finish_target(
                    "done", after,
                    Trigger("target done", f"target done: {target.label}",
                            "target done", {"label": target.label}))
            if target.calls >= target.expired_after:
                return self._finish_target(
                    "expired", after,
                    Trigger("expired", f"target expired: {target.label}",
                            "expired", {"label": target.label}))
            return None

        if target.kind == "region":
            word = {"N": "north", "S": "south", "E": "east",
                    "W": "west"}.get(target.label[1:2], "")
            if map_changed:
                return self._finish_target(
                    "done", after,
                    Trigger("target done", f"target done: {target.label}",
                            "target done", {"label": target.label}))
            if call is not None and call.name == "explore" \
                    and ("stopped at a wall" in result
                         or result.startswith("error:")):
                return self._finish_target(
                    "blocked", after,
                    Trigger("target_blocked",
                            f"target blocked: {target.label} (way blocked)",
                            "target_blocked",
                            {"label": target.label, "reason": result[:80]}))
            if target.calls >= target.expired_after:
                return self._finish_target(
                    "expired", after,
                    Trigger("expired", f"target expired: {target.label}",
                            "expired", {"label": target.label}))
            return None

        if map_changed:
            via = target.label if through else ""
            self.world.set_arrival(before, after, via, self.step)
            if target.kind == "door" and through:
                self.world.mark_entered(before, target.label)
                finished = Trigger("target done", f"target done: {target.label}",
                                   "target done", {"label": target.label})
                return self._finish_target("done", after, finished)
            if target.kind == "exit" and through:
                self.world.mark_crossed(before, target.label)
                finished = Trigger("target done", f"target done: {target.label}",
                                   "target done", {"label": target.label})
                return self._finish_target("done", after, finished)
            return self._finish_target(
                "ended: left map", after,
                Trigger("ended by map change",
                        f"target ended by map change: {target.label}",
                        "ended by map change", {"label": target.label}))
        if target_done(target, after, self.world):
            if target.kind == "region":
                self.world.reached_regions.setdefault(
                    target.map_key, {})[target.label] = True
            return self._finish_target(
                "done", after,
                Trigger("target done", f"target done: {target.label}",
                        "target done", {"label": target.label}))
        if target.calls >= target.expired_after:
            return self._finish_target(
                "expired", after,
                Trigger("expired", f"target expired: {target.label} "
                        f"after {target.calls} calls",
                        "expired", {"label": target.label}))
        return None

    def _subgoal_progress(self, newly: list[Subgoal]) -> list[dict]:
        return [{"type": "subgoal_done", "text": subgoal.text,
                 "check": subgoal.check} for subgoal in newly]

    def _detect_triggers(self, step: int, before: dict, after: dict,
                         progress: list[dict], newly: list,
                         call, result: str | None, auto: bool,
                         drift: bool = False,
                         target_trigger: Trigger | None = None) -> None:
        triggers: list[Trigger] = []
        map_changed = ((after["map_group"], after["map_num"])
                       != (before["map_group"], before["map_num"]))
        fainted_now = party_wiped(after)
        if fainted_now:
            self.party_fainted = True
        whiteout = whiteout_trigger(
            before, after, None if auto else call, self.party_fainted)
        if whiteout is not None:
            self.party_fainted = False
        elif map_changed:
            # The whiteout moment has passed; do not carry the flag forever.
            self.party_fainted = fainted_now
        if whiteout:
            triggers.append(whiteout)
            self.whiteouts += 1
            self.counters.whiteouts += 1

        if not auto and call is not None and call.name in MODEL_TOOLS:
            signature = action_signature(before)
            talk = None
            if call.name in ("talk_to", "interact") and call.args:
                label = str(call.args[0]) if call.name == "talk_to" else ""
                if label:
                    info = self.world.talk_info(before, label)
                    talk = (label, str(info.get("last", "")))
            decision = {"step": step, "signature": signature,
                        "target": target_key(call, before),
                        "result": result or "", "drift": drift,
                        "map_key": f"{before['map_group']},{before['map_num']}",
                        "x": before["x"], "y": before["y"],
                        "overworld": before["situation"] == "free",
                        "talk": talk}
            self.decision_history.append(decision)
            self.decision_history = self.decision_history[-12:]
            self.loop_history.append({
                "step": step,
                "first_visit": self.world.first_visit.get(
                    (before["map_group"], before["map_num"])) == step,
                "map_key": decision["map_key"],
                "x": decision["x"], "y": decision["y"],
                "overworld": decision["overworld"],
                "talk": talk,
                "seen": sum(len(tiles) for tiles in self.world.seen.values()),
                "visited": len(self.world.visited),
                "flags": action_signature(before),
                "bag": str(sorted(
                    (slot["name"], slot["quantity"])
                    for slots in before.get("bag", {}).values()
                    for slot in slots if slot.get("quantity", 0) > 0)),
                "party": str([(mon["name"], mon["hp"], mon["level"])
                              for mon in before.get("party", [])]),
            })
            self.loop_history = self.loop_history[-LOOP_WINDOW * 2:]
            self.attempts.append(decision)
            self.attempts = self.attempts[-2:]
            stall = stall_trigger(self.decision_history, step)
            if stall:
                triggers.append(stall)
            loop = loop_trigger(self.loop_history, step)
            if loop:
                triggers.append(loop)
            if call.name == "target_blocked":
                triggers.append(Trigger(
                    "target_blocked", f"target blocked: {result}",
                    "target_blocked", {"reason": str(result)}))

        progress_events_found = progress_triggers(progress, after)
        progress_seen = bool(newly or progress_events_found or whiteout)
        if progress_seen:
            self.targets_since_progress = 0
            self.stall_guard.on_progress()
            self.failed_plans.clear()
            if self.stall_steps and step - self.stall_steps[-1] <= 30:
                self.stall_recovered += 1
            self.stall_steps.clear()
        if map_changed:
            self.failed_plans.clear()

        for trigger in triggers:
            if trigger.kind == "stall":
                condition = trigger.detail.get("condition", "signature")
                self.stall_counts[condition] = (
                    self.stall_counts.get(condition, 0) + 1)
                self.stall_steps.append(step)
                self.decision_history = []
                self.attempts = []
                if self.stall_guard.on_stall():
                    self.stalled = True
                self.counters.stall_replans = self.stall_guard.stall_replans
        if target_trigger is not None:
            triggers.append(target_trigger)
            if not progress_seen:
                self.targets_since_progress += 1
        if (self.target is None and not triggers
                and not getattr(self, "no_target_fired", False)):
            triggers.append(Trigger("no target", "no target", "no target", {}))
            self.no_target_fired = True
        if triggers:
            self.pending_triggers = triggers
            self.pending_trigger_step = step

    def _refresh_plan(self, state: dict) -> list[Subgoal]:
        if self.plan is None:
            return []
        ctx = CheckContext(state, self.world, talked_to=self.talked_to,
                           battles_won=self.counters.battles_won,
                           maps_at_plan=self.plan.maps_at_plan)
        newly = self.plan.refresh(ctx)
        steps = self.plan.refresh_steps(ctx)
        if steps:
            self.counters.plan_steps_done += len(steps)
        return newly

    def _progress_line(self, state: dict) -> str:
        key = (state["map_group"], state["map_num"])
        first = self.world.first_visit.get(key, self.step)
        badges = sum(1 for flag in state["badges"] if flag)
        return (f"Progress: first visit {state['map_name']} (step {first}) · "
                f"maps visited {len(self.world.visited)} · "
                f"new tiles this step {self.new_tiles} · badges {badges}")

    def _target_view(self) -> dict | None:
        target = self.target
        if target is None:
            return None
        status = "not done yet"
        done = {"npc": "you talk to them", "sign": "you read it",
                "door": "you go through it", "exit": "you cross it",
                "region": "you stand in that area",
                "place": "you arrive there"}.get(target.kind, "")
        if target.state != "open":
            status = target.state
        elif target.kind == "door":
            status = "not entered yet"
        elif target.kind == "exit" and target.state == "open":
            status = "not crossed"
        elif target.kind == "region" and target.state == "open":
            status = "not reached"
        return {"label": target.label, "kind": target.kind,
                "tile": target.tile, "status": status, "done": done}

    def _loop_line(self) -> str:
        window = [item for item in self.loop_history
                  if item.get("overworld")][-LOOP_WINDOW:]
        if len(window) < 2:
            return ""
        tiles = {(item["map_key"], item["x"], item["y"]) for item in window}
        new = window[-1]["seen"] - window[0]["seen"]
        return f"Last {len(window)} calls: {len(tiles)} tiles, {new} new tiles"

    def _observation(self, state: dict) -> Observation:
        return Observation.from_state(
            state, self.world, self.journal, self.step,
            recent=list(self.history), failures=self.failures,
            plan_obj=None if self.target is not None else self.plan,
            progress=self._progress_line(state),
            target=self._target_view(),
            objective=(self.objective.text if self.objective is not None
                       else ""),
            objective_trigger=(self._objection_trigger_for(state)),
            intent=self.target.intent if self.target is not None else "",
            history=self.target_history.lines(),
            loop_line=self._loop_line())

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
            if call.name in ("target_blocked", "step_blocked"):
                reason = str(call.args[0]) if call.args else "not stated"
                self.step_blocked_reason = reason
                self.counters.step_blocked += 1
                self.counters.target_blocked += 1
                return f"ok: target blocked recorded: {reason}"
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
                tokens_in: int = 0, observed_map: str = "",
                observed_position: list[int] | None = None,
                thinking_frames: int = 0,
                observed_target: dict | None = None,
                executed_map: str = "",
                executed_position: list[int] | None = None) -> None:
        plan_hash = self._plan_hash()
        prompt = rendered.text if rendered is not None else ""
        state = read_state(self.emu)
        checkpoints = observe_checkpoints(state, self.checkpoint_hit)
        row = {
            "step": step,
            "harness": bool(self.config.policy_name != "scripted" and auto
                            and situation == "free"),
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
            "observed_map": observed_map or state["map_name"],
            "observed_position": observed_position or [state["x"], state["y"]],
            "executed_map": executed_map or state["map_name"],
            "executed_position": executed_position or [state["x"], state["y"]],
            "thinking_frames": thinking_frames,
            "step_index": 0,
            "step_target": "",
            "step_blocked": self.step_blocked_reason,
            "target": (observed_target
                       or (self.target.to_dict()
                           if self.target is not None else None)),
            "checkpoints": checkpoints,
            "progress": progress,
        }
        self.step_blocked_reason = ""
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
            row["planner_plan"] = self.pending_planner.get("target")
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
            "refuse_done_targets": self.config.refuse_done_targets,
            "loop_check": {"window": LOOP_WINDOW, "tiles": LOOP_TILES,
                           "talk_repeat": TALK_REPEAT},
            "game_clock": self.config.game_clock,
            "fps": self.config.fps,
        }

    def _event(self, row: dict, rendered, raw) -> dict:
        state = read_state(self.emu)
        obs = self._observation(state)
        subgoals = []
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
            "strategy": "",
            "plan": [],
            "current_step": 0,
            "subgoals": subgoals,
            "target": (row.get("target")
                       or (self.target.to_dict()
                           if self.target is not None else None)),
            "intent": self.target.intent if self.target is not None else "",
            "target_history": self.target_history.to_dict(),
            "objective": (self.objective.to_dict()
                          if self.objective is not None else None),
            "objective_history": list(self.objective_history),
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
            "refuse_done_targets": self.config.refuse_done_targets,
            "loop_check": {"window": LOOP_WINDOW, "tiles": LOOP_TILES,
                           "talk_repeat": TALK_REPEAT},
            "target_rules": {"expiry": TARGET_EXPIRY,
                             "expiry_place": TARGET_EXPIRY_PLACE,
                             "history": TARGET_HISTORY},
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
            "errors_model": self.counters.errors,
            "errors_drift": self.counters.interrupted,
            "battles_won": self.counters.battles_won,
            "replans": self.counters.replans,
            "stall_replans": self.counters.stall_replans,
            "whiteouts": self.counters.whiteouts,
            "interrupted": self.counters.interrupted,
            "drift_errors": self.counters.drift_errors,
            "plan_steps_done": 0,
            "step_blocked": self.counters.step_blocked,
            "harness_exec_calls": self.counters.harness_exec_calls,
            "harness_exec_errors": self.counters.harness_exec_errors,
            "stall_counts": dict(self.stall_counts),
            "stall_recovered": self.stall_recovered,
            "target_blocked": self.counters.target_blocked,
            "target_history": self.target_history.to_dict(),
            "objective": (self.objective.to_dict()
                          if self.objective is not None else None),
            "objective_history": list(self.objective_history),
            "first_reply_accepted": (
                round(self.planner_first_ok / self.planner_first_total, 3)
                if self.planner_first_total else None),
            "planner_first_ok": self.planner_first_ok,
            "planner_first_total": self.planner_first_total,
            "planner_calls": self.counters.replans,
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
