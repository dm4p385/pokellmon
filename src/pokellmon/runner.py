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
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .journal import Journal
from .maps import MAPS
from .navigation import Navigator
from .observation import Observation, estimate_tokens
from .plan import CheckContext, Plan
from .policy import Policy
from .progress import progress_events
from .prompts import PROMPT_VERSION
from .state import read_state
from .tools import Tools
from .world import WorldMemory

ROOT = Path(__file__).resolve().parents[2]
AUTO_SITUATIONS = {"dialogue", "battle"}
MODEL_TOOLS = {"walk_to", "walk_to_map", "interact", "fight", "switch",
               "use_item", "run", "choose"}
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


class Runner:
    def __init__(self, emu, policy: Policy, config: RunConfig | None = None,
                 log_path: str | Path | None = None,
                 manifest_path: str | Path | None = None,
                 events_path: str | Path | None = None,
                 initial_plan: Plan | None = None) -> None:
        self.emu = emu
        self.policy = policy
        self.config = config or RunConfig(policy_name=policy.name)
        self.tools = Tools(emu)
        self.nav = Navigator(emu)
        self.world = WorldMemory()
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

    # -- loop -------------------------------------------------------------

    def run(self) -> dict:
        if not self.ready:
            raise RuntimeError("load_start or load_memory before run")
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
            self._write_manifest(final=True)
            self._close_outputs()
        return self.summary()

    def _should_stop(self) -> bool:
        if self.config.max_steps is not None and self.step >= self.config.max_steps:
            self.stop_reason = "max steps"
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

    def _step_once(self) -> None:
        step = self.step
        before = read_state(self.emu)
        frame = self.emu.frame_counter
        visited_before = set(self.world.visited)
        entry = self.journal.add(before, step)
        new_entries = [{"map": entry.map, "text": entry.text}] if entry else []
        self.world.update(before)
        situation = before["situation"]
        obs = self._observation(before)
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
                visited_before=visited_before, visited_after=set(self.world.visited))
            progress += self._refresh_plan(after)
            self.counters.auto_steps += 1
            self._record(step, frame, situation, True, rendered_call, result,
                         latency, 0, False, None, None, progress,
                         planner_called=False)
            self.step += 1
            return

        planner_called = False
        obs = self._observation(before)
        rendered = obs.render()
        if self.plan is None:
            if not self._budget_left():
                raise StopIteration
            planner_obs = self._observation(before)
            planner_rendered = planner_obs.render_planner("start")
            started = time.perf_counter()
            self.plan = self.policy.plan(planner_obs)
            planner_latency = time.perf_counter() - started
            planner_tokens_out = int(
                getattr(self.policy, "last_tokens_out", 0) or 0)
            if self.policy.is_model:
                self.counters.model_calls += 1
                self.counters.tokens_in += planner_rendered.total_tokens
                self.counters.tokens_out += planner_tokens_out
            self.counters.rendered_prompts += 1
            self.counters.rendered_prompt_tokens += planner_rendered.total_tokens
            self.model_calls_needed += 1
            self.pending_planner = {
                "prompt": planner_rendered.text,
                "tokens": planner_rendered.total_tokens,
                "latency_ms": round(planner_latency * 1000, 3),
                "raw": getattr(self.policy, "last_raw", "")
                           or self.plan.to_dict().__repr__(),
            }
            if not self.plan.maps_at_plan:
                self.plan.maps_at_plan = {
                    MAPS[key]["name"] for key in self.world.visited if key in MAPS}
            self.initial_plan = Plan.from_dict(self.plan.to_dict())
            planner_called = True
            self._write_manifest()

        if not self._budget_left():
            raise StopIteration
        started = time.perf_counter()
        call = self.policy.act(obs)
        latency = time.perf_counter() - started
        if call is None:
            self.stop_reason = "policy returned no call"
            raise StopIteration
        tokens_out = int(getattr(self.policy, "last_tokens_out", 0) or 0)
        if self.policy.is_model:
            self.counters.model_calls += 1
            self.counters.tokens_in += rendered.total_tokens
            self.counters.tokens_out += tokens_out
        self.counters.rendered_prompts += 1
        self.counters.rendered_prompt_tokens += rendered.total_tokens
        if call.name in MODEL_TOOLS:
            self.model_calls_needed += 1
        result = self._execute(call, situation)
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
        progress += self._refresh_plan(after)
        for event in progress:
            if event["type"] == "battle_result" and event["result"] == "won":
                self.counters.battles_won += 1
        raw = getattr(self.policy, "last_raw", "") or call.render()
        self._record(step, frame, situation, False, call.render(), result,
                     latency, tokens_out, call, rendered, raw, progress,
                     planner_called=planner_called)
        self.step += 1

    def _refresh_plan(self, state: dict) -> list[dict]:
        if self.plan is None:
            return []
        ctx = CheckContext(state, self.world, talked_to=self.talked_to,
                           battles_won=self.counters.battles_won,
                           maps_at_plan=self.plan.maps_at_plan)
        newly = self.plan.refresh(ctx)
        return [{"type": "subgoal_done", "text": subgoal.text,
                 "check": subgoal.check} for subgoal in newly]

    def _observation(self, state: dict) -> Observation:
        return Observation.from_state(
            state, self.world, self.journal, self.step,
            recent=list(self.history), failures=self.failures,
            plan_obj=self.plan)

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
            if call.name in ("walk_to", "walk_to_map", "interact", "face"):
                return getattr(self.nav, call.name)(*call.args)
            if call.name in ("fight", "switch", "use_item", "run", "advance",
                             "choose"):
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
                call_obj, rendered, raw, progress: list[dict],
                planner_called: bool) -> None:
        plan_hash = self._plan_hash()
        prompt = rendered.text if rendered is not None else ""
        row = {
            "step": step,
            "frame": frame,
            "situation": situation,
            "auto": auto,
            "policy": self.config.policy_name,
            "prompt_version": PROMPT_VERSION,
            "prompt_tokens": rendered.total_tokens if rendered is not None else 0,
            "obs_hash": _digest(prompt) if prompt else "",
            "call": call,
            "result": result,
            "latency_ms": round(latency * 1000, 3),
            "tokens_out": tokens_out,
            "planner_called": planner_called,
            "plan_hash": plan_hash,
            "progress": progress,
        }
        if self.config.store_prompts and prompt:
            row["prompt"] = prompt
        if raw:
            row["raw"] = raw
        if planner_called and self.pending_planner is not None:
            row["planner_prompt"] = self.pending_planner["prompt"]
            row["planner_tokens"] = self.pending_planner["tokens"]
            row["planner_latency_ms"] = self.pending_planner["latency_ms"]
            row["planner_raw"] = self.pending_planner["raw"]
        self.rows.append(row)
        if self._log_file is not None:
            self._log_file.write(json.dumps(row) + "\n")
            self._log_file.flush()
        if self._events_file is not None:
            self._events_file.write(json.dumps(
                self._event(row, rendered, raw)) + "\n")
            self._events_file.flush()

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
        return {
            "step": row["step"], "frame": row["frame"],
            "situation": row["situation"], "auto": row["auto"],
            "goal": self.plan.goal if self.plan else "",
            "strategy": self.plan.strategy if self.plan else "",
            "plan": list(self.plan.steps) if self.plan else [],
            "subgoals": subgoals,
            "tools": list(obs.tools),
            "call": row["call"], "result": row["result"],
            "prompt": row.get("prompt", ""),
            "raw": raw or "",
            "journal": list(obs.journal),
            "world_grid": obs.local_map,
            "progress": row["progress"],
            "counters": asdict(self.counters),
            "planner_called": row["planner_called"],
            "prompt_version": row["prompt_version"],
        }

    def _manifest(self, final: bool = False) -> dict:
        data = {
            "policy": self.config.policy_name,
            "start_state": self.start_state,
            "start_state_sha256": self.start_state_sha,
            "start_ram_hash": self.start_ram_hash,
            "harness_commit": self.harness_commit,
            "prompt_version": PROMPT_VERSION,
            "model": self.config.model,
            "adapter_hash": self.config.adapter_hash,
            "seed": self.config.seed,
            "sampling": self.config.sampling,
            "budget": {"max_model_calls": self.config.max_model_calls,
                       "max_tokens": self.config.max_tokens,
                       "max_steps": self.config.max_steps},
            "initial_plan": (self.initial_plan.to_dict()
                             if self.initial_plan is not None else None),
            "resumed_from": self.resumed_from,
            "memory_sha256": self.memory_sha,
            "auto": self.config.auto,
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
