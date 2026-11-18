"""H5 policy interface and the AUTO policy.

The runner never knows which policy it has. ``act`` returns one ``ToolCall``;
``plan`` returns a ``Plan``. ``peek`` lets a scripted policy tell the runner
which call comes next, so AUTO can take over text advance without consuming a
model call.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from .output import ToolCall, parse_tool_call
from .plan import Plan


class Policy(ABC):
    name = "policy"
    # True when act()/plan() are model calls that count against the budget.
    is_model = True
    # Optional provenance for oracle labels.
    last_rule = ""
    last_fields: tuple[str, ...] = ()
    last_scripted = False
    last_no_cue = False
    # Model provenance: raw reply, usage and the last rejected output.
    last_raw = ""
    last_tokens_in = 0
    last_tokens_out = 0
    rejected = ""
    # The runner renders the planner prompt (it knows the trigger) and hands
    # the exact text to a model planner so the logged and sent prompts match.
    planner_prompt = ""
    # Planner trigger for the current call; stall and failed-twice need a
    # what_changed field. The runner sets it before plan().
    planner_trigger = ""
    # Targets the last two failed plans tried, for the stall refusal.
    previous_targets: set[str] = set()
    last_repaired = False

    def peek(self) -> str | None:
        """Name of the next scripted call, or None for a model policy."""
        return None

    @abstractmethod
    def act(self, obs) -> ToolCall:
        """Choose one tool call for the current observation."""

    @abstractmethod
    def plan(self, obs) -> Plan:
        """Write or revise the plan for the current observation."""


class AutoPolicy(Policy):
    """Press A on dialogue and battle text. The runner logs these as auto."""

    name = "auto"
    is_model = False

    def act(self, obs) -> ToolCall:
        return ToolCall("advance", [])

    def plan(self, obs) -> Plan:
        return Plan()


class ScriptedPolicy(Policy):
    """Replay a fixed list of call strings, for checks and route feeds."""

    name = "scripted"
    is_model = False

    def __init__(self, calls: list[str], plan_obj: Plan | None = None) -> None:
        self.calls = list(calls)
        self.cursor = 0
        self.plan_obj = plan_obj or Plan()
        self.next_idle_frames = 0

    def peek(self) -> str | None:
        if self.cursor >= len(self.calls):
            return None
        return parse_tool_call(self.calls[self.cursor]).name

    def act(self, obs) -> ToolCall:
        if self.cursor >= len(self.calls):
            raise StopIteration("scripted calls exhausted")
        call = parse_tool_call(self.calls[self.cursor])
        self.cursor += 1
        self.next_idle_frames = 0
        return call

    def plan(self, obs) -> Plan:
        return self.plan_obj


class ReplayPolicy(ScriptedPolicy):
    """Replay the recorded calls of a runner log, including auto text rows.

    AUTO text rows are consumed by the runner's AUTO branch, which keeps them
    out of the model-call count. The plan is supplied from the manifest; the
    replay never calls a model.
    """

    name = "replay"
    is_model = False

    def __init__(self, rows: list[dict], plan_obj: Plan | None = None) -> None:
        rows = [row for row in rows if row.get("call")]
        self.idle = [int(row.get("idle_frames", 0) or 0) for row in rows]
        self.plans = [
            Plan.from_dict(row["planner_plan"]) for row in rows
            if row.get("planner_called") and row.get("planner_plan")
            and row.get("planner_trigger") != "start"]
        super().__init__([row["call"] for row in rows], plan_obj)

    def act(self, obs) -> ToolCall:
        call = super().act(obs)
        index = self.cursor - 1
        self.next_idle_frames = self.idle[index] if index < len(self.idle) else 0
        return call

    def plan(self, obs) -> Plan:
        if self.plans:
            return self.plans.pop(0)
        return self.plan_obj


class ExplodingPolicy(Policy):
    """Fail if the runner asks for a model decision (AUTO tests)."""

    name = "exploding"
    is_model = False

    def act(self, obs) -> ToolCall:
        raise AssertionError("policy.act called in an AUTO-only segment")

    def plan(self, obs) -> Plan:
        raise AssertionError("policy.plan called in an AUTO-only segment")
