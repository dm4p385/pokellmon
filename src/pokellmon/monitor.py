"""What a person watching a run needs, built from the step rows alone.

The live runner and the replay tool feed the same rows, so a finished run
shows exactly what the live page showed. Display only: nothing here reaches
the model or changes what the harness does.
"""

from __future__ import annotations

import re

SECTION = re.compile(r"^== ([A-Z ]+) ==$", re.MULTILINE)
SHOWN_SECTIONS = ("CHECKLIST", "CLUES", "KNOWN", "NOTES", "TARGET HISTORY",
                  "YOUR LAST PLANS")
# Results that point at the harness rather than the model.
HEALTH_PATTERNS = {
    "stray-text stops": re.compile(r"stopped at .*situation free"),
    "nothing to interact": re.compile(r"^error: nothing to interact"),
    "warps not fired": re.compile(r"did not fire"),
    "no path": re.compile(r"no path from"),
    "unknown labels": re.compile(r"^error: unknown label"),
}
REFUSAL_STREAK_ALERT = 3
QUIET_STEPS_ALERT = 40  # steps with no new text read
MAP_STEPS_ALERT = 60  # steps on one map without leaving
RECENT_PLANNER_CALLS = 5
RECENT_REFUSALS = 8


def prompt_sections(prompt: str) -> dict[str, str]:
    """The prompt's `== NAME ==` blocks, by name."""
    sections = {}
    marks = list(SECTION.finditer(prompt))
    for index, mark in enumerate(marks):
        end = marks[index + 1].start() if index + 1 < len(marks) else len(prompt)
        sections[mark.group(1)] = prompt[mark.end():end].strip()
    return sections


def prompt_line(prompt: str, prefix: str) -> str:
    """The first line of the prompt starting with prefix, without it."""
    for line in prompt.splitlines():
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    return ""


class RunMonitor:
    """Running summary of one run, updated one recorded row at a time."""

    def __init__(self) -> None:
        self.steps = 0
        self.maps: list[str] = []
        self.map_steps = 0
        self.positions: set[tuple] = set()
        self.quiet_steps = 0
        self.back_forth = 0
        self.rereads = 0
        self.planner_calls = 0
        self.refused_calls = 0
        self.refusal_streak = 0
        self.planner_log: list[dict] = []
        self.refusals: list[dict] = []
        self.health = {name: 0 for name in HEALTH_PATTERNS}
        self.health_last_step = {name: -1 for name in HEALTH_PATTERNS}
        self.sections: dict[str, str] = {}
        self.objective = ""

    def update(self, row: dict) -> None:
        step = int(row.get("step", self.steps))
        self.steps += 1
        here = row.get("map") or ""
        if not self.maps or self.maps[-1] != here:
            if len(self.maps) >= 2 and self.maps[-2] == here:
                self.back_forth += 1
            self.maps.append(here)
            self.map_steps = 0
        self.map_steps += 1
        if any(item.get("type") == "new_journal"
               for item in row.get("progress") or []):
            self.quiet_steps = 0
        else:
            self.quiet_steps += 1
        self.positions.add((here, tuple(row.get("position") or ())))
        result = str(row.get("result", ""))
        if "time before" in result or "times before" in result:
            self.rereads += 1
        for name, pattern in HEALTH_PATTERNS.items():
            if pattern.search(result):
                self.health[name] += 1
                self.health_last_step[name] = step
        self._planner(row, step)
        for key in ("planner_prompt", "prompt"):
            prompt = row.get(key) or ""
            if not prompt:
                continue
            sections = prompt_sections(prompt)
            # Executor prompts lack some planner blocks: keep the latest of each.
            self.sections.update({name: sections[name] for name in SHOWN_SECTIONS
                                  if name in sections})
            objective = prompt_line(prompt, "OBJECTIVE:")
            if objective:
                self.objective = objective
            break

    def _planner(self, row: dict, step: int) -> None:
        if not row.get("planner_called"):
            return
        self.planner_calls += 1
        raw = (row.get("planner_raw") or "").strip()
        rejected = row.get("planner_rejected") or ""
        if rejected:
            self.refused_calls += 1
            self.refusal_streak += 1
            reply = raw.splitlines()[-1] if raw else ""
            self.refusals.append({"step": step, "reply": reply,
                                  "reason": rejected})
            self.refusals = self.refusals[-RECENT_REFUSALS:]
        else:
            self.refusal_streak = 0
        self.planner_log.append({
            "step": step, "trigger": row.get("planner_trigger", ""),
            "reasons": list(row.get("planner_reasons") or []),
            "raw": raw, "refused": bool(rejected)})
        self.planner_log = self.planner_log[-RECENT_PLANNER_CALLS:]

    def alerts(self) -> list[str]:
        """Plain warnings for whoever is watching; never shown to the model."""
        found = []
        if self.refusal_streak >= REFUSAL_STREAK_ALERT:
            found.append(f"planner refused {self.refusal_streak} times in a row")
        if self.quiet_steps >= QUIET_STEPS_ALERT:
            found.append(f"{self.quiet_steps} steps with no new text read")
        if self.map_steps >= MAP_STEPS_ALERT:
            where = self.maps[-1] if self.maps else "this map"
            found.append(f"{self.map_steps} steps in {where} without leaving")
        for name, count in self.health.items():
            if count and self.steps - 1 - self.health_last_step[name] < 20:
                found.append(f"harness? {count} {name} (latest step "
                             f"{self.health_last_step[name]})")
        return found

    def snapshot(self, run_seconds: float = 0.0,
                 gpu_rate_per_second: float = 0.0,
                 batch: str = "") -> dict:
        planner = self.planner_calls
        return {
            "objective": self.objective,
            "planner_log": list(self.planner_log),
            "refusals": list(self.refusals),
            "sections": dict(self.sections),
            "measures": {
                "refusal_rate": (round(self.refused_calls / planner, 2)
                                 if planner else 0.0),
                "planner_calls": planner,
                "refusal_streak": self.refusal_streak,
                "back_forth": self.back_forth,
                "rereads": self.rereads,
                "map_steps": self.map_steps,
                "quiet_steps": self.quiet_steps,
                "tiles_stood": len(self.positions),
                "maps": len(set(self.maps)),
            },
            "health": dict(self.health),
            "alerts": self.alerts(),
            "gpu_cost": round(run_seconds * gpu_rate_per_second, 2),
            "batch": batch,
        }
