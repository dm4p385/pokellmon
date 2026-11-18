"""H3/H4 Observation object and text renderer.

The renderer reads only the dataclass fields; no emulator or raw state access.
Enemy HP is shown as a percentage; enemy moves and PP are never included.

Two executor templates share the observation: the executor prompt shows the
goal, subgoals and the advisory plan; the planner prompt is the same fields
without the local map, plus the trigger reason. D3 (the no-plan ablation arm)
is parked, so only the plan arm is built.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from .journal import Journal
from .maps import MAPS
from .plan import Plan
from .prompts import (GOAL, MAX_PLAN_STEPS, MAX_SUBGOALS, PLANNER_TRIGGERS,
                      PROMPT_VERSION, TOOL_SETS, executor_system,
                      planner_system, signature)
from .output import planner_shape
from .world import WorldMemory

CAPS = {
    "system": 540,
    "goal": 250,
    "situation": 360,
    "local_map": 500,
    "points": 280,
    "failed": 220,
    "shape": 170,
    "known": 150,
    "journal": 300,
    "recent": 250,
}
TOTAL_CAP = sum(CAPS.values())

TOOLS = TOOL_SETS
WALK_TO = re.compile(r"^walk_to\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def mon_label(mon: dict) -> str:
    """Species name, or ``NICK (SPECIES)`` when the mon is nicknamed."""
    species = mon.get("name") or "?"
    nickname = (mon.get("nickname") or "").strip()
    if nickname and nickname.upper() != species.upper():
        return f"{nickname} ({species})"
    return species


def _fit(lines: list[str], cap: int) -> str:
    out: list[str] = []
    for line in lines:
        trial = out + [line]
        if estimate_tokens("\n".join(trial)) > cap:
            break
        out.append(line)
    return "\n".join(out)


def _fit_tail(lines: list[str], cap: int) -> str:
    out: list[str] = []
    for line in reversed(lines):
        trial = [line] + out
        if estimate_tokens("\n".join(trial)) > cap:
            break
        out = trial
    return "\n".join(out)


@dataclass
class Observation:
    goal: str
    subgoals: list[str]
    plan: list[str]
    situation: str
    tools: list[str]
    location: str
    position: tuple[int, int]
    party: list[str]
    bag: list[str]
    badges: int
    local_map: str
    points: list[str]
    failed_plans: list[str]
    loop_line: str
    point_items: list[dict]
    progress: str
    known: list[str]
    failures: list[str]
    journal: list[str]
    recent: list[str]
    strategy: str = ""
    enemy: str = ""
    prompt_version: str = PROMPT_VERSION
    caps: dict[str, int] = field(default_factory=lambda: dict(CAPS))
    plan_obj: Plan | None = None

    @classmethod
    def from_state(cls, state: dict, world: WorldMemory,
                   journal: Journal | None = None, step: int = 0,
                   recent: list[str] | None = None,
                   failures: dict[str, list[str]] | None = None,
                   subgoals: list[str] | None = None,
                   plan: list[str] | None = None,
                   plan_obj: Plan | None = None,
                   progress: str = "",
                   failed_plans: list[str] | None = None,
                   loop_line: str = "") -> "Observation":
        situation = state["situation"]
        party = []
        for mon in state["party"]:
            moves = " | ".join(
                f"{move['name']} {move['pp']}/{move['max_pp']}"
                for move in mon["moves"])
            party.append(
                f"{mon_label(mon)} Lv{mon['level']} HP {mon['hp']}/{mon['max_hp']}"
                + (f" | {moves}" if moves else ""))
        bag = []
        for pocket in ("items", "key_items", "poke_balls", "tm_hm", "berries"):
            for slot in state["bag"].get(pocket, []):
                bag.append(f"{slot['name']} x{slot['quantity']}")
        badges = sum(1 for flag in state["badges"] if flag)
        key = (state["map_group"], state["map_num"])
        location = state["map_name"] if key in world.visited else "unknown"
        enemy = ""
        battle = state.get("battle")
        if battle and battle.get("enemy"):
            foe = battle["enemy"]
            percent = 100 * foe["hp"] // max(1, foe["max_hp"])
            enemy = f"Enemy: {foe['name']} Lv{foe['level']} HP {percent}%"
        visited = [MAPS[key]["name"] for key in sorted(world.visited) if key in MAPS]
        tried = (failures or {}).get(state["map_name"], [])
        text_read = []
        if journal is not None:
            for _score, entry in journal.retrieve(
                    state, step, field_only=not state["in_battle"]):
                text_read.append(f"[{entry.map}] {entry.text}")
        if plan_obj is not None:
            subgoals = [subgoal.text for subgoal in plan_obj.subgoals]
            plan = list(plan_obj.steps)
        local_map = world.render(state)
        point_items = world.points(state)
        points = world.point_lines(state)
        known = [f"Visited: {', '.join(visited)}",
                 "Tried and failed here: " + ("; ".join(tried) if tried else "none")]
        known.extend(world.edge_fact_lines(state))
        return cls(
            goal=GOAL,
            subgoals=subgoals or [],
            plan=plan or [],
            situation=situation,
            tools=TOOLS.get(situation, []),
            location=location,
            position=(state["x"], state["y"]),
            party=party,
            bag=bag,
            badges=badges,
            local_map=local_map,
            points=points,
            failed_plans=failed_plans or [],
            loop_line=loop_line,
            point_items=point_items,
            progress=progress,
            known=known,
            failures=tried,
            journal=text_read,
            recent=(recent or [])[-6:],
            strategy=(plan_obj.strategy if plan_obj is not None else ""),
            enemy=enemy,
            caps=dict(CAPS),
            plan_obj=plan_obj,
        )

    def _goal_lines(self) -> list[str]:
        lines = ["== GOAL ==", self.goal]
        lines.append("== STRATEGY (advisory) ==")
        strategy = self.strategy.strip()
        lines += strategy.splitlines() if strategy else ["- none yet"]
        subgoals: list[str] = []
        if self.plan_obj is not None:
            subgoals = [subgoal.render() for subgoal in self.plan_obj.subgoals]
        if not subgoals:
            subgoals = ["- " + item for item in self.subgoals]
        steps = ([step.do for step in self.plan_obj.steps]
                 if self.plan_obj is not None else self.plan)
        lines.append("== SUBGOALS ==")
        lines += subgoals[:MAX_SUBGOALS] or ["- none yet"]
        if self.plan_obj is not None and self.plan_obj.steps:
            current = self.plan_obj.current
            total = len(self.plan_obj.steps)
            lines.append("== CURRENT STEP "
                         f"{min(self.plan_obj.step_index + 1, total)}/{total} ==")
            if current is None:
                lines.append("all steps done")
            else:
                target = ""
                if current.target:
                    visible = any(item["label"] == current.target
                                  for item in self.point_items)
                    target = (f" \u00b7 target {current.target}"
                              if visible else
                              f" \u00b7 target {current.target} not visible")
                arg = f" {current.arg}" if current.arg is not None else ""
                lines.append(f"{current.do}{target} \u00b7 done when: "
                             f"{current.check}{arg}")
            lines.append("== PLAN ==")
            for index, step in enumerate(self.plan_obj.steps[:MAX_PLAN_STEPS], 1):
                if step.done:
                    marker = "done"
                elif index - 1 == self.plan_obj.step_index:
                    marker = "now"
                else:
                    marker = ""
                lines.append(f" {index}. {step.render(marker)}")
        else:
            lines.append("== PLAN (advisory) ==")
            lines += [f" {index}. {step}"
                      for index, step in enumerate(steps[:MAX_PLAN_STEPS], 1)
                      ] or ["- none yet"]
        return lines

    def _situation_lines(self, trigger: str | None = None,
                         include_tools: bool = False) -> list[str]:
        lines = ["== SITUATION =="]
        if trigger is not None:
            lines.append(f"Trigger: {trigger}")
        lines += [
            f"Situation: {self.situation}",
            f"Location: {self.location} ({self.position[0]}, {self.position[1]})",
            "Party: " + ("; ".join(self.party) if self.party else "none"),
            "Bag: " + (", ".join(self.bag) if self.bag else "empty"),
            f"Badges: {self.badges}",
        ]
        if include_tools:
            lines.append("Tools: " + (
                ", ".join(signature(name) for name in self.tools)
                if self.tools else "none"))
        if self.progress:
            lines.append(self.progress)
        if self.enemy:
            lines.append(self.enemy)
        return lines

    def _render(self, blocks: list[tuple[str, list[str]]]) -> "Rendered":
        rendered = []
        block_tokens = {}
        for name, lines in blocks:
            if name == "recent":
                text = _fit_tail(lines, self.caps.get(name, 10000))
            else:
                text = _fit(lines, self.caps.get(name, 10000))
            block_tokens[name] = estimate_tokens(text) if text else 0
            rendered.append(text)
        text = "\n\n".join(rendered)
        # If separators push the total over, drop the lowest-priority block.
        while estimate_tokens(text) > TOTAL_CAP and len(rendered) > 1:
            rendered.pop()
            text = "\n\n".join(rendered)
        return Rendered(text=text, block_tokens=block_tokens,
                        total_tokens=estimate_tokens(text),
                        prompt_version=self.prompt_version)

    def _loop_hint(self) -> str:
        """One line when the recent window repeats two walk_to targets."""
        window = self.recent[-6:]
        if len(window) < 6:
            return ""
        targets = []
        for entry in window:
            match = WALK_TO.match(entry.strip())
            if match:
                targets.append((int(match.group(1)), int(match.group(2))))
        if len(targets) < 4:
            return ""
        counts = Counter(targets)
        top = counts.most_common(2)
        if sum(count for _, count in top) < len(targets) - 1:
            return ""
        detail = ", ".join(f"({x}, {y}) x{count}" for (x, y), count in top)
        return (f"Pattern: {detail} in the last {len(window)} moves - "
                "change target, direction or interact.")

    def _recent_lines(self, include_hint: bool) -> list[str]:
        rows = list(self.recent)
        extra = []
        if include_hint and self.loop_line:
            extra.append(self.loop_line)
        hint = self._loop_hint() if include_hint else ""
        if hint:
            extra.append(hint)
        if not extra:
            return ["== RECENT ==", *rows]
        cap = self.caps.get("recent", 10000)
        while rows:
            lines = ["== RECENT ==", *rows, *extra]
            if estimate_tokens("\n".join(lines)) <= cap:
                return lines
            rows = rows[1:]
        return ["== RECENT ==", *extra]

    def render(self) -> "Rendered":
        return self._render([
            ("system", executor_system(self.tools)),
            ("goal", self._goal_lines()),
            ("situation", self._situation_lines()),
            ("local_map", self.local_map.splitlines()),
            ("points", ["== POINTS ==", *self.points]),
            ("known", ["== KNOWN ==", *self.known]),
            ("journal", ["== TEXT READ ==", *self.journal]),
            ("recent", self._recent_lines(True)),
        ])

    def render_planner(self, trigger: str = "start") -> "Rendered":
        if trigger not in PLANNER_TRIGGERS:
            raise ValueError(f"unknown planner trigger {trigger!r}")
        labels = {item["label"] for item in self.point_items}
        shape = planner_shape(trigger, labels)
        blocks = [
            ("system", planner_system()),
            ("goal", self._goal_lines()),
            ("situation", self._situation_lines(trigger=trigger,
                                               include_tools=True)),
            ("local_map", self.local_map.splitlines()),
            ("points", ["== POINTS ==", *self.points]),
        ]
        if self.failed_plans:
            blocks.append(("failed", ["== FAILED PLANS (since last progress) ==",
                                      *self.failed_plans]))
        blocks += [
            ("known", ["== KNOWN ==", *self.known]),
            ("journal", ["== TEXT READ ==", *self.journal]),
            ("recent", self._recent_lines(False)),
            ("shape", ["== REPLY SHAPE ==", shape]),
        ]
        return self._render(blocks)


@dataclass
class Rendered:
    text: str
    block_tokens: dict[str, int]
    total_tokens: int
    prompt_version: str
