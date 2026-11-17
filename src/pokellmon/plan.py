"""H4 plan structures and the fixed subgoal-check menu.

A plan is a strategy paragraph, advisory steps and subgoals. Hard checks come
from a fixed menu, so the model cannot invent a scoreboard. An ``advisory``
subgoal is an intention the harness cannot verify: it is never marked done.
There is no free-form ``note()``; the strategy is planner-owned prose, not a
tool.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .journal import Journal
from .maps import MAPS
from .prompts import GOAL
from .world import WorldMemory

ADVISORY = "advisory"

# Fixed hard-check menu and the scoreboard. ``arg`` is None for checks that
# take no argument. Advisory is an allowed check value but not a hard check.
CHECK_MENU = {
    "reach_map": {"arg": "place name", "help": "the current map is the named place"},
    "reach_new_map": {"arg": None, "help": "a map not visited when the plan was made"},
    "have_item": {"arg": "item name", "help": "the bag holds at least one"},
    "badge_count": {"arg": "badge count", "help": "at least that many badges"},
    "talked_to": {"arg": "character name", "help": "this character has been talked to"},
    "party_hp_full": {"arg": None, "help": "every party member is at full HP"},
    "battle_won": {"arg": None, "help": "at least one battle has been won"},
}
ALL_CHECKS = (*CHECK_MENU, ADVISORY)


@dataclass
class Subgoal:
    text: str
    check: str
    arg: str | int | None = None
    target: str | None = None
    done: bool = False

    @property
    def advisory(self) -> bool:
        return self.check == ADVISORY

    def render(self) -> str:
        suffix = f" -> {self.target}" if self.target else ""
        if self.advisory:
            return f"[advisory] {self.text}{suffix}"
        return f"[{'done' if self.done else 'open'}] {self.text}{suffix}"

    def to_dict(self) -> dict:
        out = {"text": self.text, "check": self.check}
        if self.arg is not None:
            out["arg"] = self.arg
        if self.target is not None:
            out["target"] = self.target
        if self.advisory:
            out["done"] = False
        else:
            out["done"] = self.done
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "Subgoal":
        return cls(text=data["text"], check=data["check"],
                   arg=data.get("arg"), target=data.get("target"),
                   done=bool(data.get("done", False)))


@dataclass
class Plan:
    goal: str = GOAL
    strategy: str = ""
    subgoals: list[Subgoal] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    what_changed: str = ""
    # Map names visited when the plan was made; reach_new_map compares to this.
    maps_at_plan: set[str] = field(default_factory=set)

    def refresh(self, ctx: "CheckContext") -> list[Subgoal]:
        """Recompute hard statuses and return hard subgoals newly done.

        Advisory subgoals are never marked done and never appear in the result,
        so they cannot trigger a ``subgoal done`` replan.
        """
        newly_done: list[Subgoal] = []
        for subgoal in self.subgoals:
            if subgoal.advisory:
                subgoal.done = False
                continue
            was_done = subgoal.done
            subgoal.done = check_subgoal(
                subgoal, ctx, maps_at_plan=self.maps_at_plan or ctx.maps_at_plan)
            if subgoal.done and not was_done:
                newly_done.append(subgoal)
        return newly_done

    def to_dict(self) -> dict:
        return {"goal": self.goal,
                "strategy": self.strategy,
                "subgoals": [subgoal.to_dict() for subgoal in self.subgoals],
                "plan": list(self.steps),
                "what_changed": self.what_changed,
                "maps_at_plan": sorted(self.maps_at_plan)}

    @classmethod
    def from_dict(cls, data: dict) -> "Plan":
        plan = cls(goal=data.get("goal", GOAL),
                   strategy=data.get("strategy", ""),
                   steps=list(data.get("plan", [])),
                   what_changed=data.get("what_changed", ""),
                   maps_at_plan=set(data.get("maps_at_plan", [])))
        for item in data.get("subgoals", []):
            subgoal = Subgoal.from_dict(item)
            if subgoal.advisory:
                # Advisory subgoals stay advisory on load.
                subgoal.done = False
            plan.subgoals.append(subgoal)
        return plan


@dataclass
class CheckContext:
    """The state a check may read. Only harness memory and the game state."""

    state: dict
    world: WorldMemory | None = None
    talked_to: set[str] = field(default_factory=set)
    battles_won: int = 0
    maps_at_plan: set[str] = field(default_factory=set)


def _same(left: str, right: str) -> bool:
    return left.strip().upper() == right.strip().upper()


def _bag_items(state: dict) -> list[str]:
    names = []
    for pocket in ("items", "key_items", "poke_balls", "tm_hm", "berries"):
        for slot in state["bag"].get(pocket, []):
            if slot["quantity"] > 0:
                names.append(slot["name"])
    return names


def check_subgoal(subgoal: Subgoal, ctx: CheckContext,
                  maps_at_plan: set[str] | None = None) -> bool:
    """Evaluate one menu check. Unknown checks are false, not errors."""
    state = ctx.state
    check = subgoal.check
    arg = subgoal.arg
    if check == ADVISORY:
        return False
    if check == "reach_map":
        return isinstance(arg, str) and _same(state["map_name"], arg)
    if check == "reach_new_map":
        planned = maps_at_plan if maps_at_plan is not None else ctx.maps_at_plan
        if not planned:
            # The runner records the maps visited when the plan was made.
            return False
        return not any(_same(state["map_name"], name) for name in planned)
    if check == "have_item":
        return isinstance(arg, str) and any(
            _same(name, arg) for name in _bag_items(state))
    if check == "badge_count":
        return isinstance(arg, int) and sum(1 for flag in state["badges"] if flag) >= arg
    if check == "talked_to":
        return isinstance(arg, str) and any(_same(name, arg) for name in ctx.talked_to)
    if check == "party_hp_full":
        party = state["party"]
        return bool(party) and all(mon["hp"] == mon["max_hp"] for mon in party)
    if check == "battle_won":
        return ctx.battles_won >= 1
    return False


def named_places(world: WorldMemory, journal: Journal | None = None) -> set[str]:
    """Places an in-game source has named: visited maps and text read.

    A map name counts once the player has been there (the game labels it on
    entry). A name in the journal counts because a sign or a character said it.
    """
    names = {MAPS[key]["name"] for key in world.visited if key in MAPS}
    if journal is not None:
        for entry in journal.entries:
            text = entry.text.upper()
            for key, data in MAPS.items():
                if data["name"].upper() in text:
                    names.add(MAPS[key]["name"])
    return names
