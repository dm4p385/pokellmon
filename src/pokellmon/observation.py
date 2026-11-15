"""H3 Observation object and text renderer.

The renderer reads only the dataclass fields; no emulator or raw state access.
Enemy HP is shown as a percentage; enemy moves and PP are never included.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .journal import Journal
from .maps import MAPS
from .world import WorldMemory

PROMPT_VERSION = "0.1-provisional"
GOAL = "Earn your first gym badge."
CAPS = {
    "system": 400,
    "goal": 250,
    "situation": 300,
    "local_map": 500,
    "known": 150,
    "journal": 300,
    "recent": 250,
}
TOTAL_CAP = sum(CAPS.values())

TOOLS = {
    "free": ["walk_to(x,y)", "walk_to_map(name)", "interact()", "face(dir)"],
    "battle_menu": ["fight(slot)", "switch(slot)", "use_item(item,target)", "run()"],
    "battle_moves": ["fight(slot)"],
    "battle": ["advance()"],
    "dialogue": ["advance()"],
    "choice": ["choose(yes|no)"],
    "menu": [],
    "party_menu": [],
    "bag_menu": [],
}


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
    known: list[str]
    failures: list[str]
    journal: list[str]
    recent: list[str]
    enemy: str = ""
    prompt_version: str = PROMPT_VERSION
    caps: dict[str, int] = field(default_factory=lambda: dict(CAPS))

    @classmethod
    def from_state(cls, state: dict, world: WorldMemory,
                   journal: Journal | None = None, step: int = 0,
                   recent: list[str] | None = None,
                   failures: dict[str, list[str]] | None = None,
                   subgoals: list[str] | None = None,
                   plan: list[str] | None = None) -> "Observation":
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
            local_map=world.render(state),
            known=[f"Visited: {', '.join(visited)}",
                   "Tried and failed here: " + ("; ".join(tried) if tried else "none")],
            failures=tried,
            journal=text_read,
            recent=(recent or [])[-6:],
            enemy=enemy,
            caps=dict(CAPS),
        )

    def render(self) -> "Rendered":
        blocks = [
            ("system", [f"prompt_version {self.prompt_version}"]),
            ("goal", ["== GOAL ==", self.goal, "== SUBGOALS ==",
                      *(["- " + item for item in self.subgoals] or ["- none yet"]),
                      "== PLAN ==",
                      *([" - " + item for item in self.plan] or ["- none yet"])]),
            ("situation", [
                "== SITUATION ==",
                f"Situation: {self.situation}",
                f"Location: {self.location} ({self.position[0]}, {self.position[1]})",
                "Party: " + ("; ".join(self.party) if self.party else "none"),
                "Bag: " + (", ".join(self.bag) if self.bag else "empty"),
                f"Badges: {self.badges}",
                "Tools: " + (", ".join(self.tools) if self.tools else "none"),
                *([self.enemy] if self.enemy else []),
            ]),
            ("local_map", self.local_map.splitlines()),
            ("known", ["== KNOWN ==", *self.known]),
            ("journal", ["== TEXT READ ==", *self.journal]),
            ("recent", ["== RECENT ==", *self.recent]),
        ]
        rendered = []
        block_tokens = {}
        for name, lines in blocks:
            text = _fit_tail(lines, self.caps.get(name, 10000)) if name == "recent" \
                else _fit(lines, self.caps.get(name, 10000))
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


@dataclass
class Rendered:
    text: str
    block_tokens: dict[str, int]
    total_tokens: int
    prompt_version: str
