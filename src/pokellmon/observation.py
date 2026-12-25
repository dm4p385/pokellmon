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
from .plan import Plan, named_places
from .state import NEW_GAME, status_label
from .prompts import (CATCH_HELP, GAME_GOAL, GOAL, MAX_PLAN_STEPS, MAX_SUBGOALS,
                      PLANNER_TRIGGERS, PROMPT_VERSION, STATUS_HELP, TOOL_SETS,
                      executor_system, planner_system, signature)
from .target import KIND_WORDS, checklist_lines, unchecked_labels
from .world import WorldMemory
from . import loop

CAPS = {
    "system": 540,
    "goal": 250,
    "notes": 520,  # ten notes of at most 160 characters
    "thread": 700,  # six planner turns with what came of each
    "situation": 360,
    "local_map": 500,
    "points": 640,  # a full lab: nine quoted people, then its doors
    "history": 160,
    "known": 600,
    "walked": 500,
    "journal": 300,
    "clues": 600,
    "recent": 250,
}
TOTAL_CAP = sum(CAPS.values())
TRAVEL_CAP = 400  # the extra block of RunConfig.travel
# RunConfig.own_plan: room to reason over what was read and where it was.
OWN_PLAN_CAPS = {"plan": 450, "thread": 900, "points": 900, "known": 800,
                 "walked": 800, "journal": 900, "clues": 900}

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


# Short, stable status tokens for the prompt (RunConfig.show_status). The long
# labels come from state.status_label; TOXIC is a poison variant and FNT is
# shown at 0 HP, when no status is meaningful any more.
STATUS_TOKENS = {"SLEEP": "SLP", "POISON": "PSN", "BURN": "BRN",
                 "FREEZE": "FRZ", "PARALYSIS": "PAR", "TOXIC": "TOX"}


def status_token(mon: dict) -> str:
    """The short status token of a party or battle mon, or "" when clear."""
    if mon.get("hp", 1) <= 0:
        return "FNT"
    label = mon.get("status_label")
    if not label:
        label = status_label(mon.get("status", 0))
    return STATUS_TOKENS.get(label, "")


def _caps(show_status: bool, field_items: bool = False,
          show_catch_info: bool = False,
          travel: bool = False) -> dict[str, int]:
    """The block caps; the status key and the use_item line need room in the
    system block."""
    caps = dict(CAPS)
    if show_status:
        caps["system"] += estimate_tokens(STATUS_HELP)
    if field_items:
        caps["system"] += 80
    if show_catch_info:
        caps["system"] += estimate_tokens(CATCH_HELP)
        caps["situation"] += 80
    if travel:
        caps["travel"] = TRAVEL_CAP
    return caps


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


def _active_party_index(party: list[dict], active: dict | None) -> int | None:
    """The party slot the battle's active player mon was copied from."""
    if not active:
        return None
    matches = [index for index, mon in enumerate(party)
               if (mon.get("species"), mon.get("level"))
               == (active.get("species"), active.get("level"))]
    if not matches:
        return None
    for index in matches:
        mon = party[index]
        if (mon.get("hp"), mon.get("max_hp")) == (
                active.get("hp"), active.get("max_hp")):
            return index
    return matches[0]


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
    checklist: list[str]
    target_line: str
    objective: str
    notes: list[str]
    intent: str
    history: list[str]
    named: list[str]
    loop_line: str
    trail: str
    point_items: list[dict]
    progress: str
    known: list[str]
    failures: list[str]
    journal: list[str]
    clues: list[str]
    recent: list[str]
    strategy: str = ""
    enemy: str = ""
    # A screen the situation alone does not describe (an intro menu, the
    # naming keyboard): the game's own words.
    screen: str = ""
    money: int | None = None  # RunConfig.shop
    prompt_version: str = PROMPT_VERSION
    caps: dict[str, int] = field(default_factory=lambda: dict(CAPS))
    plan_obj: Plan | None = None
    # TEXT READ for the prompt: entries whose words are not already in CLUES.
    thread: list[str] = field(default_factory=list)
    text_read_prompt: list[str] = field(default_factory=list)
    facts: bool = False  # RunConfig.facts_not_verdicts
    show_status: bool = False  # RunConfig.show_status
    field_items: bool = False  # RunConfig.field_items
    show_move_types: bool = False  # RunConfig.show_move_types
    game_primer: bool = False  # RunConfig.game_primer
    show_catch_info: bool = False  # RunConfig.show_catch_info
    catch_info: list[str] = field(default_factory=list)
    walked: list[str] = field(default_factory=list)  # RunConfig.travel_memory
    # RunConfig.travel: visited places that can be walked to, nearest first;
    # None when the switch is off.
    travel: list[str] | None = None
    # RunConfig.own_plan: the model's plan lines, when they were written, and
    # whether this is a thinking turn; None when the switch is off.
    own_plan: list[str] | None = None
    own_plan_written: str = ""
    think: bool = False
    names_shown: int = 0  # POKELLMON_NPC_NAMES names rendered in this prompt

    @classmethod
    def from_state(cls, state: dict, world: WorldMemory,
                   journal: Journal | None = None, step: int = 0,
                   recent: list[str] | None = None,
                   failures: dict[str, list[str]] | None = None,
                   subgoals: list[str] | None = None,
                   plan: list[str] | None = None,
                   plan_obj: Plan | None = None,
                   progress: str = "",
                   target: dict | None = None,
                   objective: str = "", notes: list[str] | None = None,
                   thread: list[str] | None = None,
                   objective_clue: str = "",
                   intent: str = "",
                   history: list[str] | None = None,
                   loop_line: str = "", trail: str = "",
                   show_status: bool = False,
                   field_items: bool = False,
                   show_move_types: bool = False,
                   game_primer: bool = False,
                   show_catch_info: bool = False,
                   travel_memory: bool = False,
                   travel: list[str] | None = None) -> "Observation":
        situation = state["situation"]
        # The party screen's tools are for the in-battle screen; the field
        # party menu (opened from the start menu) keeps none.
        tools = TOOLS.get(situation, [])
        if situation == "party_menu" and not state["in_battle"]:
            tools = []
        battle = state.get("battle")
        # In battle the game updates gBattleMons, not the party records, so
        # the active mon's status is read from the battle struct (pret
        # battle_main.c copies it back only on REQUEST_STATUS_BATTLE).
        active = battle.get("player") if state.get("in_battle") else None
        active_index = _active_party_index(state["party"], active)
        party = []
        for index, mon in enumerate(state["party"]):
            moves = " | ".join(
                f"{move['name']} {move['pp']}/{move['max_pp']}"
                + (f" {move['type']}" if show_move_types
                   and move.get("type") else "")
                for move in mon["moves"])
            line = (f"{mon_label(mon)} Lv{mon['level']} "
                    f"HP {mon['hp']}/{mon['max_hp']}")
            if show_status:
                shown = mon
                if index == active_index:
                    shown = {**mon,
                             "status": active.get("status", 0),
                             "status_label": active.get("status_label")}
                token = status_token(shown)
                if token:
                    line += f" {token}"
            party.append(line + (f" | {moves}" if moves else ""))
        bag = []
        for pocket in ("items", "key_items", "poke_balls", "tm_hm", "berries"):
            for slot in state["bag"].get(pocket, []):
                bag.append(f"{slot['name']} x{slot['quantity']}")
        badges = sum(1 for flag in state["badges"] if flag)
        key = (state["map_group"], state["map_num"])
        location = (state["map_name"]
                    if key in world.visited or state["map_name"] == NEW_GAME
                    else "unknown")
        enemy = ""
        catch_info = []
        if battle and battle.get("enemy"):
            foe = battle["enemy"]
            percent = 100 * foe["hp"] // max(1, foe["max_hp"])
            enemy = f"Enemy: {foe['name']} Lv{foe['level']} HP {percent}%"
            if show_catch_info:
                label = foe.get("status_label") or status_label(
                    foe.get("status", 0))
                enemy += f" {STATUS_TOKENS.get(label, 'OK')}"
            elif show_status:
                token = status_token(foe)
                if token:
                    enemy += f" {token}"
        if show_catch_info and battle:
            trainer = bool(battle.get("trainer"))
            catch_info.append(
                "CATCH: " + ("trainer battle (balls are blocked)"
                             if trainer else "wild battle"))
            balls = state["bag"].get("poke_balls", [])
            catch_info.append(
                "CATCH balls: " + (", ".join(
                    f"{slot['name']} x{slot['quantity']}" for slot in balls)
                    if balls else "none"))
            size = len(state["party"])
            catch_info.append(
                f"CATCH party: {size}/6"
                + (" (full; catches go to the PC)" if size >= 6
                   else " (catches join the party)"))
            foe = battle.get("enemy")
            if foe:
                caught = battle.get("enemy_caught")
                if caught is not None:
                    catch_info.append(
                        f"CATCH enemy: {foe['name']} "
                        + ("already caught" if caught else "not yet caught"))
        visited = [MAPS[key]["name"] for key in sorted(world.visited) if key in MAPS]
        tried = (failures or {}).get(state["map_name"], [])
        text_read = []
        text_read_new = []
        if journal is not None:
            clue_words = [" ".join(clue["text"].split()).lower()
                          for clue in journal.clues]
            for _score, entry in journal.retrieve(
                    state, step, field_only=not state["in_battle"]):
                text_read.append(f"[{entry.map}] {entry.text}")
                words = " ".join(entry.text.split()).lower()
                if not any(words in clue for clue in clue_words):
                    text_read_new.append(text_read[-1])
        if plan_obj is not None:
            subgoals = [subgoal.text for subgoal in plan_obj.subgoals]
            plan = list(plan_obj.steps)
        local_map = world.render(state)
        point_items = world.points(state)
        points = world.point_lines(state)
        target_line = ""
        # Only choose() answers a yes/no box: a place to walk to there only
        # invites talk_to (qwen35_9b_v030 step 308).
        if target is not None and situation != "choice":
            kind = KIND_WORDS.get(target.get("kind", ""), target.get("kind", ""))
            tile = target.get("tile")
            pos = f" ({tile[0]},{tile[1]})" if tile else ""
            status = target.get("status", "open")
            then = target.get("then") or []
            target_label = target.get("label", "")
            if target.get("kind") == "npc":
                shown = world.render_name(world.key(state), target_label)
                if shown:
                    target_label = f"{target_label} ({shown})"
            target_line = (f"TARGET: {target_label} · {kind}{pos} · "
                           f"{status} · done when: {target.get('done', '')}"
                           + (f" · then: {', '.join(then)}" if then else ""))
        known = [f"Visited: {', '.join(visited)}",
                 "Tried and failed here: " + ("; ".join(tried) if tried else "none")]
        known.extend(world.edge_fact_lines(state))
        here = (state["map_group"], state["map_num"])
        elsewhere = [f"{MAPS[key]['name']}: {', '.join(labels)}"
                     for key in sorted(world.visited)
                     if key != here and key in MAPS
                     for labels in [unchecked_labels(world, key)] if labels]
        if elsewhere:
            # Facts, not verdicts: the points have not been checked, which is
            # not the same as the harness marking them done.
            known.append(("Not yet checked on other maps: " if world.facts
                          else "Not done on other maps: ")
                         + "; ".join(elsewhere))
        return cls(
            goal=GAME_GOAL if game_primer else GOAL,
            subgoals=subgoals or [],
            plan=plan or [],
            situation=situation,
            tools=tools,
            location=location,
            position=(state["x"], state["y"]),
            party=party,
            bag=bag,
            badges=badges,
            local_map=local_map,
            points=points,
            checklist=checklist_lines(state, world),
            target_line=target_line,
            objective=objective,
            notes=list(notes or []),
            thread=list(thread or []),
            intent=intent,
            history=history or [],
            named=sorted(named_places(world, journal)),
            loop_line=loop_line,
            trail=world.trail_line(state),
            point_items=point_items,
            progress=progress,
            known=known,
            failures=tried,
            journal=text_read,
            text_read_prompt=text_read_new,
            clues=(journal.clue_lines(world)
                   if journal is not None else []),
            recent=(recent or [])[-6:],
            strategy=(plan_obj.strategy if plan_obj is not None else ""),
            enemy=enemy,
            caps=_caps(show_status, field_items, show_catch_info,
                       travel is not None),
            plan_obj=plan_obj,
            facts=world.facts,
            show_status=show_status,
            field_items=field_items,
            game_primer=game_primer,
            show_catch_info=show_catch_info,
            catch_info=catch_info,
            walked=world.walked_lines(state) if travel_memory else [],
            travel=travel,
        )

    def _goal_lines(self) -> list[str]:
        lines = ["== GOAL ==", self.goal]
        if self.objective:
            lines.append(f"OBJECTIVE: {self.objective}")
        if self.target_line:
            lines.append(self.target_line)
        if self.intent and not self.objective:
            lines.append(f"INTENT: {self.intent}")
        # Read-only fallback for logs recorded before 0.9.
        if not self.target_line and self.plan_obj is not None:
            if self.plan_obj.strategy:
                lines.append("== STRATEGY (advisory) ==")
                lines.append(self.plan_obj.strategy.strip())
            if self.plan_obj.subgoals:
                lines.append("== SUBGOALS ==")
                lines += [subgoal.render() for subgoal in self.plan_obj.subgoals]
            if self.plan_obj.steps:
                lines.append("== PLAN (advisory) ==")
                lines += [f" {index}. {step.render()}"
                          for index, step in
                          enumerate(self.plan_obj.steps[:MAX_PLAN_STEPS], 1)]
        return lines

    def _situation_lines(self, trigger: str | None = None,
                         include_tools: bool = False) -> list[str]:
        lines = ["== SITUATION =="]
        if trigger is not None:
            lines.append(f"Trigger: {trigger}")
        lines = ["== SITUATION =="]
        if trigger is not None:
            lines.append(f"Trigger: {trigger}")
        lines += [
            f"Situation: {self.situation}",
            f"Location: {self.location} ({self.position[0]}, {self.position[1]})",
        ]
        if self.catch_info:
            # Keep battle/catch facts ahead of the (possibly capped) party
            # and bag lines so a full party or 30-item bag cannot hide them.
            if self.enemy:
                lines.append(self.enemy)
            lines.extend(self.catch_info)
        lines += [
            "Party: " + ("; ".join(self.party) if self.party else "none"),
            "Bag: " + (", ".join(self.bag) if self.bag else "empty"),
            f"Badges: {self.badges}",
        ]
        if self.money is not None:
            lines.append(f"Money: {self.money}")
        if include_tools:
            lines.append("Tools: " + (
                ", ".join(signature(name) for name in self.tools)
                if self.tools else "none"))
        if self.progress:
            lines.append(self.progress)
        if self.trail:
            lines.append(self.trail)
        if self.enemy and not self.catch_info:
            lines.append(self.enemy)
        if self.screen:
            lines.append(self.screen)
        return lines

    def _render(self, blocks: list[tuple[str, list[str]]]) -> "Rendered":
        rendered = []
        block_tokens = {}
        dropped = {}
        total_cap = TOTAL_CAP + self.caps.get("travel", 0)
        if self.own_plan is not None:
            total_cap = sum(self.caps.values())
        for name, lines in blocks:
            if name == "system":
                # Fixed instructions, never cut: a cap here once dropped the
                # last rules (use_item) from every prompt with the primer.
                text = "\n".join(lines)
                total_cap += max(0, estimate_tokens(text) - CAPS["system"])
            elif name in ("recent", "clues", "thread", "history"):
                # Keep the newest lines: a capped clue list must not hide the
                # clue just heard, nor a capped thread the last plan.
                text = _fit_tail(lines[1:], self.caps.get(name, 10000))
                text = "\n".join([lines[0], text]) if text else lines[0]
            else:
                text = _fit(lines, self.caps.get(name, 10000))
            block_tokens[name] = estimate_tokens(text) if text else 0
            rendered.append(text)
            lost = len("\n".join(lines)) - len(text)
            if lost > 0:
                dropped[name] = lost
        text = "\n\n".join(rendered)
        # If separators push the total over, drop the lowest-priority block.
        while estimate_tokens(text) > total_cap and len(rendered) > 1:
            name = blocks[len(rendered) - 1][0]
            dropped[name] = len("\n".join(blocks[len(rendered) - 1][1]))
            rendered.pop()
            text = "\n\n".join(rendered)
        return Rendered(text=text, block_tokens=block_tokens,
                        total_tokens=estimate_tokens(text),
                        prompt_version=self.prompt_version, dropped=dropped)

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
            ("system", executor_system(self.tools, self.show_status,
                                       self.show_catch_info)),
            ("goal", self._goal_lines()),
            ("situation", self._situation_lines()),
            ("local_map", self.local_map.splitlines()),
            ("points", ["== CHECKLIST ==", *self.checklist]),
            ("known", ["== KNOWN ==", *self.known]),
            ("journal", ["== TEXT READ ==", *self.text_read_prompt]),
            ("clues", ["== CLUES ==", *self.clues]),
            ("recent", self._recent_lines(True)),
        ])

    def render_planner(self, trigger: str = "start") -> "Rendered":
        if trigger not in PLANNER_TRIGGERS:
            raise ValueError(f"unknown planner trigger {trigger!r}")
        if self.own_plan is not None:
            return self._render_own_plan(trigger)
        blocks = [
            ("system", planner_system(self.facts, self.show_status,
                                      self.field_items, self.game_primer,
                                      self.travel is not None)),
            ("goal", self._goal_lines()),
            ("notes", ["== NOTES ==", *(self.notes or ["- none yet"])]),
            ("thread", ["== YOUR LAST PLANS ==",
                        *(self.thread or ["- none yet"])]),
            ("situation", self._situation_lines(trigger=trigger,
                                               include_tools=True)),
            ("local_map", self.local_map.splitlines()),
            ("points", ["== CHECKLIST ==", *self.checklist]),
            ("history", ["== TARGET HISTORY ==",
                         *(self.history or ["- none yet"])]),
            ("known", ["== KNOWN ==", *self.known]),
            *([("walked", ["== WAYS YOU HAVE WALKED ==", *self.walked])]
              if self.walked else []),
            *([("travel", ["== PLACES YOU CAN TRAVEL TO ==",
                           *(f"- {name}" for name in self.travel)])]
              if self.travel else []),
            ("journal", ["== TEXT READ ==", *self.text_read_prompt]),
            ("clues", ["== CLUES ==", *self.clues]),
            ("recent", self._recent_lines(False)),
        ]
        return self._render(blocks)

    def _render_own_plan(self, trigger: str) -> "Rendered":
        """The one page of RunConfig.own_plan; the turn's own instruction
        comes last."""
        self.caps = {**self.caps, **OWN_PLAN_CAPS}
        return self._render([
            ("system", loop.system(self.field_items, [
                *([loop.SHOP_LINE] if self.money is not None else []),
                *([STATUS_HELP] if self.show_status else [])])),
            ("goal", ["== GOAL ==", GAME_GOAL]),
            ("plan", loop.plan_block(self.own_plan, self.own_plan_written)),
            ("notes", ["== NOTES ==", *(self.notes or ["- none yet"])]),
            ("thread", ["== YOUR LAST PLANS ==",
                        *(self.thread or ["- none yet"])]),
            ("situation", self._situation_lines(trigger=trigger)),
            ("local_map", self.local_map.splitlines()),
            ("points", ["== CHECKLIST ==", *self.checklist]),
            ("known", ["== KNOWN ==", *self.known]),
            ("walked", ["== WAYS YOU HAVE WALKED ==",
                        *(self.walked or ["- none yet"])]),
            ("travel", ["== PLACES YOU CAN TRAVEL TO ==",
                        *(f"- {name}" for name in self.travel or ["none yet"])]),
            ("journal", ["== TEXT READ ==", *self.text_read_prompt]),
            ("clues", ["== CLUES ==", *self.clues]),
            ("turn", ["== THIS TURN ==",
                      loop.THINK_TURN if self.think else loop.QUICK_TURN]),
        ])


@dataclass
class Rendered:
    text: str
    block_tokens: dict[str, int]
    total_tokens: int
    prompt_version: str
    # Characters each block lost to its cap, by block name.
    dropped: dict[str, int] = field(default_factory=dict)
