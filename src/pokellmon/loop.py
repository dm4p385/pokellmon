"""RunConfig.own_plan: the player keeps a written plan and thinks when it must.

One model plays. Every turn it reads the page and names the next target; code
walks there. It keeps its own PLAN (a few goals, the first is the current one)
that comes back on every page. When something new happened it gets a thinking
turn, with no word cap; otherwise a quick turn that carries on with the plan.
A quick turn may answer THINK to ask for a thinking turn.

The texts here name no place, person, item or route of any game.
"""

from __future__ import annotations

import re

from .prompts import GAME_PRIMER, PROMPT_VERSION

PLAN_LINES = 8
PLAN_LINE_MAX = 200
# What makes a turn a thinking turn; the rest carry on with the plan.
THINK_TRIGGERS = {"start", "new text", "target_blocked", "expired", "stall",
                  "whiteout"}
# Qwen3.5's own settings for thinking; a cold one repeats itself.
THINK_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20,
                  "presence_penalty": 1.5}
THINK_EVERY = 10  # quick turns in a row before the plan gets another look

SYSTEM = [
    "You are playing Pokemon FireRed. You make every decision: where to go, whom to talk to, what to do about what you learn. Code only walks and presses the buttons for the target you name.",
    "Each turn you read this page and name the next target. You are asked again when it is reached, when a battle or someone's words stop you on the way, or when it cannot be reached.",
    "",
    "YOUR PLAN is yours: the goals you see ahead, in order, the first being what you are doing now. It is shown to you every turn, so it is how you remember what you are doing and why. Rewrite it whenever something changes it. Look as far ahead as you can, and say how you will know each goal is done.",
    "",
    "WHEN SOMETHING NEW HAPPENS, work out what it means before you choose:",
    "- What did the last person or sign tell you? Does someone want something, offer something, or stop you?",
    "- If a way is blocked, what would open it? Have you met anyone, or been anywhere, that has to do with it? If not, which places have you not looked at yet?",
    "- What do you carry, who is it for, and where did you meet them or hear of them?",
    "- Is your party fit for what comes next? If not, heal or train first.",
    "- Has what you are doing now brought anything new lately? If not, do something else.",
    "",
    "TARGETS you can name:",
    "- a label from CHECKLIST on this map (not a blocked edge): a person N, a sign S, a door D, a map edge X, or an unseen area E.",
    '- any tile you have seen on the map grid, as "(x, y)": you walk to it.',
    '- the full name of a place under PLACES YOU CAN TRAVEL TO, for example set_target("<place>"): you walk there by the way you know.',
    "A map you have not been to is reached through the door or edge that leads to it. Labels are numbered per map: the same label is another point on another map. You may name up to three targets, taken in turn; a later one is looked up on the map you are on by then.",
    "",
    *(line for line in GAME_PRIMER if "set_objective" not in line),
]
FORMAT = [
    "REPLY FORMAT",
    "One line saying what you make of the situation. Then, only if your plan changes, the whole new plan:",
    "PLAN:",
    "1. <what you are doing now> - done when <what you will see>",
    "2. <next goal> - done when <...>",
    'You may add note("<text>") for a fact you will need later (at most 160 characters; your last 10 are kept).',
    'The last line is always set_target("<label, place or (x, y)>"), or set_target("<first>", "<second>", "<third>").',
]
ITEM_LINE = ('Before set_target you may write use_item("<ITEM NAME>", <party '
             "slot 1-6>) to use a bag item on that party member; its result "
             "is shown in YOUR LAST PLANS.")
QUICK_TURN = ("Carry on with your plan: name the next target for its first "
              "goal, or rewrite the plan if that goal is done. If you are not "
              "sure what to do, reply with the one word THINK and you will "
              "get time to think.")
THINK_TURN = ("Something changed or your plan needs a look. Think it through "
              "as long as you need, then reply in the format above.")

_HEAD = re.compile(r"^[#*\s]*(?:YOUR |NEW )?PLAN\s*:?[*\s]*$", re.IGNORECASE)
_ITEM = re.compile(r"^(?:[-*]\s+|\**\d+\s*[.)]\**\s*)(.+)$")
_CALL = re.compile(r"^\W*(set_target|note|use_item|set_objective)\s*\(")


def system(field_items: bool = False, extra: list[str] = ()) -> list[str]:
    lines = [f"prompt_version {PROMPT_VERSION}", "", *SYSTEM, "", *FORMAT]
    if field_items:
        lines.append(ITEM_LINE)
    return [*lines, *extra]


def plan_block(lines: list[str], written: str) -> list[str]:
    if not lines:
        return ["== YOUR PLAN ==", "- none yet: write one"]
    return [f"== YOUR PLAN == (written {written})",
            *(f"{number}. {line}" for number, line in enumerate(lines, 1))]


def split_plan(text: str) -> tuple[list[str], str]:
    """Take the PLAN block out of a reply: (its lines, the rest). A plan is
    never refused; it is the model's own memory. Too many or too long lines
    are cut."""
    goals: list[str] = []
    rest: list[str] = []
    inside = False
    for raw in str(text).splitlines():
        line = raw.strip()
        if _HEAD.match(line):
            inside, goals = True, []
            continue
        if inside:
            if not line:
                continue
            item = _ITEM.match(line)
            if item and not _CALL.match(line):
                goals.append(item.group(1).strip().strip("*")[:PLAN_LINE_MAX])
                continue
            inside = False
        rest.append(raw)
    return goals[:PLAN_LINES], "\n".join(rest)


def wants_to_think(text: str) -> bool:
    return str(text).strip().strip('."*`').upper() in ("THINK", "THINK()")


def split_thought(text: str) -> tuple[str, str]:
    """(thought, answer) of a raw reply from a thinking turn."""
    if "</think>" in text:
        thought, answer = text.rsplit("</think>", 1)
        return thought.replace("<think>", "", 1).strip(), answer.strip()
    return "", text
