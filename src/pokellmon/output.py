"""H4 output parsing and validation: one tool call per step.

A reply is a single call such as ``walk_to(12, 27)``. Every rejection returns
an ``error: ...`` string that the model sees as the next step's result. The
planner reply is JSON and is validated against the fixed check menu.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .plan import (ADVISORY, ALL_CHECKS, CHECK_MENU, STEP_CHECKS, Plan,
                   Step, Subgoal)
from .target import KIND_WORDS
from .prompts import (GOAL, MAX_PLAN_STEPS, MAX_SUBGOALS,
                      STRATEGY_MAX_CHARS, TOOL_SPECS)

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
INTEGER = re.compile(r"-?[0-9]+\Z")
BARE = re.compile(r"[A-Za-z_][A-Za-z0-9_'.\- ]*\Z")
ANY_CALL = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\s*\(")


class OutputError(ValueError):
    """A malformed reply. The message is returned with an ``error:`` prefix."""


@dataclass
class ToolCall:
    name: str
    args: list = field(default_factory=list)

    def render(self) -> str:
        parts = []
        for arg in self.args:
            if isinstance(arg, str):
                parts.append('"' + arg.replace('"', '\\"') + '"')
            else:
                parts.append(str(arg))
        return f"{self.name}({', '.join(parts)})"


def _short(text: str, limit: int = 40) -> str:
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[:limit] + "..."
    return repr(text)


def _split_args(inner: str) -> list[str]:
    tokens: list[str] = []
    current: list[str] = []
    quote: str | None = None
    for char in inner:
        if quote is not None:
            current.append(char)
            if char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
            current.append(char)
            continue
        if char == ",":
            tokens.append("".join(current))
            current = []
            continue
        current.append(char)
    if quote is not None:
        raise OutputError("unterminated string in the tool call")
    tokens.append("".join(current))
    if len(tokens) == 1 and not tokens[0].strip():
        return []
    return tokens


def _arg(token: str, position: int):
    token = token.strip()
    if not token:
        raise OutputError(f"empty argument {position} in the tool call")
    if token[0] in "\"'":
        if len(token) < 2 or token[-1] != token[0]:
            raise OutputError("unterminated string in the tool call")
        return token[1:-1]
    if INTEGER.match(token):
        return int(token)
    if BARE.match(token):
        return token
    raise OutputError(f"argument {position} must be a quoted string, an integer "
                      f"or a bare word, got {token!r}")


def _closing_paren(text: str, open_index: int) -> int | None:
    quote: str | None = None
    for index in range(open_index + 1, len(text)):
        char = text[index]
        if quote is not None:
            if char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
            continue
        if char == ")":
            return index
    if quote is not None:
        raise OutputError("unterminated string in the tool call")
    return None


def parse_tool_call(text: str) -> ToolCall:
    """Parse exactly one call. Raises OutputError with a model-facing message."""
    stripped = text.strip()
    if not stripped:
        raise OutputError("empty reply; expected one tool call, for example "
                          "walk_to(12, 27)")
    match = NAME.match(stripped)
    if match is None:
        raise OutputError(f"expected one tool call like walk_to(12, 27), got "
                          f"{_short(stripped)}")
    name = match.group(0)
    index = match.end()
    while index < len(stripped) and stripped[index] in " \t":
        index += 1
    if index >= len(stripped) or stripped[index] != "(":
        if "(" not in stripped:
            raise OutputError("expected one tool call like walk_to(12, 27), "
                              f"got {_short(stripped)}")
        raise OutputError(f"expected '(' after the tool name {name!r}")
    close = _closing_paren(stripped, index)
    if close is None:
        raise OutputError("missing ')' in the tool call")
    inner = stripped[index + 1:close]
    args = [_arg(token, position)
            for position, token in enumerate(_split_args(inner), 1)]
    rest = stripped[close + 1:].strip()
    if rest:
        if ANY_CALL.search(rest):
            raise OutputError("more than one tool call; reply with exactly one")
        raise OutputError(f"unexpected text after the tool call: {_short(rest)}")
    return ToolCall(name, args)


def _describe(spec: dict) -> str:
    return ", ".join(param["name"] for param in spec["params"])


def _check_arg(tool: str, position: int, arg, param: dict) -> str | None:
    label = f"{tool} argument {position} ({param['name']})"
    kind = param["type"]
    if tool == "fight" and position == 1 and arg == "struggle":
        # The word form is kept accepted (the slot is an int otherwise); the
        # tool checks that every move really is out of PP.
        return None
    if kind == "int":
        if not isinstance(arg, int) or isinstance(arg, bool):
            return f"{label} must be an integer, got {arg!r}"
        low, high = param.get("min"), param.get("max")
        if low is not None and high is not None:
            if not low <= arg <= high:
                return f"{label} must be between {low} and {high}, got {arg}"
        elif low is not None and arg < low:
            return f"{label} must be at least {low}, got {arg}"
    elif kind == "str":
        if not isinstance(arg, str):
            return f"{label} must be a quoted string, got {arg!r}"
    elif kind == "choice":
        choices = param["choices"]
        if not isinstance(arg, str) or arg.lower() not in choices:
            return f"{label} must be one of {', '.join(choices)}, got {arg!r}"
    elif kind == "target":
        if isinstance(arg, str) and arg.lower() in ("active", "enemy"):
            return None
        if isinstance(arg, int) and 1 <= arg <= 6:
            return None
        return f"{label} must be active, enemy or 1 to 6, got {arg!r}"
    else:
        return f"{label} has an unknown parameter type {kind!r}"
    return None


SCREEN_WAY = {"north": "up", "south": "down", "west": "left", "east": "right"}

def validate_tool_call(text: str, *, situation: str, offered: list[str],
                       state: dict | None = None, world=None):
    """Return ``(ToolCall, None)`` or ``(None, 'error: ...')``."""
    try:
        call = parse_tool_call(text)
    except OutputError as exc:
        return None, f"error: {exc}"
    spec = TOOL_SPECS.get(call.name)
    if spec is None:
        if offered:
            return None, (f"error: unknown tool {call.name!r}; offered now: "
                          f"{', '.join(offered)}")
        return None, (f"error: unknown tool {call.name!r}; no tools are offered now")
    if call.name not in offered:
        if offered:
            return None, (f"error: {call.name} is not offered in situation "
                          f"{situation!r}; offered now: {', '.join(offered)}")
        return None, (f"error: {call.name} is not offered in situation "
                      f"{situation!r}; no tools are offered now")
    params = spec["params"]
    required = [param for param in params if not param.get("optional")]
    got = len(call.args)
    if not len(required) <= got <= len(params):
        expected = (str(len(required)) if len(required) == len(params)
                    else f"{len(required)} or {len(params)}")
        return None, (f"error: {call.name} expects {expected} arguments "
                      f"({_describe(spec)}), got {got}")
    # CHECKLIST labels speak in compass words; the map's north is screen up.
    call.args = [SCREEN_WAY.get(arg.lower(), arg)
                 if isinstance(arg, str) and param["type"] == "choice"
                 and "up" in param["choices"] else arg
                 for arg, param in zip(call.args, params)]
    for position, (arg, param) in enumerate(zip(call.args, params), 1):
        problem = _check_arg(call.name, position, arg, param)
        if problem:
            return None, f"error: {problem}"
    if call.name == "walk_to" and state is not None and world is not None:
        x, y = call.args
        if not world.is_seen(state, x, y):
            return None, f"error: walk_to target ({x}, {y}) has not been seen"
    return call, None


def _validate_subgoal(index: int, item, named: set[str] | None,
                      labels: set[str] | None = None):
    label = f"subgoal {index}"
    if not isinstance(item, dict):
        return None, (f"error: {label} must be an object with text, check and "
                      "optional arg")
    unknown = sorted(set(item) - {"text", "check", "arg", "target"})
    if unknown:
        return None, (f"error: {label} has unknown key {unknown[0]!r}; allowed "
                      "keys are text, check, arg, target")
    text = item.get("text")
    if not isinstance(text, str) or not text.strip():
        return None, f"error: {label} text must be a non-empty string"
    target = item.get("target")
    if target is not None:
        if not isinstance(target, str) or not target.strip():
            return None, (f"error: {label} target must be a non-empty string, "
                          f"got {target!r}")
        target = target.strip()
        if labels is not None and target not in labels:
            valid = ", ".join(sorted(labels)) or "none"
            return None, (f"error: {label} target {target!r} is not in POINTS; "
                          f"valid labels now: {valid}")
    check = item.get("check")
    if not isinstance(check, str) or check not in ALL_CHECKS:
        allowed = ", ".join(ALL_CHECKS)
        return None, (f"error: {label} check {check!r} is not one of the "
                      f"allowed checks: {allowed}")
    if check == ADVISORY:
        arg = item.get("arg")
        if arg is not None:
            return None, (f"error: {label} check advisory takes no arg, got "
                          f"{arg!r}")
        return Subgoal(text.strip(), check, target=target), None
    spec = CHECK_MENU[check]
    arg = item.get("arg")
    if spec["arg"] is None:
        if arg is not None:
            return None, (f"error: {label} check {check} takes no arg, got "
                          f"{arg!r}")
        return Subgoal(text.strip(), check, target=target), None
    if arg is None:
        return None, f"error: {label} check {check} needs arg ({spec['arg']})"
    if check == "badge_count":
        if not isinstance(arg, int) or isinstance(arg, bool):
            return None, (f"error: {label} check badge_count arg must be an "
                          f"integer, got {arg!r}")
        if arg < 1:
            return None, (f"error: {label} check badge_count arg must be at "
                          f"least 1, got {arg}")
    else:
        if not isinstance(arg, str) or not arg.strip():
            return None, (f"error: {label} check {check} arg must be a "
                          f"non-empty string, got {arg!r}")
        arg = arg.strip()
    if check in ("at", "explored"):
        if labels is not None:
            if arg not in labels:
                valid = ", ".join(sorted(labels)) or "none"
                return None, (f"error: {label} check {check} label {arg!r} is "
                              f"not in POINTS; valid labels now: {valid}")
            if check == "explored" and not arg.startswith("E"):
                return None, (f"error: {label} check explored needs an E label, "
                              f"got {arg!r}")
    if check == "reach_map" and named is not None:
        if not any(arg.upper() == name.upper() for name in named):
            return None, (f"error: {label} check reach_map names {arg!r}, but "
                          "no in-game source has named it; use reach_new_map")
    return Subgoal(text.strip(), check, arg, target=target), None


def _plan_key(plan: Plan) -> tuple:
    """Normalised subgoals and steps, for "is this the previous plan?"."""
    def norm(value: str) -> str:
        return " ".join(str(value).split()).lower()
    subgoals = tuple(
        (norm(subgoal.text), subgoal.check,
         norm(str(subgoal.arg)) if subgoal.arg is not None else "",
         norm(subgoal.target or ""))
        for subgoal in plan.subgoals)
    steps = tuple((norm(step.do), norm(step.check),
                   norm(step.arg or ""), norm(step.target or ""))
                  for step in plan.steps)
    return subgoals, steps


def _validate_step(index: int, item, labels: set[str] | None):
    label = f"step {index}"
    if isinstance(item, str):
        return None, (f"error: {label} must be an object with do, optional "
                      "target and done")
    if not isinstance(item, dict):
        return None, (f"error: {label} must be an object with do, optional "
                      "target and done")
    unknown = sorted(set(item) - {"do", "target", "done"})
    if unknown:
        return None, (f"error: {label} has unknown key {unknown[0]!r}; "
                      "allowed keys are do, target, done")
    do = item.get("do")
    if not isinstance(do, str) or not do.strip():
        return None, f"error: {label} do must be a non-empty string"
    do = do.strip()
    if len(do) > 120:
        return None, (f"error: {label} do must be at most 120 characters, "
                      f"got {len(do)}")
    target = item.get("target")
    if target is not None:
        if not isinstance(target, str) or not target.strip():
            return None, (f"error: {label} target must be a non-empty string, "
                          f"got {target!r}")
        target = target.strip()
        if labels is not None and target not in labels:
            valid = ", ".join(sorted(labels)) or "none"
            return None, (f"error: {label} target {target!r} is not in POINTS; "
                          f"valid labels now: {valid}")
    elif labels:
        named = [token for token in re.findall(r"[A-Za-z]+[0-9]*", do)
                 if token in labels]
        if named:
            return None, (f"error: {label} names {named[0]} in do but has no "
                          'target; add "target": '
                          f'"{named[0]}"')
    done = item.get("done")
    if not isinstance(done, dict):
        return None, (f"error: {label} needs a done object like "
                      '{"check": "talked_to", "arg": "N1"}')
    unknown = sorted(set(done) - {"check", "arg"})
    if unknown:
        return None, (f"error: {label} done has unknown key {unknown[0]!r}; "
                      "allowed keys are check, arg")
    check = done.get("check")
    if not isinstance(check, str) or check not in STEP_CHECKS:
        allowed = ", ".join(STEP_CHECKS)
        return None, (f"error: {label} done check {check!r} is not one of the "
                      f"allowed checks: {allowed}")
    arg = done.get("arg")
    needs = STEP_CHECKS[check]
    if needs is None:
        if arg is not None:
            return None, (f"error: {label} done check {check} takes no arg, "
                          f"got {arg!r}")
    else:
        if not isinstance(arg, str) or not arg.strip():
            return None, (f"error: {label} done check {check} needs arg "
                          f"({needs})")
        arg = arg.strip()
        if check in ("at", "explored") and labels is not None:
            if arg not in labels:
                valid = ", ".join(sorted(labels)) or "none"
                return None, (f"error: {label} done {check} label {arg!r} is "
                              f"not in POINTS; valid labels now: {valid}")
            if check == "explored" and not arg.startswith("E"):
                return None, (f"error: {label} done explored needs an E label "
                              f"(an unexplored region), got {arg!r}")
    return Step(do=do, target=target, check=check, arg=arg), None


SET_TARGET_INTENT = 120


def target_menu(labels: dict[str, str], named: set[str] | None = None) -> str:
    """Valid targets grouped by kind, for a refusal message."""
    groups: dict[str, list[str]] = {}
    for label, kind in labels.items():
        if kind == "edge":
            continue
        groups.setdefault(kind, []).append(label)
    parts = []
    for kind in ("npc", "sign", "door", "exit", "region"):
        if kind in groups:
            parts.append(f"{KIND_WORDS[kind]}: " + ", ".join(sorted(groups[kind])))
    # Places are never offered: another map is reached through its door or
    # edge, and the current map is already reached.
    return "; ".join(parts) or "none"


def validate_set_target(text: str, *, points: list[dict],
                        named: set[str] | None = None,
                        failed: set[str] | None = None,
                        exhausted: dict[str, str] | None = None,
                        done: dict[str, str] | None = None
                        ) -> tuple[dict | None, str]:
    """Parse ``set_target("<label or place>", "<intent>")``.

    Returns a target spec or an ``error:`` string. The harness never fills a
    missing argument.
    """
    try:
        call = parse_tool_call(text)
    except OutputError as exc:
        return None, f"error: {exc}"
    if call.name != "set_target":
        return None, ("error: the planner must reply with one set_target call, "
                      f"got {call.name}")
    if len(call.args) != 2:
        return None, ('error: set_target needs two arguments: '
                      'set_target("D2", "intent")')
    label, intent = call.args
    if not isinstance(label, str) or not isinstance(intent, str):
        return None, "error: set_target arguments must be quoted strings"
    if "<" in label or ">" in label or "<" in intent or ">" in intent:
        return None, ("error: set_target arguments still contain placeholder "
                      "angle brackets; write the real label and intent")
    intent = intent.strip()
    if not intent:
        return None, "error: set_target intent must not be empty"
    if len(intent) > SET_TARGET_INTENT:
        return None, (f"error: set_target intent must be at most "
                      f"{SET_TARGET_INTENT} characters, got {len(intent)}")

    kinds = {item["label"].upper(): item for item in points}
    token = label.strip()
    item = kinds.get(token.upper())
    if item is not None:
        if item["kind"] == "edge":
            return None, (f"error: {item['label']} is a blocked edge, not a "
                          "target; valid targets now: "
                          + target_menu({key: value["kind"]
                                         for key, value in kinds.items()}, named))
        if done and item["label"] in done:
            return None, (f"error: {item['label']} is already done in this "
                          f"map visit ({done[item['label']]}); choose "
                          "another target. Valid targets now: "
                          + target_menu({key: value["kind"]
                                         for key, value in kinds.items()}, named))
        if exhausted and item["label"] in exhausted:
            return None, (f"error: {item['label']} is exhausted: "
                          f"{exhausted[item['label']]}. Choose another "
                          "target. Valid targets now: "
                          + target_menu({key: value["kind"]
                                         for key, value in kinds.items()}, named))
        if failed and item["label"] in failed:
            return None, (f"error: {item['label']} failed or expired twice in "
                          "this map visit; choose another target. Valid "
                          "targets now: "
                          + target_menu({key: value["kind"]
                                         for key, value in kinds.items()}, named))
        return {"label": item["label"], "kind": item["kind"],
                "tile": item.get("tile"),
                "direction": item.get("direction"),
                "frontier": item.get("frontier", []),
                "object_id": item.get("object_id"),
                "place": None, "intent": intent}, None

    places = {name.strip().upper(): name for name in (named or [])}
    chosen = places.get(token.upper())
    if chosen is None:
        return None, (f"error: {label!r} is not a target here; use a "
                      "CHECKLIST label or a place the game has named. Valid "
                      "targets now: "
                      + target_menu({key: value["kind"]
                                     for key, value in kinds.items()}, named))
    if failed and chosen in failed:
        return None, (f"error: {chosen} failed or expired twice in this map "
                      "visit; choose another target. Valid targets now: "
                      + target_menu({key: value["kind"]
                                     for key, value in kinds.items()}, named))
    return {"label": chosen, "kind": "place", "tile": None,
            "direction": None, "frontier": [], "place": chosen,
            "intent": intent}, None


OBJECTIVE_MAX = 200
OBJECTIVE_CALL = re.compile(
    r'^set_objective\(\s*"([^"]+)"(?:\s*,\s*clue\s*=\s*"?([A-Za-z0-9]+)"?)?'
    r'\s*\)$')


NOTE_MAX = 160
PLAN_MAX = 3  # labels in one set_target: this target and up to two next ones
SAID_MAX = 160
# RunConfig.field_items: an optional line before set_target, e.g.
# use_item("POTION", 1).
ITEM_USE_CALL = re.compile(
    r'^use_item\(\s*"([^"]+)"\s*,\s*([1-6])\s*\)$', re.IGNORECASE)
ITEM_USE_PREFIX = "use_item("
# note("..."), and the forms the model writes after the NOTES header:
# NOTES("..."), NOTES: ..., NOTE ... (any case).
NOTE_CALL = re.compile(r'^notes?\b\s*(?:\(\s*["\']?(.*?)["\']?\s*\)|:?\s*(.*))$',
                       re.IGNORECASE)


def _planner_lines(text: str) -> list[str]:
    lines = []
    for raw in str(text).splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            lines.append(line)
    return lines


TILE_LABEL = re.compile(r"^\(?\s*(\d+)\s*,\s*(\d+)\s*\)?$")


def resolve_target(label: str, *, points: list[dict],
                   named: set[str] | None = None,
                   failed: set[str] | None = None,
                   done: dict[str, str] | None = None,
                   exhausted: dict[str, str] | None = None,
                   current_map: str = "",
                   done_places: set[str] | None = None,
                   travel: list[str] | None = None,
                   tiles: set[tuple[int, int]] | None = None):
    """Resolve one label/place with every refusal; no intent involved.

    ``travel`` (RunConfig.travel): visited places that can be walked to from
    here; None when the switch is off. ``tiles`` (RunConfig.own_plan): seen
    tiles that can be walked to; None when a tile cannot be a target."""
    label = str(label).strip()
    # TARGET HISTORY writes label@map; on that same map it names the label.
    base, _, where = label.partition("@")
    if where and where.strip().upper() == current_map.strip().upper():
        label = base.strip()
    kinds = {item["label"].upper(): item for item in points}
    item = kinds.get(label.upper())
    # The menu offers only targets that would be accepted now.
    refused = set(done or {}) | set(exhausted or {}) | set(failed or ())
    kinds_by = {key: value["kind"] for key, value in kinds.items()
                if value["label"] not in refused}
    known = {name.strip().upper() for name in named or ()}
    named = set(named or ()) - set(done_places or ())
    if current_map:
        # Only the current map can be a place target: another place is
        # reached through the door or edge that leads there.
        named = {name for name in named
                 if name.strip().upper() == current_map.strip().upper()}
    if item is not None:
        if done and item["label"] in done:
            return None, (f"error: {item['label']} is already done in this "
                          f"map visit ({done[item['label']]}); choose "
                          "another target. Valid targets now: "
                          + target_menu(kinds_by, named))
        if exhausted and item["label"] in exhausted:
            return None, (f"error: {item['label']} is exhausted: "
                          f"{exhausted[item['label']]}. Choose another "
                          "target. Valid targets now: "
                          + target_menu(kinds_by, named))
        if failed and item["label"] in failed:
            return None, (f"error: {item['label']} failed or expired twice in "
                          "this map visit; choose another target. Valid "
                          "targets now: " + target_menu(kinds_by, named))
        if item["kind"] == "edge":
            return None, (f"error: {item['label']} is a blocked edge, not a "
                          "target; valid targets now: "
                          + target_menu(kinds_by, named))
        return {"label": item["label"], "kind": item["kind"],
                "tile": item.get("tile"),
                "direction": item.get("direction"),
                "frontier": item.get("frontier", []),
                "object_id": item.get("object_id"),
                "place": None}, None
    spot = TILE_LABEL.match(label) if tiles is not None else None
    if spot:
        tile = (int(spot.group(1)), int(spot.group(2)))
        name = f"({tile[0]}, {tile[1]})"
        there = next((point["label"] for point in points
                      if point["kind"] in ("door", "npc", "sign")
                      and tuple(point.get("tile") or ()) == tile), None)
        if there:  # the tile of a door, person or sign means that point
            return resolve_target(
                there, points=points, named=named, failed=failed, done=done,
                exhausted=exhausted, current_map=current_map,
                done_places=done_places, travel=travel, tiles=tiles)
        if tile not in tiles:
            return None, (f"error: {name} is not a seen tile you can walk to "
                          "from here. Valid targets now: "
                          + target_menu(kinds_by, named))
        return {"label": name, "kind": "tile", "tile": tile,
                "direction": None, "frontier": [], "place": None}, None
    if travel is not None and label.upper() != current_map.strip().upper():
        going = {name.upper(): name for name in travel}.get(label.upper())
        if going and going in (failed or ()):
            return None, (f"error: the way to {going} failed twice in this "
                          "map visit; choose another target. Valid targets "
                          "now: " + target_menu(kinds_by, named))
        if going:
            return {"label": going, "kind": "place", "tile": None,
                    "direction": None, "frontier": [], "place": going}, None
        if label.upper() in known:
            return None, (f"error: you know no walked way to {label} from "
                          "here; use a CHECKLIST label or a place under "
                          "PLACES YOU CAN TRAVEL TO. Valid targets now: "
                          + target_menu(kinds_by, named))
    places = {name.strip().upper(): name for name in (named or [])}
    chosen = places.get(label.upper())
    if chosen is None and current_map \
            and label.upper() == current_map.strip().upper():
        return None, (f"error: you are already in {current_map}. Valid "
                      "targets now: " + target_menu(kinds_by, named))
    if chosen is None:
        leads = sorted(point["label"] for point in points
                       if point["label"] not in refused
                       and str(point.get("text", "")).upper()
                       .endswith(f"-> {label.upper()}"))
        if leads:
            return None, (f"error: {label!r} is not on this map; "
                          f"{', '.join(leads)} leads there. Valid targets "
                          "now: " + target_menu(kinds_by, named))
        return None, (f"error: {label!r} is not a target here; use a "
                      "CHECKLIST label. Valid targets now: "
                      + target_menu(kinds_by, named))
    if done_places and chosen in done_places:
        return None, (f"error: {chosen} is already done in this map visit; "
                      "choose another target. Valid targets now: "
                      + target_menu(kinds_by, named))
    if failed and chosen in failed:
        return None, (f"error: {chosen} failed or expired twice in this map "
                      "visit; choose another target. Valid targets now: "
                      + target_menu(kinds_by, named))
    return {"label": chosen, "kind": "place", "tile": None,
            "direction": None, "frontier": [], "place": chosen}, None


def validate_planner_reply(
        text: str, *, points: list[dict], named: set[str] | None = None,
        failed: set[str] | None = None, done: dict[str, str] | None = None,
        exhausted: dict[str, str] | None = None, objective_text: str = "", clues: list[dict] | None = None,
        texts: list[str] | None = None, visited_maps: list[str] | None = None,
        current_map: str = "", done_places: set[str] | None = None,
        call_line_hint: bool = False, field_items: bool = False,
        travel: list[str] | None = None,
        tiles: set[tuple[int, int]] | None = None
        ) -> tuple[dict | None, str]:
    """Return ({note, objective, objective_error, target, queued, said},
    None) or (None, error).

    ``queued`` holds the labels after the first, as written: each is resolved
    later, on the map the player is on when the one before it ends.
    ``said`` is the reply's first line that is not a call.
    """
    from .grounding import validate_objective
    lines = _planner_lines(text)
    # The model may explain itself in prose. Keep only tool-call lines, and
    # tolerate a trailing semicolon/period after the call.
    tool_lines = []
    said = ""
    for line in lines:
        line = line.strip()
        while line and line[-1] in ";.":
            line = line[:-1].rstrip()
        if line.startswith(("set_target(", "set_objective(")) \
                or NOTE_CALL.match(line) \
                or (field_items and line.lower().startswith(ITEM_USE_PREFIX)):
            tool_lines.append(line)
        elif not said:
            said = line[:SAID_MAX]
    field_item = None
    if field_items:
        uses = [i for i, line in enumerate(tool_lines)
                if line.lower().startswith(ITEM_USE_PREFIX)]
        if len(uses) > 1:
            return None, "error: at most one use_item line per reply"
        if uses:
            index = uses[0]
            if index == len(tool_lines) - 1:
                return None, ('error: use_item must come before set_target; '
                              'end the reply with set_target("<label>")')
            match = ITEM_USE_CALL.match(tool_lines[index])
            if not match:
                return None, ('error: write the item line as '
                              'use_item("<ITEM NAME>", <party slot 1-6>)')
            field_item = {"item": match.group(1).strip(),
                          "slot": int(match.group(2))}
            tool_lines.pop(index)
    notes = [NOTE_CALL.match(line) for line in tool_lines]
    lines = [line for line, match in zip(tool_lines, notes) if not match]
    note = None
    written = [match for match in notes if match]
    if written:
        note = (written[0].group(1) or written[0].group(2) or "").strip()
        if not note:
            return None, 'error: write a note as note("<text>")'
        if len(note) > NOTE_MAX:
            # Cut rather than refuse: a refusal costs the whole reply's target.
            note = note[:NOTE_MAX - 1].rstrip() + "…"
    if not lines:
        if call_line_hint and "set_target(" in str(text):
            # The 9B wrote the call after prose on the same line (268 of
            # 4,849 E3 v4 decisions), which the old message called empty.
            return None, ('error: set_target must start its own line; put '
                          'the call on a line by itself, for example '
                          'set_target("D1")')
        if call_line_hint and str(text).strip():
            return None, ('error: no set_target call; end the reply with '
                          'set_target("<label>") on a line by itself')
        return None, "error: empty reply; expected set_target(\"<label>\")"
    if len(lines) > 2:
        return None, ("error: reply has too many calls; use at most note, "
                      "then set_objective, then set_target")
    objective = None
    objective_error = ""
    target_line = lines[-1]
    if len(lines) == 2:
        first = lines[0]
        match = OBJECTIVE_CALL.match(first)
        if not match:
            return None, ('error: the first call must be '
                          'set_objective("<text>") or set_objective("<text>", '
                          'clue="<id>") with an ID listed under CLUES')
        text_value, clue_id = match.group(1).strip(), match.group(2) or ""
        if len(text_value) > OBJECTIVE_MAX:
            return None, (f"error: objective must be at most {OBJECTIVE_MAX} "
                          f"characters, got {len(text_value)}")
        ids = {clue.get("id") for clue in (clues or [])}
        if clue_id and clue_id not in ids:
            return None, (f"error: clue {clue_id} does not exist; cite one "
                          "from CLUES or omit it")
        clue_texts = [clue.get("text", "") for clue in (clues or [])]
        error = validate_objective(text_value, clues=clue_texts,
                                   texts=texts or [],
                                   visited_maps=visited_maps or [],
                                   current_map=current_map)
        # A refused objective must not cost the reply its target.
        if error:
            objective_error = error
        else:
            objective = {"text": text_value, "clue_id": clue_id}
    target_text = target_line
    if len(lines) == 1:
        match = OBJECTIVE_CALL.match(target_text)
        if match:
            return None, ("error: set_target is required after "
                          "set_objective")
    try:
        call = parse_tool_call(target_text)
    except OutputError as exc:
        return None, f"error: {exc}"
    if call.name != "set_target":
        return None, ("error: the planner must reply with set_target, got "
                      f"{call.name}")
    if not 1 <= len(call.args) <= PLAN_MAX:
        return None, (f"error: set_target takes one to {PLAN_MAX} quoted "
                      "labels; the objective is set separately")
    if not all(isinstance(arg, str) and arg.strip() for arg in call.args):
        return None, "error: set_target takes quoted labels"
    label = call.args[0]
    target_spec, error = resolve_target(
        label, points=points, named=named, failed=failed, done=done,
        exhausted=exhausted, current_map=current_map,
        done_places=done_places, travel=travel, tiles=tiles)
    if error is not None:
        return None, error
    target_spec["intent"] = (objective["text"]
                             if objective is not None else objective_text)
    return {"note": note, "objective": objective, "target": target_spec,
            "queued": [arg.strip() for arg in call.args[1:]],
            "said": said, "objective_error": objective_error,
            "field_item": field_item}, None


def planner_shape(trigger: str = "", labels: set[str] | None = None) -> str:
    """The exact reply shape for the current trigger."""
    labels = labels or set()
    label = sorted(labels)[0] if labels else "N1"
    region = next((item for item in sorted(labels) if item.startswith("E")),
                  "EN")
    shape = {
        "strategy": "one short paragraph of at most 280 characters",
        "subgoals": [{"text": "talk to the person", "check": "talked_to",
                      "arg": label}],
        "plan": [{"do": f"talk to {label}", "target": label,
                  "done": {"check": "talked_to", "arg": label}},
                 {"do": "walk to a new area",
                  "done": {"check": "reach_new_map"}},
                 {"do": f"explore {region}", "target": region,
                  "done": {"check": "explored", "arg": region}}],
    }
    if trigger in ("stall", "step failed twice", "step blocked"):
        shape["what_changed"] = "what failed and what this plan does differently"
    return json.dumps(shape)


def validate_planner_output(text: str, *, named: set[str] | None = None,
                            goal: str = GOAL,
                            labels: set[str] | None = None,
                            trigger: str = "",
                            previous: Plan | None = None,
                            previous_targets: set[str] | None = None):
    """Return ``(Plan, None)`` or ``(None, 'error: ...')``."""
    try:
        data = json.loads(text.strip())
    except (ValueError, TypeError):
        return None, ("error: planner reply is not valid JSON (expected an "
                      "object with strategy, subgoals and plan)")
    if not isinstance(data, dict):
        return None, ("error: planner reply must be a JSON object with "
                      "strategy, subgoals and plan")
    unknown = sorted(set(data) - {"strategy", "subgoals", "plan",
                                  "what_changed"})
    if unknown:
        return None, (f"error: planner reply has unknown key {unknown[0]!r}; "
                      "allowed keys are strategy, subgoals, plan, "
                      "what_changed")
    what_changed = data.get("what_changed", "")
    if not isinstance(what_changed, str):
        return None, "error: what_changed must be a string"
    what_changed = what_changed.strip()
    revision = trigger in ("stall", "step failed twice", "step blocked")
    if revision and not what_changed:
        return None, (f"error: planner reply on a {trigger!r} trigger is "
                      "missing 'what_changed': say what failed and what this "
                      'plan does differently, e.g. "what_changed": "go_to(EN) '
                      'failed twice; walk north instead"')
    if "strategy" not in data:
        return None, "error: planner reply is missing 'strategy'"
    strategy = data["strategy"]
    if not isinstance(strategy, str) or not strategy.strip():
        return None, "error: planner reply strategy must be a non-empty string"
    strategy = strategy.strip()
    if len(strategy) > STRATEGY_MAX_CHARS:
        return None, (f"error: planner reply strategy must be at most "
                      f"{STRATEGY_MAX_CHARS} characters, got {len(strategy)}")
    if "subgoals" not in data:
        return None, "error: planner reply is missing 'subgoals'"
    if "plan" not in data:
        return None, "error: planner reply is missing 'plan'"
    subgoals = data["subgoals"]
    if not isinstance(subgoals, list):
        return None, "error: subgoals must be a list"
    if not 1 <= len(subgoals) <= MAX_SUBGOALS:
        return None, (f"error: subgoals must have 1 to {MAX_SUBGOALS} entries, "
                      f"got {len(subgoals)}")
    parsed = []
    for index, item in enumerate(subgoals, 1):
        subgoal, error = _validate_subgoal(index, item, named, labels)
        if error:
            return None, error
        parsed.append(subgoal)
    steps = data["plan"]
    if not isinstance(steps, list):
        return None, (f"error: plan must be a list of 1 to {MAX_PLAN_STEPS} "
                      "objects with do, optional target and done")
    if not 1 <= len(steps) <= MAX_PLAN_STEPS:
        return None, (f"error: plan must have 1 to {MAX_PLAN_STEPS} entries, "
                      f"got {len(steps)}")
    parsed_steps = []
    for index, item in enumerate(steps, 1):
        step, error = _validate_step(index, item, labels)
        if error:
            return None, error
        parsed_steps.append(step)
    targets = {step.target for step in parsed_steps if step.target}
    if (revision and previous_targets and targets
            and targets <= previous_targets):
        named_targets = ", ".join(sorted(targets))
        valid = ", ".join(sorted(labels or [])) or "none"
        return None, (f"error: planner reply only targets {named_targets}, "
                      "which the last two plans already tried; choose a "
                      f"different target. Valid labels now: {valid}")
    plan = Plan(goal=goal, strategy=strategy, subgoals=parsed,
                steps=parsed_steps, what_changed=what_changed)
    if revision and previous is not None and _plan_key(plan) == _plan_key(previous):
        return None, ("error: planner reply repeats the previous plan; change "
                      "the subgoals or steps and say what changed")
    return plan, None
