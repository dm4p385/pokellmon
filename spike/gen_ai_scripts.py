"""Generate src/pokellmon/battle_ai_scripts.py from pret/pokefirered.

    .venv/bin/python spike/gen_ai_scripts.py

Parses data/battle_ai_scripts.s (commit ce6406d8) into a flat instruction
list for the simulator's trainer AI interpreter (sim/battle.py). Labels become
instruction indexes, `.byte` tables become tuples, constants are resolved from
the pret headers; move effects stay as their EFFECT_* names (the simulator's
MOVES use the names). Only the scripts for AI_SCRIPT_CHECK_BAD_MOVE,
AI_SCRIPT_CHECK_VIABILITY and AI_SCRIPT_TRY_TO_FAINT are kept, with every
label reachable from them.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "scratch/pret/ref"
OUT = ROOT / "src/pokellmon/battle_ai_scripts.py"
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.data import TYPE_IDS  # noqa: E402
from pokellmon.sim.battle import ABILITY  # noqa: E402

ENTRIES = ("AI_CheckBadMove", "AI_CheckViability", "AI_TryToFaint")
# battle_ai_script.inc macros that are aliases of a command with a fixed argument.
ALIASES = {
    "get_curr_move_type": ("get_type", "AI_TYPE_MOVE"),
    "get_user_type1": ("get_type", "AI_TYPE1_USER"),
    "get_user_type2": ("get_type", "AI_TYPE2_USER"),
    "get_target_type1": ("get_type", "AI_TYPE1_TARGET"),
    "get_target_type2": ("get_type", "AI_TYPE2_TARGET"),
    "if_target_faster": ("if_would_go_first", "1"),
    "if_user_faster": ("if_would_go_first", "0"),
}


def header_defines(path: Path) -> dict[str, str]:
    return dict(re.findall(r"^#define\s+(\w+)\s+(.+?)\s*(?://.*)?$", path.read_text(), re.M))


def constants() -> dict[str, int]:
    raw: dict[str, str] = {}
    for name in ("battle.h", "battle_ai.h", "moves.h", "pokemon.h", "items.h"):
        raw.update(header_defines(REF / "include/constants" / name))
    values: dict[str, int] = {}

    def value(name: str) -> int:
        if name not in values:
            values[name] = evaluate(raw[name], value)
        return values[name]

    for name in raw:
        try:
            value(name)
        except (KeyError, SyntaxError, NameError, TypeError, ValueError):
            pass
    values.update({f"ABILITY_{name}": key for name, key in ABILITY.items()})
    values.update({f"TYPE_{name}": key for name, key in TYPE_IDS.items()})
    return values


def evaluate(expr: str, lookup) -> int:
    names = set(re.findall(r"[A-Za-z_]\w*", expr))
    scope = {name: lookup(name) for name in names}
    return int(eval(expr, {"__builtins__": {}}, scope))  # constant C integer expression


def main() -> None:
    consts = constants()
    labels: dict[str, int] = {}
    lines: list[tuple[str, list[str]]] = []
    for raw in (REF / "data/battle_ai_scripts.s").read_text().splitlines():
        line = raw.split("@")[0].strip()
        if not line or line.startswith((".include", ".section", ".align", "#")):
            continue
        label = re.fullmatch(r"(\w+)::?", line)
        if label:
            labels[label.group(1)] = len(lines)
            continue
        op, _, rest = line.partition(" ")
        lines.append((op, [arg.strip() for arg in rest.split(",")] if rest.strip() else []))

    def resolve(arg: str):
        """An int, an EFFECT_* name, or "?NAME" for a constant from a header
        not fetched (hold effects): the interpreter refuses to read those."""
        if arg.startswith("EFFECT_"):
            return arg
        try:
            return evaluate(arg, consts.__getitem__)
        except KeyError:
            return "?" + arg

    def table(start: int) -> tuple:
        values = []
        index = start
        while lines[index][0] in (".byte", ".2byte"):
            for arg in lines[index][1]:
                values.append(resolve(arg))
            index += 1
        return tuple(values)

    keep: dict[int, tuple] = {}
    stack = [labels[name] for name in ENTRIES]
    while stack:
        index = stack.pop()
        while index not in keep:
            op, args = lines[index]
            if op.startswith("."):
                raise SystemExit(f"fell into data at line {index}")
            if op in ALIASES:
                op, fixed = ALIASES[op]
                args = [fixed, *args]
            resolved: list = [op]
            for arg in args:
                if arg in labels:
                    target = labels[arg]
                    if lines[target][0] in (".byte", ".2byte"):
                        resolved.append(table(target))
                    else:
                        resolved.append(("goto", target))
                        stack.append(target)
                else:
                    resolved.append(resolve(arg))
            keep[index] = tuple(resolved)
            if op in ("end", "goto"):
                break
            index += 1

    out = [
        '"""Generated from pret/pokefirered data/battle_ai_scripts.s (commit',
        'ce6406d8) by spike/gen_ai_scripts.py. Do not edit.',
        "",
        "AI_SCRIPT maps an instruction index to (command, *args). A label",
        'argument is ("goto", index); a `.byte` table is a tuple of ints; move',
        "effects are EFFECT_* names. Only the scripts reachable from",
        "AI_SCRIPT_ENTRIES are kept; the next instruction is index + 1 unless a",
        'branch is taken."""',
        "",
        "AI_SCRIPT_ENTRIES = {",
    ]
    for bit, name in enumerate(ENTRIES):
        out.append(f"    {1 << bit}: {labels[name]},  # {name}")
    out += ["}", "", "AI_SCRIPT = {"]
    for index in sorted(keep):
        out.append(f"    {index}: {keep[index]!r},")
    out += ["}", ""]
    OUT.write_text("\n".join(out))
    print(f"wrote {OUT}: {len(keep)} instructions")


if __name__ == "__main__":
    main()
