"""Replay a route JSONL log from the start state and compare the end state.

The log contains the start-state load, every tool call, and checkpoints. The
replay skips checkpoints (they only saved evidence) and dispatches the same
calls. It never loads a checkpoint and never writes states.

Run:
    .venv/bin/python spike/replay_route.py
    .venv/bin/python spike/replay_route.py --log spike/routes/route_to_brock.jsonl
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from route_to_brock import Route  # noqa: E402

ROUTES = ROOT / "spike/routes"


def parse_call(call: str) -> tuple[str, list, dict]:
    node = ast.parse(call, mode="eval").body
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        raise ValueError(f"cannot parse call: {call!r}")
    args = [ast.literal_eval(arg) for arg in node.args]
    kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
    return node.func.id, args, kwargs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default=str(ROUTES / "route_to_brock.jsonl"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.log).read_text().splitlines() if line]
    end_rows = [row for row in rows if row["call"] == "route_end"]
    if not end_rows:
        raise SystemExit("log has no route_end row")
    original = end_rows[-1]

    route = Route("replay_discard.jsonl", record=False)
    for row in rows:
        if row["call"] == "route_end":
            continue
        name, call_args, call_kwargs = parse_call(row["call"])
        if name == "load_state":
            route.emu.load_state(*call_args, **call_kwargs)
        elif name == "checkpoint":
            continue
        elif name == "walk_to":
            route.walk(*call_args, **call_kwargs)
        elif name == "walk_to_map":
            route.walk_map(*call_args, **call_kwargs)
        elif name == "interact":
            route.interact()
        elif name == "face":
            route.face(*call_args, **call_kwargs)
        elif name == "advance":
            route.advance()
        elif name == "choose":
            route.choose(*call_args, **call_kwargs)
        elif name == "fight":
            route.call("fight", route.tools.fight, *call_args, **call_kwargs)
        elif name == "press_a":
            route.press_a()
        elif name == "wait":
            route.wait(*call_args, **call_kwargs)
        elif name == "hold_step":
            route.hold_step(*call_args, **call_kwargs)
        else:
            raise SystemExit(f"unknown call {name!r} at step {row['step']}")

    state = route.state()
    replay_hash = route.emu.ram_hash()
    original_hash = original["result"].removeprefix("ram ")
    mon = state["party"][0] if state["party"] else None
    checks = {
        "map": state["map_name"] == original["map"],
        "position": (state["x"], state["y"]) == (original["x"], original["y"]),
        "flags": state["flags"] == original["flags"],
        "level": (mon["level"] if mon else None) == original["level"],
        "hp": (mon["hp"] if mon else None) == original["hp"],
        "ram": replay_hash == original_hash,
    }
    print("original:", original["map"], (original["x"], original["y"]),
          original["flags"], "level", original["level"], "hp", original["hp"],
          "ram", original_hash)
    print("replay:  ", state["map_name"], (state["x"], state["y"]),
          state["flags"], "level", mon["level"] if mon else None,
          "hp", mon["hp"] if mon else None, "ram", replay_hash)
    print("checks:", checks)
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
