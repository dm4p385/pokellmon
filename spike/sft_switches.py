"""The RunConfig prompt switches the re-rendered SFT data is rendered with.

The next SFT run trains with several prompt switches ON, so teacher data
recorded with them off must be re-rendered to match what the model sees at
eval and in live play:

- facts_not_verdicts: no person is marked done; talks carry their step
- show_status: status tokens (PSN, PAR, ...) after HP
- field_items: the planner may write a use_item line before set_target
- show_move_types: each move's type after its PP
- target_fixes: the target bookkeeping fixes (already on for the v4 data)

Every re-rendered row records the settings under its ``switches`` key and each
output folder gets a ``rerender_meta.json``, so a check can assert that no row
was rendered with a different set (``check_folder``).

    .venv/bin/python spike/sft_switches.py check states/sft/planner_subq_v4_sw

The env vars are the ones outcome_table.py already honours (POKELLMON_*),
defaulting to ON here: this module exists for a run with the switches on, and
an env var set to 0 renders a row with that switch off (for a comparison).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

ORDER = ("facts_not_verdicts", "show_status", "field_items",
         "show_move_types", "target_fixes")
ENV = {name: "POKELLMON_" + name.upper() for name in ORDER}


def switches() -> dict[str, bool]:
    """The switch settings of this run (env override, default on)."""
    return {name: os.environ.get(ENV[name], "1") == "1" for name in ORDER}


SWITCHES = switches()
NPC_NAMES_ENV = "POKELLMON_NPC_NAMES"


def npc_names() -> bool:
    """The POKELLMON_NPC_NAMES env gate (off by default)."""
    return os.environ.get(NPC_NAMES_ENV) == "1"


def apply_switches(config, **overrides):
    """``config`` with the switches set; ``overrides`` win (a recorded world's
    own target_fixes setting must not be changed by the re-render)."""
    values = dict(SWITCHES) | overrides
    return replace(config, **{name: bool(value)
                              for name, value in values.items()})


def record(overrides: dict | None = None) -> dict[str, bool]:
    """The switches to store on a row or in a folder's meta."""
    return dict(SWITCHES) | (overrides or {})


def row_switches(row: dict) -> dict | None:
    return row.get("switches")


def check_folder(folder: str | Path,
                 expected: dict | None = None) -> tuple[bool, dict]:
    """Whether every row under ``folder`` records the same switches.

    Returns (ok, summary): summary has the expected settings, how many rows
    were read, and the distinct recorded settings with their counts.
    """
    expected = expected or SWITCHES
    seen: dict[str, int] = {}
    missing = 0
    rows = 0
    for path in sorted(Path(folder).rglob("*.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            rows += 1
            found = json.loads(line).get("switches")
            if found is None:
                missing += 1
                continue
            key = json.dumps(found, sort_keys=True)
            seen[key] = seen.get(key, 0) + 1
    ok = missing == 0 and set(seen) <= {json.dumps(expected, sort_keys=True)}
    summary = {"expected": expected, "rows": rows, "missing": missing,
               "distinct": {key: count for key, count in sorted(seen.items())}}
    return ok, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("show", "check"))
    parser.add_argument("folder", nargs="?")
    args = parser.parse_args()
    if args.command == "show":
        print(json.dumps(SWITCHES, indent=2))
        return 0
    if not args.folder:
        parser.error("check needs a folder")
    ok, summary = check_folder(args.folder)
    print(json.dumps(summary, indent=2))
    print("switches uniform: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
