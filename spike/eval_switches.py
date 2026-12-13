"""The prompt switches every eval shares (SFT v3: docs/eval-v3.md).

One place reads the environment into a ``RunConfig``, so E3, E5, E6, E7 and
the val decision eval run with exactly the switches a model was trained
with:

    POKELLMON_TARGET_FIXES=1        RunConfig.target_fixes
    POKELLMON_FACTS_NOT_VERDICTS=1  RunConfig.facts_not_verdicts
    POKELLMON_SHOW_STATUS=1        RunConfig.show_status
    POKELLMON_SHOW_MOVE_TYPES=1     RunConfig.show_move_types
    POKELLMON_FIELD_ITEMS=1         RunConfig.field_items

Every eval records the set in its result rows (``header()``) and puts a run
with any switch on in a separate output folder (``out_dir``), so results
from different switch sets never mix. Reports read the recorded set
(``row_switches``) and refuse to compare rows from another one
(``dominant``).

    .venv/bin/python spike/eval_switches.py            # print the set
"""
from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

# (RunConfig field, environment variable, short code for folder names)
SWITCHES = (
    ("target_fixes", "POKELLMON_TARGET_FIXES", "tf"),
    ("facts_not_verdicts", "POKELLMON_FACTS_NOT_VERDICTS", "fnv"),
    ("show_status", "POKELLMON_SHOW_STATUS", "ss"),
    ("show_move_types", "POKELLMON_SHOW_MOVE_TYPES", "smt"),
    ("field_items", "POKELLMON_FIELD_ITEMS", "fi"),
)
NAMES = tuple(name for name, _, _ in SWITCHES)
OFF = {name: False for name in NAMES}


def read() -> dict[str, bool]:
    """The switch set from the environment (a variable counts only as "1")."""
    return {name: os.environ.get(env) == "1" for name, env, _ in SWITCHES}


def _full(switches: dict | None) -> dict[str, bool]:
    return {name: bool((switches or {}).get(name)) for name in NAMES}


def describe(switches: dict | None = None) -> str:
    switches = read() if switches is None else _full(switches)
    return " ".join(f"{name}={'on' if switches[name] else 'off'}"
                    for name in NAMES)


def tag(switches: dict | None = None) -> str:
    """A short folder suffix, e.g. ``tf_fnv_ss_smt_fi``; ``off`` for none."""
    switches = read() if switches is None else _full(switches)
    codes = [code for name, _, code in SWITCHES if switches[name]]
    return "_".join(codes) if codes else "off"


def out_dir(base: str | Path, switches: dict | None = None) -> Path:
    """``base`` with the switch tag appended when any switch is on.

    Idempotent: a path that already carries the tag is kept, so a shell
    script may tag it first."""
    base = Path(base)
    suffix = tag(switches)
    if suffix == "off" or base.name.endswith("_sw_" + suffix):
        return base
    return base.with_name(base.name + "_sw_" + suffix)


def apply(config, switches: dict | None = None):
    """Set every switch on a ``RunConfig`` (or any object with those fields)."""
    switches = read() if switches is None else _full(switches)
    for name in NAMES:
        setattr(config, name, switches[name])
    return config


def sim_config(max_steps: int | None = 0):
    """The simulator's config with every switch applied (E3, E7, ...)."""
    from pokellmon.sim.runner import sim_config as base
    return apply(base(max_steps))


def header(switches: dict | None = None) -> dict:
    """What a result row carries: the full set and its short tag."""
    switches = read() if switches is None else _full(switches)
    return {"switches": switches, "switches_tag": tag(switches)}


def row_switches(row: dict | None) -> dict[str, bool]:
    """A row's recorded set; a row written before the switches existed is
    read from its legacy ``target_fixes`` field (the only switch then), so an
    old target-fixes run is never mistaken for an all-off one."""
    row = row or {}
    if row.get("switches"):
        return _full(row["switches"])
    legacy = dict(OFF)
    if row.get("target_fixes"):
        legacy["target_fixes"] = True
    return legacy


def same(first: dict | None, second: dict | None) -> bool:
    return row_switches(first) == row_switches(second)


def dominant(rows: list[dict]) -> tuple[dict[str, bool], list[dict]]:
    """The most common recorded switch set among ``rows`` and those rows.

    Reports use it to drop rows from another set instead of comparing
    arms run under different prompts."""
    rows = list(rows)
    if not rows:
        return read(), []
    counts = Counter(tuple(sorted(row_switches(row).items()))
                     for row in rows)
    key, _ = counts.most_common(1)[0]
    switches = dict(key)
    return switches, [row for row in rows if row_switches(row) == switches]


def note_mixed(rows: list[dict], switches: dict[str, bool],
               label: str = "rows") -> None:
    dropped = sum(1 for row in rows if row_switches(row) != switches)
    if dropped:
        print(f"note: {dropped} {label} of another switch set are skipped; "
              f"reporting {describe(switches)}")


def main() -> int:
    switches = read()
    print(f"switches: {describe(switches)}")
    print(f"tag: {tag(switches)}")
    for name, env, _ in SWITCHES:
        print(f"  {name:20} {env}=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
