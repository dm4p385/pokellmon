"""Row gates for SFT data: prompts a generator must not label and a mix must
not contain. Each one is a harness bug that reached training data before
(docs/writeup-notes.md, regen count):

    target not on its checklist   an area TARGET (E<dir>) that the CHECKLIST
                                  no longer lists (stale area target)
    stale-area error in history   go_to("E<dir>") -> error: unknown label
    misleading harness message    "did not fire" for a door with no seen
                                  route, "object gone" for a talk that worked
    no targets left               "Valid targets now: none"
    runner exception              a harness crash in the history

``gates(prompt)`` returns the broken gates (empty = the row may be used).
gen_sft_executor asks no teacher for a gated prompt, gen_sft_planner marks
its rows, and build_sft_mix refuses to write a mix with a gated row.
"""
from __future__ import annotations

import re

STALE = re.compile(r'go_to\("(E[NSEW])"\) -> error: unknown label')
TARGET = re.compile(r"TARGET: (\S+) ·")
CHECKLIST_LABEL = re.compile(r"^\s*([A-Z][A-Z0-9]*)\b", re.M)
MISLEADING = ("did not fire", "object gone")


def gates(prompt: str) -> list[str]:
    broken = []
    target = TARGET.search(prompt)
    if "== CHECKLIST ==" in prompt and target \
            and target.group(1).startswith("E"):
        checklist = prompt.split("== CHECKLIST ==")[1].split("\n==")[0]
        if target.group(1) not in set(CHECKLIST_LABEL.findall(checklist)):
            broken.append("target not on its checklist")
    if STALE.search(prompt):
        broken.append("stale-area error in history")
    if any(words in prompt for words in MISLEADING):
        broken.append("misleading harness message")
    if "Valid targets now: none" in prompt:
        broken.append("no targets left")
    if "runner exception" in prompt:
        broken.append("runner exception")
    return broken


def require_fixes() -> None:
    """Refuse a data run on the old harness: every run from here on is made
    with RunConfig.target_fixes (POKELLMON_TARGET_FIXES=1, read by
    sim_config). SFT_ALLOW_OLD_HARNESS=1 overrides, for reproducing old data.
    """
    import os
    if os.environ.get("POKELLMON_TARGET_FIXES") != "1" and \
            os.environ.get("SFT_ALLOW_OLD_HARNESS") != "1":
        raise SystemExit("set POKELLMON_TARGET_FIXES=1: training data is "
                         "never made on the old harness "
                         "(SFT_ALLOW_OLD_HARNESS=1 overrides)")
